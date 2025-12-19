import argparse
import csv
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from a2c import ACModel


@dataclass(frozen=True)
class TaskSetting:
    name: str
    horizons: Tuple[int, ...]


@dataclass
class TrainSummary:
    episodes: int
    avg_return: float
    avg_return_last_window: float
    max_return: float
    min_return: float
    avg_total_loss_last_window: float
    avg_policy_loss_last_window: float
    avg_value_loss_last_window: float
    avg_entropy_last_window: float
    lr_start: float
    lr_final: float
    entropy_coef_start: float
    entropy_coef_final: float


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_cartpole_env(horizon: int, seed: int) -> gym.Env:
    env = gym.make("CartPole-v1")
    env = gym.wrappers.TimeLimit(env, max_episode_steps=horizon)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


@torch.no_grad()
def evaluate_policy_on_horizon(
    model: ACModel,
    horizon: int,
    n_episodes: int,
    seed: int,
    device: torch.device,
) -> float:
    model.eval()

    episode_returns = []
    for ep in range(n_episodes):
        env = make_cartpole_env(horizon=horizon, seed=seed + ep)
        obs, _ = env.reset()

        h = torch.zeros(1, model.mem_out_size, device=device)
        c = torch.zeros(1, model.mem_out_size, device=device)

        total_reward = 0.0
        done = False
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            pi, _, h, c = model(obs_t, h, c)
            action = int(torch.argmax(pi, dim=-1).item())

            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            total_reward += float(reward)

        env.close()
        episode_returns.append(total_reward / float(horizon))

    return float(np.mean(episode_returns))


def evaluate_policy_on_setting(
    model: ACModel,
    horizons: Tuple[int, ...],
    n_episodes_per_horizon: int,
    seed: int,
    device: torch.device,
) -> float:
    values = [
        evaluate_policy_on_horizon(
            model=model,
            horizon=T,
            n_episodes=n_episodes_per_horizon,
            seed=seed + 10_000 * i,
            device=device,
        )
        for i, T in enumerate(horizons)
    ]
    return float(np.mean(values))


def train_a2c_lstm(
    horizons: Tuple[int, ...],
    n_episodes: int,
    seed: int,
    device: torch.device,
    lr: float,
    lr_final: float,
    anneal_lr: bool,
    gamma: float,
    value_coef: float,
    entropy_coef: float,
    entropy_coef_final: float,
    anneal_entropy: bool,
    max_grad_norm: float,
    hidden_dim: int,
    mem_out_size: int,
    log_every: int,
    log_window: int,
) -> Tuple[ACModel, TrainSummary]:
    set_seed(seed)

    model = ACModel(
        input_dim=4,
        action_dim=2,
        hidden_dim=hidden_dim,
        mem_out_size=mem_out_size,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    return_window: Deque[float] = deque(maxlen=max(1, int(log_window)))
    total_loss_window: Deque[float] = deque(maxlen=max(1, int(log_window)))
    policy_loss_window: Deque[float] = deque(maxlen=max(1, int(log_window)))
    value_loss_window: Deque[float] = deque(maxlen=max(1, int(log_window)))
    entropy_window: Deque[float] = deque(maxlen=max(1, int(log_window)))

    all_returns: List[float] = []

    def maybe_anneal_lr(ep_idx: int) -> float:
        if not anneal_lr:
            return lr
        if n_episodes <= 1:
            return lr_final
        progress = float(ep_idx) / float(n_episodes - 1)
        lr_now = lr + progress * (lr_final - lr)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        return lr_now

    def maybe_anneal_entropy_coef(ep_idx: int) -> float:
        if not anneal_entropy:
            return entropy_coef
        if n_episodes <= 1:
            return entropy_coef_final
        progress = float(ep_idx) / float(n_episodes - 1)
        return entropy_coef + progress * (entropy_coef_final - entropy_coef)

    for episode in range(n_episodes):
        lr_now = maybe_anneal_lr(episode)
        entropy_coef_now = maybe_anneal_entropy_coef(episode)
        T = int(np.random.choice(horizons))
        env = make_cartpole_env(horizon=T, seed=seed + episode)
        obs, _ = env.reset()

        h = torch.zeros(1, mem_out_size, device=device)
        c = torch.zeros(1, mem_out_size, device=device)

        log_probs: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        rewards: List[float] = []
        entropies: List[torch.Tensor] = []

        done = False
        terminated = False
        truncated = False

        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            pi, v, h, c = model(obs_t, h, c)

            dist = torch.distributions.Categorical(probs=pi)
            action_t = dist.sample()

            log_probs.append(dist.log_prob(action_t))
            entropies.append(dist.entropy())
            values.append(v.squeeze(-1))

            action = int(action_t.item())
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            rewards.append(float(reward))

        episode_return = float(np.sum(rewards))
        all_returns.append(episode_return)
        return_window.append(episode_return)

        # Bootstrap only if episode ended due to time limit (truncation).
        if terminated:
            bootstrap_value = torch.zeros(1, device=device)
        else:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            _, v_last, _, _ = model(obs_t, h, c)
            bootstrap_value = v_last.squeeze(-1).detach()

        returns: List[torch.Tensor] = []
        R = bootstrap_value
        for r in reversed(rewards):
            R = torch.tensor([r], device=device) + gamma * R
            returns.append(R)
        returns.reverse()
        returns_t = torch.cat(returns)

        values_t = torch.cat(values)
        log_probs_t = torch.cat(log_probs)
        entropies_t = torch.cat(entropies)

        advantages = returns_t - values_t

        policy_loss = -(log_probs_t * advantages.detach()).mean()
        value_loss = 0.5 * advantages.pow(2).mean()
        entropy_loss = entropies_t.mean()

        loss = policy_loss + value_coef * value_loss - entropy_coef_now * entropy_loss

        total_loss_value = float(loss.detach().item())
        policy_loss_value = float(policy_loss.detach().item())
        value_loss_value = float(value_loss.detach().item())
        entropy_value = float(entropy_loss.detach().item())

        total_loss_window.append(total_loss_value)
        policy_loss_window.append(policy_loss_value)
        value_loss_window.append(value_loss_value)
        entropy_window.append(entropy_value)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        env.close()

        if log_every > 0 and (episode % log_every == 0 or episode == n_episodes - 1):
            avg_ret = float(np.mean(return_window)) if len(return_window) else float("nan")
            avg_total = float(np.mean(total_loss_window)) if len(total_loss_window) else float("nan")
            avg_pol = float(np.mean(policy_loss_window)) if len(policy_loss_window) else float("nan")
            avg_val = float(np.mean(value_loss_window)) if len(value_loss_window) else float("nan")
            avg_ent = float(np.mean(entropy_window)) if len(entropy_window) else float("nan")
            opt_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"  ep {episode+1:>6}/{n_episodes} | T={T:<4} | R={episode_return:>6.1f} "
                f"(avg{len(return_window)}={avg_ret:>6.2f}) | "
                f"loss={total_loss_value:>9.4f} (avg={avg_total:>9.4f}) | "
                f"pi={policy_loss_value:>9.4f} v={value_loss_value:>9.4f} ent={entropy_value:>7.4f} | "
                f"lr={lr_now:.6g} (opt={opt_lr:.6g}) ent_coef={entropy_coef_now:.6g}"
            )

    summary = summarize_training(
        all_returns=all_returns,
        total_loss_window=total_loss_window,
        policy_loss_window=policy_loss_window,
        value_loss_window=value_loss_window,
        entropy_window=entropy_window,
        lr_start=lr,
        lr_final=lr_final if anneal_lr else lr,
        entropy_coef_start=entropy_coef,
        entropy_coef_final=entropy_coef_final if anneal_entropy else entropy_coef,
        log_window=log_window,
    )
    return model, summary


def summarize_training(
    all_returns: List[float],
    total_loss_window: Deque[float],
    policy_loss_window: Deque[float],
    value_loss_window: Deque[float],
    entropy_window: Deque[float],
    lr_start: float,
    lr_final: float,
    entropy_coef_start: float,
    entropy_coef_final: float,
    log_window: int,
) -> TrainSummary:
    avg_return = float(np.mean(all_returns)) if all_returns else float("nan")
    tail_n = max(1, min(int(log_window), len(all_returns))) if all_returns else 0
    avg_return_last_window = float(np.mean(all_returns[-tail_n:])) if tail_n else float("nan")
    max_return = float(np.max(all_returns)) if all_returns else float("nan")
    min_return = float(np.min(all_returns)) if all_returns else float("nan")

    def mean_or_nan(d: Deque[float]) -> float:
        return float(np.mean(d)) if len(d) else float("nan")

    return TrainSummary(
        episodes=len(all_returns),
        avg_return=avg_return,
        avg_return_last_window=avg_return_last_window,
        max_return=max_return,
        min_return=min_return,
        avg_total_loss_last_window=mean_or_nan(total_loss_window),
        avg_policy_loss_last_window=mean_or_nan(policy_loss_window),
        avg_value_loss_last_window=mean_or_nan(value_loss_window),
        avg_entropy_last_window=mean_or_nan(entropy_window),
        lr_start=lr_start,
        lr_final=lr_final,
        entropy_coef_start=entropy_coef_start,
        entropy_coef_final=entropy_coef_final,
    )


def save_model(model: ACModel, path: Path, metadata: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, str(path))


def load_model(path: Path, device: torch.device) -> ACModel:
    payload = torch.load(str(path), map_location=device)
    metadata = payload.get("metadata", {})

    model = ACModel(
        input_dim=metadata.get("input_dim", 4),
        action_dim=metadata.get("action_dim", 2),
        hidden_dim=metadata.get("hidden_dim", 64),
        mem_out_size=metadata.get("mem_out_size", 128),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def write_csv_matrix(path: Path, row_labels: List[str], col_labels: List[str], matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + col_labels)
        for i, r in enumerate(row_labels):
            writer.writerow([r] + [f"{matrix[i, j]:.6f}" for j in range(matrix.shape[1])])


def plot_heatmap(path: Path, labels: List[str], matrix: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 8))
    im = plt.imshow(matrix, interpolation="nearest", cmap="viridis")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_delta_n(path: Path, n_values: List[int], deltas: List[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.plot(n_values, deltas, "o-")
    plt.xlabel("Number of training horizons (n)")
    plt.ylabel("Meta-value gap δ(n) (avg per-step)")
    plt.title("CartPole meta-learning δ(n)")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--anneal-lr", action="store_true", help="Linearly anneal lr to --lr-final over training")
    parser.add_argument("--lr-final", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--log-window", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.5)
    parser.add_argument(
        "--anneal-entropy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Linearly anneal entropy coefficient to --entropy-coef-final over training",
    )
    parser.add_argument("--entropy-coef-final", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--mem-out-size", type=int, default=128)
    parser.add_argument("--models-dir", type=str, default="dqn_file")
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument(
        "--only-specialists",
        action="store_true",
        help="Train/evaluate only per-horizon specialists (skip meta learners).",
    )
    args = parser.parse_args()

    if not args.anneal_lr and args.lr_final != args.lr:
        print(
            "[WARN] You set --lr-final != --lr but did NOT pass --anneal-lr. "
            "LR will stay constant."
        )
    if not args.anneal_entropy and args.entropy_coef_final != args.entropy_coef:
        print(
            "[WARN] You set --entropy-coef-final != --entropy-coef but did NOT pass --anneal-entropy. "
            "Entropy coefficient will stay constant."
        )

    device = get_device()

    horizons = (25, 50, 100, 250, 500)

    specialist_settings = [TaskSetting(name=f"spec_T{T}", horizons=(T,)) for T in horizons]
    meta_settings: List[TaskSetting] = []
    if not args.only_specialists:
        meta_settings = [
            TaskSetting(name=f"meta_n{n}_T{'-'.join(map(str, horizons[:n]))}", horizons=tuple(horizons[:n]))
            for n in (2, 3, 4, 5)
        ]

    settings: List[TaskSetting] = specialist_settings + meta_settings

    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    timestamp = int(time.time())

    print(f"Device: {device}")
    print(f"Training {len(settings)} model(s)...")

    # Train and save all models
    for setting in settings:
        model_path = models_dir / f"cartpole_a2c_lstm_{setting.name}.pt"
        print(f"\n[TRAIN] {setting.name} on horizons={list(setting.horizons)}")
        model, summary = train_a2c_lstm(
            horizons=setting.horizons,
            n_episodes=args.train_episodes,
            seed=args.seed,
            device=device,
            lr=args.lr,
            lr_final=args.lr_final,
            anneal_lr=args.anneal_lr,
            gamma=args.gamma,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            entropy_coef_final=args.entropy_coef_final,
            anneal_entropy=args.anneal_entropy,
            max_grad_norm=args.max_grad_norm,
            hidden_dim=args.hidden_dim,
            mem_out_size=args.mem_out_size,
            log_every=args.log_every,
            log_window=args.log_window,
        )

        print(
            "  [SUMMARY] "
            f"episodes={summary.episodes} | "
            f"avgR={summary.avg_return:.2f} | last{args.log_window}avgR={summary.avg_return_last_window:.2f} | "
            f"minR={summary.min_return:.1f} maxR={summary.max_return:.1f} | "
            f"avgLoss(last)={summary.avg_total_loss_last_window:.4f} "
            f"pi={summary.avg_policy_loss_last_window:.4f} v={summary.avg_value_loss_last_window:.4f} "
            f"ent={summary.avg_entropy_last_window:.4f} | "
            f"lr:{summary.lr_start:.6g}->{summary.lr_final:.6g} | "
            f"ent_coef:{summary.entropy_coef_start:.6g}->{summary.entropy_coef_final:.6g}"
        )

        save_model(
            model,
            model_path,
            metadata={
                "input_dim": 4,
                "action_dim": 2,
                "hidden_dim": args.hidden_dim,
                "mem_out_size": args.mem_out_size,
                "train_horizons": list(setting.horizons),
                "train_episodes": args.train_episodes,
                "seed": args.seed,
                "lr": args.lr,
                "anneal_lr": bool(args.anneal_lr),
                "lr_final": args.lr_final,
                "entropy_coef": args.entropy_coef,
                "anneal_entropy": bool(args.anneal_entropy),
                "entropy_coef_final": args.entropy_coef_final,
                "log_every": args.log_every,
                "log_window": args.log_window,
            },
        )
        print(f"  saved -> {model_path}")

    # Load models back from disk (ensures eval uses saved artifacts)
    models: Dict[str, ACModel] = {}
    for setting in settings:
        model_path = models_dir / f"cartpole_a2c_lstm_{setting.name}.pt"
        models[setting.name] = load_model(model_path, device=device)

    # Precompute specialist baseline performance J*(T) ≈ V_T(pi_T)
    specialist_perf: Dict[int, float] = {}
    for T in horizons:
        name = f"spec_T{T}"
        v = evaluate_policy_on_horizon(
            model=models[name],
            horizon=T,
            n_episodes=args.eval_episodes,
            seed=args.seed + 12345,
            device=device,
        )
        specialist_perf[T] = v
        print(f"[BASELINE] V_T(pi_T) for T={T}: {v:.6f}")

    def baseline_for_setting(setting: TaskSetting) -> float:
        return float(np.mean([specialist_perf[T] for T in setting.horizons]))

    # Build NxN value gap matrix: gap(A,B) = (J_B - V_B(pi_A)) / J_B
    labels = [s.name for s in settings]
    gap_matrix = np.zeros((len(settings), len(settings)), dtype=np.float64)

    print(f"\nEvaluating {len(settings)}x{len(settings)} value gap matrix...")
    for i, row_setting in enumerate(settings):
        row_model = models[row_setting.name]
        for j, col_setting in enumerate(settings):
            J_B = baseline_for_setting(col_setting)
            V_B = evaluate_policy_on_setting(
                model=row_model,
                horizons=col_setting.horizons,
                n_episodes_per_horizon=max(1, args.eval_episodes // len(col_setting.horizons)),
                seed=args.seed + 54321 + 1000 * i + 10 * j,
                device=device,
            )
            gap = (J_B - V_B) / (J_B + 1e-8)
            gap_matrix[i, j] = float(gap)

    csv_path = out_dir / f"experiment_4_cartpole_value_gap_matrix_{timestamp}.csv"
    png_path = out_dir / f"experiment_4_cartpole_value_gap_matrix_{timestamp}.png"
    write_csv_matrix(csv_path, labels, labels, gap_matrix)
    plot_heatmap(
        png_path,
        labels,
        gap_matrix,
        title=f"CartPole A2C(LSTM) {len(settings)}x{len(settings)} value gap matrix",
    )
    print(f"Saved matrix CSV -> {csv_path}")
    print(f"Saved matrix heatmap -> {png_path}")

    # δ(n) plot for meta learners: δ_hat(n) = E_T[ V_T(pi_T) - V_T(pi_meta_n) ] over the meta learner's training horizons
    if meta_settings:
        n_values = [2, 3, 4, 5]
        deltas = []
        for n in n_values:
            meta_name = f"meta_n{n}_T{'-'.join(map(str, horizons[:n]))}"
            setting = next(s for s in meta_settings if s.name == meta_name)
            J = baseline_for_setting(setting)
            V = evaluate_policy_on_setting(
                model=models[meta_name],
                horizons=setting.horizons,
                n_episodes_per_horizon=max(1, args.eval_episodes // len(setting.horizons)),
                seed=args.seed + 9999 + n,
                device=device,
            )
            deltas.append(float(J - V))
            print(f"[DELTA] n={n}: baseline={J:.6f}, meta={V:.6f}, δ_hat={deltas[-1]:.6f}")

        delta_png = out_dir / f"experiment_4_cartpole_delta_n_{timestamp}.png"
        plot_delta_n(delta_png, n_values, deltas)
        print(f"Saved δ(n) plot -> {delta_png}")


if __name__ == "__main__":
    main()
