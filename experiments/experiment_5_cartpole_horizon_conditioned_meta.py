import argparse
import csv
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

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
    # if torch.backends.mps.is_available():
    #     return torch.device("mps")
    return torch.device("cpu")


def make_cartpole_env(horizon: int, seed: int) -> gym.Env:
    # NOTE: CartPole-v1 ships with a default TimeLimit of 500 steps.
    # If we wrap that env again, the *inner* TimeLimit still truncates at 500,
    # so horizons > 500 would silently cap at 500.
    try:
        env = gym.make("CartPole-v1", max_episode_steps=int(horizon))
    except TypeError:
        env = gym.make("CartPole-v1")
        env = gym.wrappers.TimeLimit(env.unwrapped, max_episode_steps=int(horizon))
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def augment_obs(obs: np.ndarray, step_idx: int, horizon: int, max_horizon: int) -> np.ndarray:
    """Append simple horizon/time conditioning features.

    Features appended:
        - elapsed fraction: step_idx / horizon
        - horizon fraction: horizon / max_horizon
    """
    obs = np.asarray(obs, dtype=np.float32)
    elapsed_frac = np.float32(step_idx / max(1, int(horizon)))
    horizon_frac = np.float32(int(horizon) / max(1, int(max_horizon)))
    return np.concatenate([obs, np.array([elapsed_frac, horizon_frac], dtype=np.float32)], axis=0)


@torch.no_grad()
def evaluate_policy_on_horizon(
    model: ACModel,
    horizon: int,
    n_episodes: int,
    seed: int,
    device: torch.device,
    max_horizon_conditioning: int,
) -> float:
    model.eval()

    episode_returns = []
    for ep in range(n_episodes):
        env = make_cartpole_env(horizon=horizon, seed=seed + ep)
        obs, _ = env.reset()

        step_idx = 0

        h = torch.zeros(1, model.mem_out_size, device=device)
        c = torch.zeros(1, model.mem_out_size, device=device)

        total_reward = 0.0
        done = False
        while not done:
            if getattr(model, "input_dim", 4) > 4:
                obs_in = augment_obs(
                    obs=obs,
                    step_idx=step_idx,
                    horizon=horizon,
                    max_horizon=int(max_horizon_conditioning),
                )
            else:
                obs_in = np.asarray(obs, dtype=np.float32)
            obs_t = torch.tensor(obs_in, dtype=torch.float32, device=device).unsqueeze(0)
            pi, _, h, c = model(obs_t, h, c)
            action = int(torch.argmax(pi, dim=-1).item())

            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            total_reward += float(reward)
            step_idx += 1

        env.close()
        episode_returns.append(total_reward / float(horizon))

    return float(np.mean(episode_returns))


def evaluate_policy_on_setting(
    model: ACModel,
    horizons: Tuple[int, ...],
    n_episodes_per_horizon: int,
    seed: int,
    device: torch.device,
    max_horizon_conditioning: int,
) -> float:
    values = [
        evaluate_policy_on_horizon(
            model=model,
            horizon=T,
            n_episodes=n_episodes_per_horizon,
            seed=seed + 10_000 * i,
            device=device,
            max_horizon_conditioning=max_horizon_conditioning,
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
    max_horizon_conditioning: int,
    horizon_schedule: Optional[Sequence[int]] = None,
) -> Tuple[ACModel, TrainSummary]:
    set_seed(seed)

    max_horizon = int(max_horizon_conditioning)

    model = ACModel(
        input_dim=6,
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

    if horizon_schedule is not None and len(horizon_schedule) != int(n_episodes):
        raise ValueError(
            "horizon_schedule length must equal n_episodes: "
            f"len(horizon_schedule)={len(horizon_schedule)} vs n_episodes={int(n_episodes)}"
        )

    for episode in range(n_episodes):
        lr_now = maybe_anneal_lr(episode)
        entropy_coef_now = maybe_anneal_entropy_coef(episode)
        if horizon_schedule is not None:
            T = int(horizon_schedule[episode])
        else:
            T = int(np.random.choice(horizons))
        env = make_cartpole_env(horizon=T, seed=seed + episode)
        obs, _ = env.reset()

        step_idx = 0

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
            obs_aug = augment_obs(obs=obs, step_idx=step_idx, horizon=T, max_horizon=max_horizon)
            obs_t = torch.tensor(obs_aug, dtype=torch.float32, device=device).unsqueeze(0)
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
            step_idx += 1

        episode_return = float(np.sum(rewards))
        all_returns.append(episode_return)
        return_window.append(episode_return)

        # Match Experiment 4 behavior: bootstrap only if we hit the time limit (truncation).
        # In CartPole, termination is failure; truncation is TimeLimit.
        if terminated:
            bootstrap_value = torch.zeros(1, device=device)
        else:
            obs_aug_last = augment_obs(
                obs=obs,
                step_idx=step_idx,
                horizon=T,
                max_horizon=max_horizon,
            )
            obs_t = torch.tensor(obs_aug_last, dtype=torch.float32, device=device).unsqueeze(0)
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
                f"(avg{len(return_window)}={avg_ret:>6.3f}) | "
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
        input_dim=metadata.get("input_dim", 6),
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
    parser.add_argument(
        "--train-meta-only",
        action="store_true",
        help="Only train meta learners; load specialists from disk (expects they already exist).",
    )
    parser.add_argument(
        "--overwrite-models",
        action="store_true",
        help="Retrain and overwrite any existing .pt model files.",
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
    max_horizon_conditioning = int(max(horizons))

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

    # Train and save models (optionally only meta learners)
    for setting in settings:
        model_path = models_dir / f"cartpole_a2c_lstm_{setting.name}.pt"

        if args.train_meta_only and setting.name.startswith("spec_"):
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Missing specialist model {model_path}. Either train specialists once, "
                    "or run without --train-meta-only."
                )
            print(f"\n[SKIP] {setting.name} (using existing specialist on disk)")
            continue

        if model_path.exists() and not args.overwrite_models:
            print(f"\n[SKIP] {setting.name} (model exists: {model_path})")
            continue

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
            max_horizon_conditioning=max_horizon_conditioning,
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
                "input_dim": 6,
                "action_dim": 2,
                "hidden_dim": args.hidden_dim,
                "mem_out_size": args.mem_out_size,
                "train_horizons": list(setting.horizons),
                "train_episodes": args.train_episodes,
                "max_horizon_conditioning": int(max_horizon_conditioning),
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
            max_horizon_conditioning=max_horizon_conditioning,
        )
        specialist_perf[T] = v
        print(f"[BASELINE] V_T(pi_T) for T={T}: {v:.6f}")

    def baseline_for_setting(setting: TaskSetting) -> float:
        return float(np.mean([specialist_perf[T] for T in setting.horizons]))

    # Build NxN value gap matrix using per-horizon gaps averaged over the setting horizons:
    #   gap(pi, S) = mean_{T in S} (J_T - V_T(pi)) / (J_T + eps)
    # This avoids ratio-of-means artifacts when J_T varies across T.
    def setting_gap(row_model: ACModel, setting_horizons: Tuple[int, ...], seed0: int) -> float:
        gaps: List[float] = []
        per_T_episodes = max(1, int(args.eval_episodes) // max(1, len(setting_horizons)))
        for k, T in enumerate(setting_horizons):
            J_T = float(specialist_perf[int(T)])
            V_T = evaluate_policy_on_horizon(
                model=row_model,
                horizon=int(T),
                n_episodes=per_T_episodes,
                # Same seed schedule per horizon across all row models for fair comparisons.
                seed=int(seed0) + 10_000 * int(k),
                device=device,
                max_horizon_conditioning=max_horizon_conditioning,
            )
            gaps.append(float((J_T - V_T) / (J_T + 1e-8)))
        return float(np.mean(gaps))

    # Build NxN value gap matrix: entry (i,j) is gap of row policy evaluated on column setting.
    labels = [s.name for s in settings]
    gap_matrix = np.zeros((len(settings), len(settings)), dtype=np.float64)

    print(f"\nEvaluating {len(settings)}x{len(settings)} value gap matrix...")
    seed0_matrix = int(args.seed) + 54321
    for i, row_setting in enumerate(settings):
        row_model = models[row_setting.name]
        for j, col_setting in enumerate(settings):
            gap_matrix[i, j] = setting_gap(
                row_model=row_model,
                setting_horizons=col_setting.horizons,
                seed0=seed0_matrix,
            )

    csv_path = out_dir / f"experiment_5_cartpole_value_gap_matrix_{timestamp}.csv"
    png_path = out_dir / f"experiment_5_cartpole_value_gap_matrix_{timestamp}.png"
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
        seed0_delta = int(args.seed) + 9999
        for n in n_values:
            meta_name = f"meta_n{n}_T{'-'.join(map(str, horizons[:n]))}"
            setting = next(s for s in meta_settings if s.name == meta_name)
            J = baseline_for_setting(setting)
            # Use the same per-horizon seed schedule for every meta model for comparability.
            V_parts: List[float] = []
            per_T_episodes = max(1, int(args.eval_episodes) // max(1, len(setting.horizons)))
            for k, T in enumerate(setting.horizons):
                V_parts.append(
                    evaluate_policy_on_horizon(
                        model=models[meta_name],
                        horizon=int(T),
                        n_episodes=per_T_episodes,
                        seed=seed0_delta + 10_000 * int(k),
                        device=device,
                        max_horizon_conditioning=max_horizon_conditioning,
                    )
                )
            V = float(np.mean(V_parts))
            deltas.append(float(J - V))
            print(f"[DELTA] n={n}: baseline={J:.6f}, meta={V:.6f}, δ_hat={deltas[-1]:.6f}")

        delta_png = out_dir / f"experiment_5_cartpole_delta_n_{timestamp}.png"
        plot_delta_n(delta_png, n_values, deltas)
        print(f"Saved δ(n) plot -> {delta_png}")


if __name__ == "__main__":
    main()
