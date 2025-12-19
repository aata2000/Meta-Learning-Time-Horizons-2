import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from a2c import ACModel


@dataclass(frozen=True)
class ModelEntry:
    name: str
    path: Path


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_cartpole_env(horizon: int, seed: int) -> gym.Env:
    # NOTE: CartPole-v1 ships with a default TimeLimit of 500 steps.
    # Wrapping it again doesn't increase the effective horizon because the inner
    # TimeLimit still truncates at 500.
    try:
        env = gym.make("CartPole-v1", max_episode_steps=int(horizon))
    except TypeError:
        env = gym.make("CartPole-v1")
        env = gym.wrappers.TimeLimit(env.unwrapped, max_episode_steps=int(horizon))
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def augment_obs(
    obs: np.ndarray,
    step_idx: int,
    horizon: int,
    max_horizon_conditioning: int,
    clip_features: bool,
) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32)
    elapsed_frac = np.float32(step_idx / max(1, int(horizon)))
    horizon_frac = np.float32(int(horizon) / max(1, int(max_horizon_conditioning)))
    if clip_features:
        elapsed_frac = np.clip(elapsed_frac, 0.0, 1.0).astype(np.float32)
        horizon_frac = np.clip(horizon_frac, 0.0, 1.0).astype(np.float32)
    return np.concatenate([obs, np.array([elapsed_frac, horizon_frac], dtype=np.float32)], axis=0)


def load_model_with_metadata(path: Path, device: torch.device) -> Tuple[ACModel, Dict]:
    payload = torch.load(str(path), map_location=device)
    metadata = payload.get("metadata", {})

    model = ACModel(
        input_dim=int(metadata.get("input_dim", 4)),
        action_dim=int(metadata.get("action_dim", 2)),
        hidden_dim=int(metadata.get("hidden_dim", 64)),
        mem_out_size=int(metadata.get("mem_out_size", 128)),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, metadata


@torch.no_grad()
def evaluate_model_on_horizon(
    model: ACModel,
    horizon: int,
    n_episodes: int,
    seed: int,
    device: torch.device,
    max_horizon_conditioning: int,
    clip_conditioning_features: bool,
) -> float:
    model.eval()
    episode_returns: List[float] = []

    for ep in range(n_episodes):
        env = make_cartpole_env(horizon=horizon, seed=seed + ep)
        obs, _ = env.reset()

        h = torch.zeros(1, model.mem_out_size, device=device)
        c = torch.zeros(1, model.mem_out_size, device=device)

        step_idx = 0
        total_reward = 0.0
        done = False
        while not done:
            if getattr(model, "input_dim", 4) > 4:
                obs_in = augment_obs(
                    obs=obs,
                    step_idx=step_idx,
                    horizon=horizon,
                    max_horizon_conditioning=max_horizon_conditioning,
                    clip_features=clip_conditioning_features,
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
        # Paper-style horizon-normalized value
        episode_returns.append(total_reward / float(horizon))

    return float(np.mean(episode_returns))


def find_default_models(models_dir: Path) -> List[ModelEntry]:
    names = [
        "spec_T25",
        "spec_T50",
        "spec_T100",
        "spec_T250",
        "spec_T500",
        "meta_n2_T25-50",
        "meta_n3_T25-50-100",
        "meta_n4_T25-50-100-250",
        "meta_n5_T25-50-100-250-500",
    ]
    entries: List[ModelEntry] = []
    for name in names:
        p = models_dir / f"cartpole_a2c_lstm_{name}.pt"
        entries.append(ModelEntry(name=name, path=p))
    return entries


def parse_model_names(model_names: str) -> List[str]:
    names = [n.strip() for n in model_names.split(",") if n.strip()]
    if not names:
        raise ValueError("--model-names was provided but no names were parsed")
    return names


def find_models_by_names(models_dir: Path, names: List[str]) -> List[ModelEntry]:
    return [ModelEntry(name=name, path=models_dir / f"cartpole_a2c_lstm_{name}.pt") for name in names]


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["name", "V_ood", "gap"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def plot_viridis_vector(path: Path, labels: List[str], gaps: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(8, len(labels) * 1.1), 2.8))
    im = plt.imshow(gaps.reshape(1, -1), aspect="auto", cmap="viridis", interpolation="nearest")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Value gap")
    plt.yticks([])
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=str, default="dqn_file")
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ood-horizon", type=int, default=5131)
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument(
        "--model-names",
        type=str,
        default="",
        help=(
            "Optional comma-separated list of model base names to evaluate (without the 'cartpole_a2c_lstm_' prefix). "
            "If omitted, evaluates the default 9 (5 specialists + 4 meta)."
        ),
    )
    parser.add_argument(
        "--max-horizon-conditioning",
        type=int,
        default=500,
        help="Denominator for horizon feature T/max_horizon_conditioning (kept at training-scale default=500).",
    )
    parser.add_argument(
        "--use-metadata-conditioning-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "If true, use each model's saved max_horizon_conditioning metadata when present. "
            "If false, always use --max-horizon-conditioning."
        ),
    )
    parser.add_argument(
        "--clip-conditioning-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If true, clip elapsed_frac and horizon_frac into [0,1]. "
            "Useful for OOD horizons where T/max_horizon_conditioning > 1."
        ),
    )
    args = parser.parse_args()

    device = get_device()
    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    timestamp = int(time.time())

    if str(args.model_names).strip():
        entries = find_models_by_names(models_dir=models_dir, names=parse_model_names(str(args.model_names)))
    else:
        entries = find_default_models(models_dir=models_dir)
    missing = [e.path for e in entries if not e.path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n" + "\n".join([str(p) for p in missing])
        )

    print(f"Device: {device}")
    print(f"Evaluating {len(entries)} models on OOD horizon T={args.ood_horizon}...")

    values: Dict[str, float] = {}
    for idx, entry in enumerate(entries):
        model, metadata = load_model_with_metadata(entry.path, device=device)
        # Prefer metadata-provided conditioning scale if enabled.
        if bool(args.use_metadata_conditioning_scale):
            max_h_cond = int(metadata.get("max_horizon_conditioning", args.max_horizon_conditioning))
        else:
            max_h_cond = int(args.max_horizon_conditioning)
        v = evaluate_model_on_horizon(
            model=model,
            horizon=int(args.ood_horizon),
            n_episodes=int(args.eval_episodes),
            seed=int(args.seed) + 10_000 * idx,
            device=device,
            max_horizon_conditioning=max_h_cond,
            clip_conditioning_features=bool(args.clip_conditioning_features),
        )
        values[entry.name] = float(v)
        approx_steps = int(round(float(v) * float(args.ood_horizon)))
        print(
            f"  {entry.name:>28} | V_ood={v:.6f} | steps~{approx_steps:<5d} | "
            f"input_dim={getattr(model, 'input_dim', '??')} | max_h_cond={max_h_cond} | "
            f"clip={bool(args.clip_conditioning_features)}"
        )

    # Baseline on the OOD task = best of the 9 models on that task.
    J_star = float(max(values.values()))
    print(f"\n[BASELINE] J*(T={args.ood_horizon}) ≈ max_model_value = {J_star:.6f}")

    labels = [e.name for e in entries]
    v_list = np.array([values[n] for n in labels], dtype=np.float64)
    gaps = (J_star - v_list) / (J_star + 1e-8)

    rows = []
    for name, v, g in zip(labels, v_list.tolist(), gaps.tolist()):
        rows.append({"name": name, "V_ood": f"{v:.8f}", "gap": f"{g:.8f}"})

    csv_path = out_dir / f"experiment_6_ood_T{args.ood_horizon}_gaps_{timestamp}.csv"
    png_path = out_dir / f"experiment_6_ood_T{args.ood_horizon}_viridis_vector_{timestamp}.png"

    write_csv(csv_path, rows)
    plot_viridis_vector(
        png_path,
        labels=labels,
        gaps=gaps,
        title=f"CartPole OOD horizon T={args.ood_horizon} value gaps (baseline=max over 9 models)",
    )

    print(f"\nSaved CSV -> {csv_path}")
    print(f"Saved viridis vector -> {png_path}")


if __name__ == "__main__":
    main()
