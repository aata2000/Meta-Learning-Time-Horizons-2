import argparse
import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from a2c import ACModel


@dataclass(frozen=True)
class ModelEntry:
    name: str
    path: Path


def get_device(device: str) -> torch.device:
    d = device.strip().lower()
    if d == "cpu":
        return torch.device("cpu")
    if d == "cuda":
        return torch.device("cuda")
    if d == "mps":
        return torch.device("mps")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_cartpole_env(horizon: int, seed: int) -> gym.Env:
    # CartPole-v1 ships with a default TimeLimit of 500 steps.
    # If we wrap it again, the inner TimeLimit would still truncate at 500.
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

    for ep in range(int(n_episodes)):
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
        episode_returns.append(total_reward / float(horizon))

    return float(np.mean(episode_returns))


def default_ood_horizons() -> Tuple[int, ...]:
    # Increasing and a bit "weird" (mostly primes / odd / non-round), all > 500.
    return (
        503,
        577,
        631,
        709,
        751,
        863,
        997,
        1117,
        1337,
        1777,
        2003,
        2503,
        3079,
        4093,
        5131,
    )


def parse_int_csv(csv_list: str) -> Tuple[int, ...]:
    parts = [p.strip() for p in str(csv_list).split(",") if p.strip()]
    if not parts:
        return tuple()
    vals = [int(p) for p in parts]
    if any(v < 1 for v in vals):
        raise ValueError("All horizons must be >= 1")
    return tuple(vals)


def discover_models(models_dir: Path) -> List[ModelEntry]:
    pts = sorted(models_dir.glob("cartpole_a2c_lstm_*.pt"))
    entries: List[ModelEntry] = []
    for p in pts:
        name = p.stem.replace("cartpole_a2c_lstm_", "", 1)
        entries.append(ModelEntry(name=name, path=p))

    def sort_key(e: ModelEntry) -> Tuple[int, int, str]:
        # 0: specialists first, then meta, then others.
        if e.name.startswith("spec_T"):
            m = re.match(r"spec_T(\d+)$", e.name)
            t = int(m.group(1)) if m else 0
            return (0, t, e.name)
        if e.name.startswith("meta_n"):
            m = re.match(r"meta_n(\d+)_", e.name)
            n = int(m.group(1)) if m else 10**9
            return (1, n, e.name)
        return (2, 10**9, e.name)

    return sorted(entries, key=sort_key)


def filter_models(entries: Sequence[ModelEntry], include_regex: Optional[str]) -> List[ModelEntry]:
    if not include_regex:
        return list(entries)
    rx = re.compile(include_regex)
    return [e for e in entries if rx.search(e.name)]


def write_csv_matrix(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["name"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def plot_heatmap(
    path: Path,
    z: np.ndarray,
    x_labels: List[str],
    y_labels: List[str],
    title: str,
    cbar_label: str,
    vmin: Optional[float],
    vmax: Optional[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(max(9, 0.65 * len(x_labels)), max(5.5, 0.35 * len(y_labels))))
    im = plt.imshow(z, aspect="auto", cmap="viridis", interpolation="nearest", vmin=vmin, vmax=vmax)
    plt.colorbar(im, fraction=0.046, pad=0.04, label=cbar_label)
    plt.xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
    plt.yticks(range(len(y_labels)), y_labels)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=str, default="dqn_file")
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])

    parser.add_argument("--ood-horizons", type=str, default="")
    parser.add_argument("--eval-episodes", type=int, default=25)

    parser.add_argument(
        "--include-regex",
        type=str,
        default=r"^(spec_T\d+|meta_n(10|20|50|100|200|300|400)_H|meta_n[2-5]_T)",
        help=(
            "Regex filter over discovered model names. Default keeps specialists + meta n=2..5 + meta n=10..400. "
            "Set to empty string to include everything."
        ),
    )

    parser.add_argument(
        "--max-horizon-conditioning",
        type=int,
        default=500,
        help="Fallback denominator for horizon feature when metadata is missing.",
    )
    parser.add_argument(
        "--use-metadata-conditioning-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use each model's saved max_horizon_conditioning when present.",
    )
    parser.add_argument(
        "--clip-conditioning-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Clip conditioning features into [0,1] for extreme OOD horizons.",
    )

    parser.add_argument(
        "--metric",
        type=str,
        default="gap",
        choices=["gap", "value", "steps"],
        help="What to plot in the heatmap: gap=(J*-V)/(J*+eps), value=V, steps=round(V*T).",
    )

    args = parser.parse_args()

    device = get_device(args.device)
    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    timestamp = int(time.time())

    horizons = parse_int_csv(args.ood_horizons) if str(args.ood_horizons).strip() else default_ood_horizons()
    horizons = tuple(int(h) for h in horizons)
    if not horizons:
        raise ValueError("No OOD horizons provided")

    discovered = discover_models(models_dir)
    include_regex = str(args.include_regex)
    if include_regex.strip() == "":
        entries = list(discovered)
    else:
        entries = filter_models(discovered, include_regex)

    if not entries:
        raise FileNotFoundError(
            f"No models matched include regex in {models_dir}. Discovered: {[e.name for e in discovered]}"
        )

    print(f"Device: {device}")
    print(f"Models: {len(entries)}")
    print(f"OOD horizons ({len(horizons)}): {list(horizons)}")

    values = np.zeros((len(entries), len(horizons)), dtype=np.float64)
    steps = np.zeros((len(entries), len(horizons)), dtype=np.int64)
    conditioning_scales: List[int] = []

    for mi, entry in enumerate(entries):
        model, metadata = load_model_with_metadata(entry.path, device=device)
        if bool(args.use_metadata_conditioning_scale):
            max_h_cond = int(metadata.get("max_horizon_conditioning", int(args.max_horizon_conditioning)))
        else:
            max_h_cond = int(args.max_horizon_conditioning)
        conditioning_scales.append(int(max_h_cond))

        for hi, T in enumerate(horizons):
            v = evaluate_model_on_horizon(
                model=model,
                horizon=int(T),
                n_episodes=int(args.eval_episodes),
                seed=int(args.seed) + 10_000 * mi + 100 * hi,
                device=device,
                max_horizon_conditioning=int(max_h_cond),
                clip_conditioning_features=bool(args.clip_conditioning_features),
            )
            values[mi, hi] = float(v)
            steps[mi, hi] = int(round(float(v) * float(T)))

        print(f"  done: {entry.name} (max_h_cond={max_h_cond})")

    # Per-horizon best model defines the baseline J*(T).
    J_star = np.max(values, axis=0)
    gaps = (J_star.reshape(1, -1) - values) / (J_star.reshape(1, -1) + 1e-8)

    # Leaderboard: average gap (lower is better).
    mean_gap = np.mean(gaps, axis=1)
    order = np.argsort(mean_gap)
    print("\nLeaderboard (mean gap over OOD horizons; lower is better):")
    for rank, idx in enumerate(order[: min(10, len(order))], start=1):
        print(f"  {rank:>2}. {entries[int(idx)].name:<35} mean_gap={mean_gap[int(idx)]:.6f}")

    x_labels = [str(int(T)) for T in horizons]
    y_labels = [e.name for e in entries]

    if str(args.metric) == "gap":
        z = gaps
        cbar = "Value gap"
        vmin, vmax = 0.0, 1.0
        suffix = "gap"
    elif str(args.metric) == "steps":
        z = steps.astype(np.float64)
        cbar = "Steps survived (approx)"
        vmin, vmax = 0.0, float(np.max(steps)) if steps.size else 1.0
        suffix = "steps"
    else:
        z = values
        cbar = "Per-step value V"
        vmin, vmax = 0.0, float(np.max(values)) if values.size else 1.0
        suffix = "value"

    csv_rows: List[Dict[str, str]] = []
    for mi, e in enumerate(entries):
        row: Dict[str, str] = {
            "name": e.name,
            "max_horizon_conditioning": str(int(conditioning_scales[mi])),
            "mean_gap": f"{float(mean_gap[mi]):.8f}",
        }
        for hi, T in enumerate(horizons):
            row[f"V@{int(T)}"] = f"{float(values[mi, hi]):.8f}"
            row[f"steps@{int(T)}"] = str(int(steps[mi, hi]))
            row[f"gap@{int(T)}"] = f"{float(gaps[mi, hi]):.8f}"
        csv_rows.append(row)

    csv_path = out_dir / f"experiment_8_ood_sweep_{suffix}_{timestamp}.csv"
    write_csv_matrix(csv_path, csv_rows)

    plot_path = out_dir / f"experiment_8_ood_sweep_{suffix}_{timestamp}.png"
    title = f"OOD sweep heatmap ({suffix}) | clip={bool(args.clip_conditioning_features)} | episodes={int(args.eval_episodes)}"
    plot_heatmap(
        plot_path,
        z=z,
        x_labels=x_labels,
        y_labels=y_labels,
        title=title,
        cbar_label=cbar,
        vmin=vmin,
        vmax=vmax,
    )

    print(f"\nSaved CSV -> {csv_path}")
    print(f"Saved plot -> {plot_path}")


if __name__ == "__main__":
    main()
