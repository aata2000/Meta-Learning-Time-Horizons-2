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
    d = str(device).strip().lower()
    if d == "cpu":
        return torch.device("cpu")
    if d == "cuda":
        return torch.device("cuda")
    if d == "mps":
        return torch.device("mps")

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
        env = make_cartpole_env(horizon=int(horizon), seed=int(seed) + int(ep))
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
                    horizon=int(horizon),
                    max_horizon_conditioning=int(max_horizon_conditioning),
                    clip_features=bool(clip_conditioning_features),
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


def discover_models(models_dir: Path) -> List[ModelEntry]:
    pts = sorted(models_dir.glob("cartpole_a2c_lstm_*.pt"))
    entries: List[ModelEntry] = []
    for p in pts:
        name = p.stem.replace("cartpole_a2c_lstm_", "", 1)
        entries.append(ModelEntry(name=name, path=p))

    def sort_key(e: ModelEntry) -> Tuple[int, int, str]:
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
    rx = re.compile(str(include_regex))
    return [e for e in entries if rx.search(e.name)]


def parse_horizon_spec(spec: str) -> Tuple[int, ...]:
    s = str(spec).strip()
    if not s:
        raise ValueError("Empty horizon spec")

    # Range format: min:max:step
    if ":" in s and "," not in s:
        parts = [p.strip() for p in s.split(":")]
        if len(parts) != 3:
            raise ValueError("Range horizon spec must be min:max:step")
        h_min, h_max, h_step = (int(parts[0]), int(parts[1]), int(parts[2]))
        if h_step <= 0:
            raise ValueError("step must be > 0")
        if h_min <= 0 or h_max <= 0:
            raise ValueError("horizons must be >= 1")
        if h_min > h_max:
            raise ValueError("min must be <= max")
        return tuple(range(h_min, h_max + 1, h_step))

    # Comma list
    parts = [p.strip() for p in s.split(",") if p.strip()]
    vals = [int(p) for p in parts]
    if any(v < 1 for v in vals):
        raise ValueError("All horizons must be >= 1")
    return tuple(vals)


def parse_meta_n(name: str) -> Optional[int]:
    m = re.search(r"meta_n(\d+)_", str(name))
    if not m:
        return None
    return int(m.group(1))


def compute_empirical_oracle_indices(values: np.ndarray, oracle_model_indices: np.ndarray) -> np.ndarray:
    # values: [M, H]
    # oracle_model_indices: [M_oracle] indices into the first axis of values
    if oracle_model_indices.size == 0:
        raise ValueError("No oracle models selected")
    v = values[oracle_model_indices, :]
    best_within = np.argmax(v, axis=0)  # [H]
    return oracle_model_indices[best_within]


def zn_for_sample(
    *,
    sample_h_idx: np.ndarray,  # [n]
    values: np.ndarray,  # [M,H]
    meta_model_idx: int,
    oracle_idx_by_h: np.ndarray,  # [H] -> model idx
    eps: float = 1e-8,
) -> float:
    n = int(sample_h_idx.shape[0])
    if n < 2:
        raise ValueError("n must be >= 2")

    # Map each sampled horizon T_i to its oracle model index.
    oracle_i = oracle_idx_by_h[sample_h_idx]  # [n]

    # r_i = V_{T_i}(meta) / V_{T_i}(oracle(T_i))
    v_meta_Ti = values[int(meta_model_idx), sample_h_idx]  # [n]
    v_oracle_Ti = values[oracle_i, sample_h_idx]  # [n]
    r = v_meta_Ti / (v_oracle_Ti + eps)  # [n]

    # A_{i,j} = V_{T_j}(oracle(T_i)) / V_{T_j}(oracle(T_j))
    oracle_j = oracle_i
    denom_j = values[oracle_j, sample_h_idx] + eps  # [n]

    numer = values[np.ix_(oracle_i, sample_h_idx)]  # [n,n]
    denom = denom_j.reshape(1, -1)  # [1,n]
    a = numer / denom  # [n,n]

    mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(mask, False)

    pair_terms = (r.reshape(-1, 1) - a)[mask]
    return float(np.mean(pair_terms))


def write_rows_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["n"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def plot_series(path: Path, x: np.ndarray, y: np.ndarray, y_label: str, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.5, 4.8))
    plt.plot(x, y, marker="o")
    plt.xlabel("n")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=str, default="dqn_file")
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])

    parser.add_argument(
        "--include-regex",
        type=str,
        default=r"^(spec_T\d+|meta_n(2|3|4|5)_[^/]+|meta_n(10|20|50|100|200|300|400)_[^/]+)$",
        help="Which models to evaluate (and eligible for oracle in empirical-best mode).",
    )

    parser.add_argument(
        "--oracle-mode",
        type=str,
        default="empirical-best",
        choices=["empirical-best", "specialists-only"],
        help=(
            "How to choose the per-horizon oracle policy pi*_T. "
            "empirical-best = best model (within the evaluated pool) at each horizon; "
            "specialists-only = only specialists can be oracle (requires support horizons to be exactly specialist horizons)."
        ),
    )

    parser.add_argument(
        "--support-horizons",
        type=str,
        default="30:500:10",
        help="Discrete support of rho_T. Either comma list (e.g., '25,50,100') or range 'min:max:step'.",
    )

    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--n-reps", type=int, default=200, help="Number of Monte Carlo samples of (T_1..T_n) per meta model")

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

    args = parser.parse_args()

    device = get_device(args.device)
    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    timestamp = int(time.time())

    horizons = parse_horizon_spec(args.support_horizons)
    if not horizons:
        raise ValueError("No support horizons")

    discovered = discover_models(models_dir)
    entries = filter_models(discovered, args.include_regex)
    if not entries:
        raise FileNotFoundError(
            f"No models matched include regex in {models_dir}. Discovered: {[e.name for e in discovered]}"
        )

    # Identify meta models.
    meta_entries: List[Tuple[int, int]] = []  # (model_idx, n)
    for mi, e in enumerate(entries):
        n = parse_meta_n(e.name)
        if n is not None:
            meta_entries.append((mi, n))

    if not meta_entries:
        raise ValueError("No meta models selected by include-regex; need meta_n... models")

    # Oracle pool indices
    if str(args.oracle_mode) == "specialists-only":
        oracle_pool = np.array([i for i, e in enumerate(entries) if e.name.startswith("spec_T")], dtype=np.int64)
        if oracle_pool.size == 0:
            raise ValueError("oracle-mode=specialists-only but no specialists matched include-regex")

        specialist_horizons = []
        for i in oracle_pool.tolist():
            m = re.match(r"spec_T(\d+)$", entries[int(i)].name)
            if m:
                specialist_horizons.append(int(m.group(1)))
        specialist_horizons_set = set(specialist_horizons)
        if any(int(h) not in specialist_horizons_set for h in horizons):
            raise ValueError(
                "oracle-mode=specialists-only requires all support horizons to have a matching specialist model. "
                f"Support horizons: {list(horizons)}; specialist horizons: {sorted(specialist_horizons_set)}"
            )
    else:
        oracle_pool = np.arange(len(entries), dtype=np.int64)

    print(f"Device: {device}")
    print(f"Models evaluated: {len(entries)}")
    print(f"Support horizons |H|={len(horizons)}: {list(horizons)[:12]}{' ...' if len(horizons) > 12 else ''}")
    print(f"Oracle mode: {args.oracle_mode} (pool size={int(oracle_pool.size)})")
    print(f"Meta models: {len(meta_entries)}")

    # Precompute value matrix V[model, horizon].
    values = np.zeros((len(entries), len(horizons)), dtype=np.float64)

    for mi, entry in enumerate(entries):
        model, metadata = load_model_with_metadata(entry.path, device=device)
        if bool(args.use_metadata_conditioning_scale):
            max_h_cond = int(metadata.get("max_horizon_conditioning", int(args.max_horizon_conditioning)))
        else:
            max_h_cond = int(args.max_horizon_conditioning)

        for hi, T in enumerate(horizons):
            v = evaluate_model_on_horizon(
                model=model,
                horizon=int(T),
                n_episodes=int(args.eval_episodes),
                seed=int(args.seed) + 10_000 * int(mi) + 100 * int(hi),
                device=device,
                max_horizon_conditioning=int(max_h_cond),
                clip_conditioning_features=bool(args.clip_conditioning_features),
            )
            values[int(mi), int(hi)] = float(v)

        print(f"  done: {entry.name}")

    oracle_idx_by_h = compute_empirical_oracle_indices(values=values, oracle_model_indices=oracle_pool)

    # Monte Carlo over horizon samples to estimate mean Zn and P(Zn>0) per meta model.
    rng = np.random.default_rng(int(args.seed))
    support_idx = np.arange(len(horizons), dtype=np.int64)

    results: List[Dict[str, str]] = []
    zn_by_meta: List[Tuple[int, str, float, float, float]] = []  # (n, name, mean, std, ppos)

    for meta_model_idx, n in sorted(meta_entries, key=lambda x: (x[1], entries[x[0]].name)):
        if int(n) < 2:
            continue

        zn_samples = np.zeros(int(args.n_reps), dtype=np.float64)
        for rep in range(int(args.n_reps)):
            sample_h_idx = rng.choice(support_idx, size=int(n), replace=True)
            zn_samples[int(rep)] = zn_for_sample(
                sample_h_idx=sample_h_idx,
                values=values,
                meta_model_idx=int(meta_model_idx),
                oracle_idx_by_h=oracle_idx_by_h,
            )

        mean_zn = float(np.mean(zn_samples))
        std_zn = float(np.std(zn_samples))
        p_pos = float(np.mean(zn_samples > 0.0))

        zn_by_meta.append((int(n), entries[int(meta_model_idx)].name, mean_zn, std_zn, p_pos))

        results.append(
            {
                "meta_model": entries[int(meta_model_idx)].name,
                "n": str(int(n)),
                "mean_Zn": f"{mean_zn:.8f}",
                "std_Zn": f"{std_zn:.8f}",
                "p_Zn_gt_0": f"{p_pos:.6f}",
                "n_reps": str(int(args.n_reps)),
                "eval_episodes": str(int(args.eval_episodes)),
                "support_horizons": str(args.support_horizons),
                "oracle_mode": str(args.oracle_mode),
                "clip_conditioning_features": str(bool(args.clip_conditioning_features)),
            }
        )

        print(f"Zn: {entries[int(meta_model_idx)].name:<35} n={int(n):>4}  mean={mean_zn:+.6f}  P(Zn>0)={p_pos:.3f}")

    if not results:
        raise ValueError("No results produced. Check include-regex and meta models.")

    csv_path = out_dir / f"experiment_9_cartpole_Zn_{timestamp}.csv"
    write_rows_csv(csv_path, results)

    # For plotting, aggregate by n (if multiple meta models share n, average them).
    by_n: Dict[int, List[float]] = {}
    by_n_p: Dict[int, List[float]] = {}
    for n, _name, mean_zn, _std_zn, p_pos in zn_by_meta:
        by_n.setdefault(int(n), []).append(float(mean_zn))
        by_n_p.setdefault(int(n), []).append(float(p_pos))

    ns_sorted = np.array(sorted(by_n.keys()), dtype=np.int64)
    mean_by_n = np.array([float(np.mean(by_n[int(n)])) for n in ns_sorted], dtype=np.float64)
    ppos_by_n = np.array([float(np.mean(by_n_p[int(n)])) for n in ns_sorted], dtype=np.float64)

    plot_zn_path = out_dir / f"experiment_9_cartpole_Zn_mean_{timestamp}.png"
    plot_series(
        plot_zn_path,
        x=ns_sorted.astype(np.float64),
        y=mean_by_n,
        y_label="mean Zn",
        title=f"CartPole empirical Zn vs n | reps={int(args.n_reps)} | eval_eps={int(args.eval_episodes)} | oracle={args.oracle_mode}",
    )

    plot_ppos_path = out_dir / f"experiment_9_cartpole_Zn_pgt0_{timestamp}.png"
    plot_series(
        plot_ppos_path,
        x=ns_sorted.astype(np.float64),
        y=ppos_by_n,
        y_label="P(Zn > 0)",
        title=f"CartPole empirical P(Zn>0) vs n | reps={int(args.n_reps)} | eval_eps={int(args.eval_episodes)} | oracle={args.oracle_mode}",
    )

    print(f"\nSaved CSV -> {csv_path}")
    print(f"Saved plot -> {plot_zn_path}")
    print(f"Saved plot -> {plot_ppos_path}")


if __name__ == "__main__":
    main()
