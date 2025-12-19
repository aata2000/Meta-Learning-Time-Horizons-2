import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiment_5_cartpole_horizon_conditioned_meta import (
    evaluate_policy_on_horizon,
    get_device,
    load_model,
    save_model,
    train_a2c_lstm,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    train_horizons: Tuple[int, ...]


def _parse_int_list(csv_list: str) -> List[int]:
    parts = [p.strip() for p in csv_list.split(",") if p.strip()]
    return [int(p) for p in parts]


def make_horizon_grid(hmin: int, hmax: int, count: int) -> Tuple[int, ...]:
    if hmin < 1:
        raise ValueError("horizon-min must be >= 1")
    if hmax < hmin:
        raise ValueError("horizon-max must be >= horizon-min")
    all_h = np.arange(int(hmin), int(hmax) + 1, dtype=np.int64)
    if count <= 0:
        raise ValueError("horizon-count must be > 0")
    if count >= len(all_h):
        horizons = all_h
    else:
        idx = np.linspace(0, len(all_h) - 1, num=int(count))
        idx = np.unique(np.round(idx).astype(np.int64))
        horizons = all_h[idx]

    horizons_list = sorted({int(x) for x in horizons.tolist()})
    return tuple(horizons_list)


def make_horizon_tile(hmin: int, hmax: int, step: int) -> Tuple[int, ...]:
    if step <= 0:
        raise ValueError("horizon-step must be > 0")
    if hmin < 1:
        raise ValueError("horizon-min must be >= 1")
    if hmax < hmin:
        raise ValueError("horizon-max must be >= horizon-min")
    horizons = list(range(int(hmin), int(hmax) + 1, int(step)))
    if not horizons:
        raise ValueError("Empty horizon tile; check min/max/step")
    return tuple(horizons)


def pick_evenly_spaced(horizons: Sequence[int], n: int) -> Tuple[int, ...]:
    if n <= 0:
        raise ValueError("n must be > 0")
    if n >= len(horizons):
        return tuple(int(x) for x in horizons)
    idx = np.linspace(0, len(horizons) - 1, num=int(n))
    idx = np.unique(np.round(idx).astype(np.int64))
    picked = [int(horizons[i]) for i in idx.tolist()]
    # If rounding collisions reduced the count, fill by adding nearby indices.
    if len(picked) < n:
        missing = n - len(picked)
        candidates = [int(h) for h in horizons if int(h) not in set(picked)]
        picked.extend(candidates[:missing])
    return tuple(picked[:n])


def make_balanced_schedule(
    train_horizons: Sequence[int],
    n_episodes: int,
    seed: int,
) -> List[int]:
    hs = [int(h) for h in train_horizons]
    if not hs:
        raise ValueError("train_horizons must be non-empty")
    k = len(hs)
    full_cycles = int(n_episodes) // k
    remainder = int(n_episodes) % k
    rng = np.random.default_rng(int(seed))

    schedule: List[int] = []
    for _ in range(full_cycles):
        perm = hs.copy()
        rng.shuffle(perm)
        schedule.extend(perm)
    if remainder:
        perm = hs.copy()
        rng.shuffle(perm)
        schedule.extend(perm[:remainder])
    return schedule


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["name", "V_ood", "steps_ood", "gap"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models-dir", type=str, default="dqn_file")
    parser.add_argument("--out-dir", type=str, default="experiments")

    # Training horizons: tiled set (default 30..500 step 10) and which n values to train.
    parser.add_argument("--horizon-min", type=int, default=30)
    parser.add_argument("--horizon-max", type=int, default=500)
    parser.add_argument(
        "--horizon-step",
        type=int,
        default=10,
        help="Step size for tiled horizon set (inclusive range).",
    )
    parser.add_argument(
        "--n-values",
        type=str,
        default="10,20,50,100",
        help="Comma-separated n values to train meta models on (prefixes of the horizon grid).",
    )
    parser.add_argument(
        "--train-all-n",
        action="store_true",
        help=(
            "Convenience flag: train n in {5,10,20,50,100,200,300,400}. "
            "Requires that the horizon grid size is at least max(n) (e.g., use --horizon-step 1)."
        ),
    )

    # Training hyperparams (forwarded to Experiment 5 training).
    parser.add_argument("--train-episodes", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--anneal-lr", action="store_true")
    parser.add_argument("--lr-final", type=float, default=1e-5)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--log-window", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.35)
    parser.add_argument(
        "--anneal-entropy",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--entropy-coef-final", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--mem-out-size", type=int, default=128)

    # OOD evaluation
    parser.add_argument("--ood-horizon", type=int, default=2000)
    parser.add_argument("--ood-eval-episodes", type=int, default=25)

    parser.add_argument(
        "--overwrite-models",
        action="store_true",
        help="Retrain and overwrite any existing model files.",
    )
    args = parser.parse_args()

    device = get_device()

    horizon_grid = make_horizon_tile(args.horizon_min, args.horizon_max, args.horizon_step)
    if bool(args.train_all_n):
        n_values = [5, 10, 20, 50, 100, 200, 300, 400]
    else:
        n_values = _parse_int_list(args.n_values)
    if not n_values:
        raise ValueError("--n-values must contain at least one integer")
    if max(n_values) > len(horizon_grid):
        raise ValueError(
            f"Max n={max(n_values)} exceeds horizon grid size={len(horizon_grid)}. "
            "This would make large-n models degenerate (all use the full grid). "
            "Fix: increase grid size (e.g., use --horizon-step 1) or lower --n-values."
        )

    max_horizon_conditioning = int(max(horizon_grid))

    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    timestamp = int(time.time())

    print(f"Device: {device}")
    print(
        "Horizon grid: "
        f"min={min(horizon_grid)} max={max(horizon_grid)} count={len(horizon_grid)} step={int(args.horizon_step)}"
    )
    print(f"Training n values: {n_values}")

    specs: List[ModelSpec] = []
    for n in n_values:
        h = pick_evenly_spaced(horizon_grid, int(n))
        name = f"meta_n{int(n)}_H{len(horizon_grid)}_{min(horizon_grid)}-{max(horizon_grid)}"
        specs.append(ModelSpec(name=name, train_horizons=h))

    # Train + save
    for spec in specs:
        model_path = models_dir / f"cartpole_a2c_lstm_{spec.name}.pt"
        if model_path.exists() and not args.overwrite_models:
            print(f"\n[SKIP] {spec.name} (exists: {model_path})")
            continue

        print(f"\n[TRAIN] {spec.name} | n={len(spec.train_horizons)}")
        horizon_schedule = make_balanced_schedule(
            train_horizons=spec.train_horizons,
            n_episodes=int(args.train_episodes),
            seed=int(args.seed) + 100_000 * len(spec.train_horizons),
        )
        model, summary = train_a2c_lstm(
            horizons=spec.train_horizons,
            n_episodes=int(args.train_episodes),
            seed=int(args.seed),
            device=device,
            lr=float(args.lr),
            lr_final=float(args.lr_final),
            anneal_lr=bool(args.anneal_lr),
            gamma=float(args.gamma),
            value_coef=float(args.value_coef),
            entropy_coef=float(args.entropy_coef),
            entropy_coef_final=float(args.entropy_coef_final),
            anneal_entropy=bool(args.anneal_entropy),
            max_grad_norm=float(args.max_grad_norm),
            hidden_dim=int(args.hidden_dim),
            mem_out_size=int(args.mem_out_size),
            log_every=int(args.log_every),
            log_window=int(args.log_window),
            max_horizon_conditioning=int(max_horizon_conditioning),
            horizon_schedule=horizon_schedule,
        )

        print(
            "  [SUMMARY] "
            f"avgR={summary.avg_return:.2f} | last{int(args.log_window)}avgR={summary.avg_return_last_window:.2f} | "
            f"ent(last)={summary.avg_entropy_last_window:.4f} | "
            f"lr:{summary.lr_start:.6g}->{summary.lr_final:.6g} | "
            f"ent_coef:{summary.entropy_coef_start:.6g}->{summary.entropy_coef_final:.6g}"
        )

        save_model(
            model,
            model_path,
            metadata={
                "input_dim": 6,
                "action_dim": 2,
                "hidden_dim": int(args.hidden_dim),
                "mem_out_size": int(args.mem_out_size),
                "train_horizons": list(spec.train_horizons),
                "train_episodes": int(args.train_episodes),
                "max_horizon_conditioning": int(max_horizon_conditioning),
                "seed": int(args.seed),
                "lr": float(args.lr),
                "anneal_lr": bool(args.anneal_lr),
                "lr_final": float(args.lr_final),
                "entropy_coef": float(args.entropy_coef),
                "anneal_entropy": bool(args.anneal_entropy),
                "entropy_coef_final": float(args.entropy_coef_final),
            },
        )
        print(f"  saved -> {model_path}")

    # OOD evaluation (no gap matrix; just a vector over these models)
    print(f"\nEvaluating OOD horizon T={int(args.ood_horizon)}...")
    values: Dict[str, float] = {}
    for idx, spec in enumerate(specs):
        model_path = models_dir / f"cartpole_a2c_lstm_{spec.name}.pt"
        model = load_model(model_path, device=device)
        v = evaluate_policy_on_horizon(
            model=model,
            horizon=int(args.ood_horizon),
            n_episodes=int(args.ood_eval_episodes),
            seed=int(args.seed) + 10_000 * idx,
            device=device,
            max_horizon_conditioning=int(max_horizon_conditioning),
        )
        values[spec.name] = float(v)
        approx_steps = int(round(float(v) * float(args.ood_horizon)))
        print(f"  {spec.name:>30} | V_ood={v:.8f} | steps~{approx_steps}")

    J_star = float(max(values.values())) if values else float("nan")
    labels = list(values.keys())
    v_list = np.array([values[n] for n in labels], dtype=np.float64)
    gaps = (J_star - v_list) / (J_star + 1e-8)

    rows: List[Dict[str, str]] = []
    for name, v, g in zip(labels, v_list.tolist(), gaps.tolist()):
        rows.append(
            {
                "name": name,
                "V_ood": f"{v:.8f}",
                "steps_ood": f"{int(round(v * float(args.ood_horizon)))}",
                "gap": f"{g:.8f}",
            }
        )

    csv_path = out_dir / f"experiment_7_large_n_ood_T{int(args.ood_horizon)}_{timestamp}.csv"
    write_csv(csv_path, rows)
    print(f"\nSaved OOD CSV -> {csv_path}")


if __name__ == "__main__":
    main()
