import argparse
import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ModelEntry:
    name: str


def sort_model_names(names: Sequence[str]) -> List[str]:
    def sort_key(name: str) -> Tuple[int, int, str]:
        if name.startswith("spec_T"):
            m = re.match(r"spec_T(\d+)$", name)
            t = int(m.group(1)) if m else 0
            return (0, t, name)
        if name.startswith("meta_n"):
            m = re.match(r"meta_n(\d+)_", name)
            n = int(m.group(1)) if m else 10**9
            return (1, n, name)
        return (2, 10**9, name)

    return sorted([str(n) for n in names], key=sort_key)


def parse_numeric(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def read_csv_rows(path: Path) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows: Dict[str, Dict[str, str]] = {}
        for r in reader:
            name = str(r.get("name", "")).strip()
            if not name:
                continue
            rows[name] = {k: ("" if v is None else str(v)) for k, v in r.items()}
    return fieldnames, rows


def collect_metric_columns(fieldnames: Sequence[str]) -> List[str]:
    cols: List[str] = []
    rx = re.compile(r"^(V|steps|gap)@\d+$")
    for fn in fieldnames:
        if rx.match(str(fn)):
            cols.append(str(fn))
    return cols


def parse_horizon_from_col(col: str) -> int:
    m = re.match(r"^(?:V|steps|gap)@(\d+)$", str(col))
    if not m:
        raise ValueError(f"Not a horizon column: {col}")
    return int(m.group(1))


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
    zz = np.ma.array(z, mask=np.isnan(z))
    im = plt.imshow(zz, aspect="auto", cmap="viridis", interpolation="nearest", vmin=vmin, vmax=vmax)
    plt.colorbar(im, fraction=0.046, pad=0.04, label=cbar_label)
    plt.xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
    plt.yticks(range(len(y_labels)), y_labels)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate multiple Experiment 8 OOD sweep CSVs by taking the mean per model+column, then re-plot a viridis heatmap."
        )
    )
    parser.add_argument("csv_paths", nargs="+", help="One or more experiment_8_ood_sweep_*.csv files")
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument("--metric", type=str, default="gap", choices=["gap", "value", "steps"])
    parser.add_argument(
        "--model-mode",
        type=str,
        default="union",
        choices=["union", "intersection"],
        help="How to combine model sets across CSVs.",
    )
    parser.add_argument(
        "--horizon-mode",
        type=str,
        default="union",
        choices=["union", "intersection"],
        help="How to combine horizons if CSVs contain different horizon sets.",
    )
    parser.add_argument(
        "--square",
        type=int,
        default=0,
        help=(
            "If >0, force an NxN heatmap by taking the first N models (sorted) and first N horizons (ascending) "
            "after applying model/horizon intersection/union. Errors if insufficient overlap."
        ),
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=0,
        help="If >0, keep only the first K models (after sorting).",
    )
    parser.add_argument(
        "--max-horizons",
        type=int,
        default=0,
        help="If >0, keep only the first K horizons (ascending) for the chosen metric.",
    )

    args = parser.parse_args()

    csv_paths = [Path(p) for p in args.csv_paths]
    out_dir = Path(args.out_dir)
    timestamp = int(time.time())

    all_fieldnames: List[List[str]] = []
    all_rows_by_name: List[Dict[str, Dict[str, str]]] = []
    for p in csv_paths:
        fns, rows = read_csv_rows(p)
        all_fieldnames.append(fns)
        all_rows_by_name.append(rows)

    # Collect model names and metric columns.
    model_names_union: set[str] = set()
    model_names_intersection: Optional[set[str]] = None
    metric_cols_union: set[str] = set()
    metric_cols_intersection: Optional[set[str]] = None

    for fns, rows in zip(all_fieldnames, all_rows_by_name):
        names = set(rows.keys())
        model_names_union.update(names)
        model_names_intersection = names if model_names_intersection is None else (model_names_intersection & names)
        cols = set(collect_metric_columns(fns))
        metric_cols_union.update(cols)
        metric_cols_intersection = cols if metric_cols_intersection is None else (metric_cols_intersection & cols)

    if not model_names_union:
        raise ValueError("No model rows found in provided CSVs")

    if str(args.model_mode) == "intersection":
        model_names = sorted(model_names_intersection or set())
    else:
        model_names = sorted(model_names_union)

    if not model_names:
        raise ValueError("No overlapping models across the provided CSVs")

    if str(args.horizon_mode) == "intersection":
        metric_cols = sorted(metric_cols_intersection or set(), key=lambda c: (c.split("@")[0], parse_horizon_from_col(c)))
    else:
        metric_cols = sorted(metric_cols_union, key=lambda c: (c.split("@")[0], parse_horizon_from_col(c)))

    # Determine horizon set from gap@ columns (preferred), else from any metric.
    horizon_cols_for_mean = [c for c in metric_cols if c.startswith("gap@")]
    if not horizon_cols_for_mean:
        horizon_cols_for_mean = metric_cols

    # Build aggregated rows.
    ordered_names = sort_model_names(model_names)
    aggregated_rows: List[Dict[str, str]] = []

    for name in ordered_names:
        # max_horizon_conditioning: keep first non-empty across files
        max_h_cond_val: Optional[str] = None
        for rows in all_rows_by_name:
            r = rows.get(name)
            if not r:
                continue
            v = str(r.get("max_horizon_conditioning", "")).strip()
            if v:
                max_h_cond_val = v
                break

        out_row: Dict[str, str] = {
            "name": name,
            "max_horizon_conditioning": str(max_h_cond_val or ""),
        }

        # Aggregate each metric column by mean over available CSVs.
        for col in metric_cols:
            vals: List[float] = []
            for rows in all_rows_by_name:
                r = rows.get(name)
                if not r:
                    continue
                vv = parse_numeric(r.get(col))
                if vv is not None:
                    vals.append(float(vv))
            if not vals:
                out_row[col] = ""
            else:
                if col.startswith("steps@"):
                    out_row[col] = str(int(round(float(np.mean(vals)))))
                else:
                    out_row[col] = f"{float(np.mean(vals)):.8f}"

        # Recompute mean_gap from aggregated gap@ columns.
        gap_vals: List[float] = []
        for col in horizon_cols_for_mean:
            if not col.startswith("gap@"):
                continue
            v = parse_numeric(out_row.get(col))
            if v is not None:
                gap_vals.append(float(v))
        if gap_vals:
            out_row["mean_gap"] = f"{float(np.mean(gap_vals)):.8f}"
        else:
            # fallback: average original mean_gap if present
            mg: List[float] = []
            for rows in all_rows_by_name:
                r = rows.get(name)
                if not r:
                    continue
                vv = parse_numeric(r.get("mean_gap"))
                if vv is not None:
                    mg.append(float(vv))
            out_row["mean_gap"] = f"{float(np.mean(mg)):.8f}" if mg else ""

        aggregated_rows.append(out_row)

    # Plot heatmap for requested metric.
    if str(args.metric) == "gap":
        cols = [c for c in metric_cols if c.startswith("gap@")]
        cbar = "Value gap"
        vmin, vmax = 0.0, 1.0
        suffix = "gap"
    elif str(args.metric) == "steps":
        cols = [c for c in metric_cols if c.startswith("steps@")]
        cbar = "Steps survived (approx)"
        vmin, vmax = 0.0, None
        suffix = "steps"
    else:
        cols = [c for c in metric_cols if c.startswith("V@")]
        cbar = "Per-step value V"
        vmin, vmax = 0.0, None
        suffix = "value"

    if not cols:
        raise ValueError(f"No columns found for metric={args.metric}")

    # Optional cropping (rectangular or square).
    n_square = int(args.square)
    max_models = int(args.max_models)
    max_horizons = int(args.max_horizons)

    # Back-compat: --square implies max_models=max_horizons=N unless explicitly overridden.
    if n_square > 0:
        if max_models <= 0:
            max_models = n_square
        if max_horizons <= 0:
            max_horizons = n_square

    if max_models > 0:
        if len(ordered_names) < max_models:
            raise ValueError(
                f"Requested --max-models {max_models} but only {len(ordered_names)} models are available after --model-mode={args.model_mode}."
            )
        ordered_names = ordered_names[:max_models]
        keep = set(ordered_names)
        aggregated_rows = [r for r in aggregated_rows if str(r.get("name", "")) in keep]
        by_name = {str(r.get("name")): r for r in aggregated_rows}
        aggregated_rows = [by_name[nm] for nm in ordered_names if nm in by_name]

    if max_horizons > 0:
        if len(cols) < max_horizons:
            raise ValueError(
                f"Requested --max-horizons {max_horizons} but only {len(cols)} horizon columns are available after --horizon-mode={args.horizon_mode}."
            )
        cols = cols[:max_horizons]

    horizons = [parse_horizon_from_col(c) for c in cols]
    x_labels = [str(h) for h in horizons]
    y_labels = ordered_names

    # Write aggregated CSV. If cropping is enabled, emit only the selected horizons (and their V/steps/gap columns).
    crop_enabled = (max_models > 0) or (max_horizons > 0)
    if crop_enabled:
        selected_horizons = horizons
        wanted_cols: List[str] = []
        for h in selected_horizons:
            for prefix in ("V", "steps", "gap"):
                col = f"{prefix}@{int(h)}"
                if col in metric_cols:
                    wanted_cols.append(col)
        out_fieldnames = ["name", "max_horizon_conditioning", "mean_gap"] + wanted_cols
        out_csv = out_dir / f"experiment_8_ood_sweep_aggregated_{suffix}_{len(ordered_names)}x{len(selected_horizons)}_{timestamp}.csv"
        write_csv(out_csv, aggregated_rows, out_fieldnames)
    else:
        out_fieldnames = ["name", "max_horizon_conditioning", "mean_gap"] + metric_cols
        out_csv = out_dir / f"experiment_8_ood_sweep_aggregated_{timestamp}.csv"
        write_csv(out_csv, aggregated_rows, out_fieldnames)

    z = np.full((len(ordered_names), len(cols)), np.nan, dtype=np.float64)
    for i, row in enumerate(aggregated_rows):
        for j, col in enumerate(cols):
            v = parse_numeric(row.get(col))
            if v is not None:
                z[i, j] = float(v)

    if str(args.metric) in {"steps", "value"} and np.isfinite(z).any():
        vmax = float(np.nanmax(z))

    out_png = out_dir / (
        f"experiment_8_ood_sweep_aggregated_{suffix}_{len(ordered_names)}x{len(x_labels)}_{timestamp}.png"
        if crop_enabled
        else f"experiment_8_ood_sweep_aggregated_{suffix}_{timestamp}.png"
    )
    plot_heatmap(
        out_png,
        z=z,
        x_labels=x_labels,
        y_labels=y_labels,
        title=(
            f"OOD sweep aggregated mean ({suffix}) | files={len(csv_paths)} | {len(y_labels)}x{len(x_labels)}"
            if crop_enabled
            else f"OOD sweep aggregated mean ({suffix}) | files={len(csv_paths)} | horizons={len(cols)}"
        ),
        cbar_label=cbar,
        vmin=vmin,
        vmax=vmax,
    )

    print(f"Saved aggregated CSV -> {out_csv}")
    print(f"Saved aggregated plot -> {out_png}")


if __name__ == "__main__":
    main()
