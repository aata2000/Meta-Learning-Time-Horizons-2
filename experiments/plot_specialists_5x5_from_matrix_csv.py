import argparse
import csv
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def read_square_matrix_csv(path: Path) -> Tuple[List[str], np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows or len(rows[0]) < 2:
        raise ValueError(f"CSV {path} does not look like a labeled square matrix")

    col_labels = [c.strip() for c in rows[0][1:]]
    row_labels: List[str] = []
    data: List[List[float]] = []

    for r in rows[1:]:
        if not r:
            continue
        row_labels.append(r[0].strip())
        data.append([float(x) for x in r[1:]])

    mat = np.asarray(data, dtype=np.float64)
    if mat.shape[0] != mat.shape[1] or mat.shape[0] != len(col_labels) or len(row_labels) != len(col_labels):
        raise ValueError(
            f"Expected square matrix with matching labels; got mat={mat.shape}, "
            f"rows={len(row_labels)}, cols={len(col_labels)}"
        )

    # Sanity: labels should align.
    if row_labels != col_labels:
        # Still allow if they contain the same set; plotting uses row+col labels separately.
        pass

    return col_labels, mat


def plot_heatmap(path: Path, labels: List[str], matrix: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.2, 5.6))
    im = plt.imshow(matrix, interpolation="nearest", cmap="viridis", vmin=0.0, vmax=1.0)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Value gap")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--matrix-csv",
        type=str,
        required=True,
        help="Path to experiment_5_cartpole_value_gap_matrix_*.csv",
    )
    parser.add_argument("--out-path", type=str, default="")
    args = parser.parse_args()

    src = Path(args.matrix_csv)
    labels, mat = read_square_matrix_csv(src)

    specialists = ["spec_T25", "spec_T50", "spec_T100", "spec_T250", "spec_T500"]
    label_to_idx = {name: i for i, name in enumerate(labels)}
    missing = [s for s in specialists if s not in label_to_idx]
    if missing:
        raise KeyError(f"Matrix CSV is missing specialist labels: {missing}. Found labels: {labels}")

    idx = [label_to_idx[s] for s in specialists]
    sub = mat[np.ix_(idx, idx)]

    if str(args.out_path).strip():
        out = Path(args.out_path)
    else:
        timestamp = int(time.time())
        out = src.parent / f"{src.stem}_specialists_5x5_{timestamp}.png"

    plot_heatmap(out, labels=specialists, matrix=sub, title="CartPole value gap matrix (specialists 5×5)")
    print(f"Saved specialists 5x5 heatmap -> {out}")


if __name__ == "__main__":
    main()
