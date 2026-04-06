"""
Line plot: x-axis = retrievers (dense/sparse/hybrid), one line per QR method.
Convergence/divergence of lines shows architecture sensitivity.
2 rows (k=10, k=30) x 3 cols (MAP, NDCG, Recall). Qwen3:8b only.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path("output/qwen7b_qwen3:8b/Traveldest")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

METHODS = ["none", "gqr", "q2e", "q2d", "eqr_12"]
METHOD_LABELS = ["No-QR", "GQR", "Q2E", "Q2D", "EQR-12"]
METHOD_COLORS = {
    "none":   "#7f7f7f",
    "gqr":    "#1f77b4",
    "q2e":    "#ff7f0e",
    "q2d":    "#2ca02c",
    "eqr_12": "#d62728",
}
METHOD_MARKERS = {
    "none":   "o",
    "gqr":    "s",
    "q2e":    "^",
    "q2d":    "D",
    "eqr_12": "*",
}
RETRIEVERS = ["dense", "sparse", "hybrid"]
RETRIEVER_LABELS = ["Dense", "Sparse", "Hybrid"]
METRICS = ["map", "ndcg", "recall"]
METRIC_LABELS = {"map": "MAP", "ndcg": "NDCG", "recall": "Recall"}
KS = [10, 30]


def load_mean(path: Path) -> float:
    if not path.exists():
        return float("nan")
    with path.open() as f:
        data = json.load(f)
    vals = [float(v) for v in data.values()] if isinstance(data, dict) else [float(v) for v in data]
    return float(np.mean(vals)) if vals else float("nan")


fig, axes = plt.subplots(len(KS), len(METRICS), figsize=(16, 11), squeeze=False)

for row, k in enumerate(KS):
    for col, metric in enumerate(METRICS):
        ax = axes[row][col]
        x = np.arange(len(RETRIEVERS))

        all_scores = {}
        for method, label in zip(METHODS, METHOD_LABELS):
            scores = [
                load_mean(ROOT / r / method / f"cities_{k}" / f"results_{method}" / f"{metric}_at{k}.json")
                for r in RETRIEVERS
            ]
            all_scores[method] = scores
            ax.plot(x, scores, label=label,
                    color=METHOD_COLORS[method],
                    marker=METHOD_MARKERS[method],
                    markersize=7, linewidth=2)

        # Table of values below the subplot
        table_data = [
            [f"{all_scores[method][ri]:.3f}" if not np.isnan(all_scores[method][ri]) else "-"
             for ri in range(len(RETRIEVERS))]
            for method in METHODS
        ]
        table = ax.table(
            cellText=table_data,
            rowLabels=METHOD_LABELS,
            colLabels=RETRIEVER_LABELS,
            cellLoc="center",
            loc="bottom",
            bbox=[0, -0.52, 1, 0.45],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        for (trow, tcol), cell in table.get_celld().items():
            cell.set_linewidth(0.5)
            if trow == 0:
                cell.set_facecolor("#e0e0e0")
                cell.set_text_props(weight="bold")
            elif tcol == -1:
                method = METHODS[trow - 1]
                cell.set_text_props(color=METHOD_COLORS[method], weight="bold")
                cell.set_facecolor("#f7f7f7")

        ax.set_xticks(x)
        ax.set_xticklabels([])
        ax.set_xlim(-0.5, len(RETRIEVERS) - 0.5)
        ax.set_title(f"{METRIC_LABELS[metric]}@{k}", fontsize=11, weight="bold")
        ax.set_ylabel(f"{METRIC_LABELS[metric]}@{k}", fontsize=10)
        ax.grid(linestyle="--", alpha=0.35)
        ax.set_ylim(bottom=0)

handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, title="QR Method", loc="upper center", ncol=5,
           frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=10)

fig.suptitle(
    "Retrieval Architecture vs QR Method Performance — Qwen3:8B",
    fontsize=13, weight="bold", y=1.06,
)
fig.tight_layout()

out_path = OUT_DIR / "rq1_line_plot.png"
fig.savefig(out_path, dpi=220, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path}")
