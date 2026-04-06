"""
Grouped bar chart: x-axis = reformulation methods, bars grouped by retriever.
One figure per metric (MAP@30, NDCG@30, Recall@30).
Qwen3:8b data only.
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
RETRIEVERS = ["dense", "sparse", "hybrid"]
RETRIEVER_COLORS = {"dense": "#1f77b4", "sparse": "#ff7f0e", "hybrid": "#2ca02c"}
METRICS = ["map", "ndcg", "recall"]
METRIC_LABELS = {"map": "MAP", "ndcg": "NDCG", "recall": "Recall"}


def load_mean(path: Path) -> float:
    if not path.exists():
        return float("nan")
    with path.open() as f:
        data = json.load(f)
    vals = [float(v) for v in data.values()] if isinstance(data, dict) else [float(v) for v in data]
    return float(np.mean(vals)) if vals else float("nan")


def get_score(retriever: str, method: str, metric: str) -> float:
    path = ROOT / retriever / method / f"cities_{K}" / f"results_{method}" / f"{metric}_at{K}.json"
    return load_mean(path)


KS = [10, 30]

n_methods = len(METHODS)
n_retrievers = len(RETRIEVERS)
width = 0.22
x = np.arange(n_methods)
offsets = np.linspace(-(n_retrievers - 1) / 2, (n_retrievers - 1) / 2, n_retrievers) * width

fig, axes = plt.subplots(len(KS), len(METRICS), figsize=(15, 8), squeeze=False)

for row, k in enumerate(KS):
    for col, metric in enumerate(METRICS):
        ax = axes[row][col]
        for i, retriever in enumerate(RETRIEVERS):
            scores = [
                load_mean(ROOT / retriever / method / f"cities_{k}" / f"results_{method}" / f"{metric}_at{k}.json")
                for method in METHODS
            ]
            bars = ax.bar(
                x + offsets[i],
                scores,
                width=width,
                label=retriever.capitalize(),
                color=RETRIEVER_COLORS[retriever],
                alpha=0.87,
            )
            for bar, score in zip(bars, scores):
                if not np.isnan(score):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f"{score:.3f}",
                        ha="center", va="bottom", fontsize=6.5,
                    )

        label = f"{METRIC_LABELS[metric]}@{k}"
        ax.set_xticks(x)
        ax.set_xticklabels(METHOD_LABELS, fontsize=9)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11, weight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_ylim(bottom=0)

handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, title="Retriever", loc="upper center", ncol=3,
           frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=10)

fig.suptitle(
    "Reformulation Methods × Retrieval Architecture-Qwen3-8B",
    fontsize=13, weight="bold", y=1.06,
)
fig.tight_layout()

out_path = OUT_DIR / "rq1_grouped_all_metrics.png"
fig.savefig(out_path, dpi=220, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path}")
