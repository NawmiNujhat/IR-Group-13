"""
RQ2: Does EQR-12 provide stronger and more consistent improvements than simpler variants?
Single heatmap: y-axis = QR methods, x-axis = retriever × metric @ k=30.
Darker cell = higher score. EQR-12 row being consistently darkest = answer is yes.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = Path("output/qwen7b_qwen3:8b/Traveldest")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

METHODS     = ["none",  "gqr",  "q2e",  "q2d",  "eqr_12"]
METHOD_LABELS = ["No-QR", "GQR", "Q2E", "Q2D", "EQR-12"]

RETRIEVERS      = ["dense",  "sparse", "hybrid"]
RETRIEVER_LABELS = ["Dense", "Sparse", "Hybrid"]

METRICS       = ["map",  "ndcg",  "recall"]
METRIC_LABELS  = ["MAP",  "NDCG",  "Recall"]

K = 30


def load_mean(path: Path) -> float:
    if not path.exists():
        return float("nan")
    with path.open() as f:
        data = json.load(f)
    vals = [float(v) for v in data.values()] if isinstance(data, dict) else [float(v) for v in data]
    return float(np.mean(vals)) if vals else float("nan")


# Build matrix: rows = methods, cols = retriever×metric (9 cols)
col_labels = []
data = np.full((len(METHODS), len(RETRIEVERS) * len(METRICS)), np.nan)

col = 0
for ri, r in enumerate(RETRIEVERS):
    for mi, metric in enumerate(METRICS):
        col_labels.append(f"{RETRIEVER_LABELS[ri]}\n{METRIC_LABELS[mi]}@{K}")
        for mj, method in enumerate(METHODS):
            path = ROOT / r / method / f"cities_{K}" / f"results_{method}" / f"{metric}_at{K}.json"
            data[mj, col] = load_mean(path)
        col += 1

fig, ax = plt.subplots(figsize=(13, 4))

im = ax.imshow(data, aspect="auto", cmap="YlOrRd",
               vmin=np.nanmin(data), vmax=np.nanmax(data))

# Annotate cells
for row in range(len(METHODS)):
    for col in range(len(col_labels)):
        val = data[row, col]
        if not np.isnan(val):
            text_color = "white" if val > np.nanmax(data) * 0.78 else "black"
            weight = "bold" if METHOD_LABELS[row] == "EQR-12" else "normal"
            ax.text(col, row, f"{val:.3f}", ha="center", va="center",
                    fontsize=8.5, color=text_color, fontweight=weight)

# Highlight EQR-12 row with a border
eqr_row = METHOD_LABELS.index("EQR-12")
for col in range(len(col_labels)):
    ax.add_patch(mpatches.FancyBboxPatch(
        (col - 0.5, eqr_row - 0.5), 1, 1,
        boxstyle="square,pad=0", linewidth=2,
        edgecolor="#333333", facecolor="none",
    ))

# Vertical separator lines between retriever groups
for sep in [2.5, 5.5]:
    ax.axvline(sep, color="white", linewidth=2.5)

ax.set_xticks(range(len(col_labels)))
ax.set_xticklabels(col_labels, fontsize=9)
ax.set_yticks(range(len(METHODS)))
ax.set_yticklabels(METHOD_LABELS, fontsize=10)

# Bold EQR-12 y-label
for label, method in zip(ax.get_yticklabels(), METHOD_LABELS):
    if method == "EQR-12":
        label.set_fontweight("bold")
        label.set_color("#d62728")

plt.colorbar(im, ax=ax, pad=0.01, fraction=0.025, label=f"Mean Score @{K}")

ax.set_title(
    "RQ2: QR Method Performance Across Retrieval Architectures — Qwen3:8B\n"
    "(Bold border = EQR-12; darker = higher score)",
    fontsize=11, weight="bold", pad=10,
)

fig.tight_layout()
out_path = OUT_DIR / "rq2_heatmap.png"
fig.savefig(out_path, dpi=220, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path}")
