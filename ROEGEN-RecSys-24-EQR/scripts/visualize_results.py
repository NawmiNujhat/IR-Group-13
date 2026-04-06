"""
visualize_results.py
====================
Generates four outputs answering the research questions:

  Figure 1  – Grouped bar charts: Qwen vs GPT-4o under EQR-12, across
              retrievers (dense/sparse/hybrid), metrics (Recall/MAP/NDCG),
              at k=10 and k=30.

  Figure 2  – Delta bar charts: EQR-12 improvement over No-QR (none)
              shown separately for each model (two-panel layout), per
              retriever × metric.

  Figure 3  – Query-level scatter plots: EQR-12 vs No-QR for Qwen and GPT
              at MAP@30 and Recall@30 (one panel per model × metric
              combination).

  Table 1   – Statistical summary: mean, std, 95% CI, and paired t-test
              p-values for key comparisons.

Usage
-----
  python scripts/visualize_results.py [--output_dir figures]

Paths are relative to the repository root.
"""

import argparse
import json
import os
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ---------------------------------------------------------------------------
# Path configuration
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent  # repo root

QWEN_ROOT = BASE / "output" / "qwen7b_qwen3:8b" / "Traveldest"
GPT_ROOT  = BASE / "output" / "qwen7b_qwen3:8b" / "Traveldest_output_live"

RETRIEVERS  = ["dense", "sparse", "hybrid"]
METHODS     = ["none", "gqr", "q2e", "q2d", "eqr_12"]
METRICS     = ["recall", "map", "ndcg"]        # precision omitted (Qwen missing)
EVAL_KS     = [10, 30]

CORPUS_FOR_K = {10: "cities_10", 30: "cities_30"}

METRIC_LABELS = {"recall": "Recall", "map": "MAP", "ndcg": "NDCG"}
RETRIEVER_LABELS = {"dense": "Dense", "sparse": "Sparse", "hybrid": "Hybrid"}
METHOD_LABELS = {
    "none": "No-QR", "gqr": "GQR", "q2e": "Q2E", "q2d": "Q2D", "eqr_12": "EQR-12"
}

QWEN_COLOR = "#2196F3"   # blue
GPT_COLOR  = "#FF5722"   # orange-red


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_scores(root: Path, retriever: str, method: str, corpus: str,
                metric: str, k: int) -> dict[str, float] | None:
    """
    Load {query: score} dict from a result JSON file.
    Returns None when the file does not exist.
    """
    path = (root / retriever / method / corpus
            / f"results_{method}" / f"{metric}_at{k}.json")
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def mean_score(root: Path, retriever: str, method: str, corpus: str,
               metric: str, k: int) -> float | None:
    scores = load_scores(root, retriever, method, corpus, metric, k)
    if scores is None:
        return None
    vals = list(scores.values())
    return float(np.mean(vals)) if vals else None


def align_scores(scores_a: dict, scores_b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned numpy arrays for queries present in both dicts."""
    common = sorted(set(scores_a) & set(scores_b))
    a = np.array([scores_a[q] for q in common])
    b = np.array([scores_b[q] for q in common])
    return a, b


# ---------------------------------------------------------------------------
# Figure 1 – EQR-12: Qwen vs GPT across retrievers/metrics at k=10 and k=30
# ---------------------------------------------------------------------------

def figure1(output_dir: Path):
    fig, axes = plt.subplots(
        nrows=len(EVAL_KS), ncols=len(METRICS),
        figsize=(5 * len(METRICS), 4.5 * len(EVAL_KS)),
        sharey=False
    )
    if len(EVAL_KS) == 1:
        axes = [axes]

    for row_idx, k in enumerate(EVAL_KS):
        corpus = CORPUS_FOR_K[k]
        for col_idx, metric in enumerate(METRICS):
            ax = axes[row_idx][col_idx]

            qwen_vals, gpt_vals = [], []
            for retr in RETRIEVERS:
                q = mean_score(QWEN_ROOT, retr, "eqr_12", corpus, metric, k)
                g = mean_score(GPT_ROOT,  retr, "eqr_12", corpus, metric, k)
                qwen_vals.append(q if q is not None else 0.0)
                gpt_vals.append(g if g is not None else 0.0)

            x = np.arange(len(RETRIEVERS))
            w = 0.35
            bars_q = ax.bar(x - w/2, qwen_vals, w, color=QWEN_COLOR,
                            label="Qwen3:8b", alpha=0.87)
            bars_g = ax.bar(x + w/2, gpt_vals, w, color=GPT_COLOR,
                            label="GPT-4o", alpha=0.87)

            # value labels
            for bar in list(bars_q) + list(bars_g):
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                            f"{h:.3f}", ha="center", va="bottom", fontsize=7)

            ax.set_xticks(x)
            ax.set_xticklabels([RETRIEVER_LABELS[r] for r in RETRIEVERS])
            ax.set_ylim(0, min(ax.get_ylim()[1] * 1.15, 1.05))
            ax.set_ylabel(f"{METRIC_LABELS[metric]}@{k}")
            ax.set_title(f"{METRIC_LABELS[metric]}@{k} — EQR-12")
            ax.legend(fontsize=8)
            ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Figure 1: EQR-12 — Qwen3:8b vs GPT-4o across Retrievers",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = output_dir / "figure1_eqr12_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure 1] saved → {out}")


# ---------------------------------------------------------------------------
# Figure 2 – EQR-12 improvement over No-QR per model, per retriever/metric
# ---------------------------------------------------------------------------

def figure2(output_dir: Path):
    n_metrics = len(METRICS)
    n_retrievers = len(RETRIEVERS)
    fig, axes = plt.subplots(
        nrows=2, ncols=len(EVAL_KS),
        figsize=(6 * len(EVAL_KS), 5 * 2),
        sharey=False
    )

    model_configs = [
        ("Qwen3:8b", QWEN_ROOT, QWEN_COLOR),
        ("GPT-4o",   GPT_ROOT,  GPT_COLOR),
    ]

    for col_idx, k in enumerate(EVAL_KS):
        corpus = CORPUS_FOR_K[k]
        for row_idx, (model_name, root, color) in enumerate(model_configs):
            ax = axes[row_idx][col_idx]

            labels, deltas = [], []
            for retr in RETRIEVERS:
                for metric in METRICS:
                    baseline = mean_score(root, retr, "none", corpus, metric, k)
                    eqr      = mean_score(root, retr, "eqr_12", corpus, metric, k)
                    if baseline is not None and eqr is not None:
                        delta = eqr - baseline
                    else:
                        delta = 0.0
                    labels.append(f"{RETRIEVER_LABELS[retr]}\n{METRIC_LABELS[metric]}")
                    deltas.append(delta)

            x = np.arange(len(labels))
            bar_colors = [color if d >= 0 else "#e57373" for d in deltas]
            bars = ax.bar(x, deltas, color=bar_colors, alpha=0.85)
            ax.axhline(0, color="black", linewidth=0.8)

            for bar, d in zip(bars, deltas):
                ypos = d + 0.001 if d >= 0 else d - 0.003
                va   = "bottom" if d >= 0 else "top"
                ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                        f"{d:+.3f}", ha="center", va=va, fontsize=6.5)

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7)
            ax.set_title(f"{model_name} — EQR-12 Δ over No-QR @{k}")
            ax.set_ylabel("Δ Score (EQR-12 − No-QR)")
            ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Figure 2: EQR-12 Gain over No-QR — Qwen3:8b (top) vs GPT-4o (bottom)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = output_dir / "figure2_eqr12_delta.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure 2] saved → {out}")


# ---------------------------------------------------------------------------
# Figure 3 – Query-level scatter: EQR-12 vs No-QR (MAP@30 and Recall@30)
# ---------------------------------------------------------------------------

def figure3(output_dir: Path):
    k = 30
    corpus = CORPUS_FOR_K[k]
    focus_metrics = ["map", "recall"]

    model_configs = [
        ("Qwen3:8b", QWEN_ROOT, QWEN_COLOR),
        ("GPT-4o",   GPT_ROOT,  GPT_COLOR),
    ]

    n_rows = len(model_configs)
    n_cols = len(focus_metrics)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 5 * n_rows))

    for row_idx, (model_name, root, color) in enumerate(model_configs):
        for col_idx, metric in enumerate(focus_metrics):
            ax = axes[row_idx][col_idx]

            # Aggregate across all retrievers (use dense as primary,
            # fall back to first available)
            none_scores, eqr_scores = None, None
            for retr in RETRIEVERS:
                s_none = load_scores(root, retr, "none",   corpus, metric, k)
                s_eqr  = load_scores(root, retr, "eqr_12", corpus, metric, k)
                if s_none and s_eqr:
                    none_scores, eqr_scores = s_none, s_eqr
                    used_retr = retr
                    break

            if none_scores is None or eqr_scores is None:
                ax.set_title(f"{model_name} — {METRIC_LABELS[metric]}@{k} (no data)")
                continue

            base_arr, eqr_arr = align_scores(none_scores, eqr_scores)

            # Scatter
            ax.scatter(base_arr, eqr_arr, alpha=0.5, s=20, color=color,
                       edgecolors="none")
            lim_lo = min(base_arr.min(), eqr_arr.min()) - 0.02
            lim_hi = max(base_arr.max(), eqr_arr.max()) + 0.02
            ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", linewidth=0.8,
                    label="no change")

            # Annotate counts
            n_better  = int((eqr_arr > base_arr).sum())
            n_worse   = int((eqr_arr < base_arr).sum())
            n_tied    = int((eqr_arr == base_arr).sum())
            ax.text(0.04, 0.96,
                    f"↑ better: {n_better}\n↓ worse:  {n_worse}\n= tied:  {n_tied}",
                    transform=ax.transAxes, va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

            ax.set_xlabel(f"No-QR {METRIC_LABELS[metric]}@{k} ({RETRIEVER_LABELS[used_retr]})")
            ax.set_ylabel(f"EQR-12 {METRIC_LABELS[metric]}@{k}")
            ax.set_title(f"{model_name} — {METRIC_LABELS[metric]}@{k}")
            ax.legend(fontsize=7)
            ax.grid(linestyle="--", alpha=0.3)

    fig.suptitle("Figure 3: Query-level EQR-12 vs No-QR (dense retriever, @30)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = output_dir / "figure3_query_level.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure 3] saved → {out}")


# ---------------------------------------------------------------------------
# Table 1 – Statistical summary
# ---------------------------------------------------------------------------

def ci95(arr: np.ndarray) -> float:
    """Half-width of 95% CI using t-distribution."""
    n = len(arr)
    if n < 2:
        return float("nan")
    se = arr.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    return float(t_crit * se)


def table1(output_dir: Path):
    rows = []

    k = 30
    corpus = CORPUS_FOR_K[k]

    comparisons = [
        # (label, model_name, root, retriever, method_a, method_b, metric, k)
        ("Qwen EQR-12 vs No-QR (Dense, MAP@30)",
         "Qwen3:8b", QWEN_ROOT, "dense", "none", "eqr_12", "map", 30),
        ("GPT-4o EQR-12 vs No-QR (Dense, MAP@30)",
         "GPT-4o",   GPT_ROOT,  "dense", "none", "eqr_12", "map", 30),
        ("Qwen EQR-12 vs No-QR (Dense, Recall@30)",
         "Qwen3:8b", QWEN_ROOT, "dense", "none", "eqr_12", "recall", 30),
        ("GPT-4o EQR-12 vs No-QR (Dense, Recall@30)",
         "GPT-4o",   GPT_ROOT,  "dense", "none", "eqr_12", "recall", 30),
        ("Qwen EQR-12 vs No-QR (Dense, NDCG@30)",
         "Qwen3:8b", QWEN_ROOT, "dense", "none", "eqr_12", "ndcg", 30),
        ("GPT-4o EQR-12 vs No-QR (Dense, NDCG@30)",
         "GPT-4o",   GPT_ROOT,  "dense", "none", "eqr_12", "ndcg", 30),
        # Sparse
        ("Qwen EQR-12 vs No-QR (Sparse, MAP@30)",
         "Qwen3:8b", QWEN_ROOT, "sparse", "none", "eqr_12", "map", 30),
        ("GPT-4o EQR-12 vs No-QR (Sparse, MAP@30)",
         "GPT-4o",   GPT_ROOT,  "sparse", "none", "eqr_12", "map", 30),
        # Hybrid
        ("Qwen EQR-12 vs No-QR (Hybrid, MAP@30)",
         "Qwen3:8b", QWEN_ROOT, "hybrid", "none", "eqr_12", "map", 30),
        ("GPT-4o EQR-12 vs No-QR (Hybrid, MAP@30)",
         "GPT-4o",   GPT_ROOT,  "hybrid", "none", "eqr_12", "map", 30),
        # Model comparison: Qwen EQR-12 vs GPT EQR-12 (Dense, MAP@30)
        # — handled separately below
    ]

    header = (
        f"{'Comparison':<55} "
        f"{'Model':<12} "
        f"{'Method_A mean':>13} "
        f"{'Method_B mean':>13} "
        f"{'Δ mean':>8} "
        f"{'Std(Δ)':>8} "
        f"{'95% CI':>10} "
        f"{'p-value':>9}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("Table 1: Statistical Summary (paired per-query t-test)")
    print(sep)
    print(header)
    print(sep)

    lines = [sep,
             "Table 1: Statistical Summary (paired per-query t-test)",
             sep, header, sep]

    for (label, model_name, root, retr, meth_a, meth_b, metric, k) in comparisons:
        corpus = CORPUS_FOR_K[k]
        sa = load_scores(root, retr, meth_a, corpus, metric, k)
        sb = load_scores(root, retr, meth_b, corpus, metric, k)
        if sa is None or sb is None:
            row = f"  {label:<53} {'NO DATA':>75}"
            print(row); lines.append(row)
            continue

        arr_a, arr_b = align_scores(sa, sb)
        delta = arr_b - arr_a
        mean_a  = float(np.mean(arr_a))
        mean_b  = float(np.mean(arr_b))
        d_mean  = float(np.mean(delta))
        d_std   = float(np.std(delta, ddof=1))
        d_ci    = ci95(delta)
        t_stat, p_val = stats.ttest_rel(arr_a, arr_b)
        sig     = " *" if p_val < 0.05 else ("  " if p_val >= 0.05 else " ?")

        row = (
            f"  {label:<53} "
            f"{model_name:<12} "
            f"{mean_a:>13.4f} "
            f"{mean_b:>13.4f} "
            f"{d_mean:>+8.4f} "
            f"{d_std:>8.4f} "
            f"[±{d_ci:.4f}]{sig:>2} "
            f"{p_val:>9.4f}"
        )
        print(row); lines.append(row)

    # Cross-model comparison at EQR-12 (Dense, MAP@30 and Recall@30)
    print(sep); lines.append(sep)
    cross_label = "Cross-model: GPT-4o vs Qwen3:8b, EQR-12 (Dense)"
    print(f"  {cross_label}"); lines.append(f"  {cross_label}")
    print(sep); lines.append(sep)

    for metric, k in [("map", 30), ("recall", 30), ("ndcg", 30)]:
        corpus = CORPUS_FOR_K[k]
        sq = load_scores(QWEN_ROOT, "dense", "eqr_12", corpus, metric, k)
        sg = load_scores(GPT_ROOT,  "dense", "eqr_12", corpus, metric, k)
        if sq is None or sg is None:
            row = f"  {'GPT vs Qwen ' + METRIC_LABELS[metric] + '@' + str(k):<53} NO DATA"
            print(row); lines.append(row)
            continue
        arr_q, arr_g = align_scores(sq, sg)
        delta = arr_g - arr_q  # positive = GPT better
        d_mean = float(np.mean(delta))
        d_std  = float(np.std(delta, ddof=1))
        d_ci   = ci95(delta)
        _, p_val = stats.ttest_rel(arr_q, arr_g)
        sig = " *" if p_val < 0.05 else "  "
        mean_q = float(np.mean(arr_q))
        mean_g = float(np.mean(arr_g))
        label = f"GPT vs Qwen {METRIC_LABELS[metric]}@{k} (dense, EQR-12)"
        row = (
            f"  {label:<53} "
            f"{'Qwen/GPT':<12} "
            f"{mean_q:>13.4f} "
            f"{mean_g:>13.4f} "
            f"{d_mean:>+8.4f} "
            f"{d_std:>8.4f} "
            f"[±{d_ci:.4f}]{sig:>2} "
            f"{p_val:>9.4f}"
        )
        print(row); lines.append(row)

    print(sep); lines.append(sep)
    note = "  * p < 0.05 (two-sided paired t-test). Δ = Method_B − Method_A."
    print(note); lines.append(note)
    print(sep); lines.append(sep)

    out = output_dir / "table1_stats.txt"
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Table 1] saved → {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate EQR visualizations.")
    parser.add_argument("--output_dir", default="figures",
                        help="Directory for output figures (default: figures/)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figure1(output_dir)
    figure2(output_dir)
    figure3(output_dir)
    table1(output_dir)

    print(f"\nAll outputs written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
