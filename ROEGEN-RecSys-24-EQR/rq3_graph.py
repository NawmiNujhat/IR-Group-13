
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RETRIEVERS = ["dense", "sparse", "hybrid"]
DEFAULT_METRICS = ["map", "ndcg", "recall"]
DISPLAY_METRIC = {
    "map": "MAP",
    "ndcg": "NDCG",
    "recall": "Recall",
    "precision": "Precision",
}


def _load_metric_mean(file_path: Path) -> Optional[float]:
    if not file_path.exists():
        return None
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Evaluator outputs are usually query->score maps.
    if isinstance(data, dict):
        vals = [float(v) for v in data.values()]
        if not vals:
            return None
        return float(np.mean(vals))

    # Fallback for non-standard outputs.
    if isinstance(data, list) and data:
        vals = [float(v) for v in data]
        return float(np.mean(vals))

    return None


def _metric_path(root: Path, retriever: str, method: str, city: str, k: int, metric: str) -> Path:
    return root / retriever / method / f"{city}_{k}" / f"results_{method}" / f"{metric}_at{k}.json"


def collect_model_means(
    root: Path,
    method: str,
    city: str,
    ks: List[int],
    retrievers: List[str],
    metrics: List[str],
) -> Dict[Tuple[int, str, str], Optional[float]]:
    out: Dict[Tuple[int, str, str], Optional[float]] = {}
    for k in ks:
        for metric in metrics:
            for retriever in retrievers:
                path = _metric_path(root, retriever, method, city, k, metric)
                out[(k, metric, retriever)] = _load_metric_mean(path)
    return out


def _as_array(
    collected: Dict[Tuple[int, str, str], Optional[float]],
    k: int,
    metric: str,
    retrievers: List[str],
) -> np.ndarray:
    vals = []
    for r in retrievers:
        v = collected[(k, metric, r)]
        vals.append(np.nan if v is None else v)
    return np.array(vals, dtype=float)


def _check_missing(
    name: str,
    collected: Dict[Tuple[int, str, str], Optional[float]],
    ks: List[int],
    metrics: List[str],
    retrievers: List[str],
) -> List[str]:
    missing = []
    for k in ks:
        for metric in metrics:
            for retriever in retrievers:
                if collected[(k, metric, retriever)] is None:
                    missing.append(f"{name}: k={k}, metric={metric}, retriever={retriever}")
    return missing


def plot_backend(
    gpt_data: Dict[Tuple[int, str, str], Optional[float]],
    qwen_data: Optional[Dict[Tuple[int, str, str], Optional[float]]],
    ks: List[int],
    metrics: List[str],
    retrievers: List[str],
    output_path: Path,
    title: str,
) -> None:
    n_rows = len(ks)
    n_cols = len(metrics)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.4 * n_rows), squeeze=False)

    x = np.arange(len(retrievers))
    for i, k in enumerate(ks):
        for j, metric in enumerate(metrics):
            ax = axes[i][j]
            gpt_vals = _as_array(gpt_data, k, metric, retrievers)

            if qwen_data is None:
                ax.bar(x, gpt_vals, color="#1f77b4", alpha=0.85, label="GPT-4o")
                for xi, yi in zip(x, gpt_vals):
                    if not np.isnan(yi):
                        ax.text(xi, yi, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)
            else:
                qwen_vals = _as_array(qwen_data, k, metric, retrievers)
                width = 0.36
                ax.bar(x - width / 2, gpt_vals, width=width, color="#1f77b4", alpha=0.85, label="GPT-4o")
                ax.bar(x + width / 2, qwen_vals, width=width, color="#d62728", alpha=0.85, label="Qwen3:8B")
                for xi, yi in zip(x - width / 2, gpt_vals):
                    if not np.isnan(yi):
                        ax.text(xi, yi, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)
                for xi, yi in zip(x + width / 2, qwen_vals):
                    if not np.isnan(yi):
                        ax.text(xi, yi, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)

            metric_name = DISPLAY_METRIC.get(metric, metric.upper())
            ax.set_title(f"{metric_name}@{k}", fontsize=11, weight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([r.capitalize() for r in retrievers])
            ax.set_ylabel(f"{metric_name}@{k}")
            ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))

    fig.suptitle(title, fontsize=13, weight="bold", y=1.07)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create RQ3 plots from evaluator outputs.")
    parser.add_argument("--gpt-root", required=True, help="Root folder of GPT outputs.")
    parser.add_argument("--qwen-root", default=None, help="Optional root folder of Qwen outputs.")
    parser.add_argument("--method", default="eqr_12", help="Method folder name, e.g., eqr_12.")
    parser.add_argument("--city", default="cities", help="City/domain folder suffix, e.g., cities.")
    parser.add_argument("--ks", nargs="+", type=int, default=[10, 30], help="Cutoffs to plot.")
    parser.add_argument("--retrievers", nargs="+", default=DEFAULT_RETRIEVERS, help="Retriever folders.")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS, help="Metrics to plot.")
    parser.add_argument(
        "--output",
        default="figures/rq3_backend_comparison.png",
        help="Output image path.",
    )
    parser.add_argument(
        "--title",
        default="RQ3: Backend Effect Under EQR-12 Across Retrieval Architectures",
        help="Figure title.",
    )

    args = parser.parse_args()

    gpt_root = Path(args.gpt_root)
    qwen_root = Path(args.qwen_root) if args.qwen_root else None

    gpt_data = collect_model_means(
        root=gpt_root,
        method=args.method,
        city=args.city,
        ks=args.ks,
        retrievers=args.retrievers,
        metrics=args.metrics,
    )

    qwen_data = None
    if qwen_root is not None:
        qwen_data = collect_model_means(
            root=qwen_root,
            method=args.method,
            city=args.city,
            ks=args.ks,
            retrievers=args.retrievers,
            metrics=args.metrics,
        )

    missing = _check_missing("GPT", gpt_data, args.ks, args.metrics, args.retrievers)
    if qwen_data is not None:
        missing.extend(_check_missing("Qwen", qwen_data, args.ks, args.metrics, args.retrievers))

    if missing:
        print("Missing entries detected. These points will appear empty in the figure:")
        for m in missing:
            print(f"  - {m}")

    plot_backend(
        gpt_data=gpt_data,
        qwen_data=qwen_data,
        ks=args.ks,
        metrics=args.metrics,
        retrievers=args.retrievers,
        output_path=Path(args.output),
        title=args.title,
    )

    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
