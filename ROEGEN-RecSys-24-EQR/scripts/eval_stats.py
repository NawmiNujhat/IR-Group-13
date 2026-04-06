#!/usr/bin/env python
"""Compute per-query aggregate stats and paired significance from evaluator JSON files.

Usage examples:
  python scripts/eval_stats.py \
    --system eqr12=output/Traveldest/dense/eqr_12/cities_30/results_eqr_12 \
    --system none=output/Traveldest/dense/none/cities_30/results_none \
    --metrics precision recall map ndcg \
    --ks 10 30 \
    --compare eqr12:none
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


@dataclass
class MetricSummary:
    n: int
    mean: float
    std: float
    var: float
    ci_low: float
    ci_high: float


def parse_system_specs(specs: List[str]) -> Dict[str, str]:
    systems: Dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --system spec '{spec}'. Use NAME=PATH.")
        name, path = spec.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --system spec '{spec}'. Use NAME=PATH.")
        if name in systems:
            raise ValueError(f"Duplicate system name '{name}'.")
        systems[name] = path
    return systems


def read_metric_file(results_dir: str, metric: str, k: int) -> Dict[str, float]:
    fpath = os.path.join(results_dir, f"{metric}_at{k}.json")
    if not os.path.exists(fpath):
        return {}
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Evaluator outputs are expected to be {query: float}.
    return {str(q): float(v) for q, v in data.items()}


def summarize(values: np.ndarray, alpha: float = 0.05) -> MetricSummary:
    n = int(values.size)
    if n == 0:
        return MetricSummary(0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    mean = float(np.mean(values))
    if n == 1:
        return MetricSummary(1, mean, 0.0, 0.0, mean, mean)

    std = float(np.std(values, ddof=1))
    var = float(std**2)
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    margin = t_crit * se
    return MetricSummary(n, mean, std, var, mean - margin, mean + margin)


def paired_test(a: Dict[str, float], b: Dict[str, float], alpha: float = 0.05) -> Dict[str, float]:
    shared = sorted(set(a).intersection(b))
    if len(shared) < 2:
        return {
            "n": len(shared),
            "mean_diff": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }

    a_vals = np.array([a[q] for q in shared], dtype=float)
    b_vals = np.array([b[q] for q in shared], dtype=float)
    diff = a_vals - b_vals

    t_stat, p_value = stats.ttest_rel(a_vals, b_vals)
    dsum = summarize(diff, alpha=alpha)

    return {
        "n": len(shared),
        "mean_diff": float(np.mean(diff)),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "ci_low": dsum.ci_low,
        "ci_high": dsum.ci_high,
    }


def fmt(x: float, ndigits: int = 4) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "nan"
    return f"{x:.{ndigits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate IR eval JSONs with variance, CI, and paired t-tests.")
    parser.add_argument(
        "--system",
        action="append",
        required=True,
        help="System spec NAME=RESULTS_DIR. Repeat for multiple systems.",
    )
    parser.add_argument("--metrics", nargs="+", default=["precision", "recall", "map", "ndcg"])
    parser.add_argument("--ks", nargs="+", type=int, default=[10, 30])
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Paired comparison A:B (mean(A-B), paired t-test). Repeat as needed.",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level for CIs.")

    args = parser.parse_args()
    systems = parse_system_specs(args.system)

    cache: Dict[Tuple[str, str, int], Dict[str, float]] = {}

    print("\n=== Aggregate Statistics (Across Queries) ===")
    print("system\tmetric@k\tn\tmean\tstd\tvar\tci95_low\tci95_high")

    for sname, sdir in systems.items():
        for metric in args.metrics:
            for k in args.ks:
                data = read_metric_file(sdir, metric, k)
                cache[(sname, metric, k)] = data
                vals = np.array(list(data.values()), dtype=float)
                sm = summarize(vals, alpha=args.alpha)
                print(
                    f"{sname}\t{metric}@{k}\t{sm.n}\t{fmt(sm.mean)}\t{fmt(sm.std)}\t{fmt(sm.var)}\t{fmt(sm.ci_low)}\t{fmt(sm.ci_high)}"
                )

    if args.compare:
        print("\n=== Paired Significance Checks ===")
        print("comparison\tmetric@k\tn_shared\tmean_diff\tt_stat\tp_value\tci95_low\tci95_high")

        for spec in args.compare:
            if ":" not in spec:
                raise ValueError(f"Invalid --compare spec '{spec}'. Use A:B")
            a_name, b_name = [x.strip() for x in spec.split(":", 1)]
            if a_name not in systems or b_name not in systems:
                raise ValueError(f"Unknown system in compare '{spec}'. Available: {', '.join(systems)}")

            for metric in args.metrics:
                for k in args.ks:
                    a = cache[(a_name, metric, k)]
                    b = cache[(b_name, metric, k)]
                    pt = paired_test(a, b, alpha=args.alpha)
                    print(
                        f"{a_name}-{b_name}\t{metric}@{k}\t{pt['n']}\t{fmt(pt['mean_diff'])}\t{fmt(pt['t_stat'])}\t{fmt(pt['p_value'])}\t{fmt(pt['ci_low'])}\t{fmt(pt['ci_high'])}"
                    )


if __name__ == "__main__":
    main()
