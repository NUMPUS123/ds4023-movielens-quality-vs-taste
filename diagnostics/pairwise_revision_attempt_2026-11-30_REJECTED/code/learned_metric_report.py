"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

learned_metric_report.py — 对 learned_metric 做显著性/稳定性复查。

对比 learned_metric(A) vs hybrid、vs mean_rating，输出：
  1. 每个 seed 的均值 AUC（看是否稳定跨 seed）
  2. paired_user_comparison（用户级 t 区间 + bootstrap + 胜负计数）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import load_movielens, make_split
from evaluate import roc_auc, paired_user_comparison
from fit_hybrid import fit_hybrid as _fit_hybrid_coef, score_user as _score_hybrid
from learned_metric import (fit_metric, score_metric, score_euclidean, score_mean)

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    coef_hyb, _ = _fit_hybrid_coef(splits[0], "euclidean", legacy=True)
    w, beta, bias = fit_metric(splits[0], legacy=True)

    rows = []
    for sd in SEEDS:
        split = splits[sd]
        for b in BUDGETS:
            for uid in split.matched_users(role="validation"):
                u = split.users[uid]
                labels = u.test_labels
                rows.append(dict(seed=sd, userId=uid, budget=b, label="learned_metric",
                                 auc=roc_auc(labels, score_metric(split, uid, b, w, beta, bias))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="hybrid",
                                 auc=roc_auc(labels, _score_hybrid(split, uid, b, coef_hyb, "euclidean"))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="mean_rating",
                                 auc=roc_auc(labels, score_mean(split, uid, b))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="euclidean",
                                 auc=roc_auc(labels, score_euclidean(split, uid, b))))
    df = pd.DataFrame(rows)

    print("== 每个 seed 的均值 AUC（learned_metric vs hybrid）==")
    pivot = (df.groupby(["label", "budget", "seed"])["auc"].mean()
               .reset_index().pivot_table(index=["budget", "seed"], columns="label", values="auc"))
    print(pivot[["euclidean", "mean_rating", "hybrid", "learned_metric"]].round(4).to_string())
    print()

    print("== 配对比较（用户级，先 seed 内平均再跨用户）==")
    for b in BUDGETS:
        for a, bb in [("learned_metric", "hybrid"), ("learned_metric", "mean_rating")]:
            r = paired_user_comparison(df, a, bb, budget=b)
            print(f"L{b}  {a} vs {bb}:  mean_diff={r['mean_diff']:+.4f}  "
                  f"sd={r['sd']:.4f}  se={r['se']:.4f}  "
                  f"95%CI_t=({r['ci_t'][0]:+.4f},{r['ci_t'][1]:+.4f})  "
                  f"95%CI_boot=({r['ci_boot'][0]:+.4f},{r['ci_boot'][1]:+.4f})  "
                  f"win/lose={r['a_better']}/{r['b_better']}")
        print()


if __name__ == "__main__":
    main()
