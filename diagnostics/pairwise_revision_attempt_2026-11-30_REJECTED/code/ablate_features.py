"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

Feature ablation: drop popularity (idx 6) and mean_rating (idx 7) from the
distance models, then re-measure AUC on the 50 matched validation users.

Answers the P0 question: how much of the personalised models' AUC comes from
the two global, background-derived signals vs the 6 content features
(5 genre flags + release_year)?
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import load_movielens, make_split
from evaluate import roc_auc, summarize
from models import make_model

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
KEEP = slice(0, 6)  # columns 0..5 = 5 genre flags + release_year (drop 6, 7)

MODELS = {
    "euclidean": lambda: make_model("euclidean"),
    "mahalanobis": lambda: make_model("mahalanobis"),
}


def run(split, users, budget: int) -> list[dict]:
    rows = []
    for uid in users:
        u = split.users[uid]
        Xp = split.X(u.history(budget))        # (n, 8)
        Xt = split.X(u.test_movie_ids)         # (m, 8)
        yt = u.test_labels
        for label, factory in MODELS.items():
            rows.append(dict(seed=split.seed, userId=uid, budget=budget,
                             label=f"full8_{label}",
                             auc=roc_auc(yt, factory().fit(Xp).score(Xt))))
            rows.append(dict(seed=split.seed, userId=uid, budget=budget,
                             label=f"reduce6_{label}",
                             auc=roc_auc(yt, factory().fit(Xp[:, KEEP]).score(Xt[:, KEEP]))))
        rows.append(dict(seed=split.seed, userId=uid, budget=budget,
                         label="mean_rating", auc=roc_auc(yt, Xt[:, 7])))
    return rows


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    rows = []
    for s in SEEDS:
        users = splits[s].matched_users(role="validation")
        for b in BUDGETS:
            rows += run(splits[s], users, b)
    df = pd.DataFrame(rows)
    summ = summarize(df)  # columns: label, budget, mean, median, sd, n_users, se

    print(f"matched validation users: {df['userId'].nunique()}\n")
    for b in BUDGETS:
        sub = summ[summ["budget"] == b].set_index("label")["mean"]
        print(f"=== L{b} (user-level mean AUC) ===")
        print(f"  {'model':28s} {'full8':>8s} {'drop pop+mean':>13s} {'delta':>8s}")
        for label, _ in MODELS.items():
            full = sub[f"full8_{label}"]
            red = sub[f"reduce6_{label}"]
            print(f"  {label:28s} {full:8.4f} {red:13.4f} {red-full:+8.4f}")
        print(f"  {'(mean_rating ref)':28s} {sub['mean_rating']:8.4f}")
        print()


if __name__ == "__main__":
    main()
