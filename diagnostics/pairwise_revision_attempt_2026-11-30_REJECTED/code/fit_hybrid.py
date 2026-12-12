"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

Learn a global hybrid scoring function  score = alpha*distance + beta*mean_rating + bias
by regressing on BACKGROUND users' raw ratings, then evaluate on the 50 matched
validation users (leak-safe: no validation/test rating is used to fit).

Distance: euclidean, d = ||x - mu||^2

Note: for ranking/AUC the bias (and any overall scale) is irrelevant - only the
ratio beta/alpha matters.  alpha -> 0  means the learned model collapses to
pure mean_rating.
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


def per_user_distances(split, movie_ids, kind):
    """Distance of each movie to the background user's own liked centroid."""
    Xp = split.X(movie_ids)
    if kind == "euclidean":
        return np.sum((Xp - Xp.mean(axis=0)) ** 2, axis=1)
    raise ValueError("only euclidean distance is supported")


def fit_hybrid(split, kind: str, legacy: bool = False) -> tuple[np.ndarray, str]:
    """Regress background users' raw ratings on (distance, mean_rating, 1).

    LEGACY / EXPLORATORY (in-sample): refuses to run unless legacy=True.
    Official coefficients: training.train_official.
    """
    if not legacy:
        raise RuntimeError("fit_hybrid is a legacy in-sample trainer (centroid contains the scored positives; movie features contain the target rating). Use training.train_official for official coefficients, or pass legacy=True to reproduce the 11-18/11-19 exploration.")
    cfg = split.config
    bg = split.background_ratings
    feats = split.features
    X_full = feats.to_numpy()
    movie_index = {mid: i for i, mid in enumerate(feats.index)}
    rows = []
    for uid in split.background_users:
        grp = bg[bg["userId"] == uid]
        pos = grp[grp["rating"] >= cfg.pos_threshold]["movieId"].to_numpy()
        if len(pos) < 2:
            continue
        if kind == "euclidean":
            mu = X_full[[movie_index[m] for m in pos]].mean(axis=0)
            for _, r in grp.iterrows():
                mid = r["movieId"]
                if mid not in movie_index:
                    continue
                x = X_full[movie_index[mid]]
                d = float(np.sum((x - mu) ** 2))
                rows.append((d, float(x[7]), float(r["rating"])))
        else:
            raise ValueError("only euclidean distance is supported")
    A = np.array(rows)
    X = np.column_stack([A[:, 0], A[:, 1], np.ones(len(A))])
    y = A[:, 2]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, kind


def score_user(split, uid, budget, coef, kind):
    u = split.users[uid]
    Xp = split.X(u.history(budget))
    Xt = split.X(u.test_movie_ids)
    if kind == "euclidean":
        d = np.sum((Xt - Xp.mean(axis=0)) ** 2, axis=1)
    else:
        raise ValueError("only euclidean distance is supported")
    mean = Xt[:, 7]
    alpha, beta, bias = coef
    return alpha * d + beta * mean + bias


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    rows = []
    coefs = {}
    for kind in ("euclidean",):
        coef, _ = fit_hybrid(splits[0], kind, legacy=True)
        coefs[kind] = coef
        alpha, beta, bias = coef
        print(f"[{kind}] alpha={alpha:+.4f}  beta={beta:+.4f}  bias={bias:+.4f}  "
              f"(beta/alpha = {beta/alpha:+.3f})")
        for s in SEEDS:
            users = splits[s].matched_users(role="validation")
            for b in BUDGETS:
                for uid in users:
                    u = splits[s].users[uid]
                    sc = score_user(splits[s], uid, b, coef, kind)
                    rows.append(dict(seed=s, userId=uid, budget=b,
                                     label=f"hybrid_{kind}",
                                     auc=roc_auc(u.test_labels, sc)))
                    # reference: pure mean_rating
                    rows.append(dict(seed=s, userId=uid, budget=b,
                                     label="mean_rating",
                                     auc=roc_auc(u.test_labels, splits[s].X(u.test_movie_ids)[:, 7])))

    df = pd.DataFrame(rows)
    summ = summarize(df)
    print(f"\nmatched validation users: {df['userId'].nunique()}\n")
    for b in BUDGETS:
        sub = summ[summ["budget"] == b].sort_values("mean", ascending=False)
        print(f"=== L{b} ===")
        print(sub[["label", "mean", "median"]].to_string(index=False,
              formatters={"mean": "{:.4f}".format, "median": "{:.4f}".format}))


if __name__ == "__main__":
    main()
