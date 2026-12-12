"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

K-means prototype models + global hybrid.

Replace the single centroid mu in euclidean with k=1,2,3 K-means cluster
centres of each user's liked movies (8-D features); score = -min_j ||x - c_j||^2.
Then learn the global hybrid  score = alpha*d + beta*mean_rating + bias  on
background users' raw ratings (leak-safe: no validation/test rating is used).

k=1 reproduces the euclidean model exactly (centroid = mean), so it is the
sanity-check anchor; k=2,3 let the model express multimodal taste via multiple
prototypes (min-distance -> nearest prototype).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import load_movielens, make_split
from evaluate import roc_auc, summarize

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
KS = (1, 2, 3)


def kmeans_centers(X, k: int, seed: int = 0) -> np.ndarray:
    """Cluster centres of X; k=1 returns the mean. Caps k at n_samples."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    k = min(k, n)
    if k == 1:
        return X.mean(axis=0, keepdims=True)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed, algorithm="lloyd").fit(X)
    return km.cluster_centers_


def min_sq_dist(X, centers: np.ndarray) -> np.ndarray:
    """min over centres of ||x - c||^2  ->  shape (m,)."""
    diff = X[:, None, :] - centers[None, :, :]
    return (diff ** 2).sum(-1).min(axis=1)


def fit_hybrid(split, k: int) -> np.ndarray:
    """Regress background users' raw ratings on (min_sq_dist, mean_rating, 1)."""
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
        centers = kmeans_centers(X_full[[movie_index[m] for m in pos]], k)
        for _, r in grp.iterrows():
            mid = r["movieId"]
            if mid not in movie_index:
                continue
            x = X_full[movie_index[mid]]
            d = float(min_sq_dist(x[None, :], centers)[0])
            rows.append((d, float(x[7]), float(r["rating"])))
    A = np.array(rows)
    Xm = np.column_stack([A[:, 0], A[:, 1], np.ones(len(A))])
    y = A[:, 2]
    coef, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    return coef


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    rows = []
    # mean_rating reference (once)
    for s in SEEDS:
        for uid in splits[s].matched_users(role="validation"):
            u = splits[s].users[uid]
            for b in BUDGETS:
                rows.append(dict(seed=s, userId=uid, budget=b, label="mean_rating",
                                 auc=roc_auc(u.test_labels, splits[s].X(u.test_movie_ids)[:, 7])))

    for k in KS:
        coef = fit_hybrid(splits[0], k)
        alpha, beta, bias = coef
        print(f"[k={k}] alpha={alpha:+.4f}  beta={beta:+.4f}  bias={bias:+.4f}  "
              f"(beta/alpha = {beta/alpha:+.3f})")
        for s in SEEDS:
            users = splits[s].matched_users(role="validation")
            for b in BUDGETS:
                for uid in users:
                    u = splits[s].users[uid]
                    Xp = splits[s].X(u.history(b))
                    Xt = splits[s].X(u.test_movie_ids)
                    centers = kmeans_centers(Xp, k)
                    d = min_sq_dist(Xt, centers)
                    rows.append(dict(seed=s, userId=uid, budget=b,
                                     label=f"kmeans{k}",
                                     auc=roc_auc(u.test_labels, -d)))
                    rows.append(dict(seed=s, userId=uid, budget=b,
                                     label=f"hybrid_kmeans{k}",
                                     auc=roc_auc(u.test_labels, alpha * d + beta * Xt[:, 7] + bias)))

    df = pd.DataFrame(rows)
    summ = summarize(df)
    print(f"\nmatched validation users: {df['userId'].nunique()}\n")
    for b in BUDGETS:
        sub = summ[summ["budget"] == b].sort_values("mean", ascending=False)
        print(f"=== L{b} (user-level mean AUC) ===")
        print(sub[["label", "mean", "median"]].to_string(index=False,
              formatters={"mean": "{:.4f}".format, "median": "{:.4f}".format}))


if __name__ == "__main__":
    main()
