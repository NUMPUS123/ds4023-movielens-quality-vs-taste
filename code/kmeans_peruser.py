"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

Per-user K-means prototype selection + global hybrid.

For each user, choose k in {1,2,3} individually (NOT one global k), then apply
the global hybrid  score = alpha*d + beta*mean_rating + bias.

Two selection rules, clearly separated:
  * oracle   - pick the k that maximises that user's own TEST AUC (upper bound,
               leaks test labels; only for measuring the ceiling).
  * silhouette - pick k by the silhouette score of the K-means clustering on the
               user's liked movies (training-only, leak-safe; the honest rule).

The global hybrid coefficients are the k=1 background fit (alpha,beta,bias),
reused for every user; d is each user's min-squared-distance under THEIR k.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import load_movielens, make_split
from evaluate import roc_auc, summarize
from kmeans_hybrid import fit_hybrid, kmeans_centers, min_sq_dist

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
KS = (1, 2, 3)


def select_k_silhouette(X, seed: int = 0) -> int:
    """Leak-safe k: highest silhouette among k=2,3 (k=1 has no silhouette -> 0)."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    best_k, best_s = 1, 0.0
    for k in KS:
        if k < 2 or k >= n:
            continue
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed,
                        algorithm="lloyd").fit_predict(X)
        s = float(silhouette_score(X, labels))
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}
    alpha, beta, bias = fit_hybrid(splits[0], 1)  # global hybrid (k=1 fit)

    users = splits[0].matched_users(role="validation")
    print(f"matched validation users: {len(users)}\n")
    print(f"global hybrid coefficients (k=1 fit): alpha={alpha:+.4f} "
          f"beta={beta:+.4f} bias={bias:+.4f}\n")

    for b in BUDGETS:
        # per (uid, k): list of per-seed AUC
        auc_dist = {uid: {k: [] for k in KS} for uid in users}
        auc_hyb = {uid: {k: [] for k in KS} for uid in users}
        sil_k = {}   # uid -> silhouette-selected k (seed-0 history)
        for s in SEEDS:
            sp = splits[s]
            for uid in users:
                u = sp.users[uid]
                Xp = sp.X(u.history(b))
                Xt = sp.X(u.test_movie_ids)
                yt = u.test_labels
                if s == 0:
                    sil_k[uid] = select_k_silhouette(Xp)
                for k in KS:
                    centers = kmeans_centers(Xp, k)
                    d = min_sq_dist(Xt, centers)
                    auc_dist[uid][k].append(roc_auc(yt, -d))
                    auc_hyb[uid][k].append(roc_auc(yt, alpha * d + beta * Xt[:, 7] + bias))

        # aggregate: seed-averaged per (uid,k)
        dist_mean = {k: np.mean([np.mean(auc_dist[u][k]) for u in users]) for k in KS}
        hyb_mean = {k: np.mean([np.mean(auc_hyb[u][k]) for u in users]) for k in KS}

        # oracle: pick best k per user by seed-averaged distance AUC
        oracle_auc = []
        oracle_hyb = []
        for u in users:
            best_k = max(KS, key=lambda k: np.mean(auc_dist[u][k]))
            oracle_auc.append(np.mean(auc_dist[u][best_k]))
            oracle_hyb.append(np.mean(auc_hyb[u][best_k]))

        # honest: silhouette-selected k
        sil_auc = [np.mean(auc_dist[u][sil_k[u]]) for u in users]
        sil_hyb = [np.mean(auc_hyb[u][sil_k[u]]) for u in users]

        from collections import Counter
        print(f"=== L{b} (user-level mean AUC) ===")
        print("  distance-only:")
        print(f"    fixed k=1        : {dist_mean[1]:.4f}")
        print(f"    fixed k=2        : {dist_mean[2]:.4f}")
        print(f"    fixed k=3        : {dist_mean[3]:.4f}")
        print(f"    oracle best-k    : {np.mean(oracle_auc):.4f}   (selected counts {dict(Counter(max(KS, key=lambda k: np.mean(auc_dist[u][k])) for u in users))})")
        print(f"    silhouette best-k: {np.mean(sil_auc):.4f}   (selected counts {dict(Counter(sil_k[u] for u in users))})")
        print("  global hybrid (k=1 coefs):")
        print(f"    fixed k=1        : {hyb_mean[1]:.4f}")
        print(f"    fixed k=2        : {hyb_mean[2]:.4f}")
        print(f"    fixed k=3        : {hyb_mean[3]:.4f}")
        print(f"    oracle best-k    : {np.mean(oracle_hyb):.4f}")
        print(f"    silhouette best-k: {np.mean(sil_hyb):.4f}")
        print()


if __name__ == "__main__":
    main()
