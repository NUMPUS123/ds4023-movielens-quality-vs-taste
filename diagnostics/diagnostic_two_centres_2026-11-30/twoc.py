"""Two-centre preference models (DESIGN.md sections 3-5). Original modules are imported read-only."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
sys.path.insert(0, str(FINAL))

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from sklearn.cluster import KMeans                                    # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from background_training import (D2_COLS, MEAN_RATING_INDEX, TrainingConfig, background_folds,  # noqa: E402
                                 build_supervision, oof_feature_sets, support_query)
from training import fit_coefficients                                 # noqa: E402

BUDGET = 20
GRID = (0.0, 10.0, 100.0, 1000.0)
KMEANS = dict(n_clusters=2, init="k-means++", n_init=10, max_iter=300, tol=1e-4, algorithm="lloyd",
              random_state=0, copy_x=True)
IMBALANCED_MAX = 3                     # smaller cluster <= 3 of 20 -> "highly imbalanced"


def centres(S: np.ndarray, k: int = 2):
    """(centres in tie-break order, sizes, fallback flag). k=1 -> the original centroid.

    Centre = mean of the Support rows carrying each K-means label. Order: larger cluster first,
    equal sizes -> lexicographic on the centre coordinates."""
    S = np.asarray(S, dtype=np.float64)
    if k == 1 or len(np.unique(S, axis=0)) < 2:
        return S.mean(axis=0)[None, :], np.array([len(S)]), k != 1
    with threadpool_limits(1):
        lab = KMeans(**KMEANS).fit(S).labels_
    C = np.stack([S[lab == j].mean(axis=0) for j in range(2)])
    n = np.array([(lab == j).sum() for j in range(2)])
    order = sorted(range(2), key=lambda j: (-n[j], *C[j]))
    return C[order], n[order], False


def assign(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Index of the nearest centre by squared Euclidean distance; exact ties -> first centre."""
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d, axis=1)


def sq_dev(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(x_j - c*(x)_j)^2 for every candidate (rows) and feature (columns)."""
    X = np.asarray(X, dtype=np.float64)
    return (X - C[assign(X, C)]) ** 2


class TwoCentre:
    """kind in {"euclidean", "hybrid", "learned_quadratic"}; coef as in the original models."""

    def __init__(self, kind: str, coef=None, k: int = 2):
        self.kind, self.coef, self.k = kind, None if coef is None else np.asarray(coef, float), k

    def fit(self, X_hist):
        self.C_, self.sizes_, self.fallback_ = centres(X_hist, self.k)
        return self

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)
        d2 = (X - self.C_[assign(X, self.C_)]) ** 2
        if self.kind == "euclidean":
            return -np.sum(d2, axis=1)
        if self.kind == "hybrid":
            alpha, beta, bias = self.coef
            return alpha * np.sum(d2, axis=1) + beta * X[:, MEAN_RATING_INDEX] + bias
        w, beta, bias = self.coef[:-2], self.coef[-2], self.coef[-1]
        return -(d2 @ w) + beta * X[:, MEAN_RATING_INDEX] + bias


def training_rows(movies, split, k: int = 2, tcfg: TrainingConfig = TrainingConfig(), oof=None):
    """Original B20 rows with d2 replaced by deviations from the nearest of k Support centres.

    Returns (rows, log, cluster_info). Membership, order, targets, q, fold, covered unchanged."""
    oof = oof if oof is not None else oof_feature_sets(movies, split, tcfg)
    base, log = build_supervision(movies, split, BUDGET, tcfg, oof=oof)
    folds = background_folds(split, tcfg)
    bg = split.background_ratings
    rows = base.copy()
    info = []
    for uid, idx in base.groupby("userId", sort=False).groups.items():
        uid = int(uid)
        sup, qry = support_query(bg[bg.userId == uid], uid, BUDGET, split.config, tcfg)
        assert not set(sup) & set(qry)
        assert np.array_equal(base.loc[idx, "movieId"].to_numpy(), qry)
        F = oof[folds[uid]]["features"]
        S, Xq = F.loc[sup].to_numpy(), F.loc[qry].to_numpy()
        C, n, fb = centres(S, k)
        rows.loc[idx, D2_COLS] = sq_dev(Xq, C)
        a = assign(Xq, C)
        info.append({"userId": uid, "fold": folds[uid], "n_distinct_support": len(np.unique(S, axis=0)),
                     "n_centres": len(C), "fallback": fb, "size_1": int(n[0]), "size_2": int(n[1]) if len(n) > 1 else 0,
                     "centre_distance": float(np.sqrt(((C[0] - C[1]) ** 2).sum())) if len(C) > 1 else 0.0,
                     "n_query": len(qry), "query_share_centre_1": float((a == 0).mean()),
                     "centres": C.tolist()})
    keep = ["userId", "fold", "movieId", "rating", "label", "q", "covered"]
    assert rows[keep].equals(base[keep])
    return rows, log, pd.DataFrame(info)


def train(rows):
    """{"hybrid": coef (λ=0), λ: LQ coef for λ in GRID} with the original solver."""
    out = {"hybrid": fit_coefficients(rows, "hybrid", "full8", ridge=0.0)}
    out.update({lam: fit_coefficients(rows, "learned_quadratic", "full8", ridge=lam) for lam in GRID})
    return out


def cluster_record(C, n, fb, X_cand):
    a = assign(np.asarray(X_cand, float), C)
    small = int(n.min()) if len(n) > 1 else 0
    return {"n_centres": len(C), "fallback": fb, "size_1": int(n[0]), "size_2": int(n[1]) if len(n) > 1 else 0,
            "smaller": small, "singleton": len(n) > 1 and small == 1,
            "highly_imbalanced": len(n) > 1 and small <= IMBALANCED_MAX,
            "centre_distance": float(np.sqrt(((C[0] - C[1]) ** 2).sum())) if len(C) > 1 else 0.0,
            "n_candidates": len(a), "candidate_share_centre_1": float((a == 0).mean())}
