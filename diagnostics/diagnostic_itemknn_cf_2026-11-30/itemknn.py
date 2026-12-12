"""Background-only ItemKNN collaborative score and the fixed blend (DESIGN.md sections 3-6)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
sys.path.insert(0, str(FINAL))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
import scipy.sparse as sp                                            # noqa: E402

K_NEIGHBOURS = 50
SHRINK = 10.0
ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0)
LQ_RIDGE = 100.0
BUDGET = 20
GUARD = 1e-12


class ItemKNN:
    """Binary like-matrix item-item cosine with significance shrinkage, row-wise top-50 positive neighbours."""

    def __init__(self, ratings: pd.DataFrame, pos_threshold: float, k: int = K_NEIGHBOURS, shrink: float = SHRINK):
        liked = ratings.loc[ratings["rating"] >= pos_threshold, ["userId", "movieId"]].drop_duplicates()
        self.users = np.sort(liked["userId"].unique())
        self.items = np.sort(liked["movieId"].unique())
        self.pos = {int(m): i for i, m in enumerate(self.items)}
        ui = np.searchsorted(self.users, liked["userId"].to_numpy())
        ii = np.searchsorted(self.items, liked["movieId"].to_numpy())
        X = sp.csr_matrix((np.ones(len(liked)), (ui, ii)), shape=(len(self.users), len(self.items)))
        self.n_likes = np.asarray(X.sum(axis=0)).ravel()                       # exact integer counts
        co = (X.T @ X).tocsr()                                                 # n_common, exact integers
        co.setdiag(0.0)
        co.eliminate_zeros()
        co.sort_indices()
        r = np.repeat(np.arange(co.shape[0]), np.diff(co.indptr))
        c = co.indices
        n = co.data
        sim = n / np.sqrt(self.n_likes[r] * self.n_likes[c]) * (n / (n + shrink))
        keep_r, keep_c, keep_v = [], [], []
        for i in range(co.shape[0]):
            a, b = co.indptr[i], co.indptr[i + 1]
            v, j = sim[a:b], c[a:b]
            m = v > 0
            v, j = v[m], j[m]
            if len(v) > k:
                o = np.lexsort((self.items[j], -v))[:k]                       # largest sim; ties -> smaller movieId
                v, j = v[o], j[o]
            keep_r.append(np.full(len(v), i)); keep_c.append(j); keep_v.append(v)
        self.S = sp.csr_matrix((np.concatenate(keep_v), (np.concatenate(keep_r), np.concatenate(keep_c))),
                               shape=co.shape)
        self.S.sort_indices()
        self.n_neighbours = np.diff(self.S.indptr)

    def known(self, movie_ids) -> np.ndarray:
        return np.array([int(m) in self.pos for m in movie_ids], dtype=bool)

    def score(self, history, candidates) -> np.ndarray:
        """cf(c) = sum_{h in history} sim_top(c, h) / |history|; 0 if unknown / no matching neighbour."""
        history, candidates = np.asarray(history), np.asarray(candidates)
        out = np.zeros(len(candidates))
        h = np.array([self.pos[int(m)] for m in history if int(m) in self.pos], dtype=int)
        cidx = np.array([self.pos.get(int(m), -1) for m in candidates])
        ok = cidx >= 0
        if len(h) and ok.any():
            out[ok] = np.asarray(self.S[cidx[ok]][:, h].sum(axis=1)).ravel()
        return out / len(history)

    def fingerprint(self) -> dict:
        return {"users": self.users.tolist(), "items": self.items.tolist(), "S_indptr": self.S.indptr.tolist(),
                "S_indices": self.S.indices.tolist(), "S_data": self.S.data.tolist()}


def ratio(lq_scale: float, cf_scale: float) -> tuple[float, bool]:
    """LQ_scale / CF_scale with the deterministic zero-variance guard (DESIGN.md section 5)."""
    if not np.isfinite(cf_scale) or cf_scale < GUARD or not np.isfinite(lq_scale):
        return 0.0, True
    return float(lq_scale / cf_scale), False


def blend(lq_score, cf, alpha: float, r: float):
    return np.asarray(lq_score) + alpha * r * np.asarray(cf)
