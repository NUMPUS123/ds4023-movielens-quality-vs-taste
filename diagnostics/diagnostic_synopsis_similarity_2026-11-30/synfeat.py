"""Synopsis profile / similarity feature, augmented Learned Quadratic model and its training
(DESIGN.md sections 3-4). Imports the final project's modules read-only; run with python -B."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
sys.path.insert(0, str(FINAL))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from background_training import (D2_COLS, TrainingConfig, background_folds, build_supervision,  # noqa: E402
                                 oof_feature_sets, support_query)
from official_models import LearnedQuadraticModel  # noqa: E402

BUDGET = 20
GRID = (0.0, 10.0, 100.0, 1000.0)


class Embeddings:
    def __init__(self, movie_ids, emb):
        self.index = {int(m): i for i, m in enumerate(movie_ids)}
        self.E = np.asarray(emb, dtype=np.float64)

    @classmethod
    def load(cls, path=HERE / "embeddings" / "movie_embeddings.npz"):
        z = np.load(path)
        return cls(z["movieId"], z["emb"])

    def has(self, mid) -> bool:
        return int(mid) in self.index

    def profile(self, hist_ids):
        """(unit profile vector or None, number of history movies with text)."""
        rows = [self.index[int(m)] for m in hist_ids if int(m) in self.index]
        if not rows:
            return None, 0
        v = self.E[rows].mean(axis=0)
        n = np.linalg.norm(v)
        return (None, len(rows)) if n == 0 else (v / n, len(rows))

    def sim(self, profile, cand_ids):
        """cosine(profile, e_i); 0 if the profile is unusable or candidate i has no text."""
        out = np.zeros(len(cand_ids))
        if profile is None:
            return out
        for k, m in enumerate(cand_ids):
            j = self.index.get(int(m))
            if j is not None:
                out[k] = float(self.E[j] @ profile)
        return out


class AugmentedLQ:
    """s = -sum_j w_j (x_j - mu_j)^2 + beta q + eta sim + b ; coef layout [w1..w8, beta, eta, b].
    The LQ part is the unchanged official LearnedQuadraticModel."""

    name = "learned_quadratic_full8_plus_synopsis"

    def __init__(self, coef, emb: Embeddings):
        c = np.asarray(coef, dtype=float)
        assert c.shape == (11,)
        self.eta = float(c[9])
        self.base = LearnedQuadraticModel(np.r_[c[:9], c[10]], "full8")
        self.emb = emb

    def fit(self, X_hist, hist_ids):
        self.base.fit(X_hist)
        self.profile_, self.n_profile_text_ = self.emb.profile(hist_ids)
        return self

    def score(self, X_items, item_ids):
        self.sim_ = self.emb.sim(self.profile_, item_ids)
        return self.base.score(X_items) + self.eta * self.sim_


def training_rows(movies, split, emb: Embeddings, tcfg=TrainingConfig(), budget=BUDGET):
    """Original background Query rows (unchanged) + a sim column from each user's Support profile."""
    rows, log = build_supervision(movies, split, budget, tcfg, oof=oof_feature_sets(movies, split, tcfg))
    bg = split.background_ratings
    sims = np.zeros(len(rows))
    info = []
    for uid, idx in rows.groupby("userId", sort=False).groups.items():
        sup, qry = support_query(bg[bg.userId == uid], int(uid), budget, split.config, tcfg)
        q_ids = rows.loc[idx, "movieId"].to_numpy()
        assert set(q_ids) == set(qry) and not set(sup) & set(qry)          # Support / Query disjoint
        p, n_txt = emb.profile(sup)
        sims[rows.index.get_indexer(idx)] = emb.sim(p, q_ids)
        info.append({"userId": int(uid), "profile_usable": p is not None, "n_support_with_text": n_txt,
                     "n_query": len(q_ids), "n_query_with_text": int(sum(emb.has(m) for m in q_ids))})
    rows = rows.assign(sim=sims)
    return rows, log, pd.DataFrame(info)


def design(rows, with_sim=True):
    D2 = rows[D2_COLS].to_numpy()
    cols = [-D2, rows[["q"]].to_numpy()]
    if with_sim:
        cols.append(rows[["sim"]].to_numpy())
    cols.append(np.ones((len(rows), 1)))
    return np.hstack(cols)


def fit_ridge(X, y, lam):
    """Original solver: solve(X'X + lam P, X'y), P = I except 0 for the intercept (last column)."""
    pen = lam * np.eye(X.shape[1])
    pen[-1, -1] = 0.0
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


def train(rows, grid=GRID):
    X, y = design(rows), rows["rating"].to_numpy(dtype=float)
    return {lam: fit_ridge(X, y, lam) for lam in grid}
