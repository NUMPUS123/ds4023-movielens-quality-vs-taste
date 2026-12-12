"""Richer preference variants of the Learned Quadratic model (DESIGN.md sections 2-4)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
for p in (str(FINAL), str(HERE.parent / "diagnostic_itemknn_cf_2026-11-30")):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from background_training import TrainingConfig, background_folds, oof_feature_sets, support_query  # noqa: E402
from data import FEATURE_NAMES                                       # noqa: E402

LAMBDA = 100.0
BUDGET = 20
MIN_NEUTRAL = 3
CONT = ["release_year", "popularity", "mean_rating"]
VARIANTS = {"V0": {"R": False, "N": False, "G": False},
            "V1": {"R": True, "N": False, "G": False},
            "V2": {"R": False, "N": True, "G": False},
            "V3": {"R": False, "N": False, "G": True},
            "V4": {"R": True, "N": True, "G": True}}
NAMES = {"V0": "V0 original LQ (reproduction)", "V1": "V1 rating-weighted history",
         "V2": "V2 + neutral-rating profile", "V3": "V3 fine genres (19)", "V4": "V4 all three"}


def design_sha():
    dh = json.loads((HERE / "design_hash.json").read_text())["sha256"]
    assert hashlib.sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == dh, "DESIGN.md changed after hashing"
    return dh


def fine_genres(movies: pd.DataFrame) -> pd.DataFrame:
    toks = movies["genres"].str.split("|")
    names = sorted({g for gs in toks for g in gs} - {"(no genres listed)"})
    return pd.DataFrame({f"g_{n}": toks.apply(lambda gs, n=n: int(n in gs)).to_numpy() for n in names},
                        index=movies["movieId"].to_numpy()).astype(float)


def feature_frame(base: pd.DataFrame, G: pd.DataFrame, fine: bool) -> pd.DataFrame:
    """8 original features, or 19 fine genre flags + year, popularity, mean rating (both indexed by movieId)."""
    if not fine:
        return base[FEATURE_NAMES]
    return pd.concat([G.reindex(base.index), base[CONT]], axis=1)


def neutral_ids(user_ratings: pd.DataFrame, cfg) -> np.ndarray:
    r = user_ratings["rating"]
    return np.sort(user_ratings.loc[(r > cfg.neg_threshold) & (r < cfg.pos_threshold), "movieId"].to_numpy())


def history_weights(user_ratings: pd.DataFrame, history) -> np.ndarray:
    return user_ratings.set_index("movieId").loc[np.asarray(history), "rating"].to_numpy(dtype=float) - 3.5


def design(F: pd.DataFrame, hist, cand, v: dict, w=None, neutral=None) -> np.ndarray:
    """[-D2, (-E2), q, 1] for the candidate movies."""
    Xh, Xc = F.loc[np.asarray(hist)].to_numpy(), F.loc[np.asarray(cand)].to_numpy()
    mu = Xh.mean(axis=0) if not v["R"] else (w[:, None] * Xh).sum(axis=0) / w.sum()
    parts = [-(Xc - mu) ** 2]
    if v["N"]:
        nu = F.loc[np.asarray(neutral)].to_numpy().mean(axis=0)
        parts.append(-(Xc - nu) ** 2)
    q = F.loc[np.asarray(cand), "mean_rating"].to_numpy()[:, None]
    return np.hstack(parts + [q, np.ones((len(Xc), 1))])


def build_rows(movies, split, v: dict, G=None, oof=None, tcfg=TrainingConfig()):
    """Background B20 rows for variant v (background ratings only). Returns X, y, meta, info."""
    G = fine_genres(movies) if G is None else G
    oof = oof if oof is not None else oof_feature_sets(movies, split, tcfg)
    FF = {f: feature_frame(o["features"], G, v["G"]) for f, o in oof.items()}
    folds = background_folds(split, tcfg)
    cfg = split.config
    Xs, ys, metas, n_excl_neutral, nsizes = [], [], [], 0, []
    for uid, grp in split.background_ratings.groupby("userId"):
        uid = int(uid)
        sq = support_query(grp, uid, BUDGET, cfg, tcfg)
        if sq is None:
            continue
        sup, qry = sq
        neu = neutral_ids(grp, cfg)
        if v["N"] and len(neu) < MIN_NEUTRAL:
            n_excl_neutral += 1
            continue
        assert not set(neu) & set(qry) and not set(neu) & set(sup)
        w = history_weights(grp, sup) if v["R"] else None
        Xs.append(design(FF[folds[uid]], sup, qry, v, w, neu))
        ys.append(grp.set_index("movieId").loc[qry, "rating"].to_numpy(dtype=float))
        metas.append(pd.DataFrame({"userId": uid, "fold": folds[uid], "movieId": qry}))
        nsizes.append(len(neu))
    meta = pd.concat(metas, ignore_index=True)
    info = {"users": int(meta.userId.nunique()), "rows": int(len(meta)), "excluded_too_few_neutral": n_excl_neutral,
            "neutral_profile_size_median": float(np.median(nsizes))}
    return np.vstack(Xs), np.concatenate(ys), meta, info


def fit(X, y, lam=LAMBDA) -> np.ndarray:
    """training.fit_coefficients' ridge formula: penalty on all but the intercept (last column)."""
    pen = lam * np.eye(X.shape[1])
    pen[-1, -1] = 0.0
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


class Scorer:
    """Scores one evaluated user's candidates from the permitted inputs only (labels are never read)."""

    def __init__(self, coef, v: dict, G: pd.DataFrame):
        self.coef, self.v, self.G = np.asarray(coef), v, G
        self._F = {}

    def frame(self, split):
        if split.seed not in self._F:
            self._F[split.seed] = feature_frame(split.features, self.G, self.v["G"])
        return self._F[split.seed]

    def inputs(self, ratings_user: pd.DataFrame, history, cfg):
        w = history_weights(ratings_user, history) if self.v["R"] else None
        neu = neutral_ids(ratings_user, cfg) if self.v["N"] else None
        return w, neu

    def score(self, split, ratings_user: pd.DataFrame, history, candidates) -> np.ndarray:
        w, neu = self.inputs(ratings_user, history, split.config)
        assert neu is None or len(neu) >= MIN_NEUTRAL
        return combine(design(self.frame(split), history, candidates, self.v, w, neu), self.coef, self.v["N"])


def combine(X, coef, has_neutral: bool) -> np.ndarray:
    """X @ coef evaluated in the official LQ order, -(d2 @ w) [+ -(e2 @ v)] + beta*q + bias, so V0 is bit-identical to
    official_models.LearnedQuadraticModel.score and exact ties are kept (DIAGNOSTIC_LOG item 5)."""
    k = (X.shape[1] - 2) // (2 if has_neutral else 1)
    s = X[:, :k] @ coef[:k]
    if has_neutral:
        s = s + X[:, k:2 * k] @ coef[k:2 * k]
    return s + coef[-2] * X[:, -2] + coef[-1]


def fit_all(movies, split, G=None, oof=None, tcfg=TrainingConfig()):
    """{variant: (coef, info)} trained on background B20 rows only."""
    G = fine_genres(movies) if G is None else G
    oof = oof if oof is not None else oof_feature_sets(movies, split, tcfg)
    out = {}
    for k, v in VARIANTS.items():
        X, y, meta, info = build_rows(movies, split, v, G, oof, tcfg)
        out[k] = (fit(X, y), info, X, meta)
    return out


def user_ratings(ratings: pd.DataFrame, uid: int) -> pd.DataFrame:
    return ratings[ratings["userId"] == uid]
