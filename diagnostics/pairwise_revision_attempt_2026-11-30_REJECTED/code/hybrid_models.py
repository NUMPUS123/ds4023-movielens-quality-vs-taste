"""Hybrid and global linear models with explicit coefficients.

Official Hybrid coefficients come from training.train_official.
learn_coefficients is an opt-in legacy in-sample trainer, not the official protocol."""

from __future__ import annotations

import numpy as np

from models import PreferenceModel

MEAN_RATING_INDEX = 7


# LEGACY snapshot from the 11-18 exploratory (in-sample) trainer. NOT valid
# under the corrected protocol and never used implicitly: models require
# explicit coefficients (official ones come from training.train_official).
LEGACY_DEFAULT_COEF = DEFAULT_COEF = {
    "hybrid": (-0.0593, 0.3353, 3.7166),            # (alpha, beta, bias)
    "linear": (0.2192, 0.1531, 0.3510, 0.3231, 0.2562, -0.0281, 0.0503, 0.1468),
}


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {X.shape}")
    return X


class HybridModel(PreferenceModel):
    """score = alpha * ||x - mu||^2 + beta * mean_rating + bias.

    ``mu`` is the per-user centroid of liked movies (fit).  ``alpha, beta,
    bias`` are global, learned on background raw ratings.
    """

    name = "hybrid"

    def __init__(self, coef=None):
        if coef is None:
            raise ValueError("HybridModel needs explicit coefficients (alpha, beta, bias); "
                             "train them with training.train_official - the legacy DEFAULT_COEF "
                             "snapshot is not used implicitly")
        self.coef = tuple(coef)
        if len(self.coef) != 3:
            raise ValueError("hybrid coef must be (alpha, beta, bias)")

    def fit(self, X_pos):
        X = _as_2d(X_pos)
        self.dim_ = X.shape[1]
        self.mu_ = X.mean(axis=0)
        self.fitted_ = True
        return self

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        alpha, beta, bias = self.coef
        d = np.sum((X - self.mu_) ** 2, axis=1)
        return alpha * d + beta * X[:, MEAN_RATING_INDEX] + bias

    def get_params(self):
        return {"coef": self.coef}




class LinearRegressionModel(PreferenceModel):
    """score = w . x  (ridge on the 8 features, binary-label target).

    Fully global: the per-user ``fit`` is a no-op (no per-user parameters).
    ``w`` is learned on background users' labelled ratings (liked=1, low=0)
    with ridge lambda=1.0.
    """

    name = "linear"

    def __init__(self, coef=None):
        if coef is None:
            raise ValueError("LinearRegressionModel needs explicit coefficients (exploratory model)")
        self.coef = np.asarray(coef, dtype=float)

    def fit(self, X_pos):
        X = _as_2d(X_pos)
        self.dim_ = X.shape[1]
        if self.coef.shape != (self.dim_,):
            raise ValueError(f"linear coef has {self.coef.shape[0]} weights, expected {self.dim_}")
        self.fitted_ = True
        return self

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        return X @ self.coef

    def get_params(self):
        return {"coef": self.coef.tolist()}


EXTENDED_REGISTRY = {
    "hybrid": HybridModel,
    "linear": LinearRegressionModel,
}


def make_extended_model(name: str, **params) -> PreferenceModel:
    try:
        cls = EXTENDED_REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(EXTENDED_REGISTRY)} "
                         f"(or use models.make_model for baselines)") from None
    return cls(**params)


def learn_coefficients(split, kind: str, lam: float = 1.0, legacy: bool = False) -> np.ndarray:
    """Learn the global coefficients from the split's background ratings.

    kind = "hybrid"  -> (alpha, beta, bias)           regress raw rating on
                        (||x-mu||^2, mean_rating, 1)
    kind = "linear"  -> 8-D weight vector w           ridge on 8 features,
                        binary-label target (liked=1, low=0)

    LEGACY / EXPLORATORY: background-only, but in-sample (see training.py).
    Refuses to run unless legacy=True.
    """
    if not legacy:
        raise RuntimeError("learn_coefficients is a legacy in-sample trainer (centroid contains the scored positives; movie features contain the target rating). Use training.train_official for official coefficients, or pass legacy=True to reproduce the 11-18/11-19 exploration.")
    cfg = split.config
    bg = split.background_ratings
    X_full = split.features.to_numpy()
    midx = {mid: i for i, mid in enumerate(split.features.index)}

    if kind == "linear":
        pos = bg["rating"] >= cfg.pos_threshold
        neg = bg["rating"] <= cfg.neg_threshold
        lab = bg[pos | neg]
        X = split.X(lab["movieId"].to_numpy())
        y = (lab["rating"] >= cfg.pos_threshold).astype(float).to_numpy()
        return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

    if kind != "hybrid":
        raise ValueError("kind must be 'hybrid' or 'linear'")

    rows = []
    for uid in split.background_users:
        grp = bg[bg["userId"] == uid]
        pos = grp[grp["rating"] >= cfg.pos_threshold]["movieId"].to_numpy()
        if len(pos) < 2:
            continue
        pos_idx = [midx[m] for m in pos if m in midx]
        Xp = X_full[pos_idx]
        mu = Xp.mean(axis=0)
        for _, r in grp.iterrows():
            mid = r["movieId"]
            if mid not in midx:
                continue
            x = X_full[[midx[mid]]]
            euclid8 = float(np.sum((x - mu) ** 2))
            rows.append((euclid8, float(x[0, MEAN_RATING_INDEX]), float(r["rating"])))

    A = np.array(rows)
    Xm = np.column_stack([A[:, 0], A[:, 1], np.ones(len(A))])
    y = A[:, -1]
    coef, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    return coef
