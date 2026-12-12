"""Preference baselines: popularity, mean rating, Euclidean and full Mahalanobis.

Usage: make_model("euclidean").fit(X_pos).score(X_items).
Higher scores indicate stronger predicted preference."""

from __future__ import annotations

import numpy as np

POPULARITY_INDEX = 6    # column of "popularity" in data.FEATURE_NAMES
MEAN_RATING_INDEX = 7   # column of "mean_rating" in data.FEATURE_NAMES


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("features contain NaN or inf")
    return X


def sample_covariance(X: np.ndarray) -> np.ndarray:
    """Unbiased covariance; all-zero matrix when only one sample is given."""
    n, d = X.shape
    if n < 2:
        return np.zeros((d, d))
    return np.cov(X, rowvar=False, ddof=1).reshape(d, d)


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage towards mu * I.

    Same estimator as sklearn.covariance.ledoit_wolf (assume_centered=False):
    returns (shrunk covariance, shrinkage coefficient in [0, 1]).
    """
    X = _as_2d(X)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    emp = Xc.T @ Xc / n
    mu = np.trace(emp) / p
    if n < 2:
        return mu * np.eye(p), 1.0
    X2 = Xc ** 2
    beta_ = np.sum(X2.T @ X2)
    delta_ = np.sum((Xc.T @ Xc) ** 2) / n ** 2
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2.0 * mu * np.trace(emp) + p * mu ** 2) / p
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else beta / delta
    return (1.0 - shrink) * emp + shrink * mu * np.eye(p), float(shrink)


def shrunk_covariance(X: np.ndarray, shrinkage=None) -> tuple[np.ndarray, float]:
    """Covariance used by the full Mahalanobis baseline.

    shrinkage: None or 0 -> unbiased sample covariance S;
    float alpha in [0, 1] -> (1 - alpha) S + alpha (tr S / D) I;
    "ledoit_wolf" -> data-driven alpha (Ledoit & Wolf, 2004).
    Returns (covariance, alpha).
    """
    X = _as_2d(X)
    d = X.shape[1]
    if shrinkage == "ledoit_wolf":
        return ledoit_wolf(X)
    S = sample_covariance(X)
    a = 0.0 if shrinkage is None else float(shrinkage)
    if not 0.0 <= a <= 1.0:
        raise ValueError("shrinkage must be None, 'ledoit_wolf' or a float in [0, 1]")
    if a == 0.0:
        return S, 0.0
    return (1 - a) * S + a * (np.trace(S) / d) * np.eye(d), a


def _check_shrinkage(shrinkage):
    if shrinkage is None or shrinkage == "ledoit_wolf":
        return shrinkage
    a = float(shrinkage)
    if not 0.0 <= a <= 1.0:
        raise ValueError("shrinkage must be None, 'ledoit_wolf' or a float in [0, 1]")
    return a


class PreferenceModel:
    """Base class: fit on one user's liked movies, score candidate movies."""

    name = "base"

    def fit(self, X_pos):
        raise NotImplementedError

    def score(self, X_items) -> np.ndarray:
        raise NotImplementedError

    def _check_fitted(self):
        if not getattr(self, "fitted_", False):
            raise RuntimeError(f"{self.name}: call fit() before score()")

    def _check_dim(self, X):
        if X.shape[1] != self.dim_:
            raise ValueError(f"{self.name}: fitted on D={self.dim_}, got D={X.shape[1]}")

    def get_params(self) -> dict:
        return {}

    def config(self) -> dict:
        """Name + parameters, for logging every run (reproducibility)."""
        return {"model": self.name, **self.get_params()}

    def __repr__(self):
        p = ", ".join(f"{k}={v}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({p})"


class PopularityModel(PreferenceModel):
    """B0 - non-personalised: score = popularity feature."""

    name = "popularity"

    def __init__(self, popularity_index: int = POPULARITY_INDEX):
        self.popularity_index = popularity_index

    def fit(self, X_pos):
        X = _as_2d(X_pos)
        self.dim_ = X.shape[1]
        self.fitted_ = True
        return self

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        return X[:, self.popularity_index].copy()

    def get_params(self):
        return {"popularity_index": self.popularity_index}


class MeanRatingModel(PopularityModel):
    """B0' - non-personalised: score = smoothed mean rating of background users.

    The feature is built in data.py from background users' ratings only, so
    no validation/test rating enters the score. Monotone in quality: unlike
    the distance models, a better-rated movie always scores higher.
    """

    name = "mean_rating"

    def __init__(self, mean_rating_index: int = MEAN_RATING_INDEX):
        super().__init__(popularity_index=mean_rating_index)
        self.mean_rating_index = mean_rating_index

    def get_params(self):
        return {"mean_rating_index": self.mean_rating_index}


class EuclideanModel(PreferenceModel):
    """B1 - squared distance to the liked-movie centroid."""

    name = "euclidean"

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
        return -np.sum((X - self.mu_) ** 2, axis=1)


class FullMahalanobisModel(PreferenceModel):
    """B2 - Mahalanobis distance with a shrunk full covariance (+ eps I)."""

    name = "mahalanobis"

    def __init__(self, shrinkage="ledoit_wolf", eps: float = 1e-3):
        self.shrinkage = _check_shrinkage(shrinkage)
        self.eps = eps

    def fit(self, X_pos):
        X = _as_2d(X_pos)
        d = X.shape[1]
        self.dim_ = d
        self.mu_ = X.mean(axis=0)
        cov, self.shrinkage_ = shrunk_covariance(X, self.shrinkage)
        self.cov_ = cov + self.eps * np.eye(d)
        self.precision_ = np.linalg.inv(self.cov_)
        self.fitted_ = True
        return self

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        Z = X - self.mu_
        return -np.einsum("ij,jk,ik->i", Z, self.precision_, Z)

    def get_params(self):
        return {"shrinkage": self.shrinkage, "eps": self.eps}












MODEL_REGISTRY = {
    "popularity": PopularityModel,
    "mean_rating": MeanRatingModel,
    "euclidean": EuclideanModel,
    "mahalanobis": FullMahalanobisModel,
}


def make_model(name: str, **params) -> PreferenceModel:
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}") from None
    return cls(**params)
