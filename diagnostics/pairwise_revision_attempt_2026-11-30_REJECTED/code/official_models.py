"""Official model set for E1/E2 - one interface, trained coefficients only.

The scoring formulas are the existing ones, NOT changed:
    hybrid_full8        hybrid_models.HybridModel (unchanged class):
                        alpha * ||x - mu||^2 + beta * q + bias
    hybrid_content6/7   the same formula with the distance on features 0-5 (0-6)
    learned_quadratic   learned_metric.score_metric's formula, packaged as a class:
                        -sum_j w_j (x_j - mu_j)^2 + beta * q + bias
                        (w unconstrained = "learned quadratic score", not a distance
                         when some w_j < 0)
    mean_rating, euclidean, popularity, mahalanobis   models.make_model (unchanged)

Coefficients come from training.train_official, since the 2026-11-30 revision with the
user-balanced pairwise ranking loss (bias exported as 0; scores are ranking scores).

    store = training.train_official(movies, ratings, split)      # or CoefficientStore.load
    m = make_official_model("hybrid_full8", store, budget=20, ridge=0.001)
    m.fit(split.X(u.history(20))).score(split.X(u.test_movie_ids))
"""

from __future__ import annotations

import numpy as np

from hybrid_models import MEAN_RATING_INDEX, HybridModel
from models import PreferenceModel, _as_2d, make_model
from training import DISTANCE_DIMS


class HybridSubsetModel(HybridModel):
    """HybridModel with the distance restricted to a feature subset (ablation)."""

    def __init__(self, coef, distance: str):
        super().__init__(coef=coef)
        self.distance = distance
        self.dims = list(DISTANCE_DIMS[distance])
        self.name = f"hybrid_{distance}"

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        alpha, beta, bias = self.coef
        d = np.sum((X[:, self.dims] - self.mu_[self.dims]) ** 2, axis=1)
        return alpha * d + beta * X[:, MEAN_RATING_INDEX] + bias

    def get_params(self):
        return {"coef": self.coef, "distance": self.distance}


class LearnedQuadraticModel(PreferenceModel):
    """score = -sum_{j in dims} w_j (x_j - mu_j)^2 + beta * q + bias."""

    def __init__(self, coef, distance: str = "full8", nonneg: bool = False):
        self.distance = distance
        self.dims = list(DISTANCE_DIMS[distance])
        c = np.asarray(coef, dtype=float)
        if c.shape != (len(self.dims) + 2,):
            raise ValueError(f"learned_quadratic({distance}) needs {len(self.dims) + 2} coefficients")
        self.w, self.beta, self.bias = c[:-2], float(c[-2]), float(c[-1])
        self.nonneg = bool(nonneg)
        self.name = f"learned_quadratic_{distance}" + ("_nonneg" if nonneg else "")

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
        d2 = (X[:, self.dims] - self.mu_[self.dims]) ** 2
        return -(d2 @ self.w) + self.beta * X[:, MEAN_RATING_INDEX] + self.bias

    def get_params(self):
        return {"w": self.w.tolist(), "beta": self.beta, "bias": self.bias,
                "distance": self.distance, "nonneg": self.nonneg}


# name -> (kind, distance, nonneg) for trained models
TRAINED = {
    "hybrid_full8": ("hybrid", "full8", False),
    "hybrid_content6": ("hybrid", "content6", False),
    "hybrid_content7": ("hybrid", "content7", False),
    "learned_quadratic_full8": ("learned_quadratic", "full8", False),
    "learned_quadratic_content6": ("learned_quadratic", "content6", False),
}
# the original OLS study also had a w >= 0 variant; it is only needed to read its coefficient file
LEGACY_TRAINED = {"learned_quadratic_full8_nonneg": ("learned_quadratic", "full8", True)}
UNTRAINED = ("mean_rating", "popularity", "euclidean", "mahalanobis")


def make_official_model(name: str, store=None, budget: int | None = None, ridge: float | None = None,
                        **params) -> PreferenceModel:
    """Build any official model. Trained models need a CoefficientStore and the
    budget whose coefficients to use (coefficients are trained per budget).
    ridge = the L2 penalty the coefficients were trained with; None = the only one in the store."""
    if name in UNTRAINED:
        return make_model(name, **params)
    spec = TRAINED.get(name) or LEGACY_TRAINED.get(name)
    if spec is None:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(TRAINED) + list(UNTRAINED)}")
    if store is None or budget is None:
        raise ValueError(f"{name} needs trained coefficients: pass store=CoefficientStore and budget=")
    kind, dist, nonneg = spec
    tc = store.get(kind, dist, budget, ridge, nonneg)
    if kind == "hybrid":
        m = HybridModel(coef=tc.coef) if dist == "full8" else HybridSubsetModel(tc.coef, dist)
        if dist == "full8":
            m.name = "hybrid_full8"
    else:
        m = LearnedQuadraticModel(tc.coef, dist, nonneg)
    m.trained_ = {"key": tc.key, "fingerprint": store.fingerprint}
    return m
