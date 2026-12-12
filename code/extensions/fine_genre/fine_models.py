"""Models for the fine feature space. Formulas are identical to the original ones:

    Hybrid             s = alpha * ||x_S - mu_S||^2 + beta * q + bias          (hybrid_models.HybridModel)
    Learned quadratic  s = -sum_{j in S} w_j (x_j - mu_j)^2 + beta * q + bias  (learned_metric formula)
    Quality / Popularity / Euclidean: models.MeanRatingModel / PopularityModel / EuclideanModel

The only difference: the quality index and the distance set S are looked up by feature NAME.
"""

from __future__ import annotations

import numpy as np

from models import EuclideanModel, MeanRatingModel, PopularityModel, PreferenceModel, _as_2d


class FineHybridModel(PreferenceModel):
    def __init__(self, coef, space, set_name):
        if len(coef) != 3:
            raise ValueError("hybrid coef must be (alpha, beta, bias)")
        self.coef = tuple(float(c) for c in coef)
        self.space, self.set_name = space, set_name
        self.dims = space.dims(set_name)
        self.qi = space.quality_index
        self.name = f"hybrid_{set_name}"

    def fit(self, X_pos):
        X = _as_2d(X_pos)
        self.dim_ = X.shape[1]
        if self.dim_ != self.space.dim:
            raise ValueError(f"expected {self.space.dim} features, got {self.dim_}")
        self.mu_ = X.mean(axis=0)
        self.fitted_ = True
        return self

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        a, b, c = self.coef
        d = np.sum((X[:, self.dims] - self.mu_[self.dims]) ** 2, axis=1)
        return a * d + b * X[:, self.qi] + c

    def get_params(self):
        return {"coef": self.coef, "feature_set": self.set_name, "dim": self.space.dim}


class FineLearnedQuadraticModel(PreferenceModel):
    def __init__(self, coef, space, set_name, nonneg=False):
        self.space, self.set_name, self.nonneg = space, set_name, bool(nonneg)
        self.dims = space.dims(set_name)
        c = np.asarray(coef, dtype=float)
        if c.shape != (len(self.dims) + 2,):
            raise ValueError(f"learned_quadratic({set_name}) needs {len(self.dims) + 2} coefficients")
        self.w, self.beta, self.bias = c[:-2], float(c[-2]), float(c[-1])
        self.qi = space.quality_index
        self.name = f"learned_quadratic_{set_name}" + ("_nonneg" if nonneg else "")

    def fit(self, X_pos):
        X = _as_2d(X_pos)
        self.dim_ = X.shape[1]
        if self.dim_ != self.space.dim:
            raise ValueError(f"expected {self.space.dim} features, got {self.dim_}")
        self.mu_ = X.mean(axis=0)
        self.fitted_ = True
        return self

    def score(self, X_items):
        self._check_fitted()
        X = _as_2d(X_items)
        self._check_dim(X)
        d2 = (X[:, self.dims] - self.mu_[self.dims]) ** 2
        return -(d2 @ self.w) + self.beta * X[:, self.qi] + self.bias

    def get_params(self):
        return {"w": self.w.tolist(), "beta": self.beta, "bias": self.bias, "feature_set": self.set_name,
                "nonneg": self.nonneg, "dim": self.space.dim}


TRAINED = {"hybrid_all": ("hybrid", "all", False), "hybrid_genres_year_pop": ("hybrid", "genres_year_pop", False),
           "hybrid_genres_year": ("hybrid", "genres_year", False),
           "learned_quadratic_all": ("learned_quadratic", "all", False),
           "learned_quadratic_all_nonneg": ("learned_quadratic", "all", True),
           "learned_quadratic_genres_year": ("learned_quadratic", "genres_year", False)}


def make_fine_model(name, space, store=None, budget=None, ridge=0.0):
    if name == "mean_rating":
        return MeanRatingModel(mean_rating_index=space.quality_index)
    if name == "popularity":
        return PopularityModel(popularity_index=space.popularity_index)
    if name == "euclidean":
        return EuclideanModel()
    if name not in TRAINED:
        raise ValueError(f"unknown fine model {name!r}")
    if store is None or budget is None:
        raise ValueError(f"{name} needs trained fine coefficients (store, budget)")
    kind, s, nonneg = TRAINED[name]
    tc = store.get(kind, s, budget, ridge, nonneg)
    if tc.meta.get("feature_names") != list(space.sets[s]):
        raise ValueError("coefficients were trained on a different feature space")
    m = FineHybridModel(tc.coef, space, s) if kind == "hybrid" else FineLearnedQuadraticModel(tc.coef, space, s, nonneg)
    m.trained_ = {"key": tc.key, "fingerprint": store.fingerprint}
    return m
