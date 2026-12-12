"""Member 3+ handoff tests: hybrid / linear models."""

import numpy as np

import data
import hybrid_models
import models
from hybrid_models import (HybridModel, LinearRegressionModel,
                           learn_coefficients, make_extended_model)

RNG = np.random.default_rng(0)
D = 8
A = RNG.normal(size=(D, D))
X_POS = RNG.normal(size=(40, D)) @ A * 0.3 + 1.0
X_ITEMS = RNG.normal(size=(25, D)) + 1.0


EXPLICIT = {"hybrid": (-0.06, 0.33, 3.7),
            "linear": tuple(np.linspace(-0.1, 0.3, 8))}


def test_extended_interface_all_models():
    for name in hybrid_models.EXTENDED_REGISTRY:
        m = make_extended_model(name, coef=EXPLICIT[name]).fit(X_POS)
        s = m.score(X_ITEMS)
        assert s.shape == (len(X_ITEMS),) and np.isfinite(s).all(), name
        p = RNG.permutation(len(X_ITEMS))
        assert np.allclose(m.score(X_ITEMS[p]), s[p]), name


def test_hybrid_reduces_to_euclidean():
    # alpha=-1, beta=0, bias=0  ->  -||x - mu||^2 == EuclideanModel.score
    a = HybridModel(coef=(-1.0, 0.0, 0.0)).fit(X_POS).score(X_ITEMS)
    b = models.EuclideanModel().fit(X_POS).score(X_ITEMS)
    assert np.allclose(a, b)


def test_linear_is_dot_product():
    w = RNG.normal(size=D)
    s = LinearRegressionModel(coef=w).fit(X_POS).score(X_ITEMS)
    assert np.allclose(s, X_ITEMS @ w)


def test_hybrid_rank_invariant_to_bias():
    # adding a constant to bias must not change the ranking (AUC is rank-based)
    m1 = HybridModel(coef=(-1.0, 0.0, 0.0)).fit(X_POS)
    m2 = HybridModel(coef=(-1.0, 0.0, 5.0)).fit(X_POS)
    s1, s2 = m1.score(X_ITEMS), m2.score(X_ITEMS)
    assert np.allclose(s2 - s1, 5.0)


def test_score_before_fit_raises():
    for m in (HybridModel(coef=EXPLICIT["hybrid"]),
              LinearRegressionModel(coef=EXPLICIT["linear"])):
        try:
            m.score(X_ITEMS)
        except RuntimeError:
            continue
        raise AssertionError(f"{m.name}: expected RuntimeError before fit")


def test_learn_coefficients_shapes_and_finite():
    movies, ratings = data.make_synthetic_movielens(n_users=60, n_movies=300)
    split = data.make_split(movies, ratings, seed=0)
    for kind, n in (("hybrid", 3), ("linear", 8)):
        coef = learn_coefficients(split, kind, legacy=True)
        assert coef.shape == (n,) and np.isfinite(coef).all(), kind


def test_no_silent_legacy_coefficients():
    for cls in (HybridModel, LinearRegressionModel):
        try:
            cls()
        except ValueError:
            continue
        raise AssertionError(f"{cls.__name__}() silently used legacy DEFAULT_COEF")
    movies, ratings = data.make_synthetic_movielens(n_users=60, n_movies=300)
    split = data.make_split(movies, ratings, seed=0)
    try:
        learn_coefficients(split, "hybrid")
    except RuntimeError:
        return
    raise AssertionError("legacy learn_coefficients ran without legacy=True")
