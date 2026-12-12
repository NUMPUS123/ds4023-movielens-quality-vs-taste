"""Member 2 smoke tests: mathematical identities and end-to-end sanity."""

import numpy as np

import data
import models
from evaluate import roc_auc, evaluate_users
from models import EuclideanModel, FullMahalanobisModel, ledoit_wolf, make_model

RNG = np.random.default_rng(0)
D = 8
A = RNG.normal(size=(D, D))
X_POS = RNG.normal(size=(40, D)) @ A * 0.3 + 1.0
X_ITEMS = RNG.normal(size=(25, D)) + 1.0


def test_interface_all_models():
    for name in models.MODEL_REGISTRY:
        m = make_model(name).fit(X_POS)
        s = m.score(X_ITEMS)
        assert s.shape == (len(X_ITEMS),) and np.isfinite(s).all(), name
        # permutation of items permutes scores
        p = RNG.permutation(len(X_ITEMS))
        assert np.allclose(m.score(X_ITEMS[p]), s[p]), name


def test_score_before_fit_raises():
    try:
        EuclideanModel().score(X_ITEMS)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")










def test_translation_invariance():
    shift = RNG.normal(size=D)
    for name in ("euclidean", "mahalanobis"):
        a = make_model(name).fit(X_POS).score(X_ITEMS)
        b = make_model(name).fit(X_POS + shift).score(X_ITEMS + shift)
        assert np.allclose(a, b), name


def test_ledoit_wolf_properties():
    cov, s = ledoit_wolf(X_POS[:10])                       # n close to D
    assert 0.0 <= s <= 1.0
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    # result must be a convex combination of the empirical covariance and mu*I
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]])
    cov, s = ledoit_wolf(X)
    Xc = X - X.mean(0)
    emp = Xc.T @ Xc / 4
    mu = np.trace(emp) / 2
    assert np.allclose(cov, (1 - s) * emp + s * mu * np.eye(2))


def test_small_and_degenerate_histories():
    for X in (X_POS[:3], np.ones((10, D))):
        for name in ("euclidean", "mahalanobis"):
            assert np.isfinite(make_model(name).fit(X).score(X_ITEMS)).all()


def test_roc_auc():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(roc_auc([1, 1], [0.1, 0.2]))


def test_end_to_end_beats_chance_on_synthetic_data():
    movies, ratings = data.make_synthetic_movielens(n_users=80, n_movies=500, seed=0)
    split = data.make_split(movies, ratings, seed=0)
    users = split.eligible_users(budget=20)
    res = evaluate_users(split, lambda: make_model("euclidean"), users, 20)
    assert len(res) >= 10
    assert res["auc"].mean() > 0.6, res["auc"].describe()















# ---------------- rev3: mean-rating baseline ----------------

def test_feature_indices_match_data_module():
    assert models.POPULARITY_INDEX == data.FEATURE_NAMES.index("popularity")
    assert models.MEAN_RATING_INDEX == data.FEATURE_NAMES.index("mean_rating")


def test_mean_rating_baseline():
    m = make_model("mean_rating").fit(X_POS)
    assert np.array_equal(m.score(X_ITEMS), X_ITEMS[:, models.MEAN_RATING_INDEX])
    assert m.config() == {"model": "mean_rating", "mean_rating_index": 7}
    # non-personalised: the fitted history does not change scores
    assert np.array_equal(m.score(X_ITEMS), make_model("mean_rating").fit(X_POS[:2] * 9).score(X_ITEMS))


def test_mean_rating_baseline_on_split_uses_background_stats():
    movies, ratings = data.make_synthetic_movielens(n_users=80, n_movies=500, seed=0)
    split = data.make_split(movies, ratings, seed=0)
    u = split.users[split.eligible_users(budget=10)[0]]
    s = make_model("mean_rating").fit(split.X(u.history(10))).score(split.X(u.test_movie_ids))
    raw = split.raw_features.loc[u.test_movie_ids, "mean_rating"].to_numpy()
    assert np.all(np.argsort(s, kind="stable") == np.argsort(raw, kind="stable"))  # same ranking
    res = evaluate_users(split, lambda: make_model("mean_rating"), split.eligible_users(budget=10), 10)
    assert res["auc"].notna().all() and (res["model"] == "mean_rating").all()


