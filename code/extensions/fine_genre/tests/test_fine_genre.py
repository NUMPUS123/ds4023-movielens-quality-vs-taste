"""Tests for the fine-genre extension: dynamic dimensions, named indices, leakage, controls, models."""

import numpy as np
import pandas as pd

import background_training as bt
import data
import fine_features as ff
import fine_training as ft
from evaluate import evaluate_users
from fine_models import FineHybridModel, FineLearnedQuadraticModel, make_fine_model
from models import EuclideanModel

MOVIES, RATINGS = data.make_synthetic_movielens(n_users=150, n_movies=500, seed=3)
MOVIES = MOVIES.copy()
MOVIES.loc[MOVIES.movieId == 7, "genres"] = "(no genres listed)"
MOVIES.loc[MOVIES.movieId == 8, "genres"] = "Action|IMAX"
SPACE = ff.make_space(MOVIES)
SPLIT = ff.make_fine_split(MOVIES, RATINGS, 0, SPACE)
STORE = ft.train_fine(MOVIES, RATINGS, SPLIT, SPACE)


def test_vocabulary_from_metadata_only():
    alt = RATINGS.copy()
    alt["rating"] = 5.5 - alt["rating"]
    assert ff.make_space(MOVIES) == SPACE                     # signature takes movies only; deterministic
    m2 = MOVIES.copy()
    m2.loc[m2.movieId == 9, "genres"] = "Western"
    assert "genre_western" in ff.make_space(m2).names


def test_imax_and_unknown_flags():
    F = SPLIT.features
    assert "format_imax" in SPACE.names and "genre_imax" not in SPACE.names
    assert F.loc[8, "format_imax"] == 1 and F.loc[8, "genre_action"] == 1
    assert F.loc[7, "genre_unknown"] == 1
    assert F.loc[7, list(SPACE.content_genres)].sum() == 0
    assert set(np.unique(F[[n for n in SPACE.names if n not in ff.CONTINUOUS]].to_numpy())) <= {0.0, 1.0}


def test_dynamic_dimensions_and_named_indices():
    assert SPACE.dim == len(SPACE.names) == SPLIT.features.shape[1]
    assert SPACE.quality_index == SPACE.names.index("mean_rating") == SPACE.dim - 1
    assert SPACE.quality_index != 7                            # no fixed 8-D index
    assert SPACE.popularity_index == SPACE.names.index("popularity")
    assert set(SPACE.sets) == {"all", "genres_year_pop", "genres_year"}
    assert len(SPACE.sets["all"]) - 1 == len(SPACE.sets["genres_year_pop"]) == len(SPACE.sets["genres_year"]) + 1
    assert "mean_rating" not in SPACE.sets["genres_year_pop"] and "popularity" not in SPACE.sets["genres_year"]


def test_continuous_features_and_protocol_identical_to_original():
    coarse = data.make_split(MOVIES, RATINGS, 0)
    assert np.allclose(SPLIT.features[ff.CONTINUOUS].to_numpy(), coarse.features[ff.CONTINUOUS].to_numpy())
    assert SPLIT.background_users == coarse.background_users
    for uid, u in coarse.users.items():
        v = SPLIT.users[uid]
        assert u.role == v.role
        assert np.array_equal(u.train_pos_pool, v.train_pos_pool)
        assert np.array_equal(u.test_movie_ids, v.test_movie_ids)
        assert np.array_equal(u.test_labels, v.test_labels)


def test_supervision_rows_identical_to_original_rows():
    a, _ = bt.build_supervision(MOVIES, data.make_split(MOVIES, RATINGS, 0), 20)
    b, _ = ft.build_fine_supervision(MOVIES, SPLIT, 20, SPACE)
    pd.testing.assert_frame_equal(a[["userId", "fold", "movieId", "rating", "label", "q", "covered"]],
                                  b[["userId", "fold", "movieId", "rating", "label", "q", "covered"]])


def test_query_never_in_support():
    for uid, grp in list(SPLIT.background_ratings.groupby("userId"))[:15]:
        sq = bt.support_query(grp, uid, 10, SPLIT.config)
        if sq:
            assert not set(sq[0]) & set(sq[1])


def test_fold_features_exclude_own_fold():
    folds = bt.background_folds(SPLIT)
    f = 2
    users = [u for u, k in folds.items() if k == f]
    alt = RATINGS.copy()
    m = alt.userId.isin(users)
    alt.loc[m, "rating"] = np.where(alt.loc[m, "rating"] >= 4, 5.0, 0.5)
    s2 = ff.make_fine_split(MOVIES, alt, 0, SPACE)
    o1, o2 = ft.oof_fine_feature_sets(MOVIES, SPLIT, SPACE), ft.oof_fine_feature_sets(MOVIES, s2, SPACE)
    assert np.allclose(o1[f]["features"].to_numpy(), o2[f]["features"].to_numpy())
    assert not np.allclose(o1[(f + 1) % 5]["features"].to_numpy(), o2[(f + 1) % 5]["features"].to_numpy())


def test_evaluation_ratings_never_reach_features_or_coefficients():
    alt = RATINGS.copy()
    m = alt.userId.isin(set(SPLIT.users))
    r = alt.loc[m, "rating"]
    alt.loc[m, "rating"] = np.where(r >= 4, 5.0, np.where(r <= 2, 0.5, 3.0))
    s2 = ff.make_fine_split(MOVIES, alt, 0, SPACE)
    st2 = ft.train_fine(MOVIES, alt, s2, SPACE)
    assert np.allclose(SPLIT.features.to_numpy(), s2.features.to_numpy())
    for k, v in STORE.entries.items():
        assert np.allclose(v.coef, st2.entries[k].coef), k


def test_coefficients_per_budget_and_reproducible():
    assert {v.budget for v in STORE.entries.values()} == {10, 20, 40}
    st2 = ft.train_fine(MOVIES, RATINGS, SPLIT, SPACE)
    assert all(STORE.entries[k].coef == st2.entries[k].coef for k in STORE.entries)
    lq = STORE.get("learned_quadratic", "all", 20)
    assert len(lq.coef) == SPACE.dim + 2


def test_fit_recovers_known_coefficients_dynamic_dims():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.random((600, SPACE.dim)), columns=[ft.d2_col(n) for n in SPACE.names])
    rows["q"] = rng.normal(size=600)
    w = rng.random(SPACE.dim) * 0.3
    rows["rating"] = -(rows[[ft.d2_col(n) for n in SPACE.names]].to_numpy() @ w) + 0.4 * rows["q"] + 3.0
    assert np.allclose(ft.fit_coefficients(rows, "learned_quadratic", "all", SPACE), np.r_[w, 0.4, 3.0])
    cols = [ft.d2_col(n) for n in SPACE.sets["genres_year"]]
    rows["rating"] = -0.05 * rows[cols].sum(axis=1) + 0.3 * rows["q"] + 3.5
    assert np.allclose(ft.fit_coefficients(rows, "hybrid", "genres_year", SPACE), [-0.05, 0.3, 3.5])


def test_model_formulas_and_interfaces():
    rng = np.random.default_rng(1)
    Xp, Xi = rng.normal(size=(20, SPACE.dim)), rng.normal(size=(30, SPACE.dim))
    a, b, c = -0.06, 0.33, 3.7
    h = FineHybridModel((a, b, c), SPACE, "all").fit(Xp).score(Xi)
    lq = FineLearnedQuadraticModel(np.r_[np.full(SPACE.dim, -a), b, c], SPACE, "all").fit(Xp).score(Xi)
    assert np.allclose(h, lq)
    assert np.allclose(FineHybridModel((-1, 0, 0), SPACE, "all").fit(Xp).score(Xi), EuclideanModel().fit(Xp).score(Xi))
    q = make_fine_model("mean_rating", SPACE).fit(Xp).score(Xi)
    assert np.allclose(q, Xi[:, SPACE.quality_index])
    try:
        FineHybridModel((a, b, c), SPACE, "all").fit(Xp[:, :8])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted 8-D input in the fine space")
    try:
        make_fine_model("hybrid_all", SPACE)
    except ValueError:
        pass
    else:
        raise AssertionError("trained model built without coefficients")


def test_end_to_end_synthetic():
    users = SPLIT.eligible_users(budget=20, role="validation")
    for name in ("mean_rating", "popularity", "euclidean", "hybrid_all", "learned_quadratic_all"):
        res = evaluate_users(SPLIT, lambda n=name: make_fine_model(n, SPACE, STORE, 20), users, 20, label=name)
        assert len(res) == len(users) and res["auc"].notna().all(), name
