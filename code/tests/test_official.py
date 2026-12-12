"""Part 1/Part 2 tests: background cross-fitting, Support/Query, official trainer, models."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import data
from background_training import (D2_COLS, TrainingConfig, background_folds, build_supervision,
                                 oof_feature_sets, support_order, support_query)
from evaluate import evaluate_users
from hybrid_models import HybridModel
from models import EuclideanModel
from official_models import (HybridSubsetModel, LearnedQuadraticModel, TRAINED,
                             make_official_model)
from training import (CoefficientStore, _nnls, data_fingerprint, design_matrix,
                      fit_coefficients, train_official)

MOVIES, RATINGS = data.make_synthetic_movielens(n_users=150, n_movies=500, seed=3)
SPLIT = data.make_split(MOVIES, RATINGS, seed=0)
TCFG = TrainingConfig()
CFG = SPLIT.config


def _store(ratings=RATINGS):
    s = data.make_split(MOVIES, ratings, seed=0)
    return train_official(MOVIES, ratings, s, TCFG), s


STORE, _ = _store()


# ---------------- Part 1: folds, OOF features, Support/Query ----------------

def test_background_folds_partition_background_only():
    folds = background_folds(SPLIT, TCFG)
    assert set(folds) == set(SPLIT.background_users)
    assert not set(folds) & set(SPLIT.users)                     # no validation/test user
    assert set(folds.values()) == set(range(TCFG.n_folds))
    assert folds == background_folds(SPLIT, TCFG)                # deterministic


def test_oof_features_exclude_entire_fold():
    folds = background_folds(SPLIT, TCFG)
    oof0 = oof_feature_sets(MOVIES, SPLIT, TCFG)
    f = 1
    fold_users = [u for u, k in folds.items() if k == f]
    alt = RATINGS.copy()
    alt.loc[alt["userId"].isin(fold_users), "rating"] = np.where(
        alt.loc[alt["userId"].isin(fold_users), "rating"] >= 4, 5.0, 0.5)   # labels kept
    s_alt = data.make_split(MOVIES, alt, seed=0)
    assert s_alt.background_users == SPLIT.background_users
    oof1 = oof_feature_sets(MOVIES, s_alt, TCFG)
    assert np.allclose(oof0[f]["features"].to_numpy(), oof1[f]["features"].to_numpy())
    other = (f + 1) % TCFG.n_folds
    assert not np.allclose(oof0[other]["features"].to_numpy(), oof1[other]["features"].to_numpy())


def test_support_query_disjoint_nested_and_explicit():
    bg = SPLIT.background_ratings
    for uid, grp in list(bg.groupby("userId"))[:20]:
        prev = set()
        for b in TCFG.budgets:
            sq = support_query(grp, uid, b, CFG, TCFG)
            if sq is None:
                continue
            sup, qry = sq
            assert len(sup) == b and not set(sup) & set(qry)
            assert prev <= set(sup)                               # nested supports
            prev = set(sup)
            r = grp.set_index("movieId")["rating"]
            assert (r.loc[sup] >= 4).all()
            assert ((r.loc[qry] >= 4) | (r.loc[qry] <= 2)).all()  # no neutral / unrated
            assert set(qry) | set(sup) == set(r.index[(r >= 4) | (r <= 2)])


def test_rows_reproducible_and_logged():
    a, la = build_supervision(MOVIES, SPLIT, 20, TCFG)
    b, lb = build_supervision(MOVIES, SPLIT, 20, TCFG)
    pd.testing.assert_frame_equal(a, b)
    assert la == lb and la["rows"] == len(a) and la["eligible_users"] > 0
    assert la["query_positive_rows"] + la["query_negative_rows"] == la["rows"]
    assert set(a["userId"]) <= set(SPLIT.background_users)


def test_query_target_rating_does_not_change_its_own_predictors():
    rows, _ = build_supervision(MOVIES, SPLIT, 10, TCFG)
    row = rows.iloc[7]
    uid, mid, old = int(row.userId), int(row.movieId), float(row.rating)
    new = 5.0 if old >= 4 else 0.5 if old != 0.5 else 1.0          # same label class
    alt = RATINGS.copy()
    alt.loc[(alt.userId == uid) & (alt.movieId == mid), "rating"] = new
    s_alt = data.make_split(MOVIES, alt, seed=0)
    rows2, _ = build_supervision(MOVIES, s_alt, 10, TCFG)
    r2 = rows2[(rows2.userId == uid) & (rows2.movieId == mid)].iloc[0]
    cols = D2_COLS + ["q", "covered", "fold"]
    assert np.allclose(row[cols].astype(float).to_numpy(), r2[cols].astype(float).to_numpy())
    assert float(r2.rating) == new


# ---------------- Part 2: trainer and coefficient store ----------------

def test_evaluation_ratings_cannot_change_coefficients():
    alt = RATINGS.copy()
    m = alt["userId"].isin(set(SPLIT.users))
    r = alt.loc[m, "rating"]
    alt.loc[m, "rating"] = np.where(r >= 4, 5.0, np.where(r <= 2, 0.5, 3.0))   # labels kept
    store2, s2 = _store(alt)
    assert s2.background_users == SPLIT.background_users
    for k, v in STORE.entries.items():
        assert np.allclose(v.coef, store2.entries[k].coef), k
    assert np.allclose(SPLIT.features.to_numpy(), s2.features.to_numpy())


def test_training_reproducible_and_per_budget():
    store2, _ = _store()
    for k, v in STORE.entries.items():
        assert v.coef == store2.entries[k].coef
    assert STORE.fingerprint == store2.fingerprint
    budgets = {v.budget for v in STORE.entries.values()}
    assert budgets == set(TCFG.budgets)


def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.random((400, 8)), columns=D2_COLS)
    rows["q"] = rng.normal(size=400)
    w = np.array([0.5, 0.1, 0.3, 0.0, 0.2, 0.05, 0.02, 0.01])
    rows["rating"] = -(rows[D2_COLS].to_numpy() @ w) + 0.4 * rows["q"] + 3.0
    c = fit_coefficients(rows, "learned_quadratic", "full8")
    assert np.allclose(c, np.r_[w, 0.4, 3.0])
    rows["rating"] = -0.07 * rows[D2_COLS[:6]].sum(axis=1) + 0.3 * rows["q"] + 3.5
    assert np.allclose(fit_coefficients(rows, "hybrid", "content6"), [-0.07, 0.3, 3.5])


def test_nonneg_weights_and_nnls():
    import itertools
    rng = np.random.default_rng(1)
    A = rng.normal(size=(60, 4))
    b = A @ np.array([0.7, -0.4, 1.2, -0.1]) + 0.05 * rng.normal(size=60)
    best, best_res = None, np.inf                               # brute force over active sets
    for k in range(5):
        for S in itertools.combinations(range(4), k):
            x = np.zeros(4)
            if S:
                x[list(S)] = np.linalg.lstsq(A[:, list(S)], b, rcond=None)[0]
            if np.all(x >= -1e-12) and np.sum((A @ x - b) ** 2) < best_res:
                best, best_res = x, np.sum((A @ x - b) ** 2)
    assert np.allclose(_nnls(A, b), best, atol=1e-8)
    for v in STORE.entries.values():
        if v.nonneg:
            assert all(c >= 0 for c in v.coef[:-2])


def test_store_roundtrip_and_fingerprint_guard():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "coef.json"
        STORE.save(p)
        back = CoefficientStore.load(p, expected_fingerprint=STORE.fingerprint)
        assert back.entries.keys() == STORE.entries.keys()
        try:
            CoefficientStore.load(p, expected_fingerprint="0" * 16)
        except ValueError:
            pass
        else:
            raise AssertionError("loaded coefficients trained on different data")
    assert STORE.fingerprint == data_fingerprint(MOVIES, RATINGS, CFG, TCFG)


# ---------------- official models ----------------

def test_trained_models_need_store_and_budget():
    for name in TRAINED:
        try:
            make_official_model(name)
        except ValueError:
            continue
        raise AssertionError(f"{name} built without trained coefficients")


def test_formulas_match_original_definitions():
    rng = np.random.default_rng(2)
    Xp, Xi = rng.normal(size=(20, 8)), rng.normal(size=(30, 8))
    a, b, c = -0.06, 0.33, 3.7
    h = HybridModel(coef=(a, b, c)).fit(Xp).score(Xi)
    lq = LearnedQuadraticModel(np.r_[np.full(8, -a), b, c]).fit(Xp).score(Xi)
    assert np.allclose(h, lq)                                   # LQ with equal weights = Hybrid
    h6 = HybridSubsetModel((a, b, c), "content6").fit(Xp).score(Xi)
    mu = Xp.mean(0)
    assert np.allclose(h6, a * ((Xi[:, :6] - mu[:6]) ** 2).sum(1) + b * Xi[:, 7] + c)
    e = HybridModel(coef=(-1, 0, 0)).fit(Xp).score(Xi)
    assert np.allclose(e, EuclideanModel().fit(Xp).score(Xi))
    m = make_official_model("hybrid_full8", STORE, budget=20)
    assert type(m) is HybridModel                                # the unchanged original class


def test_end_to_end_synthetic_smoke():
    users = SPLIT.eligible_users(budget=20, role="validation")
    for name in list(TRAINED) + ["mean_rating", "euclidean"]:
        res = evaluate_users(SPLIT, lambda n=name: make_official_model(n, STORE, budget=20), users, 20, label=name)
        assert len(res) == len(users) and res["auc"].notna().all(), name
