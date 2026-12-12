"""Pairwise-revision tests: within-user pairs, leakage boundaries, user balance,
gradients, intercept cancellation, convergence, reproducibility, interface."""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import data
from background_training import D2_COLS, TrainingConfig, build_supervision, support_query
from evaluate import evaluate_users, roc_auc
from official_models import TRAINED, LearnedQuadraticModel, make_official_model
from training import (OBJ_OLS, OBJ_PAIRWISE, CoefficientStore, design_matrix, fit_pairwise,
                      pair_data, pairwise_objective, train_official)

MOVIES, RATINGS = data.make_synthetic_movielens(n_users=150, n_movies=500, seed=3)
SPLIT = data.make_split(MOVIES, RATINGS, seed=0)
TCFG = TrainingConfig()
ROWS, _ = build_supervision(MOVIES, SPLIT, 10, TCFG)
STORE = train_official(MOVIES, RATINGS, SPLIT, TCFG)


def _toy_rows(seed=0, n_users=12):
    """Small synthetic Query rows with a known preference direction."""
    rng = np.random.default_rng(seed)
    frames = []
    theta = np.r_[np.linspace(0.2, 1.0, 8), 0.8]                 # (w, beta)
    for u in range(n_users):
        n = rng.integers(8, 30)
        d2 = rng.random((n, 8)) * 2
        q = rng.normal(size=n)
        s = -(d2 @ theta[:8]) + theta[8] * q + rng.logistic(size=n)
        lab = (s > np.median(s)).astype(int)
        lab[0], lab[1] = 1, 0                                     # both classes present
        df = pd.DataFrame(d2, columns=D2_COLS)
        df.insert(0, "userId", 1000 + u)
        df.insert(1, "label", lab)
        df["q"] = q
        frames.append(df)
    return pd.concat(frames, ignore_index=True), theta


# ---------------- pair construction and leakage boundaries ----------------

def test_pairs_are_same_user_positive_negative():
    D, wts, info = pair_data(ROWS, "learned_quadratic", "full8")
    Z = design_matrix(ROWS, "learned_quadratic", "full8")[:, :-1]
    expect, k = [], 0
    for u, g in ROWS.groupby("userId", sort=False):
        P, N = Z[g.index[g.label == 1]], Z[g.index[g.label == 0]]
        block = (P[:, None, :] - N[None, :, :]).reshape(-1, Z.shape[1])
        assert np.array_equal(D[k:k + len(block)], block)          # exactly pos - neg of this user
        assert (info["pair_user"][k:k + len(block)] == u).all()
        k += len(block)
        expect.append(len(P) * len(N))
    assert k == len(D) == sum(expect) == info["n_pairs"]           # no cross-user pair exists


def test_pairs_use_background_query_rows_only():
    _, _, info = pair_data(ROWS, "hybrid", "full8")
    assert set(info["pair_user"]) <= set(SPLIT.background_users)
    assert not set(info["pair_user"]) & set(SPLIT.users)           # no validation / test user
    bg = SPLIT.background_ratings
    for uid, grp in list(bg.groupby("userId"))[:25]:
        sq = support_query(grp, int(uid), 10, SPLIT.config, TCFG)
        if sq is None:
            continue
        sup, qry = sq
        mids = set(ROWS.loc[ROWS.userId == uid, "movieId"])
        assert mids == set(qry) and not mids & set(sup)            # pairs never contain a Support movie


def test_equal_total_weight_per_user():
    for kind in ("hybrid", "learned_quadratic"):
        _, wts, info = pair_data(ROWS, kind, "full8")
        per_user = pd.Series(wts).groupby(info["pair_user"]).sum()
        assert np.allclose(per_user.to_numpy(), 1.0 / info["n_users"])
        assert np.isclose(wts.sum(), 1.0)
        assert info["n_users"] == ROWS.userId.nunique()


def test_validation_and_test_ratings_cannot_change_pairwise_coefficients():
    # Permute every validation/test user's ratings over that user's own movies: which movies they
    # like changes, but each user's class counts (hence eligibility and the partition) do not.
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for u in SPLIT.users:
        idx = alt.index[alt.userId == u]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    s2 = data.make_split(MOVIES, alt, seed=0)
    assert s2.background_users == SPLIT.background_users
    assert not alt.equals(RATINGS)
    store2 = train_official(MOVIES, alt, s2, TCFG)
    for k, v in STORE.entries.items():
        assert v.coef == store2.entries[k].coef, k                  # bit-identical


# ---------------- objective, gradient, intercept ----------------

def test_gradient_and_hessian_match_finite_differences():
    rows, _ = _toy_rows()
    for kind in ("hybrid", "learned_quadratic"):
        D, wts, _ = pair_data(rows, kind, "full8")
        rng = np.random.default_rng(5)
        th = rng.normal(size=D.shape[1]) * 0.3
        lam = 0.01
        f, g, H = pairwise_objective(th, D, wts, lam)
        eps = 1e-6
        num_g = np.array([(pairwise_objective(th + eps * e, D, wts, lam)[0]
                           - pairwise_objective(th - eps * e, D, wts, lam)[0]) / (2 * eps) for e in np.eye(len(th))])
        num_H = np.array([(pairwise_objective(th + eps * e, D, wts, lam)[1]
                           - pairwise_objective(th - eps * e, D, wts, lam)[1]) / (2 * eps) for e in np.eye(len(th))])
        assert np.allclose(g, num_g, atol=1e-7, rtol=1e-6)
        assert np.allclose(H, num_H, atol=1e-6, rtol=1e-5)


def test_loss_matches_direct_definition():
    rows, _ = _toy_rows(seed=1, n_users=4)
    D, wts, _ = pair_data(rows, "learned_quadratic", "full8")
    th = np.r_[np.full(8, 0.3), 0.5]
    lam = 0.05
    Z = design_matrix(rows, "learned_quadratic", "full8")[:, :-1]
    per_user = []
    for _, g in rows.groupby("userId", sort=False):
        s = Z[g.index] @ th
        sp, sn = s[g.label.to_numpy() == 1], s[g.label.to_numpy() == 0]
        per_user.append(np.mean(np.log1p(np.exp(-(sp[:, None] - sn[None, :])))))
    direct = np.mean(per_user) + lam * th @ th
    assert np.isclose(pairwise_objective(th, D, wts, lam)[0], direct)


def test_intercept_cancels():
    Zfull = design_matrix(ROWS, "learned_quadratic", "full8")
    D, _, _ = pair_data(ROWS.assign(), "learned_quadratic", "full8")
    assert D.shape[1] == Zfull.shape[1] - 1                         # intercept column not in theta
    assert np.allclose(Zfull[:, -1], 1.0)                           # its pair difference is 1 - 1 = 0
    c = STORE.get("learned_quadratic", "full8", 20)
    assert c.coef[-1] == 0.0                                        # exported bias
    rng = np.random.default_rng(0)
    Xp, Xi = rng.normal(size=(20, 8)), rng.normal(size=(40, 8))
    y = rng.integers(0, 2, 40)
    y[:2] = [0, 1]
    a = LearnedQuadraticModel(c.coef).fit(Xp).score(Xi)
    b = LearnedQuadraticModel(np.r_[c.coef[:-1], 3.7]).fit(Xp).score(Xi)
    assert np.allclose(b - a, 3.7) and roc_auc(y, a) == roc_auc(y, b)


def test_stable_for_extreme_margins():
    rows, _ = _toy_rows(seed=2)
    D, wts, _ = pair_data(rows, "learned_quadratic", "full8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                  # overflow would raise
        for scale in (1e3, -1e3, 1e6):
            f, g, H = pairwise_objective(np.full(D.shape[1], scale), D, wts, 0.0)
            assert np.isfinite(f) and np.all(np.isfinite(g)) and np.all(np.isfinite(H))


# ---------------- solver ----------------

def test_converges_finite_reproducible_and_recovers_direction():
    rows, theta = _toy_rows(seed=3, n_users=60)
    c1, info = fit_pairwise(rows, "learned_quadratic", "full8", lam=1e-4)
    c2, _ = fit_pairwise(rows, "learned_quadratic", "full8", lam=1e-4)
    assert np.array_equal(c1, c2) and np.all(np.isfinite(c1)) and c1[-1] == 0.0
    assert info["converged"] and info["grad_norm"] <= 1e-9 and info["monotone"]
    assert info["second_start_max_abs_diff"] <= 1e-6
    cos = c1[:-1] @ theta / np.linalg.norm(c1[:-1]) / np.linalg.norm(theta)
    assert cos > 0.95                                               # the known direction is recovered


def test_lambda_zero_and_sign_constraint_rejected():
    for bad in (0.0, -1.0):
        try:
            fit_pairwise(ROWS, "hybrid", "full8", lam=bad)
        except ValueError:
            continue
        raise AssertionError("lam <= 0 accepted")
    try:
        train_official(MOVIES, RATINGS, SPLIT, TCFG, specs=[("learned_quadratic", "full8", 0.01, True)], budgets=(20,))
    except ValueError:
        pass
    else:
        raise AssertionError("sign-constrained pairwise variant accepted")


def test_real_training_logs_convergence_per_budget():
    assert STORE.objective == OBJ_PAIRWISE
    assert {v.budget for v in STORE.entries.values()} == set(TCFG.budgets)
    for v in STORE.entries.values():
        m = v.meta
        assert m["converged"] and m["monotone"] and m["second_start_max_abs_diff"] <= 1e-6
        assert np.all(np.isfinite(v.coef)) and v.coef[-1] == 0.0


# ---------------- interface ----------------

def test_fit_score_interface_and_store_roundtrip():
    users = SPLIT.eligible_users(budget=20, role="validation")
    for name in TRAINED:
        m = make_official_model(name, STORE, budget=20)             # single penalty in store -> resolved
        res = evaluate_users(SPLIT, lambda n=name: make_official_model(n, STORE, budget=20), users, 20, label=name)
        assert len(res) == len(users) and res["auc"].notna().all(), name
        u = SPLIT.users[users[0]]
        s = m.fit(SPLIT.X(u.history(20))).score(SPLIT.X(u.test_movie_ids))
        assert s.shape == (len(u.test_movie_ids),) and np.all(np.isfinite(s))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.json"
        STORE.save(p)
        back = CoefficientStore.load(p, expected_fingerprint=STORE.fingerprint, expected_objective=OBJ_PAIRWISE)
        assert {k: v.coef for k, v in back.entries.items()} == {k: v.coef for k, v in STORE.entries.items()}
        try:
            CoefficientStore.load(p, expected_objective=OBJ_OLS)
        except ValueError:
            pass
        else:
            raise AssertionError("pairwise file accepted as OLS")


def test_original_ols_path_still_available():
    ols = train_official(MOVIES, RATINGS, SPLIT, TCFG, specs=[("hybrid", "full8", 0.0, False)], budgets=(20,),
                         objective=OBJ_OLS)
    v = ols.get("hybrid", "full8", 20, 0.0)
    assert ols.objective == OBJ_OLS and "train_rmse" in v.meta
