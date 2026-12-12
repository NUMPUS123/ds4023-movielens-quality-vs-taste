"""Correctness checks 1-7 of DESIGN.md on the real data (B20). Run: python -B check_correctness.py"""

import sys
import traceback

import numpy as np

import ub_ols as U
import data
import experiments as X
from official_models import make_official_model
from training import CoefficientStore, coef_key, data_fingerprint, design_matrix, fit_coefficients
from background_training import TrainingConfig

MOVIES, RATINGS = data.load_movielens(X.DATA_DIR)
SPLIT = data.make_split(MOVIES, RATINGS, seed=0)
STORE, ROWS, W = U.train_store(MOVIES, RATINGS, SPLIT)
ORIG = CoefficientStore.load(X.ART / "coefficients.json",          # original, read-only
                             expected_fingerprint=data_fingerprint(MOVIES, RATINGS, SPLIT.config, TrainingConfig()))


def check_1_equal_user_totals():
    tot = (__import__("pandas").Series(W).groupby(ROWS["userId"].to_numpy()).sum())
    N, Un = len(ROWS), ROWS["userId"].nunique()
    assert np.allclose(tot.to_numpy(), N / Un, rtol=0, atol=1e-9), (tot.min(), tot.max(), N / Un)
    print(f"   users {Un}, rows {N}, per-user total {tot.min():.6f}..{tot.max():.6f} (N/U = {N / Un:.6f})")


def check_2_total_weight_and_query_only():
    assert np.isclose(W.sum(), len(ROWS), rtol=0, atol=1e-8) and abs(W.mean() - 1) < 1e-12
    assert set(ROWS["userId"]) <= set(SPLIT.background_users) and not set(ROWS["userId"]) & set(SPLIT.users)
    print(f"   total weight {W.sum():.9f} = N {len(ROWS)}; mean weight {W.mean():.15f}; rows are background Query rows only")


def check_3_uniform_reproduces_original():
    one = np.ones(len(ROWS))
    worst_stored = 0.0
    for kind, dist, r in U.SPECS:
        a = U.fit_weighted(ROWS, kind, dist, r, one)
        b = fit_coefficients(ROWS, kind, dist, ridge=r)
        assert np.array_equal(a, b), (kind, r, np.max(np.abs(a - b)))           # same solver, bit-identical
        stored = np.array(ORIG.get(kind, dist, U.BUDGET, r).coef)
        worst_stored = max(worst_stored, float(np.max(np.abs(a - stored))))
        assert np.allclose(a, stored, rtol=0, atol=1e-12), (kind, r, np.max(np.abs(a - stored)))
    print(f"   uniform weights == training.fit_coefficients bit-for-bit; max |diff| vs stored original "
          f"coefficients {worst_stored:.1e}")


def check_4_intercept_unpenalised():
    for kind, dist, r in U.SPECS:
        c0 = U.fit_weighted(ROWS, kind, dist, r, W)
        c1 = U.fit_weighted(ROWS.assign(rating=ROWS["rating"] + 0.75), kind, dist, r, W)
        assert np.allclose(c1[:-1], c0[:-1], atol=1e-10) and np.isclose(c1[-1] - c0[-1], 0.75, atol=1e-10), (kind, r)
    print("   rating + 0.75 shifts only the intercept, by 0.75, for every spec")


def check_5_layout_and_interface():
    assert STORE.fingerprint == ORIG.fingerprint
    for k, v in STORE.entries.items():
        assert k in ORIG.entries and len(v.coef) == len(ORIG.entries[k].coef), k
    u = SPLIT.users[SPLIT.eligible_users(20, "validation")[0]]
    for name, r in (("hybrid_full8", 0.0), ("learned_quadratic_full8", 100.0)):
        m = make_official_model(name, STORE, budget=20, ridge=r)
        s = m.fit(SPLIT.X(u.history(20))).score(SPLIT.X(u.test_movie_ids))
        assert s.shape == (len(u.test_movie_ids),) and np.all(np.isfinite(s))
    print(f"   keys and coefficient lengths match the original store ({len(STORE.entries)} entries); "
          "fit()/score() work; same data fingerprint")


def check_6_no_validation_or_test_ratings():
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for uid in SPLIT.users:
        idx = alt.index[alt["userId"] == uid]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    assert s2.background_users == SPLIT.background_users
    assert s2.features.equals(SPLIT.features)                                    # movie statistics unchanged
    store2, rows2, w2 = U.train_store(MOVIES, alt, s2)
    assert rows2.equals(ROWS) and np.array_equal(w2, W)
    for k, v in STORE.entries.items():
        assert v.coef == store2.entries[k].coef, k
    print("   permuting all validation/test users' ratings: partition, features, rows, weights and "
          "coefficients bit-identical")


def check_7_finite_and_reproducible():
    store2, _, w2 = U.train_store(MOVIES, RATINGS, SPLIT)
    assert np.array_equal(w2, W)
    for k, v in STORE.entries.items():
        assert np.all(np.isfinite(v.coef)) and v.coef == store2.entries[k].coef, k
    print("   all coefficients finite; retraining bit-identical")


if __name__ == "__main__":
    passed = failed = 0
    for name in sorted(n for n in dir() if n.startswith("check_")):
        try:
            print(name)
            globals()[name]()
            passed += 1
            print("   PASS")
        except Exception:
            failed += 1
            print("   FAIL")
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
