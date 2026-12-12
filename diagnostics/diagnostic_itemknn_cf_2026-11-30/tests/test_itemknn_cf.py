"""Correctness checks 1-7 of DESIGN.md section 8 (check 8's protected-file part is a hash comparison).

    python -B tests/test_itemknn_cf.py        # log -> outputs/check_log.txt
"""

import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import itemknn as K                                                  # noqa: E402
import evalcf as E                                                   # noqa: E402
import calibrate as CAL                                              # noqa: E402
import data                                                          # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import TrainingConfig, background_folds    # noqa: E402
from evaluate import roc_auc, summarize                              # noqa: E402
from official_models import make_official_model                     # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

MOVIES, RATINGS, SPLITS = X.load_all()
SPLIT = SPLITS[0]
POS = SPLIT.config.pos_threshold
STORE = CoefficientStore.load(X.ART / "coefficients.json",
                              expected_fingerprint=data_fingerprint(MOVIES, RATINGS, SPLIT.config, TrainingConfig()))
KNN = K.ItemKNN(SPLIT.background_ratings, POS)
SC = json.loads((K.HERE / "outputs" / "scales.json").read_text())
VAL = SPLIT.eligible_users(budget=K.BUDGET, role="validation")


def same_knn(a, b):
    return a.fingerprint() == b.fingerprint()


def check_1_alpha0_reproduces_original():
    sc = E.all_scores(SPLITS, STORE, KNN)
    rows = []
    for (seed, uid), s in sc.items():
        u = SPLITS[seed].users[uid]
        ref = make_official_model("learned_quadratic_full8", STORE, budget=20, ridge=100.0).fit(
            SPLITS[seed].X(u.history(20))).score(SPLITS[seed].X(u.test_movie_ids))
        assert np.array_equal(s[0.0], ref) and np.array_equal(s["lq"], ref)
        rows.append({"seed": seed, "userId": uid, "budget": 20, "label": "a0", "auc": roc_auc(u.test_labels, s[0.0])})
    m = float(summarize(pd.DataFrame(rows)).iloc[0]["mean"])
    fz = json.loads((X.ART / "frozen_config.json").read_text())["selection_scores"]["lq ridge=100"]
    assert abs(m - fz) <= 1e-12, (m, fz)
    print(f"   α=0 scores == official LQ λ=100 scores bit-for-bit ({len(sc)} user×seed); mean AUC {m!r} vs frozen "
          f"{fz!r} (|Δ| {abs(m - fz):.1e})")


def check_2_no_eval_ratings_in_training_matrix():
    assert set(KNN.users) <= set(SPLIT.background_users)
    liked_bg = set(SPLIT.background_ratings.loc[SPLIT.background_ratings.rating >= POS, "userId"])
    assert set(KNN.users) == liked_bg
    ev = set(SPLIT.users)
    assert not set(KNN.users) & ev
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for uid in SPLIT.users:
        idx = alt.index[alt.userId == uid]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    assert s2.background_ratings.equals(SPLIT.background_ratings)
    assert same_knn(K.ItemKNN(s2.background_ratings, POS), KNN)
    rows2, _ = CAL.calibration_rows(MOVIES, s2, STORE)
    assert CAL.scales(rows2) == {k: SC[k] for k in ("lq_scale", "cf_scale", "ratio_lq_over_cf", "zero_variance_guard_triggered")}
    print(f"   matrix users ({len(KNN.users)}) = background users with ≥1 like, none of the {len(ev)} evaluation users; "
          "permuting all validation/test ratings leaves matrix, similarities and scales identical")


def check_3_oof_excludes_target_fold():
    folds = background_folds(SPLIT, TrainingConfig())
    bg = SPLIT.background_ratings
    rng = np.random.default_rng(7)
    for f in range(5):
        fu = {u for u, k in folds.items() if k == f}
        knn_f = K.ItemKNN(bg[~bg.userId.isin(fu)], POS)
        assert not set(knn_f.users) & fu
        alt = bg.copy()
        idx = alt.index[alt.userId.isin(fu)]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
        assert same_knn(K.ItemKNN(alt[~alt.userId.isin(fu)], POS), knn_f)
    rows, meta = CAL.calibration_rows(MOVIES, SPLIT, STORE)
    ref = pd.read_csv(K.HERE / "outputs" / "calibration_rows.csv")
    assert np.array_equal(rows.cf.to_numpy(), ref.cf.to_numpy()) and np.array_equal(rows.lq.to_numpy(), ref.lq.to_numpy())
    print("   every fold-f matrix has no fold-f user; permuting fold-f users' ratings leaves it unchanged (5 folds); "
          "calibration rows recomputed identically")


def check_4_profiles_use_only_history():
    n = 0
    for uid in VAL:
        u = SPLIT.users[uid]
        h, c = u.history(20), u.test_movie_ids
        got = KNN.score(h, c)
        for i, m in enumerate(c):
            if int(m) not in KNN.pos:
                assert got[i] == 0.0
                continue
            row = KNN.S[KNN.pos[int(m)]]
            nb = dict(zip(KNN.items[row.indices].tolist(), row.data.tolist()))
            direct = sum(nb.get(int(x), 0.0) for x in h) / len(h)
            assert abs(direct - got[i]) <= 1e-15
            n += 1
        assert np.array_equal(E.user_scores(SPLIT, uid, STORE, KNN)["cf"], got)      # pipeline uses exactly u.history(20)
    sensitive = sum(np.any(KNN.score(np.r_[SPLIT.users[uid].history(20), SPLIT.users[uid].train_pos_pool[20:25]],
                                     SPLIT.users[uid].test_movie_ids) != KNN.score(SPLIT.users[uid].history(20),
                                                                                    SPLIT.users[uid].test_movie_ids))
                    for uid in VAL if len(SPLIT.users[uid].train_pos_pool) > 20)
    print(f"   cf equals a direct sum over the L20 history only ({n} known candidates, |Δ| ≤ 1e-15); unknown candidates "
          f"score 0; the pipeline's cf equals the score from u.history(20) for all 67 users; adding further liked "
          f"movies to the history argument changes cf for {sensitive} users (the argument matters, and only L20 is passed); "
          "background rows use Support only (asserted disjoint from Query in calibrate.py)")


def check_5_heldout_labels_do_not_matter():
    base = E.all_scores({0: SPLIT}, STORE, KNN)
    for uid in VAL:
        u = SPLIT.users[uid]
        saved = u.test_labels.copy()
        u.test_labels[:] = 1 - saved                                      # flip labels in place
        try:
            s = E.user_scores(SPLIT, uid, STORE, KNN)
        finally:
            u.test_labels[:] = saved
        assert all(np.array_equal(s[k], base[(0, uid)][k]) for k in s)
    alt = RATINGS.copy()
    for uid in VAL:
        u = SPLIT.users[uid]
        for m in u.test_movie_ids:
            i = alt.index[(alt.userId == uid) & (alt.movieId == m)][0]
            r = alt.at[i, "rating"]
            alt.at[i, "rating"] = (5.0 if r == 4.0 else 4.0) if r >= 4 else (2.0 if r == 0.5 else 0.5)
    s2 = data.make_split(MOVIES, alt, seed=0)
    for uid in VAL:
        assert np.array_equal(SPLIT.users[uid].test_labels, s2.users[uid].test_labels)
    other = E.all_scores({0: s2}, STORE, K.ItemKNN(s2.background_ratings, POS))
    assert all(all(np.array_equal(other[k][j], base[k][j]) for j in base[k]) for k in base)
    print("   flipping held-out labels in place, and changing held-out rating values with labels kept: every score "
          "(Quality, LQ, cf, all blends) identical")


def check_6_missing_coverage_gives_lq():
    uid = VAL[0]
    u = SPLIT.users[uid]
    h, c = u.history(20), u.test_movie_ids
    lq = make_official_model("learned_quadratic_full8", STORE, budget=20, ridge=100.0).fit(SPLIT.X(h)).score(SPLIT.X(c))
    fake_hist = np.arange(-20, 0)                                         # no movie known to the matrix
    cf = KNN.score(fake_hist, c)
    assert np.all(cf == 0) and all(np.array_equal(K.blend(lq, cf, a, SC["ratio_lq_over_cf"]), lq) for a in K.ALPHAS)
    cf2 = KNN.score(h, np.r_[c, -1])
    assert cf2[-1] == 0
    sc = E.all_scores(SPLITS, STORE, KNN)
    n0 = 0
    for k, s in sc.items():
        z = s["cf"] == 0
        n0 += int(z.sum())
        assert all(np.array_equal(s[a][z], s["lq"][z]) for a in K.ALPHAS)
    r0, g = K.ratio(1.0, 0.0)
    assert r0 == 0.0 and g and np.array_equal(K.blend(lq, np.ones_like(lq), 1.0, r0), lq)
    print(f"   unknown history -> cf 0 -> every blend == LQ exactly; unknown candidate -> 0; on real data all {n0} "
          "zero-cf candidates keep the exact LQ score at every α; zero-variance guard -> ratio 0 -> LQ")


def check_7_matches_original_evaluation():
    ref = pd.read_csv(X.REP / "e1_validation_per_user.csv")
    sc = E.all_scores(SPLITS, STORE, KNN)
    rows = []
    for (seed, uid), s in sc.items():
        u = SPLITS[seed].users[uid]
        for lab, key in (("LearnedQuad full8+q", "lq"), ("Quality (mean_rating)", "quality")):
            rows.append({"seed": seed, "userId": uid, "label": lab, "auc": roc_auc(u.test_labels, s[key]),
                         "n_test_pos": int(u.test_labels.sum()), "n_test_neg": int((1 - u.test_labels).sum())})
    m = pd.DataFrame(rows).merge(ref, on=["seed", "userId", "label"], suffixes=("", "_o"))
    assert len(m) == 2 * 201 and (m.auc == m.auc_o).all()
    assert (m.n_test_pos == m.n_test_pos_o).all() and (m.n_test_neg == m.n_test_neg_o).all()
    assert all(SPLITS[s].eligible_users(20, "validation") == VAL for s in SPLITS) and len(VAL) == 67
    print("   67 users × seeds 0-2; per-user LQ and Quality AUCs and positive/negative counts equal "
          "reports/e1_validation_per_user.csv exactly (402 rows)")


def check_8_deterministic():
    a = E.all_scores(SPLITS, STORE, K.ItemKNN(SPLIT.background_ratings, POS))
    b = E.all_scores(SPLITS, STORE, K.ItemKNN(SPLIT.background_ratings, POS))
    assert all(all(np.array_equal(a[k][j], b[k][j]) for j in a[k]) for k in a)
    assert all(all(np.all(np.isfinite(v)) for v in a[k].values()) for k in a)
    print("   two complete rebuilds (matrix, similarities, all scores) bit-identical; all scores finite")


if __name__ == "__main__":
    passed = failed = 0
    for name in sorted(n for n in dir() if n.startswith("check_")):
        print(name, flush=True)
        try:
            globals()[name]()
            passed += 1
            print("   PASS", flush=True)
        except Exception:
            failed += 1
            print("   FAIL", flush=True)
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
