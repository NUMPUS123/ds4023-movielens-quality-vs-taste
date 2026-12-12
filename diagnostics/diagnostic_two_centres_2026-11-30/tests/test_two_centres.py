"""Correctness checks 1-9 of DESIGN.md section 7 (check 10 = protected-file hashes, done separately).

    python -B tests/test_two_centres.py        # log -> outputs/check_log.txt
"""

import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import twoc as T                                                     # noqa: E402
import data                                                          # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import D2_COLS, TrainingConfig, build_supervision, oof_feature_sets  # noqa: E402
from official_models import make_official_model                     # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

MOVIES, RATINGS, SPLITS = X.load_all()
SPLIT = SPLITS[0]
TCFG = TrainingConfig()
ORIG = CoefficientStore.load(X.ART / "coefficients.json",
                             expected_fingerprint=data_fingerprint(MOVIES, RATINGS, SPLIT.config, TCFG))
OOF = oof_feature_sets(MOVIES, SPLIT, TCFG)
BASE, BASE_LOG = build_supervision(MOVIES, SPLIT, T.BUDGET, TCFG, oof=OOF)
ROWS2, LOG2, INFO2 = T.training_rows(MOVIES, SPLIT, 2, TCFG, oof=OOF)
COEF2 = T.train(ROWS2)
VAL = SPLIT.eligible_users(budget=T.BUDGET, role="validation")


def stored(kind, lam):
    return np.array(ORIG.get(kind, "full8", T.BUDGET, lam).coef)


def all_predictions(splits, coefs, k=2):
    out = {}
    for seed, s in splits.items():
        for uid in s.eligible_users(T.BUDGET, "validation"):
            u = s.users[uid]
            Xh, Xt = s.X(u.history(T.BUDGET)), s.X(u.test_movie_ids)
            m = {"euclidean": T.TwoCentre("euclidean", k=k).fit(Xh), "hybrid": T.TwoCentre("hybrid", coefs["hybrid"], k).fit(Xh)}
            m.update({lam: T.TwoCentre("learned_quadratic", coefs[lam], k).fit(Xh) for lam in T.GRID})
            C = m["euclidean"].C_
            out[(seed, uid)] = {"C": C, "a": T.assign(Xt, C), **{key: mm.score(Xt) for key, mm in m.items()}}
    return out


def check_1_k1_reproduces_original():
    r1, log1, _ = T.training_rows(MOVIES, SPLIT, 1, TCFG, oof=OOF)
    assert r1.equals(BASE), "k=1 rows differ from build_supervision"
    c1 = T.train(r1)
    dev_c = max(np.max(np.abs(c1["hybrid"] - stored("hybrid", 0.0))),
                *(np.max(np.abs(c1[lam] - stored("learned_quadratic", lam))) for lam in T.GRID))
    assert dev_c <= 1e-12, dev_c
    exact_c = np.array_equal(c1["hybrid"], stored("hybrid", 0.0)) and all(
        np.array_equal(c1[lam], stored("learned_quadratic", lam)) for lam in T.GRID)
    dev_p, n = 0.0, 0
    for seed, s in SPLITS.items():
        for uid in s.eligible_users(T.BUDGET, "validation"):
            u = s.users[uid]
            Xh, Xt = s.X(u.history(T.BUDGET)), s.X(u.test_movie_ids)
            pairs = [(T.TwoCentre("euclidean", k=1), make_official_model("euclidean")),
                     (T.TwoCentre("hybrid", stored("hybrid", 0.0), 1), make_official_model("hybrid_full8", ORIG, budget=20))]
            pairs += [(T.TwoCentre("learned_quadratic", stored("learned_quadratic", lam), 1),
                       make_official_model("learned_quadratic_full8", ORIG, budget=20, ridge=lam)) for lam in T.GRID]
            for mine, ref in pairs:
                a, b = mine.fit(Xh).score(Xt), ref.fit(Xh).score(Xt)
                dev_p = max(dev_p, float(np.max(np.abs(a - b))))
                n += 1
    assert dev_p <= 1e-12, dev_p
    print(f"   k=1: rows == build_supervision (all columns, exact); coefficients vs stored max|Δ| {dev_c:.1e} "
          f"(bit-identical: {exact_c}); predictions vs official models max|Δ| {dev_p:.1e} over {n} user×seed×model fits")


def check_2_assignment_matches_direct_distances():
    n = 0
    for seed, s in SPLITS.items():
        for uid in s.eligible_users(T.BUDGET, "validation"):
            u = s.users[uid]
            Xh, Xt = s.X(u.history(T.BUDGET)), s.X(u.test_movie_ids)
            C, _, _ = T.centres(Xh)
            a = T.assign(Xt, C)
            for i, x in enumerate(Xt):
                d = [sum((float(x[j]) - float(c[j])) ** 2 for j in range(8)) for c in C]
                best = min(range(len(C)), key=lambda k: (d[k], k))
                assert a[i] == best
                n += 1
    print(f"   vectorised nearest-centre assignment == direct per-candidate distance loop on {n} validation candidates")


def check_3_centres_use_only_support():
    oof2 = {}
    rng = np.random.default_rng(5)
    folds = T.background_folds(SPLIT, TCFG)
    sup_by_fold = {f: set() for f in OOF}
    bg = SPLIT.background_ratings
    for uid in INFO2.userId:
        sup, _ = T.support_query(bg[bg.userId == uid], int(uid), T.BUDGET, SPLIT.config, TCFG)
        sup_by_fold[folds[int(uid)]] |= set(sup)
    for f, o in OOF.items():
        F2 = o["features"].copy()
        noise = ~F2.index.isin(list(sup_by_fold[f]))
        F2.loc[noise] = rng.normal(size=(int(noise.sum()), F2.shape[1]))
        oof2[f] = {**o, "features": F2}
    _, _, info_noise = T.training_rows(MOVIES, SPLIT, 2, TCFG, oof=oof2)
    assert all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(INFO2.centres, info_noise.centres))
    for uid in INFO2.userId[:40]:
        sup, _ = T.support_query(bg[bg.userId == uid], int(uid), T.BUDGET, SPLIT.config, TCFG)
        S = OOF[folds[int(uid)]]["features"].loc[sup].to_numpy()
        C, _, _ = T.centres(S.copy())
        assert np.array_equal(C, np.array(INFO2.loc[INFO2.userId == uid, "centres"].iloc[0]))
    print(f"   replacing every non-Support movie's features with noise leaves all {len(INFO2)} training centres identical; "
          "centres == a fresh fit on the Support matrix alone (40 users); validation centres: see check 6")


def check_4_folds_and_rows_unchanged():
    keep = ["userId", "fold", "movieId", "rating", "label", "q", "covered"]
    assert ROWS2[keep].equals(BASE[keep]) and len(ROWS2) == len(BASE)
    assert json.loads(json.dumps(LOG2, default=int)) == ORIG.logs["B20"]
    folds = T.background_folds(SPLIT, TCFG)
    assert all(folds[int(u)] == f for u, f in zip(ROWS2.userId, ROWS2.fold))
    assert not ROWS2[D2_COLS].equals(BASE[D2_COLS])                             # only the d2 columns were replaced
    print(f"   {len(ROWS2)} rows, {ROWS2.userId.nunique()} users: membership, order, rating, label, q, fold, covered "
          "identical to build_supervision; B20 log equals the stored training log")


def check_5_no_eval_ratings_in_training():
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for uid in SPLIT.users:
        idx = alt.index[alt.userId == uid]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    assert s2.background_users == SPLIT.background_users and s2.features.equals(SPLIT.features)
    r2, _, i2 = T.training_rows(MOVIES, s2, 2, TCFG)
    assert r2.equals(ROWS2)
    c2 = T.train(r2)
    assert np.array_equal(c2["hybrid"], COEF2["hybrid"]) and all(np.array_equal(c2[l], COEF2[l]) for l in T.GRID)
    print("   permuting every validation/test user's ratings: partition, features, rows and all coefficients bit-identical")


def check_6_heldout_values_do_not_matter():
    alt = RATINGS.copy()
    for uid in VAL:
        u = SPLIT.users[uid]
        for m in u.test_movie_ids:
            i = alt.index[(alt.userId == uid) & (alt.movieId == m)][0]
            r = alt.at[i, "rating"]
            alt.at[i, "rating"] = (5.0 if r == 4.0 else 4.0) if r >= 4 else (2.0 if r == 0.5 else 0.5)
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    assert s2.features.equals(SPLIT.features)
    for uid in VAL:
        a, b = SPLIT.users[uid], s2.users[uid]
        assert np.array_equal(a.test_movie_ids, b.test_movie_ids) and np.array_equal(a.test_labels, b.test_labels)
        assert np.array_equal(a.history(20), b.history(20))
    p1, p2 = all_predictions({0: SPLIT}, COEF2), all_predictions({0: s2}, COEF2)
    assert all(all(np.array_equal(p1[k][f], p2[k][f]) for f in p1[k]) for k in p1)
    print("   changing every held-out rating value (labels kept): features, items, labels, centres, assignments and all "
          "six two-centre predictions identical")


def check_7_degenerate_and_ties():
    v1, v2 = np.r_[np.zeros(7), 1.0], np.r_[np.ones(7), 0.0]
    C, n, fb = T.centres(np.tile(v1, (20, 1)))
    assert fb and len(C) == 1 and np.array_equal(C[0], v1) and n.tolist() == [20]
    C, n, fb = T.centres(np.vstack([np.tile(v2, (10, 1)), np.tile(v1, (10, 1))]))
    assert not fb and n.tolist() == [10, 10] and np.array_equal(C[0], v1) and np.array_equal(C[1], v2)   # lexicographic
    C, n, _ = T.centres(np.vstack([np.tile(v1, (5, 1)), np.tile(v2, (15, 1))]))
    assert n.tolist() == [15, 5] and np.array_equal(C[0], v2)                                          # larger first
    mid = (v1 + v2) / 2
    assert T.assign(mid[None, :], C)[0] == 0 and T.assign(mid[None, :], C[::-1])[0] == 0              # tie -> first
    rng = np.random.default_rng(3)
    S = rng.normal(size=(20, 8))
    a, b = T.centres(S), T.centres(S)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    real_fb = sum(T.centres(s.X(s.users[u].history(20)))[2] for s in SPLITS.values() for u in s.eligible_users(20, "validation"))
    print(f"   identical Support -> 1-centre fallback; two distinct vectors -> 2 centres (lexicographic order on equal "
          f"sizes, larger first otherwise); equidistant candidate -> first centre; repeated fits identical; "
          f"real validation fallbacks: {real_fb}, training fallbacks: {int(INFO2.fallback.sum())}")


def check_8_finite_and_reproducible():
    p1, p2 = all_predictions(SPLITS, COEF2), all_predictions(SPLITS, T.train(T.training_rows(MOVIES, SPLIT, 2, TCFG)[0]))
    assert all(all(np.all(np.isfinite(v)) for kk, v in p1[k].items() if kk not in ("C", "a")) for k in p1)
    assert all(all(np.array_equal(p1[k][f], p2[k][f]) for f in p1[k]) for k in p1)
    print(f"   all scores finite; a second complete run (rows, coefficients, centres, predictions) is bit-identical "
          f"({len(p1)} user×seed)")


def check_9_baseline_reproduces():
    ref = pd.read_csv(X.REP / "e1_validation_per_user.csv")
    labs = {"Quality (mean_rating)": ("mean_rating", 0.0), "Euclidean full8": ("euclidean", 0.0),
            "Hybrid full8+q": ("hybrid_full8", 0.0), "LearnedQuad full8+q": ("learned_quadratic_full8", 100.0),
            "LearnedQuad full8+q ridge0": ("learned_quadratic_full8", 0.0)}
    q = X.run(SPLITS, ORIG, labs, "validation", 20)
    m = q.merge(ref, on=["seed", "userId", "label"], suffixes=("", "_o"))
    assert len(m) == len(q) == 5 * 201 and (m.auc == m.auc_o).all() and (m.n_test_pos == m.n_test_pos_o).all()
    fz = json.loads((X.ART / "frozen_config.json").read_text())["selection_scores"]
    g = X.run(SPLITS, ORIG, {f"lq ridge={l:g}": ("learned_quadratic_full8", l) for l in T.GRID}
              | {"hybrid full8": ("hybrid_full8", 0.0)}, "validation", 20)
    from evaluate import summarize
    s = summarize(g).set_index("label")["mean"]
    dev = max(abs(float(s[k]) - fz[k]) for k in s.index)
    assert dev <= 1e-12, dev
    print(f"   stored-coefficient AUCs equal reports/e1_validation_per_user.csv for Quality, Euclidean, Hybrid full8, "
          f"LQ λ=100 and λ=0 ({len(m)} rows, exact); LQ λ grid and Hybrid means vs frozen selection max|Δ| {dev:.1e}")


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
