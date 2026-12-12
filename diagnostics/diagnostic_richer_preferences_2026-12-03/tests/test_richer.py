"""Correctness checks 1-6 of DESIGN.md section 6 (7 = protected hashes via hash_protected.py).

    python -B tests/test_richer.py        # log -> outputs/check_log.txt
"""
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import richer as RC                                                  # noqa: E402
import data                                                          # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import TrainingConfig, build_supervision, oof_feature_sets  # noqa: E402
from evaluate import roc_auc, summarize                              # noqa: E402
from official_models import make_official_model                     # noqa: E402
from training import CoefficientStore, data_fingerprint, design_matrix  # noqa: E402

RC.design_sha()
MOVIES, RATINGS, SPLITS = X.load_all()
SPLIT = SPLITS[0]
CFG = SPLIT.config
G = RC.fine_genres(MOVIES)
OOF = oof_feature_sets(MOVIES, SPLIT)
FITS = RC.fit_all(MOVIES, SPLIT, G, OOF)
STORE = CoefficientStore.load(X.ART / "coefficients.json",
                              expected_fingerprint=data_fingerprint(MOVIES, RATINGS, CFG, TrainingConfig()))
VAL = [(t, u) for t in X.SEEDS for u in SPLITS[t].eligible_users(budget=20, role="validation")]
ITEMKNN = RC.HERE.parent / "diagnostic_itemknn_cf_2026-11-30" / "outputs"
SAVED_PS = pd.read_csv(ITEMKNN / "validation_per_user_seed.csv")
SAVED_MEANS = json.loads((ITEMKNN / "validation_results.json").read_text())["means_full_precision"]
EXPORT = RC.HERE.parent / "diagnostic_rank_fusion_2026-11-30" / "outputs" / "validation_candidate_scores.npz"
FROZEN = json.loads((X.ART / "frozen_config.json").read_text())["selection_scores"]["lq ridge=100"]


def all_scores(ratings, splits, labels_flip=False):
    out = {}
    for k, (coef, *_ ) in FITS.items():
        sc = RC.Scorer(coef, RC.VARIANTS[k], G)
        for t, uid in VAL:
            u = splits[t].users[uid]
            out[(k, t, uid)] = sc.score(splits[t], RC.user_ratings(ratings, uid), u.history(20), u.test_movie_ids)
    return out


BASE = all_scores(RATINGS, SPLITS)


def check_1_v0_reproduces_original_lq():
    base, _ = build_supervision(MOVIES, SPLIT, 20, oof=OOF)
    X0 = FITS["V0"][2]
    assert np.array_equal(X0, design_matrix(base, "learned_quadratic", "full8"))
    co = np.array(STORE.get("learned_quadratic", "full8", 20, 100.0).coef)
    assert np.abs(FITS["V0"][0] - co).max() <= 1e-10
    rows = []
    for t, uid in VAL:
        u, sp = SPLITS[t].users[uid], SPLITS[t]
        ref = make_official_model("learned_quadratic_full8", STORE, budget=20, ridge=100.0).fit(sp.X(u.history(20))).score(sp.X(u.test_movie_ids))
        assert np.array_equal(BASE[("V0", t, uid)], ref)
        rows.append({"seed": t, "userId": uid, "budget": 20, "label": "V0", "auc": roc_auc(u.test_labels, BASE[("V0", t, uid)])})
    m = float(summarize(pd.DataFrame(rows)).iloc[0]["mean"])
    assert abs(m - FROZEN) <= 1e-12, (m, FROZEN)
    print(f"   V0 rows == build_supervision design (12,517 rows, exact); coef max|Δ| vs stored "
          f"{np.abs(FITS['V0'][0] - co).max():.1e}; scores bit-identical to official LQ (201 user×seeds); mean AUC {m!r} vs frozen {FROZEN!r}")


def check_2_background_only():
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for uid in SPLIT.users:
        idx = alt.index[alt.userId == uid]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    f2 = RC.fit_all(MOVIES, s2, G)
    for k in RC.VARIANTS:
        assert np.array_equal(f2[k][2], FITS[k][2]) and np.array_equal(f2[k][0], FITS[k][0]), k
    print("   permuting every validation/test user's ratings leaves all 5 variants' training rows and coefficients identical")


def check_3_inputs_disjoint_and_correct():
    nmin = 10 ** 9
    for t, uid in VAL:
        u = SPLITS[t].users[uid]
        ur = RC.user_ratings(RATINGS, uid)
        h, c = u.history(20), u.test_movie_ids
        neu = RC.neutral_ids(ur, CFG)
        assert not set(h) & set(c) and not set(neu) & set(c) and not set(neu) & set(h)
        assert set(neu) == set(ur.movieId[(ur.rating >= 2.5) & (ur.rating <= 3.5)])
        w = RC.history_weights(ur, h)
        assert np.array_equal(w, ur.set_index("movieId").loc[h, "rating"].to_numpy() - 3.5) and set(w) <= {0.5, 1.0, 1.5}
        nmin = min(nmin, len(neu))
    print(f"   history, neutral set and candidates pairwise disjoint for 201 user×seeds; neutral = 2.5–3.5 ratings exactly "
          f"(min {nmin} per user); weights = rating − 3.5 ∈ {{0.5, 1.0, 1.5}}")


def check_4_labels_and_heldout_values_do_not_matter():
    for k, (coef, *_ ) in FITS.items():
        sc = RC.Scorer(coef, RC.VARIANTS[k], G)
        for t, uid in VAL:
            u = SPLITS[t].users[uid]
            flipped = data.UserSplit(u.user_id, u.role, u.train_pos_pool, u.test_movie_ids, 1 - u.test_labels)
            assert np.array_equal(sc.score(SPLITS[t], RC.user_ratings(RATINGS, uid), flipped.history(20), flipped.test_movie_ids),
                                  BASE[(k, t, uid)])
    for t in X.SEEDS:
        alt = RATINGS.copy()
        cand = {(uid, int(m)) for tt, uid in VAL if tt == t for m in SPLITS[t].users[uid].test_movie_ids}
        mask = np.array([(int(a), int(b)) in cand for a, b in zip(alt.userId, alt.movieId)])
        hi, lo = mask & (alt.rating >= 4.0), mask & (alt.rating <= 2.0)
        alt.loc[hi, "rating"] = alt.loc[hi, "rating"].map({4.0: 5.0, 4.5: 4.0, 5.0: 4.5})
        alt.loc[lo, "rating"] = alt.loc[lo, "rating"].map({0.5: 2.0, 1.0: 0.5, 1.5: 1.0, 2.0: 1.5})
        assert (alt.rating != RATINGS.rating).sum() > 0
        sp = data.make_split(MOVIES, alt, seed=t)
        for k, (coef, *_ ) in FITS.items():
            sc = RC.Scorer(coef, RC.VARIANTS[k], G)
            for tt, uid in VAL:
                if tt == t:
                    u = sp.users[uid]
                    assert np.array_equal(u.test_movie_ids, SPLITS[t].users[uid].test_movie_ids)
                    assert np.array_equal(sc.score(sp, RC.user_ratings(alt, uid), u.history(20), u.test_movie_ids), BASE[(k, t, uid)])
    print("   flipped held-out labels, and changed held-out candidate rating values (labels kept), leave all 5 × 201 "
          "prediction vectors bit-identical")


def check_5_fine_genres():
    assert G.shape[1] == 19 and "g_(no genres listed)" not in G.columns and G.index.is_unique
    toks = MOVIES.set_index("movieId")["genres"].str.split("|")
    for mid, gs in toks.items():
        assert {c[2:] for c in G.columns[G.loc[mid].to_numpy() == 1]} == set(gs) - {"(no genres listed)"}
    print(f"   19 genre columns; every one of {len(G):,} movies' flags equal its genre tokens exactly")


def check_6_finite_deterministic_baselines():
    again = all_scores(RATINGS, SPLITS)
    assert all(np.array_equal(again[k], v) and np.all(np.isfinite(v)) for k, v in BASE.items())
    ex = np.load(EXPORT)
    exd = pd.DataFrame({k: ex[k] for k in ("userId", "seed", "label", "score_blend_a05")})
    rows = []
    for t, uid in VAL:
        u, sp = SPLITS[t].users[uid], SPLITS[t]
        q = make_official_model("mean_rating").fit(sp.X(u.history(20))).score(sp.X(u.test_movie_ids))
        g = exd[(exd.seed == t) & (exd.userId == uid)]
        rows += [{"seed": t, "userId": uid, "budget": 20, "label": "Quality (mean_rating)", "auc": roc_auc(u.test_labels, q)},
                 {"seed": t, "userId": uid, "budget": 20, "label": "Blend α=0.5", "auc": roc_auc(u.test_labels, g.score_blend_a05.to_numpy())}]
    means = summarize(pd.DataFrame(rows)).set_index("label")["mean"]
    for lab in means.index:
        assert abs(float(means[lab]) - SAVED_MEANS[lab]) <= 1e-12
    print("   repeated scoring bit-identical and finite (5 variants × 201); Quality and fusion reproduce saved means "
          f"({float(means['Quality (mean_rating)'])!r}, {float(means['Blend α=0.5'])!r}) within 1e-12")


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
