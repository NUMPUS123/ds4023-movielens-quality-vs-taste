"""Correctness checks 1-7 of DESIGN.md section 8 (check 8, protected files, is a hash comparison).
Run after embed.py:  python -B checks.py"""

import sys
import traceback

import numpy as np
import pandas as pd

import synfeat as S
import data
import experiments as X
import embed as EM
from official_models import LearnedQuadraticModel, make_official_model
from training import CoefficientStore, data_fingerprint, fit_coefficients
from background_training import TrainingConfig

MOVIES, RATINGS, SPLITS = X.load_all()
SPLIT = SPLITS[0]
EMB = S.Embeddings.load()
ROWS, LOG, BGINFO = S.training_rows(MOVIES, SPLIT, EMB)
COEFS = S.train(ROWS)
ORIG = CoefficientStore.load(X.ART / "coefficients.json",
                             expected_fingerprint=data_fingerprint(MOVIES, RATINGS, SPLIT.config, TrainingConfig()))
VAL = SPLIT.eligible_users(budget=20, role="validation")


def predictions(split, emb, coef):
    out = {}
    for uid in split.eligible_users(budget=20, role="validation"):
        u = split.users[uid]
        h, t = u.history(20), u.test_movie_ids
        a = S.AugmentedLQ(coef, emb).fit(split.X(h), h)
        out[uid] = (a.score(split.X(t), t), a.sim_.copy())
    return out


def check_1_original_inputs_unchanged():
    ref = pd.read_csv(X.REP / "e1_validation_per_user.csv")                 # original evaluation output (read-only)
    q = X.run(SPLITS, ORIG, {"Quality (mean_rating)": ("mean_rating", 0.0),
                             "LearnedQuad full8+q": ("learned_quadratic_full8", 100.0)}, "validation", 20)
    m = q.merge(ref, on=["seed", "userId", "label"], suffixes=("", "_o"))
    assert len(m) == len(q) == 2 * 201
    assert (m.auc == m.auc_o).all() and (m.n_test_pos == m.n_test_pos_o).all() and (m.n_test_neg == m.n_test_neg_o).all()
    assert len(VAL) == 67 and all(SPLITS[s].eligible_users(20, "validation") == VAL for s in SPLITS)
    fresh = data.make_split(MOVIES, RATINGS, seed=0)
    assert fresh.features.equals(SPLIT.features)
    print(f"   Quality and original LQ λ=100 per-user AUCs and test counts equal reports/e1_validation_per_user.csv "
          f"({len(m)} rows); 67 users at every seed; features equal a fresh build")


def check_2_support_query_and_profiles():
    bg = SPLIT.background_ratings
    from background_training import support_query
    n = 0
    for uid in BGINFO.userId:
        sup, qry = support_query(bg[bg.userId == uid], int(uid), 20, SPLIT.config, TrainingConfig())
        assert not set(sup) & set(qry) and set(ROWS.loc[ROWS.userId == uid, "movieId"]) == set(qry)
        n += 1
    for s in SPLITS.values():
        for uid in s.eligible_users(20, "validation"):
            u = s.users[uid]
            assert not set(u.history(20)) & set(u.test_movie_ids)
    print(f"   {n} background users: Support ∩ Query = ∅ and rows = Query; validation history ∩ held-out = ∅ at every seed")


def check_3_no_evaluation_ratings_in_training():
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for uid in SPLIT.users:
        idx = alt.index[alt.userId == uid]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    assert s2.background_users == SPLIT.background_users and s2.features.equals(SPLIT.features)
    rows2, _, _ = S.training_rows(MOVIES, s2, EMB)
    assert rows2.equals(ROWS)
    c2 = S.train(rows2)
    assert all(np.array_equal(COEFS[l], c2[l]) for l in S.GRID)
    print("   permuting all validation/test ratings: partition, features, rows incl. sim, coefficients bit-identical")


def check_4_heldout_rating_values_do_not_matter():
    alt = RATINGS.copy()
    key = alt.set_index(["userId", "movieId"]).index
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
    p1, p2 = predictions(SPLIT, EMB, COEFS[100.0]), predictions(s2, EMB, COEFS[100.0])
    assert all(np.array_equal(p1[u][0], p2[u][0]) and np.array_equal(p1[u][1], p2[u][1]) for u in VAL)
    print("   changing every held-out rating value (labels kept): features, items, labels, sims and predictions identical")


def check_5_missing_text_finite_and_reproducible():
    ids = SPLIT.features.index.to_numpy()[:50]
    small = S.Embeddings(ids[:10], np.eye(384)[:10])                  # only 10 movies have "text"
    u = SPLIT.users[VAL[0]]
    h, t = u.history(20), u.test_movie_ids
    for coef in (COEFS[100.0], COEFS[0.0]):
        a = S.AugmentedLQ(coef, small).fit(SPLIT.X(h), h)
        s1 = a.score(SPLIT.X(t), t)
        b = S.AugmentedLQ(coef, small).fit(SPLIT.X(h), h)
        assert np.all(np.isfinite(s1)) and np.array_equal(s1, b.score(SPLIT.X(t), t))
        if a.profile_ is None:
            assert np.all(a.sim_ == 0)
    empty = S.Embeddings(np.array([-1]), np.zeros((1, 384)))
    a = S.AugmentedLQ(COEFS[100.0], empty).fit(SPLIT.X(h), h)
    s = a.score(SPLIT.X(t), t)
    base = make_official_model("learned_quadratic_full8", ORIG, budget=20, ridge=100.0)
    assert a.profile_ is None and np.all(a.sim_ == 0) and np.all(np.isfinite(s))
    real = predictions(SPLIT, EMB, COEFS[100.0])
    assert all(np.all(np.isfinite(v[0])) for v in real.values())
    print("   no-text profile -> sim 0, finite; partial text finite and reproducible; real data all finite")


def check_6_eta_zero_reproduces_original():
    for lam in S.GRID:
        oc = np.array(ORIG.get("learned_quadratic", "full8", 20, lam).coef)
        aug = np.r_[oc[:9], 0.0, oc[9]]
        for uid in VAL[:20]:
            u = SPLIT.users[uid]
            h, t = u.history(20), u.test_movie_ids
            s_aug = S.AugmentedLQ(aug, EMB).fit(SPLIT.X(h), h).score(SPLIT.X(t), t)
            s_org = LearnedQuadraticModel(oc).fit(SPLIT.X(h)).score(SPLIT.X(t))
            assert np.array_equal(s_aug, s_org)
        c_nosim = S.fit_ridge(S.design(ROWS, with_sim=False), ROWS["rating"].to_numpy(dtype=float), lam)
        assert np.array_equal(c_nosim, fit_coefficients(ROWS, "learned_quadratic", "full8", ridge=lam))
        assert np.array_equal(c_nosim, oc)
    print("   η=0 + original coefficients == LearnedQuadraticModel.score exactly; solver without sim == "
          "fit_coefficients == stored coefficients, bit for bit, at every λ")


def check_7_windows_pooling_reproducible():
    for n in (0, 1, 63, 64, 65, 190, 254, 255, 318, 444, 445, 1000, 2047):
        ids = list(range(n))
        ws = EM.windows(ids)
        assert all(1 <= len(w) <= EM.W for w in ws) or n == 0
        assert set().union(*map(set, ws)) == set(ids) if n else ws == [[]]
        assert all(len(set(a) & set(b)) == EM.O for a, b in zip(ws, ws[1:]))
    tok, model, path = EM.load_encoder()
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(path, device="cpu")
    syn = pd.read_csv(S.HERE / "synopsis" / "full" / "synopses.csv")
    syn = syn[syn.status == "ok"]
    shorts = ["A toy cowboy is jealous of a new space ranger toy.", syn.synopsis.iloc[0][:600]]
    for t in shorts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        assert len(ids) <= EM.W
        mine = EM.encode_windows([ids], tok, model)[0]
        ref = st.encode([t], normalize_embeddings=False)[0]
        cos = float(mine @ ref / np.linalg.norm(mine) / np.linalg.norm(ref))
        assert cos > 0.99999, cos
    z = np.load(S.HERE / "embeddings" / "movie_embeddings.npz")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(z["movieId"]), 15, replace=False)
    txt = syn.set_index("movieId")["synopsis"]
    for k in pick:
        v, n, w = EM.embed_text(str(txt[int(z["movieId"][k])]), tok, model)
        assert n == z["n_tokens"][k] and w == z["n_windows"][k] and np.allclose(v, z["emb"][k], atol=1e-6)
    assert np.allclose(np.linalg.norm(z["emb"], axis=1), 1, atol=1e-5)
    print("   windows ≤254 tokens, full coverage, overlap exactly 64; single-window pooling == SentenceTransformer "
          "(cos > 0.99999); 15 random cached embeddings recomputed (atol 1e-6); all unit norm")


if __name__ == "__main__":
    passed = failed = 0
    for name in sorted(n for n in dir() if n.startswith("check_")):
        print(name)
        try:
            globals()[name]()
            passed += 1
            print("   PASS")
        except Exception:
            failed += 1
            print("   FAIL")
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
