"""Correctness checks 1-10 of DESIGN.md section 10 (check 11 = protected-file hashes via hash_protected.py after).
Run after the final checkpoints exist and before run_validation.py. Computes no RecVAE validation AUC.

    python -B tests/test_recvae.py        # log -> outputs/check_log.txt
"""

import copy
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
import torch                                                         # noqa: E402
from scipy.special import logsumexp                                  # noqa: E402

import recvae as R                                                   # noqa: E402
import recvae_eval as E                                              # noqa: E402
import background_select as BS                                       # noqa: E402
import data                                                          # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import TrainingConfig, background_folds     # noqa: E402
from evaluate import roc_auc, summarize                              # noqa: E402
from official_models import make_official_model                     # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

MOVIES, RATINGS, SPLITS = X.load_all()
SPLIT = SPLITS[0]
POS = SPLIT.config.pos_threshold
M = R.LikeMatrix(SPLIT.background_ratings, POS)
_CKS = {}


def cks():
    """final checkpoints, loaded on first use (checks 2, 5, 6, 9, 10 do not need them)."""
    if not _CKS:
        _CKS.update({(c, s): E.load(c, s) for c in R.CONFIGS for s in R.TRAIN_SEEDS})
    return _CKS


VAL = [(t, u) for t in X.SEEDS for u in SPLITS[t].eligible_users(budget=R.BUDGET, role="validation")]
ITEMKNN = R.HERE.parent / "diagnostic_itemknn_cf_2026-11-30" / "outputs"
SAVED_PS = pd.read_csv(ITEMKNN / "validation_per_user_seed.csv")
SAVED_MEANS = json.loads((ITEMKNN / "validation_results.json").read_text())["means_full_precision"]
EXPORT = R.HERE.parent / "diagnostic_rank_fusion_2026-11-30" / "outputs" / "validation_candidate_scores.npz"
TOL = 1e-12


def first_ck():
    return cks()[("D", 1)]


def check_01_training_users_background_only():
    bg = set(SPLIT.background_users)
    assert set(M.users.tolist()) <= bg and not set(M.users.tolist()) & set(SPLIT.users)
    for (c, s), (ck, _) in cks().items():
        assert np.array_equal(ck["users"], M.users) and np.array_equal(ck["items"], M.items)
    folds = background_folds(SPLIT, TrainingConfig())
    _, _, fd = BS.prepare(MOVIES, SPLIT)
    for f, d in fd.items():
        fu = {u for u, k in folds.items() if k == f}
        assert set(d["matrix"].users.tolist()) <= bg - fu and not fu & set(d["matrix"].users.tolist())
    print(f"   final matrix: {len(M.users)} users, all background (none of {len(SPLIT.users)} evaluation users); "
          f"all 12 checkpoints store this user list and vocabulary; each fold matrix excludes its own fold's users")


def check_02_eval_ratings_never_enter_training():
    alt = RATINGS.copy()
    rng = np.random.default_rng(11)
    for uid in SPLIT.users:
        idx = alt.index[alt.userId == uid]
        alt.loc[idx, "rating"] = rng.permutation(alt.loc[idx, "rating"].to_numpy())
    assert not alt.equals(RATINGS)
    s2 = data.make_split(MOVIES, alt, seed=0)
    M2 = R.LikeMatrix(s2.background_ratings, POS)
    assert np.array_equal(M2.X, M.X) and np.array_equal(M2.items, M.items) and np.array_equal(M2.users, M.users)
    print("   permuting every validation/test user's ratings leaves the training matrix, users and vocabulary bit-identical")


def check_03_inputs_are_permitted_history_only():
    ck, model = first_ck()
    voc = E.Vocab(ck["items"])
    n_changed = 0
    for t, uid in VAL:
        u = SPLITS[t].users[uid]
        h, c = u.history(R.BUDGET), u.test_movie_ids
        assert not set(h) & set(c)
        v = voc.vector(h)
        expect = sorted(voc.col[int(m)] for m in h if int(m) in voc.col)
        assert np.flatnonzero(v).tolist() == expect and v.sum() == len(expect) and set(np.unique(v)) <= {0.0, 1.0}
        cc = voc.columns(c)
        assert not v[cc[cc >= 0]].any()
        sup_c = [m for m in c if int(m) in voc.col]
        if sup_c:
            assert not np.array_equal(voc.vector(np.append(h, sup_c[0])), v)
            n_changed += 1
    print(f"   {len(VAL)} user×seed inputs equal the indicator of L20 history ∩ vocabulary exactly; no candidate column "
          f"is ever set; adding a supported candidate to the history changes the input ({n_changed} cases)")


def check_04_heldout_labels_and_ratings_do_not_matter():
    ck, model = first_ck()
    voc, cal = E.Vocab(ck["items"]), ck["calibration"]
    base = {(t, u): E.score_user(model, voc, cal, SPLITS[t], u)["score"] for t, u in VAL}
    for t in X.SEEDS:                                                # flipped labels
        sp = copy.deepcopy(SPLITS[t])
        for uid in sp.users:
            sp.users[uid].test_labels = 1 - sp.users[uid].test_labels
        for tt, uid in VAL:
            if tt == t:
                assert np.array_equal(E.score_user(model, voc, cal, sp, uid)["score"], base[(t, uid)])
    alt = RATINGS.copy()                                             # changed held-out rating values, same labels
    ev = alt.userId.isin(SPLIT.users)
    alt.loc[ev & (alt.rating >= POS), "rating"] = alt.loc[ev & (alt.rating >= POS), "rating"].map({4.0: 5.0, 4.5: 4.0, 5.0: 4.5})
    alt.loc[ev & (alt.rating <= 2.0), "rating"] = alt.loc[ev & (alt.rating <= 2.0), "rating"].map(
        {0.5: 2.0, 1.0: 0.5, 1.5: 1.0, 2.0: 1.5})
    assert not alt.equals(RATINGS)
    for t in X.SEEDS:
        sp = data.make_split(MOVIES, alt, seed=t)
        for tt, uid in VAL:
            if tt == t:
                assert np.array_equal(sp.users[uid].test_movie_ids, SPLITS[t].users[uid].test_movie_ids)
                assert np.array_equal(E.score_user(model, voc, cal, sp, uid)["score"], base[(t, uid)])
    print(f"   flipped held-out labels and changed held-out rating values (labels kept): all {len(VAL)} prediction "
          "vectors bit-identical")


def check_05_id_mappings():
    assert np.all(np.diff(M.items) > 0) and np.all(np.diff(M.users) > 0)
    assert all(M.col[int(m)] == j for j, m in enumerate(M.items)) and len(M.col) == len(M.items)
    M2 = R.LikeMatrix(SPLIT.background_ratings, POS)
    assert np.array_equal(M2.X, M.X) and M2.col == M.col
    bg = SPLIT.background_ratings
    lk = bg[bg.rating >= POS]
    cnt = lk.groupby("userId").size()
    lk = lk[lk.userId.isin(cnt.index[cnt >= R.MIN_LIKES])]
    pairs = set(zip(lk.userId.astype(int), lk.movieId.astype(int)))
    ui, ii = np.nonzero(M.X)
    assert set(zip(M.users[ui].tolist(), M.items[ii].tolist())) == pairs and M.n_likes == len(pairs)
    for ck, _ in cks().values():
        assert np.array_equal(E.Vocab(ck["items"]).items, M.items)
    print(f"   {len(M.items)} items / {len(M.users)} users sorted and bijective; rebuild identical; matrix entries equal "
          f"the {len(pairs):,} (user, liked movie) pairs exactly; checkpoint vocabularies identical")


def check_06_candidate_alignment():
    ex = np.load(EXPORT)
    exd = pd.DataFrame({k: ex[k] for k in ("userId", "seed", "movieId", "label")})
    keys = set(map(tuple, SAVED_PS[["seed", "userId"]].drop_duplicates().to_numpy().tolist()))
    assert keys == set(VAL) and len(VAL) == 201 and len({u for _, u in VAL}) == 67
    for t, uid in VAL:
        u = SPLITS[t].users[uid]
        g = exd[(exd.seed == t) & (exd.userId == uid)]
        assert np.array_equal(g.movieId.to_numpy(), u.test_movie_ids) and np.array_equal(g.label.to_numpy(), u.test_labels)
        assert u.role == "validation"
    print("   201 user×seed candidate lists and labels equal the verified export row-for-row (same order); users, seeds "
          "and roles match the saved ItemKNN per-user×seed results")


def check_07_finite_and_fallback():
    n_empty = 0
    for (c, s), (ck, model) in cks().items():
        voc, cal = E.Vocab(ck["items"]), ck["calibration"]
        for t, uid in VAL:
            r = E.score_user(model, voc, cal, SPLITS[t], uid)
            assert np.all(np.isfinite(r["score"])) and np.all(np.isfinite(r["recvae_logpi"][r["supported"]]))
            assert np.array_equal(r["score"], E.score_user(model, voc, cal, SPLITS[t], uid)["score"])
            fb = ~r["supported"] | r["empty_history"]
            assert np.array_equal(r["score"][fb], cal["fallback"]["a0"] + cal["fallback"]["a1"] * r["quality"][fb])
            n_empty += r["empty_history"]
    ck, model = first_ck()
    voc, cal = E.Vocab(ck["items"]), ck["calibration"]
    unsupported = np.array([m for m in SPLIT.features.index if int(m) not in voc.col][:20])
    t, uid = VAL[0]
    u = SPLITS[t].users[uid]
    q = make_official_model("mean_rating").fit(SPLITS[t].X(u.history(20))).score(SPLITS[t].X(u.test_movie_ids))
    r = E.score_history(model, voc, cal, unsupported, u.test_movie_ids, q)
    assert r["empty_history"] and cal["fallback"]["a1"] > 0
    assert roc_auc(u.test_labels, r["score"]) == roc_auc(u.test_labels, q)
    print(f"   all scores finite for 12 models × 201 user×seeds; repeated scoring identical; every fallback score = "
          f"b0 + b1·q exactly; real empty histories: {n_empty}; a synthetic all-unsupported history reproduces the Quality "
          "AUC exactly")


def check_08_deterministic_inference_and_training():
    ck, model = first_ck()
    assert not model.training
    x = torch.from_numpy(M.X[:7])
    a, b = model.log_pi(x), model.log_pi(x)
    mu, _ = model.encoder(x, 0)
    assert torch.equal(a, b) and torch.equal(a, torch.nn.functional.log_softmax(model.decoder(mu), dim=-1))
    _, m2 = E.load("D", 1)
    assert torch.equal(m2.log_pi(x), a)
    r1 = R.train(M.X, R.CONFIGS["D"], 4242, 3)[0].state_dict()
    r2 = R.train(M.X, R.CONFIGS["D"], 4242, 3)[0].state_dict()
    assert r1.keys() == r2.keys() and all(torch.equal(r1[k], r2[k]) for k in r1)
    print("   eval mode, z = posterior mean (log_pi == log_softmax(decoder(mu))); repeated and reloaded inference "
          "bit-identical; two 3-epoch retrainings with the same seed give bit-identical weights")


def check_09_loss_terms_and_masking():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    cfg = R.CONFIGS["C"]
    model = R.RecVAE(cfg["hidden"], cfg["latent"], M.X.shape[1])
    xb = torch.from_numpy(M.X[:32])
    model.train()
    mll, kld, loss, I = model(xb, gamma=cfg["gamma"], dropout_rate=0.5)
    x = xb.double().numpy()
    xp = I["x_pred"].detach().double().numpy()
    mu, lv, z = (I[k].detach().double().numpy() for k in ("mu", "logvar", "z"))
    lsm = xp - logsumexp(xp, axis=1, keepdims=True)
    mll_ref = (lsm * x).sum(1).mean()
    lnp = lambda zz, m, l: -0.5 * (l + np.log(2 * np.pi) + (zz - m) ** 2 / np.exp(l))
    with torch.no_grad():
        om, ol = (t.double().numpy() for t in model.prior.encoder_old(xb, 0))   # clean input, dropout 0
    comps = np.stack([lnp(z, 0, 0) + np.log(3 / 20), lnp(z, om, ol) + np.log(3 / 4), lnp(z, 0, 10.0) + np.log(1 / 10)], -1)
    kld_ref = ((lnp(z, mu, lv) - logsumexp(comps, axis=-1)).sum(1) * cfg["gamma"] * x.sum(1)).mean()
    assert np.isclose(float(mll), mll_ref, rtol=1e-5) and np.isclose(float(kld), kld_ref, rtol=1e-4, atol=1e-5)
    assert np.isclose(float(loss), -(mll_ref - kld_ref), rtol=1e-5)
    # dropout rates seen by F.dropout during one training epoch, in call order
    seen, orig = [], R.F.dropout
    R.F.dropout = lambda t, p=0.5, training=True, inplace=False: (seen.append(p), orig(t, p, training, inplace))[1]
    try:
        R.train(M.X[:100], cfg, 5, 1)
    finally:
        R.F.dropout = orig
    nb = int(np.ceil(100 / R.BATCH))
    assert seen == [0.5, 0] * (R.N_ENC * nb) + [0.0, 0] * (R.N_DEC * nb), seen
    # parameter groups and prior update
    Xt = torch.from_numpy(M.X)
    oe, od = torch.optim.Adam(model.encoder.parameters(), lr=R.LR), torch.optim.Adam(model.decoder.parameters(), lr=R.LR)
    snap = lambda mod: {k: v.clone() for k, v in mod.state_dict().items()}
    e0, d0, p0 = snap(model.encoder), snap(model.decoder), snap(model.prior)
    R._pass(model, Xt, rng, oe, cfg["gamma"], R.DROPOUT)
    e1, d1, p1 = snap(model.encoder), snap(model.decoder), snap(model.prior)
    assert all(torch.equal(d0[k], d1[k]) for k in d0) and not all(torch.equal(e0[k], e1[k]) for k in e0)
    assert all(torch.equal(p0[k], p1[k]) for k in p0)
    model.update_prior()
    assert all(torch.equal(model.prior.encoder_old.state_dict()[k], v) for k, v in model.encoder.state_dict().items())
    R._pass(model, Xt, rng, od, cfg["gamma"], 0.0)
    e2, d2 = snap(model.encoder), snap(model.decoder)
    assert all(torch.equal(e1[k], e2[k]) for k in e1) and not all(torch.equal(d1[k], d2[k]) for k in d1)
    assert not any(p.requires_grad for p in model.prior.parameters())
    print(f"   multinomial log-likelihood, Gaussian log-densities, composite-prior log-mixture (3/20, 3/4, 1/10; log σ²=10; "
          f"old posterior on clean input) and β=γ|x| match a float64 re-computation (mll {float(mll):.4f} vs {mll_ref:.4f}, "
          f"kld {float(kld):.5f} vs {kld_ref:.5f}); dropout 0.5 only in encoder passes (prior always 0); encoder pass "
          "changes only encoder weights, decoder pass only decoder weights; encoder_old == encoder after update")


def check_10_baselines_reproduce():
    store = CoefficientStore.load(X.ART / "coefficients.json",
                                  expected_fingerprint=data_fingerprint(MOVIES, RATINGS, SPLIT.config, TrainingConfig()))
    ex = np.load(EXPORT)
    exd = pd.DataFrame({k: ex[k] for k in ("userId", "seed", "label", "score_blend_a05")})
    rows = []
    for t, uid in VAL:
        u, sp = SPLITS[t].users[uid], SPLITS[t]
        Xh, Xt = sp.X(u.history(20)), sp.X(u.test_movie_ids)
        q = make_official_model("mean_rating").fit(Xh).score(Xt)
        lq = make_official_model("learned_quadratic_full8", store, budget=20, ridge=100.0).fit(Xh).score(Xt)
        g = exd[(exd.seed == t) & (exd.userId == uid)]
        for lab, sc in (("Quality (mean_rating)", q), ("Original LQ λ=100 (frozen)", lq),
                        ("Blend α=0.5", g.score_blend_a05.to_numpy())):
            rows.append({"seed": t, "userId": uid, "budget": 20, "label": lab, "auc": roc_auc(u.test_labels, sc)})
    new = pd.DataFrame(rows)
    m = new.merge(SAVED_PS, on=["seed", "userId", "label"])
    assert len(m) == 603 and (m.auc_x - m.auc_y).abs().max() <= TOL
    means = summarize(new).set_index("label")["mean"]
    devs = {lab: abs(float(means[lab]) - SAVED_MEANS[lab]) for lab in means.index}
    assert max(devs.values()) <= TOL, devs
    print("   recomputed with the original code / verified export: "
          + "; ".join(f"{k} {float(means[k])!r} (|Δ| {v:.1e})" for k, v in devs.items())
          + f"; 603 per-user×seed AUCs within {TOL:g}")


if __name__ == "__main__":
    passed = failed = 0
    only = sys.argv[1:]
    for name in sorted(n for n in dir() if n.startswith("check_") and (not only or n[6:8] in only)):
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
