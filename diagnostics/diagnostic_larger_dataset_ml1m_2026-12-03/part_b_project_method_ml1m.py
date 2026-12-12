"""Part B (PLAN.md): the project's pipeline on MovieLens-1M with every setting frozen from the ml-latest-small work.
Background-only training; ML-1M validation users at L20 are scored; ML-1M test users are never scored.

    ~/venvs/ds4023_recvae/bin/python -B part_b_project_method_ml1m.py
"""

import json
import multiprocessing as mp
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import ml1m_data as L                                                # noqa: E402  (sets sys.path)
import recvae as R                                                   # noqa: E402
import recvae_eval as E                                              # noqa: E402
import background_select as BS                                       # noqa: E402
import itemknn as K                                                  # noqa: E402
import calibrate as CAL                                              # noqa: E402
from background_training import TrainingConfig                      # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize, user_level  # noqa: E402
from official_models import make_official_model                     # noqa: E402
from training import train_official                                  # noqa: E402

OUT = L.HERE / "outputs"
CONFIG = "D"
ALPHA = 0.5


def main():
    t0 = time.time()
    movies, ratings, splits = L.load_all()
    split = splits[0]
    assert all(s.background_users == split.background_users and s.features.equals(split.features) for s in splits.values())
    tl = {}

    # 1. original LQ full8, λ=100, B20 (background supervision only)
    store = train_official(movies, ratings, split, TrainingConfig(), specs=[("learned_quadratic", "full8", 100.0, False)],
                           budgets=(20,))
    tl["lq_trained"] = time.time() - t0

    # 2. ItemKNN + ratio recalibrated on ML-1M background out-of-fold B20 rows (same rule as before)
    crow, cmeta = CAL.calibration_rows(movies, split, store)
    sc = CAL.scales(crow)
    knn = K.ItemKNN(split.background_ratings, split.config.pos_threshold)
    tl["itemknn_calibrated"] = time.time() - t0

    # 3. RecVAE config D: background OOF epoch selection + fallback calibration, then 3 final models
    rows, blog, fd = BS.prepare(movies, split)
    supported = np.zeros(len(rows), bool)
    for f, d in fd.items():
        ne = d["inputs"].sum(axis=1) > 0
        supported[d["row_index"]] = (d["row_col"] >= 0) & ne[d["row_uidx"]]
    jobs = [{"config": CONFIG, "seed": s, "fold": f, "X": d["matrix"].X, "inputs": d["inputs"], "row_uidx": d["row_uidx"],
             "row_col": d["row_col"]} for s in R.TRAIN_SEEDS for f, d in fd.items()]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = list(pool.imap_unordered(R.fold_job, jobs))
    S = {(s, e): np.full(len(rows), np.nan) for s in R.TRAIN_SEEDS for e in R.EPOCH_GRID}
    for r in res:
        for e, v in r["scores"].items():
            S[(r["seed"], e)][fd[r["fold"]]["row_index"]] = v
    cal, A = {}, []
    for (s, e), v in S.items():
        assert np.array_equal(np.isfinite(v), supported)
        cal[(s, e)] = BS.calibrate(rows, v, supported)
        comb = np.where(supported, cal[(s, e)]["recvae"]["a0"] + cal[(s, e)]["recvae"]["a1"] * np.nan_to_num(v),
                        cal[(s, e)]["fallback"]["a0"] + cal[(s, e)]["fallback"]["a1"] * rows.q.to_numpy())
        A += [{"train_seed": s, "epoch": e, "userId": u, "auc": a} for u, a in BS.user_aucs(rows, comb).items()]
    A = pd.DataFrame(A)
    oof = A.groupby(["epoch", "userId"]).auc.mean().groupby("epoch").mean()
    e_star = max(R.EPOCH_GRID, key=lambda e: (float(oof.loc[e]), -e))
    q_oof = float(np.mean(list(BS.user_aucs(rows, rows.q.to_numpy()).values())))
    tl["recvae_background_selection"] = time.time() - t0
    M = R.LikeMatrix(split.background_ratings, split.config.pos_threshold)
    assert set(M.users.tolist()) <= set(split.background_users)
    with mp.get_context("spawn").Pool(3) as pool:
        fin = list(pool.map(R.final_job, [{"config": CONFIG, "seed": s, "epochs": e_star, "X": M.X} for s in R.TRAIN_SEEDS]))
    models = {}
    for r in fin:
        m = R.RecVAE(R.CONFIGS[CONFIG]["hidden"], R.CONFIGS[CONFIG]["latent"], len(M.items))
        m.load_state_dict(r["state_dict"])
        m.eval()
        models[r["seed"]] = (m, cal[(r["seed"], e_star)], r["log"])
    voc = E.Vocab(M.items)
    tl["recvae_final_trained"] = time.time() - t0

    # 4. ML-1M validation users at L20 only (labels used only inside roc_auc)
    LAB = {"q": "Quality", "lq": "Original LQ λ=100", "cf": "Pure ItemKNN cf", "fu": "LQ + ItemKNN fusion α=0.5",
           **{s: f"RecVAE+QF D train-seed {s}" for s in R.TRAIN_SEEDS}}
    recs, cov = [], []
    for t, sp in splits.items():
        for uid in sp.eligible_users(budget=20, role="validation"):
            u = sp.users[uid]
            assert u.role == "validation"
            h, c, y = u.history(20), u.test_movie_ids, u.test_labels
            Xh, Xt = sp.X(h), sp.X(c)
            sc_ = {"q": make_official_model("mean_rating").fit(Xh).score(Xt),
                   "lq": make_official_model("learned_quadratic_full8", store, budget=20, ridge=100.0).fit(Xh).score(Xt),
                   "cf": knn.score(h, c)}
            sc_["fu"] = K.blend(sc_["lq"], sc_["cf"], ALPHA, sc["ratio_lq_over_cf"])
            r0 = None
            for s, (m, cl, _) in models.items():
                r0 = E.score_history(m, voc, cl, h, c, sc_["q"])
                assert np.all(np.isfinite(r0["score"]))
                sc_[s] = r0["score"]
            for k, lab in LAB.items():
                recs.append({"seed": t, "userId": uid, "budget": 20, "label": lab, "auc": roc_auc(y, sc_[k])})
            cov.append({"seed": t, "userId": uid, "hist_in_vocab": int(r0["input"].sum()), "empty": r0["empty_history"],
                        "cands": len(c), "supported": int(r0["supported"].sum()),
                        "pos_sup": int(r0["supported"][y == 1].sum()), "pos": int(y.sum()),
                        "neg_sup": int(r0["supported"][y == 0].sum()), "neg": int((1 - y).sum()),
                        "knn_known": int(knn.known(c).sum())})
    res = pd.DataFrame(recs)
    avg = (res[res.label.str.startswith("RecVAE")].groupby(["seed", "userId"]).auc.mean().reset_index()
           .assign(budget=20, label="RecVAE+QF D (training seeds averaged)"))
    res = pd.concat([res, avg[res.columns]], ignore_index=True)
    cov = pd.DataFrame(cov)
    summ = summarize(res).set_index("label")
    RV = "RecVAE+QF D (training seeds averaged)"

    def comp(a, b):
        x = paired_user_comparison(res, a, b)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in x.items()}

    C = [comp(RV, LAB["fu"]), comp(RV, LAB["lq"]), comp(RV, LAB["q"]), comp(LAB["fu"], LAB["lq"]), comp(LAB["lq"], LAB["q"]),
         comp(LAB["fu"], LAB["q"]), comp(LAB["cf"], LAB["lq"])] + [comp(LAB[s], LAB["fu"]) for s in R.TRAIN_SEEDS]
    res.to_csv(OUT / "part_b_validation_per_user_seed.csv", index=False)
    user_level(res, ("label",)).pivot(index="userId", columns="label", values="auc").to_csv(OUT / "part_b_validation_per_user.csv")
    cov.to_csv(OUT / "part_b_coverage_per_user_seed.csv", index=False)
    out = {"data": {"split_summary_seed0": split.summary(), "background_ratings": int(len(split.background_ratings)),
                    "b20_rows": blog, "recvae_training_users": int(len(M.users)), "recvae_vocabulary": int(len(M.items)),
                    "recvae_likes": M.n_likes, "validation_users_L20": int(res.userId.nunique())},
           "lq_coef_meta": store.get("learned_quadratic", "full8", 20, 100.0).meta,
           "itemknn_scales": sc, "itemknn_fold_meta": {str(k): v for k, v in cmeta.items()},
           "recvae": {"config": CONFIG, "values": R.CONFIGS[CONFIG], "oof_mean_auc_by_epoch": {str(e): float(oof.loc[e]) for e in R.EPOCH_GRID},
                      "selected_epoch": e_star, "quality_oof_reference": q_oof,
                      "background_supported_row_share": float(supported.mean()),
                      "calibration": {str(s): models[s][1] for s in models},
                      "n_trainable": models[1][2]["n_trainable"], "train_seconds": [models[s][2]["train_seconds"] for s in models]},
           "means_full_precision": {k: float(v) for k, v in summ["mean"].items()},
           "comparisons": C,
           "coverage": {"recvae_history_in_vocab_share": float(cov.hist_in_vocab.sum() / (20 * len(cov))),
                        "recvae_empty_histories": int(cov["empty"].sum()),
                        "recvae_candidates_supported_share": float(cov.supported.sum() / cov.cands.sum()),
                        "liked_supported": float(cov.pos_sup.sum() / cov.pos.sum()),
                        "low_rated_supported": float(cov.neg_sup.sum() / cov.neg.sum()),
                        "itemknn_candidates_known_share": float(cov.knn_known.sum() / cov.cands.sum()),
                        "user_seeds": int(len(cov)), "candidates": int(cov.cands.sum())},
           "timeline_seconds": tl, "wall_seconds": time.time() - t0, "test_users_scored": 0}
    (OUT / "part_b_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    f = lambda x: f"{x['mean_diff']:+.4f} [{x['ci_boot'][0]:+.4f}, {x['ci_boot'][1]:+.4f}] | {x['a_better']}/{x['b_better']}/{x['ties']}"
    print(json.dumps({"validation_users": out["data"]["validation_users_L20"], "recvae_epoch": e_star,
                      "recvae_oof": out["recvae"]["oof_mean_auc_by_epoch"], "quality_oof": q_oof,
                      "ratio": sc["ratio_lq_over_cf"], "coverage": out["coverage"]}, indent=1))
    for lab in [LAB["q"], LAB["lq"], LAB["cf"], LAB["fu"], RV] + [LAB[s] for s in R.TRAIN_SEEDS]:
        print(f"{lab:<42} {summ.loc[lab, 'mean']:.4f}")
    for x in C:
        print(f"{x['a']:<42} − {x['b']:<30} {f(x)}")
    print(f"wall {out['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
