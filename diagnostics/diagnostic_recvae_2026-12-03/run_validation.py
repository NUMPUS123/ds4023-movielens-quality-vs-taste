"""L20 validation evaluation of RecVAE with Quality fallback (DESIGN.md sections 8-9). Validation users only.

    python -B run_validation.py     # requires outputs/check_log.txt with all checks passed
"""

import hashlib
import json
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import recvae as R                                                   # noqa: E402
import recvae_eval as E                                              # noqa: E402
import experiments as X                                              # noqa: E402
from background_select import design_sha                             # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize, user_level  # noqa: E402

OUT = R.HERE / "outputs"
ITEMKNN = R.HERE.parent / "diagnostic_itemknn_cf_2026-11-30" / "outputs"
EXPORT = R.HERE.parent / "diagnostic_rank_fusion_2026-11-30" / "outputs" / "validation_candidate_scores.npz"
Q, LQ, FU = "Quality (mean_rating)", "Original LQ λ=100 (frozen)", "Blend α=0.5"
NAME = {Q: "Quality", LQ: "Original LQ λ=100", FU: "LQ + ItemKNN fusion (α_score=0.5)"}


def main():
    dh = design_sha()
    log = (OUT / "check_log.txt").read_text()
    assert "10 passed, 0 failed" in log, "correctness checks have not all passed"
    sel_path = OUT / "background_selection.json"
    sel = json.loads(sel_path.read_text())
    sel_sha = hashlib.sha256(sel_path.read_bytes()).hexdigest()
    for line in (E.CK / "CHECKPOINTS.sha256").read_text().split("\n"):
        if line:
            h, n = line.split("  ")
            assert hashlib.sha256((E.CK / n).read_bytes()).hexdigest() == h, n
    primary = sel["primary_config"]

    movies, ratings, splits = X.load_all()
    models = {(c, s): E.load(c, s) for c in R.CONFIGS for s in R.TRAIN_SEEDS}
    for (c, s), (ck, _) in models.items():
        assert ck["background_selection_sha256"] == sel_sha and ck["design_sha256"] == dh
    VAL = [(t, u) for t in X.SEEDS for u in splits[t].eligible_users(budget=R.BUDGET, role="validation")]
    assert len(VAL) == 201

    ex = np.load(EXPORT)
    exd = pd.DataFrame({k: ex[k] for k in ("userId", "seed", "movieId", "label", "score_blend_a05")})
    recs, cov, cand = [], [], []
    for t, uid in VAL:
        u = splits[t].users[uid]
        assert u.role == "validation"
        y = u.test_labels
        g = exd[(exd.seed == t) & (exd.userId == uid)]
        assert np.array_equal(g.movieId.to_numpy(), u.test_movie_ids)
        fus = g.score_blend_a05.to_numpy()
        per = {}
        for (c, s), (ck, model) in models.items():
            r = E.score_user(model, E.Vocab(ck["items"]), ck["calibration"], splits[t], uid)
            per[(c, s)] = r
            recs.append({"seed": t, "userId": uid, "role": "validation", "budget": R.BUDGET, "config": c, "train_seed": s,
                         "label": f"RecVAE+QF {c} train-seed {s}", "auc": roc_auc(y, r["score"])})
        r0 = per[(primary, R.TRAIN_SEEDS[0])]
        sup = r0["supported"]
        assert all(np.array_equal(p["supported"], sup) for p in per.values())
        h = u.history(R.BUDGET)
        cov.append({"seed": t, "userId": uid, "history_in_vocab": int(r0["input"].sum()), "history_len": len(h),
                    "empty_history": bool(r0["empty_history"]), "candidates": len(y), "supported": int(sup.sum()),
                    "pos": int(y.sum()), "neg": int((1 - y).sum()), "pos_supported": int(sup[y == 1].sum()),
                    "neg_supported": int(sup[y == 0].sum()),
                    "fallback_scores": int(len(y) if r0["empty_history"] else (~sup).sum())})
        # descriptive supported-only subset (same candidates for RecVAE and the fusion)
        if y[sup].min(initial=1) == 0 and y[sup].max(initial=0) == 1:
            for c in R.CONFIGS:
                recs.append({"seed": t, "userId": uid, "role": "validation", "budget": R.BUDGET, "config": c, "train_seed": 0,
                             "label": f"[supported-only] RecVAE {c} (training seeds averaged)",
                             "auc": float(np.mean([roc_auc(y[sup], per[(c, s)]["score"][sup]) for s in R.TRAIN_SEEDS]))})
            recs.append({"seed": t, "userId": uid, "role": "validation", "budget": R.BUDGET, "config": "", "train_seed": 0,
                         "label": "[supported-only] fusion", "auc": roc_auc(y[sup], fus[sup])})
        for i, m in enumerate(u.test_movie_ids):
            cand.append([uid, t, int(m), int(y[i]), bool(sup[i])] + [per[(c, s)]["score"][i] for c in R.CONFIGS for s in R.TRAIN_SEEDS]
                        + [per[(c, s)]["recvae_logpi"][i] for c in R.CONFIGS for s in R.TRAIN_SEEDS])
    res = pd.DataFrame(recs)
    cov = pd.DataFrame(cov)
    main_rows = (res[res.train_seed > 0].groupby(["seed", "userId", "config"]).auc.mean().reset_index()
                 .assign(role="validation", budget=R.BUDGET, train_seed=0))
    main_rows["label"] = "RecVAE+QF " + main_rows.config + " (training seeds averaged)"
    base = pd.read_csv(ITEMKNN / "validation_per_user_seed.csv")
    base = base[base.label.isin([Q, LQ, FU])].assign(config="", train_seed=0)
    assert len(base) == 603 and set(map(tuple, base[["seed", "userId"]].to_numpy().tolist())) == set(VAL)
    allres = pd.concat([base[res.columns.intersection(base.columns)], res, main_rows[res.columns]], ignore_index=True)
    summ = summarize(allres).set_index("label")
    saved = json.loads((ITEMKNN / "validation_results.json").read_text())["means_full_precision"]
    for b in (Q, LQ, FU):
        assert abs(float(summ.loc[b, "mean"]) - saved[b]) <= 1e-12

    MAIN = {c: f"RecVAE+QF {c} (training seeds averaged)" for c in R.CONFIGS}
    SEED = {(c, s): f"RecVAE+QF {c} train-seed {s}" for c in R.CONFIGS for s in R.TRAIN_SEEDS}

    def comp(a, b, data=allres):
        cc = paired_user_comparison(data, a, b)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in cc.items()}

    C = [comp(MAIN[c], b) for c in R.CONFIGS for b in (FU, LQ, Q)]
    C += [comp(SEED[k], b) for k in SEED for b in (FU, LQ, Q)]
    sub = allres[allres.label.str.startswith("[supported-only]")]
    C_sub = [comp(f"[supported-only] RecVAE {c} (training seeds averaged)", "[supported-only] fusion", sub) for c in R.CONFIGS]
    get = lambda a, b: next(x for x in C if x["a"] == a and x["b"] == b)
    prim = get(MAIN[primary], FU)
    best_val = max(R.CONFIGS, key=lambda c: (float(summ.loc[MAIN[c], "mean"]), -list(R.CONFIGS).index(c)))
    d = prim["mean_diff"]
    verdict = ("RecVAE does not beat the existing fusion on validation; retain the current method" if d <= 0 else
               "small exploratory difference; not sufficient to replace the fusion" if d < 0.005 else
               "potentially useful exploratory gain requiring a fresh, frozen confirmation")

    # training-seed variability
    ul = user_level(res[res.train_seed > 0], ("config", "train_seed"))
    var = {}
    for c in R.CONFIGS:
        seed_means = [float(summ.loc[SEED[(c, s)], "mean"]) for s in R.TRAIN_SEEDS]
        w = ul[ul.config == c].pivot(index="userId", columns="train_seed", values="auc")
        var[c] = {"seed_means": seed_means, "sd_of_seed_means_ddof1": float(np.std(seed_means, ddof=1)),
                  "range_of_seed_means": float(max(seed_means) - min(seed_means)),
                  "mean_within_user_sd_ddof1": float(w.std(axis=1, ddof=1).mean())}
    flog = json.loads((R.HERE / "logs" / "final_training_log.json").read_text())["models"]
    tr = {c: {"epochs": sel["selected_epoch"][c], "n_trainable": next(m["n_trainable"] for m in flog if m["config"] == c),
              "train_seconds": [m["train_seconds"] for m in flog if m["config"] == c],
              "background_oof_mean_auc_at_selected_epoch": sel["oof_mean_auc"][c][str(sel["selected_epoch"][c])],
              "calibration": sel["calibration_at_selected_epoch"][c]} for c in R.CONFIGS}
    coverage = {"history_movies_in_vocab_share": float(cov.history_in_vocab.sum() / cov.history_len.sum()),
                "empty_histories": int(cov.empty_history.sum()), "user_seeds": int(len(cov)),
                "candidates": int(cov.candidates.sum()),
                "candidates_supported_share": float(cov.supported.sum() / cov.candidates.sum()),
                "liked_candidates_supported_share": float(cov.pos_supported.sum() / cov.pos.sum()),
                "low_rated_candidates_supported_share": float(cov.neg_supported.sum() / cov.neg.sum()),
                "fallback_score_share": float(cov.fallback_scores.sum() / cov.candidates.sum()),
                "user_seeds_with_any_fallback": int((cov.fallback_scores > 0).sum()),
                "supported_only_subset_user_seeds": int(sub[sub.label == "[supported-only] fusion"].shape[0]),
                "supported_only_subset_users": int(sub[sub.label == "[supported-only] fusion"].userId.nunique()),
                "vocabulary": int(len(models[(primary, 1)][0]["items"]))}

    res_out = allres.copy()
    res_out.to_csv(OUT / "validation_per_user_seed.csv", index=False)
    user_level(allres, ("label",)).pivot(index="userId", columns="label", values="auc").to_csv(OUT / "validation_per_user.csv")
    cov.to_csv(OUT / "coverage_per_user_seed.csv", index=False)
    cols = ["userId", "seed", "movieId", "label", "supported"] + [f"score_{c}_seed{s}" for c in R.CONFIGS for s in R.TRAIN_SEEDS] \
        + [f"logpi_{c}_seed{s}" for c in R.CONFIGS for s in R.TRAIN_SEEDS]
    pd.DataFrame(cand, columns=cols).to_csv(OUT / "validation_candidate_scores.csv", index=False)
    rows = [{"a": x["a"], "b": x["b"], "n_users": x["n_users"], "mean_diff": x["mean_diff"], "ci_boot_lo": x["ci_boot"][0],
             "ci_boot_hi": x["ci_boot"][1], "improved": x["a_better"], "worsened": x["b_better"], "tied": x["ties"]}
            for x in [prim] + C + C_sub]
    pd.DataFrame(rows).to_csv(OUT / "comparisons.csv", index=False)
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "background_selection_sha256": sel_sha,
           "primary_config": primary, "best_on_validation_config_selection_biased": best_val,
           "means_full_precision": {k: float(v) for k, v in summ["mean"].items()},
           "primary_vs_fusion": prim, "verdict": verdict, "comparisons": C, "supported_only_comparisons": C_sub,
           "training_seed_variability": var, "training": tr, "coverage": coverage}
    (OUT / "validation_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    f = lambda x: f"{x['mean_diff']:+.4f} [{x['ci_boot'][0]:+.4f}, {x['ci_boot'][1]:+.4f}] | {x['a_better']}/{x['b_better']}/{x['ties']}"
    L = ["# RecVAE with Quality fallback — L20 validation results (exploratory, selection-biased)", "",
         f"Run {out['run_at']}. 67 validation users × evaluation seeds 0–2; training seeds 1–3. No test user, no E2, no "
         "ensembling. Intervals: paired user bootstrap (10,000, seed 0), descriptive; they do not account for repeated "
         "model selection on these users, and multiple comparisons are uncorrected.", "",
         f"**Primary — RecVAE+QF config {primary} (background-selected; training seeds averaged) − LQ + ItemKNN fusion: "
         f"{f(prim)}** (difference [95% CI] | better/worse/tied users).", "",
         f"Descriptive verdict: **{verdict}**.", "",
         "| model | mean AUC | Δ vs fusion [95% CI] | b/w/t | Δ vs original LQ [95% CI] | b/w/t | Δ vs Quality [95% CI] | b/w/t |",
         "|---|---|---|---|---|---|---|---|"]
    for b in (FU, LQ, Q):
        L.append(f"| {NAME[b]} (frozen) | {summ.loc[b, 'mean']:.6f} | | | | | | |")
    for c in R.CONFIGS:
        tag = " (primary)" if c == primary else ""
        L.append(f"| **RecVAE+QF {c}{tag}**, seeds averaged | {summ.loc[MAIN[c], 'mean']:.6f} | {f(get(MAIN[c], FU))} | "
                 f"{f(get(MAIN[c], LQ))} | {f(get(MAIN[c], Q))} |")
        for s in R.TRAIN_SEEDS:
            L.append(f"| RecVAE+QF {c} train-seed {s} | {summ.loc[SEED[(c, s)], 'mean']:.6f} | {f(get(SEED[(c, s)], FU))} | "
                     f"{f(get(SEED[(c, s)], LQ))} | {f(get(SEED[(c, s)], Q))} |")
    L += ["", f"Best on validation: config {best_val} (selection-biased; reported, not used for the primary comparison).", "",
          "## Configurations, training and seed variability", "",
          "| config | hidden / latent / γ | epochs e* (background OOF) | background OOF AUC | trainable params | train s (3 seeds) | SD of seed means | mean within-user SD |",
          "|---|---|---|---|---|---|---|---|"]
    for c, v in R.CONFIGS.items():
        L.append(f"| {c} | {v['hidden']} / {v['latent']} / {v['gamma']} | {tr[c]['epochs']} | "
                 f"{tr[c]['background_oof_mean_auc_at_selected_epoch']:.4f} | {tr[c]['n_trainable']:,} | "
                 f"{', '.join(f'{x:.0f}' for x in tr[c]['train_seconds'])} | {var[c]['sd_of_seed_means_ddof1']:.4f} | "
                 f"{var[c]['mean_within_user_sd_ddof1']:.4f} |")
    cv = coverage
    L += ["", "## Coverage and fallback (final vocabulary, 201 user × seed)", "",
          f"- Vocabulary: {cv['vocabulary']:,} movies. History movies in vocabulary: {cv['history_movies_in_vocab_share']:.1%}; "
          f"empty histories: {cv['empty_histories']} / {cv['user_seeds']}.",
          f"- Candidates supported: {cv['candidates_supported_share']:.1%} of {cv['candidates']:,} (liked "
          f"{cv['liked_candidates_supported_share']:.1%}, low-rated {cv['low_rated_candidates_supported_share']:.1%}). "
          f"Scores from the Quality fallback: {cv['fallback_score_share']:.1%}; user × seeds with any fallback: "
          f"{cv['user_seeds_with_any_fallback']}.",
          "", "## Descriptive: supported candidates only (not the main metric)", "",
          f"{cv['supported_only_subset_user_seeds']} user × seeds ({cv['supported_only_subset_users']} users) with ≥1 liked "
          "and ≥1 low-rated supported candidate.", "",
          "| model | Δ vs fusion on the same subset [95% CI] | b/w/t |", "|---|---|---|"]
    L += [f"| RecVAE {x['a'].split()[2]} | {f(x).split(' | ')[0]} | {f(x).split(' | ')[1]} |" for x in C_sub]
    (OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
