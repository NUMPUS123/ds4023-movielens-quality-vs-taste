"""L20 validation evaluation of the richer-preference variants (DESIGN.md sections 4-5). Validation users only.

    python -B run_validation.py     # requires outputs/check_log.txt with all 6 checks passed
"""
import json
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import richer as RC                                                  # noqa: E402
import itemknn as K                                                  # noqa: E402
import calibrate as CAL                                              # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import TrainingConfig, oof_feature_sets     # noqa: E402
from data import FEATURE_NAMES                                       # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize, user_level  # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

OUT = RC.HERE / "outputs"
ITEMKNN = RC.HERE.parent / "diagnostic_itemknn_cf_2026-11-30" / "outputs"
Q, LQ, FU = "Quality (mean_rating)", "Original LQ λ=100 (frozen)", "Blend α=0.5"
V4CF = "V4 + ItemKNN (α=0.5)"


def main():
    dh = RC.design_sha()
    assert "6 passed, 0 failed" in (OUT / "check_log.txt").read_text(), "checks have not all passed"
    movies, ratings, splits = X.load_all()
    split = splits[0]
    G = RC.fine_genres(movies)
    oof = oof_feature_sets(movies, split)
    fits = RC.fit_all(movies, split, G, oof)

    # V4 + ItemKNN ratio: SD(V4 in-sample) / SD(out-of-fold cf) on the shared background B20 rows
    store = CoefficientStore.load(X.ART / "coefficients.json",
                                  expected_fingerprint=data_fingerprint(movies, ratings, split.config, TrainingConfig()))
    crow, _ = CAL.calibration_rows(movies, split, store)
    c4, _, X4, m4 = fits["V4"]
    m4 = m4.assign(v4=RC.combine(X4, c4, True))
    mg = m4.merge(crow[["userId", "movieId", "cf"]], on=["userId", "movieId"], how="inner")
    assert len(mg) == len(m4)
    sd_v4, sd_cf = float(np.std(mg.v4, ddof=0)), float(np.std(mg.cf, ddof=0))
    ratio4 = sd_v4 / sd_cf
    knn = K.ItemKNN(split.background_ratings, split.config.pos_threshold)

    scorers = {k: RC.Scorer(fits[k][0], RC.VARIANTS[k], G) for k in RC.VARIANTS}
    recs, cand = [], []
    for t in X.SEEDS:
        sp = splits[t]
        for uid in sp.eligible_users(budget=20, role="validation"):
            u = sp.users[uid]
            assert u.role == "validation"
            ur = RC.user_ratings(ratings, uid)
            h, c, y = u.history(20), u.test_movie_ids, u.test_labels
            s = {k: sc.score(sp, ur, h, c) for k, sc in scorers.items()}
            cf = knn.score(h, c)
            s[V4CF] = s["V4"] + 0.5 * ratio4 * cf
            for k, v in s.items():
                assert np.all(np.isfinite(v))
                recs.append({"seed": t, "userId": uid, "budget": 20, "label": RC.NAMES.get(k, k), "auc": roc_auc(y, v)})
            for i, m in enumerate(c):
                cand.append([uid, t, int(m), int(y[i])] + [s[k][i] for k in list(RC.VARIANTS) + [V4CF]])
    res = pd.DataFrame(recs)
    base = pd.read_csv(ITEMKNN / "validation_per_user_seed.csv")
    base = base[base.label.isin([Q, LQ, FU])][res.columns]
    allres = pd.concat([base, res], ignore_index=True)
    summ = summarize(allres).set_index("label")
    v0 = allres[allres.label == RC.NAMES["V0"]].merge(base[base.label == LQ], on=["seed", "userId"])
    assert len(v0) == 201 and (v0.auc_x == v0.auc_y).all()

    def comp(a, b):
        x = paired_user_comparison(allres, a, b)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in x.items()}

    new = [RC.NAMES[k] for k in ("V1", "V2", "V3", "V4")] + [V4CF]
    C = [comp(a, b) for a in new for b in (LQ, FU, Q)]
    get = lambda a, b: next(x for x in C if x["a"] == a and x["b"] == b)
    verdict = lambda g: ("no validation improvement" if g <= 0 else "small exploratory difference" if g < 0.005
                         else "potentially useful exploratory gain requiring fresh confirmation")
    verdicts = {a: verdict(get(a, LQ)["mean_diff"]) for a in new[:4]}
    verdicts[V4CF + " (vs fusion)"] = verdict(get(V4CF, FU)["mean_diff"])

    def coef_names(k):
        v = RC.VARIANTS[k]
        dims = ([c for c in G.columns] + RC.CONT) if v["G"] else FEATURE_NAMES
        return [f"w[{d}]" for d in dims] + ([f"v[{d}]" for d in dims] if v["N"] else []) + ["beta_q", "bias"]

    coefs = {k: dict(zip(coef_names(k), map(float, fits[k][0]))) for k in RC.VARIANTS}
    allres.to_csv(OUT / "validation_per_user_seed.csv", index=False)
    user_level(allres, ("label",)).pivot(index="userId", columns="label", values="auc").to_csv(OUT / "validation_per_user.csv")
    pd.DataFrame(cand, columns=["userId", "seed", "movieId", "label"] + [f"score_{k}" for k in list(RC.VARIANTS) + ["V4_ItemKNN"]]) \
        .to_csv(OUT / "validation_candidate_scores.csv", index=False)
    pd.DataFrame([{"a": x["a"], "b": x["b"], "n_users": x["n_users"], "mean_diff": x["mean_diff"], "ci_boot_lo": x["ci_boot"][0],
                   "ci_boot_hi": x["ci_boot"][1], "improved": x["a_better"], "worsened": x["b_better"], "tied": x["ties"]}
                  for x in C]).to_csv(OUT / "comparisons.csv", index=False)
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh,
           "means_full_precision": {k: float(v) for k, v in summ["mean"].items()}, "comparisons": C, "verdicts": verdicts,
           "training": {k: fits[k][1] for k in RC.VARIANTS}, "coefficients": coefs,
           "v4_itemknn": {"sd_v4": sd_v4, "sd_cf": sd_cf, "ratio": ratio4, "rows": int(len(mg))}}
    (OUT / "validation_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    f = lambda x: f"{x['mean_diff']:+.4f} [{x['ci_boot'][0]:+.4f}, {x['ci_boot'][1]:+.4f}] | {x['a_better']}/{x['b_better']}/{x['ties']}"
    L = ["# Richer preference information — L20 validation results (exploratory)", "",
         f"Run {out['run_at']}. 67 validation users × seeds 0–2 (averaged within user). No test user, no E2, no tuning. "
         "Intervals: paired user bootstrap (10,000, seed 0), descriptive; repeated use of these users and multiple "
         "comparisons are not accounted for.", "",
         "| model | mean AUC | Δ vs original LQ [95% CI] | b/w/t | Δ vs LQ+ItemKNN fusion [95% CI] | b/w/t | Δ vs Quality [95% CI] | b/w/t |",
         "|---|---|---|---|---|---|---|---|",
         f"| Quality (frozen) | {summ.loc[Q, 'mean']:.6f} | | | | | | |",
         f"| Original LQ λ=100 (frozen) = V0 (identical per user) | {summ.loc[LQ, 'mean']:.6f} | | | | | | |",
         f"| LQ + ItemKNN fusion (frozen) | {summ.loc[FU, 'mean']:.6f} | | | | | | |"]
    for a in new:
        L.append(f"| {a} | {summ.loc[a, 'mean']:.6f} | {f(get(a, LQ))} | {f(get(a, FU))} | {f(get(a, Q))} |")
    L += ["", "Descriptive verdicts (V1–V4 vs original LQ; V4 + ItemKNN vs the fusion):", ""]
    L += [f"- {a}: **{v}**" for a, v in verdicts.items()]
    L += ["", f"Training rows: V0/V1/V3 {fits['V0'][1]['rows']:,} rows / {fits['V0'][1]['users']} users; V2/V4 "
          f"{fits['V2'][1]['rows']:,} / {fits['V2'][1]['users']} (excluded {fits['V2'][1]['excluded_too_few_neutral']} user "
          f"with < {RC.MIN_NEUTRAL} neutral ratings). V4 + ItemKNN ratio = {ratio4:.4f}."]
    (OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nselected coefficients:")
    for k in ("V1", "V2"):
        print(k, {n: round(v, 4) for n, v in coefs[k].items()})


if __name__ == "__main__":
    main()
