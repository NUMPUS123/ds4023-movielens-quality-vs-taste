"""L20 validation comparison (DESIGN.md sections 6-7). Validation users only.  python -B run_validation.py"""

import hashlib
import json
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import itemknn as K                                                  # noqa: E402
import evalcf as E                                                   # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import TrainingConfig                      # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize, user_level  # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

OUT = K.HERE / "outputs"
dh = json.loads((K.HERE / "design_hash.json").read_text())["sha256"]
assert hashlib.sha256((K.HERE / "DESIGN.md").read_bytes()).hexdigest() == dh, "DESIGN.md changed after it was hashed"
assert hashlib.sha256((OUT / "scales.json").read_bytes()).hexdigest() in (K.HERE / "DESIGN.md").read_text()

movies, ratings, splits = X.load_all()
assert X.background_identical(splits)
store = CoefficientStore.load(X.ART / "coefficients.json",
                              expected_fingerprint=data_fingerprint(movies, ratings, splits[0].config, TrainingConfig()))
fz = json.loads((X.ART / "frozen_config.json").read_text())
knn = K.ItemKNN(splits[0].background_ratings, splits[0].config.pos_threshold)
R = E.SCALES["ratio_lq_over_cf"]

LAB = {"quality": "Quality (mean_rating)", "lq": "Original LQ λ=100 (frozen)", "cf": "Pure collaborative (ItemKNN cf)",
       **{a: f"Blend α={a:g}" for a in K.ALPHAS}}
recs, cov = [], []
for (seed, uid), s in E.all_scores(splits, store, knn, R).items():
    u = splits[seed].users[uid]
    assert u.role == "validation"
    for key, lab in LAB.items():
        recs.append({"seed": seed, "userId": uid, "role": u.role, "budget": K.BUDGET, "label": lab,
                     "auc": roc_auc(u.test_labels, s[key]), "n_test_pos": int(u.test_labels.sum()),
                     "n_test_neg": int((1 - u.test_labels).sum())})
    assert np.array_equal(s[0.0], s["lq"])
    h, c = u.history(K.BUDGET), u.test_movie_ids
    cov.append({"seed": seed, "userId": uid, "history_known": int(knn.known(h).sum()), "history_len": len(h),
                "candidates": len(c), "candidates_known": int(knn.known(c).sum()), "candidates_cf_positive": int((s["cf"] > 0).sum()),
                "pos_cf_positive": int((s["cf"][u.test_labels == 1] > 0).sum()), "pos": int(u.test_labels.sum()),
                "neg_cf_positive": int((s["cf"][u.test_labels == 0] > 0).sum()), "neg": int((1 - u.test_labels).sum())})
res = pd.DataFrame(recs)
cov = pd.DataFrame(cov)
res.to_csv(OUT / "validation_per_user_seed.csv", index=False)
user_level(res, ("label",)).pivot(index="userId", columns="label", values="auc").to_csv(OUT / "validation_per_user.csv")
cov.to_csv(OUT / "coverage_per_user_seed.csv", index=False)
assert res.userId.nunique() == 67 and len(res) == 201 * len(LAB)

summ = summarize(res).set_index("label")
dev = abs(float(summ.loc[LAB["lq"], "mean"]) - fz["selection_scores"]["lq ridge=100"])
assert dev <= 1e-12 and float(summ.loc[LAB[0.0], "mean"]) == float(summ.loc[LAB["lq"], "mean"])

# ---- α selection: highest mean, ties -> smaller α ----
means = {a: float(summ.loc[LAB[a], "mean"]) for a in K.ALPHAS}
sel = max(K.ALPHAS, key=lambda a: (means[a], -a))
gain = means[sel] - means[0.0]
verdict = ("no validation improvement" if sel == 0.0 else
           "small exploratory gain" if gain < 0.005 else "potentially useful exploratory gain requiring fresh confirmation")


def comp(a, b):
    c = paired_user_comparison(res, a, b)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}


models = [LAB["cf"]] + [LAB[a] for a in K.ALPHAS if a > 0]
C = [comp(m, LAB["lq"]) for m in models] + [comp(m, LAB["quality"]) for m in [LAB["lq"]] + models]
sel_vs_lq = comp(LAB[sel], LAB["lq"]) if sel > 0 else None
cdf = pd.DataFrame([{"a": c["a"], "b": c["b"], "n_users": c["n_users"], "mean_diff": c["mean_diff"],
                     "ci_boot_lo": c["ci_boot"][0], "ci_boot_hi": c["ci_boot"][1], "improved": c["a_better"],
                     "worsened": c["b_better"], "tied": c["ties"]} for c in C])
cdf.to_csv(OUT / "comparisons.csv", index=False)

coverage = {
    "history_movies_known_share": float(cov.history_known.sum() / cov.history_len.sum()),
    "histories_with_all_movies_known": int((cov.history_known == cov.history_len).sum()),
    "histories_usable_some_candidate_cf_positive": int((cov.candidates_cf_positive > 0).sum()), "histories": int(len(cov)),
    "candidates": int(cov.candidates.sum()), "candidates_known_share": float(cov.candidates_known.sum() / cov.candidates.sum()),
    "candidates_cf_positive_share": float(cov.candidates_cf_positive.sum() / cov.candidates.sum()),
    "positives_cf_positive_share": float(cov.pos_cf_positive.sum() / cov.pos.sum()),
    "negatives_cf_positive_share": float(cov.neg_cf_positive.sum() / cov.neg.sum()),
    "user_seed_cf_positive_share_p10_median_p90": [float(x) for x in
                                                   (cov.candidates_cf_positive / cov.candidates).quantile([.1, .5, .9])]}
out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "scales": E.SCALES,
       "n_validation_users": 67, "seeds": list(X.SEEDS), "lq_dev_from_frozen": dev,
       "means_full_precision": {k: float(v) for k, v in summ["mean"].items()},
       "alpha_means": {f"{a:g}": means[a] for a in K.ALPHAS}, "selected_alpha": sel, "selected_gain_vs_lq": gain,
       "verdict": verdict, "selected_vs_lq": sel_vs_lq, "comparisons": C, "coverage_validation": coverage,
       "knn": {"users": int(len(knn.users)), "items": int(len(knn.items)), "k": K.K_NEIGHBOURS, "shrink": K.SHRINK}}
(OUT / "validation_results.json").write_text(json.dumps(out, indent=2))

# ---- summary ----
order = [LAB["quality"], LAB["lq"], LAB["cf"]] + [LAB[a] for a in K.ALPHAS]
L = ["# ItemKNN + frozen LQ — L20 validation results (exploratory)", "",
     f"Run {out['run_at']}. 67 validation users, seeds 0–2 averaged within user; no test user scored, no E2. "
     "The validation users were examined repeatedly before; intervals are descriptive (95% percentile bootstrap over "
     "users, 10,000 resamples), multiple comparisons are uncorrected, and choosing α on these users is optimistic.", "",
     f"Ratio LQ_scale/CF_scale = {R:.4f} (background out-of-fold calibration only). Original LQ reproduces the frozen "
     f"value (|Δ| {dev:.1e}); α=0 is identical to it.", "",
     f"**Selected α = {sel:g}** (highest mean; ties → smaller α). Gain vs original LQ = {gain:+.6f}. "
     f"Descriptive verdict: **{verdict}**.", "",
     "| model | mean AUC | Δ vs original LQ [95% CI] | better/worse/tied | Δ vs Quality [95% CI] | better/worse/tied |",
     "|---|---|---|---|---|---|"]
for lab in order:
    v_lq = next((c for c in C if c["a"] == lab and c["b"] == LAB["lq"]), None)
    v_q = next((c for c in C if c["a"] == lab and c["b"] == LAB["quality"]), None)
    f = lambda c: ("—", "—") if c is None else (f"{c['mean_diff']:+.4f} [{c['ci_boot'][0]:+.4f}, {c['ci_boot'][1]:+.4f}]",
                                                 f"{c['a_better']}/{c['b_better']}/{c['ties']}")
    a1, b1 = f(v_lq)
    a2, b2 = f(v_q)
    if lab == LAB[0.0]:
        a1, b1, a2, b2 = "identical to original LQ", "", "same as original LQ", ""
    L.append(f"| {lab} | {summ.loc[lab, 'mean']:.6f} | {a1} | {b1} | {a2} | {b2} |")
cv = coverage
L += ["", "## Collaborative coverage (validation, 201 user × seed)", "",
      f"- History movies with a background item vector: {cv['history_movies_known_share']:.1%}; histories with all 20 known: "
      f"{cv['histories_with_all_movies_known']} / {cv['histories']}.",
      f"- Usable histories (≥1 candidate with cf > 0): {cv['histories_usable_some_candidate_cf_positive']} / {cv['histories']}.",
      f"- Candidate predictions with cf > 0: {cv['candidates_cf_positive_share']:.1%} of {cv['candidates']:,} "
      f"(liked candidates {cv['positives_cf_positive_share']:.1%}, low-rated candidates {cv['negatives_cf_positive_share']:.1%}); "
      f"candidates with an item vector: {cv['candidates_known_share']:.1%}.",
      f"- Per user × seed share of candidates with cf > 0: p10 {cv['user_seed_cf_positive_share_p10_median_p90'][0]:.1%}, "
      f"median {cv['user_seed_cf_positive_share_p10_median_p90'][1]:.1%}, p90 {cv['user_seed_cf_positive_share_p10_median_p90'][2]:.1%}.",
      f"- Background calibration rows: cf > 0 {E.SCALES['rows_cf_positive_share']:.1%}, candidate known "
      f"{E.SCALES['rows_candidate_known_share']:.1%}."]
(OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
