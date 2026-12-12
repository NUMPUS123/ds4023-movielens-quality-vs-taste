"""L20 validation comparison of weighted rank fusion (DESIGN.md sections 4-5).  python -B run_validation.py"""

import hashlib
import json
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import rankfusion as RF                                              # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize, user_level  # noqa: E402

OUT = RF.HERE / "outputs"
dh = json.loads((RF.HERE / "design_hash.json").read_text())["sha256"]
assert hashlib.sha256((RF.HERE / "DESIGN.md").read_bytes()).hexdigest() == dh, "DESIGN.md changed after it was hashed"
man = json.loads((OUT / "export_manifest.json").read_text())
assert man["verification"]["ALL_CHECKS_PASS"]
assert hashlib.sha256((OUT / "validation_candidate_scores.npz").read_bytes()).hexdigest() == \
    man["outputs"]["validation_candidate_scores.npz"]["sha256"]
saved = json.loads((RF.HERE.parent / "diagnostic_itemknn_cf_2026-11-30" / "outputs" / "validation_results.json").read_text())

df = RF.load_scores()
LQ, SB, CF = "Original LQ λ=100 (frozen)", "Score fusion α_score=0.5 (frozen)", "Pure collaborative (ItemKNN cf)"
cols = {LQ: df.lq_score, SB: df.score_blend_a05, CF: df.cf_raw}
paths = {}
for a in RF.ALPHAS:
    f, p = RF.fuse_all(df, a)
    cols[f"Rank fusion α_rank={a:g}"] = f
    paths[a] = pd.Series(p).value_counts().to_dict()
recs = []
for (s, u), g in df.groupby(["seed", "userId"], sort=False):
    y = g.label.to_numpy()
    for lab, v in cols.items():
        recs.append({"seed": int(s), "userId": int(u), "role": "validation", "budget": 20, "label": lab,
                     "auc": roc_auc(y, v.loc[g.index].to_numpy()), "n_candidates": len(g)})
res = pd.DataFrame(recs)
res.to_csv(OUT / "validation_per_user_seed.csv", index=False)
user_level(res, ("label",)).pivot(index="userId", columns="label", values="auc").to_csv(OUT / "validation_per_user.csv")
summ = summarize(res).set_index("label")
assert abs(summ.loc[LQ, "mean"] - saved["means_full_precision"]["Original LQ λ=100 (frozen)"]) <= 1e-12
assert abs(summ.loc[SB, "mean"] - saved["means_full_precision"]["Blend α=0.5"]) <= 1e-12

RLAB = {a: f"Rank fusion α_rank={a:g}" for a in RF.ALPHAS}
means = {a: float(summ.loc[RLAB[a], "mean"]) for a in RF.ALPHAS}
sel = max(RF.ALPHAS, key=lambda a: (means[a], -a))


def comp(a, b):
    c = paired_user_comparison(res, a, b)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}


primary = comp(RLAB[sel], SB)
C = [comp(RLAB[a], b) for a in RF.ALPHAS if a > 0 for b in (LQ, SB)] + [comp(SB, LQ), comp(CF, LQ), comp(CF, SB)]
pd.DataFrame([{"a": c["a"], "b": c["b"], "n_users": c["n_users"], "mean_diff": c["mean_diff"], "ci_boot_lo": c["ci_boot"][0],
               "ci_boot_hi": c["ci_boot"][1], "improved": c["a_better"], "worsened": c["b_better"], "tied": c["ties"]}
              for c in [primary] + C]).to_csv(OUT / "comparisons.csv", index=False)
beats = [a for a in RF.ALPHAS if means[a] > float(summ.loc[SB, "mean"])]
recommend = ("retain the existing score fusion (α_score=0.5) as the candidate method; no rank-fusion α_rank has a higher "
             "validation mean" if not beats else
             f"rank fusion α_rank={sel:g} has a higher validation mean than the score fusion — an exploratory observation "
             "on repeatedly examined users that needs fresh confirmation, not a confirmed improvement")

sizes = df.groupby(["seed", "userId"]).size()
zero_share = float((df.cf_raw == 0).mean())
all_equal = int(sum(np.all(g.cf_raw.to_numpy() == g.cf_raw.iloc[0]) for _, g in df.groupby(["seed", "userId"])))
diag = {"zero_cf_fraction": zero_share, "zero_cf_fraction_liked": float((df.cf_raw[df.label == 1] == 0).mean()),
        "zero_cf_fraction_low_rated": float((df.cf_raw[df.label == 0] == 0).mean()), "all_equal_cf_sets": all_equal,
        "candidate_sets": int(len(sizes)),
        "set_size": {"min": int(sizes.min()), "q1": float(sizes.quantile(.25)), "median": float(sizes.median()),
                     "q3": float(sizes.quantile(.75)), "max": int(sizes.max()), "mean": float(sizes.mean())},
        "fusion_paths": {f"{a:g}": paths[a] for a in RF.ALPHAS}}
out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "means_full_precision": {k: float(v) for k, v in summ["mean"].items()},
       "rank_alpha_means": {f"{a:g}": means[a] for a in RF.ALPHAS}, "selected_alpha_rank": sel, "primary": primary,
       "comparisons": C, "recommendation": recommend, "diagnostics": diag}
(OUT / "validation_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

f = lambda c: f"{c['mean_diff']:+.4f} [{c['ci_boot'][0]:+.4f}, {c['ci_boot'][1]:+.4f}] | {c['a_better']}/{c['b_better']}/{c['ties']}"
get = lambda a, b: next(c for c in C if c["a"] == a and c["b"] == b)
L = ["# Weighted rank fusion — L20 validation results (exploratory)", "",
     f"Run {out['run_at']}. 67 validation users, seeds 0–2 averaged within user, then users equally. No test user, no E2, "
     "no training. Intervals: paired user bootstrap (10,000, seed 0), descriptive; not corrected for α selection or multiple "
     "comparisons. Rank fusion is computed within each held-out candidate set and does not generalise to full-catalogue "
     "ranking. α_rank and α_score are different parameters.", "",
     f"**Selected α_rank = {sel:g}** (highest mean, ties → smaller). "
     f"**Primary — selected rank fusion − score fusion (α_score=0.5): {f(primary)}** (difference [95% CI] | better/worse/tied).", "",
     f"Recommendation: {recommend}.", "",
     "| model | mean AUC | Δ vs original LQ [95% CI] | better/worse/tied | Δ vs score fusion [95% CI] | better/worse/tied |", "|---|---|---|---|---|---|"]
L.append(f"| {LQ} | {summ.loc[LQ, 'mean']:.6f} | — | — | {f(comp(LQ, SB))} |")
L.append(f"| {SB} | {summ.loc[SB, 'mean']:.6f} | {f(get(SB, LQ))} | — | — |")
L.append(f"| {CF} | {summ.loc[CF, 'mean']:.6f} | {f(get(CF, LQ))} | {f(get(CF, SB))} |")
L.append(f"| {RLAB[0.0]} | {means[0.0]:.6f} | identical to original LQ | — | same as the LQ row | — |")
L += [f"| {RLAB[a]} | {means[a]:.6f} | {f(get(RLAB[a], LQ))} | {f(get(RLAB[a], SB))} |" for a in RF.ALPHAS if a > 0]
ss = diag["set_size"]
L += ["", "## Candidate sets and CF ties", "",
      f"- Candidate sets: {diag['candidate_sets']} (user × seed); size min {ss['min']}, Q1 {ss['q1']:g}, median {ss['median']:g}, "
      f"Q3 {ss['q3']:g}, max {ss['max']} (mean {ss['mean']:.1f}).",
      f"- Zero CF scores: {zero_share:.1%} of candidates (liked {diag['zero_cf_fraction_liked']:.1%}, low-rated "
      f"{diag['zero_cf_fraction_low_rated']:.1%}); they form one tied group per set at its average rank.",
      f"- All-equal-CF sets (fallback to original LQ): {all_equal}."]
(OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
