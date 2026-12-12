"""Label-free, read-only scale inspection (DEFINITIONS.md). No fused scores, no AUCs.  python -B inspect_scales.py"""

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from scipy.stats import spearmanr                                    # noqa: E402

HERE = Path(__file__).resolve().parent
RF = HERE.parent / "diagnostic_rank_fusion_2026-11-30"
IK = HERE.parent / "diagnostic_itemknn_cf_2026-11-30"
OUT = HERE / "outputs"
Q = [0, 5, 25, 50, 75, 95, 100]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- 1. verify inputs (labels never loaded) ----
man = json.loads((RF / "outputs" / "export_manifest.json").read_text())
npz = RF / "outputs" / "validation_candidate_scores.npz"
V = {"npz_sha256_matches_manifest": sha(npz) == man["outputs"]["validation_candidate_scores.npz"]["sha256"],
     "export_checks_passed": man["verification"]["ALL_CHECKS_PASS"]}
z = np.load(npz)
df = pd.DataFrame({k: z[k] for k in ("userId", "seed", "movieId", "lq_score", "cf_raw")})     # 'label' is not read
scales = json.loads((IK / "outputs" / "scales.json").read_text())
G = scales["ratio_lq_over_cf"]
V.update({"scales_json_sha256_in_itemknn_design": sha(IK / "outputs" / "scales.json") in (IK / "DESIGN.md").read_text(),
          "global_ratio": G, "global_ratio_equals_manifest": G == man["source_configuration"]["ratio_lq_over_cf"],
          "rows": int(len(df)), "rows_expected_13560": len(df) == 13560,
          "keys_unique": not df.duplicated(["userId", "seed", "movieId"]).any(),
          "scores_finite": bool(np.isfinite(df[["lq_score", "cf_raw"]].to_numpy()).all()),
          "users": int(df.userId.nunique()), "user_seed_sets": int(df.groupby(["userId", "seed"]).ngroups)})
assert all(v for k, v in V.items() if isinstance(v, bool)) and V["users"] == 67 and V["user_seed_sets"] == 201, V


# ---- 2. per-set statistics ----
def set_stats(g, lq="lq_score", cf="cf_raw"):
    a, c = g[lq].to_numpy(), g[cf].to_numpy()
    sl, sc = float(np.std(a, ddof=0)), float(np.std(c, ddof=0))
    nz = int((c != 0).sum())
    d = sl / sc if sc > 0 else np.nan
    return pd.Series({"n": len(a), "sd_lq": sl, "sd_cf": sc, "mean_cf": float(c.mean()), "nonzero_cf": nz,
                      "nonzero_frac": nz / len(a), "distinct_cf": int(np.unique(c).size),
                      "cf_zero_variance": sc == 0, "lq_zero_variance": sl == 0,
                      "desired_ratio": d, "rel_to_global": d / G if sc > 0 else np.nan,
                      "contribution": 0.5 * G * sc / sl if sl > 0 else np.nan})


S = df.groupby(["userId", "seed"]).apply(set_stats).reset_index()
S["low_coverage"] = (S.nonzero_cf < 3) | (S.nonzero_frac < 0.10)
S["below_half"] = S.rel_to_global < 0.5
S["above_double"] = S.rel_to_global > 2
S["log2_rel"] = np.log2(S.rel_to_global)
S.to_csv(OUT / "per_set_stats.csv", index=False)

# background reference (label-free): one set per background user, from the rows the global ratio came from
bgr = pd.read_csv(IK / "outputs" / "calibration_rows.csv", usecols=["userId", "lq", "cf"])
B = bgr.groupby("userId").apply(lambda g: set_stats(g, "lq", "cf")).reset_index()
B["low_coverage"] = (B.nonzero_cf < 3) | (B.nonzero_frac < 0.10)
B.to_csv(OUT / "background_reference_per_user_stats.csv", index=False)
pooled_check = float(np.std(bgr.lq, ddof=0) / np.std(bgr.cf, ddof=0))


def qs(x):
    x = pd.Series(x).dropna()
    return {f"p{q}": float(np.percentile(x, q)) for q in Q} | {"n_defined": int(len(x))}


# ---- 3. user-level aggregation (seeds within user) ----
gm = lambda s: float(np.exp(np.log(s.dropna()).mean())) if s.notna().any() else np.nan
U = S.groupby("userId").agg(n_mean=("n", "mean"), nonzero_frac_mean=("nonzero_frac", "mean"),
                            desired_ratio_gm=("desired_ratio", gm), rel_to_global_gm=("rel_to_global", gm),
                            contribution_mean=("contribution", "mean"),
                            seed_fold_change=("desired_ratio", lambda s: float(s.max() / s.min()) if s.notna().sum() > 1 else np.nan),
                            log2_rel_sd_across_seeds=("log2_rel", lambda s: float(s.std(ddof=0))))
U.to_csv(OUT / "per_user_stats.csv")

tot_var = float(S.log2_rel.var(ddof=0))
within = float(S.groupby("userId").log2_rel.var(ddof=0).mean())
between = float(S.groupby("userId").log2_rel.mean().var(ddof=0))

# ---- dependence on size and coverage ----
sp = lambda a, b: float(spearmanr(a, b, nan_policy="omit").statistic)
corr = {"set_level": {f"rel_to_global vs {c}": sp(S.rel_to_global, S[c]) for c in ("n", "nonzero_frac", "nonzero_cf", "distinct_cf", "mean_cf")}
        | {f"contribution vs {c}": sp(S.contribution, S[c]) for c in ("n", "nonzero_frac", "nonzero_cf")},
        "user_level": {"rel_to_global_gm vs n_mean": sp(U.rel_to_global_gm, U.n_mean),
                       "rel_to_global_gm vs nonzero_frac_mean": sp(U.rel_to_global_gm, U.nonzero_frac_mean),
                       "contribution_mean vs nonzero_frac_mean": sp(U.contribution_mean, U.nonzero_frac_mean)}}
S["size_bin"] = pd.cut(S.n, [0, 20, 40, 80, np.inf], labels=["≤20", "21–40", "41–80", ">80"])
S["cov_bin"] = pd.cut(S.nonzero_frac, [-1e-9, .25, .5, .75, 1.0000001], right=False, labels=["[0,.25)", "[.25,.5)", "[.5,.75)", "[.75,1]"])
bins = {b: S.groupby(b, observed=False).agg(sets=("n", "size"), median_rel=("rel_to_global", "median"),
                                             median_contribution=("contribution", "median"),
                                             below_half=("below_half", "sum"), above_double=("above_double", "sum"))
        for b in ("size_bin", "cov_bin")}
for b, t in bins.items():
    t.to_csv(OUT / f"by_{b}.csv")

cols = ["userId", "seed", "n", "nonzero_cf", "nonzero_frac", "distinct_cf", "sd_lq", "sd_cf", "mean_cf", "desired_ratio", "rel_to_global", "contribution"]
ext = {"lowest_rel": S.nsmallest(5, "rel_to_global")[cols].to_dict("records"),
       "highest_rel": S.nlargest(5, "rel_to_global")[cols].to_dict("records")}

res = {"inputs": V, "sd_convention": "population SD, np.std(ddof=0), as in calibrate.py",
       "global_ratio_recomputed_from_background_rows": pooled_check,
       "set_level": {"desired_ratio": qs(S.desired_ratio), "rel_to_global": qs(S.rel_to_global), "contribution": qs(S.contribution),
                     "cf_zero_variance_sets": int(S.cf_zero_variance.sum()), "lq_zero_variance_sets": int(S.lq_zero_variance.sum()),
                     "low_coverage_sets": int(S.low_coverage.sum()), "below_half": int(S.below_half.sum()),
                     "above_double": int(S.above_double.sum()), "sets": int(len(S)),
                     "n": qs(S.n), "nonzero_frac": qs(S.nonzero_frac), "nonzero_cf": qs(S.nonzero_cf)},
       "user_level": {"rel_to_global_gm": qs(U.rel_to_global_gm), "contribution_mean": qs(U.contribution_mean),
                      "below_half": int((U.rel_to_global_gm < .5).sum()), "above_double": int((U.rel_to_global_gm > 2).sum()),
                      "users": int(len(U)), "seed_fold_change": qs(U.seed_fold_change),
                      "users_seed_fold_change_over_2": int((U.seed_fold_change > 2).sum())},
       "log2_rel_variance": {"total": tot_var, "within_user_across_seeds": within, "between_user_means": between},
       "spearman": corr, "background_reference": {"rel_to_global": qs(B.rel_to_global), "contribution": qs(B.contribution),
                                                  "nonzero_frac": qs(B.nonzero_frac), "n": qs(B.n), "users": int(len(B)),
                                                  "below_half": int((B.rel_to_global < .5).sum()),
                                                  "above_double": int((B.rel_to_global > 2).sum()),
                                                  "low_coverage": int(B.low_coverage.sum()), "cf_zero_variance": int(B.cf_zero_variance.sum())},
       "extremes": ext}
(OUT / "inspection_results.json").write_text(json.dumps(res, indent=2, default=float, ensure_ascii=False))


# ---- markdown ----
def row(name, d):
    return f"| {name} | " + " | ".join(f"{d[f'p{q}']:.3g}" for q in Q) + f" | {d['n_defined']} |"


H = "| quantity | min | p5 | p25 | p50 | p75 | p95 | max | defined |\n|---|---|---|---|---|---|---|---|---|"
sl, ul, bg = res["set_level"], res["user_level"], res["background_reference"]
L = ["# Label-free scale inspection (validation L20, read-only)", "",
     f"Inputs verified: {json.dumps({k: v for k, v in V.items() if k not in ('global_ratio',)})}.",
     f"Global ratio (exact) = {G!r}; recomputed from the background rows = {pooled_check!r}. SD = population SD (ddof=0), as in calibrate.py.",
     "No labels, AUCs or fused scores were computed or read.", "",
     "## User × seed sets (201; descriptive — repeated seeds of one user are not independent)", "", H,
     row("desired ratio sd_lq/sd_cf", sl["desired_ratio"]), row("desired / global", sl["rel_to_global"]),
     row("CF contribution at α_score=0.5", sl["contribution"]), row("candidates n", sl["n"]),
     row("nonzero-CF fraction", sl["nonzero_frac"]), row("nonzero-CF count", sl["nonzero_cf"]), "",
     f"CF zero-variance sets: {sl['cf_zero_variance_sets']}; LQ zero-variance sets: {sl['lq_zero_variance_sets']}; "
     f"low-coverage sets: {sl['low_coverage_sets']}; desired/global < 0.5: {sl['below_half']}; > 2: {sl['above_double']} (of {sl['sets']}).", "",
     "## Users (67; seeds aggregated within user)", "", H,
     row("desired / global (geometric mean over seeds)", ul["rel_to_global_gm"]),
     row("CF contribution (mean over seeds)", ul["contribution_mean"]),
     row("seed fold change max/min of desired ratio", ul["seed_fold_change"]), "",
     f"Users with desired/global < 0.5: {ul['below_half']}; > 2: {ul['above_double']}; users whose desired ratio varies more "
     f"than 2-fold across seeds: {ul['users_seed_fold_change_over_2']}.",
     f"Variance of log2(desired/global): total {tot_var:.3f}; within user across seeds {within:.3f}; between user means {between:.3f}.", "",
     "## Background reference (130 background users, B20 Query sets — the rows the global ratio came from)", "", H,
     row("desired / global", bg["rel_to_global"]), row("CF contribution at α_score=0.5", bg["contribution"]),
     row("nonzero-CF fraction", bg["nonzero_frac"]), "",
     f"Background users with desired/global < 0.5: {bg['below_half']}; > 2: {bg['above_double']}; low coverage: {bg['low_coverage']}; "
     f"CF zero variance: {bg['cf_zero_variance']}.", "",
     "## Dependence on set size and coverage (Spearman)", ""]
L += [f"- {k}: {v:+.2f}" for lvl in corr.values() for k, v in lvl.items()]
for b, t in bins.items():
    L += ["", f"By {b}:", "", "| bin | sets | median desired/global | median contribution | < 0.5 | > 2 |", "|---|---|---|---|---|---|"]
    L += [f"| {i} | {r.sets} | {r.median_rel:.3f} | {r.median_contribution:.3f} | {r.below_half} | {r.above_double} |" for i, r in t.iterrows()]
L += ["", "## Extreme sets (scores, counts, coverage only)", ""]
for k, recs in ext.items():
    L += [f"{k}:", ""] + [f"- user {int(r['userId'])} seed {int(r['seed'])}: n={int(r['n'])}, nonzero CF={int(r['nonzero_cf'])} "
                          f"({r['nonzero_frac']:.0%}), distinct CF={int(r['distinct_cf'])}, sd_lq={r['sd_lq']:.3f}, sd_cf={r['sd_cf']:.4f}, "
                          f"desired/global={r['rel_to_global']:.2f}, contribution={r['contribution']:.2f}" for r in recs] + [""]
(OUT / "inspection_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
