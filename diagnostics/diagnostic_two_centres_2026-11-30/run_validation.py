"""L20 validation comparison (DESIGN.md sections 5-6). Validation users only.  python -B run_validation.py"""

import hashlib
import json
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import twoc as T                                                     # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import TrainingConfig, oof_feature_sets    # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize, user_level  # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

OUT = T.HERE / "outputs"
OUT.mkdir(exist_ok=True)
dh = json.loads((T.HERE / "design_hash.json").read_text())["sha256"]
assert hashlib.sha256((T.HERE / "DESIGN.md").read_bytes()).hexdigest() == dh, "DESIGN.md changed after it was hashed"

movies, ratings, splits = X.load_all()
assert X.background_identical(splits)
tcfg = TrainingConfig()
orig = CoefficientStore.load(X.ART / "coefficients.json",
                             expected_fingerprint=data_fingerprint(movies, ratings, splits[0].config, tcfg))
fz = json.loads((X.ART / "frozen_config.json").read_text())

# ---- training (B20 background rows, deviations from the nearest of two Support centres) ----
rows, log, tinfo = T.training_rows(movies, splits[0], 2, tcfg, oof=oof_feature_sets(movies, splits[0], tcfg))
coefs = T.train(rows)
names = [f"w{j + 1}" for j in range(8)] + ["beta", "bias"]
ctab = pd.DataFrame({"Two-centre Hybrid λ=0": pd.Series(coefs["hybrid"], index=["alpha", "beta", "bias"]),
                     **{f"Two-centre LQ λ={l:g}": pd.Series(coefs[l], index=names) for l in T.GRID},
                     "Original Hybrid λ=0 (stored)": pd.Series(orig.get("hybrid", "full8", 20, 0.0).coef, index=["alpha", "beta", "bias"]),
                     **{f"Original LQ λ={l:g} (stored)": pd.Series(orig.get("learned_quadratic", "full8", 20, l).coef, index=names)
                        for l in T.GRID}})
ctab.to_csv(OUT / "coefficients_B20.csv")
tinfo.drop(columns="centres").to_csv(OUT / "cluster_diagnostics_training.csv", index=False)

# ---- evaluation: originals via the original evaluation path, two-centre models with their own loop ----
ORIG_LABELS = {"Quality (mean_rating)": ("mean_rating", 0.0), "Original Euclidean full8": ("euclidean", 0.0),
               "Original Hybrid full8 λ=0": ("hybrid_full8", 0.0),
               **{f"Original LQ λ={l:g}": ("learned_quadratic_full8", l) for l in T.GRID}}
res_o = X.run(splits, orig, ORIG_LABELS, "validation", T.BUDGET)
TC = {"Two-centre Euclidean": ("euclidean", None), "Two-centre Hybrid λ=0": ("hybrid", coefs["hybrid"]),
      **{f"Two-centre LQ λ={l:g}": ("learned_quadratic", coefs[l]) for l in T.GRID}}
recs, clus = [], []
for seed, split in splits.items():
    for uid in split.eligible_users(budget=T.BUDGET, role="validation"):
        u = split.users[uid]
        assert u.role == "validation"
        hist, test = u.history(T.BUDGET), u.test_movie_ids
        assert not set(hist) & set(test)
        Xh, Xt = split.X(hist), split.X(test)
        for lab, (kind, c) in TC.items():
            m = T.TwoCentre(kind, c).fit(Xh)
            s = m.score(Xt)
            assert np.all(np.isfinite(s))
            recs.append({"seed": seed, "userId": uid, "role": u.role, "budget": T.BUDGET, "model": "two_centre_" + kind,
                         "config": "", "label": lab, "auc": roc_auc(u.test_labels, s),
                         "n_test_pos": int(u.test_labels.sum()), "n_test_neg": int((1 - u.test_labels).sum())})
        C, n, fb = T.centres(Xh)
        clus.append({"seed": seed, "userId": uid, "n_distinct_history": len(np.unique(Xh, axis=0)),
                     **T.cluster_record(C, n, fb, Xt)})
res = pd.concat([res_o, pd.DataFrame(recs)], ignore_index=True)
res.to_csv(OUT / "validation_per_user_seed.csv", index=False)
user_level(res, ("label",)).to_csv(OUT / "validation_per_user.csv", index=False)
clus = pd.DataFrame(clus)
clus.to_csv(OUT / "cluster_diagnostics_validation.csv", index=False)

summ = summarize(res).set_index("label")
dev = max(abs(float(summ.loc[f"Original LQ λ={l:g}", "mean"]) - fz["selection_scores"][f"lq ridge={l:g}"]) for l in T.GRID)
dev = max(dev, abs(float(summ.loc["Original Hybrid full8 λ=0", "mean"]) - fz["selection_scores"]["hybrid full8"]))
assert dev <= 1e-12, dev
assert res.userId.nunique() == 67 and set(res.role) == {"validation"}


# ---- comparisons ----
def comp(a, b, kind):
    c = paired_user_comparison(res, a, b)
    return {"kind": kind, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}}


BASE = "Original LQ λ=100"
C = [comp("Two-centre LQ λ=100", BASE, "PRIMARY"),
     comp("Two-centre Hybrid λ=0", "Original Hybrid full8 λ=0", "secondary"),
     comp("Two-centre Euclidean", "Original Euclidean full8", "secondary")]
C += [comp(f"Two-centre LQ λ={l:g}", BASE, "secondary: grid vs baseline") for l in T.GRID if l != 100.0]
C += [comp(f"Two-centre LQ λ={l:g}", f"Original LQ λ={l:g}", "secondary: same λ (descriptive)") for l in T.GRID]
ORDER = ["Two-centre Euclidean", "Two-centre Hybrid λ=0"] + [f"Two-centre LQ λ={l:g}" for l in T.GRID]
best = max(ORDER, key=lambda lab: (float(summ.loc[lab, "mean"]), -ORDER.index(lab)))
C += [comp(best, BASE, "secondary: validation-selected (SELECTION-BIASED)")]
C += [comp(lab, BASE, "reference vs baseline") for lab in ["Quality (mean_rating)", "Original Euclidean full8",
                                                           "Original Hybrid full8 λ=0", "Two-centre Euclidean",
                                                           "Two-centre Hybrid λ=0"]]
prim = C[0]
verdict = ("benefit" if prim["mean_diff"] > 0 and prim["ci_boot"][0] > 0 else
           "inconclusive" if prim["mean_diff"] > 0 else "no benefit")
cmp_df = pd.DataFrame([{"kind": c["kind"], "a": c["a"], "b": c["b"], "n_users": c["n_users"], "mean_diff": c["mean_diff"],
                        "ci_boot_lo": c["ci_boot"][0], "ci_boot_hi": c["ci_boot"][1], "ci_t_lo": c["ci_t"][0],
                        "ci_t_hi": c["ci_t"][1], "improved": c["a_better"], "worsened": c["b_better"], "tied": c["ties"]}
                       for c in C])
cmp_df.to_csv(OUT / "comparisons.csv", index=False)

# ---- cluster summaries ----


def csum(df, smaller_col="smaller"):
    two = df[df.n_centres == 2]
    return {"units": int(len(df)), "fallback_one_centre": int(df.fallback.sum()),
            "smaller_cluster_size_counts": {int(k): int(v) for k, v in two[smaller_col].value_counts().sort_index().items()},
            "singleton_smaller_cluster": int((two[smaller_col] == 1).sum()),
            "highly_imbalanced_smaller_le_3": int((two[smaller_col] <= T.IMBALANCED_MAX).sum()),
            "centre_distance_median": float(two.centre_distance.median()),
            "centre_distance_p10_p90": [float(two.centre_distance.quantile(.1)), float(two.centre_distance.quantile(.9))]}


tinfo["smaller"] = tinfo[["size_1", "size_2"]].min(axis=1)
cl = {"training_background_users": csum(tinfo), "validation_user_seeds": csum(clus),
      "validation_candidate_share_centre_1": {"mean": float(clus.candidate_share_centre_1.mean()),
                                              "p10": float(clus.candidate_share_centre_1.quantile(.1)),
                                              "p90": float(clus.candidate_share_centre_1.quantile(.9))},
      "training_query_share_centre_1_mean": float(tinfo.query_share_centre_1.mean())}

out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "n_validation_users": int(res.userId.nunique()),
       "seeds": list(X.SEEDS), "baseline_dev_from_frozen": dev, "training_log": log,
       "means_full_precision": {k: float(v) for k, v in summ["mean"].items()},
       "primary": prim, "verdict_rule_section6": verdict, "selected_two_centre_model": best, "comparisons": C,
       "coefficients": {k: [float(x) for x in v] for k, v in
                        {"hybrid": coefs["hybrid"], **{f"lq {l:g}": coefs[l] for l in T.GRID}}.items()},
       "clusters": cl}
(OUT / "validation_results.json").write_text(json.dumps(out, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o)))

# ---- markdown summary ----
H = "| comparison | mean diff | 95% bootstrap CI | improved / worsened / tied |\n|---|---|---|---|"
L = ["# Two-centre diagnostic — L20 validation results (exploratory)", "",
     f"Run {out['run_at']}. {out['n_validation_users']} validation users, seeds {list(X.SEEDS)} averaged within user; "
     "no test user scored. These users were examined repeatedly before; this is not independent confirmation. "
     f"Original baselines from stored coefficients reproduce the frozen selection (max |Δ| {dev:.1e}).", "",
     f"## Primary: Two-centre LQ λ=100 − Original LQ λ=100 → **{verdict}** (pre-declared rule)", "", H,
     f"| {prim['a']} − {prim['b']} | {prim['mean_diff']:+.6f} | [{prim['ci_boot'][0]:+.4f}, {prim['ci_boot'][1]:+.4f}] | "
     f"{prim['a_better']} / {prim['b_better']} / {prim['ties']} |", "",
     "## All candidates (user-level mean AUC)", "", "| model | mean AUC | median | SD |", "|---|---|---|---|"]
L += [f"| {lab} | {summ.loc[lab, 'mean']:.10f} | {summ.loc[lab, 'median']:.4f} | {summ.loc[lab, 'sd']:.4f} |"
      for lab in list(ORIG_LABELS) + list(TC)]
L += ["", "## Secondary comparisons (descriptive)", "", "| type | comparison | mean diff | 95% bootstrap CI | improved / worsened / tied |",
      "|---|---|---|---|---|"]
L += [f"| {c['kind']} | {c['a']} − {c['b']} | {c['mean_diff']:+.6f} | [{c['ci_boot'][0]:+.4f}, {c['ci_boot'][1]:+.4f}] | "
      f"{c['a_better']} / {c['b_better']} / {c['ties']} |" for c in C[1:]]
L += ["", f"Validation-selected two-centre model: **{best}** (SELECTION-BIASED: chosen on these same users).", "",
      "## Coefficients (B20)", "", "| | " + " | ".join(ctab.index) + " |", "|---|" + "---|" * len(ctab.index)]
L += [f"| {col} | " + " | ".join("" if pd.isna(v) else f"{v:+.4f}" for v in ctab[col]) + " |" for col in ctab.columns]
v, t = cl["validation_user_seeds"], cl["training_background_users"]
L += ["", "## Clusters (centres are mathematical prototypes, not labelled interests)", "",
      "| | units | 1-centre fallback | smaller cluster = 1 | smaller cluster ≤ 3 of 20 | median centre distance |",
      "|---|---|---|---|---|---|",
      f"| training (background B20 Support) | {t['units']} | {t['fallback_one_centre']} | {t['singleton_smaller_cluster']} | "
      f"{t['highly_imbalanced_smaller_le_3']} | {t['centre_distance_median']:.3f} |",
      f"| validation (user × seed history) | {v['units']} | {v['fallback_one_centre']} | {v['singleton_smaller_cluster']} | "
      f"{v['highly_imbalanced_smaller_le_3']} | {v['centre_distance_median']:.3f} |", "",
      f"Smaller-cluster size counts — training: {t['smaller_cluster_size_counts']}; validation: {v['smaller_cluster_size_counts']}.",
      f"Share of validation candidates assigned to the larger centre: mean {cl['validation_candidate_share_centre_1']['mean']:.1%} "
      f"(p10 {cl['validation_candidate_share_centre_1']['p10']:.1%}, p90 {cl['validation_candidate_share_centre_1']['p90']:.1%})."]
(OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
