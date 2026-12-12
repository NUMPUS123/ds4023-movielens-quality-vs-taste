"""L20 validation comparison of DESIGN.md (validation users only). Run: python -B run_validation.py
All outputs go to ./outputs; nothing is written into the final project."""

import json
import time

import numpy as np
import pandas as pd

import ub_ols as U
import experiments as X
from evaluate import paired_user_comparison, summarize
from training import CoefficientStore, data_fingerprint
from background_training import TrainingConfig

OUT = U.HERE / "outputs"
OUT.mkdir(exist_ok=True)
assert X.ROOT == U.FINAL

movies, ratings, splits = X.load_all()                       # seeds 0, 1, 2 (reads the data only)
assert X.background_identical(splits)
fp = data_fingerprint(movies, ratings, splits[0].config, TrainingConfig())
orig = CoefficientStore.load(X.ART / "coefficients.json", expected_fingerprint=fp)     # read-only
ofz = json.loads((X.ART / "frozen_config.json").read_text())
ub, rows, w = U.train_store(movies, ratings, splits[0])
ub.save(OUT / "coefficients_user_balanced_B20.json")

lab = lambda tag, kind, r: f"{tag} {'Hybrid full8' if kind == 'hybrid' else 'LQ full8'} λ={r:g}"
names = {"hybrid": "hybrid_full8", "learned_quadratic": "learned_quadratic_full8"}
models_o = {lab("Original", k, r): (names[k], r) for k, _, r in U.SPECS}
models_u = {lab("UserBal", k, r): (names[k], r) for k, _, r in U.SPECS}
res = pd.concat([X.run(splits, orig, models_o, "validation", U.BUDGET),
                 X.run(splits, ub, models_u, "validation", U.BUDGET)], ignore_index=True)
assert not set(res["role"]) - {"validation"}
res.to_csv(OUT / "validation_per_user.csv", index=False)
n_users = res["userId"].nunique()
summ = summarize(res).set_index("label")

# full-precision original baselines must reproduce the frozen original values
checks = {lab("Original", "learned_quadratic", 100.0): ofz["selection_scores"]["lq ridge=100"],
          lab("Original", "hybrid", 0.0): ofz["selection_scores"]["hybrid full8"]}
checks.update({lab("Original", "learned_quadratic", r): ofz["selection_scores"][f"lq ridge={r:g}"] for r in U.LQ_GRID})
base_dev = {k: abs(float(summ.loc[k, "mean"]) - v) for k, v in checks.items()}
assert max(base_dev.values()) <= 1e-12, base_dev


def comp(a, b):
    c = paired_user_comparison(res, a, b)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}


A_primary = comp(lab("UserBal", "learned_quadratic", 100.0), lab("Original", "learned_quadratic", 100.0))
A_hybrid = comp(lab("UserBal", "hybrid", 0.0), lab("Original", "hybrid", 0.0))
A_grid = [comp(lab("UserBal", "learned_quadratic", r), lab("Original", "learned_quadratic", r)) for r in U.LQ_GRID]
scores = {r: float(summ.loc[lab("UserBal", "learned_quadratic", r), "mean"]) for r in U.LQ_GRID}
sel = max(U.LQ_GRID, key=lambda r: (round(scores[r], 6), -r))
o_sel = ofz["selected"]["learned_quadratic_ridge"]
B_selected = comp(lab("UserBal", "learned_quadratic", sel), lab("Original", "learned_quadratic", o_sel))

out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_validation_users": int(n_users), "seeds": list(X.SEEDS),
       "budget": U.BUDGET, "train_rows": int(len(rows)), "train_users": int(rows["userId"].nunique()),
       "baseline_max_abs_dev_from_frozen": max(base_dev.values()),
       "means_full_precision": {k: float(v) for k, v in summ["mean"].items()},
       "A_primary": A_primary, "A_hybrid": A_hybrid, "A_grid": A_grid,
       "B_selection": {"rule": "max mean AUC rounded to 6 decimals; ties -> smaller lambda",
                       "scores": {f"{r:g}": s for r, s in scores.items()}, "selected_lambda": sel,
                       "original_selected_lambda": o_sel, "comparison": B_selected},
       "coefficients_B20": {k: v.coef for k, v in ub.entries.items()},
       "original_coefficients_B20": {k: orig.get(v.kind, v.distance, U.BUDGET, v.ridge).coef for k, v in ub.entries.items()}}
(OUT / "validation_results.json").write_text(json.dumps(out, indent=2, default=float))


def row(c):
    return (f"| {c['a']} − {c['b']} | {c['n_users']} | {c['mean_diff']:+.6f} | "
            f"[{c['ci_boot'][0]:+.4f}, {c['ci_boot'][1]:+.4f}] | {c['a_better']} / {c['b_better']} / {c['ties']} |")


H = "| comparison | users | mean diff | 95% bootstrap CI | improved / worsened / tied |\n|---|---|---|---|---|"
L = ["# User-balanced OLS — L20 validation results (diagnostic, exploratory)", "",
     f"Run {out['run_at']}. {n_users} validation users, seeds {list(X.SEEDS)} averaged within user; "
     f"training: {len(rows)} background Query rows from {rows['userId'].nunique()} users. No test user scored. "
     f"Original baselines reproduce the frozen values (max |Δ| = {max(base_dev.values()):.1e}).", "",
     "## Mean user-level AUC (full precision)", "", "| model | mean AUC |", "|---|---|"]
L += [f"| {k} | {v:.10f} |" for k, v in summ["mean"].items()]
L += ["", "## A. Fixed-λ comparisons (no selection)", "", "**Primary**", "", H, row(A_primary), "",
      "**Secondary: Hybrid full8, λ = 0**", "", H, row(A_hybrid), "",
      "**Secondary: Learned Quadratic at each grid λ (same λ on both sides)**", "", H] + [row(c) for c in A_grid]
L += ["", "## B. Validation-selected result (selection uses these users: optimistic)", "",
      "| λ | user-balanced LQ mean AUC |", "|---|---|"] + [f"| {r:g} | {s:.10f} |" for r, s in scores.items()]
L += ["", f"Selected λ = **{sel:g}** (rule: max mean AUC rounded to 6 decimals, ties → smaller λ). "
      f"Compared with the original selected LQ (λ = {o_sel:g}):", "", H, row(B_selected), "",
      "## Coefficients at B20 (layout [w1..w8, β, b] / [α, β, b])", "", "| model | user-balanced | original |", "|---|---|---|"]
L += [f"| {k} | {', '.join(f'{x:+.4f}' for x in out['coefficients_B20'][k])} | "
      f"{', '.join(f'{x:+.4f}' for x in out['original_coefficients_B20'][k])} |" for k in out["coefficients_B20"]]
(OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
