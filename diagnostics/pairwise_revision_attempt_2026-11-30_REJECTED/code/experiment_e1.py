"""E1 - does personalised distance add value beyond global movie quality?

    python experiment_e1.py --stage validation   # trains coefficients, selects, checks acceptance, FREEZES
    python experiment_e1.py --stage test         # one-time test evaluation with the frozen config

Pairwise revision (2026-11-30, EXPLORATORY: the test users were inspected before;
design record docs/pairwise_revision_design.md, hashed into the freeze)
-----------------------------------------------------------------------------
* Budget L20 (main); users = all users of the role eligible at L20; seeds 0, 1, 2.
* Coefficients: user-balanced pairwise logistic loss on background Query pairs
  (cross-fitted features, disjoint Support/Query), separate per budget, bias = 0.
* Validation-only choices (rule: highest user-level mean AUC at L20, full precision
  rounded to 6 decimals for ranking; ties -> the earlier / smaller option):
    - Hybrid distance set: full8 | content6 | content7   (Hybrid lambda fixed at 0.001)
    - Learned-quadratic lambda: 0.0001 | 0.001 | 0.01 | 0.1   (0 excluded)
* Acceptance (before any test user): selected pairwise LQ and Hybrid must each reach at
  least the original OLS pipeline's full-precision validation AUC (LQ ridge 100, Hybrid full8).
* Primary contrasts:  C1 Hybrid(selected) - Quality      (RQ1)
                      C2 LearnedQuad(selected) - Hybrid(selected)   (RQ2)
  Secondary:          C3 Hybrid full8 - Hybrid content6 (quality-overlap ablation)
                      C4 Euclidean - Quality, C5 LearnedQuad(selected) - Quality
* Intervals are user-level (seeds averaged within user); no p-values.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from background_training import TrainingConfig, oof_feature_sets, scaler_report
import experiments as X
from evaluate import summarize
from training import OBJ_PAIRWISE

CORE_FILES = ["data.py", "models.py", "hybrid_models.py", "evaluate.py", "background_training.py",
              "training.py", "official_models.py", "experiments.py", "experiment_e1.py", "experiment_e2.py"]

ORIG_H, ORIG_L = "Hybrid full8+q [original OLS]", "LearnedQuad full8+q [original OLS]"


def model_set(hyb_dist, lq_lam):
    """label -> (official model name, L2 penalty of its trained coefficients)."""
    H = X.HYBRID_LAMBDA
    return {
        "Quality (mean_rating)": ("mean_rating", None),
        "Euclidean full8": ("euclidean", None),
        "Hybrid full8+q": ("hybrid_full8", H),
        "Hybrid content6+q": ("hybrid_content6", H),
        "Hybrid content7+q": ("hybrid_content7", H),
        "LearnedQuad full8+q": ("learned_quadratic_full8", lq_lam),
        "LearnedQuad content6+q": ("learned_quadratic_content6", lq_lam),
        "Popularity": ("popularity", None),
    }


def hyb_label(dist):
    return {"full8": "Hybrid full8+q", "content6": "Hybrid content6+q", "content7": "Hybrid content7+q"}[dist]


def contrasts(fz):
    H, L = hyb_label(fz["selected"]["hybrid_distance"]), "LearnedQuad full8+q"
    return [(H, "Quality (mean_rating)"), (L, H), ("Hybrid full8+q", "Hybrid content6+q"),
            ("Euclidean full8", "Quality (mean_rating)"), (L, "Quality (mean_rating)")]


def coef_table(store) -> str:
    out = ("| model | B | λ | coefficients (bias last, = 0) | users / pairs | Newton it. | ‖grad‖ | "
           "train pair AUC |\n|---|---|---|---|---|---|---|---|\n")
    for v in sorted(store.entries.values(), key=lambda v: (v.kind, v.distance, v.ridge, v.budget)):
        c = ", ".join(f"{x:+.4f}" for x in v.coef)
        m = v.meta
        out += (f"| {v.kind} {v.distance} | {v.budget} | {v.ridge:g} | {c} | {m['n_pair_users']} / {m['n_pairs']} | "
                f"{m['iterations']} | {m['grad_norm']:.1e} | {m['train_pair_auc']:.4f} |\n")
    return out


def validation(args):
    movies, ratings, splits = X.load_all()
    store = X.get_store(movies, ratings, splits, retrain=args.retrain)
    assert store.objective == OBJ_PAIRWISE
    orig = X.get_original_store(movies, ratings, splits)
    ofz = json.loads(X.ORIG_FROZEN_FILE.read_text())
    b = X.MAIN_BUDGET
    conv = [v.meta for v in store.entries.values()]
    assert all(m["converged"] and m["monotone"] and m["second_start_max_abs_diff"] <= 1e-6 for m in conv)

    # --- selection runs (validation only) ---
    sel_models = {f"hybrid {d}": (f"hybrid_{d}", X.HYBRID_LAMBDA) for d in X.HYBRID_DISTANCES}
    sel_models.update({f"lq lam={r:g}": ("learned_quadratic_full8", r) for r in X.LQ_LAMBDA_GRID})
    sens_models = {f"hybrid full8 lam={r:g} (diagnostic)": ("hybrid_full8", r) for r in X.LQ_LAMBDA_GRID}
    sel = X.run(splits, store, {**sel_models, **sens_models}, "validation", b)
    ss = summarize(sel).set_index("label")["mean"]
    order_h = list(X.HYBRID_DISTANCES)                     # full8 first = tie-break to the original
    best_h = max(order_h, key=lambda d: (round(ss[f"hybrid {d}"], 6), -order_h.index(d)))
    best_r = max(X.LQ_LAMBDA_GRID, key=lambda r: (round(ss[f"lq lam={r:g}"], 6), -r))

    # --- original OLS baseline, recomputed with the unchanged scoring code ---
    o_h, o_r = ofz["selected"]["hybrid_distance"], ofz["selected"]["learned_quadratic_ridge"]
    assert o_h == "full8", "the original freeze selected Hybrid full8"
    base = X.run(splits, orig, {ORIG_H: ("hybrid_full8", 0.0), ORIG_L: ("learned_quadratic_full8", o_r)},
                 "validation", b)
    sb = summarize(base).set_index("label")["mean"]
    s_orig_h, s_orig_l = float(sb[ORIG_H]), float(sb[ORIG_L])
    frozen_h, frozen_l = ofz["selection_scores"][f"hybrid {o_h}"], ofz["selection_scores"][f"lq ridge={o_r:g}"]
    assert abs(s_orig_h - frozen_h) <= 1e-12 and abs(s_orig_l - frozen_l) <= 1e-12, "original baseline not reproduced"
    s_pw_h, s_pw_l = float(ss[f"hybrid {best_h}"]), float(ss[f"lq lam={best_r:g}"])
    accepted = bool(s_pw_l >= s_orig_l and s_pw_h >= s_orig_h)
    acceptance = {
        "rule": "accept iff S_pw(LQ selected) >= S_orig(LQ) and S_pw(Hybrid selected) >= S_orig(Hybrid); "
                "full-precision validation mean AUC at L20",
        "pairwise_lq": s_pw_l, "original_lq": s_orig_l, "lq_ok": bool(s_pw_l >= s_orig_l),
        "pairwise_hybrid": s_pw_h, "original_hybrid": s_orig_h, "hybrid_ok": bool(s_pw_h >= s_orig_h),
        "original_frozen_values": {"hybrid": frozen_h, "lq": frozen_l}, "accepted": accepted,
    }
    # paired revised - original on the same validation users (descriptive)
    both = pd.concat([sel.assign(label=sel["label"].replace({f"hybrid {best_h}": "Hybrid (pairwise, selected)",
                                                             f"lq lam={best_r:g}": "LearnedQuad (pairwise, selected)"})),
                      base], ignore_index=True)
    vs_orig = X.comparisons(both, [("LearnedQuad (pairwise, selected)", ORIG_L),
                                   ("Hybrid (pairwise, selected)", ORIG_H)])

    fz = {
        "frozen_at": X.now(),
        "stage": "frozen after validation; no test user scored with the revised models",
        "status": "EXPLORATORY revision: the test users were inspected before (original E1/E2, fine-genre follow-up)",
        "objective": OBJ_PAIRWISE,
        "objective_definition": "mean over eligible background users of the mean over that user's (liked, disliked) "
                                "Query pairs of log(1+exp(-(s_pos - s_neg))) + lambda * ||theta||^2; bias exported as 0",
        "design_record": str(X.DESIGN_FILE.relative_to(X.ROOT)),
        "design_record_sha256": X.sha256_file(X.DESIGN_FILE),
        "data_fingerprint": store.fingerprint, "coefficients_sha256": X.sha256_file(X.COEF_FILE),
        "coefficient_entries": sorted(store.entries),
        "code_sha256": {f: X.sha256_file(X.ROOT / f) for f in CORE_FILES},
        "replaces_original_freeze": {"file": X.ORIG_FROZEN_FILE.name, "sha256": X.sha256_file(X.ORIG_FROZEN_FILE),
                                     "coefficients_sha256": X.sha256_file(X.ORIG_COEF_FILE)},
        "training_config": TrainingConfig().as_dict(), "budget_policy": "separate coefficients per budget",
        "seeds": X.SEEDS, "main_budget": b, "budgets": X.BUDGETS,
        "lq_lambda_grid": X.LQ_LAMBDA_GRID, "hybrid_lambda": X.HYBRID_LAMBDA,
        "selection_rule": "max user-level mean validation AUC at L20 (rounded to 6 decimals); "
                          "ties -> earlier distance set (full8 first) / smaller lambda",
        "selection_scores": {k: float(v) for k, v in ss.items()},
        "selected": {"hybrid_distance": best_h, "hybrid_lambda": X.HYBRID_LAMBDA, "learned_quadratic_lambda": best_r},
        "acceptance": acceptance,
        "e1_users": "all users of the role eligible at L20",
        "e2_users": "users of the role eligible at L40 (matched across budgets)",
    }
    fz["primary_contrasts"] = [f"{a} - {c}" for a, c in contrasts(fz)[:2]]
    X.write_json(X.FROZEN_FILE, fz)

    # --- validation table with all E1 models ---
    models = model_set(best_h, best_r)
    res = X.run(splits, store, models, "validation", b)
    res.to_csv(X.REP / "e1_validation_per_user.csv", index=False)
    summ = summarize(res).sort_values("mean", ascending=False)
    comps = X.comparisons(res, contrasts(fz))

    # --- diagnostics ---
    tcfg = TrainingConfig()
    oof = oof_feature_sets(movies, splits[0], tcfg)
    sc = scaler_report(oof, splits[0])
    s0 = splits[0]
    q_eval = np.concatenate([s0.X(s0.users[u].test_movie_ids)[:, 7] for u in s0.eligible_users(b, "validation")])
    from background_training import build_supervision
    rows, _ = build_supervision(movies, s0, b, tcfg, oof=oof)
    shift = {"q_train_rows_mean": float(rows["q"].mean()), "q_train_rows_std": float(rows["q"].std()),
             "q_validation_items_mean": float(q_eval.mean()), "q_validation_items_std": float(q_eval.std())}
    lq = store.get("learned_quadratic", "full8", b, best_r)
    from data import FEATURE_NAMES
    weights = dict(zip(FEATURE_NAMES, lq.coef[:8]))
    hy = store.get("hybrid", best_h, b, X.HYBRID_LAMBDA)

    L = ["# E1 - validation stage, pairwise revision (validation users only)", "",
         f"Run {X.now()}. Budget L{b}; seeds {X.SEEDS}; validation users eligible at L{b}: "
         f"{res['userId'].nunique()}. **No test user was scored.** Selection used these same users, "
         "so the selected models are optimistically biased here. Exploratory revision: see "
         "docs/pairwise_revision_design.md.", "",
         "## Selection (frozen in artifacts/frozen_config_pairwise.json)", "",
         "| candidate | validation mean AUC (L20) |", "|---|---|"]
    L += [f"| {k} | {v:.6f} |" for k, v in ss.items() if k in sel_models]
    L += ["", f"Selected Hybrid distance: **{best_h}** (λ_H = {X.HYBRID_LAMBDA:g}, fixed); "
          f"selected learned-quadratic λ: **{best_r:g}**.", "",
          "## Acceptance rule (full precision, same users, seeds and items)", "",
          "| model | pairwise (selected) | original OLS (selected) | difference | rule met |", "|---|---|---|---|---|",
          f"| Learned Quadratic | {s_pw_l:.10f} | {s_orig_l:.10f} | {s_pw_l - s_orig_l:+.10f} | {acceptance['lq_ok']} |",
          f"| Hybrid | {s_pw_h:.10f} | {s_orig_h:.10f} | {s_pw_h - s_orig_h:+.10f} | {acceptance['hybrid_ok']} |",
          "", f"Original baseline reproduced from artifacts/coefficients.json (frozen values {frozen_l!r} / "
          f"{frozen_h!r}, |Δ| ≤ 1e-12). **Revision accepted: {accepted}.**", "",
          "## Revised − original, paired over validation users (descriptive)", "", X.fmt_comp(vs_orig),
          "## All E1 models (validation, revised coefficients)", "", X.fmt_table(summ),
          "## Pre-declared contrasts (validation)", "", X.fmt_comp(comps),
          "## Hybrid λ sensitivity (diagnostic only; never used for selection or acceptance)", "",
          "| Hybrid full8 λ | validation mean AUC |", "|---|---|"]
    L += [f"| {r:g}{' (fixed λ_H)' if r == X.HYBRID_LAMBDA else ''} | {ss[f'hybrid full8 lam={r:g} (diagnostic)']:.6f} |"
          for r in X.LQ_LAMBDA_GRID]
    L += ["", "## Trained coefficients (background cross-fitted, per budget; pairwise objective)", "", coef_table(store),
          f"Learned-quadratic full8 weights at L{b} (λ {best_r:g}): " +
          ", ".join(f"{k} {v:+.3f}" for k, v in weights.items()) +
          f"; β {lq.coef[8]:+.3f}. Negative weights: {sum(v < 0 for v in weights.values())} of 8. "
          f"Hybrid {best_h} at L{b}: α {hy.coef[0]:+.4f}, β {hy.coef[1]:+.4f}. "
          "Coefficients are in logit units of a ranking score (not rating units).", "",
          "Convergence: every fit reached ‖grad‖ ≤ 1e-9 with a non-increasing loss, and a second start "
          f"(θ = 0.5) reached the same θ (max |Δθ| = {max(m['second_start_max_abs_diff'] for m in conv):.1e}).", "",
          "## Training data logs", ""]
    for k, lg in store.logs.items():
        L.append(f"- {k}: {lg['eligible_users']} background users eligible ({lg['excluded_users']} excluded), "
                 f"{lg['rows']} Query rows ({lg['query_positive_rows']} pos / {lg['query_negative_rows']} neg), "
                 f"{lg['rows_on_movies_without_oof_rating']:.1%} rows on movies without an OOF background rating")
    L += ["", "## Fold scalers vs inference scaler", "", X.df_md(sc),
          "", "## Train/inference shift of the quality feature q (z-units)", "",
          f"Query rows (OOF, L{b}): mean {shift['q_train_rows_mean']:+.3f}, SD {shift['q_train_rows_std']:.3f}; "
          f"validation test items (all-background features): mean {shift['q_validation_items_mean']:+.3f}, SD {shift['q_validation_items_std']:.3f}."]
    (X.REP / "e1_validation_summary.md").write_text("\n".join(L) + "\n")
    X.write_json(X.REP / "e1_validation_paired_comparisons.json", {"contrasts": comps, "revised_vs_original": vs_orig,
                                                                    "acceptance": acceptance})
    print("\n".join(L))


def test(args):
    fz = X.load_frozen()
    X.check_test_allowed(fz, CORE_FILES)
    X.guard_test_run(X.E1_MARKER, args.reproduce)
    movies, ratings, splits = X.load_all()
    store = X.get_store(movies, ratings, splits)
    assert store.fingerprint == fz["data_fingerprint"]
    b = fz["main_budget"]
    models = model_set(fz["selected"]["hybrid_distance"], fz["selected"]["learned_quadratic_lambda"])
    res = X.run(splits, store, models, "test", b)
    out = X.REP / "e1_results_per_user.csv"
    if args.reproduce and out.exists():
        old = pd.read_csv(out)
        assert np.allclose(old["auc"].to_numpy(), res["auc"].to_numpy(), equal_nan=True), "not reproducible"
        print("reproduced: identical per-user AUCs")
    res.to_csv(out, index=False)
    summ = summarize(res).sort_values("mean", ascending=False)
    summ.to_csv(X.REP / "e1_summary.csv", index=False)
    comps = X.comparisons(res, contrasts(fz))
    X.write_json(X.REP / "e1_paired_comparisons.json", comps)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    s = summ.iloc[::-1]
    ax.errorbar(s["mean"], range(len(s)), xerr=1.96 * s["se"], fmt="o", color="#3b6ea5", capsize=3)
    ax.set_yticks(range(len(s)), s["label"])
    ax.axvline(float(summ.loc[summ.label == "Quality (mean_rating)", "mean"].iloc[0]), color="#999", ls="--", lw=1)
    ax.set_xlabel(f"user-level mean ROC-AUC (test users, L{b}, ±1.96 SE)")
    ax.set_title("E1: models on test users (pairwise-trained, frozen configuration)")
    fig.tight_layout()
    fig.savefig(X.REP / "e1_models.png", dpi=150)

    L = ["# E1 - test evaluation, pairwise revision (EXPLORATORY: test users inspected before)", "",
         f"Run {X.now()} with the configuration frozen at {fz['frozen_at']} "
         f"(Hybrid distance {fz['selected']['hybrid_distance']}, Hybrid λ {fz['selected']['hybrid_lambda']:g}, "
         f"learned-quadratic λ {fz['selected']['learned_quadratic_lambda']:g}). Budget L{b}; seeds {X.SEEDS}; "
         f"test users eligible at L{b}: {res['userId'].nunique()}. AUC averaged over seeds within user.", "",
         X.fmt_table(summ), "## Pre-declared contrasts (C1, C2 primary)", "", X.fmt_comp(comps),
         "Intervals are descriptive; no significance test or multiple-comparison correction was applied.", "",
         "Figure: reports/e1_models.png"]
    (X.REP / "e1_test_summary.md").write_text("\n".join(L) + "\n")
    X.write_json(X.E1_MARKER, {"evaluated_at": X.now(), "frozen_at": fz["frozen_at"], "n_users": int(res["userId"].nunique())})
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    ap.add_argument("--retrain", action="store_true", help="retrain coefficients (validation stage only)")
    ap.add_argument("--reproduce", action="store_true", help="re-run an already evaluated test stage and verify")
    a = ap.parse_args()
    validation(a) if a.stage == "validation" else test(a)
