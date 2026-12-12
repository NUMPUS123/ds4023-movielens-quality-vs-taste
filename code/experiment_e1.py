"""E1 - does personalised distance add value beyond global movie quality?

    python experiment_e1.py --stage validation   # trains coefficients, selects, FREEZES
    python experiment_e1.py --stage test         # one-time test evaluation with the frozen config

Pre-declared design (written into the freeze file before any test user is scored)
--------------------------------------------------------------------------------
* Budget L20 (main); users = all users of the role eligible at L20; seeds 0, 1, 2.
* Coefficients: official background cross-fitted training, separate per budget.
* Validation-only choices (rule: highest user-level mean AUC at L20; ties ->
  the simpler/original option):
    - Hybrid distance set: full8 (original) | content6 | content7
    - Learned-quadratic ridge penalty: 0 (original) | 10 | 100 | 1000
* Primary contrasts:  C1 Hybrid(selected) - Quality      (RQ1)
                      C2 LearnedQuad(selected) - Hybrid(selected)   (RQ2)
  Secondary:          C3 Hybrid full8 - Hybrid content6 (quality-overlap ablation)
                      C4 Euclidean - Quality, C5 LearnedQuad(selected) - Quality,
                      C6 LearnedQuad nonneg - LearnedQuad unpenalised (both ridge 0)
* Intervals are user-level (seeds averaged within user); no p-values.
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from background_training import TrainingConfig, oof_feature_sets, scaler_report
import experiments as X
from evaluate import summarize

CORE_FILES = ["data.py", "models.py", "hybrid_models.py", "evaluate.py", "background_training.py",
              "training.py", "official_models.py", "experiments.py", "experiment_e1.py", "experiment_e2.py"]


def model_set(hyb_dist, lq_ridge):
    return {
        "Quality (mean_rating)": ("mean_rating", 0.0),
        "Euclidean full8": ("euclidean", 0.0),
        "Hybrid full8+q": ("hybrid_full8", 0.0),
        "Hybrid content6+q": ("hybrid_content6", 0.0),
        "Hybrid content7+q": ("hybrid_content7", 0.0),
        "LearnedQuad full8+q": ("learned_quadratic_full8", lq_ridge),
        "LearnedQuad full8+q ridge0": ("learned_quadratic_full8", 0.0),
        "LearnedQuad full8+q nonneg": ("learned_quadratic_full8_nonneg", 0.0),
        "LearnedQuad content6+q": ("learned_quadratic_content6", 0.0),
        "Popularity": ("popularity", 0.0),
    }


def hyb_label(dist):
    return {"full8": "Hybrid full8+q", "content6": "Hybrid content6+q", "content7": "Hybrid content7+q"}[dist]


def contrasts(fz):
    H, L = hyb_label(fz["selected"]["hybrid_distance"]), "LearnedQuad full8+q"
    return [(H, "Quality (mean_rating)"), (L, H), ("Hybrid full8+q", "Hybrid content6+q"),
            ("Euclidean full8", "Quality (mean_rating)"), (L, "Quality (mean_rating)"),
            ("LearnedQuad full8+q nonneg", "LearnedQuad full8+q ridge0")]


def coef_table(store) -> str:
    out = "| model | B | coefficients | train rows / users | train RMSE |\n|---|---|---|---|---|\n"
    for v in store.entries.values():
        c = ", ".join(f"{x:+.4f}" for x in v.coef)
        out += (f"| {v.kind} {v.distance} ridge={v.ridge:g}{' nonneg' if v.nonneg else ''} | {v.budget} | {c} | "
                f"{v.meta['n_rows']} / {v.meta['n_users']} | {v.meta['train_rmse']:.3f} |\n")
    return out


def validation(args):
    movies, ratings, splits = X.load_all()
    store = X.get_store(movies, ratings, splits, retrain=args.retrain)
    b = X.MAIN_BUDGET
    # --- selection runs (validation only) ---
    sel_models = {f"hybrid {d}": (f"hybrid_{d}", 0.0) for d in X.HYBRID_DISTANCES}
    sel_models.update({f"lq ridge={r:g}": ("learned_quadratic_full8", r) for r in X.RIDGE_GRID})
    sel = X.run(splits, store, sel_models, "validation", b)
    ss = summarize(sel).set_index("label")["mean"]
    order_h = list(X.HYBRID_DISTANCES)                     # full8 first = tie-break to the original
    best_h = max(order_h, key=lambda d: (round(ss[f"hybrid {d}"], 6), -order_h.index(d)))
    best_r = max(X.RIDGE_GRID, key=lambda r: (round(ss[f"lq ridge={r:g}"], 6), -r))
    fz = {
        "frozen_at": X.now(), "stage": "frozen after validation; no test user scored",
        "data_fingerprint": store.fingerprint, "coefficients_sha256": X.sha256_file(X.COEF_FILE),
        "code_sha256": {f: X.sha256_file(X.ROOT / f) for f in CORE_FILES},
        "training_config": TrainingConfig().as_dict(), "budget_policy": "separate coefficients per budget",
        "seeds": X.SEEDS, "main_budget": b, "budgets": X.BUDGETS,
        "selection_rule": "max user-level mean validation AUC at L20; ties -> original/simpler option",
        "selection_scores": {k: float(v) for k, v in ss.items()},
        "selected": {"hybrid_distance": best_h, "learned_quadratic_ridge": best_r},
        "e1_users": "all users of the role eligible at L20",
        "e2_users": "users of the role eligible at L40 (matched across budgets)",
    }
    fz["primary_contrasts"] = [f"{a} - {c}" for a, c in contrasts(fz)[:2]]
    X.write_json(X.FROZEN_FILE, fz)

    # --- preliminary validation table with all E1 models ---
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

    L = [f"# E1 - validation stage (PRELIMINARY, validation users only)", "",
         f"Run {X.now()}. Budget L{b}; seeds {X.SEEDS}; validation users eligible at L{b}: "
         f"{res['userId'].nunique()}. **No test user was scored.** Selection used these same users, "
         "so the selected models are optimistically biased here.", "",
         "## Selection (frozen in artifacts/frozen_config.json)", "",
         "| candidate | validation mean AUC (L20) |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in ss.items()]
    L += ["", f"Selected Hybrid distance: **{best_h}**; selected learned-quadratic ridge: **{best_r:g}**.", "",
          "## All E1 models (validation)", "", X.fmt_table(summ), "## Pre-declared contrasts (validation)", "",
          X.fmt_comp(comps), "## Trained coefficients (background cross-fitted, per budget)", "", coef_table(store),
          f"Learned-quadratic full8 weights at L{b} (ridge {best_r:g}): " +
          ", ".join(f"{k} {v:+.3f}" for k, v in weights.items()) +
          f". Negative weights: {sum(v < 0 for v in weights.values())} of 8.", "",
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
    X.write_json(X.REP / "e1_validation_paired_comparisons.json", comps)
    print("\n".join(L))


def test(args):
    fz = X.load_frozen()
    changed = [f for f, h in fz["code_sha256"].items() if X.sha256_file(X.ROOT / f) != h]
    if changed:
        raise SystemExit(f"core code changed after the freeze: {changed} - refusing to score test users")
    marker = X.ART / "e1_test_done.json"
    X.guard_test_run(marker, args.reproduce)
    movies, ratings, splits = X.load_all()
    store = X.get_store(movies, ratings, splits)
    assert store.fingerprint == fz["data_fingerprint"]
    b = fz["main_budget"]
    models = model_set(fz["selected"]["hybrid_distance"], fz["selected"]["learned_quadratic_ridge"])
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
    ax.set_title("E1: models on test users (frozen configuration)")
    fig.tight_layout()
    fig.savefig(X.REP / "e1_models.png", dpi=150)

    L = [f"# E1 - final test evaluation", "",
         f"Run {X.now()} with the configuration frozen at {fz['frozen_at']} "
         f"(Hybrid distance {fz['selected']['hybrid_distance']}, learned-quadratic ridge "
         f"{fz['selected']['learned_quadratic_ridge']:g}). Budget L{b}; seeds {X.SEEDS}; "
         f"test users eligible at L{b}: {res['userId'].nunique()}. AUC averaged over seeds within user.", "",
         X.fmt_table(summ), "## Pre-declared contrasts (C1, C2 primary)", "", X.fmt_comp(comps),
         "Intervals are descriptive; no significance test or multiple-comparison correction was applied.", "",
         "Figure: reports/e1_models.png"]
    (X.REP / "e1_test_summary.md").write_text("\n".join(L) + "\n")
    X.write_json(marker, {"evaluated_at": X.now(), "frozen_at": fz["frozen_at"], "n_users": int(res["userId"].nunique())})
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    ap.add_argument("--retrain", action="store_true", help="retrain coefficients (validation stage only)")
    ap.add_argument("--reproduce", action="store_true", help="re-run an already evaluated test stage and verify")
    a = ap.parse_args()
    validation(a) if a.stage == "validation" else test(a)
