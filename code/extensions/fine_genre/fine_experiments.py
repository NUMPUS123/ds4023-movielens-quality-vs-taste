"""Fine-genre extension runner (EXPLORATORY follow-up; original test results were already inspected).

    python extensions/fine_genre/fine_experiments.py --stage validation   # train, select (validation only), FREEZE
    python extensions/fine_genre/fine_experiments.py --stage test         # E1 (L20) + E2 (L10/20/40), run once
    python extensions/fine_genre/fine_experiments.py --stage compare      # coarse vs fine, from per-user CSVs
    python extensions/fine_genre/fine_experiments.py --stage test --reproduce   # re-run and verify identical

Original code, coefficients, freezes and results are only READ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data  # noqa: E402
import fine_features as ff  # noqa: E402
import fine_training as ft  # noqa: E402
from background_training import TrainingConfig  # noqa: E402
from evaluate import evaluate_users, paired_user_comparison, summarize, user_level  # noqa: E402
from experiment_e2 import test_items_hash  # noqa: E402  (original helper, reused unchanged)
from fine_models import make_fine_model  # noqa: E402
from training import CoefficientStore  # noqa: E402

DATA_DIR = ROOT / "data" / "ml-latest-small"
ART, REP = HERE / "artifacts", HERE / "results"
COEF = ART / "fine_coefficients.json"
FROZEN = ART / "fine_frozen_config.json"
ORIG_REP, ORIG_ART = ROOT / "reports", ROOT / "artifacts"
SEEDS, BUDGETS, MAIN_B = (0, 1, 2), (10, 20, 40), 20
BASE_ZIP_SHA = "7b02595f45907204df0f57d08a59be56af4909ccff1956605db471c86f9db5e4"
EXT_FILES = ["fine_features.py", "fine_training.py", "fine_models.py", "fine_experiments.py"]
ORIG_FILES = ["data.py", "models.py", "evaluate.py", "background_training.py", "training.py", "experiment_e2.py"]
Q = "Quality (mean_rating)"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def wjson(p, o):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(o, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def lq(r):
    return f"LearnedQuad all+q λ={r:g}"


def hyb(s):
    return f"Hybrid {s}+q"


# ---------------------------------------------------------------- loading
def load():
    movies, ratings = data.load_movielens(DATA_DIR)
    space = ff.make_space(movies)
    splits = {s: ff.make_fine_split(movies, ratings, s, space) for s in SEEDS}
    s0 = splits[0]
    assert all(sp.background_users == s0.background_users and sp.features.equals(s0.features) for sp in splits.values())
    return movies, ratings, space, splits


def store_for(movies, ratings, space, splits, retrain=False):
    fp = ft.fine_fingerprint(movies, ratings, splits[0].config, TrainingConfig(), space)
    if COEF.exists() and not retrain:
        return CoefficientStore.load(COEF, expected_fingerprint=fp)
    st = ft.train_fine(movies, ratings, splits[0], space, budgets=BUDGETS)
    st.save(COEF)
    return st


def run(splits, space, store, models, role, budget, users_fn=None):
    frames = []
    for seed, split in splits.items():
        users = users_fn(split) if users_fn else split.eligible_users(budget=budget, role=role)
        assert all(split.users[u].role == role for u in users)
        for lab, (name, ridge) in models.items():
            f = lambda n=name, r=ridge: make_fine_model(n, space, store, budget, r)
            frames.append(evaluate_users(split, f, users, budget, label=lab))
    return pd.concat(frames, ignore_index=True)


def e1_models(sel_set, sel_ridge):
    m = {Q: ("mean_rating", 0.0), "Popularity": ("popularity", 0.0), "Euclidean all": ("euclidean", 0.0)}
    for s in ft.SETS:
        m[hyb(s)] = (f"hybrid_{s}", 0.0)
    for r in sorted({sel_ridge, 100.0, 0.0}):
        m[lq(r)] = ("learned_quadratic_all", r)
    m["LearnedQuad all+q nonneg"] = ("learned_quadratic_all_nonneg", 0.0)
    m["LearnedQuad genres_year+q"] = ("learned_quadratic_genres_year", 0.0)
    return m


def e2_models(sel_set, sel_ridge):
    m = {Q: ("mean_rating", 0.0), "Euclidean all": ("euclidean", 0.0),
         hyb(sel_set): (f"hybrid_{sel_set}", 0.0), lq(sel_ridge): ("learned_quadratic_all", sel_ridge)}
    m.setdefault(hyb("all"), ("hybrid_all", 0.0))           # identical-hyperparameter twin of coarse full8
    m.setdefault(lq(100.0), ("learned_quadratic_all", 100.0))  # identical-hyperparameter twin of coarse λ=100
    return m


# ------------------------------------------------------------- validation
def stage_validation(args):
    movies, ratings, space, splits = load()
    for s in SEEDS:                                             # protocol identical to the original
        c = data.make_split(movies, ratings, s)
        assert c.background_users == splits[s].background_users
        assert all(np.array_equal(c.users[u].test_movie_ids, splits[s].users[u].test_movie_ids)
                   and np.array_equal(c.users[u].train_pos_pool, splits[s].users[u].train_pos_pool) for u in c.users)
    store = store_for(movies, ratings, space, splits, retrain=args.retrain)
    sel_models = {f"hybrid {s}": (f"hybrid_{s}", 0.0) for s in ft.SETS}
    sel_models.update({f"lq ridge={r:g}": ("learned_quadratic_all", r) for r in ft.RIDGE_GRID})
    sel = run(splits, space, store, sel_models, "validation", MAIN_B)
    ss = summarize(sel).set_index("label")["mean"]
    order = list(ft.SETS)                                       # "all" first: tie -> original analogue
    best_s = max(order, key=lambda s: (round(ss[f"hybrid {s}"], 6), -order.index(s)))
    best_r = max(ft.RIDGE_GRID, key=lambda r: (round(ss[f"lq ridge={r:g}"], 6), -r))
    fz = {
        "frozen_at": now(), "status": "EXPLORATORY follow-up extension; no test user scored by this extension yet",
        "question": "Does retaining individual genre labels improve the value of personalisation beyond quality?",
        "provenance": {"base_zip_sha256": BASE_ZIP_SHA,
                       "original_frozen_config_sha256": sha(ORIG_ART / "frozen_config.json"),
                       "original_coefficients_sha256": sha(ORIG_ART / "coefficients.json")},
        "feature_space": list(space.names), "feature_sets": {k: list(v) for k, v in space.sets.items()},
        "data_fingerprint": store.fingerprint, "coefficients_sha256": sha(COEF),
        "code_sha256": {**{f"extension/{f}": sha(HERE / f) for f in EXT_FILES},
                        **{f"original/{f}": sha(ROOT / f) for f in ORIG_FILES}},
        "training_config": TrainingConfig().as_dict(), "budget_policy": "separate coefficients per budget",
        "seeds": SEEDS, "main_budget": MAIN_B, "budgets": BUDGETS,
        "selection_rule": "original: max user-level mean validation AUC at L20; ties -> 'all' / smaller ridge",
        "selection_scores": {k: float(v) for k, v in ss.items()},
        "selected": {"hybrid_feature_set": best_s, "learned_quadratic_ridge": best_r},
        "original_selected": json.loads((ORIG_ART / "frozen_config.json").read_text())["selected"],
    }
    wjson(FROZEN, fz)
    res = run(splits, space, store, e1_models(best_s, best_r), "validation", MAIN_B)
    REP.mkdir(parents=True, exist_ok=True)
    res.to_csv(REP / "fine_e1_validation_per_user.csv", index=False)
    e2 = pd.concat([run(splits, space, store, e2_models(best_s, best_r), "validation", b,
                        users_fn=lambda sp: sp.matched_users(role="validation")) for b in BUDGETS], ignore_index=True)
    e2.to_csv(REP / "fine_e2_validation_per_user.csv", index=False)
    print(json.dumps({"selected": fz["selected"], "scores": fz["selection_scores"]}, indent=1))
    print(summarize(res).sort_values("mean", ascending=False)[["label", "mean", "n_users"]].to_string(index=False))


# ------------------------------------------------------------------- test
def stage_test(args):
    if not FROZEN.exists():
        raise SystemExit("extension freeze missing: run --stage validation first")
    fz = json.loads(FROZEN.read_text())
    if sha(COEF) != fz["coefficients_sha256"]:
        raise SystemExit("fine coefficients changed after the extension freeze")
    changed = [k for k, h in fz["code_sha256"].items()
               if sha((HERE if k.startswith("extension/") else ROOT) / k.split("/", 1)[1]) != h]
    if changed:
        raise SystemExit(f"code changed after the extension freeze: {changed}")
    marker = ART / "fine_test_done.json"
    if marker.exists() and not args.reproduce:
        raise SystemExit("extension test stage already run once; use --reproduce to verify")
    movies, ratings, space, splits = load()
    store = store_for(movies, ratings, space, splits)
    assert store.fingerprint == fz["data_fingerprint"]
    s, r = fz["selected"]["hybrid_feature_set"], fz["selected"]["learned_quadratic_ridge"]
    e1 = run(splits, space, store, e1_models(s, r), "test", MAIN_B)
    e2 = pd.concat([run(splits, space, store, e2_models(s, r), "test", b,
                        users_fn=lambda sp: sp.matched_users(role="test")) for b in BUDGETS], ignore_index=True)
    hashes = {(sd, u): test_items_hash(splits[sd], u) for sd in SEEDS for u in splits[sd].matched_users(role="test")}
    e2["test_items_hash"] = [hashes[(sd, u)] for sd, u in zip(e2.seed, e2.userId)]
    assert e2.groupby(["seed", "userId"])["test_items_hash"].nunique().max() == 1
    out1, out2 = REP / "fine_e1_test_per_user.csv", REP / "fine_e2_test_per_user.csv"
    if args.reproduce and out1.exists():
        assert np.allclose(pd.read_csv(out1)["auc"], e1["auc"], equal_nan=True)
        assert np.allclose(pd.read_csv(out2)["auc"], e2["auc"], equal_nan=True)
        print("reproduced: identical per-user AUCs")
    e1.to_csv(out1, index=False)
    e2.to_csv(out2, index=False)
    wjson(marker, {"evaluated_at": now(), "frozen_at": fz["frozen_at"],
                   "status": "exploratory: test users were already inspected in the original study"})
    print(summarize(e1).sort_values("mean", ascending=False)[["label", "mean", "n_users"]].to_string(index=False))


# ---------------------------------------------------------------- compare
COARSE_TWIN = {   # fine label -> coarse label (identical hyperparameters / analogous feature set)
    "Popularity": "Popularity", "Euclidean all": "Euclidean full8",
    hyb("all"): "Hybrid full8+q", hyb("genres_year_pop"): "Hybrid content7+q", hyb("genres_year"): "Hybrid content6+q",
    lq(100.0): "LearnedQuad full8+q", lq(0.0): "LearnedQuad full8+q ridge0",
    "LearnedQuad all+q nonneg": "LearnedQuad full8+q nonneg", "LearnedQuad genres_year+q": "LearnedQuad content6+q",
}


def _cmp(res, a, b, budget=None):
    c = paired_user_comparison(res, a, b, budget=budget)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}


def compare_one(coarse, fine, fz, tag, e2=False):
    coarse = coarse.assign(label="coarse: " + coarse["label"])
    fine = fine.assign(label="fine: " + fine["label"])
    both = pd.concat([coarse, fine], ignore_index=True)
    # Quality must be identical (same feature, same items)
    qc = coarse[coarse.label == "coarse: " + Q].set_index(["seed", "userId", "budget"])["auc"]
    qf = fine[fine.label == "fine: " + Q].set_index(["seed", "userId", "budget"])["auc"]
    qdiff = float((qc - qf.reindex(qc.index)).abs().max())
    s_sel, r_sel = fz["selected"]["hybrid_feature_set"], fz["selected"]["learned_quadratic_ridge"]
    o = fz["original_selected"]
    coarse_hyb = {"full8": "Hybrid full8+q", "content7": "Hybrid content7+q", "content6": "Hybrid content6+q"}[o["hybrid_distance"]]
    budgets = BUDGETS if e2 else (MAIN_B,)
    rows = []
    for b in budgets:
        fl = set(fine[fine.budget == b].label.str[6:])
        cl = set(coarse[coarse.budget == b].label.str[8:])
        for fl_lab, cl_lab in COARSE_TWIN.items():
            if fl_lab in fl and cl_lab in cl:
                rows.append({"type": "a. fine − coarse (identical hyperparameters)", "budget": b, "fine": fl_lab,
                             "coarse": cl_lab, **_cmp(both, "fine: " + fl_lab, "coarse: " + cl_lab, b)})
        for kind, f_lab, c_lab in (("Hybrid", hyb(s_sel), coarse_hyb), ("LearnedQuad", lq(r_sel), "LearnedQuad full8+q")):
            if f_lab in fl and c_lab in cl:
                rows.append({"type": "a. fine − coarse (validation-selected pipelines)", "budget": b, "fine": f_lab,
                             "coarse": c_lab, **_cmp(both, "fine: " + f_lab, "coarse: " + c_lab, b)})
        for f_lab in sorted(fl - {Q, "Popularity"}):
            rows.append({"type": "b. fine personalised − Quality", "budget": b, "fine": f_lab, "coarse": "",
                         **_cmp(both, "fine: " + f_lab, "fine: " + Q, b)})
            if f_lab in COARSE_TWIN and COARSE_TWIN[f_lab] in cl:   # coarse counterpart for reference
                rows.append({"type": "b′. coarse personalised − Quality (reference)", "budget": b, "fine": "",
                             "coarse": COARSE_TWIN[f_lab],
                             **_cmp(both, "coarse: " + COARSE_TWIN[f_lab], "coarse: " + Q, b)})
    comp = pd.DataFrame(rows)
    summ = summarize(both)
    return both, comp, summ, qdiff


def fmt_ci(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def comp_md(comp):
    L = ["| type | L | fine | coarse | n users | mean diff | 95% bootstrap CI | better / worse |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        L.append(f"| {r['type']} | {r['budget']} | {r['fine']} | {r['coarse']} | {r['n_users']} | "
                 f"{r['mean_diff']:+.4f} | {fmt_ci(r['ci_boot'])} | {r['a_better']} / {r['b_better']} |")
    return "\n".join(L)


def stage_compare(args):
    fz = json.loads(FROZEN.read_text())
    out = {}
    md = ["# Coarse (5 genre groups) vs fine (18 genres + IMAX + unknown) — EXPLORATORY", "",
          f"Generated {now()}. Extension freeze {fz['frozen_at']}; fine selection {fz['selected']}; "
          f"original selection {fz['original_selected']}. AUC averaged over seeds 0–2 within each user; paired "
          "differences per user; 95% percentile bootstrap over users (10,000 resamples, seed 0, as in the original). "
          "No multiple-comparison correction. A CI containing 0 is not evidence of equivalence.", ""]
    for tag, cf, ff_, e2 in (("E1 test (L20)", ORIG_REP / "e1_results_per_user.csv", REP / "fine_e1_test_per_user.csv", False),
                             ("E2 test (L10/20/40, matched)", ORIG_REP / "e2_results_per_user.csv", REP / "fine_e2_test_per_user.csv", True),
                             ("E1 validation (L20)", ORIG_REP / "e1_validation_per_user.csv", REP / "fine_e1_validation_per_user.csv", False),
                             ("E2 validation (matched)", ORIG_REP / "e2_validation_per_user.csv", REP / "fine_e2_validation_per_user.csv", True)):
        if not ff_.exists():
            md += [f"## {tag}", "", "not run", ""]
            continue
        coarse, fine = pd.read_csv(cf), pd.read_csv(ff_)
        if e2:
            m = coarse[["seed", "userId", "budget", "test_items_hash"]].drop_duplicates() if "test_items_hash" in coarse else None
            if m is not None and "test_items_hash" in fine:
                j = fine[["seed", "userId", "budget", "test_items_hash"]].drop_duplicates().merge(m, on=["seed", "userId", "budget"])
                assert (j.test_items_hash_x == j.test_items_hash_y).all(), "E2 items differ from original"
        assert set(map(tuple, coarse[["seed", "userId"]].drop_duplicates().values)) == \
               set(map(tuple, fine[["seed", "userId"]].drop_duplicates().values)), f"{tag}: user sets differ"
        both, comp, summ, qdiff = compare_one(coarse, fine, fz, tag, e2)
        key = tag.split(" (")[0].replace(" ", "_").lower()
        both.to_csv(REP / f"compare_{key}_per_user_long.csv", index=False)
        comp.to_csv(REP / f"compare_{key}_paired.csv", index=False)
        summ.to_csv(REP / f"compare_{key}_summary.csv", index=False)
        out[key] = {"quality_max_abs_diff": qdiff, "n_users": int(both.userId.nunique())}
        piv = summ.pivot(index="label", columns="budget", values="mean").round(4)
        n = summ.groupby("budget")["n_users"].max().to_dict()
        md += [f"## {tag}", "", f"Users per budget: {n}. Quality baseline identical to the original: "
               f"max |ΔAUC| = {qdiff:g}.", "", "### User-level mean AUC", "",
               "| model | " + " | ".join(f"L{c}" for c in piv.columns) + " |", "|---|" + "---|" * len(piv.columns)]
        md += [f"| {i} | " + " | ".join(f"{v:.4f}" for v in r) + " |" for i, r in piv.iterrows()]
        md += ["", "### Paired comparisons", "", comp_md(comp), ""]
        if key == "e1_test":
            fig_e1(comp)
        if key == "e2_test":
            fig_e2(summ, comp, fz)
    (REP / "comparison_summary.md").write_text("\n".join(md) + "\n")
    wjson(REP / "comparison_checks.json", out)
    print("\n".join(md))


def fig_e1(comp):
    a = comp[comp.type.str.startswith("a.")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(a) + 1.2))
    for i, r in a.iterrows():
        col = "#8641DF" if "selected" in r["type"] else "#1A1A3E"
        ax.errorbar(r["mean_diff"], i, xerr=[[r["mean_diff"] - r["ci_boot"][0]], [r["ci_boot"][1] - r["mean_diff"]]],
                    fmt="o", color=col, capsize=3)
    ax.set_yticks(range(len(a)), [f"{r['fine']}  vs  {r['coarse']}" + ("  [selected]" if "selected" in r["type"] else "")
                                  for _, r in a.iterrows()], fontsize=8)
    ax.axvline(0, color="#999", lw=1, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("fine − coarse, paired AUC difference (95% bootstrap CI over users)")
    ax.set_title("E1 test, L20 (exploratory): fine vs coarse genre representation")
    fig.tight_layout()
    fig.savefig(REP / "fig_e1_fine_minus_coarse.png", dpi=150)


def fig_e2(summ, comp, fz):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    s_sel, r_sel = fz["selected"]["hybrid_feature_set"], fz["selected"]["learned_quadratic_ridge"]
    pairs = [("Quality", "coarse: " + Q, "fine: " + Q, "#F2B705"), ("Euclidean", "coarse: Euclidean full8", "fine: Euclidean all", "#9A97AE"),
             ("Hybrid", "coarse: Hybrid full8+q", "fine: " + hyb(s_sel), "#1A1A3E"),
             ("LearnedQuad", "coarse: LearnedQuad full8+q", "fine: " + lq(r_sel), "#8641DF")]
    for name, c, f, col in pairs:
        for lab, ls in ((c, "--"), (f, "-")):
            d = summ[summ.label == lab].sort_values("budget")
            if len(d):
                ax.errorbar(d.budget, d["mean"], yerr=1.96 * d["se"], ls=ls, marker="o", color=col, capsize=2,
                            label=f"{name} ({'coarse' if lab.startswith('coarse') else 'fine'})")
    ax.set_xticks(BUDGETS)
    ax.set_xlabel("liked movies in history (L)")
    ax.set_ylabel("user-level mean AUC (±1.96 SE)")
    ax.set_title("E2 test, matched users: coarse (dashed) vs fine (solid)")
    ax.set_ylim(0.55, 0.80)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax = axes[1]
    sel = comp[comp.type.str.contains("selected")]
    for (lab, g), col, off in zip(sel.groupby("fine"), ("#1A1A3E", "#8641DF"), (-1, 1)):
        x = g.budget.to_numpy() + off
        m = g.mean_diff.to_numpy()
        lo = m - np.array([c[0] for c in g.ci_boot])
        hi = np.array([c[1] for c in g.ci_boot]) - m
        ax.errorbar(x, m, yerr=[lo, hi], fmt="o", capsize=3, color=col, label=f"{lab} − coarse selected")
    ax.axhline(0, color="#999", lw=1, ls="--")
    ax.set_xticks(BUDGETS)
    ax.set_xlabel("liked movies in history (L)")
    ax.set_ylabel("fine − coarse (95% bootstrap CI)")
    ax.set_title("Validation-selected pipelines, fine − coarse")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REP / "fig_e2_coarse_vs_fine.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test", "compare"], required=True)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--reproduce", action="store_true")
    a = ap.parse_args()
    {"validation": stage_validation, "test": stage_test, "compare": stage_compare}[a.stage](a)
