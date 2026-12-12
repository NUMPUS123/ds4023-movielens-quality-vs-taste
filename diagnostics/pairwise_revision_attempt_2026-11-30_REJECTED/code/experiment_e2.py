"""E2 - how does the value of personalisation change with 10 / 20 / 40 liked movies?

    python experiment_e2.py --stage validation   # preliminary, validation users
    python experiment_e2.py --stage test         # one-time, uses the E1 frozen configuration

Pairwise revision (2026-11-30, EXPLORATORY): coefficients come from the user-balanced
pairwise ranking loss (docs/pairwise_revision_design.md); everything below is unchanged.

Design (fixed by the E1 freeze; E2 makes no further choices)
-----------------------------------------------------------
* Main sample: users of the role eligible at L40 (matched): the SAME users,
  the SAME held-out movies and labels at L10, L20, L40 (asserted), nested
  histories; seeds 0, 1, 2 averaged within user.
* Coefficients: per-budget background-trained coefficients, same distance /
  lambda choice as E1 at every budget.
* Models: Quality, Euclidean full8, Hybrid(selected), LearnedQuad full8 (selected lambda).
* Paired deltas per budget: Hybrid - Quality, LearnedQuad - Hybrid, Hybrid - Euclidean;
  per-user budget gains L40 - L10.
* Sample size vs user selection: Hybrid - Quality at L10 on ALL L10-eligible users vs
  on the matched users.
* Descriptive strata (L20): number of explicit negatives, background coverage of the
  user's test movies (median splits).
"""

from __future__ import annotations

import argparse
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments as X
from evaluate import paired_user_comparison, summarize, user_level
from experiment_e1 import CORE_FILES, hyb_label


def model_set(fz):
    d = fz["selected"]["hybrid_distance"]
    return {"Quality (mean_rating)": ("mean_rating", None),
            "Euclidean full8": ("euclidean", None),
            hyb_label(d): (f"hybrid_{d}", fz["selected"]["hybrid_lambda"]),
            "LearnedQuad full8+q": ("learned_quadratic_full8", fz["selected"]["learned_quadratic_lambda"]),
            }


def test_items_hash(split, uid):
    u = split.users[uid]
    return hashlib.sha1(np.sort(u.test_movie_ids).tobytes() + u.test_labels[np.argsort(u.test_movie_ids)].tobytes()).hexdigest()[:12]


def analyse(role, fz, splits, store, tag):
    models = model_set(fz)
    H, L = hyb_label(fz["selected"]["hybrid_distance"]), "LearnedQuad full8+q"
    Q, E = "Quality (mean_rating)", "Euclidean full8"
    matched = lambda sp: sp.matched_users(role=role)
    res = pd.concat([X.run(splits, store, models, role, b, users_fn=matched) for b in X.BUDGETS], ignore_index=True)
    # identical test items across budgets
    hashes = {(s, u): test_items_hash(splits[s], u) for s in X.SEEDS for u in matched(splits[s])}
    res["test_items_hash"] = [hashes[(s, u)] for s, u in zip(res["seed"], res["userId"])]
    assert res.groupby(["seed", "userId"])["test_items_hash"].nunique().max() == 1
    assert all(matched(splits[s]) == matched(splits[0]) for s in X.SEEDS)
    summ = summarize(res)
    pairs = [(H, Q), (L, H), (H, E), (L, Q)]
    deltas = []
    for b in X.BUDGETS:
        for a, c in pairs:
            q = paired_user_comparison(res, a, c, budget=b)
            deltas.append({"budget": b, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in q.items()}})
    gains = []
    for lab in (H, L, E):
        ul = user_level(res[res["label"] == lab], ("budget",)).pivot(index="userId", columns="budget", values="auc")
        d = (ul[40] - ul[10]).to_numpy()
        rng = np.random.default_rng(0)
        bt = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        gains.append({"model": lab, "n_users": len(d), "mean_L40_minus_L10": float(d.mean()),
                      "ci_boot": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]})
    # sample size vs user selection at L10
    sel_models = {H: models[H], Q: models[Q]}
    all10 = X.run(splits, store, sel_models, role, 10)
    sel = {"all_L10_eligible": paired_user_comparison(all10, H, Q),
           "matched_L40_users_at_L10": paired_user_comparison(res, H, Q, budget=10)}
    # descriptive strata at L20
    s0 = splits[0]
    info = []
    covered = set(s0.background_ratings["movieId"])
    for u in matched(s0):
        us = s0.users[u]
        info.append({"userId": u, "n_neg": int((1 - us.test_labels).sum()),
                     "coverage": float(np.isin(us.test_movie_ids, list(covered)).mean())})
    info = pd.DataFrame(info).set_index("userId")
    ul20 = user_level(res[res["budget"] == 20], ("label",)).pivot(index="userId", columns="label", values="auc")
    dlt = (ul20[H] - ul20[Q]).rename("delta").to_frame().join(info)
    strata = []
    for col in ("n_neg", "coverage"):
        med = dlt[col].median()
        for name, part in (("<= median", dlt[dlt[col] <= med]), ("> median", dlt[dlt[col] > med])):
            strata.append({"stratifier": col, "median": float(med), "group": name, "n_users": len(part),
                           "mean_delta": float(part["delta"].mean()), "sd": float(part["delta"].std())})

    # plots
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for lab, sty in ((Q, "--"), (E, ":"), (H, "-"), (L, "-")):
        s = summ[summ["label"] == lab].sort_values("budget")
        ax.errorbar(s["budget"], s["mean"], yerr=1.96 * s["se"], ls=sty, marker="o", capsize=3, label=lab)
    ax.set_xticks(X.BUDGETS)
    ax.set_xlabel("liked movies in history (L)")
    ax.set_ylabel("user-level mean ROC-AUC (±1.96 SE)")
    ax.set_title(f"E2: matched {role} users (n={res['userId'].nunique()})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(X.REP / f"e2_{tag}_auc_by_budget.png", dpi=150)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (a, c) in enumerate(pairs[:3]):
        ds = [d for d in deltas if d["a"] == a and d["b"] == c]
        xs = np.array(X.BUDGETS) + (i - 1) * 1.2
        m = np.array([d["mean_diff"] for d in ds])
        lo = m - np.array([d["ci_boot"][0] for d in ds])
        hi = np.array([d["ci_boot"][1] for d in ds]) - m
        ax.errorbar(xs, m, yerr=[lo, hi], marker="o", capsize=3, ls="none", label=f"{a} − {c}")
    ax.axhline(0, color="#999", lw=1)
    ax.set_xticks(X.BUDGETS)
    ax.set_xlabel("liked movies in history (L)")
    ax.set_ylabel("paired AUC difference (95% bootstrap CI)")
    ax.set_title(f"E2: paired differences, matched {role} users")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(X.REP / f"e2_{tag}_paired_deltas.png", dpi=150)
    return res, summ, deltas, gains, sel, strata


def report(role, fz, res, summ, deltas, gains, sel, strata, title, tag):
    piv = summ.pivot(index="label", columns="budget", values="mean").round(3).reset_index()
    n = summ.pivot(index="label", columns="budget", values="n_users").iloc[0].to_dict()
    Lines = [f"# {title}", "", f"Run {X.now()}; frozen configuration of {fz['frozen_at']} "
             f"(pairwise revision; Hybrid distance {fz['selected']['hybrid_distance']}, Hybrid λ "
             f"{fz['selected']['hybrid_lambda']:g}, LQ λ {fz['selected']['learned_quadratic_lambda']:g}). "
             f"Matched {role} users eligible at L40: {res['userId'].nunique()} (n per budget {n}); seeds {X.SEEDS}, "
             "averaged within user; identical held-out movies at every budget (asserted).", "",
             "## User-level mean AUC by budget", "", X.df_md(piv), "## Paired differences by budget", "",
             "| budget | comparison | n | mean diff | 95% bootstrap CI | better / worse |", "|---|---|---|---|---|---|"]
    for d in deltas:
        Lines.append(f"| L{d['budget']} | {d['a']} − {d['b']} | {d['n_users']} | {d['mean_diff']:+.3f} | "
                     f"[{d['ci_boot'][0]:+.3f}, {d['ci_boot'][1]:+.3f}] | {d['a_better']} / {d['b_better']} |")
    Lines += ["", "## Per-user gain from more history (L40 − L10, same users and items)", "",
              "| model | n | mean gain | 95% bootstrap CI |", "|---|---|---|---|"]
    Lines += [f"| {g['model']} | {g['n_users']} | {g['mean_L40_minus_L10']:+.3f} | [{g['ci_boot'][0]:+.3f}, {g['ci_boot'][1]:+.3f}] |" for g in gains]
    Lines += ["", "## Sample size vs user selection (Hybrid − Quality at L10)", "",
              "| users | n | mean diff | 95% bootstrap CI |", "|---|---|---|---|"]
    for k, v in sel.items():
        Lines.append(f"| {k} | {v['n_users']} | {v['mean_diff']:+.3f} | [{v['ci_boot'][0]:+.3f}, {v['ci_boot'][1]:+.3f}] |")
    Lines += ["", "## Descriptive strata at L20 (Hybrid − Quality; seed-0 user attributes)", "", X.df_md(pd.DataFrame(strata)),
              "Strata are descriptive only (small groups, no adjustment).", "",
              f"Figures: reports/e2_{tag}_auc_by_budget.png, reports/e2_{tag}_paired_deltas.png"]
    return "\n".join(Lines) + "\n"


def main(args):
    fz = X.load_frozen()
    movies, ratings, splits = X.load_all()
    store = X.get_store(movies, ratings, splits)
    assert store.fingerprint == fz["data_fingerprint"]
    if args.stage == "test":
        X.check_test_allowed(fz, CORE_FILES)
        X.guard_test_run(X.E2_MARKER, args.reproduce)
        role, tag, title = "test", "test", "E2 - test evaluation, pairwise revision (EXPLORATORY: test users inspected before)"
    else:
        role, tag, title = "validation", "validation", "E2 - validation stage, pairwise revision (validation users only)"
    res, summ, deltas, gains, sel, strata = analyse(role, fz, splits, store, tag)
    prefix = "e2_results" if role == "test" else "e2_validation"
    out = X.REP / f"{prefix}_per_user.csv"
    if args.reproduce and out.exists():
        old = pd.read_csv(out)
        assert np.allclose(old["auc"].to_numpy(), res["auc"].to_numpy(), equal_nan=True), "not reproducible"
        print("reproduced: identical per-user AUCs")
    res.to_csv(out, index=False)
    summ.to_csv(X.REP / f"{'e2' if role == 'test' else 'e2_validation'}_summary.csv", index=False)
    X.write_json(X.REP / f"{'e2' if role == 'test' else 'e2_validation'}_paired_deltas.json",
                 {"deltas": deltas, "gains": gains, "selection_check": sel, "strata": strata})
    md = report(role, fz, res, summ, deltas, gains, sel, strata, title, tag)
    (X.REP / f"e2_{tag}_summary.md").write_text(md)
    if role == "test":
        X.write_json(X.E2_MARKER, {"evaluated_at": X.now(), "frozen_at": fz["frozen_at"]})
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    ap.add_argument("--reproduce", action="store_true")
    main(ap.parse_args())
