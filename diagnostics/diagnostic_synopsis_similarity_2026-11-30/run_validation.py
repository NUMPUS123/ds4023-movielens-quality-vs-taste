"""L20 validation comparison (DESIGN.md sections 4-6). Validation users only. Run: python -B run_validation.py"""

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

import synfeat as S
import experiments as X
from evaluate import paired_user_comparison, roc_auc, summarize
from official_models import make_official_model
from training import CoefficientStore, data_fingerprint
from background_training import TrainingConfig

OUT = S.HERE / "outputs"
OUT.mkdir(exist_ok=True)
dh = json.loads((S.HERE / "design_hash.json").read_text())["sha256"]
assert hashlib.sha256((S.HERE / "DESIGN.md").read_bytes()).hexdigest() == dh, "DESIGN.md changed after it was hashed"

movies, ratings, splits = X.load_all()
assert X.background_identical(splits)
fp = data_fingerprint(movies, ratings, splits[0].config, TrainingConfig())
orig = CoefficientStore.load(X.ART / "coefficients.json", expected_fingerprint=fp)          # read-only
ofz = json.loads((X.ART / "frozen_config.json").read_text())
emb = S.Embeddings.load()
genres = movies.set_index("movieId")["genres"]

# ---- training (background Query rows at B20 + sim column) ----
rows, log, bginfo = S.training_rows(movies, splits[0], emb)
coefs = S.train(rows)
pd.DataFrame({f"{lam:g}": c for lam, c in coefs.items()},
             index=[f"w{j + 1}" for j in range(8)] + ["beta", "eta", "b"]).to_csv(OUT / "augmented_coefficients_B20.csv")

# ---- evaluation loop (mirrors evaluate.evaluate_users; the augmented model also receives movie ids) ----
models = {"Quality (mean_rating)": ("untrained", "mean_rating", None)}
models.update({f"Original LQ λ={lam:g}": ("orig", "learned_quadratic_full8", lam) for lam in S.GRID})
models.update({f"Augmented LQ+synopsis λ={lam:g}": ("aug", None, lam) for lam in S.GRID})
res, fb = [], []
for seed, split in splits.items():
    for uid in split.eligible_users(budget=S.BUDGET, role="validation"):
        u = split.users[uid]
        hist, test = u.history(S.BUDGET), u.test_movie_ids
        assert not set(hist) & set(test)
        Xh, Xt = split.X(hist), split.X(test)
        for lab, (kind, name, lam) in models.items():
            if kind == "untrained":
                m = make_official_model(name).fit(Xh); s = m.score(Xt)
            elif kind == "orig":
                m = make_official_model(name, orig, budget=S.BUDGET, ridge=lam).fit(Xh); s = m.score(Xt)
            else:
                m = S.AugmentedLQ(coefs[lam], emb).fit(Xh, hist); s = m.score(Xt, test)
            assert np.all(np.isfinite(s))
            res.append({"seed": seed, "userId": uid, "role": u.role, "budget": S.BUDGET, "label": lab,
                        "auc": roc_auc(u.test_labels, s), "n_test_pos": int(u.test_labels.sum()),
                        "n_test_neg": int((1 - u.test_labels).sum())})
        p, n_txt = emb.profile(hist)
        has = np.array([emb.has(mm) for mm in test])
        fb.append({"seed": seed, "userId": uid, "profile_usable": p is not None, "n_history_with_text": n_txt,
                   "n_candidates": len(test), "n_candidates_with_text": int(has.sum()),
                   "n_candidates_fallback": int(len(test) if p is None else (~has).sum())})
res = pd.DataFrame(res)
fb = pd.DataFrame(fb)
res.to_csv(OUT / "validation_per_user.csv", index=False)
fb.to_csv(OUT / "validation_fallback_per_user.csv", index=False)

# ---- baseline reproduction: identical to the original evaluation path and the frozen value ----
ref = X.run(splits, orig, {"Original LQ λ=100": ("learned_quadratic_full8", 100.0),
                           "Quality (mean_rating)": ("mean_rating", 0.0)}, "validation", S.BUDGET)
k = ["seed", "userId", "label"]
mm = res.merge(ref[k + ["auc", "n_test_pos", "n_test_neg"]], on=k, suffixes=("", "_ref"))
assert len(mm) == len(ref) and (mm.auc == mm.auc_ref).all() and (mm.n_test_pos == mm.n_test_pos_ref).all() \
    and (mm.n_test_neg == mm.n_test_neg_ref).all(), "baseline not reproduced"
summ = summarize(res).set_index("label")
dev = abs(float(summ.loc["Original LQ λ=100", "mean"]) - ofz["selection_scores"]["lq ridge=100"])
assert dev <= 1e-12, dev

# ---- comparisons ----
BASE = "Original LQ λ=100"


def comp(a, b):
    c = paired_user_comparison(res, a, b)
    return {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in c.items()}


vs_base = {lab: comp(lab, BASE) for lab in models if lab != BASE}
same_lam = {lam: comp(f"Augmented LQ+synopsis λ={lam:g}", f"Original LQ λ={lam:g}") for lam in S.GRID}
scores = {lam: float(summ.loc[f"Augmented LQ+synopsis λ={lam:g}", "mean"]) for lam in S.GRID}
sel = max(S.GRID, key=lambda lam: (round(scores[lam], 6), -lam))
o_sel = ofz["selected"]["learned_quadratic_ridge"]
secondary = comp(f"Augmented LQ+synopsis λ={sel:g}", f"Original LQ λ={o_sel:g}")
prim = vs_base["Augmented LQ+synopsis λ=100"]
verdict = ("supported" if prim["mean_diff"] > 0 and prim["ci_boot"][0] > 0 else
           "inconclusive/weak" if prim["mean_diff"] > 0 else "not supported")

# ---- fallback rates ----
tr_fb = {"training_rows": int(len(rows)), "training_users": int(len(bginfo)),
         "users_without_usable_profile": int((~bginfo.profile_usable).sum()),
         "rows_sim_fallback": int((rows["sim"] == 0).sum()),
         "rows_candidate_missing_text": int((~rows["movieId"].map(emb.has)).sum()),
         "support_movies_with_text_share": float(bginfo.n_support_with_text.sum() / (len(bginfo) * S.BUDGET))}
va_fb = {"user_seed_profiles": int(len(fb)), "unusable_profiles": int((~fb.profile_usable).sum()),
         "history_with_text_share": float(fb.n_history_with_text.sum() / (len(fb) * S.BUDGET)),
         "candidates": int(fb.n_candidates.sum()), "candidates_fallback": int(fb.n_candidates_fallback.sum())}
# fallback by candidate genre (multi-label), training rows and validation candidates
cand = []
for seed, split in splits.items():
    for uid in split.eligible_users(budget=S.BUDGET, role="validation"):
        cand += [(m, emb.has(m)) for m in split.users[uid].test_movie_ids]
cand = pd.DataFrame(cand, columns=["movieId", "has_text"])
tr = pd.DataFrame({"movieId": rows["movieId"], "has_text": rows["movieId"].map(emb.has)})


def by_genre(df):
    g = df.assign(genre=df["movieId"].map(genres).str.split("|")).explode("genre")
    t = g.groupby("genre")["has_text"].agg(n="size", fallback=lambda s: int((~s).sum()))
    t["fallback_rate"] = t["fallback"] / t["n"]
    return t.sort_values("fallback_rate", ascending=False)


gt, gv = by_genre(tr), by_genre(cand)
gt.to_csv(OUT / "fallback_by_genre_training_rows.csv")
gv.to_csv(OUT / "fallback_by_genre_validation_candidates.csv")

out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "n_validation_users": int(res.userId.nunique()),
       "baseline_dev_from_frozen": dev, "means_full_precision": {kk: float(v) for kk, v in summ["mean"].items()},
       "primary": prim, "verdict_rule_section6": verdict, "vs_baseline": vs_base,
       "same_lambda": {f"{lam:g}": c for lam, c in same_lam.items()},
       "selection": {"scores": {f"{lam:g}": s for lam, s in scores.items()}, "selected_lambda": sel,
                     "original_selected_lambda": o_sel, "comparison_optimistic": secondary},
       "eta": {f"{lam:g}": float(coefs[lam][9]) for lam in S.GRID},
       "fallback_training": tr_fb, "fallback_validation": va_fb}
(OUT / "validation_results.json").write_text(json.dumps(out, indent=2, default=float))


def row(lab, c, eta=None):
    e = "" if eta is None else f"{eta:+.4f}"
    return (f"| {lab} | {summ.loc[lab, 'mean']:.10f} | {c['mean_diff']:+.6f} | [{c['ci_boot'][0]:+.4f}, "
            f"{c['ci_boot'][1]:+.4f}] | {c['a_better']} / {c['b_better']} / {c['ties']} | {e} |")


H = ("| model | mean AUC | diff vs baseline | 95% bootstrap CI | improved / worsened / tied | η |\n"
     "|---|---|---|---|---|---|")
L = ["# Synopsis-similarity diagnostic — L20 validation results (exploratory)", "",
     f"Run {out['run_at']}. {out['n_validation_users']} validation users, seeds {list(X.SEEDS)} averaged within user. "
     f"No test user scored. Baseline = original LQ full8 λ=100 (stored coefficients), reproduced exactly "
     f"(|Δ| to frozen {dev:.1e}; per-user AUCs identical to the original evaluation path).", "",
     f"## Primary: augmented λ=100 − original λ=100 → **{verdict}** (pre-declared rule)", "", H,
     row("Augmented LQ+synopsis λ=100", prim, coefs[100.0][9]), "",
     "## All candidates vs the baseline", "", H, f"| {BASE} (baseline) | {summ.loc[BASE, 'mean']:.10f} | — | — | — | |"]
L += [row(lab, c, coefs[models[lab][2]][9] if models[lab][0] == "aug" else None) for lab, c in vs_base.items()]
L += ["", "## Same-λ differences (augmented − original at that λ; descriptive)", "",
      "| λ | diff | 95% bootstrap CI | improved / worsened / tied |", "|---|---|---|---|"]
L += [f"| {lam:g} | {c['mean_diff']:+.6f} | [{c['ci_boot'][0]:+.4f}, {c['ci_boot'][1]:+.4f}] | "
      f"{c['a_better']} / {c['b_better']} / {c['ties']} |" for lam, c in same_lam.items()]
L += ["", f"## Secondary (OPTIMISTIC: λ selected on these users): augmented λ={sel:g} vs original selected λ={o_sel:g}", "",
      "| model | diff | 95% bootstrap CI | improved / worsened / tied |", "|---|---|---|---|",
      f"| Augmented λ={sel:g} − Original λ={o_sel:g} | {secondary['mean_diff']:+.6f} | [{secondary['ci_boot'][0]:+.4f}, "
      f"{secondary['ci_boot'][1]:+.4f}] | {secondary['a_better']} / {secondary['b_better']} / {secondary['ties']} |", "",
      "## Fallback (sim = 0)", "",
      f"- Training (B20 background Query rows): {tr_fb['rows_sim_fallback']} / {tr_fb['training_rows']} rows "
      f"({tr_fb['rows_sim_fallback'] / tr_fb['training_rows']:.1%}); candidate without text in "
      f"{tr_fb['rows_candidate_missing_text']} rows; users without a usable Support profile: "
      f"{tr_fb['users_without_usable_profile']} / {tr_fb['training_users']}; Support movies with text: "
      f"{tr_fb['support_movies_with_text_share']:.1%}.",
      f"- Validation (user × seed): unusable profiles {va_fb['unusable_profiles']} / {va_fb['user_seed_profiles']}; "
      f"history movies with text {va_fb['history_with_text_share']:.1%}; candidates on fallback "
      f"{va_fb['candidates_fallback']} / {va_fb['candidates']} ({va_fb['candidates_fallback'] / va_fb['candidates']:.1%}).",
      "", "Fallback rate by candidate genre (validation candidates, top 8; full tables in CSV):", "",
      "| genre | candidates | fallback | rate |", "|---|---|---|---|"]
L += [f"| {g} | {r.n} | {r.fallback} | {r.fallback_rate:.1%} |" for g, r in gv.head(8).iterrows()]
L += ["", "## Augmented coefficients at B20 ([w1..w8, β, η, b])", "", "| λ | coefficients |", "|---|---|"]
L += [f"| {lam:g} | {', '.join(f'{x:+.4f}' for x in coefs[lam])} |" for lam in S.GRID]
(OUT / "validation_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
