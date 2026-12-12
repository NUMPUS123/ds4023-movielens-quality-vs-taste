"""Reproducibility-only export of the ItemKNN diagnostic's per-candidate validation scores.

Imports the frozen ItemKNN diagnostic code read-only (no setting is restated here), rebuilds its background-only
similarity matrix, regenerates the validation predictions, and verifies them against the saved per-user AUCs
(absolute tolerance 1e-12). Writes only into this folder.

    python -B export_scores.py
"""

import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ITEMKNN = HERE.parent / "diagnostic_itemknn_cf_2026-11-30"
sys.path.insert(0, str(ITEMKNN))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import itemknn as K                                                  # noqa: E402  (frozen ItemKNN code)
import evalcf as E                                                   # noqa: E402  (frozen per-user scoring)
import experiments as X                                              # noqa: E402  (original pipeline)
from background_training import TrainingConfig                      # noqa: E402
from evaluate import roc_auc                                         # noqa: E402
from training import CoefficientStore, data_fingerprint              # noqa: E402

TOL = 1e-12
SCORE_BLEND_ALPHA = 0.5                                              # the ItemKNN diagnostic's selected α (read below)
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- sources must be the frozen ones ----
assert sha(ITEMKNN / "DESIGN.md") == json.loads((ITEMKNN / "design_hash.json").read_text())["sha256"]
assert sha(ITEMKNN / "outputs" / "scales.json") in (ITEMKNN / "DESIGN.md").read_text()
saved = json.loads((ITEMKNN / "outputs" / "validation_results.json").read_text())
assert saved["selected_alpha"] == SCORE_BLEND_ALPHA
R = E.SCALES["ratio_lq_over_cf"]
assert R == saved["scales"]["ratio_lq_over_cf"]

movies, ratings, splits = X.load_all()
store = CoefficientStore.load(X.ART / "coefficients.json",
                              expected_fingerprint=data_fingerprint(movies, ratings, splits[0].config, TrainingConfig()))
knn = K.ItemKNN(splits[0].background_ratings, splits[0].config.pos_threshold)

# ---- regenerate predictions (labels are attached only after scoring) ----
scores = E.all_scores(splits, store, knn, R)
recs = []
for (seed, uid), s in scores.items():
    u = splits[seed].users[uid]
    assert u.role == "validation"
    blend = s[SCORE_BLEND_ALPHA]
    assert np.array_equal(blend, K.blend(s["lq"], s["cf"], SCORE_BLEND_ALPHA, R))
    recs.append(pd.DataFrame({"userId": uid, "seed": seed, "movieId": u.test_movie_ids, "label": u.test_labels.astype(int),
                              "lq_score": s["lq"], "cf_raw": s["cf"], "score_blend_a05": blend}))
df = pd.concat(recs, ignore_index=True)

# ---- lossless output: CSV with 17 significant digits (round-trips float64) + NPZ ----
csv_path, npz_path = OUT / "validation_candidate_scores.csv", OUT / "validation_candidate_scores.npz"
df.to_csv(csv_path, index=False, float_format="%.17g")
np.savez_compressed(npz_path, **{c: df[c].to_numpy() for c in df.columns})
back = pd.read_csv(csv_path)
z = np.load(npz_path)
for c in df.columns:
    assert np.array_equal(back[c].to_numpy(), df[c].to_numpy()), c          # CSV round-trips exactly
    assert np.array_equal(z[c], df[c].to_numpy()), c

# ---- verification ----
V = {}
keys = ["userId", "seed", "movieId"]
V["rows"] = int(len(df))
V["keys_unique"] = bool(not df.duplicated(keys).any())
V["all_finite"] = bool(np.isfinite(df[["lq_score", "cf_raw", "score_blend_a05"]].to_numpy()).all())
cov = pd.read_csv(ITEMKNN / "outputs" / "coverage_per_user_seed.csv")
g = df.groupby(["seed", "userId"]).agg(candidates=("movieId", "size"), pos=("label", "sum"),
                                         candidates_cf_positive=("cf_raw", lambda v: int((v > 0).sum())))
g["neg"] = g.candidates - g.pos
g["candidates_known"] = df.groupby(["seed", "userId"])["movieId"].apply(lambda m: int(knn.known(m).sum()))
m = cov.merge(g.reset_index(), on=["seed", "userId"], suffixes=("_saved", ""), how="outer", indicator=True)
V["user_seed_sets"] = int(len(g))
V["user_seed_sets_match_saved"] = bool((m._merge == "both").all() and len(m) == 201)
V["candidate_counts_match_saved"] = bool(all((m[f"{c}_saved"] == m[c]).all()
                                             for c in ("candidates", "pos", "neg", "candidates_known", "candidates_cf_positive")))
# candidate movie ids: same as the original split (the saved diagnostic did not store ids; the split is the source it used)
V["candidate_ids_equal_original_split"] = bool(all(
    np.array_equal(grp.movieId.to_numpy(), splits[s].users[u].test_movie_ids) for (s, u), grp in df.groupby(["seed", "userId"], sort=False)))
e1 = pd.read_csv(X.REP / "e1_validation_per_user.csv")
e1 = e1[e1.label == "LearnedQuad full8+q"].set_index(["seed", "userId"])
V["test_counts_match_original_e1"] = bool(all(e1.loc[k, "n_test_pos"] == g.loc[k, "pos"] and e1.loc[k, "n_test_neg"] == g.loc[k, "neg"]
                                              for k in g.index))

# per-user AUCs vs the saved per-user-seed results (not just means)
LAB = {"lq_score": "Original LQ λ=100 (frozen)", "cf_raw": "Pure collaborative (ItemKNN cf)", "score_blend_a05": "Blend α=0.5"}
saved_ps = pd.read_csv(ITEMKNN / "outputs" / "validation_per_user_seed.csv")
au = []
for (s, u), grp in df.groupby(["seed", "userId"], sort=False):
    for col, lab in LAB.items():
        au.append({"seed": s, "userId": u, "label": lab, "auc": roc_auc(grp.label.to_numpy(), grp[col].to_numpy())})
au = pd.DataFrame(au)
mm = au.merge(saved_ps, on=["seed", "userId", "label"], suffixes=("", "_saved"))
V["auc_rows_compared_user_seed"] = int(len(mm))
V["auc_max_abs_diff_user_seed"] = float((mm.auc - mm.auc_saved).abs().max())
V["auc_exactly_equal_user_seed"] = bool((mm.auc == mm.auc_saved).all())
pu = au.groupby(["label", "userId"]).auc.mean().unstack(0)
saved_pu = pd.read_csv(ITEMKNN / "outputs" / "validation_per_user.csv").set_index("userId")
V["auc_max_abs_diff_user_level"] = float(max((pu[lab] - saved_pu.loc[pu.index, lab]).abs().max() for lab in LAB.values()))
V["mean_auc"] = {lab: float(pu[lab].mean()) for lab in LAB.values()}
V["mean_auc_saved"] = {lab: saved["means_full_precision"][lab] for lab in LAB.values()}
V["mean_auc_max_abs_diff"] = float(max(abs(V["mean_auc"][k] - V["mean_auc_saved"][k]) for k in LAB.values()))
V["tolerance"] = TOL
ok = (V["keys_unique"] and V["all_finite"] and V["user_seed_sets_match_saved"] and V["candidate_counts_match_saved"]
      and V["candidate_ids_equal_original_split"] and V["test_counts_match_original_e1"] and V["rows"] == 13560
      and len(mm) == 3 * 201 and V["auc_max_abs_diff_user_seed"] <= TOL and V["auc_max_abs_diff_user_level"] <= TOL
      and V["mean_auc_max_abs_diff"] <= TOL)
V["ALL_CHECKS_PASS"] = bool(ok)

src = [ITEMKNN / f for f in ("DESIGN.md", "design_hash.json", "itemknn.py", "evalcf.py", "calibrate.py", "outputs/scales.json",
                             "outputs/validation_results.json", "outputs/validation_per_user_seed.csv",
                             "outputs/validation_per_user.csv", "outputs/coverage_per_user_seed.csv")]
src += [X.ART / "coefficients.json", X.ART / "frozen_config.json", X.DATA_DIR / "ratings.csv", X.DATA_DIR / "movies.csv",
        X.REP / "e1_validation_per_user.csv"]
manifest = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "purpose": "reproducibility-only export of the ItemKNN diagnostic's per-candidate validation predictions "
                       "(not a new model-selection run); validation users only",
            "source_configuration": {"itemknn_design_sha256": sha(ITEMKNN / "DESIGN.md"), "k_neighbours": K.K_NEIGHBOURS,
                                     "shrink": K.SHRINK, "lq_ridge": K.LQ_RIDGE, "budget": K.BUDGET,
                                     "score_blend_alpha": SCORE_BLEND_ALPHA, "ratio_lq_over_cf": R,
                                     "scales": {k: E.SCALES[k] for k in ("lq_scale", "cf_scale", "zero_variance_guard_triggered")},
                                     "seeds": list(X.SEEDS), "pos_threshold": splits[0].config.pos_threshold,
                                     "knn_users": int(len(knn.users)), "knn_items": int(len(knn.items))},
            "inputs_sha256": {str(p.relative_to(HERE.parent.parent)): sha(p) for p in src},
            "outputs": {"validation_candidate_scores.csv": {"sha256": sha(csv_path), "format": "CSV, float64 written with %.17g "
                                                                                                "(verified exact round-trip)"},
                        "validation_candidate_scores.npz": {"sha256": sha(npz_path), "format": "NumPy npz (lossless)"}},
            "columns": list(df.columns), "labels_used_in_predictions": False, "verification": V}
(OUT / "export_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
print(json.dumps(V, indent=2, ensure_ascii=False))
sys.exit(0 if ok else 1)
