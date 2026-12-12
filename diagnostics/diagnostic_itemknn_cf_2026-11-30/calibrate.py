"""Background-only scale calibration (DESIGN.md sections 4-5). Scores no validation or test user.

    python -B calibrate.py        # -> outputs/calibration_rows.csv, outputs/scales.json
"""

import json
import sys

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import itemknn as K                                                  # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import (TrainingConfig, background_folds, build_supervision,  # noqa: E402
                                 oof_feature_sets, support_query)
from training import CoefficientStore, data_fingerprint, design_matrix  # noqa: E402


def calibration_rows(movies, split, store, tcfg=TrainingConfig()):
    """B20 background rows with the frozen LQ λ=100 score and the out-of-fold raw cf score."""
    base, _ = build_supervision(movies, split, K.BUDGET, tcfg, oof=oof_feature_sets(movies, split, tcfg))
    coef = np.array(store.get("learned_quadratic", "full8", K.BUDGET, K.LQ_RIDGE).coef)
    rows = base[["userId", "fold", "movieId", "rating", "label"]].copy()
    rows["lq"] = design_matrix(base, "learned_quadratic", "full8") @ coef
    folds = background_folds(split, tcfg)
    bg = split.background_ratings
    rows["cf"] = np.nan
    rows["cand_known"] = False
    meta = {}
    for f in sorted(set(folds.values())):
        fold_users = {u for u, k in folds.items() if k == f}
        knn = K.ItemKNN(bg[~bg.userId.isin(fold_users)], split.config.pos_threshold)
        assert not set(knn.users) & fold_users
        meta[f] = {"matrix_users": int(len(knn.users)), "items": int(len(knn.items))}
        for uid, idx in rows[rows.fold == f].groupby("userId", sort=False).groups.items():
            sup, qry = support_query(bg[bg.userId == uid], int(uid), K.BUDGET, split.config, tcfg)
            assert np.array_equal(rows.loc[idx, "movieId"].to_numpy(), qry) and not set(sup) & set(qry)
            rows.loc[idx, "cf"] = knn.score(sup, qry)
            rows.loc[idx, "cand_known"] = knn.known(qry)
            rows.loc[idx, "hist_known_share"] = knn.known(sup).mean()
    assert rows["cf"].notna().all()
    return rows, meta


def scales(rows):
    lq_s, cf_s = float(np.std(rows["lq"].to_numpy(), ddof=0)), float(np.std(rows["cf"].to_numpy(), ddof=0))
    r, guarded = K.ratio(lq_s, cf_s)
    return {"lq_scale": lq_s, "cf_scale": cf_s, "ratio_lq_over_cf": r, "zero_variance_guard_triggered": guarded}


if __name__ == "__main__":
    movies, ratings, splits = X.load_all()
    assert X.background_identical(splits)
    store = CoefficientStore.load(X.ART / "coefficients.json",
                                  expected_fingerprint=data_fingerprint(movies, ratings, splits[0].config, TrainingConfig()))
    rows, meta = calibration_rows(movies, splits[0], store)
    sc = scales(rows)
    full = K.ItemKNN(splits[0].background_ratings, splits[0].config.pos_threshold)
    per_user = rows.groupby("userId")["cf"].apply(lambda s: bool((s > 0).any()))
    sc.update({"n_rows": int(len(rows)), "n_users": int(rows.userId.nunique()), "fold_matrices": meta,
               "rows_cf_positive_share": float((rows.cf > 0).mean()), "rows_candidate_known_share": float(rows.cand_known.mean()),
               "support_movies_known_share": float(rows.groupby("userId").hist_known_share.first().mean()),
               "users_with_some_cf_positive": int(per_user.sum()),
               "lq_mean": float(rows.lq.mean()), "cf_mean": float(rows.cf.mean()), "cf_max": float(rows.cf.max()),
               "inference_matrix": {"users": int(len(full.users)), "items": int(len(full.items)),
                                    "likes": int(full.n_likes.sum()),
                                    "items_with_50_neighbours": int((full.n_neighbours == 50).sum()),
                                    "items_with_no_positive_neighbour": int((full.n_neighbours == 0).sum()),
                                    "median_neighbours": float(np.median(full.n_neighbours))}})
    rows.to_csv(K.HERE / "outputs" / "calibration_rows.csv", index=False)
    (K.HERE / "outputs" / "scales.json").write_text(json.dumps(sc, indent=2))
    print(json.dumps(sc, indent=2))
