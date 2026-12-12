"""Background cross-fitted supervision + official trainer for the fine feature space.

Same protocol as background_training.py / training.py (imported, unchanged): the same user folds,
the same Support/Query function, the same row rule, objective, ridge and NNLS. Only the feature
columns are named instead of fixed to 8.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import fine_features as ff
from background_training import TrainingConfig, background_folds, support_query
from training import (CoefficientStore, TrainedCoefficients, _nnls, coef_key, data_fingerprint)

KINDS = ("hybrid", "learned_quadratic")


def d2_col(name):
    return f"d2_{name}"


def oof_fine_feature_sets(movies, split, space, tcfg=TrainingConfig()):
    folds = background_folds(split, tcfg)
    bg = split.background_ratings
    out = {}
    for f in range(tcfg.n_folds):
        fold_users = {u for u, k in folds.items() if k == f}
        stat = bg[~bg["userId"].isin(fold_users)]
        feats, raw, scaler = ff.build_fine_features(movies, stat, split.config, space)
        out[f] = {"features": feats, "scaler": scaler, "n_ratings": int(len(stat)),
                  "covered": set(stat["movieId"].unique()), "users": sorted(fold_users)}
    return out


def build_fine_supervision(movies, split, budget, space, tcfg=TrainingConfig(), oof=None):
    """One row per (background user, Query movie); columns d2_<feature>, q, rating, label."""
    cfg = split.config
    oof = oof if oof is not None else oof_fine_feature_sets(movies, split, space, tcfg)
    folds = background_folds(split, tcfg)
    qi = space.quality_index
    frames, n_excl = [], 0
    for uid, grp in split.background_ratings.groupby("userId"):
        uid = int(uid)
        sq = support_query(grp, uid, budget, cfg, tcfg)
        if sq is None:
            n_excl += 1
            continue
        sup, qry = sq
        f = folds[uid]
        F = oof[f]["features"]
        mu = F.loc[sup].to_numpy().mean(axis=0)
        Xq = F.loc[qry].to_numpy()
        r = grp.set_index("movieId").loc[qry, "rating"].to_numpy(dtype=float)
        df = pd.DataFrame((Xq - mu) ** 2, columns=[d2_col(n) for n in space.names])
        df.insert(0, "userId", uid)
        df.insert(1, "fold", f)
        df.insert(2, "movieId", qry)
        df.insert(3, "rating", r)
        df.insert(4, "label", (r >= cfg.pos_threshold).astype(int))
        df.insert(5, "q", Xq[:, qi])
        df.insert(6, "covered", np.isin(qry, list(oof[f]["covered"])))
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    log = {"budget": budget, "eligible_users": int(rows["userId"].nunique()), "excluded_users": n_excl,
           "rows": int(len(rows)), "query_positive_rows": int(rows["label"].sum()),
           "query_negative_rows": int((1 - rows["label"]).sum()),
           "rows_on_movies_without_oof_rating": round(float(1 - rows["covered"].mean()), 4)}
    return rows, log


def design_matrix(rows, kind, set_name, space):
    D2 = rows[[d2_col(n) for n in space.sets[set_name]]].to_numpy()
    q = rows["q"].to_numpy()[:, None]
    one = np.ones((len(rows), 1))
    if kind == "hybrid":
        return np.hstack([D2.sum(axis=1, keepdims=True), q, one])
    if kind == "learned_quadratic":
        return np.hstack([-D2, q, one])
    raise ValueError(kind)


def fit_coefficients(rows, kind, set_name, space, ridge=0.0, nonneg=False):
    """Identical objective to training.fit_coefficients (OLS / ridge without intercept / NNLS w >= 0)."""
    X = design_matrix(rows, kind, set_name, space)
    y = rows["rating"].to_numpy(dtype=float)
    p = X.shape[1]
    if nonneg:
        if kind != "learned_quadratic":
            raise ValueError("nonneg applies to learned_quadratic only")
        W, F = X[:, :-2], X[:, -2:]
        Pf = F @ np.linalg.pinv(F)
        w = _nnls(W - Pf @ W, y - Pf @ y)
        free = np.linalg.lstsq(F, y - W @ w, rcond=None)[0]
        return np.concatenate([w, free])
    pen = ridge * np.eye(p)
    pen[-1, -1] = 0.0
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


RIDGE_GRID = (0.0, 10.0, 100.0, 1000.0)            # original grid (experiments.RIDGE_GRID)
SETS = ("all", "genres_year_pop", "genres_year")
SPECS = ([("hybrid", s, 0.0, False) for s in SETS]
         + [("learned_quadratic", "all", r, False) for r in RIDGE_GRID]
         + [("learned_quadratic", "all", 0.0, True), ("learned_quadratic", "genres_year", 0.0, False)])


def fine_fingerprint(movies, ratings, cfg, tcfg, space):
    return f"{data_fingerprint(movies, ratings, cfg, tcfg)}-{space.fingerprint()}"


def train_fine(movies, ratings, split, space, tcfg=TrainingConfig(), specs=SPECS, budgets=(10, 20, 40)):
    oof = oof_fine_feature_sets(movies, split, space, tcfg)
    entries, logs = {}, {}
    for b in budgets:
        rows, log = build_fine_supervision(movies, split, b, space, tcfg, oof=oof)
        logs[f"B{b}"] = log
        for kind, s, ridge, nonneg in specs:
            c = fit_coefficients(rows, kind, s, space, ridge=ridge, nonneg=nonneg)
            pred = design_matrix(rows, kind, s, space) @ c
            meta = {"n_rows": log["rows"], "n_users": log["eligible_users"],
                    "train_rmse": float(np.sqrt(np.mean((rows["rating"].to_numpy() - pred) ** 2))),
                    "feature_names": list(space.sets[s])}
            tc = TrainedCoefficients(kind, s, b, [float(v) for v in c], ridge, nonneg, meta)
            entries[tc.key] = tc
    fp = fine_fingerprint(movies, ratings, split.config, tcfg, space)
    return CoefficientStore(entries, fp, {**tcfg.as_dict(), "feature_space": list(space.names)}, logs)
