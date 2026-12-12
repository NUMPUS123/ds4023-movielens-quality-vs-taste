"""User-balanced weighted OLS (diagnostic). Imports the final project's modules read-only.

Row weight for background user u at budget B:  s_i = N / (U * n_u)
(N Query rows, U eligible background users, n_u Query rows of u).
Weighted ridge least squares on the raw rating, intercept never penalised:
    (X' S X + lam * P) theta = X' S r
Run every script in this folder with ``python -B`` (no bytecode in the original folder).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
sys.path.insert(0, str(FINAL))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from background_training import TrainingConfig, build_supervision, oof_feature_sets  # noqa: E402
from training import CoefficientStore, TrainedCoefficients, data_fingerprint, design_matrix  # noqa: E402

BUDGET = 20
LQ_GRID = (0.0, 10.0, 100.0, 1000.0)
SPECS = [("hybrid", "full8", 0.0)] + [("learned_quadratic", "full8", r) for r in LQ_GRID]


def user_balanced_weights(rows: pd.DataFrame) -> np.ndarray:
    n_u = rows.groupby("userId")["userId"].transform("size").to_numpy(dtype=float)
    N, U = float(len(rows)), rows["userId"].nunique()
    return N / (U * n_u)


def fit_weighted(rows: pd.DataFrame, kind: str, distance: str, ridge: float, weights: np.ndarray) -> np.ndarray:
    X = design_matrix(rows, kind, distance)
    y = rows["rating"].to_numpy(dtype=float)
    pen = ridge * np.eye(X.shape[1])
    pen[-1, -1] = 0.0                                     # never penalise the intercept
    # rows scaled by sqrt(s): Xw'Xw = X'SX and Xw'yw = X'Sy; with s = 1 this is the original
    # computation path (training.fit_coefficients) bit for bit
    sw = np.sqrt(weights)
    Xw, yw = X * sw[:, None], y * sw
    return np.linalg.solve(Xw.T @ Xw + pen, Xw.T @ yw)


def supervision_rows(movies, split, budget=BUDGET, tcfg=TrainingConfig()):
    oof = oof_feature_sets(movies, split, tcfg)
    return build_supervision(movies, split, budget, tcfg, oof=oof)


def train_store(movies, ratings, split, uniform: bool = False, specs=SPECS, budget=BUDGET):
    """CoefficientStore (original layout and keys) with user-balanced (or uniform) weights."""
    tcfg = TrainingConfig()
    rows, log = supervision_rows(movies, split, budget, tcfg)
    w = np.ones(len(rows)) if uniform else user_balanced_weights(rows)
    entries = {}
    for kind, dist, ridge in specs:
        c = fit_weighted(rows, kind, dist, ridge, w)
        pred = design_matrix(rows, kind, dist) @ c
        meta = {"n_rows": log["rows"], "n_users": log["eligible_users"], "weights": "uniform" if uniform else
                "user_balanced N/(U n_u)", "total_weight": float(w.sum()),
                "weighted_train_rmse": float(np.sqrt(np.average((rows["rating"].to_numpy() - pred) ** 2, weights=w)))}
        tc = TrainedCoefficients(kind, dist, budget, [float(v) for v in c], ridge, False, meta)
        entries[tc.key] = tc
    fp = data_fingerprint(movies, ratings, split.config, tcfg)
    return CoefficientStore(entries, fp, tcfg.as_dict(), {f"B{budget}": log}), rows, w
