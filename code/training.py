"""Member 2 (Part 2) - the ONE official trainer for global coefficients.

Every supervised model used in E1/E2 gets its coefficients from
``train_official`` (or from a coefficient file it wrote, checked against a
data fingerprint). Legacy trainers (hybrid_models.learn_coefficients,
fit_hybrid.fit_hybrid, learned_metric.fit_metric) are exploratory only and
refuse to run unless called with ``legacy=True``.

Objective (unchanged from the original exploratory models): ordinary least
squares on the RAW rating (0.5-5.0) of Query rows built by
background_training.build_supervision. Evaluation is binary per-user
ROC-AUC (>= 4 vs <= 2), so the objective and the metric differ; see
MODEL_TRAINING_PROTOCOL.md.

Design matrices (one row per background Query movie):
    hybrid             [ sum_{j in dims} d2_j ,  q , 1 ]        -> (alpha, beta, bias)
    learned_quadratic  [ -d2_j for j in dims ,  q , 1 ]         -> (w_dims..., beta, bias)
with d2_j = (x_j - mu_j)^2, mu = Support centroid, q = movie mean-rating feature.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from background_training import (D2_COLS, TrainingConfig, build_supervision,
                                 oof_feature_sets)

DISTANCE_DIMS = {
    "full8": tuple(range(8)),       # 5 genre groups, year, popularity, mean_rating
    "content7": tuple(range(7)),    # full8 without mean_rating
    "content6": tuple(range(6)),    # 5 genre groups + year
}
KINDS = ("hybrid", "learned_quadratic")


def data_fingerprint(movies: pd.DataFrame, ratings: pd.DataFrame, data_cfg, tcfg) -> str:
    """sha256 over the ratings, the movie list and both configs (first 16 hex)."""
    h = hashlib.sha256()
    r = ratings[["userId", "movieId", "rating"]].sort_values(["userId", "movieId"])
    h.update(np.ascontiguousarray(r.to_numpy(dtype=float)).tobytes())
    h.update(np.ascontiguousarray(np.sort(movies["movieId"].to_numpy())).tobytes())
    h.update(json.dumps(asdict(data_cfg), sort_keys=True, default=list).encode())
    h.update(json.dumps(tcfg.as_dict(), sort_keys=True, default=list).encode())
    return h.hexdigest()[:16]


def design_matrix(rows: pd.DataFrame, kind: str, distance: str) -> np.ndarray:
    dims = DISTANCE_DIMS[distance]
    D2 = rows[[D2_COLS[j] for j in dims]].to_numpy()
    q = rows["q"].to_numpy()[:, None]
    one = np.ones((len(rows), 1))
    if kind == "hybrid":
        return np.hstack([D2.sum(axis=1, keepdims=True), q, one])
    if kind == "learned_quadratic":
        return np.hstack([-D2, q, one])
    raise ValueError(f"kind must be one of {KINDS}")


def _nnls(A: np.ndarray, b: np.ndarray, iters: int = 500) -> np.ndarray:
    """Lawson-Hanson non-negative least squares (small problems)."""
    n = A.shape[1]
    x, P = np.zeros(n), np.zeros(n, bool)
    w = A.T @ (b - A @ x)
    for _ in range(iters):
        if P.all() or np.max(w[~P], initial=-np.inf) <= 1e-12:
            break
        j = np.argmax(np.where(P, -np.inf, w))
        P[j] = True
        while True:
            z = np.zeros(n)
            z[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if np.all(z[P] > 0):
                x = z
                break
            neg = P & (z <= 0)
            alpha = np.min(x[neg] / (x[neg] - z[neg]))
            x = x + alpha * (z - x)
            P &= x > 1e-12
        w = A.T @ (b - A @ x)
    return x


def fit_coefficients(rows: pd.DataFrame, kind: str, distance: str, ridge: float = 0.0,
                     nonneg: bool = False) -> np.ndarray:
    """OLS (optionally ridge on all but the intercept) on the raw rating.

    nonneg=True (learned_quadratic only) constrains the per-feature weights
    w_j >= 0 so that sum_j w_j d2_j is a weighted squared distance; beta and
    bias stay free (handled by partialling them out, Frisch-Waugh-Lovell).
    """
    X = design_matrix(rows, kind, distance)
    y = rows["rating"].to_numpy(dtype=float)
    p = X.shape[1]
    if nonneg:
        if kind != "learned_quadratic":
            raise ValueError("nonneg applies to learned_quadratic only")
        # learned_quadratic columns are -d2 (weights w multiply -d2); w >= 0 directly
        W, F = X[:, :-2], X[:, -2:]                       # constrained / free columns
        Pf = F @ np.linalg.pinv(F)                        # projector onto free columns
        Wr, yr = W - Pf @ W, y - Pf @ y
        w = _nnls(Wr, yr)
        free = np.linalg.lstsq(F, y - W @ w, rcond=None)[0]
        return np.concatenate([w, free])
    pen = ridge * np.eye(p)
    pen[-1, -1] = 0.0                                     # never penalise the intercept
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


@dataclass
class TrainedCoefficients:
    kind: str
    distance: str
    budget: int
    coef: list
    ridge: float = 0.0
    nonneg: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return coef_key(self.kind, self.distance, self.budget, self.ridge, self.nonneg)


def coef_key(kind, distance, budget, ridge=0.0, nonneg=False) -> str:
    return f"{kind}|{distance}|B{budget}|ridge={ridge:g}|nonneg={bool(nonneg)}"


class CoefficientStore:
    """All trained coefficients of one training run + provenance."""

    def __init__(self, entries: dict, fingerprint: str, training_config: dict, logs: dict):
        self.entries, self.fingerprint = entries, fingerprint
        self.training_config, self.logs = training_config, logs

    def get(self, kind, distance, budget, ridge=0.0, nonneg=False) -> TrainedCoefficients:
        k = coef_key(kind, distance, budget, ridge, nonneg)
        if k not in self.entries:
            raise KeyError(f"no trained coefficients for {k}; train them with train_official")
        return self.entries[k]

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "fingerprint": self.fingerprint, "training_config": self.training_config,
            "logs": self.logs, "entries": {k: asdict(v) for k, v in self.entries.items()}},
            indent=2, default=list))

    @classmethod
    def load(cls, path, expected_fingerprint: str | None = None) -> "CoefficientStore":
        d = json.loads(Path(path).read_text())
        if expected_fingerprint is not None and d["fingerprint"] != expected_fingerprint:
            raise ValueError(f"coefficient file {path} was trained on different data/config "
                             f"({d['fingerprint']} != {expected_fingerprint}); retrain")
        entries = {k: TrainedCoefficients(**v) for k, v in d["entries"].items()}
        return cls(entries, d["fingerprint"], d["training_config"], d["logs"])


DEFAULT_SPECS = (
    ("hybrid", "full8", 0.0, False),
    ("hybrid", "content6", 0.0, False),
    ("hybrid", "content7", 0.0, False),
    ("learned_quadratic", "full8", 0.0, False),
    ("learned_quadratic", "full8", 0.0, True),
    ("learned_quadratic", "content6", 0.0, False),
)


def train_official(movies, ratings, split, tcfg: TrainingConfig = TrainingConfig(),
                   specs=DEFAULT_SPECS, budgets=None) -> CoefficientStore:
    """Train every (kind, distance, ridge, nonneg) in ``specs`` separately per budget.

    Reads only split.background_users / split.background_ratings.
    """
    budgets = tuple(budgets or tcfg.budgets)
    oof = oof_feature_sets(movies, split, tcfg)
    entries, logs = {}, {}
    for b in budgets:
        rows, log = build_supervision(movies, split, b, tcfg, oof=oof)
        logs[f"B{b}"] = log
        for kind, dist, ridge, nonneg in specs:
            c = fit_coefficients(rows, kind, dist, ridge=ridge, nonneg=nonneg)
            pred = design_matrix(rows, kind, dist) @ c
            meta = {"n_rows": log["rows"], "n_users": log["eligible_users"],
                    "n_query_pos": log["query_positive_rows"], "n_query_neg": log["query_negative_rows"],
                    "train_rmse": float(np.sqrt(np.mean((rows["rating"].to_numpy() - pred) ** 2)))}
            tc = TrainedCoefficients(kind, dist, b, [float(v) for v in c], ridge, nonneg, meta)
            entries[tc.key] = tc
    fp = data_fingerprint(movies, ratings, split.config, tcfg)
    return CoefficientStore(entries, fp, tcfg.as_dict(), logs)
