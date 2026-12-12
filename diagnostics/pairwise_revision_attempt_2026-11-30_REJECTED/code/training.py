"""Member 2 (Part 2) - the ONE official trainer for global coefficients.

Every supervised model used in E1/E2 gets its coefficients from
``train_official`` (or from a coefficient file it wrote, checked against a
data fingerprint). Legacy trainers (hybrid_models.learn_coefficients,
fit_hybrid.fit_hybrid, learned_metric.fit_metric) are exploratory only and
refuse to run unless called with ``legacy=True``.

Official objective (pairwise revision, 2026-11-30; docs/pairwise_revision_design.md):
user-balanced pairwise logistic loss. For every eligible background user, each
liked Query movie is paired with each disliked Query movie of the SAME user
(Query rows from background_training.build_supervision, unchanged):

    L(theta) = mean_users [ mean_pairs log(1 + exp(-theta . (z_pos - z_neg))) ] + lam * ||theta||^2

theta are the learned parameters without the intercept, which cancels within a
pair and is exported as b = 0. The scores are ranking scores, not calibrated
probabilities or star-rating predictions.

The original objective, ordinary least squares on the raw rating
(``fit_coefficients``, objective="ols"), is kept unchanged for reproducing
the original study; it is no longer the default.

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
OBJ_OLS = "ols_raw_rating"
OBJ_PAIRWISE = "pairwise_logistic_user_balanced"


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


# ---------------- pairwise ranking objective (official since the 2026-11-30 revision) ----------------

def pair_data(rows: pd.DataFrame, kind: str, distance: str):
    """Within-user pair differences and their weights.

    Returns (D, wts, info): D[k] = z_pos - z_neg for one (liked, disliked) Query pair
    of ONE user (z = design row without the intercept column), wts[k] =
    1 / (n_users * n_pos_u * n_neg_u), so every user's pairs sum to 1 / n_users.
    Users without a liked or a disliked Query movie contribute no pair (the
    eligibility rule of build_supervision guarantees both).
    """
    Z = design_matrix(rows, kind, distance)[:, :-1]            # drop the intercept column
    lab = rows["label"].to_numpy()
    uid = rows["userId"].to_numpy()
    users = pd.unique(uid)
    blocks, weights, owners = [], [], []
    n_users = 0
    for u in users:
        m = uid == u
        P, N = Z[m & (lab == 1)], Z[m & (lab == 0)]
        if len(P) == 0 or len(N) == 0:
            continue
        n_users += 1
        blocks.append((P[:, None, :] - N[None, :, :]).reshape(-1, Z.shape[1]))
        weights.append(np.full(len(P) * len(N), 1.0 / (len(P) * len(N))))
        owners.append(np.full(len(P) * len(N), u))
    D = np.vstack(blocks)
    wts = np.concatenate(weights) / n_users
    return D, wts, {"n_users": n_users, "n_pairs": int(len(D)), "pair_user": np.concatenate(owners)}


def _softplus(t):
    return np.logaddexp(0.0, t)                                 # log(1 + exp(t)), stable


def pairwise_objective(theta, D, wts, lam):
    """Loss, gradient and Hessian of the user-balanced pairwise logistic objective."""
    m = D @ theta                                               # margins
    loss = float(wts @ _softplus(-m)) + lam * float(theta @ theta)
    s_neg = np.exp(-_softplus(m))                               # sigmoid(-m), stable
    grad = -(D.T @ (wts * s_neg)) + 2.0 * lam * theta
    curv = np.exp(-_softplus(m) - _softplus(-m))                # sigmoid(m) * sigmoid(-m)
    hess = (D * (wts * curv)[:, None]).T @ D + 2.0 * lam * np.eye(len(theta))
    return loss, grad, hess


def _newton(D, wts, lam, theta0, tol=1e-9, max_iter=100):
    """Damped Newton. Armijo backtracking (c = 1e-4) while the predicted decrease is resolvable;
    once it falls below the floating-point resolution of the loss (dec <= 1e-14 (1 + |L|)), the full
    Newton step is taken, because the Armijo test can no longer be evaluated (design amendment 1)."""
    theta = np.asarray(theta0, dtype=float).copy()
    loss, g, H = pairwise_objective(theta, D, wts, lam)
    losses, it, full_steps = [loss], 0, 0
    while np.linalg.norm(g) > tol and it < max_iter:
        step = np.linalg.solve(H, g)
        t, dec = 1.0, float(g @ step)
        if dec <= 1e-14 * (1.0 + abs(loss)):                    # quadratic region, below loss resolution
            new, full_steps = theta - step, full_steps + 1
        else:
            while True:                                         # Armijo backtracking
                new = theta - t * step
                nl = pairwise_objective(new, D, wts, lam)[0]
                if nl <= loss - 1e-4 * t * dec or t < 1e-12:
                    break
                t *= 0.5
            if nl > loss:                                       # no further decrease possible
                break
        theta = new
        loss, g, H = pairwise_objective(theta, D, wts, lam)
        losses.append(loss)
        it += 1
    gn = float(np.linalg.norm(g))
    tol_l = 1e-14 * (1.0 + abs(losses[0]))                      # rounding-level changes are not increases
    return theta, {"iterations": it, "grad_norm": gn, "loss": loss, "converged": gn <= tol,
                   "monotone": bool(np.all(np.diff(losses) <= tol_l)), "full_newton_steps": full_steps}


def fit_pairwise(rows: pd.DataFrame, kind: str, distance: str, lam: float, tol: float = 1e-9,
                 max_iter: int = 100):
    """Fit (alpha, beta) or (w, beta) with the user-balanced pairwise logistic loss.

    Returns (coef, info); coef has the original layout with the intercept set to 0.
    Raises if lam <= 0 (no guaranteed finite minimiser) or if Newton does not converge,
    or if a second start does not reach the same solution.
    """
    if not lam > 0:
        raise ValueError("pairwise training needs lam > 0 (lam = 0 has no guaranteed finite minimiser)")
    D, wts, pinfo = pair_data(rows, kind, distance)
    k = D.shape[1]
    theta, info = _newton(D, wts, lam, np.zeros(k), tol, max_iter)
    theta2, info2 = _newton(D, wts, lam, np.full(k, 0.5), tol, max_iter)
    if not (info["converged"] and info2["converged"]):
        raise RuntimeError(f"pairwise Newton did not converge ({kind} {distance} lam={lam}): {info}, {info2}")
    diff = float(np.max(np.abs(theta - theta2)))
    if diff > 1e-6:
        raise RuntimeError(f"two starts disagree by {diff:.2e} ({kind} {distance} lam={lam})")
    m = D @ theta                                               # training pair accuracy, user-balanced
    acc = float(wts @ ((m > 0) + 0.5 * (m == 0)))
    info.update({"second_start_max_abs_diff": diff, "n_pairs": pinfo["n_pairs"],
                 "n_pair_users": pinfo["n_users"], "train_pair_auc": acc})
    return np.concatenate([theta, [0.0]]), info


@dataclass
class TrainedCoefficients:
    kind: str
    distance: str
    budget: int
    coef: list
    ridge: float = 0.0          # L2 penalty: OLS ridge (original) or pairwise lambda (revision)
    nonneg: bool = False
    meta: dict = field(default_factory=dict)
    objective: str = OBJ_OLS    # files written before the revision have no field -> OLS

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

    @property
    def objective(self) -> str:
        objs = {v.objective for v in self.entries.values()}
        if len(objs) != 1:
            raise ValueError(f"coefficient store mixes objectives: {sorted(objs)}")
        return objs.pop()

    def get(self, kind, distance, budget, ridge=None, nonneg=False) -> TrainedCoefficients:
        """ridge=None: the store must hold exactly one penalty for (kind, distance, budget, nonneg)."""
        if ridge is None:
            hits = [v for v in self.entries.values() if (v.kind, v.distance, v.budget, v.nonneg)
                    == (kind, distance, budget, bool(nonneg))]
            if len(hits) != 1:
                raise KeyError(f"{len(hits)} trained penalties for {kind}|{distance}|B{budget}; pass ridge=")
            return hits[0]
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
    def load(cls, path, expected_fingerprint: str | None = None,
             expected_objective: str | None = None) -> "CoefficientStore":
        d = json.loads(Path(path).read_text())
        if expected_fingerprint is not None and d["fingerprint"] != expected_fingerprint:
            raise ValueError(f"coefficient file {path} was trained on different data/config "
                             f"({d['fingerprint']} != {expected_fingerprint}); retrain")
        entries = {k: TrainedCoefficients(**v) for k, v in d["entries"].items()}
        store = cls(entries, d["fingerprint"], d["training_config"], d["logs"])
        if expected_objective is not None and store.objective != expected_objective:
            raise ValueError(f"coefficient file {path} has objective {store.objective}, "
                             f"expected {expected_objective}")
        return store


# (kind, distance, penalty, nonneg). Pairwise defaults; the experiments pass their own specs.
DEFAULT_SPECS = (
    ("hybrid", "full8", 0.001, False),
    ("hybrid", "content6", 0.001, False),
    ("hybrid", "content7", 0.001, False),
    ("learned_quadratic", "full8", 0.001, False),
    ("learned_quadratic", "content6", 0.001, False),
)


def train_official(movies, ratings, split, tcfg: TrainingConfig = TrainingConfig(),
                   specs=DEFAULT_SPECS, budgets=None, objective: str = OBJ_PAIRWISE) -> CoefficientStore:
    """Train every (kind, distance, penalty, nonneg) in ``specs`` separately per budget.

    Reads only split.background_users / split.background_ratings.
    objective=OBJ_PAIRWISE (official): user-balanced pairwise logistic loss, penalty = lambda > 0,
    no sign constraint. objective=OBJ_OLS reproduces the original raw-rating least squares.
    """
    if objective not in (OBJ_PAIRWISE, OBJ_OLS):
        raise ValueError(f"unknown objective {objective!r}")
    budgets = tuple(budgets or tcfg.budgets)
    oof = oof_feature_sets(movies, split, tcfg)
    entries, logs = {}, {}
    for b in budgets:
        rows, log = build_supervision(movies, split, b, tcfg, oof=oof)
        logs[f"B{b}"] = log
        for kind, dist, ridge, nonneg in specs:
            meta = {"n_rows": log["rows"], "n_users": log["eligible_users"],
                    "n_query_pos": log["query_positive_rows"], "n_query_neg": log["query_negative_rows"]}
            if objective == OBJ_PAIRWISE:
                if nonneg:
                    raise ValueError("the pairwise revision has no sign-constrained variant")
                c, info = fit_pairwise(rows, kind, dist, lam=ridge)
                meta.update(info)
            else:
                c = fit_coefficients(rows, kind, dist, ridge=ridge, nonneg=nonneg)
                pred = design_matrix(rows, kind, dist) @ c
                meta["train_rmse"] = float(np.sqrt(np.mean((rows["rating"].to_numpy() - pred) ** 2)))
            tc = TrainedCoefficients(kind, dist, b, [float(v) for v in c], ridge, nonneg, meta, objective)
            entries[tc.key] = tc
    fp = data_fingerprint(movies, ratings, split.config, tcfg)
    return CoefficientStore(entries, fp, tcfg.as_dict(), logs)
