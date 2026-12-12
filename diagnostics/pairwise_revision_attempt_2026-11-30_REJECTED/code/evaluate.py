"""Shared evaluation utilities: ROC-AUC, per-user evaluation, paired comparison.

Statistical unit = the USER. Seeds re-split the same users, so rows from
different seeds of one user are not independent. ``paired_user_comparison``
therefore averages seeds within each user first and computes uncertainty
across users only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

# two-sided 97.5% Student-t quantiles for small df (beyond 120 -> normal 1.96)
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
         40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984, 120: 1.980}


def _t975(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df > 120:
        return 1.96
    k = max(k for k in _T975 if k <= df)   # nearest tabulated df at or below: conservative
    return _T975[k]


def roc_auc(y_true, scores) -> float:
    """ROC-AUC via the Mann-Whitney U statistic; ties count as 0.5.

    Returns NaN if only one class is present.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate_users(split, model_factory, users, budget=None, label=None) -> pd.DataFrame:
    """Fit a fresh model per user and return a per-user AUC table.

    model_factory: zero-argument callable returning an unfitted model,
    e.g. ``lambda: make_model("euclidean")``.
    label: optional run name (defaults to the model's config string).
    Every row records seed, user, role, budget, model and its full config.
    """
    rows = []
    for uid in users:
        u = split.users[uid]
        model = model_factory().fit(split.X(u.history(budget)))
        auc = roc_auc(u.test_labels, model.score(split.X(u.test_movie_ids)))
        cfg = json.dumps(model.config(), sort_keys=True)
        rows.append({"seed": split.seed, "userId": uid, "role": u.role,
                     "budget": budget, "model": model.name, "config": cfg,
                     "label": label or cfg, "auc": auc,
                     "n_test_pos": int(u.test_labels.sum()),
                     "n_test_neg": int((1 - u.test_labels).sum())})
    return pd.DataFrame(rows)


def user_level(results: pd.DataFrame, by=("label", "budget")) -> pd.DataFrame:
    """Average AUC over seeds within each user -> one row per (user, *by)."""
    by = list(by)
    return (results.groupby(by + ["userId"], dropna=False)["auc"]
                   .agg(auc="mean", n_seeds="count").reset_index())


def summarize(results: pd.DataFrame, by=("label", "budget")) -> pd.DataFrame:
    """Per configuration: user-level mean, median, SD, SE and user count."""
    ul = user_level(results, by)
    g = ul.groupby(list(by), dropna=False)["auc"]
    out = g.agg(mean="mean", median="median", sd="std", n_users="count").reset_index()
    out["se"] = out["sd"] / np.sqrt(out["n_users"])
    return out


def paired_user_comparison(results: pd.DataFrame, a: str, b: str, budget=None,
                           n_boot: int = 10_000, seed: int = 0) -> dict:
    """Compare label ``a`` against label ``b`` on the same users.

    1. average seeds within each user (per label);
    2. difference d_u = AUC_a(u) - AUC_b(u) on users present in both;
    3. mean, SD, SE, 95% t-interval and 95% percentile bootstrap over users,
       and the number of users where a > b, a < b.
    No p-values: with many configurations compared, intervals are descriptive.
    """
    r = results if budget is None else results[results["budget"] == budget]
    ul = user_level(r, ("label",)).pivot(index="userId", columns="label", values="auc")
    d = (ul[a] - ul[b]).dropna().to_numpy()
    n = len(d)
    if n == 0:
        return {"a": a, "b": b, "budget": budget, "n_users": 0}
    mean, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = _t975(n - 1)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"a": a, "b": b, "budget": budget, "n_users": n, "mean_diff": mean, "sd": sd,
            "se": se, "ci_t": (mean - t * se, mean + t * se), "ci_boot": (float(lo), float(hi)),
            "a_better": int((d > 0).sum()), "b_better": int((d < 0).sum()), "ties": int((d == 0).sum())}
