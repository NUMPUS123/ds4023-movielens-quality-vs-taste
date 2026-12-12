"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

learned_metric.py — 给 euclid 加可训练参数（"更机器学习"的尝试）。

目标：把距离度量本身变成可学习对象，联合 hybrid 的质量项，一起最优化
「用 background 用户的原始评分做回归」这个分数预测任务（leak-safe：
绝不碰 validation/test 的任何评分）。

两个模型
--------
A  learned_metric        每轴缩放 + 固定每用户中心
        score(x) = -sum_j w_j (x_j - mu_j)^2 + beta * mean_rating + bias
        mu = 该用户喜欢片质心（fit 时固定），w_j / beta / bias 用 background
        原始评分闭式最小二乘学出。数学上 = 每轴平方距离作为回归特征的线性模型。

B  learned_metric_center 每轴缩放 + 可训练全局中心（非个性化，诊断用）
        score(x) = -sum_j s_j^2 (x_j - mu_j)^2 + beta * mean_rating + bias
        mu(8) 全局可训练 + s(8) 每轴缩放 + beta + bias，Adam 梯度下降最小化
        background 原始评分的 MSE。s_j^2 >= 0 保证是"距离"。

对照：euclidean / hybrid(euclidean) / mean_rating。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import FEATURE_NAMES, load_movielens, make_split
from evaluate import roc_auc, summarize
from fit_hybrid import fit_hybrid as _fit_hybrid_coef, score_user as _score_hybrid

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
D = len(FEATURE_NAMES)
MEAN_IDX = FEATURE_NAMES.index("mean_rating")   # 7


# --------------------------------------------------------------------------
# 训练数据：background 用户原始评分 -> (X, y)
# --------------------------------------------------------------------------
def background_xy(split):
    """(X, y) = 所有 background 用户评分的 (8 维特征, 原始 rating)。"""
    feats = split.features
    bg = split.background_ratings
    valid = bg["movieId"].isin(feats.index).to_numpy()
    sub = bg[valid]
    X = feats.loc[sub["movieId"].to_numpy()].to_numpy(dtype=float)
    y = sub["rating"].to_numpy(dtype=float)
    return X, y


# --------------------------------------------------------------------------
# 模型 A：每轴缩放 + 固定每用户中心（闭式）
# --------------------------------------------------------------------------
def fit_metric(split, legacy: bool = False):
    """对 background 回归学 w(8)/beta/bias，返回 (w, beta, bias)。

    LEGACY / EXPLORATORY (in-sample): refuses to run unless legacy=True.
    Official: training.train_official(kind="learned_quadratic") +
    official_models.LearnedQuadraticModel (same scoring formula).
    """
    if not legacy:
        raise RuntimeError("fit_metric is a legacy in-sample trainer (centroid contains the scored positives; movie features contain the target rating). Use training.train_official for official coefficients, or pass legacy=True to reproduce the 11-18/11-19 exploration.")
    cfg = split.config
    feats = split.features
    X_full = feats.to_numpy()
    movie_index = {mid: i for i, mid in enumerate(feats.index)}
    cols = []
    ys = []
    for uid in split.background_users:
        grp = split.background_ratings[split.background_ratings["userId"] == uid]
        pos = grp[grp["rating"] >= cfg.pos_threshold]["movieId"].to_numpy()
        pos = [m for m in pos if m in movie_index]
        if len(pos) < 2:
            continue
        mu = X_full[[movie_index[m] for m in pos]].mean(axis=0)
        for _, r in grp.iterrows():
            mid = r["movieId"]
            if mid not in movie_index:
                continue
            x = X_full[movie_index[mid]]
            d2 = (x - mu) ** 2
            cols.append(np.concatenate([-d2, [x[MEAN_IDX], 1.0]]))
            ys.append(float(r["rating"]))
    Xr = np.array(cols)                             # (n, D + 2)
    y = np.array(ys)
    coef, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    w, beta, bias = coef[:D], coef[D], coef[D + 1]
    return w, beta, bias


def score_metric(split, uid, budget, w, beta, bias):
    u = split.users[uid]
    Xp = split.X(u.history(budget))
    Xt = split.X(u.test_movie_ids)
    mu = Xp.mean(axis=0)
    d2 = (Xt - mu) ** 2
    return -(d2 @ w) + beta * Xt[:, MEAN_IDX] + bias


# --------------------------------------------------------------------------
# 模型 B：每轴缩放 + 可训练全局中心（Adam）
# --------------------------------------------------------------------------
def _loss_grad(params, X, y):
    mu = params[:D]
    s = params[D:2 * D]
    beta = params[2 * D]
    bias = params[2 * D + 1]
    d = X - mu
    s2 = s * s
    dist2 = d * d
    score = -(dist2 @ s2) + beta * X[:, MEAN_IDX] + bias
    err = score - y
    n = err.shape[0]
    loss = float((err * err).mean())
    g_mu = (4.0 / n) * (s2 * (err[:, None] * d).sum(axis=0))
    g_s = (-4.0 / n) * (s * (err[:, None] * dist2).sum(axis=0))
    g_beta = (2.0 / n) * float((err * X[:, MEAN_IDX]).sum())
    g_bias = (2.0 / n) * float(err.sum())
    return loss, np.concatenate([g_mu, g_s, [g_beta], [g_bias]])


def adam(grad_fn, x0, steps=4000, lr=0.05, betas=(0.9, 0.999), eps=1e-8):
    x = np.array(x0, dtype=float)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, steps + 1):
        loss, g = grad_fn(x)
        m = betas[0] * m + (1 - betas[0]) * g
        v = betas[1] * v + (1 - betas[1]) * g * g
        mh = m / (1 - betas[0] ** t)
        vh = v / (1 - betas[1] ** t)
        x = x - lr * mh / (np.sqrt(vh) + eps)
        if t % 1000 == 0:
            print(f"    [adam] step {t:5d}  mse={loss:.6f}")
    return x, loss


def fit_metric_center(split, steps=4000, lr=0.05):
    X, y = background_xy(split)
    mu0 = X.mean(axis=0)
    x0 = np.concatenate([mu0, np.ones(D), [0.33], [3.5]])
    grad_fn = lambda p: _loss_grad(p, X, y)
    params, loss = adam(grad_fn, x0, steps=steps, lr=lr)
    mu = params[:D]
    s = params[D:2 * D]
    beta = params[2 * D]
    bias = params[2 * D + 1]
    return mu, s, beta, bias, loss


def score_metric_center(split, uid, budget, mu, s, beta, bias):
    u = split.users[uid]
    Xt = split.X(u.test_movie_ids)
    d2 = (Xt - mu) ** 2
    return -(d2 @ (s * s)) + beta * Xt[:, MEAN_IDX] + bias


# --------------------------------------------------------------------------
# 对照
# --------------------------------------------------------------------------
def score_euclidean(split, uid, budget):
    u = split.users[uid]
    Xp = split.X(u.history(budget))
    Xt = split.X(u.test_movie_ids)
    return -np.sum((Xt - Xp.mean(axis=0)) ** 2, axis=1)


def score_mean(split, uid, budget):
    u = split.users[uid]
    return split.X(u.test_movie_ids)[:, MEAN_IDX]


# --------------------------------------------------------------------------
def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    # hybrid 对照（与 fit_hybrid 完全一致）
    coef_hyb, _ = _fit_hybrid_coef(splits[0], "euclidean", legacy=True)
    ah, bh, bh0 = coef_hyb
    print(f"[hybrid euclidean] alpha={ah:+.4f} beta={bh:+.4f} bias={bh0:+.4f}\n")

    # 模型 A：每轴缩放 + 固定中心（闭式）
    w, beta, bias = fit_metric(splits[0], legacy=True)
    print("[model A  learned_metric] 每轴权重 w_j（越大=该轴离质心越远越扣分）:")
    for name, wj in sorted(zip(FEATURE_NAMES, w), key=lambda t: -t[1]):
        print(f"    {name:30s} {wj:+.4f}")
    print(f"    {'quality(beta)':30s} {beta:+.4f}    bias {bias:+.4f}\n")

    # 模型 B：每轴缩放 + 可训练全局中心（Adam）
    print("[model B  learned_metric_center] Adam 训练（全局中心，非个性化）:")
    mu, s, beta2, bias2, loss = fit_metric_center(splits[0])
    print("    每轴缩放 s_j^2 与中心 mu_j:")
    for name, sj, muj in sorted(zip(FEATURE_NAMES, s, mu), key=lambda t: -(t[1] ** 2)):
        print(f"    {name:30s} s^2={sj**2:.4f}   mu={muj:+.4f}")
    print(f"    {'quality(beta)':30s} {beta2:+.4f}    bias {bias2:+.4f}\n")

    # 评估：50 matched 验证用户 × 3 seeds × 3 budgets
    rows = []
    for sd in SEEDS:
        split = splits[sd]
        users = split.matched_users(role="validation")
        for b in BUDGETS:
            for uid in users:
                u = split.users[uid]
                labels = u.test_labels
                rows.append(dict(seed=sd, userId=uid, budget=b, label="euclidean",
                                 auc=roc_auc(labels, score_euclidean(split, uid, b))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="hybrid",
                                 auc=roc_auc(labels, _score_hybrid(split, uid, b, coef_hyb, "euclidean"))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="learned_metric",
                                 auc=roc_auc(labels, score_metric(split, uid, b, w, beta, bias))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="learned_metric_center",
                                 auc=roc_auc(labels, score_metric_center(split, uid, b, mu, s, beta2, bias2))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="mean_rating",
                                 auc=roc_auc(labels, score_mean(split, uid, b))))

    df = pd.DataFrame(rows)
    summ = summarize(df)
    print(f"matched validation users: {df['userId'].nunique()}\n")
    for b in BUDGETS:
        sub = summ[summ["budget"] == b].sort_values("mean", ascending=False)
        print(f"=== L{b} ===")
        print(sub[["label", "mean", "median"]].to_string(index=False,
              formatters={"mean": "{:.4f}".format, "median": "{:.4f}".format}))


if __name__ == "__main__":
    main()
