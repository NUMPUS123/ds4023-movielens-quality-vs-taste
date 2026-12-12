"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

collaborative_cf.py — 把"电影被谁喜欢"做成协同特征，复用现有 pipeline 估计用户喜好。

用户的想法 = item-item 协同过滤。每部电影用一个"谁喜欢它"(background 用户)的
向量表示，用户画像 = 他喜欢电影的向量均值，候选电影打分 = 向量相似度。

四个变体（全部 leak-safe：协同矩阵只用 background 用户构造）：
  1. binary_cosine    电影特征 = 单位化的"谁打>=4分"0/1 向量，评分=余弦
  2. binary_dot       同上但原始点积（不过度惩罚热门）
  3. rating_adjusted  电影特征 = 单位化的"评分-3.5"(未评=0)向量，评分=余弦
  4. svd_latent(k=50) 对中心化评分矩阵做 SVD，电影嵌入 = 潜因子，评分=点积

对照：mean_rating / hybrid(0.711)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import load_movielens, make_split
from evaluate import roc_auc, summarize
from fit_hybrid import fit_hybrid as _fit_hybrid_coef, score_user as _score_hybrid

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
MEAN_IDX = 7
SVD_K = 50


def build_collaborative_matrices(split):
    """用 background 用户评分构造协同矩阵。返回 dict of 电影特征矩阵 (n_movies, dim)。"""
    cfg = split.config
    feats = split.features
    movies = list(feats.index)
    movie_idx = {m: i for i, m in enumerate(movies)}
    users = sorted(split.background_users)
    user_idx = {u: i for i, u in enumerate(users)}
    bg = split.background_ratings
    sub = bg[bg["userId"].isin(user_idx) & bg["movieId"].isin(movie_idx)]
    r = sub["userId"].map(user_idx).to_numpy()
    c = sub["movieId"].map(movie_idx).to_numpy()
    rating = sub["rating"].to_numpy(dtype=float)

    # 1) 二值"喜欢"矩阵 (>=4)
    L = np.zeros((len(users), len(movies)))
    like = rating >= cfg.pos_threshold
    L[r[like], c[like]] = 1.0

    # 2) 中心化评分矩阵 (rating - 3.5, 未评=0)
    R = np.zeros((len(users), len(movies)))
    R[r, c] = rating - 3.5

    def norm_rows(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return M / n

    out = {}
    Lt = L.T                                     # (n_movies, n_users)
    out["binary_cosine"] = norm_rows(Lt.copy())
    out["binary_dot"] = Lt.copy()
    Rt = R.T
    out["rating_adjusted"] = norm_rows(Rt.copy())

    # 3) 纯 SVD 潜因子 (k=50)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    k = min(SVD_K, len(s))
    out["svd_latent"] = (Vt[:k] * s[:k, None]).T   # (n_movies, k)

    return out, movie_idx


def score_cf(split, uid, budget, M, movie_idx):
    u = split.users[uid]
    liked = [movie_idx[m] for m in u.history(budget) if m in movie_idx]
    test_ids = u.test_movie_ids
    tidx = np.array([movie_idx[m] if m in movie_idx else -1 for m in test_ids])
    valid = tidx >= 0
    profile = M[liked].mean(axis=0)
    sc = np.full(len(test_ids), -np.inf)
    sc[valid] = M[tidx[valid]] @ profile
    return sc


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    # 协同矩阵只在 seed 0 构造一次（background 用户与 seed 无关：partition 固定）
    Mats, movie_idx = build_collaborative_matrices(splits[0])
    for name, M in Mats.items():
        print(f"[{name}] 电影特征矩阵 shape = {M.shape}")

    coef_hyb, _ = _fit_hybrid_coef(splits[0], "euclidean", legacy=True)
    print(f"[hybrid] alpha={coef_hyb[0]:+.4f} beta={coef_hyb[1]:+.4f}\n")

    rows = []
    for sd in SEEDS:
        split = splits[sd]
        for b in BUDGETS:
            for uid in split.matched_users(role="validation"):
                u = split.users[uid]
                labels = u.test_labels
                for name, M in Mats.items():
                    sc = score_cf(split, uid, b, M, movie_idx)
                    rows.append(dict(seed=sd, userId=uid, budget=b, label=name,
                                     auc=roc_auc(labels, sc)))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="hybrid",
                                 auc=roc_auc(labels, _score_hybrid(split, uid, b, coef_hyb, "euclidean"))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="mean_rating",
                                 auc=roc_auc(labels, split.X(u.test_movie_ids)[:, MEAN_IDX])))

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
