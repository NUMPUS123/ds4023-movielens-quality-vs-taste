"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

collaborative_cf_v2.py — 诊断：协同过滤到底是被"协议"还是被"数据稀疏"压住的？

v1（background-only 矩阵，324 用户/33K 评分）结果 CF 0.65-0.68 < 内容 hybrid 0.71。
这里做两件事定位原因：
  1. 用【全 610 用户/100K 评分】矩阵（偷看 test 的乐观上限诊断）重跑，看 CF 上限多少；
  2. 加经典 item-item 打分（neighbor-mean）+ SVD 秩扫描，排除"打分方式/秩选得差"。

若全量矩阵 CF 仍 < 0.71 → 结论是"ml-latest-small 太稀疏(10 评分/电影)，CF 天生弱"。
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


def build_matrices(ratings, movies_index, users):
    """协同矩阵（任意用户集合）。返回 dict of (n_movies, dim) 特征。"""
    movie_idx = {m: i for i, m in enumerate(movies_index)}
    uidx = {u: i for i, u in enumerate(users)}
    sub = ratings[ratings["userId"].isin(uidx) & ratings["movieId"].isin(movie_idx)]
    r = sub["userId"].map(uidx).to_numpy()
    c = sub["movieId"].map(movie_idx).to_numpy()
    rating = sub["rating"].to_numpy(dtype=float)

    L = np.zeros((len(users), len(movies_index)))
    L[r[rating >= 4], c[rating >= 4]] = 1.0
    R = np.zeros((len(users), len(movies_index)))
    R[r, c] = rating - 3.5

    def norm(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return M / n

    out = {}
    out["binary_cosine"] = norm(L.T.copy())
    out["binary_raw"] = L.T.copy()
    out["rating_cosine"] = norm(R.T.copy())

    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    for k in (10, 20, 50):
        kk = min(k, len(s))
        out[f"svd_{kk}"] = (Vt[:kk] * s[:kk, None]).T
    return out, movie_idx


def score_profile(M, movie_idx, split, uid, budget):
    """profile = 喜欢片向量均值；score = 候选向量·profile。"""
    u = split.users[uid]
    liked = np.array([movie_idx[m] for m in u.history(budget) if m in movie_idx])
    tidx = np.array([movie_idx.get(m, -1) for m in u.test_movie_ids])
    valid = tidx >= 0
    profile = M[liked].mean(axis=0)
    sc = np.full(len(tidx), -np.inf)
    sc[valid] = M[tidx[valid]] @ profile
    return sc


def score_neighbor(M, movie_idx, split, uid, budget):
    """经典 item-item：score(c) = mean_{i in liked} sim(c, i)（余弦）。"""
    u = split.users[uid]
    liked = np.array([movie_idx[m] for m in u.history(budget) if m in movie_idx])
    tidx = np.array([movie_idx.get(m, -1) for m in u.test_movie_ids])
    valid = tidx >= 0
    # M 已单位化（binary_cosine），所以 M[c] @ M[i] = 余弦
    W = M[liked]          # (n_liked, dim)
    sc = np.full(len(tidx), -np.inf)
    if len(liked):
        sc[valid] = M[tidx[valid]] @ W.mean(axis=0)   # = 候选 · (喜欢片向量均值)
        # 经典版：对每个喜欢片单独算余弦再平均
        sims = M[tidx[valid]] @ W.T                   # (n_cand, n_liked)
        sc[valid] = sims.mean(axis=1)
    return sc


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}
    movies_index = list(splits[0].features.index)
    all_users = sorted(ratings["userId"].unique())

    # 全量矩阵（乐观上限诊断）
    Mats, movie_idx = build_matrices(ratings, movies_index, all_users)
    print("全量矩阵(610 用户 / 100K 评分) 各变体特征维度:")
    for k, v in Mats.items():
        print(f"   {k:16s} {v.shape}")

    coef_hyb, _ = _fit_hybrid_coef(splits[0], "euclidean", legacy=True)

    rows = []
    for sd in SEEDS:
        split = splits[sd]
        for b in BUDGETS:
            for uid in split.matched_users(role="validation"):
                u = split.users[uid]
                labels = u.test_labels
                for name, M in Mats.items():
                    sc = score_profile(M, movie_idx, split, uid, b)
                    rows.append(dict(seed=sd, userId=uid, budget=b, label=name,
                                     auc=roc_auc(labels, sc)))
                # 经典 neighbor-mean 打分（binary_cosine）
                sc = score_neighbor(Mats["binary_cosine"], movie_idx, split, uid, b)
                rows.append(dict(seed=sd, userId=uid, budget=b, label="binary_nbmean",
                                 auc=roc_auc(labels, sc)))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="hybrid",
                                 auc=roc_auc(labels, _score_hybrid(split, uid, b, coef_hyb, "euclidean"))))
                rows.append(dict(seed=sd, userId=uid, budget=b, label="mean_rating",
                                 auc=roc_auc(labels, split.X(u.test_movie_ids)[:, MEAN_IDX])))

    df = pd.DataFrame(rows)
    summ = summarize(df)
    print(f"\nmatched validation users: {df['userId'].nunique()}\n")
    for b in BUDGETS:
        sub = summ[summ["budget"] == b].sort_values("mean", ascending=False)
        print(f"=== L{b} ===")
        print(sub[["label", "mean"]].to_string(index=False,
              formatters={"mean": "{:.4f}".format}))


if __name__ == "__main__":
    main()
