"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

collaborative_cf_fair.py — 公平(leak-safe)的协同过滤，排除所有 test 标签。

矩阵只用【background 全部评分 + validation 用户的历史(喜欢片)】，不含任何 test
标签、不含 test 用户。这是"市面上常见方法"在本项目协议下【公平】的 CF 数字。

对照 v2 的 0.93-0.96（全量矩阵，含 test 标签 → 泄漏，不可用）。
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


def build_fair_matrix(split):
    """background(全部评分) + validation 用户历史(喜欢片) → 协同矩阵。"""
    movies_index = list(split.features.index)
    movie_idx = {m: i for i, m in enumerate(movies_index)}
    bg = split.background_ratings
    cfg = split.config

    rows = []  # (user_key, movie_idx, rating)
    # background：全部评分
    sub_bg = bg[bg["movieId"].isin(movie_idx)]
    for u in split.background_users:
        grp = sub_bg[sub_bg["userId"] == u]
        for _, r in grp.iterrows():
            rows.append((f"bg_{u}", movie_idx[r["movieId"]], float(r["rating"])))
    # validation：只有历史(喜欢片)，且按每个 seed 的 train_pos_pool
    for uid in split.matched_users(role="validation"):
        u = split.users[uid]
        for m in u.train_pos_pool:      # 全部喜欢片历史（非 test）
            if m in movie_idx:
                rows.append((f"val_{uid}", movie_idx[m], 4.0))  # 喜欢片按 4 分计

    users = sorted({r[0] for r in rows})
    uidx = {u: i for i, u in enumerate(users)}
    L = np.zeros((len(users), len(movies_index)))
    R = np.zeros((len(users), len(movies_index)))
    for uk, ci, rt in rows:
        R[uidx[uk], ci] = rt - 3.5
        if rt >= cfg.pos_threshold:
            L[uidx[uk], ci] = 1.0

    def norm(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return M / n

    out = {"binary_cosine": norm(L.T.copy()), "rating_cosine": norm(R.T.copy())}
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    for k in (20, 50):
        kk = min(k, len(s))
        out[f"svd_{kk}"] = (Vt[:kk] * s[:kk, None]).T
    return out, movie_idx


def score_profile(M, movie_idx, split, uid, budget):
    u = split.users[uid]
    liked = np.array([movie_idx[m] for m in u.history(budget) if m in movie_idx])
    tidx = np.array([movie_idx.get(m, -1) for m in u.test_movie_ids])
    valid = tidx >= 0
    profile = M[liked].mean(axis=0)
    sc = np.full(len(tidx), -np.inf)
    sc[valid] = M[tidx[valid]] @ profile
    return sc


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}

    coef_hyb, _ = _fit_hybrid_coef(splits[0], "euclidean", legacy=True)
    rows = []
    for sd in SEEDS:
        split = splits[sd]
        Mats, movie_idx = build_fair_matrix(split)
        if sd == 0:
            print("公平矩阵(background+val历史) 变体:", {k: v.shape for k, v in Mats.items()})
        for b in BUDGETS:
            for uid in split.matched_users(role="validation"):
                u = split.users[uid]
                labels = u.test_labels
                for name, M in Mats.items():
                    sc = score_profile(M, movie_idx, split, uid, b)
                    rows.append(dict(seed=sd, userId=uid, budget=b, label=name,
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
