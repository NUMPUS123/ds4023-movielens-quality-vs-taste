"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

data_counts.py — 一次性统计：总评分 vs 本次实验实际用到的评分。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import load_movielens, make_split

DATA = ROOT / "data" / "ml-latest-small"


def main():
    movies, ratings = load_movielens(DATA)
    split = make_split(movies, ratings, seed=0)
    cfg = split.config

    print(f"总评分 (ratings.csv, 清洗后):          {len(ratings):,}")
    print(f"总用户 / 总电影:                        {ratings['userId'].nunique():,} / {movies['movieId'].nunique():,}")

    bg = split.background_ratings
    print(f"background 用户数:                      {len(split.background_users):,}")
    print(f"background 评分数 (训练用):             {len(bg):,}")

    # 模型 A 实际喂进的回归行数（≥2 正例的 background 用户，取全部评分）
    feats = split.features
    movie_index = set(feats.index)
    n_rows = 0
    n_users_used = 0
    for uid in split.background_users:
        grp = bg[bg["userId"] == uid]
        pos = grp[grp["rating"] >= cfg.pos_threshold]["movieId"].to_numpy()
        pos = [m for m in pos if m in movie_index]
        if len(pos) < 2:
            continue
        n_users_used += 1
        n_rows += int(grp["movieId"].isin(movie_index).sum())
    print(f"模型 A 训练实际使用: {n_users_used} 个 background 用户, {n_rows:,} 行评分")

    # 模型 B (background_xy): 所有背景评分里电影有效的
    valid = bg["movieId"].isin(feats.index)
    print(f"模型 B 训练实际使用:                   {int(valid.sum()):,} 行评分")

    # 评估端：50 matched 验证用户 × 3 seeds 的测试评分
    val_users = split.matched_users(role="validation")
    total_test = 0
    n_pos = n_neg = 0
    for uid in val_users:
        u = split.users[uid]
        total_test += len(u.test_labels)
        n_pos += int(u.test_labels.sum())
        n_neg += int((1 - u.test_labels).sum())
    print(f"评估端: {len(val_users)} 个 matched 验证用户")
    print(f"  每用户测试评分合计 (单 seed):        {total_test:,}  (喜欢 {n_pos:,} / 低分 {n_neg:,})")
    print(f"  3 个 seed 合计 (评估用):              {total_test * 3:,}")


if __name__ == "__main__":
    main()
