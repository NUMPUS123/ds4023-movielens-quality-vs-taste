"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

Does movie-title text (TF-IDF) carry taste signal beyond the 8 features?

Probe with TF-IDF (word-level) + TruncatedSVD -> 64 dense title features, then
run the same distance / hybrid models as the core pipeline:

  * euclidean_title   : distance in title-SVD space only
  * euclidean_8+title : distance in [8 original | 64 title] concat space
  * hybrid_title      : alpha*title_dist + beta*mean_rating + bias
  * hybrid_8+title    : alpha*concat_dist + beta*mean_rating + bias

Baselines: euclidean_8 (0.633), hybrid_8 (0.711), mean_rating (0.684).

Leak-safe: TF-IDF/SVD is fit on the movie catalogue (titles are public); the
hybrid coefficients are learned on background users' ratings only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import load_movielens, make_split
from evaluate import roc_auc, summarize

DATA = ROOT / "data" / "ml-latest-small"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
N_TITLE_DIMS = 64
_YEAR_SUFFIX = r"\(\d{4}[^)]*\)\s*$"


def build_title_features(movies: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """TF-IDF + TruncatedSVD -> z-scored (n_movies, N_TITLE_DIMS); mid -> row."""
    titles = movies["title"].str.replace(_YEAR_SUFFIX, "", regex=True).fillna("(no title)")
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
    X = vec.fit_transform(titles)
    print(f"  title vocab size: {len(vec.vocabulary_)}")
    svd = TruncatedSVD(n_components=N_TITLE_DIMS, random_state=0)
    Z = svd.fit_transform(X)
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    row_of = {int(mid): i for i, mid in enumerate(movies["movieId"])}
    return Z.astype(float), row_of


def centroid(F, row_of, mids):
    """Centroid of the given movies in feature matrix F."""
    return F[[row_of[m] for m in mids]].mean(axis=0)


def dist_to_centroid(F, row_of, hist, test):
    """Squared distance of each test movie to the history centroid."""
    c = centroid(F, row_of, hist)
    return np.sum((F[[row_of[m] for m in test]] - c) ** 2, axis=1)


def fit_hybrid_generic(split, F, row_of, mean_col=7) -> np.ndarray:
    """Regress background raw ratings on (distance-to-centroid, mean_rating, 1)."""
    cfg = split.config
    bg = split.background_ratings
    rows = []
    for uid in split.background_users:
        grp = bg[bg["userId"] == uid]
        pos = grp[grp["rating"] >= cfg.pos_threshold]["movieId"].to_numpy()
        pos = [m for m in pos if m in row_of]
        if len(pos) < 2:
            continue
        c = centroid(F, row_of, pos)
        for _, r in grp.iterrows():
            mid = r["movieId"]
            if mid not in row_of:
                continue
            z = F[row_of[mid]]
            d = float(np.sum((z - c) ** 2))
            rows.append((d, float(split.X([mid])[0, mean_col]), float(r["rating"])))
    A = np.array(rows)
    Xm = np.column_stack([A[:, 0], A[:, 1], np.ones(len(A))])
    coef, *_ = np.linalg.lstsq(Xm, A[:, 2], rcond=None)
    return coef


def main():
    movies, ratings = load_movielens(DATA)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}
    Z, row_of = build_title_features(movies)

    # feature matrices: title-only, and [8 original | title]
    F8 = splits[0].features.to_numpy()                 # (n_movies, 8)
    F_title = Z                                        # (n_movies, 64)
    F_cat = np.hstack([F8, Z])                         # (n_movies, 72)

    # hybrid coefficients (background, seed 0; identical across seeds)
    coef_title = fit_hybrid_generic(splits[0], F_title, row_of)
    coef_cat = fit_hybrid_generic(splits[0], F_cat, row_of)
    coef_8 = fit_hybrid_generic(splits[0], F8, row_of)
    print(f"\nhybrid coefficients (background):")
    print(f"  8-feature  : alpha={coef_8[0]:+.4f}  beta={coef_8[1]:+.4f}")
    print(f"  title      : alpha={coef_title[0]:+.4f}  beta={coef_title[1]:+.4f}")
    print(f"  8+title    : alpha={coef_cat[0]:+.4f}  beta={coef_cat[1]:+.4f}")

    rows = []
    for s in SEEDS:
        split = splits[s]
        for b in BUDGETS:
            for uid in split.matched_users(role="validation"):
                u = split.users[uid]
                hist = u.history(b)
                test = u.test_movie_ids
                yt = u.test_labels
                mean = split.X(test)[:, 7]

                # euclidean variants (distance-only)
                d8t = dist_to_centroid(F8, row_of, hist, test)
                d_title_t = dist_to_centroid(F_title, row_of, hist, test)
                d_cat_t = dist_to_centroid(F_cat, row_of, hist, test)

                rows.append(dict(seed=s, userId=uid, budget=b, label="euclidean_8",
                                 auc=roc_auc(yt, -d8t)))
                rows.append(dict(seed=s, userId=uid, budget=b, label="euclidean_title",
                                 auc=roc_auc(yt, -d_title_t)))
                rows.append(dict(seed=s, userId=uid, budget=b, label="euclidean_8+title",
                                 auc=roc_auc(yt, -d_cat_t)))
                rows.append(dict(seed=s, userId=uid, budget=b, label="hybrid_8",
                                 auc=roc_auc(yt, coef_8[0] * d8t + coef_8[1] * mean + coef_8[2])))
                rows.append(dict(seed=s, userId=uid, budget=b, label="hybrid_title",
                                 auc=roc_auc(yt, coef_title[0] * d_title_t + coef_title[1] * mean + coef_title[2])))
                rows.append(dict(seed=s, userId=uid, budget=b, label="hybrid_8+title",
                                 auc=roc_auc(yt, coef_cat[0] * d_cat_t + coef_cat[1] * mean + coef_cat[2])))
                rows.append(dict(seed=s, userId=uid, budget=b, label="mean_rating",
                                 auc=roc_auc(yt, mean)))

    df = pd.DataFrame(rows)
    summ = summarize(df)
    print(f"\nmatched validation users: {df['userId'].nunique()}\n")
    for b in BUDGETS:
        sub = summ[summ["budget"] == b].sort_values("mean", ascending=False)
        print(f"=== L{b} (user-level mean AUC) ===")
        print(sub[["label", "mean", "median"]].to_string(index=False,
              formatters={"mean": "{:.4f}".format, "median": "{:.4f}".format}))


if __name__ == "__main__":
    main()
