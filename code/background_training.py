"""Member 1 (Part 1) - leakage-safe supervision data from BACKGROUND users.

The supervised models (Hybrid, Learned Quadratic) learn global coefficients
by regressing background users' ratings. Two in-sample problems existed in
the 2026-11-19 exploratory trainers (no validation/test data was involved):

  A. the user's centroid contained the very positives it was asked to score;
  C. the movie mean-rating / popularity features of a training row were built
     from ratings that included that row's own target rating.

This module fixes both without touching ``data.py``:

  * Background users are split into K user-level folds (``fold_seed``).
    Fold f's rows use movie features built ONLY from the other K-1 folds'
    ratings (``build_features`` from data.py, same feature definitions), so
    no rating of any fold-f user - target or otherwise - enters them.
  * For every background user and budget B, positives are put in a fixed
    order (seeded by ``support_seed`` and the userId). Support(u, B) = the
    first B positives (nested: Support10 c Support20 c Support40);
    Query(u, B) = the remaining positives + all explicit negatives.
    Support and Query never overlap; neutral (2.5-3.5) and unrated movies are
    never rows. The centroid is built from Support only.
  * Validation / test users are never touched: only split.background_users
    and split.background_ratings are read. Their features at inference come
    from ALL background users (data.make_split), exactly as before.

Each fold z-scores its continuous features with its own K-1-fold catalogue
statistics (the same rule data.py uses for inference), so every fold and the
inference features are in "z-units of their own statistics source". The
fold-to-fold scaler parameters are recorded by ``oof_feature_sets``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from data import D, FEATURE_NAMES, build_features

MEAN_RATING_INDEX = FEATURE_NAMES.index("mean_rating")
D2_COLS = [f"d2_{j}" for j in range(D)]


@dataclass(frozen=True)
class TrainingConfig:
    n_folds: int = 5
    fold_seed: int = 2027          # assigns background users to folds
    support_seed: int = 2028       # orders each background user's positives
    budgets: tuple = (10, 20, 40)
    min_query_pos: int = 1         # held-out positives required beyond the Support
    min_query_neg: int = 1         # explicit negatives required in the Query

    def as_dict(self):
        return asdict(self)


def background_folds(split, tcfg: TrainingConfig = TrainingConfig()) -> dict:
    """userId -> fold in [0, K). Every background user is in exactly one fold."""
    users = np.array(sorted(split.background_users))
    perm = np.random.default_rng(tcfg.fold_seed).permutation(users)
    return {int(u): int(i % tcfg.n_folds) for i, u in enumerate(perm)}


def oof_feature_sets(movies, split, tcfg: TrainingConfig = TrainingConfig()) -> dict:
    """fold -> {"features", "raw", "scaler", "n_ratings", "n_movies_covered", "users"}.

    Features of fold f are built from background ratings of users NOT in f.
    """
    folds = background_folds(split, tcfg)
    bg = split.background_ratings
    out = {}
    for f in range(tcfg.n_folds):
        fold_users = {u for u, k in folds.items() if k == f}
        stat = bg[~bg["userId"].isin(fold_users)]
        feats, raw, scaler = build_features(movies, stat, split.config)
        out[f] = {"features": feats, "raw": raw, "scaler": scaler,
                  "n_ratings": int(len(stat)), "n_movies_covered": int(stat["movieId"].nunique()),
                  "users": sorted(fold_users), "covered": set(stat["movieId"].unique())}
    return out


def support_order(user_ratings: pd.DataFrame, uid: int, cfg, tcfg: TrainingConfig):
    """(ordered positives, negatives) for one background user; deterministic."""
    pos = np.sort(user_ratings.loc[user_ratings["rating"] >= cfg.pos_threshold, "movieId"].to_numpy())
    neg = np.sort(user_ratings.loc[user_ratings["rating"] <= cfg.neg_threshold, "movieId"].to_numpy())
    rng = np.random.default_rng([tcfg.support_seed, int(uid)])
    return rng.permutation(pos), neg


def support_query(user_ratings, uid, budget, cfg, tcfg: TrainingConfig = TrainingConfig()):
    """(support ids, query ids) or None if the user is not eligible at this budget."""
    pos, neg = support_order(user_ratings, uid, cfg, tcfg)
    if len(pos) < budget + tcfg.min_query_pos or len(neg) < tcfg.min_query_neg:
        return None
    return pos[:budget], np.concatenate([pos[budget:], neg])


def build_supervision(movies, split, budget: int, tcfg: TrainingConfig = TrainingConfig(),
                      oof=None) -> tuple[pd.DataFrame, dict]:
    """Supervision rows for one budget: one row per (background user, Query movie).

    Columns: userId, fold, movieId, rating, label, q (the movie's OOF mean
    rating feature), covered (movie has >= 1 rating in the K-1 folds),
    d2_0..d2_7 = (x_j - mu_j)^2 with mu = mean of the user's Support (OOF features).
    """
    cfg = split.config
    oof = oof if oof is not None else oof_feature_sets(movies, split, tcfg)
    folds = background_folds(split, tcfg)
    bg = split.background_ratings
    frames, n_excl = [], 0
    for uid, grp in bg.groupby("userId"):
        uid = int(uid)
        sq = support_query(grp, uid, budget, cfg, tcfg)
        if sq is None:
            n_excl += 1
            continue
        sup, qry = sq
        f = folds[uid]
        F = oof[f]["features"]
        mu = F.loc[sup].to_numpy().mean(axis=0)
        Xq = F.loc[qry].to_numpy()
        r = grp.set_index("movieId").loc[qry, "rating"].to_numpy(dtype=float)
        df = pd.DataFrame((Xq - mu) ** 2, columns=D2_COLS)
        df.insert(0, "userId", uid)
        df.insert(1, "fold", f)
        df.insert(2, "movieId", qry)
        df.insert(3, "rating", r)
        df.insert(4, "label", (r >= cfg.pos_threshold).astype(int))
        df.insert(5, "q", Xq[:, MEAN_RATING_INDEX])
        df.insert(6, "covered", np.isin(qry, list(oof[f]["covered"])))
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    log = {
        "budget": budget,
        "background_users": len(split.background_users),
        "eligible_users": int(rows["userId"].nunique()),
        "excluded_users": n_excl,
        "rows": int(len(rows)),
        "query_positive_rows": int(rows["label"].sum()),
        "query_negative_rows": int((1 - rows["label"]).sum()),
        "rows_on_movies_without_oof_rating": round(float(1 - rows["covered"].mean()), 4),
        "rows_per_fold": rows.groupby("fold").size().astype(int).to_dict(),
        "users_per_fold": rows.groupby("fold")["userId"].nunique().astype(int).to_dict(),
    }
    return rows, log


def scaler_report(oof, split) -> pd.DataFrame:
    """Fold-to-fold (and full-background) scaler parameters for the continuous features."""
    recs = []
    for f, o in oof.items():
        s = o["scaler"]
        recs.append({"source": f"fold {f} (K-1 folds)", "n_ratings": o["n_ratings"],
                     "year_fill": s.year_fill, **{f"{c}_mean": s.mean[c] for c in s.mean},
                     **{f"{c}_std": s.std[c] for c in s.std}})
    s = split.scaler
    recs.append({"source": "all background (inference)", "n_ratings": int(len(split.background_ratings)),
                 "year_fill": s.year_fill, **{f"{c}_mean": s.mean[c] for c in s.mean},
                 **{f"{c}_std": s.std[c] for c in s.std}})
    return pd.DataFrame(recs)
