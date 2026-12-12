"""Member 1 - data pipeline for the DS4023 user-preference-subspace project.

Responsibilities (proposal sections 02, 04, 08):
  * load MovieLens ml-latest-small (movies.csv, ratings.csv);
  * build the eight-dimensional movie representation;
  * apply the label policy (>= 4 liked, <= 2 disliked, 2.5-3.5 excluded);
  * build seed-controlled, leakage-safe per-user splits with nested liked
    histories L10 c L20 c L40 and a fixed held-out test set;
  * partition users into background / validation / test groups;
  * produce a data audit (missing values, eligibility, labels, scaling).

Shared API used by Members 2-4
------------------------------
    movies, ratings = load_movielens("data/ml-latest-small")
    split = make_split(movies, ratings, seed=0)          # one Split per seed
    for uid in split.eligible_users(budget=20, role="test"):
        u = split.users[uid]
        X_pos  = split.X(u.history(20))                  # (20, 8) liked movies
        X_test = split.X(u.test_movie_ids)               # (n_test, 8)
        y_test = u.test_labels                           # 1 = liked, 0 = low-rated

User partition (fixed by ``partition_seed``, identical for every seed)
--------------------------------------------------------------------
  * background - all users who cannot be evaluated (too few low ratings or
    liked movies) plus a random ``background_frac`` of eligible users. Their
    ratings are the ONLY ratings used for movie popularity and mean rating.
  * validation - eligible users for choosing hyper-parameters.
  * test - eligible users for final results only.

Leakage rules enforced here
---------------------------
  * Movie statistics (popularity, mean rating) come from background users
    only, so no rating of any evaluation user - training history or
    held-out - influences any feature.
  * Missing release years and z-scoring use background-catalogue statistics.
  * Unrated movies are never used as negatives.
  * Validation and test users are disjoint and fixed across seeds; within a
    user the liked history and the held-out test movies are disjoint.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Feature definition
# --------------------------------------------------------------------------

FEATURE_NAMES = [
    "action_adventure",
    "scifi_fantasy",
    "drama_romance",
    "comedy_animation_children",
    "crime_mystery_thriller_horror",
    "release_year",
    "popularity",
    "mean_rating",
]
D = len(FEATURE_NAMES)

GENRE_GROUPS = {
    "action_adventure": {"Action", "Adventure"},
    "scifi_fantasy": {"Sci-Fi", "Fantasy"},
    "drama_romance": {"Drama", "Romance"},
    "comedy_animation_children": {"Comedy", "Animation", "Children"},
    "crime_mystery_thriller_horror": {"Crime", "Mystery", "Thriller", "Horror"},
}
GENRE_COLS = list(GENRE_GROUPS)
CONTINUOUS_COLS = ["release_year", "popularity", "mean_rating"]
POPULARITY_INDEX = FEATURE_NAMES.index("popularity")

_YEAR_RE = re.compile(r"\((\d{4})(?:\s*[-–]\s*\d{4})?\)\s*$")


@dataclass
class DataConfig:
    """All data-side choices in one place (report these in the paper)."""

    pos_threshold: float = 4.0        # rating >= this -> liked (label 1)
    neg_threshold: float = 2.0        # rating <= this -> explicitly low (label 0)
    test_pos_frac: float = 0.2        # share of a user's liked movies held out
    min_test_pos: int = 5             # at least this many held-out liked movies
    min_test_neg: int = 3             # at least this many explicit negatives
    budgets: tuple = (10, 20, 40)     # nested liked-history sizes
    background_frac: float = 0.2      # share of eligible users moved to background
    val_frac: float = 0.3             # share of remaining eligible users for tuning
    partition_seed: int = 2026        # fixes the background/validation/test partition
    mean_smoothing: float = 5.0       # pseudo-count m for the smoothed mean


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_movielens(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read movies.csv and ratings.csv and apply basic cleaning.

    Cleaning: drop exact duplicate (userId, movieId) rows keeping the latest
    timestamp, drop ratings for movies missing from movies.csv, and drop
    ratings outside the 0.5-5.0 scale.
    """
    data_dir = Path(data_dir)
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    return clean(movies, ratings)


def clean(movies: pd.DataFrame, ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = movies.drop_duplicates("movieId").reset_index(drop=True)
    movies["genres"] = movies["genres"].fillna("(no genres listed)")
    ratings = ratings[ratings["rating"].between(0.5, 5.0)]
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])]
    sort_cols = ["userId", "movieId"] + (["timestamp"] if "timestamp" in ratings else [])
    ratings = (ratings.sort_values(sort_cols)
                      .drop_duplicates(["userId", "movieId"], keep="last")
                      .reset_index(drop=True))
    return movies, ratings


def parse_year(title: str) -> float:
    m = _YEAR_RE.search(str(title))
    return float(m.group(1)) if m else np.nan


def label_ratings(ratings: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Return only labelled ratings with a ``label`` column (1 liked, 0 low)."""
    r = ratings
    pos = r["rating"] >= cfg.pos_threshold
    neg = r["rating"] <= cfg.neg_threshold
    out = r[pos | neg].copy()
    out["label"] = pos[pos | neg].astype(int).to_numpy()
    return out


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def genre_flags(movies: pd.DataFrame) -> pd.DataFrame:
    g = movies["genres"].str.split("|")
    flags = {
        col: g.apply(lambda gs, s=members: int(any(x in s for x in gs)))
        for col, members in GENRE_GROUPS.items()
    }
    return pd.DataFrame(flags).set_index(movies["movieId"])


@dataclass
class FeatureScaler:
    """Z-scores the continuous features; genre flags stay binary 0/1."""

    year_fill: float
    mean: dict
    std: dict

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        out = raw.copy()
        out["release_year"] = out["release_year"].fillna(self.year_fill)
        for c in CONTINUOUS_COLS:
            out[c] = (out[c] - self.mean[c]) / self.std[c]
        return out


def build_features(movies: pd.DataFrame, stat_ratings: pd.DataFrame,
                   cfg: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame, FeatureScaler]:
    """Build the 8-D movie matrix; rating statistics use ``stat_ratings`` only
    (the background users' ratings).

    Returns (scaled features, raw features, scaler); both frames are indexed
    by movieId with columns FEATURE_NAMES.
    """
    raw = genre_flags(movies)
    raw["release_year"] = movies.set_index("movieId")["title"].map(parse_year)

    stats = stat_ratings.groupby("movieId")["rating"].agg(["count", "sum"])
    global_mean = float(stat_ratings["rating"].mean())
    count = stats["count"].reindex(raw.index).fillna(0.0)
    total = stats["sum"].reindex(raw.index).fillna(0.0)
    m = cfg.mean_smoothing
    raw["popularity"] = np.log1p(count)
    raw["mean_rating"] = (total + m * global_mean) / (count + m)   # global mean if unrated
    raw = raw[FEATURE_NAMES].astype(float)

    catalogue = raw.loc[raw.index.isin(stat_ratings["movieId"].unique())]
    year_fill = float(catalogue["release_year"].median())
    filled = catalogue.assign(release_year=catalogue["release_year"].fillna(year_fill))
    mean = {c: float(filled[c].mean()) for c in CONTINUOUS_COLS}
    std = {c: float(filled[c].std(ddof=0)) or 1.0 for c in CONTINUOUS_COLS}
    scaler = FeatureScaler(year_fill, mean, std)
    return scaler.transform(raw), raw, scaler


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

@dataclass
class UserSplit:
    user_id: int
    role: str                       # "validation" or "test"
    train_pos_pool: np.ndarray      # liked movieIds in a seeded random order
    test_movie_ids: np.ndarray      # held-out movieIds (liked + low-rated)
    test_labels: np.ndarray         # 1 liked, 0 low-rated

    def history(self, budget: int | None = None) -> np.ndarray:
        """First ``budget`` liked movies; prefixes give L10 c L20 c L40."""
        if budget is None:
            return self.train_pos_pool
        if budget > len(self.train_pos_pool):
            raise ValueError(f"user {self.user_id} has only "
                             f"{len(self.train_pos_pool)} training positives")
        return self.train_pos_pool[:budget]

    def eligible(self, budget: int | None) -> bool:
        return budget is None or len(self.train_pos_pool) >= budget


@dataclass
class Split:
    seed: int
    config: DataConfig
    users: dict
    features: pd.DataFrame          # scaled, indexed by movieId
    raw_features: pd.DataFrame
    background_ratings: pd.DataFrame  # ratings of background users: the only source of movie stats
    scaler: FeatureScaler
    background_users: list = field(default_factory=list)
    exclusions: dict = field(default_factory=dict)

    @property
    def train_ratings(self) -> pd.DataFrame:
        """Backward-compatible alias for ``background_ratings``."""
        return self.background_ratings

    def X(self, movie_ids) -> np.ndarray:
        return self.features.loc[np.asarray(movie_ids)].to_numpy(dtype=float)

    def eligible_users(self, budget: int | None = None, role: str | None = None) -> list:
        return sorted(u for u, s in self.users.items()
                      if s.eligible(budget) and (role is None or s.role == role))

    def matched_users(self, role: str | None = None) -> list:
        """Users eligible at the largest budget: use these for E2 so every
        budget is evaluated on the same users and the same test items."""
        return self.eligible_users(max(self.config.budgets), role)

    def summary(self) -> dict:
        out = {"seed": self.seed, "n_background_users": len(self.background_users),
               "n_evaluation_users": len(self.users)}
        for role in ("validation", "test"):
            out[role] = {f"L{b}": len(self.eligible_users(b, role)) for b in self.config.budgets}
        out["exclusions"] = self.exclusions
        return out


def _n_test_pos(n_pos: int, cfg: DataConfig) -> int:
    return max(cfg.min_test_pos, int(round(cfg.test_pos_frac * n_pos)))


def user_partition(labelled: pd.DataFrame, cfg: DataConfig,
                   all_users=None) -> tuple[dict, dict]:
    """Assign every user to background, validation or test.

    Eligibility depends only on label counts, never on the evaluation seed,
    so the partition is identical for every seed. Returns (roles, counts).
    """
    counts = labelled.groupby("userId")["label"].agg(n_pos="sum", n_all="count")
    counts["n_neg"] = counts["n_all"] - counts["n_pos"]
    min_budget = min(cfg.budgets)
    pool = counts["n_pos"] - counts["n_pos"].apply(lambda n: _n_test_pos(n, cfg))
    few_neg = counts["n_neg"] < cfg.min_test_neg
    few_pos = (~few_neg) & (pool < min_budget)
    eligible = counts.index[~few_neg & ~few_pos].to_numpy()

    rng = np.random.default_rng(cfg.partition_seed)
    perm = rng.permutation(np.sort(eligible))
    n_bg = int(round(cfg.background_frac * len(perm)))
    rest = perm[n_bg:]
    n_val = int(round(cfg.val_frac * len(rest)))
    roles = {int(u): "background" for u in perm[:n_bg]}
    roles.update({int(u): ("validation" if i < n_val else "test") for i, u in enumerate(rest)})
    users = set(counts.index) if all_users is None else set(all_users) | set(counts.index)
    for u in users - set(roles):              # ineligible or unlabelled users
        roles[int(u)] = "background"
    exclusions = {
        "users_total": int(len(users)),
        "users_without_labels": int(len(users) - len(counts)),
        f"ineligible_fewer_than_{cfg.min_test_neg}_negatives": int(few_neg.sum()),
        f"ineligible_fewer_than_{min_budget}_training_positives": int(few_pos.sum()),
        "eligible": int(len(eligible)),
        "eligible_moved_to_background": n_bg,
        "background_users": int(sum(r == "background" for r in roles.values())),
        "validation_users": n_val,
        "test_users": int(len(rest) - n_val),
    }
    return roles, exclusions


def make_split(movies: pd.DataFrame, ratings: pd.DataFrame, seed: int,
               cfg: DataConfig | None = None) -> Split:
    """Build one seed-controlled evaluation split.

    Per validation/test user: every explicit negative goes to the test set
    (the models train on liked movies only), a fraction of liked movies is
    held out as test positives, and the remaining liked movies are shuffled
    into ``train_pos_pool``. The test set is the same for every budget.
    Movie features use background users' ratings only.
    """
    cfg = cfg or DataConfig()
    labelled = label_ratings(ratings, cfg)
    roles, exclusions = user_partition(labelled, cfg, ratings["userId"].unique())
    eval_users = [u for u, r in roles.items() if r != "background"]
    background = sorted(u for u, r in roles.items() if r == "background")
    rng = np.random.default_rng(seed)

    users = {}
    for uid, grp in labelled[labelled["userId"].isin(eval_users)].groupby("userId"):
        uid = int(uid)
        pos = rng.permutation(grp.loc[grp["label"] == 1, "movieId"].to_numpy())
        neg = grp.loc[grp["label"] == 0, "movieId"].to_numpy()
        k = _n_test_pos(len(pos), cfg)
        test_pos, pool = pos[:k], pos[k:]
        test_ids = np.concatenate([test_pos, neg])
        test_lab = np.concatenate([np.ones(len(test_pos), int), np.zeros(len(neg), int)])
        order = rng.permutation(len(test_ids))
        users[uid] = UserSplit(uid, roles[uid], pool, test_ids[order], test_lab[order])

    bg_ratings = ratings[ratings["userId"].isin(background)].reset_index(drop=True)

    feats, raw, scaler = build_features(movies, bg_ratings, cfg)
    return Split(seed, cfg, users, feats, raw, bg_ratings, scaler, background, exclusions)


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------

def audit(movies: pd.DataFrame, ratings: pd.DataFrame, cfg: DataConfig | None = None,
          seeds=(0, 1, 2), source: str = "MovieLens ml-latest-small") -> dict:
    cfg = cfg or DataConfig()
    labelled = label_ratings(ratings, cfg)
    per_user = labelled.groupby("userId")["label"].agg(n_pos="sum", n_all="count")
    per_user["n_neg"] = per_user["n_all"] - per_user["n_pos"]
    flags = genre_flags(movies)
    years = movies["title"].map(parse_year)
    hist = ratings["rating"].value_counts().sort_index()

    def q(s):
        return {p: float(s.quantile(p / 100)) for p in (10, 25, 50, 75, 90)}

    report = {
        "source": source,
        "config": asdict(cfg),
        "n_movies": int(len(movies)),
        "n_rated_movies": int(ratings["movieId"].nunique()),
        "n_users": int(ratings["userId"].nunique()),
        "n_ratings": int(len(ratings)),
        "rating_histogram": {str(k): int(v) for k, v in hist.items()},
        "n_liked": int((labelled["label"] == 1).sum()),
        "n_low_rated": int((labelled["label"] == 0).sum()),
        "n_neutral_excluded": int(len(ratings) - len(labelled)),
        "liked_per_user_quantiles": q(per_user["n_pos"]),
        "low_rated_per_user_quantiles": q(per_user["n_neg"]),
        "users_with_zero_low_ratings": int((per_user["n_neg"] == 0).sum()),
        "missing_year_movies": int(years.isna().sum()),
        "no_genre_listed_movies": int((movies["genres"] == "(no genres listed)").sum()),
        "movies_in_no_genre_group": int((flags.sum(axis=1) == 0).sum()),
        "genre_group_share": {c: float(flags[c].mean()) for c in GENRE_COLS},
        "sensitivity_neg_le_3": {
            "users_with_>=3_ratings_le_3": int(
                (ratings[ratings["rating"] <= 3].groupby("userId").size() >= 3).sum()),
        },
        "splits": [make_split(movies, ratings, s, cfg).summary() for s in seeds],
    }
    report.update(_split_quality(make_split(movies, ratings, seeds[0], cfg), ratings, labelled))
    return report


def _split_quality(split: Split, ratings: pd.DataFrame, labelled: pd.DataFrame) -> dict:
    """Background coverage, label balance per role and feature-scaling checks."""
    bg = split.background_ratings
    ev_ids = list(split.users)
    ev_lab = labelled[labelled["userId"].isin(ev_ids)]
    bg_movies = set(bg["movieId"])
    by_role = {}
    for role in ("validation", "test"):
        us = [split.users[u] for u in split.eligible_users(role=role)]
        pos = sum(int(u.test_labels.sum()) for u in us)
        neg = sum(int((1 - u.test_labels).sum()) for u in us)
        hist = sum(len(u.train_pos_pool) for u in us)
        by_role[role] = {"users": len(us), "training_positive_pool": hist,
                         "test_liked": pos, "test_low_rated": neg,
                         "test_liked_share": round(pos / max(1, pos + neg), 3)}
    F = split.features
    used = F.loc[F.index.isin(ev_lab["movieId"])]
    cat = F.loc[F.index.isin(bg_movies)]
    return {
        "background": {
            "users": len(split.background_users),
            "ratings": int(len(bg)),
            "movies_with_background_rating": int(len(bg_movies)),
            "eval_labelled_ratings_on_covered_movies": round(float(ev_lab["movieId"].isin(bg_movies).mean()), 3),
            "background_mean_rating": round(float(bg["rating"].mean()), 3),
            "evaluation_mean_rating": round(float(ratings.loc[ratings["userId"].isin(ev_ids), "rating"].mean()), 3),
            "evaluation_ratings_in_background": int(bg["userId"].isin(ev_ids).sum()),
        },
        "labels_by_role": by_role,
        "feature_nan_count": int(F.isna().to_numpy().sum()),
        "feature_scaling": {
            c: {"background_mean": round(float(cat[c].mean()), 3), "background_std": round(float(cat[c].std(ddof=0)), 3),
                "eval_movies_mean": round(float(used[c].mean()), 3), "eval_movies_std": round(float(used[c].std(ddof=0)), 3)}
            for c in FEATURE_NAMES},
    }


def audit_markdown(rep: dict) -> str:
    c = rep["config"]
    lines = [
        f"# Data audit - {rep['source']}",
        "",
        "## Raw data",
        f"- Movies: {rep['n_movies']:,} ({rep['n_rated_movies']:,} with at least one rating)",
        f"- Users: {rep['n_users']:,}",
        f"- Ratings: {rep['n_ratings']:,}",
        f"- Rating histogram: " + ", ".join(f"{k}: {v:,}" for k, v in rep["rating_histogram"].items()),
        "",
        "## Label policy",
        f"- Liked (rating >= {c['pos_threshold']}): {rep['n_liked']:,}",
        f"- Explicitly low-rated (rating <= {c['neg_threshold']}): {rep['n_low_rated']:,}",
        f"- Neutral ratings excluded: {rep['n_neutral_excluded']:,}",
        f"- Users with zero low ratings: {rep['users_with_zero_low_ratings']:,}",
        f"- Liked per user (p10/p25/p50/p75/p90): "
        + " / ".join(f"{v:g}" for v in rep["liked_per_user_quantiles"].values()),
        f"- Low-rated per user (p10/p25/p50/p75/p90): "
        + " / ".join(f"{v:g}" for v in rep["low_rated_per_user_quantiles"].values()),
        f"- Sensitivity option (<= 3 as negative): "
        f"{rep['sensitivity_neg_le_3']['users_with_>=3_ratings_le_3']:,} users have >= 3 such ratings",
        "",
        "## Features",
        f"- Movies with no parseable year (filled with background-catalogue median): {rep['missing_year_movies']}",
        f"- Movies with '(no genres listed)': {rep['no_genre_listed_movies']}",
        f"- Movies in none of the five genre groups: {rep['movies_in_no_genre_group']}",
        "- Genre-group share of movies: "
        + ", ".join(f"{k} {v:.1%}" for k, v in rep["genre_group_share"].items()),
        "",
        "## Eligibility and splits",
        f"Test positives per user: max({c['min_test_pos']}, round({c['test_pos_frac']} x liked)); "
        f"all explicit negatives go to the test set; at least {c['min_test_neg']} negatives required. "
        f"Eligible users: {c['background_frac']:.0%} to background, then {c['val_frac']:.0%} of the rest to validation (partition seed {c['partition_seed']}).",
        "",
    ]
    ex = rep["splits"][0]["exclusions"]
    lines += [f"- {k.replace('_', ' ')}: {v:,}" for k, v in ex.items()]
    budgets = [f"L{b}" for b in c["budgets"]]
    lines += ["", "| seed | role | " + " | ".join(budgets) + " |",
              "|---|---|" + "---|" * len(budgets)]
    for s in rep["splits"]:
        for role in ("validation", "test"):
            lines.append(f"| {s['seed']} | {role} | "
                         + " | ".join(str(s[role][b]) for b in budgets) + " |")
    lines += ["", "Users eligible at L40 are the matched set for E2 (same users and test items at every budget)."]
    b = rep["background"]
    lines += ["", "## Background users (source of movie statistics)",
              f"- Background users: {b['users']} (all ineligible users + {c['background_frac']:.0%} of eligible users, partition seed {c['partition_seed']})",
              f"- Background ratings: {b['ratings']:,} on {b['movies_with_background_rating']:,} movies",
              f"- Share of evaluation users' labelled ratings on movies with >= 1 background rating: {b['eval_labelled_ratings_on_covered_movies']:.1%}",
              f"- Mean rating: background {b['background_mean_rating']} vs evaluation users {b['evaluation_mean_rating']}",
              f"- Evaluation-user ratings inside background statistics: {b['evaluation_ratings_in_background']} (must be 0)",
              "", "## Label balance by role (seed 0)",
              "| role | users | training-positive pool | test liked | test low-rated | liked share |",
              "|---|---|---|---|---|---|"]
    for role, v in rep["labels_by_role"].items():
        lines.append(f"| {role} | {v['users']} | {v['training_positive_pool']:,} | {v['test_liked']:,} | "
                     f"{v['test_low_rated']:,} | {v['test_liked_share']:.1%} |")
    lines += ["", f"## Feature quality (seed 0)", f"- Missing values after preprocessing: {rep['feature_nan_count']}",
              "", "| feature | background mean | background std | eval-movie mean | eval-movie std |",
              "|---|---|---|---|---|"]
    for f, v in rep["feature_scaling"].items():
        lines.append(f"| {f} | {v['background_mean']} | {v['background_std']} | {v['eval_movies_mean']} | {v['eval_movies_std']} |")
    lines += ["", "Genre flags stay 0/1; the three continuous features are z-scored on the background catalogue, "
              "so their background mean/std are 0/1 by construction."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Synthetic fixture (for tests and for Members 2-4 before real data is ready)
# --------------------------------------------------------------------------

def make_synthetic_movielens(n_users: int = 80, n_movies: int = 500,
                             seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MovieLens-shaped toy data with real per-user structure."""
    rng = np.random.default_rng(seed)
    all_genres = ["Action", "Adventure", "Sci-Fi", "Fantasy", "Drama", "Romance",
                  "Comedy", "Animation", "Children", "Crime", "Mystery", "Thriller", "Horror"]
    rows = []
    for mid in range(1, n_movies + 1):
        gs = rng.choice(all_genres, size=rng.integers(1, 4), replace=False)
        year = int(rng.integers(1960, 2019))
        title = f"Movie {mid} ({year})" if mid % 50 else f"Movie {mid}"  # some missing years
        rows.append((mid, title, "|".join(gs)))
    movies = pd.DataFrame(rows, columns=["movieId", "title", "genres"])
    G = genre_flags(movies).to_numpy(float)
    yr = movies["title"].map(parse_year).fillna(1990).to_numpy()
    yr = (yr - yr.mean()) / yr.std()
    quality = rng.normal(0, 0.5, n_movies)

    out = []
    for uid in range(1, n_users + 1):
        w = rng.normal(0, 1.5, G.shape[1])
        b = rng.normal(0, 1)
        util = G @ w + b * yr + quality + rng.normal(0, 0.7, n_movies)
        seen = rng.choice(n_movies, size=int(rng.integers(60, 200)), replace=False)
        z = (util[seen] - util[seen].mean()) / (util[seen].std() + 1e-9)
        stars = np.clip(np.round((3.2 + 1.2 * z) * 2) / 2, 0.5, 5.0)
        out += [(uid, int(m + 1), float(s), 1_500_000_000 + i) for i, (m, s) in enumerate(zip(seen, stars))]
    ratings = pd.DataFrame(out, columns=["userId", "movieId", "rating", "timestamp"])
    return clean(movies, ratings)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="MovieLens data audit / split check")
    ap.add_argument("--data-dir", default="data/ml-latest-small")
    ap.add_argument("--synthetic", action="store_true", help="use the synthetic fixture")
    ap.add_argument("--out", default="reports/data_audit.md")
    args = ap.parse_args(argv)

    if args.synthetic:
        movies, ratings = make_synthetic_movielens()
    else:
        movies, ratings = load_movielens(args.data_dir)
    rep = audit(movies, ratings, source="synthetic fixture" if args.synthetic else args.data_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(audit_markdown(rep))
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(audit_markdown(rep))
    print(f"wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
