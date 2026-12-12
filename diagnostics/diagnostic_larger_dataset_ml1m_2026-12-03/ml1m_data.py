"""Adapter: MovieLens-1M .dat files -> the project's (movies, ratings) frames, then the project's own data.clean."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
for p in (str(FINAL), str(HERE.parent / "diagnostic_recvae_2026-12-03"), str(HERE.parent / "diagnostic_itemknn_cf_2026-11-30")):
    if p not in sys.path:
        sys.path.append(p)

import pandas as pd                                                  # noqa: E402

import data                                                          # noqa: E402

SRC = HERE / "data_download" / "ml-1m"
SEEDS = (0, 1, 2)


def load():
    movies = pd.read_csv(SRC / "movies.dat", sep="::", engine="python", names=["movieId", "title", "genres"],
                         encoding="latin-1")
    movies["genres"] = movies["genres"].str.replace("Children's", "Children", regex=False)
    ratings = pd.read_csv(SRC / "ratings.dat", sep="::", engine="python", names=["userId", "movieId", "rating", "timestamp"])
    ratings["rating"] = ratings["rating"].astype(float)
    return data.clean(movies, ratings)


def load_all():
    movies, ratings = load()
    return movies, ratings, {s: data.make_split(movies, ratings, seed=s) for s in SEEDS}
