"""Fine-grained genre representation (extension; original data.py is imported, never edited).

Vocabulary: fixed from movie METADATA (movies.csv genre strings), never from ratings.
    18 content genres (alphabetical) + format_imax + genre_unknown
    + release_year, popularity, mean_rating (copied unchanged from data.build_features)
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data  # noqa: E402  (original module, unchanged)

UNKNOWN_LABEL = "(no genres listed)"
FORMAT_LABELS = {"IMAX": "format_imax"}          # formats, not content genres
CONTINUOUS = ["release_year", "popularity", "mean_rating"]


@dataclass(frozen=True)
class FeatureSpace:
    names: tuple                       # all feature names, in column order
    content_genres: tuple              # genre_<label> columns
    sets: dict                         # named feature sets -> tuple of names

    @property
    def dim(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def dims(self, set_name: str) -> list:
        return [self.index(n) for n in self.sets[set_name]]

    @property
    def quality_index(self) -> int:
        return self.index("mean_rating")

    @property
    def popularity_index(self) -> int:
        return self.index("popularity")

    def fingerprint(self) -> str:
        return hashlib.sha256("|".join(self.names).encode()).hexdigest()[:12]


def genre_col(label: str) -> str:
    return "genre_" + label.lower().replace("-", "_").replace(" ", "_")


def make_space(movies: pd.DataFrame) -> FeatureSpace:
    """Fixed vocabulary from movie metadata only."""
    labels = sorted({g for gs in movies["genres"].fillna(UNKNOWN_LABEL).str.split("|") for g in gs})
    content = [g for g in labels if g != UNKNOWN_LABEL and g not in FORMAT_LABELS]
    genre_cols = [genre_col(g) for g in content]
    meta = [FORMAT_LABELS[f] for f in sorted(FORMAT_LABELS) if f in labels] + ["genre_unknown"]
    names = tuple(genre_cols + meta + CONTINUOUS)
    block = tuple(genre_cols + meta)
    sets = {
        "all": names,                                                    # analogue of full8
        "genres_year_pop": block + ("release_year", "popularity"),       # analogue of content7
        "genres_year": block + ("release_year",),                         # analogue of content6
    }
    return FeatureSpace(names, tuple(genre_cols), sets)


def fine_flags(movies: pd.DataFrame, space: FeatureSpace) -> pd.DataFrame:
    g = movies["genres"].fillna(UNKNOWN_LABEL).str.split("|")
    cols = {}
    for name in space.names:
        if name in CONTINUOUS:
            continue
        if name == "genre_unknown":
            cols[name] = g.apply(lambda gs: int(UNKNOWN_LABEL in gs))
        elif name in FORMAT_LABELS.values():
            lab = next(k for k, v in FORMAT_LABELS.items() if v == name)
            cols[name] = g.apply(lambda gs, l=lab: int(l in gs))
        else:
            cols[name] = g.apply(lambda gs, n=name: int(any(genre_col(x) == n for x in gs)))
    return pd.DataFrame(cols).set_index(movies["movieId"])


def build_fine_features(movies, stat_ratings, cfg, space: FeatureSpace):
    """(scaled, raw, scaler). Continuous columns are exactly data.build_features' columns."""
    scaled_c, raw_c, scaler = data.build_features(movies, stat_ratings, cfg)
    flags = fine_flags(movies, space).astype(float)
    scaled = pd.concat([flags, scaled_c[CONTINUOUS]], axis=1)[list(space.names)]
    raw = pd.concat([flags, raw_c[CONTINUOUS]], axis=1)[list(space.names)]
    return scaled, raw, scaler


def make_fine_split(movies, ratings, seed, space: FeatureSpace, cfg=None):
    """data.make_split unchanged (partition, labels, histories, held-out items), fine features swapped in."""
    split = data.make_split(movies, ratings, seed, cfg)
    feats, raw, scaler = build_fine_features(movies, split.background_ratings, split.config, space)
    assert np.allclose(feats[CONTINUOUS].to_numpy(), split.features[CONTINUOUS].to_numpy())
    return dataclasses.replace(split, features=feats, raw_features=raw, scaler=scaler)
