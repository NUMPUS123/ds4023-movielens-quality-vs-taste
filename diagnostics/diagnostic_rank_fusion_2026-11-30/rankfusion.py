"""Weighted rank fusion (DESIGN.md section 3). Labels are never an argument."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ds4023_project_hybrid"))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from scipy.stats import rankdata                                     # noqa: E402

ALPHAS = (0.0, 0.1, 0.25, 0.5)


def percentile(score: np.ndarray) -> np.ndarray:
    """Descending average rank (1 = best) -> (N - rank) / (N - 1)."""
    n = len(score)
    rank = rankdata(-np.asarray(score, dtype=float), method="average")
    return (n - rank) / (n - 1)


def fuse(lq: np.ndarray, cf: np.ndarray, alpha: float) -> tuple[np.ndarray, str]:
    """(fused scores, path) for one candidate set; path in {"alpha0", "n<=1", "cf_all_equal", "fused"}."""
    lq, cf = np.asarray(lq, dtype=float), np.asarray(cf, dtype=float)
    if alpha == 0:
        return lq, "alpha0"
    if len(lq) <= 1:
        return lq, "n<=1"
    if np.all(cf == cf[0]):
        return lq, "cf_all_equal"
    return (1 - alpha) * percentile(lq) + alpha * percentile(cf), "fused"


def load_scores():
    z = np.load(HERE / "outputs" / "validation_candidate_scores.npz")
    return pd.DataFrame({k: z[k] for k in z.files})


def fuse_all(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Rank-fusion score for every row (row order preserved); uses only lq_score and cf_raw."""
    out = pd.Series(np.nan, index=df.index)
    paths = {}
    for key, idx in df.groupby(["seed", "userId"], sort=False).groups.items():
        s, p = fuse(df.loc[idx, "lq_score"].to_numpy(), df.loc[idx, "cf_raw"].to_numpy(), alpha)
        out.loc[idx] = s
        paths[key] = p
    return out, paths
