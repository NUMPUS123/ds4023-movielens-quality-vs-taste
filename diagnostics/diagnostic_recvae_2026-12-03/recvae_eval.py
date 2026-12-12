"""Scoring evaluated (validation) users with a final checkpoint (DESIGN.md section 8). Labels are never read here."""

import sys

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

import recvae as R                                                   # noqa: E402
from official_models import make_official_model                     # noqa: E402

CK = R.HERE / "checkpoints"


def load(config, seed):
    ck = torch.load(CK / f"recvae_{config}_seed{seed}.pt", weights_only=False)
    return ck, R.load_model(ck)


class Vocab:
    """movieId <-> column map stored in a checkpoint."""

    def __init__(self, items):
        self.items = np.asarray(items, dtype=np.int64)
        self.col = {int(m): j for j, m in enumerate(self.items)}

    vector = R.LikeMatrix.vector
    supported = R.LikeMatrix.supported
    columns = R.LikeMatrix.columns


def score_history(model, vocab, cal, history, candidates, q):
    """Scores for one candidate set from the permitted history only. Returns a dict (no labels)."""
    v = vocab.vector(history)
    empty = bool(v.sum() == 0)
    sup = vocab.supported(candidates)
    s = np.full(len(candidates), np.nan)
    if not empty:
        lp = R.log_pi_np(model, v[None, :])[0]
        cols = vocab.columns(candidates)
        s[sup] = lp[cols[sup]]
    return {"score": R.combine(s, q, sup, empty, cal), "recvae_logpi": s, "quality": np.asarray(q, float),
            "supported": sup, "empty_history": empty, "input": v}


def score_user(model, vocab, cal, split, uid):
    u = split.users[uid]
    h, c = u.history(R.BUDGET), u.test_movie_ids
    q = make_official_model("mean_rating").fit(split.X(h)).score(split.X(c))
    return score_history(model, vocab, cal, h, c, q)
