"""Shared scoring for validation users (no labels enter any score)."""

import json
import sys

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402

import itemknn as K                                                  # noqa: E402
from official_models import make_official_model                     # noqa: E402

SCALES = json.loads((K.HERE / "outputs" / "scales.json").read_text())


def user_scores(split, uid, store, knn, r=None):
    """dict of score vectors for one validation user; labels are never read here."""
    r = SCALES["ratio_lq_over_cf"] if r is None else r
    u = split.users[uid]
    hist, cand = u.history(K.BUDGET), u.test_movie_ids
    Xh, Xt = split.X(hist), split.X(cand)
    lq = make_official_model("learned_quadratic_full8", store, budget=K.BUDGET, ridge=K.LQ_RIDGE).fit(Xh).score(Xt)
    quality = make_official_model("mean_rating").fit(Xh).score(Xt)
    cf = knn.score(hist, cand)
    out = {"quality": quality, "lq": lq, "cf": cf}
    out.update({a: K.blend(lq, cf, a, r) for a in K.ALPHAS})
    return out


def all_scores(splits, store, knn, r=None):
    return {(seed, uid): user_scores(s, uid, store, knn, r)
            for seed, s in splits.items() for uid in s.eligible_users(budget=K.BUDGET, role="validation")}
