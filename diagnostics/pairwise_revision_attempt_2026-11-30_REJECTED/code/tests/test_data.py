"""Member 1 checks: label policy, nested histories, fixed test sets, leakage."""

import numpy as np
import pandas as pd

import data
from data import DataConfig, make_split, make_synthetic_movielens, parse_year

MOVIES, RATINGS = make_synthetic_movielens(n_users=80, n_movies=500, seed=0)


def test_parse_year():
    assert parse_year("Toy Story (1995)") == 1995
    assert parse_year("Babylon 5 (1994-1998) ") == 1994
    assert np.isnan(parse_year("Hyena Road"))


def test_genre_groups():
    m = pd.DataFrame({"movieId": [1, 2, 3],
                      "genres": ["Action|Comedy", "(no genres listed)", "Horror|Romance"]})
    f = data.genre_flags(m)
    assert f.loc[1].tolist() == [1, 0, 0, 1, 0]
    assert f.loc[2].sum() == 0
    assert f.loc[3].tolist() == [0, 0, 1, 0, 1]


def test_label_policy_excludes_neutral():
    lab = data.label_ratings(RATINGS, DataConfig())
    assert set(lab.loc[lab.label == 1, "rating"]) <= {4.0, 4.5, 5.0}
    assert lab.loc[lab.label == 0, "rating"].max() <= 2.0
    assert not lab["rating"].between(2.5, 3.5).any()


def test_feature_matrix_shape_and_finite():
    s = make_split(MOVIES, RATINGS, seed=0)
    assert list(s.features.columns) == data.FEATURE_NAMES
    assert s.features.shape == (len(MOVIES), data.D)
    assert np.isfinite(s.features.to_numpy()).all()
    assert data.POPULARITY_INDEX == data.FEATURE_NAMES.index("popularity")


def test_nested_histories_and_fixed_test_set():
    s = make_split(MOVIES, RATINGS, seed=1)
    for uid in s.matched_users():
        u = s.users[uid]
        h10, h20, h40 = (set(u.history(b)) for b in (10, 20, 40))
        assert h10 < h20 < h40
        assert not h40 & set(u.test_movie_ids)          # train/test disjoint
        assert u.test_labels.sum() >= 5 and (1 - u.test_labels).sum() >= 3


def test_seeds_are_reproducible_and_different():
    a, b, c = (make_split(MOVIES, RATINGS, seed=x) for x in (3, 3, 4))
    uid = a.eligible_users()[0]
    assert np.array_equal(a.users[uid].train_pos_pool, b.users[uid].train_pos_pool)
    assert not np.array_equal(a.users[uid].train_pos_pool, c.users[uid].train_pos_pool)


def test_partition_is_fixed_across_seeds_and_disjoint():
    a, b = make_split(MOVIES, RATINGS, seed=0), make_split(MOVIES, RATINGS, seed=7)
    assert {u: s.role for u, s in a.users.items()} == {u: s.role for u, s in b.users.items()}
    val, test = set(a.eligible_users(role="validation")), set(a.eligible_users(role="test"))
    assert val and test and not val & test


def test_movie_statistics_use_background_users_only():
    s = make_split(MOVIES, RATINGS, seed=0)
    bg = set(s.background_users)
    assert bg and not bg & set(s.users)                         # disjoint from evaluation users
    assert set(s.background_ratings["userId"]) <= bg
    counts = s.background_ratings.groupby("movieId").size()
    mid = counts.index[0]
    assert np.isclose(s.raw_features.loc[mid, "popularity"], np.log1p(counts[mid]))
    assert s.train_ratings is s.background_ratings              # old name still works


def test_evaluation_ratings_cannot_change_features():
    """Change every evaluation user's rating values but keep their labels
    (so eligibility and the partition are unchanged): features must not move."""
    s0 = make_split(MOVIES, RATINGS, seed=0)
    alt = RATINGS.copy()
    m = alt["userId"].isin(set(s0.users))
    r = alt.loc[m, "rating"]
    alt.loc[m, "rating"] = np.where(r >= 4, 5.0, np.where(r <= 2, 0.5, 3.0))
    s1 = make_split(MOVIES, alt, seed=0)
    assert s0.background_users == s1.background_users
    assert np.allclose(s0.features.to_numpy(), s1.features.to_numpy())
    # control: changing BACKGROUND ratings does move the features
    alt2 = RATINGS.copy()
    alt2.loc[alt2["userId"].isin(s0.background_users), "rating"] = 5.0
    s2 = make_split(MOVIES, alt2, seed=0)
    assert not np.allclose(s0.features.to_numpy(), s2.features.to_numpy())


def test_three_way_partition():
    s = make_split(MOVIES, RATINGS, seed=0)
    roles = {u.role for u in s.users.values()}
    assert roles == {"validation", "test"}
    ex = s.exclusions
    assert ex["background_users"] + ex["validation_users"] + ex["test_users"] == ex["users_total"]


def test_audit_runs():
    rep = data.audit(MOVIES, RATINGS, seeds=(0,))
    md = data.audit_markdown(rep)
    assert rep["n_ratings"] == len(RATINGS)
    assert "Eligibility" in md and "| 0 | test |" in md


# ---------------- rev3: explicit protocol checks ----------------

def test_threshold_boundaries():
    r = pd.DataFrame({"userId": 1, "movieId": range(1, 9),
                      "rating": [0.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]})
    lab = data.label_ratings(r, DataConfig()).set_index("rating")["label"]
    assert lab.to_dict() == {0.5: 0, 2.0: 0, 4.0: 1, 4.5: 1, 5.0: 1}


def test_test_items_are_explicitly_rated_with_matching_label():
    """Unrated movies never appear as negatives (or anywhere in the test set)."""
    s = make_split(MOVIES, RATINGS, seed=2)
    r = RATINGS.set_index(["userId", "movieId"])["rating"]
    for uid, u in s.users.items():
        stars = r.loc[[(uid, m) for m in u.test_movie_ids]].to_numpy()
        assert np.all((stars >= 4) == (u.test_labels == 1))
        assert np.all((stars <= 2) == (u.test_labels == 0))
        hist = r.loc[[(uid, m) for m in u.history()]].to_numpy()
        assert np.all(hist >= 4)


def test_split_is_fully_reproducible():
    a, b = make_split(MOVIES, RATINGS, seed=5), make_split(MOVIES, RATINGS, seed=5)
    assert np.allclose(a.features.to_numpy(), b.features.to_numpy())
    for uid in a.users:
        ua, ub = a.users[uid], b.users[uid]
        assert np.array_equal(ua.test_movie_ids, ub.test_movie_ids)
        assert np.array_equal(ua.test_labels, ub.test_labels)
        for bud in (10, 20, 40):
            if ua.eligible(bud):
                assert np.array_equal(ua.history(bud), ub.history(bud))


def test_scaler_uses_background_catalogue_only():
    s = make_split(MOVIES, RATINGS, seed=0)
    cat = s.features.loc[s.features.index.isin(s.background_ratings["movieId"])]
    for c in data.CONTINUOUS_COLS:
        assert abs(cat[c].mean()) < 1e-9 and abs(cat[c].std(ddof=0) - 1) < 1e-9
    assert set(np.unique(s.features[data.GENRE_COLS].to_numpy())) <= {0.0, 1.0}
