"""Correctness checks 1-8 of DESIGN.md section 6 (check 9 = protected-file hashes).

    python -B tests/test_rank_fusion.py        # log -> outputs/check_log.txt
"""

import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import rankfusion as RF                                              # noqa: E402
from evaluate import roc_auc, summarize                              # noqa: E402

ITEMKNN = RF.HERE.parent / "diagnostic_itemknn_cf_2026-11-30"
DF = RF.load_scores()
SAVED = json.loads((ITEMKNN / "outputs" / "validation_results.json").read_text())["means_full_precision"]
SAVED_PS = pd.read_csv(ITEMKNN / "outputs" / "validation_per_user_seed.csv")


def aucs(df, col):
    return pd.DataFrame([{"seed": s, "userId": u, "budget": 20, "label": col, "auc": roc_auc(g.label.to_numpy(), g[col].to_numpy())}
                         for (s, u), g in df.groupby(["seed", "userId"], sort=False)])


def check_1_alpha0_reproduces_lq():
    f, paths = RF.fuse_all(DF, 0.0)
    assert np.array_equal(f.to_numpy(), DF.lq_score.to_numpy()) and set(paths.values()) == {"alpha0"}
    a = aucs(DF.assign(r0=f), "r0").merge(SAVED_PS[SAVED_PS.label == "Original LQ λ=100 (frozen)"], on=["seed", "userId"])
    assert len(a) == 201 and (a.auc_x == a.auc_y).all()
    print("   α_rank=0 returns the LQ scores bit-for-bit; per-user-seed AUCs equal the saved original LQ AUCs (201 rows, exact)")


def check_2_percentiles_preserve_order_and_ties():
    n = 0
    for _, g in DF.groupby(["seed", "userId"], sort=False):
        for col in ("lq_score", "cf_raw"):
            s = g[col].to_numpy()
            p = RF.percentile(s)
            ds, dp = np.sign(s[:, None] - s[None, :]), np.sign(p[:, None] - p[None, :])
            assert np.array_equal(ds, dp)
            assert p.min() >= 0 and p.max() <= 1
            n += 1
    print(f"   sign(s_i − s_j) == sign(p_i − p_j) for every pair, both components, {n // 2} candidate sets; percentiles in [0, 1]")


def check_3_equal_cf_equal_percentile():
    groups = 0
    for _, g in DF.groupby(["seed", "userId"], sort=False):
        cf = g.cf_raw.to_numpy()
        p = RF.percentile(cf)
        for v in np.unique(cf):
            assert np.unique(p[cf == v]).size == 1
            groups += 1
    p = RF.percentile(np.array([0.3, 0.0, 0.0, 0.1, 0.0]))
    assert p[1] == p[2] == p[4] and np.allclose(p, [1.0, 0.25, 0.25, 0.75, 0.25])
    print(f"   every equal-CF group ({groups} groups incl. the zero groups) has one percentile; toy case [0.3,0,0,0.1,0] -> "
          "[1, .25, .25, .75, .25]")


def check_4_fallbacks():
    lq = np.array([0.5, 0.1, 0.9])
    for a in RF.ALPHAS[1:]:
        s, p = RF.fuse(lq, np.zeros(3), a)
        assert p == "cf_all_equal" and np.array_equal(s, lq)
        s, p = RF.fuse(np.array([0.7]), np.array([0.2]), a)
        assert p == "n<=1" and np.array_equal(s, [0.7])
    real = sum(np.all(g.cf_raw.to_numpy() == g.cf_raw.iloc[0]) for _, g in DF.groupby(["seed", "userId"]))
    _, paths = RF.fuse_all(DF, 0.25)
    assert sum(p == "cf_all_equal" for p in paths.values()) == real
    print(f"   all-equal CF -> original LQ; N≤1 -> original LQ; real all-equal-CF sets: {real}")


def check_5_row_shuffle_invariant():
    rng = np.random.default_rng(1)
    sh = DF.sample(frac=1.0, random_state=1).reset_index(drop=True)
    key = ["seed", "userId", "movieId"]
    for a in RF.ALPHAS:
        f1, _ = RF.fuse_all(DF, a)
        f2, _ = RF.fuse_all(sh, a)
        m = DF[key].assign(f=f1).merge(sh[key].assign(f=f2), on=key)
        assert len(m) == len(DF) and np.array_equal(m.f_x.to_numpy(), m.f_y.to_numpy())
    print("   shuffling all 13,560 rows: movie-level predictions identical after realignment at every α_rank")


def check_6_labels_do_not_matter():
    flipped = DF.assign(label=1 - DF.label)
    rnd = DF.assign(label=np.random.default_rng(2).integers(0, 2, len(DF)))
    for a in RF.ALPHAS:
        f = RF.fuse_all(DF, a)[0].to_numpy()
        assert np.array_equal(f, RF.fuse_all(flipped, a)[0].to_numpy()) and np.array_equal(f, RF.fuse_all(rnd, a)[0].to_numpy())
    print("   flipped and random labels: predictions identical at every α_rank")


def check_7_matches_previous_diagnostic():
    man = json.loads((RF.HERE / "outputs" / "export_manifest.json").read_text())
    assert man["verification"]["ALL_CHECKS_PASS"] and len(DF) == 13560 and DF.userId.nunique() == 67
    assert sorted(DF.seed.unique()) == [0, 1, 2] and not DF.duplicated(["seed", "userId", "movieId"]).any()
    for col, lab in (("lq_score", "Original LQ λ=100 (frozen)"), ("score_blend_a05", "Blend α=0.5")):
        m = float(summarize(aucs(DF, col)).iloc[0]["mean"])
        assert abs(m - SAVED[lab]) <= 1e-12, (lab, m, SAVED[lab])
    print(f"   export verified (manifest); 67 users × 3 seeds, 13,560 unique rows; original LQ mean and score-fusion mean "
          f"reproduce {SAVED['Original LQ λ=100 (frozen)']!r} and {SAVED['Blend α=0.5']!r} within 1e-12 via the original summarize()")


def check_8_deterministic_finite():
    for a in RF.ALPHAS:
        f1, f2 = RF.fuse_all(DF, a)[0].to_numpy(), RF.fuse_all(DF, a)[0].to_numpy()
        assert np.array_equal(f1, f2) and np.all(np.isfinite(f1))
    print("   repeated runs identical; all fused scores finite")


if __name__ == "__main__":
    passed = failed = 0
    for name in sorted(n for n in dir() if n.startswith("check_")):
        print(name, flush=True)
        try:
            globals()[name]()
            passed += 1
            print("   PASS", flush=True)
        except Exception:
            failed += 1
            print("   FAIL", flush=True)
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
