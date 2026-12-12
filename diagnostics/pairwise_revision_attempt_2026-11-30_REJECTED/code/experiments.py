"""Shared machinery for E1/E2: data, coefficients, freeze file, evaluation, plots.

Freeze protocol (pairwise revision, 2026-11-30; docs/pairwise_revision_design.md)
---------------------------------------------------------------------------------
1. ``python experiment_e1.py --stage validation``
   trains every pairwise coefficient for B10/B20/B40 (artifacts/coefficients_pairwise.json),
   evaluates validation users only, applies the pre-declared selection and acceptance
   rules (baseline: the original OLS coefficients, artifacts/coefficients.json) and
   writes artifacts/frozen_config_pairwise.json (selection, acceptance, sha256 of the
   coefficient file, the design record and the core code, data fingerprint).
2. ``python experiment_e1.py --stage test`` / ``python experiment_e2.py --stage test``
   refuse to run unless the revision was accepted, the frozen config exists and every
   hash matches. After the first test run a marker is written; later runs must pass
   ``--reproduce`` and are checked to give identical per-user AUCs.

The original OLS freeze (artifacts/frozen_config.json, coefficients.json, e1/e2_test_done.json)
is never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from background_training import TrainingConfig
from data import load_movielens, make_split
from evaluate import evaluate_users, paired_user_comparison, summarize
from official_models import make_official_model
from training import OBJ_OLS, OBJ_PAIRWISE, CoefficientStore, data_fingerprint, train_official

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "ml-latest-small"
ART = ROOT / "artifacts"
REP = ROOT / "reports"
DESIGN_FILE = ROOT / "docs" / "pairwise_revision_design.md"
COEF_FILE = ART / "coefficients_pairwise.json"
FROZEN_FILE = ART / "frozen_config_pairwise.json"
E1_MARKER = ART / "e1_test_done_pairwise.json"
E2_MARKER = ART / "e2_test_done_pairwise.json"
ORIG_COEF_FILE = ART / "coefficients.json"           # original OLS study (baseline only, never rewritten)
ORIG_FROZEN_FILE = ART / "frozen_config.json"
SEEDS = (0, 1, 2)
BUDGETS = (10, 20, 40)
MAIN_BUDGET = 20
LQ_LAMBDA_GRID = (0.0001, 0.001, 0.01, 0.1)          # learned_quadratic full8 (validation choice); no 0
HYBRID_LAMBDA = 0.001                                 # fixed modelling choice, not tuned
HYBRID_DISTANCES = ("full8", "content6", "content7")

SPECS = list(dict.fromkeys(
    [("hybrid", d, HYBRID_LAMBDA, False) for d in HYBRID_DISTANCES]
    + [("hybrid", "full8", r, False) for r in LQ_LAMBDA_GRID]          # sensitivity diagnostic only
    + [("learned_quadratic", "full8", r, False) for r in LQ_LAMBDA_GRID]
    + [("learned_quadratic", "content6", r, False) for r in LQ_LAMBDA_GRID]
))


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_all():
    movies, ratings = load_movielens(DATA_DIR)
    splits = {s: make_split(movies, ratings, seed=s) for s in SEEDS}
    return movies, ratings, splits


def background_identical(splits) -> bool:
    """Background users / ratings / features do not depend on the evaluation seed."""
    s0 = splits[SEEDS[0]]
    return all(s.background_users == s0.background_users
               and s.features.equals(s0.features) for s in splits.values())


def get_store(movies, ratings, splits, retrain=False) -> CoefficientStore:
    tcfg = TrainingConfig()
    fp = data_fingerprint(movies, ratings, splits[SEEDS[0]].config, tcfg)
    if COEF_FILE.exists() and not retrain:
        return CoefficientStore.load(COEF_FILE, expected_fingerprint=fp, expected_objective=OBJ_PAIRWISE)
    assert background_identical(splits), "background differs across seeds"
    store = train_official(movies, ratings, splits[SEEDS[0]], tcfg, specs=SPECS, budgets=BUDGETS,
                           objective=OBJ_PAIRWISE)
    store.save(COEF_FILE)
    return store


def get_original_store(movies, ratings, splits) -> CoefficientStore:
    """The original OLS coefficients (read-only baseline for the acceptance rule)."""
    fp = data_fingerprint(movies, ratings, splits[SEEDS[0]].config, TrainingConfig())
    return CoefficientStore.load(ORIG_COEF_FILE, expected_fingerprint=fp, expected_objective=OBJ_OLS)


def factory(name, store, budget, ridge=None):
    return lambda: make_official_model(name, store, budget=budget, ridge=ridge)


def run(splits, store, models: dict, role: str, budget: int, users_fn=None) -> pd.DataFrame:
    """models: label -> (official name, ridge). One per-user, per-seed AUC table."""
    frames = []
    for seed, split in splits.items():
        users = users_fn(split) if users_fn else split.eligible_users(budget=budget, role=role)
        assert all(split.users[u].role == role for u in users)
        for lab, (name, ridge) in models.items():
            frames.append(evaluate_users(split, factory(name, store, budget, ridge), users, budget, label=lab))
    return pd.concat(frames, ignore_index=True)


def comparisons(res, pairs, budget=None) -> list:
    out = []
    for a, b in pairs:
        c = paired_user_comparison(res, a, b, budget=budget)
        out.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()})
    return out


def fmt_table(summary: pd.DataFrame, cols=("label", "mean", "median", "sd", "se", "n_users")) -> str:
    s = summary[list(cols)].copy()
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in s.iterrows():
        body += "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    return head + body


def df_md(df: pd.DataFrame, digits=3) -> str:
    cols = list(df.columns)
    out = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return out


def fmt_comp(cs) -> str:
    out = "| comparison | n users | mean diff | 95% bootstrap CI | 95% t-CI | users better / worse |\n|---|---|---|---|---|---|\n"
    for c in cs:
        out += (f"| {c['a']} − {c['b']} | {c['n_users']} | {c['mean_diff']:+.3f} | "
                f"[{c['ci_boot'][0]:+.3f}, {c['ci_boot'][1]:+.3f}] | [{c['ci_t'][0]:+.3f}, {c['ci_t'][1]:+.3f}] | "
                f"{c['a_better']} / {c['b_better']} |\n")
    return out


def load_frozen(store_required=True) -> dict:
    if not FROZEN_FILE.exists():
        raise SystemExit(f"{FROZEN_FILE.name} missing: run `python experiment_e1.py --stage validation` first")
    fz = json.loads(FROZEN_FILE.read_text())
    if sha256_file(COEF_FILE) != fz["coefficients_sha256"]:
        raise SystemExit(f"{COEF_FILE.name} changed after the freeze - refusing to evaluate test users")
    if sha256_file(DESIGN_FILE) != fz["design_record_sha256"]:
        raise SystemExit("the design record changed after the freeze - refusing to evaluate test users")
    return fz


def check_test_allowed(fz, core_files):
    """Test stage: the revision must have been accepted and the core code must be unchanged."""
    if not fz["acceptance"]["accepted"]:
        raise SystemExit("the pairwise revision was NOT accepted on validation users - no test evaluation")
    changed = [f for f, h in fz["code_sha256"].items() if sha256_file(ROOT / f) != h]
    if changed or set(fz["code_sha256"]) != set(core_files):
        raise SystemExit(f"core code changed after the freeze: {changed} - refusing to score test users")


def guard_test_run(marker: Path, reproduce: bool):
    if marker.exists() and not reproduce:
        raise SystemExit(f"{marker.name} exists: the test set was already evaluated once. "
                         "Use --reproduce to rerun and verify identical results.")


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
