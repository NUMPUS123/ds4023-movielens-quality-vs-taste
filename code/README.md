# DS4023 — When Does Personalized Preference Help Beyond Global Movie Quality?

A limited-feedback study on MovieLens ml-latest-small. Global movie quality (background mean rating) is compared with personalized distance from a user's 10–40 liked movies (Euclidean), their combination (Hybrid), and a feature-weighted Learned Quadratic score. Global coefficients are learned only from background users, with user-level cross-fitting and disjoint Support/Query rows. E1 and E2 have been run once on test users after a validation-only freeze.

This package is the 2026-11-24 maintenance revision. See `REMOVAL_NOTES.md` for the removed historical model and preserved original freeze. The retained model selection and coefficients are unchanged.

## Start here

| File | Content |
|---|---|
| `reports/report_draft.md` | research report draft with E1/E2 results |
| `MODEL_TRAINING_PROTOCOL.md` | exact training / selection / freeze protocol |
| `CHANGELOG_FINAL.md` | every file and function changed vs the 2026-11-19 baseline, and why |
| `HANDOFF_MEMBER3_MEMBER4.md` | how to reproduce and extend E1/E2 |
| `reports/e1_test_summary.md`, `reports/e2_test_summary.md` | final test results (frozen) |
| `reports/e1_validation_summary.md`, `reports/e2_validation_summary.md` | preliminary validation results, coefficients, diagnostics |

## Code

```
data.py                  users (background / validation / test), 8-D features, labels, splits   
models.py, evaluate.py   quality / distance baselines; ROC-AUC and user-level paired statistics         
background_training.py   Part 1: K-fold background cross-fitting, Support/Query supervision rows
training.py              Part 2: the ONE official coefficient trainer + CoefficientStore
official_models.py       make_official_model(): every E1/E2 model behind fit()/score()
hybrid_models.py         Hybrid/Linear classes (formulas unchanged; no silent default coefficients)
experiments.py           freeze, test-run guard, shared evaluation
experiment_e1.py         E1 (validation -> freeze -> one test run)
experiment_e2.py         E2 (L10/L20/L40 on matched users)
tests/                   45 tests (python run_tests.py)
artifacts/               coefficients.json, frozen_config.json, test-run markers
other *.py               EXPLORATORY / PRE-FIX scripts from 11-18/19 (legacy in-sample training; not official)
```

## Installation and reproduction

Python ≥ 3.10 with numpy, pandas and matplotlib.

```bash
pip install -r requirements.txt
bash scripts/get_data.sh                          # run inside this folder; downloads MovieLens ml-latest-small
python run_tests.py                               # 45 passed, 0 failed
python experiment_e1.py --stage test --reproduce  # re-runs the one-time test evaluation and verifies it
python experiment_e2.py --stage test --reproduce
```

`artifacts/` already holds the frozen configuration, so the test stages above only verify the shipped results. Running `--stage validation` again overwrites the freeze. Do this only for a deliberate new study, and report it as such.

Fixed settings: partition seed 2026; evaluation seeds 0, 1, 2; background folds K = 5 (seed 2027); Support order seed 2028; budgets 10 / 20 / 40; labels ≥ 4 / ≤ 2.

## Main results (test users, frozen)

| L20, 173 users | AUC | vs Quality |
|---|---|---|
| Quality only (background mean rating) | 0.749 | — |
| Hybrid full8 + q | 0.754 | +0.006 [−0.001, +0.013] |
| Learned Quadratic full8 + q | 0.764 | +0.015 [+0.006, +0.024] |
| Euclidean full8 | 0.664 | −0.085 [−0.107, −0.061] |

The table shows user-level means with 95% bootstrap CIs over users. E2 (122 matched users) shows no clear growth of the personalized increment from L10 to L40.

Dataset: Harper & Konstan (2015), https://doi.org/10.1145/2827872. The data is not redistributed in this package (GroupLens licence).
