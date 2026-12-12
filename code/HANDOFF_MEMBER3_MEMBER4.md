# Handoff to Members 3 and 4 — E1 and E2 (corrected protocol, 2026-11-19)

The corrected pipeline is in place, and **E1 and E2 have already been run once on test users** with a configuration frozen on validation users. Your tasks are to:

- verify the shipped results;
- write report Sections 6–9 and the slides from them;
- run any additional analysis **on validation users only**, unless the group explicitly declares a new frozen study.

For further changes, update the documented revision provenance and verify retained results. The current revision preserves the original selection and coefficients. Do not silently edit `data.py`, `models.py`, `background_training.py`, `training.py`, `official_models.py`, `experiments.py` or the experiment scripts. The test runners compare their hashes with the freeze and stop if any changed.

## 0. Setup

```bash
pip install -r requirements.txt
bash scripts/get_data.sh
python run_tests.py                               # expect 45 passed, 0 failed
python experiment_e1.py --stage test --reproduce  # expect "reproduced: identical per-user AUCs"
python experiment_e2.py --stage test --reproduce
```

Rules:

1. The statistical unit is the user. Average seeds within each user first (`evaluate.summarize`, `evaluate.paired_user_comparison` do this).
2. Global coefficients come only from background users (`training.train_official`). Validation users only select configurations; test users are only for the frozen evaluation.
3. Do not report legacy in-sample exploratory results as corrected results.
4. Label every table with its sampling frame: role, budget, number of users, seeds.

## 1. Loading data, coefficients and models (Python)

```python
import experiments as X
from official_models import make_official_model
from evaluate import evaluate_users, summarize, paired_user_comparison

movies, ratings, splits = X.load_all()               # seeds 0, 1, 2
store = X.get_store(movies, ratings, splits)         # loads artifacts/coefficients.json (fingerprint-checked)
fz = X.load_frozen()                                 # the frozen selection
print(fz["selected"])                                # {'hybrid_distance': 'full8', 'learned_quadratic_ridge': 100.0}

split, b = splits[0], 20
u = split.users[split.eligible_users(budget=b, role="validation")[0]]
m = make_official_model("learned_quadratic_full8", store, budget=b, ridge=fz["selected"]["learned_quadratic_ridge"])
scores = m.fit(split.X(u.history(b))).score(split.X(u.test_movie_ids))
```

Model names: `mean_rating`, `popularity`, `euclidean` (untrained); `hybrid_full8`, `hybrid_content6`, `hybrid_content7`, `learned_quadratic_full8` (with `ridge=` 0 / 10 / 100 / 1000), `learned_quadratic_full8_nonneg`, `learned_quadratic_content6` (trained, need `store` and `budget`).

## 2. Member 3 — E1 (done; outputs to use)

| Output | File |
|---|---|
| per-user, per-seed AUC (with configs) | `reports/e1_results_per_user.csv` |
| model summary (user-level) | `reports/e1_summary.csv`, `reports/e1_test_summary.md` |
| pre-declared contrasts C1–C6 | `reports/e1_paired_comparisons.json` |
| figure | `reports/e1_models.png` |
| selection and diagnostics (validation) | `reports/e1_validation_summary.md` |

Write Section 6 from these. To add an ablation, use validation users, as below. It reuses the frozen coefficients and touches no test user:

```python
models = {"Quality": ("mean_rating", 0.0), "Hybrid content7": ("hybrid_content7", 0.0),
          "LQ ridge 1000": ("learned_quadratic_full8", 1000.0)}
val = X.run(splits, store, models, "validation", 20)
print(summarize(val))
print(paired_user_comparison(val, "Hybrid content7", "Quality"))
```

## 3. Member 4 — E2 (done; outputs to use)

| Output | File |
|---|---|
| per-user AUC at L10/L20/L40, matched users, with a test-item hash | `reports/e2_results_per_user.csv` |
| summary | `reports/e2_summary.csv`, `reports/e2_test_summary.md` |
| paired deltas by budget, L40 − L10 gains, sample-frame check, strata | `reports/e2_paired_deltas.json` |
| figures | `reports/e2_test_auc_by_budget.png`, `reports/e2_test_paired_deltas.png` |

Same users and test items at every budget: `split.matched_users(role)` returns users eligible at L40. `experiment_e2.py` asserts that each (user, seed) has one test-item hash across budgets.

## 4. If the group decides to run a NEW frozen study

1. Change the design in the code, then run `python experiment_e1.py --stage validation`. This retrains, reselects and writes a new freeze.
2. Delete `artifacts/e1_test_done.json` and `artifacts/e2_test_done.json` only as part of that declared new study.
3. Run the two test stages once, and report both studies, saying which one came first.
