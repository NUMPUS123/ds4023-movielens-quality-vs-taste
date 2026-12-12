# CHANGELOG — original 2026-11-19 release

Historical record: the descriptions and test count below refer to the original release. The current 2026-11-24 maintenance revision is documented in `REMOVAL_NOTES.md`; current checks are in `reports/test_log.txt`. Some historical files listed below were retired.

Baseline: `ds4023_project_handoff_2026-11-19.zip`, used unmodified as the starting point. Scope: Part 1 (background cross-fitted supervision data), Part 2 (one official trainer), then E1/E2. **No scoring formula was changed.** `HybridModel.score`, `LinearRegressionModel.score`, every model in `models.py`, and the learned-metric formula are as in the baseline.

## New files

| File | What | Why |
|---|---|---|
| `background_training.py` | `TrainingConfig`, `background_folds`, `oof_feature_sets`, `support_order`, `support_query`, `build_supervision`, `scaler_report` | Part 1: K = 5 user-level cross-fitted movie features (fix C) and disjoint, nested Support/Query rows (fix A), with logging |
| `training.py` | `design_matrix`, `fit_coefficients` (OLS / ridge / NNLS), `train_official`, `CoefficientStore` (save, load with fingerprint check), `data_fingerprint` | Part 2: the single official coefficient trainer, separate per budget |
| `official_models.py` | `make_official_model`, `HybridSubsetModel` (content6/7 distance), `LearnedQuadraticModel` (the learned-metric formula as a class) | One interface for every E1/E2 model; trained models require a store and a budget |
| `experiments.py`, `experiment_e1.py`, `experiment_e2.py` | freeze / test-guard machinery, E1 and E2 runners | E1/E2 with validation-only selection, a hash-checked freeze, a run-once test guard and `--reproduce` |
| `tests/test_official.py` | 13 tests | leakage boundaries, Support/Query, trainer, store, formulas, synthetic end-to-end run |
| `MODEL_TRAINING_PROTOCOL.md` | auditable protocol | required deliverable |
| `artifacts/coefficients.json`, `artifacts/frozen_config.json`, `artifacts/e*_test_done.json` | trained coefficients, freeze, run-once markers | provenance |
| `reports/e1_*`, `reports/e2_*`, `reports/test_log.txt` | E1/E2 validation (preliminary) and test outputs, figures, test log | results |

## Changed files

| File | Change | Why |
|---|---|---|
| `hybrid_models.py` | `coef=None` now raises in `HybridModel`, `LinearRegressionModel` (constructors only). `DEFAULT_COEF` is kept, aliased as `LEGACY_DEFAULT_COEF`. `learn_coefficients(..., legacy=False)` raises unless `legacy=True` | stop silent use of in-sample coefficients (fix E); no stale official trainer (fix P0-C) |
| `fit_hybrid.py` | `fit_hybrid(..., legacy=False)` raises unless `legacy=True`; its own `main()` passes `legacy=True` | same |
| `learned_metric.py` | `fit_metric(..., legacy=False)` likewise | same |
| `collaborative_cf*.py`, `learned_metric_report.py`, `reproduce_models.py` | call legacy trainers with `legacy=True` | the exploratory scripts still run, explicitly marked as legacy |
| 19 exploratory scripts | docstring starts with "EXPLORATORY / PRE-FIX" | not part of the official pipeline |
| `tests/test_hybrid_models.py` | explicit coefficients in 2 tests; `legacy=True` in 1; new `test_no_silent_legacy_coefficients` | the old tests relied on the silent default |
| `run_tests.py` | registers `test_official` | — |
| `reports/report_draft.md` | rewritten: new research question, protocol, methods, E1/E2 results | the report must match the code (P0-F) |
| `reports/exploration_summary_2026-11-18.md` | header marks it exploratory/pre-fix | its numbers were produced under the legacy protocol |
| `README.md`, `HANDOFF_MEMBER3_MEMBER4.md`, `docs/member1_background_data.md`, `docs/member2_method_notes.md` | updated | consistency |

## Unchanged

`data.py`, `models.py`, `evaluate.py`, `diagnostics_member2.py`, the data partition, label rules, seeds and all scoring formulas.

## Verification

- Tests: **58 passed, 0 failed** (original release log): 15 data, 23 models, 7 hybrid (3 updated, 1 new), 13 official (new).
- Synthetic end-to-end run: `tests/test_official.py::test_end_to_end_synthetic_smoke` runs without MovieLens.
- E1/E2 test stages each ran once after the freeze; `--reproduce` gives identical per-user AUCs.
