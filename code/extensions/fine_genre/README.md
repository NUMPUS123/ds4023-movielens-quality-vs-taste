# Fine-grained genre extension (exploratory)

18 individual MovieLens genres + IMAX format flag + unknown-genre flag, in place of the 5 merged genre groups. Everything else is identical to the original study. Read `EXTENSION_REPORT.md` for the results and `DESIGN.md` for the change log, which was written before any experiment was run.

## Reproduce (from the project root, with `data/ml-latest-small/` present: `bash scripts/get_data.sh`)

```bash
python run_tests.py                                              # original tests: 45 passed
python extensions/fine_genre/run_tests.py                        # extension tests: 12 passed
python extensions/fine_genre/fine_experiments.py --stage test --reproduce   # verifies the frozen run (identical AUCs)
python extensions/fine_genre/fine_experiments.py --stage compare            # coarse vs fine tables
python extensions/fine_genre/make_figures.py                                # final figures
```

The extension was produced, in this order, by:
1. `--stage validation`: trains fine coefficients, selects on validation users and writes `artifacts/fine_frozen_config.json`.
2. `--stage test`: one guarded run of E1 and E2 on test users.
3. `--stage compare`, then `make_figures.py`.

Re-running `--stage validation` overwrites the extension freeze. Only do that as a declared new study.

## Files

| Path | Content |
|---|---|
| `fine_features.py`, `fine_training.py`, `fine_models.py`, `fine_experiments.py` | extension code (imports, never edits, the original modules) |
| `tests/test_fine_genre.py`, `run_tests.py` | dynamic dimensions, named indices, leakage, protocol identity, models |
| `artifacts/fine_coefficients.json` | per-budget fine coefficients with fingerprint and feature names |
| `artifacts/fine_frozen_config.json` | selected configuration, provenance, code / coefficient hashes |
| `artifacts/fine_test_done.json` | run-once marker |
| `results/fine_e1_*_per_user.csv`, `results/fine_e2_*_per_user.csv` | per-user, per-seed AUC (fine) |
| `results/compare_*_per_user_long.csv` | coarse + fine per-user AUC side by side |
| `results/compare_*_summary.csv`, `results/compare_*_paired.csv`, `results/comparison_summary.md` | summaries and all paired comparisons |
| `results/fig_*.png` | comparison figures |
| `provenance/` | original file hashes before, integrity check after, test logs |

## Later documentation update (2026-11-29)

After the extension was complete, `reports/report_draft.md` was edited (text only) to finish §8 Discussion and to add §9 (this follow-up), §10 Summary and §11 Project reflection. The pre-edit file is kept at `provenance/report_draft_before_summary_reflection.md`. `provenance/original_integrity_check.json` refers to the state before this edit. No code, coefficient, freeze, result or figure changed.
