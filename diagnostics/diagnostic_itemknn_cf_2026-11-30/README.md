# ItemKNN collaborative score added to the frozen Learned Quadratic score (validation only, exploratory)

**Question:** does item-based collaborative information add ranking value to the frozen original LQ λ=100? The original LQ is not retrained or replaced.

## Result on L20 validation

The 67 validation users have been used repeatedly before, so this is exploratory.

- **Selected blend α = 0.5** (chosen on these same users, so the estimate is optimistic): +0.0065 mean AUC over the original LQ, 95% bootstrap CI [−0.0017, +0.0139], 45 users improved / 18 worsened / 4 tied.
- **Descriptive verdict:** "potentially useful exploratory gain requiring fresh confirmation". This is a practical threshold, not statistical proof.
- **Other blends:** every positive α had a positive mean difference, and every CI includes 0. Intervals are descriptive, and multiple comparisons are uncorrected.
- **Pure collaborative score:** 0.656, below both Quality (0.687) and the LQ (0.715).
- **Coverage:** only 40.9% of candidate predictions get a non-zero collaborative score. That is 53.5% of liked candidates versus 31.8% of low-rated ones.
  - So part of any gain may come from the score favouring movies that background users liked at all (a popularity-like signal), not only from personal co-like structure. This was not separated here.
- **Before any use:** the result needs a fresh, independent confirmation.

The final project, report, deck, PDF, ZIP and earlier archives are unchanged.

## Files

| file | content |
|---|---|
| `DESIGN.md`, `design_hash.json`, `design_draft_hash.txt` | fixed design; the rules were drafted before any code ran, and the file was hashed after the background-only scales were added and before validation |
| `itemknn.py` | binary-like ItemKNN (cosine × n/(n+10), top-50 positive neighbours), the guard, the blend |
| `calibrate.py` → `outputs/scales.json`, `calibration_rows.csv` | background out-of-fold scale calibration |
| `evalcf.py` | per-user scoring (labels never read) |
| `tests/test_itemknn_cf.py` → `outputs/check_log.txt` | correctness checks 1–8 |
| `run_validation.py` → `outputs/validation_summary.md`, `validation_results.json`, `comparisons.csv` | results |
| `outputs/validation_per_user.csv`, `validation_per_user_seed.csv`, `coverage_per_user_seed.csv` | per-user AUCs and coverage |
| `hashes_before.sha256`, `hashes_after.sha256`, `protected_paths.txt` | integrity of 7,371 protected files (identical) |
| `MANIFEST.sha256`, `dependency_versions.txt`, `DIAGNOSTIC_LOG.md` | folder hashes, versions, log |

## Running it

Run with the original project next to this folder:

```bash
python -B calibrate.py
python -B tests/test_itemknn_cf.py
python -B run_validation.py
```
