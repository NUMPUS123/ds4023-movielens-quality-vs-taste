# Diagnostic: user-balanced OLS (L20 validation only) — no improvement, archived

**Status: exploratory diagnostic, 2026-11-30. Not adopted. The final project is unchanged.**

The 67 validation users have now been reused several times: the original selection, the rejected pairwise revision, and this run. Everything below is exploratory, and a validation difference of this size would not show that the test result changes. **No test user was scored, and E2 was not run.**

## What changed

Only the row weights of the original raw-rating ridge least squares changed. Each background Query row of user u gets s = N / (U·n_u), with N = 12,517 rows and U = 130 users at B20. So every user's total weight is N/U ≈ 96.28, and the total is N.

Everything else is the original: features, objective, formulas, partitions, folds, Support/Query, seeds, eligibility, and the unpenalised intercept. The design was written first: `DESIGN.md`, hash in `design_hash.json`.

## Results (67 validation users, seeds 0–2 averaged within user, full precision)

| Comparison | User-balanced | Original | Paired diff | 95% bootstrap CI | Improved / worsened / tied |
|---|---|---|---|---|---|
| **A · primary:** LQ full8, λ = 100 | 0.7082749 | 0.7145803 | **−0.0063** | [−0.0139, +0.0014] | 23 / 41 / 3 |
| A · Hybrid full8, λ = 0 | 0.7058550 | 0.7064664 | −0.0006 | [−0.0033, +0.0018] | 31 / 27 / 9 |
| A · LQ, λ = 0 | 0.7069202 | 0.7133098 | −0.0064 | [−0.0142, +0.0014] | 27 / 40 / 0 |
| A · LQ, λ = 10 | 0.7071268 | 0.7136450 | −0.0065 | [−0.0144, +0.0014] | 26 / 40 / 1 |
| A · LQ, λ = 1000 | 0.7096607 | 0.7116224 | −0.0020 | [−0.0086, +0.0046] | 34 / 31 / 2 |
| **B · selected:** user-balanced LQ λ = 1000 vs original selected λ = 100 | 0.7096607 | 0.7145803 | −0.0049 | [−0.0138, +0.0037] | 32 / 32 / 3 |

- **Original baselines:** recomputed from the unchanged `artifacts/coefficients.json`; they match the frozen values within 1.1e-16.
- **B (selection):** the user-balanced Learned Quadratic λ was chosen from the fixed grid {0, 10, 100, 1000} by the original rule, and λ = 1000 won. That is the edge of the grid. As required, the grid was not expanded. B is optimistic, because the same users chose λ.
- **Coefficients (B20, λ = 100):** user balancing mostly removes the sci-fi/fantasy weight (+0.300 → +0.024) and raises drama/romance (+0.570 → +0.768). For Hybrid, α/β changes from −0.188 to −0.163.

## Recommendation

**No useful improvement; keep the original project unchanged.**

- Every fixed-λ difference is negative. The primary one (−0.0063) has more users worse than better (41 vs 23), and its interval only just reaches above 0.
- So giving every background user equal weight does not help on these data. Heavy raters' rows appear to carry useful supervision.
- **Possible link to the pairwise attempt (hypothesis only):** the archived pairwise revision changed both the loss *and* this weighting. This run suggests the weighting by itself does not help. That fits, but does not prove, the view that the pairwise revision's shortfall was partly due to the weighting. The two experiments use different λ scales, so the effects cannot be separated.

No new report chapter, test evaluation or change to the deliverables follows from this run.

## Checks (all run)

**Correctness: 7 of 7 passed** (`outputs/check_log.txt`):
1. Equal user totals.
2. Total weight = N; the rows are background Query rows only.
3. Uniform weights reproduce `training.fit_coefficients` bit for bit, and the stored original coefficients exactly (|Δ| = 0).
4. The intercept is unpenalised (shifting the ratings moves only b).
5. Layout, keys, fingerprint and the `fit()` / `score()` interface are compatible.
6. Permuting all validation/test users' ratings leaves the partition, features, rows, weights and coefficients bit-identical.
7. Coefficients are finite, and retraining is reproducible.

The first run of check 3 failed only on bit-identity (3.4e-14), because NumPy used a different matrix-product routine. The solver was switched to the mathematically identical √s row scaling before any model was scored. The log of that run is kept.

**Integrity:**
- The 410 protected files are hash-identical before and after (`hashes_before.sha256`, `hashes_after.sha256`). They cover:
  - the final project folder;
  - the backup;
  - the pairwise archive;
  - `DS4023_project_final/` and its ZIP;
  - the deck and its PDF.
- No bytecode or other file was written into the final folder.

## Files

| Path | What it is |
|---|---|
| `DESIGN.md`, `design_hash.json` | design record and its pre-run hash |
| `ub_ols.py` | weights and weighted solver (imports the final modules read-only) |
| `check_correctness.py` | checks 1–7 |
| `run_validation.py` | the L20 validation comparison |
| `outputs/validation_summary.md`, `validation_results.json`, `validation_per_user.csv` | results |
| `outputs/coefficients_user_balanced_B20.json` | the user-balanced coefficients |
| `outputs/check_log.txt`, `check_log_attempt1_bitwise_mismatch.txt`, `run_log.txt` | logs |
| `hashes_before.sha256`, `hashes_after.sha256` | integrity of the protected files |

Reproduce from this folder, with the final project's data present:

```bash
python -B check_correctness.py
python -B run_validation.py
```
