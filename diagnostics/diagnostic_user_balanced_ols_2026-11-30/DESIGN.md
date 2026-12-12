# Diagnostic: user-balanced OLS training (validation only)

Written 2026-11-30, **before any user-balanced model was trained or scored**. Its SHA-256 is recorded in `design_hash.json`.

## Status

This is a **diagnostic, exploratory experiment**. It is not a replacement of the final project.

- The 67 validation users have already been used several times: the original selection, the rejected pairwise revision, and now this one. Any difference found here is therefore exploratory.
- A small validation gain would not show that the test result improves.
- No test user is scored, and E2 is not run.

Nothing in the final project changes:
- the folder `../ds4023_project_hybrid/`;
- E1/E2 results, report, deck, PDF, README, ZIP.

The original modules are imported read-only (Python run with `-B`, so no bytecode is written into the original folder). Every generated file goes into this folder. The protected files are hashed before (`hashes_before.sha256`) and after (`hashes_after.sha256`) the run. The archived pairwise attempt is not touched.

## The one change: row weights

Everything else is the original:

- the 8 features;
- the raw-rating least-squares objective;
- the Hybrid and Learned Quadratic formulas and the coefficient layout `[α, β, b]` / `[w₁..w₈, β, b]`;
- the user partition, background folds, Support/Query sets, seeds, eligibility rules, feature construction and leakage controls (`background_training.build_supervision`, unchanged).

For budget B = 20: U is the number of eligible background users (expected 130), N the number of Query rows (expected 12,517), and n_u the number of Query rows of user u. Each row of user u gets

```
s_i = N / (U · n_u)
```

So every user's total weight is N / U, and the weights sum to N (average row weight 1, as in the original).

```
θ̂ = argmin Σ_i s_i (x_iᵀθ − r_i)² + λ‖θ_{−b}‖²   →   (XᵀSX + λP) θ = XᵀS r
```

- P is the identity with the intercept entry set to 0, so the intercept is never penalised, as in `training.fit_coefficients`.
- With s ≡ 1 this is the original solver.
- There is no binary target, no pairwise loss, no new feature, no interest centres and no sign constraint.
- Because the total weight is still N, λ is on the same scale as the original ridge.

Only B = 20 coefficients are trained, because only L20 validation is evaluated.

## Comparisons (validation users eligible at L20: 67 expected; seeds 0, 1, 2)

AUC is averaged over seeds within each user. Paired differences are user-balanced minus original, with 95% percentile bootstrap intervals over users (10,000 resamples, seed 0, `evaluate.paired_user_comparison`) and counts of users improved, worsened and tied.

**A. Fixed-λ comparisons (no selection involved):**

1. **Primary:** user-balanced Learned Quadratic full8, λ = 100 − original Learned Quadratic full8, λ = 100.
2. **Secondary:** user-balanced Hybrid full8, λ = 0 − original Hybrid full8, λ = 0.
3. **Secondary:** at each λ ∈ {0, 10, 100, 1000}, user-balanced Learned Quadratic full8 − original Learned Quadratic full8 at the same λ.

**B. Validation-selected result, reported separately from A:**

- The user-balanced Learned Quadratic full8 λ is selected from **{0, 10, 100, 1000}** by the original rule: the highest validation user-level mean AUC, rounded to 6 decimals, with ties going to the smaller λ.
- It is compared with the original selected model, Learned Quadratic λ = 100.
- This comparison is biased in favour of the selected λ, because the same users chose it.
- The grid is not expanded after the results are seen.

**Baselines.** The original models are scored from the unchanged `artifacts/coefficients.json` with the unchanged scoring code, at full precision. They must reproduce the frozen original values within 1e-12:

- Learned Quadratic λ = 100: 0.7145802688566543;
- Hybrid full8: 0.7064664141312119.

**How results will be read.**

- No acceptance or replacement decision is made from this experiment. A further step, such as a test evaluation, needs a separate explicit instruction.
- "No useful improvement" means the primary paired difference is ≤ 0, or its interval is wide and centred near 0. In that case the project stays unchanged and this folder is the archive.

## Correctness checks (run before the validation comparison)

1. Every eligible user's total weight equals N / U.
2. Total weight = N, and the weights are computed from Query rows only.
3. With uniform weights, the solver reproduces `training.fit_coefficients` exactly, and the stored original B20 coefficients (Hybrid λ = 0; Learned Quadratic λ = 0, 10, 100, 1000).
4. The intercept is unpenalised: adding c to every rating shifts only b, by exactly c.
5. The coefficient layout and `make_official_model` / `fit()` / `score()` still work, and the store fingerprint equals the original.
6. Permuting every validation/test user's ratings over their own movies keeps the partition and leaves the movie features and the user-balanced coefficients bit-identical. So no validation or test rating enters training or the movie statistics.
7. All coefficients are finite, and retraining gives bit-identical results.
