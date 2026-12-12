# Fine-grained genre extension — report (EXPLORATORY)

**Question.** Does keeping the individual MovieLens genre labels, rather than merging them into five groups, improve the value of personalisation beyond global movie quality?

**Status.** This is a follow-up exploratory experiment. The original E1/E2 test results had already been inspected, so the test users are not untouched, and these results are not a confirmatory test. About 126 paired intervals are reported (test + validation) with **no multiple-comparison correction**.

## 1. What was done

- **Base.** The no-PCA maintenance revision (`ds4023_project_hybrid_no_pca.zip`, SHA-256 `7b02595f…f9db5e4`). The extension lives in `extensions/fine_genre/` and only imports the original modules.
- **Originals untouched.** All 72 original files (code, coefficients, both freeze files, results, figures) hash identically before and after (`provenance/original_integrity_check.json`). The original 45 tests still pass.
- **Representation.** The 5 merged genre groups are replaced by 18 binary content-genre flags, `format_imax` and `genre_unknown`. The vocabulary comes from `movies.csv` metadata only.
  - IMAX is kept as a separate flag because it is a projection format, not a content genre.
  - "(no genres listed)" gets the unknown flag (34 movies).
  - Year, log popularity and smoothed mean rating are copied unchanged from the original `build_features`; they are equal to the original columns (asserted).
  - D = 23, with all indices derived from names.
- **Feature sets.** `all` (23) ↔ full8; `genres_year_pop` (22) ↔ content7; `genres_year` (21) ↔ content6. IMAX and unknown sit in the genre block.
- **Controlled elements.**
  - User partition, thresholds, seeds, history order, held-out items and eligibility all come from the unchanged `data.make_split`.
  - The background folds, Support/Query function and training-row rule are unchanged; the supervision rows are identical to the original rows (tested).
  - Model formulas and objective are unchanged. Coefficients are **retrained per budget** for the 23-D space; the old coefficients are never reused.
- **Selection.** Validation users only, original rules and grid, then a separate extension freeze (`artifacts/fine_frozen_config.json`) before any test user was scored. Run-once guard; `--reproduce` gives identical AUCs.

| Selection (validation, L20) | Original (coarse) | Extension (fine) |
|---|---|---|
| Hybrid distance set | full8 | **all** (0.7047 vs 0.7007 genres_year_pop, 0.6889 genres_year) |
| Learned-quadratic ridge | 100 | **0** (0.71765 vs 0.71763 at λ = 100 — a near tie) |

The selected **Hybrid** pipelines are therefore the same configuration in both representations. For **Learned Quadratic** they differ (λ 0 vs 100), so results are shown both as validation-selected pipelines and with identical hyperparameters.

**Checks.**
- Quality baseline per-user AUC identical to the original in all four result sets (max |Δ| = 0), and Popularity identical too.
- E1 users identical (173 test / 67 validation).
- E2 matched users identical (122 / 50), with identical held-out items across budgets and versus the original (item fingerprints match).
- Extension tests: 12 passed.

## 2. Results (test users; seeds averaged within user; 95% bootstrap over users, 10,000 resamples)

### E1, L20, 173 users

| Model | Coarse AUC | Fine AUC | Fine − coarse [95% CI] | Users better / worse |
|---|---|---|---|---|
| Quality only | 0.7486 | 0.7486 | 0 (identical) | — |
| Popularity | 0.6364 | 0.6364 | 0 (identical) | — |
| Euclidean (all vs full8) | 0.6636 | 0.6587 | −0.0050 [−0.0100, −0.0002] | 60 / 102 |
| Hybrid all vs full8 *(also the selected pair)* | 0.7545 | 0.7553 | +0.0008 [−0.0010, +0.0027] | 72 / 83 |
| Hybrid genres_year_pop vs content7 | 0.7533 | 0.7547 | +0.0013 [−0.0006, +0.0033] | 81 / 70 |
| Hybrid genres_year vs content6 | 0.7489 | 0.7492 | +0.0003 [−0.0009, +0.0015] | 77 / 72 |
| LearnedQuad λ = 100 vs λ = 100 | 0.7639 | 0.7701 | +0.0062 [+0.0018, +0.0107] | 99 / 63 |
| LearnedQuad λ = 0 vs λ = 0 | 0.7649 | 0.7708 | +0.0059 [+0.0009, +0.0108] | 96 / 62 |
| LearnedQuad nonneg vs nonneg | 0.7649 | 0.7692 | +0.0043 [−0.0002, +0.0088] | 94 / 70 |
| LearnedQuad genres_year vs content6 | 0.7580 | 0.7634 | +0.0054 [−0.0004, +0.0109] | 103 / 64 |
| **Selected LearnedQuad** (fine λ = 0 vs coarse λ = 100) | 0.7639 | 0.7708 | +0.0069 [+0.0021, +0.0118] | 101 / 61 |

| Personalised − Quality (L20) | Coarse | Fine |
|---|---|---|
| Hybrid (all / full8) | +0.0059 [−0.0008, +0.0130] | +0.0067 [−0.0002, +0.0141] |
| Hybrid genres_year_pop / content7 | +0.0048 [−0.0019, +0.0117] | +0.0061 [−0.0011, +0.0135] |
| Hybrid genres_year / content6 | +0.0004 [−0.0022, +0.0030] | +0.0007 [−0.0019, +0.0033] |
| LearnedQuad λ = 100 | +0.0153 [+0.0064, +0.0243] | +0.0216 [+0.0124, +0.0311] |
| LearnedQuad λ = 0 | +0.0164 [+0.0069, +0.0258] | +0.0223 [+0.0125, +0.0324] |
| LearnedQuad nonneg | +0.0164 [+0.0069, +0.0258] | +0.0206 [+0.0107, +0.0310] |
| LearnedQuad genres_year / content6 | +0.0095 [+0.0027, +0.0169] | +0.0148 [+0.0077, +0.0222] |
| Euclidean | −0.0849 [−0.1072, −0.0611] | −0.0899 [−0.1124, −0.0664] |

### E2, matched users (122), identical items at L10 / L20 / L40

| Fine − coarse | L10 | L20 | L40 |
|---|---|---|---|
| Selected LearnedQuad (fine λ = 0 vs coarse λ = 100) | +0.0072 [+0.0026, +0.0121] | +0.0067 [+0.0018, +0.0118] | +0.0065 [+0.0013, +0.0120] |
| LearnedQuad λ = 100 vs λ = 100 | +0.0070 [+0.0028, +0.0115] | +0.0064 [+0.0021, +0.0106] | +0.0052 [+0.0010, +0.0094] |
| Hybrid all vs full8 (selected = identical) | −0.0001 [−0.0018, +0.0016] | −0.0001 [−0.0024, +0.0023] | +0.0006 [−0.0015, +0.0027] |
| Euclidean | −0.0036 [−0.0082, +0.0012] | −0.0015 [−0.0066, +0.0038] | −0.0023 [−0.0070, +0.0027] |

| Personalised − Quality | L10 | L20 | L40 |
|---|---|---|---|
| Fine LearnedQuad (λ = 0) | +0.0187 [+0.0086, +0.0291] | +0.0162 [+0.0044, +0.0286] | +0.0199 [+0.0085, +0.0315] |
| Coarse LearnedQuad (λ = 100) | +0.0115 [+0.0023, +0.0210] | +0.0095 [−0.0010, +0.0203] | +0.0135 [+0.0032, +0.0239] |
| Fine Hybrid (all) | +0.0081 [+0.0019, +0.0148] | +0.0032 [−0.0053, +0.0123] | +0.0063 [−0.0015, +0.0145] |
| Coarse Hybrid (full8) | +0.0082 [+0.0022, +0.0145] | +0.0033 [−0.0048, +0.0119] | +0.0057 [−0.0019, +0.0136] |

### Validation (selection users; optimistically biased for the selected settings)

- E1 (67 users), fine − coarse:
  - selected Learned Quadratic +0.0031 [−0.0061, +0.0122];
  - Learned Quadratic λ = 100 +0.0030 [−0.0048, +0.0111];
  - Hybrid −0.0018 [−0.0059, +0.0019];
  - Euclidean −0.0067 [−0.0152, +0.0009].
- E2 (50 users), selected Learned Quadratic: +0.0065 / +0.0071 / +0.0096 at L10 / L20 / L40. Only the L40 interval excludes 0 ([+0.0008, +0.0189]).

Full tables: `results/comparison_summary.md`. Figures: `results/fig_e1_fine_minus_coarse.png`, `results/fig_e1_personalised_minus_quality.png`, `results/fig_e2_coarse_vs_fine.png`.

## 3. Discussion and Reflection

**What the data show, in this setting.** Sensitivity to genre granularity depends on the model.

- **Learned Quadratic, which gives each feature its own weight:** fine genres were associated with a small, consistent improvement of about +0.005 to +0.007 AUC. It appeared on test users at L20 and at all three E2 budgets. It appeared both for identical hyperparameters and for the validation-selected pipelines, and in most of these comparisons the 95% interval excludes 0. Correspondingly, the learned model's gain over Quality rises from about +0.015 to about +0.022 at L20.
- **Single-weight Hybrid:** no detectable change. Its fine − coarse intervals all contain 0 and are narrow (about ±0.002). Its gain over Quality stays about +0.006, with intervals that include 0 as in the original.
- **Plain Euclidean distance:** slightly *worse* with fine genres (−0.005 [−0.010, −0.0002] at E1; intervals include 0 in E2). This fits the view that adding 15 unweighted binary dimensions dilutes an unweighted distance.

Taken together, finer genre labels seem to help only when the model can weight genres individually. They did not change the conclusion that global quality carries most of the ranking signal.

**Why caution is needed.**

1. *Exploratory status.* The test users were inspected before this extension was designed, so the hypothesis was formed after seeing the original results. Selection still used validation users only, but this is not an untouched confirmatory test.
2. *No multiple-comparison correction* across about 126 intervals. Several intervals barely exclude 0, for example Euclidean's upper bound −0.0002 and LQ λ = 0's lower bound +0.0009.
3. *Not independent replications.* E2 at L20 reuses the same test users as E1 (the 122 matched users are a subset of the 173), and E2's budgets share users and items. The repeated pattern is consistency, not independent confirmation.
4. *Validation was weaker.* On the 67 validation users the Learned Quadratic difference was +0.003 with an interval including 0. Only E2 L40 validation (50 users) excluded 0.
5. *A CI containing 0 is not evidence of equivalence.* The Hybrid result shows no detectable difference at this sample size; it does not show that granularity is irrelevant for it.
6. *Interpretation of the weights.* About 10 of the 23 unconstrained weights are negative at each budget, mostly on rare genres, and the largest is on `genre_unknown` (≈ −1). The model is therefore a quadratic score, not a distance. The non-negative version gives a smaller, borderline gain (+0.0043 [−0.0002, +0.0088]). Part of the improvement may come from these sign-free terms rather than from "taste distance" in the usual sense.
7. *Scope.* One dataset (ml-latest-small); ranking held-out *rated* liked vs low-rated movies only; active users (eligibility rules); IMAX and unknown placed in the genre block by design. No causal claim is made, and the results should not be generalised beyond this setting.

**Bottom line.** Within this exploratory comparison, retaining individual genres modestly increased the value of the *feature-weighted* learned score beyond quality, left the single-weight Hybrid unchanged, and slightly reduced plain Euclidean performance. A confirmatory test would need fresh users or a pre-registered held-out set.
