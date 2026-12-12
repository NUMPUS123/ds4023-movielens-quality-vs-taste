# E2 - validation stage (PRELIMINARY, validation users only)

Run 2026-11-24 22:56:55; frozen configuration of 2026-11-19 17:56:37 (Hybrid distance full8, LQ ridge 100). Matched validation users eligible at L40: 50 (n per budget {10: 50, 20: 50, 40: 50}); seeds (0, 1, 2), averaged within user; identical held-out movies at every budget (asserted).

## User-level mean AUC by budget

| label | 10 | 20 | 40 |
|---|---|---|---|
| Euclidean full8 | 0.621 | 0.633 | 0.637 |
| Hybrid full8+q | 0.701 | 0.711 | 0.713 |
| LearnedQuad full8+q | 0.710 | 0.721 | 0.723 |
| Quality (mean_rating) | 0.684 | 0.684 | 0.684 |

## Paired differences by budget

| budget | comparison | n | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|
| L10 | Hybrid full8+q − Quality (mean_rating) | 50 | +0.018 | [+0.004, +0.033] | 28 / 22 |
| L10 | LearnedQuad full8+q − Hybrid full8+q | 50 | +0.008 | [-0.004, +0.022] | 25 / 25 |
| L10 | Hybrid full8+q − Euclidean full8 | 50 | +0.081 | [+0.042, +0.117] | 38 / 12 |
| L10 | LearnedQuad full8+q − Quality (mean_rating) | 50 | +0.026 | [+0.006, +0.047] | 28 / 20 |
| L20 | Hybrid full8+q − Quality (mean_rating) | 50 | +0.027 | [+0.005, +0.052] | 31 / 19 |
| L20 | LearnedQuad full8+q − Hybrid full8+q | 50 | +0.010 | [-0.000, +0.021] | 30 / 20 |
| L20 | Hybrid full8+q − Euclidean full8 | 50 | +0.077 | [+0.045, +0.107] | 38 / 11 |
| L20 | LearnedQuad full8+q − Quality (mean_rating) | 50 | +0.037 | [+0.012, +0.064] | 31 / 19 |
| L40 | Hybrid full8+q − Quality (mean_rating) | 50 | +0.029 | [+0.008, +0.053] | 34 / 16 |
| L40 | LearnedQuad full8+q − Hybrid full8+q | 50 | +0.011 | [-0.003, +0.025] | 30 / 19 |
| L40 | Hybrid full8+q − Euclidean full8 | 50 | +0.075 | [+0.043, +0.106] | 38 / 12 |
| L40 | LearnedQuad full8+q − Quality (mean_rating) | 50 | +0.040 | [+0.015, +0.066] | 32 / 18 |

## Per-user gain from more history (L40 − L10, same users and items)

| model | n | mean gain | 95% bootstrap CI |
|---|---|---|---|
| Hybrid full8+q | 50 | +0.011 | [+0.001, +0.023] |
| LearnedQuad full8+q | 50 | +0.014 | [+0.004, +0.024] |
| Euclidean full8 | 50 | +0.017 | [+0.005, +0.029] |

## Sample size vs user selection (Hybrid − Quality at L10)

| users | n | mean diff | 95% bootstrap CI |
|---|---|---|---|
| all_L10_eligible | 86 | +0.012 | [+0.002, +0.023] |
| matched_L40_users_at_L10 | 50 | +0.018 | [+0.004, +0.033] |

## Descriptive strata at L20 (Hybrid − Quality; seed-0 user attributes)

| stratifier | median | group | n_users | mean_delta | sd |
|---|---|---|---|---|---|
| n_neg | 23.000 | <= median | 26 | 0.019 | 0.075 |
| n_neg | 23.000 | > median | 24 | 0.036 | 0.094 |
| coverage | 0.942 | <= median | 25 | 0.035 | 0.102 |
| coverage | 0.942 | > median | 25 | 0.019 | 0.063 |

Strata are descriptive only (small groups, no adjustment).

Figures: reports/e2_validation_auc_by_budget.png, reports/e2_validation_paired_deltas.png
