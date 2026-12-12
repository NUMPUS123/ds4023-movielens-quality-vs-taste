# E2 - validation stage, pairwise revision (validation users only)

Run 2026-11-30 12:45:22; frozen configuration of 2026-11-30 12:45:00 (pairwise revision; Hybrid distance full8, Hybrid λ 0.001, LQ λ 0.01). Matched validation users eligible at L40: 50 (n per budget {10: 50, 20: 50, 40: 50}); seeds (0, 1, 2), averaged within user; identical held-out movies at every budget (asserted).

## User-level mean AUC by budget

| label | 10 | 20 | 40 |
|---|---|---|---|
| Euclidean full8 | 0.621 | 0.633 | 0.637 |
| Hybrid full8+q | 0.705 | 0.711 | 0.712 |
| LearnedQuad full8+q | 0.715 | 0.718 | 0.721 |
| Quality (mean_rating) | 0.684 | 0.684 | 0.684 |

## Paired differences by budget

| budget | comparison | n | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|
| L10 | Hybrid full8+q − Quality (mean_rating) | 50 | +0.021 | [+0.001, +0.044] | 29 / 21 |
| L10 | LearnedQuad full8+q − Hybrid full8+q | 50 | +0.010 | [+0.002, +0.019] | 28 / 19 |
| L10 | Hybrid full8+q − Euclidean full8 | 50 | +0.084 | [+0.052, +0.115] | 39 / 11 |
| L10 | LearnedQuad full8+q − Quality (mean_rating) | 50 | +0.031 | [+0.010, +0.055] | 31 / 19 |
| L20 | Hybrid full8+q − Quality (mean_rating) | 50 | +0.027 | [+0.005, +0.052] | 31 / 19 |
| L20 | LearnedQuad full8+q − Hybrid full8+q | 50 | +0.007 | [-0.001, +0.016] | 26 / 22 |
| L20 | Hybrid full8+q − Euclidean full8 | 50 | +0.078 | [+0.045, +0.108] | 38 / 11 |
| L20 | LearnedQuad full8+q − Quality (mean_rating) | 50 | +0.034 | [+0.010, +0.061] | 29 / 21 |
| L40 | Hybrid full8+q − Quality (mean_rating) | 50 | +0.029 | [+0.008, +0.052] | 33 / 16 |
| L40 | LearnedQuad full8+q − Hybrid full8+q | 50 | +0.009 | [-0.000, +0.020] | 26 / 24 |
| L40 | Hybrid full8+q − Euclidean full8 | 50 | +0.075 | [+0.042, +0.106] | 38 / 12 |
| L40 | LearnedQuad full8+q − Quality (mean_rating) | 50 | +0.037 | [+0.016, +0.060] | 33 / 16 |

## Per-user gain from more history (L40 − L10, same users and items)

| model | n | mean gain | 95% bootstrap CI |
|---|---|---|---|
| Hybrid full8+q | 50 | +0.007 | [+0.001, +0.014] |
| LearnedQuad full8+q | 50 | +0.006 | [-0.003, +0.015] |
| Euclidean full8 | 50 | +0.017 | [+0.005, +0.029] |

## Sample size vs user selection (Hybrid − Quality at L10)

| users | n | mean diff | 95% bootstrap CI |
|---|---|---|---|
| all_L10_eligible | 86 | +0.016 | [+0.001, +0.031] |
| matched_L40_users_at_L10 | 50 | +0.021 | [+0.001, +0.044] |

## Descriptive strata at L20 (Hybrid − Quality; seed-0 user attributes)

| stratifier | median | group | n_users | mean_delta | sd |
|---|---|---|---|---|---|
| n_neg | 23.000 | <= median | 26 | 0.019 | 0.073 |
| n_neg | 23.000 | > median | 24 | 0.036 | 0.093 |
| coverage | 0.942 | <= median | 25 | 0.035 | 0.101 |
| coverage | 0.942 | > median | 25 | 0.019 | 0.061 |

Strata are descriptive only (small groups, no adjustment).

Figures: reports/e2_validation_auc_by_budget.png, reports/e2_validation_paired_deltas.png
