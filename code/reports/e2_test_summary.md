# E2 - final test evaluation

Run 2026-12-12 13:53:59; frozen configuration of 2026-11-19 17:56:37 (Hybrid distance full8, LQ ridge 100). Matched test users eligible at L40: 122 (n per budget {10: 122, 20: 122, 40: 122}); seeds (0, 1, 2), averaged within user; identical held-out movies at every budget (asserted).

## User-level mean AUC by budget

| label | 10 | 20 | 40 |
|---|---|---|---|
| Euclidean full8 | 0.639 | 0.643 | 0.651 |
| Hybrid full8+q | 0.764 | 0.759 | 0.761 |
| LearnedQuad full8+q | 0.767 | 0.765 | 0.769 |
| Quality (mean_rating) | 0.756 | 0.756 | 0.756 |

## Paired differences by budget

| budget | comparison | n | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|
| L10 | Hybrid full8+q − Quality (mean_rating) | 122 | +0.008 | [+0.002, +0.014] | 75 / 45 |
| L10 | LearnedQuad full8+q − Hybrid full8+q | 122 | +0.003 | [-0.003, +0.009] | 61 / 58 |
| L10 | Hybrid full8+q − Euclidean full8 | 122 | +0.125 | [+0.104, +0.146] | 105 / 17 |
| L10 | LearnedQuad full8+q − Quality (mean_rating) | 122 | +0.012 | [+0.002, +0.021] | 68 / 53 |
| L20 | Hybrid full8+q − Quality (mean_rating) | 122 | +0.003 | [-0.005, +0.012] | 56 / 65 |
| L20 | LearnedQuad full8+q − Hybrid full8+q | 122 | +0.006 | [+0.000, +0.012] | 66 / 53 |
| L20 | Hybrid full8+q − Euclidean full8 | 122 | +0.116 | [+0.098, +0.134] | 107 / 15 |
| L20 | LearnedQuad full8+q − Quality (mean_rating) | 122 | +0.010 | [-0.001, +0.020] | 66 / 53 |
| L40 | Hybrid full8+q − Quality (mean_rating) | 122 | +0.006 | [-0.002, +0.014] | 60 / 60 |
| L40 | LearnedQuad full8+q − Hybrid full8+q | 122 | +0.008 | [+0.001, +0.015] | 69 / 48 |
| L40 | Hybrid full8+q − Euclidean full8 | 122 | +0.111 | [+0.094, +0.128] | 105 / 17 |
| L40 | LearnedQuad full8+q − Quality (mean_rating) | 122 | +0.013 | [+0.003, +0.024] | 69 / 49 |

## Per-user gain from more history (L40 − L10, same users and items)

| model | n | mean gain | 95% bootstrap CI |
|---|---|---|---|
| Hybrid full8+q | 122 | -0.002 | [-0.005, +0.000] |
| LearnedQuad full8+q | 122 | +0.002 | [-0.003, +0.007] |
| Euclidean full8 | 122 | +0.012 | [+0.004, +0.019] |

## Sample size vs user selection (Hybrid − Quality at L10)

| users | n | mean diff | 95% bootstrap CI |
|---|---|---|---|
| all_L10_eligible | 200 | +0.011 | [+0.006, +0.015] |
| matched_L40_users_at_L10 | 122 | +0.008 | [+0.002, +0.014] |

## Descriptive strata at L20 (Hybrid − Quality; seed-0 user attributes)

| stratifier | median | group | n_users | mean_delta | sd |
|---|---|---|---|---|---|
| n_neg | 18.000 | <= median | 62 | -0.005 | 0.043 |
| n_neg | 18.000 | > median | 60 | 0.012 | 0.049 |
| coverage | 0.953 | <= median | 61 | 0.011 | 0.059 |
| coverage | 0.953 | > median | 61 | -0.005 | 0.028 |

Strata are descriptive only (small groups, no adjustment).

Figures: reports/e2_test_auc_by_budget.png, reports/e2_test_paired_deltas.png
