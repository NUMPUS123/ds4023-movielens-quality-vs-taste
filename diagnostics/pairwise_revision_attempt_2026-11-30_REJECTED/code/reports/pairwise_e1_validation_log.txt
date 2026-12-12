# E1 - validation stage, pairwise revision (validation users only)

Run 2026-11-30 12:45:01. Budget L20; seeds (0, 1, 2); validation users eligible at L20: 67. **No test user was scored.** Selection used these same users, so the selected models are optimistically biased here. Exploratory revision: see docs/pairwise_revision_design.md.

## Selection (frozen in artifacts/frozen_config_pairwise.json)

| candidate | validation mean AUC (L20) |
|---|---|
| hybrid content6 | 0.688566 |
| hybrid content7 | 0.701766 |
| hybrid full8 | 0.706552 |
| lq lam=0.0001 | 0.708557 |
| lq lam=0.001 | 0.709824 |
| lq lam=0.01 | 0.712779 |
| lq lam=0.1 | 0.704746 |

Selected Hybrid distance: **full8** (λ_H = 0.001, fixed); selected learned-quadratic λ: **0.01**.

## Acceptance rule (full precision, same users, seeds and items)

| model | pairwise (selected) | original OLS (selected) | difference | rule met |
|---|---|---|---|---|
| Learned Quadratic | 0.7127793472 | 0.7145802689 | -0.0018009217 | False |
| Hybrid | 0.7065518764 | 0.7064664141 | +0.0000854623 | True |

Original baseline reproduced from artifacts/coefficients.json (frozen values 0.7145802688566543 / 0.7064664141312119, |Δ| ≤ 1e-12). **Revision accepted: False.**

## Revised − original, paired over validation users (descriptive)

| comparison | n users | mean diff | 95% bootstrap CI | 95% t-CI | users better / worse |
|---|---|---|---|---|---|
| LearnedQuad (pairwise, selected) − LearnedQuad full8+q [original OLS] | 67 | -0.002 | [-0.007, +0.004] | [-0.007, +0.004] | 30 / 32 |
| Hybrid (pairwise, selected) − Hybrid full8+q [original OLS] | 67 | +0.000 | [-0.000, +0.000] | [-0.000, +0.001] | 26 / 16 |

## All E1 models (validation, revised coefficients)

| label | mean | median | sd | se | n_users |
|---|---|---|---|---|---|
| LearnedQuad full8+q | 0.713 | 0.717 | 0.148 | 0.018 | 67 |
| Hybrid full8+q | 0.707 | 0.727 | 0.149 | 0.018 | 67 |
| Hybrid content7+q | 0.702 | 0.697 | 0.152 | 0.019 | 67 |
| LearnedQuad content6+q | 0.699 | 0.699 | 0.151 | 0.018 | 67 |
| Hybrid content6+q | 0.689 | 0.678 | 0.154 | 0.019 | 67 |
| Quality (mean_rating) | 0.687 | 0.706 | 0.162 | 0.020 | 67 |
| Euclidean full8 | 0.622 | 0.584 | 0.142 | 0.017 | 67 |
| Popularity | 0.614 | 0.624 | 0.149 | 0.018 | 67 |

## Pre-declared contrasts (validation)

| comparison | n users | mean diff | 95% bootstrap CI | 95% t-CI | users better / worse |
|---|---|---|---|---|---|
| Hybrid full8+q − Quality (mean_rating) | 67 | +0.020 | [+0.003, +0.039] | [+0.001, +0.038] | 37 / 28 |
| LearnedQuad full8+q − Hybrid full8+q | 67 | +0.006 | [-0.001, +0.014] | [-0.001, +0.014] | 36 / 28 |
| Hybrid full8+q − Hybrid content6+q | 67 | +0.018 | [+0.004, +0.034] | [+0.003, +0.033] | 37 / 26 |
| Euclidean full8 − Quality (mean_rating) | 67 | -0.065 | [-0.107, -0.022] | [-0.109, -0.021] | 22 / 44 |
| LearnedQuad full8+q − Quality (mean_rating) | 67 | +0.026 | [+0.007, +0.046] | [+0.006, +0.046] | 37 / 30 |

## Hybrid λ sensitivity (diagnostic only; never used for selection or acceptance)

| Hybrid full8 λ | validation mean AUC |
|---|---|
| 0.0001 | 0.706622 |
| 0.001 (fixed λ_H) | 0.706552 |
| 0.01 | 0.706047 |
| 0.1 | 0.706346 |

## Trained coefficients (background cross-fitted, per budget; pairwise objective)

| model | B | λ | coefficients (bias last, = 0) | users / pairs | Newton it. | ‖grad‖ | train pair AUC |
|---|---|---|---|---|---|---|---|
| hybrid content6 | 10 | 0.001 | -0.1202, +0.6002, +0.0000 | 203 / 521692 | 5 | 2.7e-14 | 0.7095 |
| hybrid content6 | 20 | 0.001 | -0.1219, +0.5428, +0.0000 | 130 / 487903 | 5 | 5.4e-13 | 0.7115 |
| hybrid content6 | 40 | 0.001 | -0.1453, +0.5112, +0.0000 | 82 / 425082 | 5 | 1.1e-15 | 0.7122 |
| hybrid content7 | 10 | 0.001 | -0.0813, +0.5968, +0.0000 | 203 / 521692 | 5 | 3.2e-14 | 0.7188 |
| hybrid content7 | 20 | 0.001 | -0.0752, +0.5370, +0.0000 | 130 / 487903 | 5 | 1.1e-14 | 0.7121 |
| hybrid content7 | 40 | 0.001 | -0.0659, +0.5135, +0.0000 | 82 / 425082 | 5 | 2.2e-15 | 0.7120 |
| hybrid full8 | 10 | 0.0001 | -0.0856, +0.5170, +0.0000 | 203 / 521692 | 5 | 1.2e-11 | 0.7130 |
| hybrid full8 | 20 | 0.0001 | -0.0850, +0.4601, +0.0000 | 130 / 487903 | 5 | 2.7e-12 | 0.7103 |
| hybrid full8 | 40 | 0.0001 | -0.0814, +0.4673, +0.0000 | 82 / 425082 | 5 | 7.5e-15 | 0.7114 |
| hybrid full8 | 10 | 0.001 | -0.0857, +0.5150, +0.0000 | 203 / 521692 | 5 | 1.1e-11 | 0.7126 |
| hybrid full8 | 20 | 0.001 | -0.0851, +0.4585, +0.0000 | 130 / 487903 | 5 | 2.6e-12 | 0.7100 |
| hybrid full8 | 40 | 0.001 | -0.0814, +0.4659, +0.0000 | 82 / 425082 | 5 | 1.1e-14 | 0.7114 |
| hybrid full8 | 10 | 0.01 | -0.0862, +0.4962, +0.0000 | 203 / 521692 | 5 | 5.4e-12 | 0.7127 |
| hybrid full8 | 20 | 0.01 | -0.0856, +0.4432, +0.0000 | 130 / 487903 | 5 | 1.4e-12 | 0.7115 |
| hybrid full8 | 40 | 0.01 | -0.0813, +0.4526, +0.0000 | 82 / 425082 | 5 | 3.7e-15 | 0.7107 |
| hybrid full8 | 10 | 0.1 | -0.0896, +0.3732, +0.0000 | 203 / 521692 | 5 | 4.0e-14 | 0.7160 |
| hybrid full8 | 20 | 0.1 | -0.0894, +0.3392, +0.0000 | 130 / 487903 | 5 | 2.9e-14 | 0.7051 |
| hybrid full8 | 40 | 0.1 | -0.0805, +0.3586, +0.0000 | 82 / 425082 | 5 | 6.7e-16 | 0.7052 |
| learned_quadratic content6 | 10 | 0.0001 | +0.7688, +0.2512, +1.3833, +0.8964, +0.2313, +0.0499, +0.5908, +0.0000 | 203 / 521692 | 5 | 3.8e-13 | 0.7272 |
| learned_quadratic content6 | 20 | 0.0001 | +0.9590, +0.0668, +1.5601, +0.8308, +0.5012, +0.0620, +0.5285, +0.0000 | 130 / 487903 | 5 | 3.8e-14 | 0.7205 |
| learned_quadratic content6 | 40 | 0.0001 | +1.0461, -0.0283, +2.4532, +1.4527, +0.5221, +0.0761, +0.5105, +0.0000 | 82 / 425082 | 5 | 1.7e-13 | 0.7204 |
| learned_quadratic content6 | 10 | 0.001 | +0.7058, +0.2454, +1.2387, +0.8067, +0.2106, +0.0485, +0.5858, +0.0000 | 203 / 521692 | 5 | 8.1e-14 | 0.7275 |
| learned_quadratic content6 | 20 | 0.001 | +0.8625, +0.0887, +1.3562, +0.7339, +0.4322, +0.0614, +0.5251, +0.0000 | 130 / 487903 | 5 | 6.8e-15 | 0.7226 |
| learned_quadratic content6 | 40 | 0.001 | +0.9178, +0.0161, +1.9659, +1.2284, +0.4636, +0.0716, +0.5000, +0.0000 | 82 / 425082 | 5 | 3.0e-15 | 0.7203 |
| learned_quadratic content6 | 10 | 0.01 | +0.4070, +0.1820, +0.6455, +0.4241, +0.1178, +0.0423, +0.5618, +0.0000 | 203 / 521692 | 5 | 9.6e-16 | 0.7168 |
| learned_quadratic content6 | 20 | 0.01 | +0.4535, +0.1125, +0.6366, +0.3575, +0.1944, +0.0591, +0.5113, +0.0000 | 130 / 487903 | 5 | 5.0e-16 | 0.7229 |
| learned_quadratic content6 | 40 | 0.01 | +0.4406, +0.0752, +0.7523, +0.5224, +0.2257, +0.0569, +0.4785, +0.0000 | 82 / 425082 | 4 | 9.7e-10 | 0.7135 |
| learned_quadratic content6 | 10 | 0.1 | +0.0871, +0.0473, +0.1241, +0.0854, +0.0236, +0.0294, +0.4397, +0.0000 | 203 / 521692 | 4 | 3.0e-12 | 0.7091 |
| learned_quadratic content6 | 20 | 0.1 | +0.0862, +0.0339, +0.1126, +0.0687, +0.0329, +0.0507, +0.4103, +0.0000 | 130 / 487903 | 4 | 7.1e-12 | 0.7044 |
| learned_quadratic content6 | 40 | 0.1 | +0.0780, +0.0226, +0.1156, +0.0843, +0.0378, +0.0337, +0.3894, +0.0000 | 82 / 425082 | 4 | 5.3e-13 | 0.7063 |
| learned_quadratic full8 | 10 | 0.0001 | +0.7308, +0.3286, +1.4305, +0.8239, +0.1559, +0.0300, +0.0810, +0.0878, +0.5062, +0.0000 | 203 / 521692 | 5 | 5.0e-10 | 0.7396 |
| learned_quadratic full8 | 20 | 0.0001 | +0.9627, +0.0661, +1.5808, +0.7309, +0.4042, +0.0531, +0.0705, +0.0945, +0.4385, +0.0000 | 130 / 487903 | 5 | 9.6e-11 | 0.7344 |
| learned_quadratic full8 | 40 | 0.0001 | +1.0041, -0.0174, +2.2837, +1.4714, +0.4613, +0.0846, +0.0457, +0.0865, +0.4695, +0.0000 | 82 / 425082 | 5 | 4.4e-11 | 0.7286 |
| learned_quadratic full8 | 10 | 0.001 | +0.6723, +0.3144, +1.2774, +0.7358, +0.1429, +0.0292, +0.0799, +0.0886, +0.5007, +0.0000 | 203 / 521692 | 5 | 2.8e-10 | 0.7405 |
| learned_quadratic full8 | 20 | 0.001 | +0.8637, +0.0857, +1.3722, +0.6422, +0.3485, +0.0529, +0.0697, +0.0956, +0.4348, +0.0000 | 130 / 487903 | 5 | 5.8e-11 | 0.7320 |
| learned_quadratic full8 | 40 | 0.001 | +0.8778, +0.0241, +1.8293, +1.2330, +0.4128, +0.0804, +0.0472, +0.0879, +0.4588, +0.0000 | 82 / 425082 | 5 | 8.3e-12 | 0.7304 |
| learned_quadratic full8 | 10 | 0.01 | +0.3901, +0.2151, +0.6585, +0.3716, +0.0818, +0.0255, +0.0750, +0.0949, +0.4737, +0.0000 | 203 / 521692 | 5 | 4.2e-11 | 0.7362 |
| learned_quadratic full8 | 20 | 0.01 | +0.4491, +0.1047, +0.6390, +0.3052, +0.1559, +0.0521, +0.0669, +0.1021, +0.4188, +0.0000 | 130 / 487903 | 5 | 1.4e-11 | 0.7287 |
| learned_quadratic full8 | 40 | 0.01 | +0.4144, +0.0754, +0.6936, +0.5058, +0.2024, +0.0665, +0.0517, +0.0949, +0.4335, +0.0000 | 82 / 425082 | 5 | 3.3e-13 | 0.7176 |
| learned_quadratic full8 | 10 | 0.1 | +0.0821, +0.0517, +0.1241, +0.0694, +0.0154, +0.0174, +0.0664, +0.1123, +0.3542, +0.0000 | 203 / 521692 | 5 | 2.7e-13 | 0.7145 |
| learned_quadratic full8 | 20 | 0.1 | +0.0838, +0.0299, +0.1107, +0.0562, +0.0253, +0.0453, +0.0628, +0.1154, +0.3238, +0.0000 | 130 / 487903 | 5 | 1.4e-13 | 0.7130 |
| learned_quadratic full8 | 40 | 0.1 | +0.0714, +0.0214, +0.1043, +0.0792, +0.0327, +0.0432, +0.0500, +0.1025, +0.3440, +0.0000 | 82 / 425082 | 5 | 1.1e-15 | 0.7088 |

Learned-quadratic full8 weights at L20 (λ 0.01): action_adventure +0.449, scifi_fantasy +0.105, drama_romance +0.639, comedy_animation_children +0.305, crime_mystery_thriller_horror +0.156, release_year +0.052, popularity +0.067, mean_rating +0.102; β +0.419. Negative weights: 0 of 8. Hybrid full8 at L20: α -0.0851, β +0.4585. Coefficients are in logit units of a ranking score (not rating units).

Convergence: every fit reached ‖grad‖ ≤ 1e-9 with a non-increasing loss, and a second start (θ = 0.5) reached the same θ (max |Δθ| = 1.5e-09).

## Training data logs

- B10: 203 background users eligible (121 excluded), 14586 Query rows (10955 pos / 3631 neg), 10.3% rows on movies without an OOF background rating
- B20: 130 background users eligible (194 excluded), 12517 Query rows (9284 pos / 3233 neg), 11.3% rows on movies without an OOF background rating
- B40: 82 background users eligible (242 excluded), 10185 Query rows (7224 pos / 2961 neg), 12.6% rows on movies without an OOF background rating

## Fold scalers vs inference scaler

| source | n_ratings | year_fill | release_year_mean | popularity_mean | mean_rating_mean | release_year_std | popularity_std | mean_rating_std |
|---|---|---|---|---|---|---|---|---|
| fold 0 (K-1 folds) | 28195 | 1999.000 | 1995.431 | 1.344 | 3.467 | 16.154 | 0.798 | 0.256 |
| fold 1 (K-1 folds) | 22034 | 1998.000 | 1994.861 | 1.363 | 3.600 | 16.410 | 0.806 | 0.256 |
| fold 2 (K-1 folds) | 28199 | 1998.000 | 1995.332 | 1.346 | 3.487 | 16.125 | 0.801 | 0.258 |
| fold 3 (K-1 folds) | 26109 | 1998.000 | 1995.479 | 1.326 | 3.555 | 15.794 | 0.790 | 0.237 |
| fold 4 (K-1 folds) | 28275 | 1998.000 | 1995.326 | 1.348 | 3.477 | 16.018 | 0.797 | 0.261 |
| all background (inference) | 33203 | 1999.000 | 1995.320 | 1.393 | 3.505 | 16.202 | 0.846 | 0.259 |


## Train/inference shift of the quality feature q (z-units)

Query rows (OOF, L20): mean +0.499, SD 1.221; validation test items (all-background features): mean +0.195, SD 1.259.
