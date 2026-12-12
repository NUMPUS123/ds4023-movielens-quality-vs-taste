# E1 - validation stage (PRELIMINARY, validation users only)

Run 2026-11-19 17:56:37. Budget L20; seeds (0, 1, 2); validation users eligible at L20: 67. **No test user was scored.** Selection used these same users, so the selected models are optimistically biased here.

## Selection (frozen in artifacts/frozen_config.json)

| candidate | validation mean AUC (L20) |
|---|---|
| hybrid content6 | 0.6893 |
| hybrid content7 | 0.7032 |
| hybrid full8 | 0.7065 |
| lq ridge=0 | 0.7133 |
| lq ridge=10 | 0.7136 |
| lq ridge=100 | 0.7146 |
| lq ridge=1000 | 0.7116 |

Selected Hybrid distance: **full8**; selected learned-quadratic ridge: **100**.

## All E1 models (validation)

| label | mean | median | sd | se | n_users |
|---|---|---|---|---|---|
| LearnedQuad full8+q | 0.715 | 0.718 | 0.147 | 0.018 | 67 |
| LearnedQuad full8+q ridge0 | 0.713 | 0.718 | 0.147 | 0.018 | 67 |
| LearnedQuad full8+q nonneg | 0.713 | 0.718 | 0.147 | 0.018 | 67 |
| Hybrid full8+q | 0.706 | 0.726 | 0.149 | 0.018 | 67 |
| Hybrid content7+q | 0.703 | 0.699 | 0.150 | 0.018 | 67 |
| LearnedQuad content6+q | 0.700 | 0.712 | 0.148 | 0.018 | 67 |
| Hybrid content6+q | 0.689 | 0.689 | 0.157 | 0.019 | 67 |
| Quality (mean_rating) | 0.687 | 0.706 | 0.162 | 0.020 | 67 |
| Euclidean full8 | 0.622 | 0.584 | 0.142 | 0.017 | 67 |
| Popularity | 0.614 | 0.624 | 0.149 | 0.018 | 67 |

## Pre-declared contrasts (validation)

| comparison | n users | mean diff | 95% bootstrap CI | 95% t-CI | users better / worse |
|---|---|---|---|---|---|
| Hybrid full8+q − Quality (mean_rating) | 67 | +0.020 | [+0.003, +0.039] | [+0.001, +0.038] | 37 / 28 |
| LearnedQuad full8+q − Hybrid full8+q | 67 | +0.008 | [-0.000, +0.017] | [-0.001, +0.017] | 39 / 27 |
| Hybrid full8+q − Hybrid content6+q | 67 | +0.017 | [+0.002, +0.034] | [+0.001, +0.033] | 36 / 29 |
| Euclidean full8 − Quality (mean_rating) | 67 | -0.065 | [-0.107, -0.022] | [-0.109, -0.021] | 22 / 44 |
| LearnedQuad full8+q − Quality (mean_rating) | 67 | +0.028 | [+0.008, +0.049] | [+0.007, +0.049] | 39 / 28 |
| LearnedQuad full8+q nonneg − LearnedQuad full8+q ridge0 | 67 | -0.000 | [-0.000, +0.000] | [-0.000, +0.000] | 0 / 1 |

## Trained coefficients (background cross-fitted, per budget)

| model | B | coefficients | train rows / users | train RMSE |
|---|---|---|---|---|
| hybrid full8 ridge=0 | 10 | -0.0372, +0.3503, +3.6891 | 14586 / 203 | 1.207 |
| hybrid content6 ridge=0 | 10 | -0.0268, +0.3736, +3.5105 | 14586 / 203 | 1.217 |
| hybrid content7 ridge=0 | 10 | -0.0405, +0.3782, +3.6261 | 14586 / 203 | 1.210 |
| learned_quadratic full8 ridge=0 | 10 | +0.4721, +0.4127, +0.2864, +0.1314, +0.1948, -0.0027, +0.0474, +0.0251, +0.3525, +3.9858 | 14586 / 203 | 1.195 |
| learned_quadratic full8 ridge=10 | 10 | +0.4662, +0.4090, +0.2823, +0.1294, +0.1915, -0.0027, +0.0474, +0.0252, +0.3524, +3.9813 | 14586 / 203 | 1.195 |
| learned_quadratic full8 ridge=100 | 10 | +0.4195, +0.3784, +0.2501, +0.1133, +0.1663, -0.0029, +0.0471, +0.0260, +0.3507, +3.9452 | 14586 / 203 | 1.195 |
| learned_quadratic full8 ridge=1000 | 10 | +0.2118, +0.2120, +0.1192, +0.0517, +0.0706, -0.0040, +0.0455, +0.0307, +0.3356, +3.7931 | 14586 / 203 | 1.199 |
| learned_quadratic full8 ridge=0 nonneg | 10 | +0.4725, +0.4129, +0.2856, +0.1318, +0.1953, +0.0000, +0.0474, +0.0251, +0.3527, +3.9878 | 14586 / 203 | 1.195 |
| learned_quadratic content6 ridge=0 | 10 | +0.4783, +0.3975, +0.2873, +0.1349, +0.2049, -0.0016, +0.3668, +3.8321 | 14586 / 203 | 1.205 |
| hybrid full8 ridge=0 | 20 | -0.0652, +0.3461, +3.8359 | 12517 / 130 | 1.199 |
| hybrid content6 ridge=0 | 20 | -0.0426, +0.3841, +3.5179 | 12517 / 130 | 1.226 |
| hybrid content7 ridge=0 | 20 | -0.0719, +0.3972, +3.7344 | 12517 / 130 | 1.204 |
| learned_quadratic full8 ridge=0 | 20 | +0.4334, +0.3324, +0.7375, +0.2007, +0.2819, +0.0156, +0.0832, +0.0440, +0.3597, +4.2012 | 12517 / 130 | 1.184 |
| learned_quadratic full8 ridge=10 | 20 | +0.4260, +0.3292, +0.7162, +0.1959, +0.2747, +0.0156, +0.0831, +0.0442, +0.3594, +4.1907 | 12517 / 130 | 1.184 |
| learned_quadratic full8 ridge=100 | 20 | +0.3681, +0.3003, +0.5701, +0.1612, +0.2233, +0.0157, +0.0827, +0.0452, +0.3570, +4.1149 | 12517 / 130 | 1.185 |
| learned_quadratic full8 ridge=1000 | 20 | +0.1524, +0.1470, +0.1927, +0.0594, +0.0764, +0.0151, +0.0805, +0.0507, +0.3373, +3.8889 | 12517 / 130 | 1.191 |
| learned_quadratic full8 ridge=0 nonneg | 20 | +0.4334, +0.3324, +0.7375, +0.2007, +0.2819, +0.0156, +0.0832, +0.0440, +0.3597, +4.2012 | 12517 / 130 | 1.184 |
| learned_quadratic content6 ridge=0 | 20 | +0.4585, +0.3356, +0.7058, +0.1912, +0.2877, +0.0153, +0.3804, +3.9241 | 12517 / 130 | 1.214 |
| hybrid full8 ridge=0 | 40 | -0.0685, +0.3855, +3.7551 | 10185 / 82 | 1.234 |
| hybrid content6 ridge=0 | 40 | -0.0196, +0.4116, +3.3854 | 10185 / 82 | 1.263 |
| hybrid content7 ridge=0 | 40 | -0.0755, +0.4358, +3.6544 | 10185 / 82 | 1.239 |
| learned_quadratic full8 ridge=0 | 40 | +0.5693, +0.2239, +1.1224, +0.3991, +0.3593, -0.0073, +0.0916, +0.0470, +0.3949, +4.2837 | 10185 / 82 | 1.210 |
| learned_quadratic full8 ridge=10 | 40 | +0.5566, +0.2242, +1.0680, +0.3841, +0.3458, -0.0075, +0.0916, +0.0472, +0.3946, +4.2605 | 10185 / 82 | 1.210 |
| learned_quadratic full8 ridge=100 | 40 | +0.4552, +0.2149, +0.7496, +0.2865, +0.2578, -0.0090, +0.0914, +0.0485, +0.3922, +4.1119 | 10185 / 82 | 1.212 |
| learned_quadratic full8 ridge=1000 | 40 | +0.1519, +0.1010, +0.1960, +0.0824, +0.0707, -0.0126, +0.0894, +0.0548, +0.3673, +3.7976 | 10185 / 82 | 1.223 |
| learned_quadratic full8 ridge=0 nonneg | 40 | +0.5713, +0.2238, +1.1227, +0.4014, +0.3621, +0.0000, +0.0915, +0.0472, +0.3954, +4.2905 | 10185 / 82 | 1.210 |
| learned_quadratic content6 ridge=0 | 40 | +0.6318, +0.2073, +1.1243, +0.4028, +0.3927, -0.0092, +0.4043, +4.0115 | 10185 / 82 | 1.242 |

Learned-quadratic full8 weights at L20 (ridge 100): action_adventure +0.368, scifi_fantasy +0.300, drama_romance +0.570, comedy_animation_children +0.161, crime_mystery_thriller_horror +0.223, release_year +0.016, popularity +0.083, mean_rating +0.045. Negative weights: 0 of 8.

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
