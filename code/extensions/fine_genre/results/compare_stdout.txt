# Coarse (5 genre groups) vs fine (18 genres + IMAX + unknown) — EXPLORATORY

Generated 2026-11-29 03:02:52. Extension freeze 2026-11-29 03:02:41; fine selection {'hybrid_feature_set': 'all', 'learned_quadratic_ridge': 0.0}; original selection {'hybrid_distance': 'full8', 'learned_quadratic_ridge': 100.0}. AUC averaged over seeds 0–2 within each user; paired differences per user; 95% percentile bootstrap over users (10,000 resamples, seed 0, as in the original). No multiple-comparison correction. A CI containing 0 is not evidence of equivalence.

## E1 test (L20)

Users per budget: {20: 173}. Quality baseline identical to the original: max |ΔAUC| = 0.

### User-level mean AUC

| model | L20 |
|---|---|
| coarse: Euclidean full8 | 0.6636 |
| coarse: Hybrid content6+q | 0.7489 |
| coarse: Hybrid content7+q | 0.7533 |
| coarse: Hybrid full8+q | 0.7545 |
| coarse: LearnedQuad content6+q | 0.7580 |
| coarse: LearnedQuad full8+q | 0.7639 |
| coarse: LearnedQuad full8+q nonneg | 0.7649 |
| coarse: LearnedQuad full8+q ridge0 | 0.7649 |
| coarse: Popularity | 0.6364 |
| coarse: Quality (mean_rating) | 0.7486 |
| fine: Euclidean all | 0.6587 |
| fine: Hybrid all+q | 0.7553 |
| fine: Hybrid genres_year+q | 0.7492 |
| fine: Hybrid genres_year_pop+q | 0.7547 |
| fine: LearnedQuad all+q nonneg | 0.7692 |
| fine: LearnedQuad all+q λ=0 | 0.7708 |
| fine: LearnedQuad all+q λ=100 | 0.7701 |
| fine: LearnedQuad genres_year+q | 0.7634 |
| fine: Popularity | 0.6364 |
| fine: Quality (mean_rating) | 0.7486 |

### Paired comparisons

| type | L | fine | coarse | n users | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|---|---|
| a. fine − coarse (identical hyperparameters) | 20 | Popularity | Popularity | 173 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 |
| a. fine − coarse (identical hyperparameters) | 20 | Euclidean all | Euclidean full8 | 173 | -0.0050 | [-0.0100, -0.0002] | 60 / 102 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid all+q | Hybrid full8+q | 173 | +0.0008 | [-0.0010, +0.0027] | 72 / 83 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid genres_year_pop+q | Hybrid content7+q | 173 | +0.0013 | [-0.0006, +0.0033] | 81 / 70 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid genres_year+q | Hybrid content6+q | 173 | +0.0003 | [-0.0009, +0.0015] | 77 / 72 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 173 | +0.0062 | [+0.0018, +0.0107] | 99 / 63 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q λ=0 | LearnedQuad full8+q ridge0 | 173 | +0.0059 | [+0.0009, +0.0108] | 96 / 62 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q nonneg | LearnedQuad full8+q nonneg | 173 | +0.0043 | [-0.0002, +0.0088] | 94 / 70 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad genres_year+q | LearnedQuad content6+q | 173 | +0.0054 | [-0.0004, +0.0109] | 103 / 64 |
| a. fine − coarse (validation-selected pipelines) | 20 | Hybrid all+q | Hybrid full8+q | 173 | +0.0008 | [-0.0010, +0.0027] | 72 / 83 |
| a. fine − coarse (validation-selected pipelines) | 20 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 173 | +0.0069 | [+0.0021, +0.0118] | 101 / 61 |
| b. fine personalised − Quality | 20 | Euclidean all |  | 173 | -0.0899 | [-0.1124, -0.0664] | 37 / 135 |
| b′. coarse personalised − Quality (reference) | 20 |  | Euclidean full8 | 173 | -0.0849 | [-0.1072, -0.0611] | 39 / 132 |
| b. fine personalised − Quality | 20 | Hybrid all+q |  | 173 | +0.0067 | [-0.0002, +0.0141] | 87 / 80 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid full8+q | 173 | +0.0059 | [-0.0008, +0.0130] | 84 / 84 |
| b. fine personalised − Quality | 20 | Hybrid genres_year+q |  | 173 | +0.0007 | [-0.0019, +0.0033] | 80 / 77 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid content6+q | 173 | +0.0004 | [-0.0022, +0.0030] | 82 / 74 |
| b. fine personalised − Quality | 20 | Hybrid genres_year_pop+q |  | 173 | +0.0061 | [-0.0011, +0.0135] | 90 / 78 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid content7+q | 173 | +0.0048 | [-0.0019, +0.0117] | 85 / 83 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q nonneg |  | 173 | +0.0206 | [+0.0107, +0.0310] | 106 / 62 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q nonneg | 173 | +0.0164 | [+0.0069, +0.0258] | 100 / 67 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=0 |  | 173 | +0.0223 | [+0.0125, +0.0324] | 107 / 58 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q ridge0 | 173 | +0.0164 | [+0.0069, +0.0258] | 100 / 67 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=100 |  | 173 | +0.0216 | [+0.0124, +0.0311] | 110 / 59 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q | 173 | +0.0153 | [+0.0064, +0.0243] | 98 / 68 |
| b. fine personalised − Quality | 20 | LearnedQuad genres_year+q |  | 173 | +0.0148 | [+0.0077, +0.0222] | 103 / 65 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad content6+q | 173 | +0.0095 | [+0.0027, +0.0169] | 88 / 79 |

## E2 test (L10/20/40, matched)

Users per budget: {10: 122, 20: 122, 40: 122}. Quality baseline identical to the original: max |ΔAUC| = 0.

### User-level mean AUC

| model | L10 | L20 | L40 |
|---|---|---|---|
| coarse: Euclidean full8 | 0.6388 | 0.6428 | 0.6506 |
| coarse: Hybrid full8+q | 0.7639 | 0.7590 | 0.7614 |
| coarse: LearnedQuad full8+q | 0.7673 | 0.7653 | 0.7692 |
| coarse: Quality (mean_rating) | 0.7557 | 0.7557 | 0.7557 |
| fine: Euclidean all | 0.6353 | 0.6413 | 0.6482 |
| fine: Hybrid all+q | 0.7639 | 0.7590 | 0.7621 |
| fine: LearnedQuad all+q λ=0 | 0.7745 | 0.7720 | 0.7757 |
| fine: LearnedQuad all+q λ=100 | 0.7743 | 0.7716 | 0.7744 |
| fine: Quality (mean_rating) | 0.7557 | 0.7557 | 0.7557 |

### Paired comparisons

| type | L | fine | coarse | n users | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|---|---|
| a. fine − coarse (identical hyperparameters) | 10 | Euclidean all | Euclidean full8 | 122 | -0.0036 | [-0.0082, +0.0012] | 42 / 77 |
| a. fine − coarse (identical hyperparameters) | 10 | Hybrid all+q | Hybrid full8+q | 122 | -0.0001 | [-0.0018, +0.0016] | 57 / 55 |
| a. fine − coarse (identical hyperparameters) | 10 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 122 | +0.0070 | [+0.0028, +0.0115] | 75 / 45 |
| a. fine − coarse (validation-selected pipelines) | 10 | Hybrid all+q | Hybrid full8+q | 122 | -0.0001 | [-0.0018, +0.0016] | 57 / 55 |
| a. fine − coarse (validation-selected pipelines) | 10 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 122 | +0.0072 | [+0.0026, +0.0121] | 71 / 49 |
| b. fine personalised − Quality | 10 | Euclidean all |  | 122 | -0.1205 | [-0.1456, -0.0946] | 19 / 103 |
| b′. coarse personalised − Quality (reference) | 10 |  | Euclidean full8 | 122 | -0.1169 | [-0.1414, -0.0923] | 21 / 101 |
| b. fine personalised − Quality | 10 | Hybrid all+q |  | 122 | +0.0081 | [+0.0019, +0.0148] | 69 / 52 |
| b′. coarse personalised − Quality (reference) | 10 |  | Hybrid full8+q | 122 | +0.0082 | [+0.0022, +0.0145] | 75 / 45 |
| b. fine personalised − Quality | 10 | LearnedQuad all+q λ=0 |  | 122 | +0.0187 | [+0.0086, +0.0291] | 79 / 43 |
| b. fine personalised − Quality | 10 | LearnedQuad all+q λ=100 |  | 122 | +0.0186 | [+0.0088, +0.0286] | 79 / 43 |
| b′. coarse personalised − Quality (reference) | 10 |  | LearnedQuad full8+q | 122 | +0.0115 | [+0.0023, +0.0210] | 68 / 53 |
| a. fine − coarse (identical hyperparameters) | 20 | Euclidean all | Euclidean full8 | 122 | -0.0015 | [-0.0066, +0.0038] | 42 / 76 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid all+q | Hybrid full8+q | 122 | -0.0001 | [-0.0024, +0.0023] | 51 / 67 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 122 | +0.0064 | [+0.0021, +0.0106] | 72 / 47 |
| a. fine − coarse (validation-selected pipelines) | 20 | Hybrid all+q | Hybrid full8+q | 122 | -0.0001 | [-0.0024, +0.0023] | 51 / 67 |
| a. fine − coarse (validation-selected pipelines) | 20 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 122 | +0.0067 | [+0.0018, +0.0118] | 73 / 47 |
| b. fine personalised − Quality | 20 | Euclidean all |  | 122 | -0.1145 | [-0.1387, -0.0899] | 21 / 101 |
| b′. coarse personalised − Quality (reference) | 20 |  | Euclidean full8 | 122 | -0.1129 | [-0.1364, -0.0893] | 21 / 101 |
| b. fine personalised − Quality | 20 | Hybrid all+q |  | 122 | +0.0032 | [-0.0053, +0.0123] | 57 / 64 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid full8+q | 122 | +0.0033 | [-0.0048, +0.0119] | 56 / 65 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=0 |  | 122 | +0.0162 | [+0.0044, +0.0286] | 71 / 47 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=100 |  | 122 | +0.0159 | [+0.0046, +0.0277] | 73 / 48 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q | 122 | +0.0095 | [-0.0010, +0.0203] | 66 / 53 |
| a. fine − coarse (identical hyperparameters) | 40 | Euclidean all | Euclidean full8 | 122 | -0.0023 | [-0.0070, +0.0027] | 43 / 76 |
| a. fine − coarse (identical hyperparameters) | 40 | Hybrid all+q | Hybrid full8+q | 122 | +0.0006 | [-0.0015, +0.0027] | 50 / 61 |
| a. fine − coarse (identical hyperparameters) | 40 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 122 | +0.0052 | [+0.0010, +0.0094] | 74 / 43 |
| a. fine − coarse (validation-selected pipelines) | 40 | Hybrid all+q | Hybrid full8+q | 122 | +0.0006 | [-0.0015, +0.0027] | 50 / 61 |
| a. fine − coarse (validation-selected pipelines) | 40 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 122 | +0.0065 | [+0.0013, +0.0120] | 73 / 46 |
| b. fine personalised − Quality | 40 | Euclidean all |  | 122 | -0.1075 | [-0.1302, -0.0843] | 21 / 101 |
| b′. coarse personalised − Quality (reference) | 40 |  | Euclidean full8 | 122 | -0.1051 | [-0.1271, -0.0827] | 21 / 101 |
| b. fine personalised − Quality | 40 | Hybrid all+q |  | 122 | +0.0063 | [-0.0015, +0.0145] | 62 / 58 |
| b′. coarse personalised − Quality (reference) | 40 |  | Hybrid full8+q | 122 | +0.0057 | [-0.0019, +0.0136] | 60 / 60 |
| b. fine personalised − Quality | 40 | LearnedQuad all+q λ=0 |  | 122 | +0.0199 | [+0.0085, +0.0315] | 77 / 42 |
| b. fine personalised − Quality | 40 | LearnedQuad all+q λ=100 |  | 122 | +0.0187 | [+0.0079, +0.0296] | 77 / 41 |
| b′. coarse personalised − Quality (reference) | 40 |  | LearnedQuad full8+q | 122 | +0.0135 | [+0.0032, +0.0239] | 69 / 49 |

## E1 validation (L20)

Users per budget: {20: 67}. Quality baseline identical to the original: max |ΔAUC| = 0.

### User-level mean AUC

| model | L20 |
|---|---|
| coarse: Euclidean full8 | 0.6218 |
| coarse: Hybrid content6+q | 0.6893 |
| coarse: Hybrid content7+q | 0.7032 |
| coarse: Hybrid full8+q | 0.7065 |
| coarse: LearnedQuad content6+q | 0.6998 |
| coarse: LearnedQuad full8+q | 0.7146 |
| coarse: LearnedQuad full8+q nonneg | 0.7133 |
| coarse: LearnedQuad full8+q ridge0 | 0.7133 |
| coarse: Popularity | 0.6136 |
| coarse: Quality (mean_rating) | 0.6870 |
| fine: Euclidean all | 0.6151 |
| fine: Hybrid all+q | 0.7047 |
| fine: Hybrid genres_year+q | 0.6889 |
| fine: Hybrid genres_year_pop+q | 0.7007 |
| fine: LearnedQuad all+q nonneg | 0.7176 |
| fine: LearnedQuad all+q λ=0 | 0.7177 |
| fine: LearnedQuad all+q λ=100 | 0.7176 |
| fine: LearnedQuad genres_year+q | 0.7079 |
| fine: Popularity | 0.6136 |
| fine: Quality (mean_rating) | 0.6870 |

### Paired comparisons

| type | L | fine | coarse | n users | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|---|---|
| a. fine − coarse (identical hyperparameters) | 20 | Popularity | Popularity | 67 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 |
| a. fine − coarse (identical hyperparameters) | 20 | Euclidean all | Euclidean full8 | 67 | -0.0067 | [-0.0152, +0.0009] | 30 / 35 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid all+q | Hybrid full8+q | 67 | -0.0018 | [-0.0059, +0.0019] | 31 / 30 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid genres_year_pop+q | Hybrid content7+q | 67 | -0.0025 | [-0.0062, +0.0009] | 29 / 36 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid genres_year+q | Hybrid content6+q | 67 | -0.0004 | [-0.0028, +0.0018] | 33 / 24 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 67 | +0.0030 | [-0.0048, +0.0111] | 37 / 30 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q λ=0 | LearnedQuad full8+q ridge0 | 67 | +0.0043 | [-0.0050, +0.0139] | 38 / 28 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q nonneg | LearnedQuad full8+q nonneg | 67 | +0.0043 | [-0.0044, +0.0131] | 36 / 28 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad genres_year+q | LearnedQuad content6+q | 67 | +0.0081 | [-0.0010, +0.0173] | 42 / 24 |
| a. fine − coarse (validation-selected pipelines) | 20 | Hybrid all+q | Hybrid full8+q | 67 | -0.0018 | [-0.0059, +0.0019] | 31 / 30 |
| a. fine − coarse (validation-selected pipelines) | 20 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 67 | +0.0031 | [-0.0061, +0.0122] | 36 / 29 |
| b. fine personalised − Quality | 20 | Euclidean all |  | 67 | -0.0719 | [-0.1131, -0.0300] | 21 / 46 |
| b′. coarse personalised − Quality (reference) | 20 |  | Euclidean full8 | 67 | -0.0652 | [-0.1073, -0.0221] | 22 / 44 |
| b. fine personalised − Quality | 20 | Hybrid all+q |  | 67 | +0.0178 | [+0.0011, +0.0363] | 35 / 31 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid full8+q | 67 | +0.0195 | [+0.0026, +0.0387] | 37 / 28 |
| b. fine personalised − Quality | 20 | Hybrid genres_year+q |  | 67 | +0.0019 | [-0.0023, +0.0062] | 30 / 30 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid content6+q | 67 | +0.0023 | [-0.0028, +0.0077] | 34 / 26 |
| b. fine personalised − Quality | 20 | Hybrid genres_year_pop+q |  | 67 | +0.0137 | [-0.0018, +0.0307] | 33 / 32 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid content7+q | 67 | +0.0162 | [+0.0006, +0.0336] | 38 / 29 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q nonneg |  | 67 | +0.0307 | [+0.0110, +0.0518] | 39 / 28 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q nonneg | 67 | +0.0264 | [+0.0062, +0.0486] | 37 / 29 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=0 |  | 67 | +0.0307 | [+0.0107, +0.0519] | 38 / 29 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q ridge0 | 67 | +0.0264 | [+0.0062, +0.0486] | 37 / 29 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=100 |  | 67 | +0.0307 | [+0.0114, +0.0515] | 39 / 28 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q | 67 | +0.0276 | [+0.0081, +0.0493] | 39 / 28 |
| b. fine personalised − Quality | 20 | LearnedQuad genres_year+q |  | 67 | +0.0210 | [+0.0081, +0.0342] | 44 / 23 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad content6+q | 67 | +0.0129 | [+0.0006, +0.0258] | 33 / 32 |

## E2 validation (matched)

Users per budget: {10: 50, 20: 50, 40: 50}. Quality baseline identical to the original: max |ΔAUC| = 0.

### User-level mean AUC

| model | L10 | L20 | L40 |
|---|---|---|---|
| coarse: Euclidean full8 | 0.6206 | 0.6331 | 0.6372 |
| coarse: Hybrid full8+q | 0.7012 | 0.7105 | 0.7125 |
| coarse: LearnedQuad full8+q | 0.7096 | 0.7205 | 0.7232 |
| coarse: Quality (mean_rating) | 0.6836 | 0.6836 | 0.6836 |
| fine: Euclidean all | 0.6152 | 0.6264 | 0.6310 |
| fine: Hybrid all+q | 0.7015 | 0.7102 | 0.7121 |
| fine: LearnedQuad all+q λ=0 | 0.7161 | 0.7277 | 0.7328 |
| fine: LearnedQuad all+q λ=100 | 0.7149 | 0.7276 | 0.7308 |
| fine: Quality (mean_rating) | 0.6836 | 0.6836 | 0.6836 |

### Paired comparisons

| type | L | fine | coarse | n users | mean diff | 95% bootstrap CI | better / worse |
|---|---|---|---|---|---|---|---|
| a. fine − coarse (identical hyperparameters) | 10 | Euclidean all | Euclidean full8 | 50 | -0.0053 | [-0.0136, +0.0021] | 23 / 26 |
| a. fine − coarse (identical hyperparameters) | 10 | Hybrid all+q | Hybrid full8+q | 50 | +0.0003 | [-0.0020, +0.0026] | 24 / 23 |
| a. fine − coarse (identical hyperparameters) | 10 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 50 | +0.0053 | [-0.0033, +0.0142] | 29 / 21 |
| a. fine − coarse (validation-selected pipelines) | 10 | Hybrid all+q | Hybrid full8+q | 50 | +0.0003 | [-0.0020, +0.0026] | 24 / 23 |
| a. fine − coarse (validation-selected pipelines) | 10 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 50 | +0.0065 | [-0.0025, +0.0160] | 26 / 23 |
| b. fine personalised − Quality | 10 | Euclidean all |  | 50 | -0.0684 | [-0.1144, -0.0198] | 15 / 34 |
| b′. coarse personalised − Quality (reference) | 10 |  | Euclidean full8 | 50 | -0.0630 | [-0.1091, -0.0132] | 16 / 34 |
| b. fine personalised − Quality | 10 | Hybrid all+q |  | 50 | +0.0180 | [+0.0050, +0.0322] | 30 / 19 |
| b′. coarse personalised − Quality (reference) | 10 |  | Hybrid full8+q | 50 | +0.0176 | [+0.0044, +0.0327] | 28 / 22 |
| b. fine personalised − Quality | 10 | LearnedQuad all+q λ=0 |  | 50 | +0.0325 | [+0.0138, +0.0523] | 32 / 18 |
| b. fine personalised − Quality | 10 | LearnedQuad all+q λ=100 |  | 50 | +0.0313 | [+0.0132, +0.0505] | 34 / 16 |
| b′. coarse personalised − Quality (reference) | 10 |  | LearnedQuad full8+q | 50 | +0.0260 | [+0.0065, +0.0472] | 28 / 20 |
| a. fine − coarse (identical hyperparameters) | 20 | Euclidean all | Euclidean full8 | 50 | -0.0068 | [-0.0145, +0.0001] | 22 / 28 |
| a. fine − coarse (identical hyperparameters) | 20 | Hybrid all+q | Hybrid full8+q | 50 | -0.0003 | [-0.0038, +0.0031] | 24 / 24 |
| a. fine − coarse (identical hyperparameters) | 20 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 50 | +0.0070 | [-0.0015, +0.0158] | 31 / 19 |
| a. fine − coarse (validation-selected pipelines) | 20 | Hybrid all+q | Hybrid full8+q | 50 | -0.0003 | [-0.0038, +0.0031] | 24 / 24 |
| a. fine − coarse (validation-selected pipelines) | 20 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 50 | +0.0071 | [-0.0022, +0.0167] | 29 / 20 |
| b. fine personalised − Quality | 20 | Euclidean all |  | 50 | -0.0572 | [-0.1041, -0.0073] | 16 / 34 |
| b′. coarse personalised − Quality (reference) | 20 |  | Euclidean full8 | 50 | -0.0505 | [-0.0977, +0.0005] | 16 / 33 |
| b. fine personalised − Quality | 20 | Hybrid all+q |  | 50 | +0.0266 | [+0.0057, +0.0497] | 29 / 20 |
| b′. coarse personalised − Quality (reference) | 20 |  | Hybrid full8+q | 50 | +0.0269 | [+0.0050, +0.0518] | 31 / 19 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=0 |  | 50 | +0.0441 | [+0.0203, +0.0696] | 31 / 19 |
| b. fine personalised − Quality | 20 | LearnedQuad all+q λ=100 |  | 50 | +0.0440 | [+0.0207, +0.0690] | 31 / 19 |
| b′. coarse personalised − Quality (reference) | 20 |  | LearnedQuad full8+q | 50 | +0.0369 | [+0.0122, +0.0642] | 31 / 19 |
| a. fine − coarse (identical hyperparameters) | 40 | Euclidean all | Euclidean full8 | 50 | -0.0062 | [-0.0136, +0.0007] | 23 / 26 |
| a. fine − coarse (identical hyperparameters) | 40 | Hybrid all+q | Hybrid full8+q | 50 | -0.0004 | [-0.0040, +0.0029] | 23 / 24 |
| a. fine − coarse (identical hyperparameters) | 40 | LearnedQuad all+q λ=100 | LearnedQuad full8+q | 50 | +0.0077 | [-0.0002, +0.0158] | 33 / 17 |
| a. fine − coarse (validation-selected pipelines) | 40 | Hybrid all+q | Hybrid full8+q | 50 | -0.0004 | [-0.0040, +0.0029] | 23 / 24 |
| a. fine − coarse (validation-selected pipelines) | 40 | LearnedQuad all+q λ=0 | LearnedQuad full8+q | 50 | +0.0096 | [+0.0008, +0.0189] | 28 / 19 |
| b. fine personalised − Quality | 40 | Euclidean all |  | 50 | -0.0526 | [-0.0992, -0.0037] | 17 / 33 |
| b′. coarse personalised − Quality (reference) | 40 |  | Euclidean full8 | 50 | -0.0464 | [-0.0934, +0.0037] | 15 / 35 |
| b. fine personalised − Quality | 40 | Hybrid all+q |  | 50 | +0.0285 | [+0.0082, +0.0511] | 30 / 18 |
| b′. coarse personalised − Quality (reference) | 40 |  | Hybrid full8+q | 50 | +0.0289 | [+0.0079, +0.0530] | 34 / 16 |
| b. fine personalised − Quality | 40 | LearnedQuad all+q λ=0 |  | 50 | +0.0492 | [+0.0248, +0.0752] | 36 / 14 |
| b. fine personalised − Quality | 40 | LearnedQuad all+q λ=100 |  | 50 | +0.0472 | [+0.0244, +0.0721] | 34 / 16 |
| b′. coarse personalised − Quality (reference) | 40 |  | LearnedQuad full8+q | 50 | +0.0396 | [+0.0153, +0.0663] | 32 / 18 |

