# Two-centre diagnostic — L20 validation results (exploratory)

Run 2026-11-30 20:14:32. 67 validation users, seeds [0, 1, 2] averaged within user; no test user scored. These users were examined repeatedly before; this is not independent confirmation. Original baselines from stored coefficients reproduce the frozen selection (max |Δ| 1.1e-16).

## Primary: Two-centre LQ λ=100 − Original LQ λ=100 → **no benefit** (pre-declared rule)

| comparison | mean diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|
| Two-centre LQ λ=100 − Original LQ λ=100 | -0.004704 | [-0.0191, +0.0095] | 30 / 36 / 1 |

## All candidates (user-level mean AUC)

| model | mean AUC | median | SD |
|---|---|---|---|
| Quality (mean_rating) | 0.6869521981 | 0.7056 | 0.1615 |
| Original Euclidean full8 | 0.6217533453 | 0.5839 | 0.1424 |
| Original Hybrid full8 λ=0 | 0.7064664141 | 0.7257 | 0.1494 |
| Original LQ λ=0 | 0.7133098187 | 0.7183 | 0.1468 |
| Original LQ λ=10 | 0.7136450010 | 0.7183 | 0.1459 |
| Original LQ λ=100 | 0.7145802689 | 0.7183 | 0.1469 |
| Original LQ λ=1000 | 0.7116223829 | 0.7259 | 0.1485 |
| Two-centre Euclidean | 0.6286034495 | 0.6087 | 0.1307 |
| Two-centre Hybrid λ=0 | 0.6989526491 | 0.6889 | 0.1559 |
| Two-centre LQ λ=0 | 0.7106551271 | 0.7222 | 0.1495 |
| Two-centre LQ λ=10 | 0.7106178726 | 0.7222 | 0.1494 |
| Two-centre LQ λ=100 | 0.7098764652 | 0.7111 | 0.1514 |
| Two-centre LQ λ=1000 | 0.7087501376 | 0.7237 | 0.1522 |

## Secondary comparisons (descriptive)

| type | comparison | mean diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|---|
| secondary | Two-centre Hybrid λ=0 − Original Hybrid full8 λ=0 | -0.007514 | [-0.0204, +0.0044] | 31 / 32 / 4 |
| secondary | Two-centre Euclidean − Original Euclidean full8 | +0.006850 | [-0.0150, +0.0298] | 29 / 38 / 0 |
| secondary: grid vs baseline | Two-centre LQ λ=0 − Original LQ λ=100 | -0.003925 | [-0.0181, +0.0105] | 30 / 36 / 1 |
| secondary: grid vs baseline | Two-centre LQ λ=10 − Original LQ λ=100 | -0.003962 | [-0.0181, +0.0104] | 29 / 37 / 1 |
| secondary: grid vs baseline | Two-centre LQ λ=1000 − Original LQ λ=100 | -0.005830 | [-0.0203, +0.0081] | 31 / 34 / 2 |
| secondary: same λ (descriptive) | Two-centre LQ λ=0 − Original LQ λ=0 | -0.002655 | [-0.0174, +0.0120] | 33 / 33 / 1 |
| secondary: same λ (descriptive) | Two-centre LQ λ=10 − Original LQ λ=10 | -0.003027 | [-0.0178, +0.0118] | 29 / 35 / 3 |
| secondary: same λ (descriptive) | Two-centre LQ λ=100 − Original LQ λ=100 | -0.004704 | [-0.0191, +0.0095] | 30 / 36 / 1 |
| secondary: same λ (descriptive) | Two-centre LQ λ=1000 − Original LQ λ=1000 | -0.002872 | [-0.0162, +0.0099] | 36 / 31 / 0 |
| secondary: validation-selected (SELECTION-BIASED) | Two-centre LQ λ=0 − Original LQ λ=100 | -0.003925 | [-0.0181, +0.0105] | 30 / 36 / 1 |
| reference vs baseline | Quality (mean_rating) − Original LQ λ=100 | -0.027628 | [-0.0493, -0.0081] | 28 / 39 / 0 |
| reference vs baseline | Original Euclidean full8 − Original LQ λ=100 | -0.092827 | [-0.1206, -0.0641] | 12 / 55 / 0 |
| reference vs baseline | Original Hybrid full8 λ=0 − Original LQ λ=100 | -0.008114 | [-0.0169, +0.0004] | 27 / 39 / 1 |
| reference vs baseline | Two-centre Euclidean − Original LQ λ=100 | -0.085977 | [-0.1131, -0.0577] | 12 / 55 / 0 |
| reference vs baseline | Two-centre Hybrid λ=0 − Original LQ λ=100 | -0.015628 | [-0.0321, -0.0002] | 29 / 38 / 0 |

Validation-selected two-centre model: **Two-centre LQ λ=0** (SELECTION-BIASED: chosen on these same users).

## Coefficients (B20)

| | alpha | beta | bias | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Two-centre Hybrid λ=0 | -0.0516 | +0.3542 | +3.6576 |  |  |  |  |  |  |  |  |
| Two-centre LQ λ=0 |  | +0.3529 | +3.9019 | +0.3993 | +0.4239 | +0.2605 | +0.1452 | +0.1321 | +0.0166 | +0.0704 | +0.0311 |
| Two-centre LQ λ=10 |  | +0.3528 | +3.8983 | +0.3954 | +0.4190 | +0.2581 | +0.1431 | +0.1302 | +0.0166 | +0.0704 | +0.0312 |
| Two-centre LQ λ=100 |  | +0.3515 | +3.8700 | +0.3632 | +0.3803 | +0.2378 | +0.1266 | +0.1154 | +0.0166 | +0.0704 | +0.0321 |
| Two-centre LQ λ=1000 |  | +0.3367 | +3.7413 | +0.1992 | +0.1999 | +0.1319 | +0.0610 | +0.0546 | +0.0166 | +0.0693 | +0.0382 |
| Original Hybrid λ=0 (stored) | -0.0652 | +0.3461 | +3.8359 |  |  |  |  |  |  |  |  |
| Original LQ λ=0 (stored) |  | +0.3597 | +4.2012 | +0.4334 | +0.3324 | +0.7375 | +0.2007 | +0.2819 | +0.0156 | +0.0832 | +0.0440 |
| Original LQ λ=10 (stored) |  | +0.3594 | +4.1907 | +0.4260 | +0.3292 | +0.7162 | +0.1959 | +0.2747 | +0.0156 | +0.0831 | +0.0442 |
| Original LQ λ=100 (stored) |  | +0.3570 | +4.1149 | +0.3681 | +0.3003 | +0.5701 | +0.1612 | +0.2233 | +0.0157 | +0.0827 | +0.0452 |
| Original LQ λ=1000 (stored) |  | +0.3373 | +3.8889 | +0.1524 | +0.1470 | +0.1927 | +0.0594 | +0.0764 | +0.0151 | +0.0805 | +0.0507 |

## Clusters (centres are mathematical prototypes, not labelled interests)

| | units | 1-centre fallback | smaller cluster = 1 | smaller cluster ≤ 3 of 20 | median centre distance |
|---|---|---|---|---|---|
| training (background B20 Support) | 130 | 0 | 0 | 6 | 2.848 |
| validation (user × seed history) | 201 | 0 | 1 | 7 | 2.794 |

Smaller-cluster size counts — training: {3: 6, 4: 4, 5: 11, 6: 20, 7: 19, 8: 27, 9: 29, 10: 14}; validation: {1: 1, 2: 2, 3: 4, 4: 3, 5: 22, 6: 30, 7: 24, 8: 38, 9: 47, 10: 30}.
Share of validation candidates assigned to the larger centre: mean 57.8% (p10 33.3%, p90 83.3%).
