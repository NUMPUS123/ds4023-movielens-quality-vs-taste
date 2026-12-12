# Synopsis-similarity diagnostic — L20 validation results (exploratory)

Run 2026-11-30 18:16:18. 67 validation users, seeds [0, 1, 2] averaged within user. No test user scored. Baseline = original LQ full8 λ=100 (stored coefficients), reproduced exactly (|Δ| to frozen 1.1e-16; per-user AUCs identical to the original evaluation path).

## Primary: augmented λ=100 − original λ=100 → **not supported** (pre-declared rule)

| model | mean AUC | diff vs baseline | 95% bootstrap CI | improved / worsened / tied | η |
|---|---|---|---|---|---|
| Augmented LQ+synopsis λ=100 | 0.7144113611 | -0.000169 | [-0.0010, +0.0006] | 20 / 30 / 17 | +0.0899 |

## All candidates vs the baseline

| model | mean AUC | diff vs baseline | 95% bootstrap CI | improved / worsened / tied | η |
|---|---|---|---|---|---|
| Original LQ λ=100 (baseline) | 0.7145802689 | — | — | — | |
| Quality (mean_rating) | 0.6869521981 | -0.027628 | [-0.0493, -0.0081] | 28 / 39 / 0 |  |
| Original LQ λ=0 | 0.7133098187 | -0.001270 | [-0.0038, +0.0016] | 16 / 38 / 13 |  |
| Original LQ λ=10 | 0.7136450010 | -0.000935 | [-0.0029, +0.0012] | 18 / 38 / 11 |  |
| Original LQ λ=1000 | 0.7116223829 | -0.002958 | [-0.0082, +0.0021] | 29 / 35 / 3 |  |
| Augmented LQ+synopsis λ=0 | 0.7144687686 | -0.000112 | [-0.0026, +0.0026] | 23 / 37 / 7 | +0.1370 |
| Augmented LQ+synopsis λ=10 | 0.7146872217 | +0.000107 | [-0.0021, +0.0025] | 24 / 35 / 8 | +0.1297 |
| Augmented LQ+synopsis λ=100 | 0.7144113611 | -0.000169 | [-0.0010, +0.0006] | 20 / 30 / 17 | +0.0899 |
| Augmented LQ+synopsis λ=1000 | 0.7120031611 | -0.002577 | [-0.0076, +0.0023] | 30 / 35 / 2 | +0.0264 |

## Same-λ differences (augmented − original at that λ; descriptive)

| λ | diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|
| 0 | +0.001159 | [-0.0005, +0.0033] | 25 / 26 / 16 |
| 10 | +0.001042 | [-0.0002, +0.0025] | 28 / 23 / 16 |
| 100 | -0.000169 | [-0.0010, +0.0006] | 20 / 30 / 17 |
| 1000 | +0.000381 | [-0.0001, +0.0009] | 23 / 15 / 29 |

## Secondary (OPTIMISTIC: λ selected on these users): augmented λ=10 vs original selected λ=100

| model | diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|
| Augmented λ=10 − Original λ=100 | +0.000107 | [-0.0021, +0.0025] | 24 / 35 / 8 |

## Fallback (sim = 0)

- Training (B20 background Query rows): 198 / 12517 rows (1.6%); candidate without text in 198 rows; users without a usable Support profile: 0 / 130; Support movies with text: 99.0%.
- Validation (user × seed): unusable profiles 0 / 201; history movies with text 97.8%; candidates on fallback 240 / 13560 (1.8%).

Fallback rate by candidate genre (validation candidates, top 8; full tables in CSV):

| genre | candidates | fallback | rate |
|---|---|---|---|
| (no genres listed) | 7.0 | 5.0 | 71.4% |
| Documentary | 177.0 | 79.0 | 44.6% |
| Animation | 744.0 | 29.0 | 3.9% |
| Musical | 475.0 | 17.0 | 3.6% |
| War | 575.0 | 19.0 | 3.3% |
| Children | 1208.0 | 22.0 | 1.8% |
| Fantasy | 1501.0 | 23.0 | 1.5% |
| Horror | 1029.0 | 15.0 | 1.5% |

## Augmented coefficients at B20 ([w1..w8, β, η, b])

| λ | coefficients |
|---|---|
| 0 | +0.4296, +0.3259, +0.7331, +0.1973, +0.2950, +0.0153, +0.0828, +0.0443, +0.3600, +0.1370, +4.1286 |
| 10 | +0.4225, +0.3231, +0.7121, +0.1928, +0.2867, +0.0154, +0.0827, +0.0444, +0.3597, +0.1297, +4.1220 |
| 100 | +0.3660, +0.2966, +0.5679, +0.1594, +0.2299, +0.0155, +0.0824, +0.0454, +0.3572, +0.0899, +4.0673 |
| 1000 | +0.1522, +0.1465, +0.1925, +0.0593, +0.0770, +0.0150, +0.0804, +0.0507, +0.3374, +0.0264, +3.8750 |
