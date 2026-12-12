# ItemKNN + frozen LQ — L20 validation results (exploratory)

Run 2026-11-30 20:27:42. 67 validation users, seeds 0–2 averaged within user; no test user scored, no E2. The validation users were examined repeatedly before; intervals are descriptive (95% percentile bootstrap over users, 10,000 resamples), multiple comparisons are uncorrected, and choosing α on these users is optimistic.

Ratio LQ_scale/CF_scale = 25.9594 (background out-of-fold calibration only). Original LQ reproduces the frozen value (|Δ| 1.1e-16); α=0 is identical to it.

**Selected α = 0.5** (highest mean; ties → smaller α). Gain vs original LQ = +0.006503. Descriptive verdict: **potentially useful exploratory gain requiring fresh confirmation**.

| model | mean AUC | Δ vs original LQ [95% CI] | better/worse/tied | Δ vs Quality [95% CI] | better/worse/tied |
|---|---|---|---|---|---|
| Quality (mean_rating) | 0.686952 | — | — | — | — |
| Original LQ λ=100 (frozen) | 0.714580 | — | — | +0.0276 [+0.0081, +0.0493] | 39/28/0 |
| Pure collaborative (ItemKNN cf) | 0.655753 | -0.0588 [-0.0830, -0.0358] | 16/50/1 | -0.0312 [-0.0570, -0.0050] | 26/41/0 |
| Blend α=0 | 0.714580 | identical to original LQ |  | same as original LQ |  |
| Blend α=0.1 | 0.717005 | +0.0024 [-0.0005, +0.0049] | 44/15/8 | +0.0301 [+0.0110, +0.0509] | 39/28/0 |
| Blend α=0.25 | 0.719933 | +0.0054 [-0.0002, +0.0103] | 46/16/5 | +0.0330 [+0.0141, +0.0537] | 39/27/1 |
| Blend α=0.5 | 0.721083 | +0.0065 [-0.0017, +0.0139] | 45/18/4 | +0.0341 [+0.0158, +0.0545] | 40/25/2 |
| Blend α=1 | 0.719987 | +0.0054 [-0.0062, +0.0159] | 42/23/2 | +0.0330 [+0.0138, +0.0540] | 42/24/1 |

## Collaborative coverage (validation, 201 user × seed)

- History movies with a background item vector: 88.7%; histories with all 20 known: 56 / 201.
- Usable histories (≥1 candidate with cf > 0): 201 / 201.
- Candidate predictions with cf > 0: 40.9% of 13,560 (liked candidates 53.5%, low-rated candidates 31.8%); candidates with an item vector: 75.2%.
- Per user × seed share of candidates with cf > 0: p10 28.1%, median 60.6%, p90 87.5%.
- Background calibration rows: cf > 0 52.6%, candidate known 79.8%.
