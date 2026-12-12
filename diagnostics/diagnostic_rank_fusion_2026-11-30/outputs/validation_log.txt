# Weighted rank fusion — L20 validation results (exploratory)

Run 2026-11-30 20:42:00. 67 validation users, seeds 0–2 averaged within user, then users equally. No test user, no E2, no training. Intervals: paired user bootstrap (10,000, seed 0), descriptive; not corrected for α selection or multiple comparisons. Rank fusion is computed within each held-out candidate set and does not generalise to full-catalogue ranking. α_rank and α_score are different parameters.

**Selected α_rank = 0.25** (highest mean, ties → smaller). **Primary — selected rank fusion − score fusion (α_score=0.5): -0.0013 [-0.0064, +0.0039] | 28/38/1** (difference [95% CI] | better/worse/tied).

Recommendation: retain the existing score fusion (α_score=0.5) as the candidate method; no rank-fusion α_rank has a higher validation mean.

| model | mean AUC | Δ vs original LQ [95% CI] | better/worse/tied | Δ vs score fusion [95% CI] | better/worse/tied |
|---|---|---|---|---|---|
| Original LQ λ=100 (frozen) | 0.714580 | — | — | -0.0065 [-0.0139, +0.0017] | 18/45/4 |
| Score fusion α_score=0.5 (frozen) | 0.721083 | +0.0065 [-0.0017, +0.0139] | 45/18/4 | — | — |
| Pure collaborative (ItemKNN cf) | 0.655753 | -0.0588 [-0.0830, -0.0358] | 16/50/1 | -0.0653 [-0.0847, -0.0465] | 13/54/0 |
| Rank fusion α_rank=0 | 0.714580 | identical to original LQ | — | same as the LQ row | — |
| Rank fusion α_rank=0.1 | 0.717852 | +0.0033 [+0.0022, +0.0044] | 45/10/12 | -0.0032 [-0.0101, +0.0044] | 19/45/3 |
| Rank fusion α_rank=0.25 | 0.719745 | +0.0052 [+0.0009, +0.0092] | 40/23/4 | -0.0013 [-0.0064, +0.0039] | 28/38/1 |
| Rank fusion α_rank=0.5 | 0.714916 | +0.0003 [-0.0097, +0.0097] | 32/32/3 | -0.0062 [-0.0124, +0.0002] | 25/41/1 |

## Candidate sets and CF ties

- Candidate sets: 201 (user × seed); size min 8, Q1 21, median 40, Q3 75, max 704 (mean 67.5).
- Zero CF scores: 59.1% of candidates (liked 46.5%, low-rated 68.2%); they form one tied group per set at its average rank.
- All-equal-CF sets (fallback to original LQ): 0.
