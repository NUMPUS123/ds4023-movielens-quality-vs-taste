# Richer preference information — L20 validation results (exploratory)

Run 2026-12-03 10:21:11. 67 validation users × seeds 0–2 (averaged within user). No test user, no E2, no tuning. Intervals: paired user bootstrap (10,000, seed 0), descriptive; repeated use of these users and multiple comparisons are not accounted for.

| model | mean AUC | Δ vs original LQ [95% CI] | b/w/t | Δ vs LQ+ItemKNN fusion [95% CI] | b/w/t | Δ vs Quality [95% CI] | b/w/t |
|---|---|---|---|---|---|---|---|
| Quality (frozen) | 0.686952 | | | | | | |
| Original LQ λ=100 (frozen) = V0 (identical per user) | 0.714580 | | | | | | |
| LQ + ItemKNN fusion (frozen) | 0.721083 | | | | | | |
| V1 rating-weighted history | 0.715514 | +0.0009 [-0.0035, +0.0052] | 31/30/6 | -0.0056 [-0.0152, +0.0045] | 22/42/3 | +0.0286 [+0.0076, +0.0518] | 38/28/1 |
| V2 + neutral-rating profile | 0.728828 | +0.0142 [+0.0011, +0.0269] | 44/20/3 | +0.0077 [-0.0060, +0.0208] | 37/30/0 | +0.0419 [+0.0178, +0.0681] | 39/28/0 |
| V3 fine genres (19) | 0.717617 | +0.0030 [-0.0048, +0.0111] | 37/30/0 | -0.0035 [-0.0128, +0.0061] | 30/37/0 | +0.0307 [+0.0114, +0.0515] | 39/28/0 |
| V4 all three | 0.732499 | +0.0179 [+0.0004, +0.0352] | 44/20/3 | +0.0114 [-0.0058, +0.0280] | 39/26/2 | +0.0455 [+0.0206, +0.0710] | 47/20/0 |
| V4 + ItemKNN (α=0.5) | 0.739876 | +0.0253 [+0.0069, +0.0427] | 45/21/1 | +0.0188 [+0.0041, +0.0326] | 43/22/2 | +0.0529 [+0.0290, +0.0779] | 50/17/0 |

Descriptive verdicts (V1–V4 vs original LQ; V4 + ItemKNN vs the fusion):

- V1 rating-weighted history: **small exploratory difference**
- V2 + neutral-rating profile: **potentially useful exploratory gain requiring fresh confirmation**
- V3 fine genres (19): **small exploratory difference**
- V4 all three: **potentially useful exploratory gain requiring fresh confirmation**
- V4 + ItemKNN (α=0.5) (vs fusion): **potentially useful exploratory gain requiring fresh confirmation**

Training rows: V0/V1/V3 12,517 rows / 130 users; V2/V4 12,511 / 129 (excluded 1 user with < 3 neutral ratings). V4 + ItemKNN ratio = 31.1378.
