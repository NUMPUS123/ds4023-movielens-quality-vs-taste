# RecVAE with Quality fallback — L20 validation results (exploratory, selection-biased)

Run 2026-12-03 09:43:27. 67 validation users × evaluation seeds 0–2; training seeds 1–3. No test user, no E2, no ensembling. Intervals: paired user bootstrap (10,000, seed 0), descriptive; they do not account for repeated model selection on these users, and multiple comparisons are uncorrected.

**Primary — RecVAE+QF config D (background-selected; training seeds averaged) − LQ + ItemKNN fusion: -0.0454 [-0.0686, -0.0240] | 23/44/0** (difference [95% CI] | better/worse/tied users).

Descriptive verdict: **RecVAE does not beat the existing fusion on validation; retain the current method**.

| model | mean AUC | Δ vs fusion [95% CI] | b/w/t | Δ vs original LQ [95% CI] | b/w/t | Δ vs Quality [95% CI] | b/w/t |
|---|---|---|---|---|---|---|---|
| LQ + ItemKNN fusion (α_score=0.5) (frozen) | 0.721083 | | | | | | |
| Original LQ λ=100 (frozen) | 0.714580 | | | | | | |
| Quality (frozen) | 0.686952 | | | | | | |
| **RecVAE+QF A**, seeds averaged | 0.674533 | -0.0465 [-0.0685, -0.0265] | 20/47/0 | -0.0400 [-0.0662, -0.0158] | 22/45/0 | -0.0124 [-0.0395, +0.0159] | 26/40/1 |
| RecVAE+QF A train-seed 1 | 0.670022 | -0.0511 [-0.0765, -0.0275] | 19/48/0 | -0.0446 [-0.0737, -0.0175] | 22/45/0 | -0.0169 [-0.0474, +0.0145] | 28/39/0 |
| RecVAE+QF A train-seed 2 | 0.672785 | -0.0483 [-0.0706, -0.0279] | 20/46/1 | -0.0418 [-0.0680, -0.0171] | 21/46/0 | -0.0142 [-0.0414, +0.0147] | 24/42/1 |
| RecVAE+QF A train-seed 3 | 0.680792 | -0.0403 [-0.0625, -0.0191] | 20/46/1 | -0.0338 [-0.0603, -0.0092] | 26/40/1 | -0.0062 [-0.0340, +0.0226] | 27/38/2 |
| **RecVAE+QF B**, seeds averaged | 0.672683 | -0.0484 [-0.0704, -0.0280] | 20/47/0 | -0.0419 [-0.0680, -0.0175] | 24/42/1 | -0.0143 [-0.0410, +0.0139] | 26/41/0 |
| RecVAE+QF B train-seed 1 | 0.669287 | -0.0518 [-0.0774, -0.0277] | 19/47/1 | -0.0453 [-0.0743, -0.0179] | 23/43/1 | -0.0177 [-0.0486, +0.0144] | 25/42/0 |
| RecVAE+QF B train-seed 2 | 0.667827 | -0.0533 [-0.0761, -0.0321] | 20/45/2 | -0.0468 [-0.0735, -0.0222] | 23/44/0 | -0.0191 [-0.0453, +0.0086] | 22/44/1 |
| RecVAE+QF B train-seed 3 | 0.680937 | -0.0401 [-0.0620, -0.0196] | 21/46/0 | -0.0336 [-0.0593, -0.0097] | 25/41/1 | -0.0060 [-0.0332, +0.0221] | 28/38/1 |
| **RecVAE+QF C**, seeds averaged | 0.673882 | -0.0472 [-0.0704, -0.0257] | 24/42/1 | -0.0407 [-0.0672, -0.0156] | 25/41/1 | -0.0131 [-0.0420, +0.0164] | 26/41/0 |
| RecVAE+QF C train-seed 1 | 0.678284 | -0.0428 [-0.0667, -0.0208] | 22/44/1 | -0.0363 [-0.0623, -0.0116] | 23/42/2 | -0.0087 [-0.0383, +0.0214] | 26/41/0 |
| RecVAE+QF C train-seed 2 | 0.669474 | -0.0516 [-0.0764, -0.0278] | 22/45/0 | -0.0451 [-0.0731, -0.0185] | 27/40/0 | -0.0175 [-0.0471, +0.0135] | 24/43/0 |
| RecVAE+QF C train-seed 3 | 0.673889 | -0.0472 [-0.0726, -0.0236] | 23/44/0 | -0.0407 [-0.0710, -0.0132] | 23/44/0 | -0.0131 [-0.0440, +0.0179] | 27/40/0 |
| **RecVAE+QF D (primary)**, seeds averaged | 0.675640 | -0.0454 [-0.0686, -0.0240] | 23/44/0 | -0.0389 [-0.0662, -0.0142] | 26/40/1 | -0.0113 [-0.0403, +0.0182] | 29/38/0 |
| RecVAE+QF D train-seed 1 | 0.671137 | -0.0499 [-0.0727, -0.0294] | 21/45/1 | -0.0434 [-0.0701, -0.0196] | 22/44/1 | -0.0158 [-0.0444, +0.0131] | 28/37/2 |
| RecVAE+QF D train-seed 2 | 0.678077 | -0.0430 [-0.0677, -0.0192] | 25/42/0 | -0.0365 [-0.0653, -0.0091] | 26/41/0 | -0.0089 [-0.0393, +0.0225] | 25/41/1 |
| RecVAE+QF D train-seed 3 | 0.677706 | -0.0434 [-0.0690, -0.0197] | 19/47/1 | -0.0369 [-0.0669, -0.0095] | 24/43/0 | -0.0092 [-0.0407, +0.0222] | 27/40/0 |

Best on validation: config D (selection-biased; reported, not used for the primary comparison).

## Configurations, training and seed variability

| config | hidden / latent / γ | epochs e* (background OOF) | background OOF AUC | trainable params | train s (3 seeds) | SD of seed means | mean within-user SD |
|---|---|---|---|---|---|---|---|
| A | 128 / 32 / 0.005 | 100 | 0.6924 | 667,226 | 26, 25, 26 | 0.0056 | 0.0331 |
| B | 128 / 32 / 0.01 | 100 | 0.6937 | 667,226 | 26, 26, 26 | 0.0072 | 0.0332 |
| C | 64 / 16 / 0.005 | 400 | 0.6971 | 317,018 | 47, 47, 47 | 0.0044 | 0.0307 |
| D | 64 / 16 / 0.01 | 200 | 0.7002 | 317,018 | 33, 33, 33 | 0.0039 | 0.0329 |

## Coverage and fallback (final vocabulary, 201 user × seed)

- Vocabulary: 3,674 movies. History movies in vocabulary: 88.7%; empty histories: 0 / 201.
- Candidates supported: 75.2% of 13,560 (liked 84.3%, low-rated 68.6%). Scores from the Quality fallback: 24.8%; user × seeds with any fallback: 165.

## Descriptive: supported candidates only (not the main metric)

201 user × seeds (67 users) with ≥1 liked and ≥1 low-rated supported candidate.

| model | Δ vs fusion on the same subset [95% CI] | b/w/t |
|---|---|---|
| RecVAE A | -0.0404 [-0.0621, -0.0181] | 21/46/0 |
| RecVAE B | -0.0425 [-0.0643, -0.0203] | 20/47/0 |
| RecVAE C | -0.0422 [-0.0659, -0.0177] | 23/43/1 |
| RecVAE D | -0.0399 [-0.0635, -0.0158] | 23/44/0 |
