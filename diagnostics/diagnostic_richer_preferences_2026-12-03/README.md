# Richer preference information within ml-latest-small — exploratory, validation only (2026-12-03)

**Question:** does more information about each user's taste, taken from the original dataset, improve on the final model (original LQ λ=100)?
- LQ currently sees each user only as the unweighted mean of 20 liked movies in 8 coarse features.
- Design frozen and hashed first (`DESIGN.md`). Validation L20 only (67 users × seeds 0–2); no test user, no E2, no tuning (λ = 100 frozen).
- The final project, report, deck and ZIP are unchanged (7,520 protected files verified).

## Variants (all trained on background B20 Support/Query rows with the original cross-fitting)

- **V1 – rating strength:** the history centroid is weighted by rating − 3.5 (4.0 → 0.5, 4.5 → 1.0, 5.0 → 1.5).
- **V2 – neutral-rating profile:**
  - a second centroid ν is built from every movie the user rated 2.5–3.5, with learned weights on (x − ν)²;
  - neutral movies are never candidates, so no label enters;
  - this is a **protocol change**, because each user now reveals these extra rated movies (validation users have 6–1,012, median 53).
- **V3 – fine genres:** the 19 individual genres replace the 5 genre groups.
- **V4 – all three combined.** Also predeclared: **V4 + ItemKNN** at the frozen α = 0.5.
- **V0** reproduces the original LQ bit-for-bit: identical training rows, coefficients and scores.

## Results (validation L20; exploratory, these users were examined repeatedly; intervals are descriptive)

| model | mean AUC | Δ vs original LQ [95% CI] | better/worse | Δ vs LQ+ItemKNN fusion [95% CI] |
|---|---|---|---|---|
| Quality | 0.6870 | | | |
| Original LQ λ=100 (final model) | 0.7146 | — | | |
| LQ + ItemKNN fusion | 0.7211 | | | — |
| V1 rating-weighted | 0.7155 | +0.0009 [−0.0035, +0.0052] | 31/30 | −0.0056 |
| **V2 + neutral profile** | **0.7288** | **+0.0142 [+0.0011, +0.0269]** | 44/20 | +0.0077 [−0.0060, +0.0208] |
| V3 fine genres | 0.7176 | +0.0030 [−0.0048, +0.0111] | 37/30 | −0.0035 |
| **V4 all three** | **0.7325** | **+0.0179 [+0.0004, +0.0352]** | 44/20 | +0.0114 [−0.0058, +0.0280] |
| **V4 + ItemKNN** | **0.7399** | +0.0253 [+0.0069, +0.0427] | 45/21 | **+0.0188 [+0.0041, +0.0326]** |

**Reading:**
- **The neutral ratings carry the gain.** In V2 most ν weights are negative: candidates that resemble the movies a user found "just OK" are ranked lower. This is exactly the "not liked" information the liked-only history lacks.
- **Rating strength and finer genres add little alone.** V1 gains +0.09 points and V3 +0.30, both with intervals that include zero. Combined with the neutral profile (V4), the total is about +1.8 points.
- **The best combination:** V4 + ItemKNN reaches 0.740 AUC, +2.5 points over the final model and +1.9 points over the existing fusion.
- **Caveats:**
  - all of this is on the 67 repeatedly used validation users, with uncorrected multiple comparisons;
  - V2 and V4 use more information per user than the original protocol allows;
  - none of it is confirmed. The verdict for V2, V4 and V4 + ItemKNN is "potentially useful exploratory gain requiring fresh confirmation".

## Files

| path | contents |
|---|---|
| `DESIGN.md`, `design_hash.json` | frozen design |
| `DIAGNOSTIC_LOG.md` | timeline, including two implementation bugs caught before scoring |
| `richer.py` | variants |
| `tests/test_richer.py` | correctness checks; 6 of 6 passed (`outputs/check_log.txt`) |
| `run_validation.py` | the single validation run |
| `outputs/validation_summary.md`, `outputs/validation_results.json` | results and coefficients |
| `outputs/comparisons.csv`, `outputs/validation_per_user*.csv` | comparisons and per-user AUCs |
| `outputs/validation_candidate_scores.csv` | per-candidate scores |
| `protected_paths.txt`, `hashes_before.sha256`, `hashes_after.sha256` | integrity |
| `MANIFEST.sha256` | file hashes |
