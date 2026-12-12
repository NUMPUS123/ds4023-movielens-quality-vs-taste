# Design — weighted rank fusion of the frozen LQ and ItemKNN predictions (validation only, exploratory)

## Status before this file

- Written after the reproducibility-only export passed and **before any rank-fusion result was computed**. It is hashed into `design_hash.json`; it is not edited afterwards, and any deviation is logged in `DIAGNOSTIC_LOG.md`.
- **Export** (`export_scores.py`, `outputs/export_manifest.json`): it re-ran the frozen ItemKNN diagnostic code (design `cea912a1…`) read-only.
  - 13,560 validation candidate rows; keys unique.
  - Per-user-seed AUCs of the original LQ, the pure collaborative score and the score blend α=0.5 are equal to the saved ones (max |Δ| = 0, tolerance 1e-12).
- **Status:** exploratory. The 67 L20 validation users have been examined repeatedly.

## 1. Question

Does combining **ranks** of the frozen LQ score and the raw ItemKNN score work better than the existing **score** fusion?

**Primary comparison:** selected rank fusion versus the frozen score fusion (score-fusion α = 0.5). The rank-fusion α and the score-fusion α are different, non-equivalent parameters. They are written α_rank and α_score below.

## 2. Inputs (only these; nothing trained, no similarities recomputed here)

- **Scores:** `outputs/validation_candidate_scores.npz`, with columns userId, seed, movieId, label, lq_score, cf_raw, score_blend_a05.
- **Score-fusion comparator:** `score_blend_a05` is the frozen comparator `lq + 0.5 · (LQ_scale/CF_scale) · cf` with the recorded full-precision ratio 25.95939382885072. It is not retuned.
- **Test users:** no test-user outcome is read.

## 3. Weighted rank fusion (per user × seed candidate set, separately)

1. **Rank each component.** N = number of candidates. Each component is ranked in descending order (rank 1 = best) with `scipy.stats.rankdata(-score, method="average")`. Tied scores get their average rank; ties are never broken by movieId, row order or label.
2. **Convert ranks to percentiles:** percentile = (N − rank) / (N − 1), which lies in [0, 1] with 1 = best.
3. **Fuse:** fused = (1 − α_rank) · LQ_percentile + α_rank · CF_percentile.

**Grid (fixed):** α_rank ∈ {0, 0.1, 0.25, 0.5}.

**Special cases**, in this order:
- α_rank = 0 → the original LQ scores, returned directly;
- N ≤ 1 → the original LQ scores;
- all CF scores in the set identical → the original LQ scores.
- Otherwise the zero-CF candidates form one tied group with an average rank. A zero is "no collaborative evidence", not a dislike. Positive-CF candidates can move above zero-CF candidates, so zero-CF candidates do **not** keep their original positions.

**Fixed rules:** labels are never used to build ranks, percentiles or candidate sets. No RRF, no other tie rule, weight or normalisation is added after results are seen.

## 4. Selection and comparisons

- **Aggregation:** per-user ROC-AUC (`evaluate.roc_auc`). Seeds are averaged within each user, then users are averaged equally.
- **Selection:** α_rank is chosen by the highest mean validation user AUC. Ties go to the smaller α_rank. Selecting α_rank = 0 means rank fusion is not used.
- **Uncertainty:** `evaluate.paired_user_comparison`, the original procedure: paired over users, 95% percentile bootstrap with 10,000 resamples and seed 0, plus improved / worsened / tied counts.
- **Comparisons** for every α_rank:
  - (a) versus the original frozen LQ;
  - (b) versus the frozen score fusion (α_score = 0.5).
- **Primary:** selected α_rank versus the score fusion.

**Reported alongside:**
- the fraction of zero CF scores;
- the number of all-equal-CF candidate sets (fallbacks);
- candidate-set size summaries (min, quartiles, max).

## 5. Interpretation rules (fixed in advance)

- **A higher validation mean is an exploratory observation, not a confirmed improvement.** The intervals are descriptive and are not corrected for selection or multiple comparisons.
- **The result depends on the candidate set.** Rank fusion is computed within each user's held-out candidate set, so results do not generalise to full-catalogue recommendation.
- **Ranks discard score gaps,** which may reduce performance.
- **Recommendation rule:** if no rank-fusion α_rank has a higher mean than the score fusion, the existing score fusion is retained as the candidate method. No further search follows a disappointing result.

## 6. Correctness checks (before the comparison is read)

1. **α_rank = 0:** reproduces the original LQ scores exactly and the saved original LQ per-user AUCs.
2. **Percentiles keep each component's order and ties:** for every set and every pair of candidates, `s_i > s_j ⇔ p_i > p_j` and `s_i = s_j ⇔ p_i = p_j`.
3. **Equal CF scores get equal CF percentiles,** including the zero group.
4. **Fallbacks:** an all-equal CF set falls back to the original LQ (synthetic and real), and so does N ≤ 1.
5. **Row order does not matter:** shuffling candidate rows does not change movie-level predictions after realignment.
6. **Labels do not matter:** changing labels leaves all predictions unchanged.
7. **Matches the earlier diagnostic:** users, seeds, candidates, labels and aggregation match it. The saved means of the original LQ (0.7145802688566542) and the score fusion (0.7210831725819501) are reproduced within 1e-12.
8. **Deterministic and finite:** two runs are identical and all scores are finite.
9. **Protected files are unchanged:** `hashes_before.sha256` equals `hashes_after.sha256`.
