# Design — ItemKNN collaborative score added to the frozen Learned Quadratic score (validation only, exploratory)

## Sequence

1. The rules below (§1–§4, §6–§9) were written before any collaborative-filtering code was run.
2. §5 was then completed with the two scales. They were computed from background users only, and no validation or test user was scored.
3. The file was then hashed into `design_hash.json`. Validation users are scored only after that hash, and the file is not changed afterwards.
4. Any later deviation is recorded in `DIAGNOSTIC_LOG.md`.

## 1. Question and status

- **Question:** does item-based collaborative information add ranking value to the frozen original Learned Quadratic (LQ) model?
- **What stays fixed:** the original LQ is **not** replaced or retrained. Its stored B20 coefficients at λ=100 (the frozen selection) are used as they are.
- **Status:** exploratory. The 67 L20 validation users were already used for the original selection and for four earlier diagnostics, so no result here is independent confirmation.

## 2. What is reused unchanged (read-only, bytecode writing disabled)

- **Original code:** `../ds4023_project_hybrid`, imported read-only. Its stored coefficients are in `artifacts/coefficients.json`, checked against the data fingerprint.
- **Evaluation setup:**
  - user split, seeds 0, 1, 2;
  - L20 histories (`u.history(20)`), held-out candidates (`u.test_movie_ids`) and labels (`u.test_labels`);
  - `evaluate.roc_auc` (Mann-Whitney, ties 0.5) and `evaluate.paired_user_comparison` (seeds averaged within user, 10,000 bootstrap resamples over users, seed 0).
- **Background supervision:** folds (`fold_seed` 2027), Support/Query (`support_seed` 2028) and the B20 rows of `background_training.build_supervision`.
- **Legacy scripts not reused:** `collaborative_cf*.py` are pre-fix exploratory scripts. They use matrices that include evaluation users' data and other formulas. Their code and results are not reused.

## 3. ItemKNN model (fixed; not tuned)

**Training matrix**
- One row per user in the training set, one column per movie.
- Entry = 1 if the user rated the movie ≥ 4.0 (the original "liked" threshold `pos_threshold`), else 0.
- A 0 means "no observed like", not a dislike.
- Ratings of validation and test users never enter; only `split.background_ratings` is read.
- Movies with no like in the training set have no item vector.

**Similarity**
- Co-like counts: n_common(i,j) = number of training users who liked both i and j, computed by a sparse product Xᵀ X.
- Binary cosine: cos(i,j) = n_common(i,j) / √(n_i n_j), where n_i is the number of likes of movie i.
- Significance shrinkage: sim(i,j) = cos(i,j) · n_common(i,j) / (n_common(i,j) + 10).
- Self-similarity is set to 0.

**Neighbours**
- For each candidate movie i, only the 50 largest **positive** sim(i,j) are kept.
- Ties go to the smaller movieId.
- Fewer than 50 positive neighbours: all are kept.
- The result is a row-wise top-k, so it is not necessarily symmetric.

**Raw collaborative score** for a user with L20 liked history H (|H| = 20) and candidate c:

cf(c) = Σ_{h ∈ H} sim_top50(c, h) / |H|

- It is 0 when c is unknown to the training matrix, when no history movie is among c's retained neighbours, or when history movies are unknown.
- Every evaluated user and candidate is kept.
- **Inference matrix:** for validation scoring, the training matrix uses **all** background users.

## 4. Background out-of-fold calibration rows (scales only)

- **Rows:** exactly the original B20 rows from `build_supervision`: 130 background users, Support = history, Query = candidates.
- **Collaborative score per fold:** for each background fold f, the ItemKNN matrix uses only background users of the other four folds (all their ratings ≥ 4). The Query rows of fold-f users are scored with their own Support as history.
- **LQ reference score:** the frozen original LQ λ=100 score of the same row, computed as `training.design_matrix(rows, "learned_quadratic", "full8") @ coef`. That is the original LQ formula with the Support centroid in out-of-fold features.
- **What these rows are for:** calibrating scales only. They are not an independent performance estimate.

## 5. Scales (from §4 rows only; no validation or test labels or outcomes)

**Rule:** a scale is the standard deviation (population SD, ddof=0) of the score over all B20 background Query rows. Scores are **not** mean-centred in the blend, so a collaborative score of 0 stays 0.

**Zero-variance guard:** if the collaborative SD is not finite or is < 1e-12, the ratio LQ_scale/CF_scale is set to 0 (every blend equals the original LQ) and this is flagged. The same rule applies if the LQ SD is not finite.

**Recorded values** (computed by `calibrate.py` before this file was hashed):

| quantity | value |
|---|---|
| calibration rows / users | 12,517 / 130 (B20 background Query rows) |
| LQ_scale = SD of frozen LQ λ=100 score | 0.5550567282560643 |
| CF_scale = SD of out-of-fold raw cf | 0.02138172916962283 |
| ratio LQ_scale / CF_scale | 25.95939382885072 |
| zero-variance guard triggered | False |
| rows with cf > 0 / candidate known (background) | 52.6% / 79.8% |

`outputs/scales.json` sha256 `29f1015114f951b502ea9d32a92a68e9cdf959c2bd8bb93b81962ed4701eb0c8`; the ratio above is used for every blend.

## 6. Blend (LQ not retrained)

blended = LQ_score + α · (LQ_scale / CF_scale) · cf, for α ∈ {0, 0.1, 0.25, 0.5, 1.0} only.

- α = 0 reproduces the original LQ predictions exactly, and cf = 0 gives exactly the original LQ score.
- **Selection:** α is chosen by the highest mean validation AUC over users, with seeds averaged within each user first. Ties go to the smaller α.
- No other α, similarity formula, k, shrinkage constant, threshold or normalisation is tried after results are seen.

## 7. Reported (validation L20 only; test users and E2 are not run)

**Models:**
- Quality (mean_rating);
- original frozen LQ λ=100;
- pure collaborative score cf;
- each blend α ∈ {0.1, 0.25, 0.5, 1.0} (α=0 is identical to the original LQ, and its identity is checked).

**For each model:**
- mean user-level AUC;
- paired difference versus the original LQ and versus Quality;
- 95% percentile bootstrap CI over users;
- improved / worsened / tied user counts.

**Coverage definitions:**
- **history-level:** share of history movies that have a background item vector (≥ 1 background like);
- **usable history:** a user × seed history for which at least one candidate gets cf > 0;
- **candidate-level:** share of candidate predictions with cf > 0, and share of candidates with an item vector.
- These are also reported for the background calibration rows.

**Caveats stated with the results:**
- the intervals are descriptive;
- multiple comparisons are uncorrected;
- choosing α on these same validation users makes the selected result optimistic.

**Descriptive verdict** (practical thresholds, not statistical proof), with gain = mean AUC(selected α) − mean AUC(original LQ):
- selected α = 0 → "no validation improvement";
- 0 < gain < 0.005 → "small exploratory gain";
- gain ≥ 0.005 → "potentially useful exploratory gain requiring fresh confirmation".

## 8. Correctness checks (run before the validation comparison)

1. **α = 0:** reproduces the original LQ scores bit-for-bit and the frozen validation AUC (0.7145802688566543, within 1e-12).
2. **No validation or test ratings in training:**
   - the training-matrix users equal the background users exactly;
   - permuting every validation and test user's ratings leaves the matrix, the similarities and the scales unchanged.
3. **Out-of-fold exclusion:** fold-f matrices contain no fold-f user. Permuting fold-f users' ratings leaves the fold-f matrix unchanged.
4. **Profiles:** each profile uses only the permitted Support/history movies. cf equals a direct per-candidate sum over the history only; adding non-history movies to the history argument changes it, and the official history is what is used.
5. **Held-out labels do not affect predictions:**
   - flipping held-out labels (labels are never passed to the scorer) leaves predictions unchanged;
   - changing held-out rating values while keeping labels leaves predictions unchanged.
6. **Missing coverage:** an unknown candidate, or a history with no known movie, gives exactly the original LQ score for every α.
7. **Matching the original evaluation:** users, histories, candidates, labels and seeds match. Original LQ and Quality per-user AUCs equal `reports/e1_validation_per_user.csv`.
8. **Determinism and integrity:** two complete runs are bit-identical, and protected files are unchanged (`hashes_before.sha256` and `hashes_after.sha256`).

## 9. Stop rule

After reporting validation results the work stops:
- no test users, no E2;
- no integration into the final pipeline;
- no further search if the result is disappointing.
