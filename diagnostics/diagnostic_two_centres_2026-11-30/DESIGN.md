# Design — two-interest-centre diagnostic (validation only, exploratory)

Written 2026-11-30 before any two-centre code is run. The file is hashed into `design_hash.json` before training and is not changed afterwards. Any later deviation would be recorded in `DIAGNOSTIC_LOG.md` as a deviation, never written back into this file.

## 1. Question and status

- **Question:** does representing each user with **two** preference centres improve ranking over the existing single-centroid models?
- **Status:** validation-only exploratory work.
  - The 67 validation users have already been examined repeatedly, in the original selection and in three earlier diagnostics. So any result is exploratory, not independent confirmation.
  - Cluster centres are mathematical prototypes in feature space. They are not labelled or interpreted as semantic interests, and nothing here claims that they recover users' true interests.

## 2. Fixed scope

| item | value |
|---|---|
| Features | the original eight movie features (`data.FEATURE_NAMES`: 5 genre groups, year, popularity, mean_rating), exactly as `data.make_split` builds them; no rescaling, no extra features |
| Budget | L20 only, with B20 background coefficients |
| Users | the original 67 validation users eligible at L20 (`split.eligible_users(20, "validation")`), seeds 0, 1, 2 |
| Centres | exactly two, compared with the original single centre (mean of Support/history) |
| Training objective | raw-rating OLS / ridge via `training.fit_coefficients`, the original function: ridge on all columns but the intercept, every Query row with weight 1 (the original record weighting) |
| Excluded | synopsis features, fine genres, negative-feedback profiles, pairwise training, user balancing, other cluster counts, per-user choice of cluster count |
| Test users / E2 | not scored, not run |

- **Original modules:** imported read-only from `../ds4023_project_hybrid` with bytecode writing disabled (`python -B`, `sys.dont_write_bytecode = True`).
- **Legacy K-means scripts:** `kmeans_hybrid.py` and `kmeans_peruser.py` were inspected only. Their results, their in-sample training (features from all background ratings, rows over all of a user's ratings), their reuse of k=1 coefficients and their oracle or silhouette choice of k are **not** used.

## 3. Two centres from Support/history only

### K-means call

For one user, let S be the 20 × 8 matrix of Support/history feature vectors (float64).
- **Background user:** S = the user's B20 Support, with out-of-fold features from the other four folds.
- **Validation user:** S = `u.history(20)`, with the inference features.

K-means is run on S with exactly these settings:
`sklearn.cluster.KMeans(n_clusters=2, init="k-means++", n_init=10, max_iter=300, tol=1e-4, algorithm="lloyd", random_state=0, copy_x=True)`
- It runs inside `threadpoolctl.threadpool_limits(1)` (one thread, for bit-reproducibility).
- The scikit-learn, threadpoolctl and numpy versions are recorded in `dependency_versions.txt`.

### Centres and fallback

- **Fallback:** if S has fewer than 2 distinct rows (`np.unique(S, axis=0)`), K-means is not run and the user gets **one** centre, the mean of S, identical to the original centroid. Fallbacks are counted and reported.
- **Centres:** for each K-means label k, the centre is the arithmetic mean of the rows of S that carry label k. This is consistent with `labels_` by construction, whereas `cluster_centers_` can differ slightly if Lloyd stops before full convergence. With one centre the definition reduces exactly to the original `mu = S.mean(axis=0)`.
- **Order:** centres are ordered larger cluster first. Equal sizes are ordered lexicographically by the centre's coordinates (feature 0 first). This order is the tie-breaking order.

### What never enters

Query movies, held-out movies, ratings of any movie (beyond the fact that Support/history movies are positives, as in the original protocol) and AUC never enter centre construction. The number of centres is fixed at 2, except for the degenerate fallback above.

### Cluster diagnostics

For each background training user and each validation user × seed the following are recorded:
- the number of distinct Support rows and the fallback flag;
- both cluster sizes;
- singleton (smaller cluster has size 1);
- **highly imbalanced** (smaller cluster ≤ 3 of 20, i.e. ≤ 15%);
- the distance between the two centres;
- the share of candidates assigned to each centre.

## 4. Scores

**Assignment rule.** For a candidate x, the nearest centre is c*(x) = argmin_c ‖x − c‖², the ordinary squared Euclidean distance over all eight features in float64. Exact ties go to the first centre in the §3 order.

| model | score |
|---|---|
| Two-centre Euclidean | s = −‖x − c*(x)‖² |
| Two-centre Hybrid | s = α‖x − c*(x)‖² + βq + b |
| Two-centre Learned Quadratic | s = −Σ_j w_j (x_j − c*(x)_j)² + βq + b |

q is the movie's mean-rating feature (index 7), exactly as in the original models.

**Why Learned Quadratic assigns by plain Euclidean distance, not by its learned score:**
- **The model stays linear in its coefficients.** The squared-deviation features (x_j − c*(x)_j)² are then a fixed function of the data, known before any coefficient is fitted, so the coefficients are still an OLS/ridge solution like the original. If assignment depended on the learned weights, the features would depend on w and training would become a non-convex alternating problem, a different method from the original.
- **All three two-centre models share one assignment.** They differ only in how the deviation from that centre is scored, so their comparison isolates the scoring rule.
- **Choosing the centre that maximises the score would be optimistic.** Taking the better of two centres builds in a max over prototypes that the original single-centre model does not have. That would confound "two centres" with "best-of-two scoring".

Assignment is never switched to the score-maximising centre.

## 5. Retraining (B20)

- **What is kept:** the original background folds (`fold_seed` 2027), the Support/Query split (`support_seed` 2028, Support ∩ Query = ∅) and the B20 eligibility rule.
- **Rows:** the B20 rows are produced by the original `background_training.build_supervision`. Only the eight `d2_j` columns are replaced:
  - for each background user, centres are fitted on that user's Support rows of the out-of-fold feature table (features from the other four folds);
  - for each Query movie, d2_j = (x_j − c*(x)_j)² with x from the same out-of-fold table.
- **Unchanged:** row membership and order, `rating` (target), `label`, `q`, `fold`, `covered` and weights. This is asserted.
- **Coefficients:** fitted with the original `training.fit_coefficients`, whose intercept and ridge conventions are unchanged:
  - Two-centre Hybrid at λ = 0 (as the original Hybrid);
  - Two-centre Learned Quadratic at λ ∈ {0, 10, 100, 1000}.
- **Never reused:** single-centre coefficients are never used for two-centre predictions.
- **Two-centre Euclidean** is untrained, like the original Euclidean.

## 6. Comparisons (pre-declared)

Metric: per-user ROC-AUC on the L20 held-out candidates. Seeds are averaged within each user before aggregation. Uncertainty comes from `evaluate.paired_user_comparison`: paired differences over users, 95% percentile bootstrap with 10,000 resamples and seed 0, and improved / worsened / tied user counts.

- **Primary:** Two-centre Learned Quadratic λ=100 − original single-centre Learned Quadratic λ=100 (stored coefficients).
- **Pre-declared verdict for the primary comparison:**
  - **"benefit"** if the mean difference is > 0 and the 95% bootstrap CI excludes 0;
  - **"inconclusive"** if the mean difference is > 0 and the CI includes 0;
  - **"no benefit"** if the mean difference is ≤ 0.

**Secondary (descriptive):**

1. Two-centre Hybrid (λ=0) − original Hybrid full8 (λ=0).
2. Two-centre Euclidean − original Euclidean full8.
3. Two-centre Learned Quadratic at λ = 0, 10, 100, 1000:
   - each versus original LQ λ=100;
   - each versus original LQ at the same λ.
4. **Validation-selected (selection-biased):**
   - the two-centre candidate with the highest validation mean AUC among the six (Euclidean, Hybrid, LQ λ = 0, 10, 100, 1000) is compared with the original selected baseline, LQ λ=100. That is the best model of the original frozen selection.
   - Exact ties go to the first in the order Euclidean, Hybrid, LQ λ=0, 10, 100, 1000.
   - It is labelled selection-biased, because it is chosen on the same users.

- **References:** all candidates are reported. Quality (mean_rating) is an unchanged reference.
- **Fixed after results:** the grid, the clustering settings and the comparisons are not changed after results are seen.

## 7. Correctness checks (before the validation comparison is read)

1. **K = 1 reproduces the original:** with one centre, the code reproduces:
   - the original `d2` columns;
   - the stored B20 Hybrid and LQ coefficients (all λ);
   - Euclidean, Hybrid and LQ predictions from the official models, within 1e-12 (exact equality expected).
2. **Centre assignment:** matches a direct per-candidate, per-centre distance loop.
3. **Centres use only Support/history:** they equal a fresh K-means fit on the Support/history matrix alone. Changing Query and held-out ratings and the features of non-Support movies leaves them unchanged.
4. **Folds and rows unchanged:** the original background folds and B20 row membership (userId, movieId, rating, label, q, fold, covered) are unchanged.
5. **No validation or test ratings in training:** permuting every validation and test user's ratings leaves the partition, the rows and the coefficients bit-identical.
6. **Held-out rating values do not matter:** changing every held-out rating value while keeping its label leaves centres, assignments and predictions unchanged.
7. **Degenerate cases are deterministic:**
   - all-identical Support gives the 1-centre fallback;
   - exactly two distinct vectors give two centres;
   - an equidistant candidate goes to the first centre in the §3 order.
8. **Finite and reproducible:** all scores are finite, and two complete runs give identical results.
9. **Baseline reproduces:** original baseline validation AUCs from stored coefficients equal `reports/e1_validation_per_user.csv` (Quality, Euclidean, Hybrid full8, LQ λ=0 and λ=100), and the frozen selection scores (LQ λ = 0, 10, 100, 1000; Hybrid full8) within 1e-12.
10. **Protected files unchanged:** all protected files hash the same before and after (`hashes_before.sha256`, `hashes_after.sha256`).

## 8. Outputs

All outputs are written inside this folder, under `outputs/`:
- coefficients;
- per-user CSVs;
- the comparison table;
- cluster diagnostics;
- the check log;
- `dependency_versions.txt`;
- `MANIFEST.sha256`.
