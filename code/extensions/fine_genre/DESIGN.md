# Fine-grained genre extension — design and change log (written before any experiment was run)

**Status: follow-up EXPLORATORY experiment.** The original E1/E2 test results were already inspected, so the test users are no longer untouched. Results here are not a new confirmatory test.

**Question.** Does keeping the individual MovieLens genre labels, instead of merging them into five groups, change how much personalisation adds beyond global movie quality?

## 1. Base and isolation

- Base: `ds4023_project_hybrid_no_pca.zip` (maintenance revision of 2026-11-24, PCA removed), SHA-256 `7b02595f45907204df0f57d08a59be56af4909ccff1956605db471c86f9db5e4`. The MovieLens data was added at `data/ml-latest-small/`, the same files the original study used.
- Before any change, all 72 original files were hashed into `provenance/original_file_hashes_before.json`. Every original file (code, coefficients, both freeze files, results and figures) must hash identically at the end.
- All new code, artifacts and results live under `extensions/fine_genre/`. The extension **imports** original modules but never edits them. PCA is not reintroduced, and the original research questions are unchanged.

## 2. What the original implementation assumes (read before changing)

| Place | Assumption | Extension handling |
|---|---|---|
| `data.py` `FEATURE_NAMES`, `D = 8`, `GENRE_GROUPS`, `build_features` | 5 merged genre groups + 3 continuous features | new `fine_features.py`; continuous columns are taken **unchanged** from `data.build_features` |
| `background_training.py` `D2_COLS = d2_0..d2_7`, `MEAN_RATING_INDEX = 7`, `oof_feature_sets` calls the coarse `build_features` | 8 dimensions, fixed quality index | new `fine_training.py`: the same fold assignment, Support/Query function and row logic, with columns and indices taken from feature names |
| `training.py` `DISTANCE_DIMS = full8 / content7 / content6` as `range(8/7/6)` | positional feature sets | explicit, named feature sets (below) |
| `hybrid_models.MEAN_RATING_INDEX = 7`, `official_models` (Hybrid and Learned Quadratic read `x[:, 7]`) | fixed quality index | `fine_models.py`: identical formulas, quality index looked up by name |
| `models.PopularityModel` / `MeanRatingModel` default indices 6 / 7 | fixed indices | constructed with indices looked up by name (classes reused unchanged) |
| `experiment_e1/e2.py` labels `full8 / content6 / content7`, `lq.coef[:8]` | 8 dimensions | the extension runner uses names throughout |

## 3. Fine representation (`fine_features.py`)

- **Vocabulary** is fixed from `movies.csv` metadata only (never from ratings): 18 content genres in alphabetical order, Action … Western. Then:
  - `format_imax`: IMAX is a **projection format**, not a content genre, so it is kept as a separate metadata flag.
  - `genre_unknown`: 1 for "(no genres listed)".
- **Continuous features:** `release_year`, `popularity` = log(1 + background count), and `mean_rating` = smoothed background mean. Definitions, imputation and z-scoring are byte-identical to the original; they are copied from `data.build_features` on the same statistics ratings.
- **Binary flags** stay 0/1.
- D = 23, and all indices are derived from names.

| Original set | Fine set | Features |
|---|---|---|
| full8 | `all` | all 23 |
| content7 | `genres_year_pop` | 18 genres + IMAX + unknown + year + popularity (22) |
| content6 | `genres_year` | 18 genres + IMAX + unknown + year (21) |

IMAX and the unknown flag sit in the "genres" block because they replace the genre block's metadata role; this is stated in the report.

## 4. Controlled elements (unchanged)

- `data.make_split` is called unchanged for each seed. Fine features then replace `split.features` only. So the user partition (seed 2026), thresholds (≥ 4 / ≤ 2), seeds 0–2, history order, held-out items and eligibility are identical, and this is asserted.
- Background training: the same K = 5 user folds (seed 2027) and the same `support_query` (seed 2028; nested Support, disjoint Query). OOF fine features come from the other folds. Evaluation ratings never enter movie statistics or coefficients; tests check this.
- Model formulas and objective are unchanged (OLS on raw rating; optional ridge on all but the intercept; NNLS for w ≥ 0). Coefficients are **retrained per budget** for the 23-D space. Old coefficients are never reused, because extra binary dimensions change the distance scale.
- Selection uses the original rules on **validation users only**, at L20:
  - Hybrid distance among all / genres_year_pop / genres_year; ties go to `all`, the analogue of full8.
  - Learned-quadratic ridge in {0, 10, 100, 1000}; ties go to the smaller value.
- A separate extension freeze (`artifacts/fine_frozen_config.json`) is written before any test user is scored, with a run-once guard and `--reproduce` verification.

## 5. Evaluation and comparisons

- **E1:** L20, all test users eligible at L20 (173 expected), the same models as the original E1 (Quality, Popularity, Euclidean, Hybrid × 3 sets, LearnedQuad selected / ridge 0 / nonneg / genres_year).
- **E2:** L10, L20 and L40 on the matched users (122 expected), with identical items across budgets (asserted). Models: Quality, Euclidean, the selected Hybrid and the selected LearnedQuad, plus the identical-hyperparameter variants where the selection differs.
- **Statistics:** seeds averaged within each user; paired differences; 95% bootstrap over users with the original settings (10,000 resamples, seed 0, `evaluate.paired_user_comparison`).
- **(a) Fine − coarse**, per corresponding model. These are split into:
  - *identical-hyperparameter* pairs (same distance-set analogue, same ridge);
  - *validation-selected pipeline* pairs (each representation's own selection).
- **(b)** Each fine personalised model − Quality.
- **Quality check:** Quality is defined by the same mean-rating feature on the same items, so its per-user AUCs must equal the original exactly. This is verified.
- All planned comparisons are reported. There is no multiple-comparison correction, and an interval containing 0 is not read as equivalence.
