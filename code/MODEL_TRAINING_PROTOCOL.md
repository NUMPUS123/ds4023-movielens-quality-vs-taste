# Model training protocol (official, 2026-11-19)

This is the auditable description of how every supervised coefficient used in E1/E2 is produced. Code: `background_training.py` (Part 1, data), `training.py` (Part 2, trainer), `official_models.py` (models), `experiment_e1.py` / `experiment_e2.py` (freeze + evaluation).

The current package includes the documented 2026-11-24 maintenance revision (`REMOVAL_NOTES.md`). The original validation selection and coefficients are retained, the original freeze is preserved separately, and current core-code hashes identify the revised implementation.

## 1. Information boundaries

| Data | Used for | Never used for |
|---|---|---|
| Background users (324; fixed by partition seed 2026) | movie features at inference; supervised training rows (cross-fitted) | evaluation |
| Validation users (86) | model selection (Hybrid distance set, learned-quadratic ridge) | coefficient fitting, movie features |
| Test users (200) | one final evaluation after the freeze | anything else |

The background/validation/test partition and the label rules (≥ 4 liked, ≤ 2 low-rated, 2.5–3.5 and unrated never labelled) are those of `data.py`, unchanged.

**What was wrong before.** The 11-18/11-19 exploratory trainers (`hybrid_models.learn_coefficients`, `fit_hybrid.fit_hybrid`, `learned_metric.fit_metric`) had two in-sample defects inside background training:

- (A) a background user's centroid was built from all of that user's positives, and the same positives were then scored as regression targets;
- (C) the movie features of each training row came from all background ratings, including that row's own target rating.

This is **self-contamination of background training** (train/inference mismatch). It is **not** leakage of validation or test labels: neither group was ever involved.

## 2. Cross-fitted movie features (fixes C)

1. Background users are split into K = 5 folds by userId (`fold_seed = 2027`, a round-robin over a seeded permutation). Each background user is in exactly one fold.
2. For fold f, the movie features are `data.build_features(movies, ratings of background users not in f)`. This is the same 8-D definition as at inference: 5 genre flags, release year, log-count popularity and smoothed mean rating. Continuous features are z-scored with that K−1-fold catalogue's own statistics, exactly as inference features are z-scored with the full-background statistics.
3. No rating by any fold-f user, whether a target or not, enters the features of fold-f rows (tested: rewriting all fold-f ratings, labels kept, leaves the fold-f features bit-identical).

Fold scalers and inference scaler:

| statistics source | ratings | popularity mean / SD | mean-rating mean / SD |
|---|---|---|---|
| folds 0–4 (K−1 folds) | 22,034–28,275 | 1.33–1.36 / 0.79–0.81 | 3.47–3.60 / 0.24–0.26 |
| all background (inference) | 33,203 | 1.39 / 0.85 | 3.51 / 0.26 |

Of the L20 Query rows, 10–13% are movies with no rating in their K−1 folds; they get the minimum popularity and the global mean. The quality feature q averages +0.50 SD (SD 1.22) on Query rows, against +0.20 SD (SD 1.26) on validation test items. Both are reported as a train/inference shift limitation.

## 3. Support / Query rows (fixes A)

For background user u and budget B ∈ {10, 20, 40}:

- u's positives are sorted by movieId and permuted with `rng([support_seed = 2028, userId])`. **Support(u, B)** is the first B, so supports are nested (Support₁₀ ⊂ Support₂₀ ⊂ Support₄₀).
- **Query(u, B)** = the remaining positives plus all explicit negatives (≤ 2). Support ∩ Query = ∅. Neutral and unrated movies are never rows.
- u is eligible at B only if it has ≥ B + 1 positives and ≥ 1 negative. Excluded users are counted.
- μ_{u,B} = mean of the fold-f features over Support(u, B). Each Query movie i gives one row: d2_{ij} = (x_ij − μ_{u,B,j})², q_i = x_i,mean_rating, target r_ui (raw rating).

| budget | eligible background users (excluded) | Query rows | positive / negative rows |
|---|---|---|---|
| B = 10 | 203 (121) | 14,586 | 10,955 / 3,631 |
| B = 20 | 130 (194) | 12,517 | 9,284 / 3,233 |
| B = 40 | 82 (242) | 10,185 | 7,224 / 2,961 |

Tested: Query ∩ Support = ∅, supports nested, rows reproducible, and changing one Query target rating (label class kept) leaves that row's predictors unchanged.

## 4. Models and coefficients

The scoring formulas are the existing ones and are not changed. Coefficients are fitted by OLS on the raw rating, separately for each budget B, from the pooled rows of all folds.

```
Hybrid (full8, original class hybrid_models.HybridModel):
    s_H(u,i) = α_B ‖x_i − μ_{u,B}‖² + β_B q_i + b_B                 design row [Σ_j d2_ij, q_i, 1]
Hybrid (content6 / content7 ablation): the same, distance over features 0–5 / 0–6
Learned quadratic score (formula of learned_metric.score_metric):
    s_L(u,i) = −Σ_j w_{B,j}(x_ij − μ_{u,B,j})² + β_B q_i + b_B         design row [−d2_i1..−d2_i8, q_i, 1]
    optional ridge λ on (w, β) (never on b); optional w_j ≥ 0 (Lawson–Hanson NNLS, β and b free)
```

- With unconstrained w the learned model is a **quadratic scoring function**, not necessarily a metric. With w ≥ 0 it is a weighted squared distance.
- Observed signs: α_B < 0 for every B and distance set (distance is a penalty). The unconstrained learned-quadratic model has one small negative weight (release year: −0.003 at B = 10, −0.007 at B = 40; +0.016 at B = 20). The nonneg variant sets it to 0. At B = 20, the E1 budget, the constraint is inactive, so its test AUC equals the unpenalised model's.
- **Objective ≠ metric:** coefficients minimise squared error on 0.5–5 ratings, while evaluation is per-user ROC-AUC on liked vs low-rated movies. The bias b does not affect AUC.
- **No silent defaults:** `HybridModel()` and `LinearRegressionModel()` without coefficients raise an error. The 11-18 `DEFAULT_COEF` is kept only as `LEGACY_DEFAULT_COEF`. Legacy trainers raise unless `legacy=True`. `CoefficientStore.load` refuses a file whose data fingerprint differs.

## 5. Selection, freeze, test

1. `python experiment_e1.py --stage validation` trains all coefficients (`artifacts/coefficients.json`, fingerprint `93d9532b9bce1f8c`) and evaluates validation users at L20 (67 users, seeds 0–2). It then applies the pre-declared rules (highest user-level mean AUC; ties → original/simpler option):
   - Hybrid distance: full8 (0.7065) over content7 (0.7032) and content6 (0.6893) → **full8**.
   - Learned-quadratic ridge: 100 (0.7146) over 10 (0.7136), 0 (0.7133) and 1000 (0.7116) → **λ = 100**.
2. It writes `artifacts/frozen_config.json`: the selection, the sha256 of the coefficient file and of 10 core code files, the data fingerprint and the design.
3. `--stage test` (E1, then E2) refuses to run if any hash differs, and writes a run-once marker. Later runs need `--reproduce`, which checks that the per-user AUCs are identical. Both test stages were run once, and both reproduce exactly.

The statistical unit is the user. AUC is averaged over seeds within each user, and intervals are bootstrapped over users (10,000 resamples). No p-values are reported.

## 6. Known limitations of the protocol

- OOF features use K−1 folds (≈ 22–28k ratings) while inference uses all background users (33k). This affects coverage and the scale of q (section 2).
- Background users are partly selected (all ineligible users plus 20% of eligible users). Supervised training uses only background users with ≥ B + 1 positives and ≥ 1 negative (82–203 users).
- Raw-rating OLS is not the AUC objective. A logistic alternative was not added, to keep the scope fixed.
- AUC compares held-out rated movies only; it says nothing about unrated movies.
