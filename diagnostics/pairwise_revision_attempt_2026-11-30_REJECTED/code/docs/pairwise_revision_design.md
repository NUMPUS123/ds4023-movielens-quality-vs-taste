# Pairwise-ranking revision — design record

Written 2026-11-30, **before any revised model was trained or scored**. The SHA-256 of this file is stored in the revised freeze (`artifacts/frozen_config_pairwise.json`).

## Status

This is an **exploratory revision**. The test users were already inspected twice: in the original E1/E2 (frozen 2026-11-19, maintenance revision 2026-11-24) and in the fine-genre follow-up. The revised results are therefore not a first evaluation on an untouched test set.

The original implementation, coefficients, freeze, run-once markers and results are preserved unchanged in `../ds4023_project_hybrid_BACKUP_original_OLS_2026-11-30/`. Its SHA-256 manifest is `../BACKUP_original_OLS_2026-11-30.sha256`.

## 1. What changes, and what does not

**Changed:** how the coefficients of the two supervised models (Hybrid and Learned Quadratic) are fitted.

| | Original | Revised |
|---|---|---|
| Objective | least squares on the raw rating (0.5–5) of every Query row | logistic loss on within-user (liked, disliked) Query pairs |
| Weighting | every Query row counts once, so users with many ratings count more | every eligible background user counts once |
| Intercept b | fitted | cancels within pairs; exported as b = 0 |

Both the loss and the user weighting change, so any difference in results cannot be attributed to the loss alone.

**Unchanged:**

- the 8 features (5 merged genre groups, release year, log popularity, smoothed mean rating), with the same scaling and smoothing; no PCA;
- the background / validation / test users (partition seed 2026);
- the thresholds (≥ 4 liked, ≤ 2 disliked) and the eligibility rules;
- the evaluation seeds 0–2, the history order, the held-out movies and their labels;
- the nested L10 / L20 / L40 histories;
- the 5-fold background cross-fitting (seed 2027);
- the disjoint Support / Query sets (seed 2028), built by `background_training.build_supervision` and reused as they are;
- the scoring formulas:
  - Hybrid `α‖x−μ‖² + βq + b`;
  - Learned Quadratic `−Σ_j w_j (x_j−μ_j)² + βq + b`;
- the `fit()` / `score()` interface;
- user-level AUC aggregation and the paired bootstrap (10,000 resamples, seed 0);
- Quality, Popularity and Euclidean, which are untrained.

## 2. Objective

For budget B, U_B is the set of eligible background users. For user u, Q⁺_u and Q⁻_u are the liked and disliked movies in u's Query set; there are n⁺_u ≥ 1 and n⁻_u ≥ 1 of them by the existing eligibility rule.

The score without its intercept is θ·z_ui, where:

- Hybrid: z_ui = (‖x_i − μ_u‖²_dims, q_i) and θ = (α, β);
- Learned Quadratic: z_ui = (−(x_ij − μ_uj)² for j in dims, q_i) and θ = (w, β).

μ_u is the mean of u's Support movies under u's out-of-fold features.

```
margin_u(i, j) = θ·(z_ui − z_uj)                 i ∈ Q⁺_u, j ∈ Q⁻_u   (same user only)
L(θ) = (1/|U_B|) Σ_{u∈U_B} (1/(n⁺_u n⁻_u)) Σ_{i,j} log(1 + exp(−margin_u(i, j)))  +  λ ‖θ‖²₂
```

- **Loss normalisation.** Pair losses are averaged within each user, then over users, so every user carries a total weight of exactly 1/|U_B|. The penalty λ‖θ‖²₂ applies to all learned parameters (α, β or w, β) and is added to this averaged loss. The intercept is not a parameter.
- **Pairs.** Pairs are formed only within one background user's Query set. They are never formed across users, never contain a Support movie, and never involve a validation or test user.
- **The old ridge values do not carry over.** The original ridge {0, 10, 100, 1000} penalised a *sum* of squared rating errors over about 10–15k rows. λ here penalises a per-user *averaged* logistic loss in logit units, so the two scales are unrelated.
- **λ = 0 is excluded.** Without a penalty, a finite minimiser exists only if the pairs are not linearly separable. With λ > 0 the objective is strictly convex and coercive, so a unique, finite minimiser always exists.
- **Signs.** Coefficients are unconstrained (no w ≥ 0). With negative weights the Learned Quadratic score is a quadratic ranking score, not a distance.
- **Scores.** They are ranking scores: not calibrated probabilities and not star-rating predictions.

**Computation:**

- Pair differences are built user by user and concatenated, with per-pair weight 1/(|U_B| n⁺_u n⁻_u); batching does not change the weighting.
- Loss: `logaddexp(0, −m)`. Sigmoids: `exp(−logaddexp(0, ·))`. Both are numerically stable.
- Solver: Newton's method with Armijo backtracking (c = 1e-4), starting from θ = 0.
- **Convergence:** ‖∇L‖₂ ≤ 1e-9 within 100 iterations, otherwise an error is raised. A second start (θ = 0.5·1) must reach the same θ (max |Δθ| ≤ 1e-6). The loss must not increase between iterations.
- No standard classifier is used, so no single-class label vector is ever fitted.
- Coefficients are retrained separately for each budget (B10, B20, B40), on background data only.

## 3. Regularisation choices

- **Learned Quadratic (full8):** λ is selected on validation users from the grid **{0.0001, 0.001, 0.01, 0.1}**.
- **Learned Quadratic content6** (feature-subset ablation, reported in E1 only): uses the selected λ. The original used ridge 0, which is excluded here.
- **Hybrid (full8, content7, content6):** **λ_H = 0.001**, fixed in advance and not tuned. This is a modelling choice, not only numerical stabilisation:
  - It acts as a weak Gaussian prior that shrinks (α, β) towards 0.
  - Hybrid's ranking depends only on the *direction* of (α, β), so the penalty can change the α : β trade-off and therefore the ranking.
  - It is fixed rather than tuned so that the original Hybrid selection structure (the distance set only) is kept.
- **Hybrid sensitivity (diagnostic only):** the validation AUC of Hybrid full8 at the four LQ grid values is reported for transparency. It is **never** used to change λ_H, the selection or the acceptance decision.

## 4. Selection on validation users only

- **Users:** validation users eligible at L20, seeds 0–2.
- **Metric:** user-level mean ROC-AUC, with seeds averaged within user, then the mean over users (`evaluate.summarize`).
- **Rules** (as in the original):
  - Hybrid distance ∈ (full8, content6, content7): the highest score rounded to 6 decimals; ties go to the earlier entry (full8 first).
  - Learned Quadratic λ: the highest score rounded to 6 decimals; ties go to the smaller λ.
- **Model list changes:**
  - removed: the nonneg variant (no sign constraint in this revision) and the "ridge 0" variant (λ = 0 excluded);
  - removed: contrast C6 (nonneg − ridge 0);
  - kept: contrasts C1–C5 and every other model.

## 5. Acceptance rule (decided before the revised validation run)

The revision replaces the original pipeline only if **both** of these hold:

1. S_pw(Learned Quadratic, selected λ) ≥ S_orig(Learned Quadratic, λ = 100);
2. S_pw(Hybrid, selected distance) ≥ S_orig(Hybrid, full8).

Here S is the **full-precision** validation mean AUC at L20 on the same 67 users, seeds and items.

- S_orig is recomputed in the same run from the original coefficient file (`artifacts/coefficients.json`, unchanged) with the unchanged scoring code. It must match the original freeze: 0.7145802688566543 and 0.7064664141312119, within 1e-12.
- Paired per-user differences (revised − original) with 95% bootstrap intervals are reported as well. With 67 users they are descriptive and not part of the rule.

If the rule fails, the result is reported, the original deliverables stay as they are, no test user is scored with the revised models, and nothing is re-tuned.

## 6. Freeze and test

- **Before any test user is scored:**
  - every coefficient (all specs × B10 / B20 / B40) is trained and saved in `artifacts/coefficients_pairwise.json`;
  - `artifacts/frozen_config_pairwise.json` records:
    - the selection and the acceptance outcome;
    - the SHA-256 of the coefficient file, of this design record and of every core code file;
    - the data fingerprint;
    - the SHA-256 of the original freeze it replaces.
- **The original freeze stays intact.** `artifacts/frozen_config.json`, `artifacts/coefficients.json` and the original run-once markers are never overwritten.
- **Test stage:**
  - It refuses to run if any hash differs, and writes `e1_test_done_pairwise.json` / `e2_test_done_pairwise.json`. Later runs need `--reproduce` and must give identical per-user AUCs.
  - E1 runs at L20 on the original eligible test users. E2 runs at L10 / L20 / L40 on the original matched users, with identical held-out items (asserted).
  - Quality, Popularity and Euclidean per-user AUCs must equal the original results exactly.
- **Outputs:** the revised run writes `reports/`. Before the revised run, the original generated outputs in `reports/` were moved out of the working copy; identical copies remain in the backup.

## Amendment 1 (2026-11-30, before any revised model was scored)

**What happened.** The first validation run stopped *during training*, before any validation user was scored. One fit (Hybrid content6, λ = 0.001, B10) failed the convergence check from the θ = 0 start: ‖∇L‖ = 1.3e-9 after 100 iterations, at the same loss as the second start, which converged in 5 iterations to ‖∇L‖ = 1.6e-13.

**Cause.** Near the optimum, the Newton decrement gᵀH⁻¹g fell below the floating-point resolution of the loss. The Armijo test then cannot be evaluated, so the line search kept accepting tiny steps.

**Change.** When gᵀH⁻¹g ≤ 1e-14·(1 + |L|), the full Newton step is taken without a line search. This is the quadratic-convergence region, where the full step is the standard choice. Loss changes smaller than 1e-14·(1 + |L₀|) are treated as rounding when checking that the loss does not increase.

**Unchanged:** the objective, the weighting, λ, the grids, the selection and acceptance rules, the convergence tolerance (‖∇L‖ ≤ 1e-9, at most 100 iterations) and the two-start agreement check.

The hash of the design record before this amendment is kept in `artifacts/pairwise_design_record_hash.json`. The freeze stores the hash of the amended file.
