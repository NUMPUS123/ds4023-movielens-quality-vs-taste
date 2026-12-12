# When Does Personalized Preference Help Beyond Global Movie Quality? A Limited-Feedback Study on MovieLens

*DS4023 Machine Learning — course project report draft (2026-11-19). It matches the code in this directory (`MODEL_TRAINING_PROTOCOL.md`). All test numbers come from one frozen evaluation; validation numbers are marked preliminary. Sections 8–9 are left for the group to finalise.*

---

## Abstract

We ask whether combining a globally estimated movie quality with a user's personalized distance, learned from only 10–40 liked movies, improves the discrimination between a user's held-out liked and disliked movies, and whether feature-specific quadratic weights add value. On MovieLens ml-latest-small we fix a leakage-safe protocol: background, validation and test users are disjoint; global coefficients are learned only from background users, with user-level 5-fold cross-fitted movie statistics and disjoint Support/Query sets; choices are made on validation users and frozen before a single test evaluation.

On 173 test users at 20 liked movies, global quality alone (background mean rating) reaches a user-level mean ROC-AUC of 0.749. A hybrid of quality and a centroid distance reaches 0.754, a paired difference of +0.006 with a 95% CI of [−0.001, +0.013]. A learned quadratic score reaches 0.764, +0.009 [+0.004, +0.015] over the hybrid and +0.015 [+0.006, +0.024] over quality alone. Pure personalized distance (Euclidean, 0.664) is far below quality alone. On 122 matched test users the gains do not grow from 10 to 40 liked movies. Personalization adds a small increment on top of global quality, and most of the ranking signal is item quality.

---

## 1. Introduction

### 1.1 Motivation

Recommenders must rank items for users who have given little explicit feedback. In MovieLens ml-latest-small the median user has 40 ratings of 4 stars or more but only 6 ratings of 2 stars or less [Harper & Konstan, 2015]. Two very different signals are available. One is **global item quality**: some movies are rated highly by almost everyone. The other is **personal preference**: the kinds of movies this user has liked before. Content-based recommenders build per-user profiles from item attributes [Pazzani & Billsus, 2007; Lops et al., 2011], and hybrid systems combine several sources of evidence [Burke, 2002]. How much the personal part adds when feedback is scarce is an empirical question.

### 1.2 Why combine quality and preference

A centroid distance measures how similar a candidate is to the movies a user liked. However, distance is symmetric: it can penalize movies with higher quality than the user's typical liked movie as well as those with lower quality. This motivates combining personalized distance with a separate, monotone global quality signal.

### 1.3 Research questions

- **RQ1.** Does adding a personalized centroid distance to global movie quality (Hybrid) improve per-user ROC-AUC over quality alone?
- **RQ2.** Do feature-specific quadratic weights (Learned Quadratic score) improve on the single-weight Hybrid?
- **RQ3.** How do these differences change with 10, 20 or 40 liked movies?

### 1.4 Contributions

1. A leakage-safe protocol for supervised hybrid scoring under limited feedback. It has a fixed background/validation/test user partition, user-level cross-fitting of movie statistics inside background training, disjoint and nested Support/Query sets, validation-only selection, and a hash-checked freeze before a single test run.
2. A controlled comparison of quality-only, distance-only, hybrid and learned quadratic scoring, with an ablation of the overlap between the distance and the quality feature, at three feedback budgets.
3. User-level paired uncertainty estimates. We make no claim of algorithmic novelty: linear combinations of item quality and user–item distance, and per-feature weighted distances, are established ideas [Burke, 2002; Koren, 2008; Kulis, 2013].

---

## 2. Related Work

**Content-based and hybrid recommendation.** Content-based methods score items by their attributes relative to a user profile, for instance the centroid of liked items [Rocchio, 1971; Pazzani & Billsus, 2007; Lops et al., 2011]. Hybrid recommenders combine such signals with others, for example by weighted combination [Burke, 2002]. Our Hybrid is a weighted hybrid of a content distance and a global quality estimate.

**Item quality and baseline predictors.** Rating prediction commonly starts from global and item-level baselines (item bias) before personal terms are added [Koren, 2008; Koren et al., 2009]. Our quality feature is a smoothed item mean computed from background users only, and it plays the role of such an item baseline.

**Distance and metric learning.** The Mahalanobis distance [Mahalanobis, 1936] and its learned generalizations are a major line of work [Kulis, 2013]. Our Learned Quadratic score learns one weight per feature for the squared deviation from a user's centroid. With unconstrained weights it is a quadratic scoring function rather than a metric.

**Sample splitting and cross-fitting.** Fitting a model on predictors that were estimated with the same observations biases it. Cross-fitting estimates the auxiliary quantities on other folds [Chernozhukov et al., 2018]. We apply the same idea to movie statistics used inside background supervised training.

**Evaluation with observed ratings.** Ratings are missing not at random [Marlin & Zemel, 2009], and positive-only feedback is the usual regime [Pan et al., 2008; Hu et al., 2008]. Cold-start users are a long-standing difficulty [Schein et al., 2002]. We evaluate per-user ROC-AUC [Hanley & McNeil, 1982; Fawcett, 2006] on held-out rated movies only, which measures discrimination among rated items, not recommendation of unrated ones.

---

## 3. Dataset and Experimental Protocol

### 3.1 Data and features

MovieLens ml-latest-small: 610 users, 9,742 movies, 100,836 ratings (0.5–5). Each movie is represented by 8 features:

- five genre-group flags (Action/Adventure; Sci-Fi/Fantasy; Drama/Romance; Comedy/Animation/Children; Crime/Mystery/Thriller/Horror);
- release year;
- popularity, log(1 + number of ratings);
- smoothed mean rating, (Σ ratings + 5·ḡ)/(count + 5).

Popularity and mean rating are computed from **background users only**. Year, popularity and mean rating are z-scored on the background catalogue; genre flags stay 0/1. The quality feature is q_i = the z-scored mean rating (feature 8).

### 3.2 Labels and users

A rating ≥ 4 is positive and ≤ 2 negative. Ratings of 2.5–3.5 are excluded, and unrated movies are never negatives. A user is eligible if they have ≥ 3 negatives and ≥ 10 training positives. With partition seed 2026, users are split once into three groups:

- **background (324 users):** all 253 ineligible users plus 20% (71) of eligible users;
- **validation (86 users);**
- **test (200 users).**

Each evaluation user's test set holds max(5, 20% of positives) positives plus all negatives. The remaining positives, in a seeded order, give nested histories L10 ⊂ L20 ⊂ L40, and the test set is identical at every budget. Seeds 0, 1 and 2 re-split each user. Users eligible at L20: 67 validation / 173 test. At L40: 50 / 122.

### 3.3 Supervised training on background users

Global coefficients are learned only from background users. To avoid in-sample effects inside this training (these never involved validation or test users), we use two devices.

- **User-level cross-fitting of movie statistics.** Background users are split into K = 5 folds (seed 2027). Rows of fold f use movie features built from the other four folds' ratings only, so no rating by a fold-f user, including the row's own target rating, enters its features.
- **Disjoint Support and Query.** For each background user u and budget B, the positives are put in a seeded order (seed 2028). Support(u, B) is the first B, and Query(u, B) is the remaining positives plus all explicit negatives. The centroid μ_{u,B} is the mean of the Support features; each Query movie gives one training row with its raw rating as target.

Background users need ≥ B + 1 positives and ≥ 1 negative: this gives 203 / 130 / 82 users and 14,586 / 12,517 / 10,185 rows at B = 10 / 20 / 40 (25–29% negative rows). Coefficients are fitted separately per budget by OLS on the raw rating. At inference, validation and test users' features come from all background users, and their centroid from their own history(B).

### 3.4 Selection, freeze and test

Two choices were made on validation users at L20, using the highest user-level mean AUC (ties going to the original option):

- the Hybrid distance feature set: full8 / content7 / content6;
- the learned-quadratic ridge penalty: 0 / 10 / 100 / 1000.

The choice, the sha256 of the coefficient file and of the core code, and the data fingerprint were written to a freeze file. Test users were then evaluated once. The test runner refuses to run on any hash mismatch and was re-run only in verify mode, which reproduced identical per-user AUCs.

### 3.5 Statistics

The unit is the user. AUC is averaged over the three seeds within each user, models are compared through per-user paired differences, and 95% intervals are bootstrapped over users (10,000 resamples). We report no p-values. Intervals that exclude 0 are described as such, without multiple-comparison correction.

---

## 4. Methodology

Let x_i ∈ ℝ⁸ be movie i's features, q_i its quality feature, H_{u,B} the user's B liked movies, and μ_{u,B} = (1/B) Σ_{j∈H} x_j.

| Model | Score s(u, i) | Fitted on |
|---|---|---|
| Quality only | q_i | — (background statistics) |
| Popularity | x_i,popularity | — |
| Euclidean (full8) | −‖x_i − μ_{u,B}‖² | user history |
| **Hybrid (full8 + q)** | α_B ‖x_i − μ_{u,B}‖² + β_B q_i + b_B | α, β, b: background OLS per B |
| Hybrid (content6 / content7 + q) | the same, distance over features 1–6 / 1–7 | background OLS per B |
| **Learned Quadratic (full8 + q)** | −Σ_j w_{B,j}(x_ij − μ_{u,B,j})² + β_B q_i + b_B | w, β, b: background OLS (+ ridge λ) per B |
| Learned Quadratic nonneg | the same with w_j ≥ 0 | NNLS |

**Why the hybrid.** A distance from μ is symmetric: it penalizes movies that are better than the user's typical liked movie as much as worse ones. The quality term is monotone. Combining them lets the model prefer high-quality movies near the user's taste.

**Overlap of distance and quality.** The full8 distance contains the mean-rating feature, which also appears as q. The content6 variant (genres + year) removes this overlap. It is an interpretability ablation; the reuse is not leakage.

**Learned weights.** With unconstrained w, s_L is a quadratic scoring function and not necessarily a metric. The fitted weights are positive for all genre groups, popularity and mean rating. Release year gets a near-zero weight that is negative at B = 10 and 40. The non-negative variant differs only there.

**Objective vs metric.** Coefficients minimise squared error on raw ratings, while evaluation is per-user AUC on liked vs low-rated movies. The bias b_B does not affect AUC.

Coefficients at B = 20 (the full table is in `reports/e1_validation_summary.md`):

- Hybrid full8: α = −0.065, β = +0.346.
- Learned Quadratic full8, λ = 100: w = (action 0.37, sci-fi 0.30, drama 0.57, comedy 0.16, crime 0.22, year 0.02, popularity 0.08, mean rating 0.05), β = +0.357.

---

## 5. Preliminary validation results (not final)

On 67 validation users at L20, the order was: Learned Quadratic 0.715, Hybrid full8 0.706, Hybrid content7 0.703, Hybrid content6 0.689, Quality 0.687, Euclidean 0.622, Popularity 0.614. The selected configuration was full8 for the Hybrid and λ = 100 for the Learned Quadratic.

Paired differences on validation:

- Hybrid − Quality: +0.020 [+0.003, +0.039]
- Learned − Hybrid: +0.008 [−0.000, +0.017]

These users were also used for selection, so these differences are optimistically biased. The test results below are the evidence.

---

## 6. E1 — Model comparison on test users (L20)

173 test users, seeds 0–2, frozen configuration. Source: `reports/e1_test_summary.md`, `e1_results_per_user.csv`, `e1_paired_comparisons.json`, figure `reports/e1_models.png`.

| Model | User-level mean AUC | Median | SD |
|---|---|---|---|
| Learned Quadratic full8+q (λ = 100) | 0.764 | 0.781 | 0.142 |
| Learned Quadratic full8+q (λ = 0 / nonneg) | 0.765 | 0.779 | 0.140 |
| Learned Quadratic content6+q | 0.758 | 0.778 | 0.145 |
| Hybrid full8+q | 0.754 | 0.778 | 0.146 |
| Hybrid content7+q | 0.753 | 0.779 | 0.144 |
| Hybrid content6+q | 0.749 | 0.775 | 0.149 |
| Quality only | 0.749 | 0.774 | 0.151 |
| Euclidean full8 | 0.664 | 0.662 | 0.135 |
| Popularity | 0.636 | 0.631 | 0.144 |

| Pre-declared contrast | Mean diff | 95% bootstrap CI | Users better / worse |
|---|---|---|---|
| **C1** Hybrid − Quality (RQ1) | +0.006 | [−0.001, +0.013] | 83 / 84 |
| **C2** Learned Quadratic − Hybrid (RQ2) | +0.009 | [+0.004, +0.015] | 98 / 66 |
| C3 Hybrid full8 − Hybrid content6 | +0.006 | [−0.000, +0.012] | 80 / 83 |
| C4 Euclidean − Quality | −0.085 | [−0.107, −0.061] | 39 / 132 |
| C5 Learned Quadratic − Quality | +0.015 | [+0.006, +0.024] | 98 / 68 |
| C6 nonneg − unconstrained (both λ = 0) | 0.000 | — | identical at B = 20 |

**Answer to RQ1.** On test users the Hybrid improves on quality alone by +0.006 AUC, an interval that includes 0, and it helps as many users as it hurts. The validation estimate (+0.020) did not carry over in size. **Answer to RQ2.** Feature-specific weights add +0.009 over the Hybrid, an interval that excludes 0, and +0.015 over quality alone. The increment is small relative to the between-user SD (≈ 0.14). The overlap ablation shows where the Hybrid's small gain comes from. With a content-only distance (genres + year, content6) the Hybrid equals quality alone (0.749). Adding popularity to the distance (content7, 0.753) recovers almost all of the full8 Hybrid's 0.754. So the Hybrid's increment rests on popularity and mean-rating deviations, not on genre/year taste. The learned quadratic score keeps a gain without the overlapping features (content6 + q: 0.758 vs 0.749).

## 7. E2 — Feedback budget on matched test users

122 test users eligible at L40, with the same users and the same held-out movies at L10, L20 and L40 (asserted), and per-budget coefficients. Source: `reports/e2_test_summary.md`, figures `reports/e2_test_auc_by_budget.png` and `reports/e2_test_paired_deltas.png`.

| Model | L10 | L20 | L40 |
|---|---|---|---|
| Learned Quadratic full8+q | 0.767 | 0.765 | 0.769 |
| Hybrid full8+q | 0.764 | 0.759 | 0.761 |
| Quality only | 0.756 | 0.756 | 0.756 |
| Euclidean full8 | 0.639 | 0.643 | 0.651 |

| Paired difference | L10 | L20 | L40 |
|---|---|---|---|
| Hybrid − Quality | +0.008 [+0.002, +0.014] | +0.003 [−0.005, +0.012] | +0.006 [−0.002, +0.014] |
| Learned − Hybrid | +0.003 [−0.003, +0.009] | +0.006 [+0.000, +0.012] | +0.008 [+0.001, +0.015] |
| Learned − Quality | +0.012 [+0.002, +0.021] | +0.010 [−0.001, +0.020] | +0.013 [+0.003, +0.024] |
| Hybrid − Euclidean | +0.125 [+0.104, +0.146] | +0.116 [+0.098, +0.134] | +0.111 [+0.094, +0.128] |

Per-user change from L10 to L40 on the same users and items:

- Euclidean: +0.012 [+0.004, +0.019]
- Hybrid: −0.002 [−0.005, +0.000]
- Learned Quadratic: +0.002 [−0.003, +0.007]

**Answer to RQ3.** Pure distance improves with more history, as expected from a better-estimated centroid. Once quality is included, the personalized increment is small (+0.003 to +0.013) and shows no clear trend with the budget. **Sample frame check.** At L10, Hybrid − Quality is +0.011 [+0.006, +0.015] on all 200 L10-eligible test users and +0.008 [+0.002, +0.014] on the 122 matched users, so restricting to matched users does not change the picture. **Descriptive strata** at L20 (median splits, no adjustment): the Hybrid gain is +0.012 for users with more than 18 negatives versus −0.005 for those with fewer, and +0.011 versus −0.005 for lower versus higher background coverage of the user's test movies.

---

## 8. Discussion *(to be finalised by the group)*

Points supported by the data above:

- **Item quality dominates.** A non-personalized background mean rating ranks a user's liked above disliked movies with AUC ≈ 0.75. A pure taste distance reaches only ≈ 0.65.
- **Personalization adds a small, uncertain increment.** It is about +0.006 for the single-weight Hybrid (CI includes 0) and +0.015 for feature-specific weights (CI excludes 0), and it does not grow between 10 and 40 liked movies.
- **Validation overstated the Hybrid's gain** (+0.020 vs +0.006 on test), consistent with selection on the same users and with sampling noise among about 67 users.
- **Interpretation of the weights:** genre-group deviations carry most of the learned distance weight, while year, popularity and mean rating get small weights; quality enters mainly through the linear term.

**Limitations.**

- AUC is computed on rated movies only, not on unrated recommendations.
- There are few explicit negatives per user.
- The genre groups are hand-made.
- Background users are partly selected.
- Cross-fitted features use 4 of 5 background folds while inference uses all; on Query rows q averages +0.50 SD versus +0.20 SD on validation test items.
- The objective (raw-rating OLS) differs from the metric.
- There is one dataset, and several comparisons are reported without multiple-comparison correction.
- The earlier exploratory Hybrid / Learned-metric numbers (≈ 0.711 / 0.718) were produced under the in-sample protocol and are not comparable.

## 9. Conclusion *(to be finalised by the group)*

Under a leakage-safe protocol, global movie quality explains most of the ranking performance. Personalized distance learned from 10–40 liked movies adds at most about 0.01–0.015 AUC, and only with feature-specific weights is this increment distinguishable from zero.

---

## References

All entries were checked against Crossref (17 and 19 Nov 2026), except Rocchio (1971), which predates DOIs.

- Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction*, 12(4), 331–370. https://doi.org/10.1023/A:1021240730564
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68. https://doi.org/10.1111/ectj.12097
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747
- Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS*, 5(4), 19:1–19:19. https://doi.org/10.1145/2827872
- Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. *Proc. IEEE ICDM*, 263–272. https://doi.org/10.1109/ICDM.2008.22
- Koren, Y. (2008). Factorization meets the neighborhood: A multifaceted collaborative filtering model. *Proc. ACM SIGKDD*, 426–434. https://doi.org/10.1145/1401890.1401944
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, 42(8), 30–37. https://doi.org/10.1109/MC.2009.263
- Kulis, B. (2013). Metric learning: A survey. *Foundations and Trends in Machine Learning*, 5(4), 287–364. https://doi.org/10.1561/2200000019
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). Content-based recommender systems: State of the art and trends. In *Recommender Systems Handbook* (pp. 73–105). Springer. https://doi.org/10.1007/978-0-387-85820-3_3
- Mahalanobis, P. C. (1936). On the generalised distance in statistics. *Proc. National Institute of Sciences of India*, 2(1), 49–55. Reprinted in *Sankhyā A*, 80(S1), 1–7 (2018). https://doi.org/10.1007/s13171-019-00164-5
- Marlin, B. M., & Zemel, R. S. (2009). Collaborative prediction and ranking with non-random missing data. *Proc. ACM RecSys*, 5–12. https://doi.org/10.1145/1639714.1639717
- Pan, R., Zhou, Y., Cao, B., Liu, N. N., Lukose, R., Scholz, M., & Yang, Q. (2008). One-class collaborative filtering. *Proc. IEEE ICDM*, 502–511. https://doi.org/10.1109/ICDM.2008.16
- Pazzani, M. J., & Billsus, D. (2007). Content-based recommendation systems. In *The Adaptive Web* (LNCS 4321, pp. 325–341). Springer. https://doi.org/10.1007/978-3-540-72079-9_10
- Rocchio, J. J. (1971). Relevance feedback in information retrieval. In G. Salton (Ed.), *The SMART Retrieval System* (pp. 313–323). Prentice-Hall.
- Schein, A. I., Popescul, A., Ungar, L. H., & Pennock, D. M. (2002). Methods and metrics for cold-start recommendations. *Proc. ACM SIGIR*, 253–260. https://doi.org/10.1145/564376.564421
