# DS4023: everything tried after the PPT (2026-11-30 to 2026-12-03)

Written 2026-12-03. This file summarises every experiment run after the deck was built. It adds no new results: every number is copied from the folder named in each section.

**What stayed fixed throughout**
- **Final model:** the original Learned Quadratic (LQ), ridge λ = 100, in `ds4023_project_hybrid/`.
- **Unchanged:** the deck, report, final ZIP and `DS4023_project_final/`. Every diagnostic hashed these protected files before and after it ran, and they were byte-identical each time.
- **Not run in any attempt:** test-user scoring on ml-latest-small, and E2.
- **Not mentioned in the deck:** none of these attempts.

## 1. Reference numbers from the deck (test users, L20, 173 users)

| comparison | Δ AUC [95% CI] | better / worse users | deck |
|---|---|---|---|
| **LQ − Quality (final model)** | **+0.015 [+0.006, +0.024]** | 98 / 68 | slide 17, C5 |
| Hybrid − Quality | +0.006 [−0.001, +0.013] | — | slide 17, C1 |

**Validation baselines (67 users, L20, seeds 0–2), used as comparators below:**
- Quality 0.6870
- Hybrid full8 0.7065
- **LQ λ=100 0.7146**

## 2. Important caveat for everything below

- **Same validation users every time.** Each ml-latest-small attempt was scored on the same 67 validation users, who were already used to select the final model. The results are exploratory.
- **Intervals:** paired user-bootstrap intervals (10,000 resamples, seed 0). They are descriptive, and they account neither for this repeated use nor for multiple comparisons.
- **Fresh users:** only the ML-1M check (§3.10) used users that no earlier choice had seen.

## 3. The attempts, in order

### 3.1 Pairwise-ranking training (2026-11-30): rejected

- **Change:** LQ and Hybrid were trained with a user-balanced pairwise logistic loss instead of OLS on raw ratings.
- **Rule fixed in advance:** both pairwise models had to reach at least the original validation AUC.

| model | pairwise | original | Δ | rule met |
|---|---|---|---|---|
| LQ | 0.7128 | 0.7146 | −0.0018 [−0.007, +0.004], 30/32 users | no |
| Hybrid | 0.70655 | 0.70647 | +0.0001 | yes |

- **Decision:** rejected. The original OLS pipeline was restored and remains final.
- **Folder:** `pairwise_revision_attempt_2026-11-30_REJECTED/`

### 3.2 User-balanced OLS (2026-11-30): no improvement

- **Change:** only the row weights. Every background user gets equal total weight; the loss and everything else are unchanged.

| model | Δ vs original |
|---|---|
| LQ λ=100 | −0.0063 [−0.0139, +0.0014], 23/41 users |
| Hybrid | −0.0006 |

- **Reading:** heavy raters' rows carry useful supervision, so equal weighting hurts slightly.
- **Folder:** `diagnostic_user_balanced_ols_2026-11-30/`

### 3.3 Plot-synopsis similarity (2026-11-30): no detectable improvement, archived

- **Change:** one feature η·cos(user profile, movie) was added to LQ.
  - **Text:** Wikipedia plot sections, about 94% coverage.
  - **Encoder:** MiniLM.
- **Result:** Δ = −0.00017 [−0.0010, +0.0006], 20/30/17 users.
- **Scope:** the conclusion holds only for this text source, encoder and model, not for content in general.
- **Known data error:** the *Saw* (2003) short received the 2004 feature's plot. It must be corrected as a v2 dataset before any reuse (`KNOWN_DATA_ISSUES.md`).
- **Folder:** `diagnostic_synopsis_similarity_2026-11-30/`

### 3.4 Two interest centres per user (2026-11-30): no benefit

- **Change:** K-means with two centres per user, each candidate scored against its nearest centre.
- **Result:** Δ = −0.0047 [−0.0191, +0.0095], 30/36/1 users.
- **Folder:** `diagnostic_two_centres_2026-11-30/` (no archive decision yet)

### 3.5 ItemKNN collaborative score added to LQ (2026-11-30): first positive signal

- **Change:** blend = LQ + α · (SD ratio) · ItemKNN.
  - The ItemKNN score uses the background users' co-likes.
  - The SD ratio was calibrated on background users only.
- **Result at the selected α = 0.5:** 0.7211, Δ = +0.0065 [−0.0017, +0.0139], 45/18/4 users. α was chosen on the same users, so this is optimistic.
- **Coverage caveat:** only 41% of candidates have a non-zero collaborative score (54% of liked vs 32% of low-rated), so part of the gain may be a popularity effect.
- **Pure ItemKNN:** 0.656, below Quality.
- **Folder:** `diagnostic_itemknn_cf_2026-11-30/`

### 3.6 Rank fusion instead of score fusion (2026-11-30): not better

- **Result:** the best rank fusion (α_rank = 0.25) reached 0.7197, Δ = −0.0013 [−0.0064, +0.0039] vs the score fusion.
- **Decision:** keep the score fusion as the candidate method.
- **Folder:** `diagnostic_rank_fusion_2026-11-30/`

### 3.7 Per-user scaling of the collaborative score (2026-11-30): inspection only, no model run

- **Finding:** with one global scale, the collaborative score's weight relative to LQ varies about 25-fold across users. This is driven mostly by how sparse the collaborative scores are.
- **Why no model was run:** per-user normalisation would amplify weak signals and depend on the evaluation's candidate sets. The rationale was judged weak to moderate.
- **Folder:** `diagnostic_scale_inspection_2026-11-30/`

### 3.8 RecVAE, a deep collaborative model (2026-12-03): clearly worse

- **Model:** a re-implementation from the authors' code, trained on background users only.
- **Fallback:** a calibrated Quality score for candidates no training user liked (24.8% of candidates).
- **Selection:** 4 configurations × 3 seeds, with the configuration and epoch chosen on background users.

| system | mean AUC | Δ vs LQ + ItemKNN fusion |
|---|---|---|
| RecVAE + Quality fallback (primary D) | 0.6756 | −0.0454 [−0.0686, −0.0240], 23/44 users |

- **Robustness:** every configuration and seed is below LQ. On supported candidates only, RecVAE is still about 0.04 below the fusion.
- **Likely reason:** 324 background users are far too few for a deep model.
- **Folder:** `diagnostic_recvae_2026-12-03/`

### 3.9 Checking the RecVAE code on a larger dataset (ML-1M, 2026-12-03, Part A)

- **Protocol:** the paper's own protocol on MovieLens-1M (600 test users).

| model | NDCG@100 |
|---|---|
| RecVAE | 0.4245 |
| EASE | 0.4263 |
| Popularity | 0.2235 |

- **Reading:** the implementation works. RecVAE's poor result in 3.8 is about the data size and the task, not a bug.
- **Folder:** `diagnostic_larger_dataset_ml1m_2026-12-03/`

### 3.10 The project's method on ML-1M (2026-12-03, Part B): fresh-user replication

- **Setup:** unchanged project code and frozen settings; 2,250 background users; **993 new validation users** at L20.
- **Not scored:** the 2,321 ML-1M test users.

| comparison | Δ AUC [95% CI] | better / worse |
|---|---|---|
| **LQ − Quality** | **+0.0048 [+0.0030, +0.0066]** | 525 / 414 |
| Fusion − LQ | +0.0050 [+0.0027, +0.0074] | 540 / 423 |
| RecVAE − fusion | −0.0376 [−0.0422, −0.0329] | 250 / 736 |

- **Reading:**
  - The final model's gain over Quality replicates in direction on fresh users. It is about a third of the deck's test gain, because Quality is a stronger baseline on ML-1M (0.797).
  - The ItemKNN fusion gain also replicates.
  - RecVAE stays below.
- **Caveat:** ML-1M has whole-star ratings and comes from a different era, so absolute AUCs are not comparable with ml-latest-small.
- **Folder:** `diagnostic_larger_dataset_ml1m_2026-12-03/`
- **Licence:** the ML-1M data must not be redistributed.

### 3.11 Richer preference information from the same dataset (2026-12-03): largest gain, unconfirmed

| variant | mean AUC | Δ vs LQ | Δ vs fusion |
|---|---|---|---|
| V1 history weighted by rating strength | 0.7155 | +0.0009 [−0.0035, +0.0052] | |
| **V2 + profile of movies rated 2.5–3.5 ("neutral")** | **0.7288** | **+0.0142 [+0.0011, +0.0269]** | |
| V3 19 fine genres | 0.7176 | +0.0030 [−0.0048, +0.0111] | |
| V4 all three | 0.7325 | +0.0179 [+0.0004, +0.0352] | |
| **V4 + ItemKNN** | **0.7399** | +0.0253 | **+0.0188 [+0.0041, +0.0326]** |

- **Where the gain comes from:** the neutral profile. Its weights are mostly negative, so candidates resembling movies the user found "just OK" are ranked lower.
- **Caveats:**
  - V2 and V4 change the protocol: each user reveals extra rated movies.
  - All results are on the reused 67 users.
- **Status:** not confirmed on fresh users (the user chose "not now").
- **Folder:** `diagnostic_richer_preferences_2026-12-03/`

### 3.12 Verification of the dataset in the PPT (2026-12-03): all facts correct

- **What was checked:** every dataset number on the slides, recomputed from the raw ml-latest-small files and the project code:
  - 100,836 ratings / 610 users / 9,742 movies;
  - like/dislike thresholds and the 38,733 neutral ratings;
  - the 324/86/200 split, 357 eligible, 71 moved, 286 evaluated;
  - the Toy Story example and its z-scores;
  - 173 and 122 test users, the validation λ values and the 45 unit tests.
- **Result:** all match.
- **Two wording notes:**
  - "Duplicates removed": the step exists but removed 0 rows.
  - Median 6 dislikes / 40 likes is over all 610 users. Over the 357 eligible users the medians are 14 / 65.

## 4. Overall picture

**Validation, ml-latest-small, 67 users** (from 3.1–3.8 and 3.11):

| model | mean AUC | status |
|---|---|---|
| V4 + ItemKNN | 0.7399 | best seen; unconfirmed, protocol change |
| V4 / V2 (richer preferences) | 0.7325 / 0.7288 | unconfirmed, protocol change |
| LQ + ItemKNN score fusion | 0.7211 | replicated on ML-1M fresh users |
| Rank fusion | 0.7197 | not better than score fusion |
| V3 / V1 | 0.7176 / 0.7155 | negligible |
| **Original LQ λ=100 (final)** | **0.7146** | final model |
| Synopsis / pairwise LQ / two centres / user-balanced (all λ=100 variants of LQ) | 0.7144 / 0.7128 / 0.7099 / 0.7083 | no gain |
| Hybrid full8 | 0.7065 | (deck model) |
| Quality | 0.6870 | baseline |
| RecVAE + Quality fallback | 0.6756 | worse than all |
| Pure ItemKNN | 0.656 | worse alone |

**Lessons**
1. **Changing how the same information is fitted did not help:**
   - pairwise loss;
   - re-weighting;
   - two centres;
   - rank instead of score fusion.

   The original OLS LQ is close to the best that this information supports.
2. **Adding new information did help:**
   - other users' co-likes (ItemKNN), about +0.5–0.7 points;
   - above all, the user's own "just OK" ratings, about +1.4 points.

   Plot text, in the form tried, did not help.
3. **Bigger models are not the answer at this data size.** RecVAE works (3.9) but is clearly worse with 324 training users.
4. **The final model's gain over Quality is real but modest.** It is positive on test (+1.5 points) and replicates in direction on 993 fresh ML-1M users (+0.5 points).

## 5. Open items (none started; each needs a separate instruction)

- **Confirm V2/V4 (+ItemKNN) on fresh users.** For example, rerun §3.11 unchanged on ML-1M validation users. This was declined for now.
- **Score the reserved ML-1M test users once.** Do this only after the design to be confirmed is frozen.
- **Synopsis data:** fix the *Saw* redirect error as a v2 dataset before any reuse.
- **Two-centres folder:** archive decision pending.

**Correction recorded on 2026-12-03:** in earlier chat answers and in the first version of the ML-1M README, "+0.6 [−0.1, +1.3], not statistically clear" was wrongly given as the final model's test result. That interval is Hybrid − Quality (C1). The final model's test result is LQ − Quality = +1.5 points [+0.6, +2.4] (C5). The README now has an erratum.
