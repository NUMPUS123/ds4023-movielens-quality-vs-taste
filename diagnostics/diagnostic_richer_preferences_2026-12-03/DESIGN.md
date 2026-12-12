# Design: richer preference information within ml-latest-small (validation only, exploratory)

## 0. Sequence and status

1. Written before any code for this diagnostic ran. It is hashed into `design_hash.json`, and every script asserts that hash.
2. Protected files were hashed first (`hashes_before.sha256`, 7,520 files).
3. Correctness checks (§6) are run before any validation AUC of a new variant is computed.
4. Validation L20 is scored once, for the variants listed here only. Test users are never scored, and E2 is not run.
5. Nothing in the final project, report, deck or ZIP changes.

**Status:** exploratory. The 67 validation users have been examined repeatedly.

## 1. Question

LQ currently sees each user only as the unweighted mean of 20 liked movies in 8 coarse features. The question is whether more preference information **from the same dataset** improves the ranking of held-out candidates beyond the frozen original LQ λ=100. The candidates remain liked (≥ 4.0) vs low-rated (≤ 2.0), as before.

## 2. Additional information (all from ml-latest-small; nothing external)

- **(R) Rating strength of the history.**
  - The user's own ratings of the same 20 history movies are used as centroid weights, w = rating − 3.5: 4.0 → 0.5, 4.5 → 1.0, 5.0 → 1.5. So μ = Σ w·x / Σ w.
  - The history movies themselves are unchanged. This only uses their known values.
- **(N) Neutral-rating profile.**
  - ν is the mean feature vector of every movie the user rated 2.5–3.5 (> `neg_threshold`, < `pos_threshold`).
  - **Protocol change, stated explicitly:** each user now reveals these extra rated movies in addition to the 20 liked ones.
  - Neutral movies are never candidates in the original split, so no candidate or label enters, and this is asserted.
  - ν needs ≥ 3 neutral ratings.
    - A background user with fewer contributes no rows to N variants; the count is reported.
    - An evaluated user with fewer falls back to the variant without N. There are none: every validation user has ≥ 6.
- **(G) Fine genres.**
  - The 5 genre-group flags are replaced by the 19 individual genre flags of `movies.csv` (every token except "(no genres listed)").
  - Release year, popularity and mean rating are kept unchanged.
  - This gives 22 dimensions instead of 8.

**Not re-run (already measured):** more liked movies. The project's own E2 validation run gives LQ at L20 0.721 and at L40 0.723 on the same 50 users, a small gain. E2 is not run again.

**Not used:**
- tags: background users tagged only 86 movies;
- other users' ratings beyond the existing ItemKNN.

## 3. Model (LQ family; same training protocol; nothing tuned)

**Score:**

score(x) = − Σ_j w_j (x_j − μ_j)² − Σ_j v_j (x_j − ν_j)² + β·q + b

- The ν terms are present only in N variants. q is the movie's mean-rating feature, as in LQ.
- **Training:**
  - the same background B20 Support/Query rows as `background_training.build_supervision`: 130 users, folds 2027, Support/Query 2028;
  - year, popularity and mean rating come from the same out-of-fold feature sets (cross-fitting unchanged), and genre flags are metadata;
  - the neutral profile of a background user uses that user's own neutral ratings, which are never Query rows.
- **Fit:**
  - OLS on the raw rating with ridge λ = 100 on all coefficients except the intercept. This is `training.fit_coefficients`'s formula with the frozen λ, not re-selected for the new dimensions.
  - Signs are free, so the ν weights can be negative or positive.
- **Inference:**
  - μ comes from the L20 history (weighted in R variants);
  - ν comes from the user's neutral-rated movies;
  - features use all background users' statistics (`split.features`) plus genre flags;
  - labels are never read.

## 4. Variants (fixed; no others)

| variant | R | N | G | dimensions | parameters |
|---|---|---|---|---|---|
| V0 = original LQ (reproduction) | – | – | – | 8 | 10 |
| V1 rating-weighted | ✓ | – | – | 8 | 10 |
| V2 + neutral profile | – | ✓ | – | 8 + 8 | 18 |
| V3 fine genres | – | – | ✓ | 22 | 24 |
| V4 all three | ✓ | ✓ | ✓ | 22 + 22 | 46 |

- **Secondary, predeclared:** V4 + ItemKNN at the frozen α = 0.5, blended exactly as in the ItemKNN diagnostic: V4 + 0.5 · (SD of V4 / SD of cf) · cf.
  - The SD ratio is computed on the background B20 rows. The cf values are the out-of-fold cf values recomputed with the ItemKNN code. V4 scores use the in-sample V4 coefficients, the same rule as the original calibration.
  - It is compared with the frozen LQ + ItemKNN fusion.

## 5. Reported (validation L20; 67 users × seeds 0–2, averaged within user)

**For each variant:**
- mean AUC;
- paired difference versus the original LQ (primary comparator), versus the frozen fusion and versus Quality, each with:
  - 95% user-bootstrap interval (10,000 resamples, seed 0);
  - better / worse / tied users.

**Also reported:**
- the fitted coefficients;
- the number of background users and rows used;
- the neutral-profile sizes.

**Descriptive verdict per variant** (gain over the original LQ):
- gain ≤ 0: "no validation improvement";
- 0 < gain < 0.005: "small exploratory difference";
- gain ≥ 0.005: "potentially useful exploratory gain requiring fresh confirmation".

**Caveats:** there is no winner selection; all variants are reported. Intervals are descriptive and do not account for repeated use of these users. Multiple comparisons are uncorrected.

## 6. Correctness checks (before validation scoring)

1. **V0 reproduction:** V0 rows reproduce `build_supervision` rows. V0 coefficients equal the stored LQ λ=100 B20 coefficients within 1e-10. V0 validation scores equal the official LQ scores, and the AUC mean reproduces 0.7145802688566543 within 1e-12.
2. **Background-only training:** permuting every validation and test user's ratings leaves every variant's training rows and coefficients unchanged.
3. **Inputs:**
   - history, neutral set and candidates are pairwise disjoint for every evaluated user × seed;
   - neutral movies are exactly the user's 2.5–3.5 ratings;
   - weights are rating − 3.5 of the history movies.
4. **Labels:** flipping held-out labels, or changing held-out rating values while keeping labels, leaves all predictions bit-identical.
5. **Fine genres:** each movie's 19 flags equal its `genres` tokens; there are exactly 19 columns.
6. **Determinism:** predictions are finite and two runs are bit-identical. The baselines (Quality, LQ, fusion) reproduce their saved values within 1e-12.
7. **Integrity:** protected files are unchanged and no `__pycache__` is written.

## 7. Stop rule

After reporting, stop:
- no test users, no E2;
- no λ re-selection, no further weights, thresholds or feature sets;
- no integration into the final project.
