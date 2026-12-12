# Member 1 — Research background and data preparation

The current study asks whether personalized preference adds predictive value beyond global movie quality when only 10–40 liked movies are available. The authoritative study description is `reports/report_draft.md`, sections 1–3.

## 1. Research motivation

Two signals can help rank movies: global quality, estimated from independent background users, and a user's preference, represented by the centroid of their liked movies. Quality alone may be strong; the empirical question is how much personalization adds.

- RQ1: Does a Hybrid score combining centroid distance and quality improve over quality alone?
- RQ2: Do feature-specific quadratic weights improve over a single distance weight?
- RQ3: How do these differences change with 10, 20 and 40 liked movies?

The profile uses positive feedback only. Global supervised coefficients use background users' explicit high and low ratings. Neutral and unrated movies are not supervision rows. The contribution is a controlled empirical study and a leakage-safe protocol, not a new algorithm.

## 2. Related work

Content-based recommendation represents items by attributes and builds user profiles from liked items (Pazzani & Billsus, 2007; Lops et al., 2011). Centroid profiles follow relevance-feedback ideas (Rocchio, 1971). Hybrid recommendation combines multiple signals (Burke, 2002), while item-level rating baselines motivate the separate quality signal (Koren et al., 2009). Feature-specific quadratic weights connect to distance learning (Kulis, 2013).

The limited-history setting motivates budgets of 10–40 liked movies. Missing ratings are not evidence of dislike, so evaluation uses explicitly rated held-out movies only. User-level cross-fitting keeps each background user's ratings out of that user's movie statistics; disjoint Support/Query sets keep prediction targets out of the preference centroid. See the final report for the consolidated reference list.

## 3. Dataset and preprocessing (what `data.py` does)

Movie statistics come from an independent **background-user group**. Statistics and results from revision 1 used a different protocol and must not be compared.

| Item | Decision |
|---|---|
| Source | MovieLens `ml-latest-small` (Harper & Konstan, 2015): 610 users, 9,742 movies, 100,836 ratings; fetch with `scripts/get_data.sh` |
| Cleaning | Drop duplicate (user, movie) rows keeping the latest, ratings outside 0.5–5, and ratings for unknown movies |
| Labels | ≥ 4 liked (1); ≤ 2 low-rated (0); 2.5–3.5 excluded; unrated never negative |
| Features 1–5 | Binary genre-group flags (Action/Adventure; Sci-Fi/Fantasy; Drama/Romance; Comedy/Animation/Children; Crime/Mystery/Thriller/Horror). They mark membership, not intensity |
| Feature 6 | Release year parsed from the title; missing → background-catalogue median |
| Feature 7 | log(1 + number of **background** ratings) |
| Feature 8 | Smoothed mean (sum + 5·ḡ)/(count + 5) over **background** ratings; ḡ = background mean |
| Scaling | Year, popularity and mean are z-scored on the background catalogue; genre flags stay 0/1 |
| User partition (seed 2026, fixed across seeds) | Background = all 253 ineligible users + a random 20% (71) of eligible users = 324; validation = 30% of the remaining eligible users (86); test = 70% (200) |
| Test set per user | max(5, round(0.2 × liked)) liked movies + **all** explicit low-rated movies; fixed for every budget |
| Training history | The remaining liked movies in a seeded random order. `history(b)` returns the first b, so L10 ⊂ L20 ⊂ L40 |
| Eligibility | ≥ 3 low-rated and ≥ 10 training positives; `matched_users()` = users eligible at L40 (E2) |
| Leakage | No rating by any validation or test user enters any feature. A test changes every evaluation rating value (labels kept) and checks that the features are identical |

### Audit findings (full output in `reports/data_audit.md`)

- Ratings 100,836 (0.5: 1,370 · 1.0: 2,811 · 1.5: 1,791 · 2.0: 7,551 · 2.5: 5,550 · 3.0: 20,047 · 3.5: 13,136 · 4.0: 26,818 · 4.5: 8,551 · 5.0: 13,211). Liked 48,580 · low-rated 13,523 · neutral excluded 38,733. Median low ratings per user: 6; 84 users have none.
- Ineligible: 195 (< 3 low ratings) + 58 (< 10 training positives). Eligible: 357, of which 71 go to background.
- Evaluation users: validation 86 / 67 / 50 and test 200 / 173 / 122 at L10 / L20 / L40, identical for seeds 0–2.
- Background: 33,203 ratings on 5,934 movies. 91.3% of evaluation users' labelled ratings fall on movies with a background rating. Mean rating 3.57 (background) vs 3.47 (evaluation users); using ineligible users alone would have given 3.90.
- 0 missing values after preprocessing (12 years imputed); 446 movies fall in no genre group.
- Test-set liked share: 41.0% (validation users), 39.3% (test users).

Limitations: coarse genre flags; non-personal popularity and mean rating; year encodes era, not content; the background group costs 71 evaluation users; the small low-rated class makes per-user AUC noisy.

## 4. supervised background training data (`background_training.py`)

`data.py` is unchanged. For the supervised Hybrid / Learned Quadratic coefficients, `background_training.py` adds:

- **User-level cross-fitting.** Background users go into K = 5 folds (seed 2027). Fold-f rows use `build_features` on the other folds' ratings only, so no rating of a fold-f user enters its own rows' popularity or mean rating. Each fold z-scores its continuous features with its own catalogue statistics.
- **Support/Query.** Each background user's positives are ordered with seed (2028, userId). Support(B) is the first B, nested across budgets. Query is the rest of the positives plus all explicit negatives, disjoint from the Support; no neutral or unrated movies. Users need ≥ B + 1 positives and ≥ 1 negative.
- **Counts.** 203 / 130 / 82 eligible background users and 14,586 / 12,517 / 10,185 rows at B = 10 / 20 / 40. 10–13% of rows fall on movies with no K−1-fold rating.
- **Tests (`tests/test_official.py`).** Fold features are invariant to their own fold's ratings; Support ∩ Query = ∅ and supports are nested; changing a Query target rating leaves that row's predictors unchanged; changing evaluation users' ratings leaves every coefficient and feature unchanged; everything is reproducible.

Full protocol: `MODEL_TRAINING_PROTOCOL.md`.
