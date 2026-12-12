# Data audit - data/ml-latest-small

## Raw data
- Movies: 9,742 (9,724 with at least one rating)
- Users: 610
- Ratings: 100,836
- Rating histogram: 0.5: 1,370, 1.0: 2,811, 1.5: 1,791, 2.0: 7,551, 2.5: 5,550, 3.0: 20,047, 3.5: 13,136, 4.0: 26,818, 4.5: 8,551, 5.0: 13,211

## Label policy
- Liked (rating >= 4.0): 48,580
- Explicitly low-rated (rating <= 2.0): 13,523
- Neutral ratings excluded: 38,733
- Users with zero low ratings: 84
- Liked per user (p10/p25/p50/p75/p90): 13 / 21 / 40 / 91.75 / 200.2
- Low-rated per user (p10/p25/p50/p75/p90): 0 / 2 / 6 / 18 / 47.1
- Sensitivity option (<= 3 as negative): 582 users have >= 3 such ratings

## Features
- Movies with no parseable year (filled with background-catalogue median): 12
- Movies with '(no genres listed)': 34
- Movies in none of the five genre groups: 446
- Genre-group share of movies: action_adventure 25.5%, scifi_fantasy 16.9%, drama_romance 51.6%, comedy_animation_children 43.7%, crime_mystery_thriller_horror 32.5%

## Eligibility and splits
Test positives per user: max(5, round(0.2 x liked)); all explicit negatives go to the test set; at least 3 negatives required. Eligible users: 20% to background, then 30% of the rest to validation (partition seed 2026).

- users total: 610
- users without labels: 0
- ineligible fewer than 3 negatives: 195
- ineligible fewer than 10 training positives: 58
- eligible: 357
- eligible moved to background: 71
- background users: 324
- validation users: 86
- test users: 200

| seed | role | L10 | L20 | L40 |
|---|---|---|---|---|
| 0 | validation | 86 | 67 | 50 |
| 0 | test | 200 | 173 | 122 |
| 1 | validation | 86 | 67 | 50 |
| 1 | test | 200 | 173 | 122 |
| 2 | validation | 86 | 67 | 50 |
| 2 | test | 200 | 173 | 122 |

Users eligible at L40 are the matched set for E2 (same users and test items at every budget).

## Background users (source of movie statistics)
- Background users: 324 (all ineligible users + 20% of eligible users, partition seed 2026)
- Background ratings: 33,203 on 5,934 movies
- Share of evaluation users' labelled ratings on movies with >= 1 background rating: 91.3%
- Mean rating: background 3.571 vs evaluation users 3.467
- Evaluation-user ratings inside background statistics: 0 (must be 0)

## Label balance by role (seed 0)
| role | users | training-positive pool | test liked | test low-rated | liked share |
|---|---|---|---|---|---|
| validation | 86 | 7,855 | 1,987 | 2,863 | 41.0% |
| test | 200 | 17,385 | 4,377 | 6,768 | 39.3% |

## Feature quality (seed 0)
- Missing values after preprocessing: 0

| feature | background mean | background std | eval-movie mean | eval-movie std |
|---|---|---|---|---|
| action_adventure | 0.306 | 0.461 | 0.269 | 0.443 |
| scifi_fantasy | 0.206 | 0.405 | 0.177 | 0.382 |
| drama_romance | 0.508 | 0.5 | 0.514 | 0.5 |
| comedy_animation_children | 0.427 | 0.495 | 0.454 | 0.498 |
| crime_mystery_thriller_horror | 0.349 | 0.477 | 0.326 | 0.469 |
| release_year | -0.0 | 1.0 | -0.042 | 1.097 |
| popularity | 0.0 | 1.0 | -0.451 | 1.232 |
| mean_rating | -0.0 | 1.0 | 0.109 | 0.857 |

Genre flags stay 0/1; the three continuous features are z-scored on the background catalogue, so their background mean/std are 0/1 by construction.
