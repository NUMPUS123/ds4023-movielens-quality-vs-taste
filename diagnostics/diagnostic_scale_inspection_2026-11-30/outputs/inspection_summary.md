# Label-free scale inspection (validation L20, read-only)

Inputs verified: {"npz_sha256_matches_manifest": true, "export_checks_passed": true, "scales_json_sha256_in_itemknn_design": true, "global_ratio_equals_manifest": true, "rows": 13560, "rows_expected_13560": true, "keys_unique": true, "scores_finite": true, "users": 67, "user_seed_sets": 201}.
Global ratio (exact) = 25.95939382885072; recomputed from the background rows = 25.95939382885072. SD = population SD (ddof=0), as in calibrate.py.
No labels, AUCs or fused scores were computed or read.

## User × seed sets (201; descriptive — repeated seeds of one user are not independent)

| quantity | min | p5 | p25 | p50 | p75 | p95 | max | defined |
|---|---|---|---|---|---|---|---|---|
| desired ratio sd_lq/sd_cf | 9.51 | 14 | 26.9 | 41.7 | 72.1 | 167 | 308 | 201 |
| desired / global | 0.366 | 0.539 | 1.04 | 1.61 | 2.78 | 6.42 | 11.8 | 201 |
| CF contribution at α_score=0.5 | 0.0422 | 0.0779 | 0.18 | 0.311 | 0.483 | 0.928 | 1.36 | 201 |
| candidates n | 8 | 11 | 21 | 40 | 75 | 226 | 704 | 201 |
| nonzero-CF fraction | 0.0352 | 0.19 | 0.403 | 0.606 | 0.75 | 0.95 | 1 | 201 |
| nonzero-CF count | 3 | 7 | 13 | 21 | 37 | 67 | 134 | 201 |

CF zero-variance sets: 0; LQ zero-variance sets: 0; low-coverage sets: 2; desired/global < 0.5: 8; > 2: 74 (of 201).

## Users (67; seeds aggregated within user)

| quantity | min | p5 | p25 | p50 | p75 | p95 | max | defined |
|---|---|---|---|---|---|---|---|---|
| desired / global (geometric mean over seeds) | 0.407 | 0.549 | 1.1 | 1.63 | 2.62 | 5.29 | 9.51 | 67 |
| CF contribution (mean over seeds) | 0.0534 | 0.107 | 0.2 | 0.308 | 0.466 | 0.933 | 1.23 | 67 |
| seed fold change max/min of desired ratio | 1.04 | 1.11 | 1.36 | 1.56 | 2.01 | 3.29 | 3.77 | 67 |

Users with desired/global < 0.5: 1; > 2: 26; users whose desired ratio varies more than 2-fold across seeds: 17.
Variance of log2(desired/global): total 1.149; within user across seeds 0.148; between user means 1.001.

## Background reference (130 background users, B20 Query sets — the rows the global ratio came from)

| quantity | min | p5 | p25 | p50 | p75 | p95 | max | defined |
|---|---|---|---|---|---|---|---|---|
| desired / global | 0.157 | 0.398 | 0.639 | 1.09 | 1.72 | 3.17 | 7.27 | 129 |
| CF contribution at α_score=0.5 | 0 | 0.153 | 0.291 | 0.454 | 0.783 | 1.25 | 3.18 | 130 |
| nonzero-CF fraction | 0 | 0.331 | 0.546 | 0.691 | 0.839 | 1 | 1 | 130 |

Background users with desired/global < 0.5: 16; > 2: 22; low coverage: 6; CF zero variance: 1.

## Dependence on set size and coverage (Spearman)

- rel_to_global vs n: +0.65
- rel_to_global vs nonzero_frac: -0.78
- rel_to_global vs nonzero_cf: +0.35
- rel_to_global vs distinct_cf: +0.33
- rel_to_global vs mean_cf: -0.95
- contribution vs n: -0.65
- contribution vs nonzero_frac: +0.78
- contribution vs nonzero_cf: -0.35
- rel_to_global_gm vs n_mean: +0.70
- rel_to_global_gm vs nonzero_frac_mean: -0.84
- contribution_mean vs nonzero_frac_mean: +0.84

By size_bin:

| bin | sets | median desired/global | median contribution | < 0.5 | > 2 |
|---|---|---|---|---|---|
| ≤20 | 48.0 | 0.748 | 0.669 | 8.0 | 6.0 |
| 21–40 | 54.0 | 1.526 | 0.328 | 0.0 | 14.0 |
| 41–80 | 54.0 | 1.696 | 0.295 | 0.0 | 19.0 |
| >80 | 45.0 | 3.623 | 0.138 | 0.0 | 35.0 |

By cov_bin:

| bin | sets | median desired/global | median contribution | < 0.5 | > 2 |
|---|---|---|---|---|---|
| [0,.25) | 14.0 | 7.415 | 0.067 | 0.0 | 14.0 |
| [.25,.5) | 57.0 | 2.789 | 0.179 | 0.0 | 42.0 |
| [.5,.75) | 79.0 | 1.545 | 0.324 | 2.0 | 16.0 |
| [.75,1] | 51.0 | 0.925 | 0.540 | 6.0 | 2.0 |

## Extreme sets (scores, counts, coverage only)

lowest_rel:

- user 203 seed 2: n=8, nonzero CF=7 (88%), distinct CF=8, sd_lq=0.502, sd_cf=0.0528, desired/global=0.37, contribution=1.36
- user 240 seed 2: n=19, nonzero CF=16 (84%), distinct CF=17, sd_lq=0.356, sd_cf=0.0363, desired/global=0.38, contribution=1.32
- user 203 seed 0: n=8, nonzero CF=7 (88%), distinct CF=8, sd_lq=0.535, sd_cf=0.0506, desired/global=0.41, contribution=1.23
- user 537 seed 1: n=11, nonzero CF=8 (73%), distinct CF=9, sd_lq=0.391, sd_cf=0.0348, desired/global=0.43, contribution=1.15
- user 486 seed 1: n=10, nonzero CF=10 (100%), distinct CF=10, sd_lq=0.563, sd_cf=0.0492, desired/global=0.44, contribution=1.13

highest_rel:

- user 610 seed 1: n=192, nonzero CF=31 (16%), distinct CF=24, sd_lq=0.575, sd_cf=0.0019, desired/global=11.85, contribution=0.04
- user 89 seed 1: n=142, nonzero CF=5 (4%), distinct CF=6, sd_lq=0.513, sd_cf=0.0017, desired/global=11.77, contribution=0.04
- user 414 seed 2: n=704, nonzero CF=111 (16%), distinct CF=62, sd_lq=0.552, sd_cf=0.0021, desired/global=10.09, contribution=0.05
- user 89 seed 0: n=142, nonzero CF=11 (8%), distinct CF=10, sd_lq=0.464, sd_cf=0.0019, desired/global=9.58, contribution=0.05
- user 111 seed 1: n=140, nonzero CF=17 (12%), distinct CF=18, sd_lq=0.555, sd_cf=0.0023, desired/global=9.36, contribution=0.05

