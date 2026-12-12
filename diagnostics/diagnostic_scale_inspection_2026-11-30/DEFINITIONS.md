# Scale inspection — definitions (fixed before running `inspect_scales.py`)

**What this inspection is:** read-only and label-free. It computes no fused score and no AUC, trains nothing and does not rebuild ItemKNN.

**Inputs:**
- `../diagnostic_rank_fusion_2026-11-30/outputs/validation_candidate_scores.npz`, columns `userId`, `seed`, `movieId`, `lq_score`, `cf_raw` only. The `label` and `score_blend_a05` arrays are never loaded.
- Verified against `export_manifest.json`.
- **Global ratio:** read from `../diagnostic_itemknn_cf_2026-11-30/outputs/scales.json` (`ratio_lq_over_cf`, full precision), checked against the manifest's copy.
- **Background reference (secondary, label-free):** `../diagnostic_itemknn_cf_2026-11-30/outputs/calibration_rows.csv`, columns `userId`, `lq`, `cf` only. These are the B20 background Query rows the global ratio came from.

## Per candidate set (one user × seed; for the background reference, one user)

| statistic | definition |
|---|---|
| n | number of candidates |
| SD convention | population SD, `np.std(·, ddof=0)`, the same as `calibrate.py` |
| sd_lq, sd_cf | SD of the LQ and raw-CF scores within the set |
| nonzero_cf, nonzero_frac | count and fraction of candidates with cf ≠ 0 |
| distinct_cf | number of distinct cf values |
| desired_ratio | sd_lq / sd_cf. Undefined (NaN) when sd_cf = 0, flagged `cf_zero_variance`. No epsilon. |
| rel_to_global | desired_ratio / global ratio |
| contribution | 0.5 · global ratio · sd_cf / sd_lq, the within-set SD of the CF term relative to the SD of the LQ term at the frozen α_score = 0.5. Undefined when sd_lq = 0, flagged `lq_zero_variance`. |

## Descriptive flags (not thresholds for any decision)

- **low coverage:** nonzero_cf < 3, or nonzero_frac < 0.10;
- **below half / above double:** rel_to_global < 0.5 / > 2.

## Summaries

- **Set level:** quantiles (min, 5, 25, 50, 75, 95%, max) of desired_ratio, rel_to_global and contribution.
- **User level:** seeds aggregated within each user, so users count once:
  - geometric mean across seeds for the ratio quantities;
  - arithmetic mean for contribution and coverage.
- **Within-user seed variation:**
  - per-user max/min fold change of desired_ratio across seeds;
  - between-user vs within-user variance of log2(rel_to_global).
- **Dependence on set size and coverage:** Spearman correlations (set level and user level) and binned medians:
  - size bins ≤ 20, 21–40, 41–80, > 80;
  - nonzero_frac bins [0, .25), [.25, .5), [.5, .75), [.75, 1].
- **Extreme cases:** the 5 lowest and 5 highest rel_to_global sets, shown with scores, counts and coverage only.
