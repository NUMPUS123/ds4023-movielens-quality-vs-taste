# Is user-specific score scaling worth investigating? Label-free, read-only inspection

Run 2026-11-30.
- **Inputs:** the verified per-candidate export in `../diagnostic_rank_fusion_2026-11-30` (LQ and raw CF scores only) and the exact global ratio 25.95939382885072 from the ItemKNN `scales.json`.
- **Not done:** no labels, AUCs or fused scores; no training; no ItemKNN rebuild; no test users.
- **Definitions:** fixed in `DEFINITIONS.md` before running.
- **Numbers:** `outputs/inspection_summary.md`.

## Findings

1. **The global scale gives very different CF contributions across users.**
   - At α_score = 0.5, the within-set SD of the CF term relative to the LQ term ranges from 0.05 to 1.23 at user level (seeds averaged; median 0.31, IQR 0.20–0.47). That is roughly a 25-fold range.
   - The "desired" ratio SD(LQ)/SD(CF) is a median 1.6× the global ratio. 26 of 67 users are above 2× and 1 is below 0.5×.
2. **The variation is a stable property of users, not seed noise.**
   - The variance of log2(desired/global) is 1.00 between users and 0.15 within users across seeds.
   - 17 users still vary more than 2-fold across seeds.
3. **It is driven by CF sparsity and candidate-set size.**
   - desired/global vs mean CF: Spearman −0.95;
   - vs nonzero-CF fraction: −0.78;
   - vs set size: +0.65.
   - The highest ratios (9–12× global) are large sets (140–704 candidates) where only 4–16% of candidates have any CF score (as few as 5 of 142), so SD(CF) is about 0.002.
   - The lowest ratios (about 0.4×) are small sets (8–19 candidates) with 73–100% CF coverage.
   - No set has zero CF or LQ variance. Only 2 sets meet the low-coverage flag, but coverage below 25% (14 sets) already produces the extreme ratios.
4. **The background sets the global ratio came from look different.** On the 130 background users, the median desired/global is 1.09. The validation sets are larger and less covered, so the global ratio systematically under-scales CF for many validation users.

## Assessment

- **Contributions do differ substantially, so the premise holds.** But that alone is not evidence that equalising them would improve ranking.
- **The extremes are mostly sparse CF.** Where CF is small and uneven, a handful of nonzero values is likely weak evidence, not miscalibration.
- **Per-user normalisation would amplify weak signals.** It would multiply the CF term by up to about 12× in exactly those sparse sets, and shrink it for small, densely covered sets. It would equalise contribution by inflating weak signals, not by adding information.
- **Candidate-set dependence limits interpretation.**
  - SD(CF) and SD(LQ) here are computed over each user's held-out candidate set. That set's size and composition come from the evaluation protocol, and its size tracks how many movies the user rated.
  - A scale taken from it is transductive. It would not exist for full-catalogue recommendation, and it would tie the method to the evaluation construction.
  - (Earlier ItemKNN results also showed that CF coverage differs between liked and low-rated candidates. Scaling by within-set CF spread could interact with that composition. This was not inspected here.)

**Conclusion:** the rationale is weak to moderate. The variation is real and large, but it is mainly sparsity, and the natural fix (dividing by each set's own SD) would amplify weak evidence and depend on the candidate set.

**If an experiment is run anyway, pre-declare:**
- a user scale computed without the evaluated candidate set, for example from the user's history coverage, calibrated on background users;
- shrinkage or a cap toward the global ratio;
- that it is one more look at the same repeatedly examined validation users, so confirmation would need fresh data.

## Files

- `DEFINITIONS.md`
- `inspect_scales.py`
- `outputs/` (per-set, per-user and background-reference statistics, bins, `inspection_results.json`, `inspection_summary.md`)
- `hashes_before.sha256` / `hashes_after.sha256` (7,421 protected files, identical)
- `protected_paths.txt`
- `MANIFEST.sha256`
