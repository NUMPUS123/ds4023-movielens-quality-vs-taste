# Rank-fusion diagnostic — STOPPED before the design: required inputs are missing

Checked 2026-11-30. No DESIGN.md was written, nothing was computed, and no model, similarity or validation score was recalculated.

## What the instructions require

The diagnostic must reuse the **saved per-candidate validation predictions**: one row per (seed, userId, movieId) with the frozen LQ score, the raw collaborative score and the label, for the 67 L20 validation users × seeds 0–2 (13,560 candidate rows). If they are missing, it must stop instead of regenerating them.

## What exists (read-only inventory)

| artifact | contents | per-candidate validation scores? |
|---|---|---|
| `diagnostic_itemknn_cf_2026-11-30/outputs/validation_per_user_seed.csv` | AUC per seed × user × model (1,608 rows) | no, AUCs only |
| `…/outputs/validation_per_user.csv` | seed-averaged AUC per user × model (67 rows) | no |
| `…/outputs/coverage_per_user_seed.csv` | counts per seed × user (candidates, cf > 0, …) | no, counts only |
| `…/outputs/comparisons.csv`, `validation_results.json` | paired comparisons and full-precision means (score blend α=0.5: 0.7210831725819501; original LQ: 0.7145802688566542) | no |
| `…/outputs/calibration_rows.csv` | per-movie `lq` and `cf`, for the **background** B20 calibration rows only | no, background users, not validation |
| `ds4023_project_hybrid/reports/e1_validation_per_user.csv` | original per-user AUCs | no |

A search of every CSV, NPZ and pickle under `ds4023_no_pca/` found no other per-movie prediction file.

**Missing:** a validation table with `seed, userId, movieId, label, lq_score, cf_raw` for all 13,560 candidate rows. The ItemKNN diagnostic computed these scores in memory (`evalcf.all_scores`) but did not save them.

## Options (need your decision)

1. **Export the missing table from the frozen ItemKNN code without changing anything.**
   - Re-run the hashed ItemKNN code unchanged (design `cea912a1…`) once to write the per-candidate table into this folder.
   - **What it involves:** this rebuilds the same similarity matrix in memory. That diagnostic's check 8 showed that rebuilds are bit-identical.
   - **How the export is verified:**
     - per-user AUCs recomputed from the table must equal the saved `validation_per_user_seed.csv` exactly, for the original LQ, the pure collaborative score and the score blend α=0.5;
     - the means must equal the saved full-precision values.
   - Rank fusion would then read only that verified table.
2. **Abandon the rank-fusion diagnostic.**

## Integrity

No protected file was modified. The 7,397 protected files are hashed in `hashes_before.sha256` and `hashes_after.sha256`, and the two are identical.

## Resolved (2026-11-30, 20:40) — the user chose option 1

- The user authorised a reproducibility-only export.
- `export_scores.py` re-ran the frozen ItemKNN code read-only and wrote `outputs/validation_candidate_scores.{csv,npz}`.
- It reproduced every saved per-user-seed AUC exactly (`outputs/export_manifest.json`, `ALL_CHECKS_PASS`).
- The rank-fusion diagnostic then ran as specified. See `README.md`.
