# Diagnostic log — weighted rank fusion (2026-11-30, local time)

1. **Stop before the design.** The ItemKNN diagnostic had saved only per-user AUCs, not per-candidate scores. The diagnostic stopped before any design or computation and the user was asked (`STATUS.md`). The protected files were hashed (7,397) and were unchanged.
2. **20:40 — reproducibility-only export** (authorised by the user).
   - `export_scores.py` imports the frozen ItemKNN code read-only (design `cea912a1…`, `scales.json` `29f10151…`) and rebuilds its background-only similarity matrix.
   - It regenerates the 13,560 validation candidate rows. Labels are attached only after scoring.
   - **Verification:**
     - keys are unique;
     - the 201 candidate sets and their counts match the saved coverage file;
     - candidate ids equal the original split, and test counts equal the original e1 file;
     - the CSV (`%.17g`) and NPZ round-trip exactly;
     - all 603 per-user-seed AUCs (original LQ, pure CF, score fusion α=0.5) equal the saved ones exactly (max |Δ| 0, tolerance 1e-12).
   - Inputs, outputs and hashes are recorded in `outputs/export_manifest.json`.
3. **20:40 — design.** `DESIGN.md` was written and hashed (`e81bacc8…`) before any rank-fusion result was computed.
4. **Correctness checks:** 8 of 8 passed (`outputs/check_log.txt`).
5. **20:41 — L20 validation** (`run_validation.py`).
   - Selected α_rank = 0.25 (0.719745), below the score fusion (0.721083).
   - Primary: −0.0013 [−0.0064, +0.0039], 28 better / 38 worse / 1 tied.
   - Recommendation: retain the score fusion.
6. **20:42 — formatting fix only.**
   - **Problem:** in `outputs/validation_summary.md`, the header had fewer columns than the rows, which hold "difference | better/worse/tied" pairs. The table was misaligned.
   - **Fix:** the header and the placeholder cells in `run_validation.py` were corrected and the script was re-run.
   - **Check:** `validation_results.json` is identical to the first run apart from `run_at`. No number changed.
7. **Not done:** no training, no test users, no E2, no other α_rank, tie rule or normalisation tried, nothing integrated.
8. **After the run:** 7,397 of 7,397 protected files unchanged (`hashes_after.sha256` is identical to `hashes_before.sha256`), and no `__pycache__`/`.pyc` files.
