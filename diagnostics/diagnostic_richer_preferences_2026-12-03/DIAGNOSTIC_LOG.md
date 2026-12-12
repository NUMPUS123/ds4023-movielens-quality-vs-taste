# Diagnostic log — richer preference information (2026-12-03, CST)

1. **Inventory (label-free counts only)** of the extra preference information in ml-latest-small for the 67 L20 validation users:
   - every user has 6–1,012 neutral (2.5–3.5) ratings, median 53;
   - history ratings are 4.0 / 4.5 / 5.0 in 54% / 15% / 31% of cases;
   - tags are too sparse: background users tagged 86 movies;
   - more liked movies were already measured by E2 (LQ L40 vs L20 +0.002); E2 was not rerun.
2. **10:1x — Protected files hashed:** 7,520 (`hashes_before.sha256`).
3. **10:17 — `DESIGN.md` written and hashed** (`1f40ac46…`) before any code for this diagnostic ran.
4. **Pre-check before validation scoring: fine-genre construction bug.** `pd.DataFrame({...Series...}, index=movieId)` aligned the 0…n−1 Series index against the movieIds, which left NaN or wrong flags.
   - **Fix:** assign by position (`.to_numpy()`).
   - Check 5 now verifies every movie's 19 flags against its genre tokens.
5. **Correctness check 1, first run: failed narrowly.** V0 scores matched the official LQ to within 1.3e-15, but the AUC mean differed by 7e-7.
   - **Cause:** in 7 of 201 user × seeds, a single combined dot product broke exact ties that the official three-step formula keeps.
   - **Fix:** scores are computed in the official order, −(d2·w) [+ −(e2·v)] + β·q + b. This is pure arithmetic order, not a design change.
   - Check 1 was tightened from "within 1e-12" to bit-identical scores.
   - **Rerun:** 6 of 6 checks passed (`outputs/check_log.txt`).
6. **10:21 — L20 validation, run once** (`run_validation.py`):
   - V1 +0.0009, V2 +0.0142, V3 +0.0030, V4 +0.0179 versus the original LQ;
   - V4 + ItemKNN +0.0188 versus the fusion (mean 0.7399).
7. **Not done:** no test user, no E2, no λ or threshold re-selection, no extra variants, no integration.
8. **After the run:**
   - 7,520 of 7,520 protected files are unchanged (`hashes_after.sha256` is identical to `hashes_before.sha256`);
   - no `__pycache__` anywhere.
