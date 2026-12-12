# Diagnostic log — ItemKNN score added to the frozen LQ (2026-11-30, local time)

1. **Protected files:** 7,371 hashed before anything ran (`protected_paths.txt`, `hashes_before.sha256`). The set covers:
   - the final code and its stored coefficients, results and report draft, plus its backup;
   - the four earlier diagnostic archives;
   - `DS4023_project_final/`, the whole `presentation/` folder and the final ZIP.
2. **20:25 — design rules drafted** (§1–4, §6–9) before any collaborative-filtering code ran. The §5 values were a placeholder. The hash of this draft is in `design_draft_hash.txt`.
3. **20:26 — `calibrate.py` run** on background users only: B20 out-of-fold Query rows, with each fold's matrix built from the other four folds.
   - LQ_scale = 0.55506, CF_scale = 0.021382, ratio = 25.959; the guard was not triggered.
   - The values were written into `DESIGN.md` §5, and the file was then hashed (`design_hash.json`, `cea912a1…`).
   - No validation or test user had been scored at this point.
4. **Correctness checks:** 8 of 8 passed (`outputs/check_log.txt`). In check 1, α=0 gives a mean of 0.7145802688566542 against the frozen 0.7145802688566543 (|Δ| 1.1e-16, within the design tolerance of 1e-12). The per-user AUCs are identical to the original file.
5. **20:27 — L20 validation** (`run_validation.py`): 67 validation users × seeds 0–2 (1,608 rows, all role = validation).
   - Selected α = 0.5; gain over the original LQ = +0.0065 [−0.0017, +0.0139].
   - Descriptive verdict: "potentially useful exploratory gain requiring fresh confirmation".
6. **Not done:** no test user scored, no E2, no other α, similarity formula or parameter tried, nothing integrated into the final pipeline.
7. **After the run:** 7,371 of 7,371 protected files unchanged (`hashes_after.sha256` is identical to `hashes_before.sha256`), and no `__pycache__`/`.pyc` files.
