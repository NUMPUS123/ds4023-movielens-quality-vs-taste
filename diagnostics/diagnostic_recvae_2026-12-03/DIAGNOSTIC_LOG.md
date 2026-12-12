# Diagnostic log — RecVAE with Quality fallback (2026-12-03, local time CST)

1. **09:2x — Inspection:**
   - Located the final code, splits, evaluator, frozen configuration, the ItemKNN / rank-fusion results and the verified per-candidate export.
   - Read the RecVAE paper (arXiv HTML; the PDF was not machine-readable) and the authors' repository. Pinned `master` 05fdd528 (Apache-2.0) and inspected the `wsdm` branch 95c531ad.
   - Copied the reference files unmodified into `reference/` (`SOURCE.md` has the sha256 values).
2. **Environment:** the earlier scratch venv had been cleared, and no existing environment had numpy, scipy, pandas and torch together. Created an isolated venv `~/venvs/ds4023_recvae` with the same pinned versions as the earlier diagnostics (`environment_pip_freeze.txt`). The project environment was not touched.
3. **09:32 — Protected files:** 7,440 hashed (`protected_paths.txt`, `hashes_before.sha256`). They cover the final code and its backup, every earlier diagnostic, `DS4023_project_final/`, `presentation/` and the final ZIP.
4. **Before writing the design:** label-free data dimensions only.
   - 324 background users, of which 317 have ≥ 5 likes;
   - 16,958 likes; vocabulary of 3,674 movies;
   - fold vocabularies 2,943–3,446.
5. **09:34 — `DESIGN.md` written and hashed** (`design_hash.json`, sha256 `3745b174…`) before any RecVAE code was run.
6. **Timing smoke test:** 5 epochs of configurations A and C on the background matrix (no evaluation user, no scores), only to estimate run time: about 0.47 s/epoch for A and 0.06 s/epoch for C. A cosmetic warning fix (`.detach().item()` for logged loss values) followed; it does not affect training.
7. **Early checks:** checks 02, 06, 09 and 10 were run before final training (checkpoint-free) and passed. Check 05 stopped only where it needs the final checkpoints. The test file was changed only to load checkpoints lazily and to allow running selected checks; no check logic changed.
8. **09:4x — Background-only phase** (`background_select.py`): 60 fold models (4 configurations × 3 seeds × 5 folds), 400 epochs each, 12 workers, 339 s wall time. No validation or test user was read.
   - **Selected epochs:** A 100, B 100, C 400, D 200. Background OOF mean AUC at those epochs: A 0.6924, B 0.6937, C 0.6971, D 0.7002.
   - **Primary configuration:** D.
   - **Calibration:** no flags at any checkpoint.
   - **Coverage:** 79.8% of background rows are supported (liked 86.0%, low-rated 62.0%). No empty Support inputs.
   - **Reference:** Quality on the same rows scores 0.6946 OOF.
   - `outputs/background_selection.json` sha256 `ebcadb67ed93…`.
9. **09:43 — Final models** (`train_final.py`): 12 models on all 317 background users with ≥ 5 likes, each trained for its selected epoch count. 25–47 s each. Checkpoints are hashed in `checkpoints/CHECKPOINTS.sha256`.
10. **Correctness checks:** 10 of 10 passed (`outputs/check_log.txt`) before any RecVAE validation AUC existed. Quality, LQ and fusion reproduce the saved values exactly (|Δ| = 0).
11. **09:43 — L20 validation, run once** (`run_validation.py`).
    - **Primary** (configuration D minus the fusion): −0.0454 [−0.0686, −0.0240], 23/44/0 users.
    - **Verdict:** "RecVAE does not beat the existing fusion on validation; retain the current method".
    - Every configuration and every training seed is below the fusion and below the original LQ. On supported candidates only, the gap is still about −0.04.
12. **Not done:** no test user, no E2, no ensembling, no further configuration, epoch or architecture, and nothing integrated into the final project.
13. **After the run:**
    - 7,440 of 7,440 protected files are unchanged (`hashes_after.sha256` is identical to `hashes_before.sha256`).
    - No `__pycache__` or `.pyc` anywhere under `ML project/`.
    - No deviation from `DESIGN.md`.
