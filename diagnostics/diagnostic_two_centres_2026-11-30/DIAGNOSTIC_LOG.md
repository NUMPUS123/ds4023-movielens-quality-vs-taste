# Diagnostic log — two-interest-centre experiment (2026-11-30, local time)

**No design change was made.** `DESIGN.md` is unchanged since it was hashed (sha256 `b50f4f8b…`, `design_hash.json`, 20:11:27).

1. **Protected files:** 7,349 hashed before any work (`protected_paths.txt`, `hashes_before.sha256`). The set covers:
   - the final code, coefficients, results and report draft (`ds4023_project_hybrid`) and its backup;
   - the three earlier diagnostic archives;
   - `DS4023_project_final/`, the whole `presentation/` folder (deck and PDFs) and the final ZIP.
2. **Legacy scripts:** `kmeans_hybrid.py` and `kmeans_peruser.py` were inspected, not run. Their results and methods are not reused: in-sample features and rows, reuse of k=1 coefficients, oracle or silhouette choice of k.
3. **Design** written and hashed. **Dependencies** recorded in `dependency_versions.txt` (scikit-learn 1.9.1, already present in the scratch environment; nothing was downloaded).
4. **Correctness checks 1–9:** 9 of 9 passed (`outputs/check_log.txt`), run before the validation script was written or run.
   - **Not exact, within tolerance:** in check 1, K=1 predictions differ from the official models by at most 7.1e-15 (the design tolerance is 1e-12). The design had said exact equality was expected; it is not exact.
   - **Likely cause:** the official LQ model computes `d2 @ w` on a column-indexed copy, so the matrix-product memory layout differs, which changes floating-point rounding.
   - K=1 rows and coefficients are bit-identical to the original.
5. **L20 validation:** `run_validation.py`, 20:14.
   - **Scope:** 67 validation users × seeds 0–2 (2,613 rows, all role = validation). No test user was scored and E2 was not run.
   - **Baselines:** reproduce the frozen selection (max |Δ| 1.1e-16).
   - **Primary:** −0.0047 [−0.0191, +0.0095]. Pre-declared verdict: **no benefit**.
   - **Fallbacks:** no 1-centre fallback occurred.
6. **After the run:**
   - 7,349 of 7,349 protected files unchanged (`hashes_after.sha256` is identical to `hashes_before.sha256`);
   - no `__pycache__`/`.pyc` in `ds4023_no_pca`, `DS4023_project_final` or `presentation`.
7. **Safety-check incident (no effect):** one integrity command was blocked by a built-in safety check because it used a zsh-only array expansion. It deleted nothing. It was resent in plain syntax.
