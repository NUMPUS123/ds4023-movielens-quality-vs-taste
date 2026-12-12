# Weighted rank fusion of the frozen LQ and ItemKNN predictions (validation only, exploratory)

**Question:** does fusing **ranks** of the frozen LQ score and the raw ItemKNN score work better than the existing **score** fusion (α_score = 0.5)? The two α parameters are not equivalent.

## Result (L20, 67 validation users, seeds 0–2)

| model | mean AUC |
|---|---|
| Original frozen LQ λ=100 | 0.714580 |
| **Score fusion α_score=0.5 (frozen comparator)** | **0.721083** |
| Rank fusion α_rank = 0.1 / **0.25 (selected)** / 0.5 | 0.717852 / **0.719745** / 0.714916 |
| Pure collaborative | 0.655753 |

- **Primary — selected rank fusion minus score fusion:** −0.0013 AUC, 95% CI [−0.0064, +0.0039], 28 users better / 38 worse / 1 tied.
- **Versus the original LQ:** rank fusion α_rank = 0.25 gains +0.0052 [+0.0009, +0.0092]. That is still slightly below the score fusion's +0.0065.
- **Recommendation:** no rank-fusion α_rank beats the score fusion, so **retain the existing score fusion as the candidate method**.

**Limits of this result:**
- It is exploratory. α_rank was chosen on the same, repeatedly examined users, so the intervals are descriptive and uncorrected.
- Rank fusion is computed within each held-out candidate set (8–704 candidates, median 40), so it does not generalise to full-catalogue recommendation.
- Ranks discard score gaps.
- 59.1% of candidates have a zero collaborative score. They form one tied group per set.

The final project, report, deck, PDF, ZIP and earlier diagnostics are unchanged.

## Files

| file | content |
|---|---|
| `STATUS.md` | the initial stop (per-candidate scores were missing) and its resolution |
| `export_scores.py` → `outputs/validation_candidate_scores.{csv,npz}`, `export_manifest.json`, `export_log.txt` | reproducibility-only export, verified exactly against the saved per-user AUCs |
| `DESIGN.md`, `design_hash.json` | rank-fusion design, hashed before any result |
| `rankfusion.py` | percentile ranks (average ties), fusion, fallbacks |
| `tests/test_rank_fusion.py` → `outputs/check_log.txt` | correctness checks 1–8 |
| `run_validation.py` → `outputs/validation_summary.md`, `validation_results.json`, `comparisons.csv` | results |
| `outputs/validation_per_user.csv`, `validation_per_user_seed.csv` | per-user AUCs |
| `hashes_before.sha256`, `hashes_after.sha256`, `protected_paths.txt`, `MANIFEST.sha256`, `DIAGNOSTIC_LOG.md` | integrity and log |
