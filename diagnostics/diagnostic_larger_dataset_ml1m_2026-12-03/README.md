# Larger-dataset check on MovieLens-1M (2026-12-03), exploratory

Settings were fixed in `PLAN.md` before any run. Nothing in the final project, report, deck or ZIP was changed. All 7,492 protected files are byte-identical before and after (`hashes_before.sha256` = `hashes_after.sha256`).

**Data:** `data_download/ml-1m.zip`, sha256 `a6898adb…`, from files.grouplens.org.
- It is downloaded with the user's approval and used for research only.
- The MovieLens licence does not allow redistribution, so do not include this folder's data in any submitted ZIP.

## Part A: is the RecVAE implementation sound? (paper protocol, `part_a_recvae_paper_protocol.py`)

**Setup:**
- the authors' preprocessing (likes > 3.5, users with ≥ 5 likes, 600 validation and 600 test held-out users, 80/20 fold-in);
- the authors' defaults (hidden 600, latent 200, γ 0.005, batch 500, 50 epochs, seed 1337), keeping the epoch with the best validation NDCG@100;
- the same code as `../diagnostic_recvae_2026-12-03/recvae.py`.

**Results (test users, 600):**

| model | NDCG@100 | Recall@20 | Recall@50 |
|---|---|---|---|
| RecVAE (best epoch 43) | 0.4245 | 0.3606 | 0.4863 |
| EASE (λ=500, chosen on validation) | 0.4263 | 0.3564 | 0.4787 |
| Popularity | 0.2235 | 0.1759 | 0.2372 |

**Reading:** the implementation behaves like a working RecVAE. It is on par with EASE and about twice as good as popularity.
- On ML-20M the paper reports a clear lead (0.442 vs 0.420). It disappears here, with about 30× fewer users.
- Caveats: one seed, no intervals, and the paper has no ML-1M numbers, so this is a plausibility check only.

## Part B: the project's pipeline on ML-1M (`part_b_project_method_ml1m.py`)

**Setup:**
- **Unchanged project code:** `data.make_split` with the default `DataConfig`, `train_official` (B20, folds 2027, Support/Query 2028), evaluation seeds 0–2, L20.
- **Data adapter only** (`ml1m_data.py`): `.dat` → project columns; "Children's" → "Children".
- **Partition:**
  - 2,250 background users (151k likes; 1,383 users with B20 rows, 135,901 rows);
  - 993 validation users at L20, evaluated;
  - 2,321 test users at L20, **not scored**.
- **Settings frozen from the ml-latest-small work:**
  - LQ full8 λ=100;
  - ItemKNN (k 50, shrinkage 10), ratio recalibrated on ML-1M background out-of-fold rows: 19.486;
  - fusion α = 0.5;
  - RecVAE configuration D, epoch 200 chosen by background OOF AUC on {25, 50, 100, 200, 400}, Quality fallback calibrated on background rows with no flags.

**Validation L20 results (993 users not used by any earlier selection):**
- Δ is a paired user difference with a 95% bootstrap CI (10,000 resamples, seed 0).
- b/w/t counts users who are better / worse / tied.

| model | mean AUC | comparison | Δ [95% CI] | b/w/t |
|---|---|---|---|---|
| Quality | 0.7969 | | | |
| **Original LQ λ=100** (final model) | **0.8016** | vs Quality | **+0.0048 [+0.0030, +0.0066]** | 525/414/54 |
| LQ + ItemKNN fusion α=0.5 | 0.8067 | vs LQ | +0.0050 [+0.0027, +0.0074] | 540/423/30 |
| | | vs Quality | +0.0098 [+0.0066, +0.0132] | 564/392/37 |
| Pure ItemKNN cf | 0.7388 | vs LQ | −0.0629 [−0.0692, −0.0564] | 225/757/11 |
| RecVAE + Quality fallback D (3 seeds averaged) | 0.7691 | vs fusion | −0.0376 [−0.0422, −0.0329] | 250/736/7 |
| | | vs Quality | −0.0278 [−0.0341, −0.0212] | 311/673/9 |

**Reading:**
- On new users and a dataset 15× larger in evaluated users, the final model's gain over Quality is small but clearly above zero. It is about a third of the project's own test result for LQ − Quality (+1.5 points [+0.6, +2.4], 173 test users, deck slide 17, C5). The direction is confirmed; the size is smaller on ML-1M, where Quality alone is a stronger baseline (0.797).
- The ItemKNN fusion adds a similar further +0.5 points, so the earlier exploratory gain is reproduced on fresh users.
- RecVAE stays far below, even with 7× more background users and 98.7% candidate coverage. It is also below Quality.
- **Caveats:**
  - ML-1M differs in era and has whole-star ratings, so its absolute AUCs are not comparable to ml-latest-small;
  - these are validation results only, and the intervals are descriptive;
  - Hybrid full8 and Euclidean were not run.

**Checks:**
- `quick_lq_check.py` independently reproduces Part B's LQ and Quality numbers exactly (`outputs/quick_lq_check.txt`).
- Every RecVAE score is finite.
- 0 test users scored.

## Log

1. **Part A** ran once in 267 s.
2. **Part B first run** finished all computation (596 s), then crashed in the final summary step. The cause was a one-line bug: `cov.empty` is pandas' "frame is empty" flag, not the column named "empty". The per-user results had already been written, and they are kept in `outputs/first_run_crashed_at_report/`.
3. **Fix and rerun:** after fixing that line (`cov["empty"]`), the rerun reproduced all three per-user CSV files byte-for-byte and wrote `outputs/part_b_results.json`.
4. **Integrity:** no other change was made; protected hashes are unchanged; no `__pycache__` was written.

**Files:**
- `PLAN.md` (fixed settings)
- `ml1m_data.py`, `part_a_recvae_paper_protocol.py`, `part_b_project_method_ml1m.py`, `quick_lq_check.py`
- `outputs/` (results JSON and per-user CSVs)
- `logs/`
- `protected_paths.txt`, `hash_protected.py`, `hashes_before.sha256`, `hashes_after.sha256`
- `MANIFEST.sha256` (excludes `data_download/`)

## Erratum (2026-12-03)

An earlier version of this README compared the ML-1M result with "+0.6 points [−0.1, +1.3]" and called that the project's test result for the final model. That interval is **Hybrid − Quality** (deck slide 17, C1). The final model's test result is **LQ − Quality = +1.5 points [+0.6, +2.4]** (C5). The sentence above was corrected; no number computed in this folder changed.
