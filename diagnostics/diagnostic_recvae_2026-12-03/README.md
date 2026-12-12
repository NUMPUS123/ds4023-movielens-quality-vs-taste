# RecVAE with Quality fallback — exploratory validation-only experiment (2026-12-03)

**Result:** RecVAE with Quality fallback does **not** beat the existing LQ + ItemKNN score fusion on L20 validation. **Recommendation: retain the current method.**
- This was an authorised model-change experiment. It replaced nothing:
  - the final project, the original LQ pipeline, the LQ + ItemKNN fusion, the report, the slides and the final ZIP are unchanged (7,440 protected files verified byte-identical);
  - no test user was scored and E2 was not run.

## What was run

- **Model:** RecVAE (Shenbin et al., WSDM 2020), re-implemented from the authors' code (`ilya-shenbin/RecVAE` `master` @ `05fdd528`, Apache-2.0; see `reference/SOURCE.md`). Kept faithfully:
  - the dense-layer encoder with swish and LayerNorm, and a linear softmax decoder;
  - the composite prior (3/20 standard normal + 3/4 old posterior + 1/10 wide normal);
  - β = γ·|likes|, the multinomial likelihood;
  - alternating training (3 encoder passes with input dropout 0.5, then 1 decoder pass);
  - posterior-mean inference.
- **Project-specific adaptations** (all fixed in advance in `DESIGN.md` §4): small networks for 317 training users and 3,674 items, batch size 64, epoch choice on background out-of-fold rows, AUC within the held-out candidate set, L20 fold-in, and a calibrated Quality fallback.
- **Data:**
  - **Training:** background users only (317 with ≥ 5 likes). The binary input is 1 = rated ≥ 4.0. A 0 is "no observed like", not a dislike: the multinomial likelihood never labels unobserved items as negatives, and pushes them down only through the shared softmax.
  - **Validation users:** they contribute only their 20 permitted liked history movies as input. Their candidates, labels and evaluation seeds are the original ones.
- **Selection** (background only, before any validation scoring): 4 configurations × 3 training seeds × 5 background folds. The epoch per configuration came from a fixed grid {25, 50, 100, 200, 400}, and the primary configuration (D) was chosen by background out-of-fold AUC on the original B20 Support/Query rows.
- **Fallback:**
  - **Unsupported candidates** (not liked by any training user; 24.8% of validation candidates) are scored by Quality.
  - **Common scale:** RecVAE log-probabilities and Quality scores are put on one log-odds scale by two 1-D logistic calibrations fitted on background out-of-fold rows only. No evaluation label is used.
  - **Name:** the system is therefore "RecVAE with Quality fallback".

## Validation L20 results (67 users; exploratory and selection-biased)

These users have been examined repeatedly. The intervals are descriptive user-bootstrap intervals that do not account for repeated model selection, and multiple comparisons are uncorrected.

| system | mean AUC | Δ vs LQ + ItemKNN fusion [95% CI] | better / worse users |
|---|---|---|---|
| LQ + ItemKNN fusion (frozen; primary comparator) | 0.7211 | — | — |
| Original LQ λ=100 (frozen) | 0.7146 | — | — |
| Quality (frozen) | 0.6870 | — | — |
| **RecVAE+QF D** (background-selected, primary; 3 training seeds averaged) | **0.6756** | **−0.0454 [−0.0686, −0.0240]** | 23 / 44 |
| RecVAE+QF A | 0.6745 | −0.0465 [−0.0685, −0.0265] | 20 / 47 |
| RecVAE+QF B | 0.6727 | −0.0484 [−0.0704, −0.0280] | 20 / 47 |
| RecVAE+QF C | 0.6739 | −0.0472 [−0.0704, −0.0257] | 24 / 42 |

- **Every configuration and every training seed** is below the fusion (range of seed means 0.668–0.681) and below the original LQ.
- **Against Quality:** every configuration's mean is also lower (D: −0.0113 [−0.0403, +0.0182]). The intervals include zero.
- **Training-seed variability:** SD of the 3 seed means 0.004–0.007; mean within-user SD across seeds about 0.03.
- **Not a fallback artefact:** on supported candidates only (all 201 user × seeds qualify), RecVAE is still about 0.04 below the fusion on the same candidates (D: −0.0399 [−0.0635, −0.0158]).
- **Background warning sign before validation:** the best background out-of-fold AUC (D, 0.7002) was barely above Quality on the same rows (0.6946).
- **Cost:** final models have 317,018 (C, D) or 667,226 (A, B) trainable parameters and took 25–47 s each on one CPU thread.

**Interpretation (limited to this setup):**
- With only 324 background users, a deep collaborative autoencoder that sees nothing but 20 liked movies ranks liked vs low-rated held-out movies worse than the existing feature-based model and its ItemKNN fusion.
- This does not show that RecVAE is a poor model in general. The paper's datasets have 10⁵ or more users, and the task here, separating liked from explicitly low-rated movies among the user's own rated movies, differs from the paper's top-N ranking over the catalogue.
- No further architectures or settings were tried, per the stop rule.

## Files

**Design and provenance**

| file | contents |
|---|---|
| `DESIGN.md`, `design_hash.json` | frozen design, hashed before any RecVAE code ran (`3745b174…`) |
| `DIAGNOSTIC_LOG.md` | timeline and deviations |
| `reference/` | pinned authors' files (unmodified), licence and `SOURCE.md` (paper, revision, licence, dependency pins) |
| `environment_pip_freeze.txt` | isolated venv `~/venvs/ds4023_recvae`: Python 3.13.13, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, torch 2.15.0 |

**Code** (run with `python -B`)

| file | contents |
|---|---|
| `recvae.py` | model, like matrix, training loop, calibration |
| `recvae_eval.py` | label-free validation scoring |
| `background_select.py` | fold models, selection and calibration (background only) |
| `train_final.py` | 12 final models |
| `tests/test_recvae.py` | 10 correctness checks; log in `outputs/check_log.txt`, 10 passed |
| `run_validation.py` | the single validation run |

**Outputs, checkpoints and integrity**

| file | contents |
|---|---|
| `outputs/background_selection.json` | background out-of-fold AUC by configuration × epoch, selected epochs, primary configuration, calibration coefficients, coverage |
| `outputs/background_oof_*` | background out-of-fold scores and AUCs |
| `outputs/validation_summary.md`, `outputs/validation_results.json`, `outputs/comparisons.csv` | full results |
| `outputs/validation_per_user_seed.csv`, `outputs/validation_per_user.csv` | per-user results |
| `outputs/validation_candidate_scores.csv` | every candidate's RecVAE log π and combined score for all 12 models |
| `outputs/coverage_per_user_seed.csv` | coverage per user × seed |
| `checkpoints/` | 12 final checkpoints (weights, vocabulary, calibration, settings) and `CHECKPOINTS.sha256` |
| `logs/` | per-epoch loss curves and timings for all 72 training runs |
| `protected_paths.txt`, `hashes_before.sha256`, `hashes_after.sha256`, `hash_protected.py` | protected-file hashes, identical before and after |
| `MANIFEST.sha256` | hashes of every file in this folder |

To reproduce, run from this folder with `~/venvs/ds4023_recvae/bin/python -B`:
1. `background_select.py`
2. `train_final.py`
3. `tests/test_recvae.py`
4. `run_validation.py`

Training is deterministic on CPU with one thread, as check 08 verifies.
