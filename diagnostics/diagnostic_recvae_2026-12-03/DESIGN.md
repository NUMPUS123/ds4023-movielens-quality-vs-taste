# Design: RecVAE with Quality fallback on L20 validation users (exploratory, model-change experiment)

## 0. Sequence and status

1. This file was written before any RecVAE code was run. Its sha256 is stored in `design_hash.json`, and every later script asserts that hash.
2. Protected project files were hashed before training (`hashes_before.sha256`, 7,440 files) and are re-hashed after the run (`hashes_after.sha256`).
3. Background-only phase: fold models, then epoch and configuration selection, then fallback calibration, then the final models. No validation or test user is touched in this phase.
4. Correctness checks (§10) are run before any validation AUC is computed.
5. Validation L20 scoring: once, for exactly the 4 configurations × 3 training seeds fixed here. Test users are never scored and E2 is never run.
6. Any deviation from this file is recorded in `DIAGNOSTIC_LOG.md`. Nothing here is changed after results are seen.

**Status:**
- This is an authorised model-change experiment. It does not replace the final project.
- The original LQ pipeline, the LQ + ItemKNN score fusion, and every existing result and deliverable are left unchanged.
- The 67 L20 validation users have been examined repeatedly by earlier selections and diagnostics. Every comparison here is exploratory and selection-biased.

## 1. Question

Does a RecVAE collaborative model, trained only on background users' likes and folded in with a validation user's permitted L20 liked history, rank that user's held-out candidates better than the existing methods? The evaluation question is unchanged: within-user ROC AUC, liked (≥ 4.0) vs low-rated (≤ 2.0) held-out candidates. The existing methods are:
- **primary comparator:** the frozen LQ + ItemKNN score fusion (α_score = 0.5);
- the frozen original LQ λ=100;
- Quality.

## 2. Reused unchanged (read-only; `python -B`, `sys.dont_write_bytecode = True`)

- **Original code:** `../ds4023_project_hybrid` (data loading, `make_split`, `DataConfig`, `background_training`, `evaluate`, `official_models`). Nothing in it is edited.
- **Evaluation setup:**
  - background / validation / test partition (`partition_seed` 2026: 324 background users, 86 validation users, 200 test users), evaluation seeds 0, 1, 2;
  - the 67 validation users eligible at L20;
  - history `u.history(20)`, candidates `u.test_movie_ids`, labels `u.test_labels` (labels are used only inside `roc_auc`);
  - `evaluate.roc_auc` (Mann-Whitney, ties count 0.5), `evaluate.user_level`, `evaluate.summarize` and `evaluate.paired_user_comparison` (evaluation seeds averaged within user; 10,000 user-bootstrap resamples, seed 0).
- **Background supervision rows** (for background-only selection and calibration only): `background_training.build_supervision(budget=20)`.
  - Folds use `fold_seed` 2027; Support/Query uses `support_seed` 2028.
  - Support = 20 liked movies. Query = the remaining liked movies plus all explicit low-rated movies.
  - This gives 130 background users and 12,517 Query rows. The column `q` is the movie's out-of-fold `mean_rating` feature.
- **Frozen baseline results** (full-precision saved files; no baseline is retrained or retuned):
  - Quality, original LQ λ=100 and Blend α=0.5 per user × seed AUCs: `../diagnostic_itemknn_cf_2026-11-30/outputs/validation_per_user_seed.csv`;
  - means in `…/validation_results.json`:

    | model | saved mean AUC |
    |---|---|
    | Quality | 0.6869521981428919 |
    | LQ | 0.7145802688566542 (frozen selection value 0.7145802688566543) |
    | fusion | 0.7210831725819501 |

## 3. Model: faithful RecVAE components

The reference is the authors' implementation `ilya-shenbin/RecVAE`, `master` commit `05fdd528` (Apache-2.0), consistent with the paper (arXiv:1912.11160). See `reference/SOURCE.md`. `recvae.py` re-implements `model.py` and the training loop of `run.py`. The following are kept as in that code:

- **Input:** a binary vector x_u over the item vocabulary (§5).
  - x_ui = 1 iff the user rated movie i ≥ 4.0 (the project's `pos_threshold`), otherwise 0.
  - A 0 means "no observed like". It covers unrated, neutral (2.5–3.5) and low-rated movies alike, and it is **not** an explicit dislike.
- **Encoder** (inference network):
  - x / ‖x‖₂, then dropout (rate p);
  - five densely connected layers h₁ = LN(swish(W₁x)), h_k = LN(swish(W_k h_{k−1} + Σ_{j<k} h_j)) for k = 2…5, with swish(a) = a·σ(a) and LayerNorm eps = 0.1;
  - linear heads give μ and log σ² (diagonal Gaussian q_φ(z|x)).
- **Decoder:** a linear layer with bias, logits = W z + b. π(z) = softmax(logits) over the vocabulary.
- **Composite prior:** p(z) = 3/20·N(0, I) + 3/4·q_{φ_old}(z|x) + 1/10·N(0, e^{10} I).
  - q_{φ_old} is a frozen copy of the encoder (`encoder_old`), applied to the clean input with dropout 0.
  - As in `master`, `encoder_old` starts from its own random initialisation and is overwritten with the current encoder weights after every encoder phase.
- **Objective** (one reparameterised sample z = μ + σ ⊙ ε per user in the batch): loss = −( mean_u Σ_i x_ui log π_ui(z) − mean_u β_u Σ_d [log q_φ(z_d | x̃) − log p(z_d)] ), with β_u = γ·|x_u| (γ·number of the user's likes).
  - **How unobserved entries are treated (multinomial likelihood):** only observed likes add a positive term. Unobserved items are never labelled as negatives. They are pushed down only indirectly, because the softmax shares one unit of probability mass over the whole vocabulary.
  - Background users' explicit low ratings therefore enter training only as "no like". This differs from LQ, which regresses on the rating values.
- **Alternating training** (one "epoch" as in `run.py`):
  1. three shuffled passes over the training users update the encoder only, with input dropout 0.5;
  2. `encoder_old` ← encoder;
  3. one shuffled pass updates the decoder only, with dropout 0 and z sampled from q_φ(z|x).
- **Optimiser:** separate Adam optimisers for the encoder and the decoder, lr 5·10⁻⁴, default betas, no weight decay.
- **Inference (deterministic):** eval mode with no dropout. z = posterior mean μ(x). The RecVAE score of item i is s_i = log_softmax(W μ + b)_i, which is a monotone transform of the logit within a user.

## 4. Project-specific adaptations (departures from the authors' setup) and reasons

| # | Departure | Reason |
|---|---|---|
| D1 | Small networks: hidden 128 or 64, latent 32 or 16 (§6), instead of 600 / 200. | Only 317 training users, 3,674 items and 16.9k likes. The default sizes would give ~2.4M encoder input weights. Sizes were chosen from these dimensions before any validation result. |
| D2 | Batch size 64 instead of 500. | 500 is larger than the 317 training users. With 500, a pass would be a single full batch and there would be only 4 updates per epoch. |
| D3 | Epoch count chosen from a fixed checkpoint grid {25, 50, 100, 200, 400} by **background out-of-fold** AUC (§7). The authors' best-validation-NDCG checkpoint is not used. | Selecting checkpoints on the evaluation validation users would be an unrestricted search on the repeatedly examined users. |
| D4 | Evaluation is within-user AUC over the held-out candidate set (liked vs low-rated), not Recall/NDCG over the full catalogue, and the history is not masked. | This is the project's evaluation question. Candidates never overlap the history. |
| D5 | Fold-in uses only the L20 liked history (20 movies). The paper used 80% of a held-out user's interactions. | This is the project's permitted history for evaluated users. |
| D6 | Unsupported candidates and empty histories use a background-calibrated Quality fallback (§8). | RecVAE cannot score items outside its vocabulary. The resulting system is reported as **"RecVAE with Quality fallback"**. |
| D7 | Training users are background users with ≥ 5 likes (the authors' `min_items_per_user` default), with no item filter (the authors' `min_users_per_item` = 0). | Faithful to the authors' preprocessing. A user with 0 likes cannot be L2-normalised. |
| D8 | CPU, float32, one thread per process, `torch.use_deterministic_algorithms(True)`, and explicit torch / numpy seeds per run. The authors used one fixed seed 1337 on a GPU. | Reproducibility. The training seeds are 1, 2, 3 (§6). |
| D9 | No ImplicitSLIM, no pretraining, no annealing. | These are not part of RecVAE as published. ImplicitSLIM is an optional extension in `master`. |

**Difference from the original regression training:** LQ and Hybrid learn global coefficients by regressing background users' Query ratings on Support-based features, with cross-fitting.
- RecVAE instead learns from the whole background like-matrix by denoising reconstruction. It has no Support/Query split and uses no rating values in training.
- The B20 Support/Query rows are used here only for background-only epoch and configuration selection and for fallback calibration (§7). They are never used as training targets.
- RecVAE has no rating-derived movie features, so the original cross-fitting of movie features is not copied into it. Only the Quality fallback uses the existing out-of-fold `q` feature.

## 5. Item vocabulary and coverage

- **Vocabulary V of a model:** the movies liked (≥ 4.0) by at least one of that model's training users. It is sorted by movieId, and the movieId ↔ column map is stored with each checkpoint.
- **Final models:** V = likes of the 317 background users with ≥ 5 likes (3,674 movies).
- **Fold models:** likes of the training users outside fold f.
- **History handling:** history movies outside V are dropped from the input vector, since they cannot be represented. If no history movie is in V, the user × seed is an **empty history**, and all of its candidates use the Quality fallback.
- **Candidate handling:** every original candidate is kept. A candidate in V is **supported** and gets a RecVAE score. A candidate outside V is **unsupported** and gets the calibrated Quality fallback (§8).
- **Reported:**
  - share of history movies in V;
  - number of empty histories;
  - share of candidates supported, overall and by label (descriptive only);
  - share of candidate scores that come from the fallback.

## 6. Configuration budget (fixed; at most 4 configurations × 3 training seeds)

| config | hidden | latent | γ |
|---|---|---|---|
| A | 128 | 32 | 0.005 |
| B | 128 | 32 | 0.01 |
| C | 64 | 16 | 0.005 |
| D | 64 | 16 | 0.01 |

- **Fixed for all configurations:**
  - input dropout 0.5 in the encoder phase;
  - LayerNorm eps 0.1;
  - lr 5·10⁻⁴, batch size 64;
  - 3 encoder passes and 1 decoder pass per epoch;
  - mixture weights 3/20, 3/4, 1/10, and log σ² = 10 for the wide component.
- **γ values:** 0.005 is the authors' MovieLens-20M value. 0.01 is their largest published value, giving stronger KL regularisation, which is plausible for a much smaller dataset. Users have 52.6 likes on average, so β is about 0.26 or 0.53.
- **Training seeds:** s ∈ {1, 2, 3}.
  - Fold model (config, s, fold f): `torch.manual_seed(1000·s + f)`, with a numpy shuffle generator `default_rng(1000·s + f)`.
  - Final model (config, s): seed 1000·s + 99.
- No other size, γ, dropout, learning rate, batch size, epoch grid, prior or seed is tried after results are seen.

## 7. Background-only selection and calibration (no validation or test user involved)

For each configuration, training seed s and background fold f (0–4):

1. Train on the training users outside fold f (background users with ≥ 5 likes) for 400 epochs.
2. At epochs 25, 50, 100, 200 and 400, score the B20 Query rows of the fold-f users. The input is the user's Support (20 liked movies) restricted to the fold vocabulary V_f, and the score is s = log π of the Query movie under the posterior mean.

**Calibration (per configuration, s and checkpoint e, pooled over the 5 folds' out-of-fold rows):**
- **supported rows** (Query movie in V_f and Support ∩ V_f non-empty): logistic regression label ~ a₀ + a₁·s;
- **unsupported rows** (all other rows): logistic regression label ~ b₀ + b₁·q, where q is the row's out-of-fold `mean_rating` feature (`rows.q`, the same convention the Quality model uses);
- **fitting:** unpenalised maximum likelihood by Newton–Raphson on the standardised feature (at most 100 iterations, stop when the step is < 1e-12), then converted back to the raw scale;
- **combined score:** the linear predictor (log-odds), a₀ + a₁·s for supported rows and b₀ + b₁·q for unsupported rows;
- **flags:** a fitted slope ≤ 0, or non-convergence, is flagged and reported. It is not altered.

**Background OOF AUC:** roc_auc per (user, configuration, s, e) on the combined score. Average over the 3 training seeds within each user, then over the 130 users.
- **Epoch selection (per configuration):** e*_config = the checkpoint with the highest background OOF mean. Ties go to the smaller epoch.
- **Primary configuration:** the configuration with the highest background OOF mean at its e*. Ties go to the earlier configuration in A, B, C, D. It is fixed before validation scoring.
- **Caveat:** the calibration has 4 parameters and is fitted in-sample on the same 12,517 OOF rows used for selection, so the OOF means are slightly optimistic. They are used only to rank checkpoints and configurations.

**Calibration used for validation:** the coefficients (a₀, a₁, b₀, b₁) of each (configuration, s) at e*_config.
- They are written to `outputs/background_selection.json`, and that file's sha256 is logged before validation scoring.
- Distribution shift: fold vocabularies are slightly smaller than the final one, so the share of unsupported rows in calibration is somewhat higher than at validation. This is accepted and reported.

## 8. Final models and validation scoring

- **Final model (configuration, s):** trained from scratch on all background users with ≥ 5 likes for exactly e*_config epochs, with seed 1000·s + 99. Saved to `checkpoints/` with the vocabulary, the configuration, the calibration and a training log (loss terms per epoch, wall time, trainable parameter count).
- **Validation user u, evaluation seed t:** history h = `u.history(20)`, candidates c = `u.test_movie_ids`.
  - If h ∩ V is empty: score = b₀ + b₁·q_c for every candidate. Within the user this is ordered exactly like Quality.
  - Otherwise: supported candidates get a₀ + a₁·s_c, and unsupported candidates get b₀ + b₁·q_c.
  - q_c is the official Quality score (`make_official_model("mean_rating")`, all-background statistics), as in the Quality baseline.
- **Labels:** labels never enter scoring. They are used only in `roc_auc`.
- **System name:** the result is reported as "RecVAE with Quality fallback (configuration X)".
- **Not done:** no ensembling with LQ or with the fusion in this experiment.

## 9. Reported (validation L20 only, exploratory)

**For each configuration:**
- **Per training seed s:**
  - mean AUC (evaluation seeds averaged within user, then users);
  - comparisons versus each baseline.
- **Main:** per user, the average over evaluation seeds and training seeds, then the mean over users.
- **Paired differences** versus the fusion (primary comparator), the original LQ and Quality:
  - 95% user-bootstrap interval (10,000 resamples, seed 0, `paired_user_comparison`);
  - improved / worsened / tied user counts.
- **Training-seed variability:** SD of the 3 seed-level means, and the mean within-user SD across training seeds.
- **Coverage** (§5), the share of fallback scores, e*, the background OOF means, calibration coefficients, training time and trainable parameter count.

**Descriptive secondary diagnostic:** AUC on supported candidates only (user × seeds with ≥ 1 liked and ≥ 1 low-rated supported candidate), for RecVAE and for the fusion on the same subset. This is not a replacement for the main metric.

**Primary comparison:** the background-selected configuration (averaged over training seeds) minus the fusion.
- Configuration that is best on validation: reported but labelled selection-biased.
- **Caveats stated with every result:** the intervals are descriptive, they do not account for repeated model selection on these users, and multiple comparisons are uncorrected.

**Descriptive verdict on the primary difference Δ** (practical thresholds, not statistical proof):
- Δ ≤ 0: "RecVAE does not beat the existing fusion on validation; retain the current method";
- 0 < Δ < 0.005: "small exploratory difference; not sufficient to replace the fusion";
- Δ ≥ 0.005: "potentially useful exploratory gain requiring a fresh, frozen confirmation". In this case the next step is proposed as a frozen evaluation and is not run.

## 10. Correctness checks (before the validation comparison; logged to `outputs/check_log.txt`)

1. **Training users:** the training users of every model are background users only. Fold models exclude their fold's users.
2. **Ratings of other users never enter:** permuting all validation and test users' ratings leaves the training matrix and the vocabulary bit-identical.
3. **Model inputs:** an evaluated user's input vector equals the indicator of h ∩ V exactly. Held-out (candidate) movies never enter it, and adding a candidate to the history changes the input.
4. **Labels:** flipping held-out labels, or changing held-out rating values, leaves predictions bit-identical.
5. **ID mappings:** movieId ↔ column maps are sorted, bijective and stable across rebuilds, and they are the ones stored in the checkpoints. Training-matrix entries match the like set exactly.
6. **Candidate alignment:** candidate order, user set, seeds and labels match the original evaluator and the per-user × seed rows of the saved ItemKNN results.
7. **Finite and deterministic:** predictions are finite. The fallback is deterministic, and an empty history reproduces the Quality ordering (identical AUC).
8. **Fixed checkpoint:** repeated inference is bit-identical, and eval mode uses μ (no sampling, no dropout). Retraining one small run twice with the same seed gives bit-identical weights.
9. **Loss and masking:**
   - the loss terms equal an independent float64 re-computation of the formulas in §3 (multinomial log-likelihood, Gaussian log-densities, composite-prior log-mixture, β = γ|x|);
   - dropout is applied only in the encoder phase;
   - the prior uses the clean input with dropout 0;
   - only the intended parameter group changes in each phase;
   - `encoder_old` equals the encoder after each encoder phase.
10. **Baselines:** Quality and original LQ λ=100 per-user × seed AUCs are recomputed with the original code, and the fusion AUCs are recomputed from the verified export (`../diagnostic_rank_fusion_2026-11-30/outputs/validation_candidate_scores.npz`). All reproduce the saved values within an absolute tolerance of 1e-12.
11. **Integrity:** protected files are unchanged (`hashes_after.sha256` equals `hashes_before.sha256`), and no `__pycache__` is written in the project.

## 11. Stop rule

After the validation results are reported, the work stops:
- no test users, no E2;
- no ensembling with LQ;
- no replacement of the official model;
- no edits to the report, slides or final ZIP;
- no further architectures or settings, whatever the result.
