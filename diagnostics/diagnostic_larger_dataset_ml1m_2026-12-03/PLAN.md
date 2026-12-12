# Plan: quick larger-dataset check on MovieLens-1M (2026-12-03). Written before any run; settings fixed.

**Data:** `ml-1m.zip` (5,917,549 bytes, sha256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`), downloaded from files.grouplens.org with the user's approval. 6,040 users, ratings 1–5 in whole stars.

## Part A: RecVAE with the paper's protocol on ML-1M (implementation plausibility check)

**Preprocessing** (the authors' `preprocessing.py` logic):
- keep ratings > 3.5; keep users with ≥ 5 such likes;
- permutation seed 98765, with 600 validation and 600 test held-out users;
- vocabulary = items liked by training users;
- fold-in 80% / held-out 20% per held-out user, seed 98765.

**Model:** `../diagnostic_recvae_2026-12-03/recvae.py` with the authors' defaults:
- hidden 600, latent 200, γ 0.005, batch 500, lr 5e-4, 50 epochs, seed 1337, CPU;
- 3 encoder passes and 1 decoder pass per epoch;
- the epoch with the best validation NDCG@100 is kept, as in `run.py`.

**Metrics:** NDCG@100, Recall@20 and Recall@50, with fold-in items excluded from the ranking. Users with no held-out item are excluded.

**Baselines on the same split:**
- popularity (training like counts);
- EASE, with λ chosen on validation NDCG@100 from {100, 200, 500, 1000, 2000}.

**What this can and cannot show:**
- The paper reports no ML-1M numbers, so this is a plausibility check only.
- On ML-20M the paper reports RecVAE 0.442 NDCG@100 against EASE 0.420.
- The question is whether this implementation is clearly above popularity and roughly on par with or above EASE.

## Part B: the project's method and evaluation on ML-1M (more background users)

**Unchanged project pipeline:**
- `data.make_split` with the default `DataConfig` (partition seed 2026, labels ≥ 4 liked / ≤ 2 low, L20), evaluation seeds 0–2;
- `train_official` on background users (folds 2027, Support/Query 2028, B20).

**Data adapter only:** the `.dat` files are read into the project's column format, and the genre "Children's" is renamed to "Children" so that the project's genre groups match. `data.clean` is then applied as usual.

**All settings frozen from the ml-latest-small work; nothing is re-selected on ML-1M validation:**
- Quality;
- original LQ (full8, λ = 100);
- ItemKNN (k 50, shrinkage 10), with the ratio recalibrated on ML-1M background out-of-fold rows exactly as before;
- fusion α = 0.5;
- RecVAE configuration D (hidden 64, latent 16, γ 0.01), with its epoch chosen from {25, 50, 100, 200, 400} by background out-of-fold AUC and the Quality fallback calibrated on background rows, as in the frozen design;
- 3 training seeds.

**Evaluated:** ML-1M validation users at L20 only, with the same metrics and paired bootstrap as before. ML-1M test users are not scored, so they stay available for a future confirmation.

**Caveat:** these ML-1M validation users are fresh, since no earlier selection used them. Results are still not comparable in absolute terms to the ml-latest-small numbers, because the dataset and era differ.
