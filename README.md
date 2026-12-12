# When Does Personalized Preference Help Beyond Global Movie Quality?

**DS4023 Machine Learning Course Project (Autumn 2026, BNU-HKBU)**  
Authors: Ruichen Peng (2430026166), Muze Du (2430026039), Haoran Cheng (2430026028), Meihao Pan (2430026161)

---

## Overview

This repository contains the complete, reproducible implementation for our leakage-safe empirical study of limited-feedback movie ranking on MovieLens (`ml-latest-small` and exploratory replication on `MovieLens-1M`).

### Summary of Main Frozen Test Results (`ml-latest-small`)
- **E1 (L20, 173 test users, seeds 0–2):**
  - Global Quality baseline: **0.749** mean user-level ROC-AUC
  - Pure Euclidean distance: **0.664** (`−0.085`, 95% CI `[−0.107, −0.061]`)
  - Single-weight Hybrid (`full8+q`): **0.754** (`+0.006 [−0.001, +0.013]`; `content6+q` = `0.749`)
  - **Learned Quadratic (`full8+q`, ridge λ = 100):** **0.764** (**`+0.015 [+0.006, +0.024]`** over Quality; `+0.009 [+0.004, +0.015]` over Hybrid)
- **E2 (L10 / L20 / L40, 122 matched test users, identical held-out movies):**
  - Pure Euclidean improves `+0.012 [+0.004, +0.019]` from L10 to L40, while quality-anchored models remain flat (`−0.002` Hybrid, `+0.002` LQ).
- **Exploratory Extensions (`code/extensions/fine_genre/` & `diagnostics/`):**
  - 18 fine-grained genres lift LQ by `+0.0069 [+0.0021, +0.0118]` (to `+0.022` over Quality), leave Hybrid unchanged, and slightly harm unweighted Euclidean (`−0.0050`).
  - Post-hoc diagnostics (`diagnostics/POST_PPT_ATTEMPTS_SUMMARY.md`) cover pairwise loss, user-balanced OLS, two K-means centres, rank fusion, Wikipedia MiniLM synopsis similarity, ItemKNN fusion, verified RecVAE, fresh-user ML-1M replication (993 unseen users), and neutral-rating (2.5–3.5 star) preference profiles.

---

## Repository Structure

```text
.
├── code/                                   # Frozen confirmatory pipeline (E1, E2) + fine-genre extension
│   ├── data.py                             # Schema checks, 8D background-only features, disjoint user splits
│   ├── background_training.py              # 5-fold user-level cross-fitting & disjoint Support/Query splits
│   ├── training.py                         # Closed-form Ridge & Frisch-Waugh-Lovell + Lawson-Hanson NNLS
│   ├── official_models.py                  # Unified interface for all 7 official model variants
│   ├── experiment_e1.py / experiment_e2.py # Run-once guarded frozen test evaluation & --reproduce mode
│   ├── artifacts/                          # Frozen SHA-256 configs & trained coefficients.json
│   ├── reports/                            # Frozen E1/E2 tables, per-user CSVs, figures, logs
│   ├── extensions/fine_genre/              # 23D fine-grained genre exploratory extension (12 tests)
│   └── tests/                              # 45 core unit tests
└── diagnostics/                            # 10 post-PPT exploratory diagnostics + summary report
    ├── POST_PPT_ATTEMPTS_SUMMARY.md
    ├── diagnostic_larger_dataset_ml1m_2026-12-03/
    ├── diagnostic_recvae_2026-12-03/
    ├── diagnostic_richer_preferences_2026-12-03/
    ├── diagnostic_itemknn_cf_2026-11-30/
    └── ...
```

---

## Dataset & License Notice

MovieLens datasets (Harper & Konstan, 2015) are publicly available from GroupLens Research:
https://grouplens.org/datasets/movielens/

Per the GroupLens redistribution license, raw dataset files (`ml-latest-small`, `ml-1m`) are **not** included in this repository. Download `ml-latest-small` automatically with:

```bash
cd code
bash scripts/get_data.sh
```

---

## Reproducing Tests & Verifying Frozen Results

```bash
cd code
pip install -r requirements.txt
bash scripts/get_data.sh

# Run all 45 core unit tests + 12 fine-genre extension tests
python run_tests.py
python extensions/fine_genre/run_tests.py

# Verify frozen test results bit-for-bit without altering locked artifacts
python experiment_e1.py --stage test --reproduce
python experiment_e2.py --stage test --reproduce
```
