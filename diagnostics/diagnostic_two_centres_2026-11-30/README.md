# Two-interest-centre diagnostic (validation only, exploratory)

**Question:** does representing each user with two preference centres improve ranking over the existing single-centroid models?

**Answer on validation:** no detectable benefit.
- **Primary:** Two-centre Learned Quadratic λ=100 − original LQ λ=100 = **−0.0047 AUC**, 95% bootstrap CI [−0.0191, +0.0095], 30 users improved / 36 worsened / 1 tied, over 67 validation users.
- **Pre-declared verdict:** "no benefit".
- These validation users have been examined repeatedly, so this is exploratory, not independent confirmation.
- Cluster centres are mathematical prototypes in feature space, not recovered "interests".

The final project, report, deck, PDF and ZIP are unchanged.

| file | content |
|---|---|
| `DESIGN.md`, `design_hash.json` | fixed design, hashed before any code ran |
| `twoc.py` | centres, nearest-centre assignment, two-centre models, B20 training rows |
| `tests/test_two_centres.py` → `outputs/check_log.txt` | correctness checks 1–9 |
| `run_validation.py` | training plus the L20 validation comparison |
| `outputs/validation_summary.md`, `validation_results.json`, `comparisons.csv` | results |
| `outputs/coefficients_B20.csv` | two-centre and stored original coefficients |
| `outputs/validation_per_user.csv`, `validation_per_user_seed.csv` | per-user AUCs (seed-averaged / per seed) |
| `outputs/cluster_diagnostics_training.csv`, `cluster_diagnostics_validation.csv` | cluster sizes, fallbacks, centre distances, assignment shares |
| `dependency_versions.txt` | versions and the exact K-means settings |
| `hashes_before.sha256`, `hashes_after.sha256`, `protected_paths.txt` | protected-file integrity (7,349 files, identical) |
| `MANIFEST.sha256` | hashes of every file in this folder |
| `DIAGNOSTIC_LOG.md` | what was run, and when |

Run with the original project next to this folder: `python -B tests/test_two_centres.py`, then `python -B run_validation.py`. Requires numpy, pandas, scikit-learn and threadpoolctl.
