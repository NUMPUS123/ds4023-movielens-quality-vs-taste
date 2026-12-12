# Archived: pairwise-ranking revision (2026-11-30) — REJECTED on validation

This folder is a **record of a revision that was tried and not adopted**. The final DS4023 project keeps the original least-squares (OLS) pipeline in `../ds4023_project_hybrid/`, which was restored from the backup after this attempt.

**Nothing here was evaluated on test users.** The revised freeze records `"accepted": false`, and the test stage of this code refuses to run because of it.

## What was tried

The Hybrid and Learned Quadratic coefficients were trained with a **user-balanced pairwise logistic loss** instead of OLS on raw ratings. Each background user's liked Query movies were paired with that user's disliked Query movies; pair losses were averaged within each user and then across users, plus λ‖θ‖². The intercept cancels and was exported as 0.

Everything else was kept identical:
- the 8 features, users, thresholds, seeds;
- histories, held-out items, cross-fitting, Support / Query;
- the scoring formulas and the evaluation.

The full design, written before any revised model was scored and including one numerical solver amendment, is in `code/docs/pairwise_revision_design.md`. Its hashes before and after the amendment are in `code/artifacts/pairwise_design_record_hash.json`.

## Result (validation users, L20, 67 users, seeds 0–2)

The acceptance rule was fixed in advance: both the selected pairwise Learned Quadratic and the selected pairwise Hybrid had to reach at least the original pipeline's full-precision validation AUC.

| Model | Pairwise (selected) | Original OLS (selected) | Difference | Rule met |
|---|---|---|---|---|
| Learned Quadratic | 0.7127793472 (λ = 0.01) | 0.7145802689 (ridge 100) | −0.0018009 | no |
| Hybrid full8 | 0.7065518764 (λ_H = 0.001) | 0.7064664141 | +0.0000855 | yes |

**Rejected.** The rule was not revised and no test evaluation was run.

Further details, all descriptive:
- **Paired over users:**
  - Learned Quadratic −0.002, 95% bootstrap CI [−0.007, +0.004], 30 users better / 32 worse;
  - Hybrid +0.000.
- **Hybrid:** the pairwise α/β = −0.186, against −0.188 for OLS. The direction, and so the ranking, is essentially the same.
- **Learned Quadratic:** the training pair AUC rises as λ falls (0.734 at λ = 0.0001, 0.729 at 0.01), while validation AUC peaks at λ = 0.01. This is consistent with over-fitting on 130 background users.
- **E2 validation** (50 matched users), pairwise vs original Learned Quadratic:
  - L10: 0.715 vs 0.710;
  - L20: 0.718 vs 0.721;
  - L40: 0.721 vs 0.723.
- **Unchanged models:** Quality, Euclidean and Popularity validation AUCs equal the original exactly (max |Δ| = 0).

## Contents

| Path | What it is |
|---|---|
| `code/` | the complete code state that produced the outputs (all `.py`, tests, `scripts/get_data.sh`) |
| `code/docs/pairwise_revision_design.md` | design record + Amendment 1 |
| `code/artifacts/coefficients_pairwise.json` | all pairwise coefficients, B10 / B20 / B40 |
| `code/artifacts/frozen_config_pairwise.json` | selection, acceptance outcome (`accepted: false`), hashes |
| `code/artifacts/coefficients.json`, `frozen_config.json` | copies of the original OLS baseline, which the validation stage reads |
| `code/reports/` | E1 / E2 validation outputs, run logs (including the first attempt that stopped during training), test log |
| `pairwise_vs_original_code.diff` | code changes against the original (7 files: 5 modified, 1 new test file, `run_tests.py`) |
| `superseded_draft/extensions/ranking_objective/DESIGN.md` | the earlier draft of a separate "ranking-objective extension", never implemented or run; see below |
| `MANIFEST.sha256` | SHA-256 of every file in this archive |

## Superseded draft

`superseded_draft/extensions/ranking_objective/DESIGN.md` was written earlier on 2026-11-30 as a team-review draft for a separate exploratory extension. It was superseded by the in-place revision design in `code/docs/pairwise_revision_design.md` before any code was written, and nothing in it was ever implemented or run.

- **How it got into the backup:** it existed when the backup `../ds4023_project_hybrid_BACKUP_original_OLS_2026-11-30/` was taken, so the backup still contains it at `extensions/ranking_objective/DESIGN.md`.
- **Move:** it was moved here from the restored final folder after the restore. SHA-256 `d410977e03ab46b11a8b4336acf6bda0fe3a86f1829c90d4d22328aa49fea68e`, unchanged by the move.
- **No dangling links:** no other file in the final folder referred to it.

## Reproduce (optional)

```bash
cd code
bash scripts/get_data.sh                     # MovieLens ml-latest-small into data/
python run_tests.py                          # 58 tests (45 original + 13 pairwise); 58 passed on 2026-11-30
python experiment_e1.py --stage validation   # retrains if coefficients_pairwise.json is removed; overwrites the outputs and freeze here
```

The test stage (`--stage test`) refuses, because the revision was not accepted.
