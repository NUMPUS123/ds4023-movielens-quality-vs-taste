# Maintenance revision — 2026-11-24

PCA models, their registry entries, the PCA-dependent Triple hybrid, and their E1/E2 rows have been removed at the user's request. This is a post-study maintenance revision, not a new validation selection or a new experimental claim. The Part 1 data pipeline, official coefficient trainer, coefficient artifact, selected configuration and retained scoring formulas are unchanged.

The original freeze is preserved byte-for-byte in artifacts/original_frozen_config.json. frozen_config.json records its checksum, the explicit maintenance reason, and revised core-code hashes. The run-once guards remain enabled. Reproduction checks compare against the retained rows of the original results. Original results remain available in the user's source ZIP.

Historical scripts depending on removed models were retired rather than reinterpreting their experiments:

- pca7_vs_euclid.py
- fit_triple.py
- diagnostics_member2.py
- per_user_supervised.py
- neg_count_analysis.py
- reproduce_models.py
- compare_50users.py
- per_user_distribution.py
- reports/exploration_summary_2026-11-18.md
- reports/member2_diagnostics.csv
- reports/member2_diagnostics.json
- reports/member2_diagnostics.md

Current Part 1 and model documentation replaces outdated historical descriptions. Result tables retain the remaining models; figures are regenerated. See reports/test_log.txt and reports/revision_verification.json for validation evidence.

## Verification completed

- 45 tests passed, 0 failed.
- E1 and E2 test reproduction passed; all retained per-user AUC values match the source archive (maximum absolute difference 0).
- Validation results also reproduce: maximum difference 1.11e-16 for E1 and 0 for E2.
- Part 1 data code, the official trainer and coefficient artifact are byte-for-byte unchanged. Retained model class ASTs are identical.
- Active Python sources contain no references to the removed models. Figures were regenerated and visually checked.
- MovieLens data was downloaded for verification and is not redistributed in this ZIP, consistent with the original package.
