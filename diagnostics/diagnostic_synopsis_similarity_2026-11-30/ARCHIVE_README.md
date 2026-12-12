# ARCHIVED — synopsis-similarity diagnostic (2026-11-30)

**Status: no detectable validation improvement.** Archived on 2026-11-30 and not adopted. The final project (`../ds4023_project_hybrid`, `DS4023_project_final/`, report, deck, PDF and ZIP) is unchanged.

## What was tested

- **The model:** one feature, η·sim(u,i), was added to the original Learned Quadratic model.
  - sim is the cosine between a user's content profile and the candidate movie's synopsis embedding.
  - The profile is the normalised mean of the user's Support/history synopsis embeddings.
  - Coefficients were trained jointly by ridge regression on the original B20 background Query rows.
- **The evaluation:** L20, the 67 validation users, seeds 0–2. The design was fixed and hashed before training (`DESIGN.md`, sha256 `d021f6c6…`).

## Result (validation only, exploratory)

| comparison | AUC difference | 95% bootstrap CI | better / worse / tied |
|---|---|---|---|
| **Primary:** augmented λ=100 − original λ=100 | −0.00017 | [−0.0010, +0.0006] | 20 / 30 / 17 |
| Secondary (optimistic: λ=10 chosen on the same users) | +0.00011 | [−0.0021, +0.0025] | 24 / 35 / 8 |

- **Pre-declared verdict:** "not supported" (`DESIGN.md` §6).
- **Other results:** every same-λ difference has a CI that includes 0. η was positive at every λ (0.026–0.137).
- **Full results:** `outputs/validation_summary.md` and `outputs/validation_results.json`.

## Scope of the conclusion

This result applies only to the specific representation and model tested here:
- the synopsis source is English Wikipedia plot sections, matched through Wikidata IMDb IDs;
- the encoder is `all-MiniLM-L6-v2` at revision `1110a243…`, with 254-token windows, 64-token overlap and mean pooling;
- the user profile is the mean of the user's history embeddings;
- the similarity is a single cosine feature with one global linear weight, added to this Learned Quadratic model;
- the setting is B20 training, L20 evaluation and these validation users.

It is **not** evidence that movie content, plot text or text embeddings cannot help preference prediction in general. Other untested options might, for example:
- other text sources or encoders;
- several interest centres per user;
- similarity weights that depend on the user or genre;
- interaction with the eight existing features;
- other budgets.

Testing any of these would be a new experiment with its own pre-declared design. It must not be presented as further tuning of this one.

## Known data issue — must be corrected before any reuse

`KNOWN_DATA_ISSUES.md` records one confirmed matching error: the *Saw* short film (2003) received the plot of the 2004 feature. In this run it affected 1 of 12,517 training rows and no validation history or held-out movie.

It stayed in this run only because the design was frozen before the error was found. **That is not a reason to keep it.** `synopsis/full/synopses.csv` and `embeddings/` are preserved here as the exact record of what was run. Any future experiment must not use them as they are: it must first correct the error and save the result as a new, versioned dataset, as `KNOWN_DATA_ISSUES.md` describes.

## What is preserved

| item | where |
|---|---|
| Design record and its hash | `DESIGN.md`, `design_hash.json` |
| Decisions, incidents, retries, interruptions | `DIAGNOSTIC_LOG.md` |
| Sample audit (before full collection) | `STATUS.md`, `audit/`, `synopsis/audit_sample/` |
| Full synopses with per-row provenance (page URL, revision permalink, timestamps, licence) | `synopsis/full/synopses.csv`, `synopsis/full/fetch_meta.json`, `synopsis/full/raw/` (6,659 cached API responses) |
| Encoder provenance and embeddings | `embeddings/provenance.json`, `embeddings/movie_embeddings.npz`, `encoder_revision_check.txt`, `dependency_versions.txt` |
| Coverage, matching checks, correctness checks, validation results | `outputs/` |
| Code | `fetch_wikipedia.py`, `embed.py`, `synfeat.py`, `coverage_report.py`, `checks.py`, `run_validation.py`, `tests/` |
| Integrity | `hashes_before.sha256` and `hashes_after.sha256` (426 protected files, identical), `MANIFEST.sha256` (this folder) |

## Licences and attribution

- **Synopsis text:** the text in `synopsis/` comes from English Wikipedia, by Wikipedia contributors, under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Each row records its article URL and the revision permalink. Any copy shared outside this folder must keep that attribution and licence.
- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0.
- **MovieLens:** under its README terms.

## Reproduction notes

- **Encoder cache:** the encoder weights were cached in a temporary scratch folder that may be cleared. `embed.py` downloads the same pinned revision again; set `SYNOPSIS_HF_CACHE` to choose the location.
- **Wikimedia contact:** the fetcher needs `WIKIMEDIA_CONTACT` set in the environment. The contact is not stored in any file.

**Not done, by instruction:** no test-user evaluation, no E2, no further tuning.
