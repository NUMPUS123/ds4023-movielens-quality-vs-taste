# Diagnostic log — synopsis-similarity experiment

Times are local (Asia/Shanghai), 2026-11-30. **No design change was made at any point.** `DESIGN.md` is unchanged since it was hashed (`d021f6c6…`, `design_hash.json`).

## Before the design record

- **Protected files:** 426 hashed (`hashes_before.sha256`).
- **Source check:**
  - TMDB was rejected, because its API terms prohibit using TMDB content to train ML systems.
  - English Wikipedia plot sections (CC BY-SA 4.0) were chosen.
- **Wikimedia User-Agent contact:** supplied by the user and passed only through the `WIKIMEDIA_CONTACT` environment variable. It is not stored in any file; this was checked by search.
- **Sample audit:** 200 random needed movies (seed 2030) plus the duplicate pair. 93.5% coverage on the random 200. Details in `STATUS.md` and `synopsis/audit_sample/`.

## Fetcher changes (code, not design)

1. **Before the full run:** each row's `retrieved_at_utc` is now the time its article response was actually fetched (stored with the cached response), instead of the time the CSV row was written. The sample audit used the older rule; its rows were written seconds after each fetch.
2. **Retry widened after attempt 1 failed:**
   - **What failed:** full collection attempt 1 stopped with `http.client.RemoteDisconnected` after 93 cached responses. A dropped connection is not a `urllib.error.URLError`, so the retry rule did not catch it.
   - **Change:** the same retry/backoff (up to 5 tries, 5·k s) now also covers `http.client.HTTPException`, `ConnectionError` and `TimeoutError`.
   - **Records:** the log of attempt 1 is `synopsis/full/fetch_log_attempt1_connection_dropped.txt`.
   - **Effect:** attempt 2 resumed from the response cache, so nothing was refetched and the cached responses are reused unchanged.

## Encoder download incident

- **What happened:** the smoke test (`tests/test_embed_and_rows_smoke.py`) called `embed.load_encoder()`, whose `snapshot_download` had no file filter. It downloaded the **whole model repository at the pinned revision**: 30 files, **964 MB**, including ONNX, OpenVINO, TensorFlow, Rust and duplicate PyTorch weights. The approved scope was the roughly 92 MB of files the PyTorch encoder needs.
- **Where:** everything went into the scratch cache (`…/scratchpad/hf_cache`). Nothing was written to the project folders. The only trace outside the scratch folder is about 364 KB of Hugging Face transfer logs in `~/.cache/huggingface/xet/logs`, which were left in place.
- **Effect on results:** none. The smoke test embedded only 25 audit-sample synopses with `model.safetensors`, and those vectors were not saved. No production embedding existed yet.
- **Fix:**
  - the snapshot entries of the extra formats were deleted, and then the 39 orphaned blobs (839 MB);
  - the cache is back to 87 MB with the 12 needed files;
  - `load_encoder` now passes `allow_patterns=MODEL_FILES` (`*.json`, `*.txt`, `model.safetensors`, `1_Pooling/*`), the same files as the original approved download;
  - after the fix the encoder loaded from the filtered cache without any new download.
- **Also changed:** the deprecated `torch_dtype=` argument was renamed `dtype=`, with the same float32 value. There is no numerical change.

## Checks so far

- **Offline fetcher tests:** 4 of 4 passed (`tests/test_fetch_offline_log.txt`).
- **Smoke test** (`tests/test_embed_and_rows_smoke_log.txt`):
  - single-window pooling equals `SentenceTransformer.encode`, cosine 1.0000000 on 3 texts;
  - re-embedding is deterministic, and vectors have unit norm;
  - training-row construction works: 12,517 rows, 130 users, finite coefficients.
  - No user was scored.
- **Dependency versions:** `dependency_versions.txt`.

## Collection interruption (attempt 2)

- Attempt 2 stopped at 15:18:48 with 2,145 cached responses and no error in its log (`synopsis/full/fetch_log_attempt2_session_ended.txt`); the background process ended with the previous Claude session.
- Attempt 3 was started at about 15:46. It resumes from the response cache, so nothing is refetched. The code and design are unchanged.

## Full collection completed (attempt 3)

- **Finished:** 18:10, exit 0. There are 6,659 cached responses and 6,742 movies in `synopsis/full/synopses.csv` (log in `synopsis/full/fetch_log.txt`, metadata in `fetch_meta.json`).
- **Status counts:**
  - ok 6,398 (94.9%);
  - no_plot_section 216;
  - no_enwiki_article 86;
  - no_wikidata_item 39;
  - ambiguous_multiple_articles 3.
- **Contact:** a search of the diagnostic folder finds no copy of it.
- **Coverage and matching report:** `outputs/coverage_report.md`.
- **Known matching anomaly, recorded and not corrected:**
  - **What:** movieId 148671, *Saw* (2003), the short film (Wikidata Q612036). Its English Wikipedia sitelink "Saw (2003 film)" is a redirect to the section "Funding and short film" of "Saw (film)", the 2004 feature. So it receives the feature's plot text, the same as movieId 8957.
  - **Why it stays:** the frozen design has no redirect rule, and the design is not changed after the fact.
- **Before training:**
  - protected files: 426 of 426 unchanged (`cmp` against `hashes_before.sha256`);
  - `DESIGN.md` sha256 = `d021f6c6…` (matches `design_hash.json`);
  - encoder weights sha256 `53aa5117…` equal the pinned revision's LFS hash.
- **Embedding:** ran with `HF_HUB_OFFLINE=1`, so nothing could be downloaded.

## Embedding, checks and L20 validation

- **Embedding:** `embed.py`, 18:11–18:15, offline. 6,398 movies embedded; median 781 tokens and 4 windows per movie, max 4,000 tokens and 21 windows. Provenance is in `embeddings/provenance.json` (embeddings sha256 `2ce6d196…`).
- **Correctness checks:** 7 of 7 passed (`outputs/check_log.txt`).
- **L20 validation:** `run_validation.py`, 18:16. Results are in `outputs/validation_summary.md` and `validation_results.json`.
  - Only the 67 validation users were scored, at seeds 0–2 (1,809 rows, all role = validation).
  - The baseline reproduced the frozen value (|Δ| 1.1e-16), with per-user AUCs identical to the original path.
  - Primary result: augmented λ=100 − original λ=100 = −0.000169, 95% CI [−0.0010, +0.0006], 20 improved / 30 worsened / 17 tied.
  - Pre-declared verdict: **not supported**.
- **After the run:**
  - protected files: 426 of 426 unchanged (`hashes_after.sha256` is identical to `hashes_before.sha256`);
  - no `__pycache__`/`.pyc` in the protected or diagnostic folders;
  - the contact is not stored anywhere.
- **Housekeeping:** `outputs/coverage_report_log.txt` was a failed 14:19 run from before the full CSV existed. It was renamed `coverage_report_log_1419_failed_before_csv_existed.txt`; the real coverage output is `outputs/coverage_report.md`.
- **Not done:** no test user was scored, E2 was not run, and the final project, report, deck, PDF and ZIP are unchanged.

## Archived (user decision)

- **Decision:** the user decided to archive this diagnostic as **"no detectable validation improvement"** and not to adopt it. The final project and all deliverables are unchanged. See `ARCHIVE_README.md` for the archive summary, including the scope of the conclusion: it covers this representation and similarity model only, not movie content in general.
- **Saw mismatch:** documented in `KNOWN_DATA_ISSUES.md`.
  - **Footprint:** movieId 148671 is in 1 B20 Query row and in no Support profile, validation history or held-out set.
  - **Required before reuse:** correct it, generalise redirect-to-section detection, and save a versioned v2 dataset.
  - The archived v1 files are left as run.
- **Not done:** no test evaluation, no E2, no further tuning.
