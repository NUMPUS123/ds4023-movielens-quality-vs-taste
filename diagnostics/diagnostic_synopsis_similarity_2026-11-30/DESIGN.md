# Diagnostic: synopsis similarity as one extra Learned Quadratic term (L20 validation only)

Finalised 2026-11-30, after the sample synopsis audit and before any embedding was computed or any model was trained or scored. Its SHA-256 is recorded in `design_hash.json`; the run scripts check it.

## Status

This is a **validation-only, exploratory diagnostic**.

- The 67 validation users have already been used for the original selection, the rejected pairwise revision and the user-balanced OLS diagnostic. Any result here is exploratory, not independent confirmation.
- No test user is scored, E2 is not run, and nothing in the final project changes.
- The final project's modules are imported read-only (Python `-B`). All generated files go into this folder.
- The 426 protected files are hashed before (`hashes_before.sha256`) and after.

## 1. Synopsis data (fixed)

- **Source:** the English Wikipedia plot section, CC BY-SA 4.0, by Wikipedia contributors.
- **Matching:**
  - movieId → imdbId (MovieLens `links.csv`) → Wikidata item (P345) → en.wikipedia sitelink;
  - text from the first level-2 section titled Plot, Plot summary, Synopsis or Premise;
  - never the lead section, and no title-based matching.
- **Provenance per row:** page URL, revision permalink, revision and retrieval timestamps, licence (`fetch_wikipedia.py`, `synopsis/full/synopses.csv`).
- **Availability:** a movie *has a synopsis* if and only if its status is `ok`. Every other status is missing:
  - `no_wikidata_item`, `no_enwiki_article`;
  - `ambiguous_multiple_articles`, `missing_page`;
  - `no_plot_section`.
- **No removals:** no movie, user or evaluation item is removed because text is missing.
- **Forbidden inputs:** user reviews, tags and generated summaries are never used.

## 2. Encoder and text representation (fixed; no alternatives are compared)

- **Encoder:**
  - `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0, 384-dimensional;
  - PyTorch on CPU in float32, eval mode, no gradients;
  - **no fine-tuning**.
- **Tokens:**
  - the model's own uncased WordPiece tokenizer (`tokenizer.json` at that revision);
  - applied to the stored synopsis string (already whitespace-normalised), with `add_special_tokens=False` and no truncation.
- **Windows:**
  - the input limit is 256 tokens including [CLS] and [SEP], so each window holds **W = 254** content tokens;
  - **overlap O = 64** tokens (stride 190);
  - window starts are s = 0, 190, 380, … while s < max(n − 64, 1), and each window is tokens [s, s + 254);
  - a text of at most 254 tokens is a single window.
- **One window:**
  - input = [CLS] + window + [SEP], with all attention-mask values 1;
  - pooled with the model's own pooling: the **mean over all positions with mask 1**, including [CLS] and [SEP] (`pooling_mode: mean`, `include_prompt: true`);
  - then **L2-normalised**, as by the model's Normalize module.
  - For texts of at most 254 tokens this must equal `SentenceTransformer.encode` (tested).
- **One movie:**
  - the mean of its window embeddings, weighted by each window's number of content tokens (overlapping tokens count in both windows);
  - then L2-normalised.
- **Cache:** the embeddings are stored in `embeddings/movie_embeddings.npz` (movieId, vector, token count, window count). The provenance file `embeddings/provenance.json` records:
  - model id and revision, and file hashes;
  - library versions and parameters;
  - the SHA-256 of `synopses.csv`.

## 3. User profile and similarity feature

- **Profile movies H(u):**
  - background training user: Support(u, 20) from the unchanged `background_training.support_query` (the same Support as the original row construction);
  - validation user: `u.history(20)` of the split for each seed.
- **Query and held-out movies are never in H(u).** They are disjoint by construction, and this is asserted.
- **Usable profile:** let A(u) be the movies in H(u) that have an embedding.
  - If A(u) is empty, the profile is unusable.
  - Otherwise p_u = normalise(mean_{m∈A(u)} e_m).
- **Similarity:**
  - sim(u, i) = p_u · e_i (a cosine, in [−1, 1]) when the profile is usable and candidate i has an embedding;
  - otherwise **sim = 0**, a pre-declared neutral fallback.
  - The value is not standardised. The ridge penalty on η therefore acts on this fixed cosine scale, which is accepted and documented.

## 4. Model and training (only the new term is added)

```
s_new(u, i) = −Σ_j w_j (x_ij − μ_uj)² + β q_i + η sim(u, i) + b
```

- **Rows:** the original background Query rows at B20 (`build_supervision`, unchanged: 12,517 rows from 130 users). The original 8 cross-fitted feature columns are untouched; one `sim` column is added from the Support profile.
- **Target:** the raw rating, with uniform row weights (the original record-weighting policy).
- **Fit:**
  - design [−d2₁..−d2₈, q, sim, 1];
  - θ = solve(XᵀX + λP, Xᵀy), with P = I except a 0 for the intercept;
  - the penalty applies to w, β **and η**;
  - w is unconstrained.
  - With the sim column removed this is exactly `training.fit_coefficients` (tested).
- **Grid:** λ ∈ **{0, 10, 100, 1000}**, the original grid; it is not enlarged.
- **Scope:** only B20 coefficients are trained. The original coefficients are read from the unchanged `artifacts/coefficients.json`.

## 5. Evaluation and comparisons

- **Users:** validation users eligible at L20 for each seed (67 expected), seeds 0, 1, 2.
- **Per-user AUC:** `evaluate.roc_auc` on held-out liked vs low-rated movies, the same procedure as `evaluate.evaluate_users` (fit on history features, score held-out features), plus the sim term for the augmented model.
- **Statistics:**
  - AUC is averaged over seeds within each user;
  - paired differences use `evaluate.paired_user_comparison`, with a 95% percentile bootstrap over users (10,000 resamples, seed 0);
  - users improved, worsened and tied are counted.
- **Models:**
  - Quality (unchanged reference);
  - original Learned Quadratic full8 at every grid λ (stored coefficients);
  - augmented Learned Quadratic at every grid λ.
- **Baseline reproduction:** the per-user AUCs of the original Learned Quadratic at λ = 100 from this evaluation loop must equal those of `experiments.run` exactly. Its mean must equal the frozen 0.7145802688566543 within 1e-12. Quality must equal the original as well.
- **Primary comparison:** augmented λ = 100 − original λ = 100.
- **Every candidate** is reported against this baseline (original λ = 100): augmented at 0, 10, 100, 1000, and Quality. The same-λ differences (augmented − original at that λ) are reported too, as descriptive.
- **Secondary comparison:** the validation-selected augmented λ vs the original selected baseline (λ = 100).
  - Rule: the highest mean AUC rounded to 6 decimals; ties go to the smaller λ.
  - It is **optimistically biased**, because the same users chose λ.
- **Reported for every candidate:**
  - mean AUC (full precision);
  - paired difference, CI, and improved / worsened / tied counts;
  - learned η;
  - fallback rates for training rows and validation candidates, and the share of unusable profiles.
- An interval that contains 0 does not show equivalence.

## 6. How the result will be read (decided now)

- **Further investigation is supported** only if the primary paired difference is positive **and** its 95% bootstrap interval excludes 0.
- **Inconclusive / weak:** positive, but the interval includes 0.
- **Not supported:** ≤ 0.
- Even a supported result is exploratory. Confirming it would need users not used before.
- No test evaluation, no E2, and no change to the final model or deliverables follow from this run.

## 7. Coverage and fallback reporting

- **Coverage after full collection:**
  - by status;
  - by MovieLens genre (multi-label: a movie counts under each of its genres; Documentary is shown explicitly);
  - by data role: catalogue-needed, background rated, background Support (B20), background Query (B20), validation history (L20, union over seeds), validation held-out (L20).
- **Fallback rates:**
  - sim = 0 on training rows and on validation candidates, with the reason (candidate missing vs profile unusable);
  - unusable-profile users.
- **Matching checks repeated on the full data:**
  - year agreement (±1);
  - IMDb IDs with several Wikidata items;
  - Wikidata items matched by several movieIds (including 6003 / 144606);
  - ambiguous articles;
  - text length;
  - non-ASCII share.

## 8. Correctness checks (run before the comparison; results logged)

1. **Originals unchanged:** the original features, users, labels and held-out items are unchanged. The split features equal a fresh build. The Quality and original Learned Quadratic per-user AUCs and test counts equal the original evaluation path.
2. **Support/Query disjoint:** Support/Query sets are disjoint, profiles contain only Support or history movies, and no candidate is in its own profile.
3. **No evaluation ratings in training:** permuting every validation/test user's ratings over their own movies leaves the partition, features, rows, sim column and coefficients bit-identical.
4. **Held-out rating values:** changing held-out rating values while keeping labels (e.g. 4 ↔ 5, 0.5 ↔ 2) leaves the features, sims and every prediction unchanged.
5. **Missing text:** users without a usable profile, and candidates without text, get sim = 0, finite scores and reproducible outputs.
6. **η = 0 reproduces the original rule:** with the original coefficients and η = 0, the augmented scoring equals `LearnedQuadraticModel.score`. Without the sim column, the solver equals `fit_coefficients` bit for bit.
7. **Windows and pooling:** windows cover every token, have at most 254 content tokens and overlap by exactly 64. Single-window pooling equals `SentenceTransformer.encode` (cosine > 0.99999). Embeddings are reproducible.
8. **Protected files:** unchanged (hash comparison after the run).
