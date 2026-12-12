# Known data issues in `synopsis/full/synopses.csv`

The archived files are **not** edited, so that they stay the exact record of the run. **Before any future experiment uses this data, every item marked "must fix" has to be corrected and the result saved as a new version.** The archived CSV is version v1 (sha256 `dbc89ac2…`, the hash recorded in `embeddings/provenance.json`).

## 1. *Saw* (2003) short film has the 2004 feature's plot — must fix

| | movieId 148671 (the error) | movieId 8957 (correct) |
|---|---|---|
| MovieLens title | Saw (2003) | Saw (2004) |
| IMDb | tt0495241 | tt0387564 |
| Wikidata item | Q612036 (the 2003 short) | Q486239 (the 2004 feature) |
| enwiki sitelink requested | `Saw (2003 film)` | `Saw (film)` |
| article actually retrieved | `Saw (film)`, revision 1387948675 | `Saw (film)`, revision 1387948675 |
| text stored | the feature's **Plot** section, 691 words | the same text |

- **Cause:**
  - The short's Wikidata sitelink `Saw (2003 film)` is a redirect to the section "Funding and short film" of the feature's article `Saw (film)`.
  - The fetcher requests pages with `redirects=1`, so it followed the redirect and took the first Plot section of the target article. That section is the feature's plot, not the short's.
  - The redirect is recorded in the cached API response (`synopsis/full/raw/`, the `redirects` field).
- **Detection:** the repeated matching check "articles matched by several movieIds" (`outputs/coverage_report.md`).
- **Effect in this run:**
  - movieId 148671 has 2 ratings in the whole dataset;
  - it appears in 1 of 12,517 B20 training (Query) rows and in no B20 Support profile;
  - it appears in no validation history or held-out set at any seed.
  - The effect on the reported validation result is therefore at most one training row's contribution to the coefficients, and is expected to be negligible.
  - This was not re-run to measure the effect, because the design was frozen and re-running would have been a further experiment.
- **Why it was kept in this run:** the design was frozen and hashed before the error was found, and it had no rule for redirects. Changing the data after seeing it would have broken the pre-declared protocol. This is a reason for the archived run only, **not a reason to keep the error in any reuse**.
- **Required correction before reuse:**
  1. Set movieId 148671 to missing with the new status `redirect_to_other_work`. Do not use a hand-picked replacement text, and do not use a generated summary.
  2. Make the fetcher detect, in general, any sitelink that is a redirect to a *section* of another article (`tofragment` present in the API's `redirects` field), and mark those movies missing in the same way. Do not just patch this one row.
  3. Re-run the full matching checks and save the corrected file as a new version (`synopses_v2.csv`) with its own hash.
  4. Re-embed from v2, and record the v1 → v2 change in the new experiment's design record before any training.

## 2. Other matching observations — reviewed, no correction required

- **Year differences:** 5 movies matched with a year difference of more than ±1 (listed in `outputs/full_matching_checks.json`): 1349 *Vampire in Venice*, 6857 *Ninja Scroll*, 7222 *Reefer Madness*, 42176 *The Ear*, 101423 *Mezzo Forte*. All five match through the movie's own IMDb ID, and the titles agree. The differences look like production versus release dates; for example, *The Ear* was made in 1970 and released in 1990. Before reuse, spot-check each against its article.
- **Ambiguous matches:** 3 IMDb IDs link to several articles (1208 *Apocalypse Now*, 2874 *The Pajama Game*, 62336 *FLCL*). These were already marked missing (`ambiguous_multiple_articles`), as the design requires.
- **Duplicate pair 6003 / 144606:** 6003's IMDb ID has no Wikidata item (missing). 144606 matches *Confessions of a Dangerous Mind (film)*.
