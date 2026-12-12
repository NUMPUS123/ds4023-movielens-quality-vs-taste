# Synopsis-similarity diagnostic — status: SAMPLE AUDIT DONE, awaiting review (2026-11-30)

**Held until you review the audit:**
- no encoder or packages downloaded;
- no full collection;
- no design record yet;
- no training or scoring.

**The final project is unchanged:** all 426 protected files are hash-identical to `hashes_before.sha256`, and no bytecode was written into the final folder.

## Source and method

- **Source:** English Wikipedia, CC BY-SA 4.0, by Wikipedia contributors.
- **Matching:** by the MovieLens IMDb ID through Wikidata (P345), then the en.wikipedia sitelink.
- **Text:** only a level-2 section headed Plot, Plot summary, Synopsis or Premise, fixed before the fetch. The lead section is never used.
- **Provenance recorded per row:**
  - the page URL and the revision permalink (`oldid`);
  - the revision timestamp and the retrieval time;
  - the licence, and a status for every missing case.
- **User-Agent contact:** supplied through `WIKIMEDIA_CONTACT` at run time. It is not stored in any file.
- **Cache:** the raw API responses are kept in `synopsis/audit_sample/raw/` (197 of them).

## Sample

- **Draw:** 200 movies at random (seed 2030) from the 6,742 movies the L20 diagnostic would need.
- **Forced extra:** the known duplicate pair 6003 / 144606 was added outside the random draw.
- **Estimates below:** from the random 200 only, with 95% Wilson intervals. They are sample estimates.

## Coverage (random 200)

| Group (a movie can be in several) | Sampled n | With synopsis | Coverage | 95% Wilson CI | Missing |
|---|---|---|---|---|---|
| All needed movies | 200 | 187 | 93.5% | 89.2–96.2% | 13 |
| Background rated | 180 | 171 | 95.0% | 90.8–97.3% | 9 |
| Background Query (B20) | 126 | 120 | 95.2% | 90.0–97.8% | 6 |
| Validation history (L20) | 45 | 42 | 93.3% | 82.1–97.7% | 3 |
| Validation held-out (L20) | 102 | 96 | 94.1% | 87.8–97.3% | 6 |

- **Extrapolation:** about 6,300 of the 6,742 needed movies would have a synopsis (interval roughly 6,010–6,480), leaving about 440 to the pre-declared fallback.
- **Reasons for missing cases (13):** 7 have no plot section, 3 have no Wikidata item, 3 have no English Wikipedia article.
- **Missingness is not random:**
  - 46% of the missing movies are documentaries (6 of 13), against 1.1% of the matched ones.
  - Several others are stand-up or concert films (Bill Hicks, Ali Wong, Robin Williams Live).
  - So a fallback similarity of 0 would fall mostly on non-fiction titles.

## Matching quality (all 202 fetched)

- **Year agreement:** 188 of 188 matched movies have a Wikidata publication year within ±1 of the MovieLens year. There are no title/year mismatches.
- **Ambiguity:** no IMDb ID maps to more than one Wikidata item, and no Wikidata item is matched by more than one movieId.
- **The duplicate pair:**
  - 144606 (tt0270288) matches *Confessions of a Dangerous Mind (film)*.
  - 6003 (tt0290538) matches no Wikidata item; its MovieLens IMDb ID looks obsolete.
  - The two therefore do not double-match. 6003 would take the fallback, because title-based matching was not pre-declared.
- **Language:** all text is from English Wikipedia; no synopsis has more than 5% non-ASCII characters.
- **Headings found:** Plot 181, Plot summary 3, Synopsis 3, Premise 1.
- **Provenance:** every matched row has a URL and a revision permalink.

## Points for the design review

1. **Length vs. encoder context.** The synopses are long: median 605 words, 10th–90th percentile 334–737, maximum 1,087. A typical sentence encoder sees about 256 word pieces (roughly 190 words), so most plot text would be cut off. Before the design record, fix one of these:
   - split each synopsis into consecutive windows that fit the encoder, embed each window, average the window embeddings and normalise;
   - or keep only the first window, which loses the later plot.
2. **Fallback bias.** Missing synopses are concentrated in documentaries and stand-up specials, so a similarity of 0 is not neutral for those titles. The design should report fallback rates by genre and by item group.
3. **Full collection** would take about 6,740 serial requests at one per second, roughly 2 hours, plus Wikidata batches.
4. **Encoder and packages:** still awaiting your approval.
