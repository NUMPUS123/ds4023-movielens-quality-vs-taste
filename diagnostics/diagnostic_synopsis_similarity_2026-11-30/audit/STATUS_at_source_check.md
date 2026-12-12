# Synopsis-similarity diagnostic — status: BLOCKED on data-source access (2026-11-30)

Done so far: only work that needs no synopsis source. **No synopsis was retrieved, no encoder was downloaded, nothing was trained or scored.** The design record will be written once a source is approved, because the representation and missing-data policy depend on it.

## Done

- **Protected files:** 426 hashed in `hashes_before.sha256`. They are unchanged so far:
  - the final folder, the backup, the two archives and `DS4023_project_final/`;
  - the deck, PDF and ZIP.
- **Local metadata (`audit/local_links_audit.json`):**
  - `movies.csv` has only titles and genres. `tags.csv` is user-written and therefore not allowed. No synopsis text exists locally.
  - `links.csv` covers all 9,742 movies with an imdbId. 8 movies have no tmdbId.
  - One duplicate exists: movieIds 6003 and 144606 are both "Confessions of a Dangerous Mind (2002)" (same tmdbId 4912, different imdbIds).
  - 13 titles have no year. 251 base titles occur with different years (possible remakes). About 1,073 titles carry alternate or foreign names.
- **Movies the L20 diagnostic would need: 6,742**:
  - 5,934 rated by background users;
  - 4,107 background Query movies at B20;
  - 1,587 validation history movies;
  - 3,374 validation held-out movies (union over seeds).

## Source check (terms read 2026-11-30; not legal advice)

| Source | Access | Terms relevant here | Verdict |
|---|---|---|---|
| TMDB API (`overview`) | API key from an account; none is set | prohibits using TMDB content to train ML/AI systems; caching capped at 6 months; attribution required | **not usable** for this experiment as written |
| English Wikipedia "Plot" sections, found via Wikidata IMDb-ID (P345) matching | no key | CC BY-SA 4.0 (attribution and share-alike if redistributed). The Wikimedia User-Agent policy expects automated clients to give operator contact details (an email, URL or wiki user name); generic clients may get HTTP 403 or be blocked | **usable**, if a contact string is supplied |
| OMDb (`Plot`) | API key; free tier about 1,000 requests/day | — | impractical for 6,742 movies without a paid key |

The encoder (not yet downloaded) needs:
- `pip install sentence-transformers` (pulls PyTorch, roughly a few hundred MB);
- the model `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face (Apache-2.0, about 90 MB).

## Decisions needed before any dependent work

1. **Source:** Wikipedia plot sections (proposed), or stop.
2. **User-Agent contact for the Wikimedia API.** Options:
   - an email or URL of your choice;
   - a Wikipedia user name;
   - approval to use a generic client name with no contact, at the risk of 403s or blocking.
3. **Approval of the downloads:**
   - the encoder model;
   - the Python packages.
