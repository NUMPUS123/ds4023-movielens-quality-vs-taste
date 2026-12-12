# Full synopsis collection — coverage and matching checks

6742 needed movies; source English Wikipedia plot sections (CC BY-SA 4.0), matched via Wikidata IMDb IDs.

## Status

| status | n | share |
|---|---|---|
| ok | 6398 | 94.9% |
| no_plot_section | 216 | 3.2% |
| no_enwiki_article | 86 | 1.3% |
| no_wikidata_item | 39 | 0.6% |
| ambiguous_multiple_articles | 3 | 0.0% |

## Coverage by data role

| role | movies | with synopsis | coverage |
|---|---|---|---|
| all needed movies | 6742 | 6398 | 94.9% |
| background rated | 5934 | 5689 | 95.9% |
| background Support (B20 profiles) | 1240 | 1220 | 98.4% |
| background Query (B20 training candidates) | 4107 | 3975 | 96.8% |
| validation history (L20, union over seeds) | 1587 | 1533 | 96.6% |
| validation held-out (L20, union over seeds) | 3374 | 3251 | 96.4% |

## Coverage by genre (multi-label; lowest first)

| genre | movies | with synopsis | missing | coverage |
|---|---|---|---|---|
| Documentary | 290.0 | 132.0 | 158.0 | 45.5% |
| (no genres listed) | 13.0 | 6.0 | 7.0 | 46.2% |
| Animation | 422.0 | 385.0 | 37.0 | 91.2% |
| Musical | 217.0 | 204.0 | 13.0 | 94.0% |
| Comedy | 2625.0 | 2521.0 | 104.0 | 96.0% |
| Sci-Fi | 816.0 | 785.0 | 31.0 | 96.2% |
| War | 273.0 | 263.0 | 10.0 | 96.3% |
| Fantasy | 599.0 | 579.0 | 20.0 | 96.7% |
| Horror | 663.0 | 646.0 | 17.0 | 97.4% |
| Action | 1466.0 | 1429.0 | 37.0 | 97.5% |
| IMAX | 140.0 | 137.0 | 3.0 | 97.9% |
| Crime | 882.0 | 864.0 | 18.0 | 98.0% |
| Drama | 2942.0 | 2883.0 | 59.0 | 98.0% |
| Adventure | 1009.0 | 989.0 | 20.0 | 98.0% |
| Film-Noir | 55.0 | 54.0 | 1.0 | 98.2% |
| Children | 505.0 | 497.0 | 8.0 | 98.4% |
| Romance | 1089.0 | 1073.0 | 16.0 | 98.5% |
| Thriller | 1420.0 | 1404.0 | 16.0 | 98.9% |
| Mystery | 406.0 | 402.0 | 4.0 | 99.0% |
| Western | 115.0 | 114.0 | 1.0 | 99.1% |

Documentaries are 45.9% of movies without a synopsis but 2.1% of movies with one.

## Matching checks (repeated on the full data)

- Year within ±1: 6379 / 6384; mismatches: 5.
- IMDb IDs with several Wikidata items: 6; ambiguous multiple articles: 3.
- Wikidata items matched by several movieIds: 0 rows; articles matched by several movieIds: 2 rows.
- Duplicate pair 6003/144606: [{'movieId': 6003, 'imdbId': 'tt0290538', 'status': 'no_wikidata_item', 'wikidata_qid': nan, 'enwiki_title': nan}, {'movieId': 144606, 'imdbId': 'tt0270288', 'status': 'ok', 'wikidata_qid': 'Q770965', 'enwiki_title': 'Confessions of a Dangerous Mind (film)'}].
- Words: median 611, p10 326, p90 748, max 3238; under 30 words: 15.
- Non-ASCII > 5%: 0. Headings: {'Plot': 6190, 'Synopsis': 151, 'Plot summary': 30, 'Premise': 27}.
- Every ok row has URL and revision permalink: True.

Year mismatches:

- {'movieId': 1349, 'movielens_title': 'Vampire in Venice (Nosferatu a Venezia) (Nosferatu in Venice) (1986)', 'wikidata_years': '1988', 'enwiki_title': 'Vampire in Venice'}
- {'movieId': 6857, 'movielens_title': 'Ninja Scroll (Jûbei ninpûchô) (1995)', 'wikidata_years': '1993', 'enwiki_title': 'Ninja Scroll'}
- {'movieId': 7222, 'movielens_title': 'Reefer Madness (a.k.a. Tell Your Children) (1938)', 'wikidata_years': '1936', 'enwiki_title': 'Reefer Madness'}
- {'movieId': 42176, 'movielens_title': 'Ear, The (Ucho) (1970)', 'wikidata_years': '1990|1991', 'enwiki_title': 'The Ear'}
- {'movieId': 101423, 'movielens_title': 'Mezzo Forte (1998)', 'wikidata_years': '2000', 'enwiki_title': 'Mezzo Forte'}

enwiki_articles_matched_by_several_movieIds:

- {'movieId': 8957, 'movielens_title': 'Saw (2004)', 'enwiki_title': 'Saw (film)'}
- {'movieId': 148671, 'movielens_title': 'Saw (2003)', 'enwiki_title': 'Saw (film)'}

ambiguous_multiple_articles:

- {'movieId': 1208, 'movielens_title': 'Apocalypse Now (1979)', 'enwiki_title': 'Apocalypse Now Redux|Apocalypse Now'}
- {'movieId': 2874, 'movielens_title': 'Pajama Game, The (1957)', 'enwiki_title': 'The Pajama Game (film)|The Pajama Game'}
- {'movieId': 62336, 'movielens_title': 'FLCL (2000)', 'enwiki_title': 'FLCL|FLCL season 1'}
