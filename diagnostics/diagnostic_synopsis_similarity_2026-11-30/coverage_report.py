"""Full-collection coverage by status, genre and data role, plus the repeated matching checks (DESIGN.md section 7).
Run after the full fetch:  python -B coverage_report.py"""

import json
import math

import numpy as np
import pandas as pd

import synfeat as S
import experiments as X
from background_training import TrainingConfig, build_supervision, oof_feature_sets, support_query

OUT = S.HERE / "outputs"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(S.HERE / "synopsis" / "full" / "synopses.csv")
movies, ratings, splits = X.load_all()
genres = movies.set_index("movieId")["genres"]
ok_ids = set(df.loc[df.status == "ok", "movieId"])
n = len(df)

# ---- data roles ----
s0, tcfg = splits[0], TrainingConfig()
rows, _ = build_supervision(movies, s0, 20, tcfg, oof=oof_feature_sets(movies, s0, tcfg))
bg = s0.background_ratings
support = set()
for uid in rows.userId.unique():
    support |= set(support_query(bg[bg.userId == uid], int(uid), 20, s0.config, tcfg)[0])
hist, test = set(), set()
for s in splits.values():
    for u in s.eligible_users(20, "validation"):
        hist |= set(s.users[u].history(20))
        test |= set(s.users[u].test_movie_ids)
roles = {"all needed movies": set(df.movieId), "background rated": set(bg.movieId),
         "background Support (B20 profiles)": support, "background Query (B20 training candidates)": set(rows.movieId),
         "validation history (L20, union over seeds)": hist, "validation held-out (L20, union over seeds)": test}
role_t = pd.DataFrame([{"role": r, "movies": len(ids), "with_synopsis": len(ids & ok_ids),
                        "coverage": len(ids & ok_ids) / len(ids)} for r, ids in roles.items()])

# ---- genre (multi-label) ----
g = df[["movieId", "status"]].assign(genre=df.movieId.map(genres).str.split("|")).explode("genre")
genre_t = g.groupby("genre").agg(movies=("movieId", "size"), with_synopsis=("status", lambda s: int((s == "ok").sum())))
genre_t["coverage"] = genre_t.with_synopsis / genre_t.movies
genre_t["missing"] = genre_t.movies - genre_t.with_synopsis
genre_t = genre_t.sort_values("coverage")
miss = df[df.status != "ok"]
doc = df.movieId.map(genres).str.contains("Documentary")
doc_share_missing, doc_share_ok = float(doc[df.status != "ok"].mean()), float(doc[df.status == "ok"].mean())
status_by_genre = (g.assign(doc=g.genre.eq("Documentary")).groupby(["doc", "status"]).size().unstack(fill_value=0))

# ---- repeated matching checks ----
good = df[df.status == "ok"]
ym = good.year_match_pm1
checks = {"n_movies": n, "status_counts": df.status.value_counts().to_dict(),
          "year_match_pm1": {"agree": int((ym == True).sum()), "with_both_years": int(ym.notna().sum()),  # noqa: E712
                             "mismatches": good.loc[ym == False, ["movieId", "movielens_title", "wikidata_years",  # noqa: E712
                                                                  "enwiki_title"]].to_dict("records")},
          "imdb_ids_with_several_wikidata_items": int((df.n_wikidata_items > 1).sum()),
          "wikidata_items_matched_by_several_movieIds": good.loc[good.wikidata_qid.duplicated(keep=False),
                                                                 ["movieId", "movielens_title", "wikidata_qid"]].to_dict("records"),
          "enwiki_articles_matched_by_several_movieIds": good.loc[good.enwiki_title.duplicated(keep=False),
                                                                  ["movieId", "movielens_title", "enwiki_title"]].to_dict("records"),
          "ambiguous_multiple_articles": df.loc[df.status == "ambiguous_multiple_articles",
                                                ["movieId", "movielens_title", "enwiki_title"]].to_dict("records"),
          "duplicate_pair_6003_144606": df.loc[df.movieId.isin([6003, 144606]),
                                               ["movieId", "imdbId", "status", "wikidata_qid", "enwiki_title"]].to_dict("records"),
          "words": {"median": float(good.n_words.median()), "p10": float(good.n_words.quantile(.1)),
                    "p90": float(good.n_words.quantile(.9)), "min": int(good.n_words.min()), "max": int(good.n_words.max()),
                    "under_30": int((good.n_words < 30).sum())},
          "non_ascii_over_5pct": good.loc[good.non_ascii_share > 0.05, ["movieId", "movielens_title", "non_ascii_share"]]
          .to_dict("records"),
          "plot_headings": good.plot_heading.value_counts().to_dict(),
          "all_ok_rows_have_url_and_permalink": bool(good.page_url.notna().all() and good.permalink.notna().all()),
          "documentary_share_among_missing": doc_share_missing, "documentary_share_among_ok": doc_share_ok}
role_t.to_csv(OUT / "coverage_by_role.csv", index=False)
genre_t.to_csv(OUT / "coverage_by_genre.csv")
(OUT / "full_matching_checks.json").write_text(json.dumps(checks, indent=2, default=str))

L = ["# Full synopsis collection — coverage and matching checks", "",
     f"{n} needed movies; source English Wikipedia plot sections (CC BY-SA 4.0), matched via Wikidata IMDb IDs.", "",
     "## Status", "", "| status | n | share |", "|---|---|---|"]
L += [f"| {k} | {v} | {v / n:.1%} |" for k, v in df.status.value_counts().items()]
L += ["", "## Coverage by data role", "", "| role | movies | with synopsis | coverage |", "|---|---|---|---|"]
L += [f"| {r.role} | {r.movies} | {r.with_synopsis} | {r.coverage:.1%} |" for r in role_t.itertuples()]
L += ["", "## Coverage by genre (multi-label; lowest first)", "", "| genre | movies | with synopsis | missing | coverage |",
      "|---|---|---|---|---|"]
L += [f"| {gname} | {r.movies} | {r.with_synopsis} | {r.missing} | {r.coverage:.1%} |" for gname, r in genre_t.iterrows()]
L += ["", f"Documentaries are {doc_share_missing:.1%} of movies without a synopsis but {doc_share_ok:.1%} of movies with one.",
      "", "## Matching checks (repeated on the full data)", "",
      f"- Year within ±1: {checks['year_match_pm1']['agree']} / {checks['year_match_pm1']['with_both_years']}; "
      f"mismatches: {len(checks['year_match_pm1']['mismatches'])}.",
      f"- IMDb IDs with several Wikidata items: {checks['imdb_ids_with_several_wikidata_items']}; "
      f"ambiguous multiple articles: {len(checks['ambiguous_multiple_articles'])}.",
      f"- Wikidata items matched by several movieIds: {len(checks['wikidata_items_matched_by_several_movieIds'])} rows; "
      f"articles matched by several movieIds: {len(checks['enwiki_articles_matched_by_several_movieIds'])} rows.",
      f"- Duplicate pair 6003/144606: {checks['duplicate_pair_6003_144606']}.",
      f"- Words: median {checks['words']['median']:.0f}, p10 {checks['words']['p10']:.0f}, p90 {checks['words']['p90']:.0f}, "
      f"max {checks['words']['max']}; under 30 words: {checks['words']['under_30']}.",
      f"- Non-ASCII > 5%: {len(checks['non_ascii_over_5pct'])}. Headings: {checks['plot_headings']}.",
      f"- Every ok row has URL and revision permalink: {checks['all_ok_rows_have_url_and_permalink']}."]
for key in ("mismatches",):
    if checks["year_match_pm1"][key]:
        L += ["", "Year mismatches:", ""] + [f"- {r}" for r in checks["year_match_pm1"][key]]
for key in ("wikidata_items_matched_by_several_movieIds", "enwiki_articles_matched_by_several_movieIds",
            "ambiguous_multiple_articles", "non_ascii_over_5pct"):
    if checks[key]:
        L += ["", f"{key}:", ""] + [f"- {r}" for r in checks[key]]
(OUT / "coverage_report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
