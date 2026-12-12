"""Local identifier audit (no network). Run: python -B audit/local_links_audit.py"""
import sys, re, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent.parent / "ds4023_project_hybrid"
sys.path.insert(0, str(FINAL))
import pandas as pd
import experiments as X
from background_training import TrainingConfig, build_supervision, oof_feature_sets

D = X.DATA_DIR
links = pd.read_csv(D / "links.csv", dtype={"imdbId": str, "tmdbId": "Int64"})
movies = pd.read_csv(D / "movies.csv")
m = movies.merge(links, on="movieId", how="left")
m["year"] = m["title"].str.extract(r"\((\d{4})\)\s*$")[0]
m["base_title"] = m["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
out = {"catalogue_movies": int(len(m)), "missing_imdbId": int(m["imdbId"].isna().sum()),
       "missing_tmdbId": int(m["tmdbId"].isna().sum()),
       "duplicate_imdbId_groups": m[m["imdbId"].duplicated(keep=False)][["movieId", "title", "imdbId"]].to_dict("records"),
       "duplicate_tmdbId_groups": m[m["tmdbId"].notna() & m["tmdbId"].duplicated(keep=False)][["movieId", "title", "tmdbId"]].to_dict("records"),
       "missing_year_in_title": int(m["year"].isna().sum()),
       "same_title_different_year_groups": int((m.groupby("base_title")["year"].nunique() > 1).sum()),
       "titles_with_aka_or_alternate_name": int(m["title"].str.contains(r"a\.k\.a\.|\(.*\).*\(\d{4}\)", regex=True).sum()),
       "no_genres_listed": int((m["genres"] == "(no genres listed)").sum())}
# items the diagnostic needs (reads data only; nothing written to the final folder)
_, ratings, splits = X.load_all()
tcfg = TrainingConfig()
rows, log = build_supervision(movies, splits[0], 20, tcfg, oof=oof_feature_sets(movies, splits[0], tcfg))
bg_rated = set(splits[0].background_ratings["movieId"])
val_hist, val_test = set(), set()
for s in splits.values():
    for u in s.eligible_users(20, "validation"):
        us = s.users[u]
        val_hist |= set(us.history(20)); val_test |= set(us.test_movie_ids)
needed = set(rows["movieId"]) | val_hist | val_test
out.update({"background_query_movies_B20": len(set(rows["movieId"])), "background_rated_movies": len(bg_rated),
            "background_support_movies_B20_note": "Support movies are background users' first 20 liked movies; included via all rated",
            "validation_L20_history_movies_union_seeds": len(val_hist), "validation_L20_heldout_movies_union_seeds": len(val_test),
            "movies_needed_for_L20_training_and_validation": len(needed | bg_rated)})
pd.DataFrame({"movieId": sorted(needed | bg_rated)}).merge(m[["movieId", "imdbId", "tmdbId", "title", "year"]], on="movieId",
    how="left").to_csv(HERE / "needed_movies.csv", index=False)          # sampling frame for the Wikipedia audit
(HERE / "local_links_audit.json").write_text(json.dumps(out, indent=2, default=str))
for k, v in out.items():
    print(k, ":", v if not isinstance(v, list) else (len(v), v[:6]))
