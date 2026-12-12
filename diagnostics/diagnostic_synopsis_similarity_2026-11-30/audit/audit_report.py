"""Summarise a synopsis fetch: coverage (overall and per item group), match quality, text checks.

    python -B audit/audit_report.py synopsis/audit_sample
Reads the final project's data read-only to label item groups; writes only into the given folder.
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent.parent / "ds4023_project_hybrid"
sys.path.insert(0, str(FINAL))
import pandas as pd  # noqa: E402

import experiments as X  # noqa: E402
from background_training import TrainingConfig, build_supervision, oof_feature_sets  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def groups():
    movies, _, splits = X.load_all()
    tcfg = TrainingConfig()
    rows, _ = build_supervision(movies, splits[0], 20, tcfg, oof=oof_feature_sets(movies, splits[0], tcfg))
    hist, test = set(), set()
    for s in splits.values():
        for u in s.eligible_users(20, "validation"):
            hist |= set(s.users[u].history(20))
            test |= set(s.users[u].test_movie_ids)
    return {"background rated": set(splits[0].background_ratings["movieId"]),
            "background Query (B20)": set(rows["movieId"]),
            "validation history (L20)": hist, "validation held-out (L20)": test}


def main(folder):
    d = HERE.parent / folder
    df = pd.read_csv(d / "synopses.csv")
    n = len(df)
    ok = df["status"].eq("ok")
    L = [f"# Synopsis audit: {folder}", "", f"Movies: {n}. Source: English Wikipedia plot sections (CC BY-SA 4.0), "
         "matched by IMDb ID through Wikidata (P345).", "", "## Status", "", "| status | n | share |", "|---|---|---|"]
    L += [f"| {k} | {v} | {v / n:.1%} |" for k, v in df["status"].value_counts().items()]
    lo, hi = wilson(int(ok.sum()), n)
    L += ["", f"Coverage (status ok): {ok.mean():.1%} (95% Wilson {lo:.1%}–{hi:.1%}).", "",
          "## Coverage by item group (movies of this sample in each group)", "", "| group | n in sample | ok | coverage |",
          "|---|---|---|---|"]
    for g, ids in groups().items():
        m = df["movieId"].isin(ids)
        L.append(f"| {g} | {int(m.sum())} | {int((m & ok).sum())} | {(ok[m].mean() if m.any() else float('nan')):.1%} |")
    good = df[ok]
    ym = good["year_match_pm1"]
    L += ["", "## Match quality (status ok)", "",
          f"- MovieLens year within ±1 of a Wikidata publication year: {int((ym == True).sum())} / {int(ym.notna().sum())} "  # noqa: E712
          f"with both years ({int(ym.isna().sum())} without a year on one side).",
          f"- IMDb IDs carried by more than one Wikidata item: {int((df['n_wikidata_items'] > 1).sum())}.",
          f"- Same Wikidata item matched to several movieIds: "
          f"{int(good['wikidata_qid'].duplicated(keep=False).sum())} rows "
          f"({', '.join(map(str, good.loc[good['wikidata_qid'].duplicated(keep=False), 'movieId'].tolist())) or 'none'})."]
    mis = good[ym == False]  # noqa: E712
    if len(mis):
        L += ["", "Year mismatches:", "", "| movieId | MovieLens title | Wikidata years | Wikipedia title |", "|---|---|---|---|"]
        L += [f"| {r.movieId} | {r.movielens_title} | {r.wikidata_years} | {r.enwiki_title} |" for r in mis.itertuples()]
    w = good["n_words"]
    L += ["", "## Text checks (status ok)", "",
          f"- Words per synopsis: median {w.median():.0f}, 10th pct {w.quantile(.1):.0f}, 90th pct {w.quantile(.9):.0f}, "
          f"min {w.min()}, max {w.max()}; under 30 words: {int((w < 30).sum())}.",
          f"- Share of non-ASCII characters > 5% (possible non-English text): {int((good['non_ascii_share'] > 0.05).sum())}.",
          f"- Plot headings used: {good['plot_heading'].value_counts().to_dict()}.",
          f"- Every ok row has a page URL and a revision permalink: "
          f"{bool(good['page_url'].notna().all() and good['permalink'].notna().all())}."]
    miss = df[~ok]
    if len(miss):
        L += ["", "## Missing cases", "", "| movieId | title | status | Wikipedia title |", "|---|---|---|---|"]
        L += [f"| {r.movieId} | {r.movielens_title} | {r.status} | {r.enwiki_title if isinstance(r.enwiki_title, str) else ''} |"
              for r in miss.itertuples()]
    (d / "audit_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
