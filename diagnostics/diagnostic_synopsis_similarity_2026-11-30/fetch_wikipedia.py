"""Match MovieLens movies to English Wikipedia plot sections (via Wikidata IMDb IDs) and record provenance.

    export WIKIMEDIA_CONTACT='<email, URL or Wikipedia user name>'      # required, never hard-coded
    python -B fetch_wikipedia.py --sample 200 --seed 2030 --out synopsis/audit_sample   # small audit first
    python -B fetch_wikipedia.py --all --out synopsis/full                               # only after the audit

Source and licence: English Wikipedia article text, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/),
by Wikipedia contributors. Every row records the article URL, the exact revision (oldid permalink) and the
retrieval time, which is what attribution needs. No text is generated, edited or invented: a movie without a
matched article or without a plot section is recorded as missing with its reason.

Standard library only (urllib). Requests are serial, rate-limited, use maxlag, and honour Retry-After.
Every raw API response is cached under <out>/raw/ so the dataset can be rebuilt without refetching.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import http.client
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIENT = "DS4023-synopsis-diagnostic-bot/0.1"
SPARQL = "https://query.wikidata.org/sparql"
WP_API = "https://en.wikipedia.org/w/api.php"
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
# Pre-declared plot headings (level-2 sections). The lead section is never used: it is not a synopsis.
PLOT_HEADINGS = ("plot", "plot summary", "synopsis", "premise")
SLEEP_S = 1.0                    # between Wikipedia requests
SPARQL_BATCH = 150


def user_agent() -> str:
    contact = os.environ.get("WIKIMEDIA_CONTACT", "").strip()
    if not contact or "[" in contact or "your email" in contact.lower() or "<" in contact:
        raise SystemExit("Set WIKIMEDIA_CONTACT to a real contact (email, URL or Wikipedia user name); "
                         "placeholders are refused.")
    return f"{CLIENT} ({contact}) Python-urllib/{platform.python_version()}"


def _get(url, params=None, data=None, ua=None, tries=5):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    body = urllib.parse.urlencode(data).encode() if data else None
    for k in range(tries):
        req = urllib.request.Request(url, data=body, headers={"User-Agent": ua, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and k < tries - 1:
                time.sleep(float(e.headers.get("Retry-After") or 5 * (k + 1)))
                continue
            raise
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError):
            if k < tries - 1:                                     # transient network failure: back off, retry
                time.sleep(5 * (k + 1))
                continue
            raise


def cached(raw_dir: Path, key: str, fetch):
    p = raw_dir / f"{hashlib.sha1(key.encode()).hexdigest()}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["response"], True, d["fetched_at_utc"]
    resp = fetch()
    t = now()
    p.write_text(json.dumps({"key": key, "fetched_at_utc": t, "response": resp}))
    return resp, False, t


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wikidata_matches(imdb_ids, ua, raw_dir):
    """imdbId (tt...) -> list of {qid, enwiki_title, years, is_film_like} (all items carrying that P345)."""
    out = {i: [] for i in imdb_ids}
    for s in range(0, len(imdb_ids), SPARQL_BATCH):
        batch = imdb_ids[s:s + SPARQL_BATCH]
        q = ("SELECT ?imdb ?item ?article (GROUP_CONCAT(DISTINCT STR(YEAR(?date)); separator='|') AS ?years) "
             "(GROUP_CONCAT(DISTINCT STR(?cls); separator='|') AS ?classes) WHERE { VALUES ?imdb { "
             + " ".join(f'"{i}"' for i in batch) +
             " } ?item wdt:P345 ?imdb . OPTIONAL { ?item wdt:P577 ?date } OPTIONAL { ?item wdt:P31 ?cls } "
             "OPTIONAL { ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> } } "
             "GROUP BY ?imdb ?item ?article")
        resp, hit, _ = cached(raw_dir, "sparql:" + q, lambda: _get(SPARQL, data={"query": q, "format": "json"}, ua=ua))
        if not hit:
            time.sleep(SLEEP_S)
        for b in resp["results"]["bindings"]:
            art = b.get("article", {}).get("value")
            out[b["imdb"]["value"]].append({
                "qid": b["item"]["value"].rsplit("/", 1)[-1],
                "enwiki_title": urllib.parse.unquote(art.rsplit("/wiki/", 1)[-1]).replace("_", " ") if art else None,
                "years": sorted({int(y) for y in b.get("years", {}).get("value", "").split("|") if y}),
                "classes": [c.rsplit("/", 1)[-1] for c in b.get("classes", {}).get("value", "").split("|") if c]})
    return out


def plot_section(plain_text: str):
    """Return (heading, text) of the first pre-declared level-2 plot section, or (None, None).

    Works on TextExtracts plain text with exsectionformat=wiki ('== Heading ==' lines). Level-3+
    subsections inside the plot section are kept; the next level-2 heading ends it."""
    lines = plain_text.split("\n")
    h2 = re.compile(r"^==\s*([^=].*?)\s*==\s*$")
    start, heading = None, None
    for i, ln in enumerate(lines):
        m = h2.match(ln)
        if m and start is None and m.group(1).strip().lower() in PLOT_HEADINGS:
            start, heading = i + 1, m.group(1).strip()
        elif m and start is not None:
            return heading, _clean("\n".join(lines[start:i]))
    if start is not None:
        return heading, _clean("\n".join(lines[start:]))
    return None, None


def _clean(t: str) -> str:
    t = re.sub(r"^===+\s*(.*?)\s*===+\s*$", r"\1.", t, flags=re.M)        # subsection titles -> sentence
    return re.sub(r"\s+", " ", t).strip()


def fetch_article(title, ua, raw_dir):
    params = {"action": "query", "format": "json", "formatversion": "2", "redirects": "1", "maxlag": "5",
              "prop": "extracts|revisions|info", "titles": title, "explaintext": "1", "exsectionformat": "wiki",
              "rvprop": "ids|timestamp", "inprop": "url"}
    resp, hit, fetched_at = cached(raw_dir, "wp:" + json.dumps(params, sort_keys=True),
                                   lambda: _get(WP_API, params=params, ua=ua))
    if not hit:
        time.sleep(SLEEP_S)
    pages = resp.get("query", {}).get("pages", [])
    return (pages[0] if pages else {}), fetched_at


def main(a):
    ua = user_agent()
    out = HERE / a.out
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    frame = pd.read_csv(HERE / "audit" / "needed_movies.csv", dtype={"imdbId": str})
    if a.sample:
        frame = frame.sample(n=a.sample, random_state=a.seed).sort_values("movieId")
        extra = frame.movieId.isin([6003, 144606]).sum()
        if a.include_known_duplicate and extra < 2:                       # audit the known duplicate pair too
            full = pd.read_csv(HERE / "audit" / "needed_movies.csv", dtype={"imdbId": str})
            frame = pd.concat([frame, full[full.movieId.isin([6003, 144606])]]).drop_duplicates("movieId")
    frame["imdb_tt"] = "tt" + frame["imdbId"].str.zfill(7)
    matches = wikidata_matches(sorted(frame["imdb_tt"].unique()), ua, raw)
    rows = []
    for r in frame.itertuples(index=False):
        ms = matches.get(r.imdb_tt, [])
        with_article = [m for m in ms if m["enwiki_title"]]
        base = {"movieId": r.movieId, "imdbId": r.imdb_tt, "movielens_title": r.title,
                "movielens_year": None if pd.isna(r.year) else int(r.year), "n_wikidata_items": len(ms),
                "wikidata_qids": "|".join(m["qid"] for m in ms), "source": "English Wikipedia", "license": LICENSE,
                "license_url": LICENSE_URL, "attribution": "Wikipedia contributors", "retrieved_at_utc": now()}
        if not ms:
            rows.append({**base, "status": "no_wikidata_item"}); continue
        if not with_article:
            rows.append({**base, "status": "no_enwiki_article"}); continue
        if len(with_article) > 1:
            rows.append({**base, "status": "ambiguous_multiple_articles",
                         "enwiki_title": "|".join(m["enwiki_title"] for m in with_article)}); continue
        m = with_article[0]
        pg, fetched_at = fetch_article(m["enwiki_title"], ua, raw)
        rev = (pg.get("revisions") or [{}])[0]
        heading, text = plot_section(pg.get("extract", "") or "")
        yrs = m["years"]
        row = {**base, "retrieved_at_utc": fetched_at, "wikidata_qid": m["qid"], "wikidata_years": "|".join(map(str, yrs)),
               "year_match_pm1": (None if base["movielens_year"] is None or not yrs
                                  else any(abs(y - base["movielens_year"]) <= 1 for y in yrs)),
               "enwiki_title": pg.get("title", m["enwiki_title"]), "page_url": pg.get("fullurl"),
               "revision_id": rev.get("revid"), "revision_timestamp": rev.get("timestamp"),
               "permalink": (f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}" if rev.get("revid") else None),
               "plot_heading": heading, "synopsis": text, "n_words": len(text.split()) if text else 0,
               "non_ascii_share": (sum(ord(c) > 127 for c in text) / len(text)) if text else None}
        row["status"] = ("missing_page" if pg.get("missing") else "ok" if text else "no_plot_section")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "synopses.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    meta = {"created_at_utc": now(), "mode": "sample" if a.sample else "all", "n_movies": len(df),
            "sample": a.sample, "seed": a.seed, "client": CLIENT, "user_agent_contact": "set via WIKIMEDIA_CONTACT (not stored)",
            "plot_headings": PLOT_HEADINGS, "license": LICENSE, "license_url": LICENSE_URL,
            "status_counts": df["status"].value_counts().to_dict()}
    (out / "fetch_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample", type=int)
    g.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=2030)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-known-duplicate", action="store_true", default=True)
    main(ap.parse_args())
