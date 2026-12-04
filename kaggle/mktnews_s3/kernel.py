import os
os.environ.setdefault("SHARD", "3")
os.environ.setdefault("NUM_SHARDS", "4")
os.environ.setdefault("COVERED_DIR", "/kaggle/input/economic-times-headlines-india-2022-to-2025")
os.environ.setdefault("OUT_DIR", "/kaggle/working/market_news")
os.environ.setdefault("GAP_S", "3.0")
os.environ.setdefault("WORKERS", "1")
"""Backfill India market-news headlines via Google News RSS, 2025 -> present.

ET's own archive endpoint only serves days already present in the abhiaero
Kaggle dataset (verified 2026-11-28: renders for scraped days up to
2025-06-12, returns empty otherwise — unscraped 2025 gap days and anything
after are permanently empty). This downloader substitutes the missing days:
those absent from the ET dataset since 2025-01-01, through yesterday IST.

Google rate-limits per IP (429 observed after ~100 requests on one IP), so
the work is sharded by day across machines: `--shard I --num-shards N`
assigns day D to the worker with D.toordinal() % N == I. Each worker keeps
one thread per IP by default (`--workers` raises it at your own risk).

Per day, topical queries hit news.google.com/rss/search with after:/before:
bounds; items are post-filtered to the target day (Google snaps RSS pubDates
to 07:00 GMT == midday IST, so the GMT date equals the IST date), deduped by
normalized title, and saved as one resumable jsonl per day. The " - Outlet"
suffix is split off into an `outlet` field; `link` stays a Google News
redirect URL. Queries are finance-topical, so this layer is market-news
biased rather than a full newspaper archive like the ET dataset.

Env overrides (used by the Kaggle/Colab wrappers): START, END, SHARD,
NUM_SHARDS, WORKERS, GAP_S, OUT_DIR, COVERED_DIR, COVERED_FILE.

Usage:
  python src/data/download_market_news.py                     # default window
  python src/data/download_market_news.py --start 2025-06-20 --end 2025-06-22
  python src/data/download_market_news.py --shard 0 --num-shards 2
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

_p = Path(__file__).resolve().parents
ROOT = _p[2] if len(_p) > 2 else _p[0]  # repo root locally, /content on Colab
OUT = ROOT / "data" / "raw" / "market_news"
ET_COVERED = ROOT / "data" / "kaggle" / "et_abhiaero"
IST = ZoneInfo("Asia/Kolkata")
GAP_S = 2.5
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
GNEWS = "https://news.google.com/rss/search"
QUERIES = [
    "sensex OR nifty",
    '"stock market" OR "share market"',
    'RBI OR "repo rate" OR inflation',
    'IPO OR "quarterly results" OR earnings',
    'FII OR FPI OR "foreign investors"',
    "rupee OR GDP OR economy OR SEBI",
]
ITEM_RE = re.compile(r"<item>(.*?)</item>", re.S)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)
LINK_RE = re.compile(r"<link>(.*?)</link>", re.S)
PUB_RE = re.compile(r"<pubDate>(.*?)</pubDate>", re.S)
OUTLET_RE = re.compile(r"\s+-\s+([^-\s][^-]*)$")

_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(msg, flush=True)


def new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/rss+xml,text/xml",
                      "Accept-Language": "en-IN,en;q=0.9"})
    return s


def covered_days(covered_dir=None, covered_file=None) -> set:
    """Days already present in the ET Kaggle dataset (breadcrumb parse)."""
    days = set()
    if covered_file:
        for line in Path(covered_file).read_text().split():
            days.add(datetime.strptime(line, "%Y-%m-%d").date())
        return days
    d = Path(covered_dir) if covered_dir else ET_COVERED
    if not d.exists():
        return days
    for csv in sorted(d.glob("*.csv")):
        df = pd.read_csv(csv)
        dt = pd.to_datetime(
            df["Archive"].str.extract(r">\s*(\d{1,2} \w{3}, \d{4})$")[0],
            format="%d %b, %Y", errors="coerce",
        ).dropna()
        days.update(dt.dt.date.tolist())
    return days


def fetch_day(day, gap):
    s = new_session()
    rows, seen = [], set()
    for q in QUERIES:
        url = (f"{GNEWS}?q=" + requests.utils.quote(f"{q} after:{day - timedelta(days=1)} "
                                                   f"before:{day + timedelta(days=1)}")
               + "&hl=en-IN&gl=IN&ceid=IN:en")
        r = s.get(url, timeout=30)
        r.raise_for_status()
        for item in ITEM_RE.findall(r.text):
            mt, ml, mp = TITLE_RE.search(item), LINK_RE.search(item), PUB_RE.search(item)
            if not (mt and mp):
                continue
            try:
                dt = parsedate_to_datetime(mp.group(1)).astimezone(IST)
            except (TypeError, ValueError):
                continue
            if dt.date() != day:
                continue
            title = re.sub(r"\s+", " ", mt.group(1)).strip()
            outlet = None
            m = OUTLET_RE.search(title)
            if m:
                outlet = m.group(1).strip()
                if outlet == "Google News":  # malformed suffix; keep full title
                    outlet = None
                else:
                    title = title[: m.start()].strip()
            key = re.sub(r"\W+", "", title.lower())
            if not title or key in seen:
                continue
            seen.add(key)
            rows.append({"date": day.isoformat(), "headline": title,
                         "outlet": outlet,
                         "link": ml.group(1).strip() if ml else None,
                         "query": q, "source": "google_news_rss"})
        time.sleep(gap)
    return rows


def run_day(day, gap):
    """Fetch one day with backoff; write its jsonl. Returns (day, status)."""
    for attempt in range(5):
        try:
            rows = fetch_day(day, gap)
            with open(OUT / f"{day.isoformat()}.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return day, "ok" if rows else "empty"
        except Exception as e:
            wait = min(20 * (attempt + 1), 90)
            with _print_lock:
                print(f"  {day} attempt {attempt+1}: {str(e)[:80]} — wait {wait}s", flush=True)
            time.sleep(wait)
    return day, "failed"


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=os.environ.get("START", "2025-01-01"))
    ap.add_argument("--end", default=os.environ.get("END") or
                    (datetime.now(IST) - timedelta(days=1)).date().isoformat())
    ap.add_argument("--include-covered", action="store_true")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SHARD", 0)))
    ap.add_argument("--num-shards", type=int, default=int(os.environ.get("NUM_SHARDS", 1)))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", 1)))
    ap.add_argument("--gap", type=float, default=float(os.environ.get("GAP_S", GAP_S)))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", str(OUT)))
    ap.add_argument("--covered-dir", default=os.environ.get("COVERED_DIR", str(ET_COVERED)))
    ap.add_argument("--covered-file", default=os.environ.get("COVERED_FILE"))
    args = ap.parse_args()

    OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    skip = set() if args.include_covered else covered_days(args.covered_dir, args.covered_file)
    todo = [(start + timedelta(days=i)) for i in range((end - start).days + 1)
            if (start + timedelta(days=i)) not in skip
            and not (OUT / f"{(start + timedelta(days=i)).isoformat()}.jsonl").exists()
            and (start + timedelta(days=i)).toordinal() % args.num_shards == args.shard]
    print(f"shard {args.shard}/{args.num_shards}, workers={args.workers}, gap={args.gap}s | "
          f"window {start} -> {end}, {len(skip)} covered, {len(todo)} to fetch", flush=True)

    failed, empty, done = [], 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_day, d, args.gap): d for d in todo}
        for fut in as_completed(futs):
            day, status = fut.result()
            done += 1
            if status == "failed":
                failed.append(day)
            elif status == "empty":
                empty += 1
            if done % 20 == 0 or done == len(todo):
                log(f"[{done}/{len(todo)}] latest {day}: {status}, empty_days={empty}, "
                    f"failed={len(failed)}")

    if failed:
        print(f"FAILED ({len(failed)}), re-run to retry: {sorted(failed)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
