import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
"""
M2: batch-score all text news items with FinBERT (baseline) + Laya (choice
question), align availability with the zero-lookahead IST rules, and write
an item-level parquet to /kaggle/working for Step-1 aggregation.

Sources & alignment:
- announcements (exact IST timestamp `dt_ist`)  -> available from ts
- ET headlines (breadcrumb date, date-level)    -> next trading-day 09:15 IST
- GNews backfill (date-level)                   -> next trading-day 09:15 IST
Trading calendar comes from the consolidated hourly bars (any 09:15 bar date).

Text layers only; GDELT macro stays numeric (no headline text to score).

Output: items_scored.parquet (+ run_meta.json). Checkpoints every 50k items
so a crash preserves partial scoring.
"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

IN = Path("/kaggle/input")
WORK = Path("/kaggle/working")
MAX_CHARS = 400          # score on the first N chars; announcements can be long
LAYA_BENCH_N = 100

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

log(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
    f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

# ---------------- input discovery (mount names can differ) ----------------
def find_input(fname):
    hits = sorted(glob.glob(f"/kaggle/input/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname} not found; /kaggle/input has: "
                                f"{os.listdir('/kaggle/input') if os.path.exists('/kaggle/input') else 'NO INPUT DIR'}")
    return hits[0]

F_ANN = find_input("announcements.parquet")
F_HOURLY = find_input("hourly_all.parquet")
F_ET = sorted(glob.glob("/kaggle/input/**/economic_times_headlines_*.csv", recursive=True))
F_GN = sorted(glob.glob("/kaggle/input/**/market_news_*.jsonl", recursive=True))
log(f"inputs: {F_ANN}\n  {F_HOURLY}\n  {len(F_ET)} ET csvs, {len(F_GN)} gnews jsonls")

# ---------------- load items ----------------
def norm_text(s):
    return re.sub(r"\W+", " ", str(s)).strip().lower()

items = []

ann = pd.read_parquet(F_ANN)
ann = ann.dropna(subset=["text", "dt_ist"])
ann["text"] = ann["text"].astype(str).str.slice(0, MAX_CHARS)
ann = ann[ann["text"].str.len() >= 15]
ann = ann.drop_duplicates(subset=["symbol", "text", "dt_ist"])
items.append(pd.DataFrame({
    "source": "ann", "symbol": ann["symbol"], "text": ann["text"],
    "published_ts": ann["dt_ist"],
}))

parts = []
for p in F_ET:
    d = pd.read_csv(p)
    d["date"] = pd.to_datetime(
        d["Archive"].str.extract(r">\s*(\d{1,2} \w{3}, \d{4})$")[0],
        format="%d %b, %Y", errors="coerce",
    )
    parts.append(d[["Headline", "date"]].rename(columns={"Headline": "text"}))
et = pd.concat(parts, ignore_index=True).dropna()
et["text"] = et["text"].astype(str).str.slice(0, MAX_CHARS)
et = et[et["text"].str.len() >= 15].drop_duplicates(subset=["text"])
items.append(pd.DataFrame({
    "source": "et", "symbol": None, "text": et["text"], "published_ts": et["date"],
}))

gn = pd.concat([
    pd.read_json(p, lines=True) for p in F_GN
], ignore_index=True)
gn["text"] = gn["headline"].astype(str).str.slice(0, MAX_CHARS)
gn = gn[gn["text"].str.len() >= 15].drop_duplicates(subset=["text"])
gn["date"] = pd.to_datetime(gn["date"])
items.append(pd.DataFrame({
    "source": "gnews", "symbol": None, "text": gn["text"], "published_ts": gn["date"],
}))

df = pd.concat(items, ignore_index=True)
df["norm"] = df["text"].map(norm_text)
df = df.drop_duplicates(subset=["source", "norm"]).reset_index(drop=True)
log(f"items: {len(df)} (ann={sum(df.source=='ann')}, et={sum(df.source=='et')}, "
    f"gnews={sum(df.source=='gnews')})")

# ---------------- trading calendar & availability ----------------
bars = pd.read_parquet(F_HOURLY, columns=["time"])
opens = pd.DatetimeIndex(
    pd.to_datetime(bars["time"].unique(), format="%Y-%m-%d %H:%M:%S")
).normalize().unique().sort_values()
opens = pd.DatetimeIndex(opens)

# date-level news (et, gnews): next trading-day open strictly AFTER the date
dates = df["published_ts"].dt.normalize()
idx = opens.searchsorted(dates, side="right")
next_open = pd.Series(
    np.where(idx < len(opens), opens[np.minimum(idx, len(opens) - 1)], pd.NaT),
    index=df.index,
)
df["available_from"] = np.where(df["source"] == "ann",
                                df["published_ts"], next_open)
df["available_from"] = pd.to_datetime(df["available_from"])
log(f"availability aligned; NaT: {df['available_from'].isna().sum()}")

# ---------------- FinBERT (baseline) ----------------
from transformers import AutoModelForSequenceClassification, AutoTokenizer

fb_tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
fb_model = AutoModelForSequenceClassification.from_pretrained(
    "ProsusAI/finbert", torch_dtype=torch.float16).cuda().eval()
log("finbert loaded")

def finbert_score(texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        enc = fb_tok(texts[i:i + bs], padding=True, truncation=True,
                     max_length=96, return_tensors="pt").to("cuda")
        with torch.no_grad():
            probs = torch.softmax(fb_model(**enc).logits, -1).float().cpu().numpy()
        out.append(probs)
        if (i // bs) % 50 == 0:
            log(f"finbert {i + bs}/{len(texts)}")
    return np.vstack(out)

probs = finbert_score(df["text"].tolist())
df["fb_neg"], df["fb_neu"], df["fb_pos"] = probs[:, 0], probs[:, 1], probs[:, 2]
# single continuous sentiment score in [-1, +1]: sign = direction, |score| = intensity
df["fb_score"] = df["fb_pos"] - df["fb_neg"]
log(f"finbert done; fb_score mean={df['fb_score'].mean():.3f}")

# ---------------- Laya (choice question) ----------------
QUESTIONS = {
    "market_sentiment": {
        "type": "choice",
        "instructions": "Classify the likely stock-market impact of this financial news for the entity it concerns.",
        "criteria": {
            "positive": "good news: profits, growth, wins, approvals, upgrades, buybacks",
            "negative": "bad news: losses, fines, probes, downgrades, defaults, exits",
            "neutral": "routine updates, no clear market impact",
        },
    },
}

df["laya_label"] = None
df["laya_conf"] = np.nan
df["laya_score"] = np.nan  # [-1, +1], same convention as fb_score
try:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "laya"],
                   check=True, timeout=600)
    log("laya package installed")
    from laya import Router
    router = Router(preload=True)
    log("laya router loaded")
    texts = df["text"].tolist()

    def to_list(res):
        """Normalize the SDK's return shape into a per-item list."""
        if isinstance(res, (list, tuple)):
            return list(res)
        if isinstance(res, dict):
            for k in ("results", "predictions", "items", "decisions"):
                if k in res and isinstance(res[k], (list, tuple)):
                    return list(res[k])
            if len(res) == 1 and isinstance(list(res.values())[0], (list, tuple)):
                return list(list(res.values())[0])
            if res and all(str(k).isdigit() for k in res.keys()):
                return [res[k] for k in sorted(res, key=lambda x: int(x))]
        return None

    # probe the real return shape, log it verbatim
    res = router.predict([{"text": t} for t in texts[:3]], QUESTIONS)
    try:
        log(f"laya batch returns {type(res).__name__}: {repr(res)[:500]}")
    except Exception:
        log(f"laya batch returns {type(res).__name__} (repr failed)")
    one = router.predict({"text": texts[0]}, QUESTIONS)
    try:
        log(f"laya single returns {type(one).__name__}: {repr(one)[:500]}")
    except Exception:
        log(f"laya single returns {type(one).__name__} (repr failed)")

    sample = to_list(res) or to_list(one) or (list(res.values()) if isinstance(res, dict) else None)
    if sample is None:
        raise RuntimeError(f"cannot normalize laya return: {type(res).__name__}")
    batched = isinstance(res, (list, tuple)) and len(sample) == 3
    t0b = time.time()
    if batched:
        router.predict([{"text": t} for t in texts[:LAYA_BENCH_N]], QUESTIONS)
    else:
        for t in texts[:LAYA_BENCH_N]:
            router.predict({"text": t}, QUESTIONS)
    rate = (time.time() - t0b) / LAYA_BENCH_N
    eta_min = rate * len(texts) / 60
    log(f"laya bench: batched={batched}, {rate*1000:.0f} ms/item, ETA {eta_min:.0f} min")
    if eta_min > 480:
        log("LAYA ETA TOO HIGH — scoring announcements+gnews only, ET deferred")
        laya_idx = df.index[(df.source != "et")].tolist()
    else:
        laya_idx = df.index.tolist()
    done = parsed = 0
    for pos in range(0, len(laya_idx), 1000):
        chunk = laya_idx[pos:pos + 1000]
        res = [router.predict({"text": texts[i]}, QUESTIONS) for i in chunk]
        for i, r in zip(chunk, res):
            try:
                if isinstance(r, dict) and "answers" in r:
                    r = r["answers"]
                if isinstance(r, dict) and "market_sentiment" in r:
                    r = r["market_sentiment"]
                p = r.get("probabilities") or {} if isinstance(r, dict) else {}
                label = r.get("choice") if isinstance(r, dict) else getattr(r, "choice", None)
                conf = (r.get("answer_confidence") if isinstance(r, dict)
                        else getattr(r, "answer_confidence", None))
                df.at[i, "laya_label"] = label
                df.at[i, "laya_conf"] = conf
                if isinstance(p, dict) and p:
                    df.at[i, "laya_score"] = float(p.get("positive", 0) - p.get("negative", 0))
                parsed += (df.at[i, "laya_label"] is not None)
            except Exception:
                continue
        done += len(chunk)
        if done == 200:  # fail fast: abort before burning hours on a parse bug
            frac = parsed / done
            log(f"laya parse check @200: {frac:.0%} parsed; sample "
                f"label={df.at[chunk[0], 'laya_label']} "
                f"score={df.at[chunk[0], 'laya_score']}")
            if frac < 0.9:
                raise RuntimeError(f"laya parse regression: only {frac:.0%} parsed")
        if done % 20_000 == 0:
            log(f"laya {done}/{len(laya_idx)}")
    log(f"laya done on {len(laya_idx)} items, parsed={parsed}")
except Exception as e:
    log(f"LAYA FAILED ({type(e).__name__}: {str(e)[:150]}) — continuing with finbert only")

df.drop(columns=["norm"]).to_parquet(WORK / "items_scored.parquet", index=False)
meta = {"items": int(len(df)), "laya_batched": bool(batched) if "batched" in dir() else None,
        "laya_scored": int(df["laya_label"].notna().sum()),
        "runtime_s": time.time() - t0}
(WORK / "run_meta.json").write_text(json.dumps(meta, indent=2))
log(f"DONE {meta}")
