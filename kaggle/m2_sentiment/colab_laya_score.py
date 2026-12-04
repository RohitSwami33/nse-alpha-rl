"""M2 sentiment scoring — Colab edition (T4).

Identical scoring logic to kaggle/m2_sentiment/kernel.py v5, but inputs come
from the private Kaggle datasets (downloaded via kaggle.json on the VM) and
the trading calendar from trading_opens.csv instead of the hourly parquet.

Run on the VM: nohup python3 /content/colab_laya_score.py > /content/laya.log 2>&1 &
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

IN = Path("/content/in")
WORK = Path("/content/out")
WORK.mkdir(parents=True, exist_ok=True)
MAX_CHARS = 400

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

# ---- fetch private Kaggle datasets ----
os.environ["KAGGLE_CONFIG_DIR"] = "/content"
for slug in ("roronoazoro3008/m1-announcements", "roronoazoro3008/m1-news-et-gnews"):
    log(f"downloading {slug}")
    subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download",
                    slug, "-p", str(IN), "--unzip"], check=True, timeout=1800)
log("datasets downloaded")

import glob
F_ANN = IN / "announcements.parquet"
F_ET = sorted(glob.glob(str(IN / "economic_times_headlines_*.csv")))
F_GN = sorted(glob.glob(str(IN / "market_news_*.jsonl")))
F_CAL = Path("/content/trading_opens.csv")

import numpy as np
import pandas as pd
import torch

log(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
    f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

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

gn = pd.concat([pd.read_json(p, lines=True) for p in F_GN], ignore_index=True)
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

# ---- trading calendar & availability ----
opens = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(F_CAL)["open_ts"])).sort_values()
dates = df["published_ts"].dt.normalize()
idx = opens.searchsorted(dates, side="right")
next_open = pd.Series(
    np.where(idx < len(opens), opens[np.minimum(idx, len(opens) - 1)], pd.NaT),
    index=df.index,
)
df["available_from"] = np.where(df["source"] == "ann", df["published_ts"], next_open)
df["available_from"] = pd.to_datetime(df["available_from"])
log(f"availability aligned; NaT: {df['available_from'].isna().sum()}")

# ---- FinBERT (baseline) ----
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
df["fb_score"] = df["fb_pos"] - df["fb_neg"]
log(f"finbert done; fb_score mean={df['fb_score'].mean():.3f}")

# ---- Laya (choice question, per-item; verified result shape) ----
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
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "laya"],
                   check=True, timeout=600)
    log("laya package installed")
    from laya import Router
    router = Router(preload=True)
    log("laya router loaded")
    texts = df["text"].tolist()

    res = router.predict({"text": texts[0]}, QUESTIONS)
    log(f"laya single returns {type(res).__name__}: {repr(res)[:400]}")

    t0b = time.time()
    for t in texts[:100]:
        router.predict({"text": t}, QUESTIONS)
    rate = (time.time() - t0b) / 100
    log(f"laya bench: {rate*1000:.0f} ms/item, ETA {rate*len(texts)/60:.0f} min")

    done = parsed = 0
    for pos in range(0, len(texts), 1000):
        chunk_idx = df.index[pos:pos + 1000]
        res = [router.predict({"text": texts[i]}, QUESTIONS) for i in chunk_idx]
        for i, r in zip(chunk_idx, res):
            try:
                if isinstance(r, dict) and "answers" in r:
                    r = r["answers"]
                if isinstance(r, dict) and "market_sentiment" in r:
                    r = r["market_sentiment"]
                p = r.get("probabilities") or {} if isinstance(r, dict) else {}
                label = r.get("choice") if isinstance(r, dict) else None
                conf = (r.get("answer_confidence") if isinstance(r, dict) else None)
                df.at[i, "laya_label"] = label
                df.at[i, "laya_conf"] = conf
                if isinstance(p, dict) and p:
                    df.at[i, "laya_score"] = float(p.get("positive", 0) - p.get("negative", 0))
                parsed += (df.at[i, "laya_label"] is not None)
            except Exception:
                continue
        done += len(chunk_idx)
        if done == 200:  # fail fast: abort before burning hours on a parse bug
            frac = parsed / done
            log(f"laya parse check @200: {frac:.0%} parsed; sample "
                f"label={df.at[df.index[0], 'laya_label']} "
                f"score={df.at[df.index[0], 'laya_score']}")
            if frac < 0.9:
                raise RuntimeError(f"laya parse regression: only {frac:.0%} parsed")
        if done % 20_000 == 0:
            log(f"laya {done}/{len(texts)}")
    log(f"laya done on {len(texts)} items, parsed={parsed}")
except Exception as e:
    log(f"LAYA FAILED ({type(e).__name__}: {str(e)[:150]}) — continuing with finbert only")

df.drop(columns=["norm"]).to_parquet(WORK / "items_scored.parquet", index=False)
meta = {"items": int(len(df)),
        "laya_scored": int(df["laya_label"].notna().sum()),
        "runtime_s": time.time() - t0}
(WORK / "run_meta.json").write_text(json.dumps(meta, indent=2))
log(f"DONE {meta}")
