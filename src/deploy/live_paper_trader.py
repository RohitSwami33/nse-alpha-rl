"""Live Paper Trader for NSE Intraday MIS (<= 2 trades/day, Rs 1,000 start).

Runs ultra-lightweight (pure NumPy + LightGBM + yfinance + Free Live News/GDELT, ~185 MB RAM):
  - 08:30 IST: Pre-market startup & cache warmup (Nifty 500 yfinance + GDELT + RSS + BSE filings)
  - 09:15..15:14 IST: Periodic bar & live news polling every 15 mins (zero burst)
  - 15:15:15 IST: Evaluates completed bar_index==5 (14:15->15:15) across 82 features + M4_ResMLP_v1,
                  scores `LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC` (plus `TabEns_CEM`),
                  selects 1 Long + 1 Short (<= 2 trades/day) passing liquid >=Rs 2Cr non-circuit filter
  - 15:28:30 IST: Fetches square-off prices, marks realized PnL net of Indian MIS charges & 4bp slippage
  - 15:35:00 IST: Saves daily ledger & exits cleanly until next day's 08:30 IST systemd/cron trigger.

Usage:
  python -m src.deploy.live_paper_trader --mode daemon
  python -m src.deploy.live_paper_trader --mode snapshot   # Immediate single live signal test now
"""
import argparse
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
import io
import json
import os
from pathlib import Path
import re
import time
import zipfile
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parents[2]
ART = Path(os.environ.get("TRADER_ART_DIR", ROOT / "deploy" / "artifacts"))
LOGS = Path(os.environ.get("TRADER_LOG_DIR", ROOT / "deploy" / "logs"))
LOGS.mkdir(parents=True, exist_ok=True)

BAR_STARTS = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]
BAR_IDX_MAP = {t: i for i, t in enumerate(BAR_STARTS)}
STAT_SLIP_RT = (0.003 + 0.025 + 2 * 0.003 + 2 * 0.0001 + 0.18 * (2 * 0.003 + 2 * 0.0001) + 2 * 0.02) / 100.0
TOKEN_RE = re.compile(r"[a-z0-9%]+")
ITEM_RE = re.compile(r"<item>(.*?)</item>", re.S)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)
PUB_RE = re.compile(r"<pubDate>(.*?)</pubDate>", re.S)

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
GNEWS_QUERIES = [
    "sensex OR nifty",
    '"stock market" OR "share market"',
    'RBI OR "repo rate" OR inflation',
    'IPO OR "quarterly results" OR earnings',
    'FII OR FPI OR "foreign investors"',
    "rupee OR GDP OR economy OR SEBI",
]


def log(msg: str):
    ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts} IST] {msg}"
    print(line, flush=True)
    with open(LOGS / f"trader_{datetime.now(IST):%Y-%m-%d}.log", "a") as f:
        f.write(line + "\n")


# ---------------- Sentiment Surrogate (Laya Ridge in NumPy) ----------------
def score_laya_surrogate(texts: list[str], w: np.ndarray, bias: float, n_buckets: int) -> np.ndarray:
    if not texts:
        return np.zeros(0, dtype=np.float32)
    out = np.empty(len(texts), dtype=np.float32)
    for i, txt in enumerate(texts):
        toks = TOKEN_RE.findall(str(txt).lower())
        if not toks:
            out[i] = float(bias)
            continue
        feats = list(toks) + [f"{a}_{b}" for a, b in zip(toks[:-1], toks[1:])]
        s = 0.0
        for f in feats:
            h = 2166136261
            for ch in f.encode("utf-8"):
                h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
            s += float(w[h % n_buckets])
        out[i] = float(np.clip(s / np.sqrt(len(feats)) + bias, -1.0, 1.0))
    return out


def norm_company(s: str) -> str:
    s = re.sub(r"\b(limited|ltd|india|industries|corporation|corp|enterprises|the)\b", "", str(s).lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


# ---------------- Live Data Fetchers ----------------
def fetch_live_gnews(hours_back: int = 48) -> pd.DataFrame:
    rows, seen = [], set()
    now_ist = datetime.now(IST)
    cutoff = now_ist - timedelta(hours=hours_back)
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA, "Accept": "application/rss+xml,text/xml"})
    for q in GNEWS_QUERIES:
        try:
            url = (f"https://news.google.com/rss/search?q={requests.utils.quote(q + ' when:2d')}"
                   "&hl=en-IN&gl=IN&ceid=IN:en")
            r = sess.get(url, timeout=12)
            if r.status_code != 200:
                continue
            for item in ITEM_RE.findall(r.text):
                mt, mp = TITLE_RE.search(item), PUB_RE.search(item)
                if not (mt and mp):
                    continue
                try:
                    dt = parsedate_to_datetime(mp.group(1)).astimezone(IST)
                except Exception:
                    continue
                if dt < cutoff or dt > now_ist + timedelta(minutes=5):
                    continue
                title = re.sub(r"<[^>]+>", "", mt.group(1)).strip()
                k = re.sub(r"\W+", " ", title.lower()).strip()
                if k and k not in seen:
                    seen.add(k)
                    rows.append({"ts": dt.replace(tzinfo=None), "text": title[:400]})
        except Exception as e:
            log(f"GNews query warn ({q[:18]}): {str(e)[:60]}")
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ts", "text"])


def fetch_live_announcements(norm_to_sym: dict[str, str], sym_set: set[str], days_back: int = 1) -> pd.DataFrame:
    """Fetch live corporate announcements from NSE (direct symbol) + BSE (company-name match)."""
    rows, seen = [], set()
    now_ist = datetime.now(IST)
    cutoff = (now_ist - timedelta(days=days_back)).replace(tzinfo=None)

    # 1. NSE corporate announcements endpoint (direct symbol + timestamp)
    try:
        ns = requests.Session()
        ns.headers.update({"User-Agent": UA, "Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"})
        ns.get("https://www.nseindia.com", timeout=10)
        nr = ns.get("https://www.nseindia.com/api/corporate-announcements?index=equities", timeout=12)
        if nr.status_code == 200 and nr.text.strip().startswith("["):
            for it in nr.json():
                sym = str(it.get("symbol", "")).strip()
                if sym not in sym_set:
                    continue
                try:
                    dt = datetime.strptime(it["an_dt"], "%d-%b-%Y %H:%M:%S")
                except Exception:
                    continue
                if dt < cutoff:
                    continue
                txt = f"{it.get('desc') or ''} {it.get('attchmntText') or ''}".strip()[:400]
                if txt and (sym, txt[:80]) not in seen:
                    seen.add((sym, txt[:80]))
                    rows.append({"symbol": sym, "ts": dt, "text": txt})
    except Exception as e:
        log(f"NSE ann warn: {str(e)[:60]}")

    # 2. BSE India announcements API (Azure/datacenter-friendly fallback & supplement)
    prev_d = (now_ist - timedelta(days=days_back)).strftime("%Y%m%d")
    to_d = now_ist.strftime("%Y%m%d")
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA, "Referer": "https://www.bseindia.com/", "Origin": "https://www.bseindia.com"})
    for page in range(1, 12):
        try:
            url = (
                "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
                f"?pageno={page}&strCat=-1&strPrevDate={prev_d}&strScrip=&strSearch=P"
                f"&strToDate={to_d}&strType=C&subcategory=-1"
            )
            r = sess.get(url, timeout=10)
            if r.status_code != 200 or not r.text.strip().startswith("{"):
                break
            tbl = r.json().get("Table") or []
            if not tbl:
                break
            for it in tbl:
                comp = norm_company(it.get("SLONGNAME", ""))
                sym = norm_to_sym.get(comp)
                if not sym and len(comp) >= 5:
                    sym = next((s for k, s in norm_to_sym.items() if len(k) >= 5 and (comp == k or comp.startswith(k + " "))), None)
                if not sym:
                    continue
                dt_raw = it.get("DissemDT") or it.get("NEWS_DT") or it.get("DT_TM")
                try:
                    dt = pd.to_datetime(dt_raw).to_pydatetime().replace(tzinfo=None)
                except Exception:
                    continue
                txt = f"{it.get('HEADLINE') or ''} {it.get('NEWSSUB') or ''}".strip()[:400]
                if txt and (sym, txt[:80]) not in seen:
                    seen.add((sym, txt[:80]))
                    rows.append({"symbol": sym, "ts": dt, "text": txt})
            time.sleep(0.35)
        except Exception as e:
            log(f"BSE ann warn p{page}: {str(e)[:60]}")
            break
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["symbol", "ts", "text"])


def fetch_live_gdelt() -> dict[str, float]:
    """Fetch latest GDELT v2 15-min export batch & scale identically to step1_panel."""
    fallback = {
        "gd_evt_count_48h": 26301.0,
        "gd_tone_48h": -0.000301,
        "gd_goldstein_48h": -0.000322,
        "gd_conflict_share": 0.658544,
        "gd_poli_share": 0.013057,
    }
    try:
        r = requests.get("http://data.gdeltproject.org/gdeltv2/lastupdate.txt", timeout=10)
        urls = [ln.split()[2] for ln in r.text.strip().splitlines() if "export.CSV.zip" in ln]
        if not urls:
            return fallback
        z = zipfile.ZipFile(io.BytesIO(requests.get(urls[0], timeout=15).content))
        df = pd.read_csv(z.open(z.namelist()[0]), sep="\t", header=None,
                         usecols=[26, 29, 30, 31, 34], dtype=str)
        quad = pd.to_numeric(df[29], errors="coerce").fillna(0).astype(int)
        gold = pd.to_numeric(df[30], errors="coerce").fillna(0.0)
        ment = pd.to_numeric(df[31], errors="coerce").fillna(1.0).clip(lower=1.0)
        tone = pd.to_numeric(df[34], errors="coerce").fillna(0.0)
        n = max(len(df), 1)
        # Match historical India/macro 48h GDELT subset scale (~26,300 events / 48h)
        evt_48h = max(n * 40.0, 5000.0)
        tone_w = float((tone * ment).sum() / ment.sum())
        gold_m = float(gold.mean())
        return {
            "gd_evt_count_48h": float(np.clip(evt_48h, 5000.0, 80000.0)),
            "gd_tone_48h": float(tone_w / max(evt_48h * 0.5, 1.0)),
            "gd_goldstein_48h": float(gold_m / max(evt_48h * 0.5, 1.0)),
            "gd_conflict_share": float(quad.isin([3, 4]).mean()),
            "gd_poli_share": float(df[26].fillna("").str.startswith("12").mean()),
        }
    except Exception as e:
        log(f"GDELT fallback used: {str(e)[:60]}")
        return fallback


def fetch_yfinance_hourly(symbols: list[str], period: str = "25d", chunk_size: int = 50) -> pd.DataFrame:
    frames = []
    for i in range(0, len(symbols), chunk_size):
        batch = [f"{s}.NS" for s in symbols[i:i + chunk_size]]
        try:
            raw = yf.download(batch, period=period, interval="60m",
                              progress=False, threads=True, group_by="ticker", auto_adjust=False)
            if raw is None or raw.empty:
                continue
            for yf_sym in batch:
                sym = yf_sym[:-3]
                try:
                    sub = raw[yf_sym] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    if sub.empty:
                        continue
                    sub = sub.copy()
                    idx = sub.index
                    if idx.tz is None:
                        idx = idx.tz_localize(IST)
                    else:
                        idx = idx.tz_convert(IST)
                    sub["time"] = idx.tz_localize(None)
                    sub["symbol"] = sym
                    sub.columns = ["open", "high", "low", "close", "volume", "time", "symbol"]
                    frames.append(sub.reset_index(drop=True))
                except Exception:
                    continue
        except Exception as e:
            log(f"yfinance chunk {i} warn: {str(e)[:60]}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["hhmm"] = df["time"].dt.strftime("%H:%M")
    df = df[df["hhmm"].isin(BAR_IDX_MAP)].copy()
    df["date"] = df["time"].dt.normalize()
    df["bar_index"] = df["hhmm"].map(BAR_IDX_MAP).astype(np.int16)
    df["bar_duration_mins"] = np.where(df["bar_index"] == 6, 15.0, 60.0).astype(np.float32)
    return df.drop(columns=["hhmm"]).sort_values(["symbol", "time"]).drop_duplicates(["symbol", "time"]).reset_index(drop=True)


# ---------------- Feature Engineering & Inference ----------------
def decay_into_panel(bars: pd.DataFrame, ann_df: pd.DataFrame, mkt_df: pd.DataFrame, gd: dict[str, float]) -> pd.DataFrame:
    hl = {"2h": 2.0, "6h": 6.0, "24h": 24.0}
    horizon_s = 48 * 3600.0
    for k in hl:
        bars[f"ann_dec_{k}"] = 0.0
        bars[f"mkt_dec_{k}"] = 0.0
    bars["ann_count"] = 0.0
    bars["mkt_count"] = 0.0

    # Market news broadcast across unique bar timestamps
    if not mkt_df.empty:
        slots = bars[["time", "date", "bar_index"]].drop_duplicates().sort_values("time").reset_index(drop=True)
        st = slots["time"].to_numpy(dtype="datetime64[s]")
        it = pd.to_datetime(mkt_df["ts"]).to_numpy(dtype="datetime64[s]")
        isc = mkt_df["score"].to_numpy(dtype=np.float64)
        right = np.searchsorted(st, it, side="right")
        end = np.searchsorted(st, it + np.timedelta64(48, "h"), side="right")
        cnt = np.zeros(len(st), dtype=np.float32)
        decs = {k: np.zeros(len(st), dtype=np.float32) for k in hl}
        for j in range(len(it)):
            a, b = right[j], end[j]
            if b <= a:
                continue
            dt_h = (st[a:b] - it[j]).astype("timedelta64[s]").astype(np.float64) / 3600.0
            cnt[a:b] += 1.0
            for k, h in hl.items():
                decs[k][a:b] += (np.power(0.5, dt_h / h) * isc[j]).astype(np.float32)
        slots["mkt_count"] = cnt
        for k in hl:
            slots[f"mkt_dec_{k}"] = decs[k]
        bars = bars.drop(columns=["mkt_count"] + [f"mkt_dec_{k}" for k in hl]).merge(
            slots[["time", "mkt_count"] + [f"mkt_dec_{k}" for k in hl]], on="time", how="left"
        )

    # Announcements per symbol
    if not ann_df.empty:
        for sym, gi in ann_df.groupby("symbol"):
            mask = bars["symbol"] == sym
            if not mask.any():
                continue
            pos = np.flatnonzero(mask.to_numpy())
            st = bars.loc[mask, "time"].to_numpy(dtype="datetime64[s]")
            it = pd.to_datetime(gi["ts"]).to_numpy(dtype="datetime64[s]")
            isc = gi["score"].to_numpy(dtype=np.float64)
            right = np.searchsorted(st, it, side="right")
            end = np.searchsorted(st, it + np.timedelta64(48, "h"), side="right")
            for j in range(len(it)):
                a, b = right[j], end[j]
                if b <= a:
                    continue
                dt_h = (st[a:b] - it[j]).astype("timedelta64[s]").astype(np.float64) / 3600.0
                bars.iloc[pos[a:b], bars.columns.get_loc("ann_count")] += 1.0
                for k, h in hl.items():
                    col_i = bars.columns.get_loc(f"ann_dec_{k}")
                    bars.iloc[pos[a:b], col_i] += (np.power(0.5, dt_h / h) * isc[j]).astype(np.float32)

    bars["ann_has_news"] = (bars["ann_count"] > 0).astype(np.float32)
    bars["mkt_has_news"] = (bars["mkt_count"] > 0).astype(np.float32)
    bars["et_unavailable"] = np.float32(0.0)
    for k, v in gd.items():
        bars[k] = np.float32(v)
    return bars


def build_features_and_score(bars: pd.DataFrame, target_date: pd.Timestamp, target_bar: int = 5):
    bars = bars.sort_values(["symbol", "time"]).reset_index(drop=True)
    bars["minutes_since_prev_bar"] = (
        bars.groupby("symbol")["time"].diff().dt.total_seconds() / 60.0
    ).fillna(1080.0).astype(np.float32)
    bars["log_ret_1h"] = np.log(bars["close"]).groupby(bars["symbol"]).diff().astype(np.float32)
    bars["rvol_1d"] = bars.groupby("symbol", sort=False)["log_ret_1h"].transform(
        lambda s: s.rolling(7, min_periods=4).std()
    ).astype(np.float32)
    bars["rvol_5d"] = bars.groupby("symbol", sort=False)["log_ret_1h"].transform(
        lambda s: s.rolling(35, min_periods=20).std()
    ).astype(np.float32)

    # Fix Yahoo Finance bar-0 0-volume glitch before computing vol_ratio_5d denominator
    vpm = (bars["volume"] / bars["bar_duration_mins"]).astype(np.float64)
    vpm_nz = vpm.where(vpm > 0, np.nan)
    vpm_base = vpm_nz.groupby(bars["symbol"]).transform(lambda s: s.rolling(35, min_periods=10).mean())
    bars["vol_ratio_5d"] = (vpm / vpm_base.replace(0.0, np.nan)).fillna(1.0).astype(np.float32)

    # M4_ResMLP_v1 inference on target timestamp (trailing 64 bars per symbol)
    mlp_npz = np.load(ART / "m4_mlp_numpy.npz")
    mlp_syms = json.loads((ART / "m4_mlp_syms.json").read_text())
    sym_id = {s: i for i, s in enumerate(mlp_syms)}
    mean_emb = mlp_npz["ticker_weight"].mean(axis=0)
    mlp_feats = [
        "log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
        "bar_duration_mins", "minutes_since_prev_bar",
        "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
        "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
        "et_unavailable", "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
        "gd_conflict_share", "gd_poli_share",
    ]
    bars_z = bars[["symbol", "time", "date", "bar_index"]].copy()
    raw_mat = bars[mlp_feats].to_numpy(np.float32)
    raw_mat = np.nan_to_num((raw_mat - mlp_npz["scaler_mean"]) / mlp_npz["scaler_std"], 0.0).astype(np.float32)

    # 82-feature tabular engineering (identical to train_64bar_suite.py)
    bars["ann_dec_6h_mean"] = (bars["ann_dec_6h"] / (bars["ann_count"] + 1.0)).astype(np.float32)
    bars["mkt_dec_6h_mean"] = (bars["mkt_dec_6h"] / (bars["mkt_count"] + 1.0)).astype(np.float32)
    bars["mkt_dec_24h_mean"] = (bars["mkt_dec_24h"] / (bars["mkt_count"] + 1.0)).astype(np.float32)

    gkey = ["date", "bar_index"]
    ret_clean = bars["log_ret_1h"].fillna(0.0).astype(np.float32)
    bars["_rc"] = ret_clean
    rg = bars.groupby("symbol", sort=False)["_rc"]
    for k in (1, 2, 3, 4, 5, 6, 7, 14, 21, 35, 63):
        bars[f"ret_lag_{k}"] = rg.shift(k).fillna(0.0).astype(np.float32)
    for w in (2, 4, 7, 14, 35, 64):
        bars[f"cum_ret_{w}"] = rg.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    bars["ret_mean_64"] = (bars["cum_ret_64"] / 64.0).astype(np.float32)
    bars["ret_std_64"] = rg.rolling(64, min_periods=8).std().reset_index(level=0, drop=True).fillna(0.01).astype(np.float32)
    bars["ret_min_64"] = rg.rolling(64, min_periods=1).min().reset_index(level=0, drop=True).astype(np.float32)
    bars["ret_max_64"] = rg.rolling(64, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
    bars["ret_z_64"] = ((ret_clean - bars["ret_mean_64"]) / (bars["ret_std_64"] + 1e-4)).astype(np.float32)
    bars["ret_vs_max64"] = (ret_clean - bars["ret_max_64"]).astype(np.float32)
    bars["ret_vs_min64"] = (ret_clean - bars["ret_min_64"]).astype(np.float32)

    vr_clean = bars["vol_ratio_5d"].fillna(1.0).astype(np.float32)
    bars["_vc"] = vr_clean
    vg = bars.groupby("symbol", sort=False)["_vc"]
    for k in (1, 2, 7, 14, 35):
        bars[f"vr_lag_{k}"] = vg.shift(k).fillna(1.0).astype(np.float32)
    bars["vr_mean_64"] = vg.rolling(64, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
    bars["vr_max_64"] = vg.rolling(64, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
    bars["vr_surge_64"] = (vr_clean - bars["vr_mean_64"]).astype(np.float32)
    rv1_g = bars.groupby("symbol", sort=False)["rvol_1d"]
    bars["rvol_1d_lag7"] = rv1_g.shift(7).fillna(0.0).astype(np.float32)
    bars["rvol_1d_lag35"] = rv1_g.shift(35).fillna(0.0).astype(np.float32)
    bars["rvol_ratio_1_5"] = (bars["rvol_1d"] / (bars["rvol_5d"] + 1e-4)).fillna(1.0).astype(np.float32)

    is_b5 = (bars["bar_index"] == 5).astype(np.float32)
    bars["is_b5"] = is_b5
    bars["b5_x_ret0"] = (is_b5 * ret_clean).astype(np.float32)
    bars["b5_x_cum7"] = (is_b5 * bars["cum_ret_7"]).astype(np.float32)
    bars["b5_x_vr"] = (is_b5 * vr_clean).astype(np.float32)
    bars["b5_x_retz64"] = (is_b5 * bars["ret_z_64"]).astype(np.float32)
    for base in ("log_ret_1h", "cum_ret_7", "cum_ret_64", "vol_ratio_5d", "rvol_1d"):
        bars[f"xs_rk_{base}"] = (bars.groupby(gkey)[base].rank(pct=True) - 0.5).fillna(0.0).astype(np.float32)

    ann_g = bars.groupby("symbol", sort=False)["ann_has_news"]
    annd_g = bars.groupby("symbol", sort=False)["ann_dec_6h"]
    mkt_g = bars.groupby("symbol", sort=False)["mkt_dec_6h_mean"]
    gd_g = bars.groupby("symbol", sort=False)["gd_tone_48h"]
    for w in (7, 21, 64):
        bars[f"ann_cnt_{w}"] = ann_g.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
        bars[f"ann_dec_sum_{w}"] = annd_g.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    bars["mkt_dec_mean_64"] = mkt_g.rolling(64, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
    bars["gd_tone_chg_14"] = (bars["gd_tone_48h"] - gd_g.shift(14).fillna(bars["gd_tone_48h"])).astype(np.float32)
    bars["ann_x_ret0"] = (bars["ann_has_news"] * ret_clean).astype(np.float32)
    bars["b5_x_ann6h"] = (is_b5 * bars["ann_dec_6h"]).astype(np.float32)
    bars["xs_rk_ann6h"] = (bars.groupby(gkey)["ann_dec_6h"].rank(pct=True) - 0.5).fillna(0.0).astype(np.float32)

    # Extract target cross-section
    tgt_mask = (bars["date"] == target_date) & (bars["bar_index"] == target_bar)
    if not tgt_mask.any():
        return pd.DataFrame()
    cs = bars.loc[tgt_mask].copy().reset_index(drop=True)

    # Run NumPy M4_ResMLP_v1 on trailing 64 bars per symbol in cs
    x_seqs, embs = [], []
    for sym in cs["symbol"].tolist():
        idxs = bars.index[bars["symbol"] == sym].to_numpy()
        t_pos = idxs[bars.loc[idxs, "date"].eq(target_date) & bars.loc[idxs, "bar_index"].eq(target_bar)][0]
        sym_pos = np.flatnonzero(idxs == t_pos)[0]
        if sym_pos < 63:
            pad = np.zeros((63 - sym_pos, len(mlp_feats)), dtype=np.float32)
            seq = np.vstack([pad, raw_mat[idxs[:sym_pos + 1]]])
        else:
            seq = raw_mat[idxs[sym_pos - 63:sym_pos + 1]]
        x_seqs.append(seq)
        embs.append(mlp_npz["ticker_weight"][sym_id[sym]] if sym in sym_id else mean_emb)
    X_seq = np.stack(x_seqs).astype(np.float32)
    t_emb = np.stack(embs).astype(np.float32)

    def silu(x): return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    def ln(x, w, b):
        mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + 1e-5) * w + b

    tm = (X_seq.transpose(0, 2, 1) @ mlp_npz["time_mix_weight"].T + mlp_npz["time_mix_bias"]).reshape(len(X_seq), -1)
    inp = np.concatenate([X_seq[:, -1, :], tm], axis=-1)
    h = inp @ mlp_npz["feat_in_weight"].T + mlp_npz["feat_in_bias"] + (t_emb @ mlp_npz["tproj_weight"].T + mlp_npz["tproj_bias"])
    for i in range(4):
        z = ln(h, mlp_npz[f"blocks_{i}_net_0_weight"], mlp_npz[f"blocks_{i}_net_0_bias"])
        z = silu(z @ mlp_npz[f"blocks_{i}_net_1_weight"].T + mlp_npz[f"blocks_{i}_net_1_bias"])
        z = z @ mlp_npz[f"blocks_{i}_net_4_weight"].T + mlp_npz[f"blocks_{i}_net_4_bias"]
        h = h + z
    h = ln(h, mlp_npz["ln_out_weight"], mlp_npz["ln_out_bias"])
    cs["mlp1"] = (h @ mlp_npz["head1_weight"].T + mlp_npz["head1_bias"])[:, 0].astype(np.float32)
    cs["mlp4"] = (h @ mlp_npz["head4_weight"].T + mlp_npz["head4_bias"])[:, 0].astype(np.float32)

    rid = np.load(ART / "ridge82.npz")
    feats82 = rid["feats"].tolist()
    X82 = cs[feats82].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float32)
    X82_z = np.column_stack([(X82.astype(np.float64) - rid["mu"]) / rid["sd"], np.ones(len(cs))])
    cs["rid1"] = (X82_z @ rid["w1"]).astype(np.float32)
    cs["rid4"] = (X82_z @ rid["w4"]).astype(np.float32)

    for nm, fname in [("hub1", "lgb82_huber_1h.txt"), ("hub4", "lgb82_huber_4h.txt"),
                      ("reg1", "lgb82_reg_1h.txt"), ("reg4", "lgb82_reg_4h.txt"),
                      ("rnk1", "lgb82_rank_1h.txt"), ("rnk4", "lgb82_rank_4h.txt")]:
        cs[nm] = lgb.Booster(model_file=str(ART / fname)).predict(X82).astype(np.float32)

    def zb(cols, scale):
        arr = np.mean([((cs[c] - cs[c].mean()) / (cs[c].std() + 1e-12)).fillna(0.0).to_numpy() for c in cols], axis=0)
        return (arr * scale).astype(np.float32)

    cs["tabens_1"] = zb(["hub1", "reg1", "rnk1"], 0.000734)
    cs["tabens_4"] = zb(["hub4", "reg4", "rnk4"], 0.001200)
    cs["grand_1"] = zb(["hub1", "reg1", "rnk1", "mlp1", "rid1"], 0.000832)
    cs["grand_4"] = zb(["hub4", "reg4", "rnk4", "mlp4", "rid4"], 0.001400)

    def obs_mat(c1, c4):
        p1, p4 = cs[c1].to_numpy(np.float32), cs[c4].to_numpy(np.float32)
        r1 = cs[c1].rank(pct=True).fillna(0.5).to_numpy(np.float32)
        r4 = cs[c4].rank(pct=True).fillna(0.5).to_numpy(np.float32)
        p1_sc, p4_sc = np.tanh(p1 * 500.0), np.tanh(p4 * 250.0)
        rk1_c, rk4_c = 2.0 * r1 - 1.0, 2.0 * r4 - 1.0
        is_b5_c = (cs["bar_index"].to_numpy() == 5).astype(np.float32)
        return np.nan_to_num(np.column_stack([
            p1_sc, p4_sc, rk1_c, rk4_c,
            (7.0 - 1.0 - cs["bar_index"].to_numpy(np.float32)) / 7.0,
            is_b5_c, is_b5_c * rk1_c, is_b5_c * p1_sc,
            np.clip(cs["rvol_1d"].to_numpy(np.float32) * 100.0, 0.0, 5.0),
            np.tanh(cs["vol_ratio_5d"].to_numpy(np.float32) - 1.0),
            cs["mkt_has_news"].to_numpy(np.float32),
            np.zeros(len(cs), np.float32), np.zeros(len(cs), np.float32),
        ]), 0.0).astype(np.float32)

    def sac_np(path, obs):
        sd = np.load(path)
        h = np.maximum(0.0, obs @ sd["latent_pi.0.weight"].T + sd["latent_pi.0.bias"])
        h = np.maximum(0.0, h @ sd["latent_pi.2.weight"].T + sd["latent_pi.2.bias"])
        return np.clip(np.tanh(h @ sd["mu.weight"].T + sd["mu.bias"])[:, 0], -1.0, 1.0)

    def cem_np(path, obs):
        raw_j = json.loads(Path(path).read_text())
        th = np.array(raw_j["theta"] if isinstance(raw_j, dict) else raw_j, dtype=np.float32)
        return np.clip(obs @ th, -1.0, 1.0)

    ote, oge = obs_mat("tabens_1", "tabens_4"), obs_mat("grand_1", "grand_4")
    cs["s_rank"] = cs["rnk1"]
    cs["s_tabsac"] = sac_np(ART / "sac_tab64_ens_actor.npz", ote)
    cs["s_tabcem"] = cem_np(ART / "cem_tab64_ens_theta.json", ote)
    cs["s_grandcem"] = cem_np(ART / "cem_grand_theta.json", oge)
    cs["s_grandsac"] = sac_np(ART / "sac_grand_actor.npz", oge)

    # Apply strict live liquidity & circuit filter BEFORE final cross-sectional ranking!
    cs["turn_rs"] = cs["close"] * cs["volume"]
    liq = cs[
        (cs["turn_rs"] >= 2e7)
        & (cs["high"] > cs["low"])
        & (cs["log_ret_1h"].abs() > 1e-6)
        & (cs["log_ret_1h"].abs() <= 0.25)
    ].copy().reset_index(drop=True)
    if len(liq) < 6:
        return pd.DataFrame()
    for c in ("s_rank", "s_tabsac", "s_tabcem", "s_grandcem", "s_grandsac"):
        liq[c + "_z"] = ((liq[c] - liq[c].mean()) / (liq[c].std() + 1e-12)).fillna(0.0)
    liq["safest4"] = 0.25 * (liq["s_rank_z"] + liq["s_tabsac_z"] + liq["s_grandcem_z"] + liq["s_grandsac_z"])
    liq["tabens_cem"] = liq["s_tabcem_z"]
    return liq


def run_entry_cycle(target_date: pd.Timestamp, target_bar: int = 5):
    cmap = json.loads((ART / "company_map.json").read_text())
    syms = cmap["symbols"]
    laya = np.load(ART / "laya_surrogate.npz")

    log(f"Downloading yfinance 25d 60m bars for {len(syms)} NSE stocks...")
    bars = fetch_yfinance_hourly(syms, period="25d")
    if bars.empty:
        log("ERROR: Empty yfinance download!")
        return None
    mkt_df = fetch_live_gnews(48)
    ann_df = fetch_live_announcements(cmap["norm_to_sym"], set(syms), 1)
    gd = fetch_live_gdelt()
    if not mkt_df.empty:
        mkt_df["score"] = score_laya_surrogate(mkt_df["text"].tolist(), laya["w"], float(laya["bias"]), int(laya["n_buckets"]))
    if not ann_df.empty:
        ann_df["score"] = score_laya_surrogate(ann_df["text"].tolist(), laya["w"], float(laya["bias"]), int(laya["n_buckets"]))
    log(f"News fetched: mkt={len(mkt_df)}, ann={len(ann_df)}, gd_tone={gd['gd_tone_48h']:.6f}")

    bars = decay_into_panel(bars, ann_df, mkt_df, gd)
    liq = build_features_and_score(bars, target_date, target_bar)
    if liq.empty:
        log(f"No liquid rows found for {target_date.date()} bar {target_bar}")
        return None

    state_p = LOGS / "accounts.json"
    init_cap = float(os.environ.get("TRADER_INIT_CAP", "2000.0"))
    if state_p.exists():
        accts = json.loads(state_p.read_text())
    else:
        accts = {"safest4_5x": init_cap, "safest4_1x": init_cap, "tabens_cem_5x": init_cap}
        state_p.write_text(json.dumps(accts, indent=2))

    picks = {}
    for key, score_col, lev in [
        ("safest4_5x", "safest4", 5.0),
        ("safest4_1x", "safest4", 1.0),
        ("tabens_cem_5x", "tabens_cem", 5.0),
    ]:
        eq = accts[key]
        leg_bud = 0.5 * lev * eq
        aff = liq[liq["close"] <= leg_bud]
        if len(aff) < 6:
            aff = liq  # fallback log top signals even if > budget
        il = aff[score_col].idxmax()
        is_ = aff[score_col].idxmin()
        picks[key] = {
            "date": str(target_date.date()),
            "bar_index": int(target_bar),
            "equity_start": round(eq, 2),
            "leg_budget": round(leg_bud, 2),
            "long_sym": aff.loc[il, "symbol"],
            "long_entry": round(float(aff.loc[il, "close"]), 2),
            "long_qty": int(leg_bud // float(aff.loc[il, "close"])),
            "long_turn_cr": round(float(aff.loc[il, "turn_rs"] / 1e7), 1),
            "short_sym": aff.loc[is_, "symbol"],
            "short_entry": round(float(aff.loc[is_, "close"]), 2),
            "short_qty": int(leg_bud // float(aff.loc[is_, "close"])),
            "short_turn_cr": round(float(aff.loc[is_, "turn_rs"] / 1e7), 1),
        }
        p = picks[key]
        log(f"SIGNAL [{key:13s}] Eq=₹{eq:.2f} | LONG {p['long_sym']} x{p['long_qty']} @ ₹{p['long_entry']} (₹{p['long_turn_cr']}Cr) "
            f"| SHORT {p['short_sym']} x{p['short_qty']} @ ₹{p['short_entry']} (₹{p['short_turn_cr']}Cr)")

    (LOGS / f"open_trades_{target_date:%Y-%m-%d}.json").write_text(json.dumps(picks, indent=2))
    return picks


def run_exit_cycle(target_date: pd.Timestamp):
    open_p = LOGS / f"open_trades_{target_date:%Y-%m-%d}.json"
    if not open_p.exists():
        log(f"No open_trades file for {target_date.date()}, skipping exit.")
        return
    picks = json.loads(open_p.read_text())
    state_p = LOGS / "accounts.json"
    init_cap = float(os.environ.get("TRADER_INIT_CAP", "2000.0"))
    accts = json.loads(state_p.read_text()) if state_p.exists() else {
        k: picks[k]["equity_start"] if k in picks else init_cap for k in ("safest4_5x", "safest4_1x", "tabens_cem_5x")
    }

    all_syms = sorted({v["long_sym"] for v in picks.values()} | {v["short_sym"] for v in picks.values()})
    raw = yf.download([f"{s}.NS" for s in all_syms], period="2d", interval="1m", progress=False, group_by="ticker")

    def latest_px(sym):
        try:
            sub = raw[f"{sym}.NS"] if len(all_syms) > 1 else raw
            sub = sub["Close"].dropna()
            return float(sub.iloc[-1]) if not sub.empty else None
        except Exception:
            return None

    ledger_p = LOGS / "ledger.csv"
    rows = []
    for key, p in picks.items():
        xl = latest_px(p["long_sym"]) or p["long_entry"]
        xs = latest_px(p["short_sym"]) or p["short_entry"]
        not_l = p["long_qty"] * p["long_entry"]
        not_s = p["short_qty"] * p["short_entry"]
        pnl_l = p["long_qty"] * (xl - p["long_entry"])
        pnl_s = p["short_qty"] * (p["short_entry"] - xs)
        stat = (not_l + not_s) * STAT_SLIP_RT
        brok = 1.18 * (
            min(20.0, 0.0003 * not_l) + min(20.0, 0.0003 * p["long_qty"] * xl)
            + min(20.0, 0.0003 * not_s) + min(20.0, 0.0003 * p["short_qty"] * xs)
        )
        net = pnl_l + pnl_s - stat - brok
        accts[key] = round(max(0.0, accts[key] + net), 2)
        row = {**p, "strategy": key, "long_exit": round(xl, 2), "short_exit": round(xs, 2),
               "gross_pnl": round(pnl_l + pnl_s, 2), "charges": round(stat + brok, 2),
               "net_pnl": round(net, 2), "equity_end": accts[key]}
        rows.append(row)
        log(f"EXIT   [{key:13s}] L={xl} S={xs} | Gross=₹{row['gross_pnl']:+.2f} Chg=₹{row['charges']:.2f} Net=₹{net:+.2f} -> Eq=₹{accts[key]:.2f}")

    state_p.write_text(json.dumps(accts, indent=2))
    df_new = pd.DataFrame(rows)
    df_new.to_csv(ledger_p, mode="a", header=not ledger_p.exists(), index=False)


def azure_self_deallocate():
    """Call Azure IMDS + ARM to self-deallocate VM after market close when AZURE_SELF_DEALLOCATE=1."""
    if os.environ.get("AZURE_SELF_DEALLOCATE", "0") != "1":
        return
    try:
        hdr = {"Metadata": "true"}
        inst = requests.get(
            "http://169.254.169.254/metadata/instance/compute?api-version=2021-02-01",
            headers=hdr, timeout=5,
        ).json()
        tok = requests.get(
            "http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=https://management.azure.com/",
            headers=hdr, timeout=5,
        ).json()["access_token"]
        url = (f"https://management.azure.com/subscriptions/{inst['subscriptionId']}"
               f"/resourceGroups/{inst['resourceGroupName']}/providers/Microsoft.Compute"
               f"/virtualMachines/{inst['name']}/deallocate?api-version=2024-07-01")
        r = requests.post(url, headers={"Authorization": f"Bearer {tok}"}, timeout=10)
        log(f"Azure self-deallocate requested: HTTP {r.status_code}")
    except Exception as e:
        log(f"Azure self-deallocate warn: {str(e)[:80]}")


def daemon_loop():
    log("=== Live Paper Trader started (08:30 IST schedule, Rs 2,000 5x MIS) ===")
    today_str = f"{datetime.now(IST):%Y-%m-%d}"
    did_entry = (LOGS / f"open_trades_{today_str}.json").exists()
    ledger_p = LOGS / "ledger.csv"
    did_exit = False
    if ledger_p.exists():
        try:
            did_exit = today_str in pd.read_csv(ledger_p, usecols=["date"])["date"].astype(str).tolist()
        except Exception:
            did_exit = False
    while True:
        now = datetime.now(IST)
        today = pd.Timestamp(now.date())
        hm = now.hour * 60 + now.minute
        if now.weekday() >= 5:
            log("Weekend — exiting daemon cleanly (no deallocate on manual weekend boot).")
            return
        if hm >= 15 * 60 + 35:
            if did_exit or hm <= 15 * 60 + 50:
                log("Market closed (>= 15:35 IST). Stopping and deallocating VM cleanly.")
                azure_self_deallocate()
            else:
                log("Started after market close (> 15:50 IST). Exiting cleanly without deallocate (manual inspection safe).")
            return
        if not did_entry and hm >= 15 * 60 + 15:
            run_entry_cycle(today, target_bar=5)
            did_entry = True
        elif not did_exit and hm >= 15 * 60 + 28:
            run_exit_cycle(today)
            did_exit = True
        elif hm < 15 * 60 + 14 and now.minute in (0, 30) and now.second < 30:
            log(f"Heartbeat warm ({now:%H:%M} IST), waiting for 15:15 IST bar-5 close...")
        time.sleep(20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["daemon", "snapshot", "replay"], default="snapshot")
    ap.add_argument("--date", help="YYYY-MM-DD for replay/snapshot")
    ap.add_argument("--bar", type=int, default=5)
    args = ap.parse_args()
    if args.mode == "daemon":
        daemon_loop()
    else:
        tgt = pd.Timestamp(args.date) if args.date else pd.Timestamp("2026-11-27")
        run_entry_cycle(tgt, target_bar=args.bar)


if __name__ == "__main__":
    main()
