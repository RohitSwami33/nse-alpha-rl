"""Step 1: build the frozen (ticker, hourly-bar) feature panel for M3.

Reads the five M1/M2 Kaggle datasets, produces one leakage-free panel:

- bars (4.38M) + calendar cols (date, bar_index, minutes_since_prev_bar)
- backward technicals: log_ret_1h, rvol_1d/5d (rolling std of hourly log
  returns), vol_ratio_5d (volume-per-minute / 35-bar mean)
- targets: fwd_ret_1h / fwd_ret_4h (forward log returns, NaN at day tail —
  dropped by M3, kept here for transparency)
- per-ticker announcement features: count/has_news + laya-score decay at
  2h/6h/24h half-lives (item affects bars strictly after its `available_from`,
  horizon 48h)
- market-wide news (ET + GNews) broadcast to every ticker: count/has_news +
  decayed market score at the same half-lives; `et_unavailable` flags days
  with neither ET nor GNews coverage (2021, 2024 holes, stray 2022/23 gaps)
- GDELT macro broadcast (date-level, trailing 2 UTC-day window): event count,
  mention-weighted tone, mean Goldstein, conflict share (QuadClass 3/4),
  political-process share (CAMEO root 12x)
- split: train <=2024-12-31, val 2025, test >=2026 (chronological)
- scaler params (mean/std per feature) fit STRICTLY on train, saved alongside
  — the panel stays unscaled; M3 applies the params

Output: /kaggle/working/panel.parquet + scaler_params.parquet + build_meta.json
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
HL = {"2h": 2.0, "6h": 6.0, "24h": 24.0}   # half-lives in hours
HORIZON_H = 48.0                            # item affects bars up to +48h
TRAIN_END = pd.Timestamp("2024-12-31", tz=None)
VAL_END = pd.Timestamp("2025-12-31", tz=None)

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)

def find(fname):
    hits = sorted(glob.glob(f"/kaggle/input/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname}: /kaggle/input has {os.listdir('/kaggle/input')}")
    return hits[0]

# ---------------- bars ----------------
bars = pd.read_parquet(find("hourly_all.parquet"))
bars["time"] = pd.to_datetime(bars["time"])
bars = bars.sort_values(["symbol", "time"]).reset_index(drop=True)
bars["date"] = bars["time"].dt.normalize()
bars["bar_index"] = bars.groupby(["symbol", "date"]).cumcount().astype("int16")
bars["minutes_since_prev_bar"] = (
    bars.groupby("symbol")["time"].diff().dt.total_seconds() / 60
).fillna(1080.0).astype("float32")
log(f"bars: {len(bars)} symbols={bars['symbol'].nunique()}")

# backward technicals + forward targets (within symbol, chronological)
bars["log_ret_1h"] = np.log(bars["close"]).groupby(bars["symbol"]).diff()
bars["rvol_1d"] = bars.groupby("symbol", sort=False)["log_ret_1h"].transform(
    lambda s: s.rolling(7, min_periods=4).std())
bars["rvol_5d"] = bars.groupby("symbol", sort=False)["log_ret_1h"].transform(
    lambda s: s.rolling(35, min_periods=20).std())
vol_pm = bars["volume"] / bars["bar_duration_mins"]
bars["vol_ratio_5d"] = vol_pm / vol_pm.groupby(bars["symbol"]).transform(
    lambda s: s.rolling(35, min_periods=20).mean())
nxt = bars.groupby("symbol", sort=False)["close"]
bars["fwd_ret_1h"] = np.log(nxt.shift(-1) / bars["close"])
bars["fwd_ret_4h"] = np.log(nxt.shift(-4) / bars["close"])
log("technicals + targets done")

# ---------------- items ----------------
items = pd.read_parquet(find("items_scored.parquet"))
items["available_from"] = pd.to_datetime(items["available_from"])
items = items.dropna(subset=["available_from"])
score_col = "laya_score"

def decay_join(bar_times, bar_pos_of_slot, item_ts, item_score, sym_item_counts=None):
    """Accumulate decayed scores/counts into slot arrays.

    bar_times: sorted np.datetime64[s] array of slot timestamps
    Returns per-slot dict of decays for each half-life + counts.
    """
    out = {f"dec_{k}": np.zeros(len(bar_times), dtype="float64") for k in HL}
    counts = np.zeros(len(bar_times), dtype="int32")
    t = item_ts.values.astype("datetime64[s]")
    sc = item_score.values.astype("float64")
    right = np.searchsorted(bar_times, t, side="right")
    end = np.searchsorted(bar_times, (item_ts + pd.Timedelta(hours=HORIZON_H))
                          .values.astype("datetime64[s]"), side="right")
    for j in range(len(t)):
        a, b = right[j], end[j]
        if b <= a:
            continue
        dt_h = (bar_times[a:b] - t[j]).astype("timedelta64[s]").astype("float64") / 3600.0
        for k, h in HL.items():
            w = np.power(0.5, dt_h / h)
            out[f"dec_{k}"][a:b] += w * sc[j]
        counts[a:b] += 1
    return out, counts

# ---- announcements: per-symbol bars ----
ann = items[(items.source == "ann") & items.symbol.notna()].copy()
for k in HL:
    bars[f"ann_dec_{k}"] = 0.0
bars["ann_count"] = 0
n_pairs = 0
for sym, grp_b in bars.groupby("symbol", sort=False):
    gi = ann[ann.symbol == sym]
    if gi.empty:
        continue
    bt = grp_b["time"].values.astype("datetime64[s]")
    decs, counts = decay_join(bt, None, gi["available_from"], gi[score_col])
    pos = grp_b.index.to_numpy()
    for k in HL:
        bars.loc[pos, f"ann_dec_{k}"] = decs[f"dec_{k}"].astype("float32")
    bars.loc[pos, "ann_count"] = counts
    n_pairs += int(counts.sum())
bars["ann_has_news"] = (bars["ann_count"] > 0).astype("int8")
log(f"announcements decayed ({len(ann)} items, {n_pairs} bar-pairs)")

# ---- market-wide news (et + gnews): market slots, then broadcast ----
mkt = items[items.source.isin(["et", "gnews"])][["available_from", score_col]].copy()
mkt_slots = (bars[["date", "bar_index"]].drop_duplicates()
             .assign(slot_ts=lambda d: d["date"] + pd.to_timedelta(d["bar_index"] * 60 + 15,
                                                                  unit="m")
                     + pd.Timedelta(minutes=0))
             .sort_values("slot_ts").reset_index(drop=True))
# bar slot timestamp = date + (bar_index hours +15min): 09:15,10:15,...
slot_ts = mkt_slots["slot_ts"].values.astype("datetime64[s]")
decs, counts = decay_join(slot_ts, None, mkt["available_from"], mkt[score_col])
mkt_slots["mkt_count"] = counts
for k in HL:
    mkt_slots[f"mkt_dec_{k}"] = decs[f"dec_{k}"].astype("float32")
log(f"market news decayed ({len(mkt)} items)")

# et_unavailable per date: no ET coverage AND no gnews coverage
covered = {pd.Timestamp(x).normalize() for x in
           Path(find("et_covered_days.txt")).read_text().split()}
gnews_days = {ts.normalize() for ts in items.loc[items.source == "gnews", "available_from"]}
mkt_slots["date"] = pd.to_datetime(mkt_slots["slot_ts"]).dt.normalize()
mkt_slots["et_unavailable"] = (~(mkt_slots["date"].isin(covered) |
                                 mkt_slots["date"].isin(gnews_days))).astype("int8")
mkt_slots["mkt_has_news"] = (mkt_slots["mkt_count"] > 0).astype("int8")
bars = bars.merge(
    mkt_slots.drop(columns="slot_ts"), on=["date", "bar_index"], how="left")
log(f"market features merged; et_unavailable share="
    f"{bars['et_unavailable'].mean():.3f}")

# ---------------- GDELT macro (date-level, trailing 2 UTC-day window) ----------------
cols = ["SQLDATE", "DATEADDED", "QuadClass", "EventRootCode", "GoldsteinScale",
        "NumMentions", "AvgTone"]
agg = {}
for p in sorted(glob.glob("/kaggle/input/**/gdelt_macro_*.csv", recursive=True)):
    for chunk in pd.read_csv(p, usecols=cols, chunksize=2_000_000,
                             dtype={"QuadClass": "int8", "EventRootCode": str}):
        chunk["d"] = pd.to_datetime(chunk["DATEADDED"].astype(str).str[:8],
                                    format="%Y%m%d")
        key = chunk["d"].dt.normalize()
        g2 = chunk.groupby(key)
        for d, c in g2:
            a = agg.setdefault(d, {"n": 0, "tone_w": 0.0, "mentions": 0,
                                   "gold": 0.0, "conf": 0, "poli": 0})
            a["n"] += len(c)
            a["mentions"] += int(c["NumMentions"].sum())
            a["tone_w"] += float((c["AvgTone"] * c["NumMentions"]).sum())
            a["gold"] += float(c["GoldsteinScale"].sum())
            a["conf"] += int(c["QuadClass"].isin([3, 4]).sum())
            a["poli"] += int(c["EventRootCode"].str.startswith("12").sum())
log(f"gdelt aggregated: {len(agg)} dates")

gd = pd.DataFrame([{"date": d, **v} for d, v in sorted(agg.items())])
for c in ("tone_w", "gold"):
    gd[c] /= gd["mentions"] if c == "tone_w" else gd["n"]
gd["conflict_share"] = gd["conf"] / gd["n"]
gd["poli_share"] = gd["poli"] / gd["n"]
gd = gd.set_index("date")
# broadcast to IST date T using trailing 2 UTC-day window (UTC/IST approximation)
uni = gd.index
feats = {}
dts = pd.DatetimeIndex(bars["date"].unique()).sort_values()
pos = uni.searchsorted(dts)
for off in (0, 1):  # today and yesterday (UTC dates trailing)
    p2 = np.clip(pos - off, 0, len(uni) - 1)
    src = gd.iloc[p2].set_index(dts)
    for c in ("n", "tone_w", "gold", "conflict_share", "poli_share"):
        feats.setdefault(c, {})[f"lag{off}"] = src[c]
bars["gd_date"] = bars["date"].map(lambda d: d)
for c in ("n", "tone_w", "gold", "conflict_share", "poli_share"):
    l0 = bars["date"].map(feats[c]["lag0"])
    l1 = bars["date"].map(feats[c]["lag1"])
    if c == "n":
        bars["gd_evt_count_48h"] = (l0.fillna(0) + l1.fillna(0)).astype("float32")
    elif c == "tone_w":
        bars["gd_tone_48h"] = ((l0.fillna(0) + l1.fillna(0)) /
                               bars["gd_evt_count_48h"].replace(0, np.nan)).astype("float32")
    elif c == "gold":
        bars["gd_goldstein_48h"] = ((l0.fillna(0) + l1.fillna(0)) /
                                    bars["gd_evt_count_48h"].replace(0, np.nan)).astype("float32")
    else:
        nm = "gd_conflict_share" if c == "conflict_share" else "gd_poli_share"
        bars[nm] = ((l0 + l1) / 2).astype("float32")
bars.drop(columns="gd_date", inplace=True)
log("gdelt broadcast done")

# ---------------- split + scalers ----------------
bars["split"] = np.select(
    [bars["date"] <= TRAIN_END, bars["date"] <= VAL_END],
    ["train", "val"], default="test")
FEATS = ["log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
         "bar_duration_mins", "minutes_since_prev_bar",
         "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
         "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
         "et_unavailable",
         "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
         "gd_conflict_share", "gd_poli_share"]
tr = bars[bars.split == "train"]
scaler = pd.DataFrame({
    "feature": FEATS,
    "mean": [float(tr[c].mean()) for c in FEATS],
    "std": [float(tr[c].std()) for c in FEATS],
}).set_index("feature")
scaler.to_parquet(WORK / "scaler_params.parquet")
log(f"scaler fit on {len(tr)} train rows")

keep = (["symbol", "time", "date", "bar_index", "split",
         "open", "high", "low", "close", "volume", "bar_duration_mins",
         "minutes_since_prev_bar", "log_ret_1h", "rvol_1d", "rvol_5d",
         "vol_ratio_5d", "fwd_ret_1h", "fwd_ret_4h",
         "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
         "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
         "et_unavailable", "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
         "gd_conflict_share", "gd_poli_share"])
panel = bars[keep]
for c in keep[8:]:
    panel[c] = panel[c].astype("float32")
panel.to_parquet(WORK / "panel.parquet", index=False)
meta = {"rows": int(len(panel)), "symbols": int(panel["symbol"].nunique()),
        "splits": panel["split"].value_counts().to_dict(),
        "features": FEATS, "runtime_s": time.time() - t0}
(WORK / "build_meta.json").write_text(json.dumps(meta, indent=2, default=str))
log(f"DONE {json.dumps(meta, default=str)[:400]}")
