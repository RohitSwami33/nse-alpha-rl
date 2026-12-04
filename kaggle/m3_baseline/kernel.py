"""M3: LightGBM baseline — Run A (price) / B (+sentiment) / C (+macro = all data).

Reads the frozen step1-panel, applies train-fit scaler params, trains one
LightGBM per (run, target) with early stopping on Val, and reports
cross-sectional Rank IC (per-day Spearman between predictions and forward
returns, averaged over days with >=10 tickers) + ICIR on Val and Test.

fb_score is demeaned per source using TRAIN means only (FinBERT is saturated
per source — see readme M2 verdict). mkt_dec mean variants derived in-place.

Output: results.json, predictions.parquet (val+test, per run/target),
importance.json → /kaggle/working (freeze as m3-baseline).
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

WORK = Path("/kaggle/working")
TRAIN_END = pd.Timestamp("2024-12-31")
VAL_END = pd.Timestamp("2025-12-31")
TARGETS = ["fwd_ret_1h", "fwd_ret_4h"]

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

def find(fname):
    hits = sorted(glob.glob(f"/kaggle/input/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname}: {os.listdir('/kaggle/input')}")
    return hits[0]

panel = pd.read_parquet(find("panel.parquet"))
scaler = pd.read_parquet(find("scaler_params.parquet"))
log(f"panel {len(panel)} rows, splits {panel['split'].value_counts().to_dict()}")

# ---------------- feature engineering (train-safe) ----------------
# market-neutral targets: demean fwd_ret per (date, bar_index) so the model
# learns the cross-section (which stock beats which), not market drift.
# Demean uses ALL splits' (date,bar) groups — pure per-group centering, no
# information crosses time.
gkey = ["date", "bar_index"]
for tgt in TARGETS:
    panel[f"{tgt}_dn"] = panel[tgt] - panel.groupby(gkey)[tgt].transform("mean")
TARGETS_DN = [f"{t}_dn" for t in TARGETS]

panel["mkt_dec_6h_mean"] = panel["mkt_dec_6h"] / (panel["mkt_count"] + 1)
panel["mkt_dec_24h_mean"] = panel["mkt_dec_24h"] / (panel["mkt_count"] + 1)
panel["ann_dec_6h_mean"] = panel["ann_dec_6h"] / (panel["ann_count"] + 1)

FEATS = {
    "A": ["log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
          "bar_duration_mins", "minutes_since_prev_bar"],
    "B": ["log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
          "bar_duration_mins", "minutes_since_prev_bar",
          "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
          "ann_dec_6h_mean", "mkt_count", "mkt_has_news", "mkt_dec_2h",
          "mkt_dec_6h", "mkt_dec_24h", "mkt_dec_6h_mean", "mkt_dec_24h_mean",
          "et_unavailable"],
    "C": ["log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
          "bar_duration_mins", "minutes_since_prev_bar",
          "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
          "ann_dec_6h_mean", "mkt_count", "mkt_has_news", "mkt_dec_2h",
          "mkt_dec_6h", "mkt_dec_24h", "mkt_dec_6h_mean", "mkt_dec_24h_mean",
          "et_unavailable",
          "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
          "gd_conflict_share", "gd_poli_share"],
}

# apply train-fit scaler (z-score) to model features; LightGBM is scale-
# invariant but this keeps M4/RL inputs consistent
zcols = sorted({c for fs in FEATS.values() for c in fs} & set(scaler.index))
means = scaler["mean"].reindex(zcols)
stds = scaler["std"].reindex(zcols).replace(0, 1.0)
panel[zcols] = (panel[zcols] - means) / stds
log(f"scaler applied to {len(zcols)} cols")

tr = panel[panel.split == "train"]
va = panel[panel.split == "val"]
te = panel[panel.split == "test"]
log(f"rows train={len(tr)} val={len(va)} test={len(te)}")

# ---------------- rank IC ----------------
def rank_ic(pred, df, target, min_n=10):
    d = pd.DataFrame({"date": df["date"].values, "p": pred,
                      "y": df[target].values})
    d = d.dropna()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    sizes = d.groupby("date")["p"].transform("size")
    d = d[sizes >= min_n]
    if d.empty:
        return np.nan, np.nan, 0
    d["rp"] = d.groupby("date")["p"].rank()
    d["ry"] = d.groupby("date")["y"].rank()
    ics = [g["rp"].corr(g["ry"]) for _, g in d.groupby("date")
           if len(g) >= min_n]
    if not ics:
        return np.nan, np.nan, 0
    return float(np.mean(ics)), float(np.mean(ics) / (np.std(ics) + 1e-12)), len(ics)

# ---------------- train per (run, target) ----------------
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=64,
              min_data_in_leaf=2000, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, num_threads=os.cpu_count(), verbosity=-1)
results, preds, importances = {}, [], {}
RUNS = ("C",)  # everything-run first per Rohit 2026-11-29; A/B ladder later
PARAMS.update(objective="regression", learning_rate=0.03, num_leaves=64,
              min_data_in_leaf=2000, num_threads=os.cpu_count())
N_ROUNDS = 400  # fixed; RMSE early stop is meaningless at this signal scale
for run in RUNS:
    feats = FEATS[run]
    for tgt, tgt_dn in zip(TARGETS, TARGETS_DN):
        dtr = lgb.Dataset(tr[feats], label=tr[tgt_dn])
        model = lgb.train(PARAMS, dtr, num_boost_round=N_ROUNDS)
        pv = model.predict(va[feats])
        pt = model.predict(te[feats])
        ic_v, icir_v, n_v = rank_ic(pv, va, tgt)
        ic_t, icir_t, n_t = rank_ic(pt, te, tgt)
        results[f"{run}_{tgt}"] = {
            "rounds": N_ROUNDS,
            "val_rank_ic": ic_v, "val_icir": icir_v, "val_days": n_v,
            "test_rank_ic": ic_t, "test_icir": icir_t, "test_days": n_t,
        }
        imp = model.feature_importance("gain")
        importances[f"{run}_{tgt}"] = {f: float(v) for f, v in
                                       sorted(zip(feats, imp), key=lambda x: -x[1])}
        for dfx, p, sp in ((va, pv, "val"), (te, pt, "test")):
            preds.append(pd.DataFrame({
                "symbol": dfx["symbol"].values, "time": dfx["time"].values,
                "date": pd.to_datetime(dfx["date"]).dt.normalize(),
                "split": sp, "run": run, "target": tgt, "pred": p,
                "y": dfx[tgt].values}))
        log(f"{run} {tgt}: valIC={ic_v:.4f} (icir {icir_v:.2f}) "
            f"testIC={ic_t:.4f} (icir {icir_t:.2f})")

res = pd.DataFrame(results).T
print("\n=== Rank IC summary ===")
print(res.round(4).to_string())

pd.concat(preds, ignore_index=True).to_parquet(WORK / "predictions.parquet",
                                               index=False)
(WORK / "results.json").write_text(json.dumps(
    {"results": results, "importances": importances}, indent=2))
log("DONE")
