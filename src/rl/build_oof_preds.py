"""Build strictly out-of-sample GBDT Run C predictions for ALL years 2021–2025.

Uses 4-fold Leave-One-Year-Out cross-fitting across Train years (2021, 2022,
2023, 2024): for each year y, trains LightGBM with exact M3 Run C hyperparameters
on the remaining 3 train years, then predicts OOS on year y. Combines those
with the frozen M3 Run C Val (2025) and Test (2026) predictions so RL/GRPO/DPO
can train on ~5 full years (2021–2025, ~1,230 days) with zero Test leakage.

Output: data/kaggle/m3_baseline_out/predictions_full_oof.parquet
"""
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
SCALER = ROOT / "data" / "kaggle" / "step1_panel_out" / "scaler_params.parquet"
M3_PREDS = ROOT / "data" / "kaggle" / "m3_baseline_out" / "predictions.parquet"
OUT = ROOT / "data" / "kaggle" / "m3_baseline_out" / "predictions_full_oof.parquet"

TARGETS = ["fwd_ret_1h", "fwd_ret_4h"]
FEATS_C = [
    "log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
    "bar_duration_mins", "minutes_since_prev_bar",
    "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
    "ann_dec_6h_mean", "mkt_count", "mkt_has_news", "mkt_dec_2h",
    "mkt_dec_6h", "mkt_dec_24h", "mkt_dec_6h_mean", "mkt_dec_24h_mean",
    "et_unavailable",
    "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
    "gd_conflict_share", "gd_poli_share",
]
PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=64,
    min_data_in_leaf=2000, feature_fraction=0.9, bagging_fraction=0.9,
    bagging_freq=1, num_threads=os.cpu_count(), verbosity=-1,
)
N_ROUNDS = 400

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


panel = pd.read_parquet(PANEL)
scaler = pd.read_parquet(SCALER)
panel["time"] = pd.to_datetime(panel["time"])
panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
panel["year"] = panel["date"].dt.year

for tgt in TARGETS:
    panel[f"{tgt}_dn"] = panel[tgt] - panel.groupby(["date", "bar_index"])[tgt].transform("mean")
panel["mkt_dec_6h_mean"] = panel["mkt_dec_6h"] / (panel["mkt_count"] + 1)
panel["mkt_dec_24h_mean"] = panel["mkt_dec_24h"] / (panel["mkt_count"] + 1)
panel["ann_dec_6h_mean"] = panel["ann_dec_6h"] / (panel["ann_count"] + 1)

zcols = sorted(set(FEATS_C) & set(scaler.index))
panel[zcols] = (panel[zcols] - scaler["mean"].reindex(zcols)) / scaler["std"].reindex(zcols).replace(0, 1.0)

tr = panel[panel.split == "train"].reset_index(drop=True)
train_years = sorted(tr["year"].unique())
log(f"train rows={len(tr)}, years={train_years}")

oof_parts = []
for y in train_years:
    fit_df = tr[tr["year"] != y]
    pred_df = tr[tr["year"] == y]
    row = {"symbol": pred_df["symbol"].values, "time": pred_df["time"].values,
           "date": pred_df["date"].values, "split": "train"}
    for tgt in TARGETS:
        dtr = lgb.Dataset(fit_df[FEATS_C], label=fit_df[f"{tgt}_dn"])
        m = lgb.train(PARAMS, dtr, num_boost_round=N_ROUNDS)
        p = m.predict(pred_df[FEATS_C])
        col = "pred_1h" if tgt == "fwd_ret_1h" else "pred_4h"
        row[col] = p.astype(np.float32)
        # Quick OOS Rank IC log
        d = pd.DataFrame({"date": pred_df["date"].values, "p": p, "y": pred_df[tgt].values}).dropna()
        ic = np.mean([g["p"].rank().corr(g["y"].rank()) for _, g in d.groupby("date") if len(g) >= 10])
        log(f"  year {y} OOF {tgt}: IC={ic:+.4f} (rows={len(pred_df)})")
    oof_parts.append(pd.DataFrame(row))

# Merge with existing Val (2025) & Test (2026) M3 Run C predictions
m3 = pd.read_parquet(M3_PREDS)
if "run" in m3.columns:
    m3 = m3[m3["run"] == "C"]
m3["time"] = pd.to_datetime(m3["time"])
m3["date"] = pd.to_datetime(m3["date"]).dt.normalize()
pv = (m3.pivot_table(index=["symbol", "time", "date", "split"], columns="target", values="pred")
      .reset_index().rename(columns={"fwd_ret_1h": "pred_1h", "fwd_ret_4h": "pred_4h"}))
pv["pred_1h"] = pv["pred_1h"].astype(np.float32)
pv["pred_4h"] = pv["pred_4h"].astype(np.float32)

full = pd.concat(oof_parts + [pv[["symbol", "time", "date", "split", "pred_1h", "pred_4h"]]],
                 ignore_index=True).sort_values(["symbol", "time"]).reset_index(drop=True)
full.to_parquet(OUT, index=False)
log(f"SAVED {OUT}: {len(full)} rows, splits={full['split'].value_counts().to_dict()}")
