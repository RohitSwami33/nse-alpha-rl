"""Generate 100% out-of-sample LightGBM Run C predictions for the entire 2021-2025 RL training span.

Following HANDOFF.md §5 (cross-fitted train predictions):
  - Fold 1: train LightGBM on 2023-2024 -> OOS predict 2021-2022
  - Fold 2: train LightGBM on 2021-2022 -> OOS predict 2023-2024
  - Val 2025 & Test 2026: copied verbatim from frozen M3 Run C (trained 2021-2024)
    so 2025 is OOS and Test 2026 remains strictly untouched by any RL training.

Output: data/rl_out/oof_gbdt_2021_2025/predictions.parquet
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
SCALER = ROOT / "data" / "kaggle" / "step1_panel_out" / "scaler_params.parquet"
M3_PREDS = ROOT / "data" / "kaggle" / "m3_baseline_out" / "predictions.parquet"
OUT = ROOT / "data" / "rl_out" / "oof_gbdt_2021_2025"
OUT.mkdir(parents=True, exist_ok=True)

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
    bagging_freq=1, verbosity=-1,
)
N_ROUNDS = 400

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


def rank_ic(pred, df, target, min_n=10):
    d = pd.DataFrame({"date": df["date"].values, "p": pred, "y": df[target].values}).dropna()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = d[d.groupby("date")["p"].transform("size") >= min_n]
    d["rp"] = d.groupby("date")["p"].rank()
    d["ry"] = d.groupby("date")["y"].rank()
    ics = [g["rp"].corr(g["ry"]) for _, g in d.groupby("date") if len(g) >= min_n]
    ics = [i for i in ics if not np.isnan(i)]
    return float(np.mean(ics)), float(np.mean(ics) / (np.std(ics) + 1e-12)), len(ics)


panel = pd.read_parquet(PANEL)
scaler = pd.read_parquet(SCALER)
panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
panel["time"] = pd.to_datetime(panel["time"])

for tgt in TARGETS:
    panel[f"{tgt}_dn"] = panel[tgt] - panel.groupby(["date", "bar_index"])[tgt].transform("mean")
panel["mkt_dec_6h_mean"] = panel["mkt_dec_6h"] / (panel["mkt_count"] + 1)
panel["mkt_dec_24h_mean"] = panel["mkt_dec_24h"] / (panel["mkt_count"] + 1)
panel["ann_dec_6h_mean"] = panel["ann_dec_6h"] / (panel["ann_count"] + 1)

zcols = sorted(set(FEATS_C) & set(scaler.index))
panel[zcols] = (panel[zcols] - scaler["mean"].reindex(zcols)) / scaler["std"].reindex(zcols).replace(0, 1.0)

tr = panel[panel.split == "train"].copy()
yr = tr["date"].dt.year
tr_a = tr[yr <= 2022]   # 2021-2022
tr_b = tr[yr >= 2023]   # 2023-2024
log(f"train rows: 2021-22={len(tr_a)} | 2023-24={len(tr_b)}")

oof_parts = []
stats = {}
for fold_name, df_fit, df_pred in (
    ("2021_2022_oof", tr_b, tr_a),
    ("2023_2024_oof", tr_a, tr_b),
):
    for tgt in TARGETS:
        tgt_dn = f"{tgt}_dn"
        valid_fit = df_fit.dropna(subset=[tgt_dn])
        dtr = lgb.Dataset(valid_fit[FEATS_C], label=valid_fit[tgt_dn])
        model = lgb.train(PARAMS, dtr, num_boost_round=N_ROUNDS)
        p = model.predict(df_pred[FEATS_C])
        ic, icir, nd = rank_ic(p, df_pred, tgt)
        stats[f"{fold_name}_{tgt}"] = {"ic": ic, "icir": icir, "days": nd}
        log(f"{fold_name} {tgt}: IC={ic:+.4f} (ICIR {icir:+.2f}, {nd}d)")
        oof_parts.append(pd.DataFrame({
            "symbol": df_pred["symbol"].values,
            "time": df_pred["time"].values,
            "date": df_pred["date"].values,
            "split": "train",
            "run": "C",
            "target": tgt,
            "pred": p,
            "y": df_pred[tgt].values,
        }))

# Append frozen Val 2025 + Test 2026 from M3 Run C
m3 = pd.read_parquet(M3_PREDS)
m3 = m3[m3["run"] == "C"]
m3["time"] = pd.to_datetime(m3["time"])
m3["date"] = pd.to_datetime(m3["date"]).dt.normalize()
full_preds = pd.concat(oof_parts + [m3], ignore_index=True)
full_preds.to_parquet(OUT / "predictions.parquet", index=False)
(OUT / "oof_stats.json").write_text(json.dumps(stats, indent=2))
log(f"DONE saved {len(full_preds)} rows to {OUT / 'predictions.parquet'}")
