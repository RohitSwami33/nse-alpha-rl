"""M4 CatBoost + XGBoost (Regressor & Pairwise Ranker) on 64-bar Engineered Features (GPU).

Uses the exact same 82 backward-only 64-bar lag/rolling/cross-sectional +
news/announcement/GDELT features as local LGBM64/Ridge64, plus native
ticker category (`sym_id`) for CatBoost and GPU tree acceleration.

Output: WORK_DIR/{results.json, predictions.parquet (val+test)}
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

IN_ROOT = os.environ.get("PANEL_DIR", "/kaggle/input")
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
t0 = time.time()

def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

def find(fname):
    hits = sorted(glob.glob(f"{IN_ROOT}/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname}: nothing under {IN_ROOT}")
    return hits[0]

cols = [
    "symbol", "time", "date", "bar_index", "split",
    "log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d",
    "bar_duration_mins", "minutes_since_prev_bar",
    "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
    "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
    "et_unavailable",
    "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
    "gd_conflict_share", "gd_poli_share",
    "fwd_ret_1h", "fwd_ret_4h",
]
df = pd.read_parquet(find("panel.parquet"), columns=cols)
df["time"] = pd.to_datetime(df["time"])
df["date"] = pd.to_datetime(df["date"]).dt.normalize()
df = df.sort_values(["symbol", "time"]).reset_index(drop=True)

gkey = ["date", "bar_index"]
for tgt in ("fwd_ret_1h", "fwd_ret_4h"):
    df[f"{tgt}_dn"] = (df[tgt] - df.groupby(gkey)[tgt].transform("mean")).astype(np.float32)

df["ann_dec_6h_mean"] = (df["ann_dec_6h"] / (df["ann_count"] + 1.0)).astype(np.float32)
df["mkt_dec_6h_mean"] = (df["mkt_dec_6h"] / (df["mkt_count"] + 1.0)).astype(np.float32)
df["mkt_dec_24h_mean"] = (df["mkt_dec_24h"] / (df["mkt_count"] + 1.0)).astype(np.float32)
df["_obs_count"] = df.groupby("symbol").cumcount()

tech_feats = [
    "log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d",
    "bar_index", "bar_duration_mins", "minutes_since_prev_bar",
]
news_feats = [
    "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h", "ann_dec_6h_mean",
    "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
    "mkt_dec_6h_mean", "mkt_dec_24h_mean", "et_unavailable",
    "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h", "gd_conflict_share", "gd_poli_share",
]

ret_clean = df["log_ret_1h"].fillna(0.0).astype(np.float32)
df["_ret_clean"] = ret_clean
rg = df.groupby("symbol", sort=False)["_ret_clean"]
for k in (1, 2, 3, 4, 5, 6, 7, 14, 21, 35, 63):
    cn = f"ret_lag_{k}"
    df[cn] = rg.shift(k).fillna(0.0).astype(np.float32)
    tech_feats.append(cn)
for w in (2, 4, 7, 14, 35, 64):
    cn = f"cum_ret_{w}"
    df[cn] = rg.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    tech_feats.append(cn)

df["ret_mean_64"] = (df["cum_ret_64"] / 64.0).astype(np.float32)
df["ret_std_64"] = rg.rolling(64, min_periods=8).std().reset_index(level=0, drop=True).fillna(0.01).astype(np.float32)
df["ret_min_64"] = rg.rolling(64, min_periods=1).min().reset_index(level=0, drop=True).astype(np.float32)
df["ret_max_64"] = rg.rolling(64, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
df["ret_z_64"] = ((ret_clean - df["ret_mean_64"]) / (df["ret_std_64"] + 1e-4)).astype(np.float32)
df["ret_vs_max64"] = (ret_clean - df["ret_max_64"]).astype(np.float32)
df["ret_vs_min64"] = (ret_clean - df["ret_min_64"]).astype(np.float32)
tech_feats.extend(["ret_mean_64", "ret_std_64", "ret_min_64", "ret_max_64", "ret_z_64", "ret_vs_max64", "ret_vs_min64"])

vr_clean = df["vol_ratio_5d"].fillna(1.0).astype(np.float32)
df["_vr_clean"] = vr_clean
vg = df.groupby("symbol", sort=False)["_vr_clean"]
for k in (1, 2, 7, 14, 35):
    cn = f"vr_lag_{k}"
    df[cn] = vg.shift(k).fillna(1.0).astype(np.float32)
    tech_feats.append(cn)
df["vr_mean_64"] = vg.rolling(64, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
df["vr_max_64"] = vg.rolling(64, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
df["vr_surge_64"] = (vr_clean - df["vr_mean_64"]).astype(np.float32)
rv1_g = df.groupby("symbol", sort=False)["rvol_1d"]
df["rvol_1d_lag7"] = rv1_g.shift(7).fillna(0.0).astype(np.float32)
df["rvol_1d_lag35"] = rv1_g.shift(35).fillna(0.0).astype(np.float32)
df["rvol_ratio_1_5"] = (df["rvol_1d"] / (df["rvol_5d"] + 1e-4)).fillna(1.0).astype(np.float32)
tech_feats.extend(["vr_mean_64", "vr_max_64", "vr_surge_64", "rvol_1d_lag7", "rvol_1d_lag35", "rvol_ratio_1_5"])

is_b5 = (df["bar_index"] == 5).astype(np.float32)
df["is_b5"] = is_b5
df["b5_x_ret0"] = (is_b5 * ret_clean).astype(np.float32)
df["b5_x_cum7"] = (is_b5 * df["cum_ret_7"]).astype(np.float32)
df["b5_x_vr"] = (is_b5 * vr_clean).astype(np.float32)
df["b5_x_retz64"] = (is_b5 * df["ret_z_64"]).astype(np.float32)
tech_feats.extend(["is_b5", "b5_x_ret0", "b5_x_cum7", "b5_x_vr", "b5_x_retz64"])

for base in ("log_ret_1h", "cum_ret_7", "cum_ret_64", "vol_ratio_5d", "rvol_1d"):
    cn = f"xs_rk_{base}"
    df[cn] = (df.groupby(gkey)[base].rank(pct=True) - 0.5).fillna(0.0).astype(np.float32)
    tech_feats.append(cn)

ann_g = df.groupby("symbol", sort=False)["ann_has_news"]
annd_g = df.groupby("symbol", sort=False)["ann_dec_6h"]
mkt_g = df.groupby("symbol", sort=False)["mkt_dec_6h_mean"]
gd_g = df.groupby("symbol", sort=False)["gd_tone_48h"]
for w in (7, 21, 64):
    ca, cd = f"ann_cnt_{w}", f"ann_dec_sum_{w}"
    df[ca] = ann_g.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df[cd] = annd_g.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    news_feats.extend([ca, cd])
df["mkt_dec_mean_64"] = mkt_g.rolling(64, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
df["gd_tone_chg_14"] = (df["gd_tone_48h"] - gd_g.shift(14).fillna(df["gd_tone_48h"])).astype(np.float32)
df["ann_x_ret0"] = (df["ann_has_news"] * ret_clean).astype(np.float32)
df["b5_x_ann6h"] = (is_b5 * df["ann_dec_6h"]).astype(np.float32)
df["xs_rk_ann6h"] = (df.groupby(gkey)["ann_dec_6h"].rank(pct=True) - 0.5).fillna(0.0).astype(np.float32)
news_feats.extend(["mkt_dec_mean_64", "gd_tone_chg_14", "ann_x_ret0", "b5_x_ann6h", "xs_rk_ann6h"])

all_feats = tech_feats + news_feats
df = df.drop(columns=["_ret_clean", "_vr_clean"])
df = df[df["_obs_count"] >= 63].reset_index(drop=True)
df[all_feats] = df[all_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
df["sym_cat"] = df["symbol"].astype("category").cat.codes.astype(np.int32)
log(f"Built {len(all_feats)} features on {len(df)} rows")

tr_m = df["split"] == "train"
va_m = df["split"] == "val"
te_m = df["split"] == "test"
eval_m = va_m | te_m
out_df = df.loc[eval_m, ["symbol", "time", "date", "bar_index", "split"]].copy()

def eval_ics(sub_df, pred_col):
    def _ic(part, col_t):
        s = part[["date", "bar_index", pred_col, col_t]].dropna().copy()
        s["_rp"] = s.groupby(["date", "bar_index"])[pred_col].rank()
        s["_ry"] = s.groupby(["date", "bar_index"])[col_t].rank()
        bic = s.groupby(["date", "bar_index"]).apply(
            lambda g: g["_rp"].corr(g["_ry"]) if len(g) > 2 else np.nan, include_groups=False).dropna()
        dic = bic.groupby(level=0).mean()
        return float(dic.mean()), float(dic.mean() / (dic.std() + 1e-12))
    ic_all, ir_all = _ic(sub_df, "fwd_ret_1h_dn")
    ic_b5, ir_b5 = _ic(sub_df[sub_df["bar_index"] == 5], "fwd_ret_1h_dn")
    ic_4h, ir_4h = _ic(sub_df, "fwd_ret_4h_dn")
    return {"ic_1h": ic_all, "icir_1h": ir_all, "ic_b5": ic_b5, "icir_b5": ir_b5, "ic_4h": ic_4h, "icir_4h": ir_4h}

results = {}

# 1. CatBoost GPU (oblivious trees + sym_cat)
log("Training CatBoost64 (GPU, Huber loss)...")
cat_feats = all_feats + ["sym_cat"]
X_eval_cat = df.loc[eval_m, cat_feats]
for tcol, pcol in (("fwd_ret_1h_dn", "cat64_1h"), ("fwd_ret_4h_dn", "cat64_4h")):
    mtr = tr_m & df[tcol].notna()
    cb = CatBoostRegressor(
        iterations=1200, depth=6, learning_rate=0.04, l2_leaf_reg=15.0,
        loss_function="Huber:delta=0.01", task_type="GPU", random_seed=0, verbose=300,
        cat_features=["sym_cat"],
    )
    cb.fit(df.loc[mtr, cat_feats], df.loc[mtr, tcol].to_numpy())
    out_df[pcol] = cb.predict(X_eval_cat).astype(np.float32)

# 2. XGBoost GPU Huber Regressor
log("Training XGB64_Huber (GPU)...")
X_eval = df.loc[eval_m, all_feats]
for tcol, pcol in (("fwd_ret_1h_dn", "xgb64_1h"), ("fwd_ret_4h_dn", "xgb64_4h")):
    mtr = tr_m & df[tcol].notna()
    xm = xgb.XGBRegressor(
        n_estimators=600, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=15.0, min_child_weight=2000, objective="reg:pseudohubererror", huber_slope=0.01,
        tree_method="hist", device="cuda", random_state=0,
    )
    xm.fit(df.loc[mtr, all_feats], df.loc[mtr, tcol].to_numpy())
    out_df[pcol] = xm.predict(X_eval).astype(np.float32)

# 3. XGBoost GPU Pairwise Ranker (LambdaMART)
log("Training XGBRanker64 (GPU rank:pairwise)...")
for hcol, pcol in (("fwd_ret_1h_dn", "xgbrank64_1h"), ("fwd_ret_4h_dn", "xgbrank64_4h")):
    mtr = tr_m & df[hcol].notna()
    sub = df.loc[mtr, ["date", hcol] + all_feats].sort_values(["date", "bar_index"]).reset_index(drop=True)
    pct = sub.groupby(["date", "bar_index"])[hcol].rank(pct=True)
    rel = np.clip((pct * 20).astype(int), 0, 19)
    qids = sub.groupby(["date", "bar_index"], sort=False).ngroup().to_numpy()
    xr = xgb.XGBRanker(
        n_estimators=500, max_depth=6, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=15.0, min_child_weight=2000, objective="rank:pairwise",
        tree_method="hist", device="cuda", random_state=0,
    )
    xr.fit(sub[all_feats], rel, qid=qids)
    out_df[pcol] = xr.predict(X_eval).astype(np.float32)

eval_df = df.loc[eval_m].reset_index(drop=True)
out_df = out_df.reset_index(drop=True)
for nm, p1c, p4c in [
    ("CatBoost64", "cat64_1h", "cat64_4h"),
    ("XGB64_Huber", "xgb64_1h", "xgb64_4h"),
    ("XGB64_Ranker", "xgbrank64_1h", "xgbrank64_4h"),
]:
    v = eval_ics(eval_df[eval_df.split == "val"].assign(_p=out_df.loc[out_df.split == "val", p1c].values), "_p")
    t = eval_ics(eval_df[eval_df.split == "test"].assign(_p=out_df.loc[out_df.split == "test", p1c].values), "_p")
    v4 = eval_ics(eval_df[eval_df.split == "val"].assign(_p=out_df.loc[out_df.split == "val", p4c].values), "_p")
    t4 = eval_ics(eval_df[eval_df.split == "test"].assign(_p=out_df.loc[out_df.split == "test", p4c].values), "_p")
    v["ic_4h"], v["icir_4h"] = v4["ic_4h"], v4["icir_4h"]
    t["ic_4h"], t["icir_4h"] = t4["ic_4h"], t4["icir_4h"]
    results[nm] = {"val": v, "test": t}
    log(f"  {nm:14s}: VAL 1h={v['ic_1h']:+.4f} b5={v['ic_b5']:+.4f} | TEST 1h={t['ic_1h']:+.4f} b5={t['ic_b5']:+.4f} 4h={t['ic_4h']:+.4f}")

(WORK / "results.json").write_text(json.dumps(results, indent=2, default=str))
out_df.to_parquet(WORK / "predictions.parquet", index=False)
log("DONE")
