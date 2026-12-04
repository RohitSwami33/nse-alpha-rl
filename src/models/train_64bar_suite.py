"""64-bar GBDT (Regression, Huber, LambdaMART Ranker, Tech-Only Ablation) & Ridge Regression Suite + News/Announcement Audit.

Trains strictly on `train` (2021-2024), tunes/validates on `val` (2025),
evaluates OOS on `test` (2026), and exports predictions to data/kaggle/tab64_out/.
"""
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
SCALER = ROOT / "data" / "kaggle" / "step1_panel_out" / "scaler_params.parquet"
OUT = ROOT / "data" / "kaggle" / "tab64_out"
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
def log(m):
    print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


log("Loading step1-panel...")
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
df = pd.read_parquet(PANEL, columns=cols)
df["time"] = pd.to_datetime(df["time"])
df["date"] = pd.to_datetime(df["date"]).dt.normalize()
df = df.sort_values(["symbol", "time"]).reset_index(drop=True)

# Clean targets: cross-sectionally demeaned per (date, bar_index)
gkey = ["date", "bar_index"]
for tgt in ("fwd_ret_1h", "fwd_ret_4h"):
    df[f"{tgt}_dn"] = (df[tgt] - df.groupby(gkey)[tgt].transform("mean")).astype(np.float32)

# Derived mean news intensities (panel stores sums)
df["ann_dec_6h_mean"] = (df["ann_dec_6h"] / (df["ann_count"] + 1.0)).astype(np.float32)
df["mkt_dec_6h_mean"] = (df["mkt_dec_6h"] / (df["mkt_count"] + 1.0)).astype(np.float32)
df["mkt_dec_24h_mean"] = (df["mkt_dec_24h"] / (df["mkt_count"] + 1.0)).astype(np.float32)

# Raw coverage audit before z-scoring
news_audit = {}
for sp in ("train", "val", "test"):
    sub = df[df["split"] == sp]
    news_audit[sp] = {
        "rows": int(len(sub)),
        "ann_has_news_pct": float((sub["ann_has_news"] > 0).mean() * 100.0),
        "ann_count_gt0_pct": float((sub["ann_count"] > 0).mean() * 100.0),
        "mkt_has_news_pct": float((sub["mkt_has_news"] > 0).mean() * 100.0),
        "et_unavail_pct": float((sub["et_unavailable"] > 0).mean() * 100.0),
        "gd_active_pct": float((sub["gd_evt_count_48h"] > 0).mean() * 100.0),
        "ann_nonzero_corr_bar5_1h": float(
            sub[(sub["bar_index"] == 5) & (sub["ann_has_news"] > 0)]["ann_dec_6h"].corr(
                sub[(sub["bar_index"] == 5) & (sub["ann_has_news"] > 0)]["fwd_ret_1h_dn"],
                method="spearman"
            )
        ),
    }
log(f"News/Macro coverage audit: {json.dumps(news_audit, indent=2)}")

# Build 64-bar lag & rolling features strictly per symbol (backward-only!)
log("Engineering 64-bar lag, rolling, interaction & cross-sectional features...")
df["_obs_count"] = df.groupby("symbol").cumcount()
sym_g = df.groupby("symbol", sort=False)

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

# 1. Explicit 64-bar lags of log_ret_1h, vol_ratio_5d, rvol_1d
ret_clean = df["log_ret_1h"].fillna(0.0).astype(np.float32)
df["_ret_clean"] = ret_clean
rg = df.groupby("symbol", sort=False)["_ret_clean"]
for k in (1, 2, 3, 4, 5, 6, 7, 14, 21, 35, 63):
    cname = f"ret_lag_{k}"
    df[cname] = rg.shift(k).fillna(0.0).astype(np.float32)
    tech_feats.append(cname)

# 2. Cumulative returns & rolling distribution over the 64-bar window
for w in (2, 4, 7, 14, 35, 64):
    cname = f"cum_ret_{w}"
    df[cname] = rg.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    tech_feats.append(cname)

df["ret_mean_64"] = (df["cum_ret_64"] / 64.0).astype(np.float32)
df["ret_std_64"] = rg.rolling(64, min_periods=8).std().reset_index(level=0, drop=True).fillna(0.01).astype(np.float32)
df["ret_min_64"] = rg.rolling(64, min_periods=1).min().reset_index(level=0, drop=True).astype(np.float32)
df["ret_max_64"] = rg.rolling(64, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
df["ret_z_64"] = ((ret_clean - df["ret_mean_64"]) / (df["ret_std_64"] + 1e-4)).astype(np.float32)
df["ret_vs_max64"] = (ret_clean - df["ret_max_64"]).astype(np.float32)
df["ret_vs_min64"] = (ret_clean - df["ret_min_64"]).astype(np.float32)
tech_feats.extend(["ret_mean_64", "ret_std_64", "ret_min_64", "ret_max_64", "ret_z_64", "ret_vs_max64", "ret_vs_min64"])

# 3. Volatility & volume 64-bar lags + surges
vr_clean = df["vol_ratio_5d"].fillna(1.0).astype(np.float32)
df["_vr_clean"] = vr_clean
vg = df.groupby("symbol", sort=False)["_vr_clean"]
for k in (1, 2, 7, 14, 35):
    cname = f"vr_lag_{k}"
    df[cname] = vg.shift(k).fillna(1.0).astype(np.float32)
    tech_feats.append(cname)
df["vr_mean_64"] = vg.rolling(64, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
df["vr_max_64"] = vg.rolling(64, min_periods=1).max().reset_index(level=0, drop=True).astype(np.float32)
df["vr_surge_64"] = (vr_clean - df["vr_mean_64"]).astype(np.float32)
rv1_g = df.groupby("symbol", sort=False)["rvol_1d"]
df["rvol_1d_lag7"] = rv1_g.shift(7).fillna(0.0).astype(np.float32)
df["rvol_1d_lag35"] = rv1_g.shift(35).fillna(0.0).astype(np.float32)
df["rvol_ratio_1_5"] = (df["rvol_1d"] / (df["rvol_5d"] + 1e-4)).fillna(1.0).astype(np.float32)
tech_feats.extend(["vr_mean_64", "vr_max_64", "vr_surge_64", "rvol_1d_lag7", "rvol_1d_lag35", "rvol_ratio_1_5"])

# 4. Calendar & bar-5 interactions
is_b5 = (df["bar_index"] == 5).astype(np.float32)
df["is_b5"] = is_b5
df["b5_x_ret0"] = (is_b5 * ret_clean).astype(np.float32)
df["b5_x_cum7"] = (is_b5 * df["cum_ret_7"]).astype(np.float32)
df["b5_x_vr"] = (is_b5 * vr_clean).astype(np.float32)
df["b5_x_retz64"] = (is_b5 * df["ret_z_64"]).astype(np.float32)
tech_feats.extend(["is_b5", "b5_x_ret0", "b5_x_cum7", "b5_x_vr", "b5_x_retz64"])

# 5. Cross-sectional rank/z within exact timestamp (date, bar_index)
for base in ("log_ret_1h", "cum_ret_7", "cum_ret_64", "vol_ratio_5d", "rvol_1d"):
    cn = f"xs_rk_{base}"
    df[cn] = (df.groupby(gkey)[base].rank(pct=True) - 0.5).fillna(0.0).astype(np.float32)
    tech_feats.append(cn)

# 6. 64-bar News, Announcement & Macro rolling history + interactions
ann_g = df.groupby("symbol", sort=False)["ann_has_news"]
annd_g = df.groupby("symbol", sort=False)["ann_dec_6h"]
mkt_g = df.groupby("symbol", sort=False)["mkt_dec_6h_mean"]
gd_g = df.groupby("symbol", sort=False)["gd_tone_48h"]
for w in (7, 21, 64):
    c_a = f"ann_cnt_{w}"
    c_d = f"ann_dec_sum_{w}"
    df[c_a] = ann_g.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    df[c_d] = annd_g.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).astype(np.float32)
    news_feats.extend([c_a, c_d])
df["mkt_dec_mean_64"] = mkt_g.rolling(64, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
df["gd_tone_chg_14"] = (df["gd_tone_48h"] - gd_g.shift(14).fillna(df["gd_tone_48h"])).astype(np.float32)
df["ann_x_ret0"] = (df["ann_has_news"] * ret_clean).astype(np.float32)
df["b5_x_ann6h"] = (is_b5 * df["ann_dec_6h"]).astype(np.float32)
df["xs_rk_ann6h"] = (df.groupby(gkey)["ann_dec_6h"].rank(pct=True) - 0.5).fillna(0.0).astype(np.float32)
news_feats.extend(["mkt_dec_mean_64", "gd_tone_chg_14", "ann_x_ret0", "b5_x_ann6h", "xs_rk_ann6h"])

all_feats = tech_feats + news_feats
df = df.drop(columns=["_ret_clean", "_vr_clean"])

# Restrict to rows with full 64-bar history (exact apples-to-apples with M4 DL models!)
df = df[df["_obs_count"] >= 63].reset_index(drop=True)
df[all_feats] = df[all_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
log(f"Built {len(all_feats)} 64-bar features ({len(tech_feats)} tech + {len(news_feats)} news/macro) on {len(df)} rows")

tr_m = df["split"] == "train"
va_m = df["split"] == "val"
te_m = df["split"] == "test"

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

results = {"news_audit": news_audit, "n_tech_feats": len(tech_feats), "n_news_feats": len(news_feats)}
out_df = df[["symbol", "time", "date", "bar_index", "split"]].copy()

# 1. Ridge Regression (closed-form solved via train X^T X + lambda I)
log("Training Ridge64 (closed-form across lambdas, tuned on Val 2025)...")
tr_valid_1 = tr_m & df["fwd_ret_1h_dn"].notna()
tr_valid_4 = tr_m & df["fwd_ret_4h_dn"].notna()
X_tr = df.loc[tr_valid_1, all_feats].to_numpy(np.float64)
mu_x = X_tr.mean(0); sd_x = np.where(X_tr.std(0) > 1e-6, X_tr.std(0), 1.0)
X_tr_z = np.column_stack([(X_tr - mu_x) / sd_x, np.ones(len(X_tr))])
y1_tr = df.loc[tr_valid_1, "fwd_ret_1h_dn"].to_numpy(np.float64)
XtX = X_tr_z.T @ X_tr_z
Xty1 = X_tr_z.T @ y1_tr

X_all_z = np.column_stack([(df[all_feats].to_numpy(np.float64) - mu_x) / sd_x, np.ones(len(df))])
best_lam, best_vic, best_p1 = 1e4, -9e9, None
eye = np.eye(XtX.shape[0]); eye[-1, -1] = 0.0
for lam in (1e2, 1e3, 1e4, 1e5, 5e5):
    w = np.linalg.solve(XtX + lam * eye, Xty1)
    p = (X_all_z @ w).astype(np.float32)
    df["_tmp"] = p
    m = eval_ics(df[va_m], "_tmp")
    if m["ic_1h"] > best_vic:
        best_vic, best_lam, best_p1 = m["ic_1h"], lam, p
# 4h Ridge with chosen best_lam
X_tr4 = df.loc[tr_valid_4, all_feats].to_numpy(np.float64)
X_tr4_z = np.column_stack([(X_tr4 - mu_x) / sd_x, np.ones(len(X_tr4))])
y4_tr = df.loc[tr_valid_4, "fwd_ret_4h_dn"].to_numpy(np.float64)
w4 = np.linalg.solve(X_tr4_z.T @ X_tr4_z + best_lam * eye, X_tr4_z.T @ y4_tr)
out_df["ridge64_1h"] = best_p1
out_df["ridge64_4h"] = (X_all_z @ w4).astype(np.float32)
results["Ridge64"] = {
    "best_lambda": best_lam,
    "val": eval_ics(df[va_m].assign(_tmp=out_df.loc[va_m, "ridge64_1h"]), "_tmp"),
    "test": eval_ics(df[te_m].assign(_tmp=out_df.loc[te_m, "ridge64_1h"]), "_tmp"),
}
results["Ridge64"]["val"]["ic_4h"] = eval_ics(df[va_m].assign(_tmp=out_df.loc[va_m, "ridge64_4h"]), "_tmp")["ic_4h"]
results["Ridge64"]["test"]["ic_4h"] = eval_ics(df[te_m].assign(_tmp=out_df.loc[te_m, "ridge64_4h"]), "_tmp")["ic_4h"]
log(f"Ridge64 (lam={best_lam:.0f}): VAL 1h={results['Ridge64']['val']['ic_1h']:+.4f} b5={results['Ridge64']['val']['ic_b5']:+.4f} | TEST 1h={results['Ridge64']['test']['ic_1h']:+.4f} b5={results['Ridge64']['test']['ic_b5']:+.4f}")

# 2. LightGBM 64-bar Models
def train_lgbm(name, feats, objective="regression", huber_delta=0.01):
    log(f"Training {name} ({len(feats)} feats, obj={objective})...")
    params = dict(
        objective=objective, learning_rate=0.03, num_leaves=63,
        min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=10.0, num_threads=os.cpu_count(), verbosity=-1, seed=0,
    )
    if objective == "huber":
        params["alpha"] = huber_delta
    p1 = np.zeros(len(df), dtype=np.float32)
    p4 = np.zeros(len(df), dtype=np.float32)
    imps = None
    for tcol, arr in (("fwd_ret_1h_dn", p1), ("fwd_ret_4h_dn", p4)):
        mtr = tr_m & df[tcol].notna()
        dtr = lgb.Dataset(df.loc[mtr, feats], label=df.loc[mtr, tcol])
        model = lgb.train(params, dtr, num_boost_round=500)
        arr[:] = model.predict(df[feats]).astype(np.float32)
        if tcol == "fwd_ret_1h_dn":
            g = model.feature_importance(importance_type="gain")
            imps = sorted(zip(feats, g.tolist()), key=lambda x: -x[1])
    df["_tmp"] = p1
    df["_tmp4"] = p4
    v = eval_ics(df[va_m], "_tmp")
    t = eval_ics(df[te_m], "_tmp")
    v4 = eval_ics(df[va_m], "_tmp4")
    t4 = eval_ics(df[te_m], "_tmp4")
    v["ic_4h"], v["icir_4h"] = v4["ic_4h"], v4["icir_4h"]
    t["ic_4h"], t["icir_4h"] = t4["ic_4h"], t4["icir_4h"]
    total_gain = sum(x[1] for x in imps) + 1e-12
    news_set = set(news_feats)
    news_gain_pct = sum(x[1] for x in imps if x[0] in news_set) / total_gain * 100.0
    results[name] = {
        "val": v, "test": t,
        "news_gain_pct": float(news_gain_pct),
        "top20_gain": [(k, round(float(val / total_gain * 100.0), 2)) for k, val in imps[:20]],
    }
    log(f"  {name}: VAL 1h={v['ic_1h']:+.4f} b5={v['ic_b5']:+.4f} | TEST 1h={t['ic_1h']:+.4f} b5={t['ic_b5']:+.4f} 4h={t['ic_4h']:+.4f} | news_gain={news_gain_pct:.1f}%")
    return p1, p4

out_df["lgbm64_tech_1h"], out_df["lgbm64_tech_4h"] = train_lgbm("LGBM64_TechOnly", tech_feats, "regression")
out_df["lgbm64_reg_1h"], out_df["lgbm64_reg_4h"] = train_lgbm("LGBM64_Reg", all_feats, "regression")
out_df["lgbm64_hub_1h"], out_df["lgbm64_hub_4h"] = train_lgbm("LGBM64_Huber", all_feats, "huber", 0.01)

# 3. LightGBM LambdaMART Ranker (grouped by timestamp, optimizing cross-sectional ranking directly)
log("Training LGBM64_Ranker (LambdaMART grouped by date+bar_index)...")
for hcol, pcol in (("fwd_ret_1h_dn", "lgbm64_rank_1h"), ("fwd_ret_4h_dn", "lgbm64_rank_4h")):
    mtr = tr_m & df[hcol].notna()
    sub = df.loc[mtr, ["date", hcol] + all_feats].sort_values(["date", "bar_index"]).reset_index(drop=True)
    # 20 cross-sectional relevance bins (0..19) per (date, bar_index)
    pct = sub.groupby(["date", "bar_index"])[hcol].rank(pct=True)
    rel = np.clip((pct * 20).astype(int), 0, 19)
    grp_sizes = sub.groupby(["date", "bar_index"], sort=False).size().to_numpy()
    dtr = lgb.Dataset(sub[all_feats], label=rel, group=grp_sizes)
    rparams = dict(
        objective="lambdarank", metric="ndcg", ndcg_eval_at=[5, 20],
        label_gain=list(range(20)), learning_rate=0.04, num_leaves=63,
        min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=10.0, num_threads=os.cpu_count(), verbosity=-1, seed=0,
    )
    rmodel = lgb.train(rparams, dtr, num_boost_round=400)
    out_df[pcol] = rmodel.predict(df[all_feats]).astype(np.float32)

df["_tmp"] = out_df["lgbm64_rank_1h"]
df["_tmp4"] = out_df["lgbm64_rank_4h"]
vr = eval_ics(df[va_m], "_tmp"); tr = eval_ics(df[te_m], "_tmp")
vr4 = eval_ics(df[va_m], "_tmp4"); tr4 = eval_ics(df[te_m], "_tmp4")
vr["ic_4h"], vr["icir_4h"] = vr4["ic_4h"], vr4["icir_4h"]
tr["ic_4h"], tr["icir_4h"] = tr4["ic_4h"], tr4["icir_4h"]
results["LGBM64_Ranker"] = {"val": vr, "test": tr}
log(f"  LGBM64_Ranker: VAL 1h={vr['ic_1h']:+.4f} b5={vr['ic_b5']:+.4f} | TEST 1h={tr['ic_1h']:+.4f} b5={tr['ic_b5']:+.4f} 4h={tr['ic_4h']:+.4f}")

(OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))
out_df[out_df["split"].isin(["val", "test"])].to_parquet(OUT / "predictions.parquet", index=False)
# Also save train+val+test predictions for multi-year RL if needed? Val+test is enough for Val-fit RL (17MB vs 80MB)
log(f"Saved {OUT / 'predictions.parquet'} and results.json DONE")
