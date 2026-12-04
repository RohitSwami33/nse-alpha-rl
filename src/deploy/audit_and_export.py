"""Export serialized 82-feature Stage-1 + Stage-2 artifacts (including News/Announcements/Macro
& NumPy M4_ResMLP_v1 + SAC/CEM) for live deployment on Azure VM, and measure exact
Full News+OHLCV vs Zeroed-News degradation across Val 2025, Test 2026, and Last 6M.
"""
import json
import os
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
SCALER = ROOT / "data" / "kaggle" / "step1_panel_out" / "scaler_params.parquet"
ART = ROOT / "deploy" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

BARS_PER_DAY = 7
COST_MIS = 0.000753
COST_STRESS = 0.00135

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


def build_static_obs(sub_df, p1_col, p4_col):
    p1 = sub_df[p1_col].fillna(0.0).to_numpy(np.float32)
    p4 = sub_df[p4_col].fillna(0.0).to_numpy(np.float32)
    r1 = sub_df.groupby(["date", "bar_index"])[p1_col].rank(pct=True).fillna(0.5).to_numpy(np.float32)
    r4 = sub_df.groupby(["date", "bar_index"])[p4_col].rank(pct=True).fillna(0.5).to_numpy(np.float32)
    p1_sc = np.tanh(p1 * 500.0)
    p4_sc = np.tanh(p4 * 250.0)
    rk1_c = 2.0 * r1 - 1.0
    rk4_c = 2.0 * r4 - 1.0
    is_b5 = (sub_df["bar_index"].to_numpy() == BARS_PER_DAY - 2).astype(np.float32)
    return np.nan_to_num(np.column_stack([
        p1_sc, p4_sc, rk1_c, rk4_c,
        (BARS_PER_DAY - 1 - sub_df["bar_index"].to_numpy(np.float32)) / BARS_PER_DAY,
        is_b5, is_b5 * rk1_c, is_b5 * p1_sc,
        np.clip(sub_df["rvol_1d"].to_numpy(np.float32) * 100.0, 0.0, 5.0),
        np.tanh(sub_df["vol_ratio_5d"].to_numpy(np.float32) - 1.0),
        sub_df["mkt_has_news"].to_numpy(np.float32),
    ]), 0.0).astype(np.float32)


def score_sac_npz(npz_path, sobs):
    sd = np.load(npz_path)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    h = np.maximum(0.0, x @ sd["latent_pi.0.weight"].T + sd["latent_pi.0.bias"])
    h = np.maximum(0.0, h @ sd["latent_pi.2.weight"].T + sd["latent_pi.2.bias"])
    a = np.tanh(h @ sd["mu.weight"].T + sd["mu.bias"])[:, 0]
    return np.clip(a, -1.0, 1.0).astype(np.float32)


def score_cem_theta(json_path, sobs):
    raw_j = json.loads(Path(json_path).read_text())
    th = np.array(raw_j["theta"] if isinstance(raw_j, dict) else raw_j, dtype=np.float32)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    return np.clip(x @ th, -1.0, 1.0).astype(np.float32)


def engineer_64bar_features(df: pd.DataFrame, zero_news: bool = False):
    df = df.sort_values(["symbol", "time"]).reset_index(drop=True)
    if zero_news:
        for c in ("ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
                  "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
                  "et_unavailable", "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
                  "gd_conflict_share", "gd_poli_share"):
            if c in df.columns:
                df[c] = 0.0
    gkey = ["date", "bar_index"]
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
    return df, tech_feats, news_feats, all_feats


def eval_mis(sub_df, score_col):
    rets, dates, wins, turns = [], [], [], []
    for d, g in sub_df.groupby("date", sort=True):
        if len(g) < 6:
            continue
        il = g[score_col].idxmax()
        is_ = g[score_col].idxmin()
        rl = float(g.loc[il, "fwd_ret_1h"]) - COST_MIS
        rs = -float(g.loc[is_, "fwd_ret_1h"]) - COST_MIS
        rets.append(0.5 * (rl + rs)); dates.append(d)
        wins.extend([rl > 0, rs > 0])
        turns.extend([float(g.loc[il, "turn_rs"]), float(g.loc[is_, "turn_rs"])])
    sr = pd.Series(rets, index=dates)
    eq = 1000.0 * (1.0 + sr).cumprod()
    mr = (1.0 + sr).groupby(sr.index.to_period("M")).prod() - 1.0
    return {
        "final": round(float(eq.iloc[-1]), 2),
        "sh": round(float(sr.mean() / (sr.std() + 1e-12) * np.sqrt(252)), 2),
        "dd": round(float((1.0 - eq / eq.cummax()).max() * 100.0), 2),
        "mo": f"{int((mr > 0).sum())}/{len(mr)}",
        "worst": round(float(mr.min() * 100.0), 2),
    }


def z_blend(df, cols, std_scale):
    parts = []
    for c in cols:
        s = df[c].fillna(0.0)
        mu = s.groupby([df["date"], df["bar_index"]]).transform("mean")
        sd = s.groupby([df["date"], df["bar_index"]]).transform("std").replace(0.0, 1.0).fillna(1.0)
        parts.append(((s - mu) / sd).fillna(0.0))
    return (np.mean(parts, axis=0) * std_scale).astype(np.float32)


def main():
    cols = [
        "symbol", "time", "date", "bar_index", "split", "high", "low", "close", "volume",
        "log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d",
        "bar_duration_mins", "minutes_since_prev_bar",
        "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
        "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
        "et_unavailable", "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
        "gd_conflict_share", "gd_poli_share", "fwd_ret_1h", "fwd_ret_4h",
    ]
    log("Loading panel...")
    raw = pd.read_parquet(PANEL, columns=cols)
    raw["time"] = pd.to_datetime(raw["time"])
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    gkey = ["date", "bar_index"]
    for tgt in ("fwd_ret_1h", "fwd_ret_4h"):
        raw[f"{tgt}_dn"] = (raw[tgt] - raw.groupby(gkey)[tgt].transform("mean")).astype(np.float32)

    df_full, tech_feats, news_feats, all_feats = engineer_64bar_features(raw, zero_news=False)
    df_full = df_full[df_full["_obs_count"] >= 63].reset_index(drop=True)
    df_full[all_feats] = df_full[all_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    tr_m = df_full["split"] == "train"
    eval_m = df_full["split"].isin(["val", "test"])

    # Train and SAVE full 82-feature models (Huber, Reg, Ranker, Ridge) WITH news/macro
    def fit_lgbm_pair(X_tr_1, y1, X_tr_4, y4, objective="regression"):
        models = {}
        n_thr = os.cpu_count() or 8
        for name_h, Xtr, y in (("1h", X_tr_1, y1), ("4h", X_tr_4, y4)):
            params = dict(objective=objective, learning_rate=0.03, num_leaves=63,
                          min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
                          bagging_freq=1, lambda_l2=10.0, num_threads=n_thr, verbosity=-1, seed=0)
            if objective == "huber":
                params["alpha"] = 0.01
            models[name_h] = lgb.train(params, lgb.Dataset(Xtr, label=y), num_boost_round=500)
        return models

    def fit_ranker_pair(df_tr, feats):
        models = {}
        n_thr = os.cpu_count() or 8
        for hcol, nm in (("fwd_ret_1h_dn", "1h"), ("fwd_ret_4h_dn", "4h")):
            mtr = df_tr[hcol].notna()
            # Drop duplicate bar_index since it's already in feats
            sub = df_tr.loc[mtr, ["date", hcol] + feats].sort_values(["date", "bar_index"]).reset_index(drop=True)
            pct = sub.groupby(["date", "bar_index"])[hcol].rank(pct=True)
            rel = np.clip((pct * 20).astype(int), 0, 19)
            grp_sizes = sub.groupby(["date", "bar_index"], sort=False).size().to_numpy()
            rparams = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[5, 20],
                           label_gain=list(range(20)), learning_rate=0.04, num_leaves=63,
                           min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
                           bagging_freq=1, lambda_l2=10.0, num_threads=n_thr, verbosity=-1, seed=0)
            models[nm] = lgb.train(rparams, lgb.Dataset(sub[feats], label=rel, group=grp_sizes), num_boost_round=400)
        return models

    df_tr = df_full[tr_m]
    m1 = df_tr["fwd_ret_1h_dn"].notna()
    m4 = df_tr["fwd_ret_4h_dn"].notna()

    log(f"Training deployable 82-feat models ({len(all_feats)} feats: {len(tech_feats)} tech + {len(news_feats)} news)...")
    lgb_hub_82 = fit_lgbm_pair(df_tr.loc[m1, all_feats], df_tr.loc[m1, "fwd_ret_1h_dn"],
                               df_tr.loc[m4, all_feats], df_tr.loc[m4, "fwd_ret_4h_dn"], "huber")
    log("  Huber 1h/4h done")
    lgb_reg_82 = fit_lgbm_pair(df_tr.loc[m1, all_feats], df_tr.loc[m1, "fwd_ret_1h_dn"],
                               df_tr.loc[m4, all_feats], df_tr.loc[m4, "fwd_ret_4h_dn"], "regression")
    log("  Reg 1h/4h done")
    lgb_rnk_82 = fit_ranker_pair(df_tr, all_feats)
    log("  Ranker 1h/4h done")

    # Ridge 82
    X1 = df_tr.loc[m1, all_feats].to_numpy(np.float64)
    mu82 = X1.mean(0); sd82 = np.where(X1.std(0) > 1e-6, X1.std(0), 1.0)
    X1z = np.column_stack([(X1 - mu82) / sd82, np.ones(len(X1))])
    eye = np.eye(X1z.shape[1]); eye[-1, -1] = 0.0
    w_r1 = np.linalg.solve(X1z.T @ X1z + 1e5 * eye, X1z.T @ df_tr.loc[m1, "fwd_ret_1h_dn"].to_numpy(np.float64))
    X4 = df_tr.loc[m4, all_feats].to_numpy(np.float64)
    X4z = np.column_stack([(X4 - mu82) / sd82, np.ones(len(X4))])
    w_r4 = np.linalg.solve(X4z.T @ X4z + 1e5 * eye, X4z.T @ df_tr.loc[m4, "fwd_ret_4h_dn"].to_numpy(np.float64))

    # Save artifacts cleanly
    lgb_hub_82["1h"].save_model(str(ART / "lgb82_huber_1h.txt"))
    lgb_hub_82["4h"].save_model(str(ART / "lgb82_huber_4h.txt"))
    lgb_reg_82["1h"].save_model(str(ART / "lgb82_reg_1h.txt"))
    lgb_reg_82["4h"].save_model(str(ART / "lgb82_reg_4h.txt"))
    lgb_rnk_82["1h"].save_model(str(ART / "lgb82_rank_1h.txt"))
    lgb_rnk_82["4h"].save_model(str(ART / "lgb82_rank_4h.txt"))
    np.savez(ART / "ridge82.npz", mu=mu82, sd=sd82, w1=w_r1, w4=w_r4, feats=np.array(all_feats))
    shutil.copy2(ROOT / "data/rl_out/tab64_ens_mn/cem_theta.json", ART / "cem_tab64_ens_theta.json")
    shutil.copy2(ROOT / "data/rl_out/grand_mn/cem_theta.json", ART / "cem_grand_theta.json")

    # Also build zeroed-news eval copy to quantify exact impact of News vs Zero News on same 82-feat pipeline!
    ev_news = df_full[eval_m].copy().reset_index(drop=True)
    ev_nonews = ev_news.copy()
    for c in news_feats:
        ev_nonews[c] = 0.0

    # Merge exact saved M4_ResMLP_v1 Val+Test preds for full fidelity check
    mlp_df = pd.concat([
        pd.read_parquet(ROOT / "data/kaggle/m4_mlp_out/predictions_val.parquet"),
        pd.read_parquet(ROOT / "data/kaggle/m4_mlp_out/predictions_test.parquet"),
    ], ignore_index=True)[["symbol", "time", "pred_1h", "pred_4h"]].rename(
        columns={"pred_1h": "mlp1", "pred_4h": "mlp4"}
    ).drop_duplicates(["symbol", "time"])
    mlp_df["time"] = pd.to_datetime(mlp_df["time"])

    for tag, ev in [("WITH_NEWS_82", ev_news), ("ZERO_NEWS_SIM", ev_nonews)]:
        ev["turn_rs"] = ev["close"] * ev["volume"]
        ev = ev.merge(mlp_df, on=["symbol", "time"], how="left")
        X_ev = ev[all_feats]
        ev["hub1"] = lgb_hub_82["1h"].predict(X_ev).astype(np.float32)
        ev["hub4"] = lgb_hub_82["4h"].predict(X_ev).astype(np.float32)
        ev["reg1"] = lgb_reg_82["1h"].predict(X_ev).astype(np.float32)
        ev["reg4"] = lgb_reg_82["4h"].predict(X_ev).astype(np.float32)
        ev["rnk1"] = lgb_rnk_82["1h"].predict(X_ev).astype(np.float32)
        ev["rnk4"] = lgb_rnk_82["4h"].predict(X_ev).astype(np.float32)
        X_ev_z = np.column_stack([(X_ev.to_numpy(np.float64) - mu82) / sd82, np.ones(len(ev))])
        ev["rid1"] = (X_ev_z @ w_r1).astype(np.float32)
        ev["rid4"] = (X_ev_z @ w_r4).astype(np.float32)

        ev["tabens_1"] = z_blend(ev, ["hub1", "reg1", "rnk1"], 0.000734)
        ev["tabens_4"] = z_blend(ev, ["hub4", "reg4", "rnk4"], 0.001200)
        ev["grand_1"] = z_blend(ev, ["hub1", "reg1", "rnk1", "mlp1", "rid1"], 0.000832)
        ev["grand_4"] = z_blend(ev, ["hub4", "reg4", "rnk4", "mlp4", "rid4"], 0.001400)

        obs_te = build_static_obs(ev, "tabens_1", "tabens_4")
        obs_ge = build_static_obs(ev, "grand_1", "grand_4")
        ev["s_rnk"] = ev["rnk1"]
        ev["s_tabsac"] = score_sac_npz(ART / "sac_tab64_ens_actor.npz", obs_te)
        ev["s_tabcem"] = score_cem_theta(ART / "cem_tab64_ens_theta.json", obs_te)
        ev["s_grandcem"] = score_cem_theta(ART / "cem_grand_theta.json", obs_ge)
        ev["s_grandsac"] = score_sac_npz(ART / "sac_grand_actor.npz", obs_ge)

        liq = (
            (ev["bar_index"] == BARS_PER_DAY - 2)
            & (ev["fwd_ret_1h"].abs() <= 0.25)
            & (ev["turn_rs"] >= 2e7)
            & (ev["high"] > ev["low"])
            & (ev["log_ret_1h"].abs() > 1e-6)
        )
        b5 = ev.loc[liq].copy().reset_index(drop=True)
        for c in ("s_rnk", "s_tabsac", "s_tabcem", "s_grandcem", "s_grandsac"):
            mu = b5.groupby("date")[c].transform("mean")
            sd = b5.groupby("date")[c].transform("std").replace(0.0, 1.0).fillna(1.0)
            b5[c + "_z"] = ((b5[c] - mu) / sd).fillna(0.0)
        b5["safest4"] = 0.25 * (b5["s_rnk_z"] + b5["s_tabsac_z"] + b5["s_grandcem_z"] + b5["s_grandsac_z"])

        for mod_nm, col in [(f"Safest4 [{tag}]", "safest4"), (f"TabEns_CEM [{tag}]", "s_tabcem_z")]:
            for label, sub in [
                ("Val 2025", b5[b5["split"] == "val"]),
                ("Test 2026 Full", b5[b5["split"] == "test"]),
                ("Test Last 6M", b5[(b5["split"] == "test") & (b5["date"] >= "2026-06-01")]),
            ]:
                m = eval_mis(sub, col)
                log(f"  {mod_nm:32s} | {label:15s} -> Rs {m['final']:7.2f} | Sh {m['sh']:+5.2f} | DD {m['dd']:4.2f}% | Mo {m['mo']} (wr {m['worst']:+.2f}%)")

    # Save exact universe symbols (Test 2026 501 tickers)
    syms = sorted(df_full[df_full["split"] == "test"]["symbol"].unique().tolist())
    (ART / "symbols.json").write_text(json.dumps(syms, indent=2))
    log(f"Exported artifacts to {ART} ({len(syms)} symbols)")


if __name__ == "__main__":
    main()
