"""Grand Liquid & Non-Circuit Benchmark (<= 2 trades/day, Rs 1,000 start).

Strictly filters bar 5 trades to realistic liquid execution:
  - abs(fwd_ret_1h) <= 0.25 (corporate-action discontinuity guard)
  - close * volume >= Rs 2 Crore (liquid mid/large-caps only)
  - high > low and |log_ret_1h| > 1e-6 (no circuit-locked / zero-trade stale bars)

Benchmarks all Stage-1 models (M3, M4 DL, 64-bar Ridge/LGBM/CatBoost/XGBoost/CrossFormer)
+ all Stage-2 RL policies (SAC, PPO, GRPO, DPO->CEM, CEM) + 2-way & 3-way blends,
ranked strictly by Val 2025 Sharpe and evaluated once OOS on Test 2026.
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO, SAC

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
OUT = ROOT / "data" / "rl_out" / "final_liquid_benchmark"
OUT.mkdir(parents=True, exist_ok=True)

COST_MIS = 0.000753
COST_STRESS = 0.00135
BARS_PER_DAY = 7
ACTIONS = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


class PortfolioPolicy(nn.Module):
    def __init__(self, in_dim=12, hid=64, n_act=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, n_act),
        )

    def forward(self, x):
        return 2.5 * torch.tanh(self.net(x) / 2.5)


def load_std_preds(spec, pfx):
    p = Path(spec)
    if p.is_dir():
        files = [p / n for n in ("predictions_val.parquet", "predictions_test.parquet", "predictions.parquet")
                 if (p / n).exists()]
    else:
        files = [p]
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "run" in raw.columns and raw["run"].nunique() > 1:
        raw = raw[raw["run"] == "C"]
    if {"pred_1h", "pred_4h"}.issubset(raw.columns):
        pv = raw[["symbol", "time", "pred_1h", "pred_4h"]].rename(
            columns={"pred_1h": f"{pfx}_p1", "pred_4h": f"{pfx}_p4"})
    else:
        pv = (raw.pivot_table(index=["symbol", "time"], columns="target", values="pred")
              .reset_index().rename(columns={"fwd_ret_1h": f"{pfx}_p1", "fwd_ret_4h": f"{pfx}_p4"}))
    pv["time"] = pd.to_datetime(pv["time"])
    return pv.drop_duplicates(["symbol", "time"])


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


def score_sac(path, sobs):
    m = SAC.load(path)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    a, _ = m.predict(x, deterministic=True)
    return np.clip(a[:, 0], -1.0, 1.0).astype(np.float32)


def score_ppo(path, sobs):
    m = PPO.load(path)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    with torch.no_grad():
        dist = m.policy.get_distribution(torch.as_tensor(x, device=m.device))
        probs = dist.distribution.probs.cpu().numpy()
    return (probs[:, 2] - probs[:, 0]).astype(np.float32)


def score_pol(path, sobs):
    pol = PortfolioPolicy()
    pol.load_state_dict(torch.load(path, weights_only=True))
    pol.eval()
    x = torch.cat([torch.from_numpy(sobs), torch.zeros((len(sobs), 1), dtype=torch.float32)], dim=-1)
    with torch.no_grad():
        probs = F.softmax(pol(x), dim=-1)
        return (probs * ACTIONS.unsqueeze(0)).sum(dim=-1).numpy().astype(np.float32)


def score_cem_theta(json_path, sobs):
    raw_j = json.loads(Path(json_path).read_text())
    th = np.array(raw_j["theta"] if isinstance(raw_j, dict) else raw_j, dtype=np.float32)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    return np.clip(x @ th, -1.0, 1.0).astype(np.float32)


def main():
    log("Loading panel & Stage-1 predictions...")
    panel = pd.read_parquet(
        PANEL, columns=["symbol", "time", "date", "bar_index", "split", "high", "low", "close", "volume",
                        "log_ret_1h", "fwd_ret_1h", "rvol_1d", "vol_ratio_5d", "mkt_has_news"]
    )
    panel["time"] = pd.to_datetime(panel["time"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()

    df = panel[panel["split"].isin(["val", "test"])].copy()
    t64 = pd.read_parquet(ROOT / "data" / "kaggle" / "tab64_out" / "predictions.parquet")
    t64["time"] = pd.to_datetime(t64["time"])
    df = df.merge(t64.drop(columns=["date", "bar_index", "split"]), on=["symbol", "time"], how="inner")

    for pfx, spec in [
        ("m3", ROOT / "data" / "kaggle" / "m3_baseline_out" / "predictions_full_oof.parquet"),
        ("tf", ROOT / "data" / "kaggle" / "m4_transformer_out"),
        ("mlp", ROOT / "data" / "kaggle" / "m4_mlp_out"),
        ("lp", ROOT / "data" / "kaggle" / "m4_looped_out"),
        ("lstm", ROOT / "data" / "kaggle" / "m4_lstm_out"),
        ("ens5", ROOT / "data" / "kaggle" / "m4_ens_out"),
    ]:
        df = df.merge(load_std_preds(spec, pfx), on=["symbol", "time"], how="left")

    # Optional Kaggle v2 outputs if ready & positive
    catxgb_p = ROOT / "data" / "kaggle" / "m4_catxgb_out" / "predictions.parquet"
    has_catxgb = False
    if catxgb_p.exists():
        cx = pd.read_parquet(catxgb_p)
        cx["time"] = pd.to_datetime(cx["time"])
        keep_c = [c for c in cx.columns if c not in ("date", "bar_index", "split")]
        df = df.merge(cx[keep_c].drop_duplicates(["symbol", "time"]), on=["symbol", "time"], how="left")
        has_catxgb = True

    cf_p = ROOT / "data" / "kaggle" / "m4_crossformer_out" / "results.json"
    has_cf = False
    if cf_p.exists():
        cf_res = json.loads(cf_p.read_text())
        if cf_res.get("val", {}).get("ic_1h", -1) > 0.01:
            df = df.merge(load_std_preds(cf_p.parent, "cf"), on=["symbol", "time"], how="left")
            has_cf = True

    kr_dir = ROOT / "data" / "kaggle" / "m4_kronos_out"
    has_kf, has_kp = False, False
    if (kr_dir / "predictions_frozen_val.parquet").exists():
        kf = pd.concat([
            pd.read_parquet(kr_dir / "predictions_frozen_val.parquet"),
            pd.read_parquet(kr_dir / "predictions_frozen_test.parquet"),
        ], ignore_index=True).rename(columns={"pred_1h": "kf_p1", "pred_4h": "kf_p4"})
        kf["time"] = pd.to_datetime(kf["time"])
        df = df.merge(kf.drop_duplicates(["symbol", "time"]), on=["symbol", "time"], how="left")
        has_kf = True
    if (kr_dir / "predictions_post_val.parquet").exists():
        kp = pd.concat([
            pd.read_parquet(kr_dir / "predictions_post_val.parquet"),
            pd.read_parquet(kr_dir / "predictions_post_test.parquet"),
        ], ignore_index=True).rename(columns={"pred_1h": "kp_p1", "pred_4h": "kp_p4"})
        kp["time"] = pd.to_datetime(kp["time"])
        df = df.merge(kp.drop_duplicates(["symbol", "time"]), on=["symbol", "time"], how="left")
        has_kp = True

    df = df.sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)
    df["turn_rs"] = df["close"] * df["volume"]

    # Build RL static obs strictly for key Stage-1 feeds before bar-5 filtering (so grouping is consistent)
    obs_m3 = build_static_obs(df, "m3_p1", "m3_p4")
    obs_tf = build_static_obs(df, "tf_p1", "tf_p4")
    obs_lp = build_static_obs(df, "lp_p1", "lp_p4")
    obs_ens5 = build_static_obs(df, "ens5_p1", "ens5_p4")
    obs_hub = build_static_obs(df, "lgbm64_hub_1h", "lgbm64_hub_4h")
    obs_tabens = build_static_obs(
        df.assign(
            _te1=(df["lgbm64_hub_1h"].fillna(0) + df["lgbm64_tech_1h"].fillna(0) + df["lgbm64_rank_1h"].fillna(0)) / 3.0,
            _te4=(df["lgbm64_hub_4h"].fillna(0) + df["lgbm64_tech_4h"].fillna(0) + df["lgbm64_rank_4h"].fillna(0)) / 3.0,
        ), "_te1", "_te4"
    )
    if (ROOT / "data" / "kaggle" / "tab64_ens_out" / "predictions.parquet").exists():
        te_df = load_std_preds(ROOT / "data" / "kaggle" / "tab64_ens_out", "tabens")
        df = df.merge(te_df, on=["symbol", "time"], how="left")
        obs_tabens = build_static_obs(df, "tabens_p1", "tabens_p4")

    obs_cat = build_static_obs(df, "cat64_1h", "cat64_4h") if has_catxgb else obs_hub
    obs_grand = obs_tabens
    has_grand = False
    if (ROOT / "data" / "kaggle" / "grand_ens_out" / "predictions.parquet").exists():
        ge_df = load_std_preds(ROOT / "data" / "kaggle" / "grand_ens_out", "grand")
        df = df.merge(ge_df, on=["symbol", "time"], how="left")
        obs_grand = build_static_obs(df, "grand_p1", "grand_p4")
        has_grand = True

    scores = {
        "M3_p1": df["m3_p1"].fillna(0.0).to_numpy(np.float32),
        "TF_p1": df["tf_p1"].fillna(0.0).to_numpy(np.float32),
        "MLP_p1": df["mlp_p1"].fillna(0.0).to_numpy(np.float32),
        "LP_p1": df["lp_p1"].fillna(0.0).to_numpy(np.float32),
        "LSTM_p1": df["lstm_p1"].fillna(0.0).to_numpy(np.float32),
        "ENS5_p1": df["ens5_p1"].fillna(0.0).to_numpy(np.float32),
        "Ridge64_p1": df["ridge64_1h"].fillna(0.0).to_numpy(np.float32),
        "LGBM64_Tech": df["lgbm64_tech_1h"].fillna(0.0).to_numpy(np.float32),
        "LGBM64_Reg": df["lgbm64_reg_1h"].fillna(0.0).to_numpy(np.float32),
        "LGBM64_Hub": df["lgbm64_hub_1h"].fillna(0.0).to_numpy(np.float32),
        "LGBM64_Rank": df["lgbm64_rank_1h"].fillna(0.0).to_numpy(np.float32),
    }
    if has_catxgb:
        for nm, col in [("CatBoost64", "cat64_1h"), ("XGB64_Hub", "xgb64_1h"), ("XGB64_Rank", "xgbrank64_1h")]:
            if col in df.columns:
                scores[nm] = df[col].fillna(0.0).to_numpy(np.float32)
    if has_cf:
        scores["CrossFormer"] = df["cf_p1"].fillna(0.0).to_numpy(np.float32)
    if has_grand:
        scores["Grand_p1"] = df["grand_p1"].fillna(0.0).to_numpy(np.float32)
    if has_kf:
        scores["Kronos_Frozen"] = df["kf_p1"].fillna(0.0).to_numpy(np.float32)
    if has_kp:
        scores["Kronos_Post"] = df["kp_p1"].fillna(0.0).to_numpy(np.float32)

    rl_cands = [
        ("GBDT_SAC", "sac", "data/rl_out/gbdt_mn/sac_gbdt_mn.zip", obs_m3),
        ("GBDT_PPO", "ppo", "data/rl_out/gbdt_mn/ppo_gbdt_mn.zip", obs_m3),
        ("M4_SAC", "sac", "data/rl_out/m4_mn/sac_m4_mn.zip", obs_tf),
        ("M4_GRPO", "pol", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", obs_tf),
        ("LP_M4GRPO", "pol", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", obs_lp),
        ("M4_DPO_to_CEM", "pol", "data/rl_out/combo_search/M4_DPO_to_CEM.pt", obs_tf),
        ("ENS5_SAC", "sac", "data/rl_out/ens5_mn/sac_ens5_mn.zip", obs_ens5),
        ("ENS5_PPO", "ppo", "data/rl_out/ens5_mn/ppo_ens5_mn.zip", obs_ens5),
        ("ENS5_GRPO", "pol", "data/rl_out/ens5_grpo/grpo_ens5_grpo.pt", obs_ens5),
        ("Hub64_SAC", "sac", "data/rl_out/lgbm64_hub_mn/sac_lgbm64_hub_mn.zip", obs_hub),
        ("Hub64_PPO", "ppo", "data/rl_out/lgbm64_hub_mn/ppo_lgbm64_hub_mn.zip", obs_hub),
        ("Hub64_GRPO", "pol", "data/rl_out/lgbm64_hub_grpo/grpo_lgbm64_hub_grpo.pt", obs_hub),
        ("Hub64_CEM", "cem", "data/rl_out/lgbm64_hub_mn/cem_theta.json", obs_hub),
        ("TabEns_SAC", "sac", "data/rl_out/tab64_ens_mn/sac_tab64_ens_mn.zip", obs_tabens),
        ("TabEns_PPO", "ppo", "data/rl_out/tab64_ens_mn/ppo_tab64_ens_mn.zip", obs_tabens),
        ("TabEns_GRPO", "pol", "data/rl_out/tab64_ens_grpo/grpo_tab64_ens_grpo.pt", obs_tabens),
        ("TabEns_CEM", "cem", "data/rl_out/tab64_ens_mn/cem_theta.json", obs_tabens),
        ("Cat64_SAC", "sac", "data/rl_out/cat64_mn/sac_cat64_mn.zip", obs_cat),
        ("Cat64_PPO", "ppo", "data/rl_out/cat64_mn/ppo_cat64_mn.zip", obs_cat),
        ("Cat64_GRPO", "pol", "data/rl_out/cat64_grpo/grpo_cat64_grpo.pt", obs_cat),
        ("Cat64_CEM", "cem", "data/rl_out/cat64_mn/cem_theta.json", obs_cat),
        ("Grand_SAC", "sac", "data/rl_out/grand_mn/sac_grand_mn.zip", obs_grand),
        ("Grand_PPO", "ppo", "data/rl_out/grand_mn/ppo_grand_mn.zip", obs_grand),
        ("Grand_GRPO", "pol", "data/rl_out/grand_grpo/grpo_grand_grpo.pt", obs_grand),
        ("Grand_CEM", "cem", "data/rl_out/grand_mn/cem_theta.json", obs_grand),
    ]
    for nm, kind, rel, sobs in rl_cands:
        p = ROOT / rel
        if not p.exists():
            continue
        if kind == "sac": scores[nm] = score_sac(p, sobs)
        elif kind == "ppo": scores[nm] = score_ppo(p, sobs)
        elif kind == "pol": scores[nm] = score_pol(p, sobs)
        elif kind == "cem": scores[nm] = score_cem_theta(p, sobs)

    # Filter strictly to liquid, non-circuit bar-5 rows BEFORE cross-sectional z-scoring!
    liq_mask = ((df["bar_index"] == BARS_PER_DAY - 2) &
                (df["fwd_ret_1h"].abs() <= 0.25) &
                (df["turn_rs"] >= 2e7) &
                (df["high"] > df["low"]) &
                (df["log_ret_1h"].abs() > 1e-6)).to_numpy()

    b5 = df.loc[liq_mask, ["date", "split", "close", "turn_rs", "fwd_ret_1h"]].copy().reset_index(drop=True)
    names = list(scores.keys())
    Z = np.empty((len(b5), len(names)), dtype=np.float64)
    grp = [b5["date"]]
    for j, nm in enumerate(names):
        s = pd.Series(scores[nm][liq_mask], index=b5.index)
        mu = s.groupby(grp).transform("mean")
        sd = s.groupby(grp).transform("std").replace(0.0, 1.0).fillna(1.0)
        Z[:, j] = ((s - mu) / sd).fillna(0.0).to_numpy(np.float64)

    log(f"Liquid bar-5 rows: val={(b5.split=='val').sum()} test={(b5.split=='test').sum()} | models ({len(names)}): {names}")

    def make_tuples(split_name, max_price=None):
        m = (b5["split"].to_numpy() == split_name)
        if max_price is not None:
            m = m & (b5["close"].to_numpy() <= max_price)
        idx_arr = np.flatnonzero(m)
        sub_b5 = b5.iloc[idx_arr]
        out = []
        for d, g in sub_b5.groupby("date", sort=True):
            if len(g) < 6:
                continue
            ii = g.index.to_numpy()
            out.append((d, Z[ii], g["fwd_ret_1h"].to_numpy(np.float64), g["turn_rs"].to_numpy(np.float64)))
        return out

    val_t = make_tuples("val")
    test_t = make_tuples("test")
    test500_t = make_tuples("test", max_price=500.0)

    def eval_w(w, tuples, rt_cost=COST_MIS):
        rets, dates, wins, turns = [], [], [], []
        for d, Z_d, fwd, turn in tuples:
            s = Z_d @ w
            il, is_ = int(np.argmax(s)), int(np.argmin(s))
            rl = fwd[il] - rt_cost; rs = -fwd[is_] - rt_cost
            rets.append(0.5 * (rl + rs)); dates.append(d)
            wins.extend([rl > 0, rs > 0]); turns.extend([turn[il], turn[is_]])
        sr = pd.Series(rets, index=dates)
        eq = 1000.0 * (1.0 + sr).cumprod()
        mr = (1.0 + sr).groupby(sr.index.to_period("M")).prod() - 1.0
        return {
            "final_rs": float(eq.iloc[-1]),
            "cum_pct": float((eq.iloc[-1] / 1000.0 - 1.0) * 100.0),
            "sharpe": float(sr.mean() / (sr.std() + 1e-12) * np.sqrt(252)),
            "max_dd_pct": float((1.0 - eq / eq.cummax()).max()) * 100.0,
            "pos_mo": int((mr > 0).sum()), "n_mo": int(len(mr)),
            "worst_mo_pct": float(mr.min() * 100.0),
            "win_days_pct": float((sr > 0).mean() * 100.0),
            "win_tr_pct": float(np.mean(wins) * 100.0),
            "med_cr": float(np.median(turns) / 1e7),
        }

    all_res = {}
    for j, nm in enumerate(names):
        w = np.zeros(len(names)); w[j] = 1.0
        all_res[nm] = {"val": eval_w(w, val_t), "test": eval_w(w, test_t),
                       "test_13_5bp": eval_w(w, test_t, COST_STRESS), "test_le500": eval_w(w, test500_t)}

    for k in (2, 3):
        for sub_idx in itertools.combinations(range(len(names)), k):
            w = np.zeros(len(names))
            for j in sub_idx: w[j] = 1.0 / k
            cname = " + ".join(names[j] for j in sub_idx)
            all_res[cname] = {"val": eval_w(w, val_t), "test": eval_w(w, test_t),
                              "test_13_5bp": eval_w(w, test_t, COST_STRESS), "test_le500": eval_w(w, test500_t)}

    # Also test 4-way combinations among top-14 Val singletons (keeps search fast & sharp)
    top_s = sorted(range(len(names)), key=lambda j: -all_res[names[j]]["val"]["sharpe"])[:14]
    for sub_idx in itertools.combinations(top_s, 4):
        w = np.zeros(len(names))
        for j in sub_idx: w[j] = 0.25
        cname = " + ".join(names[j] for j in sub_idx)
        all_res[cname] = {"val": eval_w(w, val_t), "test": eval_w(w, test_t),
                          "test_13_5bp": eval_w(w, test_t, COST_STRESS), "test_le500": eval_w(w, test500_t)}

    ranked = sorted(all_res.items(), key=lambda kv: -kv[1]["val"]["sharpe"])
    ranked_cons = sorted(
        all_res.items(),
        key=lambda kv: (kv[1]["val"]["pos_mo"], kv[1]["val"]["sharpe"] + 0.25 * kv[1]["val"]["worst_mo_pct"]),
        reverse=True,
    )
    (OUT / "results.json").write_text(json.dumps(
        {"singletons": {nm: all_res[nm] for nm in names},
         "top50_sharpe": [{k: v} for k, v in ranked[:50]],
         "top50_consistent": [{k: v} for k, v in ranked_cons[:50]]}, indent=2, default=str))

    log("\n=== TOP 15 BY VAL 2025 SHARPE ===")
    for rk, (nm, r) in enumerate(ranked[:15], 1):
        v, t, ts, t5 = r["val"], r["test"], r["test_13_5bp"], r["test_le500"]
        log(f"#{rk:2d} {nm:46s} | VAL ₹{v['final_rs']:7.2f} Sh {v['sharpe']:+5.2f} ({v['pos_mo']}/{v['n_mo']} wr {v['worst_mo_pct']:+.1f}%) | "
            f"TEST ₹{t['final_rs']:7.2f} Sh {t['sharpe']:+5.2f} DD {t['max_dd_pct']:4.1f}% ({t['pos_mo']}/{t['n_mo']} wr {t['worst_mo_pct']:+.1f}%, ₹{t['med_cr']:.0f}Cr) | "
            f"13.5bp ₹{ts['final_rs']:7.2f} | <=500 ₹{t5['final_rs']:7.2f}")

    log("\n=== TOP 15 BY VAL 2025 CONSISTENCY (Green Months + Tail Risk + Sharpe) ===")
    for rk, (nm, r) in enumerate(ranked_cons[:15], 1):
        v, t, ts, t5 = r["val"], r["test"], r["test_13_5bp"], r["test_le500"]
        log(f"#{rk:2d} {nm:46s} | VAL ₹{v['final_rs']:7.2f} Sh {v['sharpe']:+5.2f} ({v['pos_mo']}/{v['n_mo']} wr {v['worst_mo_pct']:+.1f}%) | "
            f"TEST ₹{t['final_rs']:7.2f} Sh {t['sharpe']:+5.2f} DD {t['max_dd_pct']:4.1f}% ({t['pos_mo']}/{t['n_mo']} wr {t['worst_mo_pct']:+.1f}%, ₹{t['med_cr']:.0f}Cr) | "
            f"13.5bp ₹{ts['final_rs']:7.2f} | <=500 ₹{t5['final_rs']:7.2f}")

    log("\n=== ALL SINGLETONS (STRICT LIQUID) ===")
    for nm in names:
        r = all_res[nm]
        v, t, ts = r["val"], r["test"], r["test_13_5bp"]
        log(f"  {nm:16s} | VAL ₹{v['final_rs']:7.2f} Sh {v['sharpe']:+5.2f} ({v['pos_mo']}/{v['n_mo']} wr {v['worst_mo_pct']:+.1f}%) | "
            f"TEST ₹{t['final_rs']:7.2f} Sh {t['sharpe']:+5.2f} DD {t['max_dd_pct']:4.1f}% ({t['pos_mo']}/{t['n_mo']} wr {t['worst_mo_pct']:+.1f}%, ₹{t['med_cr']:.0f}Cr) | 13.5bp ₹{ts['final_rs']:7.2f}")


if __name__ == "__main__":
    main()
