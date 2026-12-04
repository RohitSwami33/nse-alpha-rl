"""Search combinations & permutations of RL methods under strict <= 2 trades/day (1L + 1S, Rs 500/leg).

Evaluates all trained RL policies + raw Stage-1 signals + 2-way & 3-way blends:
  - Scores each (date, bar, symbol) continuously via SAC action, PPO margin,
    PortfolioPolicy expected action sum(p * a) (GRPO, DPO, CEM, two-stage hybrids), or raw pred_1h.
  - Trade budget strictly <= 2 trades/day (at most 1 Long + 1 Short, Rs 500 each = Rs 1,000 total).
  - Selects top singletons & combos strictly on Val 2025 Sharpe, then evaluates OOS on Test 2026:
      * Realistic MIS cost (7.53bp RT) and 2.5x slippage stress (13.5bp RT)
      * Both full universe and affordable cash-equity filter (close <= Rs 500)
"""
import argparse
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
ROUND_TRIP_PCT = (0.003 + 0.025 + 2 * 0.003 + 2 * 0.0001
                  + 0.18 * (2 * 0.003 + 2 * 0.0001) + 2 * 0.02)
COST_STD = ROUND_TRIP_PCT / 100.0 / 2.0   # 7.53bp RT
COST_STRESS = 0.00135 / 2.0               # 13.5bp RT
BARS_PER_DAY = 7
ACTIONS = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="combo_2trades")
ap.add_argument("--start-capital", type=float, default=1000.0)
args = ap.parse_args()

OUT = ROOT / "data" / "rl_out" / args.tag
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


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


def load_preds(spec):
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
        pv = raw[["symbol", "time", "pred_1h", "pred_4h"]].rename(columns={"pred_1h": "p1", "pred_4h": "p4"})
    else:
        pv = (raw.pivot_table(index=["symbol", "time"], columns="target", values="pred")
              .reset_index().rename(columns={"fwd_ret_1h": "p1", "fwd_ret_4h": "p4"}))
    pv["time"] = pd.to_datetime(pv["time"])
    return pv.drop_duplicates(["symbol", "time"])


log("Loading panel & forecaster predictions...")
panel = pd.read_parquet(
    PANEL, columns=["symbol", "time", "date", "bar_index", "split", "close", "volume",
                    "fwd_ret_1h", "rvol_1d", "vol_ratio_5d", "mkt_has_news"]
)
panel["time"] = pd.to_datetime(panel["time"])
panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()

gbdt_pv = load_preds("data/kaggle/m3_baseline_out/predictions_full_oof.parquet").rename(
    columns={"p1": "gbdt_p1", "p4": "gbdt_p4"})
m4_pv = load_preds("data/kaggle/m4_transformer_out").rename(
    columns={"p1": "m4_p1", "p4": "m4_p4"})
lp_pv = load_preds("data/kaggle/m4_looped_out").rename(
    columns={"p1": "lp_p1", "p4": "lp_p4"})
lstm_pv = load_preds("data/kaggle/m4_lstm_out").rename(
    columns={"p1": "lstm_p1", "p4": "lstm_p4"})
mlp_pv = load_preds("data/kaggle/m4_mlp_out").rename(
    columns={"p1": "mlp_p1", "p4": "mlp_p4"})
ens5_pv = load_preds("data/kaggle/m4_ens_out").rename(
    columns={"p1": "ens5_p1", "p4": "ens5_p4"})

df = panel[panel["split"].isin(["val", "test"])].merge(gbdt_pv, on=["symbol", "time"], how="inner")
df = df.merge(m4_pv, on=["symbol", "time"], how="left")
df = df.merge(lp_pv, on=["symbol", "time"], how="left")
df = df.merge(lstm_pv, on=["symbol", "time"], how="left")
df = df.merge(mlp_pv, on=["symbol", "time"], how="left")
df = df.merge(ens5_pv, on=["symbol", "time"], how="left")
df = df.dropna(subset=["gbdt_p1", "gbdt_p4", "fwd_ret_1h"]).copy()
# Drop EOD final bar (cannot initiate 1h MIS trade at 15:15 square-off)
max_b = df.groupby("date")["bar_index"].transform("max")
df = df[df["bar_index"] < max_b].sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)
df["turnover_rs"] = df["close"] * df["volume"]
log(f"Common val+test bars (bar<max): {len(df)} | val={(df.split=='val').sum()} test={(df.split=='test').sum()}")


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


obs_gbdt = build_static_obs(df, "gbdt_p1", "gbdt_p4")
obs_m4 = build_static_obs(df, "m4_p1", "m4_p4")
obs_lp = build_static_obs(df, "lp_p1", "lp_p4")
obs_lstm = build_static_obs(df, "lstm_p1", "lstm_p4")
obs_mlp = build_static_obs(df, "mlp_p1", "mlp_p4")
obs_ens5 = build_static_obs(df, "ens5_p1", "ens5_p4")


def score_sac(model_path, sobs):
    m = SAC.load(model_path)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    a, _ = m.predict(x, deterministic=True)
    return np.clip(a[:, 0], -1.0, 1.0).astype(np.float32)


def score_ppo(model_path, sobs):
    m = PPO.load(model_path)
    x = np.concatenate([sobs, np.zeros((len(sobs), 2), dtype=np.float32)], axis=1)
    with torch.no_grad():
        obs_t = torch.as_tensor(x, device=m.device)
        dist = m.policy.get_distribution(obs_t)
        probs = dist.distribution.probs.cpu().numpy()  # [0:SHORT, 1:FLAT, 2:LONG]
    return (probs[:, 2] - probs[:, 0]).astype(np.float32)


def score_portfolio_policy(ckpt_path, sobs):
    pol = PortfolioPolicy()
    pol.load_state_dict(torch.load(ckpt_path, weights_only=True))
    pol.eval()
    x = torch.cat([torch.from_numpy(sobs), torch.zeros((len(sobs), 1), dtype=torch.float32)], dim=-1)
    with torch.no_grad():
        probs = F.softmax(pol(x), dim=-1)
        exp_act = (probs * ACTIONS.unsqueeze(0)).sum(dim=-1)
    return exp_act.numpy().astype(np.float32)


log("Computing per-bar scores from all Stage-1 signals and RL checkpoints...")
scores = {
    "GBDT_p1": df["gbdt_p1"].to_numpy(np.float32),
    "M4_p1": df["m4_p1"].fillna(0.0).to_numpy(np.float32),
    "LP_p1": df["lp_p1"].fillna(0.0).to_numpy(np.float32),
    "LSTM_p1": df["lstm_p1"].fillna(0.0).to_numpy(np.float32),
    "MLP_p1": df["mlp_p1"].fillna(0.0).to_numpy(np.float32),
    "ENS5_p1": df["ens5_p1"].fillna(0.0).to_numpy(np.float32),
}

candidates = [
    ("GBDT_SAC", "sac", "data/rl_out/gbdt_mn/sac_gbdt_mn.zip", obs_gbdt),
    ("GBDT_5yr_SAC", "sac", "data/rl_out/full_5yr_rl/sac_full_5yr_rl.zip", obs_gbdt),
    ("M4_SAC", "sac", "data/rl_out/m4_mn/sac_m4_mn.zip", obs_m4),
    ("LP_M4SAC", "sac", "data/rl_out/m4_mn/sac_m4_mn.zip", obs_lp),
    ("MLP_M4SAC", "sac", "data/rl_out/m4_mn/sac_m4_mn.zip", obs_mlp),
    ("ENS5_SAC", "sac", "data/rl_out/ens5_mn/sac_ens5_mn.zip", obs_ens5),
    ("GBDT_PPO", "ppo", "data/rl_out/gbdt_mn/ppo_gbdt_mn.zip", obs_gbdt),
    ("GBDT_5yr_PPO", "ppo", "data/rl_out/full_5yr_rl/ppo_full_5yr_rl.zip", obs_gbdt),
    ("ENS5_PPO", "ppo", "data/rl_out/ens5_mn/ppo_ens5_mn.zip", obs_ens5),
    ("GBDT_GRPO", "pol", "data/rl_out/gbdt_grpo_bal/grpo_gbdt_grpo_bal.pt", obs_gbdt),
    ("GBDT_5yr_GRPO", "pol", "data/rl_out/full_5yr_grpo/grpo_full_5yr_grpo.pt", obs_gbdt),
    ("M4_GRPO", "pol", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", obs_m4),
    ("LP_M4GRPO", "pol", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", obs_lp),
    ("MLP_M4GRPO", "pol", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", obs_mlp),
    ("LSTM_M4GRPO", "pol", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", obs_lstm),
    ("ENS5_GRPO", "pol", "data/rl_out/ens5_grpo/grpo_ens5_grpo.pt", obs_ens5),
    ("GBDT_CEM", "pol", "data/rl_out/gbdt_compare/cem.pt", obs_gbdt),
]
combo_dir = ROOT / "data" / "rl_out" / "combo_search"
for nm, dsrc in [
    ("GBDT_5yr_DPO", obs_gbdt),
    ("M4_DPO", obs_m4),
    ("M4_DPO_to_GRPO", obs_m4),
    ("M4_GRPO_to_DPO", obs_m4),
    ("M4_GRPO_to_CEM", obs_m4),
    ("M4_DPO_to_CEM", obs_m4),
    ("GBDT_5yr_GRPO_to_CEM", obs_gbdt),
]:
    if (combo_dir / f"{nm}.pt").exists():
        candidates.append((nm, "pol", str(combo_dir / f"{nm}.pt"), dsrc))

for nm, kind, pth, sobs in candidates:
    if not Path(pth).exists():
        continue
    if kind == "sac":
        scores[nm] = score_sac(pth, sobs)
    elif kind == "ppo":
        scores[nm] = score_ppo(pth, sobs)
    else:
        scores[nm] = score_portfolio_policy(pth, sobs)

# Standardize each score cross-sectionally per (date, bar_index) so blends combine cleanly
z_scores = {}
grp_keys = [df["date"], df["bar_index"]]
for nm, s in scores.items():
    sr = pd.Series(s, index=df.index)
    mu = sr.groupby(grp_keys).transform("mean")
    sd = sr.groupby(grp_keys).transform("std").replace(0.0, 1.0).fillna(1.0)
    z_scores[nm] = ((sr - mu) / sd).fillna(0.0).to_numpy(np.float32)

score_names = list(scores.keys())
log(f"Loaded {len(score_names)} base signals/policies: {score_names}")

# Index arrays by split and precompute bar5 and all-bar slices for ultra-fast backtesting
df["_idx"] = np.arange(len(df))
b5_mask = (df["bar_index"].to_numpy() == BARS_PER_DAY - 2)
cheap_mask = (df["close"].to_numpy() <= 500.0)


def prepare_day_groups(split_name, bar5_only=True, max_price=None, clean_ca=True):
    m = (df["split"].to_numpy() == split_name)
    if clean_ca:
        m = m & (df["fwd_ret_1h"].abs().to_numpy() <= 0.25)
    if bar5_only:
        m = m & b5_mask
    if max_price is not None:
        m = m & (df["close"].to_numpy() <= max_price)
    sub = df[m]
    groups = []
    for d, gd in sub.groupby("date", sort=True):
        if bar5_only:
            if len(gd) < 2:
                continue
            groups.append((d, gd["_idx"].to_numpy(), gd["fwd_ret_1h"].to_numpy(np.float64),
                           gd["turnover_rs"].to_numpy(np.float64), gd["close"].to_numpy(np.float64)))
        else:
            # List of bars on this date
            bars = []
            for b, gb in gd.groupby("bar_index", sort=True):
                if len(gb) >= 2:
                    bars.append((gb["_idx"].to_numpy(), gb["fwd_ret_1h"].to_numpy(np.float64),
                                 gb["turnover_rs"].to_numpy(np.float64), gb["close"].to_numpy(np.float64)))
            if bars:
                groups.append((d, bars))
    return groups


val_b5 = prepare_day_groups("val", bar5_only=True)
test_b5 = prepare_day_groups("test", bar5_only=True)
val_b5_500 = prepare_day_groups("val", bar5_only=True, max_price=500.0)
test_b5_500 = prepare_day_groups("test", bar5_only=True, max_price=500.0)


def eval_1L1S_bar5(sc_arr, groups, cost_rate=COST_STD):
    rets, wins, turns = [], [], []
    for _, idx, fwd, turn, _ in groups:
        s = sc_arr[idx]
        i_l = int(np.argmax(s))
        i_s = int(np.argmin(s))
        if i_l == i_s:
            rets.append(0.0)
            continue
        r = 0.5 * (fwd[i_l] - 2.0 * cost_rate) + 0.5 * (-fwd[i_s] - 2.0 * cost_rate)
        rets.append(r)
        wins.append(1.0 if (fwd[i_l] - 2.0 * cost_rate) > 0 else 0.0)
        wins.append(1.0 if (-fwd[i_s] - 2.0 * cost_rate) > 0 else 0.0)
        turns.extend([turn[i_l], turn[i_s]])
    sr = pd.Series(rets)
    eq = args.start_capital * (1.0 + sr).cumprod()
    dd = float((1.0 - eq / eq.cummax()).max())
    return {
        "final_rs": float(eq.iloc[-1]),
        "cum_pct": float((eq.iloc[-1] / args.start_capital - 1.0) * 100.0),
        "sharpe": float(sr.mean() / (sr.std() + 1e-12) * np.sqrt(252)),
        "mean_bp_day": float(sr.mean() * 1e4),
        "win_days_pct": float((sr > 0).mean() * 100.0),
        "win_trades_pct": float(np.mean(wins) * 100.0) if wins else 0.0,
        "max_dd_pct": dd * 100.0,
        "trades_per_day": 2.0,
        "days": len(sr),
        "median_turn_cr": float(np.median(turns) / 1e7) if turns else 0.0,
    }


# Test all singletons + all 2-way & 3-way z-score blends (bar 5, 1L + 1S = 2 trades/day)
results = {}
log("Evaluating singletons & all 2-way, 3-way z-score blends under bar5 1L+1S (2 trades/day)...")
for nm in score_names:
    sc = z_scores[nm]
    results[nm] = {
        "members": [nm],
        "val": eval_1L1S_bar5(sc, val_b5, COST_STD),
        "test": eval_1L1S_bar5(sc, test_b5, COST_STD),
        "test_stress_13_5bp": eval_1L1S_bar5(sc, test_b5, COST_STRESS),
        "test_le500": eval_1L1S_bar5(sc, test_b5_500, COST_STD),
    }

for k in (2, 3):
    for sub in itertools.combinations(score_names, k):
        cname = " + ".join(sub)
        sc = sum(z_scores[m] for m in sub) / float(k)
        results[cname] = {
            "members": list(sub),
            "val": eval_1L1S_bar5(sc, val_b5, COST_STD),
            "test": eval_1L1S_bar5(sc, test_b5, COST_STD),
            "test_stress_13_5bp": eval_1L1S_bar5(sc, test_b5, COST_STRESS),
            "test_le500": eval_1L1S_bar5(sc, test_b5_500, COST_STD),
        }

# Also test best RL vs Raw thresholded bar-5 skipping weakest quantile days (<2 trades/day)!
best_ranked = sorted(results.items(), key=lambda kv: -kv[1]["val"]["sharpe"])
top_names = [kv[0] for kv in best_ranked[:5]]

(OUT / "results.json").write_text(json.dumps(
    {"top50": [{k: v} for k, v in best_ranked[:50]],
     "singletons": {nm: results[nm] for nm in score_names}},
    indent=2, default=str
))

log("\n=== TOP 15 (BAR 5, 1L+1S = 2 TRADES/DAY, ₹500/LEG) BY VAL 2025 SHARPE ===")
for rank, (nm, r) in enumerate(best_ranked[:15], 1):
    v, t, ts, t5 = r["val"], r["test"], r["test_stress_13_5bp"], r["test_le500"]
    log(f"#{rank:2d} {nm:46s} | VAL ₹{v['final_rs']:7.2f} Sh {v['sharpe']:+5.2f} | "
        f"TEST ₹{t['final_rs']:7.2f} ({t['cum_pct']:+6.2f}%, Sh {t['sharpe']:+5.2f}, DD {t['max_dd_pct']:4.1f}%) | "
        f"13.5bp ₹{ts['final_rs']:7.2f} | <=500 ₹{t5['final_rs']:7.2f}")

log("\n=== ALL SINGLETONS (BAR 5, 1L+1S = 2 TRADES/DAY, ₹500/LEG) ===")
for nm in score_names:
    r = results[nm]
    v, t, t5 = r["val"], r["test"], r["test_le500"]
    log(f"  {nm:22s} | VAL ₹{v['final_rs']:7.2f} (Sh {v['sharpe']:+5.2f}) | "
        f"TEST ₹{t['final_rs']:7.2f} ({t['cum_pct']:+6.2f}%, Sh {t['sharpe']:+5.2f}, DD {t['max_dd_pct']:4.1f}%, win {t['win_trades_pct']:4.1f}%) | "
        f"<=500 ₹{t5['final_rs']:7.2f}")
