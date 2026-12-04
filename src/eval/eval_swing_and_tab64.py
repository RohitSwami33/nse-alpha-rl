"""Evaluate 64-bar models & blends on Intraday MIS (<=2 trades/day) AND 1-to-3-day CNC Swing trading.

Strictly clean evaluation (corporate-action |ret| > 0.25 filtered on single-bar jumps),
ranking candidates on Val 2025 Sharpe and checking Test 2026 OOS.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
TAB64 = ROOT / "data" / "kaggle" / "tab64_out" / "predictions.parquet"
M4_MLP = ROOT / "data" / "kaggle" / "m4_mlp_out"
M4_TF = ROOT / "data" / "kaggle" / "m4_transformer_out"
M3_GBDT = ROOT / "data" / "kaggle" / "m3_baseline_out" / "predictions_full_oof.parquet"

COST_MIS_STD = (0.003 + 0.025 + 2*0.003 + 2*0.0001 + 0.18*(2*0.003 + 2*0.0001) + 2*0.02) / 100.0  # 7.53bp RT
COST_MIS_STRESS = 0.00135  # 13.5bp RT
# Indian equity Delivery (CNC): 0.1% STT buy + 0.1% STT sell + 0.015% stamp + txn/SEBI/GST + 0.04% slippage = ~26.2bp RT
COST_CNC_RT = (0.20 + 0.015 + 0.006 + 0.0002 + 0.18*0.0062 + 0.04) / 100.0  # ~26.23bp RT

print(f"Cost baselines: MIS={COST_MIS_STD*1e4:.2f}bp RT | Stress={COST_MIS_STRESS*1e4:.2f}bp RT | CNC Delivery={COST_CNC_RT*1e4:.2f}bp RT", flush=True)

panel = pd.read_parquet(PANEL, columns=["symbol", "time", "date", "bar_index", "split", "close", "volume", "fwd_ret_1h", "fwd_ret_4h"])
panel["time"] = pd.to_datetime(panel["time"])
panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
panel = panel.sort_values(["symbol", "time"]).reset_index(drop=True)

cl = panel["close"]
cg = panel.groupby("symbol", sort=False)["close"]
for h_bars, h_nm in ((7, "ret_1d"), (14, "ret_2d"), (21, "ret_3d")):
    nxt = cg.shift(-h_bars)
    r = (nxt / cl - 1.0).astype(np.float32)
    panel[h_nm] = r.where(r.abs() <= 0.45)

sub = panel[panel["split"].isin(["val", "test"])].copy()
t64 = pd.read_parquet(TAB64)
t64["time"] = pd.to_datetime(t64["time"])
sub = sub.merge(t64.drop(columns=["date", "bar_index", "split"]), on=["symbol", "time"], how="inner")

def load_m4(path, pfx):
    p = pd.concat([pd.read_parquet(path / "predictions_val.parquet"),
                   pd.read_parquet(path / "predictions_test.parquet")], ignore_index=True)
    p["time"] = pd.to_datetime(p["time"])
    return p[["symbol", "time", "pred_1h", "pred_4h"]].rename(
        columns={"pred_1h": f"{pfx}_1h", "pred_4h": f"{pfx}_4h"}).drop_duplicates(["symbol", "time"])

m3 = pd.read_parquet(M3_GBDT)
if "run" in m3.columns and m3["run"].nunique() > 1:
    m3 = m3[m3["run"] == "C"]
if {"pred_1h", "pred_4h"}.issubset(m3.columns):
    m3 = m3[["symbol", "time", "pred_1h", "pred_4h"]].rename(columns={"pred_1h": "m3_1h", "pred_4h": "m3_4h"})
else:
    m3 = m3.pivot_table(index=["symbol", "time"], columns="target", values="pred").reset_index().rename(
        columns={"fwd_ret_1h": "m3_1h", "fwd_ret_4h": "m3_4h"})
m3["time"] = pd.to_datetime(m3["time"])

sub = sub.merge(m3, on=["symbol", "time"], how="left")
sub = sub.merge(load_m4(M4_MLP, "mlp"), on=["symbol", "time"], how="left")
sub = sub.merge(load_m4(M4_TF, "tf"), on=["symbol", "time"], how="left")
sub = sub.sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)

cands_1h = ["ridge64_1h", "lgbm64_tech_1h", "lgbm64_reg_1h", "lgbm64_hub_1h", "lgbm64_rank_1h", "mlp_1h", "tf_1h", "m3_1h"]
cands_4h = ["ridge64_4h", "lgbm64_tech_4h", "lgbm64_reg_4h", "lgbm64_hub_4h", "lgbm64_rank_4h", "mlp_4h", "tf_4h", "m3_4h"]
grp = [sub["date"], sub["bar_index"]]
for c in cands_1h + cands_4h:
    s = sub[c].fillna(0.0)
    mu = s.groupby(grp).transform("mean")
    sd = s.groupby(grp).transform("std").replace(0.0, 1.0).fillna(1.0)
    sub[c + "_z"] = ((s - mu) / sd).fillna(0.0).to_numpy(np.float32)

b5 = sub[(sub["bar_index"] == 5) & (sub["fwd_ret_1h"].abs() <= 0.25)].copy().reset_index(drop=True)
b5_val = [(d, g) for d, g in b5[b5["split"] == "val"].groupby("date", sort=True)]
b5_test = [(d, g) for d, g in b5[b5["split"] == "test"].groupby("date", sort=True)]

z1_cols = [c + "_z" for c in cands_1h]
b5_z_val = [(d, g[z1_cols].to_numpy(np.float64), g["fwd_ret_1h"].to_numpy(np.float64), (g["close"]*g["volume"]).to_numpy(np.float64)) for d, g in b5_val]
b5_z_test = [(d, g[z1_cols].to_numpy(np.float64), g["fwd_ret_1h"].to_numpy(np.float64), (g["close"]*g["volume"]).to_numpy(np.float64)) for d, g in b5_test]

def eval_mis_weights(w_vec, day_tuples, rt_cost=COST_MIS_STD):
    rets, dates, wins, turns = [], [], [], []
    for d, Z, fwd, turn in day_tuples:
        s = Z @ w_vec
        il, is_ = int(np.argmax(s)), int(np.argmin(s))
        rl = fwd[il] - rt_cost; rs = -fwd[is_] - rt_cost
        rets.append(0.5*(rl + rs)); dates.append(d)
        wins.extend([rl > 0, rs > 0]); turns.extend([turn[il], turn[is_]])
    sr = pd.Series(rets, index=dates)
    eq = 1000.0 * (1.0 + sr).cumprod()
    mret = (1.0 + sr).groupby(sr.index.to_period("M")).prod() - 1.0
    return {
        "final": float(eq.iloc[-1]),
        "sh": float(sr.mean() / (sr.std() + 1e-12) * np.sqrt(252)),
        "dd": float((1.0 - eq / eq.cummax()).max()) * 100.0,
        "pos_mo": f"{int((mret > 0).sum())}/{len(mret)}",
        "worst_mo": float(mret.min() * 100.0),
        "win_days": float((sr > 0).mean() * 100.0),
        "win_tr": float(np.mean(wins) * 100.0),
        "med_cr": float(np.median(turns) / 1e7),
    }

print("\n=== PART 1: INTRADAY MIS (BAR 5, 1L+1S = 2 trades/day, Rs 1000 start) ===")
all_combos = []
for i, nm in enumerate(cands_1h):
    w = np.zeros(len(cands_1h)); w[i] = 1.0
    all_combos.append((nm, w))
for k in (2, 3):
    for sub_idx in itertools.combinations(range(len(cands_1h)), k):
        w = np.zeros(len(cands_1h))
        for j in sub_idx: w[j] = 1.0 / k
        nm = "+".join(cands_1h[j].replace("_1h", "") for j in sub_idx)
        all_combos.append((nm, w))

scored = []
for nm, w in all_combos:
    rv = eval_mis_weights(w, b5_z_val, COST_MIS_STD)
    rt = eval_mis_weights(w, b5_z_test, COST_MIS_STD)
    rts = eval_mis_weights(w, b5_z_test, COST_MIS_STRESS)
    scored.append((rv["sh"], nm, rv, rt, rts))

print("\n-- Singletons --")
for _, nm, rv, rt, rts in [x for x in scored if "+" not in x[1]]:
    print(f"  {nm:16s} | VAL ₹{rv['final']:7.2f} Sh {rv['sh']:+5.2f} ({rv['pos_mo']} mo, wr {rv['worst_mo']:+.1f}%) | "
          f"TEST ₹{rt['final']:7.2f} Sh {rt['sh']:+5.2f} DD {rt['dd']:4.1f}% ({rt['pos_mo']} mo, wr {rt['worst_mo']:+.1f}%) | 13.5bp ₹{rts['final']:7.2f}")

print("\n-- Top 10 Blends Selected Strictly by Val 2025 Sharpe --")
for rank, (_, nm, rv, rt, rts) in enumerate(sorted(scored, key=lambda x: -x[0])[:10], 1):
    print(f"  #{rank:2d} {nm:34s} | VAL ₹{rv['final']:7.2f} Sh {rv['sh']:+5.2f} ({rv['pos_mo']} mo) | "
          f"TEST ₹{rt['final']:7.2f} Sh {rt['sh']:+5.2f} DD {rt['dd']:4.1f}% ({rt['pos_mo']} mo, wr {rt['worst_mo']:+.1f}%) | 13.5bp ₹{rts['final']:7.2f}")

print("\n=== PART 2: UP-TO-3-DAY SWING (CNC Delivery 26.2bp RT, bar 5 close -> 1d/2d/3d) ===")
for mcol, mnm in [("lgbm64_hub_4h_z", "LGBM64_Huber_4h"), ("mlp_4h_z", "MLP_4h"), ("lgbm64_rank_4h_z", "LGBM64_Rank_4h")]:
    for h_col, hold_days in [("ret_1d", 1), ("ret_2d", 2), ("ret_3d", 3)]:
        v_str = ""
        for sp in ("val", "test"):
            part = b5[(b5["split"] == sp) & b5[h_col].notna()]
            days_list = sorted(part["date"].unique())
            sel_days = days_list[::hold_days]
            lo_rets, ls_rets = [], []
            for d in sel_days:
                g = part[part["date"] == d]
                if len(g) < 4: continue
                top2 = g.nlargest(2, mcol)[h_col].mean() - COST_CNC_RT
                l1 = g.loc[g[mcol].idxmax(), h_col] - COST_CNC_RT
                s1 = -g.loc[g[mcol].idxmin(), h_col] - COST_CNC_RT
                lo_rets.append(top2); ls_rets.append(0.5*(l1 + s1))
            def sm(rs):
                sr = pd.Series(rs); eq = 1000.0 * (1.0 + sr).cumprod()
                return float(eq.iloc[-1]), float(sr.mean()/(sr.std()+1e-12)*np.sqrt(252/hold_days))
            lo_r, lo_sh = sm(lo_rets); ls_r, ls_sh = sm(ls_rets)
            if sp == "val":
                v_str = f"VAL LO ₹{lo_r:7.2f}({lo_sh:+.2f}) LS ₹{ls_r:7.2f}({ls_sh:+.2f})"
            else:
                print(f"  {mnm:16s} | {hold_days}d hold (CNC 26bp) | {v_str} | TEST LO ₹{lo_r:7.2f}({lo_sh:+.2f}) LS ₹{ls_r:7.2f}({ls_sh:+.2f})")
