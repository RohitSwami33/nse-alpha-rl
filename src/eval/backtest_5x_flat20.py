"""Evaluate 5x Intraday MIS leverage + Rs 20 flat fee economics for:
  - LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC
  - TabEns_CEM (6M & Full Test top singleton)

Tests across Last 6M (2026-06-01..2026-11-27), Full Test 2026, and Val 2025 under:
  A) Standard India discount broker MIS (`min(Rs 20, 0.03%)/order` + STT/txn/SEBI/stamp/GST + 2bp/side slippage)
  B) Literal flat Rs 20 per order (4 orders/day = Rs 80/day + statutory/slippage)
  C) Literal flat Rs 20 per trade RT (2 trades/day = Rs 40/day + statutory/slippage)
  D) Literal flat Rs 20 total per day (Rs 20/day + statutory/slippage)
Across starting capitals Rs 1,000 -> Rs 1,00,000, with realistic integer share quantities!
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl.final_liquid_benchmark import (
    BARS_PER_DAY,
    build_static_obs,
    load_std_preds,
    score_cem_theta,
    score_sac,
)

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
OUT = ROOT / "data" / "rl_out" / "backtest_5x_flat20"
OUT.mkdir(parents=True, exist_ok=True)

# Non-brokerage MIS round-trip cost rate on gross traded value (sum of buy+sell side statutory + slippage):
# Let's match the repo's exact baseline MIS formula (without brokerage):
# stamp 0.003% buy + STT 0.025% sell + txn 0.003%/side + SEBI 0.0001%/side + 18% GST(txn+SEBI) + slippage 0.02%/side = 7.53bp RT of notional!
STAT_SLIP_RT = (0.003 + 0.025 + 2 * 0.003 + 2 * 0.0001 + 0.18 * (2 * 0.003 + 2 * 0.0001) + 2 * 0.02) / 100.0  # 0.000753


def sim_5x(sub_df: pd.DataFrame, score_col: str, start_cap: float, fee_mode: str, integer_shares: bool = True):
    """Simulate compounding 5x MIS (2.5x notional per leg: 1 Long + 1 Short)."""
    eq = float(start_cap)
    hist = []
    dates = []
    skipped_price = 0
    total_brok = 0.0
    total_stat = 0.0

    for d, g in sub_df.groupby("date", sort=True):
        if eq <= 20.0:
            hist.append(0.0)
            dates.append(d)
            continue

        # Target buying power per leg = 2.5 * equity (total 5x leverage across 2 legs)
        leg_budget = 2.5 * eq
        if integer_shares:
            g_aff = g[g["close"] <= leg_budget]
            if len(g_aff) < 6:
                skipped_price += 1
                hist.append(0.0)
                dates.append(d)
                continue
        else:
            g_aff = g

        il = g_aff[score_col].idxmax()
        is_ = g_aff[score_col].idxmin()
        if il == is_:
            hist.append(0.0)
            dates.append(d)
            continue

        px_l = float(g_aff.loc[il, "close"])
        px_s = float(g_aff.loc[is_, "close"])
        if integer_shares:
            not_l = int(leg_budget // px_l) * px_l
            not_s = int(leg_budget // px_s) * px_s
        else:
            not_l = leg_budget
            not_s = leg_budget

        # Use simple arithmetic return exp(log_ret)-1 for exact Rupee PnL
        r_l = float(np.expm1(g_aff.loc[il, "fwd_ret_1h"]))
        r_s = -float(np.expm1(g_aff.loc[is_, "fwd_ret_1h"]))
        gross_pnl = not_l * r_l + not_s * r_s

        # Statutory + slippage (7.53bp RT per leg notional)
        stat_slip = (not_l + not_s) * STAT_SLIP_RT

        # Brokerage calculation
        if fee_mode == "zerodha_003_cap20":
            # 0.03% per order capped at Rs 20/order (4 orders/day: buy+sell L, sell+buy S) + 18% GST on brokerage
            b_l = min(20.0, 0.0003 * not_l) + min(20.0, 0.0003 * not_l * (1 + r_l))
            b_s = min(20.0, 0.0003 * not_s) + min(20.0, 0.0003 * not_s * (1 - r_s))
            brok = (b_l + b_s) * 1.18
        elif fee_mode == "flat20_per_order":
            # Literal Rs 20 per order * 4 orders (entry+exit * 2 trades) = Rs 80/day (+18% GST? keep exact Rs 80 or mention)
            brok = 80.0
        elif fee_mode == "flat20_per_trade":
            # Literal Rs 20 per round-trip trade * 2 trades = Rs 40/day
            brok = 40.0
        elif fee_mode == "flat20_total_day":
            # Rs 20 total brokerage for the day
            brok = 20.0
        else:
            raise ValueError(fee_mode)

        net_pnl = gross_pnl - stat_slip - brok
        prev_eq = eq
        eq = max(0.0, eq + net_pnl)
        day_r = (eq / prev_eq) - 1.0 if prev_eq > 0 else 0.0
        hist.append(day_r)
        dates.append(d)
        total_brok += brok
        total_stat += stat_slip

    sr = pd.Series(hist, index=dates)
    eq_curve = float(start_cap) * (1.0 + sr).cumprod()
    mr = (1.0 + sr).groupby(sr.index.to_period("M")).prod() - 1.0
    bust_day = next((str(d.date()) for d, val in eq_curve.items() if val <= 50.0), None)
    return {
        "start_rs": start_cap,
        "final_rs": round(float(eq_curve.iloc[-1]), 2),
        "cum_pct": round(float((eq_curve.iloc[-1] / start_cap - 1.0) * 100.0), 2),
        "sharpe": round(float(sr.mean() / (sr.std() + 1e-12) * np.sqrt(252)), 2),
        "max_dd_pct": round(float((1.0 - eq_curve / eq_curve.cummax().replace(0, 1)).max() * 100.0), 2),
        "pos_mo": f"{int((mr > 0).sum())}/{len(mr)}",
        "worst_mo_pct": round(float(mr.min() * 100.0), 2),
        "total_brok_rs": round(total_brok, 1),
        "total_stat_rs": round(total_stat, 1),
        "bust_date": bust_day,
    }


def main():
    panel = pd.read_parquet(
        PANEL,
        columns=["symbol", "time", "date", "bar_index", "split", "high", "low", "close", "volume",
                 "log_ret_1h", "fwd_ret_1h", "rvol_1d", "vol_ratio_5d", "mkt_has_news"],
    )
    panel["time"] = pd.to_datetime(panel["time"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    df = panel[panel["split"].isin(["val", "test"])].copy()
    t64 = pd.read_parquet(ROOT / "data" / "kaggle" / "tab64_out" / "predictions.parquet")
    t64["time"] = pd.to_datetime(t64["time"])
    df = df.merge(t64[["symbol", "time", "lgbm64_rank_1h", "lgbm64_rank_4h"]], on=["symbol", "time"], how="inner")
    df = df.merge(load_std_preds(ROOT / "data" / "kaggle" / "tab64_ens_out", "tabens"), on=["symbol", "time"], how="left")
    df = df.merge(load_std_preds(ROOT / "data" / "kaggle" / "grand_ens_out", "grand"), on=["symbol", "time"], how="left")
    df = df.sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)
    df["turn_rs"] = df["close"] * df["volume"]

    ote = build_static_obs(df, "tabens_p1", "tabens_p4")
    oge = build_static_obs(df, "grand_p1", "grand_p4")
    df["s_rank"] = df["lgbm64_rank_1h"].fillna(0.0).to_numpy(np.float32)
    df["s_tabsac"] = score_sac(ROOT / "data/rl_out/tab64_ens_mn/sac_tab64_ens_mn.zip", ote)
    df["s_tabcem"] = score_cem_theta(ROOT / "data/rl_out/tab64_ens_mn/cem_theta.json", ote)
    df["s_grandcem"] = score_cem_theta(ROOT / "data/rl_out/grand_mn/cem_theta.json", oge)
    df["s_grandsac"] = score_sac(ROOT / "data/rl_out/grand_mn/sac_grand_mn.zip", oge)

    liq = (
        (df["bar_index"] == BARS_PER_DAY - 2)
        & (df["fwd_ret_1h"].abs() <= 0.25)
        & (df["turn_rs"] >= 2e7)
        & (df["high"] > df["low"])
        & (df["log_ret_1h"].abs() > 1e-6)
    )
    b5 = df.loc[liq].copy().reset_index(drop=True)
    for c in ("s_rank", "s_tabsac", "s_tabcem", "s_grandcem", "s_grandsac"):
        mu = b5.groupby("date")[c].transform("mean")
        sd = b5.groupby("date")[c].transform("std").replace(0.0, 1.0).fillna(1.0)
        b5[c] = ((b5[c] - mu) / sd).fillna(0.0)
    b5["user_blend"] = 0.25 * (b5["s_rank"] + b5["s_tabsac"] + b5["s_grandcem"] + b5["s_grandsac"])
    b5["tabens_cem"] = b5["s_tabcem"]

    windows = {
        "Last6M_2026": b5[(b5["split"] == "test") & (b5["date"] >= "2026-06-01")],
        "FullTest_2026": b5[b5["split"] == "test"],
        "Val_2025": b5[b5["split"] == "val"],
    }

    report = {}
    for mod_nm, col in [("LGBM64_Rank+TabEns_SAC+Grand_CEM+Grand_SAC", "user_blend"), ("TabEns_CEM", "tabens_cem")]:
        print(f"\n================ {mod_nm} (5x MIS Leverage, 1L + 1S/day) ================")
        report[mod_nm] = {}
        for wnm, sub in windows.items():
            print(f"\n--- {wnm} ({sub['date'].nunique()} days) ---")
            report[mod_nm][wnm] = {}
            for cap in (1000.0, 5000.0, 10000.0, 25000.0, 100000.0):
                for mode in ("zerodha_003_cap20", "flat20_total_day", "flat20_per_trade", "flat20_per_order"):
                    if cap > 1000.0 and mode == "flat20_total_day":
                        continue
                    r = sim_5x(sub, col, cap, mode, integer_shares=True)
                    report[mod_nm][wnm][f"cap{int(cap)}_{mode}"] = r
                    print(f"  Cap ₹{int(cap):6d} | {mode:18s} | Final ₹{r['final_rs']:11.2f} ({r['cum_pct']:+9.2f}%) | "
                          f"Sh {r['sharpe']:+5.2f} | DD {r['max_dd_pct']:5.2f}% | Mo {r['pos_mo']} ({r['worst_mo_pct']:+6.2f}%) | "
                          f"Brok ₹{r['total_brok_rs']:7.0f} | Bust={r['bust_date']}")

    (OUT / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
