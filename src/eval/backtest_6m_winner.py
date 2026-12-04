"""Backtest the winning 4-way ensemble (LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC)
over the last 6 months of Test data (2026-06-01 to 2026-11-27), comparing:
  1. 2 Intraday MIS trades/day (1 Long + 1 Short at bar 5, 14:15 -> 15:15 IST)
  2. <= 500 Rs/share realistic equity sizing (1 share fits Rs 500/leg on Rs 1,000 capital)
  3. Cash-only Intraday Long (no shorting, 1 or 2 Longs)
  4. Hybrid: 1 Intraday Long (MIS 7.53bp) + 1 CNC Swing Long (1d or 3d, 26.23bp RT)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl.final_liquid_benchmark import (
    BARS_PER_DAY,
    COST_MIS,
    COST_STRESS,
    build_static_obs,
    load_std_preds,
    score_cem_theta,
    score_sac,
)

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
OUT = ROOT / "data" / "rl_out" / "backtest_6m_winner"
OUT.mkdir(parents=True, exist_ok=True)

COST_CNC = 0.002623  # 26.23bp RT delivery STT + stamp + txn + slippage


def perf_summary(sr: pd.Series, extra: dict | None = None):
    eq = 1000.0 * (1.0 + sr).cumprod()
    mr = (1.0 + sr).groupby(sr.index.to_period("M")).prod() - 1.0
    out = {
        "n_days": int(len(sr)),
        "final_rs": round(float(eq.iloc[-1]), 2),
        "cum_pct": round(float((eq.iloc[-1] / 1000.0 - 1.0) * 100.0), 2),
        "sharpe": round(float(sr.mean() / (sr.std() + 1e-12) * np.sqrt(252)), 2),
        "max_dd_pct": round(float((1.0 - eq / eq.cummax()).max() * 100.0), 2),
        "pos_mo": f"{int((mr > 0).sum())}/{len(mr)}",
        "worst_mo_pct": round(float(mr.min() * 100.0), 2),
        "win_days_pct": round(float((sr > 0).mean() * 100.0), 1),
        "monthly": {str(k): round(float(v * 100.0), 2) for k, v in mr.items()},
    }
    if extra:
        out.update(extra)
    return out


def main():
    panel = pd.read_parquet(
        PANEL,
        columns=["symbol", "time", "date", "bar_index", "split", "high", "low", "close", "volume",
                 "log_ret_1h", "fwd_ret_1h", "fwd_ret_4h", "rvol_1d", "vol_ratio_5d", "mkt_has_news"],
    )
    panel["time"] = pd.to_datetime(panel["time"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.sort_values(["symbol", "time"]).reset_index(drop=True)

    # 1-day (7 bars) and 3-day (21 bars) close-to-close forward return for swing comparison
    cg = panel.groupby("symbol", sort=False)["close"]
    for h_bars, h_nm in ((7, "ret_1d"), (21, "ret_3d")):
        r = (cg.shift(-h_bars) / panel["close"] - 1.0).astype(np.float32)
        panel[h_nm] = r.where(r.abs() <= 0.45)

    df = panel[panel["split"] == "test"].copy()
    t64 = pd.read_parquet(ROOT / "data" / "kaggle" / "tab64_out" / "predictions.parquet")
    t64["time"] = pd.to_datetime(t64["time"])
    df = df.merge(
        t64[["symbol", "time", "lgbm64_rank_1h", "lgbm64_rank_4h"]],
        on=["symbol", "time"], how="inner",
    )
    df = df.merge(load_std_preds(ROOT / "data" / "kaggle" / "tab64_ens_out", "tabens"), on=["symbol", "time"], how="left")
    df = df.merge(load_std_preds(ROOT / "data" / "kaggle" / "grand_ens_out", "grand"), on=["symbol", "time"], how="left")

    df = df.sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)
    df["turn_rs"] = df["close"] * df["volume"]

    obs_tabens = build_static_obs(df, "tabens_p1", "tabens_p4")
    obs_grand = build_static_obs(df, "grand_p1", "grand_p4")

    df["s_rank"] = df["lgbm64_rank_1h"].fillna(0.0).to_numpy(np.float32)
    df["s_tabsac"] = score_sac(ROOT / "data/rl_out/tab64_ens_mn/sac_tab64_ens_mn.zip", obs_tabens)
    df["s_grandcem"] = score_cem_theta(ROOT / "data/rl_out/grand_mn/cem_theta.json", obs_grand)
    df["s_grandsac"] = score_sac(ROOT / "data/rl_out/grand_mn/sac_grand_mn.zip", obs_grand)

    # Filter strictly to liquid, non-circuit bar-5 rows BEFORE cross-sectional z-scoring (exact match!)
    liq = (
        (df["bar_index"] == BARS_PER_DAY - 2)
        & (df["fwd_ret_1h"].abs() <= 0.25)
        & (df["turn_rs"] >= 2e7)
        & (df["high"] > df["low"])
        & (df["log_ret_1h"].abs() > 1e-6)
    )
    b5 = df.loc[liq].copy().reset_index(drop=True)
    for c in ("s_rank", "s_tabsac", "s_grandcem", "s_grandsac"):
        mu = b5.groupby("date")[c].transform("mean")
        sd = b5.groupby("date")[c].transform("std").replace(0.0, 1.0).fillna(1.0)
        b5[c + "_z"] = ((b5[c] - mu) / sd).fillna(0.0)
    b5["score_ens"] = 0.25 * (b5["s_rank_z"] + b5["s_tabsac_z"] + b5["s_grandcem_z"] + b5["s_grandsac_z"])

    # Also build 4h cross-sectional ensemble score for the Swing leg check
    for c in ("lgbm64_rank_4h", "tabens_p4", "grand_p4"):
        s = b5[c].fillna(0.0)
        mu = b5.groupby("date")[c].transform("mean")
        sd = b5.groupby("date")[c].transform("std").replace(0.0, 1.0).fillna(1.0)
        b5[c + "_z"] = ((s - mu) / sd).fillna(0.0)
    b5["score_swing"] = (b5["lgbm64_rank_4h_z"] + b5["tabens_p4_z"] + b5["grand_p4_z"]) / 3.0

    # Last 6 months window: 2026-06-01 to 2026-11-27
    start_6m = pd.Timestamp("2026-06-01")
    end_6m = b5["date"].max()
    b6 = b5[b5["date"] >= start_6m].copy().reset_index(drop=True)
    print(f"Last-6-Month Window: {b6['date'].min().date()} -> {end_6m.date()} ({b6['date'].nunique()} trading days, {len(b6)} liquid bar-5 rows)")

    def run_mis(sub_df, rt_cost=COST_MIS, max_price=None):
        rets, dates, wins, turns, trades = [], [], [], [], []
        for d, g in sub_df.groupby("date", sort=True):
            if max_price is not None:
                g = g[g["close"] <= max_price]
            if len(g) < 6:
                continue
            il = g["score_ens"].idxmax()
            is_ = g["score_ens"].idxmin()
            rl = float(g.loc[il, "fwd_ret_1h"]) - rt_cost
            rs = -float(g.loc[is_, "fwd_ret_1h"]) - rt_cost
            rets.append(0.5 * (rl + rs)); dates.append(d)
            wins.extend([rl > 0, rs > 0])
            turns.extend([float(g.loc[il, "turn_rs"]), float(g.loc[is_, "turn_rs"])])
            trades.append({
                "date": str(d.date()),
                "long": g.loc[il, "symbol"], "long_px": round(float(g.loc[il, "close"]), 2), "long_ret_pct": round(rl * 100, 3),
                "short": g.loc[is_, "symbol"], "short_px": round(float(g.loc[is_, "close"]), 2), "short_ret_pct": round(rs * 100, 3),
                "day_ret_pct": round(0.5 * (rl + rs) * 100, 3),
            })
        return perf_summary(pd.Series(rets, index=dates), {
            "win_trades_pct": round(float(np.mean(wins) * 100.0), 1),
            "med_turn_cr": round(float(np.median(turns) / 1e7), 1),
        }), trades

    def run_long_only_mis(sub_df, top_k=1):
        rets, dates = [], []
        for d, g in sub_df.groupby("date", sort=True):
            if len(g) < 6:
                continue
            top = g.nlargest(top_k, "score_ens")
            r = float((top["fwd_ret_1h"] - COST_MIS).mean())
            rets.append(r); dates.append(d)
        return perf_summary(pd.Series(rets, index=dates))

    def run_hybrid_intraday_plus_swing(sub_df, swing_col="ret_1d", hold_days=1):
        # Capital Rs 1,000: Rs 500 intraday long at bar 5 + Rs 500 staggered into 1 swing trade/day
        # Wait: if swing holds D days and 1 new swing is opened per day, each day allocates (500/D) per swing slot,
        # OR simply 50% Intraday MIS (1 trade) + 50% daily Swing (1d) / D-day overlapping portfolio
        rets, dates = [], []
        for d, g in sub_df.groupby("date", sort=True):
            if len(g) < 6 or g[swing_col].isna().all():
                continue
            il = g["score_ens"].idxmax()
            isw = g["score_swing"].dropna().idxmax()
            r_intra = float(g.loc[il, "fwd_ret_1h"]) - COST_MIS
            r_sw_raw = g.loc[isw, swing_col]
            r_sw = (float(r_sw_raw) - COST_CNC) / float(hold_days) if pd.notna(r_sw_raw) else 0.0
            rets.append(0.5 * r_intra + 0.5 * r_sw); dates.append(d)
        return perf_summary(pd.Series(rets, index=dates))

    res = {}
    res["mis_2trades_6m"], trades_6m = run_mis(b6, COST_MIS, None)
    res["mis_2trades_stress_13_5bp_6m"], _ = run_mis(b6, COST_STRESS, None)
    res["mis_2trades_le500_6m"], _ = run_mis(b6, COST_MIS, 500.0)
    res["mis_1long_only_6m"] = run_long_only_mis(b6, top_k=1)
    res["mis_2long_only_6m"] = run_long_only_mis(b6, top_k=2)
    res["hybrid_1intraL_1swing1d_6m"] = run_hybrid_intraday_plus_swing(b6, "ret_1d", 1)
    res["hybrid_1intraL_1swing3d_6m"] = run_hybrid_intraday_plus_swing(b6, "ret_3d", 3)

    (OUT / "results.json").write_text(json.dumps({"summary": res, "last_15_trades": trades_6m[-15:]}, indent=2))
    pd.DataFrame(trades_6m).to_csv(OUT / "trades_6m.csv", index=False)

    print("\n=== LAST 6 MONTHS BACKTEST (LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC) ===")
    for k, v in res.items():
        print(f"  {k:30s} | Rs {v['final_rs']:7.2f} ({v['cum_pct']:+6.2f}%) | Sh {v['sharpe']:+5.2f} | DD {v['max_dd_pct']:4.2f}% | Mo {v['pos_mo']} (wr {v['worst_mo_pct']:+.2f}%) | WinDays {v['win_days_pct']}%")
        print(f"     Monthly %: {v['monthly']}")
    print("\nLast 10 trading days (2 trades/day Intraday MIS 1L+1S):")
    for t in trades_6m[-10:]:
        print(f"  {t['date']} | L {t['long']:11s} @{t['long_px']:7.2f} ({t['long_ret_pct']:+5.2f}%) | S {t['short']:11s} @{t['short_px']:7.2f} ({t['short_ret_pct']:+5.2f}%) | Day {t['day_ret_pct']:+5.2f}%")


if __name__ == "__main__":
    main()
