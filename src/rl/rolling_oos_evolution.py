"""Rolling Out-of-Sample Evolution (CEM + PBT) with Strict Unseen 30d/60d Stability Gating & Shoonya Charges.

Zero-lookahead walk-forward framework grounded on Safest4 (LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC):
  1. At each rebalance date T (every 5d weekly or 21d monthly), starting after warmup:
     - Evolve candidate weight vectors (CEM + PBT elites + anchor shrinks) strictly on expanding
       history [0, T - 30d). Never sees [T - 30d, end].
     - Evaluate top evolved candidates + Safest4 + current incumbent strictly on the unseen
       trailing [T - 30d, T) & [T - 60d, T) + historical 2-month blocks (< T) + worst 30d DD
       + fee-sensitivity stress (13.5bp RT ~ Rs 20/order & 0.03% Zerodha checks) under Shoonya Rs 0 base.
     - Promote a candidate only if it beats the current champion by an anti-churn stability margin.
     - Trade [T, T + step) strictly out-of-sample.
  2. Benchmarks Weekly & Monthly Rolling Evolution vs Static Safest4, Static TabEns_CEM, Static Grand_SAC
     across Test 2026, Last 6M, Rolling 30d windows, and Latest 30d under Shoonya Rs 0 & Zerodha/Rs 20 fees.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.rl.final_liquid_benchmark import (
    BARS_PER_DAY,
    COST_MIS,
    COST_STRESS,
    PANEL,
    ROOT,
    build_static_obs,
    load_std_preds,
    score_cem_theta,
    score_sac,
)

OUT_DIR = ROOT / "data" / "rl_out" / "rolling_oos_evolution"
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def compute_5x_day_metrics(
    sub_df: pd.DataFrame,
    scores: np.ndarray,
    cost_rate: float = COST_MIS,
    brok_mode: str = "shoonya",
    ref_cap: float = 2000.0,
) -> tuple[float, float, float, float]:
    """Compute realistic 1x arithmetic return and 5x MIS Shoonya/Zerodha daily returns for a single day.

    Returns (ret_1x_net, ret_5x_ref_shoonya_or_brok, ret_1x_stress, gross_1x).
    """
    # Filter affordable shares at 2.5x * ref_cap per leg so integer shares are non-zero
    leg_budget = 2.5 * ref_cap
    close = sub_df["close"].to_numpy(np.float64)
    fwd_log = sub_df["fwd_ret_1h"].to_numpy(np.float64)
    elig = np.flatnonzero(close <= leg_budget)
    if len(elig) < 6:
        elig = np.arange(len(close))
    sc_e = scores[elig]
    il = int(elig[int(np.argmax(sc_e))])
    is_ = int(elig[int(np.argmin(sc_e))])
    if il == is_:
        return 0.0, 0.0, 0.0, 0.0

    r_l = float(np.expm1(fwd_log[il]))
    r_s = -float(np.expm1(fwd_log[is_]))
    gross_1x = 0.5 * (r_l + r_s)
    net_1x = gross_1x - cost_rate
    stress_1x = gross_1x - COST_STRESS

    px_l = float(close[il])
    px_s = float(close[is_])
    not_l = max(1, int(leg_budget // px_l)) * px_l if px_l <= leg_budget else leg_budget
    not_s = max(1, int(leg_budget // px_s)) * px_s if px_s <= leg_budget else leg_budget
    gross_pnl = not_l * r_l + not_s * r_s
    stat_slip = (not_l + not_s) * cost_rate
    if brok_mode == "shoonya":
        brok = 0.0
    elif brok_mode == "zerodha_003":
        b_l = min(20.0, 0.0003 * not_l) + min(20.0, 0.0003 * not_l * (1.0 + r_l))
        b_s = min(20.0, 0.0003 * not_s) + min(20.0, 0.0003 * not_s * (1.0 - r_s))
        brok = (b_l + b_s) * 1.18
    else:
        brok = 80.0
    ret_5x = (gross_pnl - stat_slip - brok) / ref_cap
    return net_1x, ret_5x, stress_1x, gross_1x


def simulate_day_vectors(w: np.ndarray, day_data: list[dict], start_idx: int = 0, end_idx: int | None = None):
    """Fast vectorized daily net returns (1x Shoonya, 1x stress, 5x Rs2k Shoonya) over day slice."""
    if end_idx is None:
        end_idx = len(day_data)
    r_1x = np.empty(end_idx - start_idx, dtype=np.float64)
    r_str = np.empty(end_idx - start_idx, dtype=np.float64)
    r_5x = np.empty(end_idx - start_idx, dtype=np.float64)

    for k, i in enumerate(range(start_idx, end_idx)):
        dd = day_data[i]
        s = dd["Z"] @ w
        il = int(np.argmax(s))
        is_ = int(np.argmin(s))
        if il == is_:
            r_1x[k] = 0.0
            r_str[k] = 0.0
            r_5x[k] = 0.0
            continue
        r_l = dd["r_long"][il]
        r_s = dd["r_short"][is_]
        gross_1x = 0.5 * (r_l + r_s)
        r_1x[k] = gross_1x - COST_MIS
        r_str[k] = gross_1x - COST_STRESS

        # 5x MIS Rs 2,000 integer-share approximation check on liquid subset affordable at Rs 5,000/leg
        elig = dd["elig_2k"]
        if len(elig) >= 6:
            se = s[elig]
            il2 = int(elig[int(np.argmax(se))])
            is2 = int(elig[int(np.argmin(se))])
            if il2 != is2:
                rl2 = dd["r_long"][il2]
                rs2 = dd["r_short"][is2]
                nl = dd["not_2k"][il2]
                ns = dd["not_2k"][is2]
                pnl = nl * rl2 + ns * rs2 - (nl + ns) * COST_MIS
                r_5x[k] = pnl / 2000.0
            else:
                r_5x[k] = 0.0
        else:
            r_5x[k] = 0.0
    return r_1x, r_str, r_5x


def sharpe_of(r: np.ndarray) -> float:
    if len(r) < 3:
        return 0.0
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(252.0))


def worst_30d_drawdown(r: np.ndarray) -> float:
    """Worst max drawdown (%) across all 30-day rolling windows in r."""
    if len(r) < 10:
        return 0.0
    win = min(30, len(r))
    worst_dd = 0.0
    for start in range(0, len(r) - win + 1, 5):
        eq = np.cumprod(1.0 + np.maximum(r[start:start + win], -0.95))
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        dd = float((1.0 - eq / pk).max()) * 100.0
        if dd > worst_dd:
            worst_dd = dd
    return worst_dd


def min_2m_block_sharpe(r: np.ndarray) -> float:
    """Worst Sharpe across non-overlapping ~42 trading day (2-month) blocks."""
    if len(r) < 42:
        return sharpe_of(r)
    blocks = []
    for s in range(0, len(r) - 20, 42):
        blk = r[s:s + 42]
        if len(blk) >= 21:
            blocks.append(sharpe_of(blk))
    return float(min(blocks)) if blocks else sharpe_of(r)


def project_capped_simplex(v: np.ndarray, cap: float = 0.35) -> np.ndarray:
    """Normalize non-negative vector to sum=1 with each element <= cap."""
    w = np.clip(v.astype(np.float64), 0.0, cap)
    if w.sum() <= 1e-8:
        w = np.ones_like(w) / len(w)
        return w
    for _ in range(10):
        w = np.clip(w / w.sum(), 0.0, cap)
        if abs(w.sum() - 1.0) < 1e-6:
            break
    return w / w.sum()


def unseen_stability_score(w: np.ndarray, day_data: list[dict], t_idx: int) -> tuple[float, dict]:
    """Score strictly on data < t_idx: unseen [t-30, t) + [t-60, t) + 2M blocks + 30d DD + stress."""
    r_1x, r_str, r_5x = simulate_day_vectors(w, day_data, 0, t_idx)
    r30_1x = r_1x[-30:]
    r60_1x = r_1x[-60:]
    r30_5x = r_5x[-30:]
    r60_str = r_str[-60:]

    sh30 = sharpe_of(r30_1x)
    sh60 = sharpe_of(r60_1x)
    sh30_5x = sharpe_of(r30_5x)
    sh_2m_min = min_2m_block_sharpe(r_1x)
    sh_str_60 = sharpe_of(r60_str)
    w_dd_5x = worst_30d_drawdown(r_5x)
    hhi = float(np.sum(w ** 2))

    # Composite stability objective (Shoonya Rs 0 base + fee stress + drawdown + mild diversity term)
    score = (
        0.30 * sh30
        + 0.25 * sh60
        + 0.15 * sh30_5x
        + 0.15 * sh_2m_min
        + 0.15 * sh_str_60
        - 0.15 * (w_dd_5x / 10.0)
        - 0.25 * hhi
    )
    info = {
        "score": float(score),
        "sh30": sh30,
        "sh60": sh60,
        "sh30_5x": sh30_5x,
        "sh_2m_min": sh_2m_min,
        "sh_str_60": sh_str_60,
        "worst_30d_dd_5x": w_dd_5x,
    }
    return float(score), info


def evolve_cem_on_expanding(
    day_data: list[dict],
    end_idx: int,
    w_safest: np.ndarray,
    elites_carry: list[np.ndarray],
    seed: int,
    n_gens: int = 5,
    pop_size: int = 80,
) -> list[np.ndarray]:
    """Run CEM on expanding window [0, end_idx) where end_idx = T - 30d."""
    rng = np.random.default_rng(seed)
    n_sig = len(w_safest)
    mean = w_safest.copy()
    std = np.full(n_sig, 0.14, dtype=np.float64)

    cand_pool = [w_safest.copy()] + [c.copy() for c in elites_carry]
    best_all: list[tuple[float, np.ndarray]] = []

    for gen in range(n_gens):
        pop = []
        if gen == 0:
            pop.extend(cand_pool)
        while len(pop) < pop_size:
            z = project_capped_simplex(mean + std * rng.standard_normal(n_sig), cap=0.35)
            pop.append(z)

        scored = []
        for w in pop:
            r_1x, r_str, r_5x = simulate_day_vectors(w, day_data, 0, end_idx)
            sh = sharpe_of(r_1x)
            sh_str = sharpe_of(r_str)
            bmin = min_2m_block_sharpe(r_1x)
            wdd = worst_30d_drawdown(r_5x)
            # Anchor + drawdown regularization to preserve multi-family diversity
            l2_anchor = float(np.sum((w - w_safest) ** 2))
            fit = 0.50 * sh + 0.25 * sh_str + 0.25 * bmin - 0.15 * (wdd / 10.0) - 0.35 * l2_anchor
            scored.append((fit, w))

        scored.sort(key=lambda x: -x[0])
        elites = [w for _, w in scored[:16]]
        best_all.extend(scored[:6])
        emat = np.stack(elites, axis=0)
        mean = project_capped_simplex(0.65 * emat.mean(axis=0) + 0.35 * mean, cap=0.35)
        std = np.maximum(0.5 * emat.std(axis=0) + 0.5 * std, 0.03)

    best_all.sort(key=lambda x: -x[0])
    # Deduplicate roughly + mix Safest4 shrunk blends
    unique_cands = [w_safest.copy()]
    for _, w in best_all:
        if all(np.linalg.norm(w - u) > 0.05 for u in unique_cands):
            unique_cands.append(w)
            unique_cands.append(0.5 * w_safest + 0.5 * w)
        if len(unique_cands) >= 24:
            break
    return unique_cands


def sim_portfolio_exact(
    day_data: list[dict],
    weights_by_day: np.ndarray,
    dates: list,
    start_cap: float = 2000.0,
    leverage: float = 5.0,
    brok_mode: str = "shoonya",
    cost_rate: float = COST_MIS,
    integer_shares: bool = True,
) -> dict:
    """Exact compounding rupee simulation with daily weights[k] on strictly unseen day k."""
    eq = float(start_cap)
    daily_rets = []
    eq_curve = []
    total_brok = 0.0
    total_stat = 0.0
    wins_tr = []
    skipped = 0

    half_lev = 0.5 * leverage
    for k, dd in enumerate(day_data):
        if eq <= 20.0:
            daily_rets.append(0.0)
            eq_curve.append(eq)
            continue
        leg_budget = half_lev * eq
        px = dd["close"]
        if integer_shares:
            elig = np.flatnonzero(px <= leg_budget)
            if len(elig) < 6:
                skipped += 1
                daily_rets.append(0.0)
                eq_curve.append(eq)
                continue
        else:
            elig = np.arange(len(px))

        s = dd["Z"][elig] @ weights_by_day[k]
        il = int(elig[int(np.argmax(s))])
        is_ = int(elig[int(np.argmin(s))])
        if il == is_:
            daily_rets.append(0.0)
            eq_curve.append(eq)
            continue

        px_l = float(px[il])
        px_s = float(px[is_])
        not_l = (int(leg_budget // px_l) * px_l) if integer_shares else leg_budget
        not_s = (int(leg_budget // px_s) * px_s) if integer_shares else leg_budget
        rl = float(dd["r_long"][il])
        rs = float(dd["r_short"][is_])

        gross_pnl = not_l * rl + not_s * rs
        stat_slip = (not_l + not_s) * cost_rate
        if brok_mode == "shoonya":
            brok = 0.0
        elif brok_mode == "zerodha_003":
            bl = min(20.0, 0.0003 * not_l) + min(20.0, 0.0003 * not_l * (1.0 + rl))
            bs = min(20.0, 0.0003 * not_s) + min(20.0, 0.0003 * not_s * (1.0 - rs))
            brok = (bl + bs) * 1.18
        elif brok_mode == "flat20_order":
            brok = 80.0
        else:
            brok = 0.0

        net_pnl = gross_pnl - stat_slip - brok
        dr = net_pnl / eq
        eq = max(0.0, eq + net_pnl)
        daily_rets.append(dr)
        eq_curve.append(eq)
        total_brok += brok
        total_stat += stat_slip
        wins_tr.extend([
            (not_l * rl - not_l * cost_rate - 0.5 * brok) > 0,
            (not_s * rs - not_s * cost_rate - 0.5 * brok) > 0,
        ])

    sr = pd.Series(daily_rets, index=pd.to_datetime(dates))
    eq_s = pd.Series(eq_curve, index=sr.index)
    mr = (1.0 + sr).groupby(sr.index.to_period("M")).prod() - 1.0
    dd_pct = float((1.0 - eq_s / np.maximum(start_cap, eq_s.cummax())).max()) * 100.0 if len(eq_s) else 0.0

    # Rolling 30d window stats (identical methodology to earlier 30d breakdown)
    w30_end = []
    for s in range(0, max(0, len(sr) - 29)):
        sub = sr.iloc[s:s + 30]
        w30_end.append(float(start_cap * (1.0 + sub).prod()))

    last30_end = float(start_cap * (1.0 + sr.iloc[-30:]).prod()) if len(sr) >= 30 else float(eq)
    if len(sr) >= 30:
        l30_eq = start_cap * (1.0 + sr.iloc[-30:]).cumprod()
        l30_dd = float((1.0 - l30_eq / np.maximum(start_cap, l30_eq.cummax())).max()) * 100.0
    else:
        l30_dd = dd_pct

    # 2-month block Sharpes
    b_sh = []
    r_np = sr.to_numpy()
    for s in range(0, max(1, len(r_np) - 20), 42):
        blk = r_np[s:s + 42]
        if len(blk) >= 21:
            b_sh.append(sharpe_of(blk))

    return {
        "start_rs": start_cap,
        "end_rs": float(eq),
        "ret_pct": float((eq / start_cap - 1.0) * 100.0),
        "sharpe": sharpe_of(r_np),
        "max_dd_pct": dd_pct,
        "pos_mo": int((mr > 0).sum()),
        "n_mo": int(len(mr)),
        "worst_mo_pct": float(mr.min() * 100.0) if len(mr) else 0.0,
        "win_days_pct": float((r_np > 0).mean() * 100.0),
        "win_tr_pct": float(np.mean(wins_tr) * 100.0) if wins_tr else 0.0,
        "tot_brok_rs": round(total_brok, 2),
        "tot_stat_rs": round(total_stat, 2),
        "skipped_days": skipped,
        "w30_prof_pct": float(np.mean(np.array(w30_end) > start_cap) * 100.0) if w30_end else 0.0,
        "w30_med_rs": float(np.median(w30_end)) if w30_end else float(eq),
        "w30_p25_rs": float(np.percentile(w30_end, 25)) if w30_end else float(eq),
        "w30_p75_rs": float(np.percentile(w30_end, 75)) if w30_end else float(eq),
        "latest30_rs": last30_end,
        "latest30_pct": float((last30_end / start_cap - 1.0) * 100.0),
        "latest30_dd_pct": l30_dd,
        "min_2m_sharpe": float(min(b_sh)) if b_sh else sharpe_of(r_np),
        "mean_2m_sharpe": float(np.mean(b_sh)) if b_sh else sharpe_of(r_np),
    }


def load_signal_panel(kronos_dir: Path | None) -> tuple[pd.DataFrame, list[str]]:
    log("Loading panel + Safest4 + GBDT/News + optional Kronos signals...")
    panel = pd.read_parquet(
        PANEL,
        columns=[
            "symbol", "time", "date", "bar_index", "split", "high", "low", "close",
            "volume", "log_ret_1h", "fwd_ret_1h", "rvol_1d", "vol_ratio_5d",
            "mkt_has_news", "ann_dec_2h",
        ],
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
        ("tabens", ROOT / "data" / "kaggle" / "tab64_ens_out"),
        ("grand", ROOT / "data" / "kaggle" / "grand_ens_out"),
    ]:
        df = df.merge(load_std_preds(spec, pfx), on=["symbol", "time"], how="left")

    has_kf, has_kp = False, False
    if kronos_dir is not None and (kronos_dir / "predictions_frozen_val.parquet").exists():
        kfv = pd.read_parquet(kronos_dir / "predictions_frozen_val.parquet")
        kft = pd.read_parquet(kronos_dir / "predictions_frozen_test.parquet")
        kf = pd.concat([kfv, kft], ignore_index=True).rename(columns={"pred_1h": "kf_p1", "pred_4h": "kf_p4"})
        kf["time"] = pd.to_datetime(kf["time"])
        df = df.merge(kf.drop_duplicates(["symbol", "time"]), on=["symbol", "time"], how="left")
        has_kf = True
    if kronos_dir is not None and (kronos_dir / "predictions_post_val.parquet").exists():
        kpv = pd.read_parquet(kronos_dir / "predictions_post_val.parquet")
        kpt = pd.read_parquet(kronos_dir / "predictions_post_test.parquet")
        kp = pd.concat([kpv, kpt], ignore_index=True).rename(columns={"pred_1h": "kp_p1", "pred_4h": "kp_p4"})
        kp["time"] = pd.to_datetime(kp["time"])
        df = df.merge(kp.drop_duplicates(["symbol", "time"]), on=["symbol", "time"], how="left")
        has_kp = True

    df = df.sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)
    df["turn_rs"] = df["close"] * df["volume"]

    obs_tabens = build_static_obs(df, "tabens_p1", "tabens_p4")
    obs_grand = build_static_obs(df, "grand_p1", "grand_p4")

    signals = {
        "LGBM64_Rank": df["lgbm64_rank_1h"].fillna(0.0).to_numpy(np.float32),
        "TabEns_SAC": score_sac(ROOT / "data" / "rl_out" / "tab64_ens_mn" / "sac_tab64_ens_mn.zip", obs_tabens),
        "Grand_CEM": score_cem_theta(ROOT / "data" / "rl_out" / "grand_mn" / "cem_theta.json", obs_grand),
        "Grand_SAC": score_sac(ROOT / "data" / "rl_out" / "grand_mn" / "sac_grand_mn.zip", obs_grand),
        "TabEns_CEM": score_cem_theta(ROOT / "data" / "rl_out" / "tab64_ens_mn" / "cem_theta.json", obs_tabens),
        "M3_News82": df["m3_p1"].fillna(0.0).to_numpy(np.float32),
        "TF_News82": df["tf_p1"].fillna(0.0).to_numpy(np.float32),
        "News_Ann2h": df["ann_dec_2h"].fillna(0.0).to_numpy(np.float32),
    }
    if has_kf:
        signals["Kronos_Frozen"] = df["kf_p1"].fillna(0.0).to_numpy(np.float32)
    if has_kp:
        signals["Kronos_Post"] = df["kp_p1"].fillna(0.0).to_numpy(np.float32)

    liq_mask = (
        (df["bar_index"] == BARS_PER_DAY - 2)
        & (df["fwd_ret_1h"].abs() <= 0.25)
        & (df["turn_rs"] >= 2e7)
        & (df["high"] > df["low"])
        & (df["log_ret_1h"].abs() > 1e-6)
    ).to_numpy()

    b5 = df.loc[
        liq_mask,
        ["date", "split", "close", "turn_rs", "fwd_ret_1h", "rvol_1d", "vol_ratio_5d", "log_ret_1h", "mkt_has_news"],
    ].copy().reset_index(drop=True)
    sig_names = list(signals.keys())
    Z = np.empty((len(b5), len(sig_names)), dtype=np.float64)
    grp = [b5["date"]]
    for j, nm in enumerate(sig_names):
        s = pd.Series(signals[nm][liq_mask], index=b5.index)
        mu = s.groupby(grp).transform("mean")
        sd = s.groupby(grp).transform("std").replace(0.0, 1.0).fillna(1.0)
        Z[:, j] = ((s - mu) / sd).fillna(0.0).to_numpy(np.float64)

    return b5, Z, sig_names


def build_day_structs(b5: pd.DataFrame, Z: np.ndarray):
    day_data = []
    dates = []
    splits = []
    for d, g in b5.groupby("date", sort=True):
        if len(g) < 6:
            continue
        ii = g.index.to_numpy()
        px = g["close"].to_numpy(np.float64)
        fwd_log = g["fwd_ret_1h"].to_numpy(np.float64)
        r_long = np.expm1(fwd_log)
        r_short = -r_long
        elig_2k = np.flatnonzero(px <= 5000.0)
        not_2k = np.where(px <= 5000.0, (5000.0 // px) * px, 5000.0)
        day_data.append({
            "date": d,
            "split": str(g["split"].iloc[0]),
            "Z": Z[ii],
            "close": px,
            "r_long": r_long,
            "r_short": r_short,
            "elig_2k": elig_2k,
            "not_2k": not_2k,
        })
        dates.append(d)
        splits.append(str(g["split"].iloc[0]))
    return day_data, dates, splits


def run_walk_forward(
    day_data: list[dict],
    sig_names: list[str],
    w_safest: np.ndarray,
    warmup_days: int,
    step_days: int,
    hysteresis: float,
    seed: int,
    label: str,
):
    n_days = len(day_data)
    n_sig = len(sig_names)
    weights_by_day = np.zeros((n_days, n_sig), dtype=np.float64)
    weights_by_day[:warmup_days] = w_safest

    w_curr = w_safest.copy()
    elites_carry = [w_safest.copy()]
    rebal_logs = []

    for rb_i, t in enumerate(range(warmup_days, n_days, step_days)):
        expand_end = t - 30
        cands = evolve_cem_on_expanding(
            day_data, expand_end, w_safest, elites_carry, seed=seed + rb_i * 17
        )
        # Ensure current incumbent + Safest4 + any equal Safest4+Kronos candidates are evaluated fairly
        cands = [w_curr.copy(), w_safest.copy()] + cands

        sc_curr, info_curr = unseen_stability_score(w_curr, day_data, t)
        best_sc = sc_curr
        best_w = w_curr
        best_info = info_curr
        cand_scores = []
        for w in cands:
            sc, inf = unseen_stability_score(w, day_data, t)
            cand_scores.append((sc, w, inf))
            if sc > best_sc + hysteresis and not np.allclose(w, w_curr):
                best_sc = sc
                best_w = w
                best_info = inf

        cand_scores.sort(key=lambda x: -x[0])
        elites_carry = [w for _, w, _ in cand_scores[:8]]
        switched = not np.allclose(best_w, w_curr)
        w_curr = best_w.copy()

        next_t = min(t + step_days, n_days)
        weights_by_day[t:next_t] = w_curr
        top_names = ", ".join(f"{sig_names[j]}:{w_curr[j]:.2f}" for j in np.argsort(-w_curr) if w_curr[j] >= 0.03)
        rebal_logs.append({
            "date": str(pd.Timestamp(day_data[t]["date"]).date()),
            "switched": switched,
            "score": round(best_sc, 4),
            "curr_score": round(sc_curr, 4),
            "sh30_unseen": round(best_info["sh30"], 2),
            "sh60_unseen": round(best_info["sh60"], 2),
            "min2m_sh": round(best_info["sh_2m_min"], 2),
            "worst_30d_dd": round(best_info["worst_30d_dd_5x"], 1),
            "weights": {sig_names[j]: round(float(w_curr[j]), 4) for j in range(n_sig) if w_curr[j] >= 0.01},
        })
        if switched or rb_i % 4 == 0:
            log(
                f"  [{label}] {rebal_logs[-1]['date']} {'SWITCH' if switched else 'HOLD  '} | "
                f"stab={best_sc:+.3f} (30d={best_info['sh30']:+.2f}, 60d={best_info['sh60']:+.2f}, "
                f"min2M={best_info['sh_2m_min']:+.2f}, dd30={best_info['worst_30d_dd_5x']:.1f}%) -> [{top_names}]"
            )

    return weights_by_day, rebal_logs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kronos-dir", default=str(ROOT / "data" / "kaggle" / "m4_kronos_out"))
    ap.add_argument("--warmup-days", type=int, default=110)
    ap.add_argument("--hysteresis", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    kdir = Path(args.kronos_dir) if args.kronos_dir else None
    b5, Z, sig_names = load_signal_panel(kdir)
    day_data, dates, splits = build_day_structs(b5, Z)
    n_days = len(day_data)
    log(f"Loaded {n_days} liquid bar-5 days ({pd.Timestamp(dates[0]).date()} -> {pd.Timestamp(dates[-1]).date()}) | Signals ({len(sig_names)}): {sig_names}")

    def vec(spec: dict[str, float]) -> np.ndarray:
        w = np.zeros(len(sig_names), dtype=np.float64)
        for nm, val in spec.items():
            if nm in sig_names:
                w[sig_names.index(nm)] = val
        return w / max(w.sum(), 1e-12)

    w_safest4 = vec({"LGBM64_Rank": 0.25, "TabEns_SAC": 0.25, "Grand_CEM": 0.25, "Grand_SAC": 0.25})
    w_tabens_cem = vec({"TabEns_CEM": 1.0})
    w_grand_sac = vec({"Grand_SAC": 1.0})

    log("\n=== Running Rolling OOS Evolution (Weekly step=5d & Monthly step=21d) ===")
    w_weekly, log_w = run_walk_forward(
        day_data, sig_names, w_safest4, args.warmup_days, 5, args.hysteresis, args.seed, "WEEKLY"
    )
    w_monthly, log_m = run_walk_forward(
        day_data, sig_names, w_safest4, args.warmup_days, 21, args.hysteresis, args.seed + 100, "MONTHLY"
    )

    strategies = {
        "Safest4_Static": np.tile(w_safest4, (n_days, 1)),
        "TabEns_CEM_Static": np.tile(w_tabens_cem, (n_days, 1)),
        "Grand_SAC_Static": np.tile(w_grand_sac, (n_days, 1)),
        "Evolved_Weekly_OOS": w_weekly,
        "Evolved_Monthly_OOS": w_monthly,
    }
    if "Kronos_Post" in sig_names:
        w_s4_kp = vec({"LGBM64_Rank": 0.20, "TabEns_SAC": 0.20, "Grand_CEM": 0.20, "Grand_SAC": 0.20, "Kronos_Post": 0.20})
        strategies["Safest4+KronosPost_Static"] = np.tile(w_s4_kp, (n_days, 1))
    if "Kronos_Frozen" in sig_names:
        w_s4_kf = vec({"LGBM64_Rank": 0.20, "TabEns_SAC": 0.20, "Grand_CEM": 0.20, "Grand_SAC": 0.20, "Kronos_Frozen": 0.20})
        strategies["Safest4+KronosFrozen_Static"] = np.tile(w_s4_kf, (n_days, 1))

    # Strict OOS slices (AFTER warmup, strictly live-simulated forward!)
    idx_post_warm = np.arange(args.warmup_days, n_days)
    idx_test26 = np.flatnonzero(np.array([s == "test" for s in splits]))
    dt_arr = pd.to_datetime(dates)
    idx_last6m = np.flatnonzero(dt_arr >= pd.Timestamp("2026-06-01"))

    windows = [
        ("Live_WF_OOS", idx_post_warm),
        ("Test_2026", idx_test26),
        ("Last_6M_2026", idx_last6m),
    ]
    fee_configs = [
        ("Shoonya_5x_2k", 2000.0, 5.0, "shoonya", COST_MIS),
        ("Shoonya_5x_10k", 10000.0, 5.0, "shoonya", COST_MIS),
        ("Zerodha003_5x_2k", 2000.0, 5.0, "zerodha_003", COST_MIS),
        ("Stress13.5bp_1x", 10000.0, 1.0, "shoonya", COST_STRESS),
    ]

    summary = {"signals": sig_names, "weekly_rebalances": log_w, "monthly_rebalances": log_m, "results": {}}
    for wname, idxs in windows:
        d_sub = [day_data[i] for i in idxs]
        dt_sub = [dates[i] for i in idxs]
        log(f"\n=== BENCHMARK WINDOW: {wname} ({len(idxs)} days: {pd.Timestamp(dt_sub[0]).date()} -> {pd.Timestamp(dt_sub[-1]).date()}) ===")
        summary["results"][wname] = {}
        for f_name, cap, lev, bmode, crate in fee_configs:
            log(f"  -- Regime: {f_name} (start=₹{cap:,.0f}, {lev:.0f}x, brok={bmode}, cost={crate*1e4:.2f}bp) --")
            summary["results"][wname][f_name] = {}
            for sname, wmat in strategies.items():
                res = sim_portfolio_exact(d_sub, wmat[idxs], dt_sub, cap, lev, bmode, crate, integer_shares=True)
                summary["results"][wname][f_name][sname] = res
                log(
                    f"    {sname:28s} | End ₹{res['end_rs']:9,.2f} ({res['ret_pct']:+6.1f}%) | "
                    f"Sh {res['sharpe']:+5.2f} (min2M {res['min_2m_sharpe']:+5.2f}) | DD {res['max_dd_pct']:4.1f}% | "
                    f"30dWin {res['w30_prof_pct']:5.1f}% (med ₹{res['w30_med_rs']:,.0f}, last30 ₹{res['latest30_rs']:,.0f} [{res['latest30_pct']:+.1f}%]) | Brok ₹{res['tot_brok_rs']:,.0f}"
                )

    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2))
    log(f"\nSaved Rolling OOS Evolution report -> {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
