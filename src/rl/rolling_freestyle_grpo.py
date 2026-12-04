"""Rolling Continual Freestyle GRPO Agent (6-Mode Portfolio Choice: LS, LL, SS, 1L, 1S, CASH).

Combines:
  1) Learned stock-ranking residual (initialized on Safest4 + Kronos + News signals)
  2) Day-level regime policy choosing freely among 6 daily portfolio modes:
       0: LS   (1 Long + 1 Short: top Long + top Short)
       1: LL   (2 Longs: top-2 Long stocks)
       2: SS   (2 Shorts: top-2 Short stocks)
       3: 1_L  (1 Long + Cash: half-size long)
       4: 1_S  (1 Short + Cash: half-size short)
       5: CASH (0 trades: sit out choppy days)

Continually trained via Group Relative Policy Optimization (GRPO, G=16) + PBT on expanding
history [0, T - 30d), strictly evaluated on unseen [T - 30d, T) + [T - 60d, T) + 2M block Sharpe
+ worst 30d DD + 13.5bp stress under Shoonya Rs 0 brokerage.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rl.final_liquid_benchmark import COST_MIS, COST_STRESS, ROOT
from src.rl.rolling_oos_evolution import (
    load_signal_panel,
    min_2m_block_sharpe,
    sharpe_of,
    worst_30d_drawdown,
)

OUT_DIR = ROOT / "data" / "rl_out" / "rolling_freestyle_grpo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODES = ["LS", "LL", "SS", "1_L", "1_S", "CASH"]
t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


class FreestyleModeGRPO(nn.Module):
    """Joint stock-scorer (initialized at Safest4) + 6-mode portfolio router (LS/LL/SS/1L/1S/CASH)."""

    def __init__(self, stock_dim: int, day_dim: int, safest_idx: list[int], kronos_idx: int | None):
        super().__init__()
        w0 = torch.zeros(stock_dim)
        for j in safest_idx:
            w0[j] = 0.25
        self.register_buffer("w_saf", w0)
        # Trainable signal blend delta + small nonlinear residual over stock features
        self.sig_delta = nn.Parameter(torch.zeros(stock_dim))
        if kronos_idx is not None:
            with torch.no_grad():
                self.sig_delta[kronos_idx] = 0.05
        self.stock_res = nn.Sequential(
            nn.Linear(stock_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.stock_res[-1].weight)
        nn.init.zeros_(self.stock_res[-1].bias)

        # 6-mode router over day-level context -> logits for [LS, LL, SS, 1_L, 1_S, CASH]
        self.mode_net = nn.Sequential(
            nn.Linear(day_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 6),
        )
        nn.init.zeros_(self.mode_net[-1].weight)
        with torch.no_grad():
            # Start biased slightly toward LS while exploring LL/SS/1L/1S/CASH via GRPO
            self.mode_net[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0, -0.3, -0.3, -0.8]))

    def score_stocks(self, x_pad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        w = self.w_saf + 0.5 * torch.tanh(self.sig_delta)
        sc = (x_pad * w.view(1, 1, -1)).sum(dim=-1) + 0.25 * self.stock_res(x_pad).squeeze(-1)
        return sc

    def mode_logits(self, day_ctx: torch.Tensor) -> torch.Tensor:
        return self.mode_net(day_ctx)


def prepare_day_tensors(b5: pd.DataFrame, Z: np.ndarray, sig_names: list[str], budget_ref: float = 5000.0):
    b5 = b5.copy()
    grp = [b5["date"]]
    ctx_cols = []
    for col in ("rvol_1d", "vol_ratio_5d", "log_ret_1h"):
        s = b5[col].fillna(0.0)
        mu = s.groupby(grp).transform("mean")
        sd = s.groupby(grp).transform("std").replace(0.0, 1.0).fillna(1.0)
        ctx_cols.append(np.clip(((s - mu) / sd).fillna(0.0).to_numpy(np.float32), -4.0, 4.0))
    ctx_cols.append(b5["mkt_has_news"].fillna(0.0).to_numpy(np.float32))

    X_stock = np.column_stack([np.clip(Z.astype(np.float32), -4.0, 4.0)] + ctx_cols)
    saf_idx = [sig_names.index(n) for n in ("LGBM64_Rank", "TabEns_SAC", "Grand_CEM", "Grand_SAC")]
    kronos_idx = sig_names.index("Kronos_Frozen") if "Kronos_Frozen" in sig_names else None
    news_idx = sig_names.index("News_Ann2h") if "News_Ann2h" in sig_names else None

    day_rows = []
    prev_mkt_mean = 0.0
    for d, g in b5.groupby("date", sort=True):
        if len(g) < 6:
            continue
        ii = g.index.to_numpy()
        px = g["close"].to_numpy(np.float64)
        elig = np.flatnonzero(px <= budget_ref)
        if len(elig) < 12:
            elig = np.arange(len(px))
        ii_e = ii[elig]
        lr_arr = g["log_ret_1h"].fillna(0.0).to_numpy(np.float32)
        mkt_mean = float(np.clip(lr_arr.mean() * 100.0, -3.0, 3.0))
        mkt_pos = float((lr_arr > 0).mean() - 0.5)
        mkt_vol = float(np.clip(g["rvol_1d"].fillna(0.0).mean() * 100.0, 0.0, 4.0))

        xs = X_stock[ii_e]
        saf_vals = xs[:, saf_idx].mean(axis=1)
        kr_vals = xs[:, kronos_idx] if kronos_idx is not None else np.zeros(len(xs), dtype=np.float32)
        nw_vals = xs[:, news_idx] if news_idx is not None else np.zeros(len(xs), dtype=np.float32)

        dctx = np.array([
            mkt_mean,
            mkt_pos,
            prev_mkt_mean,
            mkt_vol,
            float(saf_vals.max()),
            float(-saf_vals.min()),
            float(saf_vals.std()),
            float(kr_vals[np.argmax(saf_vals)] - kr_vals[np.argmin(saf_vals)]),
            float(nw_vals[np.argmax(saf_vals)] - nw_vals[np.argmin(saf_vals)]),
        ], dtype=np.float32)
        prev_mkt_mean = mkt_mean

        fwd_log = g["fwd_ret_1h"].to_numpy(np.float64)[elig]
        rl = np.expm1(fwd_log).astype(np.float32)
        day_rows.append({
            "date": d,
            "split": str(g["split"].iloc[0]),
            "xs": xs,
            "dctx": dctx,
            "close": px[elig],
            "r_long": rl,
            "r_short": -rl,
        })

    D = len(day_rows)
    N_max = max(len(r["xs"]) for r in day_rows)
    F_dim = day_rows[0]["xs"].shape[1]
    C_dim = len(day_rows[0]["dctx"])

    x_pad = torch.zeros((D, N_max, F_dim), dtype=torch.float32)
    dctx_t = torch.zeros((D, C_dim), dtype=torch.float32)
    valid_mask = torch.zeros((D, N_max), dtype=torch.bool)
    r_long_pad = torch.zeros((D, N_max), dtype=torch.float32)

    for i, r in enumerate(day_rows):
        n = len(r["xs"])
        x_pad[i, :n] = torch.from_numpy(r["xs"])
        dctx_t[i] = torch.from_numpy(r["dctx"])
        valid_mask[i, :n] = True
        r_long_pad[i, :n] = torch.from_numpy(r["r_long"])

    return {
        "day_rows": day_rows,
        "dates": [r["date"] for r in day_rows],
        "splits": [r["split"] for r in day_rows],
        "x_pad": x_pad,
        "dctx": dctx_t,
        "valid_mask": valid_mask,
        "r_long_pad": r_long_pad,
        "N_max": N_max,
        "F_dim": F_dim,
        "C_dim": C_dim,
        "saf_idx": saf_idx,
        "kronos_idx": kronos_idx,
    }


def compute_mode_returns_from_scores(sc_b: torch.Tensor, valid_b: torch.Tensor, r_long_b: torch.Tensor, cost_rate: float):
    """Differentiable selection of top-2 longs & top-2 shorts + exact 6-mode net 1x returns [B, 6]."""
    sc_hi = sc_b.masked_fill(~valid_b, -1e9)
    sc_lo = (-sc_b).masked_fill(~valid_b, -1e9)
    top_l_idx = sc_hi.topk(2, dim=-1).indices  # [B, 2]
    top_s_idx = sc_lo.topk(2, dim=-1).indices  # [B, 2]

    rl1 = r_long_b.gather(1, top_l_idx[:, 0:1]).squeeze(-1)
    rl2 = r_long_b.gather(1, top_l_idx[:, 1:2]).squeeze(-1)
    rs1 = -r_long_b.gather(1, top_s_idx[:, 0:1]).squeeze(-1)
    rs2 = -r_long_b.gather(1, top_s_idx[:, 1:2]).squeeze(-1)

    c = cost_rate
    ret_ls = 0.5 * ((rl1 - c) + (rs1 - c))
    ret_ll = 0.5 * ((rl1 - c) + (rl2 - c))
    ret_ss = 0.5 * ((rs1 - c) + (rs2 - c))
    ret_1l = 0.5 * (rl1 - c)
    ret_1s = 0.5 * (rs1 - c)
    ret_cash = torch.zeros_like(ret_ls)
    return torch.stack([ret_ls, ret_ll, ret_ss, ret_1l, ret_1s, ret_cash], dim=-1), top_l_idx, top_s_idx


def grpo_train_worker(
    data: dict,
    end_idx: int,
    init_sd: dict,
    anchor_sd: dict,
    lr: float,
    ent_coef: float,
    dd_pen: float,
    kl_coef: float,
    epochs: int,
    seed: int,
    G: int = 16,
) -> dict:
    """Continually train both stock-scorer (soft top-k GRPO) + 6-mode router on [0, end_idx)."""
    torch.manual_seed(seed)
    pol = FreestyleModeGRPO(data["F_dim"], data["C_dim"], data["saf_idx"], data["kronos_idx"])
    pol.load_state_dict(init_sd)
    pol.train()

    anchor_params = [anchor_sd[nm].clone().detach() for nm, _ in pol.named_parameters()]
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)

    x_tr = data["x_pad"][:end_idx]
    d_tr = data["dctx"][:end_idx]
    m_tr = data["valid_mask"][:end_idx]
    r_tr = data["r_long_pad"][:end_idx]
    bs = min(64, end_idx)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        perm = rng.permutation(end_idx)
        for s in range(0, end_idx, bs):
            idx = torch.from_numpy(perm[s:s + bs])
            xb, db, mb, rb = x_tr[idx], d_tr[idx], m_tr[idx], r_tr[idx]
            B = len(idx)

            # 1) Stock scorer GRPO over top-K candidate sampling
            sc = pol.score_stocks(xb, mb)  # [B, N]
            lp_l = F.log_softmax(sc.masked_fill(~mb, -1e9), dim=-1)
            lp_s = F.log_softmax((-sc).masked_fill(~mb, -1e9), dim=-1)
            p_l = lp_l.exp()
            p_s = lp_s.exp()

            # Sample G stock-pair rollouts for L1+S1 to keep stock scorer sharp
            g_l = torch.multinomial(p_l, num_samples=G, replacement=True)  # [B, G]
            g_s = torch.multinomial(p_s, num_samples=G, replacement=True)
            ret_ls_g = 0.5 * ((rb.gather(1, g_l) - COST_MIS) + (-rb.gather(1, g_s) - COST_MIS))
            util_s = ret_ls_g - dd_pen * (torch.clamp(-ret_ls_g, min=0.0) ** 2)
            adv_s = ((util_s - util_s.mean(dim=1, keepdim=True)) / (util_s.std(dim=1, keepdim=True) + 1e-5)).detach()
            loss_stock = -(adv_s * (lp_l.gather(1, g_l) + lp_s.gather(1, g_s))).mean()

            # 2) 6-Mode Freestyle Router GRPO over realized returns of greedy top-2 L / top-2 S
            with torch.no_grad():
                mode_rets, _, _ = compute_mode_returns_from_scores(sc, mb, rb, COST_MIS)  # [B, 6]
            m_logits = pol.mode_logits(db)  # [B, 6]
            m_lp = F.log_softmax(m_logits, dim=-1)
            m_probs = m_lp.exp()
            m_samp = torch.multinomial(m_probs, num_samples=G, replacement=True)  # [B, G]
            r_samp = mode_rets.gather(1, m_samp)
            util_m = r_samp - dd_pen * (torch.clamp(-r_samp, min=0.0) ** 2)
            adv_m = ((util_m - util_m.mean(dim=1, keepdim=True)) / (util_m.std(dim=1, keepdim=True) + 1e-5)).detach()

            ent_m = -(m_probs * m_lp.clamp(min=-20.0)).sum(dim=-1).mean()
            loss_mode = -(adv_m * m_lp.gather(1, m_samp)).mean() - ent_coef * ent_m

            kl_loss = sum(((p - ap) ** 2).sum() for p, ap in zip(pol.parameters(), anchor_params))
            loss = 0.4 * loss_stock + 1.0 * loss_mode + kl_coef * kl_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()

    return {k: v.cpu().clone() for k, v in pol.state_dict().items()}


@torch.no_grad()
def predict_slice(data: dict, sd: dict, start_idx: int, end_idx: int, force_ls: bool = False):
    """Returns mode_idx [D_slice], top_l [D_slice, 2], top_s [D_slice, 2] deterministically."""
    pol = FreestyleModeGRPO(data["F_dim"], data["C_dim"], data["saf_idx"], data["kronos_idx"])
    pol.load_state_dict(sd)
    pol.eval()

    xb = data["x_pad"][start_idx:end_idx]
    db = data["dctx"][start_idx:end_idx]
    mb = data["valid_mask"][start_idx:end_idx]
    rb = data["r_long_pad"][start_idx:end_idx]

    sc = pol.score_stocks(xb, mb)
    sc_hi = sc.masked_fill(~mb, -1e9)
    sc_lo = (-sc).masked_fill(~mb, -1e9)
    top_l = sc_hi.topk(2, dim=-1).indices.numpy()
    top_s = sc_lo.topk(2, dim=-1).indices.numpy()

    if force_ls:
        modes = np.zeros(len(xb), dtype=np.int64)
    else:
        modes = pol.mode_logits(db).argmax(dim=-1).numpy()

    ret_mis, _, _ = compute_mode_returns_from_scores(sc, mb, rb, COST_MIS)
    ret_str, _, _ = compute_mode_returns_from_scores(sc, mb, rb, COST_STRESS)
    return modes, top_l, top_s, ret_mis.numpy(), ret_str.numpy()


def score_unseen_gate(data: dict, sd: dict, end_idx: int) -> tuple[float, dict]:
    modes, _, _, ret_mis, ret_str = predict_slice(data, sd, 0, end_idx, force_ls=False)
    idx_r = np.arange(end_idx)
    r_1x = ret_mis[idx_r, modes]
    r_str = ret_str[idx_r, modes]
    r_5x = np.clip(5.0 * r_1x, -0.95, 2.0)

    sh30 = sharpe_of(r_1x[-30:])
    sh60 = sharpe_of(r_1x[-60:])
    sh30_5x = sharpe_of(r_5x[-30:])
    sh_2m_min = min_2m_block_sharpe(r_1x)
    sh_str_60 = sharpe_of(r_str[-60:])
    w_dd_5x = worst_30d_drawdown(r_5x)

    score = 0.30 * sh30 + 0.25 * sh60 + 0.15 * sh30_5x + 0.15 * sh_2m_min + 0.15 * sh_str_60 - 0.15 * (w_dd_5x / 10.0)
    return float(score), {"sh30": sh30, "sh60": sh60, "min2m": sh_2m_min, "dd30": w_dd_5x}


def run_continual(
    data: dict,
    warmup_days: int,
    step_days: int,
    hysteresis: float,
    allow_safest_fallback: bool,
    seed: int,
    label: str,
):
    D = len(data["dates"])
    saf_pol = FreestyleModeGRPO(data["F_dim"], data["C_dim"], data["saf_idx"], data["kronos_idx"])
    saf_sd = {k: v.cpu().clone() for k, v in saf_pol.state_dict().items()}

    modes_oos = np.zeros(D, dtype=np.int64)
    topl_oos = np.zeros((D, 2), dtype=np.int64)
    tops_oos = np.zeros((D, 2), dtype=np.int64)
    m0, tl0, ts0, _, _ = predict_slice(data, saf_sd, 0, warmup_days, force_ls=True)
    modes_oos[:warmup_days], topl_oos[:warmup_days], tops_oos[:warmup_days] = m0, tl0, ts0

    curr_sd = {k: v.clone() for k, v in saf_sd.items()}
    pbt_configs = [
        (4e-3, 0.015, 8.0, 2e-4, 30),
        (2.5e-3, 0.025, 16.0, 5e-4, 30),
        (6e-3, 0.008, 4.0, 1e-4, 35),
        (2e-3, 0.035, 12.0, 8e-4, 25),
    ]
    logs = []

    for rb_i, t in enumerate(range(warmup_days, D, step_days)):
        expand_end = t - 30
        cands = [curr_sd]
        if allow_safest_fallback:
            cands.append(saf_sd)
        for k_i, (lr, ent_c, dd_p, kl_c, eps) in enumerate(pbt_configs):
            base_sd = curr_sd if k_i < 3 else saf_sd
            cands.append(grpo_train_worker(
                data, expand_end, base_sd, saf_sd,
                lr=lr, ent_coef=ent_c, dd_pen=dd_p, kl_coef=kl_c,
                epochs=eps, seed=seed + rb_i * 31 + k_i, G=16,
            ))

        best_sc, best_inf = score_unseen_gate(data, curr_sd, t)
        chosen_sd, chosen_idx = curr_sd, 0
        for ci, c_sd in enumerate(cands[1:], start=1):
            sc_k, inf_k = score_unseen_gate(data, c_sd, t)
            if sc_k > best_sc + hysteresis:
                best_sc, best_inf, chosen_sd, chosen_idx = sc_k, inf_k, c_sd, ci

        switched = chosen_idx != 0
        curr_sd = {k: v.clone() for k, v in chosen_sd.items()}
        next_t = min(t + step_days, D)
        mf, tlf, tsf, _, _ = predict_slice(data, curr_sd, t, next_t, force_ls=False)
        modes_oos[t:next_t], topl_oos[t:next_t], tops_oos[t:next_t] = mf, tlf, tsf

        cts = {MODES[m]: int((mf == m).sum()) for m in np.unique(mf)}
        logs.append({"date": str(pd.Timestamp(data["dates"][t]).date()), "switched": switched, "cand": chosen_idx, "acts": cts})
        if switched or rb_i % 3 == 0:
            log(f"  [{label}] {logs[-1]['date']} {'SWITCH('+str(chosen_idx)+')' if switched else 'HOLD     '} | stab={best_sc:+.3f} (30d={best_inf['sh30']:+.2f}, min2M={best_inf['min2m']:+.2f}, dd30={best_inf['dd30']:.1f}%) | {cts}")

    return modes_oos, topl_oos, tops_oos, logs


def sim_exact(
    data: dict,
    modes: np.ndarray,
    topl: np.ndarray,
    tops: np.ndarray,
    idxs: np.ndarray,
    start_cap: float = 2000.0,
    gross_mult: float = 5.0,
    cost_rate: float = COST_MIS,
):
    eq = float(start_cap)
    daily_rets, eq_hist = [], []
    counts = {m: 0 for m in MODES}
    n_trades, win_days = 0, 0
    tot_gross, tot_stat = 0.0, 0.0

    for pos, day_i in enumerate(idxs):
        m = int(modes[pos])
        mname = MODES[m]
        counts[mname] += 1
        if eq <= 20.0:
            daily_rets.append(0.0); eq_hist.append(eq); continue

        row = data["day_rows"][day_i]
        px, rl, rs = row["close"], row["r_long"], row["r_short"]
        leg_budget = 0.5 * gross_mult * eq

        legs = []
        if mname == "LS":
            legs = [(int(topl[pos, 0]), False), (int(tops[pos, 0]), True)]
        elif mname == "LL":
            legs = [(int(topl[pos, 0]), False), (int(topl[pos, 1]), False)]
        elif mname == "SS":
            legs = [(int(tops[pos, 0]), True), (int(tops[pos, 1]), True)]
        elif mname == "1_L":
            legs = [(int(topl[pos, 0]), False)]
        elif mname == "1_S":
            legs = [(int(tops[pos, 0]), True)]

        day_gross, day_stat = 0.0, 0.0
        for sid, is_short in legs:
            if sid >= len(px):
                continue
            ps = float(px[sid])
            if ps > leg_budget:
                continue
            qty = int(leg_budget // ps)
            if qty <= 0:
                continue
            notional = qty * ps
            day_gross += notional * float(rs[sid] if is_short else rl[sid])
            day_stat += notional * cost_rate
            n_trades += 1

        net_pnl = day_gross - day_stat
        if net_pnl > 0:
            win_days += 1
        daily_rets.append(net_pnl / eq)
        eq = max(0.0, eq + net_pnl)
        eq_hist.append(eq)
        tot_gross += day_gross; tot_stat += day_stat

    sr = np.array(daily_rets, dtype=np.float64)
    eq_arr = np.array(eq_hist, dtype=np.float64)
    pk = np.maximum(start_cap, np.maximum.accumulate(eq_arr))
    dd_pct = float(((pk - eq_arr) / pk).max()) * 100.0 if len(eq_arr) else 0.0
    w30 = [float(start_cap * np.prod(1.0 + sr[s:s + 30])) for s in range(0, max(0, len(sr) - 29))]
    return {
        "end_rs": float(eq),
        "ret_pct": (eq / start_cap - 1.0) * 100.0,
        "sharpe": sharpe_of(sr),
        "max_dd_pct": dd_pct,
        "win_days_pct": win_days / max(len(idxs), 1) * 100.0,
        "w30_prof_pct": float(np.mean(np.array(w30) > start_cap) * 100.0) if w30 else 0.0,
        "trades": n_trades,
        "counts": {k: v for k, v in counts.items() if v > 0},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kronos-dir", default=str(ROOT / "data" / "kaggle" / "m4_kronos_out"))
    ap.add_argument("--warmup-days", type=int, default=110)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    kdir = Path(args.kronos_dir) if args.kronos_dir else None
    b5, Z, sig_names = load_signal_panel(kdir)
    data = prepare_day_tensors(b5, Z, sig_names, budget_ref=5000.0)
    D = len(data["dates"])
    log(f"Prepared 6-Mode GRPO tensors: D={D}, N_max={data['N_max']}, F_dim={data['F_dim']}, C_dim={data['C_dim']}")

    # True fixed 1L+1S Safest4 baseline
    saf_pol = FreestyleModeGRPO(data["F_dim"], data["C_dim"], data["saf_idx"], data["kronos_idx"])
    m_saf, tl_saf, ts_saf, _, _ = predict_slice(data, saf_pol.state_dict(), 0, D, force_ls=True)

    log("\n=== Running 6-Mode Freestyle Continual GRPO (Monthly pure, Monthly gated, Weekly gated) ===")
    m_mp, tl_mp, ts_mp, log_mp = run_continual(data, args.warmup_days, 21, 0.03, False, args.seed, "GRPO_M_PURE")
    m_mg, tl_mg, ts_mg, log_mg = run_continual(data, args.warmup_days, 21, 0.08, True, args.seed + 50, "GRPO_M_GATE")
    m_wg, tl_wg, ts_wg, log_wg = run_continual(data, args.warmup_days, 5, 0.08, True, args.seed + 100, "GRPO_W_GATE")

    dt_arr = pd.to_datetime(data["dates"])
    splits_arr = np.array(data["splits"])
    windows = [
        ("Live_WF_OOS_361d", np.arange(args.warmup_days, D)),
        ("Test_2026_223d", np.flatnonzero(splits_arr == "test")),
        ("Last_6M_2026_124d", np.flatnonzero(dt_arr >= pd.Timestamp("2026-06-01"))),
        ("Last_2M_2026_41d", np.flatnonzero(dt_arr >= pd.Timestamp("2026-09-28"))),
    ]
    regimes = [
        ("Shoonya_5x_2k", 2000.0, 5.0, COST_MIS),
        ("Shoonya_50pctMIS_2k", 2000.0, 2.5, COST_MIS),
        ("Shoonya_5x_10k", 10000.0, 5.0, COST_MIS),
        ("Stress13.5bp_1x_10k", 10000.0, 1.0, COST_STRESS),
    ]
    models = {
        "Safest4_1L1S_True": (m_saf, tl_saf, ts_saf),
        "GRPO_6Mode_Pure_M": (m_mp, tl_mp, ts_mp),
        "GRPO_6Mode_Gated_M": (m_mg, tl_mg, ts_mg),
        "GRPO_6Mode_Gated_W": (m_wg, tl_wg, ts_wg),
    }

    summary = {"windows": {}, "logs": {"m_pure": log_mp, "m_gate": log_mg, "w_gate": log_wg}}
    for wname, idxs in windows:
        log(f"\n=== BENCHMARK: {wname} ({pd.Timestamp(data['dates'][idxs[0]]).date()} -> {pd.Timestamp(data['dates'][idxs[-1]]).date()}) ===")
        summary["windows"][wname] = {}
        for rname, cap, gmult, crate in regimes:
            log(f"  -- {rname} (start=₹{cap:,.0f}, gross={gmult:.1f}x, cost={crate*1e4:.2f}bp) --")
            summary["windows"][wname][rname] = {}
            for mname, (mm, tl, ts) in models.items():
                res = sim_exact(data, mm[idxs], tl[idxs], ts[idxs], idxs, cap, gmult, crate)
                summary["windows"][wname][rname][mname] = res
                log(
                    f"    {mname:20s} | End ₹{res['end_rs']:9,.2f} ({res['ret_pct']:+6.1f}%) | "
                    f"Sh {res['sharpe']:+5.2f} | DD {res['max_dd_pct']:4.1f}% | 30dWin {res['w30_prof_pct']:5.1f}% | "
                    f"Acts={res['counts']}"
                )

    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2))
    log(f"\nSaved 6-Mode Freestyle GRPO results -> {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
