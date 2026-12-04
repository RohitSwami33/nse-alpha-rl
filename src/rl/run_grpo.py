"""M5 GRPO Wealth-Compounding Portfolio Policy (₹1,000 starting capital).

Trains a cross-sectional portfolio policy on whole trading days using
Group Relative Policy Optimization (GRPO) with exact per-(stock, bar) +
portfolio-level wealth credit assignment:

  - Start with ₹1,000 capital.
  - On each trading day d, sample G=16 portfolio trajectories across all ~500
    stocks and all tradable intraday bars (bar 0..5).
  - Portfolio weights normalize active positions:
      w_{i,t} = a_{i,t} / max(sum_j |a_{j,t}|, K_min)
    capping total gross leverage at 1.0x ₹1,000 and max single-stock weight
    at 1 / K_min (10% = ₹100).
  - Charge realistic Indian intraday MIS costs (7.53bp round-trip = 3.766bp
    per unit |Δw|) including mandatory square-off at market close.
  - Group-relative advantage per (stock, bar) across G rollouts on the SAME
    day's returns combines:
      1) exact stock-level counterfactual net return (zero 1/3000 credit dilution)
      2) portfolio-level daily log-wealth growth log(1 + R_d) (rewards sparsity
         and concentrating ₹1,000 into the highest-conviction names).

Fit strictly on Val 2025 (market-neutral fwd_ret_1h_dn); evaluated once on
Test 2026 starting from ₹1,000 on both raw and market-neutral returns.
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

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
ROUND_TRIP_PCT = (0.003 + 0.025 + 2 * 0.003 + 2 * 0.0001
                  + 0.18 * (2 * 0.003 + 2 * 0.0001) + 2 * 0.02)
COST_RATE = ROUND_TRIP_PCT / 100.0 / 2.0
BARS_PER_DAY = 7
ACTIONS = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
FLAT_IDX = 2
N_ACTIONS = len(ACTIONS)
STATE_DIM = 12  # 11 static + prev_action

ap = argparse.ArgumentParser()
ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--start-capital", type=float, default=1000.0)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--group-size", type=int, default=16)
ap.add_argument("--batch-days", type=int, default=16)
ap.add_argument("--k-min", type=float, default=10.0)
ap.add_argument("--port-blend", type=float, default=0.35,
                help="blend weight on portfolio log-wealth vs per-stock counterfactual net bp")
ap.add_argument("--lr", type=float, default=1.5e-3)
ap.add_argument("--ent-coef", type=float, default=0.003)
ap.add_argument("--clip-eps", type=float, default=0.2)
ap.add_argument("--train-splits", nargs="+", default=["val"],
                help="panel splits used to train GRPO (e.g. val or train val)")
args = ap.parse_args()

OUT = ROOT / "data" / "rl_out" / args.tag
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
np.random.seed(0)

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


def load_preds(specs):
    files = []
    for s in specs:
        p = Path(s)
        if p.is_dir():
            for name in ("predictions_val.parquet", "predictions_test.parquet", "predictions.parquet"):
                if (p / name).exists():
                    files.append(p / name)
        else:
            files.append(p)
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "run" in raw.columns and raw["run"].nunique() > 1:
        raw = raw[raw["run"] == "C"]
    if {"pred_1h", "pred_4h"}.issubset(raw.columns):
        pv = raw[["symbol", "time", "pred_1h", "pred_4h"]].rename(
            columns={"pred_1h": "p1", "pred_4h": "p4"})
    else:
        pv = (raw.pivot_table(index=["symbol", "time"], columns="target", values="pred")
              .reset_index().rename(columns={"fwd_ret_1h": "p1", "fwd_ret_4h": "p4"}))
    pv["time"] = pd.to_datetime(pv["time"])
    return pv.drop_duplicates(["symbol", "time"])


panel = pd.read_parquet(
    PANEL, columns=["symbol", "time", "date", "bar_index", "split",
                    "fwd_ret_1h", "rvol_1d", "vol_ratio_5d", "mkt_has_news"])
panel["time"] = pd.to_datetime(panel["time"])
pv = load_preds(args.preds)
df = panel.merge(pv, on=["symbol", "time"], how="inner")
df = df.dropna(subset=["p1", "p4", "fwd_ret_1h"]).sort_values(["date", "bar_index", "symbol"])
df = df.reset_index(drop=True)
df["date"] = pd.to_datetime(df["date"]).dt.normalize()
df["fwd_dn"] = df["fwd_ret_1h"] - df.groupby(["date", "bar_index"])["fwd_ret_1h"].transform("mean")
df["p1_rank"] = df.groupby(["date", "bar_index"])["p1"].rank(pct=True)
df["p4_rank"] = df.groupby(["date", "bar_index"])["p4"].rank(pct=True)

p1_sc = np.tanh(df["p1"].to_numpy(np.float32) * 500.0)
p4_sc = np.tanh(df["p4"].to_numpy(np.float32) * 250.0)
rk1_c = 2.0 * df["p1_rank"].to_numpy(np.float32) - 1.0
rk4_c = 2.0 * df["p4_rank"].to_numpy(np.float32) - 1.0
is_b5 = (df["bar_index"].to_numpy() == BARS_PER_DAY - 2).astype(np.float32)
sobs_all = np.nan_to_num(np.column_stack([
    p1_sc, p4_sc, rk1_c, rk4_c,
    (BARS_PER_DAY - 1 - df["bar_index"].to_numpy(np.float32)) / BARS_PER_DAY,
    is_b5, is_b5 * rk1_c, is_b5 * p1_sc,
    np.clip(df["rvol_1d"].to_numpy(np.float32) * 100.0, 0.0, 5.0),
    np.tanh(df["vol_ratio_5d"].to_numpy(np.float32) - 1.0),
    df["mkt_has_news"].to_numpy(np.float32),
]), 0.0).astype(np.float32).copy()
df["_row"] = np.arange(len(df))


def build_days(sub):
    days = []
    for d, gd in sub.groupby("date", sort=True):
        max_b = int(gd["bar_index"].max())
        gd = gd[gd["bar_index"] < max_b]
        if gd.empty:
            continue
        syms = sorted(gd["symbol"].unique())
        s2i = {s: i for i, s in enumerate(syms)}
        bars_present = sorted(gd["bar_index"].unique())
        T, N = len(bars_present), len(syms)
        b2t = {b: t for t, b in enumerate(bars_present)}
        obs = torch.zeros((T, N, 11), dtype=torch.float32)
        ret_dn = torch.zeros((T, N), dtype=torch.float32)
        ret_raw = torch.zeros((T, N), dtype=torch.float32)
        valid = torch.zeros((T, N), dtype=torch.bool)
        ti = gd["bar_index"].map(b2t).to_numpy()
        si = gd["symbol"].map(s2i).to_numpy()
        rows = gd["_row"].to_numpy()
        obs[ti, si] = torch.tensor(sobs_all[rows], dtype=torch.float32)
        ret_dn[ti, si] = torch.tensor(gd["fwd_dn"].to_numpy(np.float32), dtype=torch.float32)
        ret_raw[ti, si] = torch.tensor(gd["fwd_ret_1h"].to_numpy(np.float32), dtype=torch.float32)
        valid[ti, si] = True
        days.append({"date": d, "obs": obs, "ret_dn": ret_dn,
                     "ret_raw": ret_raw, "valid": valid})
    return days


train_days = build_days(df[df.split.isin(args.train_splits)])
val_days = build_days(df[df.split == "val"])
test_days = build_days(df[df.split == "test"])
log(f"days built: train({','.join(args.train_splits)})={len(train_days)} val={len(val_days)} test={len(test_days)}")


class PortfolioPolicy(nn.Module):
    def __init__(self, in_dim=STATE_DIM, hid=64, n_act=N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, n_act),
        )
        with torch.no_grad():
            self.net[-1].bias.zero_()
            self.net[-1].bias[FLAT_IDX] = 0.5

    def forward(self, x):
        # Smooth logit cap keeps every action explorable (min prob ~0.5%) without off-policy mismatch
        return 2.5 * torch.tanh(self.net(x) / 2.5)


def alloc_weights(a, k_min):
    """Split ₹1,000 into ₹500 long + ₹500 short half-books."""
    half_k = max(1.0, k_min / 2.0)
    a_pos = torch.clamp(a, min=0.0)
    a_neg = torch.clamp(-a, min=0.0)
    w_pos = 0.5 * a_pos / torch.clamp(a_pos.sum(dim=-1, keepdim=True), min=half_k)
    w_neg = 0.5 * a_neg / torch.clamp(a_neg.sum(dim=-1, keepdim=True), min=half_k)
    return w_pos - w_neg


def simulate_day(policy, day, G, deterministic=False):
    obs, ret_dn, ret_raw, valid = day["obs"], day["ret_dn"], day["ret_raw"], day["valid"]
    T, N, _ = obs.shape
    prev_a = torch.zeros((G, N), dtype=torch.float32)
    prev_w = torch.zeros((G, N), dtype=torch.float32)
    r_dn = torch.zeros(G, dtype=torch.float32)
    r_raw = torch.zeros(G, dtype=torch.float32)
    turn_tot = torch.zeros(G, dtype=torch.float32)
    active_tot = torch.zeros(G, dtype=torch.float32)
    logps, act_list, stock_r_list = [], [], []

    for t in range(T):
        xt = torch.cat([obs[t].unsqueeze(0).expand(G, -1, -1), prev_a.unsqueeze(-1)], dim=-1)
        logits = policy(xt)
        if deterministic:
            idx = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits, dim=-1)
            idx = torch.multinomial(probs.view(-1, N_ACTIONS), 1).view(G, N)
            lp = F.log_softmax(logits, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            logps.append(lp)
        act_list.append(idx)

        a = ACTIONS[idx] * valid[t].unsqueeze(0).float()
        w = alloc_weights(a, args.k_min)  # (G, N), sum|w| <= 1.0, ~dollar-neutral

        # Stock-level net return (per-unit action scale so sparse vs crowded stay comparable)
        da = (a - prev_a).abs()
        stock_net = a * ret_dn[t].unsqueeze(0) - COST_RATE * da
        if t == T - 1:
            stock_net = stock_net - COST_RATE * a.abs()
        stock_r_list.append(stock_net)

        d_turn = (w - prev_w).abs().sum(dim=-1)
        r_dn = r_dn + (w * ret_dn[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * d_turn
        r_raw = r_raw + (w * ret_raw[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * d_turn
        turn_tot = turn_tot + d_turn
        active_tot = active_tot + (a != 0).float().sum(dim=-1)
        prev_a = a
        prev_w = w

    close_cost = COST_RATE * prev_w.abs().sum(dim=-1)
    r_dn = r_dn - close_cost
    r_raw = r_raw - close_cost
    turn_tot = turn_tot + prev_w.abs().sum(dim=-1)
    return (r_dn, r_raw,
            torch.stack(logps, dim=1) if not deterministic else None,
            torch.stack(act_list, dim=1),
            torch.stack(stock_r_list, dim=1),
            turn_tot, active_tot / T)


def eval_days(policy, days):
    policy.eval()
    r_dns, r_raws, turns, acts, dates = [], [], [], [], []
    with torch.no_grad():
        for day in days:
            rd, rr, _, _, _, tu, ac = simulate_day(policy, day, G=1, deterministic=True)
            r_dns.append(float(rd[0]))
            r_raws.append(float(rr[0]))
            turns.append(float(tu[0]))
            acts.append(float(ac[0]))
            dates.append(day["date"])
    s_dn = pd.Series(r_dns, index=dates)
    s_raw = pd.Series(r_raws, index=dates)

    def summarize(s):
        eq = args.start_capital * (1.0 + s).cumprod()
        dd = float((1.0 - eq / eq.cummax()).max())
        sh = float(s.mean() / (s.std() + 1e-12) * np.sqrt(252))
        return {
            "final_rs": float(eq.iloc[-1]),
            "cum_pct": float((eq.iloc[-1] / args.start_capital - 1.0) * 100.0),
            "mean_bp_day": float(s.mean() * 1e4),
            "sharpe": sh,
            "win_days_pct": float((s > 0).mean() * 100.0),
            "max_dd_pct": dd * 100.0,
        }

    return {
        "mkt_neutral": summarize(s_dn),
        "raw": summarize(s_raw),
        "avg_daily_turnover": float(np.mean(turns)),
        "avg_active_syms_per_bar": float(np.mean(acts)),
        "days": len(days),
    }


def eval_bar5_rule(days, top_pct=0.05):
    r_dns, r_raws = [], []
    for day in days:
        obs, ret_dn, ret_raw, valid = day["obs"], day["ret_dn"], day["ret_raw"], day["valid"]
        rk = (obs[:, :, 2] + 1.0) / 2.0
        is_b5 = obs[:, :, 5] > 0.5
        a = torch.where(is_b5 & valid & (rk >= 1.0 - top_pct), 1.0,
            torch.where(is_b5 & valid & (rk <= top_pct), -1.0, 0.0))
        w = alloc_weights(a, args.k_min)
        cost = 2.0 * COST_RATE * w.abs().sum()
        r_dns.append(float((w * ret_dn).sum() - cost))
        r_raws.append(float((w * ret_raw).sum() - cost))

    def sm(vals):
        s = pd.Series(vals)
        eq = args.start_capital * (1.0 + s).cumprod()
        dd = float((1.0 - eq / eq.cummax()).max())
        return {
            "final_rs": float(eq.iloc[-1]),
            "cum_pct": float((eq.iloc[-1] / args.start_capital - 1.0) * 100.0),
            "mean_bp_day": float(s.mean() * 1e4),
            "sharpe": float(s.mean() / (s.std() + 1e-12) * np.sqrt(252)),
            "win_days_pct": float((s > 0).mean() * 100.0),
            "max_dd_pct": dd * 100.0,
        }
    return {"mkt_neutral": sm(r_dns), "raw": sm(r_raws)}


policy = PortfolioPolicy()
opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

log(f"Starting ₹{args.start_capital:.0f} GRPO training ({args.epochs} epochs, G={args.group_size}, k_min={args.k_min})")
best_val_sh, best_state = -9e9, None
history = []

for ep in range(1, args.epochs + 1):
    policy.train()
    perm = np.random.permutation(len(train_days))
    ep_losses = []
    ent_coef = args.ent_coef * max(0.1, 1.0 - ep / (args.epochs + 1))
    for i in range(0, len(perm), args.batch_days):
        batch = [train_days[j] for j in perm[i:i + args.batch_days]]
        rollouts = []
        with torch.no_grad():
            for day in batch:
                r_dn, r_raw, old_lp, act_idx, stock_r, _, _ = simulate_day(
                    policy, day, G=args.group_size, deterministic=False)
                # Portfolio-level log-wealth advantage penalizes unhedged market drift via min(dn, raw)
                j_port = torch.log1p(torch.clamp(torch.minimum(r_dn, r_raw), min=-0.5)) * 1e4
                adv_port = (j_port - j_port.mean()) / (j_port.std() + 1e-6)  # (G,)
                # Stock-level counterfactual advantage across G rollouts at each (t, i)
                sr_bp = stock_r * 1e4
                sr_std = sr_bp.std(dim=0, keepdim=True)
                adv_stock = (sr_bp - sr_bp.mean(dim=0, keepdim=True)) / (sr_std + 1e-6)
                adv = args.port_blend * adv_port.view(-1, 1, 1) + (1.0 - args.port_blend) * adv_stock
                rollouts.append((day, act_idx, old_lp, adv, (sr_std > 1e-4)))

        for _ in range(2):
            opt.zero_grad()
            loss_sum = torch.tensor(0.0)
            for day, act_idx, old_lp, adv, sr_varied in rollouts:
                obs, valid = day["obs"], day["valid"]
                T, N, _ = obs.shape
                G = args.group_size
                prev_a = torch.zeros((G, T, N), dtype=torch.float32)
                prev_a[:, 1:] = ACTIONS[act_idx[:, :-1]] * valid[:-1].unsqueeze(0).float()
                xt = torch.cat([obs.unsqueeze(0).expand(G, -1, -1, -1), prev_a.unsqueeze(-1)], dim=-1)
                logits = policy(xt)
                logp_all = F.log_softmax(logits, dim=-1)
                new_lp = logp_all.gather(-1, act_idx.unsqueeze(-1)).squeeze(-1)

                mask = valid.unsqueeze(0).expand(G, -1, -1)
                varied = mask & sr_varied
                ratio = torch.exp(torch.clamp(new_lp - old_lp, -4.0, 4.0))
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                surr = -torch.minimum(s1, s2)[varied].mean() if varied.any() else torch.tensor(0.0)

                probs = F.softmax(logits, dim=-1)
                ent = -(probs * logp_all).sum(dim=-1)[mask].mean()
                loss_sum = loss_sum + (surr - ent_coef * ent) / len(rollouts)
            loss_sum.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss_sum.detach()))

    ev = eval_days(policy, val_days)
    v_mn = ev["mkt_neutral"]
    history.append({"epoch": ep, "loss": float(np.mean(ep_losses)),
                    "val_rs": v_mn["final_rs"], "val_sharpe": v_mn["sharpe"],
                    "val_turn": ev["avg_daily_turnover"], "val_act_bar": ev["avg_active_syms_per_bar"]})
    log(f"ep {ep:2d}: val ₹{v_mn['final_rs']:.2f} ({v_mn['cum_pct']:+.2f}%, Sh {v_mn['sharpe']:+.2f}, "
        f"DD {v_mn['max_dd_pct']:.2f}%) | raw ₹{ev['raw']['final_rs']:.2f} (Sh {ev['raw']['sharpe']:+.2f}) | "
        f"act/bar={ev['avg_active_syms_per_bar']:.1f} turn={ev['avg_daily_turnover']:.2f}")
    score = min(v_mn["sharpe"], ev["raw"]["sharpe"])
    if score > best_val_sh and ev["avg_active_syms_per_bar"] >= 1.0:
        best_val_sh = score
        best_state = {k: v.clone() for k, v in policy.state_dict().items()}

if best_state is not None:
    policy.load_state_dict(best_state)
    torch.save(best_state, OUT / f"grpo_{args.tag}.pt")

res = {
    "tag": args.tag,
    "start_capital": args.start_capital,
    "k_min": args.k_min,
    "grpo": {"val": eval_days(policy, val_days), "test": eval_days(policy, test_days)},
    "bar5_top5_portfolio": {"val": eval_bar5_rule(val_days, 0.05), "test": eval_bar5_rule(test_days, 0.05)},
    "bar5_top2_portfolio": {"val": eval_bar5_rule(val_days, 0.02), "test": eval_bar5_rule(test_days, 0.02)},
    "history": history,
}
(OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))

gt = res["grpo"]["test"]
b5 = res["bar5_top5_portfolio"]["test"]
b2 = res["bar5_top2_portfolio"]["test"]
log("=== FINAL TEST 2026 (Starting ₹1,000, 223 days) ===")
log(f"GRPO       : raw ₹{gt['raw']['final_rs']:.2f} ({gt['raw']['cum_pct']:+.2f}%, Sh {gt['raw']['sharpe']:+.2f}, DD {gt['raw']['max_dd_pct']:.2f}%) | "
    f"mkt-neu ₹{gt['mkt_neutral']['final_rs']:.2f} ({gt['mkt_neutral']['cum_pct']:+.2f}%, Sh {gt['mkt_neutral']['sharpe']:+.2f})")
log(f"bar5_top5  : raw ₹{b5['raw']['final_rs']:.2f} ({b5['raw']['cum_pct']:+.2f}%, Sh {b5['raw']['sharpe']:+.2f}, DD {b5['raw']['max_dd_pct']:.2f}%) | "
    f"mkt-neu ₹{b5['mkt_neutral']['final_rs']:.2f} ({b5['mkt_neutral']['cum_pct']:+.2f}%, Sh {b5['mkt_neutral']['sharpe']:+.2f})")
log(f"bar5_top2  : raw ₹{b2['raw']['final_rs']:.2f} ({b2['raw']['cum_pct']:+.2f}%, Sh {b2['raw']['sharpe']:+.2f}, DD {b2['raw']['max_dd_pct']:.2f}%) | "
    f"mkt-neu ₹{b2['mkt_neutral']['final_rs']:.2f} ({b2['mkt_neutral']['cum_pct']:+.2f}%, Sh {b2['mkt_neutral']['sharpe']:+.2f})")
