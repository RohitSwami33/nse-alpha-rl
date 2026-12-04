"""Apples-to-apples comparison of ALL RL algorithms on the ₹1,000 NSE Portfolio Benchmark.

Every algorithm uses the exact same:
  - Val 2025 training data (market-neutral target to avoid drift overfitting)
  - Test 2026 OOS evaluation (223 days, starting capital ₹1,000)
  - Portfolio allocator: half-books (max ₹500 long + ₹500 short, max ₹100/stock, k_min=10)
  - Indian intraday MIS costs (7.53bp round-trip) + mandatory EOD square-off
  - Same 12-dim state + 5 discrete actions {-1, -0.5, 0, +0.5, +1} + 2.5*tanh logit cap

Algorithms compared:
  Rules:     threshold (every-bar decile), bar5_top5, bar5_top2
  RL:        GRPO, PPO (Actor-Critic + GAE), A2C (Actor-Critic), REINFORCE, SAC, CEM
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
STATE_DIM = 12

ap = argparse.ArgumentParser()
ap.add_argument("--preds", nargs="+", default=["data/kaggle/m3_baseline_out/predictions.parquet"])
ap.add_argument("--tag", default="gbdt_compare")
ap.add_argument("--sac-path", default="data/rl_out/gbdt_mn/sac_gbdt_mn.zip")
ap.add_argument("--grpo-ckpt", default="data/rl_out/gbdt_grpo_bal/grpo_gbdt_grpo_bal.pt")
ap.add_argument("--start-capital", type=float, default=1000.0)
ap.add_argument("--k-min", type=float, default=10.0)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--train-splits", nargs="+", default=["val"],
                help="panel splits used to fit RL policies (e.g. val or train val)")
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
df = df.dropna(subset=["p1", "p4", "fwd_ret_1h"]).sort_values(["date", "bar_index", "symbol"]).reset_index(drop=True)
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
        days.append({"date": d, "obs": obs, "ret_dn": ret_dn, "ret_raw": ret_raw, "valid": valid})
    return days


train_days = build_days(df[df.split.isin(args.train_splits)])
val_days = build_days(df[df.split == "val"])
test_days = build_days(df[df.split == "test"])
log(f"days built: train({','.join(args.train_splits)})={len(train_days)} val={len(val_days)} test={len(test_days)}")


def alloc_weights(a, k_min=args.k_min):
    half_k = max(1.0, k_min / 2.0)
    a_pos = torch.clamp(a, min=0.0)
    a_neg = torch.clamp(-a, min=0.0)
    w_pos = 0.5 * a_pos / torch.clamp(a_pos.sum(dim=-1, keepdim=True), min=half_k)
    w_neg = 0.5 * a_neg / torch.clamp(a_neg.sum(dim=-1, keepdim=True), min=half_k)
    return w_pos - w_neg


class PortfolioPolicy(nn.Module):
    def __init__(self, in_dim=STATE_DIM, hid=64, n_act=N_ACTIONS, flat_bias=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, n_act),
        )
        with torch.no_grad():
            self.net[-1].bias.zero_()
            self.net[-1].bias[FLAT_IDX] = flat_bias

    def forward(self, x):
        return 2.5 * torch.tanh(self.net(x) / 2.5)


class ValueCritic(nn.Module):
    def __init__(self, in_dim=STATE_DIM, hid=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def eval_action_fn(days, act_fn):
    """act_fn(obs_t [N, 11], prev_a [N]) -> action tensor [N] in [-1, 1]."""
    r_dns, r_raws, turns, acts = [], [], [], []
    with torch.no_grad():
        for day in days:
            obs, ret_dn, ret_raw, valid = day["obs"], day["ret_dn"], day["ret_raw"], day["valid"]
            T, N, _ = obs.shape
            prev_a = torch.zeros(N, dtype=torch.float32)
            prev_w = torch.zeros(N, dtype=torch.float32)
            rd, rr, tu, ac = 0.0, 0.0, 0.0, 0.0
            for t in range(T):
                a = act_fn(obs[t], prev_a) * valid[t].float()
                w = alloc_weights(a)
                dw = (w - prev_w).abs().sum()
                rd += float((w * ret_dn[t]).sum() - COST_RATE * dw)
                rr += float((w * ret_raw[t]).sum() - COST_RATE * dw)
                tu += float(dw)
                ac += float((a != 0).sum())
                prev_a, prev_w = a, w
            cw = prev_w.abs().sum()
            rd -= float(COST_RATE * cw)
            rr -= float(COST_RATE * cw)
            tu += float(cw)
            r_dns.append(rd)
            r_raws.append(rr)
            turns.append(tu)
            acts.append(ac / T)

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
    return {
        "mkt_neutral": sm(r_dns),
        "raw": sm(r_raws),
        "avg_daily_turnover": float(np.mean(turns)),
        "avg_active_syms_per_bar": float(np.mean(acts)),
    }


def policy_act_fn(pol):
    pol.eval()
    def fn(obs_t, prev_a):
        xt = torch.cat([obs_t, prev_a.unsqueeze(-1)], dim=-1)
        return ACTIONS[pol(xt).argmax(dim=-1)]
    return fn


def simulate_rollout(pol, day, G):
    obs, ret_dn, ret_raw, valid = day["obs"], day["ret_dn"], day["ret_raw"], day["valid"]
    T, N, _ = obs.shape
    prev_a = torch.zeros((G, N), dtype=torch.float32)
    prev_w = torch.zeros((G, N), dtype=torch.float32)
    r_dn = torch.zeros(G, dtype=torch.float32)
    r_raw = torch.zeros(G, dtype=torch.float32)
    logps, act_list, stock_r_list = [], [], []
    for t in range(T):
        xt = torch.cat([obs[t].unsqueeze(0).expand(G, -1, -1), prev_a.unsqueeze(-1)], dim=-1)
        logits = pol(xt)
        probs = F.softmax(logits, dim=-1)
        idx = torch.multinomial(probs.view(-1, N_ACTIONS), 1).view(G, N)
        logps.append(F.log_softmax(logits, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1))
        act_list.append(idx)
        a = ACTIONS[idx] * valid[t].unsqueeze(0).float()
        w = alloc_weights(a)
        da = (a - prev_a).abs()
        snet = a * ret_dn[t].unsqueeze(0) - COST_RATE * da
        if t == T - 1:
            snet = snet - COST_RATE * a.abs()
        stock_r_list.append(snet)
        dw = (w - prev_w).abs().sum(dim=-1)
        r_dn = r_dn + (w * ret_dn[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * dw
        r_raw = r_raw + (w * ret_raw[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * dw
        prev_a, prev_w = a, w
    cw = COST_RATE * prev_w.abs().sum(dim=-1)
    return (r_dn - cw, r_raw - cw, torch.stack(logps, 1),
            torch.stack(act_list, 1), torch.stack(stock_r_list, 1))


def train_pg(kind):
    """Unified trainer for PPO (Actor-Critic + GAE), A2C (Actor-Critic), and REINFORCE."""
    torch.manual_seed(0)
    pol = PortfolioPolicy()
    critic = ValueCritic() if kind in ("ppo", "a2c") else None
    opt_p = torch.optim.AdamW(pol.parameters(), lr=args.lr, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4) if critic else None

    G = 4  # parallel rollouts per day (single-day samples without GRPO group norm)
    batch_days = 16
    best_sh, best_state = -9e9, None
    gamma, lam = 0.99, 0.95

    for ep in range(1, args.epochs + 1):
        pol.train()
        if critic:
            critic.train()
        perm = np.random.permutation(len(train_days))
        ent_coef = 0.005 * max(0.2, 1.0 - ep / (args.epochs + 1))

        for i in range(0, len(perm), batch_days):
            batch = [train_days[j] for j in perm[i:i + batch_days]]
            buf = []
            with torch.no_grad():
                for day in batch:
                    r_dn, r_raw, old_lp, act_idx, stock_r = simulate_rollout(pol, day, G)
                    # Blended step reward in bps (stock counterfactual + portfolio log-wealth bonus)
                    port_bp = torch.log1p(torch.clamp(torch.minimum(r_dn, r_raw), min=-0.5)) * 1e4
                    T = day["obs"].shape[0]
                    step_rew = 0.65 * (stock_r * 1e4) + 0.35 * (port_bp.view(G, 1, 1) / T)

                    obs, valid = day["obs"], day["valid"]
                    prev_a = torch.zeros((G, T, obs.shape[1]), dtype=torch.float32)
                    prev_a[:, 1:] = ACTIONS[act_idx[:, :-1]] * valid[:-1].unsqueeze(0).float()
                    xt = torch.cat([obs.unsqueeze(0).expand(G, -1, -1, -1), prev_a.unsqueeze(-1)], dim=-1)

                    if critic:
                        vals = critic(xt)  # (G, T, N)
                        adv = torch.zeros_like(step_rew)
                        gae = torch.zeros((G, obs.shape[1]), dtype=torch.float32)
                        for t in reversed(range(T)):
                            nxt_v = vals[:, t + 1] if t + 1 < T else 0.0
                            delta = step_rew[:, t] + gamma * nxt_v - vals[:, t]
                            gae = delta + gamma * lam * gae
                            adv[:, t] = gae
                        ret_tgt = adv + vals
                    else:
                        # REINFORCE: discounted return minus batch scalar baseline
                        ret_tgt = torch.zeros_like(step_rew)
                        running = torch.zeros((G, obs.shape[1]), dtype=torch.float32)
                        for t in reversed(range(T)):
                            running = step_rew[:, t] + gamma * running
                            ret_tgt[:, t] = running
                        adv = ret_tgt
                    buf.append((xt, valid, act_idx, old_lp, adv, ret_tgt))

            # Normalize advantages across the whole batch (NOT per-stock group like GRPO!)
            all_adv = torch.cat([b[4][b[1].unsqueeze(0).expand(G, -1, -1)] for b in buf])
            adv_mean, adv_std = all_adv.mean(), all_adv.std() + 1e-6

            n_inner = 2 if kind == "ppo" else 1
            for _ in range(n_inner):
                opt_p.zero_grad()
                if opt_c:
                    opt_c.zero_grad()
                p_loss_tot = torch.tensor(0.0)
                c_loss_tot = torch.tensor(0.0)
                for xt, valid, act_idx, old_lp, adv, ret_tgt in buf:
                    mask = valid.unsqueeze(0).expand(G, -1, -1)
                    logits = pol(xt)
                    logp_all = F.log_softmax(logits, dim=-1)
                    new_lp = logp_all.gather(-1, act_idx.unsqueeze(-1)).squeeze(-1)
                    norm_adv = (adv - adv_mean) / adv_std

                    if kind == "ppo":
                        ratio = torch.exp(torch.clamp(new_lp - old_lp, -4.0, 4.0))
                        s1 = ratio * norm_adv
                        s2 = torch.clamp(ratio, 0.8, 1.2) * norm_adv
                        surr = -torch.minimum(s1, s2)[mask].mean()
                    else:
                        surr = -(new_lp * norm_adv)[mask].mean()

                    probs = F.softmax(logits, dim=-1)
                    ent = -(probs * logp_all).sum(dim=-1)[mask].mean()
                    p_loss_tot = p_loss_tot + (surr - ent_coef * ent) / len(buf)
                    if critic:
                        v_pred = critic(xt)
                        c_loss_tot = c_loss_tot + F.mse_loss(v_pred[mask], ret_tgt[mask]) / len(buf)

                p_loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt_p.step()
                if critic:
                    c_loss_tot.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_c.step()

        ev = eval_action_fn(val_days, policy_act_fn(pol))
        sc = min(ev["mkt_neutral"]["sharpe"], ev["raw"]["sharpe"])
        if ep in (1, 5, 10, 15, 20, args.epochs):
            log(f"  {kind:9s} ep {ep:2d}: val mn ₹{ev['mkt_neutral']['final_rs']:.2f} (Sh {ev['mkt_neutral']['sharpe']:+.2f}) | "
                f"raw ₹{ev['raw']['final_rs']:.2f} (Sh {ev['raw']['sharpe']:+.2f}) | act/bar={ev['avg_active_syms_per_bar']:.1f}")
        if sc > best_sh and ev["avg_active_syms_per_bar"] >= 1.0:
            best_sh = sc
            best_state = {k: v.clone() for k, v in pol.state_dict().items()}

    if best_state is not None:
        pol.load_state_dict(best_state)
    torch.save(pol.state_dict(), OUT / f"{kind}.pt")
    return pol


def train_cem(gens=20, pop=36, elite=8, n_days=80):
    """Evolutionary search on PortfolioPolicy directly maximizing min(mn, raw) Val Sharpe."""
    torch.manual_seed(0)
    pol = PortfolioPolicy()
    shapes = [(k, v.shape, v.numel()) for k, v in pol.state_dict().items()]
    dim = sum(x[2] for x in shapes)
    mu = torch.cat([v.flatten() for v in pol.state_dict().values()])
    sd = torch.ones(dim) * 0.25
    rng = np.random.default_rng(0)

    def set_vec(p, vec):
        st, off = {}, 0
        for k, sh, num in shapes:
            st[k] = vec[off:off + num].view(sh)
            off += num
        p.load_state_dict(st)

    best_sh, best_vec = -9e9, mu.clone()
    for g in range(1, gens + 1):
        sub_idx = sorted(rng.choice(len(train_days), min(n_days, len(train_days)), replace=False))
        sub_days = [train_days[j] for j in sub_idx]
        cands = mu.unsqueeze(0) + torch.randn(pop, dim) * sd.unsqueeze(0)
        fits = []
        for c in cands:
            set_vec(pol, c)
            ev = eval_action_fn(sub_days, policy_act_fn(pol))
            if ev["avg_active_syms_per_bar"] < 1.0:
                fits.append(-10.0)
            else:
                fits.append(min(ev["mkt_neutral"]["sharpe"], ev["raw"]["sharpe"]))
        top = np.argsort(fits)[-elite:]
        elites = cands[top]
        mu = elites.mean(dim=0)
        sd = elites.std(dim=0) * 0.75 + 0.02
        if max(fits) > best_sh:
            best_sh = max(fits)
            best_vec = cands[top[-1]].clone()
        if g in (1, 5, 10, 15, gens):
            log(f"  cem       gen {g:2d}: elite min-Sharpe {max(fits):+.2f}")
    set_vec(pol, best_vec)
    torch.save(pol.state_dict(), OUT / "cem.pt")
    return pol


def train_dpo(beta=0.2, G=8, batch_days=16):
    """Iterative Direct Preference Optimization on winner-vs-loser (stock, bar) action pairs."""
    torch.manual_seed(0)
    pol = PortfolioPolicy()
    ref = PortfolioPolicy()
    ref.load_state_dict(pol.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(pol.parameters(), lr=args.lr, weight_decay=1e-4)
    best_sh, best_state = -9e9, None

    for ep in range(1, args.epochs + 1):
        pol.train()
        perm = np.random.permutation(len(train_days))
        for i in range(0, len(perm), batch_days):
            batch = [train_days[j] for j in perm[i:i + batch_days]]
            pairs = []
            with torch.no_grad():
                for day in batch:
                    r_dn, r_raw, _, act_idx, stock_r = simulate_rollout(pol, day, G)
                    port_bp = torch.log1p(torch.clamp(torch.minimum(r_dn, r_raw), min=-0.5)) * 1e4
                    T, N, _ = day["obs"].shape
                    rew = 0.65 * (stock_r * 1e4) + 0.35 * (port_bp.view(G, 1, 1) / T)
                    w_g = rew.argmax(dim=0)  # (T, N)
                    l_g = rew.argmin(dim=0)  # (T, N)
                    margin = rew.gather(0, w_g.unsqueeze(0)).squeeze(0) - rew.gather(0, l_g.unsqueeze(0)).squeeze(0)
                    varied = day["valid"] & (margin > 1.0)
                    if not varied.any():
                        continue
                    prev_a = torch.zeros((G, T, N), dtype=torch.float32)
                    prev_a[:, 1:] = ACTIONS[act_idx[:, :-1]] * day["valid"][:-1].unsqueeze(0).float()
                    obs_e = day["obs"]
                    pa_w = prev_a.gather(0, w_g.unsqueeze(0)).squeeze(0)
                    pa_l = prev_a.gather(0, l_g.unsqueeze(0)).squeeze(0)
                    xt_w = torch.cat([obs_e, pa_w.unsqueeze(-1)], dim=-1)[varied]
                    xt_l = torch.cat([obs_e, pa_l.unsqueeze(-1)], dim=-1)[varied]
                    aw = act_idx.gather(0, w_g.unsqueeze(0)).squeeze(0)[varied]
                    al = act_idx.gather(0, l_g.unsqueeze(0)).squeeze(0)[varied]
                    pairs.append((xt_w, xt_l, aw, al))
            if not pairs:
                continue
            xt_w = torch.cat([p[0] for p in pairs])
            xt_l = torch.cat([p[1] for p in pairs])
            aw = torch.cat([p[2] for p in pairs])
            al = torch.cat([p[3] for p in pairs])
            opt.zero_grad()
            lp_w = F.log_softmax(pol(xt_w), dim=-1).gather(-1, aw.unsqueeze(-1)).squeeze(-1)
            lp_l = F.log_softmax(pol(xt_l), dim=-1).gather(-1, al.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                rlp_w = F.log_softmax(ref(xt_w), dim=-1).gather(-1, aw.unsqueeze(-1)).squeeze(-1)
                rlp_l = F.log_softmax(ref(xt_l), dim=-1).gather(-1, al.unsqueeze(-1)).squeeze(-1)
            logits_dpo = beta * ((lp_w - rlp_w) - (lp_l - rlp_l))
            loss = -F.logsigmoid(logits_dpo).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()

        ev = eval_action_fn(val_days, policy_act_fn(pol))
        sc = min(ev["mkt_neutral"]["sharpe"], ev["raw"]["sharpe"])
        if ep in (1, 5, 10, 15, 20, args.epochs):
            log(f"  dpo       ep {ep:2d}: val mn ₹{ev['mkt_neutral']['final_rs']:.2f} (Sh {ev['mkt_neutral']['sharpe']:+.2f}) | "
                f"raw ₹{ev['raw']['final_rs']:.2f} (Sh {ev['raw']['sharpe']:+.2f}) | act/bar={ev['avg_active_syms_per_bar']:.1f}")
        if sc > best_sh and ev["avg_active_syms_per_bar"] >= 1.0:
            best_sh = sc
            best_state = {k: v.clone() for k, v in pol.state_dict().items()}

    if best_state is not None:
        pol.load_state_dict(best_state)
    torch.save(pol.state_dict(), OUT / "dpo.pt")
    return pol


results = {}

# 1. Rules
log("--- Evaluating Rule Baselines ---")
results["threshold"] = {
    "val": eval_action_fn(val_days, lambda obs_t, pa: torch.where(obs_t[:, 2] >= 0.8, 1.0, torch.where(obs_t[:, 2] <= -0.8, -1.0, 0.0))),
    "test": eval_action_fn(test_days, lambda obs_t, pa: torch.where(obs_t[:, 2] >= 0.8, 1.0, torch.where(obs_t[:, 2] <= -0.8, -1.0, 0.0))),
}
for q, nm in ((0.05, "bar5_top5"), (0.02, "bar5_top2")):
    thr = 2.0 * (1.0 - q) - 1.0
    fn = lambda obs_t, pa, thr=thr: torch.where((obs_t[:, 5] > 0.5) & (obs_t[:, 2] >= thr), 1.0,
         torch.where((obs_t[:, 5] > 0.5) & (obs_t[:, 2] <= -thr), -1.0, 0.0))
    results[nm] = {"val": eval_action_fn(val_days, fn), "test": eval_action_fn(test_days, fn)}

# 2. GRPO (load checkpoint if provided)
if Path(args.grpo_ckpt).exists():
    log(f"--- Loading GRPO from {args.grpo_ckpt} ---")
    grpo_pol = PortfolioPolicy()
    grpo_pol.load_state_dict(torch.load(args.grpo_ckpt, weights_only=True))
    results["grpo"] = {"val": eval_action_fn(val_days, policy_act_fn(grpo_pol)),
                       "test": eval_action_fn(test_days, policy_act_fn(grpo_pol))}

# 3. SAC (load SB3 model if provided, adapt 12-dim -> 13-dim SB3 obs)
if Path(args.sac_path).exists():
    log(f"--- Evaluating SAC from {args.sac_path} ---")
    from stable_baselines3 import SAC
    sac_m = SAC.load(args.sac_path)
    def sac_fn(obs_t, pa):
        # SB3 gbdt_mn obs had 13 dims: 11 static + pos + tanh(realised*100)
        x = torch.cat([obs_t, pa.unsqueeze(-1), torch.zeros((obs_t.shape[0], 1))], dim=-1).numpy()
        a, _ = sac_m.predict(x, deterministic=True)
        raw = np.clip(a[:, 0], -1.0, 1.0)
        tgt = np.where(np.abs(raw) < 0.33, 0.0, np.sign(raw) * (np.abs(raw) - 0.33) / 0.67)
        return torch.from_numpy(tgt.astype(np.float32))
    results["sac"] = {"val": eval_action_fn(val_days, sac_fn), "test": eval_action_fn(test_days, sac_fn)}

# 4. DPO, PPO, A2C, REINFORCE, CEM on the exact same ₹1,000 portfolio setup
log("--- Training DPO ---")
dpo_pol = train_dpo()
results["dpo"] = {"val": eval_action_fn(val_days, policy_act_fn(dpo_pol)),
                  "test": eval_action_fn(test_days, policy_act_fn(dpo_pol))}

for kind in ("ppo", "a2c", "reinforce"):
    log(f"--- Training {kind.upper()} ---")
    pol = train_pg(kind)
    results[kind] = {"val": eval_action_fn(val_days, policy_act_fn(pol)),
                     "test": eval_action_fn(test_days, policy_act_fn(pol))}

log("--- Training CEM ---")
cem_pol = train_cem()
results["cem"] = {"val": eval_action_fn(val_days, policy_act_fn(cem_pol)),
                  "test": eval_action_fn(test_days, policy_act_fn(cem_pol))}

(OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))

log("\n=== TEST 2026 (223 DAYS, START ₹1,000) — ALL METHODS ===")
for nm, r in results.items():
    t = r["test"]
    mn, rw = t["mkt_neutral"], t["raw"]
    log(f"{nm:10s} | mkt-neu ₹{mn['final_rs']:7.2f} ({mn['cum_pct']:+6.2f}%, Sh {mn['sharpe']:+5.2f}, DD {mn['max_dd_pct']:5.2f}%) | "
        f"raw ₹{rw['final_rs']:7.2f} ({rw['cum_pct']:+6.2f}%, Sh {rw['sharpe']:+5.2f}, DD {rw['max_dd_pct']:5.2f}%) | "
        f"act/bar={t['avg_active_syms_per_bar']:5.1f} turn={t['avg_daily_turnover']:.2f}")
