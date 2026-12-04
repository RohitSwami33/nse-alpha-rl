"""Permutations & Combinations of RL Methods on the ₹1,000 NSE Portfolio Benchmark.

Tests:
  1. Two-stage sequential hybrids (Method A -> Method B):
       - DPO -> GRPO, GRPO -> DPO, GRPO -> CEM, DPO -> CEM, PPO -> GRPO
  2. Multi-policy action/weight ensembles across all subsets of trained RL policies
     (GBDT 1yr + GBDT 5yr + M4 Transformer Config 1):
       - Equal-weight portfolio blends over all subsets of size 1..4
       - Consensus gating (trade only when >= k policies agree on sign)
  3. Selection strictly on Val 2025 min(mkt-neutral Sharpe, raw Sharpe);
     evaluated once on Test 2026 (223 days, starting capital ₹1,000).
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
ap.add_argument("--tag", default="combo_search")
ap.add_argument("--start-capital", type=float, default=1000.0)
ap.add_argument("--k-min", type=float, default=10.0)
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
        elif p.exists():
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


def build_feature_days(pred_specs, splits=("val", "test")):
    pv = load_preds(pred_specs)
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

    out = {}
    for sp in splits:
        sub = df[df.split == sp]
        days = {}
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
            days[d] = {"date": d, "syms": syms, "bars": bars_present,
                       "obs": obs, "ret_dn": ret_dn, "ret_raw": ret_raw, "valid": valid}
        out[sp] = days
    return out


def alloc_weights(a, k_min=args.k_min):
    half_k = max(1.0, k_min / 2.0)
    a_pos = torch.clamp(a, min=0.0)
    a_neg = torch.clamp(-a, min=0.0)
    w_pos = 0.5 * a_pos / torch.clamp(a_pos.sum(dim=-1, keepdim=True), min=half_k)
    w_neg = 0.5 * a_neg / torch.clamp(a_neg.sum(dim=-1, keepdim=True), min=half_k)
    return w_pos - w_neg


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
        return 2.5 * torch.tanh(self.net(x) / 2.5)


def extract_day_weights(days_dict, act_fn):
    """Run deterministic policy on each day -> dict[date -> (T, N_syms, w_tensor, ret_dn, ret_raw, syms)]."""
    w_map = {}
    with torch.no_grad():
        for d, day in sorted(days_dict.items()):
            obs, valid = day["obs"], day["valid"]
            T, N, _ = obs.shape
            prev_a = torch.zeros(N, dtype=torch.float32)
            ws = torch.zeros((T, N), dtype=torch.float32)
            acts = torch.zeros((T, N), dtype=torch.float32)
            for t in range(T):
                a = act_fn(obs[t], prev_a) * valid[t].float()
                ws[t] = alloc_weights(a)
                acts[t] = a
                prev_a = a
            w_map[d] = (ws, acts, day["ret_dn"], day["ret_raw"], day["syms"], day["bars"])
    return w_map


def eval_weight_series(dates, weight_fn):
    """Evaluate any daily weight tensor [T, N] against ret_dn & ret_raw with full EOD cost."""
    r_dns, r_raws, turns, acts = [], [], [], []
    for d in dates:
        w, a, rdn, rraw = weight_fn(d)
        T = w.shape[0]
        prev_w = torch.zeros_like(w[0])
        rd, rr, tu, ac = 0.0, 0.0, 0.0, 0.0
        for t in range(T):
            dw = (w[t] - prev_w).abs().sum()
            rd += float((w[t] * rdn[t]).sum() - COST_RATE * dw)
            rr += float((w[t] * rraw[t]).sum() - COST_RATE * dw)
            tu += float(dw)
            ac += float((a[t] != 0).sum())
            prev_w = w[t]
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


def sac_act_fn(sac_m):
    def fn(obs_t, pa):
        x = torch.cat([obs_t, pa.unsqueeze(-1), torch.zeros((obs_t.shape[0], 1))], dim=-1).numpy()
        a, _ = sac_m.predict(x, deterministic=True)
        raw = np.clip(a[:, 0], -1.0, 1.0)
        tgt = np.where(np.abs(raw) < 0.33, 0.0, np.sign(raw) * (np.abs(raw) - 0.33) / 0.67)
        return torch.from_numpy(tgt.astype(np.float32))
    return fn


# ---------------- Stage 1: Two-Stage Hybrid Trainers ----------------
def run_grpo_steps(pol, train_days_list, epochs=12, G=16, lr=2e-3, port_blend=0.35):
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    batch_days = 16
    for ep in range(1, epochs + 1):
        pol.train()
        perm = np.random.permutation(len(train_days_list))
        ent_coef = 0.003 * max(0.1, 1.0 - ep / (epochs + 1))
        for i in range(0, len(perm), batch_days):
            batch = [train_days_list[j] for j in perm[i:i + batch_days]]
            rollouts = []
            with torch.no_grad():
                for day in batch:
                    obs, ret_dn, ret_raw, valid = day["obs"], day["ret_dn"], day["ret_raw"], day["valid"]
                    T, N, _ = obs.shape
                    prev_a = torch.zeros((G, N)); prev_w = torch.zeros((G, N))
                    r_dn = torch.zeros(G); r_raw = torch.zeros(G)
                    logps, act_list, sr_list = [], [], []
                    for t in range(T):
                        xt = torch.cat([obs[t].unsqueeze(0).expand(G, -1, -1), prev_a.unsqueeze(-1)], dim=-1)
                        logits = pol(xt)
                        idx = torch.multinomial(F.softmax(logits, dim=-1).view(-1, N_ACTIONS), 1).view(G, N)
                        logps.append(F.log_softmax(logits, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1))
                        act_list.append(idx)
                        a = ACTIONS[idx] * valid[t].unsqueeze(0).float()
                        w = alloc_weights(a)
                        snet = a * ret_dn[t].unsqueeze(0) - COST_RATE * (a - prev_a).abs()
                        if t == T - 1: snet = snet - COST_RATE * a.abs()
                        sr_list.append(snet)
                        dw = (w - prev_w).abs().sum(dim=-1)
                        r_dn += (w * ret_dn[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * dw
                        r_raw += (w * ret_raw[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * dw
                        prev_a, prev_w = a, w
                    cw = COST_RATE * prev_w.abs().sum(dim=-1)
                    r_dn -= cw; r_raw -= cw
                    j_port = torch.log1p(torch.clamp(torch.minimum(r_dn, r_raw), min=-0.5)) * 1e4
                    adv_port = (j_port - j_port.mean()) / (j_port.std() + 1e-6)
                    sr_bp = torch.stack(sr_list, 1) * 1e4
                    sr_std = sr_bp.std(dim=0, keepdim=True)
                    adv_st = (sr_bp - sr_bp.mean(0, keepdim=True)) / (sr_std + 1e-6)
                    adv = port_blend * adv_port.view(-1, 1, 1) + (1 - port_blend) * adv_st
                    rollouts.append((day, torch.stack(act_list, 1), torch.stack(logps, 1), adv, sr_std > 1e-4))
            for _ in range(2):
                opt.zero_grad()
                lsum = torch.tensor(0.0)
                for day, act_idx, old_lp, adv, sr_v in rollouts:
                    obs, valid = day["obs"], day["valid"]
                    T, N, _ = obs.shape
                    prev_a = torch.zeros((G, T, N))
                    prev_a[:, 1:] = ACTIONS[act_idx[:, :-1]] * valid[:-1].unsqueeze(0).float()
                    xt = torch.cat([obs.unsqueeze(0).expand(G, -1, -1, -1), prev_a.unsqueeze(-1)], dim=-1)
                    logits = pol(xt); lpa = F.log_softmax(logits, dim=-1)
                    nlp = lpa.gather(-1, act_idx.unsqueeze(-1)).squeeze(-1)
                    mask = valid.unsqueeze(0).expand(G, -1, -1)
                    varied = mask & sr_v
                    ratio = torch.exp(torch.clamp(nlp - old_lp, -4.0, 4.0))
                    surr = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)[varied].mean() if varied.any() else torch.tensor(0.0)
                    ent = -(F.softmax(logits, dim=-1) * lpa).sum(-1)[mask].mean()
                    lsum = lsum + (surr - ent_coef * ent) / len(rollouts)
                lsum.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
    return pol


def run_dpo_steps(pol, train_days_list, epochs=10, G=8, lr=2e-3, beta=0.2):
    ref = PortfolioPolicy()
    ref.load_state_dict(pol.state_dict())
    for p in ref.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    batch_days = 16
    for ep in range(1, epochs + 1):
        pol.train()
        perm = np.random.permutation(len(train_days_list))
        for i in range(0, len(perm), batch_days):
            batch = [train_days_list[j] for j in perm[i:i + batch_days]]
            pairs = []
            with torch.no_grad():
                for day in batch:
                    obs, ret_dn, ret_raw, valid = day["obs"], day["ret_dn"], day["ret_raw"], day["valid"]
                    T, N, _ = obs.shape
                    prev_a = torch.zeros((G, N)); prev_w = torch.zeros((G, N))
                    r_dn = torch.zeros(G); r_raw = torch.zeros(G)
                    act_list, sr_list = [], []
                    for t in range(T):
                        xt = torch.cat([obs[t].unsqueeze(0).expand(G, -1, -1), prev_a.unsqueeze(-1)], dim=-1)
                        idx = torch.multinomial(F.softmax(pol(xt), dim=-1).view(-1, N_ACTIONS), 1).view(G, N)
                        act_list.append(idx)
                        a = ACTIONS[idx] * valid[t].unsqueeze(0).float()
                        w = alloc_weights(a)
                        snet = a * ret_dn[t].unsqueeze(0) - COST_RATE * (a - prev_a).abs()
                        if t == T - 1: snet = snet - COST_RATE * a.abs()
                        sr_list.append(snet)
                        dw = (w - prev_w).abs().sum(dim=-1)
                        r_dn += (w * ret_dn[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * dw
                        r_raw += (w * ret_raw[t].unsqueeze(0)).sum(dim=-1) - COST_RATE * dw
                        prev_a, prev_w = a, w
                    cw = COST_RATE * prev_w.abs().sum(dim=-1)
                    r_dn -= cw; r_raw -= cw
                    port_bp = torch.log1p(torch.clamp(torch.minimum(r_dn, r_raw), min=-0.5)) * 1e4
                    rew = 0.65 * (torch.stack(sr_list, 1) * 1e4) + 0.35 * (port_bp.view(G, 1, 1) / T)
                    act_idx = torch.stack(act_list, 1)
                    wg = rew.argmax(0); lg = rew.argmin(0)
                    margin = rew.gather(0, wg.unsqueeze(0)).squeeze(0) - rew.gather(0, lg.unsqueeze(0)).squeeze(0)
                    varied = valid & (margin > 1.0)
                    if not varied.any(): continue
                    prev_a_all = torch.zeros((G, T, N))
                    prev_a_all[:, 1:] = ACTIONS[act_idx[:, :-1]] * valid[:-1].unsqueeze(0).float()
                    xt_w = torch.cat([obs, prev_a_all.gather(0, wg.unsqueeze(0)).squeeze(0).unsqueeze(-1)], -1)[varied]
                    xt_l = torch.cat([obs, prev_a_all.gather(0, lg.unsqueeze(0)).squeeze(0).unsqueeze(-1)], -1)[varied]
                    aw = act_idx.gather(0, wg.unsqueeze(0)).squeeze(0)[varied]
                    al = act_idx.gather(0, lg.unsqueeze(0)).squeeze(0)[varied]
                    pairs.append((xt_w, xt_l, aw, al))
            if not pairs: continue
            xt_w = torch.cat([p[0] for p in pairs]); xt_l = torch.cat([p[1] for p in pairs])
            aw = torch.cat([p[2] for p in pairs]); al = torch.cat([p[3] for p in pairs])
            opt.zero_grad()
            lp_w = F.log_softmax(pol(xt_w), -1).gather(-1, aw.unsqueeze(-1)).squeeze(-1)
            lp_l = F.log_softmax(pol(xt_l), -1).gather(-1, al.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                rlp_w = F.log_softmax(ref(xt_w), -1).gather(-1, aw.unsqueeze(-1)).squeeze(-1)
                rlp_l = F.log_softmax(ref(xt_l), -1).gather(-1, al.unsqueeze(-1)).squeeze(-1)
            loss = -F.logsigmoid(beta * ((lp_w - rlp_w) - (lp_l - rlp_l))).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
    return pol


def run_cem_refine(pol, val_days_list, gens=12, pop=32, elite=8, n_days=100, init_sd=0.06):
    shapes = [(k, v.shape, v.numel()) for k, v in pol.state_dict().items()]
    dim = sum(x[2] for x in shapes)
    mu = torch.cat([v.flatten() for v in pol.state_dict().values()])
    sd = torch.ones(dim) * init_sd
    rng = np.random.default_rng(1)

    def set_vec(p, vec):
        st, off = {}, 0
        for k, sh, num in shapes:
            st[k] = vec[off:off + num].view(sh); off += num
        p.load_state_dict(st)

    def eval_days_list(p, dlist):
        dmap = {d["date"]: d for d in dlist}
        wm = extract_day_weights(dmap, policy_act_fn(p))
        return eval_weight_series(sorted(wm.keys()), lambda d: (wm[d][0], wm[d][1], wm[d][2], wm[d][3]))

    base_ev = eval_days_list(pol, val_days_list)
    best_sh = min(base_ev["mkt_neutral"]["sharpe"], base_ev["raw"]["sharpe"]) if base_ev["avg_active_syms_per_bar"] >= 1.0 else -9e9
    best_vec = mu.clone()
    for _ in range(gens):
        idx = sorted(rng.choice(len(val_days_list), min(n_days, len(val_days_list)), replace=False))
        sub = [val_days_list[j] for j in idx]
        cands = torch.cat([mu.unsqueeze(0), mu.unsqueeze(0) + torch.randn(pop - 1, dim) * sd.unsqueeze(0)], dim=0)
        fits = []
        for c in cands:
            set_vec(pol, c)
            ev = eval_days_list(pol, sub)
            fits.append(-10.0 if ev["avg_active_syms_per_bar"] < 1.0 else min(ev["mkt_neutral"]["sharpe"], ev["raw"]["sharpe"]))
        top = np.argsort(fits)[-elite:]
        mu = cands[top].mean(0); sd = cands[top].std(0) * 0.75 + 0.005
        if max(fits) > best_sh:
            set_vec(pol, cands[top[-1]])
            full_ev = eval_days_list(pol, val_days_list)
            fsc = min(full_ev["mkt_neutral"]["sharpe"], full_ev["raw"]["sharpe"]) if full_ev["avg_active_syms_per_bar"] >= 1.0 else -10.0
            if fsc > best_sh:
                best_sh = fsc; best_vec = cands[top[-1]].clone()
    set_vec(pol, best_vec)
    return pol


# ---------------- Load Forecasters & Pre-Trained Policies ----------------
log("Loading GBDT 5-yr OOF and M4 Transformer Config 1 panels...")
gbdt_days = build_feature_days(["data/kaggle/m3_baseline_out/predictions_full_oof.parquet"], splits=("train", "val", "test"))
m4_days = build_feature_days(["data/kaggle/m4_transformer_out"], splits=("val", "test"))

# Collect all base policies -> daily weight maps on val & test
# Note: M4 has 473 val syms vs GBDT 473 syms; align by common dates & syms when blending!
policies = {}  # name -> {"val": w_map, "test": w_map}

def register_policy(name, days_dict, act_fn):
    policies[name] = {
        "val": extract_day_weights(days_dict["val"], act_fn),
        "test": extract_day_weights(days_dict["test"], act_fn),
    }

# Load available checkpoints from earlier runs
from stable_baselines3 import SAC
if Path("data/rl_out/gbdt_mn/sac_gbdt_mn.zip").exists():
    register_policy("GBDT_SAC", gbdt_days, sac_act_fn(SAC.load("data/rl_out/gbdt_mn/sac_gbdt_mn.zip")))
if Path("data/rl_out/full_5yr_rl/sac_full_5yr_rl.zip").exists():
    register_policy("GBDT_5yr_SAC", gbdt_days, sac_act_fn(SAC.load("data/rl_out/full_5yr_rl/sac_full_5yr_rl.zip")))
if Path("data/rl_out/m4_mn/sac_m4_mn.zip").exists():
    register_policy("M4_SAC", m4_days, sac_act_fn(SAC.load("data/rl_out/m4_mn/sac_m4_mn.zip")))
for nm, pth, dsrc in (
    ("GBDT_GRPO", "data/rl_out/gbdt_grpo_bal/grpo_gbdt_grpo_bal.pt", gbdt_days),
    ("GBDT_5yr_GRPO", "data/rl_out/full_5yr_grpo/grpo_full_5yr_grpo.pt", gbdt_days),
    ("GBDT_CEM", "data/rl_out/gbdt_compare/cem.pt", gbdt_days),
    ("M4_GRPO", "data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", m4_days),
):
    if Path(pth).exists():
        p = PortfolioPolicy(); p.load_state_dict(torch.load(pth, weights_only=True))
        register_policy(nm, dsrc, policy_act_fn(p))

# Also train & register DPO and Two-Stage Hybrids!
gbdt_train_val_list = [gbdt_days["train"][d] for d in sorted(gbdt_days["train"])] + [gbdt_days["val"][d] for d in sorted(gbdt_days["val"])]
gbdt_val_list = [gbdt_days["val"][d] for d in sorted(gbdt_days["val"])]
m4_val_list = [m4_days["val"][d] for d in sorted(m4_days["val"])]

log("Training DPO (GBDT 5yr, M4) and Two-Stage Hybrids (DPO->GRPO, GRPO->DPO, GRPO->CEM, DPO->CEM)...")
p_dpo_5yr = run_dpo_steps(PortfolioPolicy(), gbdt_train_val_list, epochs=8, lr=2e-3)
register_policy("GBDT_5yr_DPO", gbdt_days, policy_act_fn(p_dpo_5yr))

p_dpo_m4 = run_dpo_steps(PortfolioPolicy(), m4_val_list, epochs=15, lr=2e-3)
register_policy("M4_DPO", m4_days, policy_act_fn(p_dpo_m4))

# Two-stage hybrid 1: DPO -> GRPO (on M4)
p_dpo_grpo_m4 = PortfolioPolicy()
p_dpo_grpo_m4.load_state_dict(p_dpo_m4.state_dict())
p_dpo_grpo_m4 = run_grpo_steps(p_dpo_grpo_m4, m4_val_list, epochs=15, lr=2e-3)
register_policy("M4_DPO_to_GRPO", m4_days, policy_act_fn(p_dpo_grpo_m4))

# Two-stage hybrid 2: GRPO -> DPO (on M4, starting from M4_GRPO)
if Path("data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt").exists():
    p_grpo_dpo = PortfolioPolicy()
    p_grpo_dpo.load_state_dict(torch.load("data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", weights_only=True))
    p_grpo_dpo = run_dpo_steps(p_grpo_dpo, m4_val_list, epochs=8, lr=1e-3)
    register_policy("M4_GRPO_to_DPO", m4_days, policy_act_fn(p_grpo_dpo))

    p_grpo_cem = PortfolioPolicy()
    p_grpo_cem.load_state_dict(torch.load("data/rl_out/m4_grpo_bal/grpo_m4_grpo_bal.pt", weights_only=True))
    p_grpo_cem = run_cem_refine(p_grpo_cem, m4_val_list, gens=12, init_sd=0.08)
    register_policy("M4_GRPO_to_CEM", m4_days, policy_act_fn(p_grpo_cem))

if Path("data/rl_out/full_5yr_grpo/grpo_full_5yr_grpo.pt").exists():
    p_5yr_cem = PortfolioPolicy()
    p_5yr_cem.load_state_dict(torch.load("data/rl_out/full_5yr_grpo/grpo_full_5yr_grpo.pt", weights_only=True))
    p_5yr_cem = run_cem_refine(p_5yr_cem, gbdt_val_list, gens=12, init_sd=0.08)
    register_policy("GBDT_5yr_GRPO_to_CEM", gbdt_days, policy_act_fn(p_5yr_cem))

p_dpo_cem = PortfolioPolicy(); p_dpo_cem.load_state_dict(p_dpo_m4.state_dict())
p_dpo_cem = run_cem_refine(p_dpo_cem, m4_val_list, gens=12, init_sd=0.08)
register_policy("M4_DPO_to_CEM", m4_days, policy_act_fn(p_dpo_cem))

log(f"Registered {len(policies)} base/hybrid policies: {list(policies.keys())}")
for _nm, _pol in [
    ("GBDT_5yr_DPO", p_dpo_5yr), ("M4_DPO", p_dpo_m4),
    ("M4_DPO_to_GRPO", p_dpo_grpo_m4), ("M4_DPO_to_CEM", p_dpo_cem),
]:
    torch.save(_pol.state_dict(), OUT / f"{_nm}.pt")
if "M4_GRPO_to_DPO" in policies:
    torch.save(p_grpo_dpo.state_dict(), OUT / "M4_GRPO_to_DPO.pt")
    torch.save(p_grpo_cem.state_dict(), OUT / "M4_GRPO_to_CEM.pt")
if "GBDT_5yr_GRPO_to_CEM" in policies:
    torch.save(p_5yr_cem.state_dict(), OUT / "GBDT_5yr_GRPO_to_CEM.pt")

# Align all policies onto common dates & common symbol universe (use gbdt_days as reference grid)
def align_to_ref(w_map, ref_days):
    aligned = {}
    for d, rday in sorted(ref_days.items()):
        if d not in w_map:
            continue
        ws, acts, _, _, syms, _ = w_map[d]
        rsyms = rday["syms"]
        T, N = rday["obs"].shape[:2]
        if syms == rsyms and ws.shape[0] == T:
            aligned[d] = (ws, acts)
        else:
            s2i = {s: i for i, s in enumerate(syms)}
            idx_src = [s2i[s] for s in rsyms if s in s2i]
            idx_dst = [j for j, s in enumerate(rsyms) if s in s2i]
            w_out = torch.zeros((T, N)); a_out = torch.zeros((T, N))
            t_min = min(T, ws.shape[0])
            w_out[:t_min, idx_dst] = ws[:t_min, idx_src]
            a_out[:t_min, idx_dst] = acts[:t_min, idx_src]
            aligned[d] = (w_out, a_out)
    return aligned


aligned = {}
for nm, pm in policies.items():
    aligned[nm] = {
        "val": align_to_ref(pm["val"], gbdt_days["val"]),
        "test": align_to_ref(pm["test"], gbdt_days["test"]),
    }

val_dates = sorted(gbdt_days["val"].keys())
test_dates = sorted(gbdt_days["test"].keys())

def eval_combo(names, mode="blend", k_agree=2):
    def eval_split(sp, dates):
        def wfn(d):
            if mode == "blend":
                ws = sum(aligned[nm][sp][d][0] for nm in names) / len(names)
                acts = sum(aligned[nm][sp][d][1].abs() for nm in names)
            else:  # consensus gating on sign agreement
                signs = sum(torch.sign(aligned[nm][sp][d][1]) for nm in names)
                agree = (signs.abs() >= k_agree).float()
                a = torch.sign(signs) * agree
                ws = alloc_weights(a)
                acts = a
            return ws, acts, gbdt_days[sp][d]["ret_dn"], gbdt_days[sp][d]["ret_raw"]
        return eval_weight_series(dates, wfn)
    return {"val": eval_split("val", val_dates), "test": eval_split("test", test_dates)}


# Evaluate all singletons + all 2-way & 3-way blends + consensus combos!
all_results = {}
names_list = list(aligned.keys())
log("Evaluating all singletons, 2-way, 3-way blends, and consensus gates...")
for nm in names_list:
    all_results[nm] = eval_combo([nm], mode="blend")

for k in (2, 3):
    for sub in itertools.combinations(names_list, k):
        cname = " + ".join(sub)
        all_results[f"BLEND({cname})"] = eval_combo(sub, mode="blend")
        if k == 3:
            all_results[f"VOTE2({cname})"] = eval_combo(sub, mode="consensus", k_agree=2)

# Rank strictly by Val min(mkt_neutral Sharpe, raw Sharpe)
def val_score(r):
    v = r["val"]
    if v["avg_active_syms_per_bar"] < 0.5:
        return -99.0
    return min(v["mkt_neutral"]["sharpe"], v["raw"]["sharpe"])

ranked_val = sorted(all_results.items(), key=lambda kv: -val_score(kv[1]))
(OUT / "results.json").write_text(json.dumps(
    {k: v for k, v in ranked_val[:50]}, indent=2, default=str))

log("\n=== TOP 15 BY VAL 2025 (TEST 2026 REPORTED OOS, START ₹1,000) ===")
for rank, (nm, r) in enumerate(ranked_val[:15], 1):
    v, t = r["val"], r["test"]
    vsc = min(v["mkt_neutral"]["sharpe"], v["raw"]["sharpe"])
    tmn, trw = t["mkt_neutral"], t["raw"]
    log(f"#{rank:2d} {nm:45s} | valMinSh={vsc:+5.2f} | "
        f"TEST mkt-neu ₹{tmn['final_rs']:7.2f} ({tmn['cum_pct']:+6.2f}%, Sh {tmn['sharpe']:+5.2f}, DD {tmn['max_dd_pct']:4.2f}%) | "
        f"raw ₹{trw['final_rs']:7.2f} ({trw['cum_pct']:+6.2f}%, Sh {trw['sharpe']:+5.2f}, DD {trw['max_dd_pct']:4.2f}%)")

log("\n=== ALL SINGLETONS & TWO-STAGE HYBRIDS (TEST 2026) ===")
for nm in names_list:
    r = all_results[nm]
    t = r["test"]
    tmn, trw = t["mkt_neutral"], t["raw"]
    log(f"  {nm:24s} | mkt-neu ₹{tmn['final_rs']:7.2f} ({tmn['cum_pct']:+6.2f}%, Sh {tmn['sharpe']:+5.2f}) | "
        f"raw ₹{trw['final_rs']:7.2f} ({trw['cum_pct']:+6.2f}%, Sh {trw['sharpe']:+5.2f}) | act/bar={t['avg_active_syms_per_bar']:4.1f}")
