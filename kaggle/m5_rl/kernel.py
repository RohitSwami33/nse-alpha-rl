"""M5 prototype: RL position-sizing on top of a frozen predictor's OOS preds.

Env (per symbol-day episode, 7 bars, intraday square-off at the last bar):
  state  = [pred_1h, pred_4h, position, unreal_pnl_frac, bars_to_close,
            rvol_1d, vol_ratio_5d, mkt_has_news]  (8 dims, scaled)
  action = target position in [-1, 1] (tanh policy)
  reward = position_prev * fwd_ret_1h_dn  -  cost * |position - position_prev|
  costs  = Indian intraday round-trip model (STT 0.025% sell, stamp 0.003% buy,
           exchange txn ~0.003%/side, SEBI 0.0001%, GST 18% on txn charges,
           slippage 0.02%/side) -> cost_rate applied on turnover

Variants: PPO / A2C / SAC (SB3) + CEM (hand-rolled evolutionary). Trained on
2021-24 episodes, variant selection on Val 2025 (net Sharpe), Test 2026+
reported once. Runs on the frozen M3 GBDT predictions; the identical harness
re-runs on M4 transformer predictions when they land — the delta IS the
"how much can RL optimize" answer.

Output: results.json (per-variant val/test net Sharpe, maxDD, turnover),
policies/*.zip → /kaggle/working.
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
COST_RATE = 0.025 + 0.003 + 2 * 0.003 + 0.0001 + (0.003 + 2 * 0.003) * 0.18 + 2 * 0.02
COST_RATE /= 100.0  # ~0.08% per unit turnover
BARS_PER_DAY = 7

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

def find(fname):
    hits = sorted(glob.glob(f"/kaggle/input/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname}: {os.listdir('/kaggle/input')}")
    return hits[0]

panel = pd.read_parquet(find("panel.parquet"))
panel["time"] = pd.to_datetime(panel["time"])
preds = pd.read_parquet(find("predictions.parquet"))
pv = (preds[preds.run == "C"]
      .pivot_table(index=["symbol", "time"], columns="target", values="pred")
      .reset_index()
      .rename(columns={"fwd_ret_1h": "p1", "fwd_ret_4h": "p4"}))
df = panel.merge(pv, on=["symbol", "time"], how="inner")
df = df.dropna(subset=["p1", "p4", "fwd_ret_1h", "fwd_ret_4h"])
df = df.sort_values(["symbol", "time"]).reset_index(drop=True)
log(f"rows with preds: {len(df)}")

# episode index: (symbol, date) groups with consecutive bars
df["date"] = pd.to_datetime(df["date"])
eps = []
for (s, d), g in df.groupby(["symbol", "date"], sort=False):
    if len(g) >= 3:
        eps.append((s, d, g.index.to_numpy()))
log(f"episodes: {len(eps)}")

FEATS = ["p1", "p4", "rvol_1d", "vol_ratio_5d", "bar_index"]
STATE_DIM = 8

def make_obs(g, pos, step):
    r = g.iloc[step]
    unreal = pos * float(r["fwd_ret_1h"]) if step > 0 else 0.0
    return np.array([r["p1"], r["p4"], pos, np.tanh(unreal * 100),
                     (BARS_PER_DAY - 1 - r["bar_index"]) / BARS_PER_DAY,
                     r["rvol_1d"], np.tanh(r["vol_ratio_5d"] - 1),
                     r["mkt_has_news"]], dtype=np.float32)

def run_episode(g, policy_kind, model=None, theta=None):
    """Vector-ish env step loop. Returns (net_return, max_dd, turnover, steps)."""
    pos = 0.0
    equity = [1.0]
    turnover = 0.0
    n = len(g)
    for step in range(n - 1):
        r = g.iloc[step]
        obs = make_obs(g, pos, step)
        if policy_kind == "ppo":
            a, _ = model.predict(obs, deterministic=True)
            tgt = float(np.clip(a[0], -1, 1))
        elif policy_kind == "sac":
            a, _ = model.predict(obs, deterministic=True)
            tgt = float(np.clip(a[0], -1, 1))
        elif policy_kind == "a2c":
            a, _ = model.predict(obs, deterministic=True)
            tgt = float(np.clip(a[0], -1, 1))
        else:  # CEM linear policy
            tgt = float(np.clip(float(obs @ np.array(theta)), -1, 1))
        # intraday square-off on the last tradable bar
        if r["bar_index"] >= BARS_PER_DAY - 1:
            tgt = 0.0
        ret = float(r["fwd_ret_1h"])
        turnover += abs(tgt - pos)
        equity.append(equity[-1] * (1 + pos * ret - COST_RATE * abs(tgt - pos)))
        pos = tgt
    eq = np.array(equity)
    dd = float(1 - eq.min() / np.maximum.accumulate(eq).max())
    return eq[-1] - 1, dd, turnover, n - 1

def sharpe(daily_rets):
    r = pd.Series(daily_rets)
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(252))

def run_split(episodes, kind, model=None, theta=None, cap=None):
    rets, dds, tos = [], [], []
    for s, d, idx in episodes[:cap]:
        g = df.loc[idx]
        net, dd, to, _ = run_episode(g, kind, model, theta)
        rets.append(net)
        dds.append(dd)
        tos.append(to)
    return {"net_sharpe": sharpe(rets), "mean_net": float(np.mean(rets)),
            "max_dd": float(np.max(dds)), "avg_turnover": float(np.mean(tos)),
            "n_eps": len(rets)}

train_eps = [e for e in eps if df.loc[e[2], "split"].iloc[0] == "train"]
val_eps = [e for e in eps if df.loc[e[2], "split"].iloc[0] == "val"]
test_eps = [e for e in eps if df.loc[e[2], "split"].iloc[0] == "test"]
log(f"episodes train={len(train_eps)} val={len(val_eps)} test={len(test_eps)}")

# ---------------- variants ----------------
results = {}
os.makedirs(WORK / "policies", exist_ok=True)
try:
    import subprocess, sys as _sys
    subprocess.run([_sys.executable, "-m", "pip", "install", "-q",
                    "stable-baselines3", "gymnasium"], check=True, timeout=600)
    import gymnasium as gym
    from stable_baselines3 import PPO, A2C, SAC

    class RLEnv(gym.Env):
        metadata = {"render_modes": []}
        def __init__(self, episodes):
            self.eps = episodes
            self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)
            self.reset_ep(0)
        def reset_ep(self, i):
            self.ep_i = i
            self.g = df.loc[self.eps[i][2]]
            self.pos = 0.0
            self.step_i = 0
            return make_obs(self.g, 0.0, 0), {}
        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            i = int(self._rng.integers(len(self.eps))) if hasattr(self, "_rng") \
                else int(np.random.randint(len(self.eps)))
            return self.reset_ep(i)
        def step(self, action):
            g = self.g
            r = g.iloc[self.step_i]
            tgt = float(np.clip(action[0], -1, 1))
            if r["bar_index"] >= BARS_PER_DAY - 1:
                tgt = 0.0
            ret = float(r["fwd_ret_1h"])
            reward = self.pos * ret - COST_RATE * abs(tgt - self.pos)
            self.pos = tgt
            self.step_i += 1
            done = self.step_i >= len(g) - 1
            obs = make_obs(g, self.pos, min(self.step_i, len(g) - 1))
            return obs, float(reward), bool(done), False, {}

    env = RLEnv(train_eps)
    for kind, cls, kw in (("ppo", PPO, dict(n_steps=2048, batch_size=512)),
                          ("a2c", A2C, dict(n_steps=16)),
                          ("sac", SAC, dict(buffer_size=200_000, batch_size=1024))):
        log(f"training {kind}")
        m = cls("MlpPolicy", env, verbose=0, seed=0, **kw)
        m.learn(total_timesteps=400_000, progress_bar=False)
        m.save(WORK / "policies" / f"{kind}_gbdt")
        results[f"{kind}_gbdt"] = {"val": run_split(val_eps, kind, model=m),
                                   "test": run_split(test_eps, kind, model=m)}
        log(f"{kind}: val {results[f'{kind}_gbdt']['val']}")
except Exception as e:
    log(f"SB3 VARIANTS FAILED ({type(e).__name__}: {str(e)[:120]}) — CEM only")

# CEM: linear policy on the same 8-dim state
def cem_train(iters=10, pop=48, elite=10):
    th = np.zeros(STATE_DIM)
    sd = np.ones(STATE_DIM) * 0.5
    for it in range(iters):
        cand = th[None, :] + np.random.randn(pop, STATE_DIM) * sd
        fits = []
        for c in cand:
            r = run_split(train_eps[:1500], "cem", theta=c)
            fits.append(r["net_sharpe"])
        top = np.argsort(fits)[-elite:]
        th = cand[top].mean(axis=0)
        sd = cand[top].std(axis=0) * 0.7 + 0.02
        log(f"cem iter {it}: elite sharpe {np.max(fits):.2f}")
    return th

log("training cem")
theta = cem_train()
results["cem_gbdt"] = {"val": run_split(val_eps, "cem", theta=theta),
                       "test": run_split(test_eps, "cem", theta=theta)}
log(f"cem: val {results['cem_gbdt']['val']}")

# rank-based threshold baseline: preds are cross-sectional (demeaned targets),
# so go long the top decile / short the bottom decile per (date, bar_index)
df["p1_rank"] = df.groupby(["date", "bar_index"])["p1"].rank(pct=True)
def threshold_policy(g, lo=0.1, hi=0.9):
    pos = 0.0
    eq = [1.0]
    for step in range(len(g) - 1):
        r = g.iloc[step]
        tgt = 0.0
        if r["bar_index"] < BARS_PER_DAY - 1:
            rk = r["p1_rank"]
            tgt = 1.0 if rk >= hi else (-1.0 if rk <= lo else 0.0)
        eq.append(eq[-1] * (1 + pos * float(r["fwd_ret_1h"])
                            - COST_RATE * abs(tgt - pos)))
        pos = tgt
    return eq[-1] - 1

for name, eps_split in (("val", val_eps), ("test", test_eps)):
    rets = [threshold_policy(df.loc[i]) for _, _, i in eps_split[:3000]]
    results[f"threshold_{name}"] = {"net_sharpe": sharpe(rets),
                                    "n_eps": len(rets)}

(WORK / "results.json").write_text(json.dumps(results, indent=2, default=str))
log(f"DONE {json.dumps({k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in results.items()}, default=str)[:600]}")
