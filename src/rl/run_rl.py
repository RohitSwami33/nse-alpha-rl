"""M5 RL position-sizing harness — LOCAL edition (runs on the Mac, CPU).

Position sizing on top of a frozen predictor's out-of-sample predictions:

  python src/rl/run_rl.py --preds data/kaggle/m3_baseline_out/predictions.parquet --tag gbdt
  python src/rl/run_rl.py --preds dir_with_val_test/ --tag m4
  python src/rl/run_rl.py --preds predictions_val.parquet predictions_test.parquet --tag m4

Supports both M3 schema (symbol, time, target, pred) and M4 schema
(symbol, time, pred_1h, pred_4h). Policies are fit on VAL 2025 episodes
(OOS for the frozen predictor) using market-neutral fwd_ret_1h_dn (so single-symbol
RL cannot overfit 2025 market drift by going unconditionally short/long), and
TEST 2026+ is evaluated once at the end on BOTH market-neutral and raw returns.

Env: one episode = one symbol-day (n bars, n-1 tradable steps; mandatory
intraday square-off at close with closing turnover cost enforced).
State (13): [tanh(p1*500), tanh(p4*250), 2*p1_rank-1, 2*p4_rank-1,
             bars_left/7, is_bar5, is_bar5*(2*p1_rank-1), is_bar5*tanh(p1*500),
             clip(rvol_1d*100,0,5), tanh(vol_ratio_5d-1), mkt_has_news,
             pos, tanh(realised*100)]

Variants: threshold (every-bar decile), bar5_top5, bar5_top2,
CEM (linear + deadband), PPO (Discrete(3)), A2C (Discrete(3)), SAC (Box + deadband).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # src/rl/ -> repo root
PANEL = ROOT / "data" / "kaggle" / "step1_panel_out" / "panel.parquet"
# Intraday round trip in %: stamp 0.003 (buy) + STT 0.025 (sell) + exchange
# txn 0.003/side + SEBI 0.0001/side + 18% GST on txn/SEBI + 0.02 slippage/side.
# Charged per unit of |position change|, so a round trip (2 units) pays it once.
ROUND_TRIP_PCT = (0.003 + 0.025 + 2 * 0.003 + 2 * 0.0001
                  + 0.18 * (2 * 0.003 + 2 * 0.0001) + 2 * 0.02)
COST_RATE = ROUND_TRIP_PCT / 100.0 / 2.0
BARS_PER_DAY = 7
N_STATIC = 11
STATE_DIM = 13
DEADBAND = 0.33
REWARD_SCALE = 1e4  # basis points for RL critic stability

ap = argparse.ArgumentParser()
ap.add_argument("--preds", nargs="+", required=True,
                help="parquet file(s) or directory containing predictions_{val,test}.parquet")
ap.add_argument("--tag", required=True)
ap.add_argument("--timesteps", type=int, default=400_000)
ap.add_argument("--cem-episodes", type=int, default=4000)
ap.add_argument("--max-eval-eps", type=int, default=0,
                help="cap eval episodes per split (smoke tests); 0 = all")
ap.add_argument("--train-splits", nargs="+", default=["val"],
                help="splits used to fit RL policies (e.g. val or train val)")
args = ap.parse_args()

OUT = ROOT / "data" / "rl_out" / args.tag
(OUT / "policies").mkdir(parents=True, exist_ok=True)

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

results = {}
def save():
    (OUT / "results.json").write_text(json.dumps(
        {"tag": args.tag, "preds": [str(p) for p in args.preds],
         "cost_per_turnover_unit": COST_RATE, "variants": results},
        indent=2, default=str))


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
    if not files:
        raise FileNotFoundError(f"No prediction files found in {specs}")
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
df = df.dropna(subset=["p1", "p4", "fwd_ret_1h"]).sort_values(["symbol", "time"])
df = df.reset_index(drop=True)
df["date"] = pd.to_datetime(df["date"]).dt.normalize()
df["fwd_ret_1h_dn"] = df["fwd_ret_1h"] - df.groupby(["date", "bar_index"])["fwd_ret_1h"].transform("mean")
df["p1_rank"] = df.groupby(["date", "bar_index"])["p1"].rank(pct=True)
df["p4_rank"] = df.groupby(["date", "bar_index"])["p4"].rank(pct=True)
log(f"rows with preds: {len(df)}")

# Precompute static 11-dim observation array + numpy episode tuples for fast rollouts
p1_sc = np.tanh(df["p1"].to_numpy(np.float32) * 500.0)
p4_sc = np.tanh(df["p4"].to_numpy(np.float32) * 250.0)
rk1_c = 2.0 * df["p1_rank"].to_numpy(np.float32) - 1.0
rk4_c = 2.0 * df["p4_rank"].to_numpy(np.float32) - 1.0
is_b5 = (df["bar_index"].to_numpy() == BARS_PER_DAY - 2).astype(np.float32)
static_obs = np.column_stack([
    p1_sc,
    p4_sc,
    rk1_c,
    rk4_c,
    (BARS_PER_DAY - 1 - df["bar_index"].to_numpy(np.float32)) / BARS_PER_DAY,
    is_b5,
    is_b5 * rk1_c,
    is_b5 * p1_sc,
    np.clip(df["rvol_1d"].to_numpy(np.float32) * 100.0, 0.0, 5.0),
    np.tanh(df["vol_ratio_5d"].to_numpy(np.float32) - 1.0),
    df["mkt_has_news"].to_numpy(np.float32),
]).astype(np.float32)
static_obs = np.nan_to_num(static_obs, nan=0.0, posinf=1.0, neginf=-1.0)
fwd_dn_arr = df["fwd_ret_1h_dn"].to_numpy(np.float64)
fwd_raw_arr = df["fwd_ret_1h"].to_numpy(np.float64)
bar_arr = df["bar_index"].to_numpy(np.int16)
rk1_arr = df["p1_rank"].to_numpy(np.float32)
split_arr = df["split"].to_numpy()

# Episode tuple: (date_ns, static_obs_ep, fwd_dn_ep, fwd_raw_ep, bar_ep, rk1_ep)
train_eps, val_all_eps, test_eps = [], [], []
train_sp_set = set(args.train_splits)
for (_, d), idx in df.groupby(["symbol", "date"], sort=False).groups.items():
    if len(idx) < 3:
        continue
    ii = np.asarray(list(idx), dtype=np.int64)
    ep = (d, static_obs[ii], fwd_dn_arr[ii], fwd_raw_arr[ii], bar_arr[ii], rk1_arr[ii])
    sp = split_arr[ii[0]]
    if sp in train_sp_set:
        train_eps.append(ep)
    if sp == "val":
        val_all_eps.append(ep)
    elif sp == "test":
        test_eps.append(ep)

val_eps = val_all_eps[:args.max_eval_eps] if args.max_eval_eps else val_all_eps
test_eval = test_eps[:args.max_eval_eps] if args.max_eval_eps else test_eps
log(f"episodes rl_fit({','.join(args.train_splits)})={len(train_eps)} val={len(val_all_eps)} test={len(test_eps)}")


def apply_deadband(raw_action, bar_idx):
    if bar_idx >= BARS_PER_DAY - 1:
        return 0.0
    a = float(np.clip(raw_action, -1.0, 1.0))
    if abs(a) < DEADBAND:
        return 0.0
    return float(np.sign(a) * (abs(a) - DEADBAND) / (1.0 - DEADBAND))


def fill_obs(buf, sobs, fwd, pos, step):
    buf[:N_STATIC] = sobs[step]
    buf[N_STATIC] = pos
    buf[N_STATIC + 1] = float(np.tanh(pos * fwd[step - 1] * 100.0)) if step > 0 else 0.0
    return buf


def run_split_batched(episodes, batch_act_fn):
    """Exact lockstep batched rollout across episodes; reports both market-neutral and raw Sharpe."""
    n_ep = len(episodes)
    lens = np.array([len(ep[2]) for ep in episodes], dtype=np.int16)
    max_steps = int(lens.max()) - 1
    dates = np.array([ep[0] for ep in episodes])
    pos = np.zeros(n_ep, dtype=np.float64)
    eq_dn = np.ones(n_ep, dtype=np.float64)
    eq_raw = np.ones(n_ep, dtype=np.float64)
    max_eq = np.ones(n_ep, dtype=np.float64)
    max_dd = np.zeros(n_ep, dtype=np.float64)
    gross_dn = np.zeros(n_ep, dtype=np.float64)
    turnover = np.zeros(n_ep, dtype=np.float64)
    abs_pos = np.zeros(n_ep, dtype=np.float64)
    prev_ret = np.zeros(n_ep, dtype=np.float64)

    for step in range(max_steps):
        active = np.flatnonzero(step < (lens - 1))
        if len(active) == 0:
            break
        sobs = np.stack([episodes[i][1][step] for i in active])
        obs = np.empty((len(active), STATE_DIM), dtype=np.float32)
        obs[:, :N_STATIC] = sobs
        obs[:, N_STATIC] = pos[active].astype(np.float32)
        obs[:, N_STATIC + 1] = (np.tanh(pos[active] * prev_ret[active] * 100.0).astype(np.float32)
                                if step > 0 else 0.0)
        bars = np.array([episodes[i][4][step] for i in active], dtype=np.int16)
        rks = np.array([episodes[i][5][step] for i in active], dtype=np.float32)
        fwd_dn = np.array([episodes[i][2][step] for i in active], dtype=np.float64)
        fwd_raw = np.array([episodes[i][3][step] for i in active], dtype=np.float64)
        tgts = batch_act_fn(obs, bars, rks)
        is_last = (step == (lens[active] - 2))
        d_turn = np.abs(tgts - pos[active])
        d_close = np.where(is_last, np.abs(tgts), 0.0)
        cost = COST_RATE * (d_turn + d_close)
        step_gross_dn = tgts * fwd_dn
        eq_dn[active] *= (1.0 + step_gross_dn - cost)
        eq_raw[active] *= (1.0 + tgts * fwd_raw - cost)
        max_eq[active] = np.maximum(max_eq[active], eq_dn[active])
        max_dd[active] = np.maximum(max_dd[active], 1.0 - eq_dn[active] / max_eq[active])
        gross_dn[active] += step_gross_dn
        turnover[active] += d_turn + d_close
        abs_pos[active] += np.abs(tgts)
        prev_ret[active] = fwd_dn
        pos[active] = np.where(is_last, 0.0, tgts)

    r = pd.DataFrame({
        "date": dates, "net_dn": eq_dn - 1.0, "net_raw": eq_raw - 1.0,
        "gross_dn": gross_dn, "dd": max_dd, "turnover": turnover,
        "abs_pos": abs_pos / (lens - 1),
    })
    daily_dn = r.groupby("date")["net_dn"].mean()
    daily_raw = r.groupby("date")["net_raw"].mean()
    daily_gross = r.groupby("date")["gross_dn"].mean()
    act = r[r["abs_pos"] > 0]
    act_daily = act.groupby("date")["net_dn"].mean() if len(act) else pd.Series([0.0])
    sh = lambda s: float(s.mean() / (s.std() + 1e-12) * np.sqrt(252))
    return {
        "net_sharpe": sh(daily_dn),
        "raw_net_sharpe": sh(daily_raw),
        "gross_sharpe": sh(daily_gross),
        "mean_net_bp": float(r["net_dn"].mean() * 1e4),
        "mean_gross_bp": float(r["gross_dn"].mean() * 1e4),
        "active_net_bp": float(act["net_dn"].mean() * 1e4) if len(act) else 0.0,
        "active_sharpe": sh(act_daily) if len(act) else 0.0,
        "active_syms_per_day": float(len(act) / max(1, r["date"].nunique())),
        "max_intraday_dd": float(r["dd"].max()),
        "avg_turnover": float(r["turnover"].mean()),
        "avg_abs_pos": float(r["abs_pos"].mean()),
        "n_eps": int(len(r)),
    }


def report(name):
    v = results[name]
    log(f"{name:10s}: val sharpe {v['val']['net_sharpe']:+6.2f} (raw {v['val']['raw_net_sharpe']:+6.2f}, gross {v['val']['gross_sharpe']:+6.2f}) | "
        f"test sharpe {v['test']['net_sharpe']:+6.2f} (raw {v['test']['raw_net_sharpe']:+6.2f}, "
        f"act_net {v['test']['active_net_bp']:+.2f}bp, syms/d {v['test']['active_syms_per_day']:.1f}, "
        f"turn {v['test']['avg_turnover']:.3f})")


# ---- Baselines ----
def threshold_batch_fn(obs, bars, rks):
    tgts = np.where(rks >= 0.9, 1.0, np.where(rks <= 0.1, -1.0, 0.0))
    return np.where(bars >= BARS_PER_DAY - 1, 0.0, tgts)


def bar5_top5_batch_fn(obs, bars, rks):
    tgts = np.where(rks >= 0.95, 1.0, np.where(rks <= 0.05, -1.0, 0.0))
    return np.where(bars == BARS_PER_DAY - 2, tgts, 0.0)


def bar5_top2_batch_fn(obs, bars, rks):
    tgts = np.where(rks >= 0.98, 1.0, np.where(rks <= 0.02, -1.0, 0.0))
    return np.where(bars == BARS_PER_DAY - 2, tgts, 0.0)


for bname, bfn in (
    ("threshold", threshold_batch_fn),
    ("bar5_top5", bar5_top5_batch_fn),
    ("bar5_top2", bar5_top2_batch_fn),
):
    results[bname] = {"val": run_split_batched(val_eps, bfn), "test": run_split_batched(test_eval, bfn)}
    save()
    report(bname)


# ---- CEM: linear policy + deadband on 13-dim state ----
def cem_batch_fn(c):
    def fn(obs, bars, rks):
        raw = np.clip(obs @ c, -1.0, 1.0)
        tgts = np.where(np.abs(raw) < DEADBAND, 0.0,
                        np.sign(raw) * (np.abs(raw) - DEADBAND) / (1.0 - DEADBAND))
        return np.where(bars >= BARS_PER_DAY - 1, 0.0, tgts)
    return fn


def cem_train(iters=20, pop=64, elite=12):
    rng = np.random.default_rng(0)
    n = min(args.cem_episodes, len(train_eps))
    fit_eps = [train_eps[i] for i in sorted(rng.choice(len(train_eps), n, replace=False))]
    th, sd = np.zeros(STATE_DIM, dtype=np.float32), np.ones(STATE_DIM, dtype=np.float32) * 0.5
    for it in range(iters):
        cand = th[None, :] + rng.standard_normal((pop, STATE_DIM)).astype(np.float32) * sd
        fits = [run_split_batched(fit_eps, cem_batch_fn(c))["net_sharpe"] for c in cand]
        top = np.argsort(fits)[-elite:]
        th = cand[top].mean(axis=0)
        sd = cand[top].std(axis=0) * 0.7 + 0.02
        log(f"cem iter {it:2d}: elite sharpe {max(fits):+.2f}")
    return th


theta = cem_train()
(OUT / "cem_theta.json").write_text(json.dumps(theta.tolist()))
results["cem"] = {
    "val": run_split_batched(val_eps, cem_batch_fn(theta)),
    "test": run_split_batched(test_eval, cem_batch_fn(theta)),
}
save()
report("cem")

# ---- SB3 variants ----
import gymnasium as gym
from stable_baselines3 import A2C, PPO, SAC


class BaseRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episodes, discrete=False):
        super().__init__()
        self.eps = episodes
        self.discrete = discrete
        self._rng = np.random.default_rng(0)
        self.action_space = (gym.spaces.Discrete(3) if discrete
                             else gym.spaces.Box(-1.0, 1.0, (1,), np.float32))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)
        self.ep = self.eps[0]
        self.pos, self.step_i = 0.0, 0
        self.buf = np.empty(STATE_DIM, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.ep = self.eps[int(self._rng.integers(len(self.eps)))]
        self.pos, self.step_i = 0.0, 0
        return fill_obs(self.buf, self.ep[1], self.ep[2], 0.0, 0).copy(), {}

    def step(self, action):
        _, sobs, fwd_dn, _, bar, _ = self.ep
        n = len(fwd_dn)
        if self.discrete:
            tgt = 0.0 if bar[self.step_i] >= BARS_PER_DAY - 1 else float(int(action) - 1)
        else:
            tgt = apply_deadband(action[0], bar[self.step_i])
        d_turn = abs(tgt - self.pos)
        done = (self.step_i + 1) >= (n - 1)
        d_close = abs(tgt) if done else 0.0
        reward = (tgt * float(fwd_dn[self.step_i]) - COST_RATE * (d_turn + d_close)) * REWARD_SCALE
        self.pos = 0.0 if done else tgt
        self.step_i += 1
        obs = fill_obs(self.buf, sobs, fwd_dn, self.pos, min(self.step_i, n - 1)).copy()
        return obs, float(reward), bool(done), False, {}


def batch_eval_sb3(episodes, model, discrete=False):
    def fn(obs, bars, rks):
        a, _ = model.predict(obs, deterministic=True)
        if discrete:
            tgts = a.astype(np.float64) - 1.0
        else:
            raw = np.clip(a[:, 0], -1.0, 1.0)
            tgts = np.where(np.abs(raw) < DEADBAND, 0.0,
                            np.sign(raw) * (np.abs(raw) - DEADBAND) / (1.0 - DEADBAND))
        return np.where(bars >= BARS_PER_DAY - 1, 0.0, tgts)
    return run_split_batched(episodes, fn)


disc_env = BaseRLEnv(train_eps, discrete=True)
cont_env = BaseRLEnv(train_eps, discrete=False)

for kind, cls, env, disc, kw in (
    ("ppo", PPO, disc_env, True, dict(n_steps=2048, batch_size=512, ent_coef=0.002)),
    ("a2c", A2C, disc_env, True, dict(n_steps=128, ent_coef=0.002)),
    ("sac", SAC, cont_env, False, dict(buffer_size=200_000, batch_size=256,
                                      train_freq=(16, "step"), gradient_steps=1)),
):
    log(f"training {kind} ({args.timesteps} steps)")
    m = cls("MlpPolicy", env, verbose=0, seed=0, **kw)
    m.learn(total_timesteps=args.timesteps)
    m.save(OUT / f"{kind}_{args.tag}")
    results[kind] = {
        "val": batch_eval_sb3(val_eps, m, discrete=disc),
        "test": batch_eval_sb3(test_eval, m, discrete=disc),
    }
    save()
    report(kind)

log("DONE")
