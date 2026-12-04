"""Train & evaluate NeoQuasar/Kronos-small (or Kronos-base) on bar-5 64-bar NSE OHLCV windows (CUDA T4 / MPS / CPU).

Three-phase fast pipeline:
  Phase 1: Pre-tokenize 64-bar OHLCV sequences for bar_index == 5 once via Kronos-Tokenizer-base.
  Phase 2 (Stage A - Frozen): Extract frozen Kronos embeddings once; fit MLP (KronosHead), Ridge,
           and PCA-128 LightGBM probes; select best Frozen probe on Val 2025 liquid bar-5 Rank IC.
  Phase 3 (Stage B - Post-Trained): Unfreeze last N Transformer blocks + norm + Stage-A MLP head and
           post-train end-to-end on liquid bar-5 train windows; evaluate Val 2025 & OOS Test 2026.
"""
import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

KRONOS_DIR = Path("/tmp/Kronos")
if not KRONOS_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/shiyu-coder/Kronos.git", str(KRONOS_DIR)], check=True)
if str(KRONOS_DIR) not in sys.path:
    sys.path.insert(0, str(KRONOS_DIR))
from model import Kronos, KronosTokenizer  # noqa: E402

L = 64
CLIP = 5.0
FEAT_COLS = ["open", "high", "low", "close", "volume", "amount"]
TIME_COLS = ["minute", "hour", "weekday", "day", "month"]
OFFSETS = np.arange(-L + 1, 1, dtype=np.int64)[None, :]

t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


class KronosHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 256),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.out1 = nn.Linear(256, 1)
        self.out4 = nn.Linear(256, 1)

    def forward(self, feat: torch.Tensor):
        h = self.head(feat)
        return self.out1(h).squeeze(-1), self.out4(h).squeeze(-1)


class KronosForecaster(nn.Module):
    def __init__(self, backbone: Kronos, head_mod: KronosHead):
        super().__init__()
        self.backbone = backbone
        self.head = head_mod.head
        self.out1 = head_mod.out1
        self.out4 = head_mod.out4

    def forward(self, s1_ids: torch.Tensor, s2_ids: torch.Tensor, stamp: torch.Tensor):
        _, ctx = self.backbone.decode_s1(s1_ids, s2_ids, stamp=stamp)
        feat = torch.cat([ctx[:, -1, :], ctx.mean(dim=1)], dim=-1)
        h = self.head(feat)
        return self.out1(h).squeeze(-1), self.out4(h).squeeze(-1)


def compute_rank_ic(dates, pcol_vals, ycol_vals, mask=None) -> tuple[float, float, int]:
    sub = pd.DataFrame({"date": dates, "p": pcol_vals, "y": ycol_vals})
    if mask is not None:
        sub = sub[mask]
    sub = sub.dropna()
    if len(sub) == 0:
        return 0.0, 0.0, 0
    sub["_rp"] = sub.groupby("date")["p"].rank()
    sub["_ry"] = sub.groupby("date")["y"].rank()
    dic = (
        sub.groupby("date")
        .apply(lambda g: g["_rp"].corr(g["_ry"]) if len(g) > 5 else np.nan, include_groups=False)
        .dropna()
    )
    if len(dic) == 0:
        return 0.0, 0.0, 0
    return float(dic.mean()), float(dic.mean() / (dic.std() + 1e-12)), int(len(dic))


def eval_arrays(dates, liq_mask, y1, y4, p1, p4, tag: str) -> dict:
    ic1_all, ir1_all, nd_all = compute_rank_ic(dates, p1, y1)
    ic1_liq, ir1_liq, nd_liq = compute_rank_ic(dates, p1, y1, liq_mask)
    ic4_liq, ir4_liq, _ = compute_rank_ic(dates, p4, y4, liq_mask)
    ic4_all, ir4_all, _ = compute_rank_ic(dates, p4, y4)
    log(
        f"  EVAL [{tag}]: b5_liq_1h={ic1_liq:+.4f} ({ir1_liq:.2f}, {nd_liq}d) "
        f"| b5_all_1h={ic1_all:+.4f} ({ir1_all:.2f}, {nd_all}d) "
        f"| b5_liq_4h={ic4_liq:+.4f} ({ir4_liq:.2f})"
    )
    return {
        "ic_1h_liq": ic1_liq,
        "icir_1h_liq": ir1_liq,
        "ic_1h_all": ic1_all,
        "icir_1h_all": ir1_all,
        "ic_4h_liq": ic4_liq,
        "icir_4h_liq": ir4_liq,
        "ic_4h_all": ic4_all,
        "icir_4h_all": ir4_all,
        "n_days_liq": nd_liq,
    }


def prepare_or_load_tokens(panel_path: Path, cache_path: Path, max_symbols: int, tok_batch: int, dev: str):
    if cache_path.exists():
        log(f"Loading existing Phase-1 token cache: {cache_path}")
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    cols = [
        "symbol", "time", "date", "bar_index", "split",
        "open", "high", "low", "close", "volume",
        "log_ret_1h", "fwd_ret_1h", "fwd_ret_4h",
    ]
    log(f"Loading {panel_path} ...")
    df = pd.read_parquet(panel_path, columns=cols)
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values(["symbol", "time"]).reset_index(drop=True)

    if max_symbols > 0:
        syms = sorted(df["symbol"].unique())[:max_symbols]
        df = df[df["symbol"].isin(syms)].reset_index(drop=True)

    for tgt in ("fwd_ret_1h", "fwd_ret_4h"):
        df[f"{tgt}_dn"] = (df[tgt] - df.groupby(["date", "bar_index"])[tgt].transform("mean")).astype(np.float32)

    df["amount"] = (df["close"] * df["volume"]).astype(np.float32)
    df["minute"] = df["time"].dt.minute.astype(np.int8)
    df["hour"] = df["time"].dt.hour.astype(np.int8)
    df["weekday"] = df["time"].dt.day_of_week.astype(np.int8)
    df["day"] = df["time"].dt.day.astype(np.int8)
    df["month"] = df["time"].dt.month.astype(np.int8)

    sc = df["split"].map({"train": 0, "val": 1, "test": 2}).to_numpy(np.int8)
    X_ALL = np.nan_to_num(df[FEAT_COLS].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    S_ALL = df[TIME_COLS].to_numpy(np.int8)
    Y1_ALL = df["fwd_ret_1h_dn"].to_numpy(np.float32)
    Y4_ALL = df["fwd_ret_4h_dn"].to_numpy(np.float32)
    BI_ALL = df["bar_index"].to_numpy(np.int16)

    turn_rs = df["amount"].to_numpy(np.float32)
    hi = df["high"].to_numpy(np.float32)
    lo = df["low"].to_numpy(np.float32)
    lr1 = df["log_ret_1h"].to_numpy(np.float32)
    y1_raw = df["fwd_ret_1h"].to_numpy(np.float32)
    LIQ_ALL = (turn_rs >= 2e7) & (hi > lo) & (np.abs(lr1) > 1e-6) & (np.abs(np.nan_to_num(y1_raw, nan=0.0)) <= 0.25)

    obs_cnt = df.groupby("symbol", sort=False).cumcount().to_numpy()
    valid_b5 = (obs_cnt >= (L - 1)) & (BI_ALL == 5)
    tr_idx = np.flatnonzero(valid_b5 & (sc == 0) & np.isfinite(Y1_ALL) & np.isfinite(Y4_ALL) & LIQ_ALL)
    va_idx = np.flatnonzero(valid_b5 & (sc == 1))
    te_idx = np.flatnonzero(valid_b5 & (sc == 2))
    sel = np.concatenate([tr_idx, va_idx, te_idx])
    split_tag = np.concatenate([
        np.zeros(len(tr_idx), dtype=np.int8),
        np.ones(len(va_idx), dtype=np.int8),
        np.full(len(te_idx), 2, dtype=np.int8),
    ])
    log(
        f"Phase 1: symbols={df['symbol'].nunique()} | target windows (bar_index==5, 64-bar lookback): "
        f"train_liq={len(tr_idx):,}, val_all={len(va_idx):,} (liq={int(LIQ_ALL[va_idx].sum()):,}), "
        f"test_all={len(te_idx):,} (liq={int(LIQ_ALL[te_idx].sum()):,}), total={len(sel):,}"
    )

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(dev).eval()
    for p in tokenizer.parameters():
        p.requires_grad_(False)

    n = len(sel)
    s1_arr = np.empty((n, L), dtype=np.int16)
    s2_arr = np.empty((n, L), dtype=np.int16)
    sw_arr = np.empty((n, L, 5), dtype=np.int8)

    p1_t0 = time.time()
    n_batches = (n + tok_batch - 1) // tok_batch
    with torch.no_grad():
        for b_i, start in enumerate(range(0, n, tok_batch), start=1):
            end = min(start + tok_batch, n)
            chunk = sel[start:end]
            idx2d = chunk[:, None] + OFFSETS
            seg = X_ALL[idx2d]
            mu = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True)
            xw = np.clip((seg - mu) / (sd + 1e-5), -CLIP, CLIP)
            xt = torch.from_numpy(xw).to(dev)
            toks = tokenizer.encode(xt, half=True)
            s1_arr[start:end] = toks[0].cpu().numpy().astype(np.int16)
            s2_arr[start:end] = toks[1].cpu().numpy().astype(np.int16)
            sw_arr[start:end] = S_ALL[idx2d]
            if b_i % 400 == 0 or b_i == n_batches:
                rate = end / max(time.time() - p1_t0, 1e-6)
                log(f"  Phase 1 encode {b_i}/{n_batches} ({end:,}/{n:,}) | {rate:.0f} win/s")

    sym_sel = df["symbol"].iloc[sel].to_numpy(dtype="S32")
    time_ns = df["time"].iloc[sel].to_numpy(dtype="datetime64[ns]").view(np.int64)
    date_ns = df["date"].iloc[sel].to_numpy(dtype="datetime64[ns]").view(np.int64)

    payload = {
        "s1": s1_arr,
        "s2": s2_arr,
        "sw": sw_arr,
        "split": split_tag,
        "liq": LIQ_ALL[sel],
        "y1": Y1_ALL[sel],
        "y4": Y4_ALL[sel],
        "sym": sym_sel,
        "time_ns": time_ns,
        "date_ns": date_ns,
    }
    np.savez_compressed(cache_path, **payload)
    log(f"Saved Phase-1 token cache ({cache_path.stat().st_size / 1e6:.1f} MB) -> {cache_path}")
    return payload


def extract_or_load_frozen_embs(tok_data: dict, emb_cache: Path, kronos: Kronos, fwd_batch: int, dev: str):
    if emb_cache.exists():
        log(f"Loading existing Phase-2 frozen embedding cache: {emb_cache}")
        d = np.load(emb_cache, allow_pickle=False)
        return d["emb"]

    s1, s2, sw = tok_data["s1"], tok_data["s2"], tok_data["sw"]
    n = len(s1)
    d_mod = kronos.d_model
    emb = np.empty((n, d_mod * 2), dtype=np.float16)

    kronos.eval()
    for p in kronos.parameters():
        p.requires_grad_(False)

    p2_t0 = time.time()
    n_batches = (n + fwd_batch - 1) // fwd_batch
    log(f"Phase 2: Extracting frozen embeddings for {n:,} windows (batch={fwd_batch}, dev={dev})...")
    with torch.no_grad():
        for b_i, start in enumerate(range(0, n, fwd_batch), start=1):
            end = min(start + fwd_batch, n)
            t_s1 = torch.from_numpy(s1[start:end].astype(np.int64)).to(dev)
            t_s2 = torch.from_numpy(s2[start:end].astype(np.int64)).to(dev)
            t_sw = torch.from_numpy(sw[start:end].astype(np.int64)).to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                _, ctx = kronos.decode_s1(t_s1, t_s2, stamp=t_sw)
                feat = torch.cat([ctx[:, -1, :], ctx.mean(dim=1)], dim=-1)
            arr = feat.float().cpu().numpy()
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite frozen embedding at batch {b_i}")
            emb[start:end] = arr.astype(np.float16)
            if b_i % 200 == 0 or b_i == n_batches:
                rate = end / max(time.time() - p2_t0, 1e-6)
                eta = (n - end) / max(rate, 1e-6)
                log(f"  Phase 2 frozen fwd {b_i}/{n_batches} ({end:,}/{n:,}) | {rate:.0f} win/s | ETA {eta:.0f}s")

    np.savez(emb_cache, emb=emb)
    log(f"Saved Phase-2 frozen embedding cache ({emb_cache.stat().st_size / 1e6:.1f} MB) -> {emb_cache}")
    return emb


def fit_frozen_probes(emb: np.ndarray, tok_data: dict, d_mod: int, dev: str, seed: int, out_dir: Path):
    split = tok_data["split"]
    liq = tok_data["liq"]
    y1 = tok_data["y1"]
    y4 = tok_data["y4"]
    dates = tok_data["date_ns"]

    tr_m = split == 0
    va_m = split == 1
    te_m = split == 2
    d_va = dates[va_m]
    d_te = dates[te_m]
    liq_va = liq[va_m]
    liq_te = liq[te_m]
    y1_va, y4_va = y1[va_m], y4[va_m]
    y1_te, y4_te = y1[te_m], y4[te_m]

    y1_tr = y1[tr_m]
    y4_tr = y4[tr_m]

    # --- A2 First (zero float32 RAM copy!): KronosHead MLP on float16 cached embeddings ---
    log("Phase 2A: Training Frozen KronosHead MLP (25 epochs on cached embeddings)...")
    torch.manual_seed(seed)
    head_mod = KronosHead(d_mod).to(dev)
    opt = torch.optim.AdamW(head_mod.parameters(), lr=1e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    hub = nn.HuberLoss(delta=0.01)

    emb_tr_h = emb[tr_m]
    emb_va_h = emb[va_m]
    emb_te_h = emb[te_m]

    best_mlp = {"val_ic": -9e9}
    rng = np.random.default_rng(seed)
    bs_mlp = 512
    n_tr = len(emb_tr_h)
    for ep in range(1, 26):
        head_mod.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, bs_mlp):
            idx = perm[s:s + bs_mlp]
            xb = torch.from_numpy(emb_tr_h[idx].astype(np.float32)).to(dev)
            yb1 = torch.from_numpy(y1_tr[idx]).to(dev)
            yb4 = torch.from_numpy(y4_tr[idx]).to(dev)
            opt.zero_grad(set_to_none=True)
            o1, o4 = head_mod(xb)
            loss = hub(o1, yb1) + 0.7 * hub(o4, yb4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_mod.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in (5, 10, 15, 20, 25):
            head_mod.eval()
            with torch.no_grad():
                p1_va_l, p4_va_l = [], []
                for s in range(0, len(emb_va_h), 8192):
                    o1, o4 = head_mod(torch.from_numpy(emb_va_h[s:s + 8192].astype(np.float32)).to(dev))
                    p1_va_l.append(o1.cpu().numpy())
                    p4_va_l.append(o4.cpu().numpy())
                p1_va = np.concatenate(p1_va_l)
                p4_va = np.concatenate(p4_va_l)
            m_va = eval_arrays(d_va, liq_va, y1_va, y4_va, p1_va, p4_va, f"Frozen_MLP_ep{ep}")
            if m_va["ic_1h_liq"] > best_mlp["val_ic"]:
                best_mlp = {
                    "val_ic": m_va["ic_1h_liq"],
                    "epoch": ep,
                    "val_metrics": m_va,
                    "p1_va": p1_va,
                    "p4_va": p4_va,
                    "sd": {k: v.cpu().clone() for k, v in head_mod.state_dict().items()},
                }

    head_mod.load_state_dict({k: v.to(dev) for k, v in best_mlp["sd"].items()})
    head_mod.eval()
    with torch.no_grad():
        p1_te_l, p4_te_l = [], []
        for s in range(0, len(emb_te_h), 8192):
            o1, o4 = head_mod(torch.from_numpy(emb_te_h[s:s + 8192].astype(np.float32)).to(dev))
            p1_te_l.append(o1.cpu().numpy())
            p4_te_l.append(o4.cpu().numpy())
    best_mlp["p1_te"] = np.concatenate(p1_te_l)
    best_mlp["p4_te"] = np.concatenate(p4_te_l)
    del head_mod, opt, sched, emb_tr_h, emb_va_h, emb_te_h
    gc.collect()

    # --- Standardize in-place sequentially (keeps peak float32 RAM ~1.5 GB) ---
    log("Phase 2B: Fitting Frozen Ridge probes (alpha sweep on Val 2025)...")
    Z_tr = emb[tr_m].astype(np.float32)
    mu = Z_tr.mean(axis=0, keepdims=True)
    sd = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr -= mu
    Z_tr /= sd
    XtX = (Z_tr.T @ Z_tr).astype(np.float64)
    XtY1 = (Z_tr.T @ y1_tr).astype(np.float64)
    XtY4 = (Z_tr.T @ y4_tr).astype(np.float64)
    eye = np.eye(XtX.shape[0], dtype=np.float64)

    _, eigvecs = np.linalg.eigh(XtX)
    top_k = eigvecs[:, -128:][:, ::-1].astype(np.float32)
    P_tr = Z_tr @ top_k
    del Z_tr
    gc.collect()

    Z_va = emb[va_m].astype(np.float32)
    Z_va -= mu
    Z_va /= sd
    P_va = Z_va @ top_k

    Z_te = emb[te_m].astype(np.float32)
    Z_te -= mu
    Z_te /= sd
    P_te = Z_te @ top_k

    best_ridge = {"val_ic": -9e9}
    for alpha in (1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6):
        w1 = np.linalg.solve(XtX + alpha * eye, XtY1).astype(np.float32)
        w4 = np.linalg.solve(XtX + alpha * eye, XtY4).astype(np.float32)
        p1_va = Z_va @ w1
        p4_va = Z_va @ w4
        m_va = eval_arrays(d_va, liq_va, y1_va, y4_va, p1_va, p4_va, f"Frozen_Ridge_a={int(alpha)}")
        if m_va["ic_1h_liq"] > best_ridge["val_ic"]:
            best_ridge = {
                "val_ic": m_va["ic_1h_liq"],
                "alpha": alpha,
                "val_metrics": m_va,
                "p1_va": p1_va,
                "p4_va": p4_va,
                "p1_te": Z_te @ w1,
                "p4_te": Z_te @ w4,
            }
    del Z_va, Z_te
    gc.collect()

    # --- A3: LightGBM on top-128 exact covariance eigenvectors (isolated child process to avoid dual libomp) ---
    log("Phase 2C: Fitting Frozen LightGBM on top-128 covariance PCs (isolated subprocess)...")

    pca_tmp = out_dir / "_pca128_tmp.npz"
    lgb_out = out_dir / "_lgb128_preds.npz"
    np.savez(
        pca_tmp,
        P_tr=P_tr, P_va=P_va, P_te=P_te,
        y1_tr=y1[tr_m], y4_tr=y4[tr_m],
        y1_va=y1_va, y4_va=y4_va, liq_va=liq_va,
    )
    lgb_code = f"""
import numpy as np, lightgbm as lgb
d = np.load({str(pca_tmp)!r})
va_v1 = np.isfinite(d['y1_va']) & d['liq_va']
va_v4 = np.isfinite(d['y4_va']) & d['liq_va']
params = dict(objective='huber', alpha=0.01, metric='huber', learning_rate=0.03,
              num_leaves=31, min_data_in_leaf=100, bagging_fraction=0.8, bagging_freq=1,
              feature_fraction=0.5, lambda_l2=10.0, seed={seed}, num_threads=-1, verbosity=-1)
def fit_tgt(y_tr, y_va, mask):
    ds_tr = lgb.Dataset(d['P_tr'], label=y_tr)
    ds_va = lgb.Dataset(d['P_va'][mask], label=y_va[mask], reference=ds_tr)
    bst = lgb.train(params, ds_tr, num_boost_round=600, valid_sets=[ds_va],
                    callbacks=[lgb.early_stopping(40, verbose=False)])
    return (bst.predict(d['P_va']).astype(np.float32),
            bst.predict(d['P_te']).astype(np.float32))
p1_va, p1_te = fit_tgt(d['y1_tr'], d['y1_va'], va_v1)
p4_va, p4_te = fit_tgt(d['y4_tr'], d['y4_va'], va_v4)
np.savez({str(lgb_out)!r}, p1_va=p1_va, p4_va=p4_va, p1_te=p1_te, p4_te=p4_te)
"""
    subprocess.run([sys.executable, "-c", lgb_code], check=True)
    lgb_d = np.load(lgb_out)
    p1_va_lgb = lgb_d["p1_va"]
    p4_va_lgb = lgb_d["p4_va"]
    p1_te_lgb = lgb_d["p1_te"]
    p4_te_lgb = lgb_d["p4_te"]
    lgb_d.close()
    pca_tmp.unlink(missing_ok=True)
    lgb_out.unlink(missing_ok=True)

    m_va_lgb = eval_arrays(d_va, liq_va, y1_va, y4_va, p1_va_lgb, p4_va_lgb, "Frozen_LGBM_PCA128")
    best_lgb = {
        "val_ic": m_va_lgb["ic_1h_liq"],
        "val_metrics": m_va_lgb,
        "p1_va": p1_va_lgb,
        "p4_va": p4_va_lgb,
        "p1_te": p1_te_lgb,
        "p4_te": p4_te_lgb,
    }

    candidates = {"Ridge": best_ridge, "MLP": best_mlp, "LGBM_PCA128": best_lgb}
    win_name = max(candidates, key=lambda k: candidates[k]["val_ic"])
    win = candidates[win_name]
    log(f"StageA_Frozen Val Winner = {win_name} (Val liq 1h IC = {win['val_ic']:+.4f})")
    te_metrics = eval_arrays(d_te, liq_te, y1_te, y4_te, win["p1_te"], win["p4_te"], f"Frozen_{win_name}_TEST")
    if win_name != "MLP":
        eval_arrays(d_te, liq_te, y1_te, y4_te, best_mlp["p1_te"], best_mlp["p4_te"], "Frozen_MLP_TEST")

    summary = {
        "winner": win_name,
        "ridge_val": {**best_ridge["val_metrics"], "alpha": best_ridge["alpha"]},
        "mlp_val": {**best_mlp["val_metrics"], "best_epoch": best_mlp["epoch"]},
        "lgb_val": best_lgb["val_metrics"],
        "winner_val": win["val_metrics"],
        "winner_test": te_metrics,
    }
    return win, best_mlp, summary


def eval_post_model(model: KronosForecaster, tok_data: dict, mask: np.ndarray, eval_batch: int, dev: str, tag: str):
    s1 = tok_data["s1"][mask]
    s2 = tok_data["s2"][mask]
    sw = tok_data["sw"][mask]
    dates = tok_data["date_ns"][mask]
    liq = tok_data["liq"][mask]
    y1 = tok_data["y1"][mask]
    y4 = tok_data["y4"][mask]

    model.eval()
    p1_l, p4_l = [], []
    with torch.no_grad():
        for start in range(0, len(s1), eval_batch):
            end = min(start + eval_batch, len(s1))
            t_s1 = torch.from_numpy(s1[start:end].astype(np.int64)).to(dev)
            t_s2 = torch.from_numpy(s2[start:end].astype(np.int64)).to(dev)
            t_sw = torch.from_numpy(sw[start:end].astype(np.int64)).to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                o1, o4 = model(t_s1, t_s2, t_sw)
            p1_l.append(o1.float().cpu().numpy())
            p4_l.append(o4.float().cpu().numpy())
    p1 = np.concatenate(p1_l)
    p4 = np.concatenate(p4_l)
    metrics = eval_arrays(dates, liq, y1, y4, p1, p4, tag)
    return metrics, p1, p4


def post_train_stage_b(
    kronos: Kronos,
    mlp_sd: dict,
    tok_data: dict,
    d_mod: int,
    args,
    dev: str,
):
    head_mod = KronosHead(d_mod)
    head_mod.load_state_dict(mlp_sd)
    model = KronosForecaster(kronos, head_mod).to(dev)

    for p in model.backbone.parameters():
        p.requires_grad_(False)
    for blk in model.backbone.transformer[-args.unfreeze_blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for p in model.backbone.norm.parameters():
        p.requires_grad_(True)
    if dev == "mps":
        for blk in model.backbone.transformer:
            blk.self_attn.attn_dropout_p = 0.0

    head_params = list(model.head.parameters()) + list(model.out1.parameters()) + list(model.out4.parameters())
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    log(
        f"Phase 3 (StageB_PostTrain): epochs={args.epochs_post}, unfreeze_blocks={args.unfreeze_blocks}, "
        f"trainable_backbone={sum(p.numel() for p in bb_params)/1e6:.2f}M, head={sum(p.numel() for p in head_params)/1e6:.2f}M"
    )

    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head},
            {"params": bb_params, "lr": args.lr_backbone},
        ],
        weight_decay=0.02,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs_post, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    hub = nn.HuberLoss(delta=0.01)

    tr_mask = tok_data["split"] == 0
    va_mask = tok_data["split"] == 1
    te_mask = tok_data["split"] == 2
    s1_tr = tok_data["s1"][tr_mask]
    s2_tr = tok_data["s2"][tr_mask]
    sw_tr = tok_data["sw"][tr_mask]
    y1_tr = tok_data["y1"][tr_mask]
    y4_tr = tok_data["y4"][tr_mask]
    n_tr = len(s1_tr)

    rng = np.random.default_rng(args.seed + 42)
    best_ic = -9e9
    best_sd = None
    best_val_m = None
    best_va_preds = None
    epoch_history = []

    for ep in range(1, args.epochs_post + 1):
        model.train()
        perm = rng.permutation(n_tr)
        tot_loss = 0.0
        n_steps = 0
        ep_t0 = time.time()
        total_steps = (n_tr + args.train_batch - 1) // args.train_batch

        for start in range(0, n_tr, args.train_batch):
            idx = perm[start:start + args.train_batch]
            t_s1 = torch.from_numpy(s1_tr[idx].astype(np.int64)).to(dev)
            t_s2 = torch.from_numpy(s2_tr[idx].astype(np.int64)).to(dev)
            t_sw = torch.from_numpy(sw_tr[idx].astype(np.int64)).to(dev)
            yb1 = torch.from_numpy(y1_tr[idx]).to(dev)
            yb4 = torch.from_numpy(y4_tr[idx]).to(dev)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                o1, o4 = model(t_s1, t_s2, t_sw)
                loss = hub(o1, yb1) + 0.7 * hub(o4, yb4)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={n_steps}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            tot_loss += float(loss.item())
            n_steps += 1
            if n_steps % 100 == 0 or n_steps == total_steps:
                done = min(start + args.train_batch, n_tr)
                rate = done / max(time.time() - ep_t0, 1e-6)
                eta = (n_tr - done) / max(rate, 1e-6)
                log(
                    f"  StageB ep {ep}/{args.epochs_post} step {n_steps}/{total_steps} | "
                    f"loss={tot_loss/n_steps:.6f} | {rate:.0f} win/s | ep_ETA {eta:.0f}s"
                )
        sched.step()
        m_val, p1_va, p4_va = eval_post_model(model, tok_data, va_mask, args.eval_batch, dev, f"StageB_ep{ep}_VAL")
        epoch_history.append({"epoch": ep, "train_loss": tot_loss / max(n_steps, 1), "val": m_val})
        if m_val["ic_1h_liq"] > best_ic:
            best_ic = m_val["ic_1h_liq"]
            best_val_m = m_val
            best_va_preds = (p1_va, p4_va)
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    m_test, p1_te, p4_te = eval_post_model(model, tok_data, te_mask, args.eval_batch, dev, "StageB_PostTrain_TEST")
    return best_val_m, best_va_preds, m_test, (p1_te, p4_te), best_sd, epoch_history


def save_split_parquet(tok_data: dict, mask: np.ndarray, p1: np.ndarray, p4: np.ndarray, out_path: Path) -> None:
    df_out = pd.DataFrame({
        "symbol": np.char.decode(tok_data["sym"][mask], "utf-8"),
        "time": pd.to_datetime(tok_data["time_ns"][mask]),
        "pred_1h": p1.astype(np.float32),
        "pred_4h": p4.astype(np.float32),
    })
    df_out.to_parquet(out_path, index=False)
    log(f"Saved {len(df_out):,} rows -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/kaggle/step1_panel_out/panel.parquet")
    ap.add_argument("--out-dir", default="data/kaggle/m4_kronos_out")
    ap.add_argument("--model-id", default="NeoQuasar/Kronos-small")
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--tok-batch", type=int, default=256)
    ap.add_argument("--fwd-batch", type=int, default=256)
    ap.add_argument("--train-batch", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--epochs-post", type=int, default=4)
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase1-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    log(f"Device={dev} | model={args.model_id} | out_dir={out_dir} | max_symbols={args.max_symbols}")

    tok_data = prepare_or_load_tokens(
        Path(args.panel), out_dir / "b5_tokens_cache.npz", args.max_symbols, args.tok_batch, dev
    )
    if args.phase1_only:
        log("Phase 1 only complete; exiting cleanly.")
        return

    kronos = Kronos.from_pretrained(args.model_id).to(dev)
    d_mod = kronos.d_model
    log(f"Loaded {args.model_id} (d_model={d_mod}, n_layers={kronos.n_layers}, params={sum(p.numel() for p in kronos.parameters())/1e6:.2f}M)")

    emb = extract_or_load_frozen_embs(tok_data, out_dir / "b5_frozen_emb_cache.npz", kronos, args.fwd_batch, dev)
    win_frozen, best_mlp, frozen_summary = fit_frozen_probes(emb, tok_data, d_mod, dev, args.seed, out_dir)

    va_mask = tok_data["split"] == 1
    te_mask = tok_data["split"] == 2
    save_split_parquet(tok_data, va_mask, win_frozen["p1_va"], win_frozen["p4_va"], out_dir / "predictions_frozen_val.parquet")
    save_split_parquet(tok_data, te_mask, win_frozen["p1_te"], win_frozen["p4_te"], out_dir / "predictions_frozen_test.parquet")

    # Free numpy embedding cache memory before Stage B MPS training
    del emb

    post_val_m, post_va_preds, post_test_m, post_te_preds, post_sd, epoch_hist = post_train_stage_b(
        kronos, best_mlp["sd"], tok_data, d_mod, args, dev
    )
    save_split_parquet(tok_data, va_mask, post_va_preds[0], post_va_preds[1], out_dir / "predictions_post_val.parquet")
    save_split_parquet(tok_data, te_mask, post_te_preds[0], post_te_preds[1], out_dir / "predictions_post_test.parquet")
    torch.save(post_sd, out_dir / "kronos_b5_post.pt")

    if post_val_m["ic_1h_liq"] >= frozen_summary["winner_val"]["ic_1h_liq"]:
        best_stage = "StageB_PostTrain"
        best_val = post_val_m
        best_test = post_test_m
        save_split_parquet(tok_data, va_mask, post_va_preds[0], post_va_preds[1], out_dir / "predictions_val.parquet")
        save_split_parquet(tok_data, te_mask, post_te_preds[0], post_te_preds[1], out_dir / "predictions_test.parquet")
    else:
        best_stage = f"StageA_Frozen_{frozen_summary['winner']}"
        best_val = frozen_summary["winner_val"]
        best_test = frozen_summary["winner_test"]
        save_split_parquet(tok_data, va_mask, win_frozen["p1_va"], win_frozen["p4_va"], out_dir / "predictions_val.parquet")
        save_split_parquet(tok_data, te_mask, win_frozen["p1_te"], win_frozen["p4_te"], out_dir / "predictions_test.parquet")

    res = {
        "model": args.model_id,
        "params_M": round(sum(p.numel() for p in kronos.parameters()) / 1e6, 2),
        "target_bars": "bar_index == 5 (64-bar full hourly OHLCV lookback)",
        "best_stage": best_stage,
        "frozen": frozen_summary,
        "post_train_epochs": epoch_hist,
        "post_val": post_val_m,
        "post_test": post_test_m,
        "val": best_val,
        "test": best_test,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log(f"COMPLETE:\n{json.dumps(res, indent=2)}")


if __name__ == "__main__":
    main()
