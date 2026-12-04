"""Post-train NeoQuasar/Kronos-small (24.7M financial candlestick foundation model)
directly on 64-bar NSE hourly OHLCV sequences (step1-panel).

Runs a strict apples-to-apples ablation on Kaggle T4 GPU:
  - Stage A (2 epochs, Frozen Kronos-small backbone): linear/MLP probe on frozen K-line embeddings
  - Stage B (5 epochs, Post-trained Kronos-small): unfreeze last 4 Transformer blocks + RMSNorm + head
Evaluates Val 2025 & OOS Test 2026 Rank IC (1h, bar 5, 4h) and exports predictions_{val,test}.parquet.
"""
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

# 1. Install deps & clone shiyu-coder/Kronos
KRONOS_DIR = Path("/tmp/Kronos")
if not KRONOS_DIR.exists():
    log("Cloning shiyu-coder/Kronos & installing dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops==0.8.1", "huggingface_hub>=0.25", "safetensors"], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/shiyu-coder/Kronos.git", str(KRONOS_DIR)], check=True)
sys.path.insert(0, str(KRONOS_DIR))
from model import Kronos, KronosTokenizer  # noqa: E402

IN_ROOT = os.environ.get("PANEL_DIR", "/kaggle/input")
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
L = 64
CLIP = 5.0
BATCH = int(os.environ.get("BATCH", 512))
EVAL_BATCH = int(os.environ.get("EVAL_BATCH", 1024))
STRIDE = int(os.environ.get("STRIDE", 4))
EPOCHS_FROZEN = int(os.environ.get("EPOCHS_FROZEN", 1))
EPOCHS_POST = int(os.environ.get("EPOCHS_POST", 4))
UNFREEZE_BLOCKS = int(os.environ.get("UNFREEZE_BLOCKS", 4))
MAX_SYMBOLS = int(os.environ.get("MAX_SYMBOLS", 0))

torch.manual_seed(0)
np.random.seed(0)
dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
log(f"Device={dev}, STRIDE={STRIDE}, EPOCHS_FROZEN={EPOCHS_FROZEN}, EPOCHS_POST={EPOCHS_POST}")

def find(fname):
    hits = sorted(glob.glob(f"{IN_ROOT}/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname} not found under {IN_ROOT}")
    return hits[0]

# 2. Load step1-panel raw OHLCV + targets (strictly chronological)
cols = ["symbol", "time", "date", "bar_index", "split", "open", "high", "low", "close", "volume", "fwd_ret_1h", "fwd_ret_4h"]
log("Loading panel.parquet...")
df = pd.read_parquet(find("panel.parquet"), columns=cols)
df["time"] = pd.to_datetime(df["time"])
df["date"] = pd.to_datetime(df["date"]).dt.normalize()
df = df.sort_values(["symbol", "time"]).reset_index(drop=True)

for tgt in ("fwd_ret_1h", "fwd_ret_4h"):
    df[f"{tgt}_dn"] = (df[tgt] - df.groupby(["date", "bar_index"])[tgt].transform("mean")).astype(np.float32)

df["amount"] = (df["close"] * df["volume"]).astype(np.float32)
df["minute"] = df["time"].dt.minute.astype(np.int64)
df["hour"] = df["time"].dt.hour.astype(np.int64)
df["weekday"] = df["time"].dt.weekday.astype(np.int64)
df["day"] = df["time"].dt.day.astype(np.int64)
df["month"] = df["time"].dt.month.astype(np.int64)

syms = sorted(df["symbol"].unique())
if MAX_SYMBOLS:
    syms = syms[:MAX_SYMBOLS]
    df = df[df["symbol"].isin(syms)].reset_index(drop=True)

SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
df["sc"] = df["split"].map(SPLIT_CODE).astype(np.int8)

FEAT_COLS = ["open", "high", "low", "close", "volume", "amount"]
TIME_COLS = ["minute", "hour", "weekday", "day", "month"]
OFFSETS = np.arange(-L + 1, 1, dtype=np.int64)[None, :]

# Flat contiguous arrays on CPU -> C-level vectorized slicing (10x faster than Python loop!)
X_ALL = np.nan_to_num(df[FEAT_COLS].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
S_ALL = df[TIME_COLS].to_numpy(np.int64)
Y1_ALL = df["fwd_ret_1h_dn"].to_numpy(np.float32)
Y4_ALL = df["fwd_ret_4h_dn"].to_numpy(np.float32)
BI_ALL = df["bar_index"].to_numpy(np.int16)
SYM_ALL = df["symbol"].to_numpy()
TIME_ALL = df["time"].to_numpy()
DATE_ALL = df["date"].to_numpy()

obs_cnt = df.groupby("symbol", sort=False).cumcount().to_numpy()
valid_win = obs_cnt >= (L - 1)
tr_idx = np.flatnonzero(valid_win & (df["sc"].to_numpy() == 0) & np.isfinite(Y1_ALL) & np.isfinite(Y4_ALL))[::STRIDE]
va_idx = np.flatnonzero(valid_win & (df["sc"].to_numpy() == 1))
te_idx = np.flatnonzero(valid_win & (df["sc"].to_numpy() == 2))
log(f"Symbols={df['symbol'].nunique()} | Windows: train(stride {STRIDE})={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")


def make_batch(idx_chunk):
    idx2d = idx_chunk[:, None] + OFFSETS
    seg = X_ALL[idx2d]  # (B, 64, 6)
    mu = seg.mean(axis=1, keepdims=True)
    sd = seg.std(axis=1, keepdims=True)
    xw = np.clip((seg - mu) / (sd + 1e-5), -CLIP, CLIP)
    sw = S_ALL[idx2d]   # (B, 64, 5)
    return (
        torch.from_numpy(xw).to(dev, non_blocking=True),
        torch.from_numpy(sw).to(dev, non_blocking=True),
        torch.from_numpy(Y1_ALL[idx_chunk]).to(dev, non_blocking=True),
        torch.from_numpy(Y4_ALL[idx_chunk]).to(dev, non_blocking=True),
    )


# 3. Load pretrained NeoQuasar/Kronos-Tokenizer-base + Kronos-small (24.7M)
log("Loading NeoQuasar/Kronos-Tokenizer-base and NeoQuasar/Kronos-small...")
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(dev).eval()
for p in tokenizer.parameters():
    p.requires_grad_(False)

kronos = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(dev)
d_mod = kronos.d_model
log(f"Kronos-small loaded: d_model={d_mod}, n_layers={kronos.n_layers}, params={sum(p.numel() for p in kronos.parameters())/1e6:.2f}M")


class KronosForecaster(nn.Module):
    def __init__(self, backbone: Kronos, d_model: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 256),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.out1 = nn.Linear(256, 1)
        self.out4 = nn.Linear(256, 1)

    def forward(self, s1_ids, s2_ids, stamp):
        _, ctx = self.backbone.decode_s1(s1_ids, s2_ids, stamp=stamp)
        feat = torch.cat([ctx[:, -1, :], ctx.mean(dim=1)], dim=-1)
        h = self.head(feat)
        return self.out1(h).squeeze(-1), self.out4(h).squeeze(-1)


model = KronosForecaster(kronos, d_mod).to(dev)
hub = nn.HuberLoss(delta=0.01)


def eval_split(idx_arr, desc="val"):
    model.eval()
    p1_all, p4_all = [], []
    with torch.no_grad():
        for i in range(0, len(idx_arr), EVAL_BATCH):
            chunk = idx_arr[i:i + EVAL_BATCH]
            xw, sw, _, _ = make_batch(chunk)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                toks = tokenizer.encode(xw, half=True)
                o1, o4 = model(toks[0], toks[1], sw)
            p1_all.append(o1.float().cpu().numpy())
            p4_all.append(o4.float().cpu().numpy())

    ev = pd.DataFrame({
        "symbol": SYM_ALL[idx_arr], "time": TIME_ALL[idx_arr], "date": DATE_ALL[idx_arr],
        "bar_index": BI_ALL[idx_arr].astype(int),
        "y1": Y1_ALL[idx_arr], "y4": Y4_ALL[idx_arr],
        "pred_1h": np.concatenate(p1_all), "pred_4h": np.concatenate(p4_all),
    })

    def _ic(sub, pcol, ycol):
        s = sub[["date", "bar_index", pcol, ycol]].dropna().copy()
        s["_rp"] = s.groupby(["date", "bar_index"])[pcol].rank()
        s["_ry"] = s.groupby(["date", "bar_index"])[ycol].rank()
        bic = s.groupby(["date", "bar_index"]).apply(
            lambda g: g["_rp"].corr(g["_ry"]) if len(g) > 2 else np.nan, include_groups=False).dropna()
        dic = bic.groupby(level=0).mean()
        return float(dic.mean()), float(dic.mean() / (dic.std() + 1e-12))

    ic1, ir1 = _ic(ev, "pred_1h", "y1")
    icb5, irb5 = _ic(ev[ev["bar_index"] == 5], "pred_1h", "y1")
    ic4, ir4 = _ic(ev, "pred_4h", "y4")
    metrics = {"ic_1h": ic1, "icir_1h": ir1, "ic_b5": icb5, "icir_b5": irb5, "ic_4h": ic4, "icir_4h": ir4}
    log(f"  EVAL [{desc}]: 1h={ic1:+.4f} ({ir1:.2f}) | b5={icb5:+.4f} ({irb5:.2f}) | 4h={ic4:+.4f} ({ir4:.2f})")
    return metrics, ev[["symbol", "time", "pred_1h", "pred_4h"]]


def run_stage(stage_name, epochs, lr_backbone, lr_head, unfreeze_n):
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    if unfreeze_n > 0:
        for blk in model.backbone.transformer[-unfreeze_n:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in model.backbone.norm.parameters():
            p.requires_grad_(True)
    param_groups = [{"params": list(model.head.parameters()) + list(model.out1.parameters()) + list(model.out4.parameters()), "lr": lr_head}]
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": lr_backbone})
    log(f"=== {stage_name}: epochs={epochs}, trainable_backbone_params={sum(p.numel() for p in bb_params)/1e6:.2f}M ===")

    opt = torch.optim.AdamW(param_groups, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    best_ic, best_sd, best_metrics, best_val_df = -9e9, None, None, None
    rng = np.random.default_rng(0 if unfreeze_n == 0 else 42)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_idx))
        tot_loss, n_steps = 0.0, 0
        ep_t0 = time.time()
        for i in range(0, len(perm), BATCH):
            chunk = tr_idx[perm[i:i + BATCH]]
            xw, sw, y1t, y4t = make_batch(chunk)
            with torch.no_grad():
                toks = tokenizer.encode(xw, half=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                p1, p4 = model(toks[0], toks[1], sw)
                loss = hub(p1, y1t) + 0.7 * hub(p4, y4t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {stage_name} ep={ep} step={n_steps}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()); n_steps += 1
            if n_steps == 200:
                total_steps = (len(perm) + BATCH - 1) // BATCH
                eta = (time.time() - ep_t0) / 200 * total_steps
                log(f"    {stage_name} ep {ep} step 200/{total_steps} loss={tot_loss/200:.6f} est_ep_s={eta:.1f}s")
        sched.step()
        log(f"  {stage_name} ep {ep}/{epochs}: train_loss={tot_loss/max(n_steps,1):.6f} ({time.time()-ep_t0:.1f}s)")
        m, vdf = eval_split(va_idx, f"{stage_name}_ep{ep}_val")
        if m["ic_1h"] > best_ic:
            best_ic, best_metrics, best_val_df = m["ic_1h"], m, vdf
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return best_metrics, best_val_df, best_sd


# Stage A: Frozen Kronos-small backbone + trainable regression head
m_frozen, vdf_frozen, sd_frozen = run_stage("StageA_Frozen", EPOCHS_FROZEN, 0.0, 1e-3, 0)

# Stage B: Post-train last N blocks + head from Stage A initialization
model.load_state_dict({k: v.to(dev) for k, v in sd_frozen.items()})
m_post, vdf_post, sd_post = run_stage("StageB_PostTrain", EPOCHS_POST, 4e-5, 3e-4, UNFREEZE_BLOCKS)

# Pick overall Val winner and evaluate OOS Test 2026 ONCE
if m_post["ic_1h"] >= m_frozen["ic_1h"]:
    best_name, val_best, val_df_best, win_sd = "StageB_PostTrain", m_post, vdf_post, sd_post
else:
    best_name, val_best, val_df_best, win_sd = "StageA_Frozen", m_frozen, vdf_frozen, sd_frozen

model.load_state_dict({k: v.to(dev) for k, v in win_sd.items()})
test_best, test_df_best = eval_split(te_idx, f"{best_name}_test")

val_df_best.to_parquet(WORK / "predictions_val.parquet", index=False)
test_df_best.to_parquet(WORK / "predictions_test.parquet", index=False)
torch.save(win_sd, WORK / "kronos_nse_model.pt")
res = {
    "model": "NeoQuasar/Kronos-small",
    "params_M": round(sum(p.numel() for p in kronos.parameters()) / 1e6, 2),
    "best_stage": best_name,
    "frozen_val": m_frozen,
    "post_val": m_post,
    "val": val_best,
    "test": test_best,
    "runtime_s": round(time.time() - t0, 1),
}
(WORK / "results.json").write_text(json.dumps(res, indent=2))
log(f"DONE: {json.dumps(res, indent=2)}")
