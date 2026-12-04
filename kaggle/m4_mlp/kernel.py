"""M4 ANN / Residual MLP-Mixer ablation on step1-panel.

Exact ablation vs M4 Transformer Config 1 / M4 Looped / M4 LSTM:
- Same dataset, features, train-only scaler, demeaned targets, window L=64,
  BATCH=512, STRIDE=2, LR=5e-4, MAX_EPOCHS=12, HuberLoss(delta=0.01).
- Pure feed-forward ANN (no self-attention, no recurrence):
  Projects each time step and mixes across the L=64 window via learned temporal
  linear projections + last-bar skip + ticker embedding -> 4 Residual Pre-LN
  SiLU MLP blocks -> two heads (1h, 4h).

Output: WORK_DIR/{results.json, predictions_{val,test}.parquet, m4_mlp_model.pt}
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

IN_ROOT = os.environ.get("PANEL_DIR", "/kaggle/input")
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
L, D, N_BLOCKS = 64, 256, 4
K_TIME = 8
TICKER_DIM, BATCH, LR = 16, 512, 5e-4
STRIDE = int(os.environ.get("STRIDE", 2))
EVAL_BATCH = int(os.environ.get("EVAL_BATCH", 1024))
MAX_EPOCHS = int(os.environ.get("EPOCHS", 12))
MAX_SYMBOLS = int(os.environ.get("MAX_SYMBOLS", 0))

torch.manual_seed(0)

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

def find(fname):
    hits = sorted(glob.glob(f"{IN_ROOT}/**/{fname}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{fname}: nothing under {IN_ROOT}")
    return hits[0]

dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
log(f"device {dev}")
WORK.mkdir(parents=True, exist_ok=True)

panel = pd.read_parquet(find("panel.parquet"))
scaler = pd.read_parquet(find("scaler_params.parquet"))
FEATS = ["log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
         "bar_duration_mins", "minutes_since_prev_bar",
         "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
         "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
         "et_unavailable", "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
         "gd_conflict_share", "gd_poli_share"]
z = [c for c in FEATS if c in scaler.index]
panel[z] = (panel[z] - scaler["mean"].reindex(z)) / scaler["std"].reindex(z).replace(0, 1.0)
for tgt in ("fwd_ret_1h", "fwd_ret_4h"):
    panel[f"{tgt}_dn"] = panel[tgt] - panel.groupby(["date", "bar_index"])[tgt].transform("mean")
panel["time"] = pd.to_datetime(panel["time"])
panel = panel.sort_values(["symbol", "time"]).reset_index(drop=True)
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
panel["sc"] = panel["split"].map(SPLIT_CODE).astype("int8")
log(f"panel {len(panel)}")

syms = sorted(panel.symbol.unique())
if MAX_SYMBOLS:
    syms = syms[:MAX_SYMBOLS]
    panel = panel[panel.symbol.isin(syms)]
sym_id = {s: i for i, s in enumerate(syms)}

data, n_filled = {}, 0
for s, g in panel[panel.symbol.isin(syms)].groupby("symbol", sort=False):
    x = g[FEATS].to_numpy(np.float32)
    n_filled += int((~np.isfinite(x)).sum())
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    data[s] = (torch.tensor(x),
               torch.tensor(g["fwd_ret_1h_dn"].to_numpy(np.float32)),
               torch.tensor(g["fwd_ret_4h_dn"].to_numpy(np.float32)),
               torch.tensor(g["sc"].to_numpy(np.int8)),
               g[["time", "date"]].reset_index(drop=True))
log(f"data grouped: {len(data)} symbols; non-finite feature cells filled: {n_filled}")


class ResBlock(nn.Module):
    def __init__(self, d, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.Dropout(dropout),
        )

    def forward(self, h):
        return h + self.net(h)


class M4MLP(nn.Module):
    def __init__(self, n_feat, n_sym, win, d, n_blocks, k_time, ticker_dim):
        super().__init__()
        self.time_mix = nn.Linear(win, k_time)
        self.feat_in = nn.Linear(n_feat * (k_time + 1), d)
        self.ticker = nn.Embedding(n_sym, ticker_dim)
        nn.init.normal_(self.ticker.weight, std=0.02)
        self.tproj = nn.Linear(ticker_dim, d)
        self.blocks = nn.ModuleList([ResBlock(d, dropout=0.15) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(d)
        self.head1, self.head4 = nn.Linear(d, 1), nn.Linear(d, 1)

    def forward(self, x, tid):
        # x: [B, L, F] -> mix across lags -> [B, F * K_TIME] + last bar [B, F]
        tm = self.time_mix(x.transpose(1, 2)).reshape(x.shape[0], -1)
        inp = torch.cat([x[:, -1, :], tm], dim=-1)
        h = self.feat_in(inp) + self.tproj(self.ticker(tid))
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_out(h)
        return self.head1(h).squeeze(-1), self.head4(h).squeeze(-1)


model = M4MLP(len(FEATS), len(syms), L, D, N_BLOCKS, K_TIME, TICKER_DIM).to(dev)
n_par = sum(p.numel() for p in model.parameters())
log(f"model: {n_par/1e6:.2f}M params (ResMLP x{N_BLOCKS}, K_TIME={K_TIME})")
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
hub = nn.HuberLoss(delta=0.01)

def rank_ic(pred, y, dates):
    d = pd.DataFrame({"p": pred, "y": y,
                      "date": pd.to_datetime(pd.Series(dates)).dt.normalize()}).dropna()
    ics = [g["p"].rank().corr(g["y"].rank()) for _, g in d.groupby("date")
           if len(g) >= 10]
    ics = [i for i in ics if not np.isnan(i)]
    return (float(np.mean(ics)), float(np.mean(ics) / (np.std(ics) + 1e-12)),
            len(ics)) if ics else (np.nan, np.nan, 0)

def predict_split(split_code):
    model.eval()
    rows = []
    with torch.no_grad():
        for s in syms:
            Fx, y1, y4, sc, meta = data[s]
            if len(Fx) < L:
                continue
            idx = np.where(sc[L - 1:].numpy() == split_code)[0]
            if len(idx) == 0:
                continue
            tid = torch.tensor([sym_id[s]], device=dev)
            w = Fx.unfold(0, L, 1).transpose(1, 2)
            p1s, p4s = [], []
            for i in range(0, len(idx), EVAL_BATCH):
                xb = w[torch.as_tensor(idx[i:i + EVAL_BATCH])].to(dev)
                p1, p4 = model(xb, tid.expand(xb.shape[0]))
                p1s.append(p1.cpu().numpy())
                p4s.append(p4.cpu().numpy())
            sel = L - 1 + idx
            rows.append(pd.DataFrame({
                "symbol": s,
                "time": meta["time"].to_numpy()[sel],
                "date": meta["date"].to_numpy()[sel],
                "pred_1h": np.concatenate(p1s), "pred_4h": np.concatenate(p4s),
                "y1": y1.numpy()[sel], "y4": y4.numpy()[sel]}))
    if not rows:
        raise RuntimeError(f"no windows for split {split_code}")
    return pd.concat(rows, ignore_index=True)

def train_epoch(epoch):
    model.train()
    tot, nb, bad = 0.0, 0, 0
    order = list(data.keys())
    np.random.default_rng(epoch).shuffle(order)
    for s in order:
        Fx, y1, y4, sc, _ = data[s]
        if len(Fx) < L:
            continue
        tr_idx = np.where(sc[L - 1:].numpy() == 0)[0][::STRIDE]
        if len(tr_idx) == 0:
            continue
        tid = torch.tensor([sym_id[s]], device=dev)
        w = Fx.unfold(0, L, 1).transpose(1, 2)
        for i in range(0, len(tr_idx), BATCH):
            sel = tr_idx[i:i + BATCH]
            xb = w[torch.as_tensor(sel)].to(dev)
            yb1 = y1[L - 1 + sel].to(dev)
            yb4 = y4[L - 1 + sel].to(dev)
            m = ~(torch.isnan(yb1) | torch.isnan(yb4))
            if m.sum() < 8:
                continue
            p1, p4 = model(xb, tid.expand(xb.shape[0]))
            loss = (hub(p1[m], yb1[m]) + hub(p4[m], yb4[m])) / 2
            if not torch.isfinite(loss):
                bad += 1
                if bad > 3:
                    raise RuntimeError(f"non-finite loss at {s} batch {i}")
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * m.sum().item()
            nb += int(m.sum().item())
    sched.step()
    if nb == 0:
        raise RuntimeError("no trainable batches")
    return tot / nb

best_ic, hist = -9e9, []
ckpt = WORK / "m4_mlp_model.pt"
for epoch in range(1, MAX_EPOCHS + 1):
    tl = train_epoch(epoch)
    pv = predict_split(1)
    ic1 = rank_ic(pv.pred_1h.values, pv.y1.values, pv.date.values)
    ic4 = rank_ic(pv.pred_4h.values, pv.y4.values, pv.date.values)
    hist.append({"epoch": epoch, "train_loss": tl,
                 "val_ic_1h": ic1[0], "val_icir_1h": ic1[1],
                 "val_ic_4h": ic4[0], "val_icir_4h": ic4[1]})
    log(f"epoch {epoch}: loss={tl:.6f} valIC1h={ic1[0]:+.4f} ({ic1[1]:+.2f}) "
        f"valIC4h={ic4[0]:+.4f} ({ic4[1]:+.2f})")
    if not np.isfinite(tl):
        raise RuntimeError("non-finite training loss")
    score = np.nanmean([ic1[0], ic4[0]])
    if score > best_ic:
        best_ic = score
        torch.save(model.state_dict(), ckpt)
        log(f"  saved (best mean val IC {best_ic:+.4f})")
if not ckpt.exists():
    raise RuntimeError("no epoch produced a finite val IC; nothing saved")

model.load_state_dict(torch.load(ckpt, weights_only=True))
pv, pt = predict_split(1), predict_split(2)
r_v1 = rank_ic(pv.pred_1h.values, pv.y1.values, pv.date.values)
r_v4 = rank_ic(pv.pred_4h.values, pv.y4.values, pv.date.values)
r_t1 = rank_ic(pt.pred_1h.values, pt.y1.values, pt.date.values)
r_t4 = rank_ic(pt.pred_4h.values, pt.y4.values, pt.date.values)
results = {"val": {"ic_1h": r_v1[0], "icir_1h": r_v1[1], "days_1h": r_v1[2],
                   "ic_4h": r_v4[0], "icir_4h": r_v4[1], "days_4h": r_v4[2]},
           "test": {"ic_1h": r_t1[0], "icir_1h": r_t1[1], "days_1h": r_t1[2],
                    "ic_4h": r_t4[0], "icir_4h": r_t4[1], "days_4h": r_t4[2]},
           "history": hist, "params_M": n_par / 1e6,
           "L": L, "D": D, "blocks": N_BLOCKS, "k_time": K_TIME, "epochs": MAX_EPOCHS,
           "non_finite_cells_filled": n_filled}
(WORK / "results.json").write_text(json.dumps(results, indent=2, default=str))
pv.assign(split="val").to_parquet(WORK / "predictions_val.parquet", index=False)
pt.assign(split="test").to_parquet(WORK / "predictions_test.parquet", index=False)
log(f"DONE val IC1h={r_v1[0]:+.4f} IC4h={r_v4[0]:+.4f} | "
    f"test IC1h={r_t1[0]:+.4f} IC4h={r_t4[0]:+.4f}")
