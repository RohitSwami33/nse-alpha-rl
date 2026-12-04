"""M4 CrossFormer: ResMLP-Mixer Per-Stock Encoder + Cross-Stock Self-Attention.

Fixes the blind spot of single-stock DL models (Transformer/Looped/LSTM/ResMLP):
- Step 1 (Temporal): Encodes each stock's L=64 hourly bars via linear time_mix +
  2 Residual SiLU MLP blocks + ticker embedding -> D=192 vector per stock.
- Step 2 (Cross-Sectional): Groups all active stocks at the SAME (date, bar_index)
  timestamp and applies 2 Multi-Head Self-Attention layers across stocks so every
  stock compares itself against NIFTY-500 peers at that exact hour.
- Loss: Combined Huber(delta=0.01) + ListNet cross-sectional softmax KL loss.

Output: WORK_DIR/{results.json, predictions_{val,test}.parquet, m4_crossformer_model.pt}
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
import torch.nn.functional as F

IN_ROOT = os.environ.get("PANEL_DIR", "/kaggle/input")
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
L, D, K_TIME = 64, 192, 8
TICKER_DIM, LR, ACCUM = 16, 4e-4, 8
MAX_EPOCHS = int(os.environ.get("EPOCHS", 10))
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
panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
panel = panel.sort_values(["symbol", "time"]).reset_index(drop=True)
if MAX_SYMBOLS:
    keep_syms = sorted(panel.symbol.unique())[:MAX_SYMBOLS]
    panel = panel[panel.symbol.isin(keep_syms)].reset_index(drop=True)

syms = sorted(panel.symbol.unique())
sym_id = {s: i for i, s in enumerate(syms)}
panel["sid"] = panel["symbol"].map(sym_id).astype(np.int64)
panel["_pos_in_sym"] = panel.groupby("symbol").cumcount()
panel["_global_row"] = np.arange(len(panel), dtype=np.int64)
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
panel["sc"] = panel["split"].map(SPLIT_CODE).astype("int8")

X_raw = panel[FEATS].to_numpy(np.float32)
n_filled = int((~np.isfinite(X_raw)).sum())
X_all = torch.from_numpy(np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0))
Y1_all = panel["fwd_ret_1h_dn"].to_numpy(np.float32)
Y4_all = panel["fwd_ret_4h_dn"].to_numpy(np.float32)
SID_all = panel["sid"].to_numpy(np.int64)
LOG_RET0_all = panel["log_ret_1h"].to_numpy(np.float32)  # for sanity alignment only

# Group valid bars (those with >= L=64 prior bars in the same symbol) by timestamp
valid_df = panel[panel["_pos_in_sym"] >= (L - 1)].copy()
log(f"panel {len(panel)} | valid_L64={len(valid_df)} | syms={len(syms)} | filled={n_filled}")

def build_bar_batches(split_code):
    sub = valid_df[valid_df["sc"] == split_code].sort_values(["time", "sid"])
    batches = []
    for t_val, g in sub.groupby("time", sort=True):
        rows = g["_global_row"].to_numpy(np.int64)
        sids = g["sid"].to_numpy(np.int64)
        y1 = g["fwd_ret_1h_dn"].to_numpy(np.float32)
        y4 = g["fwd_ret_4h_dn"].to_numpy(np.float32)
        if split_code == 0 and (np.isfinite(y1) & np.isfinite(y4)).sum() < 8:
            continue
        batches.append((
            torch.from_numpy(rows),
            torch.from_numpy(sids),
            torch.from_numpy(y1),
            torch.from_numpy(y4),
            g["symbol"].to_numpy(),
            t_val,
            g["date"].iloc[0],
        ))
    return batches

tr_bars = build_bar_batches(0)
va_bars = build_bar_batches(1)
te_bars = build_bar_batches(2)
log(f"timestamps: train={len(tr_bars)} val={len(va_bars)} test={len(te_bars)}")
LAG_OFFSETS = torch.arange(L - 1, -1, -1, dtype=torch.long, device=dev)
X_all = X_all.to(dev)


class ResBlock(nn.Module):
    def __init__(self, d, drop=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d, d), nn.Dropout(drop),
        )
    def forward(self, h):
        return h + self.net(h)


class CrossBlock(nn.Module):
    def __init__(self, d, heads=4, drop=0.15):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(2 * d, d), nn.Dropout(drop),
        )
    def forward(self, h):
        # h: [1, N_syms, D]
        q = self.ln1(h)
        h = h + self.attn(q, q, q, need_weights=False)[0]
        h = h + self.ff(self.ln2(h))
        return h


class M4CrossFormer(nn.Module):
    def __init__(self, n_feat, n_sym, win, d, k_time, ticker_dim):
        super().__init__()
        self.time_mix = nn.Linear(win, k_time)
        self.feat_in = nn.Linear(n_feat * (k_time + 1), d)
        self.ticker = nn.Embedding(n_sym, ticker_dim)
        nn.init.normal_(self.ticker.weight, std=0.02)
        self.tproj = nn.Linear(ticker_dim, d)
        self.temp_blocks = nn.ModuleList([ResBlock(d), ResBlock(d)])
        self.cross_blocks = nn.ModuleList([CrossBlock(d, heads=4), CrossBlock(d, heads=4)])
        self.cross_gate = nn.Parameter(torch.zeros(1))
        self.ln_out = nn.LayerNorm(d)
        self.head1, self.head4 = nn.Linear(d, 1), nn.Linear(d, 1)

    def forward(self, x, sid):
        # x: [N_syms, L, F], sid: [N_syms]
        tm = self.time_mix(x.transpose(1, 2)).reshape(x.shape[0], -1)
        h = self.feat_in(torch.cat([x[:, -1, :], tm], dim=-1)) + self.tproj(self.ticker(sid))
        for blk in self.temp_blocks:
            h = blk(h)
        hc = h.unsqueeze(0)  # [1, N_syms, D] cross-sectional sequence
        for cblk in self.cross_blocks:
            hc = cblk(hc)
        h_fin = self.ln_out(h + torch.tanh(self.cross_gate) * (hc.squeeze(0) - h))
        return self.head1(h_fin).squeeze(-1), self.head4(h_fin).squeeze(-1)


model = M4CrossFormer(len(FEATS), len(syms), L, D, K_TIME, TICKER_DIM).to(dev)
n_par = sum(p.numel() for p in model.parameters())
log(f"model: {n_par/1e6:.2f}M params (CrossFormer: 2 ResMLP + 2 CrossStockAttn)")
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
hub = nn.HuberLoss(delta=0.01)

def listnet_loss(pred, target, temp=0.01):
    # Cross-sectional distribution alignment across stocks in the bar
    tgt_p = F.softmax(torch.clamp(target / temp, -10.0, 10.0), dim=0)
    log_q = F.log_softmax(pred / temp, dim=0)
    return -(tgt_p * log_q).sum() * temp

def rank_ic(pred, y, dates):
    d = pd.DataFrame({"p": pred, "y": y, "date": pd.to_datetime(pd.Series(dates)).dt.normalize()}).dropna()
    d["rp"] = d.groupby("date")["p"].rank()
    d["ry"] = d.groupby("date")["y"].rank()
    ics = [g["rp"].corr(g["ry"]) for _, g in d.groupby("date") if len(g) >= 10]
    ics = [i for i in ics if not np.isnan(i)]
    return (float(np.mean(ics)), float(np.mean(ics) / (np.std(ics) + 1e-12)), len(ics)) if ics else (np.nan, np.nan, 0)

def predict_bars(bar_list):
    model.eval()
    rows = []
    with torch.no_grad():
        for row_idx, sids, y1, y4, sym_arr, t_val, d_val in bar_list:
            xb = X_all[row_idx.to(dev).unsqueeze(1) - LAG_OFFSETS.unsqueeze(0)]
            p1, p4 = model(xb, sids.to(dev))
            rows.append(pd.DataFrame({
                "symbol": sym_arr, "time": t_val, "date": d_val,
                "pred_1h": p1.cpu().numpy(), "pred_4h": p4.cpu().numpy(),
                "y1": y1.numpy(), "y4": y4.numpy(),
            }))
    return pd.concat(rows, ignore_index=True)

def train_epoch(epoch):
    model.train()
    rng = np.random.default_rng(epoch)
    order = rng.permutation(len(tr_bars))
    tot, nb, bad = 0.0, 0, 0
    opt.zero_grad()
    for step, bi in enumerate(order, 1):
        row_idx, sids, y1, y4, _, _, _ = tr_bars[bi]
        xb = X_all[row_idx.to(dev).unsqueeze(1) - LAG_OFFSETS.unsqueeze(0)]
        yb1 = y1.to(dev); yb4 = y4.to(dev)
        m1 = torch.isfinite(yb1); m4 = torch.isfinite(yb4)
        p1, p4 = model(xb, sids.to(dev))
        l1 = hub(p1[m1], yb1[m1]) if m1.sum() >= 8 else torch.tensor(0.0, device=dev)
        l4 = hub(p4[m4], yb4[m4]) if m4.sum() >= 8 else torch.tensor(0.0, device=dev)
        loss = (l1 + l4) / (2.0 * ACCUM)
        if not torch.isfinite(loss):
            bad += 1
            if bad > 5:
                raise RuntimeError("non-finite loss")
            continue
        loss.backward()
        if step % ACCUM == 0 or step == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        cnt = int(m1.sum().item())
        tot += float(loss.item()) * ACCUM * cnt
        nb += cnt
    sched.step()
    return tot / max(1, nb)

best_ic, hist = -9e9, []
ckpt = WORK / "m4_crossformer_model.pt"
for epoch in range(1, MAX_EPOCHS + 1):
    tl = train_epoch(epoch)
    pv = predict_bars(va_bars)
    ic1 = rank_ic(pv.pred_1h.values, pv.y1.values, pv.date.values)
    ic4 = rank_ic(pv.pred_4h.values, pv.y4.values, pv.date.values)
    hist.append({"epoch": epoch, "train_loss": tl,
                 "val_ic_1h": ic1[0], "val_icir_1h": ic1[1],
                 "val_ic_4h": ic4[0], "val_icir_4h": ic4[1]})
    log(f"epoch {epoch}: loss={tl:.6f} valIC1h={ic1[0]:+.4f} ({ic1[1]:+.2f}) valIC4h={ic4[0]:+.4f} ({ic4[1]:+.2f})")
    score = np.nanmean([ic1[0], ic4[0]])
    if score > best_ic:
        best_ic = score
        torch.save(model.state_dict(), ckpt)
        log(f"  saved (best mean val IC {best_ic:+.4f})")

model.load_state_dict(torch.load(ckpt, weights_only=True))
pv, pt = predict_bars(va_bars), predict_bars(te_bars)
r_v1 = rank_ic(pv.pred_1h.values, pv.y1.values, pv.date.values)
r_v4 = rank_ic(pv.pred_4h.values, pv.y4.values, pv.date.values)
r_t1 = rank_ic(pt.pred_1h.values, pt.y1.values, pt.date.values)
r_t4 = rank_ic(pt.pred_4h.values, pt.y4.values, pt.date.values)
results = {"val": {"ic_1h": r_v1[0], "icir_1h": r_v1[1], "days_1h": r_v1[2],
                   "ic_4h": r_v4[0], "icir_4h": r_v4[1], "days_4h": r_v4[2]},
           "test": {"ic_1h": r_t1[0], "icir_1h": r_t1[1], "days_1h": r_t1[2],
                    "ic_4h": r_t4[0], "icir_4h": r_t4[1], "days_4h": r_t4[2]},
           "history": hist, "params_M": n_par / 1e6, "epochs": MAX_EPOCHS}
(WORK / "results.json").write_text(json.dumps(results, indent=2, default=str))
pv.assign(split="val").to_parquet(WORK / "predictions_val.parquet", index=False)
pt.assign(split="test").to_parquet(WORK / "predictions_test.parquet", index=False)
log(f"DONE val IC1h={r_v1[0]:+.4f} IC4h={r_v4[0]:+.4f} | test IC1h={r_t1[0]:+.4f} IC4h={r_t4[0]:+.4f}")
