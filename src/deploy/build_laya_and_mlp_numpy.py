"""Train a zero-PyTorch, pure-NumPy TF-IDF / Feature-Hashing Ridge surrogate on the
548,710 historical Laya-scored financial headlines (ann + et + gnews) AND export
M4_ResMLP_v1 (`m4_mlp_model.pt`) to pure NumPy (`deploy/artifacts/m4_mlp_numpy.npz`).
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsmr
import torch

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "deploy" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
N_BUCKETS = 32768  # ~128 KB float32 weight vector, runs in <1ms per headline!
TOKEN_RE = re.compile(r"[a-z0-9%]+")


def hash_text(text: str, n_buckets: int = N_BUCKETS):
    toks = TOKEN_RE.findall(str(text).lower())
    if not toks:
        return []
    feats = list(toks)
    for a, b in zip(toks[:-1], toks[1:]):
        feats.append(f"{a}_{b}")
    # Deterministic FNV-1a-like polynomial rolling hash in pure Python (identical on Mac & Linux)
    cols = []
    for f in feats:
        h = 2166136261
        for ch in f.encode("utf-8"):
            h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
        cols.append(h % n_buckets)
    return cols


def build_laya_surrogate():
    t0 = time.time()
    p = ROOT / "data" / "kaggle" / "m2_news_scored" / "items_scored.parquet"
    df = pd.read_parquet(p, columns=["source", "text", "laya_score"]).dropna(subset=["text", "laya_score"])
    # 90/10 validation check
    rng = np.random.default_rng(42)
    is_val = rng.random(len(df)) < 0.10

    rows_idx, cols_idx, vals = [], [], []
    for i, txt in enumerate(df["text"].tolist()):
        cs = hash_text(txt)
        if not cs:
            continue
        inv_norm = 1.0 / np.sqrt(len(cs))
        for c in cs:
            rows_idx.append(i)
            cols_idx.append(c)
            vals.append(inv_norm)
    X = csr_matrix((np.array(vals, np.float32), (np.array(rows_idx), np.array(cols_idx))),
                   shape=(len(df), N_BUCKETS), dtype=np.float32)
    y = df["laya_score"].to_numpy(np.float32)

    w_res = lsmr(X[~is_val], y[~is_val], damp=3.0, atol=1e-5, btol=1e-5, maxiter=200)
    w = w_res[0].astype(np.float32)
    bias = float(y[~is_val].mean() - (X[~is_val] @ w).mean())
    pred_val = np.clip(X[is_val] @ w + bias, -1.0, 1.0)
    yv = y[is_val]
    pearson = float(np.corrcoef(pred_val, yv)[0, 1])
    mae = float(np.mean(np.abs(pred_val - yv)))
    np.savez(ART / "laya_surrogate.npz", w=w, bias=np.float32(bias), n_buckets=np.int32(N_BUCKETS))
    print(f"[{time.time()-t0:4.1f}s] Laya Surrogate on {len(df)} items: val_pearson={pearson:.4f}, val_mae={mae:.4f}, size={(ART/'laya_surrogate.npz').stat().st_size/1024:.1f} KB")


def export_m4_mlp():
    ckpt = torch.load(ROOT / "data/kaggle/m4_mlp_out/m4_mlp_model.pt", map_location="cpu", weights_only=True)
    # Match symbol index mapping from step1-panel (exact sorted symbols of panel.parquet)
    panel_syms = pd.read_parquet(ROOT / "data/kaggle/step1_panel_out/panel.parquet", columns=["symbol"])
    syms = sorted(panel_syms["symbol"].unique().tolist())
    assert ckpt["ticker.weight"].shape[0] == len(syms), f"Mismatch {ckpt['ticker.weight'].shape[0]} vs {len(syms)}"
    arrs = {k.replace(".", "_"): v.cpu().numpy() for k, v in ckpt.items()}
    scaler = pd.read_parquet(ROOT / "data/kaggle/step1_panel_out/scaler_params.parquet")
    feats = [
        "log_ret_1h", "rvol_1d", "rvol_5d", "vol_ratio_5d", "bar_index",
        "bar_duration_mins", "minutes_since_prev_bar",
        "ann_count", "ann_has_news", "ann_dec_2h", "ann_dec_6h", "ann_dec_24h",
        "mkt_count", "mkt_has_news", "mkt_dec_2h", "mkt_dec_6h", "mkt_dec_24h",
        "et_unavailable", "gd_evt_count_48h", "gd_tone_48h", "gd_goldstein_48h",
        "gd_conflict_share", "gd_poli_share",
    ]
    arrs["scaler_mean"] = scaler["mean"].reindex(feats).to_numpy(np.float32)
    arrs["scaler_std"] = scaler["std"].reindex(feats).replace(0.0, 1.0).to_numpy(np.float32)
    np.savez(ART / "m4_mlp_numpy.npz", **arrs)
    (ART / "m4_mlp_syms.json").write_text(json.dumps(syms))
    print(f"Exported M4_ResMLP_v1 to NumPy ({(ART/'m4_mlp_numpy.npz').stat().st_size/1024:.1f} KB, {len(syms)} symbols)")


if __name__ == "__main__":
    build_laya_surrogate()
    export_m4_mlp()
