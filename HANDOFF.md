# HANDOFF — NSE Hourly Forecasting + RL Project

Updated 2026-12-02. Everything a fresh session (or human) needs to continue
without re-deriving debugging or already-verified benchmarks. The project
`README.md` covers the pipeline design; this file covers **current state,
verdicts, and verified deployment configurations**.

---

## 1. Where the project stands

| Milestone | State | Artifact |
|---|---|---|
| M1 data (prices, announcements, ET, GNews, GDELT) | **DONE, frozen** | Kaggle datasets `m1-prices-hourly`, `m1-announcements`, `m1-news-et-gnews`, `gdelt-macro-2021-2026` (all private, owner `roronoazoro3008`) |
| M2 item scoring (Laya primary, FinBERT parked) | **DONE, frozen** | dataset `m2-news-scored` — 548,710 items; `laya_score` = P(pos)−P(neg) in [−1,+1] |
| Step-1 panel (4,382,424 rows × 34 cols, per-bar splits, train-only scaler) | **DONE, frozen** | dataset `step1-panel`; local `data/kaggle/step1_panel_out/` |
| M3 LightGBM baseline + 4-fold LOYO OOF (`2021–2024` + `2025` + `2026`) | **DONE** | `data/kaggle/m3_baseline_out/{predictions.parquet, predictions_full_oof.parquet}` (`src/rl/build_oof_preds.py`) |
| M4 Config 1: Causal Transformer (`0.82M`, `4L`, `D=128`, `L=64`) | **DONE** | Kaggle `roronoazoro3008/m4-transformer-v1`; `data/kaggle/m4_transformer_out/` |
| M4 Config 2: Looped Transformer (`0.22M`, `6 loops`, `D=128`) | **DONE** | Kaggle `roronoazoro3008/m4-looped-v2`; `data/kaggle/m4_looped_out/` |
| M4 LSTM ablation (`0.28M`, 2-layer LSTM) | **DONE** | Kaggle `roronoazoro3008/m4-lstm-v1`; `data/kaggle/m4_lstm_out/` |
| M4 ResMLP-Mixer / ANN ablation (`0.60M`, 4 Pre-LN SiLU blocks) | **DONE** | Kaggle `roronoazoro3008/m4-mlp-v1`; `data/kaggle/m4_mlp_out/` |
| M4 5-Model Grand Stage-1 Ensemble (`GBDT + TF + Looped + LSTM + ResMLP`) | **DONE** | `data/kaggle/m4_ens_out/predictions.parquet` |
| **64-Bar Tabular Suite (`Ridge64`, `LGBM64_Tech/Reg/Huber/Ranker`, `CatBoost64`, `XGB64_Huber/Ranker`) & `CrossFormer v2`** | **DONE** | `src/models/train_64bar_suite.py`, Kaggle `m4-catxgb-v1`, `m4-crossformer-v1`, `data/kaggle/{tab64_out, m4_catxgb_out, m4_crossformer_out, tab64_ens_out, grand_ens_out}` |
| **Final Strict-Liquid RL & Combo Suite (`TabEns`, `GrandEns`, `Cat64`, `Hub64`, `41`-model `<= 2 trades/day`)** | **DONE** | `src/rl/final_liquid_benchmark.py`, `src/eval/eval_swing_and_tab64.py`, `data/rl_out/final_liquid_benchmark/results.json` |
| FinBERT decay features | **PARKED** (saturated + inverted) | — |
| Jamba | **PARKED** (LLM wrong tool for 64-bar windows) | — |

## 2. Verdicts so far (all empirical, all reproducible)

### M3 (LightGBM, everything-run, market-neutral targets)
- **Run C**: Val Rank IC **+0.0440** (ICIR 0.60) / Test **+0.0427** (0.64) at 1h; +0.0333/+0.0410 at 4h.
- **Attribution A/B/C**: A ≈ B ≈ C within ±0.005 — **technicals carry the entire signal** (intraday seasonality, vol, volume dynamics); news/macro direction adds ~nothing (macro's C-importance was redundant with technicals). Readme's "B > A, C ≥ B" gate NOT met.
- Mean fwd_ret: train +1.6bp vs val/test −0.1bp (regime shift is real; demeaned targets handle it).

### M2 (scoring)
- **Laya = primary** (centered, 70/16/14 neu/neg/pos). **FinBERT = broken on this corpus**: saturated (ann mean +0.78) AND inverted on unambiguous cases ("Net profit up 5.2%..." → fb −0.94, laya +1.00). Keep columns for reference; don't feed raw.

### Methodology decisions that are LOCKED (don't regress)
1. **Market-neutral targets**: `fwd_ret` demeaned per (date, bar_index). Level-forecasting collapsed the first GBDT (constant preds → NaN IC). M4 uses the same `_dn` targets.
2. **Rank IC** = per-day cross-sectional Spearman (≥10 names), averaged; **ICIR** = mean/std.
3. **Chronological splits** train ≤2024 / val 2025 / test ≥2026. Scalers fit train-only. Test touched once, at the very end.
4. **RL protocol (current)**: policies fit on VAL-2025 episodes (OOS for the frozen predictor); Test evaluated once. Proper upgrade later: cross-fitted train-period predictions (see §5).

## 3. M3 → M5 Verified Results

### Stage-1 Forecasters (Common Val `2025` & Clean Test `2026` Cross-Sectional Rank IC by bar)
| Model | Params | Val 1h (bar 5) | Test 1h (bar 5) | Test 4h |
|---|---|---|---|---|
| **M3 LightGBM (Run C)** | — | +0.0395 (+0.1236) | +0.0379 (+0.0888) | +0.0281 |
| **M4 Looped Transformer v2** | 0.22M | +0.0463 (+0.1456) | +0.0427 (+0.0926) | +0.0400 |
| **M4 LSTM v1** | 0.28M | +0.0528 (+0.1410) | +0.0461 (+0.0961) | +0.0428 |
| **M4 Transformer v1** | 0.82M | +0.0540 (+0.1532) | **+0.0490** (+0.0953) | +0.0423 |
| **M4 ResMLP-Mixer / ANN v1** | 0.60M | **+0.0576 (+0.1561)** | +0.0485 (**+0.1032**) | **+0.0490** |
| **TF + MLP Blend** | — | +0.0594 (**+0.1646**) | **+0.0518** (+0.1056) | +0.0494 |
| **All5 Grand Ensemble** | — | +0.0581 (+0.1597) | +0.0514 (**+0.1067**) | **+0.0499** |

*(Raw ungrouped daily-pooled ICs in model `results.json`: `M4_MLP_v1` Val `1h +0.0616 (1.91)` / Test `+0.0558 (1.71)`, `4h +0.0524 / +0.0500`; `M4_Transformer_v1` Val `+0.0580 (1.57)` / Test `+0.0557 (1.84)`.)*

### Stage-2 M5 Alpha Decomposition & RL Findings
1. **Bar-5 Dominance & Cost Floor**: Bars `0..4` (`09:15–13:15`) carry net negative EV after `7.53bp` intraday round-trip costs (`COST_RATE = 0.00037658` per turnover unit). Alpha concentrates heavily at **`bar 5` (`14:15 → 15:15–15:30` close)**: cross-sectional Rank IC `+0.12–0.16` (Val) / `+0.09–0.11` (Test), profitable even at `2.5×` stress cost (`13.5bp` RT).
2. **Market-Drift Trap & Multi-Year Training**: Training RL on raw returns exploits Val `2025`'s `-0.1bp/bar` drift (`90%+` shorts); training on cross-sectionally demeaned `fwd_ret_1h_dn` eliminates directional collapse. Training RL on `2021–2025` OOF (`predictions_full_oof.parquet`) over-trades (`+1.6bp/bar` bull regime in `2021–2024`) vs `2025` Val-only RL.
3. **Portfolio RL + Sequential Hybrids (`₹1,000` uncapped, `combo_search.py`)**:
   - `VOTE2(GBDT_SAC + M4_SAC + M4_DPO_to_GRPO)` (Val #1 `minSh +9.30`): **Test `₹1,160.10` (`+16.01%`, Sh `+2.73`, DD `0.97%`)** mkt-neutral / **`₹1,158.74` (`+15.87%`, Sh `+2.69`, DD `0.97%`)** raw.
   - `ENS5_GRPO`: **Test mkt-neutral `₹1,071.07` (`+7.11%`, Sh `+3.11`, DD `1.60%`)** (highest single-policy uncapped mkt-neutral Sharpe).
   - Two-stage CEM refinement rescued both `GBDT_5yr_GRPO` (`-0.20%` → `+8.26%`) and `M4_DPO` (`-6.37%` → `+5.02%`), and improved `M4_GRPO` (`Sh +1.89` → `+2.97`).

### Final Strict-Liquid `<= 2 trades/day` Winners (`Turn >= ₹2 Cr`, non-circuit, `₹1,000`, `bar 5`, `1L + 1S` = `₹500/leg`)
| Strategy | Val `2025` (`Sh`, Mo) | Clean Test `2026` (`Sh`, DD, Mo, Worst) | `13.5bp` Stress | `<= ₹500` Cash |
|---|---|---|---|---|
| **`TabEns_CEM`** *(Best Single Integrated)* | `₹1,547.26` (`+4.44`, `12/12`) | **`₹1,715.16` (`+71.52%`, `+3.92`, `5.0%`, `10/11`, `-0.0%`)** | **`₹1,501.78`** | — |
| **`LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC`** | `₹1,653.89` (`+5.91`, `12/12`, `+3.0%`) | **`₹1,548.96` (`+54.90%`, `+3.64`, `4.8%`, `11/11`, `+1.5%`)** | `₹1,356.18` | **`₹1,506.49`** |
| **`ENS5_GRPO + TabEns_PPO`** | `₹1,807.50` (`+6.15`, `11/12`, `-0.1%`) | **`₹1,503.76` (`+50.38%`, `+4.12`, `5.7%`, `11/11`, `+0.1%`)** | `₹1,316.58` | `₹1,236.83` |
| **`Hub64_CEM`** | `₹1,438.44` (`+3.49`, `11/12`, `-3.5%`) | **`₹1,617.19` (`+61.72%`, `+3.34`, `5.1%`, `11/11`, `+1.7%`)** | **`₹1,415.95`** | — |
| *Old `GBDT_SAC` (strict liquid baseline)* | `₹1,580.04` (`+4.05`, `11/12`, `-1.1%`) | `₹1,397.76` (`+39.78%`, `+2.54`, `8.3%`, `7/11`, `-1.9%`) | `₹1,223.72` | — |

*(Note: News/announcements/GDELT contribute `10.3%–11.7%` of `LGBM64` tree gain, and cash-equity Long-Only 1–3d CNC swings fail after `26.2bp` delivery STT vs Intraday MIS `7.53bp`.)*

## 4. Next Steps (if extending further)
- Retrain/stitch `panel.parquet` with corporate-action split adjustment at `bar 5 -> bar 6` (see §7 gotcha #11: 11 discontinuities in `test` `2026`).
- Train `5-year OOF` (`2021–2024`) predictions for `M4_ResMLP_v1` + `M4_Transformer_v1` for cross-fitted multi-year Stage-1 ensembles.
- Paper/live execution check at `14:15 IST` (`bar 5` selection → `15:15–15:29` MIS square-off) with liquidity (`> ₹25–35 Cr` median bar turnover) and corporate-action ex-date filtering.

## 5. Known upgrades (parked, do when needed)
- **Cross-fitted train predictions**: GBDT/M4 trained on 2023–24 predicting
  2021–22 and vice versa → RL gets 2.8M training episodes instead of 113k.
  Current val-fit protocol works but trains RL on one year only.
- **FinBERT decay columns** in the panel (code existed in a reverted edit).
- **ET-layer per-article timestamps** via `Headline link` (heavy; skipped).

## 6. Inventory map

```
Kaggle datasets (private): m1-prices-hourly, m1-announcements, m1-news-et-gnews,
  gdelt-macro-2021-2026, m2-news-scored, step1-panel, m3-baseline-c-results
Kaggle kernels (PASS): m3-baseline-c (v4), m3-baseline-a-b, m4-transformer-v1 (v6),
  m4-looped-v2 (v1), m4-lstm-v1 (v1), m4-mlp-v1 (v1)
Local Stage-1 outputs: data/kaggle/{step1_panel_out, m3_baseline_out,
  m4_transformer_out, m4_looped_out, m4_lstm_out, m4_mlp_out, m4_ens_out}
Local RL scripts: src/rl/{build_oof_preds.py, run_rl.py, run_grpo.py,
  compare_all_rl.py, combo_search.py, combo_2trades.py}
Local RL outputs: data/rl_out/{gbdt_mn, m4_mn, ens5_mn, gbdt_grpo_bal, m4_grpo_bal,
  ens5_grpo, full_5yr_rl, full_5yr_grpo, combo_search, combo_2trades, combo_2trades_all5}
```

## 7. Hard-won gotchas (all hit for real; don't re-hit)

1. **torch `unfold` appends the window dim LAST**: `x.unfold(0,L,1)` on (T,F)
   → (T−L+1, **F, L**). Always `.transpose(1,2)` after. Cost: M4's first T4 run.
2. **Panel has warmup NaNs** (rvol/vol_ratio first bars; young IPOs have
   hundreds). Any model consuming windows must `nan_to_num` first — one NaN
   cell poisons its whole window through attention. Cost: M4 v4's 82-min NaN
   run; RL PPO's nan-policy crash.
3. **Fail fast on long runs**: check `torch.isfinite(loss)` in-loop and abort;
   validate parser output on the first N items; never let a 6-hour run write
   nulls (that happened twice).
4. **Kaggle runs the LATEST pushed kernel version** — pushing cancels a queued
   older one. Kernel metadata `id` must equal the title-derived slug or the
   push silently lands nowhere ("Cannot access" on status). `datasets
   create/version` ignores subdirs and stops at ~200 files (exit 0!) — flat,
   few-file datasets only; download-verify one file after creating.
5. **Never copy files while a parallel pull writes the same dir** — this
   created a 0-byte predictions.parquet inside a frozen dataset once.
6. **Google News RSS 429s per IP** after ~100 quick requests; shard by
   `ordinal % N` across machines (script: `src/data/download_market_news.py`).
7. **Kaggle `kernels output` can serve stale/0-byte placeholders** for big
   files long after COMPLETE — re-pull before declaring failure; judge by log
   + small meta files.
8. **Kaggle logs are JSON-lines** — parse with python json per line, don't grep.
9. Mount path for CLI-pushed kernels: `/kaggle/input/datasets/<owner>/<slug>/` —
   glob `/kaggle/input/**/<file>` instead of hardcoding.
10. GPU quota: 2 concurrent GPU sessions; ~13h of 30h weekly used as of 12-01.
    Colab T4 shares congestion with Kaggle peak; L4 not entitled.
11. **11 Corporate-action / split discontinuities in Test `bar 5`**: `step1_panel_out/panel.parquet` has 11 `bar_index == 5` rows in `test` (2026) where `bar 5` is pre-split and `bar 6` is post-split (`|fwd_ret_1h| > 0.25`, e.g., `ZFCVINDIA -1.74`, `CUPID -1.59`, `VEDL -1.00`, `CONCORDBIO`, `ANANDRATHI`, `LICI`, `TDPOWERSYS`, `TRENT`, `ICICILIFE`, `CUB`, `BRIGADE`). Always guard with `abs(fwd_ret_1h) <= 0.25` (or use clean ex-date filtering) when evaluating backtests.

## 8. Environment cheat sheet

- Local venv: `.venv/bin/python` (pandas, numpy,
  lightgbm, torch 2.15 CPU+MPS, stable-baselines3, gymnasium, pyarrow).
- Local RL: `.venv/bin/python -I src/rl/run_rl.py --preds <parquet> --tag <name> [--timesteps N]`
- Kaggle CLI 2.2.4 authenticated as `roronoazoro3008`; colab CLI at
  `~/.local/bin/colab` (1 concurrent session; upload needs BOTH paths).
- Watcher pattern: background bash loop polling `kaggle kernels status`,
  instant-pull output on FINAL, log to `/tmp/<name>_watch.log`.
- Cost model (intraweek round trip ≈ 0.075%): stamp 0.003% buy + STT 0.025%
  sell + txn 0.003%/side + SEBI 0.0001%/side + 18% GST on txn/SEBI +
  slippage 0.02%/side; charged per unit |Δposition| (a round trip = 2 units).
