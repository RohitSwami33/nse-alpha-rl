# NSE Alpha RL — Multi-Modal Intraday Forecasting & Continual Reinforcement Learning (`NIFTY-500`)

An end-to-end, strictly out-of-sample quantitative research and live paper-trading system for **Indian equities (`NIFTY-500` / `501` NSE symbols)** operating on the **`14:15 → 15:15 IST` (`bar 5`)** intraday window.

The project spans **eight completed milestones (`M1 → M8`)**: calibrated multi-source price & news ingestion, zero-lookahead sentiment scoring, multi-architecture Stage-1 forecasters (GBDTs + Causal/Looped Transformers + LSTM + ResMLP-Mixer), pretrained candlestick foundation-model post-training (**`NeoQuasar/Kronos-small`**), Stage-2 portfolio RL (**SAC, PPO, GRPO, DPO, CEM**), real Indian MIS cost & `5×` leverage auditing, lightweight Azure VM paper-trading deployment, and walk-forward continual RL evolution under **Shoonya `₹0` brokerage**.

---

## Key Verified Results Summary

All portfolio benchmarks enforce the **strict real-world liquidity & non-circuit execution filter** (`bar_index == 5`, turnover `>= ₹2 Crore`, `high > low`, `|log_ret_1h| > 1e-6`, `|fwd_ret_1h| <= 0.25`, integer share quantities, `<= 2 trades/day`).

| Strategy / Architecture | Universe & Cost Regime | Val `2025` | Clean Test `2026` (`223d`) | Last `6M` (`124d`, `2026-06..11`) | Notes |
|---|---|---|---|---|---|
| **`Evolved_Weekly_OOS`** (`Safest4 + 5–15% Kronos_Frozen + News_Ann2h`) | Shoonya `₹0` brok, `5×` MIS (`₹2k` start, `7.53bp` RT stat+slip) | — *(warmup first 110d; `Live_WF_OOS 361d`: **`₹81,717`**, `Sh +4.68`)* | **`₹25,246` (`+1,162%`)** · `Sh +4.63` · DD `26.7%` · `100%` 30d wins | `₹9,039` (`+352%`) · `Sh +4.45` · `97.9%` 30d wins *(at `₹10k` start: **`₹54,648`**, `Sh +4.81`, `100%` 30d wins)* | Weekly CEM on `[0, T-30d)` + unseen `[T-30d, T)` stability gate |
| **`Safest4_Static`** (`LGBM64_Rank + TabEns_SAC + Grand_CEM + Grand_SAC`) | `1×` MIS (`₹1k`, `7.53bp` RT) / Shoonya `5×` (`₹2k`) | **`₹1,653.89`** (`+65.4%`, `Sh +5.91`, `12/12` mo) | `1×`: **`₹1,548.96`** (`+54.9%`, `Sh +3.64`, **DD `4.8%`**, `11/11` mo) · `5×`: `₹12,260` (`+513%`) | `5× ₹2k`: `₹4,545` (`+127%`) · `5× ₹10k`: `₹31,596` (`+216%`, last 30d `+26.5%`) | **`23/23` green months**, lowest `5×` DD (`22.3%`); deployed live on Azure VM |
| **`TabEns_CEM`** (`CEM` over `LGBM64_Huber + TechOnly + Ranker`) | `1×` MIS (`₹1k`, `7.53bp` RT) / Shoonya `5×` (`₹2k`) | `₹1,547.26` (`+54.7%`, `Sh +4.44`, `12/12` mo) | `1×`: **`₹1,715.16` (`+71.5%`, `Sh +3.92`)** · `5×`: `₹19,536` (`+877%`) | `5× ₹2k`: `₹5,612` (`+181%`) · `5× ₹10k`: `₹38,228` (`+282%`) | Strongest single-policy return (`13.5bp` stress `1×`: `+50.2%`) |
| **`LGBM64_Tech + Kronos_Post + ENS5_PPO`** | `1×` MIS (`₹1k`, `7.53bp` RT) | `₹1,840.21` (`+84.0%`, `Sh +5.86`) | **`₹1,781.65` (`+78.2%`, `Sh +4.22`, DD `4.7%`, `11/11` mo)** | — | Strongest fixed `1×` 3-way combo incorporating `Kronos-small` |

---

## System Architecture

Rather than feeding raw noisy hourly bars and unaligned headlines directly into end-to-end RL, the pipeline cleanly separates **leak-free panel construction**, **multi-family alpha forecasting**, **cost-aware execution RL**, and **lightweight production deployment**:

```text
[M1: Calibrated 3-Source Hourly OHLCV (2021–2026)] ──────┐
[M1+M2: NSE Filings + ET + GNews → Laya Sentiment] ──────┼─► [Step-1 Panel: 4,382,424 × 34]
[M1: GDELT Global Macro (27.1M events → 48h roll)] ──────┘     (train ≤2024 | val 2025 | test ≥2026)
                                                                          │
        ┌─────────────────────────────────┬───────────────────────────────┴──────────────────────┐
        ▼                                 ▼                                                      ▼
[Tabular / Neural Stage 1]       [Candlestick Foundation]                            [Live Surrogate Artifacts]
• GBDTs (LightGBM, CatBoost,     • NeoQuasar/Kronos-small (24.7M)                    • Distilled Laya hash-linear
  XGBoost, 64-bar + Ridge64)       64-bar K-line tokenizer +                         • Pure NumPy M4 ResMLP
• Transformers (Causal, Looped,    Frozen MLP (Val IC +0.1577) &                    • LightGBM 82-feat texts
  CrossFormer), LSTM, ResMLP       4-block Post-Train (Test 4h +0.0731)              • SAC/CEM policy actors
        │                                 │                                                      │
        └──────────────────┬──────────────┘                                                      ▼
                           ▼                                                          [Azure B2ts_v2 Paper VM]
             [Stage-2 RL & Walk-Forward Evolution]                                    08:25 IST wake → 15:15 bar-5
             • SAC, PPO, GRPO, DPO, CEM (7.53bp MIS env)                              yfinance + RSS/GDELT →
             • Rolling OOS CEM Evolution (`Evolved_Weekly_OOS`)                       15:28 square-off → 15:35 HTTP 202
             • 6-Mode Freestyle GRPO ablation (`LS/LL/SS/1L/1S/CASH`)                 self-deallocate
```

---

## Project Journey: M1 → M8

### Phase 1 (`M1`): Three-Source Data Acquisition & Calibration
- **Hourly OHLCV (`4,382,424` bars across `501` NIFTY-500 constituents)**:
  - Spliced 1-min historical data (`Feb 2015 → Apr 2026`, resampled to `09:15`-anchored 7-bar trading days) with **Shoonya API** live hourly & daily history (`Jan 2026 → Nov 2026`) in [`src/data/build_hourly.py`](src/data/build_hourly.py) and [`src/data/merge_shoonya.py`](src/data/merge_shoonya.py).
  - **Key fixes**: resolved symbol renames via ISIN (`HEGRAPHITE ← HEG`, `ICICILIFE ← ICICIPRULI`), escaped `&` tickers (`M&M`, `M&MFIN`, `ARE&M`, `GVT&D`, `J&KBANK`), removed backward split-ratio drift via piecewise `Shoonya_daily / source_daily` calibration (`2022–2026` overlap), and verified `bar 6` close matches official `15:29/15:30` LTP rather than weighted close.
- **Three-Layer News & Macro Corpus**:
  - **NSE Corporate Announcements**: `305,908` raw filings (`161,575` deduplicated) timestamped to exact IST seconds ([`src/data/download_announcements.py`](src/data/download_announcements.py)).
  - **Indian Financial News**: `345,991` Economic Times headlines + `41,761` Google News RSS backfill across `626` gap days ([`src/data/download_market_news.py`](src/data/download_market_news.py)).
  - **Global Macro**: **`27,103,910` GDELT `gdeltv2` events** queried via BigQuery and aggregated into trailing 48h event counts, tone, Goldstein scale, conflict, and policy shares ([`kernels/gdelt_macro/gdelt_macro.py`](kernels/gdelt_macro/gdelt_macro.py)).

---

### Phase 2 (`M2`): Zero-Lookahead Sentiment & Panel Engineering
- Batch-scored **`548,710` news & filing items** in fp16 on Kaggle T4 using **`convaiinnovations/laya`** and **`ProsusAI/finbert`** ([`kaggle/m2_sentiment/kernel.py`](kaggle/m2_sentiment/kernel.py)):
  - **Laya (`P(pos) - P(neg)`)** produced cleanly centered sentiment (`-0.03` mean; `70%` neutral / `16%` neg / `14%` pos).
  - **FinBERT failed** on Indian corporate filings (saturated `+0.78` mean and inverted unambiguous earnings beats like *"Net profit up 5.2%..."* → `-0.94`) and was parked.
- Constructed the strict chronological **`step1-panel`** (`4,382,424` rows × `34` columns, `23` Z-scored features fit strictly on `train`, [`kaggle/step1_panel/kernel.py`](kaggle/step1_panel/kernel.py)):
  - **`train`**: `2021-01-01 → 2024-12-31` (`2,815,201` rows, `448` symbols, mean `+1.6bp/bar`)
  - **`val`**: `2025-01-01 → 2025-12-31` (`794,574` rows, `474` symbols, mean `-0.1bp/bar`)
  - **`test`**: `2026-01-01 → 2026-11-27` (`772,649` rows, `501` symbols)
  - Targets are cross-sectionally demeaned per `(date, bar_index)` (`fwd_ret_1h_dn`, `fwd_ret_4h_dn`), preventing models from collapsing to constant bull-drift bias.

---

### Phase 3 (`M3–M4`): Multi-Architecture Stage-1 Forecasters
Evaluated across **`1,563,863` common Val+Test rows** (`L=64` hourly sequence context for neural models; `64`-bar cross-sectional + lag engineered features in [`src/models/train_64bar_suite.py`](src/models/train_64bar_suite.py)):

| Model Family | Val `1h` (ICIR) | Val `bar 5` | Test `1h` (ICIR) | Test `4h` (ICIR) | Test `bar 5` (ICIR) | Implementation |
|---|---:|---:|---:|---:|---:|---|
| **M3 LightGBM (Run C)** | `+0.0395` (`+1.32`) | `+0.1236` | `+0.0379` (`+1.36`) | `+0.0281` (`+0.62`) | `+0.0888` (`+1.26`) | [`kaggle/m3_baseline/kernel.py`](kaggle/m3_baseline/kernel.py) |
| **M4 Looped Transformer v2** (`0.22M`) | `+0.0463` (`+1.51`) | `+0.1456` | `+0.0427` (`+1.45`) | `+0.0400` (`+1.14`) | `+0.0926` (`+1.15`) | [`kaggle/m4_looped/kernel.py`](kaggle/m4_looped/kernel.py) |
| **M4 Causal LSTM v1** (`0.28M`) | `+0.0528` (`+1.72`) | `+0.1410` | `+0.0461` (`+1.46`) | `+0.0428` (`+1.03`) | `+0.0961` (`+1.20`) | [`kaggle/m4_lstm/kernel.py`](kaggle/m4_lstm/kernel.py) |
| **M4 Causal Transformer v1** (`0.82M`) | `+0.0540` (`+1.56`) | `+0.1532` | `+0.0490` (`+1.62`) | `+0.0423` (`+1.01`) | `+0.0953` (`+1.20`) | [`kaggle/m4_transformer/kernel.py`](kaggle/m4_transformer/kernel.py) |
| **M4 ResMLP-Mixer / ANN v1** (`0.60M`) | `+0.0576` (`+1.73`) | `+0.1561` | `+0.0485` (`+1.52`) | `+0.0490` (`+1.10`) | `+0.1032` (`+1.30`) | [`kaggle/m4_mlp/kernel.py`](kaggle/m4_mlp/kernel.py) |
| **M4 CrossFormer v2** (`0.80M`) | `+0.0284` (`+1.00`) | — | `+0.0228` (`+0.92`) | `+0.0356` (`+0.77`) | — | [`kaggle/m4_crossformer/kernel.py`](kaggle/m4_crossformer/kernel.py) |
| **Ridge64** (`82 feats`) | `+0.0382` (`+1.11`) | `+0.1562` | `+0.0352` (`+1.22`) | `+0.0249` (`+0.75`) | `+0.1181` (`+1.53`) | [`src/models/train_64bar_suite.py`](src/models/train_64bar_suite.py) |
| **LGBM64_TechOnly** (`52 feats`) | `+0.0529` (`+1.90`) | `+0.1620` | `+0.0530` (`+1.79`) | `+0.0496` (`+1.16`) | `+0.1265` (`+1.76`) | [`src/models/train_64bar_suite.py`](src/models/train_64bar_suite.py) |
| **LGBM64_Ranker** (`LambdaMART`) | `+0.0527` (`+1.75`) | `+0.1614` | `+0.0561` (`+2.04`) | `+0.0495` (`+1.15`) | `+0.1279` (`+1.68`) | [`src/models/train_64bar_suite.py`](src/models/train_64bar_suite.py) |
| **LGBM64_Huber** (`82 feats`) | `+0.0623` (`+1.97`) | `+0.1715` | `+0.0611` (`+1.98`) | `+0.0566` (`+1.30`) | `+0.1302` (`+1.75`) | [`src/models/train_64bar_suite.py`](src/models/train_64bar_suite.py) |
| **XGB64_Huber** (`82 feats`) | `+0.0609` (`+1.94`) | `+0.1699` | `+0.0595` (`+2.04`) | `+0.0565` (`+1.32`) | `+0.1292` (`+1.73`) | [`kaggle/m4_cat_xgb/kernel.py`](kaggle/m4_cat_xgb/kernel.py) |
| **CatBoost64** (`82 feats + sym_cat`) | **`+0.0673`** (`+1.77`) | `+0.1667` | **`+0.0621`** (`+1.79`) | `+0.0566` (`+1.07`) | `+0.1270` (`+1.73`) | [`kaggle/m4_cat_xgb/kernel.py`](kaggle/m4_cat_xgb/kernel.py) |
| **`GrandEns`** (`Cat+LGBM+XGB+MLP+Ridge`) | `+0.0631` (`+1.94`) | **`+0.1754`** | `+0.0600` (`+1.87`) | **`+0.0597` (`+1.32`)** | **`+0.1309`** (`+1.70`) | [`src/models/train_64bar_suite.py`](src/models/train_64bar_suite.py) |

*Key insight*: Pre-2021 training data degrades intraday performance due to NSE tick-size/retail-flow regime shifts, while `Laya` + macro news contributes ~`10.3%–11.7%` of `LGBM64` tree gain.

---

### Phase 4 (`M5`): Cost Audit, Corporate-Action Guard & Stage-2 RL
- **Exact Indian MIS Cost Floor**: `7.53bp` round-trip (`0.003%` stamp buy + `0.025%` STT sell + `0.003%`/side exchange txn + `0.0001%`/side SEBI + `18%` GST on txn/SEBI + `0.02%`/side slippage; stress-tested at `13.5bp` RT).
- **Why `bar 5` (`14:15 → 15:15 IST`) Wins**: Bars `0..4` yield gross spreads (`+1.3bp..+4.6bp`) below the `7.53bp` cost floor (`-27%` net churn); `bar 5` generates `+12–16bp` IC (`+25–29bp` tail spread) with median liquid turnover of `₹21–35 Cr`.
- **Corporate-Action Audit**: Caught 11 unadjusted `bar 5 → bar 6` split discontinuities in `Test 2026` (`|fwd_ret_1h| > 0.25`, e.g., `ZFCVINDIA`, `CUPID`, `VEDL`, `TRENT`, `LICI`); enforced strict liquidity & split guards in [`src/rl/final_liquid_benchmark.py`](src/rl/final_liquid_benchmark.py).
- **MIS vs. CNC Delivery**: Long-only `1–3d` CNC delivery (`~26.2bp` RT STT) lost money (`-18%` to `-23%` 1d/2d), proving intraday `1L+1S` MIS is essential.
- **5× Leverage & Brokerage Math** ([`src/eval/backtest_5x_flat20.py`](src/eval/backtest_5x_flat20.py)):
  - On small capital (`₹1,000–₹2,000`), flat `₹20/order` (`₹80/day`) brokerage completely consumes edge and busts accounts, whereas **Shoonya `₹0` brokerage** (statutory `7.53bp` only) and `5×` MIS keep small-account compounding profitable.

---

### Phase 5 (`M6`): Candlestick Foundation Model (`NeoQuasar/Kronos-small`, `24.74M`)
Tested zero-shot and post-trained **`NeoQuasar/Kronos-small`** directly on **64-bar hourly OHLCV candlestick tokens** for `bar_index == 5` ([`src/models/train_kronos_b5_mps.py`](src/models/train_kronos_b5_mps.py) & [`kaggle/m4_kronos/kernel.py`](kaggle/m4_kronos/kernel.py)):

1. **Stage A (Frozen Backbone Probes on `532,974` windows)**:
   - **Frozen MLP (`KronosHead`)**: Val `b5_liq_1h IC = +0.1577 (ICIR 2.13)` → **OOS Test `2026` `b5_liq_1h IC = +0.1166 (ICIR 1.60)`**, `4h = +0.0697 (0.92)`.
   - Standalone `1×` MIS (`₹1,000` start): Test `₹1,297.87` (`Sh +2.25`, `9/11` green).
2. **Stage B (Post-Trained last 4 Transformer blocks, `10.5M` params, `4` epochs on T4)**:
   - Val `b5_liq_1h = +0.1538 (2.12)` → OOS Test `1h = +0.1120 (1.51)`, **`4h = +0.0731 (0.96)`**.
   - Standalone `1×` MIS: Test `₹1,332.39` (`Sh +2.48`).
3. **Cross-Architecture Value**: Blending orthogonal candlestick predictions with `LightGBM64` + RL pushed `LGBM64_Tech + Kronos_Post + ENS5_PPO` to **Test `₹1,781.65 (+78.2%)`, Sharpe `+4.22`, DD `4.7%`, `11/11` green months**.

---

### Phase 6 (`M7`): Live Paper Trading Deployment (`deploy/`)
Deployed a zero-PyTorch runtime engine ([`src/deploy/live_paper_trader.py`](src/deploy/live_paper_trader.py)) on an Azure `Standard_B2ts_v2` Ubuntu VM via [`deploy/deploy_azure.sh`](deploy/deploy_azure.sh) and [`deploy/bootstrap_vm.sh`](deploy/bootstrap_vm.sh):
- **Distilled Artifacts (`~21 MB` total, in `deploy/artifacts/`)**:
  - `laya_surrogate.npz` (`129 KB` hashing + ridge classifier distilled from Laya, [`src/deploy/build_laya_and_mlp_numpy.py`](src/deploy/build_laya_and_mlp_numpy.py))
  - `m4_mlp_numpy.npz` (`2.3 MB` pure NumPy weights), `lgb82_*.txt` (LightGBM Huber/Reg/Rank), `ridge82.npz`
  - `sac_grand_actor.npz`, `sac_tab64_ens_actor.npz`, `cem_grand_theta.json`, `cem_tab64_ens_theta.json`
- **Automated Schedule**: Azure Logic App boots VM at `08:25 IST` weekdays → systemd service stays warm → downloads `yfinance` 25d hourly bars + RSS/GDELT at `15:15 IST` → executes `safest4_5x`, `safest4_1x`, and `tabens_cem_5x` → logs square-off at `15:28 IST` → triggers Azure IMDS `HTTP 202` self-deallocate at `15:35 IST`.

---

### Phase 7 (`M8`): Rolling Out-of-Sample Evolution & Freestyle 6-Mode GRPO Ablation

1. **Weekly / Monthly Walk-Forward Evolution (`src/rl/rolling_oos_evolution.py`)**:
   - Evolves simplex-capped (`<= 0.35`) weights via **CEM (`5 gens × 80`)** strictly on expanding `[0, T - 30d)` over **10 signals** (`Safest4` + `TabEns_CEM` + `M3/TF News82` + `News_Ann2h` + `Kronos_Frozen` + `Kronos_Post`), then gates candidates on **unseen `[T - 30d, T)` & `[T - 60d, T)` Sharpe**, worst `2M` block Sharpe, worst `30d` DD, and `13.5bp` fee stress.
   - Across `73` weekly rebalances, **`Evolved_Weekly_OOS`** blended `~5.4%` avg (`5–15%` peak) `Kronos_Frozen` + `News_Ann2h` (`32/73` weeks), reaching **`₹81,717` (`+3,986%`, `Sh +4.68`, `100%` 30d wins)** on `Live_WF_OOS (361d, 5× ₹2k)` and **`₹25,246` (`+1,162%`, `Sh +4.63`, DD `26.7%`)** on `Test 2026`.
   - On `Last 2M` (`2026-09-28 → 2026-11-27`, `50%` of `5×` MIS `₹2k` start), **`Safest4_Static`** held tighter (`₹2,491 / +24.56%`, DD `8.8%`) vs `Evolved_Weekly_OOS` (`₹2,315 / +15.77%`, DD `10.7%`).

2. **Freestyle 6-Mode Continual GRPO Ablation (`src/rl/rolling_freestyle_grpo.py`)**:
   - Tested a continually trained **GRPO + PBT neural policy** allowed to freely choose among **`[LS, LL, SS, 1_L, 1_S, CASH]`** on each day (`<= 2 trades/day`).
   - **Empirical verdict**: Unconstrained GRPO gravitated to `SS` (`2` Shorts/day on `360/361` days in `Pure_M`), dropping the Nifty beta hedge and doubling drawdown (`46.5%` DD vs `22.3%` for `1L+1S`, `Sh +2.47` vs `+4.32`). Even weekly-gated (`198 LS / 163 SS`), `1L+1S` outperformed across `361d` (`₹65,518`, `Sh +4.32` vs `₹43,834`, `Sh +3.53`), confirming **forced `1L + 1S` hedging is structurally superior** on `14:15 → 15:15` intraday spreads.

---

## Repository Structure

```text
nse-alpha-rl/
├── README.md                              # Complete project documentation & benchmarks
├── HANDOFF.md                             # Concise engineering log, splits & gotchas
├── requirements.txt                       # Local environment packages
├── configs/
│   └── credentials.example.yml            # Shoonya API credential template (secrets gitignored)
├── kernels/gdelt_macro/                   # BigQuery GDELT global macro extractor
├── kaggle/                                # Kaggle GPU training kernels (T4 / P100)
│   ├── step1_panel/                       # 4.38M × 34 chronological panel builder
│   ├── m2_sentiment/                      # Laya & FinBERT scoring pipelines
│   ├── m3_baseline/ & m3_ab/              # LightGBM baseline + Technical/Sent/Macro attribution
│   ├── m4_transformer/, m4_looped/,       # Sequence DL architectures (0.22M–0.82M)
│   │   m4_lstm/, m4_mlp/, m4_crossformer/
│   ├── m4_cat_xgb/                        # CatBoost64 & XGBoost64 kernels
│   ├── m4_kronos/                         # Kronos-small Kaggle T4 training kernel
│   └── mktnews_s0, s2, s3/                # Sharded Google News RSS backfillers
├── deploy/
│   ├── artifacts/                         # Distilled NumPy/LGBM models & symbol maps (~21 MB)
│   ├── bootstrap_vm.sh                    # Ubuntu systemd + swap setup
│   ├── deploy_azure.sh                    # Azure VM provisioning & bundle script
│   └── requirements_vm.txt                # Lightweight VM dependencies (no PyTorch)
└── src/
    ├── data/                              # Shoonya OAuth, calibration, NSE & GNews fetchers
    ├── models/
    │   ├── train_64bar_suite.py           # 64-bar Ridge / LightGBM suite & GrandEns
    │   └── train_kronos_b5_mps.py         # Pre-tokenized CUDA/MPS Kronos-small trainer
    ├── rl/
    │   ├── build_oof_preds.py             # Multi-year LOYO OOF GBDT predictions
    │   ├── run_rl.py & run_grpo.py        # Cost-aware MIS envs (SAC, PPO, A2C, CEM, GRPO)
    │   ├── compare_all_rl.py              # Cross-method RL comparison
    │   ├── combo_search.py & combo_2trades.py
    │   ├── final_liquid_benchmark.py      # Strict liquid <=2/day 43-model benchmark
    │   ├── rolling_oos_evolution.py       # Walk-forward CEM + unseen 30d/60d stability gate
    │   └── rolling_freestyle_grpo.py      # Continual 6-mode GRPO + PBT RL ablation
    ├── eval/
    │   ├── eval_swing_and_tab64.py        # Intraday MIS vs 1–3d CNC swing test
    │   ├── backtest_6m_winner.py          # Last 6M liquid audit
    │   └── backtest_5x_flat20.py          # 5x leverage + ₹20 flat fee vs ₹0 brok audit
    └── deploy/
        ├── audit_and_export.py            # Export 82-feat models + WITH_NEWS vs ZERO_NEWS audit
        ├── build_laya_and_mlp_numpy.py    # Distill Laya & M4 ResMLP to NumPy
        └── live_paper_trader.py           # Live 15:15 bar-5 paper trader + IMDS auto-stop
```

---

## Public Datasets (Kaggle)

All core raw and processed datasets used across `M1–M8` are published publicly on Kaggle (`roronoazoro3008/*`):

| Dataset | Contents | Size (Compressed) | Kaggle Link |
|---|---|---|---|
| **Unified Step-1 Panel (`step1-panel`)** | `4,382,424 × 34` chronological panel (`train <= 2024`, `val 2025`, `test >= 2026`) + train-only scalers | `240 MB` | [roronoazoro3008/step1-panel](https://www.kaggle.com/datasets/roronoazoro3008/step1-panel) |
| **Calibrated Hourly Prices (`m1-prices-hourly`)** | 3-source calibrated NSE hourly OHLCV (`501` symbols, `2021–2026`) | `110 MB` | [roronoazoro3008/m1-prices-hourly](https://www.kaggle.com/datasets/roronoazoro3008/m1-prices-hourly) |
| **NSE Announcements (`m1-announcements`)** | `161,575` deduplicated corporate filings (`2021–2026`, IST timestamps) | `12 MB` | [roronoazoro3008/m1-announcements](https://www.kaggle.com/datasets/roronoazoro3008/m1-announcements) |
| **Indian Market News (`m1-news-et-gnews`)** | `345,991` Economic Times + `41,761` Google News RSS backfill headlines | `40 MB` | [roronoazoro3008/m1-news-et-gnews](https://www.kaggle.com/datasets/roronoazoro3008/m1-news-et-gnews) |
| **GDELT Global Macro (`gdelt-macro-2021-2026`)** | `27.1M` GDELT `gdeltv2` events rolled into 48h IST macro indicators | `2.2 GB` | [roronoazoro3008/gdelt-macro-2021-2026](https://www.kaggle.com/datasets/roronoazoro3008/gdelt-macro-2021-2026) |
| **Scored News Items (`m2-news-scored`)** | `548,710` items scored with `Laya` & `FinBERT` | `34 MB` | [roronoazoro3008/m2-news-scored](https://www.kaggle.com/datasets/roronoazoro3008/m2-news-scored) |
| **M3 LightGBM Baseline (`m3-baseline-c-results`)** | Baseline Run-C predictions & benchmark JSON | `38 MB` | [roronoazoro3008/m3-baseline-c-results](https://www.kaggle.com/datasets/roronoazoro3008/m3-baseline-c-results) |

Quick download into `data/kaggle/` via Kaggle CLI:

```bash
kaggle datasets download -d roronoazoro3008/step1-panel -p data/kaggle/step1_panel_out --unzip
```

---

## Reproducing Benchmarks Locally

```bash
# 1. Setup virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download step1-panel (required for Stage-1/Stage-2 training & backtests)
kaggle datasets download -d roronoazoro3008/step1-panel -p data/kaggle/step1_panel_out --unzip

# 3. Optional: configure broker credentials only if pulling fresh Shoonya data
cp configs/credentials.example.yml configs/credentials.yml

# 4. Train/evaluate 64-bar suite & Kronos-small (on CUDA or Apple MPS; downloads NeoQuasar/Kronos-small from HF)
python -m src.models.train_64bar_suite
python -m src.models.train_kronos_b5_mps --epochs-post 4

# 5. Run strict liquid benchmark (<= 2 trades/day, Turn >= ₹2 Cr, 1L+1S)
python -m src.rl.final_liquid_benchmark

# 6. Run zero-lookahead walk-forward evolution & Freestyle 6-mode GRPO (Shoonya ₹0 charges)
python -m src.rl.rolling_oos_evolution
python -m src.rl.rolling_freestyle_grpo
```

---

## License & Mandatory Attribution

This repository—including all source code, architectures, distilled weights in [`deploy/artifacts/`](deploy/artifacts), and models trained or derived from this pipeline—is released under the **[Modified MIT License (With Mandatory Attribution)](LICENSE)**.

If you use, reference, fork, fine-tune, or build upon this project or any of its models in research, open-source repositories, or commercial products, **you must credit the creator and link this project**:

> **Attribution:** *Built upon / referenced from **NSE Alpha RL** (`https://github.com/RohitSwami33/nse-alpha-rl`) by **Rohit Swami**.*

---

## Disclaimer

*This repository is for quantitative research, architecture benchmarking, and paper-trading education. Backtested and paper-traded results do not guarantee future performance in live markets.*
