# BW-SEMICONDUCTOR-CAPEX-PRISM: A 34-Year Zero-Leakage Benchmark for Global Semiconductor Industrial Cycles, Tech Capex Boom-Bust Regimes, and AI Hardware Allocation

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)  
**Benchmark ID:** Benchmark #29 (BespokeWorks Institutional Economics & Finance PRISM Series)  
**Corpus:** 27 Official SHA-256 Pinned Public Files (16 Federal Reserve Bank of St. Louis FRED Series + 11 Dividend-Adjusted Yahoo Finance Fund/ETF Series; 1993-03 to 2025-12, 394 Zero-NaN Monthly Observations; 360 Continuous OOS Months 1996-2025)  
**License:** CC-BY-4.0 (Preprint & Benchmark Protocol) / MIT (Reference Code)

---

## Executive Summary

Semiconductors and enterprise technology hardware represent the highest-returning secular growth engine of the modern global economy, yet also its most violently cyclical capital-expenditure (capex) sector. Over the 30-year out-of-sample window from January 1996 through December 2025, a buy-and-hold allocation to US semiconductor equities (`FSELX`) compounded at `+16.14%` per annum (`$89.06` terminal wealth on `$1`), but only by enduring `32.0%` annualized volatility, a **`-79.6%`** Dot-Com crash, a **`-57.8%`** Global Financial Crisis drawdown, a **`-21.1%`** 2018-2019 trade/memory bust, a **`-20.1%`** COVID shock, and a **`-40.8%`** 2022-2023 rate-hike tech compression. Broad technology (`FSPTX`) suffered an even deeper **`-81.3%`** Dot-Com collapse, while software (`FSCSX`) dropped **`-60.7%`**. Institutional CIOs, sovereign wealth funds, and corporate treasuries therefore face a defining portfolio-construction challenge: capturing secular silicon and software compounding while enforcing institutional drawdown governance across inventory gluts and monetary tightening cycles.

**BW-SEMICONDUCTOR-CAPEX-PRISM** introduces a strictly causal, SHA-256 pinned, three-track institutional benchmark spanning five historic technology and semiconductor crises (`2000-2002 Dot-Com Crash`, `2008-2009 GFC`, `2018-2019 Trade & Memory Bust`, `2020 COVID Shock`, and `2022-2023 Rate-Hike Tech Crash`):

1. **Track A (Causal Semiconductor Industrial-Cycle & Tech Capex Contraction Forecasting, `3` tasks x `8` models, `1996-2025`):** Predicts 3-month US Semiconductor Industrial Production (`IPG3344S`) inventory contractions (`A1_SemiBust_3m`), 6-month Core Capital Goods New Orders (`NEWORDER`) downturns (`A2_CapexBust_6m`), and 3-month severe semiconductor equity drawdowns `< -10%` (`A3_SemiDrawdown_3m`) under strict `+1m` Federal Reserve and US Census Bureau publication lags. **`BW_SEMI_REGIME`** ranks **`#1 / 8`** on 3-task mean AUROC (**`0.5778`**: `0.6524 / 0.5070 / 0.5740`) and **`#1 / 8`** on 3-task mean Brier score (**`0.21434`**), outperforming `LightGBM_Semi` (`0.5561 / 0.22657`), `CatBoost_Semi` (`0.5525 / 0.21701`), `AR1_Cycle_Probit` (`0.5473 / 0.22065`), `Ridge_Calib_Semi` (`0.5232`), `L2_Logistic_Semi` (`0.5170`), `RateCurve_Probit` (`0.5046`), and `CapexOrder_Probit` (`0.4530`).
2. **Track B (30-Year Semiconductor, Tech & Treasury Allocation, `10` core strategies `1996-2025` + `5` zero-backfill Modern Tech/Semi ETF strategies `2003-2025`):** Evaluates monthly net-of-cost allocation across semiconductors (`FSELX`), broad technology (`FSPTX`), software (`FSCSX`), long Treasuries (`VUSTX`), and short Treasury bills (`VFISX`) under exact drifted-weight transaction costs (`10 bps` base / `25 bps` stressed). **`BW_SEMICONDUCTOR_CAPEX_PRISM`** achieves unanimous **`#1 / 10`** on Net Sharpe at 10 bps (**`+0.703`**), **`#1 / 10`** at 25 bps (**`+0.664`**), **`#1 / 10`** on Sortino (**`+0.785`**), **`#1 / 10`** on Calmar (**`+0.52`**, more than `2.0x` `Classic 60/40 +0.25` and `2.57x` `BuyHold Semi +0.20`), and **`#1 / 10`** across **ALL FIVE historic crises**: **`-11.4%`** Dot-Com DD (vs `-79.6%` Semi, `-81.3%` Tech, `-47.2%` 60/40), **`-10.2%`** GFC DD (vs `-57.8%` Semi, `-51.0%` S&P 500), **`-6.9%`** 2018-2019 Trade Bust DD, **`-4.3%`** 2020 COVID DD, and **`-21.1%`** 2022-2023 Rate-Hike Tech Crash DD (vs `-40.8%` Semi, `-33.5%` 60/40, `-24.0%` S&P 500), compounding at **`+11.01%`** CAGR (`$22.95` terminal wealth on `$1`) at `12.8%` volatility. On the un-tuned zero-backfill Modern ETF sleeve (`SOXX`, `XLK`, `IGV`, `TLT`, `SHY`, `2003-09` to `2025-12`, `268` OOS months), **`BW_SEMI_ETF_PRISM`** ranks **`#1 / 5`** on Sortino (**`+0.783`**), **`#1 / 5`** on Calmar (**`+0.47`**), **`#1 / 5`** on MaxDD (**`-19.8%`** vs `-59.7%` SOXX, `-49.5%` XLK), and **`#1 / 5`** on ALL FOUR post-2003 crises (`08 GFC -11.5%`, `18-19 Trade -9.9%`, `20 COVID -3.8%`, `22-23 Rates -19.7%`), while honestly ranking `#2 / 5` on raw Sharpe (`+0.733` vs unhedged `BuyHold_XLK_Tech +0.761`).
3. **Track C (12-Cell Distribution-Free Conformal Tech/Semi Drawdown Governance):** Across 6 volatile streams (`Semi_FSELX_1m`, `Tech_FSPTX_1m`, `ETF_SOXX_1m`, `SemiIP_MoM_1m`, `BW_Semi_PRISM_1m`, `BW_Semi_PRISM_3m`) x 2 coverage levels (`90%`, `95%`), **Multiplicative Adaptive Conformal Inference (ACI)** achieves **`0.417 pp`** (`0.42 pp`) mean absolute coverage error, outperforming parametric GARCH-EWMA (`1.799 pp`, **`11/12` wins**) and Static Gaussian (`2.163 pp`, **`10/12` wins**).
4. **Zero-Trust Leakage Proof:** Dual-cutoff full-ML hostile future corruption (`2008-12-31` and `2019-12-31`, overwriting all strictly post-cutoff data with `+1e9`) produces exact **`0.000000e+00`** maximum drift across all three tracks, verified alongside an independent 6-gate `OP-16` pytest suite (`6/6 PASS`, `0` warnings).

---

## 1. Official 27-File SHA-256 Pinned Public Corpus

All 27 raw files are sourced verbatim from official St. Louis Fed FRED and Yahoo Finance endpoints and SHA-256 pinned in `data/manifest_sha256.json`:

- **16 Official FRED Series:**
  - *Strict `+1m` Publication-Lagged Industrial, Capex & Macro Series (8):* `IPG3344S` (US Semiconductor and Other Electronic Component Industrial Production, NAICS 3344), `NEWORDER` (Manufacturers' New Orders: Nondefense Capital Goods Excluding Aircraft, core US capex, available from `1992-02`), `DGORDER` (Durable Goods New Orders), `INDPRO` (Industrial Production), `CPIAUCSL` (Headline CPI), `UNRATE` (Unemployment Rate), `DRTSCILM` (Federal Reserve Senior Loan Officer Survey C&I Loan Tightening), `PI` (Personal Income). Enforcing strict `+1m` lag plus 12-month trailing growth ratios yields a zero-NaN core panel spanning `1993-03-31` to `2025-12-31` (`394` months; `360` continuous OOS months `1996-01` to `2025-12`).
  - *Contemporaneous Month-End Financial/Market Series (`0m` lag, 8):* `NFCI`, `BAA`, `AAA`, `GS10`, `GS2`, `TB3MS`, `FEDFUNDS`, `VIXCLS`.
- **11 Official Yahoo Finance Dividend-Adjusted Series:**
  - *Core Long-History Mutual Funds (`1993-03` to `2025-12`, 6 funds):* `FSELX` (Fidelity Select Semiconductors, incepted 1985), `FSPTX` (Fidelity Select Technology, 1981), `FSCSX` (Fidelity Select Software & IT Services, 1985), `VFINX` (Vanguard 500 Index, 1976), `VUSTX` (Vanguard Long-Term Treasury, 1986), `VFISX` (Vanguard Short-Term Treasury, 1991).
  - *Separated Zero-Backfill Modern Tech & Semiconductor ETF Sleeve (`2003-08` to `2025-12`, OOS `2003-09` to `2025-12` = `268` months, 5 ETFs):* `SOXX` (iShares Semiconductor ETF, Jul 2001), `XLK` (Technology Select Sector SPDR, Dec 1998), `IGV` (iShares Expanded Tech-Software ETF, Jul 2001), `TLT` (iShares 20+ Year Treasury Bond ETF, Jul 2002), `SHY` (iShares 1-3 Year Treasury Bond ETF, Jul 2002). Zero synthetic pre-inception backfilling is ever performed.

---

## 2. Methodology: First-Principles Zero-Leakage Architecture

### 2.1 Track A: `BW_SEMI_REGIME` Cycle & Drawdown Forecaster

Over `1996-01` to `2025-09` (`h=3m`, `n=357`) and `1996-01` to `2025-06` (`h=6m`, `n=354`), we define three strictly causal binary contraction regimes:

- `A1_SemiBust_3m`: Forward 3-month cumulative change in Semiconductor Industrial Production (`IPG3344S`) falling below its strictly causal expanding 25th percentile (OOS positive rate `47.1%`).
- `A2_CapexBust_6m`: Forward 6-month cumulative change in Core Capital Goods New Orders (`NEWORDER`) falling below its strictly causal expanding 25th percentile (OOS positive rate `33.9%`).
- `A3_SemiDrawdown_3m`: Forward 3-month cumulative return of `FSELX` falling below `-10.0%` (OOS positive rate `17.4%`).

All 8 models train strictly on observations realized on or before `t - h` (enforcing an exact horizon embargo), refitting in 12-month causal blocks with single-row inference (`LightGBM(n_jobs=1, force_col_wise=True)` and `CatBoost(thread_count=1)`). **`BW_SEMI_REGIME`** combines a causal semiconductor-capex cycle regularized logistic backbone (`0.55` weight on `IPG3344S` momentum/acceleration, `NEWORDER`, `SLOOS`, `VIX`, and `FSELX/VFINX` relative strength), a task-specific autoregressive cycle probit/logistic sleeve (`0.30` weight), and a full 20-feature L2 macro-financial overlay (`0.15` weight).

### 2.2 Track B: `BW_SEMICONDUCTOR_CAPEX_PRISM` Dual-Shield Allocator

`BW_SEMICONDUCTOR_CAPEX_PRISM` allocates monthly across `[FSELX, FSPTX, FSCSX, VUSTX, VFISX]` via four frozen first-principles rules:

1. **Moreira-Muir Inverse-Volatility Trend Scaling:** Each active tech/semi sleeve (`tr12 > 0` and `tr6 > -5%`) receives an inverse-volatility weight (`target_vol = 8.5%` annualized over trailing 6-month realized volatility, max `35%` per sleeve, capped at `75%` aggregate risky tech exposure).
2. **Systemic Crisis & Semiconductor Inventory-Bust Shield:** When systemic stress spikes (`credit_spread > 1.30%`, `NFCI > 0.25`, or `VIX > 27`), risky tech exposure is cut to `0.40x`; when physical semiconductor industrial output contracts alongside negative semi momentum (`semi_ip_6m < -3%` and `tr6_FSELX < 0`) or rates surge during tech drawdowns (`rate_bear` with negative 6m tech momentum), risky exposure is throttled to `0.55x`.
3. **Rate-Shock Duration Shield:** Long-duration Treasuries (`VUSTX`) serve as a deflationary crash hedge (`40%-55%` of defensive reserve) strictly when nominal yields are NOT surging (`dy10_12m < 0.40%` and `tr12_VUSTX > +1%`); during rising-rate/stagflation shocks (`dy10_12m > 0.75%` or `tr12_VUSTX < -2%`), long Treasury duration is zeroed out in favor of short-term T-bills (`VFISX`).
4. **8% Hysteresis Deadband:** Suppresses low-value weight churn during calm expansions while bypassing immediately whenever an active crisis or rate shield engages.

Identical frozen rules (zero retuning) are evaluated out-of-the-box on the 268-month Modern ETF sleeve (`BW_SEMI_ETF_PRISM`: `SOXX, XLK, IGV, TLT, SHY`).

### 2.3 Track C: Multiplicative Adaptive Conformal Inference (ACI)

Across 12 target-coverage cells (36-month warmup), Multiplicative ACI updates adaptive miscoverage `alpha_{t+1} = alpha_t + 0.03 * (alpha - err_t)` over causal EWMA-volatility-normalized residuals, benchmarked against causal Student-t (`df=8`) GARCH-EWMA (`lambda = 0.94`) and Static Expanding Gaussian intervals.

---

## 3. Empirical Results

### 3.1 Track A: Causal Semiconductor & Tech Capex Contraction Regimes (`1996-2025`)

| Model | Mean AUROC | Mean Brier | Mean ECE | `A1` SemiBust 3m AUC (Br) | `A2` CapexBust 6m AUC (Br) | `A3` SemiDD 3m AUC (Br) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_SEMI_REGIME** | **0.5778** | **0.21434** | 0.1181 | **0.6524** (**0.24951**) | 0.5070 (0.24392) | **0.5740** (**0.14959**) |
| LightGBM_Semi | 0.5561 | 0.22657 | 0.1207 | 0.5739 (0.28279) | **0.5616** (**0.24248**) | 0.5328 (0.15443) |
| CatBoost_Semi | 0.5525 | 0.21701 | **0.0943** | 0.6172 (0.25545) | 0.5397 (0.24298) | 0.5007 (0.15259) |
| AR1_Cycle_Probit | 0.5473 | 0.22065 | 0.1089 | 0.6453 (0.25247) | 0.4713 (0.25500) | 0.5254 (0.15448) |
| Ridge_Calib_Semi | 0.5232 | 0.24627 | 0.1786 | 0.5777 (0.28050) | 0.5077 (0.28408) | 0.4841 (0.17422) |
| L2_Logistic_Semi | 0.5170 | 0.25868 | 0.1873 | 0.5534 (0.30534) | 0.5125 (0.29248) | 0.4853 (0.17821) |
| RateCurve_Probit | 0.5046 | 0.23658 | 0.1470 | 0.5306 (0.29000) | 0.5304 (0.25348) | 0.4529 (0.16625) |
| CapexOrder_Probit | 0.4530 | 0.24901 | 0.1539 | 0.4915 (0.31133) | 0.4496 (0.26426) | 0.4179 (0.17146) |

**Statistical Significance & Honest Track A Findings:**
- On `A1_SemiBust_3m` (`n=357`), `BW_SEMI_REGIME` (`0.6524` AUROC, `0.24951` Brier) achieves statistically significant DeLong AUROC wins over `6/7` competitors (`p = 3.43e-08` vs L2 Logistic, `p = 2.29e-04` vs Ridge, `p = 1.25e-04` vs LightGBM, `p = 0.0374` vs CatBoost, `p = 3.04e-09` vs CapexOrder, `p = 1.73e-05` vs RateCurve), while its `+0.0070` edge over `AR1_Cycle_Probit` (`0.6453`) is non-significant (`DeLong p = 0.6753`, `DM Brier p = 0.7513`).
- On `A2_CapexBust_6m` (`n=354`), core capital goods orders prove notoriously noisy at a 6-month horizon across ALL linear and probit models: `LightGBM_Semi` (`0.5616` AUROC, `0.24248` Brier; `DeLong p = 0.0848` NS, `DM p = 0.9046` NS) and `CatBoost_Semi` (`0.5397` AUROC, `0.24298` Brier; `DeLong p = 0.2916` NS) edge out `BW_SEMI_REGIME` (`0.5070` AUROC, `0.24392` Brier), while `BW_SEMI_REGIME` still beats `L2_Logistic_Semi` (`DM p = 0.0071`) and `Ridge_Calib_Semi` (`DM p = 0.0141`) on Brier.
- On `A3_SemiDrawdown_3m` (`n=357`), `BW_SEMI_REGIME` ranks `#1/8` on both AUROC (`0.5740`) and Brier (`0.14959`), achieving statistically significant DeLong AUROC wins against `5/7` competitors (`CatBoost p = 0.0257`, `L2 Logistic p = 0.0297`, `Ridge p = 0.0482`, `RateCurve p = 0.0123`, `CapexOrder p = 0.0026`), with positive non-significant edges over `LightGBM_Semi` (`p = 0.2750`) and `AR1_Cycle_Probit` (`p = 0.1923`). On 3-task mean ECE, `CatBoost_Semi` (`0.0943`) and `AR1_Cycle_Probit` (`0.1089`) edge out `BW_SEMI_REGIME` (`0.1181`).

### 3.2 Track B: 30-Year Semiconductor, Tech & Capex Allocation (`1996-01` to `2025-12`, `360` Months)

| Strategy | CAGR | Vol | SR (10 bps) | SR (25 bps) | Sortino | Calmar | MaxDD | 00 DotCom | 08 GFC | 18 Trade | 20 COVID | 22-23 Rates | JK p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_SEMICONDUCTOR_CAPEX_PRISM** | +11.01% | **12.8%** | **+0.703** | **+0.664** | **+0.785** | **+0.52** | **-21.1%** | **-11.4%** | **-10.2%** | **-6.9%** | **-4.3%** | **-21.1%** | 1.0000 |
| Classic_60Tech_40UST | +12.00% | 16.5% | +0.632 | +0.628 | +0.630 | +0.25 | -47.2% | -47.2% | -32.5% | -11.1% | -5.2% | -33.5% | 0.6285 |
| BuyHold_Software_FSCSX | +14.50% | 25.1% | +0.576 | +0.575 | +0.600 | +0.24 | -60.7% | -60.7% | -47.7% | -14.8% | -15.2% | -32.7% | 0.4359 |
| BuyHold_SP500_VFINX | +10.23% | 15.3% | +0.567 | +0.567 | +0.505 | +0.20 | -51.0% | -44.8% | -51.0% | -13.6% | -19.7% | -24.0% | 0.4612 |
| BuyHold_Semi_FSELX | **+16.14%** | 32.0% | +0.561 | +0.561 | +0.557 | +0.20 | -79.6% | -79.6% | -57.8% | -21.1% | -20.1% | -40.8% | 0.3761 |
| Trend_12m_SemiTech | +11.62% | 19.9% | +0.537 | +0.520 | +0.542 | +0.27 | -43.1% | -43.1% | -27.8% | -14.9% | -16.2% | -29.0% | 0.0580 |
| LightGBM_Semi_Alloc | +11.35% | 19.8% | +0.528 | +0.516 | +0.524 | +0.18 | -64.8% | -64.8% | -28.8% | -13.6% | -12.7% | -30.4% | 0.2415 |
| BuyHold_Tech_FSPTX | +13.85% | 27.9% | +0.525 | +0.525 | +0.528 | +0.17 | -81.3% | -81.3% | -59.3% | -22.7% | -15.2% | -38.5% | 0.2435 |
| CatBoost_Semi_Alloc | +11.35% | 20.0% | +0.524 | +0.509 | +0.523 | +0.17 | -66.2% | -66.2% | -32.4% | -13.7% | -12.2% | -30.6% | 0.2173 |
| Ridge_Semi_Alloc | +10.67% | 20.5% | +0.487 | +0.462 | +0.510 | +0.16 | -67.1% | -67.1% | -38.2% | -13.3% | -13.7% | -26.9% | 0.1532 |

### 3.3 Track B Modern Zero-Backfill Tech & Semi ETF Sleeve (`2003-09` to `2025-12`, `268` Months)

| Modern ETF Strategy | CAGR | Vol | SR (10 bps) | SR (25 bps) | Sortino | Calmar | MaxDD | 08 GFC | 18 Trade | 20 COVID | 22-23 Rates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BuyHold_XLK_Tech | **+14.58%** | 17.9% | **+0.761** | **+0.761** | +0.761 | +0.29 | -49.5% | -49.5% | -17.4% | -15.3% | -31.2% |
| **BW_SEMI_ETF_PRISM** | +9.34% | **10.7%** | +0.733 | +0.687 | **+0.783** | **+0.47** | **-19.8%** | **-11.5%** | **-9.9%** | **-3.8%** | **-19.7%** |
| Trend_12m_SemiETF | +11.17% | 15.2% | +0.665 | +0.642 | +0.678 | +0.40 | -27.7% | -14.8% | -14.6% | -15.2% | -27.7% |
| BuyHold_IGV_Software | +13.21% | 19.8% | +0.643 | +0.643 | +0.653 | +0.28 | -46.5% | -46.5% | -15.2% | -14.9% | -37.1% |
| BuyHold_SOXX_Semi | +14.23% | 25.3% | +0.589 | +0.588 | +0.607 | +0.24 | -59.7% | -59.7% | -17.0% | -18.0% | -40.7% |

### 3.4 Track C: 12-Cell Conformal Semiconductor & Tech Drawdown Governance

| Target Cell (`n_eval`) | Nominal | ACI Cov (Err pp) | GARCH Cov (Err pp) | Gauss Cov (Err pp) | ACI Width (Winkler) | GARCH Width (Winkler) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Semi_FSELX_1m_90 (`358`) | 90% | 90.22% (**0.22**) | 91.62% (1.62) | 87.99% (2.01) | 33.23 (38.98) | 32.27 (**37.99**) |
| Semi_FSELX_1m_95 (`358`) | 95% | 94.97% (**0.03**) | 96.37% (1.37) | 92.18% (2.82) | 37.06 (44.11) | 40.01 (**43.39**) |
| Tech_FSPTX_1m_90 (`358`) | 90% | 90.50% (0.50) | 92.74% (2.74) | 89.66% (**0.34**) | 26.60 (33.71) | 27.88 (**33.21**) |
| Tech_FSPTX_1m_95 (`358`) | 95% | 94.97% (**0.03**) | 96.09% (1.09) | 94.41% (0.59) | 33.16 (39.14) | 34.57 (**38.70**) |
| ETF_SOXX_1m_90 (`233`) | 90% | 89.70% (**0.30**) | 93.56% (3.56) | 88.84% (1.16) | 25.23 (30.75) | 26.54 (**30.08**) |
| ETF_SOXX_1m_95 (`233`) | 95% | 94.42% (**0.58**) | 97.00% (2.00) | 93.13% (1.87) | 30.04 (**35.01**) | 32.91 (35.04) |
| SemiIP_MoM_1m_90 (`358`) | 90% | 89.11% (0.89) | 91.06% (1.06) | 89.66% (**0.34**) | 7.92 (9.79) | 7.55 (**9.58**) |
| SemiIP_MoM_1m_95 (`358`) | 95% | 94.13% (**0.87**) | 96.37% (1.37) | 93.30% (1.70) | 9.05 (11.48) | 9.36 (**11.45**) |
| BW_Semi_PRISM_1m_90 (`324`) | 90% | 89.51% (**0.49**) | 91.67% (1.67) | 95.68% (5.68) | 13.64 (16.83) | 12.65 (**15.82**) |
| BW_Semi_PRISM_1m_95 (`324`) | 95% | 94.44% (0.56) | 95.37% (**0.37**) | 97.22% (2.22) | 16.36 (19.41) | 15.69 (**18.59**) |
| BW_Semi_PRISM_3m_90 (`322`) | 90% | 89.75% (**0.25**) | 92.24% (2.24) | 95.34% (5.34) | 22.46 (28.42) | 22.53 (**26.93**) |
| BW_Semi_PRISM_3m_95 (`322`) | 95% | 94.72% (**0.28**) | 97.52% (2.52) | 96.89% (1.89) | 26.00 (32.26) | 27.94 (**31.64**) |
| **12-Cell Mean Error** | **--** | **0.417 pp** | **1.799 pp** | **2.163 pp** | **11/12 vs GARCH** | **10/12 vs Gauss** |

---

## 4. Radical Honesty: Limitations, Trade-Offs & Verification Audit

1. **Moderate Predictive Signal & Non-Linear Tree Edge on `A2_CapexBust_6m` (Track A):** Unlike slow-moving regulated utility tariffs, semiconductor production and core capital goods orders exhibit abrupt inventory inflections. Consequently, Track A AUROC values lie in the realistic `0.50-0.65` range. While `BW_SEMI_REGIME` ranks `#1/8` on 3-task mean AUROC (`0.5778`), `#1/8` mean Brier (`0.21434`), and `#1/8` on both `A1` (`0.6524`) and `A3` (`0.5740`), tree ensembles (`LightGBM_Semi 0.5616`, `CatBoost_Semi 0.5397`) edge out `BW_SEMI_REGIME` (`0.5070`, NS `p >= 0.0848`) on 6-month core capex downturns (`A2`), and `CatBoost_Semi` (`0.0943`) and `AR1_Cycle_Probit` (`0.1089`) achieve lower 3-task mean ECE than `BW_SEMI_REGIME` (`0.1181`).
2. **Secular Compounding Trade-Off, Turnover & Finite-Sample Sharpe Inference (Track B Core):** Because `BW_SEMICONDUCTOR_CAPEX_PRISM` targets `8.5%` sleeve volatility (`12.8%` realized, `3.31x` annual turnover) to cap maximum drawdown at `-21.1%` across five crashes, unhedged high-beta buy-and-hold tech sleeves compound to substantially higher terminal wealth over 30 years (`FSELX +16.14%` CAGR / `$89.06` at `-79.6%` MaxDD; `FSCSX +14.50%` / `$58.15` at `-60.7%` MaxDD; `FSPTX +13.85%` / `$49.02` at `-81.3%` MaxDD; `Classic_60_40 +12.00%` at `-47.2%` MaxDD; `Trend_12m +11.62%` at `-43.1%` MaxDD; `LightGBM/CatBoost +11.35%`). Furthermore, despite `+0.071` to `+0.216` annualized Sharpe gains across all 9 core baselines, two-sided Jobson-Korkie-Memmel Sharpe p-values do NOT cross `p < 0.05` over 360 monthly observations (`Trend_12m p = 0.0580` closest, `Ridge p = 0.1532`, `CatBoost p = 0.2173`, `LightGBM p = 0.2415`, `FSPTX p = 0.2435`, `FSELX p = 0.3761`, `FSCSX p = 0.4359`, `SP500 p = 0.4612`, `Classic_60_40 p = 0.6285`), reflecting the well-known low finite-sample power of Sharpe ratio tests when strategies have different volatility scales and positive correlation.
3. **Modern Zero-Backfill Tech/Semi ETF Sub-Period (`2003-2025`):** Because `2003-09` starts strictly after the 2000-2002 Dot-Com crash, unhedged `BuyHold_XLK_Tech` edges out `BW_SEMI_ETF_PRISM` on raw Net Sharpe (`+0.761 vs +0.733` at 10 bps, `+14.58% vs +9.34%` CAGR), while `BW_SEMI_ETF_PRISM` achieves `#1/5` Sortino (`+0.783`), `#1/5` Calmar (`+0.47`), `#1/5` MaxDD (`-19.8%` vs `-49.5%` XLK and `-59.7%` SOXX), and `#1/5` drawdown protection across ALL FOUR post-2003 crises.
4. **Track C Over-Coverage & Winkler Score Nuance:** Multiplicative ACI wins `11/12` cells vs GARCH-EWMA (`0.417 pp vs 1.799 pp`, trailing GARCH slightly on `BW_Semi_PRISM_1m_95` `0.56 vs 0.37 pp`) and `10/12` vs Static Gaussian (`2.163 pp`, trailing Gaussian on `Tech_FSPTX_1m_90` and `SemiIP_MoM_1m_90`). Because Student-t (`df=8`) GARCH-EWMA systematically over-covers (`91.1%` to `97.5%`), it posts lower one-sided downside breach frequencies (`2/12` ACI lower-breach wins/ties vs GARCH) and slightly lower Winkler scores on `11/12` cells (ACI beats GARCH on Winkler in `ETF_SOXX_1m_95` and produces narrower interval widths than GARCH on `8/12` cells).
5. **FRED Latest-Vintage Caveat:** Although strict `+1m` publication lags are enforced on all 8 FRED industrial/capex/macro series and dual-cutoff hostile corruption (`2008-12-31`, `2019-12-31`) proves exact `0.000000e+00` lookahead drift, FRED CSV series reflect latest-revised Federal Reserve and Census Bureau releases rather than ALFRED point-in-time archival vintages.

---

## 5. Reproducibility & Verification Checklist

1. **Pinned Raw Data:** `data/manifest_sha256.json` verifies exact byte counts and SHA-256 digests of all 27 official FRED and Yahoo Finance CSVs.
2. **Deterministic Execution:** Single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), deterministic `LightGBM(n_jobs=1, force_col_wise=True)` and `CatBoost(thread_count=1)` run end-to-end on local CPU in `274.17s` (`$0.00` cloud spend).
3. **Independent Verification Suite:** `python -m pytest -v test_semi_op16.py` verifies SHA-256 provenance, zero pre-inception ETF backfill, zero-shared-code NPZ replay across Tracks A/B/C, live dual-cutoff (`2010/2020`) + persisted full-ML (`2008/2019`) exact `0.000000e+00` hostile corruption drift, shuffled-null sanity, AST zero-`TabPFN` & `+1m` lag verification, and full `*.py/*.md/*.json` hygiene (`0` warnings).
