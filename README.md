# BW-SEMICONDUCTOR-CAPEX-PRISM

**34-Year Zero-Leakage Global Semiconductor Industrial Cycle, Tech Capex Boom-Bust, and AI Hardware Regime Allocation Benchmark (1993-2025)**

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)  
**Preprint:** BespokeWorks AI Preprint #230 (Benchmark #29) | `BW_SEMICONDUCTOR_CAPEX_PRISM_PREPRINT.pdf` (CC-BY-4.0)  
**Code License:** MIT

## Headline Verified Results (`360` OOS Months, `1996-2025`, `27` Official FRED/Yahoo Files)

- **Zero-Leakage Audit:** Dual-cutoff full-ML hostile future corruption (`2008-12-31`, `2019-12-31`, `+1e9`) = **`0.000000e+00`** max drift across Tracks A, B, and C; independent zero-shared-code NPZ replay = **`0.000e+00`** drift; `pytest -v test_semi_op16.py` = **`6/6 PASS` (`0` warnings)**.
- **Track A (Semiconductor Production, Core Capex & Drawdown Regimes, `3` tasks x `8` models):** `BW_SEMI_REGIME` ranks **`#1/8`** on 3-task Mean AUROC (**`0.5778`**) and **`#1/8`** Mean Brier (**`0.21434`**), honestly disclosing `LightGBM/CatBoost` `A2` capex edges and `CatBoost/AR1` ECE edges.
- **Track B Core (`10` Allocators, `10/25 bps` TC):** `BW_SEMICONDUCTOR_CAPEX_PRISM` ranks unanimous **`#1/10`** Net Sharpe (**`+0.703`** at 10 bps / **`+0.664`** at 25 bps), **`#1/10`** Sortino (**`+0.785`**), **`#1/10`** Calmar (**`+0.52`**), **`#1/10`** MaxDD (**`-21.1%`** vs `-79.6%` FSELX & `-81.3%` FSPTX), and **`#1/10` across ALL FIVE crises** (`00-02 Dot-Com -11.4%`, `08 GFC -10.2%`, `18-19 Trade -6.9%`, `20 COVID -4.3%`, `22-23 Rates -21.1%`), earning **`+11.01%`** CAGR at `12.8%` vol. On un-tuned zero-backfill Modern ETFs (`SOXX/XLK/IGV/TLT/SHY`, `2003-2025`, `268` mos), `BW_SEMI_ETF_PRISM` sweeps Sortino (`+0.783`), Calmar (`+0.47`), MaxDD (`-19.8%`), and all 4 post-2003 crises while honestly ranking `#2/5` raw Sharpe (`+0.733` vs `XLK +0.761`).
- **Track C (`12`-Cell Conformal Governance):** Multiplicative ACI achieves **`0.417 pp`** mean error, beating `GARCH-EWMA` (`1.799 pp`, `11/12` wins) and `Static Gaussian` (`2.163 pp`, `10/12` wins), disclosing `GARCH` systematic over-coverage (`91.1% to 97.5%`).

## Reproduce End-to-End

```bash
python semi_data.py
python run_semi_prism.py
python generate_semi_plots.py
python -m pytest -v test_semi_op16.py
```
