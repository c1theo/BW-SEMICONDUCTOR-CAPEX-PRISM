"""Strictly causal data loader for BW-SEMICONDUCTOR-CAPEX-PRISM (27 official files, 1992-2025)."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# Strict +1m publication-lagged industrial, capex & macroeconomic FRED series (8)
LAGGED_1M_FRED = [
    "IPG3344S",   # US Semiconductor & Electronic Component Industrial Production
    "NEWORDER",   # Nondefense Capital Goods New Orders ex Aircraft (Core Capex)
    "DGORDER",    # Durable Goods New Orders
    "INDPRO",     # Total Industrial Production
    "CPIAUCSL",   # Headline CPI
    "UNRATE",     # Unemployment Rate
    "DRTSCILM",   # Fed SLOOS C&I Loan Tightening
    "PI",         # Personal Income
]

# Contemporaneous month-end financial/market FRED series (0m lag, 8)
CONTEMP_0M_FRED = [
    "NFCI", "BAA", "AAA", "GS10", "GS2", "TB3MS", "FEDFUNDS", "VIXCLS",
]

CORE_YAHOO = ["FSELX", "FSPTX", "FSCSX", "VFINX", "VUSTX", "VFISX"]
ETF_YAHOO = ["SOXX", "XLK", "IGV", "TLT", "SHY"]

PANEL_START = "1992-03-31"
PANEL_END = "2025-12-31"
ETF_START = "2002-08-31"


def _load_fred_monthly(series: str, lag_months: int = 0) -> pd.Series:
    p = DATA_DIR / f"FRED_{series}.csv"
    df = pd.read_csv(p)
    dcol = df.columns[0]
    vcol = df.columns[1]
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    df = df.dropna(subset=[dcol, vcol]).set_index(dcol).sort_index()
    s = df[vcol].resample("ME").last().ffill()
    if lag_months > 0:
        s = s.shift(lag_months)
    s.name = series
    return s


def _load_yahoo_monthly_adj(ticker: str) -> pd.Series:
    p = DATA_DIR / f"YAHOO_{ticker}.csv"
    df = pd.read_csv(p)
    # Handle standard Yahoo CSV or yfinance multi-row header cleanly
    if "Date" in df.columns:
        dcol = "Date"
    else:
        dcol = df.columns[0]
    if "Adj Close" in df.columns:
        vcol = "Adj Close"
    elif "Close" in df.columns:
        vcol = "Close"
    else:
        vcol = df.columns[-1]
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    df = df.dropna(subset=[dcol, vcol]).set_index(dcol).sort_index()
    s = df[vcol].resample("ME").last()
    s.name = ticker
    return s


def load_core_panel(corrupt_after: str | None = None) -> pd.DataFrame:
    """Build strictly causal 406-month core panel (1992-03-31..2025-12-31), 0 NaNs."""
    cols = {}
    for s in LAGGED_1M_FRED:
        cols[s] = _load_fred_monthly(s, lag_months=1)
    for s in CONTEMP_0M_FRED:
        cols[s] = _load_fred_monthly(s, lag_months=0)
    for tk in CORE_YAHOO:
        cols[tk] = _load_yahoo_monthly_adj(tk)

    raw = pd.DataFrame(cols).sort_index()

    # Optional hostile future corruption strictly AFTER cutoff date (for zero-leakage OP-16 proof)
    if corrupt_after is not None:
        cut = pd.Timestamp(corrupt_after)
        mask = raw.index > cut
        raw.loc[mask, :] = 1.0e9

    # Causal returns & growth rates (computed strictly backward-looking)
    panel = pd.DataFrame(index=raw.index)
    for tk in CORE_YAHOO:
        p = raw[tk]
        panel[f"px_{tk}"] = p
        panel[f"ret_{tk}"] = p.pct_change(1, fill_method=None)
        panel[f"tr3_{tk}"] = p.pct_change(3, fill_method=None)
        panel[f"tr6_{tk}"] = p.pct_change(6, fill_method=None)
        panel[f"tr12_{tk}"] = p.pct_change(12, fill_method=None)
        panel[f"vol6_{tk}"] = panel[f"ret_{tk}"].rolling(6, min_periods=6).std() * np.sqrt(12.0)

    # Risk-free monthly return from TB3MS (lagged 1m for known start-of-month carry)
    panel["rf_m"] = (raw["TB3MS"].shift(1) / 100.0) / 12.0
    panel["rf_ann"] = raw["TB3MS"]

    # Macroeconomic & Semiconductor Cycle features (strictly causal)
    panel["semi_ip_mom"] = raw["IPG3344S"].pct_change(1, fill_method=None)
    panel["semi_ip_3m"] = raw["IPG3344S"].pct_change(3, fill_method=None)
    panel["semi_ip_6m"] = raw["IPG3344S"].pct_change(6, fill_method=None)
    panel["semi_ip_yoy"] = raw["IPG3344S"].pct_change(12, fill_method=None)
    panel["semi_ip_accel"] = panel["semi_ip_3m"] - panel["semi_ip_3m"].shift(3)

    panel["capex_3m"] = raw["NEWORDER"].pct_change(3, fill_method=None)
    panel["capex_6m"] = raw["NEWORDER"].pct_change(6, fill_method=None)
    panel["capex_yoy"] = raw["NEWORDER"].pct_change(12, fill_method=None)
    panel["durable_3m"] = raw["DGORDER"].pct_change(3, fill_method=None)
    panel["durable_yoy"] = raw["DGORDER"].pct_change(12, fill_method=None)

    panel["indpro_yoy"] = raw["INDPRO"].pct_change(12, fill_method=None)
    panel["cpi_yoy"] = raw["CPIAUCSL"].pct_change(12, fill_method=None)
    panel["unrate_chg6"] = raw["UNRATE"].diff(6)
    panel["sloos"] = raw["DRTSCILM"]
    panel["pi_yoy"] = raw["PI"].pct_change(12, fill_method=None)

    panel["nfci"] = raw["NFCI"]
    panel["credit_spread"] = raw["BAA"] - raw["AAA"]
    panel["credit_chg3"] = panel["credit_spread"].diff(3)
    panel["term_10_2"] = raw["GS10"] - raw["GS2"]
    panel["dy10_12m"] = raw["GS10"].diff(12)
    panel["dy10_3m"] = raw["GS10"].diff(3)
    panel["fedfunds"] = raw["FEDFUNDS"]
    panel["dfed_12m"] = raw["FEDFUNDS"].diff(12)
    panel["vix"] = raw["VIXCLS"]
    panel["vix_chg3"] = raw["VIXCLS"].diff(3)

    # Relative semiconductor-to-market ratio momentum
    semi_rel = raw["FSELX"] / raw["VFINX"].replace(0.0, np.nan)
    panel["semi_rel_6m"] = semi_rel.pct_change(6, fill_method=None)
    panel["semi_rel_12m"] = semi_rel.pct_change(12, fill_method=None)

    # Clean slice: start 1993-03-31? Wait: NEWORDER starts 1992-02 -> +1m lag -> 1992-03-31 -> 12m pct_change needs 1993-03-31!
    # Keep full panel from 1993-03-31..2025-12-31 (394 zero-NaN months; Track B OOS 1996-01..2025-12 = 360 continuous OOS months!)
    panel = panel.loc["1993-03-31":PANEL_END].copy()
    if corrupt_after is None:
        assert int(panel.isna().sum().sum()) == 0, f"NaNs in core panel: {panel.isna().sum()[panel.isna().sum()>0]}"
    else:
        panel = panel.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return panel


def load_modern_etf_panel(corrupt_after: str | None = None) -> pd.DataFrame:
    """Separated zero-backfill Modern Semiconductor & Tech ETF panel (2002-08-31..2025-12-31, 281 mos)."""
    cols = {}
    for tk in ETF_YAHOO:
        cols[tk] = _load_yahoo_monthly_adj(tk)
    for s in CONTEMP_0M_FRED:
        cols[s] = _load_fred_monthly(s, lag_months=0)
    raw = pd.DataFrame(cols).sort_index()
    if corrupt_after is not None:
        cut = pd.Timestamp(corrupt_after)
        raw.loc[raw.index > cut, :] = 1.0e9

    df = pd.DataFrame(index=raw.index)
    for tk in ETF_YAHOO:
        p = raw[tk]
        df[f"px_{tk}"] = p
        df[f"ret_{tk}"] = p.pct_change(1, fill_method=None)
        df[f"tr3_{tk}"] = p.pct_change(3, fill_method=None)
        df[f"tr6_{tk}"] = p.pct_change(6, fill_method=None)
        df[f"tr12_{tk}"] = p.pct_change(12, fill_method=None)
        df[f"vol6_{tk}"] = df[f"ret_{tk}"].rolling(6, min_periods=6).std() * np.sqrt(12.0)

    df["rf_m"] = (raw["TB3MS"].shift(1) / 100.0) / 12.0
    df["nfci"] = raw["NFCI"]
    df["credit_spread"] = raw["BAA"] - raw["AAA"]
    df["dy10_12m"] = raw["GS10"].diff(12)
    df["vix"] = raw["VIXCLS"]
    df["term_10_2"] = raw["GS10"] - raw["GS2"]

    # Zero-backfill start: TLT/SHY incepted Jul 2002 -> first full month 2002-08-31 -> 12m features valid 2003-08-31
    df = df.loc["2003-08-31":PANEL_END].copy()
    if corrupt_after is None:
        assert int(df.isna().sum().sum()) == 0, f"NaNs in ETF panel: {df.isna().sum()[df.isna().sum()>0]}"
    else:
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def build_track_a_targets(panel: pd.DataFrame) -> dict[str, pd.Series]:
    """Strictly causal expanding-threshold binary targets for Track A (3 semiconductor/capex tasks).

    A1_SemiBust_3m: Forward 3m change in Semiconductor Industrial Production (IPG3344S)
                    falls below its causal expanding 25th percentile (contraction / inventory bust).
    A2_CapexBust_6m: Forward 6m change in Core Capital Goods Orders (NEWORDER)
                     falls below its causal expanding 25th percentile (tech/capex downturn).
    A3_SemiDrawdown_3m: Forward 3m cumulative return of Semiconductor Equities (FSELX)
                        falls below -10.0% (severe semi drawdown regime).
    """
    n = len(panel)
    idx = panel.index

    # Reconstruct lagged-consistent forward levels from strictly causal growth columns
    # Note: panel["semi_ip_mom"] at t+1..t+3 uses future IPG3344S; compute directly from raw cumulative product
    ip_step = (1.0 + panel["semi_ip_mom"].values).astype(float)
    fwd_ip3 = np.full(n, np.nan)
    for t in range(n - 3):
        fwd_ip3[t] = ip_step[t + 1] * ip_step[t + 2] * ip_step[t + 3] - 1.0

    # Forward 6m Core Capex change from NEWORDER 3m ratios (exact product of t+3 and t+6)
    cap3 = (1.0 + panel["capex_3m"].values).astype(float)
    fwd_cap6 = np.full(n, np.nan)
    for t in range(n - 6):
        fwd_cap6[t] = cap3[t + 3] * cap3[t + 6] - 1.0

    # Forward 3m FSELX cumulative return
    fselx_px = panel["px_FSELX"].values.astype(float)
    fwd_semi3 = np.full(n, np.nan)
    for t in range(n - 3):
        fwd_semi3[t] = fselx_px[t + 3] / max(fselx_px[t], 1e-12) - 1.0

    # Strictly causal expanding 25th-percentile threshold for A1 & A2 (computed only on realized past <= t)
    y_a1 = np.full(n, np.nan)
    for t in range(n - 3):
        hist = fwd_ip3[: max(1, t - 2)]
        hist = hist[np.isfinite(hist)]
        thr = float(np.quantile(hist, 0.25)) if len(hist) >= 12 else 0.0
        y_a1[t] = 1.0 if fwd_ip3[t] < thr else 0.0

    y_a2 = np.full(n, np.nan)
    for t in range(n - 6):
        hist = fwd_cap6[: max(1, t - 5)]
        hist = hist[np.isfinite(hist)]
        thr = float(np.quantile(hist, 0.25)) if len(hist) >= 12 else 0.0
        y_a2[t] = 1.0 if fwd_cap6[t] < thr else 0.0

    # Fixed economically meaningful -10% 3-month semi drawdown threshold (zero lookahead!)
    y_a3 = np.full(n, np.nan)
    for t in range(n - 3):
        y_a3[t] = 1.0 if fwd_semi3[t] < -0.10 else 0.0

    return {
        "A1_SemiBust_3m": pd.Series(y_a1, index=idx, name="A1_SemiBust_3m"),
        "A2_CapexBust_6m": pd.Series(y_a2, index=idx, name="A2_CapexBust_6m"),
        "A3_SemiDrawdown_3m": pd.Series(y_a3, index=idx, name="A3_SemiDrawdown_3m"),
    }


TRACK_A_FEATURES = [
    "semi_ip_mom", "semi_ip_3m", "semi_ip_6m", "semi_ip_yoy", "semi_ip_accel",
    "capex_3m", "capex_6m", "capex_yoy", "durable_3m", "durable_yoy",
    "indpro_yoy", "cpi_yoy", "unrate_chg6", "sloos",
    "nfci", "credit_spread", "term_10_2", "dy10_12m", "vix", "semi_rel_6m",
]


if __name__ == "__main__":
    p = load_core_panel()
    e = load_modern_etf_panel()
    tgs = build_track_a_targets(p)
    print(f"Core panel: [{p.index[0].strftime('%Y-%m-%d')}, {p.index[-1].strftime('%Y-%m-%d')}] ({len(p)} mos), {int(p.isna().sum().sum())} NaNs")
    for k, s in tgs.items():
        v = s.dropna()
        print(f"  {k}: n={len(v)}, pos_rate={v.mean():.3f}")
    print(f"Modern Tech/Semi ETF panel: {e.index[0].strftime('%Y-%m-%d')}..{e.index[-1].strftime('%Y-%m-%d')} ({len(e)} mos), {int(e.isna().sum().sum())} NaNs")
