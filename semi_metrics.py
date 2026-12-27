"""Institutional econometrics, portfolio & conformal metrics for BW-SEMICONDUCTOR-CAPEX-PRISM."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import numpy as np
from scipy import stats


def binary_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pos = p[y == 1.0]
    neg = p[y == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return float(np.mean((p - y) ** 2))


def log_loss_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            m = (p >= edges[i]) & (p < edges[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def delong_pvalue(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Two-sided paired DeLong test p-value comparing AUROC(p1) vs AUROC(p2)."""
    y = np.asarray(y, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    m, n = len(pos_idx), len(neg_idx)
    if m < 2 or n < 2:
        return 1.0

    def _placements(scores: np.ndarray):
        s_pos = scores[pos_idx]
        s_neg = scores[neg_idx]
        cmp = (s_pos[:, None] > s_neg[None, :]).astype(float) + 0.5 * (
            s_pos[:, None] == s_neg[None, :]
        )
        v10 = cmp.mean(axis=1)
        v01 = cmp.mean(axis=0)
        auc = float(v10.mean())
        return auc, v10, v01

    a1, v10_1, v01_1 = _placements(p1)
    a2, v10_2, v01_2 = _placements(p2)
    s10 = np.cov(np.vstack([v10_1, v10_2]), ddof=1)
    s01 = np.cov(np.vstack([v01_1, v01_2]), ddof=1)
    s = s10 / m + s01 / n
    var = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    if var <= 1e-18:
        return 1.0
    z = (a1 - a2) / math.sqrt(var)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def dm_brier_pvalue(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, h: int = 3) -> float:
    """Two-sided Diebold-Mariano test with Newey-West HAC variance on squared Brier loss."""
    y = np.asarray(y, dtype=float)
    l1 = (np.clip(p1, 1e-6, 1.0 - 1e-6) - y) ** 2
    l2 = (np.clip(p2, 1e-6, 1.0 - 1e-6) - y) ** 2
    d = l1 - l2
    n = len(d)
    if n < 10:
        return 1.0
    d_mean = float(np.mean(d))
    dc = d - d_mean
    lags = max(1, h - 1)
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * w * gk
    var = max(var / n, 1e-18)
    z = d_mean / math.sqrt(var)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def apply_drifted_tc_monthly(
    weights: np.ndarray, asset_rets: np.ndarray, tc_bps: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact drifted-weight monthly net-of-TC portfolio accounting (scalar loop for bit-exact invariance)."""
    n_t, n_a = weights.shape
    net = np.zeros(n_t, dtype=float)
    to = np.zeros(n_t, dtype=float)
    prev_w = np.zeros(n_a, dtype=float)
    tc_rate = tc_bps / 10000.0
    for t in range(n_t):
        w_t = weights[t]
        turnover = 0.0
        for j in range(n_a):
            turnover += abs(float(w_t[j]) - float(prev_w[j]))
        to[t] = turnover
        gross = 0.0
        for j in range(n_a):
            gross += float(w_t[j]) * float(asset_rets[t, j])
        net[t] = gross - turnover * tc_rate
        denom = 1.0 + gross
        if abs(denom) > 1e-12:
            for j in range(n_a):
                prev_w[j] = float(w_t[j]) * (1.0 + float(asset_rets[t, j])) / denom
        else:
            for j in range(n_a):
                prev_w[j] = float(w_t[j])
    return net, to


def max_drawdown(rets: np.ndarray) -> float:
    eq = np.cumprod(1.0 + np.asarray(rets, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    return float(np.min(dd)) if len(dd) > 0 else 0.0


def window_drawdown(rets: np.ndarray, dates, start: str, end: str) -> float:
    mask = (dates >= start) & (dates <= end)
    sub = np.asarray(rets, dtype=float)[mask]
    return max_drawdown(sub) if len(sub) > 0 else 0.0


def window_cumret(rets: np.ndarray, dates, start: str, end: str) -> float:
    mask = (dates >= start) & (dates <= end)
    sub = np.asarray(rets, dtype=float)[mask]
    return float(np.prod(1.0 + sub) - 1.0) if len(sub) > 0 else 0.0


def portfolio_metrics(
    rets: np.ndarray, rf: np.ndarray, turnover: np.ndarray | None = None
) -> dict[str, float]:
    r = np.asarray(rets, dtype=float)
    rf_arr = np.asarray(rf, dtype=float)
    n = len(r)
    eq = float(np.prod(1.0 + r))
    cagr = eq ** (12.0 / n) - 1.0 if eq > 0 else -1.0
    vol = float(np.std(r, ddof=1) * math.sqrt(12.0))
    ex = r - rf_arr
    ex_vol = float(np.std(ex, ddof=1) * math.sqrt(12.0))
    sharpe = float((np.mean(ex) * 12.0) / ex_vol) if ex_vol > 1e-12 else 0.0
    neg = ex[ex < 0.0]
    down = float(math.sqrt(np.mean(neg ** 2)) * math.sqrt(12.0)) if len(neg) > 0 else 1e-12
    sortino = float((np.mean(ex) * 12.0) / down)
    mdd = max_drawdown(r)
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-12 else 0.0
    q5 = float(np.quantile(r, 0.05))
    cvar95 = float(np.mean(r[r <= q5])) if np.any(r <= q5) else q5
    ann_to = float(np.mean(turnover) * 12.0) if turnover is not None else 0.0
    return {
        "cagr": float(cagr),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_dd": float(mdd),
        "cvar95": float(cvar95),
        "end_wealth": float(eq),
        "ann_turnover": float(ann_to),
    }


def jobson_korkie_memmel_pvalue(r1: np.ndarray, r2: np.ndarray, rf: np.ndarray) -> float:
    """Two-sided Jobson-Korkie-Memmel (2003) asymptotic Sharpe equality test."""
    x1 = np.asarray(r1, dtype=float) - np.asarray(rf, dtype=float)
    x2 = np.asarray(r2, dtype=float) - np.asarray(rf, dtype=float)
    n = len(x1)
    if n < 12:
        return 1.0
    m1, m2 = float(np.mean(x1)), float(np.mean(x2))
    s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
    if s1 < 1e-12 or s2 < 1e-12:
        return 1.0
    sr1, sr2 = m1 / s1, m2 / s2
    rho = float(np.corrcoef(x1, x2)[0, 1])
    theta = (
        2.0 * (1.0 - rho)
        + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2.0 * sr1 * sr2 * (rho ** 2))
    ) / n
    if theta <= 1e-18:
        return 1.0
    z = (sr1 - sr2) / math.sqrt(theta)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def conformal_metrics(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    inside = (y >= lo) & (y <= hi)
    cov = float(np.mean(inside))
    nominal = 1.0 - alpha
    err_pp = abs(cov - nominal) * 100.0
    lo_breach = float(np.mean(y < lo))
    width = float(np.mean(hi - lo))
    pen_lo = np.maximum(lo - y, 0.0) * (2.0 / alpha)
    pen_hi = np.maximum(y - hi, 0.0) * (2.0 / alpha)
    winkler = float(np.mean((hi - lo) + pen_lo + pen_hi))
    return {
        "cov": cov,
        "err_pp": float(err_pp),
        "lo_breach": lo_breach,
        "width": width,
        "winkler": winkler,
    }
