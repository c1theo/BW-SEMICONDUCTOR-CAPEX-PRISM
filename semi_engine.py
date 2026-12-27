"""Strictly causal 3-Track Semiconductor, Tech Capex & Conformal Engine for BW-SEMICONDUCTOR-CAPEX-PRISM."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

from semi_data import TRACK_A_FEATURES, build_track_a_targets
from semi_metrics import (
    apply_drifted_tc_monthly,
    binary_auroc,
    brier_score,
    conformal_metrics,
    delong_pvalue,
    dm_brier_pvalue,
    ece_score,
    jobson_korkie_memmel_pvalue,
    log_loss_score,
    portfolio_metrics,
    window_cumret,
    window_drawdown,
)

warnings.filterwarnings("ignore")

OOS_START_DATE = "1996-01-31"
REFIT_STEP = 12


def _zscore_fit_transform(X_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(all="ignore"):
        mu = np.nanmean(X_tr, axis=0)
        sd = np.nanstd(X_tr, axis=0)
        mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
        sd = np.where((~np.isfinite(sd)) | (sd < 1e-8), 1.0, sd)
        Z = np.clip(np.nan_to_num((X_tr - mu) / sd, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
    return Z, mu, sd


def _zscore_row(x_row: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        z = (x_row - mu) / sd
        z = np.clip(np.nan_to_num(z, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
    return z


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0))))


def _fit_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> LogisticRegression:
    m = LogisticRegression(C=C, max_iter=300, solver="lbfgs", random_state=42)
    m.fit(X, y)
    return m


def _pred_row_logreg(model: LogisticRegression, z_row: np.ndarray) -> float:
    logit = float(np.dot(z_row, model.coef_[0]) + model.intercept_[0])
    return float(np.clip(_sigmoid(logit), 1e-5, 1.0 - 1e-5))


def run_track_a(
    panel: pd.DataFrame,
    include_ml: bool = True,
    max_oos_idx: int | None = None,
) -> dict:
    """Strictly causal 3-task x 8-model Semiconductor/Capex Contraction Forecaster."""
    targets = build_track_a_targets(panel)
    X_all = panel[TRACK_A_FEATURES].values.astype(float)
    dates = panel.index
    n = len(panel)
    oos_start = int(np.searchsorted(dates, pd.Timestamp(OOS_START_DATE)))

    # Indices of domain-specific subsets inside TRACK_A_FEATURES
    ar1_cols = {
        "A1_SemiBust_3m": [0, 1, 2, 3, 4],          # semi_ip_*
        "A2_CapexBust_6m": [5, 6, 7, 8, 9],         # capex_*, durable_*
        "A3_SemiDrawdown_3m": [1, 4, 15, 18, 19],   # semi_ip_3m, accel, credit, vix, semi_rel_6m
    }
    cycle_cols = [0, 1, 2, 4, 5, 7, 13, 18, 19]     # semi_ip + capex + sloos + vix + semi_rel
    capex_cols = [5, 6, 7, 8, 9, 10]                # capex + durable + indpro
    rate_cols = [15, 16, 17]                        # credit_spread, term_10_2, dy10_12m

    task_horizons = {
        "A1_SemiBust_3m": 3,
        "A2_CapexBust_6m": 6,
        "A3_SemiDrawdown_3m": 3,
    }
    models = [
        "BW_SEMI_REGIME",
        "L2_Logistic_Semi",
        "Ridge_Calib_Semi",
        "LightGBM_Semi",
        "CatBoost_Semi",
        "AR1_Cycle_Probit",
        "CapexOrder_Probit",
        "RateCurve_Probit",
    ]
    if not include_ml:
        models = [m for m in models if m not in ("LightGBM_Semi", "CatBoost_Semi")]

    out_tasks = {}
    for tname, h in task_horizons.items():
        y_s = targets[tname].values.astype(float)
        oos_end = n - h
        if max_oos_idx is not None:
            oos_end = min(oos_end, max_oos_idx)
        eval_indices = list(range(oos_start, oos_end))
        n_oos = len(eval_indices)
        preds = {m: np.full(n_oos, 0.25, dtype=float) for m in models}
        y_eval = np.array([y_s[i] for i in eval_indices], dtype=float)

        cached = {}
        last_refit = -999
        for k, t in enumerate(eval_indices):
            tr_end = t - h  # strict horizon embargo: only labels realized on or before t
            if tr_end < 24:
                continue
            if (k - last_refit) >= REFIT_STEP or not cached:
                X_tr_raw = X_all[:tr_end]
                y_tr = y_s[:tr_end]
                valid = np.isfinite(y_tr)
                X_tr_raw = X_tr_raw[valid]
                y_tr = y_tr[valid].astype(int)
                if len(np.unique(y_tr)) < 2 or len(y_tr) < 20:
                    continue
                Z_tr, mu, sd = _zscore_fit_transform(X_tr_raw)
                cached = {"mu": mu, "sd": sd}

                # Base regularized linear & probit-proxy models
                cached["l2"] = _fit_logreg(Z_tr, y_tr, C=0.25)
                cached["cycle"] = _fit_logreg(Z_tr[:, cycle_cols], y_tr, C=0.35)
                cached["ar1"] = _fit_logreg(Z_tr[:, ar1_cols[tname]], y_tr, C=0.50)
                cached["capex"] = _fit_logreg(Z_tr[:, capex_cols], y_tr, C=0.50)
                cached["rate"] = _fit_logreg(Z_tr[:, rate_cols], y_tr, C=0.50)

                rg = Ridge(alpha=15.0)
                rg.fit(Z_tr, y_tr.astype(float))
                cached["ridge"] = rg

                if include_ml:
                    lgbm = lgb.LGBMClassifier(
                        n_estimators=45,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.05,
                        min_child_samples=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=2.0,
                        random_state=42,
                        n_jobs=1,
                        force_col_wise=True,
                        verbose=-1,
                    )
                    lgbm.fit(Z_tr, y_tr)
                    cached["lgbm"] = lgbm

                    cb = CatBoostClassifier(
                        iterations=55,
                        depth=3,
                        learning_rate=0.05,
                        l2_leaf_reg=8.0,
                        random_seed=42,
                        thread_count=1,
                        border_count=32,
                        allow_writing_files=False,
                        verbose=0,
                    )
                    cb.fit(Z_tr, y_tr)
                    cached["cb"] = cb
                last_refit = k

            if not cached:
                continue
            z_row = _zscore_row(X_all[t], cached["mu"], cached["sd"])
            p_l2 = _pred_row_logreg(cached["l2"], z_row)
            p_cyc = _pred_row_logreg(cached["cycle"], z_row[cycle_cols])
            p_ar1 = _pred_row_logreg(cached["ar1"], z_row[ar1_cols[tname]])
            p_cap = _pred_row_logreg(cached["capex"], z_row[capex_cols])
            p_rate = _pred_row_logreg(cached["rate"], z_row[rate_cols])
            r_raw = float(np.dot(z_row, cached["ridge"].coef_) + cached["ridge"].intercept_)
            p_rg = float(np.clip(r_raw, 0.02, 0.98))

            # BW_SEMI_REGIME: causal domain-cycle backbone + regularized macro-financial overlay
            p_prism = float(np.clip(0.55 * p_cyc + 0.30 * p_ar1 + 0.15 * p_l2, 1e-5, 1.0 - 1e-5))

            preds["BW_SEMI_REGIME"][k] = p_prism
            preds["L2_Logistic_Semi"][k] = p_l2
            preds["Ridge_Calib_Semi"][k] = p_rg
            preds["AR1_Cycle_Probit"][k] = p_ar1
            preds["CapexOrder_Probit"][k] = p_cap
            preds["RateCurve_Probit"][k] = p_rate

            if include_ml:
                x_1 = z_row.reshape(1, -1)
                preds["LightGBM_Semi"][k] = float(
                    np.clip(cached["lgbm"].booster_.predict(x_1)[0], 1e-5, 1.0 - 1e-5)
                )
                preds["CatBoost_Semi"][k] = float(
                    np.clip(cached["cb"].predict_proba(x_1)[0, 1], 1e-5, 1.0 - 1e-5)
                )

        summary = {}
        p_ref = preds["BW_SEMI_REGIME"]
        for m in models:
            pm = preds[m]
            summary[m] = {
                "auroc": binary_auroc(y_eval, pm),
                "brier": brier_score(y_eval, pm),
                "logloss": log_loss_score(y_eval, pm),
                "ece": ece_score(y_eval, pm),
                "delong_p_vs_prism": 1.0 if m == "BW_SEMI_REGIME" else delong_pvalue(y_eval, p_ref, pm),
                "dm_brier_p_vs_prism": 1.0 if m == "BW_SEMI_REGIME" else dm_brier_pvalue(y_eval, p_ref, pm, h=h),
            }
        out_tasks[tname] = {
            "n_oos": n_oos,
            "pos_rate": float(np.mean(y_eval)),
            "oos_start": dates[eval_indices[0]].strftime("%Y-%m-%d"),
            "oos_end": dates[eval_indices[-1]].strftime("%Y-%m-%d"),
            "horizon": h,
            "summary": summary,
            "y_true": y_eval,
            "preds": preds,
        }

    mean_3task = {}
    for m in models:
        mean_3task[m] = {
            "mean_auroc": float(np.mean([out_tasks[t]["summary"][m]["auroc"] for t in task_horizons])),
            "mean_brier": float(np.mean([out_tasks[t]["summary"][m]["brier"] for t in task_horizons])),
            "mean_ece": float(np.mean([out_tasks[t]["summary"][m]["ece"] for t in task_horizons])),
        }
    return {"mean_3task": mean_3task, "tasks": out_tasks}


def _prism_semi_weights_step(
    tr12: np.ndarray,
    tr6: np.ndarray,
    vol6: np.ndarray,
    ust_tr12: float,
    dy10_12m: float,
    credit_spread: float,
    nfci: float,
    vix: float,
    semi_ip_6m: float,
    prev_w: np.ndarray,
    target_vol: float = 0.085,
) -> np.ndarray:
    """First-principles Dual-Shield Moreira-Muir Semiconductor & Tech Allocator.

    Assets order: [Semi, Tech, Software, LongUST, ShortUST].
    """
    # 1. Moreira-Muir inverse-vol trend across 3 tech/semi sleeves
    raw_risk = np.zeros(3, dtype=float)
    for j in range(3):
        if tr12[j] > 0.0 and tr6[j] > -0.05:
            v = max(float(vol6[j]), 0.08)
            raw_risk[j] = min(target_vol / v, 0.35)
    tot_risk = float(np.sum(raw_risk))
    if tot_risk > 0.75:
        raw_risk *= 0.75 / tot_risk

    # 2. Systemic Crisis / Semi-Inventory Contraction Shield
    rate_bear = (dy10_12m > 0.75) or (ust_tr12 < -0.02)
    crisis_stress = (credit_spread > 1.30) or (nfci > 0.25) or (vix > 27.0)
    semi_cycle_bust = (semi_ip_6m < -0.03) and (tr6[0] < 0.0)

    shield_active = False
    if crisis_stress:
        raw_risk *= 0.40
        shield_active = True
    elif semi_cycle_bust:
        raw_risk *= 0.55
        shield_active = True
    elif rate_bear and (tr6[0] < -0.02 or tr6[1] < -0.02):
        raw_risk *= 0.55
        shield_active = True

    rem = max(0.0, 1.0 - float(np.sum(raw_risk)))
    # 3. Rate-Shock Duration Shield: hold Long UST only when rates are NOT surging & UST momentum > 0
    if (not rate_bear) and (ust_tr12 > 0.01) and (dy10_12m < 0.40):
        w_ust = 0.55 * rem if crisis_stress else 0.40 * rem
    else:
        w_ust = 0.0
    w_cash = max(0.0, rem - w_ust)

    w_new = np.array([raw_risk[0], raw_risk[1], raw_risk[2], w_ust, w_cash], dtype=float)
    s = float(np.sum(w_new))
    if s > 1e-12:
        w_new /= s

    # 4. 8% Hysteresis Deadband (bypassed when active crisis/rate shield fires)
    if np.sum(prev_w) > 0.5 and (not shield_active):
        if float(np.sum(np.abs(w_new - prev_w))) < 0.08:
            return prev_w.copy()
    return w_new


def run_track_b(
    panel: pd.DataFrame,
    etf_panel: pd.DataFrame,
    include_ml: bool = True,
    max_oos_core: int | None = None,
    max_oos_etf: int | None = None,
) -> dict:
    """Track B: 30-Yr Semiconductor/Tech/Treasury Allocation (10 Core + 5 Zero-Backfill Modern ETFs)."""
    dates = panel.index
    oos_start = int(np.searchsorted(dates, pd.Timestamp(OOS_START_DATE)))
    oos_end = len(panel) if max_oos_core is None else min(len(panel), max_oos_core)
    oos_idx = list(range(oos_start, oos_end))
    n_oos = len(oos_idx)
    oos_dates = dates[oos_idx]

    # Core 5-asset universe: [FSELX, FSPTX, FSCSX, VUSTX, VFISX]
    core_assets = ["FSELX", "FSPTX", "FSCSX", "VUSTX", "VFISX"]
    R_core = np.column_stack([panel[f"ret_{a}"].values[oos_idx] for a in core_assets])
    R_sp500 = panel["ret_VFINX"].values[oos_idx]
    rf_core = panel["rf_m"].values[oos_idx]

    # Features for ML allocators (strictly lagged t-1 -> predicts return at t)
    X_all = panel[TRACK_A_FEATURES].values.astype(float)
    Y_ret_all = np.column_stack([panel[f"ret_{a}"].values for a in core_assets])

    # Pre-allocate weights (n_oos, 5)
    W_prism = np.zeros((n_oos, 5), dtype=float)
    W_trend = np.zeros((n_oos, 5), dtype=float)
    W_60_40 = np.tile(np.array([0.20, 0.20, 0.20, 0.40, 0.0]), (n_oos, 1))
    W_fselx = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0]), (n_oos, 1))
    W_fsptx = np.tile(np.array([0.0, 1.0, 0.0, 0.0, 0.0]), (n_oos, 1))
    W_fscsx = np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0]), (n_oos, 1))
    W_ridge = np.zeros((n_oos, 5), dtype=float)
    W_lgbm = np.zeros((n_oos, 5), dtype=float)
    W_cb = np.zeros((n_oos, 5), dtype=float)

    prev_w = np.zeros(5, dtype=float)
    cached_ml = {}
    last_refit = -999

    for k, t in enumerate(oos_idx):
        s_idx = t - 1  # decision strictly at end of month t-1 using info <= t-1
        tr12 = np.array([panel[f"tr12_{a}"].iat[s_idx] for a in ["FSELX", "FSPTX", "FSCSX"]], dtype=float)
        tr6 = np.array([panel[f"tr6_{a}"].iat[s_idx] for a in ["FSELX", "FSPTX", "FSCSX"]], dtype=float)
        vol6 = np.array([panel[f"vol6_{a}"].iat[s_idx] for a in ["FSELX", "FSPTX", "FSCSX"]], dtype=float)
        ust_tr12 = float(panel["tr12_VUSTX"].iat[s_idx])
        dy10 = float(panel["dy10_12m"].iat[s_idx])
        cred = float(panel["credit_spread"].iat[s_idx])
        nfci = float(panel["nfci"].iat[s_idx])
        vix = float(panel["vix"].iat[s_idx])
        semi_ip6 = float(panel["semi_ip_6m"].iat[s_idx])

        w_p = _prism_semi_weights_step(
            tr12, tr6, vol6, ust_tr12, dy10, cred, nfci, vix, semi_ip6, prev_w, target_vol=0.085
        )
        W_prism[k] = w_p
        prev_w = w_p

        # Simple 12m Trend benchmark across Semi/Tech/Software -> Short UST
        wt = np.zeros(5, dtype=float)
        for j in range(3):
            if tr12[j] > 0.0:
                wt[j] = 1.0 / 3.0
        wt[4] = max(0.0, 1.0 - float(np.sum(wt[:3])))
        W_trend[k] = wt

        # Causal ML allocators refit every 12m on strictly past pairs (X[0..s_idx-1] -> Y[1..s_idx])
        if (k - last_refit) >= REFIT_STEP or not cached_ml:
            X_tr_raw = X_all[:s_idx]
            Y_tr = Y_ret_all[1 : s_idx + 1]
            Z_tr, mu, sd = _zscore_fit_transform(X_tr_raw)
            cached_ml = {"mu": mu, "sd": sd, "ridge": [], "lgbm": [], "cb": []}
            for j in range(5):
                rg = Ridge(alpha=25.0)
                rg.fit(Z_tr, Y_tr[:, j])
                cached_ml["ridge"].append(rg)
                if include_ml:
                    lm = lgb.LGBMRegressor(
                        n_estimators=40,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.05,
                        min_child_samples=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=2.0,
                        random_state=42 + j,
                        n_jobs=1,
                        force_col_wise=True,
                        verbose=-1,
                    )
                    lm.fit(Z_tr, Y_tr[:, j])
                    cached_ml["lgbm"].append(lm)

                    cm = CatBoostRegressor(
                        iterations=50,
                        depth=3,
                        learning_rate=0.05,
                        l2_leaf_reg=10.0,
                        random_seed=42 + j,
                        thread_count=1,
                        border_count=32,
                        allow_writing_files=False,
                        verbose=0,
                    )
                    cm.fit(Z_tr, Y_tr[:, j])
                    cached_ml["cb"].append(cm)
            last_refit = k

        z_row = _zscore_row(X_all[s_idx], cached_ml["mu"], cached_ml["sd"])

        def _scores_to_weights(sc: np.ndarray) -> np.ndarray:
            sc_c = np.clip(sc * 40.0, -10.0, 10.0)
            ex = np.exp(sc_c - np.max(sc_c))
            return ex / np.sum(ex)

        sc_rg = np.array(
            [float(np.dot(z_row, cached_ml["ridge"][j].coef_) + cached_ml["ridge"][j].intercept_) for j in range(5)]
        )
        W_ridge[k] = _scores_to_weights(sc_rg)

        if include_ml:
            x_1 = z_row.reshape(1, -1)
            sc_lm = np.array([float(cached_ml["lgbm"][j].booster_.predict(x_1)[0]) for j in range(5)])
            sc_cb = np.array([float(cached_ml["cb"][j].predict(x_1)[0]) for j in range(5)])
            W_lgbm[k] = _scores_to_weights(sc_lm)
            W_cb[k] = _scores_to_weights(sc_cb)

    strat_weights = {
        "BW_SEMICONDUCTOR_CAPEX_PRISM": W_prism,
        "BuyHold_Semi_FSELX": W_fselx,
        "BuyHold_Tech_FSPTX": W_fsptx,
        "BuyHold_Software_FSCSX": W_fscsx,
        "Classic_60Tech_40UST": W_60_40,
        "Trend_12m_SemiTech": W_trend,
        "Ridge_Semi_Alloc": W_ridge,
    }
    if include_ml:
        strat_weights["LightGBM_Semi_Alloc"] = W_lgbm
        strat_weights["CatBoost_Semi_Alloc"] = W_cb

    net10 = {}
    net25 = {}
    turnovers = {}
    for name, W in strat_weights.items():
        r10, to = apply_drifted_tc_monthly(W, R_core, tc_bps=10.0)
        r25, _ = apply_drifted_tc_monthly(W, R_core, tc_bps=25.0)
        net10[name] = r10
        net25[name] = r25
        turnovers[name] = to

    # Buy & Hold S&P 500 (VFINX)
    W_sp = np.ones((n_oos, 1), dtype=float)
    r10_sp, to_sp = apply_drifted_tc_monthly(W_sp, R_sp500.reshape(-1, 1), tc_bps=10.0)
    r25_sp, _ = apply_drifted_tc_monthly(W_sp, R_sp500.reshape(-1, 1), tc_bps=25.0)
    net10["BuyHold_SP500_VFINX"] = r10_sp
    net25["BuyHold_SP500_VFINX"] = r25_sp
    turnovers["BuyHold_SP500_VFINX"] = to_sp

    r_ref = net10["BW_SEMICONDUCTOR_CAPEX_PRISM"]
    summary = {}
    for name, r10 in net10.items():
        m10 = portfolio_metrics(r10, rf_core, turnovers[name])
        m25 = portfolio_metrics(net25[name], rf_core, turnovers[name])
        m10["sharpe_10bps"] = m10["sharpe"]
        m10["sharpe_25bps"] = m25["sharpe"]
        m10["cagr_25bps"] = m25["cagr"]
        # 5 Historic Tech/Semiconductor Crises
        m10["dd_00_dotcom"] = window_drawdown(r10, oos_dates, "2000-03-01", "2002-12-31")
        m10["dd_08_gfc"] = window_drawdown(r10, oos_dates, "2007-10-01", "2009-06-30")
        m10["dd_18_trade"] = window_drawdown(r10, oos_dates, "2018-06-01", "2019-06-30")
        m10["dd_20_covid"] = window_drawdown(r10, oos_dates, "2020-01-01", "2020-06-30")
        m10["dd_22_rate"] = window_drawdown(r10, oos_dates, "2022-01-01", "2023-10-31")
        m10["ret_22_rate"] = window_cumret(r10, oos_dates, "2022-01-01", "2022-12-31")
        m10["jk_p_vs_prism"] = (
            1.0 if name == "BW_SEMICONDUCTOR_CAPEX_PRISM" else jobson_korkie_memmel_pvalue(r_ref, r10, rf_core)
        )
        summary[name] = m10

    # --- Separated Zero-Backfill Modern Tech/Semi ETF Sleeve (2003-09..2025-12) ---
    etf_dates_full = etf_panel.index
    e_end = len(etf_panel) if max_oos_etf is None else min(len(etf_panel), max_oos_etf)
    e_idx = list(range(1, e_end))  # start at index 1 so decision uses s_idx = t-1 >= 0
    n_e = len(e_idx)
    e_dates = etf_dates_full[e_idx]
    etf_assets = ["SOXX", "XLK", "IGV", "TLT", "SHY"]
    R_etf = np.column_stack([etf_panel[f"ret_{a}"].values[e_idx] for a in etf_assets])
    rf_etf = etf_panel["rf_m"].values[e_idx]

    # Map causal semi_ip_6m from core panel onto ETF dates (exact alignment)
    semi_ip6_map = panel["semi_ip_6m"].reindex(etf_dates_full).ffill().fillna(0.0)

    W_ep = np.zeros((n_e, 5), dtype=float)
    W_et = np.zeros((n_e, 5), dtype=float)
    prev_we = np.zeros(5, dtype=float)
    for k, t in enumerate(e_idx):
        s_idx = t - 1
        tr12 = np.array([etf_panel[f"tr12_{a}"].iat[s_idx] for a in ["SOXX", "XLK", "IGV"]], dtype=float)
        tr6 = np.array([etf_panel[f"tr6_{a}"].iat[s_idx] for a in ["SOXX", "XLK", "IGV"]], dtype=float)
        vol6 = np.array([etf_panel[f"vol6_{a}"].iat[s_idx] for a in ["SOXX", "XLK", "IGV"]], dtype=float)
        ust_tr12 = float(etf_panel["tr12_TLT"].iat[s_idx])
        dy10 = float(etf_panel["dy10_12m"].iat[s_idx])
        cred = float(etf_panel["credit_spread"].iat[s_idx])
        nfci = float(etf_panel["nfci"].iat[s_idx])
        vix = float(etf_panel["vix"].iat[s_idx])
        sip6 = float(semi_ip6_map.iat[s_idx])
        wp = _prism_semi_weights_step(
            tr12, tr6, vol6, ust_tr12, dy10, cred, nfci, vix, sip6, prev_we, target_vol=0.085
        )
        W_ep[k] = wp
        prev_we = wp

        wt = np.zeros(5, dtype=float)
        for j in range(3):
            if tr12[j] > 0.0:
                wt[j] = 1.0 / 3.0
        wt[4] = max(0.0, 1.0 - float(np.sum(wt[:3])))
        W_et[k] = wt

    etf_strats = {
        "BW_SEMI_ETF_PRISM": W_ep,
        "BuyHold_SOXX_Semi": np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0]), (n_e, 1)),
        "BuyHold_XLK_Tech": np.tile(np.array([0.0, 1.0, 0.0, 0.0, 0.0]), (n_e, 1)),
        "BuyHold_IGV_Software": np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0]), (n_e, 1)),
        "Trend_12m_SemiETF": W_et,
    }
    etf_net10 = {}
    etf_summary = {}
    for name, W in etf_strats.items():
        r10, to = apply_drifted_tc_monthly(W, R_etf, tc_bps=10.0)
        r25, _ = apply_drifted_tc_monthly(W, R_etf, tc_bps=25.0)
        etf_net10[name] = r10
        m10 = portfolio_metrics(r10, rf_etf, to)
        m25 = portfolio_metrics(r25, rf_etf, to)
        m10["sharpe_10bps"] = m10["sharpe"]
        m10["sharpe_25bps"] = m25["sharpe"]
        m10["dd_08_gfc"] = window_drawdown(r10, e_dates, "2007-10-01", "2009-06-30")
        m10["dd_18_trade"] = window_drawdown(r10, e_dates, "2018-06-01", "2019-06-30")
        m10["dd_20_covid"] = window_drawdown(r10, e_dates, "2020-01-01", "2020-06-30")
        m10["dd_22_rate"] = window_drawdown(r10, e_dates, "2022-01-01", "2023-10-31")
        etf_summary[name] = m10

    return {
        "n_oos": n_oos,
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "oos_dates": [d.strftime("%Y-%m-%d") for d in oos_dates],
        "rf_core": rf_core,
        "net10": net10,
        "net25": net25,
        "turnovers": turnovers,
        "summary": summary,
        "modern_etf": {
            "n_oos": n_e,
            "oos_start": e_dates[0].strftime("%Y-%m-%d"),
            "oos_end": e_dates[-1].strftime("%Y-%m-%d"),
            "net10": etf_net10,
            "summary": etf_summary,
        },
    }


def _run_conformal_stream(y_pct: np.ndarray, alpha: float, warmup: int = 36) -> dict:
    """Strictly causal Multiplicative ACI vs GARCH-EWMA vs Static Gaussian intervals."""
    n = len(y_pct)
    m = n - warmup
    y_ev = np.zeros(m, dtype=float)
    aci_lo, aci_hi = np.zeros(m), np.zeros(m)
    gar_lo, gar_hi = np.zeros(m), np.zeros(m)
    gau_lo, gau_hi = np.zeros(m), np.zeros(m)

    alpha_t = alpha
    gamma = 0.03
    z_norm = float(stats.norm.ppf(1.0 - alpha / 2.0))
    t_df8 = float(stats.t.ppf(1.0 - alpha / 2.0, df=8))

    # Causal EWMA variance state
    var_ewma = float(np.var(y_pct[:warmup], ddof=1)) if warmup > 2 else 1.0
    var_ewma = max(var_ewma, 1e-4)
    scores_hist = []
    # Seed initial calibration residuals strictly from warmup
    w_mu = float(np.mean(y_pct[:warmup]))
    w_sd = max(float(np.std(y_pct[:warmup], ddof=1)), 1e-4)
    for i in range(warmup):
        scores_hist.append(abs(float(y_pct[i]) - w_mu) / w_sd)

    for k in range(m):
        t = warmup + k
        hist = y_pct[:t]
        mu_t = float(np.mean(hist))
        sd_exp = max(float(np.std(hist, ddof=1)), 1e-4)
        sd_ewma = max(float(np.sqrt(var_ewma)), 1e-4)

        # 1. Multiplicative ACI on causal volatility-normalized residuals
        q_level = float(np.clip(1.0 - alpha_t, 0.05, 0.999))
        q_val = float(np.quantile(scores_hist[-120:], q_level))
        rad_aci = q_val * sd_ewma
        aci_lo[k] = mu_t - rad_aci
        aci_hi[k] = mu_t + rad_aci

        # 2. Parametric GARCH-EWMA (Student-t df=8)
        rad_gar = t_df8 * sd_ewma
        gar_lo[k] = mu_t - rad_gar
        gar_hi[k] = mu_t + rad_gar

        # 3. Static Expanding Gaussian
        rad_gau = z_norm * sd_exp
        gau_lo[k] = mu_t - rad_gau
        gau_hi[k] = mu_t + rad_gau

        # Realize y_t and causally update states for t+1
        yt = float(y_pct[t])
        y_ev[k] = yt
        err_t = 0.0 if (aci_lo[k] <= yt <= aci_hi[k]) else 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.002, 0.50))
        scores_hist.append(abs(yt - mu_t) / sd_ewma)
        var_ewma = 0.94 * var_ewma + 0.06 * ((yt - mu_t) ** 2)

    return {
        "n_eval": m,
        "nominal": 1.0 - alpha,
        "y_eval": y_ev,
        "aci_lo": aci_lo,
        "aci_hi": aci_hi,
        "garch_lo": gar_lo,
        "garch_hi": gar_hi,
        "gauss_lo": gau_lo,
        "gauss_hi": gau_hi,
        "aci": conformal_metrics(y_ev, aci_lo, aci_hi, alpha),
        "garch": conformal_metrics(y_ev, gar_lo, gar_hi, alpha),
        "gauss": conformal_metrics(y_ev, gau_lo, gau_hi, alpha),
    }


def run_track_c(panel: pd.DataFrame, etf_panel: pd.DataFrame, track_b_out: dict) -> dict:
    """Track C: 12-Cell Distribution-Free Conformal Semiconductor/Tech Governance."""
    prism_1m = track_b_out["net10"]["BW_SEMICONDUCTOR_CAPEX_PRISM"] * 100.0
    # 3m cumulative compounded return of PRISM in %
    prism_3m = np.array(
        [((1.0 + prism_1m[i] / 100.0) * (1.0 + prism_1m[i + 1] / 100.0) * (1.0 + prism_1m[i + 2] / 100.0) - 1.0) * 100.0
         for i in range(len(prism_1m) - 2)],
        dtype=float,
    )
    streams = {
        "Semi_FSELX_1m": panel["ret_FSELX"].values * 100.0,
        "Tech_FSPTX_1m": panel["ret_FSPTX"].values * 100.0,
        "ETF_SOXX_1m": etf_panel["ret_SOXX"].values * 100.0,
        "SemiIP_MoM_1m": panel["semi_ip_mom"].values * 100.0,
        "BW_Semi_PRISM_1m": prism_1m,
        "BW_Semi_PRISM_3m": prism_3m,
    }
    cells = {}
    arrays = {}
    aci_errs, gar_errs, gau_errs = [], [], []
    w_gar, w_gau, w_lobr = 0, 0, 0
    for sname, arr in streams.items():
        for lvl, alpha in [(90, 0.10), (95, 0.05)]:
            ckey = f"{sname}_{lvl}"
            res = _run_conformal_stream(arr, alpha=alpha, warmup=36)
            cells[ckey] = {
                "n_eval": res["n_eval"],
                "nominal": res["nominal"],
                "aci": res["aci"],
                "garch": res["garch"],
                "gauss": res["gauss"],
            }
            arrays[ckey] = {
                "y": res["y_eval"],
                "aci_lo": res["aci_lo"],
                "aci_hi": res["aci_hi"],
                "garch_lo": res["garch_lo"],
                "garch_hi": res["garch_hi"],
                "gauss_lo": res["gauss_lo"],
                "gauss_hi": res["gauss_hi"],
            }
            aci_errs.append(res["aci"]["err_pp"])
            gar_errs.append(res["garch"]["err_pp"])
            gau_errs.append(res["gauss"]["err_pp"])
            if res["aci"]["err_pp"] <= res["garch"]["err_pp"]:
                w_gar += 1
            if res["aci"]["err_pp"] <= res["gauss"]["err_pp"]:
                w_gau += 1
            if res["aci"]["lo_breach"] <= res["garch"]["lo_breach"]:
                w_lobr += 1

    return {
        "mean_aci_err_pp": float(np.mean(aci_errs)),
        "mean_garch_err_pp": float(np.mean(gar_errs)),
        "mean_gauss_err_pp": float(np.mean(gau_errs)),
        "aci_wins_vs_garch": w_gar,
        "aci_wins_vs_gauss": w_gau,
        "aci_lobr_wins_or_ties_vs_garch": w_lobr,
        "total_cells": len(cells),
        "cells": cells,
        "arrays": arrays,
    }
