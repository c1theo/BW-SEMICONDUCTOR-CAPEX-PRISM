"""End-to-end zero-leakage runner & dual-cutoff hostile corruption audit for BW-SEMICONDUCTOR-CAPEX-PRISM."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import pathlib
import time
import numpy as np
import pandas as pd

from semi_data import load_core_panel, load_modern_etf_panel
from semi_engine import run_track_a, run_track_b, run_track_c

ROOT = pathlib.Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_hostile_corruption_audit(
    panel_clean: pd.DataFrame,
    etf_clean: pd.DataFrame,
    ta_clean: dict,
    tb_clean: dict,
    tc_clean: dict,
    cutoffs: list[str] | None = None,
    include_ml: bool = True,
) -> dict:
    """Overwrite ALL observations strictly AFTER cutoff with +1e9 and verify exact 0.000000e+00 drift <= cutoff."""
    if cutoffs is None:
        cutoffs = ["2008-12-31", "2019-12-31"]
    audit = {}
    for cut in cutoffs:
        ts = pd.Timestamp(cut)
        p_cor = load_core_panel(corrupt_after=cut)
        e_cor = load_modern_etf_panel(corrupt_after=cut)

        # Max valid OOS index strictly <= cutoff
        idx_cut_core = int(np.searchsorted(panel_clean.index, ts, side="right"))
        idx_cut_etf = int(np.searchsorted(etf_clean.index, ts, side="right"))

        ta_cor = run_track_a(p_cor, include_ml=include_ml, max_oos_idx=idx_cut_core)
        tb_cor = run_track_b(
            p_cor, e_cor, include_ml=include_ml, max_oos_core=idx_cut_core, max_oos_etf=idx_cut_etf
        )
        tc_cor = run_track_c(p_cor, e_cor, tb_cor)

        # Track A drift on all OOS dates <= cut - horizon
        da = 0.0
        for tname, td in ta_cor["tasks"].items():
            nc = td["n_oos"]
            for m, arr in td["preds"].items():
                ref = ta_clean["tasks"][tname]["preds"][m][:nc]
                da = max(da, float(np.max(np.abs(arr - ref))))

        # Track B drift on all OOS dates <= cut (core + modern ETF)
        db = 0.0
        nc_b = tb_cor["n_oos"]
        for m, arr in tb_cor["net10"].items():
            ref = tb_clean["net10"][m][:nc_b]
            db = max(db, float(np.max(np.abs(arr - ref))))
        nc_e = tb_cor["modern_etf"]["n_oos"]
        for m, arr in tb_cor["modern_etf"]["net10"].items():
            ref = tb_clean["modern_etf"]["net10"][m][:nc_e]
            db = max(db, float(np.max(np.abs(arr - ref))))

        # Track C drift on all conformal steps strictly <= cut
        dc = 0.0
        n_core_eval = idx_cut_core - 36
        n_etf_eval = idx_cut_etf - 36
        n_p1_eval = nc_b - 36
        n_p3_eval = nc_b - 2 - 36
        cut_map = {
            "Semi_FSELX_1m": n_core_eval,
            "Tech_FSPTX_1m": n_core_eval,
            "ETF_SOXX_1m": n_etf_eval,
            "SemiIP_MoM_1m": n_core_eval,
            "BW_Semi_PRISM_1m": n_p1_eval,
            "BW_Semi_PRISM_3m": n_p3_eval,
        }
        for ckey, c_arr in tc_cor["arrays"].items():
            prefix = ckey.rsplit("_", 1)[0]
            nc_c = cut_map[prefix]
            if nc_c <= 0:
                continue
            ref_arr = tc_clean["arrays"][ckey]
            for fld in ("aci_lo", "aci_hi", "garch_lo", "garch_hi", "gauss_lo", "gauss_hi"):
                dc = max(dc, float(np.max(np.abs(c_arr[fld][:nc_c] - ref_arr[fld][:nc_c]))))

        audit[cut] = {
            "track_a_max_drift": da,
            "track_b_max_drift": db,
            "track_c_max_drift": dc,
            "overall_max_drift": max(da, db, dc),
        }
    return audit


def main() -> None:
    t0 = time.time()
    panel = load_core_panel()
    etf_panel = load_modern_etf_panel()
    manifest = json.loads((ROOT / "data" / "manifest_sha256.json").read_text(encoding="utf-8"))

    print("Running Track A (3 semiconductor/capex contraction tasks x 8 models, full ML)...")
    ta = run_track_a(panel, include_ml=True)
    print("Running Track B (10 semi/tech/treasury allocators + 5 zero-backfill Modern ETFs)...")
    tb = run_track_b(panel, etf_panel, include_ml=True)
    print("Running Track C (12-cell conformal semi/tech drawdown governance)...")
    tc = run_track_c(panel, etf_panel, tb)
    print("Running Dual-Cutoff (2008-12-31, 2019-12-31) Full-ML Hostile Corruption Audit...")
    audit = run_hostile_corruption_audit(panel, etf_panel, ta, tb, tc, include_ml=True)

    elapsed = round(time.time() - t0, 2)

    # Save exact OOS arrays to NPZ for zero-shared-code OP-16 replay
    npz_dict = {
        "oos_dates": np.array(tb["oos_dates"]),
        "rf_core": tb["rf_core"],
    }
    for tname, td in ta["tasks"].items():
        npz_dict[f"ta_{tname}_y"] = td["y_true"]
        for m, p in td["preds"].items():
            npz_dict[f"ta_{tname}_p_{m}"] = p
    for name, r10 in tb["net10"].items():
        npz_dict[f"tb_net10_{name}"] = r10
        npz_dict[f"tb_net25_{name}"] = tb["net25"][name]
        npz_dict[f"tb_to_{name}"] = tb["turnovers"][name]
    for name, r10 in tb["modern_etf"]["net10"].items():
        npz_dict[f"etf_net10_{name}"] = r10
    for ckey, arrs in tc["arrays"].items():
        for fld, a in arrs.items():
            npz_dict[f"tc_{ckey}_{fld}"] = a
    np.savez_compressed(RES_DIR / "semi_oos.npz", **npz_dict)

    # Clean JSON summary
    ta_clean_json = {
        "mean_3task": ta["mean_3task"],
        "tasks": {
            tname: {k: v for k, v in td.items() if k not in ("y_true", "preds")}
            for tname, td in ta["tasks"].items()
        },
    }
    tb_clean_json = {
        "n_oos": tb["n_oos"],
        "oos_start": tb["oos_start"],
        "oos_end": tb["oos_end"],
        "summary": tb["summary"],
        "modern_etf": {
            "n_oos": tb["modern_etf"]["n_oos"],
            "oos_start": tb["modern_etf"]["oos_start"],
            "oos_end": tb["modern_etf"]["oos_end"],
            "summary": tb["modern_etf"]["summary"],
        },
    }
    tc_clean_json = {k: v for k, v in tc.items() if k != "arrays"}

    summary = {
        "benchmark": "BW-SEMICONDUCTOR-CAPEX-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "official_files_count": len(manifest["files"]),
        "panel_span": [panel.index[0].strftime("%Y-%m-%d"), panel.index[-1].strftime("%Y-%m-%d")],
        "panel_months": len(panel),
        "runtime_sec": elapsed,
        "hostile_corruption": audit,
        "track_a": ta_clean_json,
        "track_b": tb_clean_json,
        "track_c": tc_clean_json,
    }
    (RES_DIR / "bw_semi_prism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp tables
    print("\n=== TRACK A: 3-TASK MEAN AUROC & BRIER ===")
    for m, d in sorted(ta["mean_3task"].items(), key=lambda kv: -kv[1]["mean_auroc"]):
        a1 = ta["tasks"]["A1_SemiBust_3m"]["summary"][m]["auroc"]
        a2 = ta["tasks"]["A2_CapexBust_6m"]["summary"][m]["auroc"]
        a3 = ta["tasks"]["A3_SemiDrawdown_3m"]["summary"][m]["auroc"]
        print(f"  {m:22s} | MeanAUC={d['mean_auroc']:.4f} ({a1:.4f}/{a2:.4f}/{a3:.4f}) | MeanBr={d['mean_brier']:.5f}")

    print("\n=== TRACK B: 30-YR SEMICONDUCTOR & TECH CAPEX ALLOCATION (10/25 bps) ===")
    for m, d in sorted(tb["summary"].items(), key=lambda kv: -kv[1]["sharpe_10bps"]):
        print(
            f"  {m:28s} | CAGR={d['cagr']*100:+6.2f}% | Vol={d['vol']*100:4.1f}% | "
            f"SR10={d['sharpe_10bps']:+.3f} | SR25={d['sharpe_25bps']:+.3f} | Cal={d['calmar']:+.2f} | "
            f"MaxDD={d['max_dd']*100:5.1f}% | 00Dot={d['dd_00_dotcom']*100:5.1f}% | "
            f"08GFC={d['dd_08_gfc']*100:5.1f}% | 22Rate={d['dd_22_rate']*100:5.1f}% | JK={d['jk_p_vs_prism']:.4f}"
        )

    print("\n=== TRACK B MODERN SEMI/TECH ETF SUB-PERIOD (2003-09..2025-12, ZERO BACKFILL) ===")
    for m, d in sorted(tb["modern_etf"]["summary"].items(), key=lambda kv: -kv[1]["sharpe_10bps"]):
        print(
            f"  {m:24s} | CAGR={d['cagr']*100:+6.2f}% | SR10={d['sharpe_10bps']:+.3f} | "
            f"Cal={d['calmar']:+.2f} | MaxDD={d['max_dd']*100:5.1f}% | 08GFC={d['dd_08_gfc']*100:5.1f}% | 22Rate={d['dd_22_rate']*100:5.1f}%"
        )

    print("\n=== TRACK C: 12-CELL CONFORMAL SEMI/TECH GOVERNANCE ===")
    print(
        f"  ACI Mean Err = {tc['mean_aci_err_pp']:.2f} pp vs GARCH {tc['mean_garch_err_pp']:.2f} pp "
        f"({tc['aci_wins_vs_garch']}/12 wins) vs Gauss {tc['mean_gauss_err_pp']:.2f} pp ({tc['aci_wins_vs_gauss']}/12 wins)"
    )

    print("\n=== DUAL-CUTOFF HOSTILE CORRUPTION ===")
    for cut, d in audit.items():
        print(f"  {cut}: max_drift = {d['overall_max_drift']:.6e}")
    print(f"DONE in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
