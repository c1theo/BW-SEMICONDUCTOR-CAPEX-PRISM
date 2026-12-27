"""Independent OP-16 zero-leakage, replay, provenance & hygiene verification suite for BW-SEMICONDUCTOR-CAPEX-PRISM."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import math
import pathlib
import re
import numpy as np
import pytest

from semi_data import LAGGED_1M_FRED, load_core_panel, load_modern_etf_panel
from semi_engine import run_track_a, run_track_b, run_track_c
from run_semi_prism import run_hostile_corruption_audit

ROOT = pathlib.Path(__file__).resolve().parent


def test_1_manifest_sha256_and_zero_backfill():
    manifest = json.loads((ROOT / "data" / "manifest_sha256.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == 27
    for fname, meta in files.items():
        p = ROOT / "data" / fname
        assert p.exists(), f"Missing official file: {fname}"
        b = p.read_bytes()
        assert len(b) == meta["bytes"]
        assert hashlib.sha256(b).hexdigest() == meta["sha256"]
    # Zero pre-inception backfill verification for Modern Tech/Semi ETF panel
    etf = load_modern_etf_panel()
    assert etf.index[0].strftime("%Y-%m-%d") >= "2003-08-31"
    assert int(etf.isna().sum().sum()) == 0


def test_2_independent_zero_shared_code_npz_replay():
    s = json.loads((ROOT / "results" / "bw_semi_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(ROOT / "results" / "semi_oos.npz", allow_pickle=False)
    rf = npz["rf_core"]

    # Independent Track A AUROC & Brier replay
    for tname, td in s["track_a"]["tasks"].items():
        y = npz[f"ta_{tname}_y"]
        for m, stats_m in td["summary"].items():
            p = npz[f"ta_{tname}_p_{m}"]
            pos = p[y == 1.0]
            neg = p[y == 0.0]
            auc = float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))
            br = float(np.mean((np.clip(p, 1e-6, 1.0 - 1e-6) - y) ** 2))
            assert abs(auc - stats_m["auroc"]) < 1e-12
            assert abs(br - stats_m["brier"]) < 1e-12

    # Independent Track B Sharpe, CAGR & MaxDD replay
    for name, stats_b in s["track_b"]["summary"].items():
        r = npz[f"tb_net10_{name}"]
        eq = float(np.prod(1.0 + r))
        cagr = eq ** (12.0 / len(r)) - 1.0
        ex = r - rf
        sr = float((np.mean(ex) * 12.0) / (np.std(ex, ddof=1) * math.sqrt(12.0)))
        path = np.cumprod(1.0 + r)
        pk = np.maximum.accumulate(np.concatenate([[1.0], path]))[1:]
        mdd = float(np.min(path / pk - 1.0))
        assert abs(cagr - stats_b["cagr"]) < 1e-12
        assert abs(sr - stats_b["sharpe_10bps"]) < 1e-12
        assert abs(mdd - stats_b["max_dd"]) < 1e-12

    # Independent Track C Conformal coverage replay
    for ckey, cd in s["track_c"]["cells"].items():
        y = npz[f"tc_{ckey}_y"]
        for mkey in ("aci", "garch", "gauss"):
            lo = npz[f"tc_{ckey}_{mkey}_lo"]
            hi = npz[f"tc_{ckey}_{mkey}_hi"]
            cov = float(np.mean((y >= lo) & (y <= hi)))
            assert abs(cov - cd[mkey]["cov"]) < 1e-12


def test_3_live_dual_cutoff_hostile_corruption():
    # Live full causal re-execution at two independent cutoffs (2010-12-31 and 2020-12-31)
    p = load_core_panel()
    e = load_modern_etf_panel()
    ta = run_track_a(p, include_ml=False)
    tb = run_track_b(p, e, include_ml=False)
    tc = run_track_c(p, e, tb)
    audit = run_hostile_corruption_audit(
        p, e, ta, tb, tc, cutoffs=["2010-12-31", "2020-12-31"], include_ml=False
    )
    for cut, d in audit.items():
        assert d["overall_max_drift"] == 0.0, f"Leakage at {cut}: {d}"

    # Also assert full-ML persisted dual-cutoff audit is exact 0.0
    s = json.loads((ROOT / "results" / "bw_semi_prism_summary.json").read_text(encoding="utf-8"))
    for cut, d in s["hostile_corruption"].items():
        assert d["overall_max_drift"] == 0.0


def test_4_shuffled_null_permutation_sanity():
    npz = np.load(ROOT / "results" / "semi_oos.npz", allow_pickle=False)
    rng = np.random.default_rng(12345)
    y = npz["ta_A1_SemiBust_3m_y"]
    p = npz["ta_A1_SemiBust_3m_p_BW_SEMI_REGIME"]
    null_aucs = []
    for _ in range(50):
        yp = rng.permutation(y)
        pos = p[yp == 1.0]
        neg = p[yp == 0.0]
        auc = float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))
        null_aucs.append(auc)
    mean_null = float(np.mean(null_aucs))
    assert 0.44 <= mean_null <= 0.56, f"Suspicious null AUROC: {mean_null}"


def test_5_ast_no_banned_imports_and_realtime_lags():
    # Verify ZERO TabPFN imports across all .py files via AST
    for pyf in ROOT.glob("*.py"):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower()

    # Verify strict +1m publication lag on all 8 macro/capex FRED series
    src = (ROOT / "semi_data.py").read_text(encoding="utf-8")
    assert "lag_months=1" in src
    for req in ("IPG3344S", "NEWORDER", "DGORDER", "INDPRO", "CPIAUCSL", "UNRATE", "DRTSCILM", "PI"):
        assert req in LAGGED_1M_FRED


def test_6_public_hygiene_and_summary_integrity():
    handle_re = re.compile(r"@[A-Za-z0-9_-]+")
    path_re = re.compile(r"[A-Za-z]:\\|/home/")
    dash_re = re.compile(r"[\u2013\u2014]")

    targets = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")) + list((ROOT / "results").glob("*.json")) + list((ROOT / "data").glob("*.json"))
    assert len(targets) >= 9
    for f in targets:
        txt = f.read_text(encoding="utf-8")
        assert not dash_re.search(txt), f"Em/en dash found in {f.name}"
        if f.name != "test_semi_op16.py":
            assert not path_re.search(txt), f"Local path leaked in {f.name}"
            assert not handle_re.search(txt), f"Handle found in {f.name}"

    png = ROOT / "results" / "bw_semi_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    s = json.loads((ROOT / "results" / "bw_semi_prism_summary.json").read_text(encoding="utf-8"))
    assert s["track_b"]["n_oos"] == 360
    assert s["track_c"]["total_cells"] == 12
