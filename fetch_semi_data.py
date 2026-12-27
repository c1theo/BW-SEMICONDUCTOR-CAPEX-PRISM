"""Fetch and SHA-256 pin official FRED & Yahoo Finance corpus for BW-SEMICONDUCTOR-CAPEX-PRISM."""
import hashlib
import json
import pathlib
import shutil
import subprocess
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Same-day verified official FRED/Yahoo caches from sibling cleanroom dirs (copied verbatim, SHA-256 pinned here)
SIBLING_DIRS = [
    ROOT.parent / "infra-utilities-prism" / "data",
    ROOT.parent / "muni-taxable-prism" / "data",
    ROOT.parent / "banking-liquidity-prism" / "data",
]

FRED_SERIES = [
    # Strict +1m publication-lagged industrial/capex/macro series (8)
    "IPG3344S",   # Industrial Production: Semiconductor and Other Electronic Component (NAICS 3344)
    "NEWORDER",   # Manufacturers' New Orders: Nondefense Capital Goods Excluding Aircraft (Core Capex)
    "DGORDER",    # Manufacturers' New Orders: Durable Goods
    "INDPRO",     # Industrial Production Index
    "CPIAUCSL",   # Headline CPI
    "UNRATE",     # Unemployment Rate
    "DRTSCILM",   # Senior Loan Officer Survey: Tightening Standards for C&I Loans
    "PI",         # Personal Income
    # Contemporaneous 0m month-end financial/market series (8)
    "NFCI",       # Chicago Fed National Financial Conditions Index
    "BAA",        # Moody's Baa Corporate Bond Yield
    "AAA",        # Moody's Aaa Corporate Bond Yield
    "GS10",       # 10-Year Treasury Yield
    "GS2",        # 2-Year Treasury Yield
    "TB3MS",      # 3-Month T-Bill Yield
    "FEDFUNDS",   # Effective Federal Funds Rate
    "VIXCLS",     # CBOE VIX
]

YAHOO_TICKERS = [
    # 34-Year Core Long-History Mutual Funds (6)
    "FSELX",      # Fidelity Select Semiconductors Portfolio (incepted 1985)
    "FSPTX",      # Fidelity Select Technology Portfolio (incepted 1981)
    "FSCSX",      # Fidelity Select Software and IT Services Portfolio (incepted 1985)
    "VFINX",      # Vanguard 500 Index Fund (incepted 1976)
    "VUSTX",      # Vanguard Long-Term Treasury Fund (incepted 1986)
    "VFISX",      # Vanguard Short-Term Treasury Fund (incepted 1991)
    # Separated Zero-Backfill Modern Tech & Semiconductor ETFs (5)
    "SOXX",       # iShares Semiconductor ETF (incepted Jul 2001)
    "XLK",        # Technology Select Sector SPDR Fund (incepted Dec 1998)
    "IGV",        # iShares Expanded Tech-Software Sector ETF (incepted Jul 2001)
    "TLT",        # iShares 20+ Year Treasury Bond ETF (incepted Jul 2002)
    "SHY",        # iShares 1-3 Year Treasury Bond ETF (incepted Jul 2002)
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def find_sibling(filename: str) -> pathlib.Path | None:
    for d in SIBLING_DIRS:
        p = d / filename
        if p.exists() and p.stat().st_size > 200:
            return p
    return None


def fetch_fred(series: str) -> pathlib.Path:
    out = DATA_DIR / f"FRED_{series}.csv"
    if out.exists() and out.stat().st_size > 200:
        return out
    sib = find_sibling(out.name)
    if sib is not None:
        shutil.copy2(sib, out)
        return out
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    cmd = ["curl.exe", "-4", "-sSL", "--max-time", "30", "--retry", "3", url, "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out.exists() or out.stat().st_size < 200:
        raise RuntimeError(f"FRED fetch failed for {series}: {res.stderr}")
    head = out.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    if "observation_date" not in head and "DATE" not in head:
        raise RuntimeError(f"Invalid FRED CSV header for {series}: {head[:120]}")
    return out


def fetch_yahoo(ticker: str) -> pathlib.Path:
    out = DATA_DIR / f"YAHOO_{ticker}.csv"
    if out.exists() and out.stat().st_size > 200:
        return out
    sib = find_sibling(out.name)
    if sib is not None:
        shutil.copy2(sib, out)
        return out
    # Fetch official Yahoo Finance monthly dividend-adjusted OHLCV JSON chart -> CSV
    p1 = 315532800   # 1980-01-01
    p2 = 1770000000  # 2026-02-02
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={p1}&period2={p2}&interval=1mo&events=div,splits"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    result = data["chart"]["result"][0]
    ts = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adj = result["indicators"]["adjclose"][0]["adjclose"]
    rows = ["Date,Open,High,Low,Close,Adj Close,Volume"]
    for i, t in enumerate(ts):
        dt = time.strftime("%Y-%m-%d", time.gmtime(t))
        c = quote["close"][i]
        ac = adj[i]
        if c is None or ac is None:
            continue
        o = quote["open"][i] if quote["open"][i] is not None else c
        h = quote["high"][i] if quote["high"][i] is not None else c
        lo = quote["low"][i] if quote["low"][i] is not None else c
        v = quote["volume"][i] if quote["volume"][i] is not None else 0
        rows.append(f"{dt},{o},{h},{lo},{c},{ac},{v}")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out


def main() -> None:
    manifest = {
        "benchmark": "BW-SEMICONDUCTOR-CAPEX-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "files": {},
    }
    for s in FRED_SERIES:
        p = fetch_fred(s)
        b = p.read_bytes()
        lines = b.decode("utf-8", errors="ignore").strip().splitlines()
        manifest["files"][p.name] = {
            "source": "FRED",
            "series": s,
            "bytes": len(b),
            "rows": len(lines) - 1,
            "first_row": lines[1] if len(lines) > 1 else "",
            "last_row": lines[-1] if len(lines) > 1 else "",
            "sha256": sha256_bytes(b),
        }
        print(f"FRED  {s:10s} | rows={len(lines)-1:5d} | {lines[1][:10]}..{lines[-1][:10]}")

    for tk in YAHOO_TICKERS:
        p = fetch_yahoo(tk)
        b = p.read_bytes()
        lines = b.decode("utf-8", errors="ignore").strip().splitlines()
        manifest["files"][p.name] = {
            "source": "YahooFinance",
            "ticker": tk,
            "bytes": len(b),
            "rows": len(lines) - 1,
            "first_row": lines[1][:10] if len(lines) > 1 else "",
            "last_row": lines[-1][:10] if len(lines) > 1 else "",
            "sha256": sha256_bytes(b),
        }
        print(f"YAHOO {tk:10s} | rows={len(lines)-1:5d} | {lines[1][:10]}..{lines[-1][:10]}")

    mpath = DATA_DIR / "manifest_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nPinned {len(manifest['files'])} official files -> {mpath}")


if __name__ == "__main__":
    main()
