"""
market-anomaly-agent
--------------------
Anomaly detection for OHLCV market data.

Modules
~~~~~~~
* :mod:`src.models`   — typed dataclasses (``Anomaly``, ``ScanResult``)
* :mod:`src.data`     — DuckDB loader + yfinance cross-reference
* :mod:`src.detector` — Z-score, CUSUM, and Isolation Forest detectors
"""

from src.models import Anomaly, ScanResult
from src.data import load_bars, load_all_bars, list_tickers, fetch_live_bar, cross_reference
from src.detector import (
    detect_zscore,
    detect_cusum,
    detect_isolation_forest,
    run_all_detectors,
)

__all__ = [
    "Anomaly",
    "ScanResult",
    "load_bars",
    "load_all_bars",
    "list_tickers",
    "fetch_live_bar",
    "cross_reference",
    "detect_zscore",
    "detect_cusum",
    "detect_isolation_forest",
    "run_all_detectors",
]
