"""
data.py
-------
Data-access layer for the market-anomaly-agent.

Responsibilities
~~~~~~~~~~~~~~~~
* Connect to the existing DuckDB database at
  ``../alpha-pipeline/alpha-pipeline/data/prices.duckdb`` and load the latest
  N bars of OHLCV data for each ticker from the ``ohlcv`` table.
* Compute feature signals (RSI, momentum, volatility, SMA crossover) in-process
  using the same ``FeatureEngineer`` class used by the alpha-pipeline, so the
  detector always works with fresh, consistent signals even if features are not
  persisted to the database.
* Cross-reference the most recent bar with a live ``yfinance`` quote to detect
  data staleness or price discrepancies.

All public functions return plain ``pandas.DataFrame`` objects so callers do
not need to import DuckDB or yfinance directly.
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Resolve alpha-pipeline package so we can reuse FeatureEngineer
# ---------------------------------------------------------------------------
# The alpha-pipeline lives two directories above market-anomaly-agent:
#   Quant/
#     alpha-pipeline/
#       alpha-pipeline/        ← Python package root (contains alpha_pipeline/)
#     market-anomaly-agent/    ← this project
_ALPHA_ROOT = Path(__file__).resolve().parent.parent.parent / "alpha-pipeline" / "alpha-pipeline"
if str(_ALPHA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ALPHA_ROOT))

try:
    from alpha_pipeline.features import FeatureEngineer  # type: ignore
    _HAS_FEATURE_ENGINEER = True
except ImportError:
    _HAS_FEATURE_ENGINEER = False
    logger.warning(
        "alpha_pipeline.features not importable — features will be computed "
        "with a built-in fallback."
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DB_PATH: Path = _ALPHA_ROOT / "data" / "prices.duckdb"
"""Absolute path to the shared DuckDB database."""

LOOKBACK_BARS: int = 60
"""Number of historical bars to load per ticker for anomaly detection."""

OHLCV_COLS: List[str] = ["open", "high", "low", "close", "adj_close", "volume"]
"""Canonical OHLCV column names stored in the ``ohlcv`` table."""

SIGNAL_COLS: List[str] = ["rsi", "momentum", "volatility", "sma_signal"]
"""Feature-signal column names produced by FeatureEngineer.

Note the actual alpha-pipeline names:
  - ``volatility``  (annualised rolling realised vol, NOT ``rolling_vol``)
  - ``sma_signal``  (binary crossover flag, NOT ``sma_crossover``)
"""

# ---------------------------------------------------------------------------
# Feature computation (fallback when alpha_pipeline not importable)
# ---------------------------------------------------------------------------


def _compute_features_fallback(df: pd.DataFrame) -> pd.DataFrame:
    """Compute RSI, momentum, volatility, and SMA signal without importing
    the alpha-pipeline package.

    This uses identical formulae to ``FeatureEngineer`` so results are
    consistent.

    Parameters
    ----------
    df:
        OHLCV DataFrame indexed by date, must contain ``adj_close``.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with feature columns appended.
    """
    out = df.copy()
    prices = out["adj_close"].astype(float)

    # Momentum (ROC-20)
    out["momentum"] = prices.pct_change(periods=20)

    # RSI-14 (Wilder EWM)
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / 14
    avg_gain = gain.ewm(alpha=alpha, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    # Annualised rolling volatility (20-day)
    log_ret = np.log(prices / prices.shift(1))
    out["volatility"] = log_ret.rolling(20).std() * np.sqrt(252.0)

    # SMA crossover (fast=20, slow=50)
    sma_fast = prices.rolling(20).mean()
    sma_slow = prices.rolling(50).mean()
    out["sma_signal"] = (sma_fast > sma_slow).astype(int)

    return out


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach feature signals to an OHLCV DataFrame.

    Uses ``FeatureEngineer`` from the alpha-pipeline if importable,
    otherwise falls back to the built-in implementation.

    Parameters
    ----------
    df:
        OHLCV DataFrame indexed by date.

    Returns
    -------
    pd.DataFrame
        Input with ``rsi``, ``momentum``, ``volatility``, and ``sma_signal``
        columns added.
    """
    if _HAS_FEATURE_ENGINEER:
        try:
            fe = FeatureEngineer()
            enriched = fe.compute(df, price_col="adj_close")
            # Rename to our canonical signal names (should already match but be explicit)
            rename_map = {"sma_signal": "sma_signal", "volatility": "volatility"}
            return enriched.rename(columns=rename_map)
        except Exception as exc:
            logger.warning("FeatureEngineer.compute() failed, using fallback: %s", exc)

    return _compute_features_fallback(df)


# ---------------------------------------------------------------------------
# DuckDB helpers
# ---------------------------------------------------------------------------


def _connect(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection.

    Parameters
    ----------
    db_path:
        Path to the ``.duckdb`` file.

    Returns
    -------
    duckdb.DuckDBPyConnection

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {db_path}.\n"
            "Make sure the alpha-pipeline ingestion step has been run:\n"
            "  cd ../alpha-pipeline/alpha-pipeline && python main.py ingest"
        )
    return duckdb.connect(str(db_path), read_only=True)


# ---------------------------------------------------------------------------
# Public data-loading API
# ---------------------------------------------------------------------------


def list_tickers(db_path: Path = DB_PATH) -> List[str]:
    """Return the list of distinct ticker symbols stored in the database.

    Parameters
    ----------
    db_path:
        Path to the DuckDB file.

    Returns
    -------
    list[str]
        Sorted list of ticker symbols (e.g. ``["AAPL", "AMZN", ...]``).
    """
    with _connect(db_path) as conn:
        df: pd.DataFrame = conn.execute(
            "SELECT DISTINCT ticker FROM ohlcv ORDER BY ticker"
        ).fetchdf()
    return df["ticker"].tolist()


def load_bars(
    ticker: str,
    lookback: int = LOOKBACK_BARS,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Load the most recent ``lookback`` OHLCV bars for ``ticker`` and compute
    feature signals.

    The returned DataFrame is indexed by date (``DatetimeIndex``) and sorted
    chronologically.  Feature columns are computed in-process using
    ``FeatureEngineer`` (or the built-in fallback).

    Parameters
    ----------
    ticker:
        Ticker symbol to load (case-insensitive, e.g. ``"aapl"`` → ``"AAPL"``).
    lookback:
        Maximum number of most-recent bars to return.  The FeatureEngineer
        needs a warm-up period (≥50 bars for SMA-50), so internally we fetch
        up to ``lookback + 60`` extra bars and trim after feature computation.
    db_path:
        Path to the DuckDB file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ``open``, ``high``, ``low``, ``close``,
        ``adj_close``, ``volume``, ``rsi``, ``momentum``, ``volatility``,
        ``sma_signal``.  Index is a ``DatetimeIndex`` named ``"timestamp"``.

    Raises
    ------
    ValueError
        If no bars are found for the given ticker.
    """
    # Fetch extra bars for feature warm-up (SMA-50 needs 50 bars)
    fetch_n = lookback + 60

    with _connect(db_path) as conn:
        query = f"""
            SELECT date, open, high, low, close, adj_close, volume
            FROM ohlcv
            WHERE UPPER(ticker) = UPPER('{ticker}')
            ORDER BY date DESC
            LIMIT {fetch_n}
        """
        df: pd.DataFrame = conn.execute(query).fetchdf()

    if df.empty:
        raise ValueError(
            f"No bars found for ticker '{ticker}'. "
            "Check that ingestion has been run for this symbol."
        )

    # Sort chronologically and set index
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    df.index.name = "timestamp"

    # Cast all numeric columns
    for col in ["open", "high", "low", "close", "adj_close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill adj_close from close where missing
    if df["adj_close"].isna().all():
        df["adj_close"] = df["close"]

    # Compute features on the full warm-up window, then trim to lookback
    df = _add_features(df)
    df = df.iloc[-lookback:]

    # Ensure all expected signal columns exist
    for col in SIGNAL_COLS:
        if col not in df.columns:
            df[col] = np.nan

    return df


def load_all_bars(
    tickers: Optional[List[str]] = None,
    lookback: int = LOOKBACK_BARS,
    db_path: Path = DB_PATH,
) -> Dict[str, pd.DataFrame]:
    """Load bars for multiple tickers in one call.

    Parameters
    ----------
    tickers:
        Symbols to load.  If ``None``, all tickers in the database are
        discovered automatically via :func:`list_tickers`.
    lookback:
        Bars per ticker passed to :func:`load_bars`.
    db_path:
        Path to the DuckDB file.

    Returns
    -------
    dict
        ``{ticker: DataFrame}`` mapping.  Tickers that fail silently log
        a warning and are omitted.
    """
    if tickers is None:
        tickers = list_tickers(db_path)

    result: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            result[ticker] = load_bars(ticker, lookback=lookback, db_path=db_path)
        except Exception as exc:
            logger.warning("Failed to load bars for %s: %s", ticker, exc)
    return result


# ---------------------------------------------------------------------------
# yfinance live cross-reference
# ---------------------------------------------------------------------------


def fetch_live_bar(ticker: str) -> Optional[pd.Series]:
    """Fetch the most recent daily bar for ``ticker`` from Yahoo Finance.

    Parameters
    ----------
    ticker:
        Ticker symbol (e.g. ``"AAPL"``).

    Returns
    -------
    pd.Series or None
        Series with keys ``open``, ``high``, ``low``, ``close``, ``volume``
        and a date index, or ``None`` if the fetch fails.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tk = yf.Ticker(ticker)
            hist: pd.DataFrame = tk.history(period="2d", interval="1d", auto_adjust=True)

        if hist.empty:
            logger.warning("yfinance returned empty history for %s", ticker)
            return None

        last = hist.iloc[-1]
        return pd.Series(
            {
                "open":   float(last.get("Open",   np.nan)),
                "high":   float(last.get("High",   np.nan)),
                "low":    float(last.get("Low",    np.nan)),
                "close":  float(last.get("Close",  np.nan)),
                "volume": float(last.get("Volume", np.nan)),
            },
            name=last.name,
        )
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", ticker, exc)
        return None


def cross_reference(
    ticker: str,
    db_bars: pd.DataFrame,
) -> Tuple[float, bool]:
    """Compare the latest DuckDB close price against the live yfinance quote.

    Parameters
    ----------
    ticker:
        Stock symbol.
    db_bars:
        DataFrame returned by :func:`load_bars`; must contain ``close``.

    Returns
    -------
    tuple[float, bool]
        ``(price_discrepancy_pct, is_stale)`` where:

        * ``price_discrepancy_pct`` — ``(yf_close − db_close) / db_close × 100``,
          or ``nan`` if either price is unavailable.
        * ``is_stale`` — ``True`` if the latest DuckDB bar is more than one
          calendar day behind the live bar.
    """
    live = fetch_live_bar(ticker)
    if live is None or db_bars.empty:
        return np.nan, False

    db_close: float = float(db_bars["close"].iloc[-1])
    live_close: float = float(live.get("close", np.nan))

    if np.isnan(db_close) or np.isnan(live_close) or db_close == 0:
        return np.nan, False

    discrepancy_pct = (live_close - db_close) / db_close * 100.0

    # Staleness check
    db_last_date = db_bars.index[-1]
    live_date = live.name
    if hasattr(live_date, "date"):
        live_date = live_date.date()
    if hasattr(db_last_date, "date"):
        db_last_date = db_last_date.date()

    try:
        is_stale = (live_date - db_last_date).days > 1
    except Exception:
        is_stale = False

    return discrepancy_pct, is_stale
