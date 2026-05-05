"""
models.py
---------
Typed dataclasses for the market-anomaly-agent project.

Every anomaly detected by the detector module is returned as an ``Anomaly``
instance so downstream consumers (CLI, storage, alerting) always work with a
well-typed, self-describing object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Literal

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

AnomalyType = Literal["zscore", "cusum", "isolation_forest"]
"""Discriminated union of the three supported detection methods."""


# ---------------------------------------------------------------------------
# Core dataclass
# ---------------------------------------------------------------------------


@dataclass
class Anomaly:
    """A single flagged market anomaly produced by one of the three detectors.

    Attributes
    ----------
    ticker:
        The stock ticker symbol (e.g. ``"AAPL"``).
    timestamp:
        The bar timestamp at which the anomaly was detected.  For intraday
        data this is the bar open time; for daily data it is the trading date
        at midnight UTC.
    anomaly_type:
        Which detection method flagged this bar.  One of ``"zscore"``,
        ``"cusum"``, or ``"isolation_forest"``.
    severity_score:
        A normalised severity in the range ``[0, 10]``.  Higher values
        indicate more extreme deviations from expected behaviour.
    price_move_pct:
        Percentage change in the close price from the previous bar.
        Positive values indicate an up-move; negative indicate a down-move.
    volume_ratio:
        Volume at the flagged bar divided by the rolling 20-bar average
        volume.  A ratio of 2.0 means twice the usual volume.
    signal_values:
        Snapshot of the feature signals recorded at the flagged bar.
        Expected keys: ``"rsi"``, ``"momentum"``, ``"rolling_vol"``,
        ``"sma_crossover"``.  Missing signals are omitted rather than
        imputed so callers must handle absent keys gracefully.
    """

    ticker: str
    timestamp: datetime
    anomaly_type: AnomalyType
    severity_score: float
    price_move_pct: float
    volume_ratio: float
    signal_values: Dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def severity_label(self) -> str:
        """Return a human-readable severity bucket.

        Returns
        -------
        str
            One of ``"LOW"``, ``"MEDIUM"``, ``"HIGH"``, or ``"CRITICAL"``.
        """
        if self.severity_score < 3.0:
            return "LOW"
        elif self.severity_score < 6.0:
            return "MEDIUM"
        elif self.severity_score < 8.5:
            return "HIGH"
        return "CRITICAL"

    def __str__(self) -> str:  # noqa: D105
        return (
            f"[{self.anomaly_type.upper()}] {self.ticker} @ {self.timestamp:%Y-%m-%d} "
            f"severity={self.severity_score:.1f} "
            f"Δprice={self.price_move_pct:+.2f}% "
            f"vol_ratio={self.volume_ratio:.2f}x"
        )


# ---------------------------------------------------------------------------
# Lightweight result container returned by the scanner
# ---------------------------------------------------------------------------


@dataclass
class ScanResult:
    """Aggregated output of a full scan across all tickers.

    Attributes
    ----------
    anomalies:
        All ``Anomaly`` instances found, ordered by severity descending.
    tickers_scanned:
        List of ticker symbols that were successfully processed.
    tickers_failed:
        Mapping of ticker → error message for tickers that could not be
        processed (e.g. missing data in DuckDB or yfinance failure).
    scan_timestamp:
        Wall-clock UTC timestamp when the scan was initiated.
    """

    anomalies: list[Anomaly] = field(default_factory=list)
    tickers_scanned: list[str] = field(default_factory=list)
    tickers_failed: Dict[str, str] = field(default_factory=dict)
    scan_timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None)
    )

    @property
    def anomaly_count(self) -> int:
        """Total number of anomalies detected."""
        return len(self.anomalies)

    @property
    def critical_count(self) -> int:
        """Number of CRITICAL-severity anomalies."""
        return sum(1 for a in self.anomalies if a.severity_score >= 8.5)
