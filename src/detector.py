"""
detector.py
-----------
Anomaly detection engine for the market-anomaly-agent.

Three independent detection methods are implemented:

1. **Z-score** — flags any bar whose close-price return or volume is more
   than ``zscore_threshold`` standard deviations from the rolling mean.

2. **CUSUM** — detects sustained directional drift in the close-price return
   series using the cumulative sum control chart algorithm.

3. **Isolation Forest** — trains a scikit-learn ``IsolationForest`` on a
   rolling 30-bar feature matrix and flags structural outliers that deviate
   from the typical multivariate distribution.

Each detected anomaly is returned as a :class:`~src.models.Anomaly`
dataclass so callers get a typed, self-describing result.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.models import Anomaly, AnomalyType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunable hyper-parameters (module-level constants for easy override)
# ---------------------------------------------------------------------------

ZSCORE_THRESHOLD: float = 3.0
"""Standard-deviation threshold for Z-score flagging."""

CUSUM_THRESHOLD: float = 4.0
"""Cumulative sum threshold (in units of rolling std) to declare drift."""

CUSUM_DRIFT: float = 0.5
"""Allowable slack parameter *k* expressed as a fraction of rolling std.
Larger values tolerate more noise before accumulating CUSUM mass."""

IF_WINDOW: int = 30
"""Rolling window size for training the Isolation Forest."""

IF_CONTAMINATION: float = 0.1
"""Fraction of the training window expected to be outliers.
Set conservatively; actual flags come from the anomaly score threshold."""

IF_SCORE_THRESHOLD: float = -0.05
"""Isolation Forest decision-function score below which a bar is flagged.
Scores are negative for outliers; more negative = more anomalous."""

ROLLING_MEAN_WINDOW: int = 20
"""Window for rolling mean and std used in Z-score and CUSUM."""

AVG_VOLUME_WINDOW: int = 20
"""Window for computing rolling average volume used in ``volume_ratio``."""


# ---------------------------------------------------------------------------
# Internal utility functions
# ---------------------------------------------------------------------------


def _safe_pct_change(series: pd.Series) -> pd.Series:
    """Return percentage change, replacing inf / NaN with 0.

    Parameters
    ----------
    series:
        Numeric series (e.g. close prices).

    Returns
    -------
    pd.Series
        Percentage returns with infinite values replaced by 0.
    """
    pct = series.pct_change()
    return pct.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def _compute_severity(z: float, min_z: float = ZSCORE_THRESHOLD, max_z: float = 10.0) -> float:
    """Map a Z-score magnitude to the 0–10 severity scale.

    Parameters
    ----------
    z:
        Absolute Z-score value.
    min_z:
        Minimum Z value mapped to severity 0 (anything below → 0).
    max_z:
        Z value mapped to severity 10 (clipped above this).

    Returns
    -------
    float
        Severity score in ``[0.0, 10.0]``.
    """
    if z <= min_z:
        return 0.0
    return float(np.clip((z - min_z) / (max_z - min_z) * 10.0, 0.0, 10.0))


def _extract_signal_values(row: pd.Series) -> dict[str, float]:
    """Extract feature-signal values from a DataFrame row.

    Parameters
    ----------
    row:
        A single row from the OHLCV + signals DataFrame.

    Returns
    -------
    dict
        Keys: ``rsi``, ``momentum``, ``volatility``, ``sma_signal``
        (only included if non-NaN).
    """
    signal_keys = ["rsi", "momentum", "volatility", "sma_signal"]
    out: dict[str, float] = {}
    for k in signal_keys:
        val = row.get(k, np.nan)
        if not (isinstance(val, float) and np.isnan(val)):
            out[k] = float(val)
    return out


def _volume_ratio(df: pd.DataFrame, idx: int) -> float:
    """Compute volume at ``idx`` relative to the rolling ``AVG_VOLUME_WINDOW`` mean.

    Parameters
    ----------
    df:
        Full OHLCV DataFrame.
    idx:
        Integer positional index of the target bar.

    Returns
    -------
    float
        Volume ratio (1.0 = average; 2.0 = twice average).
    """
    vol_series = df["volume"].iloc[: idx + 1]
    avg_vol = vol_series.iloc[-AVG_VOLUME_WINDOW:].mean()
    if avg_vol == 0 or np.isnan(avg_vol):
        return 1.0
    return float(vol_series.iloc[-1] / avg_vol)


# ---------------------------------------------------------------------------
# 1. Z-score detector
# ---------------------------------------------------------------------------


def detect_zscore(
    ticker: str,
    df: pd.DataFrame,
    threshold: float = ZSCORE_THRESHOLD,
) -> List[Anomaly]:
    """Flag bars where price return or volume deviates beyond ``threshold`` σ.

    The Z-score is computed over a rolling window of length
    :data:`ROLLING_MEAN_WINDOW` for both the close-price percentage return and
    the log-volume series.  A bar is flagged if *either* series breaches the
    threshold.

    Parameters
    ----------
    ticker:
        Stock symbol (used to populate :attr:`Anomaly.ticker`).
    df:
        OHLCV + signals DataFrame indexed by timestamp (chronological order).
    threshold:
        Number of standard deviations that constitutes an anomaly.

    Returns
    -------
    list[Anomaly]
        Detected anomalies, one per flagged bar.  Empty list if none found.
    """
    anomalies: List[Anomaly] = []
    if len(df) < ROLLING_MEAN_WINDOW + 1:
        logger.debug("Z-score: not enough bars for %s (%d)", ticker, len(df))
        return anomalies

    returns = _safe_pct_change(df["close"])
    log_vol = np.log1p(df["volume"].fillna(0).clip(lower=0))

    roll_mean_ret = returns.rolling(ROLLING_MEAN_WINDOW).mean()
    roll_std_ret = returns.rolling(ROLLING_MEAN_WINDOW).std()

    roll_mean_vol = log_vol.rolling(ROLLING_MEAN_WINDOW).mean()
    roll_std_vol = log_vol.rolling(ROLLING_MEAN_WINDOW).std()

    for i in range(ROLLING_MEAN_WINDOW, len(df)):
        ts = df.index[i]
        row = df.iloc[i]

        # --- Price Z-score ---
        std_ret = roll_std_ret.iloc[i]
        z_price = 0.0
        if std_ret and not np.isnan(std_ret) and std_ret > 0:
            z_price = abs((returns.iloc[i] - roll_mean_ret.iloc[i]) / std_ret)

        # --- Volume Z-score ---
        std_vol = roll_std_vol.iloc[i]
        z_vol = 0.0
        if std_vol and not np.isnan(std_vol) and std_vol > 0:
            z_vol = abs((log_vol.iloc[i] - roll_mean_vol.iloc[i]) / std_vol)

        max_z = max(z_price, z_vol)
        if max_z >= threshold:
            severity = _compute_severity(max_z, min_z=threshold)
            anomalies.append(
                Anomaly(
                    ticker=ticker,
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    anomaly_type="zscore",
                    severity_score=severity,
                    price_move_pct=float(returns.iloc[i]) * 100.0,
                    volume_ratio=_volume_ratio(df, i),
                    signal_values=_extract_signal_values(row),
                )
            )

    logger.debug("Z-score: found %d anomalies for %s", len(anomalies), ticker)
    return anomalies


# ---------------------------------------------------------------------------
# 2. CUSUM detector
# ---------------------------------------------------------------------------


def detect_cusum(
    ticker: str,
    df: pd.DataFrame,
    cusum_threshold: float = CUSUM_THRESHOLD,
    drift: float = CUSUM_DRIFT,
) -> List[Anomaly]:
    """Detect sustained directional drift using the CUSUM control chart.

    The algorithm maintains two running accumulators:

    * ``S_pos`` — cumulative sum of up-deviations above the allowed drift.
    * ``S_neg`` — cumulative sum of down-deviations below the allowed drift.

    When either accumulator exceeds ``cusum_threshold × rolling_std`` the
    current bar is flagged and both accumulators are reset.

    Parameters
    ----------
    ticker:
        Stock symbol.
    df:
        OHLCV + signals DataFrame (chronological).
    cusum_threshold:
        Alarm threshold expressed as a multiple of the rolling std.
    drift:
        Slack parameter *k* (fraction of rolling std).  Bars within *k* σ
        of the mean do not contribute to accumulator build-up.

    Returns
    -------
    list[Anomaly]
        Detected anomalies.
    """
    anomalies: List[Anomaly] = []
    if len(df) < ROLLING_MEAN_WINDOW + 1:
        logger.debug("CUSUM: not enough bars for %s (%d)", ticker, len(df))
        return anomalies

    returns = _safe_pct_change(df["close"])
    roll_mean = returns.rolling(ROLLING_MEAN_WINDOW).mean()
    roll_std = returns.rolling(ROLLING_MEAN_WINDOW).std()

    s_pos = 0.0  # upper accumulator
    s_neg = 0.0  # lower accumulator

    for i in range(ROLLING_MEAN_WINDOW, len(df)):
        ts = df.index[i]
        row = df.iloc[i]

        mu = float(roll_mean.iloc[i])
        sigma = float(roll_std.iloc[i])
        if sigma == 0 or np.isnan(sigma):
            continue

        r = float(returns.iloc[i])
        k = drift * sigma
        alarm_level = cusum_threshold * sigma

        s_pos = max(0.0, s_pos + (r - mu) - k)
        s_neg = max(0.0, s_neg - (r - mu) - k)

        if s_pos >= alarm_level or s_neg >= alarm_level:
            # Severity proportional to how much the accumulator exceeded the threshold
            excess = max(s_pos, s_neg)
            raw_z = excess / sigma if sigma > 0 else 0.0
            severity = _compute_severity(raw_z, min_z=cusum_threshold)

            anomalies.append(
                Anomaly(
                    ticker=ticker,
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    anomaly_type="cusum",
                    severity_score=severity,
                    price_move_pct=float(returns.iloc[i]) * 100.0,
                    volume_ratio=_volume_ratio(df, i),
                    signal_values=_extract_signal_values(row),
                )
            )
            # Reset accumulators after alarm
            s_pos = 0.0
            s_neg = 0.0

    logger.debug("CUSUM: found %d anomalies for %s", len(anomalies), ticker)
    return anomalies


# ---------------------------------------------------------------------------
# 3. Isolation Forest detector
# ---------------------------------------------------------------------------


def _build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the feature matrix fed into the Isolation Forest.

    Features used (all normalised per-row):

    * ``ret`` — close-price percentage return
    * ``log_vol`` — log(1 + volume)
    * ``hl_spread`` — (high − low) / close  (intraday range)
    * ``rsi`` — RSI signal (if available, else 50.0 as neutral)
    * ``momentum`` — momentum signal (if available, else 0.0)
    * ``volatility`` — annualised rolling volatility signal (if available, else NaN filled)

    Parameters
    ----------
    df:
        OHLCV + signals DataFrame.

    Returns
    -------
    pd.DataFrame
        Feature matrix with the same index as ``df``.
    """
    feat = pd.DataFrame(index=df.index)
    feat["ret"] = _safe_pct_change(df["close"])
    feat["log_vol"] = np.log1p(df["volume"].fillna(0).clip(lower=0))
    feat["hl_spread"] = (df["high"] - df["low"]).abs() / df["close"].replace(0, np.nan)
    feat["rsi"] = df.get("rsi", pd.Series(50.0, index=df.index)).fillna(50.0)
    feat["momentum"] = df.get("momentum", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["volatility"] = df.get("volatility", pd.Series(np.nan, index=df.index))

    # Forward-fill then back-fill to handle leading NaNs in volatility
    feat["volatility"] = feat["volatility"].ffill().bfill().fillna(0.0)
    feat = feat.fillna(0.0)
    return feat


def detect_isolation_forest(
    ticker: str,
    df: pd.DataFrame,
    window: int = IF_WINDOW,
    contamination: float = IF_CONTAMINATION,
    score_threshold: float = IF_SCORE_THRESHOLD,
    random_state: int = 42,
) -> List[Anomaly]:
    """Flag structural outliers using a rolling-window Isolation Forest.

    For each bar at position ``i`` (with ``i >= window``):

    1. Build the feature matrix over bars ``[i - window : i]``.
    2. Train an ``IsolationForest`` on this window.
    3. Score the *last bar* (bar ``i``).
    4. Flag the bar if its anomaly score is below ``score_threshold``.

    Training on a fresh window every bar is expensive for large datasets;
    to keep runtime reasonable the model is retrained every 5 bars and the
    same trained model is reused for the intervening steps.

    Parameters
    ----------
    ticker:
        Stock symbol.
    df:
        OHLCV + signals DataFrame (chronological).
    window:
        Number of bars in each training window.
    contamination:
        Expected fraction of outliers in the training window.
    score_threshold:
        Decision-function score below which a bar is flagged.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    list[Anomaly]
        Detected anomalies.
    """
    anomalies: List[Anomaly] = []
    if len(df) < window + 1:
        logger.debug("IsolationForest: not enough bars for %s (%d)", ticker, len(df))
        return anomalies

    feat_matrix = _build_feature_matrix(df)
    feat_arr = feat_matrix.values
    scaler = StandardScaler()

    model: Optional[IsolationForest] = None
    retrain_every = 5  # retrain model every N bars

    for i in range(window, len(df)):
        ts = df.index[i]
        row = df.iloc[i]

        # Retrain on schedule
        if model is None or (i - window) % retrain_every == 0:
            window_data = feat_arr[i - window: i]
            try:
                scaled_window = scaler.fit_transform(window_data)
                model = IsolationForest(
                    n_estimators=100,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=1,
                )
                model.fit(scaled_window)
            except Exception as exc:
                logger.warning("IsolationForest train failed at bar %d for %s: %s", i, ticker, exc)
                model = None
                continue

        # Score the current bar
        try:
            current_feat = scaler.transform(feat_arr[i: i + 1])
            score = float(model.decision_function(current_feat)[0])
        except Exception as exc:
            logger.debug("IsolationForest score failed at bar %d for %s: %s", i, ticker, exc)
            continue

        if score < score_threshold:
            # Map score to severity: more negative → higher severity
            # Typical range of decision_function is roughly [-0.5, 0.5]
            raw_z = abs(score) / max(abs(score_threshold), 1e-6) * ZSCORE_THRESHOLD
            severity = _compute_severity(raw_z, min_z=ZSCORE_THRESHOLD)

            returns = _safe_pct_change(df["close"])
            anomalies.append(
                Anomaly(
                    ticker=ticker,
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    anomaly_type="isolation_forest",
                    severity_score=severity,
                    price_move_pct=float(returns.iloc[i]) * 100.0,
                    volume_ratio=_volume_ratio(df, i),
                    signal_values=_extract_signal_values(row),
                )
            )

    logger.debug("IsolationForest: found %d anomalies for %s", len(anomalies), ticker)
    return anomalies


# ---------------------------------------------------------------------------
# Combined scanner entry point
# ---------------------------------------------------------------------------


def run_all_detectors(
    ticker: str,
    df: pd.DataFrame,
    zscore_threshold: float = ZSCORE_THRESHOLD,
    cusum_threshold: float = CUSUM_THRESHOLD,
    cusum_drift: float = CUSUM_DRIFT,
    if_window: int = IF_WINDOW,
    if_contamination: float = IF_CONTAMINATION,
    if_score_threshold: float = IF_SCORE_THRESHOLD,
) -> List[Anomaly]:
    """Run all three detectors on ``df`` and return the combined anomaly list.

    Anomalies are de-duplicated by ``(timestamp, anomaly_type)`` and sorted
    by ``severity_score`` descending so the most important events appear first.

    Parameters
    ----------
    ticker:
        Stock symbol.
    df:
        OHLCV + signals DataFrame returned by :func:`~src.data.load_bars`.
    zscore_threshold:
        Passed to :func:`detect_zscore`.
    cusum_threshold:
        Passed to :func:`detect_cusum`.
    cusum_drift:
        Passed to :func:`detect_cusum`.
    if_window:
        Passed to :func:`detect_isolation_forest`.
    if_contamination:
        Passed to :func:`detect_isolation_forest`.
    if_score_threshold:
        Passed to :func:`detect_isolation_forest`.

    Returns
    -------
    list[Anomaly]
        All detected anomalies sorted by severity descending.
    """
    all_anomalies: List[Anomaly] = []

    try:
        all_anomalies.extend(detect_zscore(ticker, df, threshold=zscore_threshold))
    except Exception as exc:
        logger.error("Z-score detector failed for %s: %s", ticker, exc)

    try:
        all_anomalies.extend(
            detect_cusum(ticker, df, cusum_threshold=cusum_threshold, drift=cusum_drift)
        )
    except Exception as exc:
        logger.error("CUSUM detector failed for %s: %s", ticker, exc)

    try:
        all_anomalies.extend(
            detect_isolation_forest(
                ticker,
                df,
                window=if_window,
                contamination=if_contamination,
                score_threshold=if_score_threshold,
            )
        )
    except Exception as exc:
        logger.error("IsolationForest detector failed for %s: %s", ticker, exc)

    # Sort by severity descending
    all_anomalies.sort(key=lambda a: a.severity_score, reverse=True)
    return all_anomalies
