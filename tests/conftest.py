"""
tests/conftest.py
-----------------
Shared pytest fixtures for the market-anomaly-agent test suite.

Provides:
  - Synthetic OHLCV DataFrames with planted anomalies
  - Moto-backed AWS fixtures (S3, DynamoDB, SNS)
  - Temporary DuckDB database with realistic OHLCV data
  - Environment variable patches for config
"""

from __future__ import annotations

import os
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Environment setup — must happen before any src imports
# ---------------------------------------------------------------------------

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-key")
os.environ.setdefault("NEWS_API_KEY", "test-news-key")
os.environ.setdefault("API_KEY", "test-api-key-32chars-padding-here")
os.environ.setdefault("INVESTIGATION_API_KEY", "test-investigation-key")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
os.environ.setdefault("AWS_SECURITY_TOKEN", "testing")
os.environ.setdefault("AWS_SESSION_TOKEN", "testing")
os.environ.setdefault("S3_BUCKET_NAME", "test-market-anomaly-reports")
os.environ.setdefault("DYNAMODB_TABLE_NAME", "test-anomaly-history")
os.environ.setdefault("SNS_TOPIC_NAME", "test-anomaly-alerts")
os.environ.setdefault("DUCKDB_S3_BUCKET", "test-alpha-pipeline-duckdb")
os.environ.setdefault("SEVERITY_ALERT_THRESHOLD", "7.0")
os.environ.setdefault("CLAUDE_MODEL", "claude-sonnet-4-5")


# ---------------------------------------------------------------------------
# Synthetic OHLCV data helpers
# ---------------------------------------------------------------------------

def make_ohlcv(
    n_bars: int = 100,
    base_price: float = 150.0,
    base_volume: float = 1_000_000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with realistic random walk prices.

    Parameters
    ----------
    n_bars : int
        Number of trading bars to generate.
    base_price : float
        Starting close price.
    base_volume : float
        Mean daily volume.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex named 'timestamp', columns:
        open, high, low, close, adj_close, volume
    """
    rng = np.random.default_rng(seed)

    # Random walk with drift
    returns = rng.normal(loc=0.0005, scale=0.01, size=n_bars)
    prices = base_price * np.cumprod(1 + returns)

    opens = np.roll(prices, 1)
    opens[0] = base_price
    highs = prices * (1 + rng.uniform(0.001, 0.02, n_bars))
    lows = prices * (1 - rng.uniform(0.001, 0.02, n_bars))
    volumes = (base_volume * rng.lognormal(mean=0, sigma=0.3, size=n_bars)).astype(int)

    dates = pd.date_range(
        start="2024-01-02",
        periods=n_bars,
        freq="B",  # business days
        name="timestamp",
    )

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": prices,
            "adj_close": prices,
            "volume": volumes,
        },
        index=dates,
    )
    return df


def plant_zscore_spike(df: pd.DataFrame, bar_idx: int = -1, sigma: float = 5.0) -> pd.DataFrame:
    """Plant a price-return spike large enough to trigger the Z-score detector.

    Modifies `bar_idx` row so that the return from the previous bar is
    approximately `sigma` standard deviations above the rolling mean.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame (in-place copy is made).
    bar_idx : int
        Position to plant the spike (default: last bar).
    sigma : float
        Desired approximate Z-score magnitude.

    Returns
    -------
    pd.DataFrame
        Modified DataFrame with the spike planted.
    """
    df = df.copy()
    # Use actual rolling stats from the window to compute the spike magnitude
    returns = df["close"].pct_change()
    roll_std = returns.rolling(20).std()

    idx = bar_idx if bar_idx >= 0 else len(df) + bar_idx
    prev_idx = idx - 1

    # Find the rolling std at this point
    local_std = roll_std.iloc[prev_idx] if not np.isnan(roll_std.iloc[prev_idx]) else 0.015
    spike_return = sigma * local_std

    prev_close = df["close"].iloc[prev_idx]
    new_close = prev_close * (1 + spike_return)

    df.iloc[idx, df.columns.get_loc("close")] = new_close
    df.iloc[idx, df.columns.get_loc("adj_close")] = new_close
    df.iloc[idx, df.columns.get_loc("high")] = max(new_close, df["high"].iloc[idx])
    df.iloc[idx, df.columns.get_loc("low")] = min(new_close, df["low"].iloc[idx]) * 0.99
    return df


def plant_volume_spike(df: pd.DataFrame, bar_idx: int = -1, multiplier: float = 8.0) -> pd.DataFrame:
    """Plant an abnormally high volume bar to trigger Z-score volume detection."""
    df = df.copy()
    idx = bar_idx if bar_idx >= 0 else len(df) + bar_idx
    avg_vol = df["volume"].rolling(20).mean().iloc[idx - 1]
    df.iloc[idx, df.columns.get_loc("volume")] = int(avg_vol * multiplier)
    return df


def plant_cusum_drift(
    df: pd.DataFrame,
    start_idx: int = 60,
    n_bars: int = 15,
    daily_drift: float = 0.02,
) -> pd.DataFrame:
    """Plant a sustained upward drift to trigger CUSUM.

    Parameters
    ----------
    start_idx : int
        Bar position to begin the drift.
    n_bars : int
        How many consecutive bars to apply the drift.
    daily_drift : float
        Constant percentage gain per bar.
    """
    df = df.copy()
    for i in range(start_idx, min(start_idx + n_bars, len(df))):
        prev_close = df["close"].iloc[i - 1]
        new_close = prev_close * (1 + daily_drift)
        df.iloc[i, df.columns.get_loc("close")] = new_close
        df.iloc[i, df.columns.get_loc("adj_close")] = new_close
        df.iloc[i, df.columns.get_loc("high")] = new_close * 1.005
    return df


# ---------------------------------------------------------------------------
# DataFrame with feature columns (for Isolation Forest)
# ---------------------------------------------------------------------------

def make_ohlcv_with_features(n_bars: int = 80, seed: int = 42) -> pd.DataFrame:
    """Return synthetic OHLCV with minimal feature columns appended."""
    df = make_ohlcv(n_bars=n_bars, seed=seed)
    prices = df["adj_close"]

    # Simple momentum and RSI approximations
    df["momentum"] = prices.pct_change(20)
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    alpha = 1.0 / 14
    avg_gain = gain.ewm(alpha=alpha, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    log_ret = np.log(prices / prices.shift(1))
    df["volatility"] = log_ret.rolling(20).std() * np.sqrt(252.0)
    sma_fast = prices.rolling(20).mean()
    sma_slow = prices.rolling(50).mean()
    df["sma_signal"] = (sma_fast > sma_slow).astype(float)
    return df.fillna(method="bfill").fillna(0.0)


# ---------------------------------------------------------------------------
# DuckDB fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def tmp_duckdb(tmp_path_factory) -> Generator[Path, None, None]:
    """Create a temporary DuckDB with OHLCV data for two tickers."""
    db_dir = tmp_path_factory.mktemp("duckdb")
    db_path = db_dir / "prices.duckdb"

    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE ohlcv (
            ticker    VARCHAR,
            date      DATE,
            open      DOUBLE,
            high      DOUBLE,
            low       DOUBLE,
            close     DOUBLE,
            adj_close DOUBLE,
            volume    BIGINT,
            PRIMARY KEY (ticker, date)
        )
    """)

    for ticker, seed in [("AAPL", 42), ("MSFT", 99)]:
        df = make_ohlcv(n_bars=120, seed=seed)
        rows = [
            (
                ticker,
                idx.date(),
                row["open"],
                row["high"],
                row["low"],
                row["close"],
                row["adj_close"],
                int(row["volume"]),
            )
            for idx, row in df.iterrows()
        ]
        conn.executemany(
            "INSERT INTO ohlcv VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
        )

    conn.close()
    yield db_path


# ---------------------------------------------------------------------------
# Moto AWS fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="function")
def aws_credentials():
    """Ensure moto-friendly fake credentials are set."""
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_SECURITY_TOKEN": "testing",
            "AWS_SESSION_TOKEN": "testing",
            "AWS_DEFAULT_REGION": "us-east-1",
        },
    ):
        yield


@pytest.fixture(scope="function")
def mock_s3(aws_credentials):
    """Mocked S3 with the reports bucket pre-created."""
    from moto import mock_aws
    with mock_aws():
        import boto3
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="test-market-anomaly-reports")
        yield client


@pytest.fixture(scope="function")
def mock_dynamodb(aws_credentials):
    """Mocked DynamoDB with the anomaly-history table pre-created."""
    from moto import mock_aws
    with mock_aws():
        import boto3
        client = boto3.client("dynamodb", region_name="us-east-1")
        client.create_table(
            TableName="test-anomaly-history",
            AttributeDefinitions=[
                {"AttributeName": "ticker", "AttributeType": "S"},
                {"AttributeName": "timestamp", "AttributeType": "S"},
            ],
            KeySchema=[
                {"AttributeName": "ticker", "KeyType": "HASH"},
                {"AttributeName": "timestamp", "KeyType": "RANGE"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        yield client


@pytest.fixture(scope="function")
def mock_sns(aws_credentials):
    """Mocked SNS with a topic pre-created."""
    from moto import mock_aws
    with mock_aws():
        import boto3
        client = boto3.client("sns", region_name="us-east-1")
        resp = client.create_topic(Name="test-anomaly-alerts")
        topic_arn = resp["TopicArn"]
        with patch.dict(os.environ, {"SNS_TOPIC_ARN": topic_arn}):
            yield client, topic_arn


@pytest.fixture(scope="function")
def mock_all_aws(aws_credentials):
    """Single fixture that mocks S3 + DynamoDB + SNS together."""
    from moto import mock_aws
    with mock_aws():
        import boto3

        # S3
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="test-market-anomaly-reports")
        s3.create_bucket(Bucket="test-alpha-pipeline-duckdb")

        # DynamoDB
        ddb = boto3.client("dynamodb", region_name="us-east-1")
        ddb.create_table(
            TableName="test-anomaly-history",
            AttributeDefinitions=[
                {"AttributeName": "ticker", "AttributeType": "S"},
                {"AttributeName": "timestamp", "AttributeType": "S"},
            ],
            KeySchema=[
                {"AttributeName": "ticker", "KeyType": "HASH"},
                {"AttributeName": "timestamp", "KeyType": "RANGE"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )

        # SNS
        sns = boto3.client("sns", region_name="us-east-1")
        resp = sns.create_topic(Name="test-anomaly-alerts")
        topic_arn = resp["TopicArn"]
        with patch.dict(os.environ, {"SNS_TOPIC_ARN": topic_arn}):
            yield {"s3": s3, "dynamodb": ddb, "sns": sns, "topic_arn": topic_arn}


# ---------------------------------------------------------------------------
# Sample Anomaly fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_anomaly():
    """A realistic Anomaly instance for testing downstream functions."""
    from src.models import Anomaly
    return Anomaly(
        ticker="AAPL",
        timestamp=datetime(2024, 3, 15, tzinfo=timezone.utc),
        anomaly_type="zscore",
        severity_score=7.5,
        price_move_pct=-5.4,
        volume_ratio=3.8,
        signal_values={"rsi": 24.1, "momentum": -0.08, "volatility": 0.32},
    )
