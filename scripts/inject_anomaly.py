"""
scripts/inject_anomaly.py
-------------------------
Plant a synthetic anomaly into the DuckDB prices database for demo purposes.

This script modifies a real OHLCV bar in-place so that:
  - The close price is offset by N standard deviations (default: 4σ)
  - Volume is multiplied by a spike factor (default: 5×)
  - Anomaly is confirmed by running all three detectors

Perfect for interview demos: run this, then open the Streamlit dashboard
and click "Run Scan" to see the planted anomaly surface in real time.

Usage
-----
# Default: plant a 4σ spike on AAPL for today's last bar
    python scripts/inject_anomaly.py

# Custom ticker, sigma, and date
    python scripts/inject_anomaly.py --ticker MSFT --sigma 5.0 --date 2024-03-15

# Dry run (preview only, no DB write)
    python scripts/inject_anomaly.py --dry-run

# Remove a previously injected anomaly (restore original close)
    python scripts/inject_anomaly.py --restore --ticker AAPL --date 2024-03-15
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# Resolve project root so we can import src.*
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import get_settings

# Backup table name so we can restore the original
_BACKUP_TABLE = "ohlcv_inject_backup"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_db_path() -> Path:
    cfg = get_settings()
    db_path = cfg.resolved_duckdb_path
    if not db_path.exists():
        print(f"[ERROR] DuckDB not found at {db_path}")
        print("       Run alpha-pipeline ingest first, or set DUCKDB_PATH in .env")
        sys.exit(1)
    return db_path


def _load_recent_bars(conn: duckdb.DuckDBPyConnection, ticker: str, n: int = 40) -> pd.DataFrame:
    """Return the N most recent bars for `ticker`."""
    df = conn.execute(
        f"""
        SELECT date, open, high, low, close, adj_close, volume
        FROM ohlcv
        WHERE UPPER(ticker) = UPPER('{ticker}')
        ORDER BY date DESC
        LIMIT {n}
        """
    ).fetchdf()
    if df.empty:
        raise ValueError(f"No bars found for '{ticker}'. Check that ingest has been run.")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _compute_rolling_stats(df: pd.DataFrame) -> tuple[float, float]:
    """Return (rolling_mean, rolling_std) of close-price returns over 20 bars."""
    returns = df["close"].pct_change().dropna()
    window = min(20, len(returns))
    mu = float(returns.tail(window).mean())
    sigma = float(returns.tail(window).std())
    return mu, sigma


def _target_date(df: pd.DataFrame, date_str: str | None) -> tuple[date, int]:
    """Find the row index corresponding to `date_str` (or the last bar)."""
    if date_str:
        target = pd.to_datetime(date_str).date()
        matches = df[df["date"].dt.date == target]
        if matches.empty:
            raise ValueError(f"Date {date_str} not found for this ticker.")
        idx = matches.index[0]
    else:
        idx = len(df) - 1
        target = df["date"].iloc[idx].date()
    return target, idx


def _ensure_backup_table(conn: duckdb.DuckDBPyConnection) -> None:
    """Create backup table if it doesn't exist yet."""
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {_BACKUP_TABLE} (
            ticker      VARCHAR,
            date        DATE,
            orig_close  DOUBLE,
            orig_adj_close DOUBLE,
            orig_high   DOUBLE,
            orig_low    DOUBLE,
            orig_volume BIGINT,
            injected_at TIMESTAMP,
            PRIMARY KEY (ticker, date)
        )
    """)


# ---------------------------------------------------------------------------
# Inject
# ---------------------------------------------------------------------------


def inject_anomaly(
    ticker: str,
    sigma: float,
    date_str: str | None,
    volume_multiplier: float,
    dry_run: bool,
    db_path: Path,
) -> None:
    """Plant a synthetic price + volume spike into DuckDB.

    Parameters
    ----------
    ticker : str
        Ticker symbol (e.g. "AAPL").
    sigma : float
        Spike magnitude in standard deviations above the rolling mean return.
    date_str : str | None
        Target date in "YYYY-MM-DD" format. Uses the last available bar if None.
    volume_multiplier : float
        Volume at the target bar is multiplied by this factor.
    dry_run : bool
        If True, print the proposed change but do not write to DB.
    db_path : Path
        Path to the DuckDB file.
    """
    conn = duckdb.connect(str(db_path), read_only=dry_run)

    try:
        df = _load_recent_bars(conn, ticker, n=40)
        target_date, idx = _target_date(df, date_str)

        mu, rolling_std = _compute_rolling_stats(df)
        if rolling_std == 0 or np.isnan(rolling_std):
            rolling_std = df["close"].std() * 0.01  # fallback estimate

        prev_close = float(df["close"].iloc[idx - 1]) if idx > 0 else float(df["close"].iloc[0])
        spike_return = mu + sigma * rolling_std
        new_close = prev_close * (1 + spike_return)

        orig_close = float(df["close"].iloc[idx])
        orig_high = float(df["high"].iloc[idx])
        orig_low = float(df["low"].iloc[idx])
        orig_vol = int(df["volume"].iloc[idx])

        new_high = max(new_close * 1.005, orig_high)
        new_vol = int(orig_vol * volume_multiplier)

        # Compute expected detection
        actual_z = abs(spike_return - mu) / rolling_std

        print()
        print("=" * 60)
        print(f"  Anomaly Injection Plan — {ticker} @ {target_date}")
        print("=" * 60)
        print(f"  Rolling std (20-bar):  {rolling_std:.4f}")
        print(f"  Previous close:        ${prev_close:.2f}")
        print(f"  Original close:        ${orig_close:.2f}")
        print(f"  New close (spike):     ${new_close:.2f}  (+{spike_return*100:.1f}%)")
        print(f"  Effective Z-score:     {actual_z:.1f}σ")
        print(f"  Volume: {orig_vol:,}  →  {new_vol:,}  (×{volume_multiplier:.1f})")
        print()

        if dry_run:
            print("  [DRY RUN] No changes written to database.")
            print("=" * 60)
            return

        # Back up originals first
        _ensure_backup_table(conn)
        conn.execute(f"""
            INSERT OR REPLACE INTO {_BACKUP_TABLE}
                (ticker, date, orig_close, orig_adj_close, orig_high, orig_low, orig_volume, injected_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ticker.upper(),
            target_date,
            orig_close,
            float(df["adj_close"].iloc[idx]),
            orig_high,
            orig_low,
            orig_vol,
            datetime.utcnow(),
        ])

        # Write the spike
        conn.execute("""
            UPDATE ohlcv
            SET close     = ?,
                adj_close = ?,
                high      = ?,
                volume    = ?
            WHERE UPPER(ticker) = UPPER(?)
              AND date = ?
        """, [new_close, new_close, new_high, new_vol, ticker.upper(), target_date])

        print(f"  [OK] Spike planted in DuckDB.")
        print()
        print("  Next steps:")
        print("  1. Open the Streamlit dashboard: streamlit run ui/app.py")
        print(f"  2. Go to 'Live Scanner' and click 'Run Scan'")
        print(f"  3. {ticker} should appear with severity ≥ {actual_z / 7 * 10:.1f}/10")
        print(f"  4. Click '🔬 Investigate' to watch the agent analyse it")
        print()
        print(f"  To restore: python scripts/inject_anomaly.py --restore --ticker {ticker} --date {target_date}")
        print("=" * 60)

    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def restore_anomaly(ticker: str, date_str: str | None, db_path: Path) -> None:
    """Restore a previously injected bar to its original DuckDB values.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    date_str : str | None
        Date of the injected bar.  Restores latest backup if None.
    db_path : Path
        Path to the DuckDB file.
    """
    conn = duckdb.connect(str(db_path))
    try:
        # Check backup table exists
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name = ?",
            [_BACKUP_TABLE],
        ).fetchdf()
        if tables.empty:
            print(f"[WARN] No backup table found — nothing to restore.")
            return

        query = f"""
            SELECT date, orig_close, orig_adj_close, orig_high, orig_low, orig_volume
            FROM {_BACKUP_TABLE}
            WHERE UPPER(ticker) = UPPER('{ticker}')
        """
        if date_str:
            query += f" AND date = '{date_str}'"
        query += " ORDER BY injected_at DESC LIMIT 1"

        backups = conn.execute(query).fetchdf()
        if backups.empty:
            print(f"[WARN] No backup found for {ticker}{' on ' + date_str if date_str else ''}.")
            return

        row = backups.iloc[0]
        target = row["date"]

        conn.execute("""
            UPDATE ohlcv
            SET close     = ?,
                adj_close = ?,
                high      = ?,
                low       = ?,
                volume    = ?
            WHERE UPPER(ticker) = UPPER(?)
              AND date = ?
        """, [
            float(row["orig_close"]),
            float(row["orig_adj_close"]),
            float(row["orig_high"]),
            float(row["orig_low"]),
            int(row["orig_volume"]),
            ticker.upper(),
            target,
        ])

        # Remove backup entry
        conn.execute(
            f"DELETE FROM {_BACKUP_TABLE} WHERE UPPER(ticker) = UPPER(?) AND date = ?",
            [ticker.upper(), target],
        )

        print(f"[OK] {ticker} @ {target} restored to original values.")

    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plant or remove a synthetic anomaly in DuckDB for demo purposes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol (default: AAPL)")
    parser.add_argument("--sigma", type=float, default=4.0, help="Spike size in σ (default: 4.0)")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: last bar)")
    parser.add_argument("--volume-multiplier", type=float, default=5.0,
                        help="Volume spike factor (default: 5.0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview the change without writing to DB")
    parser.add_argument("--restore", action="store_true",
                        help="Restore previously injected bar to original values")
    parser.add_argument("--db-path", default=None,
                        help="Explicit path to prices.duckdb (overrides config)")

    args = parser.parse_args()

    db_path = Path(args.db_path) if args.db_path else _get_db_path()

    if args.restore:
        restore_anomaly(
            ticker=args.ticker,
            date_str=args.date,
            db_path=db_path,
        )
    else:
        inject_anomaly(
            ticker=args.ticker,
            sigma=args.sigma,
            date_str=args.date,
            volume_multiplier=args.volume_multiplier,
            dry_run=args.dry_run,
            db_path=db_path,
        )


if __name__ == "__main__":
    main()
