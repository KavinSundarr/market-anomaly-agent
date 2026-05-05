"""
lambda_handler.py
-----------------
AWS Lambda entry point for the market-anomaly-agent scheduled scan.

Architecture
~~~~~~~~~~~~
Lambda is intentionally **thin** — it only runs the anomaly detector.
Heavy dependencies (LangGraph, LangChain, Anthropic SDK) live in the
FastAPI server, not here.  This keeps the Lambda deployment zip well
under the 250 MB unzipped limit.

Pipeline (per invocation)
~~~~~~~~~~~~~~~~~~~~~~~~~~
1. **Health check fast path** — returns immediately when ``action == "health_check"``.
2. **Market-hours guard** — exits early outside Mon–Fri 14:30–21:00 UTC.
3. **Download DuckDB** — pulls ``prices.duckdb`` from S3 to ``/tmp``.
4. **Run detectors** — Z-score, CUSUM, Isolation Forest on the latest 60 bars.
5. **POST to FastAPI** — for every anomaly whose severity >= ``INVESTIGATE_SEVERITY_THRESHOLD``
   (default 4.0), fire a POST to the FastAPI ``/investigate`` endpoint so the
   LangGraph agent can run there instead of inside Lambda.
6. **Cleanup** — delete ``/tmp/prices.duckdb`` to keep the execution environment tidy.
7. **Return summary** — JSON summary of scanned tickers, anomalies found,
   investigations triggered, and any failures.

Environment variables
~~~~~~~~~~~~~~~~~~~~~
Required in the Lambda console → Configuration → Environment variables
(populated automatically by ``scripts/setup_aws.py``):

* ``DUCKDB_S3_BUCKET``            — bucket holding the DuckDB snapshot (default: alpha-pipeline-duckdb)
* ``DUCKDB_S3_KEY``               — object key for the snapshot (default: data/prices.duckdb)
* ``FASTAPI_BASE_URL``            — public URL of the FastAPI server Lambda can reach
* ``INVESTIGATION_API_KEY``       — X-API-Key header value for ``POST /investigate``
* ``INVESTIGATE_SEVERITY_THRESHOLD`` — min severity to trigger investigation (default: 4.0)
* ``ANTHROPIC_API_KEY``           — not used by Lambda itself, forwarded to FastAPI (optional)
* ``AWS_REGION``                  — inherited automatically from the Lambda execution environment
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Logging — structured JSON output for CloudWatch Logs Insights queries
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Suppress noisy library output in Lambda CloudWatch
for _noisy in ("botocore", "urllib3", "yfinance", "peewee"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TMP_DB_PATH = Path("/tmp/prices.duckdb")

_MARKET_OPEN_H,  _MARKET_OPEN_M  = 14, 30   # 14:30 UTC = 09:30 ET
_MARKET_CLOSE_H, _MARKET_CLOSE_M = 21,  0   # 21:00 UTC = 16:00 ET

_INVESTIGATE_SEVERITY_THRESHOLD = float(
    os.environ.get("INVESTIGATE_SEVERITY_THRESHOLD", "4.0")
)

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------


def _bootstrap_path() -> None:
    """Add the project root to ``sys.path`` so ``src.*`` imports resolve.

    In the Lambda deployment zip the project root is ``/var/task``.
    When invoked locally the root is inferred from this file's location.
    """
    lambda_root = Path(os.environ.get("LAMBDA_TASK_ROOT", ""))
    local_root  = Path(__file__).resolve().parent.parent

    for candidate in (lambda_root, local_root):
        if candidate and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


_bootstrap_path()

# ---------------------------------------------------------------------------
# Market-hours guard
# ---------------------------------------------------------------------------


def _within_market_hours(now: Optional[datetime.datetime] = None) -> bool:
    """Return ``True`` if ``now`` falls within equity market hours (Mon–Fri 14:30–21:00 UTC)."""
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)

    if now.weekday() >= 5:          # Saturday / Sunday
        return False

    open_time  = now.replace(hour=_MARKET_OPEN_H,  minute=_MARKET_OPEN_M,  second=0, microsecond=0)
    close_time = now.replace(hour=_MARKET_CLOSE_H, minute=_MARKET_CLOSE_M, second=0, microsecond=0)
    return open_time <= now <= close_time


# ---------------------------------------------------------------------------
# S3 download
# ---------------------------------------------------------------------------


def _download_duckdb(bucket: str, key: str) -> None:
    """Download ``prices.duckdb`` from S3 to ``/tmp/prices.duckdb``.

    Parameters
    ----------
    bucket:
        S3 bucket name (e.g. ``alpha-pipeline-duckdb``).
    key:
        S3 object key (e.g. ``data/prices.duckdb``).

    Raises
    ------
    botocore.exceptions.ClientError
        On any S3 access error (permissions, missing object, etc.).
    """
    import boto3  # noqa: PLC0415 — lazy import for Lambda cold-start speed

    _TMP_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading s3://%s/%s → %s", bucket, key, _TMP_DB_PATH)
    boto3.client("s3").download_file(bucket, key, str(_TMP_DB_PATH))
    size_mb = _TMP_DB_PATH.stat().st_size / (1024 * 1024)
    logger.info("DuckDB downloaded: %.2f MB", size_mb)


def _cleanup_duckdb() -> None:
    """Remove the temporary DuckDB file from ``/tmp`` (best-effort)."""
    try:
        _TMP_DB_PATH.unlink(missing_ok=True)
        logger.info("Cleaned up %s", _TMP_DB_PATH)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to clean up %s: %s", _TMP_DB_PATH, exc)


# ---------------------------------------------------------------------------
# FastAPI investigation call (stdlib only — no requests library)
# ---------------------------------------------------------------------------


def _post_investigate(
    anomaly_data: Dict[str, Any],
    base_url: str,
    api_key: str,
    timeout: int = 600,
) -> Optional[Dict[str, Any]]:
    """POST an anomaly to the FastAPI ``/investigate`` endpoint.

    Uses ``urllib.request`` (stdlib) so the Lambda package does not need
    the ``requests`` library.

    Parameters
    ----------
    anomaly_data:
        Dictionary matching the ``AnomalyInput`` Pydantic model in ``api/main.py``.
    base_url:
        Public base URL of the FastAPI server (e.g. ``http://1.2.3.4:8000``).
    api_key:
        Value for the ``X-API-Key`` authentication header.
    timeout:
        HTTP timeout in seconds (default 600 — investigations can be slow).

    Returns
    -------
    dict or None
        Parsed JSON response on success, ``None`` on any error.
    """
    url     = f"{base_url.rstrip('/')}/investigate"
    payload = json.dumps(anomaly_data).encode("utf-8")

    req = urllib.request.Request(
        url,
        data    = payload,
        method  = "POST",
        headers = {
            "Content-Type": "application/json",
            "X-API-Key":    api_key,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        logger.error(
            "POST /investigate HTTP %d for %s: %s",
            exc.code, anomaly_data.get("ticker", "?"), exc.read().decode()[:500],
        )
    except urllib.error.URLError as exc:
        logger.error("POST /investigate URL error for %s: %s",
                     anomaly_data.get("ticker", "?"), exc.reason)
    except Exception as exc:  # noqa: BLE001
        logger.error("POST /investigate unexpected error for %s: %s",
                     anomaly_data.get("ticker", "?"), exc)
    return None


# ---------------------------------------------------------------------------
# Core scan pipeline
# ---------------------------------------------------------------------------


def _run_scan(db_path: Path) -> Dict[str, Any]:
    """Execute the anomaly scan and trigger FastAPI investigations.

    Parameters
    ----------
    db_path:
        Absolute path to the DuckDB file (``/tmp/prices.duckdb`` in Lambda).

    Returns
    -------
    dict
        Keys: ``scanned_tickers``, ``anomalies_found``,
        ``investigations_triggered``, ``tickers_failed``, ``duration_seconds``.
    """
    # Late imports so Lambda cold-start only pays the cost when scan runs
    from src.config import get_settings          # noqa: PLC0415
    from src.data import load_bars, list_tickers # noqa: PLC0415
    from src.detector import run_all_detectors   # noqa: PLC0415

    cfg = get_settings()
    t0  = time.monotonic()

    fastapi_base_url = cfg.fastapi_base_url
    investigation_api_key = cfg.investigation_api_key

    # ── Discover tickers ──────────────────────────────────────────────────────
    try:
        tickers: List[str] = list_tickers(db_path)
    except Exception as exc:
        logger.error("list_tickers failed: %s", exc)
        return {
            "error":                  str(exc),
            "scanned_tickers":        0,
            "anomalies_found":        0,
            "investigations_triggered": 0,
            "tickers_failed":         [],
            "duration_seconds":       round(time.monotonic() - t0, 2),
        }

    scanned: List[str]   = []
    failed:  List[str]   = []
    total_anomalies      = 0
    investigations       = 0

    for ticker in tickers:
        # ── Load price bars ───────────────────────────────────────────────────
        try:
            df = load_bars(ticker, lookback=60, db_path=db_path)
        except Exception as exc:
            failed.append(ticker)
            logger.warning("load_bars failed for %s: %s", ticker, exc)
            continue

        scanned.append(ticker)

        # ── Run detectors ─────────────────────────────────────────────────────
        try:
            anomalies = run_all_detectors(ticker, df)
        except Exception as exc:
            failed.append(ticker)
            logger.warning("run_all_detectors failed for %s: %s", ticker, exc)
            continue

        total_anomalies += len(anomalies)

        # ── Trigger investigations for qualifying anomalies ───────────────────
        for anomaly in anomalies:
            if anomaly.severity_score < _INVESTIGATE_SEVERITY_THRESHOLD:
                continue

            if not fastapi_base_url or not investigation_api_key:
                logger.warning(
                    "Skipping investigation for %s (FASTAPI_BASE_URL or "
                    "INVESTIGATION_API_KEY not configured)",
                    ticker,
                )
                continue

            anomaly_data = {
                "ticker":       anomaly.ticker,
                "anomaly_type": anomaly.anomaly_type,
                "severity":     anomaly.severity_score,
                "timestamp":    anomaly.timestamp.isoformat(),
                "details":      getattr(anomaly, "details", {}),
            }

            logger.info(
                "Triggering investigation for %s severity=%.1f",
                ticker, anomaly.severity_score,
            )
            result = _post_investigate(anomaly_data, fastapi_base_url, investigation_api_key)
            if result:
                investigations += 1
                logger.info(
                    "Investigation complete for %s — report: %s",
                    ticker, result.get("report_s3_url", "N/A"),
                )

    return {
        "scanned_tickers":          len(scanned),
        "anomalies_found":          total_anomalies,
        "investigations_triggered": investigations,
        "tickers_failed":           failed,
        "duration_seconds":         round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------


def handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """AWS Lambda entry point.

    Parameters
    ----------
    event:
        EventBridge event dict.  Supported keys (all optional):

        * ``action`` — ``"scan"`` (default) or ``"health_check"``.
        * ``force``  — ``true`` to bypass the market-hours guard (manual tests).

    context:
        Lambda runtime context.

    Returns
    -------
    dict
        JSON-serialisable response with ``statusCode`` and ``body``.
    """
    request_id = getattr(context, "aws_request_id", "local")
    now_utc    = datetime.datetime.now(datetime.timezone.utc)
    action     = event.get("action", "scan")
    force      = bool(event.get("force", False))

    logger.info(
        "Lambda invoked — request_id=%s  action=%s  force=%s  time=%s",
        request_id, action, force, now_utc.isoformat(),
    )

    # ── Health check (fast path) ──────────────────────────────────────────────
    if action == "health_check":
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status":     "healthy",
                "timestamp":  now_utc.isoformat(),
                "request_id": request_id,
            }),
        }

    # ── Market-hours guard ────────────────────────────────────────────────────
    if not force and not _within_market_hours(now_utc):
        logger.info(
            "Outside market hours (%s UTC weekday=%d) — scan skipped",
            now_utc.strftime("%H:%M"), now_utc.weekday(),
        )
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status":    "skipped",
                "reason":    "outside market hours (14:30–21:00 UTC Mon–Fri)",
                "timestamp": now_utc.isoformat(),
            }),
        }

    # ── Read S3 config from environment ──────────────────────────────────────
    s3_bucket = os.environ.get("DUCKDB_S3_BUCKET", "alpha-pipeline-duckdb")
    s3_key    = os.environ.get("DUCKDB_S3_KEY",    "data/prices.duckdb")

    # ── Download DuckDB from S3 ───────────────────────────────────────────────
    try:
        _download_duckdb(s3_bucket, s3_key)
    except Exception as exc:
        logger.exception("Failed to download DuckDB from S3: %s", exc)
        return {
            "statusCode": 500,
            "body": json.dumps({
                "status":     "error",
                "stage":      "duckdb_download",
                "error":      str(exc),
                "timestamp":  now_utc.isoformat(),
                "request_id": request_id,
            }),
        }

    # ── Run scan ──────────────────────────────────────────────────────────────
    try:
        summary = _run_scan(_TMP_DB_PATH)
        logger.info("Scan complete: %s", summary)
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status":     "success",
                "timestamp":  now_utc.isoformat(),
                "request_id": request_id,
                **summary,
            }),
        }
    except Exception as exc:
        logger.exception("Unhandled error in _run_scan: %s", exc)
        return {
            "statusCode": 500,
            "body": json.dumps({
                "status":     "error",
                "stage":      "scan",
                "error":      str(exc),
                "timestamp":  now_utc.isoformat(),
                "request_id": request_id,
            }),
        }
    finally:
        _cleanup_duckdb()


# ---------------------------------------------------------------------------
# Local test entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """Quick local smoke test — bypasses market-hours guard, uses local DuckDB."""
    import pprint

    # Override tmp path to local DuckDB for testing
    _TMP_DB_PATH = Path(
        os.environ.get("DUCKDB_PATH", "alpha-pipeline/alpha-pipeline/data/prices.duckdb")
    )

    class _FakeCtx:
        aws_request_id = "local-test"

    # Bypass S3 download for local test by patching _download_duckdb
    def _download_duckdb(bucket, key):  # noqa: F811
        logger.info("Local test: skipping S3 download, using %s", _TMP_DB_PATH)

    resp = handler({"action": "scan", "force": True}, _FakeCtx())
    pprint.pprint(json.loads(resp["body"]))
