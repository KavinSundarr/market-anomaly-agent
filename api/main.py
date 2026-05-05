"""
api/main.py
-----------
FastAPI backend for the market-anomaly-agent.

Endpoints
~~~~~~~~~
POST /scan
    Trigger a full anomaly scan across all tickers, run the LangGraph agent
    on every anomaly found, upload reports to S3, persist to DynamoDB, and
    return a JSON summary.

GET  /anomalies/{ticker}
    Query DynamoDB for all detected anomalies for a ticker in an optional
    date range, including S3 report URLs.

GET  /report/{ticker}/{date}
    Fetch a markdown investigation report from S3 and return it as a string.

GET  /history
    Return the 50 most severe anomalies across all tickers from DynamoDB.

WS   /stream
    Stream live agent reasoning events (tool calls and results) to the
    frontend while a scan is running.  Authenticate with the API key sent
    as the first JSON message.

Security
~~~~~~~~
All HTTP endpoints require the ``X-API-Key`` header.  The key is loaded from
the ``API_KEY`` environment variable in ``.env``.

Rate limiting
~~~~~~~~~~~~~
``slowapi`` enforces a maximum of 10 requests per minute per IP address on
every HTTP endpoint.

Background scheduler
~~~~~~~~~~~~~~~~~~~~
A ``lifespan`` background task triggers an automatic scan every 15 minutes
while the server is running — a fallback for when EventBridge is not wired up.

Run the server
~~~~~~~~~~~~~~
.. code-block:: bash

    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3
import botocore.exceptions
from fastapi import (
    Body,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.config import get_settings
from src.models import Anomaly

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Rate limiter
# ─────────────────────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address, default_limits=["10/minute"])

# ─────────────────────────────────────────────────────────────────────────────
# WebSocket fan-out state
#
# Each connected WebSocket client has its own asyncio.Queue in _ws_queues.
# The scan thread pushes events via loop.call_soon_threadsafe() so the async
# event loop safely places them into every client queue without blocking.
# ─────────────────────────────────────────────────────────────────────────────

_ws_queues: List[asyncio.Queue] = []

# ─────────────────────────────────────────────────────────────────────────────
# Global scan gate
# ─────────────────────────────────────────────────────────────────────────────

_scan_lock: asyncio.Lock  # initialised in lifespan
_scan_running: bool = False

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic response schemas
# ─────────────────────────────────────────────────────────────────────────────


class ScanSummary(BaseModel):
    """Response body for ``POST /scan``."""

    scan_id: str = Field(description="Unique identifier for this scan run.")
    anomalies_found: int = Field(description="Total number of anomalies detected.")
    severity_scores: Dict[str, float] = Field(
        description="Mapping of ticker → maximum severity score (0–10) found."
    )
    report_urls: Dict[str, str] = Field(
        description="Mapping of ticker → S3 pre-signed URL for the investigation report."
    )
    report_markdowns: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of ticker → raw markdown report text (available even without S3).",
    )
    anomaly_types: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of ticker → anomaly_type for the highest-severity anomaly.",
    )
    anomaly_dates: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of ticker → YYYY-MM-DD date of the highest-severity anomaly.",
    )
    scan_duration_seconds: float = Field(description="Wall-clock seconds the scan took.")
    tickers_scanned: int = Field(description="Number of tickers successfully processed.")
    tickers_failed: Dict[str, str] = Field(
        description="Tickers that failed to scan and why."
    )


class AnomalyRecord(BaseModel):
    """A single anomaly record returned by ``GET /anomalies`` and ``GET /history``."""

    ticker: str
    timestamp: str = Field(description="ISO-8601 bar timestamp.")
    anomaly_type: str = Field(description="zscore | cusum | isolation_forest")
    severity_score: float = Field(ge=0, le=10)
    price_move_pct: float
    volume_ratio: float
    signal_values: Dict[str, float] = Field(default_factory=dict)
    severity_label: str = Field(description="LOW | MEDIUM | HIGH | CRITICAL")
    report_s3_url: Optional[str] = None
    investigated: bool = False


class AnomalyInput(BaseModel):
    """Request body for ``POST /investigate`` — sent by Lambda after detection."""

    ticker: str = Field(description="Stock ticker symbol, e.g. AAPL.")
    anomaly_type: str = Field(description="zscore | cusum | isolation_forest")
    severity: float = Field(ge=0.0, le=10.0, description="Severity score 0–10.")
    timestamp: str = Field(description="ISO-8601 timestamp of the anomaly bar.")
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional dict of signal values / metadata from the detector.",
    )


class InvestigationResult(BaseModel):
    """Response body for ``POST /investigate``."""

    session_id: str = Field(description="Unique identifier for this investigation run.")
    ticker: str
    anomaly_type: str
    severity_score: float
    report_s3_url: str = Field(description="Pre-signed S3 URL for the markdown report.")
    duration_seconds: float
    sns_notified: bool = Field(description="True if an SNS alert was published.")


class ReportResponse(BaseModel):
    """Response body for ``GET /report/{ticker}/{date}``."""

    ticker: str
    date: str
    anomaly_type: str
    s3_key: str
    report_markdown: str


# Force Pydantic v2 to resolve all forward references immediately.
# Required because @limiter.limit wraps functions in a way that can lose
# the module's __globals__, preventing lazy annotation resolution.
ScanSummary.model_rebuild()  # also picks up new report_markdowns / anomaly_types / anomaly_dates fields
AnomalyRecord.model_rebuild()
AnomalyInput.model_rebuild()
InvestigationResult.model_rebuild()
ReportResponse.model_rebuild()


# ─────────────────────────────────────────────────────────────────────────────
# Auth dependency
# ─────────────────────────────────────────────────────────────────────────────


async def _require_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> None:
    """FastAPI dependency that validates the ``X-API-Key`` request header."""
    cfg = get_settings()
    if not cfg.api_key:
        raise HTTPException(
            status_code=503,
            detail="API key not configured on the server.  Set API_KEY in .env.",
        )
    if x_api_key != cfg.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key.")


async def _require_investigation_key(x_api_key: str = Header(..., alias="X-API-Key")) -> None:
    """FastAPI dependency for the ``/investigate`` endpoint.

    Accepts either ``INVESTIGATION_API_KEY`` (used by Lambda) or the general
    ``API_KEY`` so human callers / tests don't need a second key.
    """
    cfg = get_settings()
    valid_keys = {k for k in (cfg.investigation_api_key, cfg.api_key) if k}
    if not valid_keys:
        raise HTTPException(
            status_code=503,
            detail="No API keys configured on the server.  Set INVESTIGATION_API_KEY in .env.",
        )
    if x_api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key.")


# ─────────────────────────────────────────────────────────────────────────────
# Event helpers — thread-safe broadcast to all connected WS clients
# ─────────────────────────────────────────────────────────────────────────────


def _broadcast_from_thread(event: dict, loop: asyncio.AbstractEventLoop) -> None:
    """Push *event* onto every WS client queue from inside a worker thread.

    Uses ``call_soon_threadsafe`` so the operation is safe even though
    ``_ws_queues`` is owned by the asyncio event loop.
    """

    def _put_all():
        for q in list(_ws_queues):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # slow client — drop event rather than block the scan

    loop.call_soon_threadsafe(_put_all)


# ─────────────────────────────────────────────────────────────────────────────
# Core scan pipeline  (synchronous — runs in a thread-pool worker)
# ─────────────────────────────────────────────────────────────────────────────


def _run_full_scan(scan_id: str, loop: asyncio.AbstractEventLoop) -> Dict[str, Any]:
    """Execute the complete anomaly detection + investigation pipeline.

    Designed to be called via ``asyncio.get_event_loop().run_in_executor``
    so it runs in a thread-pool worker without blocking the event loop.

    Parameters
    ----------
    scan_id:
        Unique identifier string for this scan invocation.
    loop:
        The running asyncio event loop, captured before entering the thread.
        Used for thread-safe WebSocket broadcasts via ``call_soon_threadsafe``.

    Returns
    -------
    dict
        Keys: scan_id, anomalies_found, severity_scores, report_urls,
        scan_duration_seconds, tickers_scanned, tickers_failed.
    """
    from src.agent import create_investigation_graph
    from src.aws import DynamoDBManager, S3Manager, SNSNotifier
    from src.data import list_tickers, load_bars
    from src.detector import run_all_detectors

    cfg = get_settings()
    s3  = S3Manager()
    ddb = DynamoDBManager()
    sns = SNSNotifier() if cfg.sns_configured else None

    start_time: float = time.monotonic()
    report_urls:      Dict[str, str]   = {}
    report_markdowns: Dict[str, str]   = {}   # raw markdown, no S3 dependency
    anomaly_types:    Dict[str, str]   = {}   # highest-severity type per ticker
    anomaly_dates:    Dict[str, str]   = {}   # highest-severity date per ticker
    severity_scores:  Dict[str, float] = {}
    tickers_failed:   Dict[str, str]   = {}
    tickers_scanned:  List[str]        = []
    all_anomaly_count: int             = 0

    def emit(step: str, tool_called: Optional[str], summary: str) -> None:
        _broadcast_from_thread(
            {"step": step, "tool_called": tool_called, "result_summary": summary},
            loop,
        )

    emit("scan_started", None, f"Scan {scan_id} initiated — discovering tickers.")

    # ── 1. Discover tickers ───────────────────────────────────────────────────
    try:
        tickers: List[str] = list_tickers(cfg.resolved_duckdb_path)
    except Exception as exc:
        msg = f"list_tickers failed: {exc}"
        logger.error(msg)
        emit("error", None, msg)
        return {
            "scan_id": scan_id,
            "anomalies_found": 0,
            "severity_scores": {},
            "report_urls": {},
            "scan_duration_seconds": round(time.monotonic() - start_time, 2),
            "tickers_scanned": 0,
            "tickers_failed": {"*": msg},
        }

    emit("tickers_discovered", None, f"Found {len(tickers)} tickers: {', '.join(tickers)}")

    # Build the LangGraph investigation graph once and reuse it for all CRITICAL
    # anomalies — avoids re-instantiating ChatAnthropic on every investigation.
    graph = create_investigation_graph()

    # ── 2. Per-ticker scan loop ───────────────────────────────────────────────
    for ticker in tickers:
        emit("scanning_ticker", None, f"Loading bars for {ticker} …")

        try:
            df = load_bars(ticker, lookback=60, db_path=cfg.resolved_duckdb_path)
        except Exception as exc:
            tickers_failed[ticker] = str(exc)
            logger.warning("load_bars failed for %s: %s", ticker, exc)
            emit("ticker_failed", None, f"{ticker} failed to load: {exc}")
            continue

        tickers_scanned.append(ticker)

        try:
            anomalies: List[Anomaly] = run_all_detectors(ticker, df)
        except Exception as exc:
            tickers_failed[ticker] = str(exc)
            logger.warning("run_all_detectors failed for %s: %s", ticker, exc)
            emit("ticker_failed", None, f"{ticker} detection failed: {exc}")
            continue

        if not anomalies:
            emit("no_anomalies", None, f"{ticker}: no anomalies detected.")
            continue

        emit(
            "anomalies_found",
            None,
            f"{ticker}: {len(anomalies)} anomaly(ies) detected — "
            f"max severity {max(a.severity_score for a in anomalies):.1f}",
        )

        for anomaly in anomalies:
            all_anomaly_count += 1
            prev_best = severity_scores.get(ticker, 0.0)
            severity_scores[ticker] = max(prev_best, anomaly.severity_score)

            # Track type + date for the highest-severity anomaly per ticker
            if anomaly.severity_score >= severity_scores[ticker]:
                anomaly_types[ticker] = anomaly.anomaly_type
                anomaly_dates[ticker] = anomaly.timestamp.strftime("%Y-%m-%d")

            # ── 2a. Persist raw record to DynamoDB ────────────────────────────
            try:
                ddb.put_anomaly(anomaly, investigated=False)
            except Exception as exc:
                logger.warning("DynamoDB put_anomaly failed for %s: %s", ticker, exc)

            # ── 2b. LangGraph investigation (CRITICAL anomalies only) ─────────
            report_md = ""
            s3_url    = ""

            if anomaly.severity_score >= 8.5:
                emit(
                    "agent_investigating",
                    "investigate_anomaly",
                    f"CRITICAL {anomaly.anomaly_type} anomaly for {ticker} "
                    f"(severity={anomaly.severity_score:.1f}) — starting agent.",
                )

                try:
                    # Use graph.stream() to capture each node's output so we
                    # can emit individual tool-call / tool-result events.
                    from langchain_core.messages import AIMessage, ToolMessage

                    initial_state = {
                        "messages": _build_initial_messages(anomaly),
                        "ticker":            anomaly.ticker,
                        "anomaly_timestamp": anomaly.timestamp.strftime("%Y-%m-%d"),
                        "anomaly_type":      anomaly.anomaly_type,
                        "initial_severity":  float(anomaly.severity_score),
                        "report":            "",
                    }

                    for chunk in graph.stream(
                        initial_state,
                        config={"recursion_limit": cfg.max_agent_iterations * 2},
                    ):
                        for node_name, node_state in chunk.items():
                            msgs = node_state.get("messages", [])

                            if node_name == "agent":
                                # Emit each tool-call decision the LLM made
                                for msg in msgs:
                                    if (
                                        isinstance(msg, AIMessage)
                                        and getattr(msg, "tool_calls", None)
                                    ):
                                        for tc in msg.tool_calls:
                                            tool_name = (
                                                tc.get("name", "unknown")
                                                if isinstance(tc, dict)
                                                else getattr(tc, "name", "unknown")
                                            )
                                            args = (
                                                tc.get("args", {})
                                                if isinstance(tc, dict)
                                                else {}
                                            )
                                            emit(
                                                "tool_call",
                                                tool_name,
                                                f"Agent calling {tool_name} "
                                                f"with args: {str(args)[:150]}",
                                            )

                            elif node_name == "tools":
                                # Emit each tool result
                                for msg in msgs:
                                    if isinstance(msg, ToolMessage):
                                        raw = str(msg.content)
                                        summary = (
                                            raw[:250] + " …" if len(raw) > 250 else raw
                                        )
                                        emit("tool_result", msg.name, summary)

                            elif node_name == "finalize":
                                report_md = node_state.get("report", "")

                    # ── Cache markdown in result (S3-independent) ─────────────
                    if report_md:
                        report_markdowns[ticker] = report_md
                        # Track type/date for this specific investigation
                        anomaly_types[ticker] = anomaly.anomaly_type
                        anomaly_dates[ticker] = anomaly.timestamp.strftime("%Y-%m-%d")

                    # ── Upload report to S3 (best-effort) ─────────────────────
                    if report_md:
                        try:
                            s3_key, s3_url = s3.upload_report(
                                report_md,
                                ticker=ticker,
                                date=anomaly.timestamp.strftime("%Y-%m-%d"),
                                anomaly_type=anomaly.anomaly_type,
                            )
                            report_urls[ticker] = s3_url
                            ddb.mark_investigated(
                                ticker=ticker,
                                timestamp=anomaly.timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
                                report_s3_key=s3_key,
                                report_s3_url=s3_url,
                            )
                            emit(
                                "report_uploaded",
                                "upload_report",
                                f"Report for {ticker} uploaded → {s3_url[:80]}…",
                            )
                        except Exception as s3_exc:
                            # S3 unavailable — report is still in report_markdowns
                            logger.warning(
                                "S3 upload failed for %s (report cached in memory): %s",
                                ticker, s3_exc,
                            )
                            emit(
                                "report_cached",
                                "upload_report",
                                f"S3 upload failed for {ticker} — report available in session only.",
                            )
                            # Mark investigated in DynamoDB without S3 URL
                            try:
                                ddb.mark_investigated(
                                    ticker=ticker,
                                    timestamp=anomaly.timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
                                )
                            except Exception:
                                pass

                except Exception as exc:
                    logger.error("Agent investigation failed for %s: %s", ticker, exc)
                    emit(
                        "error",
                        None,
                        f"Agent investigation failed for {ticker}: {exc}",
                    )

            # ── 2c. SNS alert ─────────────────────────────────────────────────
            if sns and anomaly.severity_score >= cfg.severity_alert_threshold:
                try:
                    sns.notify_anomaly(anomaly, report_url=s3_url)
                except Exception as exc:
                    logger.warning("SNS notify failed for %s: %s", ticker, exc)

    # ── 3. Wrap up ────────────────────────────────────────────────────────────
    duration = round(time.monotonic() - start_time, 2)
    emit(
        "scan_complete",
        None,
        f"Scan {scan_id} complete — {all_anomaly_count} anomalies across "
        f"{len(tickers_scanned)} tickers in {duration}s.",
    )

    return {
        "scan_id":               scan_id,
        "anomalies_found":       all_anomaly_count,
        "severity_scores":       severity_scores,
        "report_urls":           report_urls,
        "report_markdowns":      report_markdowns,
        "anomaly_types":         anomaly_types,
        "anomaly_dates":         anomaly_dates,
        "scan_duration_seconds": duration,
        "tickers_scanned":       len(tickers_scanned),
        "tickers_failed":        tickers_failed,
    }


def _build_initial_messages(anomaly: Anomaly) -> list:
    """Build the initial message list for the LangGraph state.

    Mirrors the logic in ``src.agent.investigate_anomaly`` so the API
    produces identical prompts without importing the full function.
    """
    import json as _json

    from langchain_core.messages import HumanMessage, SystemMessage

    from src.agent import _SYSTEM_PROMPT

    user_message = (
        f"Investigate the following market anomaly:\n\n"
        f"**Ticker:** {anomaly.ticker}\n"
        f"**Anomaly timestamp:** {anomaly.timestamp.strftime('%Y-%m-%d')}\n"
        f"**Detection method:** {anomaly.anomaly_type}\n"
        f"**Initial severity score:** {anomaly.severity_score:.1f} / 10\n"
        f"**Price move:** {anomaly.price_move_pct:+.2f}%\n"
        f"**Volume ratio:** {anomaly.volume_ratio:.2f}×\n"
        f"**Signal snapshot:** {_json.dumps(anomaly.signal_values, indent=2)}\n\n"
        "Please investigate this anomaly using all five tools and produce a "
        "comprehensive investigation report."
    )
    return [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Async scan orchestrator
# ─────────────────────────────────────────────────────────────────────────────


async def _trigger_scan(scan_id: str) -> Dict[str, Any]:
    """Acquire the scan lock, run ``_run_full_scan`` in the thread pool,
    release the lock, and return the result dict.

    Raises
    ------
    HTTPException(409)
        If another scan is already running.
    """
    global _scan_running

    async with _scan_lock:
        if _scan_running:
            raise HTTPException(status_code=409, detail="A scan is already running.")
        _scan_running = True

    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(None, _run_full_scan, scan_id, loop)
    finally:
        async with _scan_lock:
            _scan_running = False

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Background 15-minute scheduler
# ─────────────────────────────────────────────────────────────────────────────

_BACKGROUND_INTERVAL_S: int = 15 * 60  # 15 minutes


async def _background_scheduler() -> None:
    """Trigger an automatic scan every 15 minutes.

    Waits one full interval before the first run so it doesn't fire
    immediately at startup.  Scans skipped silently if one is already
    running (human-triggered via ``POST /scan``).
    """
    logger.info(
        "Background scheduler started — first scan in %d minutes.",
        _BACKGROUND_INTERVAL_S // 60,
    )
    await asyncio.sleep(_BACKGROUND_INTERVAL_S)

    while True:
        if not _scan_running:
            scan_id = f"bg-{uuid.uuid4().hex[:8]}"
            logger.info("Background scheduler triggering scan %s", scan_id)
            try:
                await _trigger_scan(scan_id)
            except HTTPException:
                pass  # 409 — another scan already started; skip this interval
            except Exception as exc:
                logger.error("Background scan %s failed: %s", scan_id, exc)
        else:
            logger.info("Background scheduler: scan already running, skipping.")

        await asyncio.sleep(_BACKGROUND_INTERVAL_S)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — startup / shutdown hooks
# ─────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise shared state and start the background scheduler on startup;
    cancel it cleanly on shutdown.
    """
    global _scan_lock
    _scan_lock = asyncio.Lock()

    scheduler_task = asyncio.create_task(_background_scheduler())
    logger.info("market-anomaly-agent API started.")

    try:
        yield
    finally:
        scheduler_task.cancel()
        try:
            await scheduler_task
        except asyncio.CancelledError:
            pass
        logger.info("market-anomaly-agent API shut down.")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Market Anomaly Agent API",
    description=(
        "REST + WebSocket API for the market-anomaly-agent.  "
        "All endpoints except /health require the ``X-API-Key`` header."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/health", tags=["ops"])
async def health() -> Dict[str, str]:
    """Lightweight health-check — no auth required.

    Returns
    -------
    dict
        ``{"status": "ok", "timestamp": "<ISO-8601 UTC>"}``
    """
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post(
    "/scan",
    response_model=ScanSummary,
    status_code=200,
    tags=["scan"],
    summary="Run a full anomaly scan across all tickers",
    dependencies=[Depends(_require_api_key)],
)
@limiter.limit("10/minute")
async def post_scan(request: Request) -> ScanSummary:
    """Trigger a full market-anomaly scan.

    The scan:

    1. Loads all tickers from DuckDB.
    2. Runs Z-score, CUSUM, and Isolation Forest detectors on each.
    3. Persists every anomaly to DynamoDB.
    4. For CRITICAL anomalies (severity ≥ 8.5), runs the LangGraph ReAct
       agent and uploads the investigation report to S3.
    5. Publishes SNS alerts for any anomaly above the configured threshold.

    Live reasoning steps are broadcast over ``WS /stream`` while the scan
    runs.

    Raises
    ------
    HTTP 409
        If a scan is already in progress.
    HTTP 500
        If the ticker-discovery step fails entirely.
    """
    scan_id = f"api-{uuid.uuid4().hex[:12]}"
    result = await _trigger_scan(scan_id)
    return ScanSummary(**result)


@app.post(
    "/investigate",
    response_model=InvestigationResult,
    status_code=200,
    tags=["scan"],
    summary="Run a LangGraph investigation for a single anomaly (called by Lambda)",
    dependencies=[Depends(_require_investigation_key)],
)
@limiter.limit("30/minute")
async def post_investigate(
    request: Request,
    body: AnomalyInput = Body(...),
) -> InvestigationResult:
    """Run the LangGraph ReAct agent for a single pre-detected anomaly.

    This endpoint is designed to be called by Lambda after it runs the
    lightweight anomaly detector.  Lambda is thin (detector only); all
    LangGraph / Anthropic SDK heavy lifting runs here on the FastAPI server.

    The endpoint:

    1. Reconstructs an ``Anomaly`` object from the request payload.
    2. Runs the LangGraph investigation graph (ReAct loop, up to
       ``MAX_AGENT_ITERATIONS`` steps).
    3. Uploads the markdown report to S3.
    4. Persists the anomaly record to DynamoDB and marks it investigated.
    5. Publishes an SNS alert if severity ≥ ``SEVERITY_ALERT_THRESHOLD``.
    6. Returns a structured JSON summary.

    Authentication
    ~~~~~~~~~~~~~~
    Accepts either ``INVESTIGATION_API_KEY`` (Lambda's key) or the general
    ``API_KEY`` for manual/test calls.

    Raises
    ------
    HTTP 500
        If the investigation pipeline fails entirely.
    """
    from src.agent import create_investigation_graph
    from src.aws import DynamoDBManager, S3Manager, SNSNotifier
    from src.models import Anomaly

    cfg       = get_settings()
    session_id = f"inv-{uuid.uuid4().hex[:12]}"
    t0         = time.monotonic()
    sns_notified = False

    logger.info(
        "POST /investigate — session=%s ticker=%s type=%s severity=%.1f",
        session_id, body.ticker, body.anomaly_type, body.severity,
    )

    # ── Reconstruct Anomaly object ────────────────────────────────────────────
    try:
        ts = datetime.fromisoformat(body.timestamp)
    except ValueError:
        # Fallback: treat as date-only string
        from datetime import date as _date
        ts = datetime.combine(
            datetime.strptime(body.timestamp[:10], "%Y-%m-%d").date(),
            datetime.min.time(),
            tzinfo=timezone.utc,
        )

    anomaly = Anomaly(
        ticker        = body.ticker.upper(),
        timestamp     = ts,
        anomaly_type  = body.anomaly_type,
        severity_score= body.severity,
        price_move_pct= float(body.details.get("price_move_pct", 0.0)),
        volume_ratio  = float(body.details.get("volume_ratio", 1.0)),
        signal_values = {
            k: float(v) for k, v in body.details.items()
            if k not in ("price_move_pct", "volume_ratio")
            and isinstance(v, (int, float))
        },
    )

    # ── Run the LangGraph investigation ───────────────────────────────────────
    loop = asyncio.get_event_loop()
    report_md: str = ""
    s3_url:    str = ""
    s3_key_out:str = ""

    def _investigate_sync() -> str:
        """Blocking investigation — runs in a thread-pool worker."""
        graph = create_investigation_graph()
        initial_state = {
            "messages":         _build_initial_messages(anomaly),
            "ticker":           anomaly.ticker,
            "anomaly_timestamp":anomaly.timestamp.strftime("%Y-%m-%d"),
            "anomaly_type":     anomaly.anomaly_type,
            "initial_severity": float(anomaly.severity_score),
            "report":           "",
        }
        collected_report = ""
        for chunk in graph.stream(
            initial_state,
            config={"recursion_limit": cfg.max_agent_iterations * 2},
        ):
            for node_name, node_state in chunk.items():
                if node_name == "finalize":
                    collected_report = node_state.get("report", "")
        return collected_report

    try:
        report_md = await loop.run_in_executor(None, _investigate_sync)
    except Exception as exc:
        logger.error("LangGraph investigation failed for %s: %s", body.ticker, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Investigation pipeline failed: {exc}",
        )

    if not report_md:
        report_md = (
            f"# Investigation Report: {body.ticker}\n\n"
            f"*The agent completed without producing a report.*\n\n"
            f"Anomaly type: {body.anomaly_type}  |  Severity: {body.severity:.1f}"
        )

    # ── Upload report to S3 ───────────────────────────────────────────────────
    try:
        s3 = S3Manager()
        s3_key_out, s3_url = s3.upload_report(
            report_md,
            ticker      = body.ticker.upper(),
            date        = anomaly.timestamp.strftime("%Y-%m-%d"),
            anomaly_type= body.anomaly_type,
        )
    except Exception as exc:
        logger.error("S3 upload_report failed for %s: %s", body.ticker, exc)
        # Non-fatal — return what we have
        s3_url = ""

    # ── Persist to DynamoDB ───────────────────────────────────────────────────
    try:
        ddb = DynamoDBManager()
        ddb.put_anomaly(anomaly, investigated=True)
        if s3_key_out:
            ddb.mark_investigated(
                ticker       = body.ticker.upper(),
                timestamp    = anomaly.timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
                report_s3_key= s3_key_out,
                report_s3_url= s3_url,
            )
    except Exception as exc:
        logger.warning("DynamoDB persist failed for %s: %s", body.ticker, exc)

    # ── SNS alert ─────────────────────────────────────────────────────────────
    if body.severity >= cfg.severity_alert_threshold and cfg.sns_configured:
        try:
            sns = SNSNotifier()
            msg_id = sns.notify_anomaly(anomaly, report_url=s3_url)
            if msg_id:
                sns_notified = True
        except Exception as exc:
            logger.warning("SNS notify failed for %s: %s", body.ticker, exc)

    duration = round(time.monotonic() - t0, 2)
    logger.info(
        "Investigation complete — session=%s  ticker=%s  duration=%.1fs  s3=%s",
        session_id, body.ticker, duration, s3_url[:80] if s3_url else "none",
    )

    return InvestigationResult(
        session_id      = session_id,
        ticker          = body.ticker.upper(),
        anomaly_type    = body.anomaly_type,
        severity_score  = body.severity,
        report_s3_url   = s3_url,
        duration_seconds= duration,
        sns_notified    = sns_notified,
    )


@app.get(
    "/anomalies/{ticker}",
    response_model=List[AnomalyRecord],
    tags=["query"],
    summary="Get anomalies for a ticker from DynamoDB",
    dependencies=[Depends(_require_api_key)],
)
@limiter.limit("10/minute")
async def get_anomalies(
    request: Request,
    ticker: str,
    start_date: Optional[str] = Query(
        None,
        description="Inclusive start date, ISO-8601 (e.g. 2024-01-01).",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    ),
    end_date: Optional[str] = Query(
        None,
        description="Inclusive end date, ISO-8601 (e.g. 2024-12-31).",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    ),
    limit: int = Query(50, ge=1, le=500, description="Maximum records to return."),
) -> List[AnomalyRecord]:
    """Query DynamoDB for all anomalies detected for a single ticker.

    Results are ordered by timestamp descending (newest first) as returned by
    DynamoDB's sort key query.

    Parameters
    ----------
    ticker:
        Stock ticker symbol (case-insensitive).
    start_date, end_date:
        Optional ISO-8601 date filters.  DynamoDB sorts by the ISO timestamp
        sort key so lexicographic comparison is exact.
    limit:
        Maximum number of records (1–500, default 50).
    """
    from src.aws import DynamoDBManager

    ddb = DynamoDBManager()
    try:
        raw_records: List[Dict[str, Any]] = ddb.query_ticker(
            ticker=ticker.upper(),
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )
    except Exception as exc:
        logger.error("DynamoDB query_ticker failed for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return [_record_to_schema(r) for r in raw_records]


@app.get(
    "/report/{ticker}/{date}",
    response_model=ReportResponse,
    tags=["query"],
    summary="Fetch a markdown investigation report from S3",
    dependencies=[Depends(_require_api_key)],
)
@limiter.limit("10/minute")
async def get_report(
    request: Request,
    ticker: str,
    date: str,
    anomaly_type: str = Query(
        "zscore",
        description="Detection method: zscore | cusum | isolation_forest",
        pattern=r"^(zscore|cusum|isolation_forest)$",
    ),
) -> ReportResponse:
    """Fetch the markdown investigation report for a ticker / date / type triplet.

    S3 key layout: ``reports/{TICKER}/{date}/{anomaly_type}.md``

    Parameters
    ----------
    ticker:
        Ticker symbol (case-insensitive).
    date:
        ISO date of the anomaly, e.g. ``2024-03-15``.
    anomaly_type:
        Which detector raised the anomaly (default ``zscore``).

    Raises
    ------
    HTTP 404
        If no report exists for the given key.
    """
    cfg = get_settings()
    ticker_upper = ticker.upper()
    s3_key = f"reports/{ticker_upper}/{date}/{anomaly_type}.md"

    try:
        session = boto3.Session(
            aws_access_key_id=cfg.aws_access_key_id or None,
            aws_secret_access_key=cfg.aws_secret_access_key or None,
            region_name=cfg.aws_region,
        )
        s3_client = session.client("s3")
        obj = s3_client.get_object(Bucket=cfg.s3_bucket_name, Key=s3_key)
        content: str = obj["Body"].read().decode("utf-8")
    except botocore.exceptions.ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        if code in ("NoSuchKey", "404"):
            raise HTTPException(
                status_code=404,
                detail=f"No report found at s3://{cfg.s3_bucket_name}/{s3_key}",
            )
        logger.error("S3 get_object failed for %s: %s", s3_key, exc)
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error("get_report failed for %s/%s: %s", ticker, date, exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return ReportResponse(
        ticker=ticker_upper,
        date=date,
        anomaly_type=anomaly_type,
        s3_key=s3_key,
        report_markdown=content,
    )


@app.get(
    "/history",
    response_model=List[AnomalyRecord],
    tags=["query"],
    summary="Top 50 anomalies across all tickers, sorted by severity",
    dependencies=[Depends(_require_api_key)],
)
@limiter.limit("10/minute")
async def get_history(request: Request) -> List[AnomalyRecord]:
    """Return the 50 most severe anomalies across all tickers from DynamoDB.

    Performs a full DynamoDB table scan (up to 500 records), sorts by
    ``severity_score`` descending, and returns the top 50.

    Note: DynamoDB table scans consume read capacity proportional to the
    amount of data scanned.  For large tables consider adding a GSI on
    ``severity_score`` for production use.
    """
    cfg = get_settings()

    try:
        if cfg.aws_credentials_explicit:
            session = boto3.Session(
                aws_access_key_id=cfg.aws_access_key_id,
                aws_secret_access_key=cfg.aws_secret_access_key,
                region_name=cfg.aws_region,
            )
        else:
            session = boto3.Session(region_name=cfg.aws_region)

        table = session.resource("dynamodb").Table(cfg.dynamodb_table_name)

        # Paginate up to 500 items to keep cost bounded
        raw_items: List[Dict[str, Any]] = []
        response = table.scan(Limit=500)
        raw_items.extend(response.get("Items", []))

        # Follow pagination if the table returned a LastEvaluatedKey
        while "LastEvaluatedKey" in response and len(raw_items) < 500:
            remaining = 500 - len(raw_items)
            response = table.scan(
                Limit=remaining,
                ExclusiveStartKey=response["LastEvaluatedKey"],
            )
            raw_items.extend(response.get("Items", []))

    except Exception as exc:
        logger.error("DynamoDB scan failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    # Sort by severity score descending, cap at 50
    raw_items.sort(
        key=lambda r: float(r.get("severity_score", 0)),
        reverse=True,
    )
    return [_record_to_schema(r) for r in raw_items[:50]]


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket endpoint
# ─────────────────────────────────────────────────────────────────────────────


@app.websocket("/stream")
async def ws_stream(websocket: WebSocket) -> None:
    """Stream live agent reasoning events to the frontend.

    Protocol
    ~~~~~~~~
    1. Connect to ``ws://<host>/stream``.
    2. Send the API key as the first message, either as:
       - A JSON object: ``{"api_key": "your-key"}``
       - A plain string: ``your-key``
    3. Receive a ``{"step": "connected", ...}`` confirmation event.
    4. While a scan is running, receive event objects:

       .. code-block:: json

           {
               "step": "tool_call",
               "tool_called": "fetch_news",
               "result_summary": "Agent calling fetch_news with args: ..."
           }

    Event ``step`` values
    ~~~~~~~~~~~~~~~~~~~~~
    ``scan_started``       — scan initiated.
    ``tickers_discovered`` — ticker list loaded.
    ``scanning_ticker``    — loading bars for a ticker.
    ``anomalies_found``    — detectors found anomalies.
    ``no_anomalies``       — ticker is clean.
    ``ticker_failed``      — ticker could not be processed.
    ``agent_investigating``— LangGraph agent started for CRITICAL anomaly.
    ``tool_call``          — agent decided to call a tool.
    ``tool_result``        — tool returned a result.
    ``report_uploaded``    — investigation report stored in S3.
    ``scan_complete``      — scan finished.
    ``error``              — a non-fatal error occurred.
    ``ping``               — keepalive from the server (ignore or echo back).
    """
    await websocket.accept()

    cfg = get_settings()

    # ── Auth ──────────────────────────────────────────────────────────────────
    try:
        raw = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
    except asyncio.TimeoutError:
        await websocket.send_text(
            json.dumps({"error": "Auth timeout — send API key within 10 s."})
        )
        await websocket.close(code=1008)
        return

    try:
        provided_key = json.loads(raw).get("api_key", "")
    except (json.JSONDecodeError, AttributeError):
        provided_key = raw.strip()

    if not cfg.api_key or provided_key != cfg.api_key:
        await websocket.send_text(json.dumps({"error": "Invalid API key."}))
        await websocket.close(code=1008)
        return

    # ── Register client queue ─────────────────────────────────────────────────
    client_queue: asyncio.Queue = asyncio.Queue(maxsize=500)
    _ws_queues.append(client_queue)

    await websocket.send_text(
        json.dumps(
            {
                "step": "connected",
                "tool_called": None,
                "result_summary": "Authenticated. Listening for scan events.",
            }
        )
    )

    # ── Fan-out loop ──────────────────────────────────────────────────────────
    # Two concurrent tasks:
    #   (a) forward events from client_queue → WebSocket
    #   (b) drain incoming client messages (keepalives / pings)
    async def _forward_events():
        while True:
            event = await client_queue.get()
            try:
                await websocket.send_text(json.dumps(event))
            except Exception:
                break

    async def _drain_client():
        """Read (and discard) any keepalive messages from the client."""
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                # Send server-side keepalive ping
                try:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "step": "ping",
                                "tool_called": None,
                                "result_summary": "keepalive",
                            }
                        )
                    )
                except Exception:
                    break

    forward_task = asyncio.create_task(_forward_events())
    drain_task   = asyncio.create_task(_drain_client())

    try:
        # Wait until either task exits (disconnect or error)
        done, pending = await asyncio.wait(
            [forward_task, drain_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
    except WebSocketDisconnect:
        forward_task.cancel()
        drain_task.cancel()
    finally:
        # Deregister this client's queue
        try:
            _ws_queues.remove(client_queue)
        except ValueError:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────


def _record_to_schema(r: Dict[str, Any]) -> AnomalyRecord:
    """Convert a raw DynamoDB item (with Decimal values) to ``AnomalyRecord``.

    Parameters
    ----------
    r:
        Item dict as returned by ``boto3`` table.scan / table.query.
        Numeric fields may be ``Decimal`` (boto3 resource API convention).

    Returns
    -------
    AnomalyRecord
    """
    from decimal import Decimal

    def _f(val: Any) -> float:
        """Safely coerce Decimal / str / int → float."""
        if isinstance(val, Decimal):
            return float(val)
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    raw_signals = r.get("signal_values", {})
    signal_values = {k: _f(v) for k, v in raw_signals.items()} if isinstance(raw_signals, dict) else {}

    return AnomalyRecord(
        ticker=str(r.get("ticker", "")),
        timestamp=str(r.get("timestamp", "")),
        anomaly_type=str(r.get("anomaly_type", "")),
        severity_score=_f(r.get("severity_score", 0)),
        price_move_pct=_f(r.get("price_move_pct", 0)),
        volume_ratio=_f(r.get("volume_ratio", 0)),
        signal_values=signal_values,
        severity_label=str(r.get("severity_label", "")),
        report_s3_url=r.get("report_s3_url") or None,
        investigated=bool(r.get("investigated", False)),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Development entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
