"""
aws.py
------
AWS integration layer for the market-anomaly-agent.

Four classes cover the complete cloud workflow:

* :class:`S3Manager`            — upload reports / charts, generate pre-signed URLs
* :class:`DynamoDBManager`      — persist & query anomaly records
* :class:`SNSNotifier`          — publish high-severity alert notifications
* :class:`EventBridgeScheduler` — create / manage the market-hours scan schedule

Design principles
~~~~~~~~~~~~~~~~~
* **No credentials in code** — all secrets loaded via :func:`~src.config.get_settings`.
* **Explicit boto3 sessions** — each class creates its own ``boto3.Session`` so
  region and credentials are never accidentally shared across classes.
* **Graceful degradation** — every public method catches ``ClientError`` and
  re-raises with a contextual message, making failures easy to diagnose.
* **DynamoDB type safety** — ``float`` values are stored as ``Decimal`` and
  converted back on read, as required by the boto3 DynamoDB resource API.

Typical usage
~~~~~~~~~~~~~
.. code-block:: python

    from src.aws import S3Manager, DynamoDBManager, SNSNotifier
    from src.config import get_settings

    cfg = get_settings()

    s3  = S3Manager()
    ddb = DynamoDBManager()
    sns = SNSNotifier()

    key, url = s3.upload_report(report_md, ticker="AAPL", date="2024-03-15",
                                anomaly_type="zscore")
    ddb.put_anomaly(anomaly, report_s3_url=url, investigated=True)
    if anomaly.severity_score >= cfg.severity_alert_threshold:
        sns.notify_anomaly(anomaly, report_url=url)
"""

from __future__ import annotations

import io
import json
import logging
import time
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import boto3
import botocore.exceptions

from src.config import get_settings
from src.models import Anomaly

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SEVEN_DAYS_SECONDS: int = 604_800
"""Default pre-signed URL expiry: 7 days in seconds."""

_SCHEDULE_EXPRESSION: str = "cron(0/15 14-21 ? * MON-FRI *)"
"""EventBridge cron that fires every 15 min, Mon–Fri 14:00–21:45 UTC.
The Lambda itself enforces the precise 14:30–21:00 market-hours window."""

_SCHEDULE_DESCRIPTION: str = (
    "Triggers market-anomaly-agent scan every 15 minutes on weekdays "
    "between 14:00–21:45 UTC. The Lambda handler enforces the exact "
    "14:30–21:00 market-hours guard."
)

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _make_session(cfg=None) -> boto3.Session:
    """Build a ``boto3.Session`` from config or the default credential chain.

    Parameters
    ----------
    cfg:
        :class:`~src.config.Settings` instance.  If ``None`` the singleton
        is fetched via :func:`~src.config.get_settings`.

    Returns
    -------
    boto3.Session
    """
    if cfg is None:
        cfg = get_settings()
    kwargs: Dict[str, str] = {"region_name": cfg.aws_region}
    if cfg.aws_credentials_explicit:
        kwargs["aws_access_key_id"]     = cfg.aws_access_key_id
        kwargs["aws_secret_access_key"] = cfg.aws_secret_access_key
    return boto3.Session(**kwargs)


def _to_decimal(value: Any) -> Any:
    """Recursively convert ``float`` → ``Decimal`` for DynamoDB storage.

    DynamoDB's boto3 resource layer rejects Python ``float``; ``Decimal``
    is the required type for numeric attributes.

    Parameters
    ----------
    value:
        Any Python value (scalar, dict, or list).

    Returns
    -------
    The same structure with floats replaced by ``Decimal``.
    """
    if isinstance(value, float):
        # Use string conversion to preserve exact representation
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_decimal(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_decimal(v) for v in value]
    return value


def _from_decimal(value: Any) -> Any:
    """Recursively convert ``Decimal`` → ``float`` for Python consumption.

    Parameters
    ----------
    value:
        Any value returned from a DynamoDB ``get_item`` / ``query`` call.

    Returns
    -------
    The same structure with ``Decimal`` values replaced by ``float``.
    """
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: _from_decimal(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_decimal(v) for v in value]
    return value


def _ts_str(dt: datetime) -> str:
    """Return a sortable ISO-8601 UTC timestamp string (no timezone suffix).

    DynamoDB sort keys are lexicographic; ISO-8601 format with zero-padded
    fields sorts correctly without any special handling.

    Examples
    --------
    >>> _ts_str(datetime(2024, 3, 15, 14, 30, 0))
    '2024-03-15T14:30:00'
    """
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------
# S3Manager
# ---------------------------------------------------------------------------


class S3Manager:
    """Upload anomaly investigation reports and charts to S3; generate
    pre-signed download URLs.

    Storage layout
    ~~~~~~~~~~~~~~
    .. code-block:: text

        s3://{bucket}/
          reports/
            {TICKER}/
              {YYYY-MM-DD}/
                {anomaly_type}.md       ← markdown investigation report
          charts/
            {TICKER}/
              {YYYY-MM-DD}/
                {filename}.png          ← any PNG charts

    Parameters
    ----------
    bucket_name:
        Override the S3 bucket name.  Defaults to ``cfg.s3_bucket_name``.
    session:
        Pre-built ``boto3.Session``.  If ``None`` one is created from config.
    """

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        session: Optional[boto3.Session] = None,
    ) -> None:
        cfg = get_settings()
        self._bucket   = bucket_name or cfg.s3_bucket_name
        self._expiry   = cfg.s3_presigned_url_expiry
        self._session  = session or _make_session(cfg)
        self._s3       = self._session.client("s3")
        logger.debug("S3Manager initialised — bucket=%s", self._bucket)

    # ── Key builders ─────────────────────────────────────────────────────────

    def report_key(self, ticker: str, date: str, anomaly_type: str) -> str:
        """Return the S3 object key for a markdown report.

        Parameters
        ----------
        ticker:
            Ticker symbol, e.g. ``"AAPL"``.
        date:
            Date string in ``YYYY-MM-DD`` format.
        anomaly_type:
            One of ``"zscore"``, ``"cusum"``, or ``"isolation_forest"``.

        Returns
        -------
        str
            S3 key, e.g. ``"reports/AAPL/2024-03-15/zscore.md"``.
        """
        return f"reports/{ticker.upper()}/{date}/{anomaly_type}.md"

    def chart_key(self, ticker: str, date: str, filename: str) -> str:
        """Return the S3 object key for a chart PNG.

        Parameters
        ----------
        filename:
            PNG filename (basename only), e.g. ``"zscore_chart.png"``.

        Returns
        -------
        str
            S3 key, e.g. ``"charts/AAPL/2024-03-15/zscore_chart.png"``.
        """
        return f"charts/{ticker.upper()}/{date}/{filename}"

    # ── Uploads ──────────────────────────────────────────────────────────────

    def upload_report(
        self,
        report_md: str,
        ticker: str,
        date: str,
        anomaly_type: str,
    ) -> Tuple[str, str]:
        """Upload a markdown investigation report to S3.

        Parameters
        ----------
        report_md:
            Full markdown content of the investigation report.
        ticker:
            Ticker symbol.
        date:
            Date string ``YYYY-MM-DD``.
        anomaly_type:
            Detection method string.

        Returns
        -------
        tuple[str, str]
            ``(s3_key, presigned_url)`` — the S3 object key and a 7-day
            pre-signed download URL.

        Raises
        ------
        botocore.exceptions.ClientError
            On any S3 API failure.
        """
        key = self.report_key(ticker, date, anomaly_type)
        try:
            self._s3.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=report_md.encode("utf-8"),
                ContentType="text/markdown; charset=utf-8",
                Metadata={
                    "ticker":       ticker.upper(),
                    "date":         date,
                    "anomaly_type": anomaly_type,
                    "uploaded_at":  datetime.now(timezone.utc).isoformat(),
                },
            )
            url = self.generate_presigned_url(key)
            logger.info("Uploaded report → s3://%s/%s", self._bucket, key)
            return key, url
        except botocore.exceptions.ClientError as exc:
            logger.error("S3 upload_report failed for %s: %s", key, exc)
            raise

    def upload_chart(
        self,
        chart_path: Path,
        ticker: str,
        date: str,
    ) -> Tuple[str, str]:
        """Upload a PNG chart file to S3.

        Parameters
        ----------
        chart_path:
            Local ``Path`` to the PNG file.
        ticker:
            Ticker symbol.
        date:
            Date string ``YYYY-MM-DD``.

        Returns
        -------
        tuple[str, str]
            ``(s3_key, presigned_url)``.

        Raises
        ------
        FileNotFoundError
            If ``chart_path`` does not exist.
        botocore.exceptions.ClientError
            On any S3 API failure.
        """
        if not chart_path.exists():
            raise FileNotFoundError(f"Chart file not found: {chart_path}")

        key = self.chart_key(ticker, date, chart_path.name)
        try:
            with chart_path.open("rb") as fh:
                self._s3.put_object(
                    Bucket=self._bucket,
                    Key=key,
                    Body=fh,
                    ContentType="image/png",
                    Metadata={
                        "ticker":      ticker.upper(),
                        "date":        date,
                        "source_file": chart_path.name,
                    },
                )
            url = self.generate_presigned_url(key)
            logger.info("Uploaded chart → s3://%s/%s", self._bucket, key)
            return key, url
        except botocore.exceptions.ClientError as exc:
            logger.error("S3 upload_chart failed for %s: %s", key, exc)
            raise

    # ── Pre-signed URLs ───────────────────────────────────────────────────────

    def generate_presigned_url(
        self,
        s3_key: str,
        expiry_seconds: Optional[int] = None,
    ) -> str:
        """Generate a pre-signed ``GET`` URL for an S3 object.

        Parameters
        ----------
        s3_key:
            S3 object key (relative to the configured bucket).
        expiry_seconds:
            URL validity in seconds.  Defaults to ``cfg.s3_presigned_url_expiry``
            (7 days).  AWS maximum for IAM-user credentials is 604 800 s.

        Returns
        -------
        str
            HTTPS pre-signed URL.

        Raises
        ------
        botocore.exceptions.ClientError
            If the object does not exist or permissions are insufficient.
        """
        expiry = expiry_seconds or self._expiry
        try:
            url: str = self._s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": s3_key},
                ExpiresIn=expiry,
            )
            logger.debug("Pre-signed URL generated for %s (expires %ds)", s3_key, expiry)
            return url
        except botocore.exceptions.ClientError as exc:
            logger.error("generate_presigned_url failed for %s: %s", s3_key, exc)
            raise

    def object_exists(self, s3_key: str) -> bool:
        """Return ``True`` if the S3 object exists in the configured bucket."""
        try:
            self._s3.head_object(Bucket=self._bucket, Key=s3_key)
            return True
        except botocore.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] == "404":
                return False
            raise

    def delete_object(self, s3_key: str) -> None:
        """Delete a single object from the bucket.

        Parameters
        ----------
        s3_key:
            Object key to delete.
        """
        try:
            self._s3.delete_object(Bucket=self._bucket, Key=s3_key)
            logger.info("Deleted s3://%s/%s", self._bucket, s3_key)
        except botocore.exceptions.ClientError as exc:
            logger.error("S3 delete_object failed for %s: %s", s3_key, exc)
            raise


# ---------------------------------------------------------------------------
# DynamoDBManager
# ---------------------------------------------------------------------------


class DynamoDBManager:
    """Store and query anomaly records in DynamoDB.

    Table schema
    ~~~~~~~~~~~~
    +-----------------------+--------+--------------------------------------+
    | Attribute             | Type   | Role                                 |
    +=======================+========+======================================+
    | ``ticker``            | String | Partition key                        |
    +-----------------------+--------+--------------------------------------+
    | ``timestamp``         | String | Sort key (ISO-8601, UTC, sortable)   |
    +-----------------------+--------+--------------------------------------+
    | ``anomaly_type``      | String | ``"zscore"`` / ``"cusum"`` / ``"isolation_forest"`` |
    +-----------------------+--------+--------------------------------------+
    | ``severity_score``    | Number | Detector score 0–10                  |
    +-----------------------+--------+--------------------------------------+
    | ``severity_label``    | String | ``"LOW"`` / ``"MEDIUM"`` / … / ``"CRITICAL"`` |
    +-----------------------+--------+--------------------------------------+
    | ``price_move_pct``    | Number | Signed % price change                |
    +-----------------------+--------+--------------------------------------+
    | ``volume_ratio``      | Number | Volume / rolling average             |
    +-----------------------+--------+--------------------------------------+
    | ``signal_values``     | Map    | RSI, momentum, volatility, …         |
    +-----------------------+--------+--------------------------------------+
    | ``report_s3_key``     | String | S3 object key of the report          |
    +-----------------------+--------+--------------------------------------+
    | ``report_s3_url``     | String | 7-day pre-signed URL                 |
    +-----------------------+--------+--------------------------------------+
    | ``investigated``      | Bool   | True once agent investigation runs   |
    +-----------------------+--------+--------------------------------------+
    | ``created_at``        | String | ISO-8601 insertion timestamp (UTC)   |
    +-----------------------+--------+--------------------------------------+

    Parameters
    ----------
    table_name:
        Override the DynamoDB table name.  Defaults to ``cfg.dynamodb_table_name``.
    session:
        Pre-built ``boto3.Session``.  If ``None`` one is created from config.
    """

    def __init__(
        self,
        table_name: Optional[str] = None,
        session: Optional[boto3.Session] = None,
    ) -> None:
        cfg = get_settings()
        self._table_name = table_name or cfg.dynamodb_table_name
        self._session    = session or _make_session(cfg)
        _ddb             = self._session.resource("dynamodb")
        self._table      = _ddb.Table(self._table_name)
        logger.debug("DynamoDBManager initialised — table=%s", self._table_name)

    # ── Write ─────────────────────────────────────────────────────────────────

    def put_anomaly(
        self,
        anomaly: Anomaly,
        report_s3_key: str = "",
        report_s3_url: str = "",
        investigated: bool = False,
    ) -> None:
        """Write (or overwrite) an anomaly record.

        All ``float`` fields are converted to ``Decimal`` automatically so
        DynamoDB accepts them without ``TypeError``.

        Parameters
        ----------
        anomaly:
            The :class:`~src.models.Anomaly` produced by the detector.
        report_s3_key:
            S3 object key of the markdown report (empty until uploaded).
        report_s3_url:
            Pre-signed URL for the report (empty until uploaded).
        investigated:
            ``True`` once the LangGraph agent has produced a report.

        Raises
        ------
        botocore.exceptions.ClientError
            On DynamoDB write failures.
        """
        item: Dict[str, Any] = {
            "ticker":          anomaly.ticker.upper(),
            "timestamp":       _ts_str(anomaly.timestamp),
            "anomaly_type":    anomaly.anomaly_type,
            "severity_score":  _to_decimal(anomaly.severity_score),
            "severity_label":  anomaly.severity_label(),
            "price_move_pct":  _to_decimal(anomaly.price_move_pct),
            "volume_ratio":    _to_decimal(anomaly.volume_ratio),
            "signal_values":   _to_decimal(anomaly.signal_values),
            "report_s3_key":   report_s3_key,
            "report_s3_url":   report_s3_url,
            "investigated":    investigated,
            "created_at":      datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        try:
            self._table.put_item(Item=item)
            logger.info(
                "DynamoDB put_anomaly — %s @ %s [%s]",
                anomaly.ticker, _ts_str(anomaly.timestamp), anomaly.anomaly_type,
            )
        except botocore.exceptions.ClientError as exc:
            logger.error("DynamoDB put_anomaly failed: %s", exc)
            raise

    def mark_investigated(
        self,
        ticker: str,
        timestamp: str,
        report_s3_key: str = "",
        report_s3_url: str = "",
    ) -> None:
        """Update the ``investigated`` flag (and optionally the report URL)
        for an existing record.

        Parameters
        ----------
        ticker:
            Partition key.
        timestamp:
            Sort key in ISO-8601 format (``"YYYY-MM-DDTHH:MM:SS"``).
        report_s3_key:
            S3 key of the investigation report (optional update).
        report_s3_url:
            Pre-signed URL of the report (optional update).

        Raises
        ------
        botocore.exceptions.ClientError
            On DynamoDB update failures.
        """
        update_expr = "SET investigated = :inv, updated_at = :ua"
        expr_vals: Dict[str, Any] = {
            ":inv": True,
            ":ua":  datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if report_s3_key:
            update_expr += ", report_s3_key = :rk"
            expr_vals[":rk"] = report_s3_key
        if report_s3_url:
            update_expr += ", report_s3_url = :ru"
            expr_vals[":ru"] = report_s3_url

        try:
            self._table.update_item(
                Key={"ticker": ticker.upper(), "timestamp": timestamp},
                UpdateExpression=update_expr,
                ExpressionAttributeValues=expr_vals,
            )
            logger.info("Marked investigated: %s @ %s", ticker, timestamp)
        except botocore.exceptions.ClientError as exc:
            logger.error("DynamoDB mark_investigated failed: %s", exc)
            raise

    # ── Read ──────────────────────────────────────────────────────────────────

    def query_ticker(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str]   = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Query all anomaly records for a ticker, optionally within a date range.

        Parameters
        ----------
        ticker:
            Partition key (case-insensitive).
        start_date:
            Inclusive lower bound in ``YYYY-MM-DD`` or ``YYYY-MM-DDTHH:MM:SS``
            format.  Omit to start from the beginning of recorded history.
        end_date:
            Inclusive upper bound in the same format.  Omit for no upper bound.
        limit:
            Maximum number of records to return (DynamoDB ``Limit``).

        Returns
        -------
        list[dict]
            List of anomaly records as plain Python dicts (``Decimal`` values
            converted to ``float``).

        Raises
        ------
        botocore.exceptions.ClientError
            On DynamoDB query failures.
        """
        from boto3.dynamodb.conditions import Key as DKey  # local import avoids top-level dep

        key_cond = DKey("ticker").eq(ticker.upper())

        if start_date and end_date:
            key_cond = key_cond & DKey("timestamp").between(start_date, end_date)
        elif start_date:
            key_cond = key_cond & DKey("timestamp").gte(start_date)
        elif end_date:
            key_cond = key_cond & DKey("timestamp").lte(end_date)

        try:
            resp = self._table.query(
                KeyConditionExpression=key_cond,
                Limit=limit,
                ScanIndexForward=False,   # newest first
            )
            items: List[Dict[str, Any]] = [_from_decimal(item) for item in resp.get("Items", [])]
            logger.debug(
                "DynamoDB query_ticker %s (%s–%s) → %d records",
                ticker, start_date, end_date, len(items),
            )
            return items
        except botocore.exceptions.ClientError as exc:
            logger.error("DynamoDB query_ticker failed for %s: %s", ticker, exc)
            raise

    def get_anomaly(self, ticker: str, timestamp: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single anomaly record by primary key.

        Parameters
        ----------
        ticker:
            Partition key.
        timestamp:
            Sort key in ``YYYY-MM-DDTHH:MM:SS`` format.

        Returns
        -------
        dict or None
            The anomaly record or ``None`` if not found.
        """
        try:
            resp = self._table.get_item(
                Key={"ticker": ticker.upper(), "timestamp": timestamp}
            )
            item = resp.get("Item")
            return _from_decimal(item) if item else None
        except botocore.exceptions.ClientError as exc:
            logger.error("DynamoDB get_anomaly failed: %s", exc)
            raise

    def scan_uninvestigated(
        self,
        min_severity: float = 0.0,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Return anomalies that have not yet been investigated by the agent.

        Uses a DynamoDB ``Scan`` with a filter expression — suitable for
        low-frequency maintenance tasks.  For high-throughput use cases
        add a GSI on ``investigated``.

        Parameters
        ----------
        min_severity:
            Only return records with ``severity_score >= min_severity``.
        limit:
            Max items to evaluate (not max returned — DynamoDB Scan semantics).

        Returns
        -------
        list[dict]
        """
        from boto3.dynamodb.conditions import Attr  # local import

        filt = Attr("investigated").eq(False)
        if min_severity > 0:
            filt = filt & Attr("severity_score").gte(_to_decimal(min_severity))

        try:
            resp = self._table.scan(FilterExpression=filt, Limit=limit)
            return [_from_decimal(item) for item in resp.get("Items", [])]
        except botocore.exceptions.ClientError as exc:
            logger.error("DynamoDB scan_uninvestigated failed: %s", exc)
            raise


# ---------------------------------------------------------------------------
# SNSNotifier
# ---------------------------------------------------------------------------


class SNSNotifier:
    """Publish anomaly alert notifications to an SNS topic.

    A notification is published when ``anomaly.severity_score`` is at or
    above ``cfg.severity_alert_threshold`` (default 7.0).

    Message format
    ~~~~~~~~~~~~~~
    The SNS message body is a JSON string containing all anomaly fields plus
    the report URL.  The subject line is a concise human-readable summary
    suitable for email delivery.

    Parameters
    ----------
    topic_arn:
        Override the SNS topic ARN.  Defaults to ``cfg.sns_topic_arn``.
    session:
        Pre-built ``boto3.Session``.
    """

    def __init__(
        self,
        topic_arn: Optional[str] = None,
        session: Optional[boto3.Session] = None,
    ) -> None:
        cfg = get_settings()
        self._topic_arn  = topic_arn or cfg.sns_topic_arn
        self._threshold  = cfg.severity_alert_threshold
        self._session    = session or _make_session(cfg)
        self._sns        = self._session.client("sns")
        logger.debug("SNSNotifier initialised — topic=%s", self._topic_arn)

    # ── Public API ────────────────────────────────────────────────────────────

    def notify_anomaly(
        self,
        anomaly: Anomaly,
        report_url: str = "",
        force: bool = False,
    ) -> Optional[str]:
        """Publish an anomaly alert to the configured SNS topic.

        The notification is suppressed (returns ``None``) if the severity
        score is below the configured threshold — unless ``force=True``.

        Parameters
        ----------
        anomaly:
            The :class:`~src.models.Anomaly` to notify about.
        report_url:
            Pre-signed S3 URL of the investigation report (may be empty if
            the report has not been generated yet).
        force:
            If ``True``, publish regardless of the severity threshold.

        Returns
        -------
        str or None
            SNS message ID string on success, or ``None`` if suppressed.

        Raises
        ------
        ValueError
            If the SNS topic ARN is not configured.
        botocore.exceptions.ClientError
            On SNS publish failures.
        """
        if not self._topic_arn:
            raise ValueError(
                "SNS topic ARN is not configured.  "
                "Set SNS_TOPIC_ARN in .env or run scripts/setup_aws.py first."
            )

        if not force and anomaly.severity_score < self._threshold:
            logger.debug(
                "SNS suppressed for %s (severity %.1f < threshold %.1f)",
                anomaly.ticker, anomaly.severity_score, self._threshold,
            )
            return None

        subject = self._format_subject(anomaly)
        message = self._format_message(anomaly, report_url)

        try:
            resp = self._sns.publish(
                TopicArn=self._topic_arn,
                Subject=subject,
                Message=message,
                MessageAttributes={
                    "ticker": {
                        "DataType":    "String",
                        "StringValue": anomaly.ticker.upper(),
                    },
                    "anomaly_type": {
                        "DataType":    "String",
                        "StringValue": anomaly.anomaly_type,
                    },
                    "severity_label": {
                        "DataType":    "String",
                        "StringValue": anomaly.severity_label(),
                    },
                },
            )
            msg_id: str = resp["MessageId"]
            logger.info(
                "SNS published — %s [%s] severity=%.1f msgId=%s",
                anomaly.ticker, anomaly.anomaly_type, anomaly.severity_score, msg_id,
            )
            return msg_id
        except botocore.exceptions.ClientError as exc:
            logger.error("SNS publish failed: %s", exc)
            raise

    # ── Formatting helpers ────────────────────────────────────────────────────

    @staticmethod
    def _format_subject(anomaly: Anomaly) -> str:
        """Return a concise SNS subject line (max 100 chars for email compat)."""
        label = anomaly.severity_label()
        emoji = {"CRITICAL": "🚨", "HIGH": "⚠️ ", "MEDIUM": "📊", "LOW": "ℹ️ "}.get(label, "")
        subject = (
            f"{emoji}{label} Anomaly: {anomaly.ticker} | "
            f"{anomaly.anomaly_type.replace('_', ' ').title()} | "
            f"Severity {anomaly.severity_score:.1f}/10"
        )
        return subject[:100]

    @staticmethod
    def _format_message(anomaly: Anomaly, report_url: str) -> str:
        """Return a structured JSON notification message body."""
        payload = {
            "alert_type":    "market_anomaly",
            "ticker":        anomaly.ticker.upper(),
            "timestamp":     _ts_str(anomaly.timestamp),
            "anomaly_type":  anomaly.anomaly_type,
            "severity_score": anomaly.severity_score,
            "severity_label": anomaly.severity_label(),
            "price_move_pct": round(anomaly.price_move_pct, 4),
            "volume_ratio":   round(anomaly.volume_ratio, 4),
            "signal_values":  anomaly.signal_values,
            "report_url":     report_url,
            "generated_at":   datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# EventBridgeScheduler
# ---------------------------------------------------------------------------


class EventBridgeScheduler:
    """Create and manage an EventBridge rule that triggers the anomaly scan
    every 15 minutes during equity market hours.

    Schedule
    ~~~~~~~~
    The EventBridge expression ``cron(0/15 14-21 ? * MON-FRI *)`` fires every
    15 minutes between 14:00 and 21:45 UTC on Monday–Friday.  The Lambda
    function itself enforces the precise 14:30–21:00 market-hours window by
    returning early if invoked outside that range.

    Parameters
    ----------
    session:
        Pre-built ``boto3.Session``.
    """

    def __init__(
        self,
        session: Optional[boto3.Session] = None,
    ) -> None:
        cfg = get_settings()
        self._cfg     = cfg
        self._session = session or _make_session(cfg)
        self._events  = self._session.client("events")
        self._lambda  = self._session.client("lambda")
        self._iam     = self._session.client("iam")
        logger.debug("EventBridgeScheduler initialised")

    # ── Rule lifecycle ────────────────────────────────────────────────────────

    def create_market_hours_rule(
        self,
        rule_name: Optional[str] = None,
        lambda_arn: Optional[str] = None,
        enabled: bool = True,
    ) -> Dict[str, str]:
        """Create (or update) the market-hours EventBridge schedule rule and
        attach the Lambda function as the sole target.

        Parameters
        ----------
        rule_name:
            EventBridge rule name.  Defaults to ``cfg.eventbridge_rule_name``.
        lambda_arn:
            ARN of the Lambda function to invoke.  Defaults to
            ``cfg.lambda_function_arn``.
        enabled:
            If ``False`` the rule is created in DISABLED state.

        Returns
        -------
        dict
            ``{"rule_arn": str, "rule_name": str, "lambda_arn": str}``

        Raises
        ------
        ValueError
            If ``lambda_arn`` is empty and not set in config.
        botocore.exceptions.ClientError
            On any EventBridge or Lambda API failure.
        """
        rule_name  = rule_name  or self._cfg.eventbridge_rule_name
        lambda_arn = lambda_arn or self._cfg.lambda_function_arn

        if not lambda_arn:
            raise ValueError(
                "lambda_arn must be provided or set via LAMBDA_FUNCTION_ARN in .env."
            )

        state = "ENABLED" if enabled else "DISABLED"

        # ── Create / update the rule ──────────────────────────────────────────
        try:
            rule_resp = self._events.put_rule(
                Name=rule_name,
                ScheduleExpression=_SCHEDULE_EXPRESSION,
                State=state,
                Description=_SCHEDULE_DESCRIPTION,
            )
            rule_arn: str = rule_resp["RuleArn"]
            logger.info("EventBridge rule created/updated: %s (%s)", rule_name, state)
        except botocore.exceptions.ClientError as exc:
            logger.error("put_rule failed for %s: %s", rule_name, exc)
            raise

        # ── Add Lambda target ─────────────────────────────────────────────────
        try:
            self._events.put_targets(
                Rule=rule_name,
                Targets=[
                    {
                        "Id":    "market-anomaly-scanner-target",
                        "Arn":   lambda_arn,
                        "Input": json.dumps(
                            {"source": "eventbridge", "action": "scan"},
                        ),
                    }
                ],
            )
            logger.info("EventBridge target set → %s", lambda_arn)
        except botocore.exceptions.ClientError as exc:
            logger.error("put_targets failed: %s", exc)
            raise

        # ── Grant EventBridge permission to invoke the Lambda ─────────────────
        self._add_lambda_permission(
            rule_name=rule_name,
            rule_arn=rule_arn,
            lambda_arn=lambda_arn,
        )

        return {
            "rule_arn":   rule_arn,
            "rule_name":  rule_name,
            "lambda_arn": lambda_arn,
        }

    def enable_rule(self, rule_name: Optional[str] = None) -> None:
        """Enable a previously disabled EventBridge rule.

        Parameters
        ----------
        rule_name:
            Defaults to ``cfg.eventbridge_rule_name``.
        """
        name = rule_name or self._cfg.eventbridge_rule_name
        try:
            self._events.enable_rule(Name=name)
            logger.info("EventBridge rule enabled: %s", name)
        except botocore.exceptions.ClientError as exc:
            logger.error("enable_rule failed for %s: %s", name, exc)
            raise

    def disable_rule(self, rule_name: Optional[str] = None) -> None:
        """Disable the EventBridge rule (stops triggering the Lambda).

        Parameters
        ----------
        rule_name:
            Defaults to ``cfg.eventbridge_rule_name``.
        """
        name = rule_name or self._cfg.eventbridge_rule_name
        try:
            self._events.disable_rule(Name=name)
            logger.info("EventBridge rule disabled: %s", name)
        except botocore.exceptions.ClientError as exc:
            logger.error("disable_rule failed for %s: %s", name, exc)
            raise

    def delete_rule(self, rule_name: Optional[str] = None) -> None:
        """Remove all targets and delete the EventBridge rule.

        Parameters
        ----------
        rule_name:
            Defaults to ``cfg.eventbridge_rule_name``.
        """
        name = rule_name or self._cfg.eventbridge_rule_name
        try:
            # Must remove targets before deleting the rule
            targets = self._events.list_targets_by_rule(Rule=name).get("Targets", [])
            if targets:
                ids = [t["Id"] for t in targets]
                self._events.remove_targets(Rule=name, Ids=ids)
                logger.info("Removed %d target(s) from rule %s", len(ids), name)

            self._events.delete_rule(Name=name)
            logger.info("Deleted EventBridge rule: %s", name)
        except botocore.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] == "ResourceNotFoundException":
                logger.warning("Rule %s not found — nothing to delete", name)
            else:
                logger.error("delete_rule failed for %s: %s", name, exc)
                raise

    def describe_rule(self, rule_name: Optional[str] = None) -> Dict[str, Any]:
        """Return the EventBridge rule metadata dict.

        Returns
        -------
        dict
            Raw ``describe_rule`` response (empty dict if not found).
        """
        name = rule_name or self._cfg.eventbridge_rule_name
        try:
            return self._events.describe_rule(Name=name)
        except botocore.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] == "ResourceNotFoundException":
                return {}
            raise

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _add_lambda_permission(
        self,
        rule_name: str,
        rule_arn:  str,
        lambda_arn: str,
    ) -> None:
        """Add ``lambda:InvokeFunction`` permission for EventBridge.

        If the permission statement already exists (idempotent re-run), the
        existing statement is left in place and the error is silently swallowed.
        """
        function_name = lambda_arn.split(":")[-1]
        statement_id  = f"EventBridge-{rule_name}"
        try:
            self._lambda.add_permission(
                FunctionName=function_name,
                StatementId=statement_id,
                Action="lambda:InvokeFunction",
                Principal="events.amazonaws.com",
                SourceArn=rule_arn,
            )
            logger.info("Lambda invoke permission granted for EventBridge rule %s", rule_name)
        except botocore.exceptions.ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code == "ResourceConflictException":
                logger.debug("Lambda permission already exists for %s — skipping", statement_id)
            else:
                logger.error("add_permission failed: %s", exc)
                raise


# ---------------------------------------------------------------------------
# Convenience: full anomaly persistence pipeline
# ---------------------------------------------------------------------------


def persist_anomaly(
    anomaly: Anomaly,
    report_md: str = "",
    chart_paths: Optional[List[Path]] = None,
    notify: bool = True,
) -> Dict[str, Any]:
    """Upload report + charts to S3, persist to DynamoDB, optionally notify SNS.

    This is a convenience wrapper that orchestrates all three AWS managers
    in the correct order so call-sites (Lambda handler, CLI) stay concise.

    Parameters
    ----------
    anomaly:
        The detected anomaly to persist.
    report_md:
        Markdown investigation report (empty string if not yet generated).
    chart_paths:
        List of local PNG file paths to upload.
    notify:
        Whether to publish to SNS if severity meets the threshold.

    Returns
    -------
    dict
        ``{"s3_key": str, "s3_url": str, "sns_message_id": str | None}``
    """
    cfg        = get_settings()
    s3         = S3Manager()
    ddb        = DynamoDBManager()
    date_str   = anomaly.timestamp.strftime("%Y-%m-%d")
    s3_key     = ""
    s3_url     = ""
    sns_msg_id = None

    # ── Upload report ──────────────────────────────────────────────────────────
    if report_md:
        try:
            s3_key, s3_url = s3.upload_report(
                report_md, anomaly.ticker, date_str, anomaly.anomaly_type
            )
        except Exception as exc:
            logger.error("persist_anomaly: S3 report upload failed: %s", exc)

    # ── Upload charts ──────────────────────────────────────────────────────────
    for chart_path in (chart_paths or []):
        try:
            s3.upload_chart(chart_path, anomaly.ticker, date_str)
        except Exception as exc:
            logger.error("persist_anomaly: S3 chart upload failed for %s: %s", chart_path, exc)

    # ── Write DynamoDB record ──────────────────────────────────────────────────
    try:
        ddb.put_anomaly(
            anomaly,
            report_s3_key=s3_key,
            report_s3_url=s3_url,
            investigated=bool(report_md),
        )
    except Exception as exc:
        logger.error("persist_anomaly: DynamoDB write failed: %s", exc)

    # ── SNS notification ───────────────────────────────────────────────────────
    if notify and cfg.sns_configured:
        try:
            notifier  = SNSNotifier()
            sns_msg_id = notifier.notify_anomaly(anomaly, report_url=s3_url)
        except Exception as exc:
            logger.error("persist_anomaly: SNS notify failed: %s", exc)

    return {"s3_key": s3_key, "s3_url": s3_url, "sns_message_id": sns_msg_id}
