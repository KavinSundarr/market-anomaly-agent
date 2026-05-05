"""
tests/test_aws.py
-----------------
Unit tests for AWS integration classes in src/aws.py.
All AWS calls are intercepted by moto so no real credentials are needed.

src/aws.py uses a class-based API:
  - S3Manager         — upload_report(), generate_presigned_url(), object_exists()
  - DynamoDBManager   — put_anomaly(), mark_investigated(), query_ticker(), scan_uninvestigated()
  - SNSNotifier       — notify_anomaly()
  - persist_anomaly() — convenience wrapper that orchestrates all three
"""

from __future__ import annotations

import io
import json
import os
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

import pytest


# ---------------------------------------------------------------------------
# S3Manager tests
# ---------------------------------------------------------------------------

class TestS3Manager:
    def test_upload_report_returns_key_and_url(self, mock_all_aws):
        """upload_report must return a (key, presigned_url) tuple."""
        from src.aws import S3Manager

        s3 = S3Manager(bucket_name=os.environ["S3_BUCKET_NAME"])
        key, url = s3.upload_report(
            report_md="# Investigation Report\n\nAAPL had a 5σ spike.",
            ticker="AAPL",
            date="2024-03-15",
            anomaly_type="zscore",
        )
        assert isinstance(key, str) and len(key) > 0
        assert isinstance(url, str) and len(url) > 0

    def test_upload_report_key_format(self, mock_all_aws):
        """S3 key must follow the reports/{TICKER}/{date}/{type}.md pattern."""
        from src.aws import S3Manager

        s3 = S3Manager(bucket_name=os.environ["S3_BUCKET_NAME"])
        key, _ = s3.upload_report(
            report_md="# Test Report",
            ticker="MSFT",
            date="2024-03-15",
            anomaly_type="cusum",
        )
        assert key == "reports/MSFT/2024-03-15/cusum.md"

    def test_uploaded_object_exists_in_bucket(self, mock_all_aws):
        """After uploading, object_exists() must return True."""
        from src.aws import S3Manager

        s3 = S3Manager(bucket_name=os.environ["S3_BUCKET_NAME"])
        key, _ = s3.upload_report(
            report_md="# Test",
            ticker="TSLA",
            date="2024-01-10",
            anomaly_type="zscore",
        )
        assert s3.object_exists(key)

    def test_presigned_url_is_non_empty_string(self, mock_all_aws):
        """generate_presigned_url must return a non-empty string."""
        from src.aws import S3Manager
        import boto3

        # Put an object so we can generate a URL for it
        s3_client = boto3.client("s3", region_name="us-east-1")
        s3_client.put_object(
            Bucket=os.environ["S3_BUCKET_NAME"],
            Key="reports/AAPL/2024-01-01/zscore.md",
            Body=b"test",
        )

        s3 = S3Manager(bucket_name=os.environ["S3_BUCKET_NAME"])
        url = s3.generate_presigned_url("reports/AAPL/2024-01-01/zscore.md")
        assert isinstance(url, str)
        assert len(url) > 10

    def test_nonexistent_object_returns_false(self, mock_all_aws):
        """object_exists() must return False for a key that was never uploaded."""
        from src.aws import S3Manager

        s3 = S3Manager(bucket_name=os.environ["S3_BUCKET_NAME"])
        assert s3.object_exists("reports/FAKE/9999-99-99/zscore.md") is False


# ---------------------------------------------------------------------------
# DynamoDBManager tests
# ---------------------------------------------------------------------------

class TestDynamoDBManager:
    def test_put_anomaly_writes_item(self, mock_all_aws, sample_anomaly):
        """put_anomaly must write one item to DynamoDB."""
        from src.aws import DynamoDBManager
        import boto3

        ddb = DynamoDBManager(table_name=os.environ["DYNAMODB_TABLE_NAME"])
        ddb.put_anomaly(
            anomaly=sample_anomaly,
            report_s3_url="https://s3.amazonaws.com/test-bucket/report.md",
        )

        resource = boto3.resource("dynamodb", region_name="us-east-1")
        table = resource.Table(os.environ["DYNAMODB_TABLE_NAME"])
        resp = table.scan()
        assert resp["Count"] >= 1

    def test_put_anomaly_ticker_matches(self, mock_all_aws, sample_anomaly):
        """DynamoDB record ticker must match the anomaly's ticker."""
        from src.aws import DynamoDBManager
        import boto3

        ddb = DynamoDBManager(table_name=os.environ["DYNAMODB_TABLE_NAME"])
        ddb.put_anomaly(anomaly=sample_anomaly, report_s3_url="https://example.com")

        resource = boto3.resource("dynamodb", region_name="us-east-1")
        table = resource.Table(os.environ["DYNAMODB_TABLE_NAME"])
        resp = table.scan()
        tickers = [item["ticker"] for item in resp["Items"]]
        assert "AAPL" in tickers

    def test_query_ticker_returns_saved_records(self, mock_all_aws, sample_anomaly):
        """query_ticker must return the record we just wrote."""
        from src.aws import DynamoDBManager

        ddb = DynamoDBManager(table_name=os.environ["DYNAMODB_TABLE_NAME"])
        ddb.put_anomaly(anomaly=sample_anomaly, report_s3_url="https://example.com/r")

        records = ddb.query_ticker("AAPL", limit=50)
        assert len(records) >= 1
        assert records[0]["ticker"] == "AAPL"

    def test_multiple_tickers_coexist(self, mock_all_aws):
        """Multiple tickers can be written and queried independently."""
        from src.aws import DynamoDBManager
        from src.models import Anomaly

        ddb = DynamoDBManager(table_name=os.environ["DYNAMODB_TABLE_NAME"])
        for ticker in ["AAPL", "MSFT", "GOOGL"]:
            a = Anomaly(
                ticker=ticker,
                timestamp=datetime(2024, 3, 15, tzinfo=timezone.utc),
                anomaly_type="zscore",
                severity_score=5.0,
                price_move_pct=2.5,
                volume_ratio=1.5,
            )
            ddb.put_anomaly(anomaly=a, report_s3_url=f"https://example.com/{ticker}")

        for ticker in ["AAPL", "MSFT", "GOOGL"]:
            records = ddb.query_ticker(ticker)
            assert len(records) >= 1

    def test_mark_investigated_updates_flag(self, mock_all_aws, sample_anomaly):
        """mark_investigated must set investigated=True on the existing record."""
        from src.aws import DynamoDBManager
        from src.models import Anomaly
        import boto3

        ddb = DynamoDBManager(table_name=os.environ["DYNAMODB_TABLE_NAME"])
        ddb.put_anomaly(anomaly=sample_anomaly, investigated=False)

        ts_str = sample_anomaly.timestamp.strftime("%Y-%m-%dT%H:%M:%S")
        ddb.mark_investigated(
            ticker=sample_anomaly.ticker,
            timestamp=ts_str,
            report_s3_url="https://example.com/report",
        )

        resource = boto3.resource("dynamodb", region_name="us-east-1")
        table = resource.Table(os.environ["DYNAMODB_TABLE_NAME"])
        resp = table.scan()
        items = resp["Items"]
        assert any(item.get("investigated") is True for item in items)

    def test_scan_uninvestigated_returns_pending(self, mock_all_aws, sample_anomaly):
        """scan_uninvestigated must return anomalies where investigated=False."""
        from src.aws import DynamoDBManager

        ddb = DynamoDBManager(table_name=os.environ["DYNAMODB_TABLE_NAME"])
        ddb.put_anomaly(anomaly=sample_anomaly, investigated=False)

        pending = ddb.scan_uninvestigated(min_severity=0.0)
        assert len(pending) >= 1
        assert all(not item.get("investigated") for item in pending)


# ---------------------------------------------------------------------------
# SNSNotifier tests
# ---------------------------------------------------------------------------

class TestSNSNotifier:
    def test_notify_anomaly_publishes_to_topic(self, mock_all_aws, sample_anomaly):
        """notify_anomaly must publish when severity >= threshold."""
        from src.aws import SNSNotifier

        # Force the anomaly severity above threshold
        sample_anomaly.severity_score = 8.0
        notifier = SNSNotifier(topic_arn=mock_all_aws["topic_arn"])
        msg_id = notifier.notify_anomaly(sample_anomaly, report_url="https://example.com")
        assert msg_id is not None

    def test_notify_suppressed_below_threshold(self, mock_all_aws, sample_anomaly):
        """notify_anomaly must return None when severity < threshold."""
        from src.aws import SNSNotifier

        sample_anomaly.severity_score = 2.0  # well below 7.0 threshold
        notifier = SNSNotifier(topic_arn=mock_all_aws["topic_arn"])
        result = notifier.notify_anomaly(sample_anomaly)
        assert result is None

    def test_notify_force_bypasses_threshold(self, mock_all_aws, sample_anomaly):
        """notify_anomaly with force=True must publish even below threshold."""
        from src.aws import SNSNotifier

        sample_anomaly.severity_score = 1.0
        notifier = SNSNotifier(topic_arn=mock_all_aws["topic_arn"])
        msg_id = notifier.notify_anomaly(sample_anomaly, force=True)
        assert msg_id is not None

    def test_no_topic_arn_raises(self, mock_all_aws, sample_anomaly):
        """Calling notify_anomaly without a topic ARN must raise ValueError."""
        from src.aws import SNSNotifier

        sample_anomaly.severity_score = 9.0
        notifier = SNSNotifier(topic_arn="")
        with pytest.raises(ValueError, match="SNS topic ARN"):
            notifier.notify_anomaly(sample_anomaly, force=True)


# ---------------------------------------------------------------------------
# persist_anomaly convenience wrapper
# ---------------------------------------------------------------------------

class TestPersistAnomaly:
    def test_persist_uploads_and_saves(self, mock_all_aws, sample_anomaly):
        """persist_anomaly must return a dict with s3_key and s3_url."""
        from src.aws import persist_anomaly

        result = persist_anomaly(
            anomaly=sample_anomaly,
            report_md="# Test Report",
            notify=False,
        )
        assert "s3_key" in result
        assert "s3_url" in result
        assert isinstance(result["s3_key"], str)
        assert len(result["s3_key"]) > 0


# ---------------------------------------------------------------------------
# Lambda handler tests
# ---------------------------------------------------------------------------

class TestLambdaHandler:
    def test_health_check_event_returns_healthy(self):
        """action=health_check must return status='healthy' instantly."""
        from src.lambda_handler import handler

        event = {"action": "health_check"}
        context = MagicMock()
        context.aws_request_id = "test-request-id"

        result = handler(event, context)
        assert result["statusCode"] == 200
        body = json.loads(result["body"])
        assert body.get("status") == "healthy"

    def test_health_check_returns_fast(self):
        """Health check should complete in under 1 second."""
        import time
        from src.lambda_handler import handler

        event = {"action": "health_check"}
        context = MagicMock()
        context.aws_request_id = "test-request-id"

        start = time.perf_counter()
        handler(event, context)
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0

    def test_health_check_body_has_timestamp(self):
        """Health check response body must include a timestamp field."""
        from src.lambda_handler import handler

        event = {"action": "health_check"}
        context = MagicMock()
        context.aws_request_id = "test-id"

        result = handler(event, context)
        body = json.loads(result["body"])
        assert "timestamp" in body

    def test_market_hours_guard_skips_outside_hours(self):
        """Handler must return status=skipped when outside market hours and force=False."""
        from src.lambda_handler import handler

        # Patch _within_market_hours to simulate being outside market hours
        with patch("src.lambda_handler._within_market_hours", return_value=False):
            event = {"action": "scan", "force": False}
            context = MagicMock()
            context.aws_request_id = "test-id"
            result = handler(event, context)

        assert result["statusCode"] == 200
        body = json.loads(result["body"])
        assert body.get("status") == "skipped"

    def test_force_flag_bypasses_market_hours(self):
        """force=True must bypass the market-hours guard and attempt the scan."""
        from src.lambda_handler import handler

        # With force=True it will try to download DuckDB from S3 — mock that out
        with patch("src.lambda_handler._download_duckdb") as mock_dl, \
             patch("src.lambda_handler._run_scan") as mock_scan, \
             patch("src.lambda_handler._cleanup_duckdb"):
            mock_scan.return_value = {
                "scanned_tickers": 2,
                "anomalies_found": 1,
                "investigations_triggered": 0,
                "tickers_failed": [],
                "duration_seconds": 0.5,
            }
            event = {"action": "scan", "force": True}
            context = MagicMock()
            context.aws_request_id = "test-id"
            result = handler(event, context)

        assert result["statusCode"] == 200
        body = json.loads(result["body"])
        assert body.get("status") == "success"
