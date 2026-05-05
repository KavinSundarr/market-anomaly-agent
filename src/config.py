"""
config.py
---------
Centralised configuration for the market-anomaly-agent.

All secrets and runtime paths are loaded from a ``.env`` file (or real
environment variables) via ``pydantic-settings``.  **No keys are ever
hardcoded** in the source code.

Environment variables — AI / Data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``ANTHROPIC_API_KEY``
    Anthropic API key for the LangGraph investigation agent (Claude).
    Obtain at https://console.anthropic.com → API Keys.

``NEWS_API_KEY``
    NewsAPI.org key (free tier, 100 req/day) for the ``fetch_news`` tool.
    Register at https://newsapi.org/register.

``DUCKDB_PATH``
    Path to the DuckDB prices database produced by the alpha-pipeline.
    Leave blank to use the auto-resolved sibling-project default.

``CLAUDE_MODEL``
    Claude model string (default ``claude-sonnet-4-20250514``).

``MAX_AGENT_ITERATIONS``
    Max ReAct loop steps before the agent is forcibly stopped (default 20).

Environment variables — AWS core
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``AWS_ACCESS_KEY_ID``
    AWS access key ID.  Leave blank to use the default boto3 credential
    chain (environment → ``~/.aws/credentials`` → IAM instance role).

``AWS_SECRET_ACCESS_KEY``
    AWS secret access key paired with ``AWS_ACCESS_KEY_ID``.

``AWS_REGION``
    AWS region for all boto3 clients (default ``us-east-1``).

Environment variables — AWS resource names / ARNs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``S3_BUCKET_NAME``
    Name of the S3 bucket for report and chart storage
    (default ``market-anomaly-reports``).

``S3_PRESIGNED_URL_EXPIRY``
    Expiry in seconds for pre-signed S3 URLs (default 604800 = 7 days).

``DYNAMODB_TABLE_NAME``
    Name of the DynamoDB table for anomaly history
    (default ``anomaly-history``).

``SNS_TOPIC_NAME``
    Display name of the SNS topic (default ``anomaly-alerts``).
    Used only when creating the topic via ``setup_aws.py``.

``SNS_TOPIC_ARN``
    Full ARN of the SNS topic.  Populated automatically by ``setup_aws.py``.
    Required at runtime for the ``SNSNotifier``.

``SEVERITY_ALERT_THRESHOLD``
    Minimum severity score (0–10) that triggers an SNS notification
    (default 7.0).

``LAMBDA_FUNCTION_NAME``
    Name of the Lambda function stub (default ``market-anomaly-scanner``).

``LAMBDA_FUNCTION_ARN``
    Full ARN of the Lambda function.  Populated by ``setup_aws.py``.

``EVENTBRIDGE_RULE_NAME``
    Name of the EventBridge schedule rule
    (default ``market-anomaly-schedule``).

``LAMBDA_IAM_ROLE_NAME``
    Name of the IAM execution role created for the Lambda function
    (default ``market-anomaly-lambda-role``).

Usage
~~~~~
.. code-block:: python

    from src.config import get_settings

    cfg = get_settings()
    print(cfg.aws_region)
    print(cfg.s3_bucket_name)
    print(cfg.resolved_duckdb_path)
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_THIS_DIR: Path = Path(__file__).resolve().parent          # src/
_PROJECT_ROOT: Path = _THIS_DIR.parent                     # market-anomaly-agent/
_DEFAULT_DB: Path = (
    _PROJECT_ROOT.parent                                   # Quant/
    / "alpha-pipeline"
    / "alpha-pipeline"
    / "data"
    / "prices.duckdb"
)

# ---------------------------------------------------------------------------
# Lambda detection
# ---------------------------------------------------------------------------

IS_LAMBDA: bool = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
"""True when the code is executing inside an AWS Lambda function.

Detected by the presence of the ``AWS_LAMBDA_FUNCTION_NAME`` environment
variable, which Lambda sets automatically on every invocation.  Used
throughout the codebase to switch between local file paths and S3-sourced
paths without any manual configuration.
"""

# ---------------------------------------------------------------------------
# Placeholder sentinel — never treat this as a real key
# ---------------------------------------------------------------------------

_PLACEHOLDER = "paste_your_key_here"


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Application-wide settings loaded from ``.env`` or environment variables.

    All fields have sensible defaults so the application can import ``config``
    without crashing at module-load time.  Runtime errors only surface when a
    missing key is actually *used*.
    """

    # ══════════════════════════════════════════════════════════════════════════
    # AI / Data pipeline
    # ══════════════════════════════════════════════════════════════════════════

    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key for the Claude LangGraph agent.",
    )

    news_api_key: str = Field(
        default="",
        description="NewsAPI.org key used by the fetch_news tool.",
    )

    duckdb_path: str = Field(
        default="",
        description=(
            "Path to prices.duckdb.  Leave blank for the auto-resolved default "
            "(sibling alpha-pipeline project)."
        ),
    )

    claude_model: str = Field(
        default="claude-sonnet-4-5",
        description="Claude model string passed to ChatAnthropic.",
    )

    max_agent_iterations: int = Field(
        default=20,
        description="Max ReAct loop steps before the agent is forcibly stopped.",
        ge=4,
        le=100,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # AWS — credentials
    # ══════════════════════════════════════════════════════════════════════════

    aws_access_key_id: str = Field(
        default="",
        description=(
            "AWS access key ID.  Leave blank to use the boto3 default credential "
            "chain (environment → ~/.aws/credentials → IAM instance role)."
        ),
    )

    aws_secret_access_key: str = Field(
        default="",
        description="AWS secret access key paired with AWS_ACCESS_KEY_ID.",
    )

    aws_region: str = Field(
        default="us-east-1",
        description="AWS region for all boto3 clients and resource creation.",
    )

    # ══════════════════════════════════════════════════════════════════════════
    # AWS — S3
    # ══════════════════════════════════════════════════════════════════════════

    s3_bucket_name: str = Field(
        default="market-anomaly-reports",
        description=(
            "Name of the S3 bucket used to store markdown investigation reports "
            "and chart PNG files.  Created by setup_aws.py."
        ),
    )

    s3_presigned_url_expiry: int = Field(
        default=604800,
        description="Pre-signed URL validity in seconds (default 604800 = 7 days).",
        ge=60,
        le=604800,   # AWS maximum for presigned URLs with IAM user credentials
    )

    # ══════════════════════════════════════════════════════════════════════════
    # AWS — DynamoDB
    # ══════════════════════════════════════════════════════════════════════════

    dynamodb_table_name: str = Field(
        default="anomaly-history",
        description=(
            "DynamoDB table that stores every detected anomaly record.  "
            "Partition key: ticker (String).  Sort key: timestamp (String ISO-8601)."
        ),
    )

    # ══════════════════════════════════════════════════════════════════════════
    # AWS — SNS
    # ══════════════════════════════════════════════════════════════════════════

    sns_topic_name: str = Field(
        default="anomaly-alerts",
        description="SNS topic display name used when creating the topic via setup_aws.py.",
    )

    sns_topic_arn: str = Field(
        default="",
        description=(
            "Full ARN of the SNS topic.  Populated automatically by setup_aws.py.  "
            "Required at runtime for SNSNotifier.notify_anomaly()."
        ),
    )

    severity_alert_threshold: float = Field(
        default=7.0,
        description=(
            "Minimum severity score (0–10) that triggers an SNS notification.  "
            "Anomalies at or above this threshold are published to the SNS topic."
        ),
        ge=0.0,
        le=10.0,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # AWS — Lambda / EventBridge
    # ══════════════════════════════════════════════════════════════════════════

    lambda_function_name: str = Field(
        default="market-anomaly-scanner",
        description=(
            "Name of the Lambda function stub that runs the scheduled scan.  "
            "Source: src/lambda_handler.py."
        ),
    )

    lambda_function_arn: str = Field(
        default="",
        description="Full ARN of the Lambda function.  Populated by setup_aws.py.",
    )

    eventbridge_rule_name: str = Field(
        default="market-anomaly-schedule",
        description=(
            "Name of the EventBridge scheduled rule.  Fires every 15 minutes "
            "Mon–Fri 14:00–21:45 UTC; Lambda guards the exact 14:30–21:00 window."
        ),
    )

    lambda_iam_role_name: str = Field(
        default="market-anomaly-lambda-role",
        description="Name of the IAM execution role created for the Lambda function.",
    )

    # ══════════════════════════════════════════════════════════════════════════
    # FastAPI — security
    # ══════════════════════════════════════════════════════════════════════════

    api_key: str = Field(
        default="",
        description=(
            "Secret key required in the ``X-API-Key`` header for all API endpoints.  "
            "Generate a strong random value and store it in .env as ``API_KEY``."
        ),
    )

    # ══════════════════════════════════════════════════════════════════════════
    # FastAPI — investigation endpoint security
    # ══════════════════════════════════════════════════════════════════════════

    investigation_api_key: str = Field(
        default="",
        description=(
            "Secret key used by Lambda to authenticate calls to ``POST /investigate``.  "
            "Sent in the ``X-API-Key`` header.  Can be the same as ``API_KEY`` or "
            "a separate key for finer-grained access control."
        ),
    )

    # ══════════════════════════════════════════════════════════════════════════
    # FastAPI — Lambda callback URL
    # ══════════════════════════════════════════════════════════════════════════

    fastapi_base_url: str = Field(
        default="http://localhost:8000",
        description=(
            "Public base URL of the FastAPI server that Lambda calls for agent "
            "investigation.  Must be reachable from within Lambda (i.e. a public "
            "IP or domain, NOT localhost, unless running LocalStack/SAM locally).  "
            "Example: ``https://my-server.example.com``"
        ),
    )

    # ══════════════════════════════════════════════════════════════════════════
    # DuckDB — S3 source (Lambda runtime) and local path (dev/API server)
    # ══════════════════════════════════════════════════════════════════════════

    duckdb_s3_bucket: str = Field(
        default="alpha-pipeline-duckdb",
        description=(
            "S3 bucket that holds the ``prices.duckdb`` snapshot uploaded by "
            "the alpha-pipeline after every ingest run.  Lambda downloads from here."
        ),
    )

    duckdb_s3_key: str = Field(
        default="data/prices.duckdb",
        description="S3 object key for the DuckDB snapshot inside ``duckdb_s3_bucket``.",
    )

    duckdb_local_path: str = Field(
        default="",
        description=(
            "Explicit local path to ``prices.duckdb`` for the API server / CLI.  "
            "Leave blank to use the auto-resolved sibling alpha-pipeline path.  "
            "When running inside Lambda this is automatically set to "
            "``/tmp/prices.duckdb`` via the ``resolved_duckdb_path`` property."
        ),
    )

    # ══════════════════════════════════════════════════════════════════════════
    # pydantic-settings config
    # ══════════════════════════════════════════════════════════════════════════

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # Validators
    # ══════════════════════════════════════════════════════════════════════════

    @field_validator(
        "anthropic_api_key", "news_api_key",
        "aws_access_key_id", "aws_secret_access_key",
        mode="before",
    )
    @classmethod
    def _strip_whitespace(cls, v: str) -> str:
        """Strip accidental whitespace / newlines pasted into key values."""
        return str(v).strip()

    # ══════════════════════════════════════════════════════════════════════════
    # Computed properties
    # ══════════════════════════════════════════════════════════════════════════

    @property
    def resolved_duckdb_path(self) -> Path:
        """Return the absolute ``Path`` to the DuckDB file.

        Priority (highest → lowest):
        1. Running inside Lambda (``IS_LAMBDA=True``) → ``/tmp/prices.duckdb``
           Lambda downloads the file from S3 to ``/tmp`` before calling the
           detector; the detector always reads from this fixed tmp path.
        2. ``DUCKDB_LOCAL_PATH`` env var (explicit override for API server).
        3. Legacy ``DUCKDB_PATH`` env var (backwards-compat).
        4. Auto-resolved sibling alpha-pipeline default (``_DEFAULT_DB``).
        """
        if IS_LAMBDA:
            return Path("/tmp/prices.duckdb")

        # Prefer new DUCKDB_LOCAL_PATH, fall back to legacy DUCKDB_PATH
        explicit = self.duckdb_local_path or self.duckdb_path
        if explicit:
            p = Path(explicit)
            if not p.is_absolute():
                p = (_PROJECT_ROOT / p).resolve()
            return p
        return _DEFAULT_DB

    @property
    def aws_credentials_explicit(self) -> bool:
        """``True`` if explicit AWS credentials are configured in ``.env``."""
        return bool(
            self.aws_access_key_id
            and self.aws_access_key_id != _PLACEHOLDER
            and self.aws_secret_access_key
            and self.aws_secret_access_key != _PLACEHOLDER
        )

    @property
    def anthropic_api_key_set(self) -> bool:
        """``True`` if the Anthropic API key looks populated."""
        return bool(self.anthropic_api_key and self.anthropic_api_key != _PLACEHOLDER)

    @property
    def news_api_key_set(self) -> bool:
        """``True`` if the NewsAPI key looks populated."""
        return bool(self.news_api_key and self.news_api_key != _PLACEHOLDER)

    @property
    def sns_configured(self) -> bool:
        """``True`` if the SNS topic ARN is populated (required for notifications)."""
        return bool(self.sns_topic_arn and self.sns_topic_arn.startswith("arn:aws:sns:"))


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton ``Settings`` instance (created once, LRU-cached).

    Returns
    -------
    Settings
        The populated settings object.

    Examples
    --------
    >>> from src.config import get_settings
    >>> cfg = get_settings()
    >>> print(cfg.aws_region)
    us-east-1
    >>> print(cfg.s3_bucket_name)
    market-anomaly-reports
    """
    return Settings()
