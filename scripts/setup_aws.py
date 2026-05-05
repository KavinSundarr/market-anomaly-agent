#!/usr/bin/env python3
"""
scripts/setup_aws.py
--------------------
One-command provisioner for all AWS resources required by market-anomaly-agent.

Resources created
~~~~~~~~~~~~~~~~~
1. **S3 bucket** ``market-anomaly-reports`` (or ``$S3_BUCKET_NAME``)
   — versioning enabled, public access fully blocked.
2. **DynamoDB table** ``anomaly-history`` (or ``$DYNAMODB_TABLE_NAME``)
   — on-demand billing, partition key ``ticker`` (S), sort key ``timestamp`` (S).
3. **SNS topic** ``anomaly-alerts`` (or ``$SNS_TOPIC_NAME``)
   — topic ARN written back to ``.env`` automatically.
4. **IAM execution role** ``market-anomaly-lambda-role``
   — trust policy for Lambda; inline policy granting DynamoDB, S3, SNS, and
   CloudWatch Logs access.
5. **Lambda function** ``market-anomaly-scanner``
   — Python 3.12, 512 MB memory, 5 min timeout; packaged from
   ``src/lambda_handler.py`` as a placeholder.
6. **EventBridge rule** ``market-anomaly-schedule``
   — ``cron(0/15 14-21 ? * MON-FRI *)``; Lambda ARN written back to ``.env``.

Usage
~~~~~
.. code-block:: bash

    # Full setup (interactive, creates all resources)
    python scripts/setup_aws.py

    # Preview what would be created without making any API calls
    python scripts/setup_aws.py --dry-run

    # Only create specific resources
    python scripts/setup_aws.py --only s3,dynamodb,sns

    # Tear down all created resources (use with care!)
    python scripts/setup_aws.py --cleanup

    # Override region or names
    python scripts/setup_aws.py --region eu-west-1 --bucket my-anomaly-bucket

After running this script, copy the printed ARNs into your ``.env`` or note
that they are automatically appended.  Then deploy the full Lambda package::

    pip install -r requirements.txt -t deployment/
    cp -r src/ deployment/ && cp main.py deployment/
    cd deployment && zip -r ../lambda_deployment.zip . && cd ..
    aws lambda update-function-code \\
        --function-name market-anomaly-scanner \\
        --zip-file fileb://lambda_deployment.zip
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# ---------------------------------------------------------------------------
# Path bootstrap so we can import src.config
# ---------------------------------------------------------------------------

_SCRIPTS_DIR  = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPTS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import boto3
import botocore.exceptions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("setup_aws")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ENV_FILE = _PROJECT_ROOT / ".env"

# Load .env into os.environ BEFORE boto3 makes any credential lookups.
# This ensures AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY set in .env
# are picked up by the boto3 default credential chain.
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(_ENV_FILE)
except ImportError:
    pass  # python-dotenv not installed — fall back to real env vars / ~/.aws/credentials

_LAMBDA_PLACEHOLDER_CODE = '''
import json

def handler(event, context):
    """Placeholder Lambda — deploy full package to activate full scan."""
    return {
        "statusCode": 200,
        "body": json.dumps({
            "status": "placeholder",
            "message": (
                "market-anomaly-agent Lambda placeholder. "
                "Deploy the full package from src/lambda_handler.py to activate."
            ),
            "event": event,
        }),
    }
'''.strip()

_LAMBDA_IAM_TRUST_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Effect":    "Allow",
        "Principal": {"Service": "lambda.amazonaws.com"},
        "Action":    "sts:AssumeRole",
    }],
})

_LAMBDA_INLINE_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        # CloudWatch Logs
        {
            "Effect":   "Allow",
            "Action":   ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            "Resource": "arn:aws:logs:*:*:*",
        },
        # DynamoDB — anomaly-history table
        {
            "Effect":   "Allow",
            "Action":   ["dynamodb:PutItem", "dynamodb:GetItem", "dynamodb:Query",
                         "dynamodb:UpdateItem", "dynamodb:Scan"],
            "Resource": "arn:aws:dynamodb:*:*:table/anomaly-history",
        },
        # S3 — reports bucket (write reports)
        {
            "Effect":   "Allow",
            "Action":   ["s3:PutObject", "s3:GetObject", "s3:DeleteObject",
                         "s3:HeadObject", "s3:GeneratePresignedUrl"],
            "Resource": "arn:aws:s3:::market-anomaly-reports/*",
        },
        {
            "Effect":   "Allow",
            "Action":   ["s3:ListBucket"],
            "Resource": "arn:aws:s3:::market-anomaly-reports",
        },
        # S3 — DuckDB snapshot bucket (read-only for Lambda download)
        {
            "Effect":   "Allow",
            "Action":   ["s3:GetObject", "s3:HeadObject"],
            "Resource": "arn:aws:s3:::alpha-pipeline-duckdb/*",
        },
        {
            "Effect":   "Allow",
            "Action":   ["s3:ListBucket"],
            "Resource": "arn:aws:s3:::alpha-pipeline-duckdb",
        },
        # SNS — anomaly-alerts topic
        {
            "Effect":   "Allow",
            "Action":   ["sns:Publish"],
            "Resource": "*",
        },
    ],
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _print_step(step: str, dry_run: bool = False) -> None:
    prefix = "[DRY RUN] " if dry_run else ""
    print(f"\n{'='*60}\n{prefix}{step}\n{'='*60}")


def _update_env_file(updates: Dict[str, str]) -> None:
    """Write or update key=value pairs in the ``.env`` file.

    Parameters
    ----------
    updates:
        Dict of ``{ENV_VAR_NAME: value}`` to upsert.
    """
    if not _ENV_FILE.exists():
        logger.warning(".env not found at %s — creating it", _ENV_FILE)
        _ENV_FILE.touch()

    content = _ENV_FILE.read_text(encoding="utf-8")
    for key, value in updates.items():
        # Replace existing line, or append if absent
        pattern = rf"^{re.escape(key)}=.*$"
        new_line = f"{key}={value}"
        if re.search(pattern, content, flags=re.MULTILINE):
            content = re.sub(pattern, new_line, content, flags=re.MULTILINE)
        else:
            content += f"\n{new_line}\n"

    _ENV_FILE.write_text(content, encoding="utf-8")
    logger.info("Updated .env: %s", list(updates.keys()))


def _make_lambda_zip() -> bytes:
    """Return a minimal Lambda deployment zip containing lambda_handler.py."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("lambda_handler.py", _LAMBDA_PLACEHOLDER_CODE)
    return buf.getvalue()


def _wait_for_role(iam_client, role_name: str, max_wait: int = 15) -> None:
    """Poll until the IAM role is consistent (needed before Lambda create)."""
    logger.info("Waiting for IAM role %s to propagate…", role_name)
    for _ in range(max_wait):
        try:
            iam_client.get_role(RoleName=role_name)
            return
        except botocore.exceptions.ClientError:
            time.sleep(1)
    logger.warning("IAM role may not be fully propagated yet — proceeding anyway")


# ---------------------------------------------------------------------------
# Resource-creation functions
# ---------------------------------------------------------------------------


def create_s3_bucket(
    s3_client,
    bucket_name: str,
    region: str,
    dry_run: bool = False,
) -> str:
    """Create the S3 bucket with versioning and public-access block.

    Parameters
    ----------
    Returns
    -------
    str
        Bucket name (same as input, returned for chaining).
    """
    _print_step(f"S3 bucket: {bucket_name}", dry_run)

    if dry_run:
        print(f"  Would create bucket: {bucket_name} in {region}")
        return bucket_name

    # Check if bucket already exists
    try:
        s3_client.head_bucket(Bucket=bucket_name)
        print(f"  ✓ Bucket already exists: {bucket_name}")
        return bucket_name
    except botocore.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise

    # Create bucket (us-east-1 is special — no LocationConstraint)
    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
    except botocore.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] == "BucketAlreadyOwnedByYou":
            print(f"  ✓ Bucket already owned: {bucket_name}")
            return bucket_name
        raise

    # Block all public access
    s3_client.put_public_access_block(
        Bucket=bucket_name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls":       True,
            "IgnorePublicAcls":      True,
            "BlockPublicPolicy":     True,
            "RestrictPublicBuckets": True,
        },
    )

    # Enable versioning
    s3_client.put_bucket_versioning(
        Bucket=bucket_name,
        VersioningConfiguration={"Status": "Enabled"},
    )

    # Lifecycle rule: expire non-current versions after 90 days
    s3_client.put_bucket_lifecycle_configuration(
        Bucket=bucket_name,
        LifecycleConfiguration={
            "Rules": [{
                "ID":     "expire-old-versions",
                "Status": "Enabled",
                "Filter": {"Prefix": ""},
                "NoncurrentVersionExpiration": {"NoncurrentDays": 90},
            }]
        },
    )

    print(f"  ✓ Created bucket: {bucket_name} (versioning enabled, public access blocked)")
    return bucket_name


def create_dynamodb_table(
    ddb_client,
    table_name: str,
    dry_run: bool = False,
) -> str:
    """Create the DynamoDB table with on-demand billing.

    Returns
    -------
    str
        Table ARN.
    """
    _print_step(f"DynamoDB table: {table_name}", dry_run)

    if dry_run:
        print(f"  Would create table: {table_name}")
        print("    PK: ticker (String)  SK: timestamp (String)")
        print("    BillingMode: PAY_PER_REQUEST")
        return f"arn:aws:dynamodb:*:*:table/{table_name}"

    # Check if table exists
    try:
        resp = ddb_client.describe_table(TableName=table_name)
        arn = resp["Table"]["TableArn"]
        print(f"  ✓ Table already exists: {table_name}")
        return arn
    except botocore.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise

    resp = ddb_client.create_table(
        TableName=table_name,
        KeySchema=[
            {"AttributeName": "ticker",    "KeyType": "HASH"},
            {"AttributeName": "timestamp", "KeyType": "RANGE"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "ticker",    "AttributeType": "S"},
            {"AttributeName": "timestamp", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",
        Tags=[
            {"Key": "Project",     "Value": "market-anomaly-agent"},
            {"Key": "ManagedBy",   "Value": "setup_aws.py"},
        ],
    )

    # Enable TTL on a future-dated field (optional — harmless if unused)
    try:
        ddb_client.update_time_to_live(
            TableName=table_name,
            TimeToLiveSpecification={"Enabled": True, "AttributeName": "ttl"},
        )
    except botocore.exceptions.ClientError:
        pass  # TTL update can occasionally lag behind table creation

    arn = resp["TableDescription"]["TableArn"]
    print(f"  ✓ Created table: {table_name} (PAY_PER_REQUEST, TTL on 'ttl' field)")
    return arn


def create_sns_topic(
    sns_client,
    topic_name: str,
    dry_run: bool = False,
) -> str:
    """Create the SNS topic and return its ARN.

    Returns
    -------
    str
        Topic ARN.
    """
    _print_step(f"SNS topic: {topic_name}", dry_run)

    if dry_run:
        print(f"  Would create SNS topic: {topic_name}")
        return f"arn:aws:sns:*:*:{topic_name}"

    resp = sns_client.create_topic(
        Name=topic_name,
        Tags=[
            {"Key": "Project",   "Value": "market-anomaly-agent"},
            {"Key": "ManagedBy", "Value": "setup_aws.py"},
        ],
    )
    arn: str = resp["TopicArn"]
    print(f"  ✓ SNS topic: {arn}")
    return arn


def create_lambda_role(
    iam_client,
    role_name: str,
    dry_run: bool = False,
) -> str:
    """Create the Lambda IAM execution role with required permissions.

    Returns
    -------
    str
        Role ARN.
    """
    _print_step(f"IAM role: {role_name}", dry_run)

    if dry_run:
        print(f"  Would create IAM role: {role_name}")
        print("  Permissions: CloudWatch Logs, DynamoDB, S3, SNS")
        return f"arn:aws:iam::*:role/{role_name}"

    # Check / create role
    try:
        resp = iam_client.get_role(RoleName=role_name)
        role_arn: str = resp["Role"]["Arn"]
        print(f"  ✓ Role already exists: {role_arn}")
    except botocore.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            raise
        resp = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=_LAMBDA_IAM_TRUST_POLICY,
            Description="Execution role for market-anomaly-agent Lambda function",
            Tags=[
                {"Key": "Project",   "Value": "market-anomaly-agent"},
                {"Key": "ManagedBy", "Value": "setup_aws.py"},
            ],
        )
        role_arn = resp["Role"]["Arn"]
        print(f"  ✓ Created IAM role: {role_arn}")

    # Attach AWSLambdaBasicExecutionRole managed policy
    try:
        iam_client.attach_role_policy(
            RoleName=role_name,
            PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
        )
    except botocore.exceptions.ClientError as exc:
        if "already attached" not in str(exc).lower():
            logger.warning("Could not attach basic execution policy: %s", exc)

    # Put inline policy for DynamoDB / S3 / SNS
    iam_client.put_role_policy(
        RoleName=role_name,
        PolicyName="market-anomaly-agent-permissions",
        PolicyDocument=_LAMBDA_INLINE_POLICY,
    )
    print(f"  ✓ Inline policy applied (DynamoDB + S3 + SNS + CloudWatch Logs)")
    return role_arn


def create_lambda_function(
    lambda_client,
    iam_client,
    function_name: str,
    role_arn: str,
    region: str,
    dry_run: bool = False,
) -> str:
    """Create (or update code of) the Lambda placeholder function.

    Returns
    -------
    str
        Lambda function ARN.
    """
    _print_step(f"Lambda function: {function_name}", dry_run)

    if dry_run:
        print(f"  Would create Lambda: {function_name} (Python 3.12, 512 MB, 5 min timeout)")
        return f"arn:aws:lambda:{region}:*:function:{function_name}"

    zip_bytes = _make_lambda_zip()

    # Check if function exists
    try:
        resp = lambda_client.get_function(FunctionName=function_name)
        fn_arn: str = resp["Configuration"]["FunctionArn"]
        # Update code in place
        lambda_client.update_function_code(
            FunctionName=function_name,
            ZipFile=zip_bytes,
        )
        print(f"  ✓ Updated existing Lambda code: {fn_arn}")
        return fn_arn
    except botocore.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise

    # Create new function — wait for IAM role to propagate before creating
    role_name = role_arn.split("/")[-1]
    _wait_for_role(iam_client, role_name)
    # Small sleep to let IAM role propagate through AWS eventually-consistent storage
    time.sleep(8)

    resp = lambda_client.create_function(
        FunctionName=function_name,
        Runtime="python3.12",
        Role=role_arn,
        Handler="lambda_handler.handler",
        Code={"ZipFile": zip_bytes},
        Description=(
            "market-anomaly-agent scheduled scan — deploy full package "
            "from src/lambda_handler.py to activate."
        ),
        Timeout=300,        # 5 minutes
        MemorySize=512,
        Environment={
            "Variables": {
                "PYTHONPATH":                        "/var/task",
                "SEVERITY_ALERT_THRESHOLD":          os.environ.get("SEVERITY_ALERT_THRESHOLD", "7.0"),
                "INVESTIGATE_SEVERITY_THRESHOLD":    os.environ.get("INVESTIGATE_SEVERITY_THRESHOLD", "4.0"),
                "DUCKDB_S3_BUCKET":                  os.environ.get("DUCKDB_S3_BUCKET", "alpha-pipeline-duckdb"),
                "DUCKDB_S3_KEY":                     os.environ.get("DUCKDB_S3_KEY", "data/prices.duckdb"),
                "FASTAPI_BASE_URL":                  os.environ.get("FASTAPI_BASE_URL", ""),
                "INVESTIGATION_API_KEY":             os.environ.get("INVESTIGATION_API_KEY", ""),
                "DYNAMODB_TABLE_NAME":               os.environ.get("DYNAMODB_TABLE_NAME", "anomaly-history"),
                "S3_BUCKET_NAME":                    os.environ.get("S3_BUCKET_NAME", "market-anomaly-reports"),
            }
        },
        Tags={
            "Project":   "market-anomaly-agent",
            "ManagedBy": "setup_aws.py",
        },
    )
    fn_arn = resp["FunctionArn"]
    print(f"  ✓ Created Lambda: {fn_arn}")
    print("  ⚠  This is a PLACEHOLDER — deploy the full package to activate the scan.")
    return fn_arn


def create_eventbridge_rule(
    events_client,
    lambda_client,
    rule_name: str,
    lambda_arn: str,
    dry_run: bool = False,
) -> str:
    """Create the EventBridge schedule rule and attach the Lambda target.

    Returns
    -------
    str
        Rule ARN.
    """
    _print_step(f"EventBridge rule: {rule_name}", dry_run)

    if dry_run:
        print(f"  Would create rule: {rule_name}")
        print("  Schedule: cron(0/15 14-21 ? * MON-FRI *)  [Mon–Fri 14:00–21:45 UTC]")
        print(f"  Target:   {lambda_arn}")
        return f"arn:aws:events:*:*:rule/{rule_name}"

    # Put rule
    resp = events_client.put_rule(
        Name=rule_name,
        ScheduleExpression="cron(0/15 14-21 ? * MON-FRI *)",
        State="ENABLED",
        Description=(
            "Triggers market-anomaly-agent scan every 15 min "
            "Mon–Fri 14:00–21:45 UTC. Lambda enforces 14:30–21:00 guard."
        ),
    )
    rule_arn: str = resp["RuleArn"]

    # Put Lambda target
    events_client.put_targets(
        Rule=rule_name,
        Targets=[{
            "Id":    "market-anomaly-scanner-target",
            "Arn":   lambda_arn,
            "Input": json.dumps({"source": "eventbridge", "action": "scan"}),
        }],
    )

    # Grant EventBridge permission to invoke the Lambda
    fn_name = lambda_arn.split(":")[-1]
    try:
        lambda_client.add_permission(
            FunctionName=fn_name,
            StatementId=f"EventBridge-{rule_name}",
            Action="lambda:InvokeFunction",
            Principal="events.amazonaws.com",
            SourceArn=rule_arn,
        )
    except botocore.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceConflictException":
            raise
        logger.debug("Lambda permission already exists — skipping")

    print(f"  ✓ EventBridge rule: {rule_arn}")
    print(f"  ✓ Target: {lambda_arn}")
    return rule_arn


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


def cleanup_resources(session: boto3.Session, cfg: Dict[str, str]) -> None:
    """Delete all AWS resources created by this script.

    Parameters
    ----------
    cfg:
        Dict with keys: ``bucket_name``, ``table_name``, ``topic_arn``,
        ``role_name``, ``function_name``, ``rule_name``.
    """
    print("\n" + "="*60)
    print("CLEANUP — deleting all market-anomaly-agent AWS resources")
    print("="*60)
    region = cfg.get("region", "us-east-1")

    events  = session.client("events")
    lmb     = session.client("lambda")
    iam     = session.client("iam")
    sns     = session.client("sns")
    ddb     = session.client("dynamodb")
    s3      = session.client("s3")

    # EventBridge rule
    rule_name = cfg.get("rule_name", "")
    if rule_name:
        try:
            targets = events.list_targets_by_rule(Rule=rule_name).get("Targets", [])
            if targets:
                events.remove_targets(Rule=rule_name, Ids=[t["Id"] for t in targets])
            events.delete_rule(Name=rule_name)
            print(f"  ✓ Deleted EventBridge rule: {rule_name}")
        except Exception as exc:
            print(f"  ✗ EventBridge rule: {exc}")

    # Lambda
    fn = cfg.get("function_name", "")
    if fn:
        try:
            lmb.delete_function(FunctionName=fn)
            print(f"  ✓ Deleted Lambda: {fn}")
        except Exception as exc:
            print(f"  ✗ Lambda: {exc}")

    # IAM role
    role = cfg.get("role_name", "")
    if role:
        try:
            for p in iam.list_attached_role_policies(RoleName=role).get("AttachedPolicies", []):
                iam.detach_role_policy(RoleName=role, PolicyArn=p["PolicyArn"])
            for p in iam.list_role_policies(RoleName=role).get("PolicyNames", []):
                iam.delete_role_policy(RoleName=role, PolicyName=p)
            iam.delete_role(RoleName=role)
            print(f"  ✓ Deleted IAM role: {role}")
        except Exception as exc:
            print(f"  ✗ IAM role: {exc}")

    # SNS topic
    topic_arn = cfg.get("topic_arn", "")
    if topic_arn:
        try:
            sns.delete_topic(TopicArn=topic_arn)
            print(f"  ✓ Deleted SNS topic: {topic_arn}")
        except Exception as exc:
            print(f"  ✗ SNS topic: {exc}")

    # DynamoDB table
    table = cfg.get("table_name", "")
    if table:
        try:
            ddb.delete_table(TableName=table)
            print(f"  ✓ Deleted DynamoDB table: {table}")
        except Exception as exc:
            print(f"  ✗ DynamoDB table: {exc}")

    # S3 bucket (must empty first)
    bucket = cfg.get("bucket_name", "")
    if bucket:
        try:
            s3r = session.resource("s3")
            bkt = s3r.Bucket(bucket)
            bkt.object_versions.all().delete()
            bkt.objects.all().delete()
            bkt.delete()
            print(f"  ✓ Deleted S3 bucket: {bucket}")
        except Exception as exc:
            print(f"  ✗ S3 bucket: {exc}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Provision AWS resources for market-anomaly-agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--region", default="",
        help="AWS region (default: from .env AWS_REGION or us-east-1)",
    )
    parser.add_argument(
        "--bucket", default="",
        help="S3 bucket name override (default: from .env S3_BUCKET_NAME)",
    )
    parser.add_argument(
        "--table", default="",
        help="DynamoDB table name override",
    )
    parser.add_argument(
        "--topic", default="",
        help="SNS topic name override",
    )
    parser.add_argument(
        "--function", default="",
        help="Lambda function name override",
    )
    parser.add_argument(
        "--rule", default="",
        help="EventBridge rule name override",
    )
    parser.add_argument(
        "--role", default="",
        help="IAM role name override",
    )
    parser.add_argument(
        "--only", default="",
        metavar="SERVICES",
        help=(
            "Comma-separated subset to create: "
            "s3, dynamodb, sns, iam, lambda, eventbridge  "
            "(default: all)"
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be created without making any API calls.",
    )
    parser.add_argument(
        "--cleanup", action="store_true",
        help="Delete all created resources (destructive!).",
    )
    parser.add_argument(
        "--profile", default="",
        help="AWS CLI profile name (default: AWS credential chain).",
    )
    return parser.parse_args()


def main() -> int:  # noqa: C901 — setup scripts are inherently procedural
    args = _parse_args()

    # ── Load config (best-effort — may fail if pydantic-settings not installed)
    try:
        from src.config import get_settings
        cfg = get_settings()
        region        = args.region        or cfg.aws_region
        bucket_name   = args.bucket        or cfg.s3_bucket_name
        table_name    = args.table         or cfg.dynamodb_table_name
        topic_name    = args.topic         or cfg.sns_topic_name
        function_name = args.function      or cfg.lambda_function_name
        rule_name     = args.rule          or cfg.eventbridge_rule_name
        role_name     = args.role          or cfg.lambda_iam_role_name
    except Exception:
        region        = args.region        or os.environ.get("AWS_REGION", "us-east-1")
        bucket_name   = args.bucket        or os.environ.get("S3_BUCKET_NAME", "market-anomaly-reports")
        table_name    = args.table         or os.environ.get("DYNAMODB_TABLE_NAME", "anomaly-history")
        topic_name    = args.topic         or os.environ.get("SNS_TOPIC_NAME", "anomaly-alerts")
        function_name = args.function      or os.environ.get("LAMBDA_FUNCTION_NAME", "market-anomaly-scanner")
        rule_name     = args.rule          or os.environ.get("EVENTBRIDGE_RULE_NAME", "market-anomaly-schedule")
        role_name     = args.role          or os.environ.get("LAMBDA_IAM_ROLE_NAME", "market-anomaly-lambda-role")

    # ── Build boto3 session ───────────────────────────────────────────────────
    session_kwargs: Dict[str, Any] = {"region_name": region}
    if args.profile:
        session_kwargs["profile_name"] = args.profile
    else:
        # If explicit credentials are present in .env / environment, pass them
        # directly so boto3 doesn't have to search its credential chain.
        _key_id  = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
        _secret  = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
        _placeholder = "paste_your_key_here"
        if _key_id and _key_id != _placeholder and _secret and _secret != _placeholder:
            session_kwargs["aws_access_key_id"]     = _key_id
            session_kwargs["aws_secret_access_key"] = _secret
    session = boto3.Session(**session_kwargs)

    # ── Determine which services to provision ─────────────────────────────────
    only_set: Set[str] = set()
    if args.only:
        only_set = {s.strip().lower() for s in args.only.split(",")}
    all_services = {"s3", "duckdb_bucket", "dynamodb", "sns", "iam", "lambda", "eventbridge"}
    services = only_set if only_set else all_services

    # ── Cleanup mode ──────────────────────────────────────────────────────────
    if args.cleanup:
        confirm = input(
            "\n⚠  This will DELETE all market-anomaly-agent AWS resources.\n"
            "   Type 'yes' to confirm: "
        ).strip().lower()
        if confirm != "yes":
            print("Aborted.")
            return 0
        cleanup_resources(session, {
            "region":        region,
            "bucket_name":   bucket_name,
            "table_name":    table_name,
            "topic_arn":     os.environ.get("SNS_TOPIC_ARN", ""),
            "role_name":     role_name,
            "function_name": function_name,
            "rule_name":     rule_name,
        })
        return 0

    # ── Preview ───────────────────────────────────────────────────────────────
    print("\nmarket-anomaly-agent — AWS Resource Setup")
    print(f"  Region:        {region}")
    print(f"  S3 bucket:     {bucket_name}")
    print(f"  DynamoDB:      {table_name}")
    print(f"  SNS topic:     {topic_name}")
    print(f"  Lambda:        {function_name}")
    print(f"  EventBridge:   {rule_name}")
    print(f"  IAM role:      {role_name}")
    print(f"  Dry run:       {args.dry_run}")
    print(f"  Services:      {', '.join(sorted(services))}")

    if not args.dry_run:
        confirm = input("\nProceed? [y/N] ").strip().lower()
        if confirm not in ("y", "yes"):
            print("Aborted.")
            return 0

    # ── boto3 clients ─────────────────────────────────────────────────────────
    s3_client     = session.client("s3")
    ddb_client    = session.client("dynamodb")
    sns_client    = session.client("sns")
    iam_client    = session.client("iam")
    lambda_client = session.client("lambda")
    events_client = session.client("events")

    env_updates: Dict[str, str] = {}

    # ── 1. S3 — reports bucket ────────────────────────────────────────────────
    if "s3" in services:
        create_s3_bucket(s3_client, bucket_name, region, dry_run=args.dry_run)
        env_updates["S3_BUCKET_NAME"] = bucket_name

    # ── 1b. S3 — DuckDB snapshot bucket ──────────────────────────────────────
    duckdb_s3_bucket = os.environ.get("DUCKDB_S3_BUCKET", "alpha-pipeline-duckdb")
    if "duckdb_bucket" in services:
        _print_step(f"S3 bucket (DuckDB snapshots): {duckdb_s3_bucket}", args.dry_run)
        if args.dry_run:
            print(f"  Would create bucket: {duckdb_s3_bucket} in {region}")
        else:
            create_s3_bucket(s3_client, duckdb_s3_bucket, region, dry_run=False)
            env_updates["DUCKDB_S3_BUCKET"] = duckdb_s3_bucket
            print(f"  ✓ DuckDB S3 bucket ready: {duckdb_s3_bucket}")
            print("  NOTE: alpha-pipeline will upload prices.duckdb here after every ingest.")
            print("        Lambda downloads it to /tmp at the start of each scan.")

    # ── 2. DynamoDB ───────────────────────────────────────────────────────────
    if "dynamodb" in services:
        create_dynamodb_table(ddb_client, table_name, dry_run=args.dry_run)
        env_updates["DYNAMODB_TABLE_NAME"] = table_name

    # ── 3. SNS ────────────────────────────────────────────────────────────────
    topic_arn = ""
    if "sns" in services:
        topic_arn = create_sns_topic(sns_client, topic_name, dry_run=args.dry_run)
        env_updates["SNS_TOPIC_ARN"]  = topic_arn
        env_updates["SNS_TOPIC_NAME"] = topic_name

    # ── 4. IAM role ───────────────────────────────────────────────────────────
    role_arn = ""
    if "iam" in services:
        role_arn = create_lambda_role(iam_client, role_name, dry_run=args.dry_run)
        env_updates["LAMBDA_IAM_ROLE_NAME"] = role_name

    # ── 5. Lambda function ────────────────────────────────────────────────────
    lambda_arn = ""
    if "lambda" in services:
        if not role_arn and not args.dry_run:
            # Try to get existing role ARN
            try:
                role_arn = iam_client.get_role(RoleName=role_name)["Role"]["Arn"]
            except botocore.exceptions.ClientError:
                print("  ✗ IAM role not found. Run with --only iam first, or include 'iam' in --only.")
                return 1
        lambda_arn = create_lambda_function(
            lambda_client, iam_client, function_name,
            role_arn or "arn:aws:iam::000000000000:role/placeholder",
            region, dry_run=args.dry_run,
        )
        env_updates["LAMBDA_FUNCTION_NAME"] = function_name
        env_updates["LAMBDA_FUNCTION_ARN"]  = lambda_arn

    # ── 6. EventBridge rule ───────────────────────────────────────────────────
    if "eventbridge" in services:
        if not lambda_arn and not args.dry_run:
            try:
                lambda_arn = lambda_client.get_function(
                    FunctionName=function_name
                )["Configuration"]["FunctionArn"]
            except botocore.exceptions.ClientError:
                print("  ✗ Lambda function not found. Create it first (include 'lambda' in --only).")
                return 1
        create_eventbridge_rule(
            events_client, lambda_client, rule_name,
            lambda_arn or f"arn:aws:lambda:{region}:000000000000:function:{function_name}",
            dry_run=args.dry_run,
        )
        env_updates["EVENTBRIDGE_RULE_NAME"] = rule_name

    # ── Write ARNs to .env ────────────────────────────────────────────────────
    if env_updates and not args.dry_run:
        _update_env_file(env_updates)
        print(f"\n  ✓ Updated .env with {len(env_updates)} value(s): {list(env_updates.keys())}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Setup complete!" if not args.dry_run else "Dry-run complete — no resources created.")
    if not args.dry_run:
        fastapi_url = os.environ.get("FASTAPI_BASE_URL", "")
        inv_key     = os.environ.get("INVESTIGATION_API_KEY", "")
        api_key     = os.environ.get("API_KEY", "")
        anth_key    = os.environ.get("ANTHROPIC_API_KEY", "")
        news_key    = os.environ.get("NEWS_API_KEY", "")

        print("\n" + "="*60)
        print("  NEXT STEPS — complete the setup")
        print("="*60)

        step = 1

        if not anth_key or anth_key == "paste_your_key_here":
            print(f"\n  {step}. Set ANTHROPIC_API_KEY in .env")
            print("     https://console.anthropic.com → API Keys")
            step += 1

        if not news_key or news_key == "paste_your_key_here":
            print(f"\n  {step}. Set NEWS_API_KEY in .env")
            print("     https://newsapi.org/register  (free tier, 100 req/day)")
            step += 1

        if not api_key or api_key == "paste_your_api_key_here":
            print(f"\n  {step}. Generate and set API_KEY in .env")
            print('     python -c "import secrets; print(secrets.token_hex(32))"')
            step += 1

        if not inv_key or inv_key == "paste_your_investigation_key_here":
            print(f"\n  {step}. Generate and set INVESTIGATION_API_KEY in .env")
            print('     python -c "import secrets; print(secrets.token_hex(32))"')
            print("     (Lambda uses this key when calling POST /investigate)")
            step += 1

        if not fastapi_url or fastapi_url == "http://localhost:8000":
            print(f"\n  {step}. Set FASTAPI_BASE_URL in .env to your server's PUBLIC IP/domain")
            print("     e.g. http://203.0.113.10:8000   (must be reachable FROM Lambda)")
            print("     After setting it, re-run:  python scripts/setup_aws.py --only lambda")
            step += 1

        print(f"\n  {step}. Start the FastAPI server (on a machine Lambda can reach):")
        print("     uvicorn api.main:app --host 0.0.0.0 --port 8000")
        step += 1

        print(f"\n  {step}. Run alpha-pipeline ingest to populate DuckDB and upload to S3:")
        print("     cd ../alpha-pipeline/alpha-pipeline")
        print("     python main.py ingest")
        print(f"     # uploads prices.duckdb → s3://{duckdb_s3_bucket}/data/prices.duckdb")
        step += 1

        print(f"\n  {step}. Build and deploy the thin Lambda package:")
        print("     cd ../market-anomaly-agent")
        print("     python scripts/build_lambda.py")
        print("     # installs slim deps, zips, uploads to S3, updates Lambda")
        step += 1

        print(f"\n  {step}. Test the Lambda function:")
        print(f"     aws lambda invoke --function-name {function_name} \\")
        print('       --payload \'{"action":"health_check"}\' /tmp/resp.json')
        print("     cat /tmp/resp.json")
        step += 1

        print(f"\n  {step}. Force a test scan (bypass market hours):")
        print(f"     aws lambda invoke --function-name {function_name} \\")
        print('       --payload \'{"action":"scan","force":true}\' /tmp/scan.json')
        print("     cat /tmp/scan.json")
        step += 1

        print("\n  ✓ EventBridge will trigger Lambda automatically every 15 min")
        print("    Mon–Fri 14:00–21:45 UTC (market hours guard: 14:30–21:00).")
    print("="*60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
