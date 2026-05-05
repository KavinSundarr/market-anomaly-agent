"""
scripts/check.py
----------------
Quick sanity-check for the market-anomaly-agent setup.
Run from the market-anomaly-agent directory:

    python scripts/check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PASS = "  [OK]  "
FAIL = "  [FAIL]"
WARN = "  [WARN]"

errors = 0


def ok(msg):
    print(f"{PASS} {msg}")


def fail(msg):
    global errors
    errors += 1
    print(f"{FAIL} {msg}")


def warn(msg):
    print(f"{WARN} {msg}")


print()
print("=" * 55)
print("  market-anomaly-agent — setup check")
print("=" * 55)

# ── 1. Config loads ───────────────────────────────────────
print("\n[1] Config")
try:
    from src.config import IS_LAMBDA, get_settings
    cfg = get_settings()
    ok("src.config imported")
except Exception as e:
    fail(f"src.config import failed: {e}")
    sys.exit(1)

print(f"     IS_LAMBDA            : {IS_LAMBDA}")
print(f"     anthropic_key_set    : {cfg.anthropic_api_key_set}")
print(f"     news_key_set         : {cfg.news_api_key_set}")
print(f"     aws_creds_explicit   : {cfg.aws_credentials_explicit}")
print(f"     sns_configured       : {cfg.sns_configured}")
print(f"     duckdb_path          : {cfg.resolved_duckdb_path}")
print(f"     fastapi_base_url     : {cfg.fastapi_base_url}")
print(f"     s3_bucket_name       : {cfg.s3_bucket_name}")
print(f"     dynamodb_table_name  : {cfg.dynamodb_table_name}")

if not cfg.anthropic_api_key_set:
    fail("ANTHROPIC_API_KEY not set in .env")
else:
    ok("ANTHROPIC_API_KEY present")

if not cfg.news_api_key_set:
    warn("NEWS_API_KEY not set — fetch_news tool will fail")
else:
    ok("NEWS_API_KEY present")

if not cfg.aws_credentials_explicit:
    warn("AWS credentials not explicit in .env — boto3 will use default chain")
else:
    ok("AWS credentials present")

api_key = cfg.api_key
if not api_key or api_key == "paste_your_api_key_here":
    fail("API_KEY not set in .env  (generate: python -c \"import secrets; print(secrets.token_hex(32))\")")
else:
    ok("API_KEY present")

inv_key = cfg.investigation_api_key
if not inv_key or inv_key == "paste_your_investigation_key_here":
    warn("INVESTIGATION_API_KEY not set — Lambda cannot call /investigate")
else:
    ok("INVESTIGATION_API_KEY present")

if cfg.fastapi_base_url == "http://localhost:8000":
    warn("FASTAPI_BASE_URL is localhost — Lambda won't reach it from AWS")
else:
    ok(f"FASTAPI_BASE_URL = {cfg.fastapi_base_url}")

# ── 2. DuckDB file exists ─────────────────────────────────
print("\n[2] DuckDB")
db_path = cfg.resolved_duckdb_path
if db_path.exists():
    size_mb = db_path.stat().st_size / (1024 * 1024)
    ok(f"prices.duckdb found ({size_mb:.1f} MB)")
else:
    fail(
        f"prices.duckdb NOT found at {db_path}\n"
        "       Run: cd ../alpha-pipeline/alpha-pipeline && python main.py ingest"
    )

# ── 3. List tickers ───────────────────────────────────────
print("\n[3] Tickers in DB")
if db_path.exists():
    try:
        from src.data import list_tickers
        tickers = list_tickers(db_path)
        if tickers:
            ok(f"{len(tickers)} tickers: {', '.join(tickers)}")
        else:
            fail("DB exists but has 0 tickers — run ingest again")
    except Exception as e:
        fail(f"list_tickers failed: {e}")
else:
    warn("Skipping — DuckDB file missing")

# ── 4. Detector dry-run ───────────────────────────────────
print("\n[4] Detector (first ticker only)")
if db_path.exists() and tickers:
    try:
        from src.data import load_bars
        from src.detector import run_all_detectors
        ticker = tickers[0]
        df = load_bars(ticker, lookback=60, db_path=db_path)
        anomalies = run_all_detectors(ticker, df)
        ok(f"{ticker}: {len(df)} bars loaded, {len(anomalies)} anomalies detected")
    except Exception as e:
        fail(f"Detector failed for {ticker}: {e}")
else:
    warn("Skipping — no tickers available")

# ── 5. AWS connectivity (optional) ───────────────────────
print("\n[5] AWS connectivity")
try:
    import boto3
    import botocore.exceptions

    kw = {"region_name": cfg.aws_region}
    if cfg.aws_credentials_explicit:
        kw["aws_access_key_id"]     = cfg.aws_access_key_id
        kw["aws_secret_access_key"] = cfg.aws_secret_access_key
    session = boto3.Session(**kw)

    # STS — who am I?
    sts = session.client("sts")
    identity = sts.get_caller_identity()
    ok(f"AWS auth OK — account {identity['Account']}, user {identity['Arn'].split('/')[-1]}")

    # S3 reports bucket
    s3 = session.client("s3")
    try:
        s3.head_bucket(Bucket=cfg.s3_bucket_name)
        ok(f"S3 reports bucket exists: {cfg.s3_bucket_name}")
    except botocore.exceptions.ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "404":
            warn(f"S3 reports bucket not found: {cfg.s3_bucket_name}  (run setup_aws.py)")
        else:
            fail(f"S3 reports bucket error: {e}")

    # S3 DuckDB bucket
    try:
        s3.head_bucket(Bucket=cfg.duckdb_s3_bucket)
        ok(f"S3 DuckDB bucket exists: {cfg.duckdb_s3_bucket}")
    except botocore.exceptions.ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "404":
            warn(f"S3 DuckDB bucket not found: {cfg.duckdb_s3_bucket}  (run setup_aws.py)")
        else:
            fail(f"S3 DuckDB bucket error: {e}")

    # DynamoDB table
    ddb = session.client("dynamodb")
    try:
        ddb.describe_table(TableName=cfg.dynamodb_table_name)
        ok(f"DynamoDB table exists: {cfg.dynamodb_table_name}")
    except botocore.exceptions.ClientError as e:
        if e.response["Error"]["Code"] == "ResourceNotFoundException":
            warn(f"DynamoDB table not found: {cfg.dynamodb_table_name}  (run setup_aws.py)")
        else:
            fail(f"DynamoDB error: {e}")

    # SNS topic
    if cfg.sns_configured:
        sns = session.client("sns")
        try:
            sns.get_topic_attributes(TopicArn=cfg.sns_topic_arn)
            ok(f"SNS topic exists: {cfg.sns_topic_arn.split(':')[-1]}")
        except botocore.exceptions.ClientError as e:
            fail(f"SNS topic not found: {e}")
    else:
        warn("SNS_TOPIC_ARN not set — no alerts will fire")

    # Lambda function
    lmb = session.client("lambda")
    fn  = cfg.lambda_function_name
    try:
        resp = lmb.get_function(FunctionName=fn)
        state = resp["Configuration"].get("State", "?")
        runtime = resp["Configuration"].get("Runtime", "?")
        ok(f"Lambda function exists: {fn}  (state={state}, runtime={runtime})")
    except botocore.exceptions.ClientError as e:
        if e.response["Error"]["Code"] == "ResourceNotFoundException":
            warn(f"Lambda function not found: {fn}  (run setup_aws.py)")
        else:
            fail(f"Lambda error: {e}")

except ImportError:
    warn("boto3 not installed — skipping AWS checks")
except botocore.exceptions.NoCredentialsError:
    fail("No AWS credentials found — check .env or ~/.aws/credentials")
except Exception as e:
    fail(f"AWS check failed: {e}")

# ── Summary ───────────────────────────────────────────────
print()
print("=" * 55)
if errors == 0:
    print("  All checks passed!")
else:
    print(f"  {errors} error(s) found — fix the [FAIL] items above.")
print("=" * 55)
print()
sys.exit(0 if errors == 0 else 1)
