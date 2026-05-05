"""
scripts/build_lambda.py
-----------------------
Cross-platform Lambda deployment helper (works on Windows, macOS, Linux).

What it does
~~~~~~~~~~~~
1. Creates a fresh ``lambda_build/`` directory inside ``market-anomaly-agent/``.
2. Installs ONLY the 5 slim dependencies that Lambda needs (no LangChain /
   LangGraph / Anthropic SDK — those are too large and run on the FastAPI server):
     - boto3        (S3 download, already in Lambda runtime but pin for safety)
     - duckdb       (~25 MB)
     - pandas       (~50 MB)
     - numpy        (~25 MB)
     - scikit-learn (~35 MB)
3. Copies the 5 ``src/`` modules Lambda actually imports:
     - src/__init__.py
     - src/config.py
     - src/data.py
     - src/detector.py
     - src/models.py
     - src/lambda_handler.py     (root of project so Lambda finds it directly)
4. Zips everything into ``lambda_build/lambda_thin.zip``.
5. Uploads the zip to S3 (``s3://<S3_BUCKET_NAME>/lambda/lambda_thin.zip``).
6. Updates the Lambda function code via AWS API.

Usage (from market-anomaly-agent/ directory)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    python scripts/build_lambda.py

Optional flags
~~~~~~~~~~~~~~
    --skip-install      Skip pip install (use existing lambda_build/ contents)
    --skip-upload       Build the zip but do NOT upload to S3 or update Lambda
    --function-name     Override LAMBDA_FUNCTION_NAME from .env
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent          # market-anomaly-agent/
_BUILD_DIR    = _PROJECT_ROOT / "lambda_build"
_ZIP_PATH     = _BUILD_DIR / "lambda_thin.zip"

# Source modules Lambda needs (relative to project root)
_SRC_MODULES = [
    "src/__init__.py",
    "src/config.py",
    "src/data.py",
    "src/detector.py",
    "src/models.py",
]

# Slim dependency set — everything Lambda needs, nothing it doesn't
_SLIM_DEPS = [
    "boto3",
    "duckdb",
    "pandas",
    "numpy",
    "scikit-learn",
    "pydantic",
    "pydantic-settings",
    "python-dotenv",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    """Run a subprocess command and raise on non-zero exit."""
    print(f"  » {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"ERROR: command exited with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)


def _load_env() -> dict[str, str]:
    """Load .env file from project root and return a dict of values."""
    env_file = _PROJECT_ROOT / ".env"
    values: dict[str, str] = {}
    if not env_file.exists():
        print(f"WARNING: {env_file} not found — relying on real environment variables.")
        return values
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip()
    # Merge into os.environ so boto3 picks them up
    for k, v in values.items():
        if k not in os.environ:
            os.environ[k] = v
    return values


# ---------------------------------------------------------------------------
# Build steps
# ---------------------------------------------------------------------------


def step_clean() -> None:
    print("\n[1/5] Cleaning lambda_build/ ...")
    if _BUILD_DIR.exists():
        shutil.rmtree(_BUILD_DIR)
    _BUILD_DIR.mkdir(parents=True)
    print(f"      Created {_BUILD_DIR}")


def step_install() -> None:
    print("\n[2/5] Installing slim dependencies ...")
    _run(
        [
            sys.executable, "-m", "pip", "install",
            "--target", str(_BUILD_DIR),
            "--upgrade",
            "--no-cache-dir",
        ]
        + _SLIM_DEPS,
        cwd=_PROJECT_ROOT,
    )


def step_copy_src() -> None:
    print("\n[3/5] Copying src/ modules ...")
    for rel in _SRC_MODULES:
        src = _PROJECT_ROOT / rel
        dst = _BUILD_DIR / rel
        if not src.exists():
            print(f"      WARNING: {src} not found — skipping.")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"      {src.name} → {dst}")

    # lambda_handler.py lives in src/ but Lambda expects it at the root
    # so that the handler string "lambda_handler.handler" resolves.
    lh_src = _PROJECT_ROOT / "src" / "lambda_handler.py"
    lh_dst = _BUILD_DIR / "lambda_handler.py"
    if lh_src.exists():
        shutil.copy2(lh_src, lh_dst)
        print(f"      lambda_handler.py → root of zip")
    else:
        print("      WARNING: src/lambda_handler.py not found.")


def step_zip() -> None:
    print(f"\n[4/5] Creating zip → {_ZIP_PATH} ...")
    with zipfile.ZipFile(_ZIP_PATH, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for file_path in sorted(_BUILD_DIR.rglob("*")):
            if file_path.suffix in (".pyc",) or "__pycache__" in file_path.parts:
                continue
            if file_path == _ZIP_PATH:
                continue
            arcname = file_path.relative_to(_BUILD_DIR)
            zf.write(file_path, arcname)

    size_mb = _ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"      Zip size: {size_mb:.1f} MB")

    if size_mb > 250:
        print(
            f"\n  WARNING: zip exceeds Lambda's 250 MB limit ({size_mb:.1f} MB).\n"
            "  Consider removing test files or splitting into a Lambda Layer.\n"
        )
    elif size_mb > 50:
        print(
            f"  NOTE: zip is {size_mb:.1f} MB — must upload via S3 (direct limit is 50 MB)."
        )


def step_deploy(function_name: str, s3_bucket: str) -> None:
    print(f"\n[5/5] Deploying to Lambda ({function_name}) via S3 ({s3_bucket}) ...")

    import boto3  # noqa: PLC0415

    env = _load_env()
    session = boto3.Session(
        aws_access_key_id     = os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key = os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name           = os.environ.get("AWS_REGION", "us-east-1"),
    )
    s3_client     = session.client("s3")
    lambda_client = session.client("lambda")

    s3_key = "lambda/lambda_thin.zip"
    print(f"      Uploading {_ZIP_PATH.name} → s3://{s3_bucket}/{s3_key} ...")
    s3_client.upload_file(str(_ZIP_PATH), s3_bucket, s3_key)
    print("      Upload complete.")

    print(f"      Updating Lambda function code ...")
    resp = lambda_client.update_function_code(
        FunctionName = function_name,
        S3Bucket     = s3_bucket,
        S3Key        = s3_key,
        Publish      = True,
    )
    version = resp.get("Version", "?")
    print(f"      Lambda updated — version {version}")

    # Also update the Lambda environment variables so FASTAPI_BASE_URL etc. are current
    fastapi_url = os.environ.get("FASTAPI_BASE_URL", "")
    inv_key     = os.environ.get("INVESTIGATION_API_KEY", "")
    ddb_table   = os.environ.get("DYNAMODB_TABLE_NAME", "anomaly-history")
    sns_arn     = os.environ.get("SNS_TOPIC_ARN", "")
    s3_reports  = os.environ.get("S3_BUCKET_NAME", "market-anomaly-reports")
    duckdb_s3b  = os.environ.get("DUCKDB_S3_BUCKET", "alpha-pipeline-duckdb")
    duckdb_s3k  = os.environ.get("DUCKDB_S3_KEY", "data/prices.duckdb")
    threshold   = os.environ.get("SEVERITY_ALERT_THRESHOLD", "7.0")
    inv_thresh  = os.environ.get("INVESTIGATE_SEVERITY_THRESHOLD", "4.0")

    env_vars = {
        k: v for k, v in {
            "FASTAPI_BASE_URL":                 fastapi_url,
            "INVESTIGATION_API_KEY":            inv_key,
            "DYNAMODB_TABLE_NAME":              ddb_table,
            "SNS_TOPIC_ARN":                    sns_arn,
            "S3_BUCKET_NAME":                   s3_reports,
            "DUCKDB_S3_BUCKET":                 duckdb_s3b,
            "DUCKDB_S3_KEY":                    duckdb_s3k,
            "SEVERITY_ALERT_THRESHOLD":         threshold,
            "INVESTIGATE_SEVERITY_THRESHOLD":   inv_thresh,
        }.items()
        if v  # skip blank values
    }

    if env_vars:
        lambda_client.update_function_configuration(
            FunctionName = function_name,
            Environment  = {"Variables": env_vars},
        )
        print(f"      Lambda env vars updated ({', '.join(env_vars.keys())})")

    print("\n  ✓ Deployment complete.")
    print(f"  Function: {function_name}")
    print(f"  Version:  {version}")
    print(
        "\n  Test with:\n"
        f"    aws lambda invoke --function-name {function_name} "
        '--payload \'{"action":"health_check"}\' /tmp/resp.json && cat /tmp/resp.json'
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and deploy the thin Lambda package for market-anomaly-agent."
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip install (reuse existing lambda_build/ site-packages).",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Build the zip locally but do not upload to S3 or update Lambda.",
    )
    parser.add_argument(
        "--function-name",
        default=None,
        help="Override the Lambda function name (default: LAMBDA_FUNCTION_NAME from .env).",
    )
    args = parser.parse_args()

    env = _load_env()

    function_name = (
        args.function_name
        or os.environ.get("LAMBDA_FUNCTION_NAME", "market-anomaly-scanner")
    )
    s3_bucket = os.environ.get("S3_BUCKET_NAME", "market-anomaly-reports")

    print("=" * 60)
    print("  market-anomaly-agent — Lambda build script")
    print("=" * 60)
    print(f"  Build dir     : {_BUILD_DIR}")
    print(f"  Zip path      : {_ZIP_PATH}")
    print(f"  Function name : {function_name}")
    print(f"  S3 bucket     : {s3_bucket}")
    print(f"  Skip install  : {args.skip_install}")
    print(f"  Skip upload   : {args.skip_upload}")

    if not args.skip_install:
        step_clean()
        step_install()
    else:
        if not _BUILD_DIR.exists():
            print("ERROR: --skip-install requested but lambda_build/ does not exist.", file=sys.stderr)
            sys.exit(1)
        print("\n[1/5] Clean — SKIPPED (--skip-install)")
        print("[2/5] Install — SKIPPED (--skip-install)")

    step_copy_src()
    step_zip()

    if not args.skip_upload:
        step_deploy(function_name, s3_bucket)
    else:
        print("\n[5/5] Deploy — SKIPPED (--skip-upload)")
        print(f"\n  Zip ready at: {_ZIP_PATH}")


if __name__ == "__main__":
    main()
