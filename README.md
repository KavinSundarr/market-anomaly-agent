# Market Anomaly Agent

An autonomous AI agent that detects and investigates unusual market activity using three complementary statistical methods. The agent continuously scans a portfolio of stocks, flags anomalies, and deploys a LangGraph ReAct loop to produce a written investment-grade report — all without human intervention.

This is **Project 2** in a two-part quant system. [Project 1 (alpha-pipeline)](../alpha-pipeline) ingests daily OHLCV data into DuckDB; this project consumes that database and acts on what it finds.

---

## Architecture

```mermaid
flowchart TD
    AP["🗄️ alpha-pipeline\n(Project 1)\nDaily OHLCV ingest"] -->|prices.duckdb| S3_DB[(S3: alpha-pipeline-duckdb)]

    EB["⏰ EventBridge\nScheduler\ncron(0 22 * * MON-FRI)"] -->|triggers| LMB

    subgraph AWS Lambda ["☁️ AWS Lambda  (thin detector)"]
        LMB["lambda_handler.py"] -->|download| S3_DB
        LMB -->|run detectors| DET["Z-score\nCUSUM\nIsolation Forest"]
        DET -->|severity ≥ threshold| POST["POST /investigate"]
    end

    subgraph FastAPI Server ["🖥️ FastAPI Server  (agent host)"]
        POST --> INV["POST /investigate"]
        INV --> AG["LangGraph ReAct Agent\n(Claude claude-sonnet-4-5)"]
        AG --> T1["🔧 fetch_news\n(NewsAPI + TextBlob)"]
        AG --> T2["🔧 check_macro\n(yfinance: VIX, SPY, sector)"]
        AG --> T3["🔧 query_signals\n(RSI, momentum, volatility)"]
        AG --> T4["🔧 score_severity\n(0–10 revised score)"]
        AG --> T5["🔧 generate_report\n(markdown + charts)"]
    end

    T5 -->|report .md| S3_RPT[(S3: market-anomaly-reports)]
    T5 -->|record| DDB[(DynamoDB: anomaly-history)]
    T5 -->|severity ≥ 7.0| SNS["📧 SNS Alert\n(email / webhook)"]

    S3_RPT --> UI["📊 Streamlit Dashboard\n(ui/app.py :8501)"]
    DDB --> UI
    FastAPI Server -->|REST + WebSocket| UI
```

---

## How the Agent Investigates

When Lambda detects an anomaly above the severity threshold it POSTs to `POST /investigate`. Here is what happens step-by-step, using a real AAPL example from 2024-03-15 (a 5.4% drop on 3.8× volume):

**Step 1 — Receive the anomaly**

The FastAPI endpoint reconstructs an `Anomaly` dataclass from the request:
```
ticker=AAPL, type=zscore, severity=7.2, price_move=-5.4%, volume_ratio=3.8x
```

**Step 2 — Agent begins the ReAct loop**

The LangGraph graph starts at the `agent` node. Claude receives a system prompt describing its role as a market analyst and the full anomaly context. It reasons: *"A 5.4% single-day drop with 3.8× normal volume is unusual. I should check recent news, macro conditions, and technical signals before scoring severity."*

**Step 3 — fetch_news**

The agent calls `fetch_news(ticker="AAPL", days_back=3)`. NewsAPI returns 8 articles. TextBlob sentiment analysis scores the batch at −0.42 (bearish). Top headline: *"Apple faces antitrust scrutiny in EU over App Store practices."*

**Step 4 — check_macro**

The agent calls `check_macro(ticker="AAPL")`. yfinance returns: VIX = 22.4 (elevated), SPY −1.8% on the day, XLK (tech sector ETF) −2.3%. The agent notes the broad market was also down, providing partial context.

**Step 5 — query_signals**

The agent calls `query_signals(ticker="AAPL", timestamp="2024-03-15", window=5)`. DuckDB returns: RSI = 24.1 (oversold), momentum = −0.083 (negative 20-day ROC), volatility = 0.32 (elevated). The 5-day prior signal snapshot shows deteriorating momentum.

**Step 6 — score_severity**

The agent calls `score_severity(...)` with all gathered context. It reasons: *"EU antitrust is a known multi-year risk, not a one-off shock. RSI of 24 suggests possible mean-reversion bounce. Market was broadly down. Revised severity: 6.8 (HIGH, not CRITICAL)."*

**Step 7 — generate_report**

The agent calls `generate_report(...)`, producing a ~600-word markdown report:
```markdown
# AAPL Anomaly Investigation — 2024-03-15

## Executive Summary
AAPL fell 5.4% on 3.8× normal volume, driven by EU antitrust news in a
broadly risk-off market. RSI at 24 suggests near-term oversold conditions.
Revised severity: 6.8/10 (HIGH).

## Evidence
- **News trigger**: EU App Store antitrust inquiry (negative sentiment −0.42)
- **Macro**: SPY −1.8%, XLK −2.3%, VIX 22.4 (elevated but not extreme)
- **Technicals**: RSI 24.1 (oversold), momentum −8.3%, volatility 0.32
...
```

**Step 8 — Persist and notify**

The report is uploaded to S3, a DynamoDB record is written, and if severity ≥ 7.0 an SNS alert fires to subscribed emails.

---

## Quick Start

### Option A — Docker (recommended)

```bash
# 1. Clone and enter the project
git clone https://github.com/KavinSundarr/market-anomaly-agent
cd market-anomaly-agent

# 2. Copy and fill in your .env
cp .env.example .env   # add your API keys

# 3. Start everything
docker compose up --build

# FastAPI:   http://localhost:8000
# Dashboard: http://localhost:8501
```

### Option B — Local Python

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Verify your setup
python scripts/check.py

# 3. Start the FastAPI server (Terminal 1)
uvicorn api.main:app --reload --port 8000

# 4. Start the Streamlit dashboard (Terminal 2)
streamlit run ui/app.py

# 5. Open http://localhost:8501
```

---

## Project Layout

```
market-anomaly-agent/
├── src/
│   ├── agent.py          # LangGraph ReAct agent (5 tools)
│   ├── aws.py            # S3 / DynamoDB / SNS helpers
│   ├── config.py         # Pydantic settings (reads .env)
│   ├── data.py           # DuckDB + yfinance data layer
│   ├── detector.py       # Z-score, CUSUM, Isolation Forest
│   ├── lambda_handler.py # AWS Lambda entry point
│   └── models.py         # Anomaly / ScanResult dataclasses
├── api/
│   └── main.py           # FastAPI app (REST + WebSocket)
├── ui/
│   └── app.py            # 4-page Streamlit dashboard
├── scripts/
│   ├── build_lambda.py   # Package and deploy Lambda ZIP
│   ├── check.py          # Setup verification
│   ├── inject_anomaly.py # Plant a demo anomaly in DuckDB
│   └── setup_aws.py      # Provision all AWS resources
├── tests/
│   ├── conftest.py           # Shared fixtures (synthetic OHLCV + moto AWS)
│   ├── test_detectors.py     # Unit tests for all three detectors
│   ├── test_aws.py           # Moto-mocked S3 / DynamoDB / SNS tests
│   └── test_integration.py   # End-to-end pipeline tests
├── Dockerfile.api        # FastAPI container
├── Dockerfile.ui         # Streamlit container
├── docker-compose.yml    # Full stack orchestration
├── .env                  # Secrets (never commit)
└── requirements.txt
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Claude API key from console.anthropic.com |
| `NEWS_API_KEY` | Yes | NewsAPI.org key (free tier: 100 req/day) |
| `API_KEY` | Yes | FastAPI auth key for `/scan`, `/anomalies` |
| `INVESTIGATION_API_KEY` | Yes | Key Lambda uses to call `/investigate` |
| `AWS_ACCESS_KEY_ID` | Yes | AWS credentials (or use IAM role) |
| `AWS_SECRET_ACCESS_KEY` | Yes | AWS credentials |
| `AWS_REGION` | Yes | e.g. `us-east-1` |
| `S3_BUCKET_NAME` | Yes | Bucket for investigation reports |
| `DYNAMODB_TABLE_NAME` | Yes | Table for anomaly history |
| `SNS_TOPIC_ARN` | No | SNS topic for alert emails |
| `FASTAPI_BASE_URL` | Yes | Public URL of FastAPI server (Lambda callback) |
| `DUCKDB_S3_BUCKET` | Yes | S3 bucket where alpha-pipeline stores DuckDB |
| `SEVERITY_ALERT_THRESHOLD` | No | SNS fire threshold, default `7.0` |
| `INVESTIGATE_SEVERITY_THRESHOLD` | No | Auto-investigate threshold, default `4.0` |
| `CLAUDE_MODEL` | No | Model string, default `claude-sonnet-4-5` |

---

## AWS Setup

```bash
# Provision all AWS resources (S3, DynamoDB, SNS, Lambda, IAM role, EventBridge)
python scripts/setup_aws.py

# Build and deploy the Lambda ZIP
python scripts/build_lambda.py

# Run the setup verification checklist
python scripts/check.py
```

The `setup_aws.py` script creates:

- **S3** — `market-anomaly-reports` (report storage) + `alpha-pipeline-duckdb` (DuckDB source)
- **DynamoDB** — `anomaly-history` (ticker PK, timestamp SK)
- **SNS** — `anomaly-alerts` topic (subscribe your email at AWS Console → SNS → Topics)
- **Lambda** — `market-anomaly-scanner` with IAM policy for DuckDB S3 read + DynamoDB write
- **EventBridge** — cron rule firing at 22:00 UTC Mon–Fri (after NYSE close)

---

## Detector Reference

| Method | What it detects | Key parameter | Speed |
|---|---|---|---|
| **Z-score** | Single-bar price or volume spike | `ZSCORE_THRESHOLD = 3.0σ` | Fast (O(n)) |
| **CUSUM** | Sustained directional drift | `CUSUM_THRESHOLD = 4.0σ` | Fast (O(n)) |
| **Isolation Forest** | Multivariate structural outliers | `IF_WINDOW = 30 bars` | Medium (retrain every 5 bars) |

All three run on every scan. Results are merged and sorted by severity descending before the highest-severity anomaly is sent to the agent.

---

## API Reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| GET | `/health` | None | Liveness probe |
| POST | `/scan` | `X-API-Key` | Scan all tickers, return anomaly list |
| GET | `/anomalies` | `X-API-Key` | Paginated history from DynamoDB |
| POST | `/investigate` | `X-Investigation-Key` | Trigger agent investigation |
| GET | `/report/{ticker}/{ts}` | `X-API-Key` | Fetch investigation report |
| WS | `/ws/scan` | `?api_key=` | Live scan progress via WebSocket |

---

## Demo Script

This is the standard walkthrough for interviews and live demos.

```bash
# Step 1: Verify setup
python scripts/check.py

# Step 2: Plant a 4σ anomaly on AAPL
python scripts/inject_anomaly.py --ticker AAPL --sigma 4.5

# Step 3: Launch the stack
uvicorn api.main:app --reload --port 8000 &
streamlit run ui/app.py

# Step 4: In the dashboard...
#   → Live Scanner → "Run Scan"
#   → AAPL appears with severity ~7/10
#   → Click "🔬 Investigate"
#   → Watch the agent reason through news, macro, and signals in real time
#   → Report appears in "Investigation Report" page

# Step 5: Restore the original data
python scripts/inject_anomaly.py --restore --ticker AAPL
```

---

## Example Investigation Reports

### Example 1 — AAPL Z-score (severity 6.8 / HIGH)

**Summary**: AAPL fell 5.4% on 3.8× volume. EU antitrust news was the primary catalyst in a broadly risk-off session (SPY −1.8%, VIX 22.4). RSI reached oversold territory at 24.1. Revised severity 6.8/10. Recommend monitoring for mean-reversion bounce over 3–5 sessions.

### Example 2 — NVDA CUSUM drift (severity 8.1 / HIGH)

**Summary**: NVDA gained 16.4% over 8 consecutive sessions, triggering CUSUM on the 8th bar. Catalyst: FY2024 Q4 earnings — data center revenue beat by 22%. Momentum reading +0.19 (strong). VIX compressed to 14.8. Revised severity 8.1/10. The move was fundamentally justified but the speed of acceleration warrants position-sizing review.

### Example 3 — AMZN Isolation Forest (severity 5.3 / MEDIUM)

**Summary**: AMZN's feature vector (returns, volume, intraday range, momentum) was a significant multivariate outlier despite a modest +2.1% close. The anomaly stemmed from an unusually wide intraday range (H-L spread 4.3%, vs 1.2% avg) combined with 2.7× volume and RSI divergence. No major news catalyst found. Revised severity 5.3/10. Likely reflects large institutional repositioning pre-earnings.

---

## Running Tests

```bash
# Install test dependencies
pip install pytest moto boto3 duckdb

# Run all tests (no AWS credentials required — moto mocks everything)
pytest

# With coverage report
pip install pytest-cov
pytest --cov=src --cov-report=term-missing

# Run a specific test class
pytest tests/test_detectors.py::TestDetectZscore -v
```

---

## Related Projects

- **[alpha-pipeline](https://github.com/KavinSundarr/alpha-pipeline)** — the upstream quant data pipeline this project depends on. Ingests daily OHLCV data for 10 tickers into a DuckDB database, computes RSI / momentum / volatility features, and runs a vectorised SMA-crossover backtest. This project reads `prices.duckdb` produced by alpha-pipeline, either locally or via S3.

---

## Licence

MIT. Built as a portfolio project demonstrating autonomous agent design, quantitative anomaly detection, and production-grade AWS deployment.
