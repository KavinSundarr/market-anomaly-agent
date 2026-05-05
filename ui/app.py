"""
ui/app.py
---------
Streamlit dashboard for market-anomaly-agent.

Pages
~~~~~
1. Live Scanner      — trigger POST /scan, colour-coded severity table
2. Investigation Report — markdown report from S3 with inline images
3. Anomaly History   — Plotly timeline + filterable table (30 days)
4. System Health     — CloudWatch-style metrics + AWS service status

Run
~~~
    streamlit run ui/app.py
    # or from project root:
    streamlit run ui/app.py --server.port 8501
"""

import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap — load .env from project root
# ─────────────────────────────────────────────────────────────────────────────

_UI_DIR      = Path(__file__).resolve().parent
_PROJECT_ROOT = _UI_DIR.parent
load_dotenv(_PROJECT_ROOT / ".env", override=False)

sys.path.insert(0, str(_PROJECT_ROOT))

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

API_BASE_URL: str = os.environ.get("FASTAPI_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY:      str = os.environ.get("API_KEY", "")
_HDR: Dict[str, str] = {"X-API-Key": API_KEY} if API_KEY else {}

# ─────────────────────────────────────────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────────────────────────────────────────


def _get(path: str, params: Optional[Dict] = None, timeout: int = 30) -> Any:
    url  = f"{API_BASE_URL}{path}"
    resp = requests.get(url, headers=_HDR, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _post(path: str, body: Optional[Dict] = None, timeout: int = 360) -> Any:
    url  = f"{API_BASE_URL}{path}"
    resp = requests.post(url, headers=_HDR, json=body, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ─────────────────────────────────────────────────────────────────────────────
# Severity helpers
# ─────────────────────────────────────────────────────────────────────────────


def _sev_color(score: float) -> str:
    if score > 7:
        return "#e74c3c"   # red
    if score > 4:
        return "#f39c12"   # amber
    return "#27ae60"       # green


def _sev_badge(score: float) -> str:
    color = _sev_color(score)
    if score > 7:
        label = "CRITICAL"
    elif score > 4:
        label = "MEDIUM"
    else:
        label = "LOW"
    return (
        f'<span style="background:{color};color:#fff;padding:2px 8px;'
        f'border-radius:4px;font-size:0.8em;font-weight:bold">{label}</span>'
    )


def _style_severity_cell(val: float) -> str:
    """Pandas Styler callback for severity_score column."""
    bg = _sev_color(val) + "33"   # 20% opacity
    fg = _sev_color(val)
    return f"background-color:{bg};color:{fg};font-weight:bold"


# ─────────────────────────────────────────────────────────────────────────────
# Cached data fetchers  (5-minute TTL on all DynamoDB-backed calls)
# ─────────────────────────────────────────────────────────────────────────────


@st.cache_data(ttl=300, show_spinner=False)
def fetch_history() -> List[Dict]:
    try:
        return _get("/history", timeout=20)
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def fetch_anomalies(ticker: str, limit: int = 100) -> List[Dict]:
    try:
        return _get(f"/anomalies/{ticker}", params={"limit": limit}, timeout=20)
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def fetch_report(ticker: str, date: str, anomaly_type: str = "zscore") -> Optional[str]:
    try:
        data = _get(f"/report/{ticker}/{date}", params={"anomaly_type": anomaly_type}, timeout=30)
        return data.get("report_markdown", "")
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_health() -> Dict:
    try:
        return _get("/health", timeout=5)
    except Exception:
        return {"status": "offline"}


@st.cache_data(ttl=60, show_spinner=False)
def check_aws_services() -> Dict[str, Tuple[bool, str]]:
    """Return {service_name: (ok, message)} for S3, DynamoDB, SNS."""
    results: Dict[str, Tuple[bool, str]] = {}
    try:
        import boto3
        import botocore.exceptions

        s3_bucket = os.environ.get("S3_BUCKET_NAME",   "market-anomaly-reports")
        ddb_table  = os.environ.get("DYNAMODB_TABLE_NAME", "anomaly-history")
        sns_arn    = os.environ.get("SNS_TOPIC_ARN",   "")
        region     = os.environ.get("AWS_REGION",      "us-east-1")
        key_id     = os.environ.get("AWS_ACCESS_KEY_ID",     "")
        secret     = os.environ.get("AWS_SECRET_ACCESS_KEY", "")

        session = boto3.Session(
            aws_access_key_id     = key_id or None,
            aws_secret_access_key = secret or None,
            region_name           = region,
        )

        for label, check_fn in [
            ("S3",       lambda: session.client("s3").head_bucket(Bucket=s3_bucket)),
            ("DynamoDB", lambda: session.client("dynamodb").describe_table(TableName=ddb_table)),
            ("SNS",      lambda: session.client("sns").get_topic_attributes(TopicArn=sns_arn)
                         if sns_arn else (_ for _ in ()).throw(ValueError("ARN not set"))),
        ]:
            try:
                check_fn()
                results[label] = (True, "")
            except Exception as exc:
                results[label] = (False, str(exc)[:80])

    except ImportError:
        for svc in ("S3", "DynamoDB", "SNS"):
            results[svc] = (False, "boto3 not installed")
    return results


def _api_online() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Manual investigation helper — calls POST /investigate
# ─────────────────────────────────────────────────────────────────────────────


def _run_investigate(
    ticker:    str,
    score:     float,
    atype:     str,
    timestamp: str,
    details:   Optional[Dict] = None,
) -> None:
    """Call POST /investigate synchronously and show the result in the UI."""
    payload = {
        "ticker":       ticker.upper(),
        "anomaly_type": atype,
        "severity":     score,
        "timestamp":    timestamp if "T" in timestamp else timestamp + "T00:00:00",
        "details":      details or {},
    }
    with st.spinner(f"🔬 Investigating **{ticker}** … (AI agent is researching — this takes ~1 minute)"):
        try:
            result = _post("/investigate", body=payload, timeout=360)
            fetch_history.clear()
            fetch_report.clear()
            s3_url   = result.get("report_s3_url", "")
            duration = result.get("duration_seconds", 0)
            notified = result.get("sns_notified", False)
            st.success(
                f"✅ Investigation complete in **{duration:.0f} s**"
                + (f" — SNS alert sent" if notified else "")
                + (f"\n\n📄 [Open report in S3]({s3_url})" if s3_url else "")
            )
            # Store so Investigation Report page can load it immediately
            st.session_state["_report_key"] = None   # force cache refresh
        except requests.exceptions.Timeout:
            st.error("Investigation timed out after 6 minutes.")
        except requests.exceptions.HTTPError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text[:300]}")
        except Exception as exc:
            st.error(f"Investigation failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared dialog — show full investigation report in a modal
# ─────────────────────────────────────────────────────────────────────────────


@st.dialog("📋 Investigation Report", width="large")
def _report_dialog(ticker: str, date: str, anomaly_type: str, score: float = 0.0) -> None:
    st.caption(f"**{ticker}** · {date} · {anomaly_type}")

    # ── 1. Check session-state cache first (populated by POST /scan response) ──
    md = st.session_state.get("cached_report_markdowns", {}).get(ticker)

    # ── 2. Fall back to S3 via the API ────────────────────────────────────────
    if not md:
        with st.spinner("Loading report from S3 …"):
            md = fetch_report(ticker, date, anomaly_type)

    if md is None or not md.strip():
        st.warning(
            "Report not found in S3 yet.  "
            "Either S3 is not configured or the investigation is still running."
        )
        st.divider()
        st.caption("You can trigger a manual investigation right now:")
        if st.button("🔬 Investigate Now", key=f"dlg_inv_{ticker}", type="primary",
                     use_container_width=True):
            _run_investigate(ticker, score, anomaly_type, date)
        return

    # ── 3. Render markdown; extract and display any image URLs inline ──────────
    img_pattern = re.compile(r"!\[.*?\]\((https?://[^\)]+)\)")
    images  = img_pattern.findall(md)
    clean_md = img_pattern.sub("", md)   # strip img tags from markdown block

    st.markdown(clean_md)

    if images:
        st.divider()
        st.caption("Charts from report:")
        for url in images:
            try:
                st.image(url, use_container_width=True)
            except Exception:
                st.caption(f"[image]({url})")


# ─────────────────────────────────────────────────────────────────────────────
# Page 1 — Live Scanner
# ─────────────────────────────────────────────────────────────────────────────


def page_live_scanner() -> None:
    st.title("🔍 Live Scanner")
    st.caption("Trigger a full anomaly scan across all tracked tickers via the FastAPI backend.")

    # ── Status row ──
    col_btn, col_status, col_last = st.columns([3, 1, 2])

    with col_btn:
        run = st.button("▶  Run Scan Now", type="primary", use_container_width=True)

    online = _api_online()
    col_status.metric("API", "🟢 Online" if online else "🔴 Offline")

    last_ts = st.session_state.get("last_scan_time", "—")
    col_last.metric("Last Scan", last_ts[:19].replace("T", " ") if last_ts != "—" else "—")

    # ── Trigger scan ──
    if run:
        if not online:
            st.error("FastAPI server is not reachable.  Start it with:  `uvicorn api.main:app --host 0.0.0.0 --port 8000`")
        else:
            with st.spinner("Running scan across all tickers … (may take 1–2 minutes)"):
                try:
                    result = _post("/scan", timeout=360)
                    st.session_state["last_scan_result"] = result
                    st.session_state["last_scan_time"]   = datetime.now(timezone.utc).isoformat()
                    fetch_history.clear()   # invalidate cached history
                    n = result.get("anomalies_found", 0)
                    t = result.get("tickers_scanned", 0)
                    d = result.get("scan_duration_seconds", 0)
                    st.success(f"Scan complete — **{n}** anomalies across **{t}** tickers in **{d:.1f} s**")
                    # Cache markdown reports in session state (S3-independent)
                    markdowns = result.get("report_markdowns", {})
                    if markdowns:
                        existing = st.session_state.get("cached_report_markdowns", {})
                        existing.update(markdowns)
                        st.session_state["cached_report_markdowns"] = existing
                    # Cache anomaly type/date metadata for correct S3 key lookup
                    atypes = result.get("anomaly_types", {})
                    adates = result.get("anomaly_dates", {})
                    if atypes:
                        st.session_state.setdefault("cached_anomaly_types", {}).update(atypes)
                    if adates:
                        st.session_state.setdefault("cached_anomaly_dates", {}).update(adates)
                    # Clear stale report fetch cache so fresh S3 reads work
                    fetch_report.clear()
                except requests.exceptions.ConnectionError:
                    st.error("Connection refused.  Is the FastAPI server running?")
                except requests.exceptions.Timeout:
                    st.error("Scan timed out after 6 minutes.")
                except requests.exceptions.HTTPError as exc:
                    if exc.response.status_code == 409:
                        st.warning("A scan is already running — wait for it to finish.")
                    else:
                        st.error(f"API error {exc.response.status_code}: {exc.response.text[:300]}")
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")

    # ── Results ──
    result = st.session_state.get("last_scan_result")
    if not result:
        st.info("No scan results yet.  Click **Run Scan Now** to start.")
        return

    st.divider()

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Anomalies Found",   result.get("anomalies_found", 0))
    m2.metric("Tickers Scanned",   result.get("tickers_scanned", 0))
    m3.metric("Scan Duration",     f"{result.get('scan_duration_seconds', 0):.1f} s")
    m4.metric("Failed Tickers",    len(result.get("tickers_failed", {})))

    severity_scores: Dict[str, float] = result.get("severity_scores", {})
    report_urls:     Dict[str, str]   = result.get("report_urls", {})

    if not severity_scores:
        st.success("✅ No anomalies detected in this scan — all tickers are clean.")
        return

    st.subheader(f"Detected Anomalies — {len(severity_scores)} ticker(s)")

    # Pull anomaly types from cached history
    history    = fetch_history()
    type_map   = {r["ticker"]: r.get("anomaly_type", "—") for r in history}
    ts_map     = {r["ticker"]: r.get("timestamp", "")[:10] for r in history}

    # Column headers
    hdr = st.columns([1, 2, 2, 1, 1, 2])
    for h, label in zip(hdr, ["Score", "Ticker", "Severity", "Type", "Report", "Action"]):
        h.markdown(f"**{label}**")
    st.divider()

    # One row per ticker, sorted by severity descending
    for ticker, score in sorted(severity_scores.items(), key=lambda x: -x[1]):
        row = st.columns([1, 2, 2, 1, 1, 2])
        row[0].markdown(f"**{score:.1f}**")
        row[1].markdown(f"**{ticker}**")
        row[2].markdown(_sev_badge(score), unsafe_allow_html=True)
        row[3].markdown(type_map.get(ticker, "—"))

        # Prefer metadata returned by the scan (exact type/date for the investigated anomaly)
        # over the history lookup, which may have stale or mixed-type entries.
        cached_types = st.session_state.get("cached_anomaly_types", {})
        cached_dates = st.session_state.get("cached_anomaly_dates", {})
        atp = cached_types.get(ticker) or type_map.get(ticker, "zscore")
        ts  = cached_dates.get(ticker) or ts_map.get(ticker, "")

        has_report    = ticker in report_urls
        has_md_cache  = bool(st.session_state.get("cached_report_markdowns", {}).get(ticker))
        report_ready  = has_report or has_md_cache

        if report_ready and ts:
            row[4].markdown("✅")
            if row[5].button("📄 View Report", key=f"rpt_{ticker}", use_container_width=True):
                _report_dialog(ticker, ts, atp, score=score)
        elif ts:
            row[4].markdown("⏳")
            if row[5].button("🔬 Investigate", key=f"inv_{ticker}", use_container_width=True,
                             type="primary"):
                _run_investigate(ticker, score, atp, ts)
        else:
            row[4].caption("—")
            row[5].caption("—")

    # Failed tickers (collapsible)
    failed = result.get("tickers_failed", {})
    if failed:
        with st.expander(f"⚠  {len(failed)} ticker(s) failed to scan"):
            for t, reason in failed.items():
                st.markdown(f"- **{t}**: {reason}")


# ─────────────────────────────────────────────────────────────────────────────
# Page 2 — Investigation Report
# ─────────────────────────────────────────────────────────────────────────────


def page_investigation_report() -> None:
    st.title("📋 Investigation Report")
    st.caption("Full AI-generated investigation reports for detected anomalies.")

    with st.spinner("Loading anomaly history …"):
        history = fetch_history()

    # Show ALL anomalies — user can investigate any of them on demand
    pool = history

    if not pool:
        st.info("No anomaly records found.  Run a scan first.")
        return

    # ── Selector ──
    st.subheader("Select Anomaly")
    col_t, col_d, col_a = st.columns(3)

    tickers  = sorted({r["ticker"] for r in pool})
    ticker   = col_t.selectbox("Ticker", tickers)

    ticker_records = [r for r in pool if r["ticker"] == ticker]
    dates    = sorted({r["timestamp"][:10] for r in ticker_records}, reverse=True)
    date     = col_d.selectbox("Date", dates) if dates else None

    if date:
        date_records = [r for r in ticker_records if r["timestamp"][:10] == date]
        types = sorted({r["anomaly_type"] for r in date_records})
        atype = col_a.selectbox("Anomaly Type", types)
    else:
        atype = "zscore"

    # Pre-fill from Live Scanner "View Report" button
    if st.session_state.get("report_ticker"):
        ticker = st.session_state.pop("report_ticker")
        date   = st.session_state.pop("report_date", date)
        atype  = st.session_state.pop("report_type", atype)

    if not date:
        st.warning("No dates available for this ticker.")
        return

    # ── Metrics ──
    st.divider()
    rec = next((r for r in history if r["ticker"] == ticker and r["timestamp"][:10] == date), {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ticker",         ticker)
    m2.metric("Date",           date)
    m3.metric("Severity Score", f"{rec.get('severity_score', 0):.1f}")
    m4.metric("Investigated",   "✅ Yes" if rec.get("investigated") else "⏳ Pending")

    # ── Report content ──
    st.divider()
    btn_col1, btn_col2, _ = st.columns([2, 2, 4])
    load_btn  = btn_col1.button("🔄 Load / Refresh Report", type="secondary")
    inv_btn   = btn_col2.button("🔬 Investigate Now", type="primary",
                                help="Run the AI agent on this anomaly right now, regardless of severity.")

    # Trigger manual investigation
    if inv_btn:
        _run_investigate(
            ticker    = ticker,
            score     = rec.get("severity_score", 0.0),
            atype     = atype,
            timestamp = rec.get("timestamp", date + "T00:00:00"),
            details   = rec.get("signal_values", {}),
        )
        st.rerun()

    cache_key = f"{ticker}_{date}_{atype}"
    if load_btn or st.session_state.get("_report_key") != cache_key:
        with st.spinner("Fetching report from S3 …"):
            md = fetch_report(ticker, date, atype)
        st.session_state["report_md_cache"] = md
        st.session_state["_report_key"]     = cache_key

    md = st.session_state.get("report_md_cache")

    if md is None:
        st.warning(
            f"No report found yet for **{ticker}** on **{date}** ({atype}).  "
            "Click **🔬 Investigate Now** above to generate one — the AI agent "
            "will research this anomaly and upload a full report to S3."
        )
        return

    if not md.strip():
        st.warning("Report exists but is empty.")
        return

    # Render markdown; extract image URLs and display inline
    img_pattern = re.compile(r"!\[.*?\]\((https?://[^\)]+)\)")
    images      = img_pattern.findall(md)
    clean_md    = img_pattern.sub("", md)

    st.markdown(clean_md)

    if images:
        st.divider()
        st.subheader("Charts")
        for url in images:
            try:
                st.image(url, use_container_width=True)
            except Exception:
                st.markdown(f"[View chart]({url})")

    # Download button
    st.divider()
    st.download_button(
        label     = "⬇  Download Report (.md)",
        data      = md.encode("utf-8"),
        file_name = f"{ticker}_{date}_{atype}_report.md",
        mime      = "text/markdown",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Page 3 — Anomaly History
# ─────────────────────────────────────────────────────────────────────────────


def page_anomaly_history() -> None:
    st.title("📊 Anomaly History")
    st.caption("All detected anomalies over the last 30 days.")

    with st.spinner("Loading history …"):
        records = fetch_history()

    if not records:
        st.info("No anomaly history found.  Run a scan first.")
        return

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["timestamp"])

    # Filter to last 30 days
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)
    df     = df[df["timestamp"] >= cutoff].copy()

    if df.empty:
        st.info("No anomalies in the last 30 days.")
        return

    # ── Sidebar filters ──
    st.subheader("Filters")
    fc1, fc2, fc3, fc4 = st.columns([2, 2, 2, 2])

    all_tickers = sorted(df["ticker"].unique().tolist())
    sel_tickers = fc1.multiselect("Ticker", all_tickers, default=all_tickers)

    all_types   = sorted(df["anomaly_type"].unique().tolist())
    sel_types   = fc2.multiselect("Detector", all_types, default=all_types)

    min_sev     = fc3.slider("Min Severity", 0.0, 10.0, 0.0, step=0.5)
    show_invest = fc4.checkbox("Investigated only", value=False)

    fdf = df[
        df["ticker"].isin(sel_tickers) &
        df["anomaly_type"].isin(sel_types) &
        (df["severity_score"] >= min_sev)
    ].copy()

    if show_invest:
        fdf = fdf[fdf["investigated"] == True]

    st.caption(f"Showing **{len(fdf)}** of {len(df)} records")

    if fdf.empty:
        st.warning("No records match the current filters.")
        return

    st.divider()

    # ── Plotly timeline ──
    st.subheader("Anomaly Timeline")

    color_map = {
        "zscore":           "#4C72B0",
        "cusum":            "#DD8452",
        "isolation_forest": "#55A868",
    }

    fig = px.scatter(
        fdf,
        x              = "timestamp",
        y              = "ticker",
        size           = "severity_score",
        size_max       = 32,
        color          = "anomaly_type",
        color_discrete_map = color_map,
        symbol         = "investigated",
        symbol_map     = {True: "star", False: "circle"},
        hover_name     = "ticker",
        hover_data     = {
            "severity_score":  ":.2f",
            "anomaly_type":    True,
            "price_move_pct":  ":.2f",
            "volume_ratio":    ":.2f",
            "investigated":    True,
            "timestamp":       "|%Y-%m-%d %H:%M",
        },
        title          = "Timeline (dot size ∝ severity · ★ = investigated)",
        labels         = {
            "timestamp":     "Date",
            "ticker":        "Ticker",
            "anomaly_type":  "Detector",
            "severity_score":"Severity",
        },
        height         = 420,
    )
    fig.update_layout(
        legend_title   = "Detector / Investigated",
        paper_bgcolor  = "rgba(0,0,0,0)",
        plot_bgcolor   = "rgba(0,0,0,0)",
        margin         = dict(l=20, r=20, t=50, b=20),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig, use_container_width=True)

    # ── Filterable table ──
    st.subheader("Records")

    display_cols = [
        "ticker", "timestamp", "anomaly_type",
        "severity_score", "severity_label",
        "price_move_pct", "volume_ratio", "investigated",
    ]
    tbl = fdf[display_cols].copy()
    tbl["timestamp"]     = tbl["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    tbl["price_move_pct"]= tbl["price_move_pct"].round(2)
    tbl["volume_ratio"]  = tbl["volume_ratio"].round(2)
    tbl                  = tbl.sort_values("severity_score", ascending=False).reset_index(drop=True)

    # Apply colour to severity_score column only
    styled = tbl.style.map(_style_severity_cell, subset=["severity_score"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Download
    csv = tbl.to_csv(index=False).encode("utf-8")
    st.download_button("⬇  Export CSV", data=csv, file_name="anomaly_history.csv", mime="text/csv")


# ─────────────────────────────────────────────────────────────────────────────
# Page 4 — System Health
# ─────────────────────────────────────────────────────────────────────────────


def page_system_health() -> None:
    st.title("💚 System Health")
    st.caption("Real-time status of the API server, AWS services, and anomaly metrics.")

    refresh = st.button("🔄 Refresh", type="secondary")
    if refresh:
        check_aws_services.clear()
        fetch_health.clear()
        fetch_history.clear()
        st.rerun()

    # ── API status ──
    st.subheader("API Server")
    with st.spinner("Checking API …"):
        health = fetch_health()

    api_ok = health.get("status") == "ok"
    api_ts = health.get("timestamp", "")

    c1, c2, c3 = st.columns(3)
    c1.metric("FastAPI Server",  "🟢 Online"  if api_ok else "🔴 Offline")
    c2.metric("API URL",         API_BASE_URL)
    c3.metric("Last API Check",  api_ts[:19].replace("T", " ") if api_ts else "—")

    st.divider()

    # ── AWS service status ──
    st.subheader("AWS Services")

    with st.spinner("Checking AWS …"):
        aws = check_aws_services()

    aws_cols = st.columns(len(aws))
    for col, (svc, (ok, msg)) in zip(aws_cols, aws.items()):
        icon = "🟢" if ok else "🔴"
        col.metric(svc, f"{icon} {'OK' if ok else 'Error'}", delta=None if ok else msg[:40])

    st.divider()

    # ── Anomaly metrics ──
    st.subheader("Anomaly Metrics")
    with st.spinner("Loading metrics …"):
        records = fetch_history()

    if not records:
        st.info("No anomaly data yet.  Run a scan first.")
        return

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["timestamp"])

    today_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    today_df  = df[df["timestamp"] >= today_utc]
    week_df   = df[df["timestamp"] >= datetime.now(timezone.utc) - timedelta(days=7)]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Anomalies Today",       len(today_df))
    m2.metric("Avg Severity Today",
              f"{today_df['severity_score'].mean():.1f}" if not today_df.empty else "—")
    m3.metric("Anomalies This Week",   len(week_df))
    m4.metric("Total in DB",           len(df))

    # Last scan time from session state
    last_scan = st.session_state.get("last_scan_time")
    if last_scan:
        st.info(f"Last manual scan: **{last_scan[:19].replace('T', ' ')} UTC**")

    st.divider()

    # ── Bar chart: anomaly count by ticker ──
    st.subheader("Anomaly Count by Ticker")

    agg = (
        df.groupby("ticker")
        .agg(count=("ticker", "count"), avg_sev=("severity_score", "mean"))
        .reset_index()
        .sort_values("count", ascending=False)
    )

    bar_colors = [_sev_color(s) for s in agg["avg_sev"]]

    fig_bar = go.Figure(go.Bar(
        x             = agg["ticker"],
        y             = agg["count"],
        marker_color  = bar_colors,
        text          = agg["avg_sev"].round(1),
        texttemplate  = "avg %{text}",
        textposition  = "outside",
        hovertemplate = "<b>%{x}</b><br>Count: %{y}<br>Avg Severity: %{text}<extra></extra>",
    ))
    fig_bar.update_layout(
        xaxis_title   = "Ticker",
        yaxis_title   = "Anomaly Count",
        height        = 360,
        paper_bgcolor = "rgba(0,0,0,0)",
        plot_bgcolor  = "rgba(0,0,0,0)",
        showlegend    = False,
        margin        = dict(l=20, r=20, t=20, b=20),
    )
    fig_bar.update_xaxes(showgrid=False)
    fig_bar.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Severity distribution over last 7 days ──
    st.subheader("Severity Distribution — Last 7 Days")

    if week_df.empty:
        st.info("No data in the last 7 days.")
        return

    fig_hist = px.histogram(
        week_df,
        x         = "severity_score",
        nbins     = 20,
        color     = "anomaly_type",
        title     = "Severity Score Distribution",
        labels    = {"severity_score": "Severity Score", "count": "Count"},
        height    = 300,
    )
    fig_hist.add_vline(x=4, line_dash="dash", line_color=_sev_color(5),
                       annotation_text="Medium threshold (4)", annotation_position="top right")
    fig_hist.add_vline(x=7, line_dash="dash", line_color=_sev_color(8),
                       annotation_text="Critical threshold (7)", annotation_position="top right")
    fig_hist.update_layout(
        paper_bgcolor = "rgba(0,0,0,0)",
        plot_bgcolor  = "rgba(0,0,0,0)",
        margin        = dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# App entry point
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(
        page_title        = "Market Anomaly Agent",
        page_icon         = "📈",
        layout            = "wide",
        initial_sidebar_state = "expanded",
    )

    # Sidebar branding
    with st.sidebar:
        st.markdown("## 📈 Market Anomaly Agent")
        st.caption(f"Backend: `{API_BASE_URL}`")

        if not API_KEY:
            st.warning("⚠  `API_KEY` not set in `.env`")
        else:
            st.success("🔑 API key loaded")

        st.divider()
        st.caption("Scan results and history are cached for 5 minutes.")

    # Define pages
    scanner_page = st.Page(page_live_scanner,       title="Live Scanner",         icon="🔍", default=True)
    report_page  = st.Page(page_investigation_report, title="Investigation Report", icon="📋")
    history_page = st.Page(page_anomaly_history,    title="Anomaly History",       icon="📊")
    health_page  = st.Page(page_system_health,      title="System Health",         icon="💚")

    pg = st.navigation({
        "Scanner":    [scanner_page],
        "Reports":    [report_page],
        "Analytics":  [history_page],
        "Operations": [health_page],
    })
    pg.run()


if __name__ == "__main__":
    main()
