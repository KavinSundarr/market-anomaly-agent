"""
agent.py
--------
LangGraph ReAct agent for autonomous anomaly investigation.

Architecture
~~~~~~~~~~~~
The agent receives a detected :class:`~src.models.Anomaly` dataclass and runs
a **ReAct** (Reason + Act) loop powered by Claude.  At each step the LLM
reasons about what to investigate next, calls one or more tools, observes the
results, and continues until it calls ``generate_report`` — which signals
that the investigation is complete.

Graph structure
~~~~~~~~~~~~~~~

.. code-block:: text

    START
      │
      ▼
    ┌─────────┐  tool_calls?  ┌────────────┐
    │  agent  │──────────────►│   tools    │
    └─────────┘               └─────┬──────┘
         ▲                          │
         │    generate_report       │  other tools
         │    NOT in batch          │
         └──────────────────────────┘
                                    │ generate_report called
                                    ▼
                              ┌──────────┐
                              │ finalize │
                              └────┬─────┘
                                   │
                                  END

Tools (in typical call order)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. ``fetch_news``      — recent headlines + TextBlob sentiment scores
2. ``check_macro``     — VIX, SPY, sector ETF context from yfinance
3. ``query_signals``   — RSI / momentum / SMA ±5 days from DuckDB
4. ``score_severity``  — revised 0–10 score with one-line justification
5. ``generate_report`` — full markdown report (triggers END of loop)

Usage
~~~~~
.. code-block:: python

    from src.agent import investigate_anomaly
    from src.models import Anomaly
    from datetime import datetime

    anomaly = Anomaly(
        ticker="AAPL",
        timestamp=datetime(2024, 3, 15),
        anomaly_type="zscore",
        severity_score=7.2,
        price_move_pct=-5.4,
        volume_ratio=3.8,
        signal_values={"rsi": 24.1, "momentum": -0.08, "volatility": 0.32},
    )
    report = investigate_anomaly(anomaly)
    print(report)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from textblob import TextBlob

from src.config import get_settings
from src.models import Anomaly

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sector ETF mapping (SPDR family)
# ---------------------------------------------------------------------------

_SECTOR_ETF: Dict[str, str] = {
    # Technology
    "AAPL": "XLK", "MSFT": "XLK", "GOOGL": "XLK", "GOOG": "XLK",
    "META": "XLK", "NVDA": "XLK", "AMD": "XLK", "INTC": "XLK",
    # Consumer Discretionary
    "AMZN": "XLY", "TSLA": "XLY", "NKE": "XLY",
    # Financials
    "JPM": "XLF", "BAC": "XLF", "GS": "XLF", "MS": "XLF",
    # Healthcare
    "JNJ": "XLV", "PFE": "XLV", "MRK": "XLV", "UNH": "XLV",
    # Energy
    "XOM": "XLE", "CVX": "XLE",
    # Broad market
    "SPY": "SPY", "QQQ": "XLK",
}

_DEFAULT_SECTOR_ETF = "XLK"  # default if ticker not in map


# ---------------------------------------------------------------------------
# ── Tool 1: fetch_news ──────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


@tool
def fetch_news(ticker: str) -> str:
    """Fetch the 5 most recent news headlines about a stock ticker and score
    their sentiment using TextBlob.

    This tool queries the NewsAPI (English-language, sorted by publication
    date) and returns a JSON array of headline objects, each containing the
    headline text, publisher, publication timestamp, a numeric polarity
    score in [-1, 1], and a human-readable sentiment label.

    Parameters
    ----------
    ticker:
        Stock ticker symbol, e.g. ``"AAPL"``.  The ticker is used as the
        NewsAPI search query, so broader queries (e.g. ``"Apple AAPL"``) can
        also be passed if desired.

    Returns
    -------
    str
        JSON-encoded list of up to 5 headline dicts, or a JSON error object
        if the request fails.
    """
    cfg = get_settings()

    if not cfg.news_api_key_set:
        # Return synthetic placeholder so the agent can still continue
        logger.warning("NEWS_API_KEY not set — returning placeholder news data")
        return json.dumps(
            [
                {
                    "headline": f"[NEWS_API_KEY not configured] No live headlines for {ticker}",
                    "source": "placeholder",
                    "published": datetime.now(timezone.utc).isoformat(),
                    "sentiment": 0.0,
                    "sentiment_label": "neutral",
                }
            ]
        )

    url = "https://newsapi.org/v2/everything"
    params: Dict[str, Any] = {
        "q": ticker,
        "sortBy": "publishedAt",
        "pageSize": 5,
        "language": "en",
        "apiKey": cfg.news_api_key,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        articles: List[Dict[str, Any]] = resp.json().get("articles", [])
    except requests.RequestException as exc:
        logger.warning("NewsAPI request failed for %s: %s", ticker, exc)
        return json.dumps({"error": str(exc), "ticker": ticker})

    results = []
    for art in articles[:5]:
        title: str = art.get("title") or ""
        # TextBlob polarity: -1.0 (very negative) … +1.0 (very positive)
        polarity: float = round(float(TextBlob(title).sentiment.polarity), 4)
        results.append(
            {
                "headline": title,
                "source": (art.get("source") or {}).get("name", "Unknown"),
                "published": art.get("publishedAt", ""),
                "sentiment": polarity,
                "sentiment_label": (
                    "positive" if polarity > 0.1
                    else "negative" if polarity < -0.1
                    else "neutral"
                ),
            }
        )

    return json.dumps(results, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# ── Tool 2: check_macro ─────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


@tool
def check_macro(ticker: str, timestamp: str) -> str:
    """Fetch VIX level, S&P 500 daily move, and the relevant SPDR sector ETF
    move for the trading day nearest to ``timestamp``.

    This provides macro context to help distinguish idiosyncratic anomalies
    (ticker-specific) from broad-market dislocations.

    Parameters
    ----------
    ticker:
        Stock ticker, used to look up the appropriate SPDR sector ETF.
    timestamp:
        ISO-8601 date or datetime string of the anomaly, e.g.
        ``"2024-03-15"`` or ``"2024-03-15T00:00:00"``.

    Returns
    -------
    str
        JSON object with keys ``vix``, ``spy``, and the sector ETF symbol,
        each containing ``close`` and ``move_pct``.  Returns a JSON error
        object on failure.
    """
    sector_etf = _SECTOR_ETF.get(ticker.upper(), _DEFAULT_SECTOR_ETF)

    try:
        ts = pd.Timestamp(timestamp)
        # Fetch a small window around the anomaly date
        start = (ts - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        end   = (ts + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

        output: Dict[str, Any] = {"sector_etf": sector_etf}

        for symbol in ["^VIX", "SPY", sector_etf]:
            try:
                hist: pd.DataFrame = yf.download(
                    symbol, start=start, end=end,
                    progress=False, auto_adjust=True, actions=False,
                )
                if hist.empty or len(hist) < 1:
                    output[symbol] = {"error": "no data"}
                    continue

                # Use the row closest to the requested timestamp
                # (handles weekends / holidays gracefully)
                hist.index = pd.to_datetime(hist.index)
                # Use .map(abs) for compatibility across pandas versions
                # (TimedeltaIndex.abs() was added in pandas 1.2 but is unreliable)
                nearest_idx = (hist.index - ts).map(lambda d: abs(d.total_seconds())).argmin()
                row = hist.iloc[nearest_idx]
                prev_row = hist.iloc[max(nearest_idx - 1, 0)]

                close_val = float(row["Close"].item() if hasattr(row["Close"], "item") else row["Close"])
                prev_val  = float(prev_row["Close"].item() if hasattr(prev_row["Close"], "item") else prev_row["Close"])
                move_pct  = (close_val - prev_val) / prev_val * 100.0 if prev_val != 0 else 0.0

                output[symbol] = {
                    "date":     hist.index[nearest_idx].strftime("%Y-%m-%d"),
                    "close":    round(close_val, 2),
                    "move_pct": round(move_pct, 3),
                }
            except Exception as sym_exc:
                logger.warning("check_macro: failed for %s: %s", symbol, sym_exc)
                output[symbol] = {"error": str(sym_exc)}

        return json.dumps(output, indent=2)

    except Exception as exc:
        logger.warning("check_macro: outer failure: %s", exc)
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# ── Tool 3: query_signals ───────────────────────────────────────────────────
# ---------------------------------------------------------------------------


@tool
def query_signals(ticker: str, timestamp: str) -> str:
    """Retrieve RSI, momentum, volatility, and SMA signal values for the 5
    trading days before and after the anomaly timestamp from DuckDB.

    The data is loaded via the project's ``data.load_bars`` function so the
    same feature-computation pipeline is used consistently.

    Parameters
    ----------
    ticker:
        Stock ticker symbol.
    timestamp:
        ISO-8601 date or datetime string of the anomaly.

    Returns
    -------
    str
        JSON array of daily signal rows with columns
        ``timestamp``, ``close``, ``rsi``, ``momentum``,
        ``volatility``, ``sma_signal``.  Returns a JSON error object on
        failure.
    """
    # Import here to avoid circular imports at module level
    from src.data import load_bars

    cfg = get_settings()
    db_path = cfg.resolved_duckdb_path

    try:
        ts = pd.Timestamp(timestamp)
        # Load enough bars to cover the full ±5 day window plus feature warm-up
        df = load_bars(ticker, lookback=120, db_path=db_path)

        # Filter to ±7 calendar days (covers ~5 trading days on each side)
        mask = (df.index >= ts - pd.Timedelta(days=7)) & (
            df.index <= ts + pd.Timedelta(days=7)
        )
        window = df.loc[mask, ["close", "rsi", "momentum", "volatility", "sma_signal"]].copy()

        if window.empty:
            # Fallback: return the last 10 rows instead
            window = df.tail(10)[["close", "rsi", "momentum", "volatility", "sma_signal"]].copy()

        # Round floats for readability
        for col in ["close", "rsi", "momentum", "volatility"]:
            if col in window.columns:
                window[col] = window[col].round(4)

        records = window.reset_index().rename(columns={"timestamp": "date"})
        records["date"] = records["date"].dt.strftime("%Y-%m-%d")

        # Mark the anomaly row explicitly
        anomaly_date = ts.strftime("%Y-%m-%d")
        records["is_anomaly_date"] = records["date"] == anomaly_date

        return records.to_json(orient="records", indent=2)

    except Exception as exc:
        logger.warning("query_signals failed for %s@%s: %s", ticker, timestamp, exc)
        return json.dumps({"error": str(exc), "ticker": ticker, "timestamp": timestamp})


# ---------------------------------------------------------------------------
# ── Tool 4: score_severity ──────────────────────────────────────────────────
# ---------------------------------------------------------------------------


@tool
def score_severity(
    initial_severity: float,
    price_move_pct: float,
    volume_ratio: float,
    avg_news_sentiment: float,
    vix_level: float,
    spy_move_pct: float,
    rsi: float,
    momentum: float,
    anomaly_type: str,
) -> str:
    """Compute a revised severity score (0–10) by incorporating macro context,
    news sentiment, and signal alignment into the initial detector score.

    The scoring logic applies additive adjustments based on:

    * **VIX context** — high VIX indicates broad market stress, which reduces
      the *uniqueness* (and therefore the alpha-signal value) of the anomaly.
    * **News sentiment** — negative headlines corroborate a bearish anomaly;
      positive headlines contradict it.
    * **SPY co-movement** — if SPY moved sharply in the same direction, the
      anomaly is partly systematic rather than idiosyncratic.
    * **RSI extremes** — RSI below 25 or above 75 amplifies severity.
    * **Momentum alignment** — momentum confirming the price move increases
      conviction.
    * **Volume** — extreme volume (>3× average) is a strong conviction signal.

    Parameters
    ----------
    initial_severity:
        Severity score produced by the original detector (0–10).
    price_move_pct:
        Percentage price move at the anomaly bar (signed).
    volume_ratio:
        Volume at the anomaly bar divided by rolling 20-bar average.
    avg_news_sentiment:
        Average TextBlob polarity of the top-5 headlines (-1 to 1).
    vix_level:
        VIX closing level on the anomaly date.
    spy_move_pct:
        S&P 500 daily percentage move on the anomaly date.
    rsi:
        RSI value at the anomaly bar.
    momentum:
        Momentum (ROC-20) value at the anomaly bar.
    anomaly_type:
        One of ``"zscore"``, ``"cusum"``, ``"isolation_forest"``.

    Returns
    -------
    str
        JSON object with ``revised_severity`` (float 0–10),
        ``initial_severity``, ``net_adjustment``, and a ``justification``
        string summarising each applied factor.
    """
    score: float = float(initial_severity)
    reasons: List[str] = []

    # -- VIX context ---------------------------------------------------------
    if vix_level > 35:
        adj = -1.5
        reasons.append(f"VIX={vix_level:.1f} (extreme market stress; anomaly likely systematic)")
    elif vix_level > 25:
        adj = -0.75
        reasons.append(f"VIX={vix_level:.1f} (elevated market stress)")
    elif vix_level < 14:
        adj = +0.75
        reasons.append(f"VIX={vix_level:.1f} (calm market; idiosyncratic signal stands out)")
    else:
        adj = 0.0
    score += adj

    # -- SPY co-movement: systematic vs idiosyncratic -----------------------
    if abs(spy_move_pct) > 1.5 and (
        (price_move_pct < 0 and spy_move_pct < 0)
        or (price_move_pct > 0 and spy_move_pct > 0)
    ):
        adj2 = -1.0
        reasons.append(
            f"SPY moved {spy_move_pct:+.2f}% in same direction "
            "(market-wide move reduces idiosyncratic signal)"
        )
    elif abs(spy_move_pct) < 0.3:
        adj2 = +0.5
        reasons.append(f"SPY flat ({spy_move_pct:+.2f}%); anomaly is idiosyncratic")
    else:
        adj2 = 0.0
    score += adj2

    # -- News sentiment ------------------------------------------------------
    if avg_news_sentiment < -0.25:
        adj3 = +1.5
        reasons.append(f"negative news sentiment ({avg_news_sentiment:.2f}) corroborates anomaly")
    elif avg_news_sentiment < -0.1:
        adj3 = +0.5
        reasons.append(f"mildly negative news sentiment ({avg_news_sentiment:.2f})")
    elif avg_news_sentiment > 0.25:
        adj3 = -1.0
        reasons.append(f"positive news sentiment ({avg_news_sentiment:.2f}) contradicts bearish signal")
    else:
        adj3 = 0.0
    score += adj3

    # -- RSI extremes --------------------------------------------------------
    if rsi < 20:
        score += 1.0
        reasons.append(f"RSI={rsi:.1f} deeply oversold")
    elif rsi > 80:
        score += 1.0
        reasons.append(f"RSI={rsi:.1f} deeply overbought")
    elif rsi < 30 or rsi > 70:
        score += 0.5
        reasons.append(f"RSI={rsi:.1f} at notable extreme")

    # -- Momentum alignment --------------------------------------------------
    if (price_move_pct < 0 and momentum < -0.02) or (price_move_pct > 0 and momentum > 0.02):
        score += 0.75
        reasons.append(f"momentum ({momentum:+.4f}) aligns with price direction")
    elif (price_move_pct < 0 and momentum > 0.02) or (price_move_pct > 0 and momentum < -0.02):
        score -= 0.5
        reasons.append(f"momentum ({momentum:+.4f}) contradicts price direction (possible mean-reversion)")

    # -- Volume conviction ---------------------------------------------------
    if volume_ratio > 4.0:
        score += 1.0
        reasons.append(f"volume_ratio={volume_ratio:.1f}x (very high conviction)")
    elif volume_ratio > 2.5:
        score += 0.5
        reasons.append(f"volume_ratio={volume_ratio:.1f}x (elevated volume)")

    # -- Anomaly type premium ------------------------------------------------
    if anomaly_type == "isolation_forest":
        score += 0.25
        reasons.append("isolation_forest flags structural regime shift (higher weight)")

    # Clamp to [0, 10]
    score = float(np.clip(score, 0.0, 10.0))

    justification = "; ".join(reasons) if reasons else "No significant contextual adjustments applied."

    return json.dumps(
        {
            "revised_severity": round(score, 1),
            "initial_severity": round(initial_severity, 1),
            "net_adjustment":   round(score - initial_severity, 1),
            "justification":    justification,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# ── Tool 5: generate_report ─────────────────────────────────────────────────
# ---------------------------------------------------------------------------


@tool
def generate_report(
    ticker: str,
    anomaly_summary: str,
    market_context: str,
    signal_analysis: str,
    news_context: str,
    severity_assessment: str,
    conclusion: str,
) -> str:
    """Write a structured markdown investigation report for the anomaly.

    This is the **terminal tool** — calling it signals that the ReAct loop is
    complete.  The agent should call this only after gathering context from
    all other tools.

    Parameters
    ----------
    ticker:
        Stock ticker symbol.
    anomaly_summary:
        2–4 sentence plain-English description of the detected anomaly:
        type, date, price move, volume spike.
    market_context:
        Summary of the macro environment at the time: VIX level, SPY move,
        sector ETF move, and what they imply for the anomaly's significance.
    signal_analysis:
        Interpretation of the RSI, momentum, volatility, and SMA signal
        trajectory around the anomaly date (5 days before and after).
    news_context:
        Summary of the top news headlines and their aggregate sentiment.
        Note any headline that directly explains or contradicts the anomaly.
    severity_assessment:
        The revised severity score with the full justification string.
        State the initial score, net adjustment, and final score clearly.
    conclusion:
        1–3 sentences synthesising the investigation: is this a high-signal
        trade opportunity, a systematic risk-off event to avoid, or a
        false-positive to dismiss?

    Returns
    -------
    str
        A formatted markdown string ready for display or file storage.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    report = f"""# Anomaly Investigation Report — {ticker}

*Generated by market-anomaly-agent on {ts}*

---

## 1. Anomaly Summary

{anomaly_summary}

---

## 2. Market Context

{market_context}

---

## 3. Signal Analysis

{signal_analysis}

---

## 4. News Context

{news_context}

---

## 5. Severity Assessment

{severity_assessment}

---

## 6. Conclusion

{conclusion}

---
*End of report*
"""
    return report


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------


class InvestigationState(TypedDict):
    """Mutable state threaded through the LangGraph ReAct loop.

    Attributes
    ----------
    messages:
        Accumulated conversation history (system prompt, human turn, AI
        messages with tool calls, ToolMessages with observations).
        Uses LangGraph's ``add_messages`` reducer so appends are safe.
    ticker:
        Ticker symbol of the anomaly being investigated.
    anomaly_timestamp:
        ISO-8601 string of the anomaly bar timestamp.
    anomaly_type:
        Detection method that raised the anomaly.
    initial_severity:
        Severity score assigned by the original detector (0–10).
    report:
        Final markdown report written by ``generate_report``.  Empty string
        until the tool fires.
    """

    messages: Annotated[List[BaseMessage], add_messages]
    ticker: str
    anomaly_timestamp: str
    anomaly_type: str
    initial_severity: float
    report: str


# ---------------------------------------------------------------------------
# All tools collected for binding / ToolNode
# ---------------------------------------------------------------------------

ALL_TOOLS = [fetch_news, check_macro, query_signals, score_severity, generate_report]


# ---------------------------------------------------------------------------
# Graph node functions
# ---------------------------------------------------------------------------


def _make_agent_node(llm_with_tools: Any):
    """Return a closure that calls the LLM with the full message history."""

    def agent_node(state: InvestigationState) -> Dict[str, Any]:
        """Invoke the LLM; return the new AIMessage as a state delta."""
        response: AIMessage = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    agent_node.__name__ = "agent_node"
    return agent_node


def finalize_node(state: InvestigationState) -> Dict[str, Any]:
    """Extract the markdown report from the most recent ``generate_report``
    ToolMessage and persist it in ``state["report"]``.

    Parameters
    ----------
    state:
        Current investigation state.

    Returns
    -------
    dict
        State delta with ``report`` populated.
    """
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage) and msg.name == "generate_report":
            return {"report": str(msg.content)}
    logger.warning("finalize_node: no generate_report ToolMessage found")
    return {"report": ""}


# ---------------------------------------------------------------------------
# Graph routing functions
# ---------------------------------------------------------------------------


def _route_after_agent(state: InvestigationState) -> str:
    """Decide next node after the agent runs.

    If the LLM produced tool calls, route to the ``tools`` node.
    Otherwise the agent has responded directly (unexpected but handled) →
    route to END.
    """
    last: BaseMessage = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def _route_after_tools(state: InvestigationState) -> str:
    """Decide next node after tools execute.

    Walk backward through the message list collecting consecutive
    ToolMessages (the batch that just ran).  If ``generate_report`` is among
    them, route to ``finalize`` (→ END).  Otherwise loop back to ``agent``.
    """
    recent_tool_names: set[str] = set()
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage):
            if msg.name:
                recent_tool_names.add(msg.name)
        else:
            break  # hit the AIMessage that triggered this batch — stop

    if "generate_report" in recent_tool_names:
        return "finalize"
    return "agent"


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------


def create_investigation_graph(model: Optional[str] = None) -> Any:
    """Build and compile the LangGraph ``StateGraph`` for anomaly investigation.

    The graph is stateless between calls — each ``invoke`` starts a fresh
    conversation.  The same compiled graph object can be reused across
    multiple anomaly investigations.

    Parameters
    ----------
    model:
        Claude model string to use.  Defaults to ``cfg.claude_model``
        (``claude-sonnet-4-20250514`` unless overridden in ``.env``).

    Returns
    -------
    CompiledGraph
        A compiled LangGraph ``StateGraph`` ready for ``.invoke()``.
    """
    cfg = get_settings()
    model_name = model or cfg.claude_model

    # Bind Claude to the tool schemas so it knows how to call each tool
    llm = ChatAnthropic(
        model=model_name,
        api_key=cfg.anthropic_api_key,
        temperature=0,
        max_tokens=4096,
    )
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # ── Nodes ────────────────────────────────────────────────────────────────
    agent_node = _make_agent_node(llm_with_tools)
    tool_node  = ToolNode(ALL_TOOLS)

    # ── Graph assembly ───────────────────────────────────────────────────────
    graph = StateGraph(InvestigationState)
    graph.add_node("agent",    agent_node)
    graph.add_node("tools",    tool_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "agent")

    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", END: END},
    )
    graph.add_conditional_edges(
        "tools",
        _route_after_tools,
        {"agent": "agent", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a quantitative market analyst agent tasked with investigating a \
detected market anomaly.  You have access to five specialist tools and must \
use ALL of them before writing your final report.

## Investigation protocol

1. **fetch_news** — search for recent headlines about the ticker.  Pass just
   the ticker symbol (e.g. "AAPL") as the `ticker` argument.

2. **check_macro** — retrieve VIX, SPY, and sector ETF context.  Pass the
   ticker and the anomaly timestamp (ISO-8601 date string).

3. **query_signals** — pull the RSI/momentum/SMA signal window around the
   anomaly from DuckDB.  Pass the ticker and ISO-8601 timestamp.

4. **score_severity** — synthesise all gathered context into a revised
   severity score.  You must supply:
   - `initial_severity`: the score given in this task
   - `price_move_pct`, `volume_ratio`: from the anomaly data below
   - `avg_news_sentiment`: compute the mean of the `sentiment` values returned
     by `fetch_news`
   - `vix_level`: the `close` value from `^VIX` in `check_macro` output
   - `spy_move_pct`: the `move_pct` value from `SPY` in `check_macro` output
   - `rsi`, `momentum`: from the row nearest the anomaly in `query_signals`
   - `anomaly_type`: from the anomaly data below

5. **generate_report** — write the final markdown report.  Calling this tool
   signals the END of the investigation.  Synthesise all tool observations
   into the six report sections.  Be specific: quote numbers, dates, and
   headlines; do not use vague placeholder text.

## Rules

- Call tools one at a time; wait for each observation before proceeding.
- Do NOT call `generate_report` before calling all other four tools.
- Do NOT fabricate data — if a tool returns an error, acknowledge it in the
  relevant report section and proceed.
- Keep each `generate_report` section to 2–5 sentences of precise analysis.
"""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def investigate_anomaly(
    anomaly: Anomaly,
    graph: Optional[Any] = None,
    max_iterations: int = 0,
) -> str:
    """Run the ReAct agent to investigate ``anomaly`` and return a markdown
    report.

    Parameters
    ----------
    anomaly:
        The :class:`~src.models.Anomaly` produced by the detector module.
    graph:
        Pre-compiled LangGraph graph.  If ``None`` a new one is created via
        :func:`create_investigation_graph`.  Pass a cached graph for repeated
        calls to avoid re-instantiating the LLM on every investigation.
    max_iterations:
        Override for ``cfg.max_agent_iterations``.  Pass ``0`` to use the
        value from config / ``.env``.

    Returns
    -------
    str
        Markdown investigation report.  Returns a brief error message string
        if the agent fails to call ``generate_report`` within the iteration
        limit.
    """
    cfg = get_settings()

    if graph is None:
        graph = create_investigation_graph()

    recursion_limit: int = (max_iterations or cfg.max_agent_iterations) * 2

    # ── Build initial state ──────────────────────────────────────────────────
    user_message = (
        f"Investigate the following market anomaly:\n\n"
        f"**Ticker:** {anomaly.ticker}\n"
        f"**Anomaly timestamp:** {anomaly.timestamp.strftime('%Y-%m-%d')}\n"
        f"**Detection method:** {anomaly.anomaly_type}\n"
        f"**Initial severity score:** {anomaly.severity_score:.1f} / 10\n"
        f"**Price move:** {anomaly.price_move_pct:+.2f}%\n"
        f"**Volume ratio:** {anomaly.volume_ratio:.2f}×\n"
        f"**Signal snapshot:** {json.dumps(anomaly.signal_values, indent=2)}\n\n"
        "Please investigate this anomaly using all five tools and produce a "
        "comprehensive investigation report."
    )

    initial_state: InvestigationState = {
        "messages": [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ],
        "ticker":             anomaly.ticker,
        "anomaly_timestamp":  anomaly.timestamp.strftime("%Y-%m-%d"),
        "anomaly_type":       anomaly.anomaly_type,
        "initial_severity":   float(anomaly.severity_score),
        "report":             "",
    }

    # ── Run the graph ────────────────────────────────────────────────────────
    try:
        final_state: InvestigationState = graph.invoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
    except Exception as exc:
        logger.error("Agent graph execution failed for %s: %s", anomaly.ticker, exc, exc_info=True)
        return (
            f"# Investigation Failed — {anomaly.ticker}\n\n"
            f"The agent encountered an error during execution:\n\n"
            f"```\n{exc}\n```\n\n"
            f"*Anomaly details: {anomaly}*"
        )

    report = final_state.get("report", "")
    if not report:
        logger.warning(
            "Agent completed without calling generate_report for %s", anomaly.ticker
        )
        return (
            f"# Investigation Incomplete — {anomaly.ticker}\n\n"
            "The agent exhausted the iteration limit before calling "
            "`generate_report`.  Try increasing `MAX_AGENT_ITERATIONS` in "
            "`.env` or simplifying the investigation.\n\n"
            f"*Anomaly: {anomaly}*"
        )

    return report
