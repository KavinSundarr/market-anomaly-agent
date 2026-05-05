"""
main.py
-------
CLI entry-point for the market-anomaly-agent.

Usage
~~~~~
.. code-block:: bash

    # Run anomaly detection across all tickers in the database
    python main.py scan

    # Scan specific tickers only
    python main.py scan --tickers AAPL,MSFT,TSLA

    # Adjust detection sensitivity
    python main.py scan --zscore-threshold 2.5 --top 20

    # Show debug logging
    python main.py --verbose scan

Commands
~~~~~~~~
* ``scan`` — load data from DuckDB, run all three detectors, print a Rich
  table of anomalies sorted by severity.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import typer
from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from src.data import DB_PATH, cross_reference, load_bars, list_tickers
from src.detector import CUSUM_DRIFT, CUSUM_THRESHOLD, IF_WINDOW, IF_SCORE_THRESHOLD, ZSCORE_THRESHOLD, run_all_detectors
from src.models import Anomaly, ScanResult

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="market-anomaly-agent",
    help="Detect price, volume, and structural anomalies in market OHLCV data.",
    add_completion=False,
)
console = Console()

# ---------------------------------------------------------------------------
# Severity colour mapping for Rich output
# ---------------------------------------------------------------------------

SEVERITY_STYLES: dict[str, str] = {
    "LOW": "green",
    "MEDIUM": "yellow",
    "HIGH": "bold red",
    "CRITICAL": "bold white on red",
}

ANOMALY_TYPE_ICONS: dict[str, str] = {
    "zscore": "📊",
    "cusum": "📈",
    "isolation_forest": "🌲",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _severity_text(anomaly: Anomaly) -> Text:
    """Return a Rich ``Text`` cell with appropriate colour for the severity."""
    label = anomaly.severity_label()
    style = SEVERITY_STYLES.get(label, "")
    return Text(f"{label} ({anomaly.severity_score:.1f})", style=style)


def _signal_summary(anomaly: Anomaly) -> str:
    """Compact one-liner of signal values for the table."""
    parts = []
    sv = anomaly.signal_values
    if "rsi" in sv:
        parts.append(f"RSI={sv['rsi']:.1f}")
    if "momentum" in sv:
        parts.append(f"MOM={sv['momentum']:.3f}")
    if "rolling_vol" in sv:
        parts.append(f"VOL={sv['rolling_vol']:.4f}")
    if "sma_crossover" in sv:
        parts.append(f"SMA✕={sv['sma_crossover']:.3f}")
    return "  ".join(parts) if parts else "—"


def _build_anomaly_table(anomalies: List[Anomaly], top: int) -> Table:
    """Construct the Rich table of anomalies.

    Parameters
    ----------
    anomalies:
        List of detected anomalies (pre-sorted by severity descending).
    top:
        Maximum rows to display.

    Returns
    -------
    rich.table.Table
        Formatted table ready for printing.
    """
    table = Table(
        title="[bold cyan]Market Anomalies Detected[/bold cyan]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
        min_width=100,
    )
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Ticker", style="bold", width=8)
    table.add_column("Date", width=12)
    table.add_column("Method", width=16)
    table.add_column("Severity", width=18)
    table.add_column("Δ Price %", justify="right", width=10)
    table.add_column("Vol Ratio", justify="right", width=10)
    table.add_column("Signals", min_width=28)

    display = anomalies[:top]
    for idx, anom in enumerate(display, start=1):
        icon = ANOMALY_TYPE_ICONS.get(anom.anomaly_type, "")
        method_cell = f"{icon} {anom.anomaly_type.replace('_', ' ').title()}"

        price_str = f"{anom.price_move_pct:+.2f}%"
        price_style = "red" if anom.price_move_pct < 0 else "green"

        vol_str = f"{anom.volume_ratio:.2f}×"
        vol_style = "yellow" if anom.volume_ratio > 2.0 else "default"

        table.add_row(
            str(idx),
            anom.ticker,
            anom.timestamp.strftime("%Y-%m-%d"),
            method_cell,
            _severity_text(anom),
            Text(price_str, style=price_style),
            Text(vol_str, style=vol_style),
            _signal_summary(anom),
        )

    if len(anomalies) > top:
        table.caption = (
            f"[dim]Showing top {top} of {len(anomalies)} anomalies. "
            f"Pass --top {len(anomalies)} to see all.[/dim]"
        )
    return table


def _build_summary_panels(result: ScanResult) -> Columns:
    """Build a row of summary stat panels shown above the table."""
    panels = [
        Panel(
            f"[bold]{len(result.tickers_scanned)}[/bold]\ntickers scanned",
            title="📡 Coverage",
            style="cyan",
            width=22,
        ),
        Panel(
            f"[bold]{result.anomaly_count}[/bold]\ntotal anomalies",
            title="⚠️  Anomalies",
            style="yellow",
            width=22,
        ),
        Panel(
            f"[bold red]{result.critical_count}[/bold red]\ncritical flags",
            title="🚨 Critical",
            style="red",
            width=22,
        ),
        Panel(
            f"[bold]{len(result.tickers_failed)}[/bold]\nfailed tickers",
            title="❌ Errors",
            style="dim",
            width=22,
        ),
        Panel(
            result.scan_timestamp.strftime("%Y-%m-%d %H:%M UTC"),
            title="🕐 Scan Time",
            style="dim",
            width=26,
        ),
    ]
    return Columns(panels, equal=False)


# ---------------------------------------------------------------------------
# CLI callbacks
# ---------------------------------------------------------------------------


@app.callback()
def global_options(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable DEBUG logging."),
) -> None:
    """Global options applied to all commands."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# scan command
# ---------------------------------------------------------------------------


@app.command()
def scan(
    tickers: Optional[str] = typer.Option(
        None,
        "--tickers",
        "-t",
        help=(
            "Comma-separated list of ticker symbols to scan.  "
            "If omitted, all tickers found in the DuckDB database are scanned."
        ),
        metavar="AAPL,MSFT,...",
    ),
    db_path: Optional[Path] = typer.Option(
        None,
        "--db",
        help="Override path to the DuckDB database file.",
        metavar="PATH",
    ),
    lookback: int = typer.Option(
        60,
        "--lookback",
        "-l",
        help="Number of most-recent bars to load per ticker.",
        min=10,
    ),
    zscore_threshold: float = typer.Option(
        ZSCORE_THRESHOLD,
        "--zscore-threshold",
        help="Std-deviation threshold for Z-score detector.",
        min=1.0,
    ),
    cusum_threshold: float = typer.Option(
        CUSUM_THRESHOLD,
        "--cusum-threshold",
        help="Alarm level (in σ) for CUSUM detector.",
        min=0.5,
    ),
    cusum_drift: float = typer.Option(
        CUSUM_DRIFT,
        "--cusum-drift",
        help="Slack parameter k for CUSUM (fraction of rolling std).",
    ),
    if_window: int = typer.Option(
        IF_WINDOW,
        "--if-window",
        help="Rolling window size for Isolation Forest training.",
        min=10,
    ),
    if_score_threshold: float = typer.Option(
        IF_SCORE_THRESHOLD,
        "--if-score",
        help="Decision-function threshold for Isolation Forest (negative values are more strict).",
    ),
    top: int = typer.Option(
        50,
        "--top",
        help="Maximum number of anomalies to display in the output table.",
        min=1,
    ),
    no_live: bool = typer.Option(
        False,
        "--no-live",
        help="Skip yfinance live cross-reference (faster, fully offline).",
    ),
    min_severity: float = typer.Option(
        0.0,
        "--min-severity",
        help="Filter out anomalies below this severity score (0–10).",
        min=0.0,
        max=10.0,
    ),
) -> None:
    """Scan all tickers for price, volume, and structural anomalies.

    Loads the latest OHLCV bars from the DuckDB database, runs three anomaly
    detectors (Z-score, CUSUM, Isolation Forest), and prints a Rich-formatted
    table of results ranked by severity.

    Example
    -------
    .. code-block:: bash

        python main.py scan
        python main.py scan --tickers AAPL,NVDA --top 10
        python main.py scan --zscore-threshold 2.5 --min-severity 3.0
    """
    resolved_db = db_path or DB_PATH
    result = ScanResult(scan_timestamp=datetime.now(timezone.utc).replace(tzinfo=None))

    # ------------------------------------------------------------------
    # Resolve ticker list
    # ------------------------------------------------------------------
    if tickers:
        ticker_list: List[str] = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    else:
        console.print(f"[dim]Discovering tickers from {resolved_db} …[/dim]")
        try:
            ticker_list = list_tickers(resolved_db)
        except FileNotFoundError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        except Exception as exc:
            console.print(f"[bold red]Failed to list tickers:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

    if not ticker_list:
        console.print("[yellow]No tickers found.  Is the database populated?[/yellow]")
        raise typer.Exit(code=0)

    console.print(
        f"[bold cyan]market-anomaly-agent[/bold cyan]  "
        f"scanning [bold]{len(ticker_list)}[/bold] ticker(s): "
        f"[dim]{', '.join(ticker_list)}[/dim]"
    )
    console.print()

    # ------------------------------------------------------------------
    # Scan each ticker with a progress bar
    # ------------------------------------------------------------------
    all_anomalies: List[Anomaly] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Scanning tickers…", total=len(ticker_list))

        for ticker in ticker_list:
            progress.update(task, description=f"[cyan]{ticker}[/cyan] — loading bars…")

            try:
                df = load_bars(ticker, lookback=lookback, db_path=resolved_db)
            except Exception as exc:
                result.tickers_failed[ticker] = str(exc)
                progress.advance(task)
                continue

            result.tickers_scanned.append(ticker)

            # Live cross-reference (optional)
            if not no_live:
                progress.update(task, description=f"[cyan]{ticker}[/cyan] — yfinance…")
                try:
                    disc_pct, is_stale = cross_reference(ticker, df)
                    if is_stale:
                        console.log(
                            f"[yellow]⚠ {ticker}:[/yellow] DuckDB data appears stale "
                            f"vs. live market"
                        )
                    elif not (disc_pct != disc_pct):  # not NaN
                        if abs(disc_pct) > 2.0:
                            console.log(
                                f"[yellow]⚠ {ticker}:[/yellow] price discrepancy "
                                f"vs. yfinance: {disc_pct:+.2f}%"
                            )
                except Exception as exc:
                    logging.getLogger(__name__).debug(
                        "Cross-reference failed for %s: %s", ticker, exc
                    )

            # Run detectors
            progress.update(task, description=f"[cyan]{ticker}[/cyan] — detecting anomalies…")
            try:
                anomalies = run_all_detectors(
                    ticker=ticker,
                    df=df,
                    zscore_threshold=zscore_threshold,
                    cusum_threshold=cusum_threshold,
                    cusum_drift=cusum_drift,
                    if_window=if_window,
                    if_score_threshold=if_score_threshold,
                )
                all_anomalies.extend(anomalies)
            except Exception as exc:
                result.tickers_failed[ticker] = str(exc)

            progress.advance(task)

    # ------------------------------------------------------------------
    # Apply filters and sort
    # ------------------------------------------------------------------
    if min_severity > 0:
        all_anomalies = [a for a in all_anomalies if a.severity_score >= min_severity]

    all_anomalies.sort(key=lambda a: a.severity_score, reverse=True)
    result.anomalies = all_anomalies

    # ------------------------------------------------------------------
    # Render output
    # ------------------------------------------------------------------
    console.print(_build_summary_panels(result))
    console.print()

    if not all_anomalies:
        console.print(
            Panel(
                "[bold green]✓ No anomalies detected[/bold green] with current thresholds.\n"
                "Try lowering [cyan]--zscore-threshold[/cyan] or [cyan]--min-severity[/cyan] "
                "to surface weaker signals.",
                title="Results",
                style="green",
            )
        )
    else:
        console.print(_build_anomaly_table(all_anomalies, top=top))

    # ------------------------------------------------------------------
    # Report failures
    # ------------------------------------------------------------------
    if result.tickers_failed:
        console.print()
        fail_table = Table(
            title="[bold red]Failed Tickers[/bold red]",
            box=box.SIMPLE,
            header_style="bold red",
        )
        fail_table.add_column("Ticker", style="bold")
        fail_table.add_column("Error")
        for t, err in result.tickers_failed.items():
            fail_table.add_row(t, err)
        console.print(fail_table)

    # Exit with non-zero code if critical anomalies found
    if result.critical_count > 0:
        console.print(
            f"\n[bold red]🚨 {result.critical_count} CRITICAL anomaly(ies) detected.[/bold red]"
        )
        raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
