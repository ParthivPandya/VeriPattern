"""`veripattern trading ...` commands: splits, rule evidence, drift, cross-index verdicts and report bundles.

Rules are pandas expressions evaluated against each file's columns, for example ``--rule "signal > 0.5 and minute < 660"``.
The expression is evaluated by pandas in this process, so only run expressions you trust.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer

trading_app = typer.Typer(name="trading", help="Trading-research validation: splits, rule evidence, drift, transfer, bundles.")


def _load(path: Path) -> pd.DataFrame:
    from veripattern.analyze import _load_input_table, _to_frame

    try:
        return _to_frame(_load_input_table(path))
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _rule(expr: str) -> Any:
    def rule(frame: pd.DataFrame) -> np.ndarray:
        try:
            out = frame.eval(expr, engine="python")
        except Exception as exc:
            raise typer.BadParameter(f"Could not evaluate rule {expr!r}: {exc}") from exc
        return np.asarray(out, dtype=bool)

    return rule


def _emit(text: str, output: Path | None) -> None:
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


def _need(frame: pd.DataFrame, *cols: str | None) -> None:
    missing = [c for c in cols if c is not None and c not in frame.columns]
    if missing:
        raise typer.BadParameter(f"Missing columns: {', '.join(missing)}.")


@trading_app.command("split")
def split_cmd(
    source: Path = typer.Argument(..., help="CSV, JSON or Parquet with one row per bar"),
    timestamp: str = typer.Option(..., help="Timestamp column"),
    horizon: str | None = typer.Option(None, help="Label horizon such as 15min"),
    label_end: str | None = typer.Option(None, "--label-end", help="Explicit label end-time column (overrides --horizon)"),
    n_splits: int = typer.Option(5, help="Number of walk-forward folds"),
    embargo_days: int = typer.Option(0, help="Whole days dropped between train and test"),
    min_train_days: int = typer.Option(1, help="Minimum training days before the first test block"),
    session_tz: str | None = typer.Option(None, help="Session time zone for tz-aware timestamps"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON fold summary"),
) -> None:
    """Summarise whole-session walk-forward folds with label-horizon purging."""
    import json

    from veripattern.validation.trading_splits import TradingDaySplit

    frame = _load(source)
    _need(frame, timestamp, label_end)
    try:
        splitter = TradingDaySplit(n_splits=n_splits, label_horizon=horizon, embargo_days=embargo_days,
                                   min_train_days=min_train_days, session_tz=session_tz)
        folds = splitter.split(frame, timestamps=frame[timestamp],
                               label_end_times=frame[label_end] if label_end else None)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    payload = {"meta": splitter.last_meta_,
               "folds": [{"train_rows": len(tr), "test_rows": len(te), "test_first": str(frame[timestamp].iloc[te[0]]),
                          "test_last": str(frame[timestamp].iloc[te[-1]])} for tr, te in folds]}
    _emit(json.dumps(payload, indent=2, default=str), output)


@trading_app.command("rule-evidence")
def rule_evidence_cmd(
    source: Path = typer.Argument(..., help="CSV, JSON or Parquet with one row per candidate trade"),
    rule: str = typer.Option(..., help="pandas expression that is true when a trade is taken"),
    pnl: str = typer.Option(..., help="Gross outcome column (e.g. P&L per trade)"),
    day: str = typer.Option(..., help="Trading-day column used for clustering"),
    cost: float = typer.Option(0.0, help="Round-trip cost in the same unit as the outcome"),
    side: int = typer.Option(1, help="1 long, -1 short"),
    min_trades: int = typer.Option(60), min_days: int = typer.Option(20), alpha: float = typer.Option(0.05),
    n_permutations: int = typer.Option(1000), n_bootstrap: int = typer.Option(2000),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON result"),
    report_only: bool = typer.Option(False, "--report-only", help="Exit 0 even when the bar is not met"),
) -> None:
    """Apply the evidence bar (trades, days, net expectancy, day-clustered CI, permutation test) to one rule."""
    from veripattern.rules import EvidenceBar, evaluate_rule

    frame = _load(source)
    _need(frame, pnl, day)
    try:
        res = evaluate_rule(_rule(rule), frame, frame[pnl].to_numpy(float), day=frame[day].to_numpy(), cost=cost,
                            side=side, name=rule, bar=EvidenceBar(min_trades=min_trades, min_days=min_days, alpha=alpha,
                                                                  n_permutations=n_permutations, n_bootstrap=n_bootstrap))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit(res.model_dump_json(indent=2), output)
    if not res.promoted and not report_only:
        raise typer.Exit(1)


@trading_app.command("drift")
def drift_cmd(
    source: Path = typer.Argument(..., help="CSV, JSON or Parquet"),
    mode: str = typer.Option("day", help="day or rolling"),
    day: str | None = typer.Option(None, help="Trading-day column (required for --mode day)"),
    outcome: str | None = typer.Option(None, help="Outcome column to test for win-rate and mean drift"),
    reference_days: int = typer.Option(20, help="Reference days for --mode day"),
    window: int = typer.Option(200, help="Rows per window for --mode rolling"),
    step: int | None = typer.Option(None, help="Row step for --mode rolling"),
    alpha: float = typer.Option(0.01),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report"),
    report_only: bool = typer.Option(False, "--report-only", help="Exit 0 even when drift is found"),
) -> None:
    """Per-feature drift by day or rolling window, plus win-rate and P&L drift when an outcome is given."""
    from veripattern.drift.segmented import drift_by_day, rolling_drift

    if mode not in ("day", "rolling"):
        raise typer.BadParameter("Choose day or rolling.", param_hint="--mode")
    frame = _load(source)
    _need(frame, day, outcome)
    if mode == "day" and day is None:
        raise typer.BadParameter("--day is required for --mode day.")
    out = frame[outcome].to_numpy(float) if outcome else None
    feats = frame.drop(columns=[c for c in (day, outcome) if c])
    try:
        rep = (drift_by_day(feats, frame[day].to_numpy(), out, reference_days=reference_days, alpha=alpha)
               if mode == "day" else rolling_drift(feats, out, window=window, step=step, alpha=alpha))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit(rep.model_dump_json(indent=2), output)
    if rep.drifted_windows and not report_only:
        raise typer.Exit(1)


@trading_app.command("cross-index")
def cross_index_cmd(
    indices: list[str] = typer.Argument(..., help="NAME=PATH for each index file, at least two"),
    source: str = typer.Option(..., help="Index name the rule was developed on"),
    rule: str = typer.Option(..., help="pandas expression that is true when a trade is taken"),
    pnl: str = typer.Option(..., help="Gross outcome column"),
    day: str = typer.Option(..., help="Trading-day column"),
    cost: float = typer.Option(0.0, help="Round-trip cost applied to every index"),
    min_share_rate: float = typer.Option(0.5),
    min_trades: int = typer.Option(60), min_days: int = typer.Option(20),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report"),
    report_only: bool = typer.Option(False, "--report-only", help="Exit 0 even when the verdict is do_not_share"),
) -> None:
    """Per-index net expectancy and a machine-readable share / do_not_share / inconclusive verdict."""
    from veripattern.rules import EvidenceBar
    from veripattern.validation.cross_index_transfer import cross_index_expectancy

    datasets: dict[str, pd.DataFrame] = {}
    for item in indices:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise typer.BadParameter(f"Expected NAME=PATH, got {item!r}.")
        datasets[name] = _load(Path(path))
    try:
        rep = cross_index_expectancy(datasets, _rule(rule), pnl=pnl, day=day, source=source, cost=cost,
                                     bar=EvidenceBar(min_trades=min_trades, min_days=min_days),
                                     min_share_rate=min_share_rate)
    except (ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit(rep.model_dump_json(indent=2), output)
    if rep.verdict == "do_not_share" and not report_only:
        raise typer.Exit(1)


@trading_app.command("bundle")
def bundle_cmd(
    report: Path = typer.Argument(..., help="Report file to bundle"),
    out_dir: Path = typer.Argument(..., help="Bundle directory to create"),
    data: Path | None = typer.Option(None, "--data", help="Dataset file whose SHA-256 is recorded"),
    extra: list[Path] = typer.Option([], "--extra", help="Additional files to bundle"),
    private_key: Path | None = typer.Option(None, "--private-key", help="Ed25519 private PEM for signing"),
    signer: str = typer.Option("", help="Signer identifier"),
) -> None:
    """Bundle a report with its data hash, git commit and optional Ed25519 signature."""
    from veripattern.evidence.report_bundle import export_report_bundle

    try:
        path = export_report_bundle(report, out_dir, data=data, extra_files=list(extra),
                                    private_pem=private_key.read_bytes() if private_key else None, signer_id=signer)
    except (OSError, ValueError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(str(path))
