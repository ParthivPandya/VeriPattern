"""Fingerprint, drift, contract and report commands (see :mod:`veripattern.cli.quality` for the shared conventions)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from veripattern.cli.quality import (
    CHUNK,
    CONFIG,
    EXCLUDE,
    EXIT_FINDINGS,
    EXIT_OK,
    FAIL_ON,
    FORMAT,
    FORMATS,
    INCLUDE,
    MAX_ERRORS,
    NO_COLOR,
    OUTPUT,
    QUIET,
    SAMPLE,
    SEVERITIES,
    STRICT,
    VERBOSE,
    _info,
    _pick,
    _table,
    check_choice,
    emit,
    guarded,
    load_config,
    render,
    select_columns,
    severity_exit,
)
from veripattern.core.exceptions import ConfigurationError

DRIFT_LEVELS = ("none", "low", "medium", "high", "critical")


def _contract(path: Path) -> Any:
    from veripattern.contract import Contract

    return Contract.load(path)


def validation_exit(result: Any, gate: str) -> int:
    """Exit code for a validation result using exact counts (stored issues are only a sample)."""
    if gate == "none":
        return EXIT_OK
    if gate == "info":
        return EXIT_FINDINGS if result.issue_occurrences else EXIT_OK
    if gate == "warning":
        return EXIT_FINDINGS if (result.errors or result.warnings) else EXIT_OK
    if gate == "error":
        return EXIT_FINDINGS if result.errors else EXIT_OK
    return severity_exit(result.issues, "critical")


@guarded
def fingerprint_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    privacy: str = typer.Option("standard", "--privacy", help="structure | standard | detailed (what the fingerprint may retain)"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    sample: int | None = SAMPLE,
    include: list[str] | None = INCLUDE,
    exclude: list[str] | None = EXCLUDE,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Create a privacy-preserving dataset fingerprint (JSON, conventionally .vpf). Default output is the fingerprint itself."""
    from veripattern.fingerprinting import FingerprintConfig, fingerprint

    fmt = check_choice(output_format or "json", FORMATS, "output format")
    table = _table(source)
    cols = select_columns(table.columns, include, exclude)
    fp = fingerprint(table, columns=cols, label=source.name, config=FingerprintConfig(privacy=privacy, sample=sample))
    emit(fp.to_json() if fmt == "json" else fp.describe(), output)


@guarded
def compare_cmd(
    baseline: Path = typer.Argument(..., help="Baseline fingerprint (.vpf) or dataset file"),
    current: Path = typer.Argument(..., help="Current fingerprint (.vpf) or dataset file"),
    accept: list[str] | None = typer.Option(None, "--accept", help="Accepted change 'column:kind' (repeatable; '*' matches any)"),
    fail_on: str | None = typer.Option(None, "--fail-on", help="Exit 1 at this drift severity or above: none|low|medium|high|critical (default high)"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    config: Path | None = CONFIG,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Compare current data with a baseline and report data drift (input drift only, not model drift)."""
    from veripattern.fingerprinting import fingerprint, load_fingerprint
    from veripattern.monitoring.drift import DriftSeverity, compare

    cfg = load_config(config)
    fmt = check_choice(_pick(output_format, cfg, "output_format", "text"), FORMATS, "output format")
    gate = check_choice(fail_on or "high", DRIFT_LEVELS, "--fail-on")
    for p in (baseline, current):
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
    base = load_fingerprint(baseline) if baseline.suffix.lower() == ".vpf" else fingerprint(_table(baseline), label=baseline.name)
    cur: Any = load_fingerprint(current) if current.suffix.lower() == ".vpf" else _table(current)
    report = compare(base, cur, accept=accept or [])
    if fmt == "json":
        emit(report.to_json(), output)
    elif fmt == "html":
        emit(report.to_html(), output)
    elif fmt == "markdown":
        emit(report.to_markdown(), output)
    else:
        emit(report.format(), output)
    if gate != "none" and any(not f.accepted and f.severity.rank >= DriftSeverity(gate).rank for f in report.findings):
        _info(f"drift at or above '{gate}' detected")
        raise typer.Exit(code=EXIT_FINDINGS)
    raise typer.Exit(code=EXIT_OK)


def _run_validation(source: Path, contract_path: Path, *, strict: bool, include_inferred: bool, chunk_size: int | None, max_errors: int | None, require_approved: bool = False) -> Any:
    contract = _contract(contract_path)
    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")
    return contract.validate(source, strict=strict, include_inferred=include_inferred, chunk_size=chunk_size, max_issues=max_errors or 1000, require_approved=require_approved)


@guarded
def validate_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    contract: Path = typer.Option(..., "--contract", help="Contract file (.yaml/.yml/.json)"),
    strict: bool = STRICT,
    include_inferred: bool = typer.Option(False, "--include-inferred", help="Also check unapproved inferred constraints (reported as warnings)."),
    require_approved: bool = typer.Option(False, "--require-approved", help="Treat unapproved inferred constraints as an error (they are otherwise skipped with a warning)."),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    config: Path | None = CONFIG,
    fail_on: str | None = FAIL_ON,
    max_errors: int | None = MAX_ERRORS,
    chunk_size: int | None = CHUNK,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Validate a dataset against a data contract. Exit 1 when issues reach --fail-on (default: error)."""
    cfg = load_config(config)
    fmt = check_choice(_pick(output_format, cfg, "output_format", "text"), FORMATS, "output format")
    gate = check_choice(_pick(fail_on, cfg, "fail_on", "error"), SEVERITIES, "--fail-on")
    result = _run_validation(source, contract, strict=bool(_pick(strict or None, cfg, "strict", False)), include_inferred=include_inferred,
                             chunk_size=_pick(chunk_size, cfg, "chunk_size", None), max_errors=_pick(max_errors, cfg, "max_errors", None), require_approved=require_approved)  # fmt: skip
    emit(render(result, fmt), output)
    code = validation_exit(result, gate)
    if code:
        _info(f"validation findings at or above '{gate}'")
    raise typer.Exit(code=code)


@guarded
def report_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    contract: Path | None = typer.Option(None, "--contract", help="Also validate against this contract"),
    baseline: Path | None = typer.Option(None, "--baseline", help="Also compare with this fingerprint/dataset"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    sample: int | None = SAMPLE,
    fail_on: str | None = FAIL_ON,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Combined data-quality report: profile, optional contract validation and optional drift (text/json/html/markdown)."""
    from veripattern.fingerprinting import fingerprint, load_fingerprint
    from veripattern.monitoring.drift import compare
    from veripattern.profiling import ProfileConfig, profile
    from veripattern.reporting.html import combined_report_html

    fmt = check_choice(output_format or "text", FORMATS, "output format")
    gate = check_choice(fail_on or "none", SEVERITIES, "--fail-on")
    table = _table(source)
    prof = profile(table, config=ProfileConfig(sample=sample))
    prof.source = source.name
    validation = _run_validation(source, contract, strict=False, include_inferred=False, chunk_size=None, max_errors=None) if contract else None
    drift = None
    if baseline is not None:
        if not baseline.exists():
            raise FileNotFoundError(f"File not found: {baseline}")
        base = load_fingerprint(baseline) if baseline.suffix.lower() == ".vpf" else fingerprint(_table(baseline), label=baseline.name)
        drift = compare(base, table)
    if fmt == "html":
        emit(combined_report_html(f"VeriPattern report: {source.name}", prof, validation, drift), output)
    elif fmt == "json":
        payload = {"profile": prof.to_dict(), "validation": validation.to_dict() if validation else None, "drift": drift.to_dict() if drift else None}
        emit(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str), output)
    else:
        parts = [prof.to_markdown() if fmt == "markdown" else prof.format()]
        if validation is not None:
            parts.append(("## Validation\n\n```\n" if fmt == "markdown" else "\nValidation:\n") + validation.format() + ("\n```" if fmt == "markdown" else ""))
        if drift is not None:
            parts.append(drift.to_markdown() if fmt == "markdown" else "\nDrift:\n" + drift.format())
        emit("\n".join(parts), output)
    code = severity_exit(prof.issues, gate)
    if validation is not None:
        code = max(code, validation_exit(validation, gate))
    raise typer.Exit(code=code)


# contract sub-commands ------------------------------------------------------------------------------------------------------------
@guarded
def contract_infer(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    dataset: str | None = typer.Option(None, "--dataset", help="Dataset name (default: file name)"),
    output: Path | None = OUTPUT,
    include: list[str] | None = INCLUDE,
    exclude: list[str] | None = EXCLUDE,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Infer a contract PROPOSAL. Nothing in it is enforced until approved (`contract approve`)."""
    from veripattern.contract import infer

    table = _table(source)
    cols = select_columns(table.columns, include, exclude)
    contract = infer(table, dataset=dataset or source.stem, columns=cols)
    if output is not None:
        contract.save(output)
        _info(f"wrote {output} ({len(contract.pending())} inferred constraint(s) awaiting approval)")
    else:
        emit(contract.to_yaml(), None)


@guarded
def contract_approve(
    contract: Path = typer.Argument(..., help="Contract file to update"),
    by: str = typer.Option(..., "--by", help="Reviewer name recorded with the approval"),
    column: list[str] | None = typer.Option(None, "--column", help="Only these columns (repeatable)"),
    key: list[str] | None = typer.Option(None, "--key", help="Only these constraints, e.g. type, pattern (repeatable)"),
    reason: str = typer.Option("", "--reason"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write here instead of updating the file in place"),
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Approve inferred constraints so they become enforced."""
    c = _contract(contract)
    moved = c.approve(column, key, by=by, reason=reason)
    c.save(output or contract)
    _info(f"approved {moved} constraint(s); {len(c.pending())} still pending")


@guarded
def contract_diff(
    old: Path = typer.Argument(..., help="Previous contract"),
    new: Path = typer.Argument(..., help="New contract"),
    output_format: str | None = FORMAT,
    fail_on_breaking: bool = typer.Option(False, "--fail-on-breaking", help="Exit 1 if any breaking change exists"),
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Compare two contracts and classify each change (breaking, potentially breaking, requires review, compatible, informational)."""
    diff = _contract(old).compare(_contract(new))
    emit(diff.to_json() if check_choice(output_format or "text", FORMATS, "output format") == "json" else diff.format(), None)
    raise typer.Exit(code=EXIT_FINDINGS if fail_on_breaking and diff.has_breaking else EXIT_OK)


@guarded
def contract_json_schema(
    contract: Path = typer.Argument(..., help="Contract file"),
    output: Path | None = OUTPUT,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Export a JSON Schema; lossy or unsupported translations are listed on stderr."""
    schema, report = _contract(contract).to_json_schema()
    for line in report:
        _info(f"note: {line}")
    emit(json.dumps(schema, indent=2, ensure_ascii=False), output)


@guarded
def ml_check_cmd(
    source: Path = typer.Argument(..., help="Training data: CSV, TSV, JSON, JSONL or Parquet file"),
    target: str | None = typer.Option(None, "--target", help="Target column"),
    task: str = typer.Option("classification", "--task", help="classification | regression | time_series | unsupervised"),
    time_column: str | None = typer.Option(None, "--time-column", help="Timestamp column (required for time_series)"),
    id_column: list[str] | None = typer.Option(None, "--id-column", help="Entity/identifier column (repeatable); excluded from features, used for overlap checks"),
    test: Path | None = typer.Option(None, "--test", help="Also compare against this test split"),
    validation: Path | None = typer.Option(None, "--validation", help="Also compare against this validation split"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    fail_on: str | None = FAIL_ON,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """ML readiness check (and optional split comparison). Exit 1 when findings reach --fail-on (default: error)."""
    from veripattern.ml import check_dataset, compare_splits

    fmt = check_choice(output_format or "text", FORMATS, "output format")
    gate = check_choice(fail_on or "error", SEVERITIES, "--fail-on")
    train = _table(source)
    if test is not None:
        report = compare_splits(train, _table(test), target=target, validation=_table(validation) if validation else None, id_columns=id_column, time_column=time_column, task=task)
    else:
        report = check_dataset(train, target, task=task, time_column=time_column, id_columns=id_column)
    emit(report.to_json() if fmt == "json" else report.to_html() if fmt == "html" else report.format(), output)
    code = severity_exit(report.issues, gate)
    if code:
        _info(f"findings at or above '{gate}'")
    raise typer.Exit(code=code)


@guarded
def llm_check_cmd(
    source: Path = typer.Argument(..., help="JSONL, JSON, CSV or Parquet dataset"),
    format_: str = typer.Option("chat", "--format", "--dataset-format", help="chat | instruction | prompt_completion | qa | preference | classification | retrieval | rag | tool_call"),
    max_tokens: int | None = typer.Option(None, "--max-tokens", help="Context window to check against (estimated unless a tokenizer is configured)"),
    split: list[str] | None = typer.Option(None, "--split", help="Other split to check for overlap, as name=path (repeatable)"),
    require_metadata: list[str] | None = typer.Option(None, "--require-metadata", help="Record fields that must be present, e.g. license, source (repeatable)"),
    no_near_duplicates: bool = typer.Option(False, "--no-near-duplicates"),
    output: Path | None = OUTPUT,
    output_format: str | None = typer.Option(None, "--output-format", "-f", help="text | json | html | markdown (default text)"),
    fail_on: str | None = FAIL_ON,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Validate an LLM dataset (structure, duplicates, PII indicators, overlap). Reports contain no record text."""
    from veripattern.llm import validate_dataset

    fmt = check_choice(output_format or "text", FORMATS, "output format")
    gate = check_choice(fail_on or "error", SEVERITIES, "--fail-on")
    splits: dict[str, Any] = {}
    for item in split or []:
        if "=" not in item:
            raise ConfigurationError(f"--split expects name=path, got {item!r}.")
        name, path = item.split("=", 1)
        splits[name] = path
    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")
    report = validate_dataset(source, format_, splits=splits or None, max_tokens=max_tokens, require_metadata=tuple(require_metadata or ()), near_duplicates=not no_near_duplicates)
    emit(report.to_json() if fmt == "json" else report.to_html() if fmt == "html" else ("```\n" + report.format() + "\n```") if fmt == "markdown" else report.format(), output)
    code = validation_exit(report.result, gate)
    if code:
        _info(f"findings at or above '{gate}'")
    raise typer.Exit(code=code)


@guarded
def repair_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    dry_run: bool = typer.Option(True, "--dry-run/--apply", help="Dry run (default) only reports suggestions. --apply writes a repaired copy and needs --output."),
    approve: list[str] | None = typer.Option(None, "--approve", help="Operation name or id to apply, or 'reversible' (repeatable)"),
    by: str | None = typer.Option(None, "--by", help="Reviewer name recorded in the audit log"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    plan_out: Path | None = typer.Option(None, "--plan", help="Also write the repair plan (JSON) here"),
    fail_on_suggestions: bool = typer.Option(False, "--fail-on-suggestions", help="Exit 1 if any automatic repair is suggested (CI check)"),
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Suggest (dry run) or apply approved, non-destructive repairs. The input file is never modified."""
    from veripattern.repair import suggest_repairs

    fmt = check_choice(output_format or "text", ("text", "json"), "output format")
    table = _table(source)
    plan = suggest_repairs(table)
    if plan_out is not None:
        plan_out.write_text(plan.to_json(include_examples=False) + "\n", encoding="utf-8")
    if dry_run:
        if approve:
            raise ConfigurationError("--approve only has an effect together with --apply (and --output).")
        emit(plan.to_json(include_examples=False) if fmt == "json" else plan.summary(), output)
        raise typer.Exit(code=EXIT_FINDINGS if fail_on_suggestions and plan.automatic else EXIT_OK)
    if not approve:
        raise ConfigurationError("--apply needs at least one --approve <operation> (or 'reversible'); nothing is applied implicitly.")
    if output is None:
        raise ConfigurationError("--apply needs --output <file>: the input file is never overwritten.")
    if output.resolve() == source.resolve():
        raise ConfigurationError("--output must differ from the input file.")
    cleaned = plan.apply("reversible" if approve == ["reversible"] else approve, by=by)
    _write_table(cleaned, output)
    _info(f"wrote {output}; applied: " + ", ".join(f"{a.operation}:{a.column}({a.rows_changed})" for a in plan.audit_log))
    if plan_out is not None:
        plan_out.write_text(plan.to_json(include_examples=False) + "\n", encoding="utf-8")


def _write_table(table: Any, path: Path) -> None:
    import csv

    suffix = path.suffix.lower()
    names = table.columns
    rows = list(table.iter_rows())
    if suffix in {".csv", ".tsv"}:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t" if suffix == ".tsv" else ",")
            writer.writerow(names)
            for row in rows:
                writer.writerow(["" if v is None else v for v in (row[n] for n in names)])
    elif suffix in {".json", ".jsonl"}:
        from veripattern.quality.jsonable import to_jsonable

        if suffix == ".jsonl":
            path.write_text("\n".join(json.dumps(to_jsonable(r), ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        else:
            path.write_text(json.dumps(to_jsonable(rows), indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        raise ConfigurationError(f"Unsupported output extension {suffix!r}; use .csv, .tsv, .json or .jsonl.")


@guarded
def diff_cmd(
    dataset_a: Path = typer.Argument(..., help="Older dataset (CSV, TSV, JSON, JSONL or Parquet)"),
    dataset_b: Path = typer.Argument(..., help="Newer dataset"),
    key: list[str] | None = typer.Option(None, "--key", help="Column that identifies a row (repeatable for a composite key); enables 'rows modified'"),
    include: list[str] | None = INCLUDE,
    exclude: list[str] | None = EXCLUDE,
    sample: int | None = typer.Option(20_000, "--sample", help="Rows per side used to detect type and format changes (row counts always use every row)"),
    no_patterns: bool = typer.Option(False, "--no-patterns", help="Skip format and type detection (faster)"),
    fail_on_breaking: bool = typer.Option(False, "--fail-on-breaking", help="Exit 1 if any breaking change exists"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Show what changed between two datasets: rows added/removed/modified, columns, formats, and breaking changes."""
    from veripattern.diffing import diff

    fmt = check_choice(output_format or "text", FORMATS, "output format")
    ta, tb = _table(dataset_a), _table(dataset_b)
    cols = None
    if include or exclude:
        names = select_columns(ta.columns, include, exclude)
        cols = names
    result = diff(ta, tb, key=key or None, columns=cols, sample=sample, patterns=not no_patterns)
    if fmt == "json":
        emit(result.to_json(), output)
    elif fmt == "markdown":
        emit(result.to_markdown(), output)
    else:
        emit(result.format(), output)
    if fail_on_breaking and result.has_breaking:
        _info(f"{len(result.breaking_changes)} breaking change(s) found")
        raise typer.Exit(code=EXIT_FINDINGS)
    raise typer.Exit(code=EXIT_OK)


def extend_commands(commands: list[tuple[str, Callable[..., Any]]]) -> None:
    commands.append(("diff", diff_cmd))
    commands.append(("repair", repair_cmd))
    commands.append(("fingerprint", fingerprint_cmd))
    commands.append(("report", report_cmd))
    commands.append(("ml-check", ml_check_cmd))
    commands.append(("llm-check", llm_check_cmd))


def extend_dq_only(dq_app: typer.Typer) -> None:
    dq_app.command("validate")(validate_cmd)
    dq_app.command("compare")(compare_cmd)


def extend_contract_app(contract_app: typer.Typer) -> None:
    contract_app.command("infer")(contract_infer)
    contract_app.command("validate")(validate_cmd)
    contract_app.command("approve")(contract_approve)
    contract_app.command("diff")(contract_diff)
    contract_app.command("json-schema")(contract_json_schema)
