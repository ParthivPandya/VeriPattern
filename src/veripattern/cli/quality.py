"""Data-quality commands for the ``veripattern`` CLI. Every command is a thin wrapper over the Python API.

Contract with callers (CI friendly):

* stdout carries only the requested result (text, JSON, HTML or Markdown); diagnostics go to stderr.
* exit codes: 0 success, 1 findings at or above ``--fail-on``, 2 invalid arguments/configuration,
  3 input or file processing failure, 4 unexpected failure.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import tomllib
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import typer

from veripattern.core.exceptions import (
    ConfigurationError,
    ContractError,
    OptionalDependencyError,
    UnsupportedInputError,
)

EXIT_OK, EXIT_FINDINGS, EXIT_USAGE, EXIT_INPUT, EXIT_UNEXPECTED = 0, 1, 2, 3, 4
SEVERITIES = ("none", "info", "warning", "error", "critical")
FORMATS = ("text", "json", "html", "markdown")
_CONFIG_KEYS = {"fail_on", "sample", "strict", "max_errors", "output_format", "chunk_size", "include", "exclude", "level", "mode"}

dq_app = typer.Typer(name="dq", help="Data-quality workflows: validate, discover, profile, compare, fingerprint, contracts, repair, ML/LLM checks.", no_args_is_help=True)
patterns_app = typer.Typer(name="patterns", help="Inspect the semantic pattern registry.", no_args_is_help=True)
contract_app = typer.Typer(name="contract", help="Infer, validate and compare data contracts.", no_args_is_help=True)


class _State:
    quiet = False
    verbose = False


def _info(message: str) -> None:
    if not _State.quiet:
        typer.echo(message, err=True)


def _die(code: int, message: str) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=code)


def guarded(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Map exceptions to the documented exit codes; unexpected errors never leak tracebacks unless --verbose."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _State.quiet = bool(kwargs.get("quiet", False))
        _State.verbose = bool(kwargs.get("verbose", False))
        if kwargs.get("no_color"):
            os.environ["NO_COLOR"] = "1"
        try:
            return fn(*args, **kwargs)
        except typer.Exit:
            raise
        except (ConfigurationError, ContractError, typer.BadParameter, KeyError) as exc:
            _die(EXIT_USAGE, str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc))
        except (FileNotFoundError, UnsupportedInputError, OptionalDependencyError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            _die(EXIT_INPUT, str(exc))
        except Exception as exc:  # noqa: BLE001 - last-resort boundary of the CLI
            if _State.verbose:
                traceback.print_exc()
            _die(EXIT_UNEXPECTED, f"unexpected failure ({type(exc).__name__}): {exc}. Re-run with --verbose for a traceback.")

    return wrapper


def load_config(path: Path | None) -> dict[str, Any]:
    """Load defaults from a ``.toml`` or ``.json`` file. Unknown keys are rejected so typos are not silently ignored."""
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.suffix.lower() == ".toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ConfigurationError(f"Unsupported config format {path.suffix!r}; use .toml or .json.")
    data = data.get("veripattern", data) if isinstance(data, dict) else data
    if not isinstance(data, dict):
        raise ConfigurationError("The config file must contain a table/object of options.")
    unknown = sorted(set(data) - _CONFIG_KEYS)
    if unknown:
        raise ConfigurationError(f"Unknown option(s) in {path.name}: {unknown}. Supported: {sorted(_CONFIG_KEYS)}.")
    return data


def _pick(cli_value: Any, config: dict[str, Any], key: str, default: Any) -> Any:
    return cli_value if cli_value is not None else config.get(key, default)


def check_choice(value: str, choices: Sequence[str], what: str) -> str:
    if value not in choices:
        raise ConfigurationError(f"Invalid {what} {value!r}; choose one of {list(choices)}.")
    return value


def emit(text: str, output: Path | None) -> None:
    """Write the result to ``output`` (stderr note) or stdout."""
    if output is not None:
        output.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        _info(f"wrote {output}")
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")


def select_columns(names: list[str], include: list[str] | None, exclude: list[str] | None) -> list[str]:
    unknown = [c for c in [*(include or []), *(exclude or [])] if c not in names]
    if unknown:
        raise ConfigurationError(f"Unknown column(s) {unknown}. Available: {names}")
    chosen = list(include) if include else list(names)
    return [c for c in chosen if c not in set(exclude or [])]


def severity_exit(issues: Sequence[Any], fail_on: str) -> int:
    if fail_on == "none":
        return EXIT_OK
    threshold = SEVERITIES.index(fail_on) - 1
    return EXIT_FINDINGS if any(i.severity.rank >= threshold for i in issues) else EXIT_OK


def render(obj: Any, fmt: str, *, redact: bool = True) -> str:
    """Render a result object that implements the shared export protocol."""
    if fmt == "json":
        return obj.to_json() if redact else obj.to_json(include_values=True)  # type: ignore[call-arg]
    if fmt == "html":
        return obj.to_html()
    if fmt == "markdown":
        if hasattr(obj, "to_markdown"):
            return obj.to_markdown()
        return "```\n" + obj.format() + "\n```"
    return obj.format() if hasattr(obj, "format") else obj.summary()


# Shared option declarations ---------------------------------------------------------------------------------------------------
OUTPUT = typer.Option(None, "--output", "-o", help="Write the result to this file instead of stdout.")
FORMAT = typer.Option(None, "--output-format", "--format", "-f", help="text | json | html | markdown (default text).")
CONFIG = typer.Option(None, "--config", help="TOML/JSON file with default options.")
SAMPLE = typer.Option(None, "--sample", help="Use a deterministic sample of this many rows (results are marked approximate).")
FAIL_ON = typer.Option(None, "--fail-on", help="Exit 1 when findings of this severity or higher exist: none|info|warning|error|critical.")
QUIET = typer.Option(False, "--quiet", "-q", help="Suppress diagnostics on stderr.")
VERBOSE = typer.Option(False, "--verbose", "-v", help="Print tracebacks for unexpected errors.")
NO_COLOR = typer.Option(False, "--no-color", help="Disable colour (output is never coloured; accepted for CI compatibility).")
INCLUDE = typer.Option(None, "--include", help="Only these columns (repeatable).")
EXCLUDE = typer.Option(None, "--exclude", help="Skip these columns (repeatable).")
STRICT = typer.Option(False, "--strict", help="Strict mode: no type coercion, unexpected columns are errors.")
MAX_ERRORS = typer.Option(None, "--max-errors", help="Store at most this many issues in the report (counts remain exact).")
CHUNK = typer.Option(None, "--chunk-size", help="Process CSV input in chunks of this many rows (bounded memory).")


def _table(source: Path, sample: int | None = None) -> Any:
    from veripattern.quality.table import detect_format, load_table

    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")
    detect_format(source)
    return load_table(source)


# Commands ------------------------------------------------------------------------------------------------------------------------
@guarded
def scan_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    config: Path | None = CONFIG,
    sample: int | None = SAMPLE,
    fail_on: str | None = FAIL_ON,
    include: list[str] | None = INCLUDE,
    exclude: list[str] | None = EXCLUDE,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """One-pass scan: profile quality issues and list candidate patterns. Exits 1 if findings reach --fail-on (default: error)."""
    from veripattern.inference.discovery import DiscoveryConfig, discover
    from veripattern.profiling import ProfileConfig, profile

    cfg = load_config(config)
    fmt = check_choice(_pick(output_format, cfg, "output_format", "text"), FORMATS, "output format")
    gate = check_choice(_pick(fail_on, cfg, "fail_on", "error"), SEVERITIES, "--fail-on")
    n = _pick(sample, cfg, "sample", None)
    table = _table(source, n)
    cols = select_columns(table.columns, _pick(include, cfg, "include", None), _pick(exclude, cfg, "exclude", None))
    prof = profile(table, config=ProfileConfig(mode="standard", sample=n), columns=cols)
    prof.source = source.name
    disc = discover(table, columns=cols, config=DiscoveryConfig(sample=n))
    if fmt == "json":
        payload = {"profile": prof.to_dict(), "discovery": disc.to_dict(include_examples=False)}
        emit(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str), output)
    elif fmt == "html":
        emit(prof.to_html(), output)
    elif fmt == "markdown":
        emit(prof.to_markdown() + "\n## Candidate patterns\n\n```\n" + disc.summary(include_examples=False) + "\n```", output)
    else:
        emit(prof.format() + "\n\nCandidate patterns (not approved rules):\n" + disc.summary(include_examples=False), output)
    code = severity_exit(prof.issues, gate)
    if code:
        _info(f"findings at or above '{gate}' were found")
    raise typer.Exit(code=code)


@guarded
def discover_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    level: str | None = typer.Option(None, "--level", help="conservative | balanced | broad"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    config: Path | None = CONFIG,
    sample: int | None = SAMPLE,
    include: list[str] | None = INCLUDE,
    exclude: list[str] | None = EXCLUDE,
    examples: bool = typer.Option(False, "--examples", help="Include example values (off by default for privacy)."),
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Discover candidate patterns per column. Patterns are suggestions, never enforced rules."""
    from veripattern.inference.discovery import DiscoveryConfig, discover

    cfg = load_config(config)
    fmt = check_choice(_pick(output_format, cfg, "output_format", "text"), FORMATS, "output format")
    table = _table(source, _pick(sample, cfg, "sample", None))
    cols = select_columns(table.columns, _pick(include, cfg, "include", None), _pick(exclude, cfg, "exclude", None))
    prof = discover(table, columns=cols, config=DiscoveryConfig(level=_pick(level, cfg, "level", "balanced"), sample=_pick(sample, cfg, "sample", None)))
    prof.source = source.name
    if fmt == "json":
        emit(prof.to_json(include_examples=examples), output)
    elif fmt == "html":
        emit(prof.to_html(include_examples=examples), output)
    elif fmt == "markdown":
        emit("```\n" + prof.summary(include_examples=examples) + "\n```", output)
    else:
        emit(prof.summary(include_examples=examples), output)


@guarded
def profile_cmd(
    source: Path = typer.Argument(..., help="CSV, TSV, JSON, JSONL or Parquet file"),
    mode: str | None = typer.Option(None, "--mode", help="quick | standard | detailed"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    config: Path | None = CONFIG,
    sample: int | None = SAMPLE,
    fail_on: str | None = FAIL_ON,
    include: list[str] | None = INCLUDE,
    exclude: list[str] | None = EXCLUDE,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Profile data quality (missing values, types, formats, duplicates, outliers, relationships, score)."""
    from veripattern.profiling import ProfileConfig, profile

    cfg = load_config(config)
    fmt = check_choice(_pick(output_format, cfg, "output_format", "text"), FORMATS, "output format")
    gate = check_choice(_pick(fail_on, cfg, "fail_on", "none"), SEVERITIES, "--fail-on")
    table = _table(source, _pick(sample, cfg, "sample", None))
    cols = select_columns(table.columns, _pick(include, cfg, "include", None), _pick(exclude, cfg, "exclude", None))
    prof = profile(table, config=ProfileConfig(mode=_pick(mode, cfg, "mode", "standard"), sample=_pick(sample, cfg, "sample", None)), columns=cols)
    prof.source = source.name
    emit(render(prof, fmt), output)
    raise typer.Exit(code=severity_exit(prof.issues, gate))


@guarded
def regex_cmd(
    examples: Path = typer.Argument(..., help="Text file with one example per line"),
    negatives: Path | None = typer.Option(None, "--negatives", help="Text file with one negative example per line"),
    level: str = typer.Option("balanced", "--level", help="conservative | balanced | broad"),
    dialect: str = typer.Option("python", "--dialect", help="python | pcre | javascript | rust"),
    named_groups: bool = typer.Option(False, "--named-groups"),
    output: Path | None = OUTPUT,
    output_format: str | None = FORMAT,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Infer a regular expression from example lines. Exits 1 when no reliable expression exists."""
    from veripattern.inference.regex import infer_regex

    fmt = check_choice(output_format or "text", FORMATS, "output format")
    for path in (examples, negatives):
        if path is not None and not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
    lines = [line.rstrip("\r\n") for line in examples.read_text(encoding="utf-8").splitlines()]
    neg = [line.rstrip("\r\n") for line in negatives.read_text(encoding="utf-8").splitlines()] if negatives else None
    res = infer_regex(lines, negatives=neg, level=level, dialect=dialect, named_groups=named_groups)
    if fmt == "json":
        emit(json.dumps(res.to_dict(include_examples=False), indent=2, ensure_ascii=False), output)
    else:
        emit(res.explain() if fmt != "markdown" else "```\n" + res.explain() + "\n```", output)
    raise typer.Exit(code=EXIT_OK if res.reliable and res.status in {"inferred", "partial"} else EXIT_FINDINGS)


@guarded
def patterns_list(
    category: str | None = typer.Option(None, "--category"),
    search: str | None = typer.Option(None, "--search"),
    output_format: str | None = FORMAT,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """List built-in and registered semantic patterns."""
    from veripattern.patterns import get_registry

    reg = get_registry()
    items = reg.search(search) if search else reg.list(category=category)
    if search and category:
        items = [p for p in items if p.category == category]
    if check_choice(output_format or "text", FORMATS, "output format") == "json":
        emit(json.dumps([p.to_dict() for p in items], indent=2, ensure_ascii=False), None)
    else:
        for p in items:
            emit(f"{p.full_name:<26} {p.category:<20} {p.description}", None)


@guarded
def patterns_describe(
    name: str = typer.Argument(..., help="Pattern name, e.g. email"),
    output_format: str | None = FORMAT,
    quiet: bool = QUIET,
    verbose: bool = VERBOSE,
    no_color: bool = NO_COLOR,
) -> None:
    """Show a pattern's description, examples and limitations."""
    from veripattern.patterns import get_registry

    p = get_registry().get(name)
    if check_choice(output_format or "text", FORMATS, "output format") == "json":
        emit(json.dumps(p.to_dict(), indent=2, ensure_ascii=False), None)
    else:
        emit(p.describe(), None)


def register_quality_commands(app: typer.Typer) -> None:
    """Attach the data-quality commands.

    Commands whose names already exist in the legacy CLI (``validate``, ``discover``, ``profile``, ``compare``) are only
    available under ``veripattern dq ...`` so existing scripts keep working.
    """
    from veripattern.cli import quality_ext

    if getattr(app, "_veripattern_quality_registered", False):
        return
    app._veripattern_quality_registered = True  # type: ignore[attr-defined]
    commands: list[tuple[str, Callable[..., Any]]] = [("scan", scan_cmd), ("regex", regex_cmd)]
    quality_ext.extend_commands(commands)
    for name, fn in commands:
        app.command(name)(fn)
        dq_app.command(name)(fn)
    dq_app.command("discover")(discover_cmd)
    dq_app.command("profile")(profile_cmd)
    quality_ext.extend_dq_only(dq_app)
    patterns_app.command("list")(patterns_list)
    patterns_app.command("describe")(patterns_describe)
    quality_ext.extend_contract_app(contract_app)
    app.add_typer(patterns_app, name="patterns")
    dq_app.add_typer(patterns_app, name="patterns")
    app.add_typer(contract_app, name="contract")
    dq_app.add_typer(contract_app, name="contract")
    app.add_typer(dq_app, name="dq")
