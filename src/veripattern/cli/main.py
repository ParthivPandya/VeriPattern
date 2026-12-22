"""UPI Command-Line Interface: search, discover, install, inspect, validate, compare, export, benchmark, serve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from veripattern.analyze import analyze as run_analysis
from veripattern.benchmarks.suite import run_all_benchmarks
from veripattern.sdk.engine import PatternEngine

app = typer.Typer(
    name="veripattern",
    help="VeriPattern (formerly UPI) CLI — discover, validate, compare, and reuse machine-discovered patterns.",
    no_args_is_help=True,
)
console = Console()


def _get_engine(db: str) -> PatternEngine:
    return PatternEngine(storage=db)


@app.command()
def analyze(
    source: Path = typer.Argument(..., help="Input CSV, JSON, Parquet, or NPY dataset"),
    target: str | None = typer.Option(None, help="Target column name for supervised validation/transfer"),
    task: str = typer.Option("auto", help="auto | classification | regression"),
    strict_task: bool = typer.Option(False, "--strict-task", help="Reject ambiguous integer regression targets in auto mode"),
    timestamp: str | None = typer.Option(None, help="Timestamp column name for chronological CV"),
    sort_timestamps: bool = typer.Option(False, "--sort-timestamps", help="Sort chronological records stably preserving row map"),
    groups: str | None = typer.Option(None, help="Entity/group column name"),
    validation: str = typer.Option("auto", help="auto | stratified | kfold | group | walk_forward | purged_walk_forward | sliding_walk_forward | panel_walk_forward"),
    horizon: int | None = typer.Option(None, help="Forecast horizon rows for temporal prediction"),
    purge_samples: int = typer.Option(0, "--purge-samples", help="Purge gap rows before test boundaries"),
    embargo_samples: int = typer.Option(0, "--embargo-samples", help="Embargo buffer rows around test boundaries"),
    label_end_times: str | None = typer.Option(None, "--label-end-times", help="Optional label end-time column for purged overlap checks"),
    domain: str = typer.Option("general", help="Domain name"),
    metric: str = typer.Option("auto", help="Evaluation metric (auto, accuracy, f1, roc_auc, pr_auc, brier, r2, mae, rmse)"),
    discover: bool = typer.Option(True, "--discover/--audit-only", help="Run fold-local discovery vs fast audit-only mode"),
    registry_db: str | None = typer.Option(None, help="Optional ExperimentRegistry SQLite DB path"),
    test_data: Path | None = typer.Option(None, "--test-data", help="Optional untouched holdout test CSV/JSON/Parquet"),
    evidence_dir: Path | None = typer.Option(None, "--evidence-dir", help="Export portable veripattern-evidence bundle"),
    cards_json: Path | None = typer.Option(None, "--cards-json", help="Write portable Dataset/Experiment/Model Evidence Cards JSON"),
    sarif_out: Path | None = typer.Option(None, "--sarif", help="Write SARIF v2.1.0 report for GitHub Code Scanning"),
    info_sheet_out: Path | None = typer.Option(None, "--info-sheet", help="Write Markdown Model Validation Info Sheet"),
    config: Path | None = typer.Option(None, "--config", help="Optional veripattern.toml config file"),
    categorical_strategy: str = typer.Option("auto", help="auto | onehot | ordinal | none"),
    html_out: Path | None = typer.Option(None, "--html", help="Write self-contained HTML report"),
    json_out: Path | None = typer.Option(None, "--json", help="Write structured JSON report"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Run leakage audit, nested fold-local discovery, untouched holdout evaluation & optional evidence export."""
    rep = run_analysis(
        source,
        target=target,
        task=task,  # type: ignore[arg-type]
        strict_task=strict_task,
        timestamp=timestamp,
        sort_timestamps=sort_timestamps,
        groups=groups,
        validation=validation,  # type: ignore[arg-type]
        forecast_horizon=horizon,
        purge_samples=purge_samples,
        embargo_samples=embargo_samples,
        label_end_times=label_end_times,
        domain=domain,
        metric=metric,
        discover=discover,
        config=config,
        test_data=test_data,
        categorical_strategy=categorical_strategy,  # type: ignore[arg-type]
        registry_db=registry_db,
        output_html=html_out,
        output_json=json_out,
        seed=seed,
    )
    console.print(f"[cyan]{rep.summary}[/cyan]")
    for rec in rep.recommendations:
        console.print(f"  * {rec}")
    if evidence_dir is not None:
        from veripattern.evidence import export_evidence_bundle

        out_bundle = export_evidence_bundle(rep, evidence_dir)
        console.print(f"[green]Evidence bundle written to {out_bundle}[/green]")
    if cards_json is not None:
        from veripattern.firewall import generate_evidence_cards

        cards_json.write_text(json.dumps(generate_evidence_cards(rep), indent=2, default=str), encoding="utf-8")
        console.print(f"[green]Evidence cards written to {cards_json}[/green]")
    if sarif_out is not None:
        from veripattern.audit import export_sarif

        export_sarif(rep, sarif_out, artifact_uri=str(source))
        console.print(f"[green]SARIF report written to {sarif_out}[/green]")
    if info_sheet_out is not None:
        from veripattern.firewall import export_model_info_sheet

        export_model_info_sheet(rep, str(info_sheet_out), fmt="markdown")
        console.print(f"[green]Model info sheet written to {info_sheet_out}[/green]")
    if html_out:
        console.print(f"[green]HTML report written to {html_out}[/green]")
    if json_out:
        console.print(f"[green]JSON report written to {json_out}[/green]")


@app.command("audit")
def audit_cmd(
    source: Path = typer.Argument(..., help="Input dataset CSV, JSON, Parquet, or NPY"),
    target: str | None = typer.Option(None, help="Target column name"),
    test_data: Path | None = typer.Option(None, "--test-data", help="Optional held-out/test split file"),
    timestamp: str | None = typer.Option(None, help="Timestamp column name"),
    groups: str | None = typer.Option(None, help="Entity/group column name"),
    horizon: int | None = typer.Option(None, help="Forecast horizon rows"),
    label_end_times: str | None = typer.Option(None, "--label-end-times", help="Column holding label-window end timestamps"),
    available_at: list[str] | None = typer.Option(None, "--feature-available-at", help="Repeatable FEATURE=TIMESTAMP_COLUMN contract"),
    interaction_features: list[str] | None = typer.Option(None, "--interaction-feature", help="Numeric feature to include in opt-in pairwise screening"),
    non_temporal: bool = typer.Option(False, "--non-temporal", help="Declare static non-temporal snapshot"),
    independent_entities: bool = typer.Option(False, "--independent-entities", help="Declare independent single-row subjects"),
    profile: str = typer.Option("fast", "--profile", help="fast | standard | permutation | strict"),
    permutation_test: bool | None = typer.Option(None, "--permutation-test/--no-permutation-test", help="Run empirical label-permutation sanity backstop"),
    n_permutations: int = typer.Option(19, help="Number of permutations (>=19 recommended for p_min<=0.05)"),
    permutation_strategy: str = typer.Option("auto", "--permutation-strategy", help="auto | unrestricted | within_group | cluster_shuffle | circular_shift | block_permutation | panel_block_permutation"),
    config: Path | None = typer.Option(None, "--config", help="Optional veripattern.toml config path"),
    sarif_out: Path | None = typer.Option(None, "--sarif", help="Write SARIF v2.1.0 output"),
    info_sheet_out: Path | None = typer.Option(None, "--info-sheet", help="Write Markdown Model Info Sheet"),
    html_out: Path | None = typer.Option(None, "--html", help="Write HTML audit report"),
    json_out: Path | None = typer.Option(None, "--json", help="Write JSON audit report"),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero if any leakage failure is found"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Fast standalone ML leakage & split audit (zero Pattern DNA / discovery overhead)."""
    from veripattern.audit import audit as run_fast_audit

    availability: dict[str, str] = {}
    for spec in available_at or []:
        feature, sep, column = spec.partition("=")
        if not sep or not feature or not column or "=" in column or feature in availability:
            raise typer.BadParameter("Use FEATURE=TIMESTAMP_COLUMN once per feature.", param_hint="--feature-available-at")
        availability[feature] = column
    rep = run_fast_audit(
        source,
        target=target,
        test_data=test_data,
        timestamp=timestamp,
        groups=groups,
        forecast_horizon=horizon,
        label_end_times=label_end_times,
        feature_available_at=availability or None,
        interaction_features=interaction_features or None,
        non_temporal=non_temporal,
        independent_entities=independent_entities,
        profile=profile,  # type: ignore[arg-type]
        run_permutation_test=permutation_test,
        n_permutations=n_permutations,
        permutation_strategy=permutation_strategy,
        config=config,
        output_html=html_out,
        output_json=json_out,
        output_sarif=sarif_out,
        seed=seed,
    )
    console.print(f"[cyan]{rep.summary}[/cyan]")
    for rec in rep.recommendations:
        console.print(f"  * {rec}")
    if info_sheet_out is not None:
        rep.to_model_info_sheet(info_sheet_out, fmt="markdown")
        console.print(f"[green]Model info sheet written to {info_sheet_out}[/green]")
    if strict and rep.has_failures:
        raise typer.Exit(code=1)


@app.command()
def discover(
    source: Path = typer.Argument(..., help="Input dataset file (.csv, .json, .txt, .py, .npy)"),
    modality: str = typer.Option("tabular", help="Modality (tabular, time_series, sequential, graph, text, code)"),
    domain: str = typer.Option("general", help="Domain name"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Ingest a dataset, discover patterns, and register candidates."""
    eng = _get_engine(db)
    ds = eng.ingest(source, modality=modality, domain=domain)
    cands = eng.discover(ds)
    for c in cands:
        eng.register(c)
    console.print(f"[green]Discovered and registered {len(cands)} pattern(s)[/green] from {source} (dataset_id={ds.dataset_id}).")
    for c in cands:
        console.print(f"  - {c.pattern.pattern_id}: {c.pattern.name} [{c.pattern.lifecycle.verification_state.value}]")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query or pattern ID"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
    top_k: int = typer.Option(10, help="Max results"),
) -> None:
    """Search registered patterns."""
    eng = _get_engine(db)
    matches = eng.search(query, top_k=top_k)
    if not matches:
        console.print("[yellow]No matching patterns found.[/yellow]")
        return
    table = Table(title=f"VeriPattern Search Results for '{query}'")
    table.add_column("Pattern ID")
    table.add_column("Name")
    table.add_column("Domain")
    table.add_column("State")
    table.add_column("Score")
    for m in matches:
        table.add_row(
            m.pattern.pattern_id,
            m.pattern.name,
            m.pattern.context.domain,
            m.pattern.lifecycle.verification_state.value,
            f"{m.score:.3f}",
        )
    console.print(table)


@app.command()
def inspect(
    pattern_id: str = typer.Argument(..., help="Pattern ID to inspect"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Inspect a pattern definition and its explanation."""
    eng = _get_engine(db)
    pat = eng.get_pattern(pattern_id)
    if not pat:
        console.print(f"[red]Pattern not found:[/red] {pattern_id}")
        raise typer.Exit(code=1)
    expl = eng.explain(pattern_id)
    console.print_json(json.dumps({"pattern": pat.model_dump(mode="json"), "explanation": expl.model_dump(mode="json")}))


@app.command()
def validate(
    pattern_id: str = typer.Argument(..., help="Pattern ID to validate"),
    dataset: Path | None = typer.Option(None, help="Optional replication dataset file (.csv, .json, .npy)"),
    modality: str = typer.Option("tabular", help="Modality when --dataset is passed"),
    domain: str = typer.Option("general", help="Target domain when --dataset is passed"),
    independent: bool = typer.Option(False, help="Explicitly declare independent replication"),
    overlap: float = typer.Option(0.0, help="Declared shared sample overlap ratio [0.0..1.0]"),
    source_id: str = typer.Option("", help="Replication dataset source ID"),
    cohort_id: str = typer.Option("", help="Replication cohort ID"),
    correction: str = typer.Option("benjamini_hochberg", help="benjamini_hochberg | bonferroni"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Run statistical, replication, and evidence gate validation on a registered pattern."""
    eng = _get_engine(db)
    pat = eng.get_pattern(pattern_id)
    if not pat:
        console.print(f"[red]Pattern not found:[/red] {pattern_id}")
        raise typer.Exit(code=1)
    ds = eng.ingest(dataset, modality=modality, domain=domain, source_id=source_id) if dataset else None
    rec = eng.evaluate(
        pat,
        dataset=ds,
        is_independent_replication=True if independent else None,
        shared_sample_overlap_ratio=overlap,
        source_id=source_id,
        cohort_id=cohort_id,
        correction_method=correction,
    )
    console.print_json(rec.model_dump_json())


@app.command()
def applicability(
    pattern_id: str = typer.Argument(..., help="Pattern ID to check"),
    domain: str = typer.Option("general", help="Target domain"),
    modality: str = typer.Option("tabular", help="Target modality"),
    features: str = typer.Option("", help="Comma-separated available feature names"),
    samples: int = typer.Option(50, help="Available target sample count"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Check target-domain applicability and detector compatibility without evaluating similarity blindly."""
    eng = _get_engine(db)
    feat_list = [f.strip() for f in features.split(",") if f.strip()] if features else None
    try:
        app_rep = eng.check_applicability(
            pattern_id, domain=domain, modality=modality, features=feat_list, sample_count=samples
        )
        comp_rep = eng.check_detector_compatibility(
            pattern_id, target_modality=modality, available_features=feat_list
        )
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps({"applicability": app_rep.model_dump(mode="json"), "compatibility": comp_rep.model_dump(mode="json")}))


@app.command()
def compare(
    pattern_a: str = typer.Argument(..., help="First pattern ID"),
    pattern_b: str = typer.Argument(..., help="Second pattern ID"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Compare two patterns via Pattern DNA and Contradiction analysis."""
    eng = _get_engine(db)
    pa = eng.get_pattern(pattern_a)
    pb = eng.get_pattern(pattern_b)
    if not pa or not pb:
        console.print("[red]Both pattern IDs must exist in registry.[/red]")
        raise typer.Exit(code=1)
    dna_cmp = eng.compare_dna(pa, pb)
    contra = eng.analyze_contradiction(pattern_a, pattern_b, persist=False)
    console.print_json(json.dumps({"dna_comparison": dna_cmp.model_dump(mode="json"), "contradiction": contra.model_dump(mode="json")}))


@app.command()
def export(
    pattern_id: str = typer.Argument(..., help="Pattern ID to export"),
    format: str = typer.Option("json", help="Export format: json | jsonld | provo"),
    output: Path | None = typer.Option(None, help="Output file path"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Export a pattern in UPI JSON, JSON-LD, or W3C PROV-O format."""
    eng = _get_engine(db)
    pat = eng.get_pattern(pattern_id)
    if not pat:
        console.print(f"[red]Pattern not found:[/red] {pattern_id}")
        raise typer.Exit(code=1)
    if format == "jsonld":
        data = eng.export_json_ld(pattern_id)
    elif format == "provo":
        data = eng.export_prov_o(pattern_id)
    else:
        data = pat.model_dump(mode="json")
    text = json.dumps(data, indent=2, default=str)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Exported to {output}[/green]")
    else:
        console.print(text)


@app.command()
def install(
    pack_path: Path = typer.Argument(..., help="Path to .vpack.json file"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
    secret: str | None = typer.Option(None, help="Optional HMAC signing secret"),
    public_key: Path | None = typer.Option(None, help="Ed25519 public key PEM path"),
    allow_unsigned_local: bool = typer.Option(False, help="Allow unsigned packs for local development only"),
) -> None:
    """Verify and install a Pattern Pack into the local registry."""
    eng = _get_engine(db)
    pub_bytes = public_key.read_bytes() if public_key else None
    count = eng.install_pack(
        pack_path,
        signing_secret=secret,
        ed25519_public_pem=pub_bytes,
        allow_unsigned_local=allow_unsigned_local,
    )
    console.print(f"[green]Installed {count} pattern(s) from {pack_path}.[/green]")


@app.command()
def publish(
    pack_id: str = typer.Argument(..., help="Pack ID to create and publish"),
    name: str = typer.Option(..., help="Pack display name"),
    registry_dir: Path = typer.Option(Path("./upi_packs"), help="Target registry directory"),
    private_key: Path | None = typer.Option(None, help="Ed25519 private key PEM path for signing"),
    allow_unsigned_local: bool = typer.Option(False, help="Allow unsigned packs for local development only"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Bundle local patterns into a signed/hashed Pattern Pack and publish to a registry directory."""
    eng = _get_engine(db)
    pats = eng.list_patterns(limit=500)
    priv_bytes = private_key.read_bytes() if private_key else None
    pack = eng.packs.create_pack(pack_id, name, pats, ed25519_private_pem=priv_bytes)
    pub_bytes = None
    if priv_bytes is not None:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_private_key

        pub_bytes = (
            load_pem_private_key(priv_bytes, password=None)
            .public_key()
            .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        )
    dest = eng.packs.publish_to_directory(
        pack,
        registry_dir,
        ed25519_public_pem=pub_bytes,
        allow_unsigned_local=allow_unsigned_local,
    )
    console.print(f"[green]Published {len(pats)} pattern(s) to {dest}[/green]")


@app.command()
def uninstall(
    pack_id: str = typer.Argument(..., help="Pack ID to uninstall (archives its patterns)"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Uninstall a Pattern Pack by archiving its patterns without destroying provenance."""
    eng = _get_engine(db)
    cnt = eng.packs.uninstall_pack(pack_id, eng.storage)
    console.print(f"[yellow]Archived {cnt} pattern(s) from pack '{pack_id}'.[/yellow]")


@app.command()
def update(
    pack_id: str = typer.Argument(..., help="Pack ID to update from registry directory"),
    registry_dir: Path = typer.Option(Path("./packs"), help="Registry directory"),
    public_key: Path | None = typer.Option(None, help="Ed25519 public key PEM path"),
    allow_unsigned_local: bool = typer.Option(False, help="Allow unsigned packs for local development only"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Update an installed Pattern Pack to the latest version available in a registry directory."""
    eng = _get_engine(db)
    pub_bytes = public_key.read_bytes() if public_key else None
    updated, msg = eng.packs.update_pack(
        pack_id,
        registry_dir,
        eng.storage,
        ed25519_public_pem=pub_bytes,
        allow_unsigned_local=allow_unsigned_local,
    )
    color = "green" if updated else "yellow"
    console.print(f"[{color}]{msg}[/{color}]")


@app.command()
def ui(
    output: Path = typer.Option(Path("upi_explorer.html"), help="Output HTML file path"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Generate a standalone HTML Pattern Explorer view of the registry."""
    from veripattern.ui.explorer import generate_explorer_html

    eng = _get_engine(db)
    path = generate_explorer_html(eng, output)
    console.print(f"[green]Generated VeriPattern Pattern Explorer at {path}[/green]")


@app.command()
def benchmark(
    output: Path | None = typer.Option(None, help="Optional JSON file to write reproducible benchmark results"),
) -> None:
    """Run the reproducible 3-domain UPI benchmark suite."""
    report = run_all_benchmarks(seed=42)
    text = json.dumps(report, indent=2, default=str)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Benchmark results written to {output}[/green]")
    else:
        console.print_json(text)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Start the VeriPattern REST API server."""
    try:
        import uvicorn

        from veripattern.api.app import create_app
    except ImportError as exc:
        typer.secho(
            f"VeriPattern REST API requires optional dependencies (missing '{exc.name}'). "
            'Install with `pip install "veripattern[api]"`.',
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    eng = _get_engine(db)
    fastapi_app = create_app(
        eng,
        allow_unauthenticated_local=host in ("127.0.0.1", "localhost", "::1"),
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def mcp(
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Start the VeriPattern Model Context Protocol (MCP) server over stdio for AI agents."""
    try:
        from veripattern.mcp.server import create_mcp_server
    except ImportError as exc:
        typer.secho(
            f"VeriPattern MCP server requires optional dependencies (missing '{exc.name}'). "
            'Install with `pip install "veripattern[mcp]"`.',
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    server = create_mcp_server(db_path=db)
    server.run()


evidence_app = typer.Typer(name="evidence", help="Verify or inspect portable veripattern-evidence bundles.")
app.add_typer(evidence_app, name="evidence")


@evidence_app.command("verify")
def evidence_verify(
    bundle_dir: Path = typer.Argument(..., help="Path to veripattern-evidence directory"),
    public_key: Path | None = typer.Option(None, "--public-key", help="Optional Ed25519 public PEM to verify signature"),
) -> None:
    """Verify SHA-256 checksums, completeness, version compatibility, and optional Ed25519 signature."""
    from veripattern.evidence import verify_evidence_bundle

    pem = public_key.read_bytes() if public_key is not None else None
    res = verify_evidence_bundle(bundle_dir, public_pem=pem)
    console.print_json(res.model_dump_json(indent=2))
    if not res.integrity_verified or (public_key is not None and not res.signature_verified):
        raise typer.Exit(code=1)


model_app = typer.Typer(name="model", help="Verify TrainGuard model-evidence bundles and enforce deployment quality gates.")
app.add_typer(model_app, name="model")

from veripattern.cli.trading import trading_app

app.add_typer(trading_app, name="trading")


@model_app.command("verify")
def model_verify(
    evidence_dir: Path = typer.Argument(..., help="Path to TrainGuard model-evidence directory"),
    public_key: Path | None = typer.Option(None, "--public-key", help="Optional Ed25519 public PEM"),
) -> None:
    """Verify completeness, checksums, and signature of an exported model-evidence bundle."""
    from veripattern.trainguard.gate import verify_model_evidence

    pem = public_key.read_bytes() if public_key is not None else None
    res = verify_model_evidence(evidence_dir, public_pem=pem)
    console.print_json(res.model_dump_json(indent=2))
    if not res.integrity_verified or (public_key is not None and not res.signature_verified):
        raise typer.Exit(code=1)


@model_app.command("gate")
def model_gate(
    evidence_dir: Path = typer.Argument(..., help="Path to TrainGuard model-evidence directory"),
    config: Path | None = typer.Option(None, "--config", help="Optional veripattern.toml config path"),
    public_key: Path | None = typer.Option(None, "--public-key", help="Optional Ed25519 public PEM"),
    require_signature: bool | None = typer.Option(None, "--require-signature", help="Require valid Ed25519 signature"),
    require_complete: bool | None = typer.Option(None, "--require-complete", help="Fail if any verification check is NOT_EVALUATED"),
    strict: bool = typer.Option(False, "--strict", help="Treat WARN checks as blocking"),
    output: Path | None = typer.Option(None, "--out", "--output", help="Optional JSON output path"),
) -> None:
    """Enforce TrainGuard deployment quality policy against an exported model-evidence bundle."""
    from veripattern.trainguard.gate import evaluate_model_gate

    pem = public_key.read_bytes() if public_key is not None else None
    dec = evaluate_model_gate(
        evidence_dir,
        config=config,
        public_pem=pem,
        require_signature=require_signature,
        require_complete_verification=require_complete,
        strict=strict,
    )
    txt = dec.model_dump_json(indent=2)
    if output is not None:
        output.write_text(txt, encoding="utf-8")
    console.print_json(txt)
    if not dec.allowed:
        raise typer.Exit(code=1)


@app.command()
def gate(
    source: Path = typer.Argument(..., help="Training dataset CSV, JSON, Parquet, or NPY"),
    target: str | None = typer.Option(None, help="Target column name"),
    test_data: Path | None = typer.Option(None, "--test-data", help="Holdout dataset file"),
    timestamp: str | None = typer.Option(None, help="Timestamp column name"),
    groups: str | None = typer.Option(None, help="Group/entity column name"),
    validation: str = typer.Option("auto", help="CV strategy"),
    horizon: int | None = typer.Option(None, help="Forecast horizon rows"),
    require_complete: bool = typer.Option(False, "--fail-on-incomplete", "--require-complete", help="Fail gate if any audit check is not_evaluated"),
    config: Path | None = typer.Option(None, "--config", help="Optional veripattern.toml config path"),
    fmt: str = typer.Option("json", "--format", help="json | sarif | info_sheet"),
    output: Path | None = typer.Option(None, "--out", "--output", help="Optional output file path (e.g., results.sarif)"),
    non_temporal: bool = typer.Option(False, "--non-temporal", help="Declare a static non-temporal dataset"),
    independent_entities: bool = typer.Option(False, "--independent-entities", help="Declare independent single-row entities"),
    report_only: bool = typer.Option(False, "--report-only", help="Report the policy decision without failing CI on a BLOCK"),
    baseline: Path | None = typer.Option(None, "--baseline", help="Approved JSON gate report for the same pipeline"),
    verified_only: bool = typer.Option(False, "--verified-only", help="Treat heuristic failures as advisory"),
    fold_contract: Path | None = typer.Option(None, "--fold-contract", help="JSON contract with actual fold row positions"),
) -> None:
    """CI/CD policy gate blocking ML builds with failed leakage checks or invalid temporal splits."""
    import pandas as pd

    from veripattern.analyze import _load_input_table, _to_frame
    from veripattern.audit import export_sarif
    from veripattern.audit.checks import FoldContract, audit_fold_boundaries
    from veripattern.audit.comparison import compare_findings
    from veripattern.config import load_veripattern_config
    from veripattern.firewall import FirewallDecision, export_model_info_sheet, validate_pipeline

    cfg = load_veripattern_config(config)
    eff_require_complete = require_complete or cfg.thresholds.require_complete_coverage

    df = _to_frame(_load_input_table(source))
    for opt, col in (("--target", target), ("--timestamp", timestamp), ("--groups", groups)):
        if col is not None and col not in df.columns:
            raise typer.BadParameter(f"Column {col!r} does not exist in {source}.", param_hint=opt)
    if fmt.lower() not in ("json", "sarif", "info_sheet", "markdown"):
        raise typer.BadParameter("Choose json, sarif, or info_sheet.", param_hint="--format")
    ts = df[timestamp] if timestamp is not None else None
    grp = df[groups].to_numpy() if groups is not None else None
    y = df[target].to_numpy() if target is not None else None
    drop_cols = {c for c in (target, timestamp, groups) if c is not None}
    checks = []
    previous = None
    if fold_contract is not None:
        try:
            contract = FoldContract.model_validate_json(fold_contract.read_bytes())
            checks.append(audit_fold_boundaries(
                df, contract.folds, prediction_time=timestamp, feature_available_at=contract.feature_available_at,
                label_end_column=contract.label_end_column, entity_column=groups,
                allow_known_entities=contract.allow_known_entities, target_column=target,
            ))
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--fold-contract") from exc
        drop_cols.update(contract.feature_available_at.values())
        if contract.label_end_column is not None:
            drop_cols.add(contract.label_end_column)
    if baseline is not None:
        try:
            previous = FirewallDecision.model_validate_json(baseline.read_bytes()).leakage_report
            compare_findings(previous.checks, [])
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--baseline") from exc
    X_tr = df.drop(columns=[c for c in df.columns if c in drop_cols])

    X_te = None
    grp_te = None
    y_te = None
    ts_te = None
    if test_data is not None:
        df_te = _to_frame(_load_input_table(test_data))
        if groups is not None:
            if groups not in df_te.columns:
                raise typer.BadParameter(f"Group column {groups!r} does not exist in {test_data}.", param_hint="--groups")
            grp_te = df_te[groups].to_numpy()
        if target is not None and target in df_te.columns:
            y_te = df_te[target].to_numpy()
        if timestamp is not None:
            if timestamp not in df_te.columns:
                raise typer.BadParameter(f"Timestamp column {timestamp!r} does not exist in {test_data}.", param_hint="--timestamp")
            ts_te = df_te[timestamp]
        X_te = df_te.drop(columns=[c for c in df_te.columns if c in drop_cols])

    eff_cv = validation
    if eff_cv == "auto" and isinstance(ts, pd.Series):
        eff_cv = "walk_forward"

    dec = validate_pipeline(
        X_train=X_tr,
        y_train=y,
        X_test=X_te,
        y_test=y_te,
        timestamps=ts,
        timestamps_test=ts_te,
        groups=grp,
        groups_test=grp_te,
        cv_strategy=eff_cv,
        forecast_horizon=horizon,
        require_complete_coverage=eff_require_complete,
        non_temporal=non_temporal,
        independent_entities=independent_entities,
        config=cfg,
        additional_checks=checks,
        approved_baseline=previous,
        verified_only=verified_only,
    )
    if fmt.lower() == "sarif":
        sarif_doc = export_sarif(dec, output_path=output, artifact_uri=str(source))
        if dec.finding_changes is not None:
            sarif_doc["runs"][0].setdefault("properties", {})["veripatternFindingChanges"] = [
                {"check_id": item.check_id, "change": item.change} for item in dec.finding_changes
            ]
            if output is not None:
                output.write_text(json.dumps(sarif_doc, indent=2), encoding="utf-8")
        console.print_json(json.dumps(sarif_doc, indent=2, default=str))
    elif fmt.lower() in ("info_sheet", "markdown"):
        sheet_txt = export_model_info_sheet(dec, output_path=str(output) if output else None, fmt="markdown")
        console.print(sheet_txt)
    else:
        txt = dec.model_dump_json(indent=2)
        if output is not None:
            output.write_text(txt, encoding="utf-8")
        console.print_json(txt)
    if not dec.allowed and not report_only:
        raise typer.Exit(code=1)


def _write_release_check(text: str, output: Path | None, *, blocked: bool) -> None:
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)
    if blocked:
        raise typer.Exit(1)


@app.command("dataset-readiness")
def dataset_readiness(
    baseline: Path = typer.Argument(..., help="Approved CSV, JSON or Parquet snapshot"),
    current: Path = typer.Argument(..., help="Candidate snapshot"),
    max_missing_increase: float = typer.Option(0.05, help="Allowed increase in null fraction (0 to 1)"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report"),
    report_only: bool = typer.Option(False, "--report-only", help="Do not block on the verdict"),
) -> None:
    """Check a new dataset snapshot for schema and missingness regressions."""
    from veripattern.analyze import _load_input_table, _to_frame
    from veripattern.release_checks import compare_dataset_snapshots

    try:
        report = compare_dataset_snapshots(_to_frame(_load_input_table(baseline)), _to_frame(_load_input_table(current)),
                                           max_missing_increase=max_missing_increase)
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _write_release_check(report.model_dump_json(indent=2), output, blocked=report.verdict != "PASS" and not report_only)


@app.command("model-compare")
def model_compare(
    source: Path = typer.Argument(..., help="One labeled holdout table with both predictions on each row"),
    target: str = typer.Option(..., help="Actual label column"),
    baseline: str = typer.Option(..., help="Current model prediction column"),
    candidate: str = typer.Option(..., help="Candidate model prediction column"),
    metric: str = typer.Option(..., help="accuracy for class labels or mae for numeric predictions"),
    segment_by: str | None = typer.Option(None, help="Evaluate each value of this segment column"),
    min_rows: int = typer.Option(20, min=1, help="Minimum rows overall and in each evaluated segment"),
    max_regression: float = typer.Option(0.0, min=0.0, help="Allowed drop in accuracy or increase in MAE"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report"),
    report_only: bool = typer.Option(False, "--report-only", help="Do not block on the verdict"),
) -> None:
    """Compare candidate and baseline predictions on the same holdout."""
    from veripattern.analyze import _load_input_table, _to_frame
    from veripattern.release_checks import compare_holdout_predictions

    if metric not in ("accuracy", "mae"):
        raise typer.BadParameter("Choose accuracy or mae.", param_hint="--metric")
    try:
        report = compare_holdout_predictions(
            _to_frame(_load_input_table(source)), target=target, baseline=baseline, candidate=candidate,
            metric=metric, segment_by=segment_by, min_rows=min_rows, max_regression=max_regression,
        )
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _write_release_check(report.model_dump_json(indent=2), output, blocked=report.verdict != "PASS" and not report_only)


@app.command("audit-diff")
def audit_diff(
    before: Path = typer.Argument(..., help="Prior JSON audit or gate report"),
    after: Path = typer.Argument(..., help="Updated JSON audit or gate report"),
    output: Path | None = typer.Option(None, "--out", help="Write the machine-readable comparison"),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a pull-request comment body"),
) -> None:
    """Compare two reports and distinguish fixed, missing, and changed evidence."""
    from veripattern.audit.comparison import compare_findings
    from veripattern.leakage.auditor import LeakageAuditReport

    def load(path: Path) -> LeakageAuditReport:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"{path} must contain a JSON report object.")
        return LeakageAuditReport.model_validate(raw.get("leakage_report", raw))

    try:
        changes = compare_findings(load(before).checks, load(after).checks)
    except (OSError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    text = json.dumps([change.model_dump(mode="json") for change in changes], indent=2)
    if output is not None:
        output.write_text(text, encoding="utf-8")
    if markdown is not None:
        lines = ["## VeriPattern audit changes", "", "| Check | Change |", "| --- | --- |"]
        lines += [f"| `{c.check_id}` | {c.change} |" for c in changes] or ["| (none) | no differences |"]
        markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print_json(text)


def _text_column(path: Path, column: str) -> list[str]:
    from veripattern.analyze import _load_input_table, _to_frame

    frame = _to_frame(_load_input_table(path))
    if column not in frame.columns:
        raise ValueError(f"Column {column!r} not found in {path.name}.")
    return frame[column].tolist()


@app.command("text-overlap")
def text_overlap(
    reference: Path = typer.Argument(..., help="Training or benchmark table (CSV, JSON or Parquet)"),
    candidate: Path = typer.Argument(..., help="Evaluation table to check against the reference"),
    column: str = typer.Option("text", help="Text column present in both tables"),
    threshold: float = typer.Option(0.8, help="Jaccard similarity that counts as overlap (0 to 1)"),
    ngram: int = typer.Option(5, min=1, help="Word n-gram size"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report (indices only, no text)"),
    report_only: bool = typer.Option(False, "--report-only", help="Do not block on the verdict"),
) -> None:
    """Detect near-duplicate prompts or benchmark contamination between two text tables."""
    from veripattern.text_audit import audit_text_overlap

    try:
        report = audit_text_overlap(_text_column(reference, column), _text_column(candidate, column),
                                    threshold=threshold, ngram=ngram)
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _write_release_check(report.model_dump_json(indent=2), output, blocked=report.verdict != "PASS" and not report_only)


@app.command("image-overlap")
def image_overlap(
    reference: Path = typer.Argument(..., help="Directory of reference (training) images"),
    candidate: Path = typer.Argument(..., help="Directory of candidate (evaluation) images"),
    max_hamming: int = typer.Option(4, help="Maximum 64-bit hash distance treated as a near-duplicate"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report"),
    report_only: bool = typer.Option(False, "--report-only", help="Do not block on the verdict"),
) -> None:
    """Detect resized or recompressed copies of training images in an evaluation set."""
    from veripattern.text_audit import audit_image_overlap

    def files(root: Path) -> list[Path]:
        if not root.is_dir():
            raise ValueError(f"{root} is not a directory.")
        return sorted(p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})

    try:
        report = audit_image_overlap(files(reference), files(candidate), max_hamming=max_hamming)
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _write_release_check(report.model_dump_json(indent=2), output, blocked=report.verdict != "PASS" and not report_only)


@app.command("llm-config-check")
def llm_config_check(
    baseline: Path = typer.Argument(..., help="JSON of the approved fine-tuning provenance"),
    current: Path = typer.Argument(..., help="JSON of the candidate run"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON report"),
    report_only: bool = typer.Option(False, "--report-only", help="Do not block on the verdict"),
) -> None:
    """Block silent changes to base model, tokenizer, chat template or LoRA settings."""
    from veripattern.text_audit import compare_training_configs

    try:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in (baseline, current)]
        if not all(isinstance(d, dict) for d in docs):
            raise ValueError("Both files must contain a JSON object.")
        report = compare_training_configs(docs[0], docs[1])
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _write_release_check(report.model_dump_json(indent=2), output, blocked=report.verdict != "PASS" and not report_only)


def _load_frame(path: Path) -> Any:
    from veripattern.analyze import _load_input_table, _to_frame

    return _to_frame(_load_input_table(path))


@app.command("profile")
def profile_cmd(
    source: Path = typer.Argument(..., help="CSV, JSON or Parquet table"),
    target: str | None = typer.Option(None, help="Target column; omit to get candidates and questions"),
    groups: str | None = typer.Option(None, help="Column identifying rows that share an entity"),
    time: str | None = typer.Option(None, help="Time-order column"),
) -> None:
    """Understand a dataset: column roles, task, class balance, and the questions the data cannot answer."""
    from veripattern.data_profile import profile_dataset

    try:
        report = profile_dataset(_load_frame(source), target, groups=groups, time=time)
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(report.model_dump_json(indent=2))


@app.command("automl")
def automl_cmd(
    source: Path = typer.Argument(..., help="CSV, JSON or Parquet table"),
    target: str = typer.Option(..., help="Target column"),
    out: Path = typer.Option(..., "--out", help="Directory for the model package and report"),
    groups: str | None = typer.Option(None, help="Hold out and cross-validate whole entities"),
    time: str | None = typer.Option(None, help="Validate forward in time on this column"),
    task: str = typer.Option("auto", help="auto, classification or regression"),
    seed: int = typer.Option(42),
    no_tune: bool = typer.Option(False, "--no-tune", help="Skip hyperparameter search"),
    accept_defaults: bool = typer.Option(False, "--accept-defaults",
                                         help="Proceed with a random split even if the data suggests groups or time"),
    report_only: bool = typer.Option(False, "--report-only", help="Exit 0 even when no model is offered"),
) -> None:
    """Build, compare, leakage-audit and package a tabular model; stop and ask when the data is ambiguous."""
    from veripattern.automodel import automodel

    if task not in ("auto", "classification", "regression"):
        raise typer.BadParameter("Choose auto, classification or regression.", param_hint="--task")
    try:
        result = automodel(_load_frame(source), target, groups=groups, time=time, task=task,  # type: ignore[arg-type]
                           seed=seed, tune=not no_tune, accept_defaults=accept_defaults, out_dir=out)
    except (OSError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(result.model_dump_json(indent=2))
    if result.status != "READY" and not report_only:
        raise typer.Exit(1)


@app.command("evidence-card")
def evidence_card(
    name: str = typer.Option(..., help="Model name"),
    version: str = typer.Option(..., help="Model version"),
    items: list[Path] = typer.Option([], "--items", help="JSON list of evidence items (repeatable)"),
    dvc_lock: Path | None = typer.Option(None, help="dvc.lock to record dataset fingerprints"),
    mlflow_run: Path | None = typer.Option(None, help="MLflow file-store run directory"),
    artifact: Path | None = typer.Option(None, help="Model file to hash"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON card"),
    html_out: Path | None = typer.Option(None, "--html", help="Write an HTML card"),
) -> None:
    """Build a portable evidence card that separates verified, failed, missing and not-evaluated evidence."""
    from veripattern.evidence_card import (
        build_evidence_card,
        items_from_dvc_lock,
        items_from_mlflow_run,
        load_items,
        render_card_html,
    )

    try:
        collected = [i for path in items for i in load_items(path)]
        if dvc_lock is not None:
            collected += items_from_dvc_lock(dvc_lock)
        if mlflow_run is not None:
            collected += items_from_mlflow_run(mlflow_run)
        card = build_evidence_card(name, version, collected, artifact=artifact)
    except (OSError, TypeError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if html_out is not None:
        html_out.write_text(render_card_html(card), encoding="utf-8")
    text = card.model_dump_json(indent=2)
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@app.command("pattern-transfer")
def pattern_transfer(
    pattern_id: str = typer.Argument(..., help="Pattern ID in the local registry"),
    source: Path = typer.Argument(..., help="Separate labeled target dataset"),
    target: str = typer.Option(..., help="Target label column"),
    task: str = typer.Option(..., help="classification or regression"),
    groups: str | None = typer.Option(None, help="Entity column for grouped evaluation"),
    timestamp: str | None = typer.Option(None, help="Prediction timestamp for walk-forward evaluation"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
    output: Path | None = typer.Option(None, "--out", help="Write the JSON transfer report"),
) -> None:
    """Measure whether a registered pattern helps on a separate labeled dataset."""
    from veripattern.analyze import _load_input_table, _to_frame

    if task not in ("classification", "regression"):
        raise typer.BadParameter("Choose classification or regression.", param_hint="--task")
    if groups is not None and timestamp is not None:
        raise typer.BadParameter("This command supports grouped or temporal evaluation separately; use the Python API for combined designs.")
    metadata = [col for col in (target, groups, timestamp) if col is not None]
    if len(set(metadata)) != len(metadata):
        raise typer.BadParameter("The target and split columns must be distinct.")
    try:
        frame = _to_frame(_load_input_table(source))
        missing = [col for col in metadata if col not in frame or frame[col].isna().any()]
        if missing:
            raise ValueError(f"Missing columns or values: {', '.join(missing)}.")
        report = _get_engine(db).evaluate_transfer(
            pattern_id, frame.drop(columns=metadata), frame[target].to_numpy(),
            task_type=task,
            groups=frame[groups].to_numpy() if groups is not None else None,
            timestamps=frame[timestamp] if timestamp is not None else None,
            cv_strategy="group" if groups is not None else "walk_forward" if timestamp is not None else "auto",
            require_timestamps=timestamp is not None,
        )
    except (OSError, KeyError, ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _write_release_check(report.model_dump_json(indent=2), output, blocked=False)


@app.command("validate-suite")
def validate_suite_cmd(
    source: Path = typer.Argument(..., help="Input dataset CSV, JSON, Parquet, or NPY"),
    target: str = typer.Option(..., help="Target column name"),
    timestamp: str | None = typer.Option(None, help="Timestamp column name"),
    label_end_col: str | None = typer.Option(None, "--label-end-col", help="Optional overlapping label end-time column"),
    groups: str | None = typer.Option(None, help="Group/entity column name"),
    n_trials: int = typer.Option(1, help="Number of searched rules/strategies for overfitting penalty"),
    n_placebo: int = typer.Option(20, help="Number of placebo permutations & random-entry trials (>= 12 recommended)"),
    horizon: int | None = typer.Option(None, "--horizon", help="Forecast horizon rows when timestamps are supplied"),
    purge_samples: int = typer.Option(0, help="Explicit purge gap rows"),
    embargo_pct: float = typer.Option(0.01, help="Embargo fraction after boundaries"),
    json_out: Path | None = typer.Option(None, "--json", help="Write machine-readable verdict JSON"),
) -> None:
    """Offline purged walk-forward, leakage, multiple-testing & placebo validation suite."""
    from veripattern.analyze import _load_input_table, _to_frame
    from veripattern.validation.robustness import validate_series

    df = _to_frame(_load_input_table(source))
    rep = validate_series(
        df,
        target=target,
        timestamp=timestamp,
        label_end_times=label_end_col,
        groups=groups,
        purge_samples=purge_samples,
        embargo_pct=embargo_pct,
        n_trials=n_trials,
        n_placebo=n_placebo,
        forecast_horizon=horizon,
    )
    txt = rep.model_dump_json(indent=2)
    if json_out is not None:
        json_out.write_text(txt, encoding="utf-8")
    console.print_json(txt)
    if rep.verdict == "FAIL":
        raise typer.Exit(code=1)


from veripattern.cli.quality import register_quality_commands

register_quality_commands(app)


def legacy_upi_app() -> None:
    """Deprecated CLI alias redirecting `upi` invocations to `veripattern`."""
    typer.echo(
        "DeprecationWarning: The `upi` CLI command has been renamed to `veripattern`. "
        "Please switch to `veripattern` (legacy alias will be removed in v1.0.0).",
        err=True,
    )
    app()


if __name__ == "__main__":
    app()
