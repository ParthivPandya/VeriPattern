# Contributing to VeriPattern *(formerly UPI)*

Thank you for contributing to **VeriPattern**!

## Development Setup

```bash
pip install -e ".[dev]"
ruff check src tests && bandit -r src -q && pytest -v
```

## Requirements for Pull Requests

1. All new engines or discovery algorithms must implement `DiscoveryAlgorithm` metadata (`algorithm_id`, `complexity`, `license`, `known_limitations`).
2. Never add mandatory LLM, GPU, or external broker dependencies to core `veripattern`.
3. Include unit, negative, leakage-prevention, and reproducibility tests for every new feature.
4. Keep Python `>=3.11` compatibility and update relevant documentation in `docs/` when changing public schemas or APIs.

## Data-quality layer (`quality`, `patterns`, `inference`, `profiling`, `fingerprinting`, `monitoring`, `contract`, `ml`, `llm`, `repair`, `nlrules`)

- Install the optional dependencies the tests use: `pip install -e ".[dev,cli,parquet,yaml,polars]"`. Tests that need an optional package use `pytest.importorskip`.
- Keep changes additive: do not rename or change the behaviour of existing public names or legacy CLI commands ([API compatibility](docs/development/API_COMPATIBILITY.md)). New CLI commands that would clash with legacy ones go under `veripattern dq`.
- Never present inferred output as enforced: inferred rules, contracts and repairs must stay proposals until explicitly approved.
- Values must be redacted in exports by default; contracts, fingerprints and plans are parsed as data only (no `eval`/`exec`, YAML via `safe_load`).
- Claims in docs must be backed by a test or a measurement you can reproduce; label synthetic evidence as synthetic and record unresolved choices in [DECISIONS](docs/development/DECISIONS.md).
- Add or add to a test module under `tests/` (unit, edge cases, safety); examples under `examples/data_quality/` are executed by `tests/test_examples.py`, and README `python` blocks by `tests/test_readme_examples.py`.
- After changing CLI commands or tests, regenerate the capability matrix: `python scripts/generate_capability_matrix.py` (a test fails when `docs/GENERATED_CAPABILITIES.md` is stale).
- Benchmarks: `python benchmarks/data_quality/run.py --help`; commit only measured numbers with the environment recorded.
