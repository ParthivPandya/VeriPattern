"""Verify core dependency slimness, optional extra completeness, and lazy extra error messages."""

from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_core_is_slim_and_all_extra_matches_union():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = set(pyproject["project"]["dependencies"])
    extras = pyproject["project"]["optional-dependencies"]

    optional_heavy = ("fastapi", "uvicorn", "typer", "rich", "torch", "xgboost", "lightgbm", "duckdb", "psycopg2-binary", "fastmcp", "boto3")
    for dep in core_deps:
        pkg_name = dep.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
        assert pkg_name not in optional_heavy, f"Optional package '{pkg_name}' should not be in core dependencies"

    expected_runtime_extras = ("cli", "api", "postgres", "duckdb", "gbdt", "ml", "mcp", "s3")
    for name in expected_runtime_extras:
        assert name in extras, f"Missing expected optional-dependency group '{name}'"

    union_pkgs = sorted({pkg for name in expected_runtime_extras for pkg in extras[name]})
    assert sorted(set(extras["all"])) == union_pkgs

    for tg_extra in ("lightning", "transformers", "llm", "tensorflow", "catboost", "optuna", "mlflow", "wandb", "tracking"):
        assert tg_extra in extras, f"Missing expected TrainGuard optional-dependency group '{tg_extra}'"


def test_lazy_api_and_cli_import_errors_suggest_correct_extras(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.delitem(sys.modules, "veripattern.api", raising=False)
    monkeypatch.delitem(sys.modules, "veripattern.api.app", raising=False)
    api_mod = importlib.import_module("veripattern.api")
    with pytest.raises(ImportError, match=r'veripattern\[api\]'):
        _ = api_mod.create_app

    monkeypatch.setitem(sys.modules, "typer", None)
    monkeypatch.delitem(sys.modules, "veripattern.cli", raising=False)
    monkeypatch.delitem(sys.modules, "veripattern.cli.main", raising=False)
    cli_mod = importlib.import_module("veripattern.cli")
    with pytest.raises(ImportError, match=r'veripattern\[cli\]'):
        _ = cli_mod.app

    with pytest.raises(SystemExit) as exc_info:
        cli_mod.cli_entrypoint()
    assert exc_info.value.code == 1
