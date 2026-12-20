import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_generated_capability_matrix_is_current():
    pytest.importorskip("typer")
    spec = importlib.util.spec_from_file_location("gen_matrix", ROOT / "scripts" / "generate_capability_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.render(), (
        "Run: python scripts/generate_capability_matrix.py")
