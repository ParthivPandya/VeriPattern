"""Documentation examples are executable: every example must run and print what the docs say it prints."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "data_quality"

EXPECTED = {
    "basic_validation.py": ["PATTERN_MISMATCH", "2 invalid records, 5 issue occurrences"],
    "custom_patterns.py": ["PatternRegistryError", "limitations:"],
    "automatic_discovery.py": ["Pattern A", "status: candidate"],
    "regex_inference.py": ["^INV-[0-9]{4}-[0-9]{4}$", "conflicting_examples", "uuid: ^[a-z0-9]{8}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{12}$", "free text: inconclusive unstructured None"],
    "pandas_validation.py": ["identical to records result: True"],
    "polars_validation.py": [],
    "data_quality_report.py": ["quality score", "profile.html"],
    "pattern_drift.py": ["pattern_drift", "accepted findings"],
    "ml_dataset_check.py": ["TRAIN_TEST_OVERLAP", "ready: False"],
    "llm_dataset_check.py": ["LLM_POSSIBLE_PII", "estimated"],
    "fingerprinting.py": ["structural similarity", "contains the first id? False"],
    "data_contracts.py": ["nothing is enforced", "reloaded equal: True"],
    "repair_plan.py": ["dry run", "nothing was discarded"],
    "natural_language_rules.py": ["NOTHING IS ENFORCED", "still need individual review"],
    "pattern_learner.py": ["Segment 1:\nTwo uppercase alphabetic characters", "with placeholders: ^AB-[0-9]{4}$ | set aside: 10", "free text: No pattern was learned"],
    "dataset_diff.py": ["Dataset Changes", "Rows modified                   12", "breaking: [('name', 'column_removed')]"],
    "synthetic_data.py": ["not a privacy guarantee", "same seed, same data: True", "ids are new: True"],
    "sklearn_pipeline.py": ["blocked before the model: 5 of 5 record(s) invalid", "approvals: ml-pipeline"],
}


@pytest.fixture(scope="module", autouse=True)
def sample_data():
    if not (EXAMPLES / "data" / "customers.csv").exists():
        subprocess.run([sys.executable, str(EXAMPLES / "generate_sample_data.py")], check=True)


def test_every_example_is_covered():
    present = {p.name for p in EXAMPLES.glob("*.py")} - {"generate_sample_data.py"}
    assert present == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_runs(name):
    if name == "pandas_validation.py":
        pytest.importorskip("pandas")
    if name == "polars_validation.py":
        pytest.importorskip("polars")
    if name == "sklearn_pipeline.py":
        pytest.importorskip("pandas")
        pytest.importorskip("sklearn")
    result = subprocess.run([sys.executable, str(EXAMPLES / name)], capture_output=True, text=True, encoding="utf-8", timeout=300, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    for fragment in EXPECTED[name]:
        assert fragment in result.stdout, f"{name}: {fragment!r} missing from output:\n{result.stdout[-1500:]}"


def test_sample_data_is_synthetic_and_small():
    sizes = {p.name: p.stat().st_size for p in (EXAMPLES / "data").iterdir()}
    assert sizes and max(sizes.values()) < 50_000
    text = (EXAMPLES / "data" / "customers.csv").read_text(encoding="utf-8")
    assert "example.com" in text  # reserved documentation domain; no real addresses
