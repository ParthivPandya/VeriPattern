"""F-H1: placeholders and junk must not widen the dominant inferred format."""

from __future__ import annotations

import random

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError
from veripattern.inference import infer_regex
from veripattern.inference.evaluation import DATASETS, evaluate_dataset

PLACEHOLDERS = ["N/A", "???", "unknown", "TBD", "-", "n/a", "null?", "missing", "xx", "none"]


def _values(n_valid: int = 990, seed: int = 1) -> list[str]:
    rng = random.Random(seed)
    return [f"AB-{rng.randint(0, 9999):04d}" for _ in range(n_valid)] + PLACEHOLDERS


def test_the_reviews_placeholder_case_no_longer_widens_the_dominant_format():
    result = infer_regex(_values())
    assert result.regex == "^AB-[0-9]{4}$"  # was ^(?:[A-Za-z]{1,7}(?:-[0-9]{4})?|[A-Za-z]/[A-Za-z]|-|\?{3})$
    assert result.status == "partial" and result.coverage == pytest.approx(990 / 1000)
    assert not result.matches("zzz-9999") and not result.matches("unknown-1234") and result.matches("AB-0042")
    assert result.set_aside_count == 10 and set(result.set_aside_examples) <= set(PLACEHOLDERS)
    assert any("set aside" in w for w in result.warnings)
    assert result.to_dict()["set_aside"] == {"count": 10, "examples": result.set_aside_examples}
    assert "examples" not in result.to_dict(include_examples=False)["set_aside"]


def test_the_opt_out_restores_the_old_behaviour_and_warns():
    result = infer_regex(_values(), noise_floor=None)
    assert result.set_aside_count == 0 and result.status == "inferred"
    assert result.matches("zzz-9999")  # the widened expression the review described


def test_nothing_is_set_aside_without_a_dominant_format_or_enough_data():
    rng = random.Random(2)
    two_families = [f"AB-{rng.randint(0, 9999):04d}" for _ in range(60)] + [f"{rng.randint(0, 999999):06d}" for _ in range(40)]
    assert infer_regex(two_families).set_aside_count == 0  # 60 % is not dominant: both families are kept
    small = [f"AB-{i:04d}" for i in range(40)] + ["N/A"]
    assert infer_regex(small).set_aside_count == 0  # one example is 2.4 %: above the floor, so it is a format of its own


def test_legitimate_rare_formats_above_the_floor_are_kept():
    rng = random.Random(3)
    data = [f"ACC-{rng.randint(0, 99999999):08d}" for _ in range(960)] + [f"ACC-{rng.randint(0, 99999999):08d}-R" for _ in range(40)]  # 4 %
    result = infer_regex(data)
    assert result.set_aside_count == 0 and result.matches("ACC-12345678-R") and result.coverage == 1.0


def test_noise_floor_is_validated_and_configurable():
    with pytest.raises(ConfigurationError):
        infer_regex(["a"], noise_floor=0.9)
    with pytest.raises(ConfigurationError):
        infer_regex(["a"], noise_floor=-0.1)
    mixed = _values()
    assert infer_regex(mixed, noise_floor=0.0).set_aside_count == 0  # a floor of 0 never sets anything aside
    assert infer_regex(mixed, noise_floor=0.05).set_aside_count == 10


def test_discovery_reports_the_set_aside_values_as_unclassified():
    column = _values()
    col = vp.discover({"code": column}).columns["code"]
    assert [p.regex for p in col.patterns] == ["^AB-[0-9]{4}$"]
    assert col.unclassified == 10


def test_the_noisy_evaluation_dataset_improves():
    ds = next(d for d in DATASETS if d.name == "noisy_training")
    row = evaluate_dataset(ds, train_size=400, eval_size=300, seeds=3)
    assert row["recall"] >= 0.99 and row["fpr"] == 0.0
    assert row["alternatives"] == 1.0 and row["example_regex"] == "^TKT-[0-9]{6}$"
