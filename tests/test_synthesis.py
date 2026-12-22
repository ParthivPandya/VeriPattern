"""F16 - synthetic data from discovered patterns, and the regex sampler under it."""

from __future__ import annotations

import datetime as dt
import random
import re

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError
from veripattern.synthesis import PRIVACY_NOTE, UnsupportedPatternError, sample_regex

PATTERNS = [
    r"^CUS-[0-9]{6}$", r"^[A-Z]{2}-[0-9]{4}-[0-9]{3}$", r"^(?:ORD-[0-9]{4}-[0-9]{6}|ORDER-[0-9]{8})$", r"^[A-Z]{3}-[0-9]{4}(?:-[A-Z])?$",
    r"^[a-z0-9]{8}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{12}$", r"^[^\W\d_]{2,8}-[0-9]{4}$", r"^[^\W_]{3,5}$", r"^[A-Za-z0-9]{3,14}$",
    r"^[0-9]{3}-[0-9]{4}(?: x[0-9]{1,3})?$", r"^[A-Z]{2}[0-9]+$", r"^\d{3}\.\d{2}$", r"^a{2,}b*$", r"^(?:\(?[0-9]{3}\)? ?)[0-9]{3}-[0-9]{4}$",
]  # fmt: skip


@pytest.mark.parametrize("pattern", PATTERNS)
def test_sampled_strings_fully_match_their_pattern(pattern):
    rng = random.Random(1)
    compiled = re.compile(pattern)
    for _ in range(300):
        assert compiled.fullmatch(sample_regex(pattern, rng)), pattern


def test_every_pattern_vp_infers_can_be_sampled_and_matches():
    for samples in (["AB-2024-001", "CD-2025-002", "EF-2026-003"], ["ORD-2024-000123", "ORDER-12345678"] * 6, ["Müller-1234", "Иванов-5678", "田中-9012"] * 5,
                    [f"{a}-{b}" for a in ("x1", "yy22", "zz3") for b in range(12)]):  # fmt: skip
        inferred = vp.infer_regex(samples)
        rng = random.Random(2)
        for _ in range(100):
            assert inferred.matches(sample_regex(inferred.regex, rng)), inferred.regex


def test_unsupported_constructs_and_oversized_output_are_refused():
    for bad in (r"(?=a)a", r"(a)\1", r"(?(1)a|b)", "(unclosed"):
        with pytest.raises(UnsupportedPatternError):
            sample_regex(bad, random.Random(0))
    with pytest.raises(UnsupportedPatternError, match="length"):
        sample_regex(r"(?:[a-z]{9999}){9}", random.Random(0))


def _original(n: int = 400, seed: int = 0) -> dict[str, list]:
    rng = random.Random(seed)
    return {
        "customer_id": [f"CUS-{i:06d}" for i in range(n)],
        "email": [f"user{i}@example.com" for i in range(n)],
        "age": [rng.randint(18, 90) for _ in range(n)],
        "balance": [round(rng.uniform(-50, 5000), 2) for _ in range(n)],
        "active": [rng.random() < 0.7 for _ in range(n)],
        "signup": [dt.date(2020, 1, 1) + dt.timedelta(days=rng.randint(0, 900)) for _ in range(n)],
        "ref": [None if i % 10 == 0 else f"R{rng.randint(0, 9999):04d}" for i in range(n)],
        "iso_text": [(dt.date(2021, 1, 1) + dt.timedelta(days=rng.randint(0, 400))).isoformat() for _ in range(n)],
        "notes": [" ".join(rng.choice(["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and", "runs"]) for _ in range(rng.randint(2, 9))) + rng.choice([".", "", "!"]) for _ in range(n)],
    }  # fmt: skip


def test_generation_follows_the_discovered_structure():
    data = _original()
    profile = vp.discover(data)
    synthetic = profile.generate(rows=2000, seed=42)
    assert len(synthetic) == 2000 and set(synthetic.columns) == set(data)
    ids = synthetic.columns["customer_id"]
    assert all(re.fullmatch(r"CUS-[0-9]{6}", v) for v in ids) and len(set(ids)) == 2000  # a unique-looking id column stays unique
    assert all(re.fullmatch(r"user[0-9]+@example\.com", v) for v in synthetic.columns["email"]) or all("@" in v for v in synthetic.columns["email"])
    assert all(18 <= v <= 90 and isinstance(v, int) for v in synthetic.columns["age"])
    assert all(-50 <= v <= 5000 for v in synthetic.columns["balance"])
    assert {v for v in synthetic.columns["active"]} == {True, False}
    assert all(dt.date(2020, 1, 1) <= v <= dt.date(2022, 6, 20) and isinstance(v, dt.date) for v in synthetic.columns["signup"])
    refs = synthetic.columns["ref"]
    assert 0.05 < sum(v is None for v in refs) / len(refs) < 0.16  # the original null rate was 10 %
    assert all(v is None or re.fullmatch(r"R[0-9]{4}", v) for v in refs)
    iso = synthetic.columns["iso_text"]
    assert all(dt.date.fromisoformat(v) for v in iso)  # valid calendar dates, not random digit strings
    assert any("iso_text" in a and "date range is not retained" in a for a in synthetic.report.assumptions)


def test_free_text_is_not_generated_and_the_report_says_so():
    synthetic = vp.discover(_original()).generate(rows=50, seed=1)
    assert set(synthetic.columns["notes"]) == {None} and "notes" in synthetic.report.skipped_columns
    assert "notes" not in synthetic.report.generated_columns
    assert any("notes was not generated" in w for w in synthetic.report.warnings)


def test_output_is_deterministic_and_seed_dependent():
    profile = vp.discover(_original())
    a, b, c = profile.generate(rows=300, seed=7), profile.generate(rows=300, seed=7), profile.generate(rows=300, seed=8)
    assert a.to_dict() == b.to_dict() and a.to_dict() != c.to_dict()
    assert profile.generate(rows=0).to_dict()["age"] == [] and len(profile.generate(rows=0)) == 0


def test_the_reference_copy_check_avoids_original_rows_and_ids():
    data = _original(300)
    # a small-vocabulary table where naive generation would copy rows by chance
    small = {"plan": ["free", "pro"] * 150, "tier": [i % 3 for i in range(300)], "id": [f"ID-{i:04d}" for i in range(300)]}
    for table in (data, small):
        profile = vp.discover(table)
        synthetic = profile.generate(rows=1500, seed=3, reference=table)
        report = synthetic.report
        assert report.reference_checked and report.row_copies == 0
        originals = {tuple(str(table[c][i]) for c in report.generated_columns) for i in range(300)}
        generated = {tuple(str(synthetic.columns[c][i]) for c in report.generated_columns) for i in range(1500)}
        assert not (originals & generated)
    ids = vp.discover(small).generate(rows=200, seed=1, reference=small).columns["id"]
    assert not set(ids) & set(small["id"])  # a unique-looking column never reuses an original value
    assert "copy check" in vp.discover(small).generate(rows=10, seed=1, reference=small).report.format().lower()


def test_without_a_reference_the_report_states_that_nothing_was_checked():
    report = vp.discover(_original()).generate(rows=20, seed=1).report
    assert not report.reference_checked and "NOT checked" in report.format() and report.privacy_note == PRIVACY_NOTE
    assert "not a privacy guarantee" in report.format().lower() and report.to_dict()["privacy_note"] == PRIVACY_NOTE


def test_low_entropy_columns_overlap_by_construction_and_it_is_reported_not_hidden():
    data = {"flag": ["A", "B"] * 100}
    report = vp.discover(data).generate(rows=100, seed=1, reference=data).report
    assert report.value_overlap["flag"] > 0 and report.row_copies > 0  # two possible rows, both exist originally
    assert any("too small to avoid copies" in w for w in report.warnings)


def test_synthetic_ids_validate_against_a_contract_learned_from_the_original():
    data = _original(300)
    profile = vp.discover(data)
    subset = {"customer_id": data["customer_id"], "ref": data["ref"]}
    contract = vp.contract.infer(subset, dataset="d")
    contract.approve("customer_id", by="t")
    contract.approve("ref", ["pattern"], by="t")
    synthetic = profile.generate(rows=500, seed=5)
    cols = {"customer_id": synthetic.columns["customer_id"], "ref": synthetic.columns["ref"]}
    result = contract.validate(cols)
    assert result.valid, result.explanation


def test_columns_subset_exports_and_argument_errors(tmp_path):
    pd = pytest.importorskip("pandas")
    profile = vp.discover(_original())
    synthetic = profile.generate(rows=25, seed=2, columns=["customer_id", "age"])
    assert list(synthetic.columns) == ["customer_id", "age"] and len(synthetic.records()) == 25 and next(iter(synthetic))["age"] == synthetic.columns["age"][0]
    frame = synthetic.to_pandas()
    assert isinstance(frame, pd.DataFrame) and frame.shape == (25, 2)
    path = tmp_path / "s.csv"
    synthetic.to_csv(str(path))
    assert path.read_text().splitlines()[0] == "customer_id,age" and "SyntheticData(" in repr(synthetic)
    with pytest.raises(ConfigurationError, match="rows"):
        profile.generate(rows=-1)
    with pytest.raises(ConfigurationError, match="not in the profile"):
        profile.generate(rows=5, columns=["nope"])


def test_reference_may_be_a_file_and_lacking_columns_skips_the_row_check(tmp_path):
    data = {"id": [f"ID-{i:04d}" for i in range(100)], "n": list(range(100))}
    path = tmp_path / "ref.csv"
    path.write_text("id,n\n" + "\n".join(f"{a},{b}" for a, b in zip(data["id"], data["n"], strict=True)) + "\n")
    assert vp.discover(data).generate(rows=50, seed=1, reference=path).report.reference_checked
    partial = tmp_path / "partial.csv"
    partial.write_text("id\n" + "\n".join(data["id"]) + "\n")
    report = vp.discover(data).generate(rows=50, seed=1, reference=partial).report
    assert any("row-copy check was skipped" in w for w in report.warnings)
