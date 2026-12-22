"""F11 fingerprints and F07 drift detection."""

from __future__ import annotations

import json
import math
import random

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.fingerprinting import Fingerprint, FingerprintConfig, load_fingerprint
from veripattern.monitoring import DriftConfig, DriftSeverity, stats


def make_rows(n=400, seed=0, *, prefix="CUS", countries=("US", "IN", "DE"), age_mean=40.0, null_rate=0.0, amount_scale=100.0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        rows.append({
            "customer_id": f"{prefix}-{rng.randint(0, 999999):06d}",
            "country": rng.choice(countries),
            "age": None if rng.random() < null_rate else round(rng.gauss(age_mean, 10)),
            "amount": round(rng.expovariate(1 / amount_scale), 2),
            "email": f"user{rng.randint(0, 10**6)}@example.com",
        })
    return rows


BASE = make_rows(seed=1)


# --- statistics --------------------------------------------------------------------------------------------------
def test_js_divergence_properties():
    p = {"a": 0.5, "b": 0.5}
    assert stats.js_divergence(p, p) == 0.0
    assert stats.js_divergence({"a": 1.0}, {"b": 1.0}) == pytest.approx(1.0)
    assert stats.js_divergence(p, {"a": 0.9, "b": 0.1}) == stats.js_divergence({"a": 0.9, "b": 0.1}, p)
    assert stats.js_divergence({}, p) == 0.0


def test_psi_and_effect_sizes():
    assert stats.psi([0.25] * 4, [0.25] * 4) == 0.0
    assert stats.psi([0.5, 0.5], [0.0, 1.0]) > 1.0  # zero bins are floored, not infinite
    assert stats.psi([0.1, 0.9], [0.2, 0.8]) == pytest.approx((0.2 - 0.1) * math.log(2) + (0.8 - 0.9) * math.log(0.8 / 0.9))
    assert stats.cohens_h(0.5, 0.5) == 0 and stats.cohens_h(0.9, 0.1) > 1.5
    with pytest.raises(ValueError):
        stats.psi([0.5], [0.5, 0.5])


def test_two_proportion_z_and_chi_square_and_bh():
    z, p = stats.two_proportion_z(50, 100, 50, 100)
    assert z == 0 and p == 1.0
    _, p = stats.two_proportion_z(10, 1000, 60, 1000)
    assert p < 1e-6
    assert stats.two_proportion_z(0, 0, 1, 1) == (0.0, 1.0)
    assert stats.two_proportion_z(0, 10, 0, 10) == (0.0, 1.0)  # degenerate pooled variance
    assert stats.chi_square_homogeneity({"a": 50, "b": 50}, {"a": 50, "b": 50})[2] == pytest.approx(1.0)
    assert stats.chi_square_homogeneity({"a": 90, "b": 10}, {"a": 10, "b": 90})[2] < 1e-10
    assert stats.chi_square_homogeneity({"a": 3, "b": 1}, {"a": 2, "b": 2}) is None  # expected counts too small
    adjusted = stats.bh_adjust([0.01, 0.04, 0.03, 0.005, None])
    assert adjusted[4] is None
    assert adjusted[:4] == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_sketch_functions_on_known_distributions():
    uniform = {i / 20: i / 20 * 100 for i in range(21)}
    shifted = {k: v + 50 for k, v in uniform.items()}
    assert stats.cdf_from_quantiles(uniform, 50) == pytest.approx(0.5)
    assert stats.cdf_from_quantiles(uniform, -1) == 0.0 and stats.cdf_from_quantiles(uniform, 1000) == 1.0
    assert stats.wasserstein_from_sketches(uniform, shifted) == pytest.approx(50.0)
    assert stats.ks_from_sketches(uniform, shifted) == pytest.approx(0.5, abs=0.03)
    assert stats.psi_from_sketches(uniform, uniform) == pytest.approx(0.0, abs=1e-9)
    assert stats.psi_from_sketches(uniform, shifted) > 0.25
    assert stats.psi_from_sketches({k: 1.0 for k in uniform}, uniform) is None  # constant baseline


# --- fingerprint content ------------------------------------------------------------------------------------------------
def test_fingerprint_describes_structure_not_records():
    fp = vp.fingerprint(BASE)
    assert fp.n_rows == 400 and list(fp.columns) == ["customer_id", "country", "age", "amount", "email"]
    cid = fp.columns["customer_id"]
    assert cid.dtype == "string" and cid.patterns[0]["regex"] == "^CUS-[0-9]{6}$" and cid.common_prefix == "CUS-"
    assert cid.categories is None  # a (near) unique identifier never gets a category table
    assert fp.columns["country"].categories.keys() == {"US", "IN", "DE"}
    age = fp.columns["age"]
    assert age.dtype == "integer" and set(age.numeric["quantiles"]) == {str(q) for q in range(0, 101, 5)}
    assert fp.columns["email"].semantic_type == "email"
    text = fp.to_json()
    assert not any(row["customer_id"] in text for row in BASE[:50]) and not any(row["email"] in text for row in BASE[:50])
    assert fp.size_bytes < 20_000


def test_fingerprint_is_deterministic_and_order_independent():
    a = vp.fingerprint(BASE).to_json()
    b = vp.fingerprint(BASE).to_json()
    shuffled = list(BASE)
    random.Random(5).shuffle(shuffled)
    c = vp.fingerprint(shuffled).to_json()
    assert a == b == c
    assert "created" not in a  # no timestamps: identical data gives identical bytes


def test_privacy_levels_control_what_is_retained():
    structure = vp.fingerprint(BASE, privacy="structure")
    standard = vp.fingerprint(BASE, privacy="standard")
    for col in structure.columns.values():
        assert col.categories is None and not col.patterns and col.common_prefix is None
        if col.numeric:
            assert "min" not in col.numeric and "0" not in col.numeric["quantiles"] and "100" not in col.numeric["quantiles"]
    assert structure.columns["customer_id"].shapes[0]["mask"] == "A{3}-9{6}"
    assert "CUS" not in structure.to_json()
    assert standard.columns["age"].numeric["min"] <= standard.columns["age"].numeric["max"]
    assert len(vp.fingerprint(BASE, privacy="detailed").to_json()) >= len(standard.to_json())
    with pytest.raises(ConfigurationError):
        FingerprintConfig(privacy="public")


def test_rare_categories_and_rare_patterns_are_suppressed():
    rows = [{"k": "common", "v": f"AAA-{i:04d}"} for i in range(200)] + [{"k": "RareSecretValue", "v": "ZZ9"}] + [{"k": "common", "v": f"AAA-{i:04d}"} for i in range(200, 220)]
    fp = vp.fingerprint(rows, min_count=5)
    text = fp.to_json()
    assert "RareSecretValue" not in text
    assert fp.columns["k"].categories.get("__other__", 0) > 0
    assert all(p["regex"] is None for p in fp.columns["v"].patterns if p.get("suppressed")) and any(p.get("suppressed") for p in fp.columns["v"].patterns)
    assert "ZZ9" not in text


def test_small_empty_and_degenerate_inputs():
    empty = vp.fingerprint([])
    assert empty.n_rows == 0 and set(empty.columns) <= {"values"}
    only_missing = vp.fingerprint({"a": [None, None, None]})
    assert only_missing.columns["a"].dtype == "empty" and only_missing.columns["a"].null_rate == 1.0
    tiny = vp.fingerprint([{"a": 1}, {"a": 2}])
    assert tiny.columns["a"].numeric["quantiles"]["50"] == 1.5
    const = vp.fingerprint({"a": ["x"] * 50})
    assert const.columns["a"].common_prefix is None  # a constant column does not leak its value through "prefix"


def test_save_and_load_round_trip(tmp_path):
    fp = vp.fingerprint(BASE, label="customers")
    path = tmp_path / "customers.vpf"
    fp.save(path)
    loaded = load_fingerprint(path)
    assert loaded.to_json() == fp.to_json() and loaded.label == "customers"
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == "veripattern.fingerprint"
    assert vp.load_fingerprint(path).describe().startswith("Fingerprint customers")


def test_compatibility_rules_and_corrupt_files(tmp_path):
    good = vp.fingerprint(BASE[:50]).to_dict()
    future = {**good, "format_version": "2.0"}
    with pytest.raises(UnsupportedInputError, match="not supported"):
        Fingerprint.from_dict(future)
    minor = Fingerprint.from_dict({**good, "format_version": "1.7", "unknown_new_field": 1})
    assert minor.format_version == "1.7"  # newer minor versions load; unknown fields are ignored
    with pytest.raises(UnsupportedInputError, match="Not a VeriPattern"):
        Fingerprint.from_dict({"format": "other"})
    broken = tmp_path / "x.vpf"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="line 1"):
        load_fingerprint(broken)
    with pytest.raises(FileNotFoundError):
        load_fingerprint(tmp_path / "missing.vpf")
    hostile = tmp_path / "h.vpf"
    hostile.write_text(json.dumps({**good, "label": "__import__('os').system('echo pwned')"}), encoding="utf-8")
    assert load_fingerprint(hostile).label.startswith("__import__")  # data, never executed


def test_sampling_is_disclosed():
    fp = vp.fingerprint(BASE, sample=100, seed=2)
    assert fp.n_rows == 100 and fp.sampled_from == 400
    assert vp.fingerprint(BASE, sample=100, seed=2).to_json() == fp.to_json()


# --- drift: identical / benign ---------------------------------------------------------------------------------------
def test_identical_and_reordered_datasets_show_no_drift():
    baseline = vp.learn(BASE)
    shuffled = list(BASE)
    random.Random(1).shuffle(shuffled)
    for current in (BASE, shuffled):
        report = baseline.compare(current)
        assert not report.drifted and report.similarity["score"] == pytest.approx(1.0)
        assert report.max_severity is DriftSeverity.INFO


def test_fresh_sample_from_same_distribution_is_not_flagged():
    baseline = vp.learn(BASE)
    for seed in (11, 12, 13):
        report = baseline.compare(make_rows(seed=seed, n=600))
        assert not report.drifted, report.format()
        assert report.similarity["score"] > 0.9


def test_many_noisy_columns_do_not_produce_false_alarms():
    def wide(seed):
        r = random.Random(seed)
        return [{f"c{j}": r.gauss(0, 1) for j in range(40)} for _ in range(500)]

    report = vp.learn(wide(1)).compare(wide(2))
    assert not report.drifted, report.format()


# --- drift: planted changes ------------------------------------------------------------------------------------------------
def test_identifier_pattern_change_reports_affected_records():
    baseline = vp.learn(BASE)
    current = make_rows(seed=2, prefix="CUSTOMER")
    report = baseline.compare(current)
    finding = next(f for f in report.findings if f.kind == "pattern_drift" and f.column == "customer_id")
    assert finding.severity is DriftSeverity.CRITICAL and finding.affected_pct == pytest.approx(1.0)
    assert "CUS-[0-9]{6}" in finding.explanation
    assert any(f.kind == "prefix_change" and f.baseline == "CUS-" for f in report.findings)
    assert finding.recommendations
    mixed = make_rows(seed=3, n=500)
    for row in mixed[:421]:
        row["customer_id"] = row["customer_id"].replace("CUS-", "CUSTOMER-")
    partial = next(f for f in baseline.compare(mixed).findings if f.kind == "pattern_drift")
    assert partial.affected_pct == pytest.approx(421 / 500)
    assert partial.evidence["method"].startswith("exact")


def test_schema_changes_and_type_changes():
    baseline = vp.learn(BASE)
    current = [{k: v for k, v in r.items() if k != "email"} | {"extra": 1} for r in BASE]
    report = baseline.compare(current)
    kinds = {(f.kind, f.column): f.severity for f in report.findings}
    assert kinds[("column_missing", "email")] is DriftSeverity.CRITICAL
    assert kinds[("column_added", "extra")] is DriftSeverity.LOW
    stringified = [{**r, "age": str(r["age"]) + "y"} for r in BASE]
    dtype = next(f for f in baseline.compare(stringified).findings if f.kind == "dtype_change")
    assert dtype.severity is DriftSeverity.CRITICAL and (dtype.baseline, dtype.current) == ("integer", "string")
    widened = [{**r, "age": float(r["age"]) + 0.5} for r in BASE]
    widening = next(f for f in baseline.compare(widened).findings if f.kind == "dtype_change")
    assert widening.severity is DriftSeverity.LOW


def test_column_order_is_only_reported_when_requested():
    baseline = vp.learn(BASE)
    reordered = [dict(reversed(list(r.items()))) for r in BASE]
    assert not any(f.kind == "column_order" for f in baseline.compare(reordered).findings)
    assert any(f.kind == "column_order" for f in baseline.compare(reordered, config=DriftConfig(check_order=True)).findings)


def test_category_changes():
    baseline = vp.learn(BASE)
    new_cat = make_rows(seed=4, countries=("US", "IN", "DE", "BR"))
    report = baseline.compare(new_cat)
    kinds = {f.kind for f in report.findings if f.column == "country"}
    assert "new_categories" in kinds and "category_distribution" in kinds
    removed = baseline.compare(make_rows(seed=5, countries=("US", "IN")))
    assert any(f.kind == "removed_categories" and "DE" in f.baseline for f in removed.findings)
    shifted = [{**r, "country": "US" if i % 10 else "IN"} for i, r in enumerate(BASE)]
    dist = next(f for f in baseline.compare(shifted).findings if f.kind == "category_distribution")
    assert dist.evidence["js_divergence"] > 0.2 and dist.severity.rank >= DriftSeverity.HIGH.rank


def test_numeric_distribution_and_range_changes():
    baseline = vp.learn(BASE)
    shifted = baseline.compare(make_rows(seed=6, age_mean=60.0))
    f = next(f for f in shifted.findings if f.kind == "numeric_distribution" and f.column == "age")
    assert f.severity.rank >= DriftSeverity.MEDIUM.rank and f.evidence["psi"] > 0.25
    assert f.baseline["median"] < f.current["median"] and "approximations" in f.evidence["method"]
    scaled = baseline.compare(make_rows(seed=7, amount_scale=1000.0))
    assert any(f.kind == "range_expansion" and f.column == "amount" and f.affected_pct is not None for f in scaled.findings)


def test_missing_value_rate_changes():
    baseline = vp.learn(BASE)
    report = baseline.compare(make_rows(seed=8, null_rate=0.3))
    f = next(f for f in report.findings if f.column == "age" and f.kind in {"nullability_change", "null_rate_change"})
    assert f.kind == "nullability_change" and f.severity.rank >= DriftSeverity.HIGH.rank
    assert f.baseline == 0.0 and f.current == pytest.approx(0.3, abs=0.07) and f.evidence["significant"] is True
    assert f.evidence["effect_size_cohens_h"] > 0.5
    tiny = baseline.compare(make_rows(seed=9, null_rate=0.012))
    assert not any(f.column == "age" and f.severity.rank >= DriftSeverity.LOW.rank for f in tiny.findings)


def test_significant_but_trivial_differences_are_not_escalated():
    ra = vp.learn([{"v": None if i % 100 == 0 else 1.0} for i in range(100_000)])
    rb = ra.compare([{"v": None if i % 100 < 2 else 1.0} for i in range(100_000)])
    f = next(f for f in rb.findings if f.kind in {"null_rate_change", "nullability_change"})
    assert f.evidence["significant"] is True and f.severity is DriftSeverity.INFO  # 1pp change: significant, not important


def test_small_samples_are_reported_as_insufficient():
    report = vp.learn(BASE[:10]).compare(make_rows(seed=3, n=10, prefix="X"))
    assert [f.kind for f in report.findings if f.kind == "insufficient_data"]
    assert not any(f.kind in {"pattern_drift", "numeric_distribution"} for f in report.findings)


def test_empty_current_dataset():
    report = vp.learn(BASE).compare([])
    assert {f.kind for f in report.findings} >= {"column_missing", "insufficient_data"}
    assert report.max_severity is DriftSeverity.CRITICAL


def test_constant_columns_and_sparse_categories():
    base = vp.learn({"c": [1.0] * 100, "s": ["a"] * 98 + ["b", "c"]})
    same = base.compare({"c": [1.0] * 100, "s": ["a"] * 98 + ["b", "c"]})
    assert not same.drifted
    changed = base.compare({"c": [2.0] * 100, "s": ["a"] * 98 + ["d", "e"]})
    assert isinstance(changed.to_dict()["findings"], list)  # no crash on zero-variance / sparse inputs


def test_accepted_changes_are_listed_but_do_not_count():
    baseline = vp.learn(BASE)
    current = make_rows(seed=2, prefix="CUSTOMER")
    report = baseline.compare(current, accept=["customer_id:pattern_drift", ("customer_id", "prefix_change"), {"column": "customer_id", "kind": "length_distribution"}])
    accepted = {f.kind for f in report.findings if f.accepted}
    assert accepted == {"pattern_drift", "prefix_change", "length_distribution"}
    assert report.max_severity.rank < DriftSeverity.CRITICAL.rank
    star = baseline.compare(current, accept=[{"column": "*", "kind": "*"}])
    assert not star.drifted and all(f.accepted for f in star.findings)
    with pytest.raises(ConfigurationError):
        baseline.compare(current, accept=["nonsense"])


def test_fingerprint_to_fingerprint_comparison_and_files(tmp_path):
    a, b = vp.learn(BASE), vp.fingerprint(make_rows(seed=2, prefix="CUSTOMER"))
    report = a.compare(b)
    finding = next(f for f in report.findings if f.kind == "pattern_drift")
    assert finding.evidence["method"].startswith("from pattern shares") and finding.severity.rank >= DriftSeverity.HIGH.rank
    a.save(tmp_path / "a.vpf")
    b.save(tmp_path / "b.vpf")
    via_files = vp.compare(str(tmp_path / "a.vpf"), str(tmp_path / "b.vpf"))
    assert [f.kind for f in via_files.findings] == [f.kind for f in report.findings]
    csv_path = tmp_path / "cur.csv"
    import csv

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(BASE[0]))
        writer.writeheader()
        writer.writerows(make_rows(seed=2, prefix="CUSTOMER"))
    assert any(f.kind == "pattern_drift" for f in a.compare(str(csv_path)).findings)


def test_privacy_level_mismatch_is_noted_not_fatal():
    report = vp.learn(BASE).compare(vp.fingerprint(make_rows(seed=3), privacy="structure"))
    assert any("privacy levels" in n for n in report.notes)
    structure_only = vp.learn(BASE, privacy="structure").compare(make_rows(seed=2, prefix="CUSTOMER"))
    assert any(f.kind == "shape_distribution" for f in structure_only.findings)


# --- similarity and reports --------------------------------------------------------------------------------------------------
def test_similarity_score_is_documented_decomposed_and_bounded():
    report = vp.learn(BASE).compare(make_rows(seed=2, prefix="CUSTOMER", countries=("US", "FR")))
    sim = report.similarity
    assert 0 <= sim["score"] < 1 and set(sim["components"]) == {"schema", "types", "nulls", "patterns", "distributions"}
    expected = sum(sim["weights"][k] * sim["components"][k] for k in sim["components"]) / sum(sim["weights"].values())
    assert sim["score"] == pytest.approx(expected) and "formula" in sim
    assert vp.learn([{"a": 1}] * 40).compare([{"b": "x"}] * 40).similarity["components"]["schema"] == 0.0


def test_report_exports_and_disclaimer():
    report = vp.learn(BASE).compare(make_rows(seed=2, prefix="CUSTOMER"))
    text = report.format()
    assert "Structural similarity" in text and "Affected records" in text and "not, by itself, evidence of concept drift" in text
    data = json.loads(report.to_json())
    assert data["summary"]["drifted"] is True and "disclaimer" in data
    assert report.to_markdown().startswith("# Drift report")
    html = report.to_html()
    assert "<script" not in html and html.startswith("<!DOCTYPE html>")
    assert [f.severity for f in report.by_severity("high")] == [f.severity for f in report.findings if f.severity.rank >= 3]
    assert report._repr_html_() == html


def test_html_escapes_hostile_column_names():
    rows = [{"<b>x</b>": i} for i in range(60)]
    html = vp.learn(rows).compare([{"<b>x</b>": i + 1000} for i in range(60)]).to_html()
    assert "<b>x</b>" not in html and "&lt;b&gt;" in html
