"""F05 - regex inference, F03 - pattern discovery, and the held-out evaluation framework."""

from __future__ import annotations

import json
import random
import re

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.inference import DiscoveryConfig, discover, infer_regex
from veripattern.inference.evaluation import DATASETS, evaluate_dataset, make_samples, run_evaluation, to_markdown
from veripattern.inference.tokenizer import coarsen, signature, tokenize


# --- tokenizer ---------------------------------------------------------------------------------------------------
def test_tokenizer_runs_and_repeated_separators():
    toks = tokenize("AB-12--x y")
    assert [(t.kind, t.text) for t in toks] == [("ALPHA", "AB"), ("PUNCT", "-"), ("DIGIT", "12"), ("PUNCT", "--"), ("ALPHA", "x"), ("SPACE", " "), ("ALPHA", "y")]
    assert signature(coarsen(tokenize("AB12"))) == ("ALNUM",)
    assert tokenize("") == []


# --- infer_regex -------------------------------------------------------------------------------------------------
def test_prompt_example_invoice():
    samples = ["INV-2024-0001", "INV-2025-0234", "INV-2026-0045"]
    result = vp.infer_regex(samples)
    assert result.regex == "^INV-[0-9]{4}-[0-9]{4}$"
    assert result.status == "inferred" and result.coverage == 1.0
    assert result.evidence == "insufficient"  # three examples are a hypothesis, not evidence
    assert "INV" in result.explain() and "Assumptions" in result.explain()
    assert result.matches("INV-2030-9999") and not result.matches("INV-2030-99999")


def test_not_an_alternation_of_the_examples():
    result = infer_regex([f"CUS-{i:06d}" for i in range(1, 40)])
    assert result.regex == "^CUS-[0-9]{6}$"
    assert "|" not in result.regex


def test_exact_enumeration_only_when_requested():
    result = infer_regex(["a", "b", "c"], exact_enumeration=True)
    assert result.regex == "^(?:a|b|c)$" and not result.matches("d")
    assert "|" not in infer_regex(["a1", "b2", "c3"]).regex


def test_multiple_families_and_optional_segments():
    two = infer_regex((["ORD-2024-000123", "ORD-2023-000456"] * 2 + ["ORDER-12345678", "ORDER-87654321"]) * 3)
    assert two.regex == "^(?:ORD-[0-9]{4}-[0-9]{6}|ORDER-[0-9]{8})$"
    assert infer_regex(["555-1234", "555-1234 x12", "555-9999"]).regex == "^[0-9]{3}-[0-9]{4}(?: x[0-9]{2})?$"


def test_levels_control_generalisation():
    data = ["AB-1", "AB-22", "AB-333"] * 4
    assert infer_regex(data, level="conservative").regex == "^AB-[0-9]{1,3}$"
    assert infer_regex(data, level="balanced").regex == "^AB-[0-9]{1,3}$"
    assert infer_regex(data, level="broad").regex == "^[A-Z]{2}-[0-9]+$"
    constant_digits = ["X-2024", "X-2024"]
    assert infer_regex(constant_digits, level="conservative").regex == "^X-2024$"
    assert infer_regex(constant_digits, level="balanced").regex == "^X-[0-9]{4}$"
    assert "overgeneralisation" in " ".join(infer_regex(data, level="broad").warnings)


def test_literals_are_escaped_and_never_inject_regex():
    result = infer_regex(["a.b*c", "a.b*c"], level="conservative")
    assert result.matches("a.b*c") and not result.matches("aXbbc")
    weird = infer_regex(["(x)+[y]", "(x)+[y]"], level="conservative")
    assert weird.matches("(x)+[y]")


def test_unicode_and_emoji_and_whitespace():
    cyr = infer_regex(["ИД-12345", "ИД-67890"])
    assert cyr.regex == "^ИД-[0-9]{5}$" and cyr.matches("ИД-00000") and not cyr.matches("ID-00000")
    names = infer_regex(["Müller-1", "Иванов-22", "田中-333", "García-4", "Kowalski-5"] * 2)
    assert names.regex == "^[^\\W\\d_]{2,8}-[0-9]{1,3}$"
    assert re.compile(names._py_regex).fullmatch("Ёж-1") and names.matches("Zoë-777")
    emoji = infer_regex(["🙂-1", "🙂-2"], level="conservative")
    assert emoji.matches("🙂-9") and emoji.matches("🙂-9")
    spaces = infer_regex(["a b", "c d", "e f"])
    assert spaces.regex == "^[a-z] [a-z]$"


def test_repeated_separators():
    result = infer_regex(["a--b", "cc--dd", "e-f"])
    assert result.matches("zz--yy") and result.matches("q-r") and not result.matches("q---r")


def test_negative_examples_and_conflicts():
    ok = infer_regex([f"A{i}" for i in range(10)], negatives=["B1", "1A"])
    assert ok.negatives_matched == 0 and ok.status == "inferred"
    tightened = infer_regex(["AB-1", "CD-2", "EF-3", "GH-4", "IJ-5"], negatives=["XY-9"], level="broad")
    assert tightened.negatives_matched == 0 or tightened.status == "conflicting_examples"
    conflict = infer_regex(["abc", "def", "ghi", "jkl", "mno"], negatives=["pqr"])
    assert conflict.status == "conflicting_examples" and not conflict.reliable and conflict.negatives_matched == 1


def test_no_reliable_expression_is_reported_as_such():
    empty = infer_regex([])
    assert empty.regex is None and empty.status == "inconclusive" and "No usable" in empty.explain()
    assert not empty.matches("x")
    with pytest.raises(ConfigurationError):
        empty.compile()
    blanks = infer_regex(["", None, float("nan"), "   "])
    assert blanks.regex is not None  # "   " is whitespace text, not missing
    assert infer_regex(["", None]).status == "inconclusive"


def test_excluded_values_are_reported():
    result = infer_regex(["A1", "", None, "B2", "x" * 500], max_value_length=100)
    assert result.excluded == {"missing": 1, "empty": 1, "too_long": 1}
    assert any("empty string" in w for w in result.warnings)


def test_very_short_and_single_examples():
    one = infer_regex(["A"])
    assert one.regex == "^A$" and one.evidence == "insufficient"
    assert "hypothesis" in " ".join(one.warnings)
    assert infer_regex(["7"]).regex == "^[0-9]$"


def test_long_values_stay_bounded():
    result = infer_regex(["a" * 200 + "1"] * 3 + ["b" * 150 + "2"] * 3)
    assert result.regex is not None and len(result.regex) < 200
    assert result.matches("a" * 200 + "1") and result.matches("b" * 150 + "2")
    big = infer_regex([str(i) for i in range(50_000)], max_samples=1_000)
    assert big.regex is not None and any("sample" in w for w in big.warnings)


def test_dialects_and_named_groups_and_anchoring():
    js = infer_regex(["é1", "ü2"], dialect="javascript", named_groups=True)
    assert "\\p{L}" in js.regex and "(?<seg1>" in js.regex
    py = infer_regex(["é1", "ü2"], named_groups=True)
    assert "(?P<seg1>" in py.regex and re.fullmatch(py.regex, "ö9")
    unanchored = infer_regex(["AB1", "CD2"], anchored=False)
    assert not unanchored.regex.startswith("^") and unanchored.matches("EF3")
    two = infer_regex(["A-1", "B-2", "CCC-3", "DDD-4"], named_groups=True, level="conservative")
    names = re.findall(r"\?P<(\w+)>", two.regex)
    assert len(names) == len(set(names))
    with pytest.raises(ConfigurationError):
        infer_regex(["a"], dialect="cobol")
    with pytest.raises(ConfigurationError):
        infer_regex(["a"], level="wild")


def test_enumerated_literals_for_small_code_sets():
    result = infer_regex(["USD-10", "EUR-20", "USD-30", "EUR-40", "USD-50", "EUR-60"])
    assert result.regex == "^(?:EUR|USD)-[0-9]{2}$"


def test_noise_does_not_become_a_literal_pattern():
    data = [f"TKT-{i:06d}" for i in range(100, 160)] + ["xqqPxxDRYzXi"]
    result = infer_regex(data)
    assert "xqqP" not in result.regex
    assert result.matches("TKT-123456")


def test_non_string_inputs_are_converted():
    assert infer_regex([1001, 1002, 1003]).regex == "^[0-9]{4}$"


def test_to_dict_is_json_serialisable():
    result = infer_regex(["A-1", "B-2", "C-3"])
    text = json.dumps(result.to_dict(), allow_nan=False)
    assert "regex" in text and "examples" not in json.dumps(result.to_dict(include_examples=False))


def test_determinism_and_order_independence():
    rng = random.Random(7)
    data = [f"{rng.choice(['AA', 'BB'])}-{rng.randint(10, 9999)}" for _ in range(200)] + ["zz9", "q"]
    first = infer_regex(data).regex
    shuffled = list(data)
    rng.shuffle(shuffled)
    assert infer_regex(shuffled).regex == first
    assert infer_regex(data).regex == first


def test_property_every_training_example_matches():
    hypothesis = pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    alphabet = st.sampled_from(list("abAB019-_. /é") + ["日"])

    @settings(max_examples=150, deadline=None)
    @given(st.lists(st.text(alphabet, min_size=1, max_size=14), min_size=1, max_size=25))
    def check(samples):
        result = infer_regex(samples, max_alternatives=len(samples))
        assert result.regex is not None
        compiled = re.compile(result.regex)
        assert all(compiled.fullmatch(s) for s in samples), (samples, result.regex)
        assert result.coverage == 1.0

    check()
    assert hypothesis is not None


# --- discovery ---------------------------------------------------------------------------------------------------
def test_discover_list_reports_patterns_coverage_and_unclassified():
    data = [f"ORD-{2020 + i % 5}-{i:06d}" for i in range(82)] + [f"ORDER-{i:08d}" for i in range(15)] + ["???", "n/a?", "zz"]
    profile = vp.discover(data)
    col = profile.columns["values"]
    assert col.inferred_type == "string"
    a, b = col.patterns[:2]
    assert a.regex == "^ORD-[0-9]{4}-[0-9]{6}$" and a.role == "dominant" and abs(a.coverage - 0.82) < 1e-9
    assert b.regex == "^ORDER-[0-9]{8}$" and b.role == "secondary"
    assert all(p.status == "candidate" for p in col.patterns)
    assert profile.patterns is col.patterns
    assert col.unclassified_pct == pytest.approx(col.unclassified / col.n_present)
    assert "Pattern A" in profile.summary() and "Coverage" in profile.summary()
    assert any("coexist" in a for a in col.ambiguity)


def test_discover_does_not_declare_minority_formats_invalid():
    profile = vp.discover(["A-1"] * 90 + ["B_2"] * 10)
    texts = profile.summary()
    assert "invalid" not in texts.replace("not necessarily invalid", "")
    assert {p.role for p in profile.columns["values"].patterns} == {"dominant", "secondary"}


def test_discover_records_dataframe_and_dict_of_columns():
    pd = pytest.importorskip("pandas")
    records = [{"id": f"CUS-{i:06d}", "age": 20 + i % 40, "email": f"u{i}@example.com", "joined": f"2024-01-{i % 28 + 1:02d}"} for i in range(40)]
    from_records = vp.discover(records)
    from_frame = vp.discover(pd.DataFrame(records))
    from_dict = vp.discover({k: [r[k] for r in records] for k in records[0]})
    assert from_records.to_dict() == from_dict.to_dict()
    assert from_records.columns["id"].patterns[0].regex == from_frame.columns["id"].patterns[0].regex == "^CUS-[0-9]{6}$"
    assert from_records.columns["age"].inferred_type == "integer" and from_records.columns["age"].numeric["min"] == 20.0
    assert from_records.columns["email"].semantic_candidates[0]["pattern"] == "email"
    assert from_records.columns["joined"].inferred_type == "date" and from_records.columns["joined"].stored_as_text
    assert isinstance(from_records.patterns, dict) and set(from_records.patterns) == {"id", "age", "email", "joined"}


def test_discover_series_numpy_and_file_paths(tmp_path):
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    series = pd.Series(["AB-1", "CD-2", "EF-3", "GH-4"] * 5, name="code")
    assert vp.discover(series).columns["code"].patterns[0].regex == "^[A-Z]{2}-[0-9]$"
    assert vp.discover(np.array([101, 202, 303])).columns["values"].inferred_type == "integer"
    csv_path = tmp_path / "c.csv"
    csv_path.write_text("id,note\nA-1,x\nA-2,\nA-3,y\n", encoding="utf-8")
    prof = vp.discover(str(csv_path))
    assert prof.columns["id"].patterns[0].regex == "^A-[0-9]$"
    assert prof.columns["note"].n_missing == 1 and prof.source == "c.csv"
    jl = tmp_path / "d.jsonl"
    jl.write_text('{"k": "x1"}\n{"k": "y2"}\n', encoding="utf-8")
    assert vp.discover(jl).columns["k"].n_rows == 2
    with pytest.raises(FileNotFoundError, match="plain string"):
        vp.discover("not-a-file.csv")
    with pytest.raises(UnsupportedInputError):
        vp.discover(42)


def test_leading_zero_identifiers_are_text_not_numbers():
    col = vp.discover(["00123", "00456", "00789"] * 5).columns["values"]
    assert col.inferred_type == "string" and col.leading_zeros
    assert col.patterns[0].regex == "^[0-9]{5}$"
    assert vp.discover(["123", "456", "789"] * 5).columns["values"].inferred_type == "integer"


def test_missing_empty_and_mixed_types_and_empty_columns():
    col = vp.discover(["A1", None, "", float("nan"), "B2"] * 4).columns["values"]
    assert (col.n_rows, col.n_missing, col.n_empty) == (20, 8, 4) and col.null_pct == 0.4
    mixed = vp.discover(["1", 2, "x", 4.5] * 3).columns["values"]
    assert mixed.inferred_type == "mixed" and any("Mixed Python types" in a for a in mixed.ambiguity)
    none = vp.discover([None, None]).columns["values"]
    assert none.inferred_type == "empty" and none.patterns == []
    assert vp.discover([]).columns["values"].inferred_type == "empty"
    floats = vp.discover([1.5, 2.5, float("inf")]).columns["values"]
    assert floats.inferred_type == "float" and floats.numeric["infinite"] == 1 and floats.patterns == []


def test_small_samples_and_levels_and_alternatives():
    small = vp.discover(["AB-1", "CD-2"]).columns["values"]
    assert any("tentative" in lim for lim in small.limitations)
    cfg = DiscoveryConfig(level="conservative")
    p = discover(["AB-1", "AB-22", "AB-333"] * 5, config=cfg).columns["values"].patterns[0]
    assert {a["level"] for a in p.alternatives} == {"broad"} or p.alternatives
    with pytest.raises(ConfigurationError):
        discover(["a"], level="nope")
    with pytest.raises(ConfigurationError):
        discover(["a"], config=cfg, level="broad")
    with pytest.raises(ConfigurationError, match="Unknown column"):
        discover([{"a": 1}], columns=["zzz"])


def test_sampling_is_deterministic_and_disclosed():
    values = [f"K{i:05d}" for i in range(5000)]
    one = vp.discover(values, sample=500, seed=3)
    two = vp.discover(values, sample=500, seed=3)
    assert one.to_dict() == two.to_dict()
    assert one.columns["values"].sampled_from == 5000 and any("deterministic sample" in lim for lim in one.columns["values"].limitations)


def test_discovery_exports_redact_examples_by_default():
    profile = vp.discover(["secret-1", "secret-2", "secret-3"])
    redacted = json.loads(profile.to_json())
    assert "examples" not in redacted["columns"]["values"]["patterns"][0]
    assert "secret-1" in profile.to_json(include_examples=True)
    html = vp.discover(["<b>x</b>-1", "<b>y</b>-2"]).to_html(include_examples=True)
    assert "<b>x</b>" not in html and "&lt;b&gt;" in html
    assert "secret-1" not in profile.to_html()


# --- evaluation --------------------------------------------------------------------------------------------------
def test_training_and_evaluation_streams_are_separate():
    ds = DATASETS[0]
    train = make_samples(ds, 100, 0, train=True)
    held_out = make_samples(ds, 100, 0, train=False)
    assert train != held_out
    assert make_samples(ds, 100, 0, train=True) == train  # deterministic


def test_held_out_accuracy_on_structured_datasets():
    rows = run_evaluation(levels=("balanced",), train_size=60, eval_size=200, seeds=3)
    structured = [r for r in rows if r["expectation"] == "structured"]
    assert len(structured) >= 14
    for r in structured:
        assert r["recall"] >= 0.95, r
        assert r["fpr"] <= 0.05, r
    # the right answers for non-formats are measured, not hidden: a class-only regex for random codes, a decline for free text
    class_only = next(r for r in rows if r["dataset"] == "random_alnum_codes")
    assert class_only["recall"] >= 0.95 and class_only["alternatives"] == 1
    free_text = next(r for r in rows if r["dataset"] == "free_text_sentences")
    assert free_text["unknown_rate"] == 1.0 and free_text["alternatives"] == 0
    assert "| dataset |" in to_markdown(rows)


def test_rare_legitimate_formats_can_be_missed_with_small_training_sets():
    ds = next(d for d in DATASETS if d.name == "rare_legit_format")
    tiny = evaluate_dataset(ds, train_size=10, eval_size=2000, seeds=5)
    large = evaluate_dataset(ds, train_size=400, eval_size=2000, seeds=5)
    assert large["recall"] >= tiny["recall"]
    assert tiny["fnr"] is not None


# --- alphanumeric unification and declining unstructured data --------------------------------------------------------
def _uuid_like(rng: random.Random) -> str:
    return "-".join("".join(rng.choice("0123456789abcdef") for _ in range(k)) for k in (8, 4, 4, 4, 12))


def test_uuids_collapse_to_one_format_and_generalise():
    rng = random.Random(5)
    result = infer_regex([_uuid_like(rng) for _ in range(50)])
    assert len(result.alternatives) == 1 and result.reliable
    assert result.regex == "^[a-z0-9]{8}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{12}$"
    held_out = random.Random(77)
    assert all(result.matches(_uuid_like(held_out)) for _ in range(500))
    assert not result.matches("deadbeef-dead-beef-dead-beefdeadbeef0") and not result.matches("deadbeefdeadbeefdeadbeefdeadbeef")


def test_high_cardinality_fragmented_formats_do_not_blow_up():
    # ~2,400 distinct fine formats: pairwise optional-block merging used to take minutes here (cubic growth)
    import time

    rng = random.Random(11)
    data = [_uuid_like(rng) for _ in range(2500)]
    started = time.perf_counter()
    result = infer_regex(data)
    assert time.perf_counter() - started < 20  # about 1 s when measured; the old behaviour needed over a minute
    assert len(result.alternatives) == 1 and result.coverage == 1.0


def test_random_alphanumeric_codes_become_a_single_class_expression():
    rng = random.Random(1)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    train = ["".join(rng.choice(alphabet) for _ in range(rng.randint(3, 14))) for _ in range(50)]
    result = infer_regex(train)
    assert result.regex == "^[A-Za-z0-9]{3,14}$" and len(result.alternatives) == 1
    assert any("interleaved" in w for w in result.warnings)


def test_families_distinguished_by_literals_or_letters_versus_digits_are_not_merged():
    two_literals = infer_regex((["ORD-2024-000123", "ORD-2023-000456"] * 2 + ["ORDER-12345678", "ORDER-87654321"]) * 3)
    assert len(two_literals.alternatives) == 2 and "ORDER" in two_literals.regex
    letters_or_digits = infer_regex(["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY", "12345", "67890", "13579", "24680", "11223"])
    assert len(letters_or_digits.alternatives) == 2
    assert not letters_or_digits.matches("A2C4E")  # a mixed value is outside both observed families


def _free_text(n: int) -> list[str]:
    ds = next(d for d in DATASETS if d.name == "free_text_sentences")
    return [v for v in make_samples(ds, n, 0, train=True) if v is not None]


def test_free_text_is_declined_not_overfitted():
    text = _free_text(200)
    result = infer_regex(text)
    assert result.regex is None and result.status == "inconclusive" and result.reason == "unstructured"
    assert not result.reliable and result.alternatives == [] and result.coverage == 0.0
    assert not result.matches(text[0])
    assert "unstructured" in result.explain() and result.to_dict()["reason"] == "unstructured"
    with pytest.raises(ConfigurationError):
        result.compile()
    forced = infer_regex(text, max_alternatives=60)  # the caller can ask for an expression explicitly
    assert forced.regex is not None and forced.reason is None


def test_consistently_shaped_text_can_still_yield_an_expression():
    rng = random.Random(3)
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "then", "runs", "away", "from", "big", "farmer"]
    shaped = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 9))).capitalize() for _ in range(80)]
    result = infer_regex(shaped)  # one separator, short words: this is a describable shape, so it is not declined
    assert result.regex is not None and result.coverage == 1.0


def test_dominant_format_with_a_noisy_tail_is_not_declined():
    rng = random.Random(8)
    clean = [f"CUS-{rng.randint(0, 999999):06d}" for _ in range(70)]
    junk = ["".join(rng.choice("abcdefghijklmnop0123456789!#") for _ in range(rng.randint(3, 11))) for _ in range(30)]
    result = infer_regex(clean + junk, max_alternatives=2)
    assert result.regex is not None and result.reason is None
    assert result.alternatives[0].support >= 70


def test_discovery_reports_a_declined_column_as_unclassified():
    column = _free_text(120)
    col = discover({"notes": column}).columns["notes"]
    assert col.patterns == [] and col.unclassified == 120
    assert any("unstructured" in limit for limit in col.limitations)
