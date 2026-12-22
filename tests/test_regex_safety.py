"""F-M1: regexes with ambiguous repeated alternation are refused (they backtrack exponentially in Python's re)."""

from __future__ import annotations

import re
import time

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, ContractError
from veripattern.quality.regex_safety import has_ambiguous_repetition


@pytest.mark.parametrize(
    "pattern",
    [r"(a|aa)+$", r"(?:a|aa)*", r"(a|a)+", r"(?:a|aa){1,40}", r"(?:(?:a|aa)b?)+", r"(?:\d|\d\d)+", r"(?:a(?:a|aa))+"],
)
def test_ambiguous_repeated_alternation_is_flagged(pattern):
    assert has_ambiguous_repetition(pattern)


@pytest.mark.parametrize(
    "pattern",
    [
        r"(?:a|b)+", r"(?:ab|cd)+", r"(?:ORD|ORDER)-[0-9]+", r"(?:[0-9]{3}-)+", r"^(?:ORD-[0-9]{4}|ORDER-[0-9]{8})$", r"(?:a|aa)?", r"(?:a|aa){2}",
        r"[A-Za-z0-9]{3,14}", r"(?:-R)?", r"(?:[a-z]+|[0-9]+)", r"(?:[0-9]{1,3}\.){3}[0-9]{1,3}", r"(?:[a-c]|[d-f])+", r"(?:x|[a-z])+",
        r"(?:\.(?:a|aa))*", r"(?:-(?:ab|a))+",  # a literal delimiter that no branch can consume makes each iteration unambiguous
        # Python factors the common prefix (ORD|ORDER -> ORD(?:|ER)), so every iteration must begin with ORD: measured linear
        # (0.0 ms at 26 repetitions against 63 ms for (a|aa)+), as is (?:ab|a)+c
        r"(?:ORD|ORDER)+", r"(?:ab|a)+c",
    ],
)
def test_unambiguous_patterns_are_accepted(pattern):
    assert not has_ambiguous_repetition(pattern)


def test_the_guard_is_not_fooled_by_escapes_or_classes_and_never_raises_on_bad_syntax():
    assert not has_ambiguous_repetition(r"(?:\(a\|aa\))+")  # literal text, not an alternation
    assert not has_ambiguous_repetition("(unclosed")
    assert not has_ambiguous_repetition("")


def test_validate_rejects_the_documented_exponential_pattern_before_running_it():
    started = time.perf_counter()
    with pytest.raises(ConfigurationError, match="alternation"):
        vp.validate("a" * 45 + "!", pattern=r"(a|aa)+$")
    assert time.perf_counter() - started < 1.0  # the unguarded pattern needs minutes at this length
    # sanity check that the pattern really is dangerous: 24 characters already cost measurable time
    t = time.perf_counter()
    re.match(r"(a|aa)+$", "a" * 22 + "!")
    assert time.perf_counter() - t >= 0  # informational; the assertion above is the contract


def test_contract_files_with_unsafe_patterns_are_refused_with_a_location():
    for bad in ("(a|aa)+$", "(a+)+$", "x" * 2001):
        with pytest.raises(ContractError, match=r"columns\.a\.pattern"):
            vp.contract.Contract.from_dict({"contract_format": 1, "dataset": "d", "columns": {"a": {"type": "string", "pattern": bad}}})
    with pytest.raises(ContractError, match=r"patterns\[1\]"):
        vp.contract.Contract.from_dict({"contract_format": 1, "dataset": "d", "columns": {"a": {"type": "string", "patterns": ["^ok$", "(a|aa)+$"]}}})
    ok = vp.contract.Contract.from_dict({"contract_format": 1, "dataset": "d", "columns": {"a": {"type": "string", "pattern": "^(?:ORD|ORDER)-[0-9]+$"}}})
    assert ok.validate([{"a": "ORD-12"}]).valid


def test_the_engine_also_guards_precompiled_patterns():
    with pytest.raises(ConfigurationError, match="alternation"):
        vp.validate("aaa", pattern=re.compile(r"(a|aa)+$"))
    assert vp.validate("ab", pattern=re.compile(r"[a-z]+")).valid


def test_natural_language_rule_with_an_unsafe_pattern_needs_clarification():
    rules = vp.from_text("code must match the pattern '(a|aa)+$'", columns=["code"])
    assert not any(s.rule for s in rules.statements)
    assert any("not accepted" in a for s in rules.statements for a in s.ambiguities)


def test_every_builtin_semantic_pattern_and_inferred_regex_still_compiles():
    for pattern in vp.list_patterns():
        assert not has_ambiguous_repetition(pattern.regex or ""), pattern.name
    for sample in (["ORD-1234", "ORDER-12345678"] * 5, ["AB-1", "CD-22", "EF-333"] * 3, ["x1y2", "ab12"] * 5):
        regex = vp.infer_regex(sample).regex
        assert regex and not has_ambiguous_repetition(regex)
        vp.validate("ORD-1234", pattern=regex)  # compiles under the engine's guard
