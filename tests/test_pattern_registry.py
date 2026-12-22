"""F02 - semantic pattern registry."""

from __future__ import annotations

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError, PatternRegistryError
from veripattern.patterns import PatternRegistry, get_registry


@pytest.fixture
def reg() -> PatternRegistry:
    from veripattern.patterns.builtins import populate

    registry = PatternRegistry()
    populate(registry)
    return registry


def test_builtin_catalogue_is_documented_and_self_consistent():
    patterns = vp.list_patterns()
    assert len(patterns) >= 35
    for p in patterns:
        assert p.builtin and p.description and p.category and p.examples, p.name
        assert all(p.matches(e) for e in p.examples), p.name
        assert not any(p.matches(e) for e in p.invalid_examples), p.name
        assert p.limitations or p.category in {"identifier"}, f"{p.name} must state what it cannot prove"


@pytest.mark.parametrize("name, good, bad", [
    ("email", "a.b+c@sub.example.co", "a@b"),
    ("uuid", "123E4567-e89b-12d3-a456-426614174000", "123"),
    ("phone_e164", "+919876543210", "9876543210"),
    ("country_code_alpha2", "IN", "UK"),
    ("currency_code", "JPY", "jpy"),
    ("language_code", "fr", "fra"),
    ("date_iso", "2024-02-29", "2023-02-29"),
    ("datetime_iso8601", "2024-02-29T10:00:00+05:30", "2024-02-29"),
    ("latitude", "-45.5", "95"),
    ("coordinates", "12.5, 77.6", "12.5;77.6"),
    ("semantic_version", "2.0.1-beta.2+exp.sha", "2.0"),
    ("iban", "DE89 3704 0044 0532 0130 00", "DE89 3704 0044 0532 0130 01"),
    ("postal_code_uk", "EC1A 1BB", "EC1A1BBB"),
    ("ipv4", "10.0.0.255", "10.0.0.256"),
    ("percentage", "45%", "45"),
])
def test_builtin_pattern_samples(name, good, bad):
    p = vp.get_pattern(name)
    assert p.matches(good) and not p.matches(bad)


def test_patterns_only_match_text():
    assert not vp.get_pattern("integer").matches(5)
    assert not vp.get_pattern("email").matches(None)


def test_custom_registration_and_validation_roundtrip():
    registry = get_registry()
    name = "customer_id_t1"
    vp.register_pattern(name, r"CUS-[0-9]{6}", description="Customer identifier", examples=["CUS-000001"], on_conflict="skip")
    assert vp.validate("CUS-000001", pattern=name).valid
    assert not vp.validate("CUS-1", pattern=name).valid
    registry.unregister(name)
    with pytest.raises(PatternRegistryError):
        vp.get_pattern(name)


def test_prompt_example_name_is_free_for_users():
    # `customer_id` is deliberately not a built-in so the documented registration example works.
    assert not get_registry().has("customer_id")


def test_conflicts_never_silently_replace_builtins(reg):
    with pytest.raises(PatternRegistryError, match="already registered"):
        reg.register("email", r".+")
    with pytest.raises(PatternRegistryError, match="cannot be replaced silently"):
        reg.register("email", r".+", on_conflict="replace")
    replaced = reg.register("email", r".+@.+", on_conflict="replace", allow_builtin_override=True)
    assert not replaced.builtin
    assert reg.get("email").regex == r".+@.+"


def test_skip_and_replace_for_user_patterns(reg):
    a = reg.register("sku_a", r"A[0-9]+")
    assert reg.register("sku_a", r"B[0-9]+", on_conflict="skip") is a
    reg.register("sku_a", r"B[0-9]+", on_conflict="replace")
    assert reg.get("sku_a").matches("B1")
    with pytest.raises(PatternRegistryError):
        reg.register("sku_a", r"C", on_conflict="error")


def test_namespaces_and_ambiguity(reg):
    reg.register("id", r"[0-9]+", namespace="acme")
    reg.register("id", r"[a-z]+", namespace="globex")
    assert reg.get("acme.id").matches("12")
    with pytest.raises(PatternRegistryError, match="ambiguous"):
        reg.get("id")
    assert [p.full_name for p in reg.list(namespace="acme")] == ["acme.id"]


def test_registration_validates_inputs_and_examples(reg):
    with pytest.raises(ConfigurationError):
        reg.register("Bad-Name", r"x")
    with pytest.raises(ConfigurationError):
        reg.register("nothing")
    with pytest.raises(ConfigurationError):
        reg.register("broken", r"(")
    with pytest.raises(ConfigurationError, match="does not match"):
        reg.register("wrong_example", r"[0-9]+", examples=["abc"])
    with pytest.raises(ConfigurationError, match="unexpectedly matches"):
        reg.register("wrong_invalid", r"[0-9]+", invalid_examples=["12"])
    with pytest.raises(ConfigurationError):
        reg.register("conflict_mode", r"x", on_conflict="overwrite")


def test_custom_validator_and_normalizer(reg):
    reg.register("even", r"[0-9]+", validator=lambda s: int(s) % 2 == 0, normalizer=lambda s: s.lstrip("0") or "0")
    p = reg.get("even")
    assert p.matches("10") and not p.matches("11")
    assert p.normalize("007") == "7"
    reg.register("explodes", validator=lambda s: 1 / 0)
    assert reg.get("explodes").matches("x") is False  # a failing validator means "no match", never a crash


def test_list_search_describe_categories(reg):
    assert "email" in [p.name for p in reg.search("email address")]
    assert reg.search("zzzz-not-a-thing") == []
    assert "contact" in reg.categories()
    assert "limitations" in reg.get("email").describe()
    assert reg.get("email").to_dict()["builtin"] is True
    with pytest.raises(PatternRegistryError, match="Did you mean"):
        reg.get("emial")


def test_detect_reports_ambiguity_instead_of_guessing(reg):
    found = reg.detect(["110001", "560001", "400001"])
    names = [d.pattern for d in found]
    assert "postal_code_in" in names and "integer" in names  # digits are genuinely ambiguous
    assert found[0].coverage == 1.0
    mixed = reg.detect(["a@example.com", "b@example.com", "oops"], min_coverage=0.9)
    assert mixed == []
    assert [d.pattern for d in reg.detect(["a@example.com", "b@example.com", "oops"], min_coverage=0.6)] == ["email"]
    assert reg.detect([None, "", float("nan")]) == []


def test_plugin_loading_is_explicit_and_validated(reg, monkeypatch):
    class EP:
        def __init__(self, name, hook):
            self.name, self._hook = name, hook

        def load(self):
            return self._hook

    import importlib.metadata as md

    monkeypatch.setattr(md, "entry_points", lambda group=None: [EP("demo", lambda r: r.register("plug", r"P[0-9]", namespace="demo"))])
    assert reg.load_plugins() == ["demo"]
    assert reg.has("demo.plug")
    monkeypatch.setattr(md, "entry_points", lambda group=None: [EP("bad", 3)])
    with pytest.raises(PatternRegistryError, match="callable"):
        reg.load_plugins()


def test_global_registry_is_lazy():
    import subprocess
    import sys

    code = "import veripattern.patterns as p; import sys; print('veripattern.patterns.builtins' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=_src_env()).stdout.strip()
    assert out == "False"


def _src_env() -> dict[str, str]:
    import os
    from pathlib import Path

    return {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
