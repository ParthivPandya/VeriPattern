"""Tests for the UPI -> VeriPattern rebrand, canonical imports, and backward-compatible legacy shims."""

from __future__ import annotations

import importlib
import tomllib
import warnings
from pathlib import Path

import pytest

import veripattern
from veripattern import __version__
from veripattern.core.models import PatternDefinition, PatternFamily
from veripattern.packs.manager import TrustedKeyStore, generate_ed25519_keypair


def test_canonical_veripattern_version_and_exports():
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert __version__ == tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
    assert hasattr(veripattern, "PatternEngine")
    assert hasattr(veripattern, "DetectorRegistry")


def test_legacy_upi_import_shim_emits_deprecation_and_aliases_exact_types():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import sys

        sys.modules.pop("upi", None)
        upi_mod = importlib.import_module("upi")
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert upi_mod.PatternEngine is veripattern.PatternEngine
    from upi.core.models import PatternDefinition as LegacyPatternDefinition

    assert LegacyPatternDefinition is PatternDefinition


def test_legacy_detector_aliases_and_upipack_discovery(tmp_path):
    priv, pub = generate_ed25519_keypair()
    ts = TrustedKeyStore()
    kid = ts.register_publisher("publisher.legacy", pub)

    pat = PatternDefinition(
        pattern_id="UPI-PAT-LEG1",
        name="Legacy UPI Pack Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
    )
    pat.representations.executable_detector_ref = "upi.detector.statistical.v1"

    eng = veripattern.PatternEngine(":memory:")
    det = eng.detectors.resolve(pat)
    assert det.detector_name == "veripattern.detector.statistical.v1"

    pack = eng.packs.create_pack(
        "legacy.pack",
        "Legacy Extension Pack",
        [pat],
        publisher_id="publisher.legacy",
        ed25519_private_pem=priv,
    )
    legacy_file = Path(tmp_path) / "legacy.pack@1.0.0.upipack.json"
    eng.packs.export_pack(pack, legacy_file)

    found = eng.packs.search_directory(tmp_path, "legacy")
    assert len(found) == 1
    assert found[0]["pack_id"] == "legacy.pack"

    installed = eng.install_pack(
        legacy_file,
        trusted_keys=ts,
        pinned_key_fingerprint=kid,
        expected_publisher_id="publisher.legacy",
        require_signature=True,
    )
    assert installed == 1


def test_unknown_upi_submodule_raises_module_not_found():
    import upi  # noqa: F401

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("upi.does_not_exist_xyz")


def test_compute_key_id_normalizes_crlf_line_endings():
    from veripattern.packs.manager import compute_key_id

    _, pub_lf = generate_ed25519_keypair()
    pub_crlf = pub_lf.replace(b"\n", b"\r\n")
    assert compute_key_id(pub_crlf) == compute_key_id(pub_lf)
