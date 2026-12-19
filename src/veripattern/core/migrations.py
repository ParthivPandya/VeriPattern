"""Schema migration registry for backward-compatible Universal Pattern Envelope evolution."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

CURRENT_ENVELOPE_VERSION = "1.1.0"
CURRENT_EVIDENCE_SCHEMA_VERSION = "1.0.0"
SUPPORTED_EVIDENCE_SCHEMA_VERSIONS: tuple[str, ...] = ("0.9.0", "1.0.0")

_MIGRATIONS: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {}
_EVIDENCE_MIGRATIONS: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {}


def _migrate_1_0_0_to_1_1_0(payload: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(payload)
    out["envelope_version"] = "1.1.0"
    meta = out.setdefault("metadata", {})
    meta.setdefault("migrated_from", "1.0.0")
    out.setdefault("tags", [])
    return out


_MIGRATIONS["1.0.0"] = ("1.1.0", _migrate_1_0_0_to_1_1_0)


def migrate_envelope(payload: dict[str, Any], target_version: str = CURRENT_ENVELOPE_VERSION) -> dict[str, Any]:
    """Migrate a serialized PatternDefinition dictionary forward to `target_version`."""
    current = deepcopy(payload)
    ver = str(current.get("envelope_version", "1.0.0"))
    visited: set[str] = set()
    while ver != target_version:
        if ver in visited:
            raise ValueError(f"Circular schema migration detected at version {ver}")
        visited.add(ver)
        if ver not in _MIGRATIONS:
            raise ValueError(f"No migration path from envelope_version '{ver}' to '{target_version}'.")
        next_ver, fn = _MIGRATIONS[ver]
        current = fn(current)
        ver = next_ver
    return current


def _migrate_evidence_0_9_0_to_1_0_0(payload: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(payload)
    verdict = out.get("overall_verdict")
    if verdict not in ("PASS", "WARN", "FAIL", "NOT_EVALUATED"):
        if out.get("has_failures"):
            verdict = "FAIL"
        elif out.get("overall_assessment") == "INSUFFICIENT_EVIDENCE":
            verdict = "NOT_EVALUATED"
        elif out.get("passed") is True:
            verdict = "PASS"
        else:
            verdict = "NOT_EVALUATED"
    if "payload" in out and "evidence_kind" in out:
        out["schema_version"] = "1.0.0"
        out["overall_verdict"] = verdict
        return out
    return {
        "schema_id": "https://parthivpandya.github.io/VeriPattern/schemas/universal-evidence-v1.0.0.schema.json",
        "schema_version": "1.0.0",
        "evidence_kind": str(out.get("bundle_type") or out.get("evidence_kind") or "leakage_audit"),
        "producer": "veripattern",
        "producer_version": str(out.get("package_version") or out.get("veripattern_version") or "0.9.0"),
        "subject_id": str(out.get("session_id") or out.get("experiment_id") or "migrated-evidence"),
        "overall_verdict": verdict,
        "integrity": dict(out.get("integrity") or {}),
        "provenance": dict(out.get("provenance") or {"migrated_from": "0.9.0"}),
        "summary": str(out.get("summary", "")),
        "payload": out,
        "limitations": list(out.get("limitations", [])),
    }


_EVIDENCE_MIGRATIONS["0.9.0"] = ("1.0.0", _migrate_evidence_0_9_0_to_1_0_0)


def check_schema_compatibility(found_version: str, target_version: str = CURRENT_EVIDENCE_SCHEMA_VERSION) -> dict[str, Any]:
    """Check whether a serialized evidence schema version is directly compatible or migratable."""
    found = str(found_version or "0.9.0")
    if found == target_version:
        return {"compatible": True, "requires_migration": False, "from_version": found, "to_version": target_version}
    if found in _EVIDENCE_MIGRATIONS:
        return {"compatible": True, "requires_migration": True, "from_version": found, "to_version": target_version}
    return {"compatible": False, "requires_migration": False, "from_version": found, "to_version": target_version}


def migrate_evidence_envelope(
    payload: dict[str, Any],
    target_version: str = CURRENT_EVIDENCE_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Migrate a serialized evidence bundle dictionary forward to `target_version`."""
    current = deepcopy(payload)
    ver = str(current.get("schema_version") or current.get("bundle_schema_version") or "0.9.0")
    visited: set[str] = set()
    while ver != target_version:
        if ver in visited:
            raise ValueError(f"Circular evidence schema migration detected at version {ver}")
        visited.add(ver)
        if ver not in _EVIDENCE_MIGRATIONS:
            raise ValueError(f"No migration path from evidence schema_version '{ver}' to '{target_version}'.")
        next_ver, fn = _EVIDENCE_MIGRATIONS[ver]
        current = fn(current)
        ver = next_ver
    return current
