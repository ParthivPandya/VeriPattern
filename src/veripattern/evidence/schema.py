"""Universal versioned Evidence Schema (`v1.0.0`) unifying Audit, Pattern Analysis, and Model Training bundles."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel, Field

from veripattern._version import __version__

UNIVERSAL_EVIDENCE_SCHEMA_VERSION = "1.0.0"
MODEL_EVIDENCE_SCHEMA_VERSION = "1.0.0"

EvidenceKind = Literal["leakage_audit", "pattern_analysis", "model_training", "replication_attestation"]
EvidenceVerdict = Literal["PASS", "WARN", "FAIL", "NOT_EVALUATED"]


class UniversalEvidenceEnvelope(BaseModel):
    """
    Stable public envelope uniting VeriPattern Audit, Validate/Analyze, TrainGuard,
    and Replication evidence records under one versioned JSON Schema contract.
    """

    schema_id: str = "https://parthivpandya.github.io/VeriPattern/schemas/universal-evidence-v1.0.0.schema.json"
    schema_version: str = UNIVERSAL_EVIDENCE_SCHEMA_VERSION
    evidence_kind: EvidenceKind
    producer: str = "veripattern"
    producer_version: str = Field(default_factory=lambda: __version__)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    subject_id: str
    overall_verdict: EvidenceVerdict
    integrity: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


def get_universal_evidence_schema() -> dict[str, Any]:
    """Return JSON Schema Draft 2020-12 compatible dictionary for UniversalEvidenceEnvelope."""
    schema = UniversalEvidenceEnvelope.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://parthivpandya.github.io/VeriPattern/schemas/universal-evidence-v1.0.0.schema.json"
    return schema


def get_model_evidence_schema() -> dict[str, Any]:
    """Return JSON Schema Draft 2020-12 compatible dictionary for ModelTrainingReport."""
    from veripattern.trainguard.contracts import ModelTrainingReport

    schema = ModelTrainingReport.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://parthivpandya.github.io/VeriPattern/schemas/model-evidence-v1.0.0.schema.json"
    return schema


def validate_universal_evidence(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a serialized dictionary against the Universal Evidence JSON Schema."""
    schema = get_universal_evidence_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.absolute_path))
    if not errors:
        return True, []
    return False, [f"{'/'.join(str(p) for p in err.absolute_path) or '<root>'}: {err.message}" for err in errors]


def build_universal_evidence_envelope(
    report: Any,
    *,
    evidence_kind: EvidenceKind | None = None,
    subject_id: str | None = None,
    provenance: dict[str, Any] | None = None,
    integrity: dict[str, Any] | None = None,
) -> UniversalEvidenceEnvelope:
    """Wrap an AuditSuiteReport, AnalysisReport, ModelTrainingReport, or dict into a UniversalEvidenceEnvelope."""
    raw = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    if evidence_kind is None:
        if "session_id" in raw and "verification" in raw:
            evidence_kind = "model_training"
        elif "attestation" in raw or "cv_result" in raw:
            evidence_kind = "pattern_analysis"
        elif "manifest_id" in raw or "trust_tier" in raw:
            evidence_kind = "replication_attestation"
        else:
            evidence_kind = "leakage_audit"

    sid = subject_id or str(raw.get("session_id") or raw.get("experiment_id") or raw.get("manifest_id") or f"{evidence_kind}-record")

    verdict: EvidenceVerdict
    if raw.get("overall_verdict") in ("PASS", "WARN", "FAIL", "NOT_EVALUATED"):
        verdict = raw["overall_verdict"]
    elif raw.get("has_failures"):
        verdict = "FAIL"
    elif raw.get("overall_assessment") == "INSUFFICIENT_EVIDENCE":
        verdict = "NOT_EVALUATED"
    elif raw.get("overall_assessment") == "ISSUES_FOUND":
        verdict = "FAIL"
    elif raw.get("passed") is True:
        verdict = "PASS"
    else:
        verdict = "NOT_EVALUATED"

    return UniversalEvidenceEnvelope(
        evidence_kind=evidence_kind,
        subject_id=sid,
        overall_verdict=verdict,
        integrity=dict(integrity or {}),
        provenance=dict(provenance or {}),
        summary=str(raw.get("summary", "")),
        payload=raw,
        limitations=list(raw.get("limitations", [])),
    )


def export_schema_files(output_dir: str | Path) -> dict[str, Path]:
    """Write canonical Universal Evidence, Model Evidence, and Pattern Envelope JSON Schemas."""
    from veripattern.core.models import PatternDefinition

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    specs = {
        "universal-evidence-v1.0.0.schema.json": get_universal_evidence_schema(),
        "model-evidence-v1.0.0.schema.json": get_model_evidence_schema(),
        "pattern-envelope-v1.1.0.schema.json": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://parthivpandya.github.io/VeriPattern/schemas/pattern-envelope-v1.1.0.schema.json",
            **PatternDefinition.model_json_schema(),
        },
    }
    for fname, schema in specs.items():
        path = out / fname
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        files[fname] = path
    return files
