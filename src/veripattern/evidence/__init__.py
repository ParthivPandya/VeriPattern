"""Portable Evidence Bundles (`veripattern-evidence/`)."""

from veripattern.evidence.bundle import (
    MODEL_EVIDENCE_REQUIRED_FILES,
    REQUIRED_EVIDENCE_FILES,
    EvidenceVerificationResult,
    export_evidence_bundle,
    export_model_evidence_bundle,
    verify_evidence_bundle,
)
from veripattern.evidence.schema import (
    MODEL_EVIDENCE_SCHEMA_VERSION,
    UNIVERSAL_EVIDENCE_SCHEMA_VERSION,
    UniversalEvidenceEnvelope,
    build_universal_evidence_envelope,
    export_schema_files,
    get_model_evidence_schema,
    get_universal_evidence_schema,
    validate_universal_evidence,
)

__all__ = [
    "MODEL_EVIDENCE_REQUIRED_FILES",
    "MODEL_EVIDENCE_SCHEMA_VERSION",
    "REQUIRED_EVIDENCE_FILES",
    "UNIVERSAL_EVIDENCE_SCHEMA_VERSION",
    "EvidenceVerificationResult",
    "UniversalEvidenceEnvelope",
    "build_universal_evidence_envelope",
    "export_evidence_bundle",
    "export_model_evidence_bundle",
    "export_schema_files",
    "get_model_evidence_schema",
    "get_universal_evidence_schema",
    "validate_universal_evidence",
    "verify_evidence_bundle",
]
