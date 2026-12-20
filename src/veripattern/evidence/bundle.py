"""Portable, checksummed, optionally signed VeriPattern Evidence Bundles and verifier."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_private_key,
    load_pem_public_key,
)
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, Field

from veripattern._version import __version__
from veripattern.packs.manager import compute_key_id
from veripattern.registry.experiments import (
    capture_manifest_provenance,
    capture_runtime_environment,
    compute_code_fingerprint,
)

REQUIRED_EVIDENCE_FILES = (
    "evidence.json",
    "dataset-manifest.json",
    "feature-schema.json",
    "experiment-config.json",
    "split-manifest.json",
    "environment-lock.json",
    "metrics.json",
    "confidence-intervals.json",
    "leakage-report.json",
    "replication-report.json",
    "transfer-report.json",
    "provenance.json",
)

MODEL_EVIDENCE_REQUIRED_FILES = (
    "evidence.json",
    "model-card.json",
    "model-artifact-manifest.json",
    "training-config.json",
    "dataset-manifest.json",
    "dataset-fingerprint.json",
    "feature-schema.json",
    "split-manifest.json",
    "training-history.json",
    "hyperparameters.json",
    "evaluation-metrics.json",
    "calibration-report.json",
    "robustness-report.json",
    "leakage-report.json",
    "transfer-report.json",
    "experiment-lineage.json",
    "software-environment.json",
    "provenance.json",
)


class EvidenceVerificationResult(BaseModel):
    """Structured result from verifying an exported `veripattern-evidence/` bundle."""

    bundle_path: str
    complete: bool
    integrity_verified: bool
    signature_verified: bool
    version_compatible: bool
    package_version: str = ""
    missing_files: list[str] = Field(default_factory=list)
    checksum_mismatches: list[str] = Field(default_factory=list)
    signature_message: str = "unsigned"
    reproducibility_disclaimer: str = (
        "Valid SHA-256 checksums and Ed25519 signatures verify artifact integrity, completeness, "
        "and signer identity—not independent scientific reproduction."
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_evidence_bundle(
    analysis_report: Any,
    output_dir: str | Path,
    *,
    dataset_manifest: dict[str, Any] | None = None,
    feature_schema: dict[str, Any] | None = None,
    experiment_config: dict[str, Any] | None = None,
    split_manifest: dict[str, Any] | None = None,
    replication_report: dict[str, Any] | None = None,
    git_commit: str | None = None,
    private_pem: bytes | None = None,
    signer_id: str = "",
) -> Path:
    """
    Export a portable, reproducible `veripattern-evidence/` directory containing manifest, schema,
    metrics, CIs, leakage/replication/transfer reports, negative results, SHA-256 checksums, and optional signature.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sig_dir = out / "signatures"
    sig_dir.mkdir(parents=True, exist_ok=True)

    rep_dict = (
        analysis_report.model_dump(mode="json")
        if hasattr(analysis_report, "model_dump")
        else dict(analysis_report)
    )
    transfer_rep = rep_dict.get("transfer_report") or {}
    test_rep = rep_dict.get("test_report") or {}
    leakage_rep = rep_dict.get("leakage_report") or {}

    negative_results: list[str] = []
    if transfer_rep.get("negative_transfer_detected"):
        negative_results.append("nested_cv_negative_transfer_detected")
    elif transfer_rep.get("verdict") in ("neutral", "inconclusive"):
        negative_results.append(f"nested_cv_{transfer_rep.get('verdict')}")
    if test_rep.get("verdict") in ("negative_transfer", "neutral_or_inconclusive"):
        negative_results.append(f"holdout_test_{test_rep.get('verdict')}")

    _write_json(
        out / "evidence.json",
        {
            "bundle_schema_version": "1.0.0",
            "veripattern_version": __version__,
            "exported_at": datetime.now(UTC).isoformat(),
            "summary": rep_dict.get("summary", ""),
            "evaluation_scopes": rep_dict.get("evaluation_scopes", []),
            "nested_execution_status": rep_dict.get("nested_execution_status"),
            "fold_local_discovery_enforced": rep_dict.get("fold_local_discovery_enforced"),
            "execution_attestation": rep_dict.get("execution_attestation"),
            "drift_assessment": rep_dict.get("drift_assessment"),
            "negative_results": negative_results,
            "limitations": list(rep_dict.get("warnings", [])) + list(transfer_rep.get("limitations", [])),
        },
    )
    _write_json(
        out / "dataset-manifest.json",
        dataset_manifest
        or {
            "domain": rep_dict.get("domain"),
            "modality": rep_dict.get("modality"),
            "sample_count": rep_dict.get("sample_count"),
            "horizon_alignment_mode": rep_dict.get("horizon_alignment_mode"),
            "reference_overlap_report": rep_dict.get("reference_overlap_report"),
        },
    )
    _write_json(
        out / "feature-schema.json",
        feature_schema
        or {
            "feature_columns": rep_dict.get("feature_columns", []),
            "numeric_columns": rep_dict.get("numeric_columns", []),
            "categorical_columns": rep_dict.get("categorical_columns", []),
            "excluded_columns": rep_dict.get("excluded_columns", {}),
        },
    )
    _write_json(
        out / "experiment-config.json",
        experiment_config
        or {
            "task_type": rep_dict.get("task_type"),
            "cv_strategy": rep_dict.get("cv_strategy"),
            "fold_local_discovery_enforced": rep_dict.get("fold_local_discovery_enforced", True),
            "reproducibility_seed": transfer_rep.get("reproducibility_seed", 42),
            "estimator_used": transfer_rep.get("estimator_used"),
            "detector_used": transfer_rep.get("detector_used"),
        },
    )
    _write_json(
        out / "split-manifest.json",
        split_manifest
        or {
            "cv_strategy": rep_dict.get("cv_strategy"),
            "used_folds_count": transfer_rep.get("used_folds_count", 0),
            "skipped_folds_count": transfer_rep.get("skipped_folds_count", 0),
            "outer_fold_records": transfer_rep.get("outer_fold_records", []),
            "holdout_test_record": test_rep.get("evaluation_record") if test_rep else None,
        },
    )
    _write_json(out / "environment-lock.json", capture_runtime_environment())
    _write_json(
        out / "metrics.json",
        {
            "nested_cv": {
                "metric_name": transfer_rep.get("metric_name"),
                "baseline_mean": transfer_rep.get("baseline_mean"),
                "pattern_assisted_mean": transfer_rep.get("pattern_assisted_mean"),
                "performance_delta": transfer_rep.get("performance_delta"),
                "verdict": transfer_rep.get("verdict"),
                "extra_metrics": transfer_rep.get("extra_metrics", {}),
            }
            if transfer_rep
            else None,
            "untouched_test_data": test_rep or None,
            "validation_data": rep_dict.get("validation_report"),
        },
    )
    _write_json(
        out / "confidence-intervals.json",
        {
            "nested_cv_ci": {
                "lower": transfer_rep.get("delta_ci_lower"),
                "upper": transfer_rep.get("delta_ci_upper"),
                "p_value": transfer_rep.get("p_value"),
                "method": transfer_rep.get("significance_test"),
            }
            if transfer_rep
            else None,
            "holdout_test_ci": {
                "lower": test_rep.get("delta_ci_lower"),
                "upper": test_rep.get("delta_ci_upper"),
                "p_value": test_rep.get("p_value"),
                "method": "paired_bootstrap_and_permutation",
            }
            if test_rep
            else None,
        },
    )
    _write_json(out / "leakage-report.json", leakage_rep)
    _write_json(
        out / "replication-report.json",
        replication_report
        or {
            "discovered_patterns_count": rep_dict.get("discovered_patterns_count", 0),
            "verified_patterns_count": rep_dict.get("verified_patterns_count", 0),
            "top_patterns": rep_dict.get("top_patterns", []),
        },
    )
    _write_json(out / "transfer-report.json", transfer_rep)
    prov_meta = capture_manifest_provenance()
    _write_json(
        out / "provenance.json",
        {
            "veripattern_version": __version__,
            "code_sha256": compute_code_fingerprint(),
            "source_tree_hash": prov_meta["source_tree_hash"],
            "wheel_sha256": prov_meta["wheel_sha256"],
            "dependency_lock_hash": prov_meta["dependency_lock_hash"],
            "installed_record_sha256": prov_meta["installed_record_sha256"],
            "runtime_environment_sha256": prov_meta["runtime_environment_sha256"],
            "git_commit": git_commit or prov_meta["git_commit"] or "unavailable",
            "dirty_working_tree": prov_meta["dirty_working_tree"],
            "experiment_id": rep_dict.get("experiment_id"),
            "recommendations": rep_dict.get("recommendations", []),
        },
    )
    return _finalize_checksums_and_signature(
        out,
        REQUIRED_EVIDENCE_FILES,
        private_pem=private_pem,
        signer_id=signer_id,
    )


def _finalize_checksums_and_signature(
    out: Path,
    required_files: tuple[str, ...],
    *,
    private_pem: bytes | None = None,
    signer_id: str = "",
) -> Path:
    sig_dir = out / "signatures"
    sig_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"{_file_sha256(out / fname)}  {fname}" for fname in required_files]
    checksum_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    (out / "checksums.sha256").write_bytes(checksum_bytes)

    if private_pem is not None:
        priv = load_pem_private_key(private_pem, password=None)
        if not isinstance(priv, Ed25519PrivateKey):
            raise TypeError("Only Ed25519 private keys are supported for evidence bundle signatures.")
        pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        kid = compute_key_id(pub_pem)
        sig_b64 = base64.b64encode(priv.sign(checksum_bytes)).decode("ascii")
        _write_json(
            sig_dir / "attestation.json",
            {
                "algorithm": "Ed25519",
                "key_id": kid,
                "signer_id": signer_id or "unspecified_signer",
                "signed_file": "checksums.sha256",
                "checksums_sha256": hashlib.sha256(checksum_bytes).hexdigest(),
                "signature": sig_b64,
                "signed_at": datetime.now(UTC).isoformat(),
            },
        )
    return out


def export_model_evidence_bundle(
    training_report: Any,
    output_dir: str | Path,
    *,
    git_commit: str | None = None,
    private_pem: bytes | None = None,
    signer_id: str = "",
) -> Path:
    """
    Export a portable, checksummed, optionally Ed25519-signed TrainGuard `model-evidence/` bundle
    recording model card, artifact manifest, training history, calibration, robustness, leakage, and provenance.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = training_report.model_dump(mode="json") if hasattr(training_report, "model_dump") else dict(training_report)
    ver = rep.get("verification") or {}
    fp = rep.get("dataset_fingerprint") or {}
    cfg = rep.get("training_config") or {}
    spec = rep.get("task_spec") or {}
    art = rep.get("artifact_manifest") or {}
    hist = rep.get("training_history") or {}

    checks = ver.get("checks", [])
    tests_skipped = [c.get("check_id") for c in checks if c.get("verdict") == "NOT_EVALUATED"]
    tests_failed = [c.get("check_id") for c in checks if c.get("verdict") == "FAIL"]

    _write_json(
        out / "evidence.json",
        {
            "bundle_schema_version": "1.0.0",
            "bundle_type": "model_training",
            "veripattern_version": __version__,
            "exported_at": datetime.now(UTC).isoformat(),
            "session_id": rep.get("session_id"),
            "experiment_id": rep.get("experiment_id"),
            "overall_verdict": rep.get("overall_verdict"),
            "summary": rep.get("summary", ""),
            "tests_ran": [c.get("check_id") for c in checks if c.get("verdict") != "NOT_EVALUATED"],
            "tests_skipped": tests_skipped,
            "tests_failed": tests_failed,
            "limitations": rep.get("limitations", []),
        },
    )
    _write_json(
        out / "model-card.json",
        {
            "session_id": rep.get("session_id"),
            "domain": spec.get("domain"),
            "task_type": cfg.get("task_type"),
            "framework": cfg.get("framework"),
            "estimator_class": cfg.get("estimator_class"),
            "overall_verdict": rep.get("overall_verdict"),
            "verification_checks": checks,
            "limitations": rep.get("limitations", []),
            "recommendations": rep.get("recommendations", []),
        },
    )
    _write_json(out / "model-artifact-manifest.json", art)
    _write_json(out / "training-config.json", cfg)
    _write_json(
        out / "dataset-manifest.json",
        {
            "domain": spec.get("domain"),
            "target": spec.get("target"),
            "train_rows": fp.get("train_rows"),
            "val_rows": fp.get("val_rows"),
            "test_rows": fp.get("test_rows"),
            "feature_count": fp.get("feature_count"),
        },
    )
    _write_json(out / "dataset-fingerprint.json", fp)
    _write_json(
        out / "feature-schema.json",
        {
            "feature_schema_hash": fp.get("feature_schema_hash"),
            "feature_columns": fp.get("feature_columns", []),
            "numeric_columns": fp.get("numeric_columns", []),
            "categorical_columns": fp.get("categorical_columns", []),
            "excluded_columns": fp.get("excluded_columns", {}),
        },
    )
    _write_json(
        out / "split-manifest.json",
        {
            "cv_strategy": cfg.get("cv_strategy"),
            "train_rows": fp.get("train_rows"),
            "val_rows": fp.get("val_rows"),
            "test_rows": fp.get("test_rows"),
            "train_hash": fp.get("train_hash"),
            "val_hash": fp.get("val_hash"),
            "test_hash": fp.get("test_hash"),
        },
    )
    _write_json(out / "training-history.json", hist)
    _write_json(out / "hyperparameters.json", cfg.get("hyperparameters", {}))
    _write_json(
        out / "evaluation-metrics.json",
        {
            "metrics": rep.get("evaluation_metrics", {}),
            "verification_summary": ver.get("summary", ""),
            "verification_verdict": ver.get("verdict"),
            "checks": checks,
        },
    )
    _write_json(out / "calibration-report.json", ver.get("calibration_report", {}))
    _write_json(out / "robustness-report.json", ver.get("robustness_report", {}))
    _write_json(out / "leakage-report.json", rep.get("leakage_report", {}))
    _write_json(
        out / "transfer-report.json",
        next((c for c in checks if c.get("check_id") == "transfer_verification"), {}),
    )
    _write_json(
        out / "experiment-lineage.json",
        {
            "session_id": rep.get("session_id"),
            "experiment_id": rep.get("experiment_id"),
            "model_sha256": art.get("model_sha256"),
            "train_hash": fp.get("train_hash"),
            "test_hash": fp.get("test_hash"),
        },
    )
    _write_json(out / "software-environment.json", capture_runtime_environment())
    prov_meta = capture_manifest_provenance()
    _write_json(
        out / "provenance.json",
        {
            "veripattern_version": __version__,
            "code_sha256": compute_code_fingerprint(),
            "source_tree_hash": prov_meta["source_tree_hash"],
            "wheel_sha256": prov_meta["wheel_sha256"],
            "dependency_lock_hash": prov_meta["dependency_lock_hash"],
            "installed_record_sha256": prov_meta["installed_record_sha256"],
            "runtime_environment_sha256": prov_meta["runtime_environment_sha256"],
            "git_commit": git_commit or prov_meta["git_commit"] or "unavailable",
            "dirty_working_tree": prov_meta["dirty_working_tree"],
            "experiment_id": rep.get("experiment_id"),
        },
    )
    return _finalize_checksums_and_signature(
        out,
        MODEL_EVIDENCE_REQUIRED_FILES,
        private_pem=private_pem,
        signer_id=signer_id,
    )


def verify_evidence_bundle(
    bundle_dir: str | Path,
    *,
    trusted_keys: Any | None = None,
    public_pem: bytes | None = None,
    require_pinned_auditor: bool = False,
) -> EvidenceVerificationResult:
    """Verify artifact completeness, SHA-256 checksums, version compatibility, and optional Ed25519 signature."""
    root = Path(bundle_dir)
    required_files = REQUIRED_EVIDENCE_FILES
    pkg_ver = ""
    ver_compat = False
    if (root / "evidence.json").is_file():
        try:
            ev_data = json.loads((root / "evidence.json").read_text(encoding="utf-8"))
            if isinstance(ev_data, dict):
                if ev_data.get("bundle_type") == "model_training":
                    required_files = MODEL_EVIDENCE_REQUIRED_FILES
                elif ev_data.get("bundle_type") == "report":
                    required_files = ("evidence.json", *map(str, ev_data.get("files", [])))
                pkg_ver = str(ev_data.get("veripattern_version", ""))
                ver_compat = bool(pkg_ver) and Version(pkg_ver).major == Version(__version__).major
        except (json.JSONDecodeError, InvalidVersion, UnicodeDecodeError):
            ver_compat = False

    if not root.is_dir():
        return EvidenceVerificationResult(
            bundle_path=str(root),
            complete=False,
            integrity_verified=False,
            signature_verified=False,
            version_compatible=False,
            missing_files=list(required_files) + ["checksums.sha256"],
            signature_message="bundle_directory_not_found",
        )

    missing = [f for f in required_files if not (root / f).is_file()]
    if not (root / "checksums.sha256").is_file():
        missing.append("checksums.sha256")
    if not (root / "signatures").is_dir():
        missing.append("signatures/")

    mismatches: list[str] = []
    recorded_map: dict[str, str] = {}
    if (root / "checksums.sha256").is_file():
        raw_checksums = (root / "checksums.sha256").read_text(encoding="utf-8")
        for line in raw_checksums.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                recorded_map[parts[1].strip()] = parts[0].strip()
        for req in required_files:
            if req not in recorded_map and req not in missing:
                mismatches.append(f"{req}:not_listed_in_checksums")
        for fname, expected_hash in recorded_map.items():
            fpath = root / fname
            if not fpath.is_file():
                mismatches.append(f"{fname}:missing")
            else:
                actual = _file_sha256(fpath)
                if actual != expected_hash:
                    mismatches.append(f"{fname}:sha256_mismatch")

    sig_verified = False
    sig_msg = "unsigned"
    att_file = root / "signatures" / "attestation.json"
    if att_file.is_file():
        try:
            att = json.loads(att_file.read_text(encoding="utf-8"))
            kid = str(att.get("key_id", ""))
            pem = public_pem
            if pem is None and trusted_keys is not None and kid:
                if hasattr(trusted_keys, "is_revoked") and trusted_keys.is_revoked(kid):
                    sig_msg = f"key_revoked:{kid}"
                elif hasattr(trusted_keys, "is_expired") and trusted_keys.is_expired(kid):
                    sig_msg = f"key_expired:{kid}"
                elif require_pinned_auditor and (
                    (hasattr(trusted_keys, "get_key_role") and trusted_keys.get_key_role(kid) not in ("independent_auditor", "auditor"))
                    or (hasattr(trusted_keys, "get_role") and trusted_keys.get_role(kid) not in ("independent_auditor", "auditor"))
                ):
                    sig_msg = f"untrusted_self_signed_or_non_auditor_key:{kid}"
                else:
                    pem = trusted_keys.get_key(kid)
            elif require_pinned_auditor and trusted_keys is None:
                pem = None
                sig_msg = "require_pinned_auditor_needs_trusted_key_store"
            if pem is None and sig_msg == "unsigned":
                sig_msg = "no_trusted_public_key_for_bundle_signature"
            elif pem is not None:
                pub = load_pem_public_key(pem)
                if isinstance(pub, Ed25519PublicKey) and (root / "checksums.sha256").is_file():
                    if kid and compute_key_id(pem) != kid:
                        sig_msg = "signing_key_id_mismatch"
                    else:
                        pub.verify(
                            base64.b64decode(att["signature"]),
                            (root / "checksums.sha256").read_bytes(),
                        )
                        sig_verified = True
                        sig_msg = "verified_ed25519_checksum_signature"
                else:
                    sig_msg = "invalid_public_key_or_missing_checksums"
        except (InvalidSignature, ValueError, KeyError, json.JSONDecodeError):
            sig_msg = "invalid_bundle_signature"

    return EvidenceVerificationResult(
        bundle_path=str(root),
        complete=len(missing) == 0,
        integrity_verified=(len(missing) == 0 and len(mismatches) == 0),
        signature_verified=sig_verified,
        version_compatible=ver_compat,
        package_version=pkg_ver,
        missing_files=missing,
        checksum_mismatches=mismatches,
        signature_message=sig_msg,
    )
