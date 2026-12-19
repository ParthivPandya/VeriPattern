"""Model Evidence verification and Deployment Quality Gate (`veripattern model verify` / `gate`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from veripattern.config import VeriPatternConfig, load_veripattern_config
from veripattern.evidence.bundle import EvidenceVerificationResult, verify_evidence_bundle
from veripattern.evidence.schema import MODEL_EVIDENCE_SCHEMA_VERSION
from veripattern.trainguard.contracts import CalibrationReport, ModelGateDecision, VerificationCheckResult

_ModelVerdict = Literal["PASS", "WARN", "FAIL"]
_VERIFICATION_CHECKS = {
    "unseen_data", "baseline_comparison", "overfit_memorization", "perturbation_robustness", "calibration",
    "distribution_shift", "independent_replication", "transfer_verification", "counterexample_slicing", "reproducibility",
}


class _BundleManifest(BaseModel):
    bundle_type: Literal["model_training"]
    bundle_schema_version: str


class _EvaluationMetrics(BaseModel):
    verification_verdict: _ModelVerdict
    checks: list[VerificationCheckResult]


class _LeakageEvidence(BaseModel):
    has_failures: bool
    summary: str


class _ModelCard(BaseModel):
    overall_verdict: _ModelVerdict


def verify_model_evidence(
    evidence_dir: str | Path,
    *,
    trusted_keys: Any | None = None,
    public_pem: bytes | None = None,
    require_pinned_auditor: bool = False,
) -> EvidenceVerificationResult:
    """Verify integrity, completeness, version compatibility, and signature of a `model-evidence/` bundle."""
    return verify_evidence_bundle(
        evidence_dir,
        trusted_keys=trusted_keys,
        public_pem=public_pem,
        require_pinned_auditor=require_pinned_auditor,
    )


def evaluate_model_gate(
    evidence_dir: str | Path,
    *,
    config: str | Path | VeriPatternConfig | None = None,
    trusted_keys: Any | None = None,
    public_pem: bytes | None = None,
    require_signature: bool | None = None,
    require_complete_verification: bool | None = None,
    strict: bool = False,
) -> ModelGateDecision:
    """
    Evaluate an exported `model-evidence/` bundle against organizational `[model_gate]` policies
    (checksums, signatures, leakage failures, required verification checks, ECE, and baseline margin).
    """
    root = Path(evidence_dir)
    cfg = config if isinstance(config, VeriPatternConfig) else load_veripattern_config(config)
    pol = cfg.model_gate

    eff_require_sig = pol.require_signature if require_signature is None else require_signature
    eff_require_complete = pol.require_complete_verification if require_complete_verification is None else require_complete_verification

    integrity = verify_model_evidence(root, trusted_keys=trusted_keys, public_pem=public_pem)
    blocking: list[str] = []
    warnings: list[str] = []
    checks_summary: dict[str, str] = {}

    if not integrity.complete:
        blocking.append(f"Incomplete model evidence bundle (missing: {', '.join(integrity.missing_files)}).")
    if not integrity.integrity_verified:
        blocking.append(f"Checksum verification failed ({', '.join(integrity.checksum_mismatches) or 'invalid bundle'}).")
    if not integrity.version_compatible:
        blocking.append(f"Incompatible evidence producer version: {integrity.package_version or 'unknown'}.")
    if eff_require_sig and not integrity.signature_verified:
        blocking.append(f"Required Ed25519 signature missing or unverified ({integrity.signature_message}).")

    manifest_path = root / "evidence.json"
    eval_metrics_path = root / "evaluation-metrics.json"
    cal_path = root / "calibration-report.json"
    leak_path = root / "leakage-report.json"
    card_path = root / "model-card.json"

    if manifest_path.is_file():
        try:
            manifest = _BundleManifest.model_validate_json(manifest_path.read_bytes(), strict=True)
            if manifest.bundle_schema_version != MODEL_EVIDENCE_SCHEMA_VERSION:
                blocking.append(f"Unsupported model evidence schema: {manifest.bundle_schema_version}.")
        except ValidationError:
            blocking.append("Invalid model evidence manifest: evidence.json.")

    if eval_metrics_path.is_file():
        try:
            em = _EvaluationMetrics.model_validate_json(eval_metrics_path.read_bytes(), strict=True)
            by_id = {c.check_id: c for c in em.checks}
            if len(by_id) != len(em.checks):
                blocking.append("Duplicate verification check IDs in evaluation-metrics.json.")
            if em.verification_verdict == "FAIL":
                blocking.append("Overall model verification failed.")
            for cid, c in by_id.items():
                v = c.verdict
                checks_summary[cid] = v
                if v == "FAIL":
                    blocking.append(f"Verification check '{cid}' failed: {c.reason}")
                elif v == "WARN":
                    msg = f"Verification check '{cid}' warned: {c.reason}"
                    if strict or not pol.allow_warn:
                        blocking.append(msg)
                    else:
                        warnings.append(msg)

            for req_id in pol.required_checks:
                if req_id not in by_id or by_id[req_id].verdict == "NOT_EVALUATED":
                    blocking.append(f"Required verification check '{req_id}' was not evaluated.")

            if eff_require_complete:
                not_eval = sorted(cid for cid in _VERIFICATION_CHECKS | by_id.keys() if checks_summary.get(cid, "NOT_EVALUATED") == "NOT_EVALUATED")
                if not_eval:
                    blocking.append(f"Incomplete verification checks under strict completeness: {', '.join(not_eval)}")

            base_chk = by_id.get("baseline_comparison")
            if base_chk and base_chk.verdict != "NOT_EVALUATED":
                margin = base_chk.observed_value
                if margin is None or not math.isfinite(margin):
                    blocking.append("Evaluated baseline comparison is missing a finite margin.")
                elif margin < pol.min_baseline_margin:
                    blocking.append(f"Baseline margin {margin:.4f} < policy minimum {pol.min_baseline_margin:.4f}.")
        except ValidationError:
            blocking.append("Invalid evaluation-metrics.json: expected typed verification checks and verdicts.")

    if cal_path.is_file():
        try:
            cal = CalibrationReport.model_validate_json(cal_path.read_bytes(), strict=True)
            if not {"evaluated", "verdict"} <= cal.model_fields_set:
                blocking.append("Invalid calibration-report.json: evaluated status and verdict are required.")
            elif cal.evaluated and (cal.ece is None or not math.isfinite(cal.ece) or not 0 <= cal.ece <= 1):
                blocking.append("Evaluated calibration is missing a valid ECE.")
            elif cal.evaluated and pol.max_ece is not None and cal.ece is not None and cal.ece > pol.max_ece:
                blocking.append(f"Calibration ECE {cal.ece:.4f} exceeds max_ece={pol.max_ece:.4f}.")
            elif not cal.evaluated and checks_summary.get("calibration", "NOT_EVALUATED") != "NOT_EVALUATED":
                blocking.append("Calibration report and verification check disagree on whether calibration ran.")
        except ValidationError:
            blocking.append("Invalid calibration-report.json.")

    if leak_path.is_file():
        try:
            lr = _LeakageEvidence.model_validate_json(leak_path.read_bytes(), strict=True)
            if lr.has_failures:
                blocking.append(f"Leakage report contains failed checks: {lr.summary}")
        except ValidationError:
            blocking.append("Invalid leakage-report.json.")

    if card_path.is_file():
        try:
            mc = _ModelCard.model_validate_json(card_path.read_bytes(), strict=True)
            if mc.overall_verdict == "FAIL":
                blocking.append("Model card overall_verdict is FAIL.")
        except ValidationError:
            blocking.append("Invalid model-card.json.")

    verdict: Any = "BLOCK" if blocking else ("WARN" if warnings else "PASS")
    summary = (
        f"Model Gate {verdict} | integrity={integrity.integrity_verified} | "
        f"signature={integrity.signature_verified} | blocking={len(blocking)}, warnings={len(warnings)}"
    )
    return ModelGateDecision(
        allowed=len(blocking) == 0,
        verdict=verdict,
        bundle_path=str(root),
        integrity_verified=integrity.integrity_verified,
        signature_verified=integrity.signature_verified,
        blocking_reasons=blocking,
        warnings=warnings,
        checks_summary=checks_summary,
        summary=summary,
    )
