"""Model Evidence verification and Deployment Quality Gate (`veripattern model verify` / `gate`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from veripattern.config import VeriPatternConfig, load_veripattern_config
from veripattern.evidence.bundle import EvidenceVerificationResult, verify_evidence_bundle
from veripattern.trainguard.contracts import ModelGateDecision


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
    if eff_require_sig and not integrity.signature_verified:
        blocking.append(f"Required Ed25519 signature missing or unverified ({integrity.signature_message}).")

    eval_metrics_path = root / "evaluation-metrics.json"
    cal_path = root / "calibration-report.json"
    leak_path = root / "leakage-report.json"
    card_path = root / "model-card.json"

    if eval_metrics_path.is_file():
        try:
            em = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
            checks = em.get("checks", [])
            by_id = {str(c.get("check_id")): c for c in checks if isinstance(c, dict)}
            for cid, c in by_id.items():
                v = str(c.get("verdict", "NOT_EVALUATED"))
                checks_summary[cid] = v
                if v == "FAIL":
                    blocking.append(f"Verification check '{cid}' failed: {c.get('reason', '')}")
                elif v == "WARN":
                    msg = f"Verification check '{cid}' warned: {c.get('reason', '')}"
                    if strict or not pol.allow_warn:
                        blocking.append(msg)
                    else:
                        warnings.append(msg)

            for req_id in pol.required_checks:
                if req_id not in by_id or by_id[req_id].get("verdict") == "NOT_EVALUATED":
                    blocking.append(f"Required verification check '{req_id}' was not evaluated.")

            if eff_require_complete:
                not_eval = [cid for cid, v in checks_summary.items() if v == "NOT_EVALUATED"]
                if not_eval:
                    blocking.append(f"Incomplete verification checks under strict completeness: {', '.join(not_eval)}")

            base_chk = by_id.get("baseline_comparison")
            if base_chk and base_chk.get("observed_value") is not None:
                margin = float(base_chk["observed_value"])
                if margin < pol.min_baseline_margin:
                    blocking.append(f"Baseline margin {margin:.4f} < policy minimum {pol.min_baseline_margin:.4f}.")
        except (json.JSONDecodeError, ValueError) as exc:
            blocking.append(f"Corrupt evaluation-metrics.json: {exc}")

    if cal_path.is_file() and pol.max_ece is not None:
        try:
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            if cal.get("evaluated") and cal.get("ece") is not None and float(cal["ece"]) > pol.max_ece:
                blocking.append(f"Calibration ECE {float(cal['ece']):.4f} exceeds max_ece={pol.max_ece:.4f}.")
        except (json.JSONDecodeError, ValueError):
            pass

    if leak_path.is_file():
        try:
            lr = json.loads(leak_path.read_text(encoding="utf-8"))
            if lr.get("has_failures"):
                blocking.append(f"Leakage report contains failed checks: {lr.get('summary', '')}")
        except (json.JSONDecodeError, ValueError):
            pass

    if card_path.is_file():
        try:
            mc = json.loads(card_path.read_text(encoding="utf-8"))
            if mc.get("overall_verdict") == "FAIL":
                blocking.append("Model card overall_verdict is FAIL.")
        except (json.JSONDecodeError, ValueError):
            pass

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
