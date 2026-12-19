"""Configuration and audited rule suppression loader (`veripattern.toml`)."""

from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class SuppressionRule(BaseModel):
    """Explicit, auditable check suppression entry requiring rationale and fail-closed ISO expiry validation."""

    check_id: str
    reason: str
    owner: str = ""
    issue_ref: str = ""
    approved_by: str = ""
    expires: str | None = None

    @field_validator("expires")
    @classmethod
    def _validate_expires_iso(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        try:
            date.fromisoformat(str(v))
        except ValueError as exc:
            raise ValueError(f"Invalid suppression expiry date '{v}'; expected ISO format YYYY-MM-DD.") from exc
        return str(v)


class AuditThresholdsConfig(BaseModel):
    """Configurable thresholds loaded from `veripattern.toml` `[audit]` / `[thresholds]`."""

    target_corr_threshold: float = 0.995
    target_warn_threshold: float = 0.96
    stump_auc_fail_threshold: float = 0.99
    stump_auc_warn_threshold: float = 0.94
    tree_r2_fail_threshold: float = 0.985
    tree_r2_warn_threshold: float = 0.88
    duplicate_warn_threshold: float = 0.05
    duplicate_fail_threshold: float = 0.25
    adversarial_auc_warn_threshold: float = 0.70
    adversarial_auc_fail_threshold: float = 0.88
    strict_drift_as_fail: bool = False
    holdout_reuse_warn_limit: int = 2
    holdout_reuse_fail_limit: int = 5
    require_complete_coverage: bool = False
    n_jobs: int = -1


class ModelGatePolicyConfig(BaseModel):
    """Configurable deployment gate policy loaded from `veripattern.toml` `[model_gate]`."""

    require_signature: bool = False
    require_complete_verification: bool = False
    allow_warn: bool = True
    max_ece: float | None = 0.18
    min_baseline_margin: float = 0.0
    required_checks: list[str] = Field(
        default_factory=lambda: ["unseen_data", "baseline_comparison", "overfit_memorization", "reproducibility"]
    )


class VeriPatternConfig(BaseModel):
    """Project-level `veripattern.toml` configuration with auditable suppressions."""

    source_path: str | None = None
    thresholds: AuditThresholdsConfig = Field(default_factory=AuditThresholdsConfig)
    model_gate: ModelGatePolicyConfig = Field(default_factory=ModelGatePolicyConfig)
    suppressions: list[SuppressionRule] = Field(default_factory=list)


def load_veripattern_config(config_path: str | Path | None = None) -> VeriPatternConfig:
    """
    Load `veripattern.toml` from explicit path or current working directory if present.
    Returns safe calibrated defaults when no config file exists.
    """
    candidate: Path | None = None
    if config_path is not None:
        candidate = Path(config_path)
        if not candidate.exists():
            raise FileNotFoundError(f"VeriPattern config file not found: {candidate}")
    else:
        cwd_cfg = Path.cwd() / "veripattern.toml"
        if cwd_cfg.exists():
            candidate = cwd_cfg

    if candidate is None:
        return VeriPatternConfig()

    raw: dict[str, Any] = tomllib.loads(candidate.read_text(encoding="utf-8"))
    th_raw: dict[str, Any] = {}
    if isinstance(raw.get("audit"), dict):
        th_raw.update(raw["audit"])
    if isinstance(raw.get("thresholds"), dict):
        th_raw.update(raw["thresholds"])

    sup_list: list[SuppressionRule] = []
    raw_sups = raw.get("suppressions", [])
    if isinstance(raw_sups, dict):
        for chk_id, meta in raw_sups.items():
            reason = str(meta.get("reason", "")) if isinstance(meta, dict) else str(meta)
            expires = str(meta["expires"]) if isinstance(meta, dict) and meta.get("expires") else None
            owner = str(meta.get("owner", "")) if isinstance(meta, dict) else ""
            issue_ref = str(meta.get("issue_ref", "")) if isinstance(meta, dict) else ""
            approved_by = str(meta.get("approved_by", "")) if isinstance(meta, dict) else ""
            sup_list.append(
                SuppressionRule(
                    check_id=str(chk_id),
                    reason=reason or "suppressed_in_config",
                    owner=owner,
                    issue_ref=issue_ref,
                    approved_by=approved_by,
                    expires=expires,
                )
            )
    elif isinstance(raw_sups, list):
        for entry in raw_sups:
            if isinstance(entry, dict) and entry.get("check_id"):
                sup_list.append(
                    SuppressionRule(
                        check_id=str(entry["check_id"]),
                        reason=str(entry.get("reason") or "suppressed_in_config"),
                        owner=str(entry.get("owner", "")),
                        issue_ref=str(entry.get("issue_ref", "")),
                        approved_by=str(entry.get("approved_by", "")),
                        expires=str(entry["expires"]) if entry.get("expires") else None,
                    )
                )

    mg_raw = raw.get("model_gate") if isinstance(raw.get("model_gate"), dict) else {}

    return VeriPatternConfig(
        source_path=str(candidate),
        thresholds=AuditThresholdsConfig(**{k: v for k, v in th_raw.items() if k in AuditThresholdsConfig.model_fields}),
        model_gate=ModelGatePolicyConfig(**{k: v for k, v in mg_raw.items() if k in ModelGatePolicyConfig.model_fields}),
        suppressions=sup_list,
    )
