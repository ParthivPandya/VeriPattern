"""ML Validation Firewall & Portable Evidence Cards for scikit-learn/GBDT pipelines and CI gates."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from veripattern.audit.comparison import FindingChange, compare_findings
from veripattern.leakage.auditor import LeakageAuditor, LeakageAuditReport, LeakageCheckResult, _walk_sklearn_estimators


class FirewallDecision(BaseModel):
    """Gate decision inspecting pipelines, preprocessing state, splits, and leakage diagnostics."""

    allowed: bool
    verdict: Literal["PASS", "WARN", "BLOCK"]
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    pipeline_findings: list[str] = Field(default_factory=list)
    leakage_report: LeakageAuditReport
    finding_changes: list[FindingChange] | None = None

    def _repr_html_(self) -> str:
        return self.leakage_report._repr_html_()


class ValidationFirewall:
    """
    Pre-evaluation / pre-deployment validation firewall that inspects ML pipelines,
    preprocessors, splits, and temporal settings against configurable policy gates.
    """

    def inspect_workflow(
        self,
        *,
        X_train: Any,
        y_train: Any | None = None,
        X_test: Any | None = None,
        pipeline: Any | None = None,
        timestamps: Any | None = None,
        timestamps_test: Any | None = None,
        groups: Any | None = None,
        groups_test: Any | None = None,
        cv_strategy: str = "auto",
        forecast_horizon: int | None = None,
        require_complete_coverage: bool = False,
        require_temporal_cv_for_timestamps: bool = True,
        non_temporal: bool = False,
        independent_entities: bool = False,
        allow_shared_entities: bool = False,
        config: Any | None = None,
        y_test: Any | None = None,
        additional_checks: list[LeakageCheckResult] | None = None,
        approved_baseline: LeakageAuditReport | None = None,
        verified_only: bool = False,
    ) -> FirewallDecision:
        steps = _walk_sklearn_estimators([pipeline] if pipeline is not None else [])
        fitted_steps: list[Any] = []
        selectors: list[Any] = []
        pipeline_findings: list[str] = []
        for step in steps:
            if any(hasattr(step, a) for a in ("support_", "scores_", "pvalues_", "ranking_")):
                selectors.append(step)
            if any(
                hasattr(step, a)
                for a in ("mean_", "scale_", "statistics_", "n_samples_seen_", "categories_", "idf_", "coef_", "feature_importances_")
            ):
                fitted_steps.append(step)
                pipeline_findings.append(f"Pre-fitted pipeline component detected outside CV fold: {type(step).__name__}")

        blocking: list[str] = []
        boundary_verified = False
        if timestamps is not None and timestamps_test is not None:
            ts_train = pd.to_datetime(pd.Series(timestamps), errors="coerce", utc=True)
            ts_test = pd.to_datetime(pd.Series(timestamps_test), errors="coerce", utc=True)
            if (
                ts_train.empty or ts_test.empty or ts_train.isna().any() or ts_test.isna().any()
                or not ts_train.is_monotonic_increasing or not ts_test.is_monotonic_increasing
                or len(ts_train) != len(X_train) or X_test is None or len(ts_test) != len(X_test)
            ):
                blocking.append("Training and holdout timestamps must be valid, row-aligned, and chronologically sorted.")
            elif ts_train.max() >= ts_test.min():
                blocking.append("Holdout timestamps must start strictly after training timestamps.")
            else:
                boundary_verified = True

        leakage_rep = LeakageAuditor().audit(
            X_train,
            y_train,
            X_test=X_test,
            y_test=y_test,
            timestamps=timestamps,
            groups=groups,
            groups_test=groups_test,
            cv_strategy=cv_strategy,
            forecast_horizon=forecast_horizon,
            preprocessors=fitted_steps or None,
            feature_selectors=selectors if selectors else ([] if pipeline is not None else None),
            non_temporal=non_temporal,
            independent_entities=independent_entities,
            allow_shared_entities=allow_shared_entities and cv_strategy == "panel_walk_forward" and boundary_verified,
            additional_checks=additional_checks,
            config=config,
        )

        warns: list[str] = []
        differences = compare_findings(approved_baseline.checks, leakage_rep.checks) if approved_baseline is not None else None
        existing = {d.check_id for d in differences or [] if d.change == "unchanged"}
        failed = []
        for check in leakage_rep.checks:
            if check.status != "fail":
                continue
            if verified_only and check.is_heuristic:
                warns.append(f"Advisory heuristic {check.check_id}: {check.plain_language_explanation}")
            elif check.check_id in existing:
                warns.append(f"Approved baseline finding: {check.check_id}.")
            else:
                failed.append(check.check_id)
        if failed:
            blocking.append(f"Leakage checks failed: {', '.join(failed)}")
        if require_temporal_cv_for_timestamps and timestamps is not None and cv_strategy not in (
            "walk_forward",
            "purged_walk_forward",
            "sliding_walk_forward",
            "panel_walk_forward",
            "grouped_walk_forward",
        ):
            blocking.append(
                f"Temporal timestamps supplied with non-chronological cv_strategy='{cv_strategy}'."
            )
        incomplete = leakage_rep.checks_not_evaluated > 0 or bool(leakage_rep.missing_inputs)
        if require_complete_coverage and incomplete:
            blocking.append(
                f"Incomplete audit evidence ({leakage_rep.checks_evaluated}/{len(leakage_rep.checks)} evaluated; missing: {', '.join(leakage_rep.missing_inputs)})"
            )
        elif incomplete:
            warns.append(
                f"Incomplete leakage audit coverage ({leakage_rep.checks_evaluated}/{len(leakage_rep.checks)} evaluated; missing: {', '.join(leakage_rep.missing_inputs)})"
            )
        for c in leakage_rep.checks:
            if c.status == "warn":
                warns.append(f"{c.check_id}: {c.plain_language_explanation}")

        verdict: Literal["PASS", "WARN", "BLOCK"] = (
            "BLOCK" if blocking else ("WARN" if warns else "PASS")
        )
        return FirewallDecision(
            allowed=len(blocking) == 0,
            verdict=verdict,
            blocking_reasons=blocking,
            warnings=warns,
            pipeline_findings=pipeline_findings,
            leakage_report=leakage_rep,
            finding_changes=differences,
        )


def validate_pipeline(**kwargs: Any) -> FirewallDecision:
    """Convenience entrypoint running VeriPattern's Validation Firewall."""
    return ValidationFirewall().inspect_workflow(**kwargs)


def generate_evidence_cards(report: Any) -> dict[str, Any]:
    """
    Generate structured Dataset, Experiment, and Model Validation Evidence Cards
    summarizing provenance, assumptions, negative findings, and limitations.
    """
    rep = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    lr = rep.get("leakage_report") or {}
    tr = rep.get("transfer_report") or {}
    test_rep = rep.get("test_report") or {}
    generated_at = datetime.now(UTC).isoformat()

    dataset_card = {
        "card_type": "VeriPatternDatasetCard",
        "generated_at": generated_at,
        "domain": rep.get("domain"),
        "modality": rep.get("modality"),
        "sample_count": rep.get("sample_count"),
        "numeric_columns": rep.get("numeric_columns", []),
        "categorical_columns": rep.get("categorical_columns", []),
        "excluded_columns": rep.get("excluded_columns", {}),
        "horizon_alignment_mode": rep.get("horizon_alignment_mode", "none"),
    }
    experiment_card = {
        "card_type": "VeriPatternExperimentCard",
        "generated_at": generated_at,
        "experiment_id": rep.get("experiment_id"),
        "evaluation_scopes": rep.get("evaluation_scopes", []),
        "cv_strategy": rep.get("cv_strategy"),
        "fold_local_discovery_enforced": rep.get("fold_local_discovery_enforced", True),
        "leakage_assessment": lr.get("overall_assessment"),
        "leakage_coverage_pct": lr.get("evidence_coverage_pct"),
        "missing_audit_inputs": lr.get("missing_inputs", []),
        "limitations_and_warnings": rep.get("warnings", []),
    }
    model_card = {
        "card_type": "VeriPatternModelValidationCard",
        "generated_at": generated_at,
        "intended_use": f"Leakage-audited pattern validation in '{rep.get('domain')}' ({rep.get('task_type')}).",
        "nested_cv_verdict": tr.get("verdict") if tr else None,
        "nested_cv_metric": tr.get("metric_name") if tr else None,
        "nested_cv_delta": tr.get("performance_delta") if tr else None,
        "untouched_test_verdict": test_rep.get("verdict") if test_rep else None,
        "untouched_test_delta": test_rep.get("performance_delta") if test_rep else None,
        "negative_transfer_detected": tr.get("negative_transfer_detected", False) if tr else False,
        "recommendations": rep.get("recommendations", []),
    }
    return {
        "dataset_card": dataset_card,
        "experiment_card": experiment_card,
        "model_validation_card": model_card,
    }


def export_model_info_sheet(
    report: Any,
    output_path: str | None = None,
    *,
    fmt: Literal["markdown", "json"] = "markdown",
) -> str:
    """Export a Model Validation Info Sheet mapping every audit check to L1-L8 taxonomy, limitations & gaps."""
    import json
    from pathlib import Path

    raw = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    lr = raw.get("leakage_report") or raw
    cards = generate_evidence_cards(report)
    tax_rows = [
        {
            "taxonomy_id": c.get("taxonomy_id", "L1"),
            "taxonomy_category": c.get("taxonomy_category", ""),
            "check_id": c.get("check_id", ""),
            "name": c.get("name", ""),
            "status": c.get("status", ""),
            "severity": c.get("severity", ""),
            "detail": c.get("plain_language_explanation", ""),
        }
        for c in lr.get("checks", [])
    ]
    sheet = {
        "sheet_type": "VeriPatternModelInfoSheet",
        "overall_assessment": lr.get("overall_assessment"),
        "evidence_coverage_pct": lr.get("evidence_coverage_pct"),
        "missing_inputs": lr.get("missing_inputs", []),
        "taxonomy_audit": tax_rows,
        "evidence_cards": cards,
    }
    if fmt == "json":
        text = json.dumps(sheet, indent=2, default=str)
    else:
        lines = [
            "# VeriPattern Model Validation Info Sheet",
            "",
            f"- **Overall Assessment:** `{sheet['overall_assessment']}`",
            f"- **Evidence Coverage:** `{sheet['evidence_coverage_pct']}%`",
            f"- **Missing Inputs:** `{', '.join(sheet['missing_inputs']) or 'None'}`",
            "",
            "## L1-L8 Leakage Taxonomy Breakdown",
            "",
            "| Taxonomy | Check | Status | Severity | Summary |",
            "|---|---|---|---|---|",
        ]
        for r in tax_rows:
            lines.append(
                f"| `{r['taxonomy_id']}` {r['taxonomy_category']} | `{r['check_id']}` | **{str(r['status']).upper()}** | {r['severity']} | {r['detail']} |"
            )
        lines.extend(["", "## Model Validation Card", "", f"- **Intended Use:** {cards['model_validation_card']['intended_use']}"])
        if cards["model_validation_card"].get("nested_cv_verdict"):
            lines.append(f"- **Nested CV Verdict:** `{cards['model_validation_card']['nested_cv_verdict']}`")
        if cards["model_validation_card"].get("untouched_test_verdict"):
            lines.append(f"- **Untouched Holdout Verdict:** `{cards['model_validation_card']['untouched_test_verdict']}`")
        text = "\n".join(lines) + "\n"

    if output_path is not None:
        Path(output_path).write_text(text, encoding="utf-8")
    return text
