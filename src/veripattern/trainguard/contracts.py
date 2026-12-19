"""Typed data contracts, verification verdicts, and evidence models for VeriPattern TrainGuard."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal[
    "auto",
    "classification",
    "binary_classification",
    "multiclass_classification",
    "regression",
    "forecasting",
    "clustering",
    "llm_fine_tuning",
]

VerificationVerdict = Literal["PASS", "WARN", "FAIL", "NOT_EVALUATED"]
PolicyMode = Literal["strict", "standard", "permissive"]
ValidationStrategy = Literal[
    "auto",
    "stratified",
    "kfold",
    "group",
    "walk_forward",
    "purged_walk_forward",
    "sliding_walk_forward",
    "panel_walk_forward",
]


class TaskSpec(BaseModel):
    """Explicit specification of the ML/AI learning task and split policy."""

    task: TaskType = "auto"
    target: str | None = None
    domain: str = "general"
    validation: ValidationStrategy = "auto"
    metric: str = "auto"
    policy: PolicyMode = "strict"
    forecast_horizon: int | None = None
    purge_samples: int = 0
    embargo_samples: int = 0
    seed: int = 42


class DatasetFingerprint(BaseModel):
    """Cryptographic and structural fingerprint of train/validation/test splits."""

    train_hash: str
    val_hash: str | None = None
    test_hash: str | None = None
    feature_schema_hash: str
    train_rows: int
    val_rows: int = 0
    test_rows: int = 0
    feature_count: int
    feature_columns: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    excluded_columns: dict[str, str] = Field(default_factory=dict)


class TrainingConfig(BaseModel):
    """Framework, adapter, and reproducibility configuration for a training run."""

    framework: str
    adapter: str
    estimator_class: str
    task_type: str
    metric_name: str
    cv_strategy: str
    policy: PolicyMode = "strict"
    seed: int = 42
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    fit_kwargs: dict[str, Any] = Field(default_factory=dict)


class TrainingEpochMetric(BaseModel):
    """Single step/epoch training telemetry snapshot."""

    step: int
    train_loss: float | None = None
    val_loss: float | None = None
    train_metric: float | None = None
    val_metric: float | None = None
    gradient_norm: float | None = None
    learning_rate: float | None = None


class MonitorAlert(BaseModel):
    """Actionable warning or recommendation produced by TrainingMonitor."""

    category: str
    severity: Literal["info", "warn", "fail"]
    step: int | None = None
    message: str
    recommendation: str


class TrainingHistory(BaseModel):
    """Collected training progress, resource telemetry, and diagnostic alerts."""

    framework: str
    steps_recorded: int = 0
    epochs: list[TrainingEpochMetric] = Field(default_factory=list)
    duration_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    nan_or_inf_detected: bool = False
    early_stop_recommended: bool = False
    early_stop_reason: str | None = None
    alerts: list[MonitorAlert] = Field(default_factory=list)


class ModelArtifactManifest(BaseModel):
    """Traceable descriptor for the trained model object or serialized artifact."""

    framework: str
    estimator_class: str
    model_sha256: str | None = None
    artifact_path: str | None = None
    artifact_format: str = "in_memory"
    parameter_count: int | None = None
    trainable_parameter_count: int | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CalibrationReport(BaseModel):
    """Probabilistic calibration assessment (ECE, MCE, Brier score, reliability bins)."""

    evaluated: bool = False
    ece: float | None = None
    mce: float | None = None
    brier_score: float | None = None
    n_bins: int = 10
    bins: list[dict[str, float | int]] = Field(default_factory=list)
    verdict: VerificationVerdict = "NOT_EVALUATED"
    reason: str = ""


class RobustnessReport(BaseModel):
    """Input perturbation & missingness stress test report for a trained model."""

    evaluated: bool = False
    baseline_score: float | None = None
    gaussian_noise_score: float | None = None
    noise_degradation: float | None = None
    missingness_score: float | None = None
    missingness_degradation: float | None = None
    noise_sigma: float = 0.15
    missing_fraction: float = 0.15
    verdict: VerificationVerdict = "NOT_EVALUATED"
    reason: str = ""


class VerificationCheckResult(BaseModel):
    """Single independent verdict in the 10-check Model Learning Verification Engine."""

    check_id: str
    name: str
    verdict: VerificationVerdict
    metric_name: str | None = None
    observed_value: float | None = None
    threshold: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class ModelLearningVerificationReport(BaseModel):
    """
    Non-aggregated 10-check verification report.
    Each check retains its own explicit PASS | WARN | FAIL | NOT_EVALUATED verdict.
    """

    verdict: Literal["PASS", "WARN", "FAIL"]
    checks: list[VerificationCheckResult] = Field(default_factory=list)
    passed_checks: list[str] = Field(default_factory=list)
    warned_checks: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    not_evaluated_checks: list[str] = Field(default_factory=list)
    calibration_report: CalibrationReport = Field(default_factory=CalibrationReport)
    robustness_report: RobustnessReport = Field(default_factory=RobustnessReport)
    counterexamples: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""


class ModelTrainingReport(BaseModel):
    """Complete end-to-end TrainGuard report returned by TrainingSession.evaluate() / veripattern.train()."""

    session_id: str
    experiment_id: str | None = None
    task_spec: TaskSpec
    training_config: TrainingConfig
    dataset_fingerprint: DatasetFingerprint
    pre_training_allowed: bool
    pre_training_verdict: Literal["PASS", "WARN", "BLOCK"]
    pre_training_reasons: list[str] = Field(default_factory=list)
    leakage_report: dict[str, Any] = Field(default_factory=dict)
    training_history: TrainingHistory
    artifact_manifest: ModelArtifactManifest
    evaluation_metrics: dict[str, float] = Field(default_factory=dict)
    verification: ModelLearningVerificationReport
    limitations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    overall_verdict: Literal["PASS", "WARN", "FAIL"]
    summary: str = ""


class ModelGateDecision(BaseModel):
    """Deployment gate decision over an exported model-evidence directory."""

    allowed: bool
    verdict: Literal["PASS", "WARN", "BLOCK"]
    bundle_path: str
    integrity_verified: bool
    signature_verified: bool
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks_summary: dict[str, str] = Field(default_factory=dict)
    summary: str = ""
