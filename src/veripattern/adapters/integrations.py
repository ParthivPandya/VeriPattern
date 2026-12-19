"""External ML ecosystem integration adapters (Scikit-learn, mixed categorical preprocessing, PyTorch, MLflow)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from veripattern.core.models import PatternDefinition
from veripattern.detectors.registry import DetectorRegistry


class VeriPatternTabularPreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-safe Scikit-learn compatible preprocessor for numeric and categorical/mixed tabular datasets.
    Fits numeric median imputation, missingness indicators, categorical encoders (OneHot for low
    cardinality, Ordinal with unknown/missing handling for high cardinality), and StandardScaler
    STRICTLY on training folds so preprocessing parameters remain completely separate from Pattern Knowledge.
    """

    def __init__(
        self,
        *,
        scale: bool = True,
        add_missing_indicators: bool = True,
        categorical_strategy: Literal["auto", "onehot", "ordinal", "none"] = "auto",
        max_onehot_cardinality: int = 20,
    ) -> None:
        self.scale = scale
        self.add_missing_indicators = add_missing_indicators
        self.categorical_strategy = categorical_strategy
        self.max_onehot_cardinality = max_onehot_cardinality

    def _split_df_columns(self, df: pd.DataFrame) -> tuple[list[str], list[str], dict[str, str]]:
        num_cols = list(df.select_dtypes(include=[np.number, "bool"]).columns)
        cat_cols: list[str] = []
        excluded: dict[str, str] = {}
        for col in df.columns:
            if col in num_cols:
                continue
            s = df[col]
            if pd.api.types.is_datetime64_any_dtype(s):
                excluded[str(col)] = "datetime_column_not_modeled_directly"
            elif self.categorical_strategy == "none":
                excluded[str(col)] = "non_numeric_excluded_by_categorical_strategy_none"
            elif isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                cat_cols.append(str(col))
            else:
                excluded[str(col)] = f"unsupported_dtype:{s.dtype}"
        return [str(c) for c in num_cols], cat_cols, excluded

    def fit(self, X: np.ndarray | pd.DataFrame, y: Any = None) -> VeriPatternTabularPreprocessor:
        del y
        self._is_dataframe_ = isinstance(X, pd.DataFrame)
        self.numeric_features_: list[str] = []
        self.categorical_features_: list[str] = []
        self.onehot_features_: list[str] = []
        self.ordinal_features_: list[str] = []
        self.excluded_features_: dict[str, str] = {}
        self.feature_names_out_: list[str] = []
        self.num_imputer_: SimpleImputer | None = None
        self.onehot_imputer_: SimpleImputer | None = None
        self.onehot_encoder_: OneHotEncoder | None = None
        self.ordinal_imputer_: SimpleImputer | None = None
        self.ordinal_encoder_: OrdinalEncoder | None = None
        self.scaler_: StandardScaler | None = None

        if isinstance(X, pd.DataFrame):
            num_cols, cat_cols, excluded = self._split_df_columns(X)
            self.numeric_features_ = num_cols
            self.categorical_features_ = cat_cols
            self.excluded_features_ = excluded
            parts: list[np.ndarray] = []
            names: list[str] = []

            if num_cols:
                num_arr = X[num_cols].astype(float).to_numpy()
                self.num_imputer_ = SimpleImputer(strategy="median", add_indicator=self.add_missing_indicators)
                num_imp = self.num_imputer_.fit_transform(num_arr)
                parts.append(num_imp)
                names.extend(list(self.num_imputer_.get_feature_names_out(num_cols)))

            for col in cat_cols:
                nunique = int(X[col].nunique(dropna=True))
                if self.categorical_strategy == "onehot" or (
                    self.categorical_strategy == "auto" and nunique <= self.max_onehot_cardinality
                ):
                    self.onehot_features_.append(col)
                else:
                    self.ordinal_features_.append(col)

            if self.onehot_features_:
                oh_raw = X[self.onehot_features_].astype(object).where(pd.notna(X[self.onehot_features_]), None).astype(str)
                self.onehot_imputer_ = SimpleImputer(strategy="most_frequent")
                oh_imp = self.onehot_imputer_.fit_transform(oh_raw)
                self.onehot_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                oh_arr = self.onehot_encoder_.fit_transform(oh_imp)
                parts.append(oh_arr)
                names.extend(list(self.onehot_encoder_.get_feature_names_out(self.onehot_features_)))

            if self.ordinal_features_:
                ord_raw = X[self.ordinal_features_].astype(object).where(pd.notna(X[self.ordinal_features_]), "__MISSING__").astype(str)
                self.ordinal_imputer_ = SimpleImputer(strategy="most_frequent")
                ord_imp = self.ordinal_imputer_.fit_transform(ord_raw)
                self.ordinal_encoder_ = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                )
                ord_arr = self.ordinal_encoder_.fit_transform(ord_imp)
                parts.append(ord_arr)
                names.extend(list(self.ordinal_features_))

            if not parts:
                raise ValueError("No numeric or supported categorical columns available to preprocess.")
            combined = np.hstack(parts)
            self.n_features_in_ = X.shape[1]
            self.feature_names_out_ = names
            if self.scale:
                self.scaler_ = StandardScaler()
                self.scaler_.fit(combined)
            return self

        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.numeric_features_ = [f"f_{i}" for i in range(arr.shape[1])]
        self.num_imputer_ = SimpleImputer(strategy="median", add_indicator=self.add_missing_indicators)
        imp_arr = self.num_imputer_.fit_transform(arr)
        self.feature_names_out_ = list(self.num_imputer_.get_feature_names_out(self.numeric_features_))
        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(imp_arr)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "feature_names_out_"])
        if self._is_dataframe_ and isinstance(X, pd.DataFrame):
            parts: list[np.ndarray] = []
            if self.numeric_features_ and self.num_imputer_ is not None:
                num_arr = X[self.numeric_features_].astype(float).to_numpy()
                parts.append(self.num_imputer_.transform(num_arr))
            if self.onehot_features_ and self.onehot_imputer_ is not None and self.onehot_encoder_ is not None:
                oh_raw = X[self.onehot_features_].astype(object).where(pd.notna(X[self.onehot_features_]), None).astype(str)
                oh_imp = self.onehot_imputer_.transform(oh_raw)
                parts.append(self.onehot_encoder_.transform(oh_imp))
            if self.ordinal_features_ and self.ordinal_imputer_ is not None and self.ordinal_encoder_ is not None:
                ord_raw = X[self.ordinal_features_].astype(object).where(pd.notna(X[self.ordinal_features_]), "__MISSING__").astype(str)
                ord_imp = self.ordinal_imputer_.transform(ord_raw)
                parts.append(self.ordinal_encoder_.transform(ord_imp))
            out = np.hstack(parts)
        else:
            if self.num_imputer_ is None:
                raise TypeError("Preprocessor fitted on mixed DataFrame columns requires DataFrame input at transform().")
            arr = np.asarray(X, dtype=float)
            out = self.num_imputer_.transform(arr)
        if self.scaler_ is not None:
            out = self.scaler_.transform(out)
        return np.asarray(out, dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        check_is_fitted(self, ["n_features_in_", "feature_names_out_"])
        return np.asarray(self.feature_names_out_, dtype=object)


class VeriPatternPatternFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    First-class Scikit-learn compatible transformer that augments feature matrices X
    with detector features for validated VeriPattern patterns and supports `get_feature_names_out()`.
    """

    def __init__(self, patterns: list[PatternDefinition], *, reduce_per_pattern: bool = True) -> None:
        self.patterns = patterns
        self.reduce_per_pattern = reduce_per_pattern

    def fit(self, X: np.ndarray, y: Any = None) -> VeriPatternPatternFeatureTransformer:
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        reg = DetectorRegistry()
        self._detectors_: list[Any] = []
        self._pat_col_counts_: list[int] = []
        for pat in self.patterns:
            det = reg.resolve(pat).fit(pat, arr, y)
            self._detectors_.append(det)
            sample = det.transform(pat, arr[: min(2, len(arr))]) if len(arr) > 0 else np.zeros((0, 1))
            cols_k = 1 if (self.reduce_per_pattern or sample.ndim == 1) else max(1, int(sample.shape[1]))
            self._pat_col_counts_.append(cols_k)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "_detectors_"])
        arr = np.asarray(X, dtype=float)
        cols = [arr]
        for pat, det in zip(self.patterns, self._detectors_):
            feat = np.asarray(det.transform(pat, arr), dtype=float)
            if feat.ndim == 1:
                feat = feat.reshape(-1, 1)
            if self.reduce_per_pattern and feat.shape[1] > 1:
                feat = np.mean(feat, axis=1, keepdims=True)
            cols.append(feat)
        return np.hstack(cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_", "_pat_col_counts_"])
        if input_features is not None:
            base_names = [str(f) for f in input_features]
        else:
            base_names = [f"x{i}" for i in range(self.n_features_in_)]
        pat_names: list[str] = []
        for pat, k in zip(self.patterns, self._pat_col_counts_):
            if k <= 1:
                pat_names.append(f"veripattern_{pat.pattern_id}")
            else:
                pat_names.extend(f"veripattern_{pat.pattern_id}_f{j}" for j in range(k))
        return np.asarray(base_names + pat_names, dtype=object)


def to_pytorch_tensor(patterns: list[PatternDefinition]) -> Any:
    """Convert numerical feature signatures of patterns into a PyTorch tensor (optional torch dependency)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("to_pytorch_tensor requires `pip install veripattern[ml]`.") from exc

    vecs = []
    max_len = 0
    for p in patterns:
        feats = list((p.representations.numerical_features or {}).values())
        max_len = max(max_len, len(feats))
        vecs.append(feats)
    if max_len == 0:
        return torch.zeros((len(patterns), 1), dtype=torch.float32)
    padded = [v + [0.0] * (max_len - len(v)) for v in vecs]
    return torch.tensor(padded, dtype=torch.float32)


def log_pattern_to_mlflow(pattern: PatternDefinition, mlflow_client: Any = None) -> dict[str, Any]:
    """Export pattern metadata & metrics in MLflow-compatible format (logs if mlflow_client is provided)."""
    payload = {
        "params": {
            "pattern_id": pattern.pattern_id,
            "pattern_family": pattern.pattern_family.value,
            "domain": pattern.context.domain,
            "algorithm_id": pattern.algorithm_id,
        },
        "metrics": {
            k: float(v)
            for k, v in (pattern.representations.numerical_features or {}).items()
            if isinstance(v, (int, float))
        },
        "tags": {"verification_state": pattern.lifecycle.verification_state.value},
    }
    if mlflow_client is not None:
        mlflow_client.log_params(payload["params"])
        if payload["metrics"]:
            mlflow_client.log_metrics(payload["metrics"])
    return payload


def log_audit_to_mlflow(report: Any, mlflow_client: Any = None) -> dict[str, Any]:
    """Export LeakageAuditReport / AuditSuiteReport / AnalysisReport metrics & L1-L8 findings to MLflow."""
    raw = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    lr = raw.get("leakage_report") or raw
    metrics: dict[str, float] = {
        "leakage_checks_evaluated": float(lr.get("checks_evaluated", 0)),
        "leakage_checks_not_evaluated": float(lr.get("checks_not_evaluated", 0)),
        "leakage_evidence_coverage_pct": float(lr.get("evidence_coverage_pct", 0.0)),
        "leakage_failed_count": float(sum(1 for c in lr.get("checks", []) if c.get("status") == "fail")),
        "leakage_warn_count": float(sum(1 for c in lr.get("checks", []) if c.get("status") == "warn")),
    }
    params = {
        "leakage_assessment": str(lr.get("overall_assessment", "unknown")),
        "leakage_risk_level": str(lr.get("risk_level", "unknown")),
    }
    if mlflow_client is not None:
        if hasattr(mlflow_client, "log_params"):
            mlflow_client.log_params(params)
        if hasattr(mlflow_client, "log_metrics"):
            mlflow_client.log_metrics(metrics)
    return {"params": params, "metrics": metrics}


def log_audit_to_wandb(report: Any, wandb_run: Any = None) -> dict[str, Any]:
    """Export VeriPattern leakage audit metrics & taxonomy checks to a Weights & Biases run."""
    payload = log_audit_to_mlflow(report)
    flat = {**{f"veripattern/{k}": v for k, v in payload["metrics"].items()}, **{f"veripattern/{k}": v for k, v in payload["params"].items()}}
    if wandb_run is not None and hasattr(wandb_run, "log"):
        wandb_run.log(flat)
    return flat


def log_training_report_to_mlflow(
    report: Any,
    mlflow_client: Any = None,
    *,
    artifact_dir: str | None = None,
) -> dict[str, Any]:
    """Log a TrainGuard `ModelTrainingReport` (params, metrics, calibration ECE, artifact SHA-256, checks) to MLflow."""
    raw = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
    cfg = raw.get("training_config") or {}
    art = raw.get("artifact_manifest") or {}
    ver = raw.get("verification") or {}
    cal = ver.get("calibration_report") or {}
    params = {
        "vp_session_id": str(raw.get("session_id", "")),
        "vp_framework": str(cfg.get("framework", "unknown")),
        "vp_estimator_class": str(cfg.get("estimator_class", "unknown")),
        "vp_task_type": str(cfg.get("task_type", "unknown")),
        "vp_cv_strategy": str(cfg.get("cv_strategy", "unknown")),
        "vp_overall_verdict": str(raw.get("overall_verdict", "NOT_EVALUATED")),
        "vp_model_sha256": str(art.get("model_sha256") or ""),
    }
    metrics: dict[str, float] = {
        str(k): float(v)
        for k, v in (raw.get("evaluation_metrics") or {}).items()
        if isinstance(v, (int, float))
    }
    if isinstance(cal.get("ece"), (int, float)):
        metrics["vp_calibration_ece"] = float(cal["ece"])
    if isinstance(cal.get("brier_score"), (int, float)):
        metrics["vp_calibration_brier"] = float(cal["brier_score"])
    metrics["vp_checks_passed"] = float(len(ver.get("passed_checks") or []))
    metrics["vp_checks_failed"] = float(len(ver.get("failed_checks") or []))
    metrics["vp_checks_warned"] = float(len(ver.get("warned_checks") or []))
    metrics["vp_checks_not_evaluated"] = float(len(ver.get("not_evaluated_checks") or []))

    if mlflow_client is not None:
        if hasattr(mlflow_client, "log_params"):
            mlflow_client.log_params(params)
        if hasattr(mlflow_client, "log_metrics"):
            mlflow_client.log_metrics(metrics)
        if artifact_dir and hasattr(mlflow_client, "log_artifacts"):
            mlflow_client.log_artifacts(artifact_dir)
    return {"params": params, "metrics": metrics}


def log_training_report_to_wandb(report: Any, wandb_run: Any = None) -> dict[str, Any]:
    """Log a TrainGuard `ModelTrainingReport` to a Weights & Biases run."""
    payload = log_training_report_to_mlflow(report)
    flat = {
        **{f"trainguard/{k}": v for k, v in payload["metrics"].items()},
        **{f"trainguard/{k}": v for k, v in payload["params"].items()},
    }
    if wandb_run is not None and hasattr(wandb_run, "log"):
        wandb_run.log(flat)
    return flat


# Backward-compatible aliases (deprecated in v1.0.0)
UPITabularPreprocessor = VeriPatternTabularPreprocessor
UPIPatternFeatureTransformer = VeriPatternPatternFeatureTransformer
