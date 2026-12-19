"""Universal TrainingSession and one-call `veripattern.train()` orchestration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit, StratifiedShuffleSplit

from veripattern.config import VeriPatternConfig, load_veripattern_config
from veripattern.firewall.engine import FirewallDecision, ValidationFirewall
from veripattern.registry.experiments import (
    ExperimentRecord,
    ExperimentRegistry,
    compute_holdout_hash,
)
from veripattern.trainguard.adapters import TrainerAdapter, resolve_trainer_adapter
from veripattern.trainguard.contracts import (
    DatasetFingerprint,
    ModelArtifactManifest,
    ModelTrainingReport,
    PolicyMode,
    TaskSpec,
    TaskType,
    TrainingConfig,
    TrainingHistory,
    ValidationStrategy,
)
from veripattern.trainguard.monitoring import TrainingMonitor
from veripattern.trainguard.verifier import ModelLearningVerifier, _compute_score


def _as_frame_and_target(
    X: Any,
    y: Any | None,
    *,
    target: str | None,
    drop_cols: tuple[str | None, ...] = (),
) -> tuple[pd.DataFrame | np.ndarray, np.ndarray | None, pd.Series | None, np.ndarray | None]:
    """Normalize input data & optional target/timestamp/groups columns cleanly."""
    ts_col, grp_col = drop_cols if len(drop_cols) == 2 else (None, None)
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        ts_val = df[ts_col] if ts_col and ts_col in df.columns else None
        grp_val = df[grp_col].to_numpy() if grp_col and grp_col in df.columns else None
        y_arr: np.ndarray | None = None
        if y is not None:
            y_arr = np.asarray(y)
        elif target and target in df.columns:
            y_arr = df[target].to_numpy()
        to_drop = [c for c in (target if y is None else None, ts_col, grp_col) if c and c in df.columns]
        if target and target in df.columns and target not in to_drop:
            to_drop.append(target)
        X_feat = df.drop(columns=to_drop) if to_drop else df
        return X_feat, y_arr, ts_val, grp_val
    arr = np.asarray(X)
    return arr, (np.asarray(y) if y is not None else None), None, None


def _infer_task_kind(y: np.ndarray | None, requested: TaskType) -> str:
    if requested in ("classification", "binary_classification", "multiclass_classification"):
        return requested
    if requested in ("regression", "forecasting", "clustering", "llm_fine_tuning"):
        return requested
    if y is None:
        return "clustering"
    uniq = np.unique(y)
    if y.dtype.kind in ("U", "S", "O", "b"):
        return "binary_classification" if len(uniq) <= 2 else "multiclass_classification"
    if len(uniq) <= 2:
        return "binary_classification"
    if len(uniq) <= 15 and np.all(np.equal(np.mod(np.asarray(uniq, dtype=float), 1), 0)):
        return "multiclass_classification"
    return "regression"


def _compute_array_hash(obj: Any) -> str:
    if isinstance(obj, pd.DataFrame):
        return compute_holdout_hash(obj)
    arr = np.asarray(obj)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


class TrainingSession:
    """
    Auditable, framework-independent training lifecycle manager:
    `prepare(...) -> fit(model) -> evaluate(...) -> export_evidence(...)`.
    """

    def __init__(
        self,
        *,
        task: TaskType = "auto",
        target: str | None = None,
        validation: ValidationStrategy = "auto",
        policy: PolicyMode = "strict",
        domain: str = "general",
        metric: str = "auto",
        forecast_horizon: int | None = None,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        config: str | Path | VeriPatternConfig | None = None,
        registry: ExperimentRegistry | str | Path | None = None,
        seed: int = 42,
    ) -> None:
        self.session_id = f"VP-TG-{uuid4().hex[:12].upper()}"
        self.spec = TaskSpec(
            task=task,
            target=target,
            domain=domain,
            validation=validation,
            metric=metric,
            policy=policy,
            forecast_horizon=forecast_horizon,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            seed=seed,
        )
        self.config = config if isinstance(config, VeriPatternConfig) else load_veripattern_config(config)
        if isinstance(registry, (str, Path)):
            self.registry: ExperimentRegistry | None = ExperimentRegistry(registry)
        else:
            self.registry = registry

        self._prepared = False
        self._fitted = False
        self._model: Any = None
        self._adapter: TrainerAdapter | None = None
        self._firewall_decision: FirewallDecision | None = None
        self._X_train: Any = None
        self._y_train: np.ndarray | None = None
        self._X_val: Any = None
        self._y_val: np.ndarray | None = None
        self._X_test: Any = None
        self._y_test: np.ndarray | None = None
        self._groups_eval: Any = None
        self._timestamps: Any = None
        self._resolved_task: str = "classification"
        self._resolved_cv: str = str(validation)
        self._fingerprint: DatasetFingerprint | None = None
        self._history: TrainingHistory | None = None
        self._artifact_manifest: ModelArtifactManifest | None = None
        self._training_config: TrainingConfig | None = None
        self._last_report: ModelTrainingReport | None = None

    def prepare(
        self,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        X_test: Any | None = None,
        y_test: Any | None = None,
        groups: Any | None = None,
        groups_test: Any | None = None,
        timestamps: Any | None = None,
        timestamp_col: str | None = None,
        group_col: str | None = None,
        pipeline: Any | None = None,
        val_fraction: float = 0.2,
        non_temporal: bool | None = None,
        independent_entities: bool | None = None,
        require_complete_coverage: bool | None = None,
    ) -> FirewallDecision:
        """
        Validate data contracts, split train/val cleanly if needed, run the Pre-Training Gate,
        and compute immutable dataset/split fingerprints.
        """
        X_tr, y_tr, ts_auto, grp_auto = _as_frame_and_target(
            X_train, y_train, target=self.spec.target, drop_cols=(timestamp_col, group_col)
        )
        eff_ts = timestamps if timestamps is not None else ts_auto
        eff_grp = np.asarray(groups) if groups is not None else grp_auto

        X_te, y_te, _, grp_te_auto = (
            _as_frame_and_target(X_test, y_test, target=self.spec.target, drop_cols=(timestamp_col, group_col))
            if X_test is not None
            else (None, None, None, None)
        )
        eff_grp_te = np.asarray(groups_test) if groups_test is not None else grp_te_auto

        self._resolved_task = _infer_task_kind(y_tr, self.spec.task)
        is_clf = "classification" in self._resolved_task

        if X_val is not None:
            X_va, y_va, _, _ = _as_frame_and_target(
                X_val, y_val, target=self.spec.target, drop_cols=(timestamp_col, group_col)
            )
            X_tr_fit, y_tr_fit = X_tr, y_tr
            grp_tr_fit = eff_grp
        elif y_tr is not None and len(y_tr) >= 15 and 0.0 < val_fraction < 0.5:
            # Create a leakage-safe internal validation split without touching X_test.
            n_rows = len(y_tr)
            if eff_ts is not None or self.spec.validation in ("walk_forward", "purged_walk_forward", "sliding_walk_forward", "panel_walk_forward"):
                cut = max(5, round(n_rows * (1.0 - val_fraction)))
                tr_idx = np.arange(0, max(1, cut - self.spec.purge_samples))
                va_idx = np.arange(cut, n_rows)
            elif eff_grp is not None and len(np.unique(eff_grp)) >= 3:
                splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=self.spec.seed)
                tr_idx, va_idx = next(splitter.split(X_tr, y_tr, groups=eff_grp))
            elif is_clf and np.min(np.unique(y_tr, return_counts=True)[1]) >= 2:
                splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=self.spec.seed)
                tr_idx, va_idx = next(splitter.split(X_tr, y_tr))
            else:
                splitter = ShuffleSplit(n_splits=1, test_size=val_fraction, random_state=self.spec.seed)
                tr_idx, va_idx = next(splitter.split(X_tr, y_tr))

            X_tr_fit = X_tr.iloc[tr_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[tr_idx]
            X_va = X_tr.iloc[va_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[va_idx]
            y_tr_fit = y_tr[tr_idx]
            y_va = y_tr[va_idx]
            grp_tr_fit = eff_grp[tr_idx] if eff_grp is not None else None
        else:
            X_tr_fit, y_tr_fit, X_va, y_va = X_tr, y_tr, None, None
            grp_tr_fit = eff_grp

        eff_cv = str(self.spec.validation)
        if eff_cv == "auto":
            if eff_ts is not None:
                eff_cv = "purged_walk_forward" if (self.spec.purge_samples > 0 or self.spec.embargo_samples > 0) else "walk_forward"
            elif eff_grp is not None:
                eff_cv = "group"
            elif is_clf:
                eff_cv = "stratified"
            else:
                eff_cv = "kfold"
        self._resolved_cv = eff_cv

        eff_non_temporal = (eff_ts is None) if non_temporal is None else non_temporal
        eff_indep_entities = (eff_grp is None) if independent_entities is None else independent_entities

        eff_require_complete = (
            self.config.thresholds.require_complete_coverage
            if require_complete_coverage is None
            else require_complete_coverage
        )

        decision = ValidationFirewall().inspect_workflow(
            X_train=X_tr_fit,
            y_train=y_tr_fit,
            X_test=X_te if X_te is not None else X_va,
            y_test=y_te if y_te is not None else y_va,
            pipeline=pipeline,
            timestamps=eff_ts,
            groups=grp_tr_fit,
            groups_test=eff_grp_te,
            cv_strategy=eff_cv,
            forecast_horizon=self.spec.forecast_horizon,
            require_complete_coverage=eff_require_complete,
            require_temporal_cv_for_timestamps=(eff_ts is not None),
            non_temporal=eff_non_temporal,
            independent_entities=eff_indep_entities,
            config=self.config,
        )

        if self.registry is not None and X_te is not None:
            reuse = self.registry.get_holdout_reuse_report(
                _compute_array_hash(X_te),
                warn_limit=self.config.thresholds.holdout_reuse_warn_limit,
                fail_limit=self.config.thresholds.holdout_reuse_fail_limit,
            )
            if reuse["status"] == "fail":
                decision.blocking_reasons.append(
                    f"Holdout dataset reused {reuse['reuse_count']} times (tuning_on_holdout={reuse['tuning_on_holdout_suspected']})."
                )
                decision.allowed = False
                decision.verdict = "BLOCK"
            elif reuse["status"] == "warn":
                decision.warnings.append(f"Holdout dataset has been evaluated {reuse['reuse_count']} times.")

        if self.spec.policy == "strict" and not decision.allowed:
            raise RuntimeError(
                f"TrainGuard pre-training gate blocked session ({decision.verdict}): "
                f"{'; '.join(decision.blocking_reasons)}"
            )

        feat_cols = [str(c) for c in X_tr_fit.columns] if isinstance(X_tr_fit, pd.DataFrame) else [f"f_{i}" for i in range(np.asarray(X_tr_fit).shape[1])]
        num_cols = (
            [str(c) for c in X_tr_fit.select_dtypes(include=[np.number, "bool"]).columns]
            if isinstance(X_tr_fit, pd.DataFrame)
            else list(feat_cols)
        )
        cat_cols = [c for c in feat_cols if c not in num_cols]
        schema_hash = hashlib.sha256(json.dumps({"features": feat_cols, "numeric": num_cols, "categorical": cat_cols}, sort_keys=True).encode("utf-8")).hexdigest()

        self._fingerprint = DatasetFingerprint(
            train_hash=_compute_array_hash(X_tr_fit),
            val_hash=_compute_array_hash(X_va) if X_va is not None else None,
            test_hash=_compute_array_hash(X_te) if X_te is not None else None,
            feature_schema_hash=schema_hash,
            train_rows=len(X_tr_fit),
            val_rows=len(X_va) if X_va is not None else 0,
            test_rows=len(X_te) if X_te is not None else 0,
            feature_count=len(feat_cols),
            feature_columns=feat_cols,
            numeric_columns=num_cols,
            categorical_columns=cat_cols,
        )
        self._X_train = X_tr_fit
        self._y_train = y_tr_fit
        self._X_val = X_va
        self._y_val = y_va
        self._X_test = X_te
        self._y_test = y_te
        self._groups_eval = eff_grp_te
        self._timestamps = eff_ts
        self._firewall_decision = decision
        self._prepared = True
        return decision

    def fit(
        self,
        model: Any,
        *,
        adapter: TrainerAdapter | None = None,
        monitor: TrainingMonitor | None = None,
        **fit_kwargs: Any,
    ) -> TrainingSession:
        """Train `model` through a framework-native adapter with live TrainingMonitor instrumentation."""
        if not self._prepared:
            raise RuntimeError("Call `session.prepare(...)` before `session.fit(model)`.")

        eff_adapter = adapter or resolve_trainer_adapter(model)
        eff_monitor = monitor or TrainingMonitor(framework=eff_adapter.framework_name)

        with eff_monitor:
            trained = eff_adapter.fit(
                model,
                self._X_train,
                self._y_train,
                X_val=self._X_val,
                y_val=self._y_val,
                monitor=eff_monitor,
                task_type=self._resolved_task,
                seed=self.spec.seed,
                **fit_kwargs,
            )

        self._model = trained
        self._adapter = eff_adapter
        self._history = eff_monitor.to_history()
        art_info = eff_adapter.extract_artifact_info(trained)
        self._artifact_manifest = ModelArtifactManifest(
            framework=eff_adapter.framework_name,
            estimator_class=art_info["estimator_class"],
            model_sha256=art_info.get("model_sha256"),
            parameter_count=art_info.get("parameter_count"),
            trainable_parameter_count=art_info.get("trainable_parameter_count"),
        )
        self._training_config = TrainingConfig(
            framework=eff_adapter.framework_name,
            adapter=type(eff_adapter).__name__,
            estimator_class=art_info["estimator_class"],
            task_type=self._resolved_task,
            metric_name=self.spec.metric,
            cv_strategy=self._resolved_cv,
            policy=self.spec.policy,
            seed=self.spec.seed,
            hyperparameters=eff_adapter.extract_hyperparameters(trained),
            fit_kwargs={k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v)) for k, v in fit_kwargs.items()},
        )
        self._fitted = True
        return self

    def evaluate(
        self,
        *,
        replication_data: tuple[Any, Any] | None = None,
        transfer_data: tuple[Any, Any] | None = None,
        verifier: ModelLearningVerifier | None = None,
        run_placebo: bool = False,
        run_reproducibility: bool = True,
        mlflow_client: Any = None,
        wandb_run: Any = None,
    ) -> ModelTrainingReport:
        """Run the 10-check Model Learning Verification Engine and log immutable provenance."""
        if not self._fitted or self._model is None or self._adapter is None:
            raise RuntimeError("Call `session.fit(model)` before `session.evaluate()`.")
        if self._y_train is None:
            raise RuntimeError("Supervised evaluation requires `y_train`.")
        if (
            self._firewall_decision is None
            or self._fingerprint is None
            or self._history is None
            or self._artifact_manifest is None
            or self._training_config is None
        ):
            raise RuntimeError("TrainingSession internal state incomplete; call prepare() and fit() first.")

        eff_verifier = verifier or ModelLearningVerifier()
        ver_report = eff_verifier.verify(
            model=self._model,
            adapter=self._adapter,
            X_train=self._X_train,
            y_train=self._y_train,
            X_val=self._X_val,
            y_val=self._y_val,
            X_test=self._X_test,
            y_test=self._y_test,
            groups_eval=self._groups_eval,
            replication_data=replication_data,
            transfer_data=transfer_data,
            task_type=self._resolved_task,
            metric=self.spec.metric,
            run_placebo=run_placebo,
            run_reproducibility=run_reproducibility,
            seed=self.spec.seed,
        )

        is_clf = "classification" in self._resolved_task
        eval_metrics: dict[str, float] = {}
        tr_pred = self._adapter.predict(self._model, self._X_train)
        tr_prob = self._adapter.predict_proba(self._model, self._X_train) if is_clf else None
        m_name, tr_score, _ = _compute_score(self._y_train, tr_pred, tr_prob, is_clf=is_clf, metric=self.spec.metric)
        eval_metrics[f"train_{m_name}"] = round(tr_score, 5)
        if self._X_val is not None and self._y_val is not None:
            va_pred = self._adapter.predict(self._model, self._X_val)
            va_prob = self._adapter.predict_proba(self._model, self._X_val) if is_clf else None
            _, va_score, _ = _compute_score(self._y_val, va_pred, va_prob, is_clf=is_clf, metric=m_name)
            eval_metrics[f"val_{m_name}"] = round(va_score, 5)
        if self._X_test is not None and self._y_test is not None:
            te_pred = self._adapter.predict(self._model, self._X_test)
            te_prob = self._adapter.predict_proba(self._model, self._X_test) if is_clf else None
            _, te_score, _ = _compute_score(self._y_test, te_pred, te_prob, is_clf=is_clf, metric=m_name)
            eval_metrics[f"test_{m_name}"] = round(te_score, 5)

        if self._history.nan_or_inf_detected or ver_report.verdict == "FAIL" or not self._firewall_decision.allowed:
            overall: Any = "FAIL"
        elif ver_report.verdict == "WARN" or self._firewall_decision.verdict == "WARN" or self._history.alerts:
            overall = "WARN"
        else:
            overall = "PASS"

        recs: list[str] = [a.recommendation for a in self._history.alerts]
        for chk in ver_report.checks:
            if chk.verdict in ("FAIL", "WARN"):
                recs.append(f"[{chk.check_id}] {chk.reason}")

        lims: list[str] = []
        if ver_report.not_evaluated_checks:
            lims.append(f"Checks not evaluated: {', '.join(ver_report.not_evaluated_checks)}")

        exp_id: str | None = None
        if self.registry is not None:
            lr_dict = self._firewall_decision.leakage_report.model_dump(mode="json")
            rec = ExperimentRecord(
                name=f"trainguard-{self.spec.domain}-{self._artifact_manifest.framework}",
                dataset_id=f"ds-{self._fingerprint.train_hash[:10]}",
                dataset_hash=self._fingerprint.train_hash,
                raw_dataset_hash=self._fingerprint.train_hash,
                feature_schema_hash=self._fingerprint.feature_schema_hash,
                holdout_dataset_hash=self._fingerprint.test_hash,
                holdout_metric_value=eval_metrics.get(f"test_{m_name}"),
                domain=self.spec.domain,
                task_type=self._resolved_task,
                target_column=self.spec.target,
                cv_strategy=self._resolved_cv,
                evaluation_method="trainguard_session",
                metric_name=m_name,
                seed=self.spec.seed,
                estimator_name=self._artifact_manifest.estimator_class,
                estimator_factory_id=type(self._model).__name__,
                hyperparameters=self._training_config.hyperparameters,
                split_manifest={
                    "train_rows": self._fingerprint.train_rows,
                    "val_rows": self._fingerprint.val_rows,
                    "test_rows": self._fingerprint.test_rows,
                },
                model_artifact_uri=self._artifact_manifest.artifact_path,
                model_artifact_sha256=self._artifact_manifest.model_sha256,
                model_artifact_ref=self._artifact_manifest.artifact_path,
                leakage_status=lr_dict.get("overall_assessment", "NOT_EVALUATED"),
                leakage_passed=not bool(lr_dict.get("has_failures", False)),
                transfer_verdict=ver_report.verdict,
                metrics=eval_metrics,
                config_payload=self._training_config.model_dump(mode="json"),
            )
            exp_id = self.registry.log_experiment(rec)

        if mlflow_client is not None:
            if hasattr(mlflow_client, "log_params"):
                mlflow_client.log_params({"framework": self._artifact_manifest.framework, "task": self._resolved_task, "policy": self.spec.policy})
            if hasattr(mlflow_client, "log_metrics") and eval_metrics:
                mlflow_client.log_metrics(eval_metrics)
        if wandb_run is not None and hasattr(wandb_run, "log"):
            wandb_run.log({f"trainguard/{k}": v for k, v in eval_metrics.items()})

        summary = (
            f"TrainGuard {overall} | {self._artifact_manifest.framework}:{type(self._model).__name__} | "
            f"Metrics={eval_metrics} | {ver_report.summary}"
        )
        report = ModelTrainingReport(
            session_id=self.session_id,
            experiment_id=exp_id,
            task_spec=self.spec,
            training_config=self._training_config,
            dataset_fingerprint=self._fingerprint,
            pre_training_allowed=self._firewall_decision.allowed,
            pre_training_verdict=self._firewall_decision.verdict,
            pre_training_reasons=list(self._firewall_decision.blocking_reasons) + list(self._firewall_decision.warnings),
            leakage_report=self._firewall_decision.leakage_report.model_dump(mode="json"),
            training_history=self._history,
            artifact_manifest=self._artifact_manifest,
            evaluation_metrics=eval_metrics,
            verification=ver_report,
            limitations=lims,
            recommendations=recs,
            overall_verdict=overall,
            summary=summary,
        )
        self._last_report = report
        return report

    def export_evidence(
        self,
        output_dir: str | Path,
        *,
        private_pem: bytes | None = None,
        signer_id: str = "",
    ) -> Path:
        """Export a portable, checksummed, optionally Ed25519-signed Model Evidence Bundle."""
        if self._last_report is None:
            raise RuntimeError("Call `session.evaluate()` before `session.export_evidence()`.")
        from veripattern.evidence.bundle import export_model_evidence_bundle

        return export_model_evidence_bundle(
            self._last_report,
            output_dir,
            private_pem=private_pem,
            signer_id=signer_id,
        )

    def verify(self, **kwargs: Any) -> ModelTrainingReport:
        """Convenience alias for `evaluate(...)` matching the TrainGuard lifecycle spec."""
        return self.evaluate(**kwargs)

    def export(self, output_dir: str | Path, **kwargs: Any) -> Path:
        """Convenience alias for `export_evidence(...)` matching the TrainGuard lifecycle spec."""
        return self.export_evidence(output_dir, **kwargs)


def train(
    model: Any,
    data: Any,
    y: Any | None = None,
    *,
    target: str | None = None,
    test_data: Any | None = None,
    y_test: Any | None = None,
    val_data: Any | None = None,
    y_val: Any | None = None,
    task: TaskType = "auto",
    validation: ValidationStrategy = "auto",
    policy: PolicyMode = "strict",
    domain: str = "general",
    metric: str = "auto",
    groups: Any | None = None,
    groups_test: Any | None = None,
    timestamps: Any | None = None,
    timestamp: str | None = None,
    group_col: str | None = None,
    forecast_horizon: int | None = None,
    purge_samples: int = 0,
    embargo_samples: int = 0,
    registry: ExperimentRegistry | str | Path | None = None,
    evidence_dir: str | Path | None = None,
    replication_data: tuple[Any, Any] | None = None,
    transfer_data: tuple[Any, Any] | None = None,
    run_placebo: bool = False,
    seed: int = 42,
    **fit_kwargs: Any,
) -> ModelTrainingReport:
    """
    Universal VeriPattern training entrypoint: audits data & splits, trains `model` via its
    framework-native adapter, runs the 10-check verification engine, and optionally exports evidence.
    """
    from veripattern.analyze import _load_input_table, _to_frame

    train_in = _to_frame(_load_input_table(data)) if isinstance(data, (str, Path)) else data
    test_in = _to_frame(_load_input_table(test_data)) if isinstance(test_data, (str, Path)) else test_data
    val_in = _to_frame(_load_input_table(val_data)) if isinstance(val_data, (str, Path)) else val_data

    session = TrainingSession(
        task=task,
        target=target,
        validation=validation,
        policy=policy,
        domain=domain,
        metric=metric,
        forecast_horizon=forecast_horizon,
        purge_samples=purge_samples,
        embargo_samples=embargo_samples,
        registry=registry,
        seed=seed,
    )
    session.prepare(
        train_in,
        y,
        X_val=val_in,
        y_val=y_val,
        X_test=test_in,
        y_test=y_test,
        groups=groups,
        groups_test=groups_test,
        timestamps=timestamps,
        timestamp_col=timestamp,
        group_col=group_col,
    )
    session.fit(model, **fit_kwargs)
    report = session.evaluate(
        replication_data=replication_data,
        transfer_data=transfer_data,
        run_placebo=run_placebo,
    )
    if evidence_dir is not None:
        session.export_evidence(evidence_dir)
    return report
