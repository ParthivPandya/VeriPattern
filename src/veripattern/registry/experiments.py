"""SQLite-backed Experiment Provenance, Dataset-to-Pattern-to-Model Lineage, and Deterministic Replay."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import platform
import sqlite3
import subprocess  # nosec B404
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(UTC)


def capture_runtime_environment() -> dict[str, str]:
    """Capture installed library versions for reproducible experiment provenance."""
    pkgs = (
        "veripattern",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "pydantic",
        "joblib",
        "xgboost",
        "lightgbm",
        "catboost",
        "torch",
        "lightning",
        "transformers",
        "peft",
        "trl",
        "tensorflow",
        "optuna",
        "mlflow",
        "wandb",
    )
    out: dict[str, str] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


_PROVENANCE_CACHE: dict[str, Any] | None = None


def capture_manifest_provenance(*, refresh: bool = False) -> dict[str, Any]:
    """
    Capture concrete execution provenance: version, git commit, dirty working tree status,
    source tree SHA-256, installed distribution metadata, and the observed environment.
    """
    global _PROVENANCE_CACHE
    if _PROVENANCE_CACHE is not None and not refresh:
        return dict(_PROVENANCE_CACHE)

    from veripattern._version import __version__

    pkg_root = Path(__file__).resolve().parents[1]
    src_hasher = hashlib.sha256()
    for py_path in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(pkg_root).as_posix()
        src_hasher.update(rel.encode("utf-8"))
        src_hasher.update(py_path.read_bytes())
    source_tree_hash = src_hasher.hexdigest()

    repo_root = pkg_root.parent.parent
    git_commit: str | None = None
    dirty_tree: bool | None = None
    if (repo_root / ".git").exists():
        try:
            c_res = subprocess.run(  # nosec B603 B607
                ["git", "rev-parse", "HEAD"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if c_res.returncode == 0:
                git_commit = c_res.stdout.strip() or None
            d_res = subprocess.run(  # nosec B603 B607
                ["git", "status", "--porcelain"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if d_res.returncode == 0:
                dirty_tree = bool(d_res.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass

    installed_record_sha256: str | None = None
    try:
        dist = importlib.metadata.distribution("veripattern")
        rec_text = dist.read_text("RECORD")
        if rec_text:
            installed_record_sha256 = hashlib.sha256(rec_text.encode("utf-8")).hexdigest()
    except importlib.metadata.PackageNotFoundError:
        pass

    runtime_pkgs = capture_runtime_environment()
    runtime_environment_sha256 = hashlib.sha256(
        json.dumps(runtime_pkgs, sort_keys=True).encode("utf-8")
    ).hexdigest()

    prov = {
        "product_version": __version__,
        "git_commit": git_commit,
        "dirty_working_tree": dirty_tree,
        "source_tree_hash": source_tree_hash,
        "wheel_sha256": None,
        "dependency_lock_hash": None,
        "installed_record_sha256": installed_record_sha256,
        "runtime_environment_sha256": runtime_environment_sha256,
    }
    _PROVENANCE_CACHE = dict(prov)
    return prov


def compute_code_fingerprint(obj: Any = None) -> str:
    """Compute SHA-256 fingerprint of caller callable/file or VeriPattern version + full source tree digest."""
    h = hashlib.sha256()
    if obj is not None:
        try:
            src = inspect.getsource(obj)
            h.update(src.encode("utf-8"))
            return h.hexdigest()
        except (OSError, TypeError):
            h.update(repr(obj).encode("utf-8"))
            return h.hexdigest()
    prov = capture_manifest_provenance()
    h.update(f"veripattern=={prov['product_version']}:{prov['source_tree_hash']}".encode())
    return h.hexdigest()


def _builtin_sklearn_factory(cls: type[Any]) -> Callable[..., Any]:
    def _build(**kwargs: Any) -> Any:
        sig = inspect.signature(cls.__init__)
        valid = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return cls(**valid)

    return _build


_ESTIMATOR_FACTORIES: dict[str, Callable[..., Any]] = {}


def _ensure_default_factories() -> None:
    if _ESTIMATOR_FACTORIES:
        return
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    for cls in (
        LogisticRegression,
        Ridge,
        RandomForestClassifier,
        RandomForestRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        DecisionTreeClassifier,
        DecisionTreeRegressor,
    ):
        _ESTIMATOR_FACTORIES[cls.__name__] = _builtin_sklearn_factory(cls)


def register_estimator_factory(factory_id: str, factory: Callable[..., Any]) -> None:
    """Register a named factory callable for safe, deterministic estimator reconstruction during replay."""
    _ensure_default_factories()
    _ESTIMATOR_FACTORIES[str(factory_id)] = factory


def reconstruct_estimator(factory_id: str | None, hyperparameters: dict[str, Any] | None = None) -> Any | None:
    """Safely reconstruct an estimator from a registered factory ID and typed hyperparameters (no pickle)."""
    if not factory_id:
        return None
    _ensure_default_factories()
    fn = _ESTIMATOR_FACTORIES.get(str(factory_id))
    if fn is None:
        return None
    return fn(**(hyperparameters or {}))


def serialize_typed_params(obj: Any, *, deep: bool = False) -> dict[str, Any]:
    """Extract JSON-safe typed hyperparameters without stringifying primitive ints/floats/bools."""
    if obj is None or not hasattr(obj, "get_params"):
        return {}
    try:
        raw = obj.get_params(deep=deep)
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, (bool, int, float, str, type(None))):
            out[str(k)] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str, type(None))) for x in v):
            out[str(k)] = list(v)
        elif isinstance(v, dict) and all(isinstance(dk, str) and isinstance(dv, (bool, int, float, str, type(None))) for dk, dv in v.items()):
            out[str(k)] = dict(v)
        elif hasattr(v, "get_params"):
            out[str(k)] = f"{type(v).__module__}.{type(v).__qualname__}"
        else:
            out[str(k)] = repr(v)
    return out


class ExperimentRecord(BaseModel):
    """Append-only immutable experiment record with full provenance manifest separating Models from Verified Patterns."""

    experiment_id: str = Field(default_factory=lambda: f"VP-EXP-{uuid4().hex[:12].upper()}")
    record_version: int = 1
    supersedes_experiment_id: str | None = None
    name: str = "veripattern-experiment"
    created_at: datetime = Field(default_factory=_utc_now)
    dataset_id: str
    dataset_hash: str
    raw_dataset_hash: str | None = None
    feature_schema_hash: str | None = None
    replication_dataset_hash: str | None = None
    holdout_dataset_hash: str | None = None
    holdout_metric_value: float | None = None
    domain: str = "general"
    modality: str = "tabular"
    task_type: str = "classification"
    target_column: str | None = None
    timestamp_column: str | None = None
    cv_strategy: str = "auto"
    evaluation_method: str = "auto"
    metric_name: str = "auto"
    seed: int = 42
    estimator_name: str | None = None
    estimator_factory_id: str | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    nested_pipeline_params: dict[str, Any] = Field(default_factory=dict)
    preprocessing_configuration: dict[str, Any] = Field(default_factory=dict)
    split_manifest: dict[str, Any] = Field(default_factory=dict)
    fold_metrics: list[dict[str, Any]] = Field(default_factory=list)
    package_versions: dict[str, str] = Field(default_factory=capture_runtime_environment)
    product_version: str = Field(default_factory=lambda: capture_manifest_provenance()["product_version"])
    git_commit: str | None = Field(default_factory=lambda: capture_manifest_provenance()["git_commit"])
    dirty_working_tree: bool | None = Field(default_factory=lambda: capture_manifest_provenance()["dirty_working_tree"])
    source_tree_hash: str = Field(default_factory=lambda: capture_manifest_provenance()["source_tree_hash"])
    wheel_sha256: str | None = Field(default_factory=lambda: capture_manifest_provenance()["wheel_sha256"])
    dependency_lock_hash: str | None = Field(default_factory=lambda: capture_manifest_provenance()["dependency_lock_hash"])
    installed_record_sha256: str | None = Field(default_factory=lambda: capture_manifest_provenance()["installed_record_sha256"])
    runtime_environment_sha256: str | None = Field(default_factory=lambda: capture_manifest_provenance()["runtime_environment_sha256"])
    python_version: str = Field(default_factory=lambda: sys.version.split()[0])
    platform_info: str = Field(default_factory=platform.platform)
    code_sha256: str = Field(default_factory=compute_code_fingerprint)
    discovered_pattern_ids: list[str] = Field(default_factory=list)
    verified_pattern_ids: list[str] = Field(default_factory=list)
    model_artifact_uri: str | None = None
    model_artifact_sha256: str | None = None
    model_artifact_ref: str | None = None  # Kept strictly separate from Verified Pattern IDs and estimator names
    leakage_status: Literal["NOT_EVALUATED", "NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"] = "NOT_EVALUATED"
    leakage_passed: bool | None = None
    transfer_verdict: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    evidence_status: Literal["fresh", "stale", "revalidation_required"] = "fresh"
    stale_reasons: list[str] = Field(default_factory=list)
    parent_experiment_id: str | None = None
    config_payload: dict[str, Any] = Field(default_factory=dict)


class ExperimentRegistry:
    """Thread-safe local-first SQLite registry for experiment provenance, lineage, and replay."""

    def __init__(self, db_path: str | Path = "veripattern_experiments.db") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._initialize()

    def _initialize(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vp_experiments (
                    experiment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    holdout_dataset_hash TEXT,
                    evidence_status TEXT NOT NULL,
                    parent_experiment_id TEXT,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(vp_experiments);").fetchall()}
            if "holdout_dataset_hash" not in cols:
                self._conn.execute("ALTER TABLE vp_experiments ADD COLUMN holdout_dataset_hash TEXT;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vp_experiment_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vp_experiment_status (
                    experiment_id TEXT PRIMARY KEY,
                    evidence_status TEXT NOT NULL,
                    stale_reasons_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vp_exp_domain ON vp_experiments(domain, created_at DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vp_exp_holdout ON vp_experiments(holdout_dataset_hash, created_at DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vp_exp_events ON vp_experiment_events(experiment_id, event_id ASC);"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _record_event(self, experiment_id: str, event_type: str, details: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO vp_experiment_events (experiment_id, event_type, details_json, created_at) VALUES (?, ?, ?, ?);",
            (experiment_id, event_type, json.dumps(details, default=str), _utc_now().isoformat()),
        )

    def get_events(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, event_type, details_json, created_at FROM vp_experiment_events WHERE experiment_id = ? ORDER BY event_id ASC;",
                (experiment_id,),
            ).fetchall()
        return [
            {"event_id": r[0], "event_type": r[1], "details": json.loads(r[2]), "created_at": r[3]}
            for r in rows
        ]

    def log_experiment(self, record: ExperimentRecord) -> str:
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM vp_experiments WHERE experiment_id = ?;",
                (record.experiment_id,),
            ).fetchone()
            if exists is not None:
                raise ValueError(
                    f"Experiment '{record.experiment_id}' already exists; ExperimentRegistry is append-only immutable. "
                    "Use create_revision(...) or a new experiment_id."
                )
            self._conn.execute(
                """
                INSERT INTO vp_experiments (
                    experiment_id, name, domain, dataset_hash, holdout_dataset_hash, evidence_status, parent_experiment_id, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.experiment_id,
                    record.name,
                    record.domain,
                    record.dataset_hash,
                    record.holdout_dataset_hash,
                    record.evidence_status,
                    record.parent_experiment_id,
                    record.created_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
            self._record_event(
                record.experiment_id,
                "created",
                {"record_version": record.record_version, "supersedes": record.supersedes_experiment_id},
            )
        return record.experiment_id

    def create_revision(
        self,
        experiment_id: str,
        *,
        updates: dict[str, Any],
        reason: str = "correction",
    ) -> str:
        """Create a new immutable linked revision of an existing experiment without altering the prior record."""
        prev = self.get_immutable_snapshot(experiment_id)
        if prev is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        merged = prev.model_copy(
            update={
                **updates,
                "experiment_id": f"VP-EXP-{uuid4().hex[:12].upper()}",
                "record_version": prev.record_version + 1,
                "supersedes_experiment_id": prev.experiment_id,
                "parent_experiment_id": prev.experiment_id,
                "created_at": _utc_now(),
            }
        )
        new_id = self.log_experiment(merged)
        with self._lock, self._conn:
            self._record_event(prev.experiment_id, "superseded_by_revision", {"new_experiment_id": new_id, "reason": reason})
        return new_id

    def get_immutable_snapshot(self, experiment_id: str) -> ExperimentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM vp_experiments WHERE experiment_id = ?;",
                (experiment_id,),
            ).fetchone()
        return ExperimentRecord.model_validate_json(row[0]) if row else None

    def get_experiment(self, experiment_id: str) -> ExperimentRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT e.payload_json, s.evidence_status, s.stale_reasons_json
                FROM vp_experiments e
                LEFT JOIN vp_experiment_status s ON e.experiment_id = s.experiment_id
                WHERE e.experiment_id = ?;
                """,
                (experiment_id,),
            ).fetchone()
        if not row:
            return None
        rec = ExperimentRecord.model_validate_json(row[0])
        if row[1] is not None:
            rec = rec.model_copy(update={"evidence_status": row[1], "stale_reasons": json.loads(row[2] or "[]")})
        return rec

    def list_experiments(
        self,
        *,
        domain: str | None = None,
        only_stale: bool = False,
        limit: int = 100,
    ) -> list[ExperimentRecord]:
        sql = (
            "SELECT e.payload_json, s.evidence_status, s.stale_reasons_json "
            "FROM vp_experiments e LEFT JOIN vp_experiment_status s ON e.experiment_id = s.experiment_id "
            "WHERE (? IS NULL OR e.domain = ?) "
            "AND (? = 0 OR COALESCE(s.evidence_status, e.evidence_status) != 'fresh') "
            "ORDER BY e.created_at DESC LIMIT ?;"
        )
        with self._lock:
            rows = self._conn.execute(sql, (domain, domain, int(only_stale), limit)).fetchall()
        out: list[ExperimentRecord] = []
        for r in rows:
            rec = ExperimentRecord.model_validate_json(r[0])
            if r[1] is not None:
                rec = rec.model_copy(update={"evidence_status": r[1], "stale_reasons": json.loads(r[2] or "[]")})
            out.append(rec)
        return out

    def detect_stale_evidence(
        self,
        experiment_id: str,
        *,
        current_dataset_hash: str | None = None,
        drift_detected: bool = False,
        new_code_sha256: str | None = None,
    ) -> list[str]:
        """Flag stale or invalid prior experiment evidence without overwriting the original immutable snapshot."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")

        reasons: list[str] = list(rec.stale_reasons)
        if current_dataset_hash and current_dataset_hash != rec.dataset_hash:
            reason = f"dataset_hash_changed:{rec.dataset_hash[:12]}->{current_dataset_hash[:12]}"
            if reason not in reasons:
                reasons.append(reason)
        if drift_detected and "data_or_outcome_drift_detected" not in reasons:
            reasons.append("data_or_outcome_drift_detected")
        if new_code_sha256 and new_code_sha256 != rec.code_sha256:
            reason = f"code_fingerprint_changed:{rec.code_sha256[:12]}->{new_code_sha256[:12]}"
            if reason not in reasons:
                reasons.append(reason)

        if reasons:
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO vp_experiment_status (experiment_id, evidence_status, stale_reasons_json, updated_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (experiment_id, "revalidation_required", json.dumps(reasons), _utc_now().isoformat()),
                )
                self._record_event(experiment_id, "stale_detected", {"reasons": reasons})
        return reasons

    def get_holdout_reuse_report(
        self,
        holdout_dataset_hash: str,
        *,
        warn_limit: int = 2,
        fail_limit: int = 5,
    ) -> dict[str, Any]:
        """Count how many logged experiments evaluated the same untouched holdout hash and detect tuning on holdout."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT experiment_id, name, created_at, payload_json FROM vp_experiments WHERE holdout_dataset_hash = ? ORDER BY created_at ASC;",
                (holdout_dataset_hash,),
            ).fetchall()
        records = [ExperimentRecord.model_validate_json(r[3]) for r in rows]
        count = len(records)
        metrics_seq = [r.holdout_metric_value for r in records if r.holdout_metric_value is not None]
        unique_configs = len({stable_config_hash(r.config_payload) for r in records}) if records else 0
        tuning_suspected = bool(
            count >= warn_limit
            and len(metrics_seq) >= 2
            and max(metrics_seq) > min(metrics_seq) + 1e-6
            and unique_configs >= 2
        )
        status = "fail" if count >= fail_limit else ("warn" if count >= warn_limit else "pass")
        return {
            "holdout_dataset_hash": holdout_dataset_hash,
            "reuse_count": count,
            "unique_configurations": unique_configs,
            "status": status,
            "tuning_on_holdout_suspected": tuning_suspected,
            "experiment_ids": [r.experiment_id for r in records],
            "holdout_metrics_history": metrics_seq,
        }

    def get_lineage(self, experiment_id: str) -> dict[str, Any]:
        """Return explicit Dataset -> Pattern -> Model -> Parent Replay lineage graph."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        with self._lock:
            children = self._conn.execute(
                "SELECT experiment_id FROM vp_experiments WHERE parent_experiment_id = ? ORDER BY created_at ASC;",
                (experiment_id,),
            ).fetchall()
        return {
            "experiment_id": rec.experiment_id,
            "parent_experiment_id": rec.parent_experiment_id,
            "child_replays": [r[0] for r in children],
            "dataset_lineage": {
                "dataset_id": rec.dataset_id,
                "dataset_hash": rec.dataset_hash,
                "replication_dataset_hash": rec.replication_dataset_hash,
            },
            "knowledge_artifacts": {
                "discovered_pattern_ids": rec.discovered_pattern_ids,
                "verified_pattern_ids": rec.verified_pattern_ids,
            },
            "model_artifact_uri": rec.model_artifact_uri,
            "model_artifact_sha256": rec.model_artifact_sha256,
            "model_artifact_ref": rec.model_artifact_ref,
            "estimator_name": rec.estimator_name,
            "estimator_factory_id": rec.estimator_factory_id,
            "evidence_status": rec.evidence_status,
            "stale_reasons": rec.stale_reasons,
            "environment": {
                "python_version": rec.python_version,
                "code_sha256": rec.code_sha256,
                "package_versions": rec.package_versions,
            },
        }

    def replay(
        self,
        experiment_id: str,
        data: Any,
        *,
        seed_override: int | None = None,
        estimator: Any = None,
        strict_data_match: bool = True,
    ) -> dict[str, Any]:
        """Exact replay of stored experiment with full saved configuration & schema/dataset verification."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        from veripattern.analyze import _load_input_table, _to_frame, analyze

        loaded_df = _to_frame(_load_input_table(data))
        cur_hash = compute_holdout_hash(loaded_df)
        expected_hash = rec.raw_dataset_hash or rec.dataset_hash
        if strict_data_match and rec.raw_dataset_hash and cur_hash != rec.raw_dataset_hash:
            raise ValueError(
                f"Exact replay blocked: supplied dataset hash '{cur_hash[:12]}' does not match original "
                f"'{expected_hash[:12]}'. Use re_evaluate(...) for new data or pass strict_data_match=False."
            )
        exact_data_ok = cur_hash == rec.raw_dataset_hash if rec.raw_dataset_hash else True

        cfg = dict(rec.config_payload)
        seed = seed_override if seed_override is not None else int(cfg.get("seed", rec.seed))
        orig_est_ref = cfg.get("estimator")
        incomplete_reasons: list[str] = []
        _builtin_specs = ("xgb", "xgboost", "lgb", "lgbm", "lightgbm", "rf", "random_forest", "torch", "pytorch")
        is_builtin_spec = isinstance(orig_est_ref, str) and orig_est_ref.lower().strip() in _builtin_specs
        reconstructed_est = None
        if estimator is None:
            reconstructed_est = reconstruct_estimator(
                rec.estimator_factory_id or (str(orig_est_ref) if orig_est_ref else None),
                rec.hyperparameters,
            )
        eff_est = estimator if estimator is not None else (reconstructed_est if reconstructed_est is not None else (orig_est_ref if is_builtin_spec else None))

        if rec.model_artifact_uri is not None and estimator is None:
            incomplete_reasons.append(
                f"Saved model artifact '{rec.model_artifact_uri}' requires caller-loaded artifact or artifact loader for exact reproduction."
            )
        if orig_est_ref is not None and eff_est is None:
            incomplete_reasons.append(
                f"Original estimator '{orig_est_ref}' could not be reconstructed (no registered estimator factory)."
            )

        if not exact_data_ok or incomplete_reasons:
            replay_status = "INCOMPLETE"
            exact_model_reproduced = False
        elif estimator is not None or reconstructed_est is not None or is_builtin_spec:
            replay_status = "EXACT_MODEL_REPLAY"
            exact_model_reproduced = True
        else:
            replay_status = "CONFIG_ONLY_RERUN"
            exact_model_reproduced = False
            incomplete_reasons.append("No saved model artifact or registered estimator factory; executed configuration-only rerun.")

        report = analyze(
            data,
            target=cfg.get("target") or rec.target_column,
            task=cfg.get("task", rec.task_type),
            strict_task=bool(cfg.get("strict_task", False)),
            timestamp=cfg.get("timestamp") or rec.timestamp_column,
            sort_timestamps=bool(cfg.get("sort_timestamps", False)),
            groups=cfg.get("groups"),
            validation=cfg.get("validation", rec.cv_strategy),
            forecast_horizon=cfg.get("forecast_horizon"),
            purge_samples=int(cfg.get("purge_samples", 0) or 0),
            embargo_samples=int(cfg.get("embargo_samples", 0) or 0),
            label_end_times=cfg.get("label_end_times"),
            horizon_unit=cfg.get("horizon_unit", "rows"),
            categorical_strategy=cfg.get("categorical_strategy", "auto"),
            metric=cfg.get("metric", rec.metric_name),
            domain=rec.domain,
            estimator=eff_est,
            discover=bool(cfg.get("discover", True)),
            adversarial_check=bool(cfg.get("adversarial_check", True)),
            non_temporal=bool(cfg.get("non_temporal", False)),
            independent_entities=bool(cfg.get("independent_entities", False)),
            registry=self,
            experiment_name=f"{rec.name} (replay)",
            parent_experiment_id=rec.experiment_id,
            n_splits=int(cfg.get("n_splits", 5)),
            seed=seed,
        )
        new_exp = self.get_experiment(report.experiment_id) if report.experiment_id else None
        metric_deltas: dict[str, float] = {}
        if new_exp is not None:
            for k, old_val in rec.metrics.items():
                if k in new_exp.metrics:
                    metric_deltas[k] = round(float(new_exp.metrics[k] - old_val), 6)
        with self._lock, self._conn:
            self._record_event(
                rec.experiment_id,
                "replayed",
                {
                    "replay_experiment_id": report.experiment_id,
                    "replay_status": replay_status,
                    "exact_data_match": exact_data_ok,
                    "exact_model_reproduced": exact_model_reproduced,
                },
            )
        return {
            "mode": "exact_replay" if exact_model_reproduced else "incomplete_or_config_replay",
            "replay_status": replay_status,
            "parent_experiment_id": rec.experiment_id,
            "replay_experiment_id": report.experiment_id,
            "exact_data_match": exact_data_ok,
            "exact_model_reproduced": exact_model_reproduced,
            "incomplete_reasons": incomplete_reasons,
            "exact_metric_match": bool(replay_status != "INCOMPLETE" and all(abs(v) < 1e-8 for v in metric_deltas.values())),
            "metric_deltas": metric_deltas,
            "report": report,
        }

    def re_evaluate(
        self,
        experiment_id: str,
        data: Any,
        *,
        estimator: Any = None,
        reason: str = "re_evaluation",
        **analyze_overrides: Any,
    ) -> dict[str, Any]:
        """Explicitly re-evaluate a logged experiment under modified data, estimator, or validation parameters."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        from veripattern.analyze import analyze

        cfg = dict(rec.config_payload)
        kwargs: dict[str, Any] = {
            "target": cfg.get("target") or rec.target_column,
            "task": cfg.get("task", rec.task_type),
            "timestamp": cfg.get("timestamp") or rec.timestamp_column,
            "groups": cfg.get("groups"),
            "validation": cfg.get("validation", rec.cv_strategy),
            "forecast_horizon": cfg.get("forecast_horizon"),
            "purge_samples": int(cfg.get("purge_samples", 0) or 0),
            "embargo_samples": int(cfg.get("embargo_samples", 0) or 0),
            "label_end_times": cfg.get("label_end_times"),
            "horizon_unit": cfg.get("horizon_unit", "rows"),
            "categorical_strategy": cfg.get("categorical_strategy", "auto"),
            "metric": cfg.get("metric", rec.metric_name),
            "domain": rec.domain,
            "estimator": estimator if estimator is not None else cfg.get("estimator"),
            "discover": bool(cfg.get("discover", True)),
            "adversarial_check": bool(cfg.get("adversarial_check", True)),
            "non_temporal": bool(cfg.get("non_temporal", False)),
            "independent_entities": bool(cfg.get("independent_entities", False)),
            "n_splits": int(cfg.get("n_splits", 5)),
            "seed": int(cfg.get("seed", rec.seed)),
        }
        kwargs.update(analyze_overrides)
        report = analyze(
            data,
            registry=self,
            experiment_name=f"{rec.name} (re-evaluate)",
            parent_experiment_id=rec.experiment_id,
            **kwargs,
        )
        with self._lock, self._conn:
            self._record_event(
                rec.experiment_id,
                "re_evaluated",
                {"new_experiment_id": report.experiment_id, "reason": reason, "overrides": list(analyze_overrides.keys())},
            )
        return {
            "mode": "re_evaluate",
            "parent_experiment_id": rec.experiment_id,
            "new_experiment_id": report.experiment_id,
            "overrides_applied": sorted(analyze_overrides.keys()),
            "report": report,
        }


def stable_config_hash(config: dict[str, Any]) -> str:
    """Compute canonical hash over experiment configuration dictionary."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def compute_holdout_hash(df: Any) -> str:
    """Compute canonical SHA-256 fingerprint over a holdout feature DataFrame regardless of column order."""
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        return hashlib.sha256(repr(df).encode("utf-8")).hexdigest()
    cols = sorted(df.columns)
    ordered = df[cols]
    row_hashes = pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes()
    col_sig = "|".join(map(str, cols)).encode("utf-8")
    return hashlib.sha256(col_sig + b"::" + row_hashes).hexdigest()
