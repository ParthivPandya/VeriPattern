"""Append-only SQLite Model Evidence Registry indexing verified TrainGuard bundles & promotion gates."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

PromotionStage = Literal["candidate", "staging", "production", "archived"]


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


class ModelRegistryEntry(BaseModel):
    """Indexed record for an exported `model-evidence/` bundle."""

    model_id: str
    model_name: str
    model_version: str
    stage: PromotionStage = "candidate"
    bundle_path: str
    framework: str = "unknown"
    estimator_class: str = "unknown"
    model_sha256: str | None = None
    task_type: str = "unknown"
    metric_name: str = "unknown"
    primary_metric: float | None = None
    ece: float | None = None
    overall_verdict: str = "NOT_EVALUATED"
    leakage_has_failures: bool = False
    integrity_verified: bool = False
    signature_verified: bool = False
    experiment_id: str | None = None
    registered_at: str = Field(default_factory=_utc_iso)
    checks_summary: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelEvidenceRegistry:
    """
    Append-only SQLite registry indexing `model-evidence/` bundles, preserving immutable
    verification snapshots and enforcing `evaluate_model_gate()` before stage promotion.
    """

    def __init__(self, db_path: str | Path = "veripattern_models.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vp_model_evidence (
                    model_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'candidate',
                    bundle_path TEXT NOT NULL,
                    framework TEXT NOT NULL,
                    estimator_class TEXT NOT NULL,
                    model_sha256 TEXT,
                    task_type TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    primary_metric REAL,
                    ece REAL,
                    overall_verdict TEXT NOT NULL,
                    leakage_has_failures INTEGER NOT NULL,
                    integrity_verified INTEGER NOT NULL,
                    signature_verified INTEGER NOT NULL,
                    experiment_id TEXT,
                    registered_at TEXT NOT NULL,
                    checks_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS vp_model_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> ModelRegistryEntry:
        return ModelRegistryEntry(
            model_id=row["model_id"],
            model_name=row["model_name"],
            model_version=row["model_version"],
            stage=row["stage"],
            bundle_path=row["bundle_path"],
            framework=row["framework"],
            estimator_class=row["estimator_class"],
            model_sha256=row["model_sha256"],
            task_type=row["task_type"],
            metric_name=row["metric_name"],
            primary_metric=row["primary_metric"],
            ece=row["ece"],
            overall_verdict=row["overall_verdict"],
            leakage_has_failures=bool(row["leakage_has_failures"]),
            integrity_verified=bool(row["integrity_verified"]),
            signature_verified=bool(row["signature_verified"]),
            experiment_id=row["experiment_id"],
            registered_at=row["registered_at"],
            checks_summary=json.loads(row["checks_json"]),
            metadata=json.loads(row["metadata_json"]),
        )

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def register_bundle(
        self,
        evidence_dir: str | Path,
        *,
        model_name: str,
        model_version: str = "1.0.0",
        trusted_keys: Any | None = None,
        public_pem: bytes | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelRegistryEntry:
        """Verify and register an exported `model-evidence/` directory into the registry."""
        from veripattern.evidence.bundle import verify_evidence_bundle

        root = Path(evidence_dir).resolve()
        ver = verify_evidence_bundle(root, trusted_keys=trusted_keys, public_pem=public_pem)
        art = self._read_json(root / "model-artifact-manifest.json")
        cfg = self._read_json(root / "training-config.json")
        ev_m = self._read_json(root / "evaluation-metrics.json")
        cal = self._read_json(root / "calibration-report.json")
        leak = self._read_json(root / "leakage-report.json")
        card = self._read_json(root / "model-card.json")
        lin = self._read_json(root / "experiment-lineage.json")

        metrics = ev_m.get("metrics", {}) or {}
        metric_name = str(cfg.get("metric_name", "unknown"))
        primary_metric: float | None = None
        for key in (metric_name, f"test_{metric_name}", "test_score", "cv_score"):
            if key in metrics and isinstance(metrics[key], (int, float)):
                primary_metric = float(metrics[key])
                break
        if primary_metric is None:
            for val in metrics.values():
                if isinstance(val, (int, float)):
                    primary_metric = float(val)
                    break

        checks_summary = {
            str(c.get("check_id")): str(c.get("verdict", "NOT_EVALUATED"))
            for c in ev_m.get("checks", [])
            if isinstance(c, dict)
        }
        entry = ModelRegistryEntry(
            model_id=f"VP-MOD-{uuid4().hex[:12].upper()}",
            model_name=model_name,
            model_version=model_version,
            stage="candidate",
            bundle_path=str(root),
            framework=str(art.get("framework") or cfg.get("framework") or "unknown"),
            estimator_class=str(art.get("estimator_class") or cfg.get("estimator_class") or "unknown"),
            model_sha256=art.get("model_sha256"),
            task_type=str(cfg.get("task_type") or "unknown"),
            metric_name=metric_name,
            primary_metric=primary_metric,
            ece=float(cal["ece"]) if cal.get("ece") is not None else None,
            overall_verdict=str(card.get("overall_verdict") or ev_m.get("verdict") or "NOT_EVALUATED"),
            leakage_has_failures=bool(leak.get("has_failures")),
            integrity_verified=bool(ver.integrity_verified),
            signature_verified=bool(ver.signature_verified),
            experiment_id=lin.get("experiment_id"),
            checks_summary=checks_summary,
            metadata=dict(metadata or {}),
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vp_model_evidence (
                    model_id, model_name, model_version, stage, bundle_path, framework,
                    estimator_class, model_sha256, task_type, metric_name, primary_metric,
                    ece, overall_verdict, leakage_has_failures, integrity_verified,
                    signature_verified, experiment_id, registered_at, checks_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.model_id,
                    entry.model_name,
                    entry.model_version,
                    entry.stage,
                    entry.bundle_path,
                    entry.framework,
                    entry.estimator_class,
                    entry.model_sha256,
                    entry.task_type,
                    entry.metric_name,
                    entry.primary_metric,
                    entry.ece,
                    entry.overall_verdict,
                    int(entry.leakage_has_failures),
                    int(entry.integrity_verified),
                    int(entry.signature_verified),
                    entry.experiment_id,
                    entry.registered_at,
                    json.dumps(entry.checks_summary, sort_keys=True),
                    json.dumps(entry.metadata, sort_keys=True),
                ),
            )
            conn.execute(
                "INSERT INTO vp_model_events (model_id, event_type, details_json, created_at) VALUES (?, ?, ?, ?)",
                (entry.model_id, "REGISTERED", json.dumps({"bundle_path": entry.bundle_path}), _utc_iso()),
            )
        return entry

    def get(self, model_id: str) -> ModelRegistryEntry | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM vp_model_evidence WHERE model_id = ?", (model_id,)).fetchone()
            return self._row_to_entry(row) if row is not None else None

    def list_models(
        self,
        *,
        model_name: str | None = None,
        stage: PromotionStage | None = None,
    ) -> list[ModelRegistryEntry]:
        with self._lock, self._connect() as conn:
            if model_name is not None and stage is not None:
                rows = conn.execute(
                    "SELECT * FROM vp_model_evidence WHERE model_name = ? AND stage = ? ORDER BY registered_at DESC",
                    (model_name, stage),
                ).fetchall()
            elif model_name is not None:
                rows = conn.execute(
                    "SELECT * FROM vp_model_evidence WHERE model_name = ? ORDER BY registered_at DESC",
                    (model_name,),
                ).fetchall()
            elif stage is not None:
                rows = conn.execute(
                    "SELECT * FROM vp_model_evidence WHERE stage = ? ORDER BY registered_at DESC",
                    (stage,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM vp_model_evidence ORDER BY registered_at DESC"
                ).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def compare_models(self, model_ids: list[str]) -> list[dict[str, Any]]:
        """Compare registered models side-by-side on metrics, calibration, leakage, and integrity."""
        out: list[dict[str, Any]] = []
        for mid in model_ids:
            entry = self.get(mid)
            if entry is None:
                continue
            out.append(
                {
                    "model_id": entry.model_id,
                    "model_name": entry.model_name,
                    "model_version": entry.model_version,
                    "stage": entry.stage,
                    "framework": entry.framework,
                    "metric_name": entry.metric_name,
                    "primary_metric": entry.primary_metric,
                    "ece": entry.ece,
                    "overall_verdict": entry.overall_verdict,
                    "leakage_has_failures": entry.leakage_has_failures,
                    "integrity_verified": entry.integrity_verified,
                    "signature_verified": entry.signature_verified,
                    "model_sha256": entry.model_sha256,
                }
            )
        return out

    def verify_all(self, *, trusted_keys: Any | None = None, public_pem: bytes | None = None) -> dict[str, Any]:
        """Re-verify checksum integrity of every indexed model evidence bundle on disk."""
        from veripattern.evidence.bundle import verify_evidence_bundle

        results: dict[str, dict[str, Any]] = {}
        ok_count = 0
        for entry in self.list_models():
            res = verify_evidence_bundle(entry.bundle_path, trusted_keys=trusted_keys, public_pem=public_pem)
            results[entry.model_id] = {
                "complete": res.complete,
                "integrity_verified": res.integrity_verified,
                "signature_verified": res.signature_verified,
                "checksum_mismatches": res.checksum_mismatches,
            }
            if res.complete and res.integrity_verified:
                ok_count += 1
        return {"total": len(results), "verified": ok_count, "failed": len(results) - ok_count, "results": results}

    def promote(
        self,
        model_id: str,
        target_stage: PromotionStage,
        *,
        config: str | Path | None = None,
        trusted_keys: Any | None = None,
        public_pem: bytes | None = None,
        require_signature: bool | None = None,
        strict: bool = False,
    ) -> tuple[ModelRegistryEntry, dict[str, Any]]:
        """Promote a registered model to `staging` or `production` only if `evaluate_model_gate()` passes."""
        entry = self.get(model_id)
        if entry is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        gate_info: dict[str, Any] = {"allowed": True, "verdict": "PASS", "blocking_reasons": []}
        if target_stage in ("staging", "production"):
            from veripattern.trainguard.gate import evaluate_model_gate

            decision = evaluate_model_gate(
                entry.bundle_path,
                config=config,
                trusted_keys=trusted_keys,
                public_pem=public_pem,
                require_signature=require_signature,
                strict=strict,
            )
            gate_info = decision.model_dump(mode="json")
            if not decision.allowed:
                raise PermissionError(
                    f"Promotion of {model_id} to '{target_stage}' blocked by model gate: {'; '.join(decision.blocking_reasons)}"
                )

        with self._lock, self._connect() as conn:
            conn.execute("UPDATE vp_model_evidence SET stage = ? WHERE model_id = ?", (target_stage, model_id))
            conn.execute(
                "INSERT INTO vp_model_events (model_id, event_type, details_json, created_at) VALUES (?, ?, ?, ?)",
                (model_id, f"PROMOTED_TO_{target_stage.upper()}", json.dumps({"gate": gate_info}), _utc_iso()),
            )
        updated = self.get(model_id)
        if updated is None:
            raise RuntimeError(f"Model record disappeared after promotion: {model_id}")
        return updated, gate_info

    def get_events(self, model_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT event_type, details_json, created_at FROM vp_model_events WHERE model_id = ? ORDER BY event_id ASC",
                (model_id,),
            ).fetchall()
            return [
                {"event_type": r["event_type"], "details": json.loads(r["details_json"]), "created_at": r["created_at"]}
                for r in rows
            ]
