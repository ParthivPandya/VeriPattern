"""End-to-end verification covering roadmap milestones v0.9.1 through v1.0 readiness."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import veripattern
from veripattern.adapters.integrations import log_training_report_to_mlflow, log_training_report_to_wandb
from veripattern.benchmarks.research_programme import (
    run_openml_ucr_programme,
    run_scale_benchmark,
    validate_challenge_submission,
    validate_replication_submission,
)
from veripattern.core.migrations import check_schema_compatibility, migrate_evidence_envelope
from veripattern.evidence.schema import (
    build_universal_evidence_envelope,
    get_model_evidence_schema,
    get_universal_evidence_schema,
    validate_universal_evidence,
)
from veripattern.registry.model_registry import ModelEvidenceRegistry
from veripattern.trainguard import (
    LightGBMTrainerAdapter,
    SklearnTrainerAdapter,
    TrainingMonitor,
    TrainingSession,
    VeriPatternHFTrainCallback,
    VeriPatternLightningTrainCallback,
    XGBoostTrainerAdapter,
    resolve_trainer_adapter,
    suggest_temperature_scale,
    validate_trainer_adapter,
)

ROOT = Path(__file__).resolve().parent.parent


def _binary_dataset(seed: int = 42, n_tr: int = 120, n_te: int = 40):
    rng = np.random.default_rng(seed)
    X_tr = pd.DataFrame(rng.normal(size=(n_tr, 4)), columns=["f0", "f1", "f2", "f3"])
    y_tr = ((1.2 * X_tr["f0"] - 0.9 * X_tr["f1"] + rng.normal(0, 0.35, n_tr)) > 0).astype(int).to_numpy()
    X_te = pd.DataFrame(rng.normal(size=(n_te, 4)), columns=["f0", "f1", "f2", "f3"])
    y_te = ((1.2 * X_te["f0"] - 0.9 * X_te["f1"] + rng.normal(0, 0.35, n_te)) > 0).astype(int).to_numpy()
    return X_tr, y_tr, X_te, y_te


def test_p0_release_metadata_sync():
    ver = veripattern.__version__
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ts_pkg = json.loads((ROOT / "sdk" / "typescript" / "package.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    conda_meta = (ROOT / "conda" / "meta.yaml").read_text(encoding="utf-8")

    assert pyproject["project"]["version"] == ver
    assert ts_pkg["version"] == ver
    assert manifest["veripattern_version"] == ver
    assert f"## [{ver}]" in changelog
    assert f'set version = "{ver}"' in conda_meta


def test_p1_v010_adapter_contract_and_artifact_identity_sklearn_xgb_lgb():
    X_tr, y_tr, X_te, y_te = _binary_dataset(seed=11)

    lr = LogisticRegression(max_iter=200, random_state=11).fit(X_tr, y_tr)
    lr_check = validate_trainer_adapter(SklearnTrainerAdapter(), lr)
    assert lr_check["valid"], lr_check

    lr2 = LogisticRegression(max_iter=200, random_state=11).fit(X_tr.iloc[:80], y_tr[:80])
    assert lr_check["model_sha256"] != SklearnTrainerAdapter().extract_artifact_info(lr2)["model_sha256"]

    xgb = pytest.importorskip("xgboost")
    x_model = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=11, eval_metric="logloss", n_jobs=1)
    x_adapter = resolve_trainer_adapter(x_model)
    assert isinstance(x_adapter, XGBoostTrainerAdapter)
    x_sess = TrainingSession(task="binary_classification", validation="stratified", policy="standard", seed=11)
    x_sess.prepare(X_tr, y_tr, X_test=X_te, y_test=y_te)
    x_sess.fit(x_model)
    x_rep = x_sess.verify()
    assert validate_trainer_adapter(x_adapter, x_model)["valid"]
    assert x_rep.training_history.steps_recorded >= 1

    lgb = pytest.importorskip("lightgbm")
    l_model = lgb.LGBMClassifier(n_estimators=10, random_state=11, verbose=-1, n_jobs=1)
    l_adapter = resolve_trainer_adapter(l_model)
    assert isinstance(l_adapter, LightGBMTrainerAdapter)
    l_sess = TrainingSession(task="binary_classification", validation="stratified", policy="standard", seed=11)
    l_sess.prepare(X_tr, y_tr, X_test=X_te, y_test=y_te)
    l_sess.fit(l_model)
    l_rep = l_sess.verify()
    assert validate_trainer_adapter(l_adapter, l_model)["valid"]
    assert l_rep.artifact_manifest.model_sha256 != x_rep.artifact_manifest.model_sha256


def test_p1_v011_pytorch_dl_monitoring_callbacks_and_temperature_scaling():
    torch = pytest.importorskip("torch")
    X_tr, y_tr, X_te, y_te = _binary_dataset(seed=21, n_tr=96, n_te=32)

    net = torch.nn.Sequential(
        torch.nn.Linear(4, 12),
        torch.nn.ReLU(),
        torch.nn.Linear(12, 2),
    )
    sess = TrainingSession(task="binary_classification", validation="stratified", policy="standard", seed=21)
    sess.prepare(X_tr, y_tr, X_test=X_te, y_test=y_te)
    sess.fit(net, epochs=6, lr=0.05)
    rep = sess.verify()
    assert rep.training_config.framework == "pytorch"
    assert rep.training_history.steps_recorded == 6
    assert rep.artifact_manifest.parameter_count is not None and rep.artifact_manifest.parameter_count > 0

    # Overfitting loss divergence alert
    mon_ov = TrainingMonitor(framework="pytorch", patience=2)
    mon_ov.start()
    for step, (tr_l, va_l) in enumerate([(0.6, 0.62), (0.4, 0.58), (0.25, 0.72), (0.15, 0.85)], start=1):
        mon_ov.record_step(step, train_loss=tr_l, val_loss=va_l)
    hist_ov = mon_ov.stop()
    assert hist_ov.early_stop_recommended
    assert any(a.category == "overfitting" for a in hist_ov.alerts)

    # Underfitting plateau alert
    mon_pl = TrainingMonitor(framework="pytorch", patience=3)
    mon_pl.start()
    for step in range(1, 7):
        mon_pl.record_step(step, train_loss=0.90)
    hist_pl = mon_pl.stop()
    assert any(a.category == "underfitting" for a in hist_pl.alerts)

    # Post-hoc temperature scaling diagnostic on overconfident probabilities
    rng = np.random.default_rng(7)
    y_cal = rng.integers(0, 2, size=200)
    logits = np.where(y_cal == 1, 3.0, -3.0) + rng.normal(0.0, 2.2, size=200)
    p1 = 1.0 / (1.0 + np.exp(-logits))
    probs = np.column_stack([1.0 - p1, p1])
    ts = suggest_temperature_scale(y_cal, probs)
    assert ts["temperature"] > 0.1
    assert ts["nll_after"] <= ts["nll_before"] + 1e-6

    # Lightning & HF train callbacks (mocked trainers, zero network)
    pl_cb = VeriPatternLightningTrainCallback(fail_on_leakage=True)

    class _MockTrainer:
        callback_metrics = {"train_loss": 0.4, "val_loss": 0.45}

        def train_dataloader(self):
            return [(torch.randn(16, 4), torch.randint(0, 2, (16,)))]

        def val_dataloaders(self):
            return [(torch.randn(16, 4) + 2.0, torch.randint(0, 2, (16,)))]

    pl_cb.on_fit_start(_MockTrainer())
    pl_cb.on_train_epoch_end(_MockTrainer())
    pl_cb.on_fit_end(_MockTrainer())
    assert pl_cb.monitor.to_history().steps_recorded == 1

    hf_cb = VeriPatternHFTrainCallback(fail_on_leakage=True)
    hf_cb.on_train_begin(
        train_dataset=[{"text": "unique train document alpha beta gamma"}],
        eval_dataset=[{"text": "distinct evaluation sentence delta epsilon zeta"}],
    )
    hf_cb.on_log(logs={"loss": 0.5, "eval_loss": 0.55, "learning_rate": 2e-5, "grad_norm": 1.1})
    hf_cb.on_train_end()
    assert hf_cb.monitor.to_history().steps_recorded == 1


def test_p2_v012_universal_schema_model_registry_tracking_and_ci_templates(tmp_path):
    X_tr, y_tr, X_te, y_te = _binary_dataset(seed=5)
    sess = TrainingSession(task="binary_classification", validation="stratified", policy="standard", seed=5)
    sess.prepare(X_tr, y_tr, X_test=X_te, y_test=y_te)
    sess.fit(LogisticRegression(max_iter=200, random_state=5))
    rep = sess.verify()

    env = build_universal_evidence_envelope(rep)
    ok, errs = validate_universal_evidence(env.model_dump(mode="json"))
    assert ok, errs

    # Verify checked-in canonical schemas exist & are valid Draft 2020-12 JSON
    assert (ROOT / "schemas" / "universal-evidence-v1.0.0.schema.json").is_file()
    assert (ROOT / "schemas" / "model-evidence-v1.0.0.schema.json").is_file()
    assert (ROOT / "schemas" / "pattern-envelope-v1.1.0.schema.json").is_file()
    assert "$schema" in get_universal_evidence_schema()
    assert "$schema" in get_model_evidence_schema()

    bundle_dir = sess.export(tmp_path / "model-evidence")
    reg = ModelEvidenceRegistry(tmp_path / "models.db")
    entry = reg.register_bundle(bundle_dir, model_name="fraud-clf", model_version="1.0.0")
    assert entry.integrity_verified
    assert len(reg.list_models(model_name="fraud-clf")) == 1
    assert len(reg.compare_models([entry.model_id])) == 1
    assert reg.verify_all()["failed"] == 0

    # Promotion must enforce gate; passing bundle promotes to staging, tampered bundle is blocked
    promoted, gate_info = reg.promote(entry.model_id, "staging")
    assert promoted.stage == "staging" and gate_info["allowed"] is True
    assert len(reg.get_events(entry.model_id)) == 2

    (bundle_dir / "evaluation-metrics.json").write_text('{"corrupt": true}', encoding="utf-8")
    with pytest.raises(PermissionError):
        reg.promote(entry.model_id, "production")

    # MLflow & W&B training-report logging adapters
    captured: dict[str, object] = {}

    class _MockMLflow:
        def log_params(self, p):
            captured["params"] = p

        def log_metrics(self, m):
            captured["metrics"] = m

        def log_artifacts(self, d):
            captured["artifacts"] = d

    class _MockWandB:
        def log(self, payload):
            captured["wandb"] = payload

    log_training_report_to_mlflow(rep, _MockMLflow(), artifact_dir=str(bundle_dir))
    log_training_report_to_wandb(rep, _MockWandB())
    assert "vp_model_sha256" in captured["params"]
    assert "vp_checks_passed" in captured["metrics"]
    assert captured["artifacts"] == str(bundle_dir)
    assert "trainguard/vp_framework" in captured["wandb"]

    # GitLab CI & Azure DevOps templates parse cleanly as YAML (PyYAML is optional in bare-wheel installs)
    yaml = pytest.importorskip("yaml")
    gl = yaml.safe_load((ROOT / "templates" / "ci" / "gitlab-ci-veripattern.yml").read_text(encoding="utf-8"))
    az = yaml.safe_load((ROOT / "templates" / "ci" / "azure-pipelines-veripattern.yml").read_text(encoding="utf-8"))
    assert "veripattern-model-gate" in gl
    assert "steps" in az


def test_p2_v013_research_programme_1m_scale_and_contribution_validators():
    prog = run_openml_ucr_programme(allow_network=False, seed=42)
    assert prog["tasks_executed"] >= 6
    assert prog["clean_false_fails"] == 0

    scale = run_scale_benchmark(row_counts=(1_000_000,), n_features=4, chunk_size=200_000, seed=42)
    row_res = scale["results"][0]
    assert row_res["rows"] == 1_000_000
    assert row_res["nan_count"] == 0
    assert len(row_res["stream_sha256"]) == 64

    ok_c, err_c = validate_challenge_submission(ROOT / "benchmarks" / "external_challenges" / "template.json")
    assert ok_c, err_c
    bad_c, _ = validate_challenge_submission(
        {
            **json.loads((ROOT / "benchmarks" / "external_challenges" / "template.json").read_text(encoding="utf-8")),
            "description": "evil eval('1+1')",
        }
    )
    assert not bad_c

    ok_r, err_r = validate_replication_submission(ROOT / "benchmarks" / "replications" / "template.json")
    assert ok_r, err_r
    bad_r, _ = validate_replication_submission(
        {
            **json.loads((ROOT / "benchmarks" / "replications" / "template.json").read_text(encoding="utf-8")),
            "replicator_id": "original-author-org",
        }
    )
    assert not bad_r


def test_v10_schema_migration_compatibility_and_fuzz_validation():
    compat = check_schema_compatibility("0.9.0", "1.0.0")
    assert compat["compatible"] and compat["requires_migration"]
    assert not check_schema_compatibility("99.0.0", "1.0.0")["compatible"]

    legacy_flat = {"bundle_type": "leakage_audit", "passed": True, "summary": "legacy clean"}
    migrated = migrate_evidence_envelope(legacy_flat, "1.0.0")
    ok, errs = validate_universal_evidence(migrated)
    assert ok, errs

    # Fuzz invalid shapes: must reject cleanly without unhandled exceptions
    for bad in ({}, {"schema_version": 123}, {"evidence_kind": "unknown_kind", "overall_verdict": "BAD"}):
        ok_bad, bad_errs = validate_universal_evidence(bad)
        assert not ok_bad and len(bad_errs) >= 1
