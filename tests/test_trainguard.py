"""Comprehensive tests for VeriPattern TrainGuard across P0–P5 capabilities."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge

import veripattern
from veripattern.evidence import MODEL_EVIDENCE_REQUIRED_FILES, export_model_evidence_bundle, verify_evidence_bundle
from veripattern.registry import ExperimentRegistry
from veripattern.trainguard import (
    LLMFineTuneSpec,
    TrainingMonitor,
    TrainingSession,
    VeriPatternHFTrainCallback,
    VeriPatternKerasCallback,
    VeriPatternLightningTrainCallback,
    audit_llm_dataset,
    auto_train,
    evaluate_model_gate,
    fine_tune_llm,
    train,
    verify_continual_learning,
    verify_model_evidence,
    verify_rag_pipeline,
    verify_reinforcement_learning,
    verify_self_supervised_corpus,
    verify_semi_supervised_splits,
    verify_unsupervised_clustering,
)


def _make_clf_splits(seed: int = 42, n_train: int = 120, n_test: int = 40):
    rng = np.random.default_rng(seed)
    X_tr = rng.normal(size=(n_train, 5))
    y_tr = ((1.2 * X_tr[:, 0] - 0.9 * X_tr[:, 1] + rng.normal(0, 0.35, n_train)) > 0).astype(int)
    X_te = rng.normal(size=(n_test, 5))
    y_te = ((1.2 * X_te[:, 0] - 0.9 * X_te[:, 1] + rng.normal(0, 0.35, n_test)) > 0).astype(int)
    cols = [f"f{i}" for i in range(5)]
    df_tr = pd.DataFrame(X_tr, columns=cols)
    df_tr["target"] = y_tr
    df_te = pd.DataFrame(X_te, columns=cols)
    df_te["target"] = y_te
    return df_tr, df_te


def test_internal_validation_respects_two_groups_and_temporal_boundary():
    df, _ = _make_clf_splits(n_train=40)
    df["entity"] = np.tile(["A", "B"], 20)
    grouped = TrainingSession(task="classification", target="target")
    assert grouped.prepare(df, group_col="entity").allowed
    assert set(df.loc[grouped._X_train.index, "entity"]).isdisjoint(df.loc[grouped._X_val.index, "entity"])
    with pytest.raises(ValueError, match="at least two distinct groups"):
        grouped.prepare(df.assign(entity="A"), group_col="entity")

    df = df.drop(columns="entity")
    df["time"] = pd.date_range("2025-01-01", periods=10).repeat(4)
    ends = df["time"] + pd.Timedelta(days=3)
    temporal = TrainingSession(task="classification", target="target", validation="purged_walk_forward",
                               purge_samples=1, embargo_samples=5)
    assert temporal.prepare(df, timestamp_col="time", label_end_times=ends, val_fraction=0.25).allowed
    tr, va = temporal._X_train.index, temporal._X_val.index
    assert ends.iloc[tr].max() < df["time"].iloc[va].min()
    assert va.min() - tr.max() - 1 >= 6
    with pytest.raises(ValueError, match="sorted chronologically"):
        temporal.prepare(df.iloc[::-1], timestamp_col="time")
    panel = TrainingSession(task="classification", target="target", validation="panel_walk_forward")
    df["entity"] = np.tile(["A", "B"], 20)
    decision = panel.prepare(df, group_col="entity", timestamp_col="time")
    overlap = next(check for check in decision.leakage_report.checks if check.check_id == "group_overlap")
    assert decision.allowed and overlap.status == "warn"


def test_explicit_validation_split_is_checked_even_with_test_data():
    df, holdout = _make_clf_splits(n_train=40)
    df["entity"] = np.tile(["A", "B"], 20)
    holdout["entity"] = "C"
    session = TrainingSession(task="classification", target="target")
    with pytest.raises(ValueError, match="validation split shares groups"):
        session.prepare(df.iloc[:30], X_val=df.iloc[30:], X_test=holdout, group_col="entity")
    with pytest.raises(ValueError, match="named column 'wrong' is missing"):
        session.prepare(df, group_col="wrong")


def test_training_session_sklearn_lifecycle_and_evidence_bundle(tmp_path):
    df_tr, df_te = _make_clf_splits(seed=7)
    _, df_rep = _make_clf_splits(seed=99, n_train=20, n_test=30)
    reg_db = tmp_path / "exp.db"
    reg = ExperimentRegistry(reg_db)

    session = TrainingSession(
        task="binary_classification",
        target="target",
        validation="stratified",
        policy="strict",
        domain="fraud",
        registry=reg,
        seed=7,
    )
    dec = session.prepare(df_tr, X_test=df_te)
    assert dec.allowed is True

    session.fit(LogisticRegression(max_iter=300, random_state=7))
    rep = session.evaluate(
        replication_data=(df_rep.drop(columns=["target"]), df_rep["target"]),
        transfer_data=(df_rep.drop(columns=["target"]), df_rep["target"]),
        run_placebo=True,
    )
    assert rep.overall_verdict in ("PASS", "WARN")
    assert rep.experiment_id is not None
    assert len(rep.verification.checks) == 10
    assert "unseen_data" in rep.verification.passed_checks
    assert "baseline_comparison" in rep.verification.passed_checks
    assert "calibration" in rep.verification.passed_checks or "calibration" in rep.verification.warned_checks
    assert rep.verification.calibration_report.evaluated is True
    assert rep.verification.robustness_report.evaluated is True

    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)

    bundle_dir = session.export_evidence(tmp_path / "model-evidence", private_pem=priv_pem, signer_id="ci-bot")
    for fname in MODEL_EVIDENCE_REQUIRED_FILES:
        assert (bundle_dir / fname).is_file(), f"Missing {fname}"

    ver = verify_model_evidence(bundle_dir, public_pem=pub_pem)
    assert ver.complete is True
    assert ver.integrity_verified is True
    assert ver.signature_verified is True

    # Tampering must be detected
    (bundle_dir / "model-card.json").write_text('{"tampered": true}', encoding="utf-8")
    tamper_ver = verify_evidence_bundle(bundle_dir, public_pem=pub_pem)
    assert tamper_ver.integrity_verified is False

    reg.close()


def test_trainguard_strict_policy_blocks_leakage():
    df_tr, _ = _make_clf_splits(seed=11)
    # Inject target-leaking feature + exact duplicate test overlap
    df_tr["leaky_proxy"] = df_tr["target"] * 1.0
    df_te = df_tr.iloc[:20].copy()

    with pytest.raises(RuntimeError, match="pre-training gate blocked"):
        train(LogisticRegression(max_iter=200), df_tr, target="target", test_data=df_te, policy="strict")


def test_universal_train_api_regression_and_not_evaluated_honesty(tmp_path):
    rng = np.random.default_rng(13)
    X_tr = rng.normal(size=(100, 4))
    y_tr = 2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + rng.normal(0, 0.2, 100)
    X_te = rng.normal(size=(30, 4))
    y_te = 2.0 * X_te[:, 0] - 1.5 * X_te[:, 1] + rng.normal(0, 0.2, 30)

    rep = veripattern.train(
        Ridge(alpha=1.0),
        X_tr,
        y_tr,
        test_data=X_te,
        y_test=y_te,
        task="regression",
        policy="strict",
        evidence_dir=tmp_path / "reg-evidence",
    )
    assert rep.training_config.task_type == "regression"
    assert "test_r2" in rep.evaluation_metrics
    assert rep.evaluation_metrics["test_r2"] > 0.8
    # Unsupplied replication/transfer and regression calibration must remain NOT_EVALUATED
    for cid in ("calibration", "independent_replication", "transfer_verification"):
        assert cid in rep.verification.not_evaluated_checks
    assert verify_model_evidence(tmp_path / "reg-evidence").integrity_verified is True


def test_gbdt_and_pytorch_adapters():
    xgb = pytest.importorskip("xgboost")
    lgb = pytest.importorskip("lightgbm")
    torch = pytest.importorskip("torch")

    df_tr, df_te = _make_clf_splits(seed=21)
    rep_xgb = train(
        xgb.XGBClassifier(n_estimators=15, max_depth=3, eval_metric="logloss", random_state=21, n_jobs=1),
        df_tr,
        target="target",
        test_data=df_te,
    )
    assert rep_xgb.training_config.framework == "xgboost"
    assert rep_xgb.training_history.steps_recorded >= 1

    rep_lgb = train(
        lgb.LGBMClassifier(n_estimators=15, verbose=-1, random_state=21, n_jobs=1),
        df_tr,
        target="target",
        test_data=df_te,
    )
    assert rep_lgb.training_config.framework == "lightgbm"
    assert rep_lgb.training_history.steps_recorded >= 1

    net = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2))
    rep_pt = train(
        net,
        df_tr.drop(columns=["target"]).to_numpy(),
        df_tr["target"].to_numpy(),
        test_data=df_te.drop(columns=["target"]).to_numpy(),
        y_test=df_te["target"].to_numpy(),
        task="binary_classification",
        epochs=8,
        lr=0.05,
    )
    assert rep_pt.training_config.framework == "pytorch"
    assert rep_pt.training_history.steps_recorded == 8
    assert rep_pt.artifact_manifest.parameter_count is not None and rep_pt.artifact_manifest.parameter_count > 0


def test_training_monitor_and_framework_callbacks():
    mon = TrainingMonitor(framework="pytorch", patience=2, grad_norm_warn=10.0)
    with mon:
        mon.record_step(1, train_loss=0.8, val_loss=0.85, train_metric=0.65, val_metric=0.60, gradient_norm=2.0)
        mon.record_step(2, train_loss=0.5, val_loss=0.60, train_metric=0.80, val_metric=0.72, gradient_norm=15.0)
        mon.record_step(3, train_loss=0.3, val_loss=0.70, train_metric=0.90, val_metric=0.70, gradient_norm=3.0)
        mon.record_step(4, train_loss=0.2, val_loss=0.80, train_metric=0.95, val_metric=0.68, gradient_norm=3.0)
    hist = mon.to_history()
    assert hist.early_stop_recommended is True
    assert any(a.category == "deep_learning" for a in hist.alerts)
    assert any(a.category == "overfitting" for a in hist.alerts)
    assert any(a.category == "generalization" for a in hist.alerts)

    # NaN detection
    mon_nan = TrainingMonitor()
    with mon_nan:
        mon_nan.record_step(1, train_loss=float("nan"))
    assert mon_nan.to_history().nan_or_inf_detected is True

    # Duck-typed Lightning / HF / Keras callbacks
    rng = np.random.default_rng(3)
    cb_pl = VeriPatternLightningTrainCallback()
    x1, x2 = rng.normal(size=(16, 4)), rng.normal(size=(16, 4))
    cb_pl.on_fit_start(type("T", (), {"train_dataloader": [(x1,)], "val_dataloaders": [(x2,)], "callback_metrics": {}})())
    cb_pl.on_train_epoch_end(type("T", (), {"callback_metrics": {"train_loss": 0.4, "val_loss": 0.45}})())
    cb_pl.on_fit_end()
    assert cb_pl.monitor.to_history().steps_recorded == 1

    cb_hf = VeriPatternHFTrainCallback()
    cb_hf.on_train_begin(train_dataset=[{"text": "unique train sample alpha"}], eval_dataset=[{"text": "distinct eval sample beta"}])
    cb_hf.on_log(state=type("S", (), {"global_step": 10})(), logs={"loss": 0.35, "eval_loss": 0.40, "learning_rate": 2e-5})
    cb_hf.on_train_end()
    assert cb_hf.monitor.to_history().steps_recorded == 1

    cb_k = VeriPatternKerasCallback()
    cb_k.on_train_begin()
    cb_k.on_epoch_end(0, {"loss": 0.5, "val_loss": 0.55, "accuracy": 0.8, "val_accuracy": 0.78})
    cb_k.on_train_end()
    assert cb_k.monitor.to_history().steps_recorded == 1


def test_model_gate_and_cli_commands(tmp_path):
    df_tr, df_te = _make_clf_splits(seed=33)
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    pub_path = tmp_path / "pub.pem"
    pub_path.write_bytes(pub_pem)

    s = TrainingSession(task="binary_classification", target="target", policy="strict", seed=33)
    s.prepare(df_tr, X_test=df_te)
    s.fit(LogisticRegression(max_iter=300, random_state=33))
    report = s.evaluate()
    ev_dir = s.export_evidence(tmp_path / "mev", private_pem=priv_pem, signer_id="release-key")

    cfg_path = tmp_path / "veripattern.toml"
    cfg_path.write_text(
        """
[model_gate]
require_signature = true
require_complete_verification = false
allow_warn = true
max_ece = 0.25
required_checks = ["unseen_data", "baseline_comparison", "overfit_memorization", "reproducibility"]
""",
        encoding="utf-8",
    )
    dec_ok = evaluate_model_gate(ev_dir, config=cfg_path, public_pem=pub_pem)
    assert dec_ok.allowed is True

    # Fail when signature required but public key omitted
    dec_nosig = evaluate_model_gate(ev_dir, config=cfg_path, public_pem=None)
    assert dec_nosig.allowed is False
    invalid = report.model_dump(mode="json")
    invalid["leakage_report"]["has_failures"] = "unknown"
    invalid["verification"]["calibration_report"] = {}
    invalid_dir = export_model_evidence_bundle(invalid, tmp_path / "invalid")
    assert verify_evidence_bundle(invalid_dir).integrity_verified
    decision = evaluate_model_gate(invalid_dir)
    assert not decision.allowed
    assert any("leakage-report.json" in reason for reason in decision.blocking_reasons)
    assert any("calibration-report.json" in reason for reason in decision.blocking_reasons)
    (invalid_dir / "evidence.json").write_text("[]", encoding="utf-8")
    invalid_manifest = evaluate_model_gate(invalid_dir)
    assert not invalid_manifest.allowed
    assert any("Invalid model evidence manifest" in reason for reason in invalid_manifest.blocking_reasons)

    if importlib.util.find_spec("typer") is not None:
        from typer.testing import CliRunner

        from veripattern.cli.main import app as cli_app

        runner = CliRunner()
        res_v = runner.invoke(cli_app, ["model", "verify", str(ev_dir), "--public-key", str(pub_path)])
        assert res_v.exit_code == 0, res_v.output

        res_g = runner.invoke(cli_app, ["model", "gate", str(ev_dir), "--config", str(cfg_path), "--public-key", str(pub_path)])
        assert res_g.exit_code == 0, res_g.output
        payload = json.loads(res_g.output)
        assert payload["allowed"] is True


def test_mlflow_local_tracking_retains_verified_evidence(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    db_uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", db_uri)
    experiment_id = mlflow.create_experiment("VeriPattern smoke", artifact_location=tmp_path.joinpath("artifacts").as_uri())
    df, holdout = _make_clf_splits(seed=33)
    session = TrainingSession(task="classification", target="target")
    session.prepare(df, X_test=holdout)
    session.fit(LogisticRegression(max_iter=300, random_state=33))
    report = session.evaluate()
    bundle = session.export_evidence(tmp_path / "bundle")
    from veripattern.adapters.integrations import log_training_report_to_mlflow

    with mlflow.start_run(experiment_id=experiment_id) as run:
        log_training_report_to_mlflow(report, mlflow, artifact_dir=str(bundle))
    client = mlflow.MlflowClient(tracking_uri=db_uri)
    stored = client.get_run(run.info.run_id)
    assert stored.data.params["vp_framework"] == report.training_config.framework
    assert stored.data.metrics["vp_checks_passed"] == len(report.verification.passed_checks)
    assert "evidence.json" in {item.path for item in client.list_artifacts(run.info.run_id)}


def test_automl_llm_and_paradigm_validators(tmp_path):
    df_tr, df_te = _make_clf_splits(seed=41)
    auto_rep = auto_train(df_tr, target="target", test_data=df_te, n_splits=3, include_optional_gbdt=False, seed=41)
    assert len(auto_rep.candidates) >= 4
    assert auto_rep.training_report.evaluation_metrics["test_accuracy"] > 0.70

    # LLM dataset audit & duck-typed trainer
    leaked_audit = audit_llm_dataset(
        [{"prompt": "Summarize:secret answer inside prompt 123456", "completion": "secret answer inside prompt 123456"}],
        [{"prompt": "Other", "completion": "Data"}],
    )
    assert leaked_audit.has_failures is True

    class _DummyModel:
        config = type("C", (), {"_name_or_path": "hf-internal/tiny-llm"})()

        def get_nb_trainable_parameters(self):
            return 1024, 102400

    class _DummyTrainer:
        def __init__(self, mdl):
            self.model = mdl
            self.cbs = []

        def add_callback(self, cb):
            self.cbs.append(cb)

        def train(self):
            for cb in self.cbs:
                cb.on_log(state=type("S", (), {"global_step": 1})(), logs={"loss": 1.1, "learning_rate": 1e-4})
            return type("Out", (), {"metrics": {"train_loss": 1.1}})()

        def evaluate(self):
            return {"eval_loss": 1.2}

    llm_rep = fine_tune_llm(
        model=_DummyModel(),
        trainer=_DummyTrainer(_DummyModel()),
        train_dataset=[{"prompt": "Q1: capital of France?", "completion": "Paris"}, {"prompt": "Q2: 2+2?", "completion": "4"}],
        eval_dataset=[{"prompt": "Q3: capital of Japan?", "completion": "Tokyo"}],
        spec=LLMFineTuneSpec(base_model_id="hf-internal/tiny-llm", base_model_revision="rev1", peft_method="lora", lora_config={"r": 8}),
        evidence_dir=tmp_path / "llm-ev",
    )
    assert llm_rep.overall_verdict == "PASS"
    assert llm_rep.trainable_parameters == 1024
    assert (tmp_path / "llm-ev" / "llm-fine-tune-report.json").is_file()

    # All 6 non-supervised / RAG paradigm validators
    rng = np.random.default_rng(55)
    c1 = rng.normal(loc=-3.0, scale=0.4, size=(20, 3))
    c2 = rng.normal(loc=3.0, scale=0.4, size=(20, 3))
    r_unsup = verify_unsupervised_clustering(KMeans(n_clusters=2, n_init=5, random_state=55), np.vstack([c1, c2]))
    assert r_unsup.verdict == "PASS"

    r_semi_bad = verify_semi_supervised_splits(c1, np.vstack([c2, c1[:2]]), c1[:2])
    assert r_semi_bad.verdict == "FAIL"

    r_ssl = verify_self_supervised_corpus(["clean pretrain doc one"], ["completely distinct eval doc two"])
    assert r_ssl.verdict == "PASS"

    r_rl = verify_reinforcement_learning(env_id="CartPole-v1", env_version="1.0.0", policy_returns=[195.0, 200.0], random_baseline_returns=[22.0, 18.0])
    assert r_rl.verdict == "PASS"

    r_cl = verify_continual_learning(task_scores_before={"t1": 0.90}, task_scores_after={"t1": 0.70}, max_forgetting=0.05)
    assert r_cl.verdict == "FAIL"

    r_rag = verify_rag_pipeline(["Doc chunk about billing policies."], ["What is the refund window?"], retrieved_relevant_ranks=[1, 2])
    assert r_rag.is_model_training is False
    assert r_rag.metrics["mrr"] == pytest.approx(0.75)
