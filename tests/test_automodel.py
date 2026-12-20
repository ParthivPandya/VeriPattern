import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from veripattern.automodel import automodel
from veripattern.data_profile import profile_dataset


def _tabular(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], n)
    y = ((x + (cat == "a") + rng.normal(scale=0.7, size=n)) > 0.5).astype(int)
    frame = pd.DataFrame({"x": x, "x2": rng.normal(size=n), "cat": cat, "target": y})
    frame.loc[rng.choice(n, 20, replace=False), "x"] = np.nan
    return frame


def test_profile_infers_roles_and_asks_instead_of_guessing():
    frame = _tabular()
    frame["row_id"] = np.arange(len(frame))
    frame["customer_id"] = np.repeat(np.arange(100), 4)
    frame["when"] = pd.date_range("2024-01-01", periods=len(frame), freq="h").astype(str)
    p = profile_dataset(frame, "target")
    kinds = {c.name: c.kind for c in p.columns}
    assert kinds["row_id"] == "id_like" and kinds["when"] == "datetime" and kinds["cat"] == "categorical"
    assert p.task == "classification" and not [c for c in p.columns if c.name == "row_id" and c.used_as_feature]
    assert any("customer_id" in q for q in p.questions) and any("when" in q for q in p.questions)
    unknown = profile_dataset(_tabular())
    assert unknown.target_candidates == ["target"] and unknown.questions
    with pytest.raises(ValueError, match="not in the table"):
        profile_dataset(frame, "nope")


def test_automodel_builds_defensible_package(tmp_path):
    result = automodel(_tabular(), "target", out_dir=tmp_path, tune=False)
    assert result.status == "READY"
    assert result.holdout.value > result.holdout.baseline_value
    assert result.holdout.ci_low <= result.holdout.value <= result.holdout.ci_high
    for name in ("model.joblib", "predict.py", "serve.py", "MODEL_CARD.md", "evidence_card.html", "checksums.sha256"):
        assert (tmp_path / name).exists()
    card = json.loads((tmp_path / "evidence_card.json").read_text(encoding="utf-8"))
    states = {i["name"]: i["status"] for i in card["items"]}
    assert states["stress_tests"] == "verified" and states["subgroup_evaluation"] == "not_evaluated" and card["overall"] == "incomplete"
    frame = _tabular().drop(columns="target").head(5)
    frame.to_csv(tmp_path / "in.csv", index=False)
    subprocess.run([sys.executable, str(tmp_path / "predict.py"), str(tmp_path / "in.csv"), str(tmp_path / "out.csv")],
                   check=True, capture_output=True)
    assert len(pd.read_csv(tmp_path / "out.csv")["prediction"]) == 5


def test_automodel_stops_for_ambiguity_and_refuses_noise(tmp_path):
    frame = _tabular()
    frame["customer_id"] = np.repeat(np.arange(100), 4)
    assert automodel(frame, "target").status == "NEEDS_INPUT"
    noise = pd.DataFrame(np.random.default_rng(1).normal(size=(300, 4)), columns=list("abcd"))
    noise["target"] = np.random.default_rng(2).integers(0, 2, 300)
    result = automodel(noise, "target", tune=False, out_dir=tmp_path)
    assert result.status == "NO_DEFENSIBLE_MODEL" and not (tmp_path / "model.joblib").exists()


def test_grouped_and_time_strategies_hold_out_correctly():
    rng = np.random.default_rng(3)
    entity = np.repeat(np.arange(80), 6)
    signal = rng.normal(size=len(entity))
    frame = pd.DataFrame({"customer_id": entity, "signal": signal,
                          "target": (signal + rng.normal(scale=0.5, size=len(entity)) > 0).astype(int)})
    grouped = automodel(frame, "target", groups="customer_id", tune=False)
    assert "grouped" in grouped.split_strategy and grouped.status in {"READY", "NO_DEFENSIBLE_MODEL", "BLOCKED"}
    frame["when"] = np.arange(len(frame))
    timed = automodel(frame.drop(columns="customer_id"), "target", time="when", tune=False)
    assert "time-ordered" in timed.split_strategy
    with pytest.raises(ValueError, match="Combined"):
        automodel(frame, "target", groups="customer_id", time="when")


def test_leaky_feature_is_blocked_not_packaged(tmp_path):
    frame = _tabular()
    frame["leak"] = frame["target"] + np.random.default_rng(5).normal(scale=0.01, size=len(frame))
    result = automodel(frame, "target", tune=False, out_dir=tmp_path)
    assert result.status == "BLOCKED" and not (tmp_path / "model.joblib").exists()


def test_cli(tmp_path):
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app

    path = tmp_path / "d.csv"
    _tabular().to_csv(path, index=False)
    runner = CliRunner()
    assert runner.invoke(app, ["profile", str(path), "--target", "target"]).exit_code == 0
    ok = runner.invoke(app, ["automl", str(path), "--target", "target", "--out", str(tmp_path / "pkg"), "--no-tune"])
    assert ok.exit_code == 0 and (tmp_path / "pkg" / "model.joblib").exists()
    assert runner.invoke(app, ["automl", str(path), "--target", "typo", "--out", str(tmp_path / "x")]).exit_code == 2


def test_auto_train_honours_groups_and_rejects_unsorted_time():
    import numpy as np
    import pytest

    from veripattern.trainguard.automl import auto_train

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = ((X[:, 0] + rng.normal(scale=2.0, size=120)) > 0).astype(int)
    g = np.repeat(np.arange(30), 4)
    rep = auto_train(X, y, groups=g, include_optional_gbdt=False, n_splits=3)
    assert rep.candidates
    with pytest.raises(ValueError):
        auto_train(X, y, time=rng.permutation(120), include_optional_gbdt=False)


def _load_app(pkg, monkeypatch, key="secret"):
    import importlib.util

    if key:
        monkeypatch.setenv("VERIPATTERN_API_KEY", key)
    else:
        monkeypatch.delenv("VERIPATTERN_API_KEY", raising=False)
        monkeypatch.delenv("VERIPATTERN_ALLOW_ANONYMOUS", raising=False)
    spec = importlib.util.spec_from_file_location("vp_serve", pkg / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


def test_package_records_checks_and_api_enforces_auth(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    result = automodel(_tabular(600), "target", out_dir=tmp_path, tune=False)
    assert result.status == "READY"
    assert result.checks["robustness"]["scenarios"] and "calibration" in result.checks
    card = json.loads((tmp_path / "evidence_card.json").read_text(encoding="utf-8"))
    assert not any(i["status"] == "not_evaluated" and i["name"] in ("stress_tests", "expected_calibration_error")
                   for i in card["items"])
    rows = _tabular(50, seed=3).drop(columns="target").head(5).to_dict(orient="records")
    rows = [{k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in r.items()} for r in rows]
    client = TestClient(_load_app(tmp_path, monkeypatch))
    assert client.post("/predict", json=rows).status_code == 401
    ok = client.post("/predict", json=rows, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200 and len(ok.json()["probabilities"]) == 5
    assert client.post("/predict", json=[{"x": 1}], headers={"X-API-Key": "secret"}).status_code == 422
    closed = TestClient(_load_app(tmp_path, monkeypatch, key=None))
    assert closed.post("/predict", json=rows).status_code == 503


def test_regression_package_has_verified_conformal_interval(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 3))
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    frame["target"] = 2 * X[:, 0] - X[:, 1] + rng.normal(scale=0.5, size=800)
    result = automodel(frame, "target", out_dir=tmp_path, tune=False)
    assert result.status == "READY"
    u = result.checks["uncertainty"]
    assert abs(u["observed_coverage_on_verification_half"] - 0.9) < 0.1
    assert (tmp_path / "uncertainty.json").exists()


def test_robustness_check_flags_fragile_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    from veripattern.model_checks import robustness_check

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300)})
    y = (X["a"] > 0).astype(int).to_numpy()
    model = LogisticRegression().fit(X, y)

    class Fragile:
        def predict(self, frame):
            out = model.predict(frame.astype(float).fillna(0.0))
            return np.where(frame["a"].isna(), 1 - out, out)

    check = robustness_check(Fragile(), X, y, accuracy_score, higher_is_better=True, seed=0, tolerance=0.05)
    assert not check["passed"]
