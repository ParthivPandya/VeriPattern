"""Tests for high-level `veripattern.analyze`, HTML/JSON reporting, CLI `analyze`, and SQLite ExperimentRegistry."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import veripattern
from veripattern.registry import ExperimentRegistry


def test_high_level_analyze_tabular_with_replication_and_html_json(tmp_path):
    rng = np.random.default_rng(42)
    x1 = rng.normal(0, 1, 90)
    n1 = rng.normal(0, 1, 90)
    df_train = pd.DataFrame(
        {
            "cpu": x1,
            "mem": 2.0 * x1 + rng.normal(0, 0.25, 90),
            "noise": n1,
            "overloaded": (x1 + 0.7 * n1 > 0.1).astype(int),
        }
    )
    x2 = rng.normal(0, 1, 80)
    n2 = rng.normal(0, 1, 80)
    df_rep = pd.DataFrame(
        {
            "cpu": x2,
            "mem": 2.0 * x2 + rng.normal(0, 0.25, 80),
            "noise": n2,
            "overloaded": (x2 + 0.7 * n2 > 0.1).astype(int),
        }
    )
    reg = ExperimentRegistry(tmp_path / "exp.db")
    html_p = tmp_path / "report.html"
    json_p = tmp_path / "report.json"

    rep = veripattern.analyze(
        df_train,
        target="overloaded",
        task="classification",
        domain="telemetry_demo",
        replication_data=df_rep,
        non_temporal=True,
        independent_entities=True,
        registry=reg,
        experiment_name="cpu-mem-audit",
        output_html=html_p,
        output_json=json_p,
        seed=42,
    )
    assert rep.leakage_report.has_failures is False
    assert rep.fold_local_discovery_enforced is True
    assert rep.discovered_patterns_count >= 1
    assert rep.verified_patterns_count >= 1
    assert rep.transfer_report is not None
    assert rep.experiment_id is not None
    assert html_p.exists() and "VeriPattern Analysis Report" in html_p.read_text(encoding="utf-8")
    assert json_p.exists() and json.loads(json_p.read_text(encoding="utf-8"))["experiment_id"] == rep.experiment_id

    # Verify lineage, stale evidence detection, and exact replay
    lineage = reg.get_lineage(rep.experiment_id)
    assert lineage["knowledge_artifacts"]["verified_pattern_ids"]
    assert lineage["estimator_name"] == "LogisticRegression"
    assert lineage["model_artifact_ref"] is None
    assert lineage["model_artifact_uri"] is None

    replay_res = reg.replay(rep.experiment_id, df_train)
    assert replay_res["replay_status"] == "CONFIG_ONLY_RERUN"
    assert replay_res["exact_metric_match"] is True
    assert replay_res["replay_experiment_id"] != rep.experiment_id
    assert rep.experiment_id in reg.get_lineage(replay_res["replay_experiment_id"])["parent_experiment_id"]

    stale_reasons = reg.detect_stale_evidence(
        rep.experiment_id,
        current_dataset_hash="changed_hash_123456",
        drift_detected=True,
    )
    assert len(stale_reasons) == 2
    assert len(reg.list_experiments(only_stale=True)) == 1
    reg.close()


def test_analyze_timeseries_walk_forward_and_cli(tmp_path):
    rng = np.random.default_rng(7)
    t_idx = pd.date_range("2026-01-01", periods=70, freq="5min")
    signal = np.sin(np.linspace(0, 8 * np.pi, 70)) + rng.normal(0, 0.15, 70)
    aux = rng.normal(0, 0.8, 70)
    df = pd.DataFrame(
        {
            "timestamp": t_idx.astype(str),
            "temp": signal,
            "vib": signal * 0.5 + rng.normal(0, 0.1, 70),
            "load": aux,
            "alarm": (signal + aux > 0.5).astype(int),
        }
    )
    csv_path = tmp_path / "sensor.csv"
    df.to_csv(csv_path, index=False)

    rep = veripattern.analyze(
        df,
        target="alarm",
        timestamp="timestamp",
        validation="walk_forward",
        forecast_horizon=1,
        domain="plant_sensor",
        seed=7,
    )
    assert rep.modality == "time_series"
    assert rep.cv_strategy == "walk_forward"
    assert rep.transfer_report is None or rep.transfer_report.timestamps_verified is True

    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app as cli_app

    runner = CliRunner()
    html_out = tmp_path / "cli_rep.html"
    json_out = tmp_path / "cli_rep.json"
    res = runner.invoke(
        cli_app,
        [
            "analyze",
            str(csv_path),
            "--target",
            "alarm",
            "--timestamp",
            "timestamp",
            "--validation",
            "walk_forward",
            "--horizon",
            "1",
            "--html",
            str(html_out),
            "--json",
            str(json_out),
            "--evidence-dir",
            str(tmp_path / "cli_evidence"),
            "--cards-json",
            str(tmp_path / "cli_cards.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert html_out.exists() and json_out.exists()
    assert (tmp_path / "cli_evidence" / "checksums.sha256").exists()
    assert (tmp_path / "cli_cards.json").exists()

    ev_res = runner.invoke(cli_app, ["evidence", "verify", str(tmp_path / "cli_evidence")])
    assert ev_res.exit_code == 0, ev_res.output

    gate_res = runner.invoke(
        cli_app,
        ["gate", str(csv_path), "--target", "alarm", "--timestamp", "timestamp", "--validation", "walk_forward", "--horizon", "1"],
    )
    assert gate_res.exit_code == 0, gate_res.output
