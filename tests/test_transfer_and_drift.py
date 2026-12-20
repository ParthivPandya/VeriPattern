"""Tests for Transferability Engine (positive & negative transfer) and Drift Monitor."""

import json

import numpy as np
import pandas as pd
import pytest

from veripattern.core.models import ContextSpec, Modality, PatternDefinition, PatternFamily, RepresentationBundle
from veripattern.sdk.engine import PatternEngine


def test_transfer_positive_and_negative_detection():
    rng = np.random.default_rng(42)
    eng = PatternEngine(":memory:")

    motif = np.sin(np.linspace(0, 2 * np.pi, 16))
    motif_z = (motif - motif.mean()) / motif.std()
    pat = PatternDefinition(
        pattern_id="P-MOTIF",
        name="Sine Motif",
        pattern_family=PatternFamily.TEMPORAL,
        pattern_type="time_series_motif",
        context=ContextSpec(domain="source_sensors", modality=Modality.TIME_SERIES),
        representations=RepresentationBundle(temporal={"shape_vector": motif_z.tolist()}),
    )
    eng.register(pat)

    # Positive transfer target: class 1 contains the 16-pt motif at an arbitrary offset in a 48-pt window.
    # A linear model on raw unaligned 48-pt features struggles, while shift-invariant motif similarity transfers!
    X_pos, y_pos = [], []
    for i in range(80):
        sig = rng.normal(0, 0.5, 48)
        if i % 2 == 0:
            offset = int(rng.integers(0, 32))
            sig[offset : offset + 16] += motif * 2.0
            y_pos.append(1)
        else:
            y_pos.append(0)
        X_pos.append(sig)
    rep_pos = eng.evaluate_transfer("P-MOTIF", np.asarray(X_pos), np.asarray(y_pos), target_domain="target_pump", seed=42)
    assert rep_pos.verdict == "positive_transfer"
    assert rep_pos.negative_transfer_detected is False

    # Negative transfer target: statistically significant degradation from adversarial noise features
    X_neg = rng.normal(0, 1, size=(140, 4))
    y_neg = (X_neg[:, 0] > 0).astype(int)

    def bad_feature(X, _p):
        # High-dimensional noise features that reliably degrade linear classifier generalization across folds
        return rng.normal(0, 5.0, size=(len(X), 60))

    rep_neg = eng.evaluate_transfer(
        "P-MOTIF", X_neg, y_neg, target_domain="incompatible_domain", pattern_feature_fn=bad_feature, seed=42
    )
    assert rep_neg.negative_transfer_detected is True
    assert rep_neg.verdict == "negative_transfer"


def test_drift_detection_and_regression_guard():
    rng = np.random.default_rng(9)
    eng = PatternEngine(":memory:")
    ref = rng.normal(0, 1, 200)
    same = rng.normal(0, 1, 200)
    shifted = rng.normal(2.5, 1, 200)

    r_ok = eng.check_input_drift(ref, same)
    assert r_ok.drift_detected is False

    r_drift = eng.check_input_drift(ref, shifted)
    assert r_drift.drift_detected is True
    assert r_drift.drift_type == "input_distribution"

    reg = eng.drift.check_regression({"P1": 0.90, "P2": 0.85}, {"P1": 0.89, "P2": 0.70})
    assert reg["P1"] is True
    assert reg["P2"] is False


def test_pattern_transfer_cli_evaluates_registered_motif_on_a_target_table(tmp_path):
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app

    db, source, output = (tmp_path / name for name in ("patterns.db", "target.csv", "transfer.json"))
    motif = np.sin(np.linspace(0, 2 * np.pi, 16))
    PatternEngine(str(db)).register(PatternDefinition(
        pattern_id="P-REUSE", name="Sine motif", pattern_family=PatternFamily.TEMPORAL, pattern_type="time_series_motif",
        context=ContextSpec(domain="source_sensors", modality=Modality.TIME_SERIES),
        representations=RepresentationBundle(temporal={"shape_vector": (motif / motif.std()).tolist()}),
    ))
    rng = np.random.default_rng(42)
    features = rng.normal(0, 0.5, (80, 48))
    labels = np.arange(len(features)) % 2
    for index in np.flatnonzero(labels):
        start = rng.integers(0, 32)
        features[index, start:start + 16] += motif * 2
    pd.DataFrame(features).assign(label=labels).to_csv(source, index=False)
    result = CliRunner().invoke(app, ["pattern-transfer", "P-REUSE", str(source), "--task", "classification",
                                      "--target", "label", "--db", str(db), "--out", str(output)])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["verdict"] == "positive_transfer"
    assert report["pattern_assisted_mean"] > report["baseline_mean"]
