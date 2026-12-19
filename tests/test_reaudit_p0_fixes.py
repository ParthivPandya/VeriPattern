"""Regression tests verifying all P0 re-audit fixes (panel CV, standalone purge, strict timestamps, confirmatory permutations, and replay/artifact provenance)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import veripattern
from veripattern.registry import ExperimentRegistry
from veripattern.registry.experiments import register_estimator_factory
from veripattern.trainguard import TrainingSession
from veripattern.transfer.engine import PanelTimeSeriesSplit


def _make_unequal_panel_df(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    specs = [
        ("cust_A", [0, 1, 2, 3, 4, 5, 6, 7]),
        ("cust_B", [0, 1, 3, 5, 6, 7]),  # missing periods 2 & 4
        ("cust_C", [2, 3, 4, 5, 6]),  # shorter history
        ("cust_D", [0, 1, 2, 4, 5, 7]),
    ]
    base_ts = pd.Timestamp("2026-01-01")
    for cid, months in specs:
        for m in months:
            x1 = float(rng.normal())
            x2 = float(rng.normal())
            y = int((x1 + 0.8 * x2 + rng.normal(0, 0.3)) > 0)
            rows.append(
                {
                    "customer_id": cid,
                    "timestamp": base_ts + pd.Timedelta(days=30 * m),
                    "x1": x1,
                    "x2": x2,
                    "target": y,
                }
            )
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def test_audit_panel_cv_auto_and_grouped_walk_forward():
    df = _make_unequal_panel_df(seed=10)
    rep = veripattern.audit(
        LogisticRegression(max_iter=200, random_state=10),
        df,
        target="target",
        timestamp="timestamp",
        groups="customer_id",
        cv="auto",
        run_permutation_test=True,
        n_permutations=5,
        n_jobs=1,
    )
    assert rep.cv_strategy_used == "panel_walk_forward"
    assert rep.permutation_report is not None
    assert rep.permutation_report.permutation_strategy == "panel_block_permutation"

    # Direct PanelTimeSeriesSplit with group_isolation=True enforces BOTH chronological order & disjoint customers
    splitter = PanelTimeSeriesSplit(n_splits=3, group_isolation=True, timestamps=df["timestamp"])
    X = df[["x1", "x2"]].to_numpy()
    y = df["target"].to_numpy()
    g = df["customer_id"].to_numpy()
    ts = df["timestamp"].to_numpy()
    splits = splitter.split(X, y, groups=g)
    assert len(splits) >= 1
    for tr, te in splits:
        assert set(g[tr]).isdisjoint(set(g[te]))
        assert ts[tr].max() <= ts[te].min()


def test_audit_standalone_purged_walk_forward_and_timestamp_manifest():
    rng = np.random.default_rng(12)
    n = 48
    ts = pd.date_range("2026-01-01", periods=n, freq="D")
    end_ts = ts + pd.Timedelta(days=3)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((x1 - 0.5 * x2 + rng.normal(0, 0.25, n)) > 0).astype(int)
    df = pd.DataFrame({"ts": ts, "label_end": end_ts, "x1": x1, "x2": x2, "y": y})

    rep_purged = veripattern.audit(
        df,
        target="y",
        timestamp="ts",
        cv="purged_walk_forward",
        forecast_horizon=3,
        purge_samples=3,
        embargo_samples=1,
        label_end_times="label_end",
    )
    assert rep_purged.cv_strategy_used == "purged_walk_forward"
    assert rep_purged.purge_verified is True
    assert rep_purged.purge_samples == 3
    assert rep_purged.embargo_samples == 1

    # Unverified purge warning when no purge_samples / label_end_times / horizon supplied
    rep_unpurged = veripattern.audit(
        df.drop(columns=["label_end"]),
        target="y",
        timestamp="ts",
        cv="purged_walk_forward",
    )
    assert rep_unpurged.purge_verified is False
    assert any("Purging not verified" in f for f in rep_unpurged.pipeline_findings)

    # Unsorted timestamps blocked in strict mode unless sort_timestamps=True
    df_shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    with pytest.raises(ValueError, match="not monotonically sorted"):
        veripattern.audit(df_shuffled, target="y", timestamp="ts", strict_timestamps=True, sort_timestamps=False)

    rep_sorted = veripattern.audit(
        df_shuffled,
        target="y",
        timestamp="ts",
        sort_timestamps=True,
        label_end_times="label_end",
    )
    assert rep_sorted.timestamp_manifest["sorted_by_veripattern"] is True
    assert rep_sorted.timestamp_manifest["original_row_ids_preserved"] is True


def test_confirmatory_permutations_vs_screening_and_signal_separation():
    rng = np.random.default_rng(77)
    # Pure noise features -> weak/no signal, zero contamination
    X_noise = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    y_noise = rng.integers(0, 2, size=40)

    rep_screen = veripattern.audit(
        LogisticRegression(max_iter=200, random_state=77),
        X_noise,
        y_noise,
        non_temporal=True,
        independent_entities=True,
        run_permutation_test=True,
        n_permutations=38,
        adaptive_stop=True,
        n_jobs=1,
    )
    assert rep_screen.permutation_report is not None
    assert rep_screen.permutation_report.evidence_tier == "screening"
    assert rep_screen.permutation_report.is_confirmatory is False
    assert rep_screen.permutation_report.contamination_suspected is False
    assert rep_screen.permutation_report.passed is True
    assert rep_screen.permutation_report.signal_beyond_null is False

    # Confirmatory profile disables adaptive early stopping and runs >= 199 permutations
    X_sig = rng.normal(size=(60, 3))
    y_sig = ((1.5 * X_sig[:, 0] - 0.8 * X_sig[:, 1] + rng.normal(0, 0.2, 60)) > 0).astype(int)
    rep_conf = veripattern.audit(
        LogisticRegression(max_iter=200, random_state=77),
        pd.DataFrame(X_sig, columns=["a", "b", "c"]),
        y_sig,
        non_temporal=True,
        independent_entities=True,
        profile="confirmatory",
        adaptive_stop=True,  # ignored in confirmatory profile
        n_jobs=1,
    )
    assert rep_conf.permutation_report is not None
    assert rep_conf.permutation_report.n_permutations >= 199
    assert rep_conf.permutation_report.stopped_early is False
    assert rep_conf.permutation_report.evidence_tier == "confirmatory"
    assert rep_conf.permutation_report.is_confirmatory is True
    assert rep_conf.permutation_report.signal_beyond_null is True


class _CustomNoFactoryEst(BaseEstimator, ClassifierMixin):
    def __init__(self, scale_factor: float = 1.0) -> None:
        self.scale_factor = scale_factor

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self._mean_ = float(np.mean(X[:, 0]))
        return self

    def predict(self, X):
        return np.where(X[:, 0] * self.scale_factor > self._mean_, self.classes_[-1], self.classes_[0])


def test_experiment_artifact_separation_and_replay_status(tmp_path):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 3))
    y = ((X[:, 0] + rng.normal(0, 0.3, 60)) > 0).astype(int)
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["y"] = y

    reg = ExperimentRegistry(tmp_path / "exp.db")

    # 1. Pipeline with typed hyperparameters & no saved artifact -> model_artifact_ref/uri must remain None
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=300, random_state=5))])
    rep1 = veripattern.analyze(
        df,
        target="y",
        estimator=pipe,
        discover=False,
        non_temporal=True,
        independent_entities=True,
        registry=reg,
        experiment_name="typed-pipe",
    )
    rec1 = reg.get_experiment(rep1.experiment_id)
    assert rec1 is not None
    assert rec1.model_artifact_ref is None
    assert rec1.model_artifact_uri is None
    assert rec1.model_artifact_sha256 is None
    assert rec1.nested_pipeline_params.get("lr__C") == 0.5

    # 2. Built-in LogisticRegression reconstructs cleanly as EXACT_MODEL_REPLAY
    rep2 = veripattern.analyze(
        df,
        target="y",
        estimator=LogisticRegression(C=0.25, max_iter=300, random_state=5),
        discover=False,
        non_temporal=True,
        independent_entities=True,
        registry=reg,
        experiment_name="builtin-lr",
    )
    rec2 = reg.get_experiment(rep2.experiment_id)
    assert rec2 is not None
    assert isinstance(rec2.hyperparameters.get("C"), float)
    replay_ok = reg.replay(rep2.experiment_id, df)
    assert replay_ok["replay_status"] == "EXACT_MODEL_REPLAY"
    assert replay_ok["exact_model_reproduced"] is True

    # 3. Unregistered custom estimator marks replay as INCOMPLETE (never claims exact reproduction)
    rep3 = veripattern.analyze(
        df,
        target="y",
        estimator=_CustomNoFactoryEst(scale_factor=2.0),
        discover=False,
        non_temporal=True,
        independent_entities=True,
        registry=reg,
        experiment_name="custom-no-factory",
    )
    replay_inc = reg.replay(rep3.experiment_id, df)
    assert replay_inc["replay_status"] == "INCOMPLETE"
    assert replay_inc["exact_model_reproduced"] is False
    assert replay_inc["incomplete_reasons"]

    # 4. Once registered, custom factory allows EXACT_MODEL_REPLAY
    register_estimator_factory("_CustomNoFactoryEst", _CustomNoFactoryEst)
    replay_reg = reg.replay(rep3.experiment_id, df)
    assert replay_reg["replay_status"] == "EXACT_MODEL_REPLAY"
    assert replay_reg["exact_model_reproduced"] is True

    reg.close()


def test_trainguard_verify_and_export_aliases(tmp_path):
    rng = np.random.default_rng(9)
    X_tr = rng.normal(size=(80, 4))
    y_tr = ((X_tr[:, 0] + rng.normal(0, 0.3, 80)) > 0).astype(int)
    X_te = rng.normal(size=(24, 4))
    y_te = ((X_te[:, 0] + rng.normal(0, 0.3, 24)) > 0).astype(int)

    session = TrainingSession(task="classification", target="y", policy="strict", seed=9)
    session.prepare(X_tr, y_tr, X_test=X_te, y_test=y_te)
    session.fit(LogisticRegression(max_iter=200, random_state=9))
    rep = session.verify()
    assert rep.overall_verdict in ("PASS", "WARN")
    out = session.export(tmp_path / "mev-alias")
    assert (out / "model-card.json").is_file()
