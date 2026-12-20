import hashlib
import json

import pytest

from veripattern.evidence_card import (
    EvidenceItem,
    build_evidence_card,
    items_from_dvc_lock,
    items_from_mlflow_run,
    render_card_html,
)
from veripattern.text_audit import audit_image_overlap, audit_text_overlap, compare_training_configs

TRAIN = [
    "the quick brown fox jumps over the lazy dog near the river bank today",
    "machine learning models must be evaluated on data they never saw during training",
]


def test_text_overlap_detects_near_duplicate_and_hides_text():
    evaluation = ["Machine learning models must be evaluated on data they never saw during training!",
                  "completely different sentence about cooking pasta with fresh tomato sauce tonight"]
    report = audit_text_overlap(TRAIN, evaluation, threshold=0.7)
    assert report.verdict == "BLOCK"
    assert [(p.reference_index, p.candidate_index) for p in report.pairs] == [(1, 0)]
    assert "pasta" not in report.model_dump_json()
    assert audit_text_overlap(TRAIN, evaluation[1:]).verdict == "PASS"


def test_text_overlap_rejects_missing_values_and_bad_threshold():
    with pytest.raises(ValueError, match="only strings"):
        audit_text_overlap(TRAIN, [None])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="threshold"):
        audit_text_overlap(TRAIN, TRAIN, threshold=0)
    assert audit_text_overlap(TRAIN, [], min_rows=1).verdict == "INSUFFICIENT_EVIDENCE"


def test_config_drift_blocks_changed_and_flags_missing():
    base = {"base_model": "m", "base_model_revision": "abc", "tokenizer_revision": "t1"}
    assert compare_training_configs(base, dict(base)).verdict == "PASS"
    assert compare_training_configs(base, {**base, "tokenizer_revision": "t2"}).verdict == "BLOCK"
    assert compare_training_configs(base, {"base_model": "m"}).verdict == "INSUFFICIENT_EVIDENCE"
    assert compare_training_configs({}, {}).verdict == "INSUFFICIENT_EVIDENCE"


def test_image_overlap_finds_resized_copy(tmp_path):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    other = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base.save(tmp_path / "a" / "x.png")
    base.resize((128, 128)).save(tmp_path / "b" / "copy.png")
    other.save(tmp_path / "b" / "other.png")
    report = audit_image_overlap([tmp_path / "a" / "x.png"], sorted((tmp_path / "b").glob("*.png")), max_hamming=6)
    assert report.verdict == "BLOCK" and len(report.pairs) == 1
    assert report.pairs[0].candidate_index == 0


def test_evidence_card_records_missing_sections_and_failures(tmp_path):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"weights")
    card = build_evidence_card("m", "1", [EvidenceItem(section="leakage", name="gate", status="verified")],
                               artifact=artifact)
    assert card.overall == "incomplete"
    assert {i.section for i in card.items if i.status == "missing"} >= {"fairness", "robustness"}
    assert card.artifact_sha256 == hashlib.sha256(b"weights").hexdigest()
    failed = build_evidence_card("m", "1", [EvidenceItem(section="leakage", name="gate", status="failed")])
    assert failed.overall == "failed"
    with pytest.raises(ValueError, match="Unknown sections"):
        build_evidence_card("m", "1", [EvidenceItem(section="vibes", name="x", status="verified")])
    page = render_card_html(build_evidence_card("<script>", "1", []))
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_dvc_and_mlflow_ingestion(tmp_path):
    pytest.importorskip("yaml")
    lock = tmp_path / "dvc.lock"
    lock.write_text("schema: '2.0'\nstages:\n  prep:\n    deps:\n    - path: raw.csv\n      md5: abc123\n", encoding="utf-8")
    assert items_from_dvc_lock(lock)[0].detail == "abc123"
    run = tmp_path / "run"
    (run / "params").mkdir(parents=True)
    (run / "metrics").mkdir()
    (run / "params" / "lr").write_text("0.01", encoding="utf-8")
    (run / "metrics" / "acc").write_text("1 0.5 0\n2 0.9 1\n", encoding="utf-8")
    by_name = {i.name: i for i in items_from_mlflow_run(run)}
    assert by_name["lr"].detail == "0.01" and by_name["acc"].detail == "0.9"
    with pytest.raises(ValueError, match="not an MLflow"):
        items_from_mlflow_run(tmp_path)


def test_cli_commands(tmp_path):
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app

    (tmp_path / "train.json").write_text(json.dumps([{"text": t} for t in TRAIN]), encoding="utf-8")
    (tmp_path / "eval.json").write_text(json.dumps([{"text": TRAIN[0]}]), encoding="utf-8")
    runner = CliRunner()
    args = ["text-overlap", str(tmp_path / "train.json"), str(tmp_path / "eval.json")]
    assert runner.invoke(app, args).exit_code == 1
    assert runner.invoke(app, [*args, "--report-only"]).exit_code == 0
    assert runner.invoke(app, [*args, "--column", "typo"]).exit_code == 2

    (tmp_path / "a.json").write_text('{"base_model": "m"}', encoding="utf-8")
    (tmp_path / "b.json").write_text('{"base_model": "n"}', encoding="utf-8")
    assert runner.invoke(app, ["llm-config-check", str(tmp_path / "a.json"), str(tmp_path / "b.json")]).exit_code == 1

    out = tmp_path / "card.html"
    result = runner.invoke(app, ["evidence-card", "--name", "m", "--version", "1", "--html", str(out)])
    assert result.exit_code == 0 and "incomplete" in out.read_text(encoding="utf-8")

    base, cur = tmp_path / "base.json", tmp_path / "cur.json"
    base.write_text(json.dumps([{"a": 1, "b": 2}] * 5), encoding="utf-8")
    cur.write_text(json.dumps([{"a": 1}] * 5), encoding="utf-8")
    assert runner.invoke(app, ["dataset-readiness", str(base), str(cur)]).exit_code == 1
    assert runner.invoke(app, ["dataset-readiness", str(base), str(cur), "--report-only"]).exit_code == 0
