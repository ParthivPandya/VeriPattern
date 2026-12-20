import json

import numpy as np
import pandas as pd
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from veripattern import (
    EvidenceBar,
    cross_index_expectancy,
    drift_by_day,
    export_report_bundle,
    feature_drift,
    hash_data,
    outcome_rate_drift,
    rolling_drift,
)
from veripattern.evidence.bundle import verify_evidence_bundle


def _frame(days=40, per_day=10, shift_from=None, seed=0):
    rng = np.random.default_rng(seed)
    n = days * per_day
    day = np.repeat(np.arange(days), per_day)
    stable = rng.normal(size=n)
    moving = rng.normal(size=n) + (np.where(day >= shift_from, 2.0, 0.0) if shift_from else 0.0)
    pnl = rng.normal(size=n) + (np.where(day >= shift_from, -1.5, 0.5) if shift_from else 0.5)
    return pd.DataFrame({"stable": stable, "moving": moving, "kind": rng.choice(["a", "b"], n), "day": day, "pnl": pnl})


def test_feature_drift_flags_only_the_shifted_feature_and_handles_categories():
    f = _frame(shift_from=20)
    f = f.drop(columns=["day", "pnl"])
    old, new = f.iloc[:200], f.iloc[200:]
    rep = feature_drift(old, new)
    assert rep.drifted_features == ["moving"]
    cat_ref = pd.DataFrame({"k": ["a"] * 50 + ["b"] * 50})
    cat_cur = pd.DataFrame({"k": ["a"] * 95 + ["b"] * 5})
    assert feature_drift(cat_ref, cat_cur).drifted_features == ["k"]


def test_outcome_rate_drift_detects_win_rate_and_pnl_change():
    rng = np.random.default_rng(1)
    rep = outcome_rate_drift(rng.normal(0.5, 1, 400), rng.normal(-0.5, 1, 400))
    assert rep.win_rate_drifted and rep.mean_drifted and rep.drifted
    assert not outcome_rate_drift(rng.normal(0.5, 1, 400), rng.normal(0.5, 1, 400)).drifted
    with pytest.raises(ValueError):
        outcome_rate_drift([1, 2], [1, 2])


def test_drift_by_day_and_rolling_locate_the_change():
    f = _frame(shift_from=30)
    rep = drift_by_day(f.drop(columns=["day", "pnl"]), f.day, f.pnl, reference_days=20)
    late = [w for w in rep.windows if int(w.label) >= 30]
    assert sum(w.drifted for w in late) >= 8 and sum(w.drifted for w in rep.windows if int(w.label) < 30) <= 2
    roll = rolling_drift(f.drop(columns=["day"]), f.pnl, window=100, step=100)
    assert roll.windows[-1].drifted and "moving" in roll.windows[-1].feature_drift.drifted_features
    with pytest.raises(ValueError):
        drift_by_day(f, f.day, reference_days=100)


def _index(seed, edge, days=60, per_day=10):
    rng = np.random.default_rng(seed)
    n = days * per_day
    sig = rng.normal(size=n)
    return pd.DataFrame({"sig": sig, "day": np.repeat(np.arange(days), per_day),
                         "pnl": edge * sig + rng.normal(size=n)})


def rule(d):
    return (d["sig"] > 0.3).to_numpy()


def test_cross_index_expectancy_verdicts():
    bar = EvidenceBar(n_permutations=200, n_bootstrap=200)
    good = {"A": _index(1, 0.9), "B": _index(2, 0.9), "C": _index(3, 0.9)}
    rep = cross_index_expectancy(good, rule, pnl="pnl", day="day", source="A", cost=0.1, bar=bar)
    assert rep.verdict == "share" and rep.share_rate == 1.0
    bad = {"A": _index(1, 0.9), "B": _index(2, -0.9), "C": _index(3, -0.9)}
    rep = cross_index_expectancy(bad, rule, pnl="pnl", day="day", source="A", cost=0.1, bar=bar)
    assert rep.verdict == "do_not_share" and rep.reasons
    thin = {"A": _index(1, 0.9), "B": _index(2, 0.9, days=5, per_day=4)}
    assert cross_index_expectancy(thin, rule, pnl="pnl", day="day", source="A", bar=bar).verdict == "inconclusive"
    with pytest.raises(ValueError):
        cross_index_expectancy(good, rule, pnl="pnl", day="day", source="Z")


def test_report_bundle_hashes_data_verifies_signs_and_detects_tampering(tmp_path):
    report = tmp_path / "audit.json"
    report.write_text(json.dumps({"verdict": "ok"}), encoding="utf-8")
    frame = _frame()
    assert hash_data(frame) == hash_data(frame.copy()) != hash_data(frame.assign(pnl=0.0))
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    pub = key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    out = export_report_bundle(report, tmp_path / "bundle", data=frame, private_pem=pem, signer_id="me",
                               repo=tmp_path)
    meta = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert meta["data_sha256"] == hash_data(frame) and "code_version" in meta
    ok = verify_evidence_bundle(out, public_pem=pub)
    assert ok.complete and ok.integrity_verified and ok.signature_verified
    (out / "files" / "audit.json").write_text("{}", encoding="utf-8")
    bad = verify_evidence_bundle(out, public_pem=pub)
    assert not bad.integrity_verified and "files/audit.json:sha256_mismatch" in bad.checksum_mismatches
    with pytest.raises(FileNotFoundError):
        export_report_bundle(tmp_path / "missing.json", tmp_path / "x")
