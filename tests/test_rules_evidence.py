import json

import numpy as np
import pandas as pd
import pytest

from veripattern import (
    EvidenceBar,
    HypothesisRegistry,
    evaluate_rule,
    evaluate_rule_family,
    falsify_rule,
    rule_counterexamples,
)


def _market(days=60, per_day=10, seed=0):
    rng = np.random.default_rng(seed)
    n = days * per_day
    frame = pd.DataFrame({
        "minute": np.tile(np.arange(per_day) * 30 + 555, days),
        "side": rng.choice(["CE", "PE"], n),
        "signal": rng.normal(size=n),
    })
    day = np.repeat(pd.date_range("2024-01-01", periods=days).to_numpy(), per_day)
    outcome = 0.8 * frame["signal"].to_numpy() + rng.normal(scale=1.0, size=n)
    return frame, outcome, day


# Module-level rules so inspect.getsource gives stable fingerprints.
def strong_rule(d):
    return (d["signal"] > 0.5).to_numpy()


def noise_rule(d):
    return (d["minute"] % 60 == 15).to_numpy()


def test_evidence_bar_promotes_real_edge_and_rejects_noise_and_thin_samples():
    frame, outcome, day = _market()
    bar = EvidenceBar(n_permutations=300, n_bootstrap=300)
    good = evaluate_rule(strong_rule, frame, outcome, day=day, cost=0.1, bar=bar)
    assert good.promoted, good.failed
    bad = evaluate_rule(noise_rule, frame, outcome, day=day, cost=0.1, bar=bar)
    assert not bad.promoted and "positive_net_expectancy" in bad.failed or "permutation_test" in bad.failed
    thin = evaluate_rule(lambda d: np.arange(len(d)) < 10, frame, outcome, day=day, bar=bar)
    assert "enough_trades" in thin.failed
    with pytest.raises(ValueError, match="boolean"):
        evaluate_rule(lambda d: d["signal"].to_numpy(), frame, outcome, day=day)


def test_family_fdr_control_blocks_lucky_rule_among_many_tries():
    frame, outcome, day = _market(seed=1)
    rng = np.random.default_rng(5)
    rules = {f"r{i}": rng.random(len(frame)) < 0.2 for i in range(30)}
    results = evaluate_rule_family(rules, frame, outcome, day=day, bar=EvidenceBar(n_permutations=200, n_bootstrap=200))
    assert all(r.adjusted_p is not None for r in results)
    assert not any(r.promoted for r in results)


def test_registry_freezes_hypotheses_and_detects_tampering(tmp_path):
    frame, outcome, day = _market()
    reg = HypothesisRegistry(tmp_path / "hyp.jsonl")
    bar = EvidenceBar(n_permutations=200, n_bootstrap=200)
    reg.register("strong", strong_rule, description="signal above 0.5", cost=0.1, bar=bar)
    reg.register("noise", noise_rule, description="every 60 minutes", cost=0.1, bar=bar)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("strong", strong_rule, description="again")
    with pytest.raises(ValueError, match="never registered"):
        reg.evaluate({"strong": strong_rule, "noise": noise_rule, "extra": noise_rule}, frame, outcome, day=day)
    with pytest.raises(ValueError, match="omitting them"):
        reg.evaluate({"strong": strong_rule}, frame, outcome, day=day)
    with pytest.raises(ValueError, match="changed after registration"):
        reg.evaluate({"strong": noise_rule, "noise": noise_rule}, frame, outcome, day=day)
    results = {r.name: r for r in reg.evaluate({"strong": strong_rule, "noise": noise_rule}, frame, outcome, day=day)}
    assert results["strong"].promoted and not results["noise"].promoted
    assert reg.verify() == []

    lines = (tmp_path / "hyp.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[0])
    entry["payload"]["description"] = "edited after the fact"
    lines[0] = json.dumps(entry, sort_keys=True)
    (tmp_path / "hyp.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert reg.verify()
    with pytest.raises(ValueError, match="hash chain"):
        reg.evaluate({"strong": strong_rule, "noise": noise_rule}, frame, outcome, day=day)


def test_rule_counterexamples_finds_losing_slice_and_engine_bridge_runs():
    frame, outcome, day = _market(seed=2)
    outcome = outcome.copy()
    losing = (frame["side"] == "PE").to_numpy()
    outcome[losing] = -np.abs(outcome[losing]) - 0.5
    rule = lambda d: (d["signal"] > 0.0).to_numpy()
    report = rule_counterexamples(rule, frame, outcome, day=day, cost=0.0, min_trades=20)
    assert any(c.slice == "side=PE" for c in report.counterexamples) or report.overall_net_expectancy <= 0
    clean_frame, clean_out, clean_day = _market(seed=3)
    ok = rule_counterexamples(strong_rule, clean_frame, clean_out, day=clean_day, cost=0.0, min_trades=40,
                              slice_columns=["side"])
    assert ok.slices_tested >= 4 and ok.holds_across_slices
    fal = falsify_rule(rule, clean_frame, clean_out, name="signal_positive")
    assert fal.pattern_id and fal.slices_tested
