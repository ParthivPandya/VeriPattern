import numpy as np
import pandas as pd
import pytest

from veripattern import TradingDaySplit, audit, cost_aware_placebo, unlock_plan


def _intraday(days=30, per_day=20, seed=0):
    rng = np.random.default_rng(seed)
    stamps = []
    for d in range(days):
        start = pd.Timestamp("2024-01-01 09:15") + pd.Timedelta(days=d)
        stamps += [start + pd.Timedelta(minutes=15 * i) for i in range(per_day)]
    return pd.Series(stamps), rng


def test_trading_day_split_never_shares_a_day_and_purges_by_horizon():
    ts, _ = _intraday()
    X = np.zeros((len(ts), 2))
    cv = TradingDaySplit(n_splits=4, label_horizon="15min", embargo_days=1, min_train_days=5)
    splits = cv.split(X, timestamps=ts)
    days = ts.dt.normalize().to_numpy()
    assert len(splits) == 4
    for train, test in splits:
        assert not set(days[train]) & set(days[test])
        assert days[train].max() < days[test].min()
        gap_days = (days[test].min() - days[train].max()) / np.timedelta64(1, "D")
        assert gap_days >= 2
    assert cv.last_meta_["folds"] == 4


def test_trading_day_split_purges_labels_that_cross_the_test_start():
    ts, _ = _intraday(days=12, per_day=4)
    X = np.zeros((len(ts), 1))
    ends = ts + pd.Timedelta(days=3)
    cv = TradingDaySplit(n_splits=2, min_train_days=3)
    plain = cv.split(X, timestamps=ts)
    purged = cv.split(X, timestamps=ts, label_end_times=ends)
    assert cv.last_meta_["purged_rows"] > 0
    assert sum(len(t) for t, _ in purged) < sum(len(t) for t, _ in plain)
    with pytest.raises(ValueError, match="too few"):
        TradingDaySplit(n_splits=10, min_train_days=5).split(X[:20], timestamps=ts[:20])


def test_cost_aware_placebo_rejects_noise_and_accepts_real_edge():
    ts, rng = _intraday(days=40, per_day=15)
    n = len(ts)
    X = rng.normal(size=(n, 3))
    day = ts.dt.normalize().to_numpy()
    splits = TradingDaySplit(n_splits=4, min_train_days=10).split(X, timestamps=ts)

    noise = rng.normal(size=n)
    bad = cost_aware_placebo(X, noise, splits=splits, day=day, cost=0.05, n_placebo=20)
    assert bad.verdict == "FAILS_COST_AWARE_PLACEBO"

    edge = 0.6 * X[:, 0] + rng.normal(scale=0.5, size=n)
    good = cost_aware_placebo(X, edge, splits=splits, day=day, cost=0.05, n_placebo=30)
    assert good.net_expectancy > 0 and good.gross_expectancy > good.net_expectancy
    assert good.verdict == "PASSES_COST_AWARE_PLACEBO", good.reasons

    costly = cost_aware_placebo(X, edge, splits=splits, day=day, cost=5.0, n_placebo=20)
    assert not costly.beats_cost_hurdle and "net expectancy after cost is not positive" in costly.reasons


def test_audit_accepts_precomputed_split_and_unlock_plan_names_missing_inputs():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = (frame["a"] + rng.normal(scale=2, size=300) > 0).astype(int).to_numpy()
    split = (np.arange(0, 200), np.arange(200, 300))
    with_split = audit(frame, y, split=split, profile="fast", n_jobs=1)
    overlap = next(c for c in with_split.leakage_report.checks if c.check_id == "train_test_overlap")
    assert overlap.status != "not_evaluated"
    without = audit(frame, y, profile="fast", n_jobs=1)
    plan = unlock_plan(without)
    assert plan.not_evaluated_checks > 0
    assert any(i.input == "X_test" and "split=" in i.how_to_supply for i in plan.items)
    assert "unlocks" in plan.to_text()
    with pytest.raises(ValueError, match="not both"):
        audit(frame, y, split=split, test_data=frame, profile="fast", n_jobs=1)
