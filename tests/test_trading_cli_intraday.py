import json

import numpy as np
import pandas as pd
import pytest

import veripattern.validation as vv
from veripattern import TradingDaySplit, build_intraday_windows


def _bars(days=12, per_day=20, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.concat([pd.Series(pd.date_range(f"2024-03-{d + 1:02d} 09:15", periods=per_day, freq="5min"))
                    for d in range(days)], ignore_index=True)
    return pd.DataFrame({"ts": ts, "px": rng.normal(size=len(ts)), "vol": rng.random(len(ts))})


def test_intraday_windows_stay_in_session_and_split_by_whole_days():
    bars = _bars()
    w = build_intraday_windows(bars, timestamp="ts", features=["px", "vol"], lookback=6, label_horizon="15min",
                               require_label_in_session=True)
    assert w.X.shape[1:] == (6, 2)
    assert w.dropped_short_history == 12 * 5 and w.dropped_horizon_overflow == 12 * 3
    assert (w.days == w.timestamps.dt.normalize()).all()
    first = bars.loc[w.row_index[0] - 5, "px"]
    assert w.X[0][0][0] == first
    for k in (0, len(w.X) // 2, len(w.X) - 1):  # every window lies inside one session
        rows = np.arange(w.row_index[k] - 5, w.row_index[k] + 1)
        assert bars.ts.iloc[rows].dt.normalize().nunique() == 1
    folds = TradingDaySplit(n_splits=3, label_horizon="15min").split(w.X, timestamps=w.timestamps,
                                                                    label_end_times=w.label_end_times)
    for tr, te in folds:
        assert not set(w.days.iloc[tr]) & set(w.days.iloc[te])


def test_intraday_gap_filter():
    bars = _bars(days=2).drop(index=[5]).reset_index(drop=True)
    w = build_intraday_windows(bars, timestamp="ts", features=["px"], lookback=4, max_gap="5min")
    assert w.dropped_gaps > 0


def test_cross_index_exports_from_validation_package():
    assert callable(vv.cross_index_expectancy) and callable(vv.build_intraday_windows)


def _trades(seed, edge, days=40, per_day=8):
    rng = np.random.default_rng(seed)
    n = days * per_day
    sig = rng.normal(size=n)
    return pd.DataFrame({"sig": sig, "day": np.repeat(np.arange(days), per_day), "pnl": edge * sig + rng.normal(size=n)})


def test_cli_trading_commands(tmp_path):
    runner = pytest.importorskip("typer.testing").CliRunner()
    from veripattern.cli.main import app

    a, b, bad = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "bad.csv"
    _trades(1, 1.0).to_csv(a, index=False)
    _trades(2, 1.0).to_csv(b, index=False)
    _trades(3, -1.0).to_csv(bad, index=False)
    common = ["--rule", "sig > 0.3", "--pnl", "pnl", "--day", "day"]
    res = runner.invoke(app, ["trading", "rule-evidence", str(a), *common, "--cost", "0.1", "--n-permutations", "200",
                              "--n-bootstrap", "200", "--min-trades", "30", "--min-days", "10"])
    assert res.exit_code == 0 and json.loads(res.output)["promoted"] is True
    res = runner.invoke(app, ["trading", "rule-evidence", str(bad), *common, "--n-permutations", "100",
                              "--n-bootstrap", "100", "--min-trades", "30", "--min-days", "10"])
    assert res.exit_code == 1
    assert runner.invoke(app, ["trading", "rule-evidence", str(bad), *common, "--n-permutations", "100",
                               "--n-bootstrap", "100", "--report-only"]).exit_code == 0
    res = runner.invoke(app, ["trading", "cross-index", f"A={a}", f"B={bad}", "--source", "A", *common,
                              "--min-trades", "30", "--min-days", "10"])
    assert res.exit_code == 1 and json.loads(res.output)["verdict"] == "do_not_share"
    assert runner.invoke(app, ["trading", "cross-index", f"A={a}", "oops", "--source", "A", *common]).exit_code != 0
    res = runner.invoke(app, ["trading", "drift", str(a), "--day", "day", "--outcome", "pnl", "--reference-days", "10"])
    assert res.exit_code in (0, 1) and "windows" in json.loads(res.output)
    bars = tmp_path / "bars.csv"
    _bars().to_csv(bars, index=False)
    res = runner.invoke(app, ["trading", "split", str(bars), "--timestamp", "ts", "--horizon", "15min",
                              "--n-splits", "3"])
    assert res.exit_code == 0 and len(json.loads(res.output)["folds"]) == 3
    rep = tmp_path / "r.json"
    rep.write_text("{}", encoding="utf-8")
    res = runner.invoke(app, ["trading", "bundle", str(rep), str(tmp_path / "bundle"), "--data", str(a)])
    assert res.exit_code == 0 and (tmp_path / "bundle" / "checksums.sha256").is_file()
