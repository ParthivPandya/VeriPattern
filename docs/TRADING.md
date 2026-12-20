# Time-series and trading validation

Tools for intraday and trading research, where a plain accuracy score or a row-level split can hide leakage and costs.

## Trading-day splits

```python
from veripattern import TradingDaySplit

cv = TradingDaySplit(n_splits=5, label_horizon="15min", embargo_days=1, min_train_days=20, session_tz="Asia/Kolkata")
splits = cv.split(X, timestamps=ts)          # optional: label_end_times=...
print(cv.last_meta_)                          # days, folds, purged_rows
```

- Whole trading days stay on one side: a same-day row never lands in both train and test.
- Folds are walk-forward; train days always precede test days, with `embargo_days` whole days between them.
- Training rows whose label is still unknown at the first test timestamp are purged, using `label_horizon` or explicit `label_end_times`.
- Too few days for the requested folds raises an error instead of producing thin folds.

## Cost-aware placebo test

```python
from veripattern import cost_aware_placebo

report = cost_aware_placebo(X, outcome, splits=splits, day=day, cost=52.0, unit="INR", long_only=False)
print(report.verdict, report.net_expectancy, report.reasons)
```

`outcome` is the gross result of taking the long side of each row. The model predicts direction; each taken trade pays `cost` in the same unit as `outcome` (for example INR per round trip, or 6 for 6 bps). The report gives:

- gross and net-after-cost expectancy per trade, and a day-clustered bootstrap interval;
- shuffled-label, time-shifted-label and random-entry nulls, each scored on net expectancy (not accuracy);
- an evidence bar (`min_trades=60`, `min_days=20` by default) and the reasons for any failure.

These are observed estimates on the data you supply. They are not a trading recommendation, and passing is not a claim of future profit. It does not yet include false-discovery control across many candidate rules.

## Audit inputs: `split=` and `unlock_plan`

```python
from veripattern import audit, unlock_plan

report = audit(df, y, split=(train_idx, test_idx), timestamps=ts, groups=day)   # pre-computed split
print(unlock_plan(report).to_text())  # which input unlocks which not-evaluated check
```

`split=` slices the data, target, groups, timestamps and label end times into train and evaluation parts, so the overlap and adversarial checks run on your actual split. It cannot be combined with `test_data=`. `unlock_plan` groups the `not_evaluated` checks by the input that would unlock them.

## Not built yet

Rule-level evidence bar with false-discovery control and a frozen hypothesis registry, boolean-rule counterexample search, one-call evidence-bundle export for arbitrary reports, per-feature and rolling drift with outcome-rate drift, and per-index transfer expectancy.
