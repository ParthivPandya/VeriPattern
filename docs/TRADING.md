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

## Rule evidence bar and hypothesis registry

```python
import veripattern as vp

bar = vp.EvidenceBar(min_trades=60, min_days=20, alpha=0.05)
result = vp.evaluate_rule(lambda d: (d["minute"] < 660).to_numpy(), frame, pnl, day=days, cost=52, bar=bar)
result.promoted, result.failed
```

A rule (any function returning a boolean mask) is promoted only if it passes: enough trades, enough distinct days,
positive net expectancy after cost, a day-clustered bootstrap lower bound above zero, a permutation test against random
same-size entries, and Benjamini-Hochberg false-discovery control across every rule tried
(`evaluate_rule_family`).

`HypothesisRegistry(path)` freezes hypotheses before results are seen. It is an append-only, hash-chained JSONL log:
`register(name, rule, ...)` stores the rule's source fingerprint, and `evaluate(rules, ...)` refuses unregistered rules,
rules edited after registration, omitted hypotheses (so failures cannot be dropped), and a tampered chain. FDR is
applied over the whole registered family. It is tamper-evident, not a signature, and a user with write access can still
rewrite the entire file.

## Counterexample search for a plain rule

`rule_counterexamples(rule, frame, pnl, day=days, cost=...)` slices by early/late half, weekday, categorical levels and
numeric quartiles and reports slices where net expectancy is not positive although the overall is.
`falsify_rule(rule, frame, outcome)` runs the same rule through `FalsificationEngine` (numeric columns only);
`rule_to_pattern` builds the `PatternDefinition` and detector if you need them directly.

## Not built yet

One-call evidence-bundle export for arbitrary reports, per-feature and rolling drift with outcome-rate drift, and
per-index transfer expectancy.