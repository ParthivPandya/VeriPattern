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

## Drift by feature, day and rolling window, plus outcome drift

```python
vp.feature_drift(reference_df, current_df)                     # KS (numeric) / chi-square (categorical), BH-adjusted
vp.outcome_rate_drift(ref_pnl, cur_pnl)                        # win rate (z-test) and mean P&L (Welch t-test)
vp.drift_by_day(features, days, pnl, reference_days=20)        # every later day vs the first 20 days
vp.rolling_drift(features, pnl, window=200, step=200)          # each window vs the first window
```

Each window is compared with one fixed reference, with false-discovery control across features inside a window only.
Many windows means many tests, so treat isolated flags as leads.

## Cross-index expectancy and a share verdict

```python
rep = vp.cross_index_expectancy({"NIFTY": df1, "BANKNIFTY": df2}, rule, pnl="pnl", day="day",
                                source="NIFTY", cost=52)
rep.verdict   # "share" | "do_not_share" | "inconclusive"
rep.reasons   # e.g. ["source_not_promoted:..."], ["insufficient_evidence_on:BANKNIFTY"]
```

The same frozen rule is evaluated on every index against the evidence bar (cost may be per index). A target holds
only if it has enough trades and days, positive net expectancy, a day-clustered interval above zero and a
Benjamini-Hochberg-adjusted permutation p-value at or below alpha.

## One-call report bundle

```python
vp.export_report_bundle("audit.json", "evidence/", data=df, private_pem=pem, signer_id="me")
vp.verify_evidence_bundle("evidence/", public_pem=pub)
```

Copies the report (and optional `extra_files`), records the data SHA-256 (file path, DataFrame or array), the git
commit with a dirty flag (null when git is unavailable, listed under `limitations`), checksums, and an optional
Ed25519 signature. Files outside the checksum list are not covered.

## Intraday sequence windows

```python
w = vp.build_intraday_windows(bars, timestamp="ts", features=["px", "vol"], lookback=6,
                              label_horizon="15min", max_gap="5min", require_label_in_session=True)
folds = vp.TradingDaySplit(n_splits=5, label_horizon="15min").split(w.X, timestamps=w.timestamps,
                                                                   label_end_times=w.label_end_times)
```

Each window holds the `lookback` bars up to a decision bar, all from one session. Decision bars with too little
same-session history, windows with a gap over `max_gap`, and (optionally) windows whose label would end after the
session's last bar are dropped, and the counts are reported. `X` has shape `(windows, lookback, features)`.

## Command line

`veripattern trading split | rule-evidence | drift | cross-index | bundle`. Rules are pandas expressions, for example
`--rule "signal > 0.5 and minute < 660"`. The expression is evaluated by pandas in your process, so run only
expressions you trust. `rule-evidence`, `drift` and `cross-index` exit 1 when the bar is not met, drift is found or the
verdict is `do_not_share`; `--report-only` always exits 0. The hypothesis registry is Python-only, because it fingerprints
function source.

`cross_index_expectancy` and `build_intraday_windows` are also available from `veripattern.validation` (resolved
lazily to avoid a circular import).

All eight gaps raised from the trading-research use are now covered. Not built: sequence models themselves, and
exchange-calendar awareness (sessions are calendar days in `session_tz`).