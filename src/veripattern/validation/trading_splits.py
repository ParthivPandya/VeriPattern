"""Trading-aware time splits: whole sessions per fold, label-horizon purging and day embargo."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd


class TradingDaySplit:
    """Walk-forward splitter that never splits a trading day across train and test.

    Rows are grouped by session day (in ``session_tz`` when timestamps are tz-aware). Each fold tests on a block of
    consecutive days and trains on earlier days only. A training row is purged when its label is still unknown at the
    first test timestamp, using ``label_horizon`` (e.g. ``"15min"``) or explicit ``label_end_times``. ``embargo_days``
    drops whole days between train and test.
    """

    def __init__(self, *, n_splits: int = 5, label_horizon: str | pd.Timedelta | None = None,
                 embargo_days: int = 0, min_train_days: int = 1, session_tz: str | None = None) -> None:
        if n_splits < 1 or embargo_days < 0 or min_train_days < 1:
            raise ValueError("n_splits and min_train_days must be >= 1 and embargo_days >= 0.")
        self.n_splits = n_splits
        self.label_horizon = pd.Timedelta(label_horizon) if label_horizon is not None else None
        self.embargo_days = embargo_days
        self.min_train_days = min_train_days
        self.session_tz = session_tz
        self.last_meta_: dict[str, Any] = {}

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def _days(self, ts: pd.Series) -> pd.Series:
        if ts.isna().any():
            raise ValueError("timestamps contain unparseable or missing values.")
        if self.session_tz and ts.dt.tz is not None:
            ts = ts.dt.tz_convert(self.session_tz)
        return ts.dt.normalize().dt.tz_localize(None) if ts.dt.tz is not None else ts.dt.normalize()

    def split(self, X: Any, y: Any = None, groups: Any = None, *, timestamps: Any,
              label_end_times: Any | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
        ts = pd.Series(pd.to_datetime(pd.Series(timestamps).reset_index(drop=True)))
        if len(ts) != len(X):
            raise ValueError("timestamps must have one value per row.")
        if label_end_times is not None:
            ends = pd.Series(pd.to_datetime(pd.Series(label_end_times).reset_index(drop=True)))
        elif self.label_horizon is not None:
            ends = ts + self.label_horizon
        else:
            ends = ts
        day = self._days(ts)
        days = np.sort(day.unique())
        if len(days) < self.min_train_days + self.n_splits + self.embargo_days:
            raise ValueError(f"{len(days)} trading days are too few for n_splits={self.n_splits}, "
                             f"embargo_days={self.embargo_days}, min_train_days={self.min_train_days}.")
        usable = days[self.min_train_days + self.embargo_days:]
        blocks = [b for b in np.array_split(usable, self.n_splits) if len(b)]
        day_pos = {d: i for i, d in enumerate(days)}
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        purged_total = 0
        for block in blocks:
            test_mask = day.isin(block).to_numpy()
            first_test = ts[test_mask].min()
            cutoff = day_pos[block[0]] - self.embargo_days
            train_mask = (day.map(day_pos).to_numpy() < cutoff)
            leaking = train_mask & (ends.to_numpy() >= first_test.to_datetime64())
            purged_total += int(leaking.sum())
            train_mask &= ~leaking
            if not train_mask.any():
                continue
            splits.append((np.flatnonzero(train_mask), np.flatnonzero(test_mask)))
        if not splits:
            raise ValueError("No fold has any training rows after purging and embargo.")
        self.last_meta_ = {"n_days": len(days), "folds": len(splits), "purged_rows": purged_total,
                           "label_horizon": str(self.label_horizon) if self.label_horizon is not None else None,
                           "embargo_days": self.embargo_days}
        return splits

    def iter_splits(self, X: Any, **kwargs: Any) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        yield from self.split(X, **kwargs)
