"""Intraday sequence windows that never cross a trading session and carry their own label end times."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class IntradayWindows(BaseModel):
    """Windowed sequence data. ``X`` has shape (n_windows, lookback, n_features)."""

    model_config = {"arbitrary_types_allowed": True}

    X: Any
    row_index: Any = Field(description="Row position of the last bar (the decision bar) in each window.")
    timestamps: Any = Field(description="Timestamp of the decision bar for each window.")
    label_end_times: Any = Field(description="Decision timestamp plus the label horizon.")
    days: Any
    dropped_short_history: int = 0
    dropped_gaps: int = 0
    dropped_horizon_overflow: int = 0
    note: str = ("Windows stay inside one session. Pass timestamps and label_end_times to TradingDaySplit so whole "
                 "days stay in one fold and labels still open at the test start are purged.")


def build_intraday_windows(data: pd.DataFrame, *, timestamp: str, features: list[str], lookback: int,
                           label_horizon: str | pd.Timedelta | None = None, max_gap: str | pd.Timedelta | None = None,
                           stride: int = 1, session_tz: str | None = None,
                           require_label_in_session: bool = False) -> IntradayWindows:
    """Turn ordered bars into per-session lookback windows.

    A window ends at a decision bar and contains the ``lookback`` bars up to and including it, all from the same session.
    Decision bars with fewer than ``lookback`` earlier bars in their session are dropped. Windows containing a gap longer
    than ``max_gap`` between consecutive bars are dropped. With ``require_label_in_session`` windows whose label
    (decision time + ``label_horizon``) would end after the session's last bar are dropped, so no label depends on
    the next day.
    """
    if lookback < 1 or stride < 1:
        raise ValueError("lookback and stride must be >= 1.")
    missing = [c for c in [timestamp, *features] if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}.")
    if require_label_in_session and label_horizon is None:
        raise ValueError("require_label_in_session needs label_horizon.")
    ts = pd.to_datetime(data[timestamp])
    if ts.isna().any():
        raise ValueError("timestamps contain unparseable or missing values.")
    local = ts.dt.tz_convert(session_tz) if session_tz and ts.dt.tz is not None else ts
    day = local.dt.normalize()
    horizon = pd.Timedelta(label_horizon) if label_horizon is not None else pd.Timedelta(0)
    gap = pd.Timedelta(max_gap) if max_gap is not None else None
    values = data[features].to_numpy(float)
    ts_np = ts.to_numpy()
    X: list[np.ndarray] = []
    rows: list[int] = []
    short = gaps = overflow = 0
    for idx in day.groupby(day, sort=True).indices.values():
        idx = np.asarray(idx)[np.argsort(ts_np[np.asarray(idx)], kind="stable")]
        session_end = ts_np[idx[-1]]
        for k in range(0, len(idx), stride):
            if k + 1 < lookback:
                short += 1
                continue
            win = idx[k + 1 - lookback: k + 1]
            if gap is not None and lookback > 1 and (np.diff(ts_np[win]) > np.timedelta64(gap)).any():
                gaps += 1
                continue
            if require_label_in_session and ts_np[idx[k]] + np.timedelta64(horizon) > session_end:
                overflow += 1
                continue
            X.append(values[win])
            rows.append(int(idx[k]))
    order = np.argsort(rows, kind="stable")
    rows_arr = np.asarray(rows, dtype=int)[order]
    Xa = np.stack([X[i] for i in order]) if X else np.empty((0, lookback, len(features)))
    dec_ts = ts.iloc[rows_arr].reset_index(drop=True)
    return IntradayWindows(X=Xa, row_index=rows_arr, timestamps=dec_ts, label_end_times=dec_ts + horizon,
                           days=day.iloc[rows_arr].reset_index(drop=True), dropped_short_history=short,
                           dropped_gaps=gaps, dropped_horizon_overflow=overflow)
