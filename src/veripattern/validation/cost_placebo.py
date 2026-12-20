"""Cost-aware placebo tests: net-after-cost expectancy instead of accuracy.

``outcome`` is the gross result of taking the long side of each row (P&L, return or basis points). The model predicts
direction; a prediction of 1 goes long, 0 goes short (or stays flat when ``long_only``). Each taken trade pays ``cost``
in the same unit as ``outcome``. Results are observed estimates, not a trading recommendation.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor


class CostPlaceboReport(BaseModel):
    unit: str
    cost_per_trade: float
    n_trades: int
    n_days: int | None
    gross_expectancy: float
    net_expectancy: float
    net_ci_low: float | None
    net_ci_high: float | None
    shuffled_labels_mean: float
    shuffled_labels_p: float
    time_shifted_mean: float
    time_shifted_p: float
    random_entry_mean: float
    random_entry_p: float
    beats_cost_hurdle: bool
    beats_shuffled_labels: bool
    beats_time_shifted_labels: bool
    beats_random_entry: bool
    enough_evidence: bool
    verdict: str
    reasons: list[str] = Field(default_factory=list)
    summary: str


def _net(position: np.ndarray, outcome: np.ndarray, cost: float) -> np.ndarray:
    return position * outcome - cost * np.abs(position)


def _p(null: np.ndarray, real: float) -> float:
    return float((1 + int(np.sum(null >= real - 1e-12))) / (len(null) + 1))


def cost_aware_placebo(
    X: np.ndarray | pd.DataFrame,
    outcome: np.ndarray,
    *,
    splits: list[tuple[np.ndarray, np.ndarray]],
    estimator: Any = None,
    day: np.ndarray | None = None,
    cost: float = 0.0,
    long_only: bool = False,
    unit: str = "pnl",
    n_placebo: int = 50,
    shift_steps: tuple[int, ...] = (1, 3, 5),
    min_trades: int = 60,
    min_days: int = 20,
    alpha: float = 0.10,
    n_boot: int = 1000,
    seed: int = 42,
) -> CostPlaceboReport:
    outcome = np.asarray(outcome, dtype=float)
    if not splits:
        raise ValueError("cost_aware_placebo requires at least one split.")
    if len(outcome) != len(X):
        raise ValueError("outcome must have one value per row.")
    if cost < 0:
        raise ValueError("cost must be >= 0.")
    labels = (outcome > 0).astype(int)
    frame = X if isinstance(X, pd.DataFrame) else None
    matrix = None if frame is not None else np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    day_arr = np.asarray(day) if day is not None else None

    def make() -> Any:
        if estimator is None:
            return LogisticRegression(max_iter=400, random_state=seed)
        try:
            return clone(estimator)
        except (TypeError, AttributeError):
            return copy.deepcopy(estimator)

    def positions(y_train_labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for tr, te in splits:
            if len(np.unique(y_train_labels[tr])) < 2:
                continue
            if frame is not None:
                prep = VeriPatternTabularPreprocessor(scale=False, add_missing_indicators=True)
                a, b = prep.fit_transform(frame.iloc[tr]), prep.transform(frame.iloc[te])
            else:
                a, b = np.nan_to_num(matrix[tr], nan=0.0), np.nan_to_num(matrix[te], nan=0.0)
            scaler = StandardScaler()
            model = make().fit(scaler.fit_transform(a), y_train_labels[tr])
            pred = np.asarray(model.predict(scaler.transform(b)))
            pos = np.where(pred == 1, 1.0, 0.0 if long_only else -1.0)
            out.append((te, pos))
        return out

    def expectancy(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
        net: list[np.ndarray] = []
        for te, pos in parts:
            taken = pos != 0
            if taken.any():
                net.append(_net(pos[taken], outcome[te][taken], cost))
        if not net:
            return 0.0, 0
        joined = np.concatenate(net)
        return float(joined.mean()), len(joined)

    real_parts = positions(labels)
    real_net, n_trades = expectancy(real_parts)
    gross = float(np.mean(np.concatenate([_net(p[p != 0], outcome[te][p != 0], 0.0)
                                          for te, p in real_parts if (p != 0).any()]))) if n_trades else 0.0

    shuffled = np.array([expectancy(positions(rng.permutation(labels)))[0] for _ in range(n_placebo)])
    shifted_vals = []
    max_shift = max(2, len(labels) // 2)
    for s in [s for s in shift_steps if abs(int(s)) < max_shift] or [1]:
        shifted_vals += [expectancy(positions(np.roll(labels, int(s))))[0],
                         expectancy(positions(np.roll(labels, -int(s))))[0]]
    shifted = np.array(shifted_vals)

    random_vals = []
    for _ in range(n_placebo):
        parts = []
        for te, pos in real_parts:
            parts.append((te, rng.permutation(pos)))
        random_vals.append(expectancy(parts)[0])
    random_null = np.array(random_vals)

    ci_low = ci_high = None
    n_days: int | None = None
    if day_arr is not None and n_trades:
        rows = np.concatenate([te[pos != 0] for te, pos in real_parts])
        pnl = np.concatenate([_net(pos[pos != 0], outcome[te][pos != 0], cost) for te, pos in real_parts])
        trade_days = day_arr[rows]
        unique_days = np.unique(trade_days)
        n_days = len(unique_days)
        sums = np.array([pnl[trade_days == d].sum() for d in unique_days])
        counts = np.array([(trade_days == d).sum() for d in unique_days])
        draws = rng.integers(0, n_days, size=(n_boot, n_days))
        boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        ci_low, ci_high = (float(v) for v in np.quantile(boot, [alpha / 2, 1 - alpha / 2]))

    reasons: list[str] = []
    beats_cost = bool(real_net > 0 and (ci_low is None or ci_low > 0))
    if real_net <= 0:
        reasons.append("net expectancy after cost is not positive")
    elif ci_low is not None and ci_low <= 0:
        reasons.append("day-clustered bootstrap interval includes zero")
    shuf_p, shift_p, rand_p = _p(shuffled, real_net), _p(shifted, real_net), _p(random_null, real_net)
    beats_shuf = bool(real_net > shuffled.mean() and shuf_p <= alpha)
    beats_shift = bool(real_net > shifted.mean())
    beats_rand = bool(real_net > random_null.mean() and rand_p <= alpha)
    for ok, label in ((beats_shuf, "shuffled-label"), (beats_shift, "time-shifted-label"), (beats_rand, "random-entry")):
        if not ok:
            reasons.append(f"does not beat the {label} placebo")
    enough = n_trades >= min_trades and (n_days is None or n_days >= min_days)
    if not enough:
        reasons.append(f"evidence bar not met ({n_trades} trades, "
                       f"{n_days if n_days is not None else 'unknown'} days; need {min_trades} and {min_days})")
    passed = beats_cost and beats_shuf and beats_shift and beats_rand and enough
    return CostPlaceboReport(
        unit=unit, cost_per_trade=cost, n_trades=n_trades, n_days=n_days,
        gross_expectancy=round(gross, 6), net_expectancy=round(real_net, 6),
        net_ci_low=None if ci_low is None else round(ci_low, 6), net_ci_high=None if ci_high is None else round(ci_high, 6),
        shuffled_labels_mean=round(float(shuffled.mean()), 6), shuffled_labels_p=round(shuf_p, 6),
        time_shifted_mean=round(float(shifted.mean()), 6), time_shifted_p=round(shift_p, 6),
        random_entry_mean=round(float(random_null.mean()), 6), random_entry_p=round(rand_p, 6),
        beats_cost_hurdle=beats_cost, beats_shuffled_labels=beats_shuf, beats_time_shifted_labels=beats_shift,
        beats_random_entry=beats_rand, enough_evidence=enough,
        verdict="PASSES_COST_AWARE_PLACEBO" if passed else "FAILS_COST_AWARE_PLACEBO", reasons=reasons,
        summary=(f"Net expectancy {real_net:.4g} {unit}/trade after cost {cost:g} over {n_trades} trades "
                 f"(gross {gross:.4g}); shuffled p={shuf_p:.3f}, shifted p={shift_p:.3f}, random-entry p={rand_p:.3f}."),
    )
