"""Rule evidence bar, frozen hypothesis registry and rule counterexample search.

A *rule* is a boolean function of a feature table (for example ``lambda d: d.side.eq("CE") & (d.minute < 11 * 60)``) or a
precomputed boolean array. A trade is taken on every row where the rule is true and earns
``side * outcome - cost``. Everything here reports observed estimates on the supplied data, not future performance.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from veripattern.core.models import PatternDefinition, PatternFamily
from veripattern.falsification.engine import FalsificationEngine, FalsificationReport
from veripattern.validation.engine import benjamini_hochberg_adjust

Rule = Callable[[pd.DataFrame], Any] | np.ndarray | pd.Series


class EvidenceBar(BaseModel):
    min_trades: int = 60
    min_days: int = 20
    alpha: float = 0.05
    n_permutations: int = 1000
    n_bootstrap: int = 2000


class RuleEvidence(BaseModel):
    name: str
    n_trades: int
    n_days: int
    net_expectancy: float
    gross_expectancy: float
    ci_low: float | None
    permutation_p: float | None
    adjusted_p: float | None = None
    bar: EvidenceBar
    checks: dict[str, bool]
    failed: list[str]
    promoted: bool
    note: str = ("Observed estimate on the supplied data. Promotion means the bar was met; it does not predict "
                 "future results.")


def rule_mask(rule: Rule, data: pd.DataFrame) -> np.ndarray:
    raw = rule(data) if callable(rule) else rule
    mask = np.asarray(raw)
    if mask.dtype != bool:
        raise ValueError("A rule must return a boolean array (one value per row).")
    if mask.shape != (len(data),):
        raise ValueError(f"A rule must return {len(data)} values, got shape {mask.shape}.")
    return mask


def _day_bootstrap_lower(pnl: np.ndarray, days: np.ndarray, alpha: float, n_boot: int, rng: np.random.Generator) -> float:
    unique = np.unique(days)
    sums = np.array([pnl[days == d].sum() for d in unique])
    counts = np.array([(days == d).sum() for d in unique])
    draws = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    return float(np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), alpha))


def evaluate_rule(rule: Rule, data: pd.DataFrame, outcome: Any, *, day: Any, cost: float = 0.0, side: int = 1,
                  bar: EvidenceBar | None = None, name: str = "rule", seed: int = 42) -> RuleEvidence:
    bar = bar or EvidenceBar()
    if side not in (1, -1):
        raise ValueError("side must be 1 (long) or -1 (short).")
    outcome_arr = np.asarray(outcome, dtype=float)
    day_arr = np.asarray(day)
    if not (len(outcome_arr) == len(day_arr) == len(data)):
        raise ValueError("data, outcome and day must have the same length.")
    mask = rule_mask(rule, data)
    net_all = side * outcome_arr - cost
    n_trades = int(mask.sum())
    n_days = len(np.unique(day_arr[mask])) if n_trades else 0
    rng = np.random.default_rng(seed)
    ci_low = perm_p = None
    net = gross = 0.0
    if n_trades:
        net, gross = float(net_all[mask].mean()), float((side * outcome_arr)[mask].mean())
        ci_low = _day_bootstrap_lower(net_all[mask], day_arr[mask], bar.alpha, bar.n_bootstrap, rng)
        null = np.array([net_all[rng.choice(len(net_all), n_trades, replace=False)].mean()
                         for _ in range(bar.n_permutations)])
        perm_p = float((1 + np.sum(null >= net - 1e-12)) / (len(null) + 1))
    checks = {
        "enough_trades": n_trades >= bar.min_trades,
        "enough_days": n_days >= bar.min_days,
        "positive_net_expectancy": net > 0,
        "day_clustered_ci_above_zero": ci_low is not None and ci_low > 0,
        "permutation_test": perm_p is not None and perm_p <= bar.alpha,
    }
    return RuleEvidence(name=name, n_trades=n_trades, n_days=n_days, net_expectancy=round(net, 6),
                        gross_expectancy=round(gross, 6), ci_low=None if ci_low is None else round(ci_low, 6),
                        permutation_p=perm_p, bar=bar, checks=checks, failed=[k for k, ok in checks.items() if not ok],
                        promoted=all(checks.values()))


def evaluate_rule_family(rules: Mapping[str, Rule], data: pd.DataFrame, outcome: Any, *, day: Any, cost: float = 0.0,
                         sides: Mapping[str, int] | None = None, bar: EvidenceBar | None = None,
                         seed: int = 42) -> list[RuleEvidence]:
    """Evaluate every rule, then control the false discovery rate across the whole family (Benjamini-Hochberg)."""
    bar = bar or EvidenceBar()
    results = [evaluate_rule(r, data, outcome, day=day, cost=cost, side=(sides or {}).get(n, 1), bar=bar, name=n,
                             seed=seed + i) for i, (n, r) in enumerate(rules.items())]
    adjusted = benjamini_hochberg_adjust([1.0 if r.permutation_p is None else r.permutation_p for r in results])
    for res, adj in zip(results, adjusted, strict=True):
        res.adjusted_p = round(float(adj), 6)
        res.checks["false_discovery_control"] = adj <= bar.alpha
        res.failed = [k for k, ok in res.checks.items() if not ok]
        res.promoted = all(res.checks.values())
    return results


def rule_fingerprint(rule: Callable[..., Any]) -> str:
    try:
        source = inspect.getsource(rule)
    except (OSError, TypeError):
        source = getattr(rule, "__qualname__", repr(rule))
    return hashlib.sha256(" ".join(source.split()).encode("utf-8")).hexdigest()


class HypothesisRegistry:
    """Append-only, hash-chained JSONL file that freezes hypotheses before their results are seen.

    ``verify()`` detects edits, deletions and reordering. A hypothesis is only evaluable if it was registered, its rule
    still matches the frozen fingerprint, and its registration precedes the evaluation record in the chain. This is a
    tamper-evident log, not a signature: someone with write access can rebuild the whole file.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _digest(body: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        entries = self._entries()
        body = {"seq": len(entries), "kind": kind, "at": datetime.now(UTC).isoformat(), "payload": payload,
                "prev": entries[-1]["hash"] if entries else "0" * 64}
        entry = {**body, "hash": self._digest(body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def verify(self) -> list[str]:
        problems: list[str] = []
        prev = "0" * 64
        for i, entry in enumerate(self._entries()):
            body = {k: entry[k] for k in ("seq", "kind", "at", "payload", "prev")}
            if entry["seq"] != i or entry["prev"] != prev or entry["hash"] != self._digest(body):
                problems.append(f"entry {i} does not match the hash chain")
            prev = entry["hash"]
        return problems

    def hypotheses(self) -> dict[str, dict[str, Any]]:
        return {e["payload"]["name"]: {**e["payload"], "seq": e["seq"]} for e in self._entries()
                if e["kind"] == "hypothesis"}

    def register(self, name: str, rule: Callable[..., Any], *, description: str, side: int = 1, cost: float = 0.0,
                 bar: EvidenceBar | None = None) -> dict[str, Any]:
        if name in self.hypotheses():
            raise ValueError(f"Hypothesis {name!r} is already registered; register a new name for a changed rule.")
        if self.verify():
            raise ValueError("The registry hash chain is broken; refusing to append.")
        return self._append("hypothesis", {"name": name, "description": description, "side": side, "cost": cost,
                                           "bar": (bar or EvidenceBar()).model_dump(),
                                           "rule_sha256": rule_fingerprint(rule)})

    def evaluate(self, rules: Mapping[str, Callable[..., Any]], data: pd.DataFrame, outcome: Any, *, day: Any,
                 seed: int = 42) -> list[RuleEvidence]:
        """Evaluate every registered hypothesis, with FDR control over the full registered family."""
        if (problems := self.verify()):
            raise ValueError(f"The registry hash chain is broken: {problems}")
        registered = self.hypotheses()
        if not registered:
            raise ValueError("No hypotheses are registered.")
        missing = sorted(set(registered) - set(rules))
        if missing:
            raise ValueError(f"Registered hypotheses without a rule (omitting them would hide failed tries): {missing}")
        unregistered = sorted(set(rules) - set(registered))
        if unregistered:
            raise ValueError(f"Rules that were never registered cannot be promoted: {unregistered}")
        for name, spec in registered.items():
            if rule_fingerprint(rules[name]) != spec["rule_sha256"]:
                raise ValueError(f"Rule {name!r} changed after registration; register it under a new name.")
        costs = {spec["cost"] for spec in registered.values()}
        bars = {json.dumps(spec["bar"], sort_keys=True) for spec in registered.values()}
        if len(costs) != 1 or len(bars) != 1:
            raise ValueError("All registered hypotheses must share one cost and one evidence bar.")
        bar = EvidenceBar(**next(iter(registered.values()))["bar"])
        results = evaluate_rule_family(rules, data, outcome, day=day, cost=next(iter(costs)),
                                       sides={n: s["side"] for n, s in registered.items()}, bar=bar, seed=seed)
        self._append("evaluation", {"family_size": len(results), "promoted": [r.name for r in results if r.promoted],
                                    "data_sha256": hashlib.sha256(pd.util.hash_pandas_object(data, index=False)
                                                                  .to_numpy().tobytes()).hexdigest()})
        return results


class RuleDetector:
    """Adapter so a boolean rule can drive `FalsificationEngine` (needs only ``fit`` and ``transform``)."""

    def __init__(self, rule: Callable[[pd.DataFrame], Any], columns: list[str]) -> None:
        self.rule, self.columns = rule, columns

    def fit(self, pattern: PatternDefinition, X: Any, y: Any = None) -> RuleDetector:
        return self

    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(X), columns=self.columns)
        return rule_mask(self.rule, frame).astype(float).reshape(-1, 1)


def rule_to_pattern(rule: Callable[[pd.DataFrame], Any], name: str, columns: list[str]) -> tuple[PatternDefinition, RuleDetector]:
    pattern = PatternDefinition(name=name, pattern_family=PatternFamily.STATISTICAL, pattern_type="boolean_rule")
    return pattern, RuleDetector(rule, columns)


def falsify_rule(rule: Callable[[pd.DataFrame], Any], data: pd.DataFrame, outcome: Any, *, name: str = "rule",
                 groups: Any = None) -> FalsificationReport:
    """Run `FalsificationEngine` on a plain boolean rule. The rule sees only the numeric columns of ``data``."""
    numeric = data.select_dtypes("number")
    pattern, detector = rule_to_pattern(rule, name, list(numeric.columns))
    return FalsificationEngine().find_counterexamples(pattern, numeric.to_numpy(float), np.asarray(outcome, float),
                                                      detector=detector, groups=None if groups is None else np.asarray(groups))

class RuleCounterexample(BaseModel):
    slice: str
    n_trades: int
    net_expectancy: float
    overall_net_expectancy: float


class RuleCounterexampleReport(BaseModel):
    overall_net_expectancy: float
    n_trades: int
    slices_tested: int
    counterexamples: list[RuleCounterexample] = Field(default_factory=list)
    holds_across_slices: bool
    note: str = "Slices are exploratory; many slices were tested, so treat each counterexample as a lead, not a finding."


def rule_counterexamples(rule: Rule, data: pd.DataFrame, outcome: Any, *, day: Any, cost: float = 0.0, side: int = 1,
                         slice_columns: list[str] | None = None, min_trades: int = 20) -> RuleCounterexampleReport:
    """Find slices (halves, each weekday, categorical levels, numeric quartiles) where a profitable rule loses money."""
    outcome_arr = np.asarray(outcome, dtype=float)
    mask = rule_mask(rule, data)
    net_all = side * outcome_arr - cost
    overall = float(net_all[mask].mean()) if mask.any() else 0.0
    days = pd.to_datetime(pd.Series(np.asarray(day)).reset_index(drop=True), errors="coerce")
    slices: dict[str, np.ndarray] = {}
    order = np.argsort(days.to_numpy(), kind="stable")
    half = np.zeros(len(data), dtype=bool)
    half[order[: len(order) // 2]] = True
    slices.update({"early_half": half, "late_half": ~half})
    if days.notna().all():
        for wd in sorted(days.dt.dayofweek.unique()):
            slices[f"weekday={wd}"] = (days.dt.dayofweek == wd).to_numpy()
    for col in (slice_columns if slice_columns is not None else list(data.columns)):
        series = data[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 8:
            quartile = pd.qcut(series, 4, labels=False, duplicates="drop")
            slices.update({f"{col}:q{int(q) + 1}": (quartile == q).to_numpy() for q in sorted(quartile.dropna().unique())})
        elif series.nunique() <= 12:
            slices.update({f"{col}={v}": (series == v).to_numpy() for v in series.dropna().unique()})
    found: list[RuleCounterexample] = []
    for label, sl in slices.items():
        sel = mask & sl
        if sel.sum() >= min_trades and (net := float(net_all[sel].mean())) <= 0 < overall:
            found.append(RuleCounterexample(slice=label, n_trades=int(sel.sum()), net_expectancy=round(net, 6),
                                            overall_net_expectancy=round(overall, 6)))
    found.sort(key=lambda c: c.net_expectancy)
    return RuleCounterexampleReport(overall_net_expectancy=round(overall, 6), n_trades=int(mask.sum()),
                                    slices_tested=len(slices), counterexamples=found,
                                    holds_across_slices=not found)
