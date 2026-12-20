"""Per-index net expectancy for a rule, with a machine-readable verdict on whether features may be shared."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from veripattern.rules import EvidenceBar, RuleEvidence, evaluate_rule
from veripattern.validation.engine import benjamini_hochberg_adjust

Verdict = Literal["share", "do_not_share", "inconclusive"]


class IndexExpectancy(BaseModel):
    index: str
    role: Literal["source", "target"]
    evidence: RuleEvidence
    adjusted_p: float | None = None
    holds: bool


class CrossIndexExpectancyReport(BaseModel):
    source: str
    verdict: Verdict
    reasons: list[str] = Field(default_factory=list)
    share_rate: float
    min_share_rate: float
    indices: list[IndexExpectancy] = Field(default_factory=list)
    note: str = ("Verdict is read from the supplied data only. 'share' means the rule met the evidence bar on enough "
                 "other indices; it is not a guarantee of future performance.")


def cross_index_expectancy(datasets: dict[str, pd.DataFrame], rule: Callable[[pd.DataFrame], Any], *, pnl: str,
                           day: str, source: str, cost: float | dict[str, float] = 0.0, side: int = 1,
                           bar: EvidenceBar | None = None, min_share_rate: float = 0.5,
                           seed: int = 42) -> CrossIndexExpectancyReport:
    """Apply one frozen rule to several indices and report net expectancy per index.

    ``cost`` may be a single number or a per-index mapping. Each target index must independently meet the evidence bar
    after Benjamini-Hochberg control across targets to count as a hold. The verdict is ``do_not_share`` when the source
    itself fails, ``inconclusive`` when a target lacks the minimum trades or days, otherwise ``share`` if the share rate
    reaches ``min_share_rate``.
    """
    if source not in datasets or len(datasets) < 2:
        raise ValueError("datasets must include the source index and at least one other index.")
    bar = bar or EvidenceBar()

    def run(name: str, i: int) -> RuleEvidence:
        frame = datasets[name]
        c = cost.get(name, 0.0) if isinstance(cost, dict) else cost
        return evaluate_rule(rule, frame, frame[pnl].to_numpy(float), day=frame[day].to_numpy(), cost=c, side=side,
                             bar=bar, name=name, seed=seed + i)

    src = run(source, 0)
    targets = [n for n in datasets if n != source]
    results = {n: run(n, i + 1) for i, n in enumerate(targets)}
    adjusted = benjamini_hochberg_adjust([1.0 if results[n].permutation_p is None else results[n].permutation_p
                                          for n in targets])
    rows = [IndexExpectancy(index=source, role="source", evidence=src, holds=src.promoted)]
    for n, adj in zip(targets, adjusted, strict=True):
        ev = results[n]
        holds = (ev.checks["enough_trades"] and ev.checks["enough_days"] and ev.net_expectancy > 0
                 and bool(ev.checks["day_clustered_ci_above_zero"]) and adj <= bar.alpha)
        rows.append(IndexExpectancy(index=n, role="target", evidence=ev, adjusted_p=round(float(adj), 6), holds=holds))
    held = [r for r in rows if r.role == "target" and r.holds]
    share_rate = len(held) / len(targets)
    thin = [r.index for r in rows if r.role == "target"
            and not (r.evidence.checks["enough_trades"] and r.evidence.checks["enough_days"])]
    reasons: list[str] = []
    if not src.promoted:
        verdict: Verdict = "do_not_share"
        reasons.append(f"source_not_promoted:{','.join(src.failed)}")
    elif share_rate >= min_share_rate:
        verdict = "share"
    elif thin:
        verdict = "inconclusive"
        reasons.append(f"insufficient_evidence_on:{','.join(thin)}")
    else:
        verdict = "do_not_share"
    if verdict == "do_not_share" and src.promoted:
        losing = [r.index for r in rows if r.role == "target" and not r.holds]
        reasons.append(f"share_rate_below_{min_share_rate}:failed_on:{','.join(losing)}")
    return CrossIndexExpectancyReport(source=source, verdict=verdict, reasons=reasons, share_rate=round(share_rate, 4),
                                      min_share_rate=min_share_rate, indices=rows)
