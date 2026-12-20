"""Explain which `audit()` inputs would turn `not_evaluated` checks into real results."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

# Missing-input name -> how to supply it to `veripattern.audit`.
INPUT_HINTS: dict[str, str] = {
    "X_test": "split=(train_idx, test_idx), or test_data=/X_test= with the evaluation rows",
    "aligned_numeric_X_test": "an evaluation split whose numeric feature columns match the training columns",
    "sufficient_X_test_rows": "an evaluation split with more rows",
    "timestamps": "timestamps= (or timestamp='<column>') with one event time per row",
    "groups": "groups= (or groups='<column>') identifying the entity of each row (customer, trading day, ...)",
    "label_end_times": "label_end_times= with the time each label becomes known",
    "feature_available_at": "feature_available_at={'feature': '<availability column>'} or a fold_contract=",
    "preprocessors": "preprocessors=[...] (fitted transformers) or pass the whole sklearn Pipeline as the first argument",
    "feature_selectors": "feature_selectors=[...] (fitted selectors) or pass the whole sklearn Pipeline",
    "y": "y= or target='<column>'",
    "non_empty_X": "a non-empty feature table",
    "sufficient_numeric_features": "at least two numeric feature columns",
    "numeric_features": "numeric feature columns in both splits",
    "features_with_target_variance": "a target with more than one distinct value",
}


class UnlockItem(BaseModel):
    input: str
    how_to_supply: str
    unlocks: list[str]


class UnlockPlan(BaseModel):
    not_evaluated_checks: int
    total_checks: int
    items: list[UnlockItem]

    def to_text(self) -> str:
        if not self.items:
            return "Every check ran; nothing is waiting on missing inputs."
        lines = [f"{self.not_evaluated_checks} of {self.total_checks} checks were not evaluated. Supply:"]
        lines += [f"- {i.input}: {i.how_to_supply} -> unlocks {', '.join(i.unlocks)}" for i in self.items]
        return "\n".join(lines)


def unlock_plan(report: Any) -> UnlockPlan:
    """Group not-evaluated checks by the input that would unlock them, most useful input first."""
    leak = getattr(report, "leakage_report", report)
    checks = list(getattr(leak, "checks", []))
    pending = [c for c in checks if c.status == "not_evaluated"]
    by_input: dict[str, list[str]] = {}
    for check in pending:
        for name in check.missing_inputs or ["unspecified"]:
            by_input.setdefault(name, []).append(check.check_id)
    items = [
        UnlockItem(input=name, how_to_supply=INPUT_HINTS.get(name, "see the check's remediation text"),
                   unlocks=sorted(set(ids)))
        for name, ids in sorted(by_input.items(), key=lambda kv: (-len(set(kv[1])), kv[0]))
    ]
    return UnlockPlan(not_evaluated_checks=len(pending), total_checks=len(checks), items=items)
