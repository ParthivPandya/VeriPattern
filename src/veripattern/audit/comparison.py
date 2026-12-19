"""Compare audit findings without treating missing evidence as a fix."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from veripattern.leakage.auditor import LeakageCheckResult

_STATUS = {"warn": 1, "fail": 2}
_SEVERITY = {"low": 0, "medium": 1, "high": 2, "critical": 3}
Change = Literal["new", "worsened", "changed", "unchanged", "improved", "resolved", "unverified", "waived"]


class FindingChange(BaseModel):
    check_id: str
    change: Change
    before: LeakageCheckResult | None = None
    after: LeakageCheckResult | None = None


def compare_findings(before: Sequence[LeakageCheckResult], after: Sequence[LeakageCheckResult]) -> list[FindingChange]:
    previous = {c.check_id: c for c in before}
    current = {c.check_id: c for c in after}
    if len(previous) != len(before) or len(current) != len(after):
        raise ValueError("Audit comparison requires distinct check IDs in each report.")
    changes: list[FindingChange] = []
    for check_id in sorted(previous.keys() | current.keys()):
        old, new = previous.get(check_id), current.get(check_id)
        old_finding = old is not None and old.status in _STATUS and not old.suppressed
        new_finding = new is not None and new.status in _STATUS
        if not (old_finding or new_finding):
            continue
        old_counts = old.evidence.get("violation_counts") if old is not None else None
        new_counts = new.evidence.get("violation_counts") if new is not None else None
        change: Change
        if new is not None and new.suppressed:
            change = "waived"
        elif not new_finding:
            lost_scope = isinstance(old_counts, dict) and any(
                isinstance(value, int) and value > 0 and (not isinstance(new_counts, dict) or key not in new_counts)
                for key, value in old_counts.items()
            )
            change = "resolved" if new is not None and new.status == "pass" and not new.missing_inputs and not lost_scope else "unverified"
        elif old is None or not old_finding:
            change = "new"
        elif new is not None:
            old_rank = (_STATUS[old.status], _SEVERITY[old.severity])
            new_rank = (_STATUS[new.status], _SEVERITY[new.severity])
            if new_rank > old_rank or (
                isinstance(new_counts, dict) and isinstance(old_counts, dict)
                and any(isinstance(v, int) and isinstance(old_counts.get(k, 0), int) and v > old_counts.get(k, 0)
                        for k, v in new_counts.items())
            ):
                change = "worsened"
            elif new_rank < old_rank:
                change = "improved"
            elif (old.evidence == new.evidence and old.missing_inputs == new.missing_inputs
                  and old.is_heuristic == new.is_heuristic):
                change = "unchanged"
            else:
                change = "changed"
        else:
            continue
        changes.append(FindingChange(check_id=check_id, change=change, before=old, after=new))
    return changes
