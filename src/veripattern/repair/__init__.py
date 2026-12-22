"""Explainable, non-destructive data repair suggestions: ``vp.suggest_repairs(...)``."""

from veripattern.repair.plan import (
    CLASSIFICATIONS,
    AuditEntry,
    RepairConfig,
    RepairNotApplicable,
    RepairOperation,
    RepairPlan,
    suggest_repairs,
)

__all__ = ["CLASSIFICATIONS", "AuditEntry", "RepairConfig", "RepairNotApplicable", "RepairOperation", "RepairPlan", "suggest_repairs"]
