"""Pattern Evidence, Statistical Validation, Placebo Baselines, Overfitting Corrections & Community Replication."""

from veripattern.validation.cost_placebo import CostPlaceboReport, cost_aware_placebo
from veripattern.validation.engine import (
    ValidationEngine,
    benjamini_hochberg,
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    canonical_replication_manifest,
    deflated_performance_probability,
    evaluate_replication_policy,
    holm_bonferroni_adjust,
    sign_replication_manifest,
    verify_replication_manifest,
    white_reality_check,
)
from veripattern.validation.placebo import PlaceboBaselineReport, PlaceboValidator
from veripattern.validation.programme import (
    ReplicationProgrammeRegistry,
    ReplicationSubmission,
    ReplicationSubmissionStage,
)
from veripattern.validation.trading_splits import TradingDaySplit

__all__ = [
    "CostPlaceboReport",
    "PlaceboBaselineReport",
    "PlaceboValidator",
    "ReplicationProgrammeRegistry",
    "ReplicationSubmission",
    "ReplicationSubmissionStage",
    "TradingDaySplit",
    "ValidationEngine",
    "benjamini_hochberg",
    "benjamini_hochberg_adjust",
    "bonferroni_adjust",
    "canonical_replication_manifest",
    "cost_aware_placebo",
    "deflated_performance_probability",
    "evaluate_replication_policy",
    "holm_bonferroni_adjust",
    "sign_replication_manifest",
    "verify_replication_manifest",
    "white_reality_check",
]
