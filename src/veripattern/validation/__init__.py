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


def __getattr__(name: str) -> object:
    # Lazy: these modules import veripattern.rules, which imports this package.
    lazy = {
        "cross_index_expectancy": "veripattern.validation.cross_index_transfer",
        "CrossIndexExpectancyReport": "veripattern.validation.cross_index_transfer",
        "build_intraday_windows": "veripattern.validation.intraday",
        "IntradayWindows": "veripattern.validation.intraday",
    }
    if name in lazy:
        import importlib

        return getattr(importlib.import_module(lazy[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CostPlaceboReport",
    "CrossIndexExpectancyReport",
    "IntradayWindows",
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
    "build_intraday_windows",
    "canonical_replication_manifest",
    "cost_aware_placebo",
    "cross_index_expectancy",
    "deflated_performance_probability",
    "evaluate_replication_policy",
    "holm_bonferroni_adjust",
    "sign_replication_manifest",
    "verify_replication_manifest",
    "white_reality_check",
]
