"""Deterministic regex inference and automatic pattern discovery."""

from veripattern.inference.discovery import (
    ColumnDiscovery,
    DiscoveryConfig,
    DiscoveryProfile,
    PatternCandidate,
    discover,
    discover_column,
)
from veripattern.inference.learner import PatternLearner
from veripattern.inference.regex import InferredRegex, RegexAlternative, infer_regex

__all__ = [
    "ColumnDiscovery",
    "DiscoveryConfig",
    "DiscoveryProfile",
    "InferredRegex",
    "PatternCandidate",
    "PatternLearner",
    "RegexAlternative",
    "discover",
    "discover_column",
    "infer_regex",
]
