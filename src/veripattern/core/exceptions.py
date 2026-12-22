"""Exceptions raised by the data-quality features (validation, patterns, inference, contracts, ...)."""

from __future__ import annotations


class VeriPatternError(Exception):
    """Base class for errors raised deliberately by VeriPattern's data-quality API."""


class ConfigurationError(VeriPatternError, ValueError):
    """A rule, option or configuration value is invalid. The message states what to change."""


class UnsupportedInputError(VeriPatternError, TypeError):
    """The supplied data object or file type cannot be handled."""


class PatternRegistryError(VeriPatternError, KeyError):
    """A semantic pattern is unknown, ambiguous or conflicts with an existing registration."""

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0]) if self.args else ""


class ContractError(VeriPatternError, ValueError):
    """A data contract is malformed; ``location`` points at the offending element."""

    def __init__(self, message: str, location: str = "") -> None:
        super().__init__(f"{location}: {message}" if location else message)
        self.location = location
        self.detail = message


class OptionalDependencyError(VeriPatternError, ImportError):
    """An optional integration was requested but its package is not installed."""

    def __init__(self, package: str, extra: str | None = None, purpose: str = "") -> None:
        hint = f'pip install "veripattern[{extra}]"' if extra else f"pip install {package}"
        why = f" for {purpose}" if purpose else ""
        super().__init__(f"The optional package '{package}' is required{why}. Install it with: {hint}")
        self.package = package
