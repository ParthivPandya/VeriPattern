"""Framework integrations (optional dependencies are imported lazily)."""

from __future__ import annotations

from typing import Any

__all__ = ["PatternValidationError", "PatternValidator"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from veripattern.integrations import sklearn as _sklearn

        return getattr(_sklearn, name)
    raise AttributeError(f"module 'veripattern.integrations' has no attribute '{name}'")
