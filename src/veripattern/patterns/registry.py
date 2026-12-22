"""Extensible registry of semantic (format-level) patterns.

A semantic pattern states that a value *looks like* an email address, UUID, postal code, ... It never claims that the
thing exists or is reachable. Each pattern documents its limitations.
"""

from __future__ import annotations

import difflib
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError, PatternRegistryError

_NAME_OK = re.compile(r"[a-z][a-z0-9_]*")
PATTERN_ENTRY_POINT_GROUP = "veripattern.patterns"


@dataclass(frozen=True)
class SemanticPattern:
    """Metadata and validator for one semantic type. Immutable; replace via the registry."""

    name: str
    description: str
    category: str = "custom"
    regex: str | None = None
    validator: Callable[[str], bool] | None = None
    examples: tuple[str, ...] = ()
    invalid_examples: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()
    locale: str | None = None
    limitations: str = ""
    normalizer: Callable[[str], str] | None = None
    version: str = "1.0"
    documentation: str = ""
    namespace: str | None = None
    builtin: bool = False
    specificity: int = 5  # 1 = very specific (UUID), 9 = generic (integer); used only to rank ambiguous detections
    flags: int = 0
    _compiled: re.Pattern[str] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.regex and self.validator is None:
            raise ConfigurationError(f"Pattern {self.name!r} needs a regex or a validator.")
        if self.regex:
            try:
                object.__setattr__(self, "_compiled", re.compile(self.regex, self.flags))
            except re.error as exc:
                raise ConfigurationError(f"Invalid regex for pattern {self.name!r}: {exc}") from exc

    @property
    def full_name(self) -> str:
        return f"{self.namespace}.{self.name}" if self.namespace else self.name

    def matches(self, value: Any) -> bool:
        """Format check on text. Non-strings are never matched (no implicit str() conversion)."""
        if not isinstance(value, str):
            return False
        if self._compiled is not None and self._compiled.fullmatch(value) is None:
            return False
        if self.validator is not None:
            try:
                return bool(self.validator(value))
            except Exception:  # noqa: BLE001 - a failing custom validator means "no match"
                return False
        return True

    def normalize(self, value: str) -> str:
        return self.normalizer(value) if self.normalizer is not None else value

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.full_name,
            "description": self.description,
            "category": self.category,
            "regex": self.regex,
            "has_validator": self.validator is not None,
            "examples": list(self.examples),
            "formats": list(self.formats),
            "locale": self.locale,
            "limitations": self.limitations,
            "has_normalizer": self.normalizer is not None,
            "version": self.version,
            "documentation": self.documentation,
            "namespace": self.namespace,
            "builtin": self.builtin,
        }

    def describe(self) -> str:
        lines = [f"{self.full_name} [{self.category}] v{self.version}", f"  {self.description}"]
        if self.regex:
            lines.append(f"  regex: {self.regex}")
        if self.examples:
            lines.append(f"  examples: {', '.join(self.examples)}")
        if self.locale:
            lines.append(f"  locale: {self.locale}")
        if self.limitations:
            lines.append(f"  limitations: {self.limitations}")
        return "\n".join(lines)


@dataclass(frozen=True)
class SemanticDetection:
    pattern: str
    category: str
    matched: int
    total: int
    coverage: float


class PatternRegistry:
    """Thread-safe collection of semantic patterns with explicit conflict handling."""

    def __init__(self) -> None:
        self._items: dict[str, SemanticPattern] = {}
        self._lock = threading.RLock()

    # registration -------------------------------------------------------------------------------------------------
    def register(
        self,
        name: str,
        regex: str | None = None,
        *,
        description: str = "",
        validator: Callable[[str], bool] | None = None,
        category: str = "custom",
        examples: Iterable[str] = (),
        invalid_examples: Iterable[str] = (),
        formats: Iterable[str] = (),
        locale: str | None = None,
        limitations: str = "",
        normalizer: Callable[[str], str] | None = None,
        version: str = "1.0",
        documentation: str = "",
        namespace: str | None = None,
        on_conflict: str = "error",
        allow_builtin_override: bool = False,
        _builtin: bool = False,
        specificity: int = 5,
        flags: int = 0,
    ) -> SemanticPattern:
        if not isinstance(name, str) or not _NAME_OK.fullmatch(name):
            raise ConfigurationError(f"Pattern name {name!r} must be lowercase letters, digits and underscores, starting with a letter.")
        if namespace is not None and not _NAME_OK.fullmatch(namespace):
            raise ConfigurationError(f"Namespace {namespace!r} must be lowercase letters, digits and underscores.")
        if on_conflict not in {"error", "skip", "replace"}:
            raise ConfigurationError("on_conflict must be 'error', 'skip' or 'replace'.")
        pattern = SemanticPattern(
            name=name, description=description or name.replace("_", " "), category=category, regex=regex, validator=validator,
            examples=tuple(examples), invalid_examples=tuple(invalid_examples), formats=tuple(formats), locale=locale,
            limitations=limitations, normalizer=normalizer, version=version, documentation=documentation, namespace=namespace,
            builtin=_builtin, specificity=specificity, flags=flags,
        )  # fmt: skip
        for ex in pattern.examples:
            if not pattern.matches(ex):
                raise ConfigurationError(f"Example {ex!r} does not match pattern {pattern.full_name!r}.")
        for ex in pattern.invalid_examples:
            if pattern.matches(ex):
                raise ConfigurationError(f"Invalid-example {ex!r} unexpectedly matches pattern {pattern.full_name!r}.")
        with self._lock:
            existing = self._items.get(pattern.full_name)
            if existing is not None:
                if on_conflict == "skip":
                    return existing
                if on_conflict == "error":
                    raise PatternRegistryError(
                        f"Pattern {pattern.full_name!r} is already registered"
                        + (" (built-in)" if existing.builtin else "")
                        + ". Choose another name or namespace, or pass on_conflict='replace'."
                    )
                if existing.builtin and not allow_builtin_override:
                    raise PatternRegistryError(
                        f"Built-in pattern {pattern.full_name!r} cannot be replaced silently. Register your variant under a "
                        "namespace, or pass allow_builtin_override=True to replace it deliberately."
                    )
            self._items[pattern.full_name] = pattern
        return pattern

    def unregister(self, name: str) -> None:
        with self._lock:
            pattern = self.get(name)
            if pattern.builtin:
                raise PatternRegistryError(f"Built-in pattern {pattern.full_name!r} cannot be unregistered.")
            del self._items[pattern.full_name]

    # lookup -------------------------------------------------------------------------------------------------------
    def has(self, name: str) -> bool:
        try:
            self.get(name)
        except PatternRegistryError:
            return False
        return True

    def get(self, name: str) -> SemanticPattern:
        with self._lock:
            if name in self._items:
                return self._items[name]
            bare = [p for p in self._items.values() if p.name == name]
            if len(bare) == 1:
                return bare[0]
            if len(bare) > 1:
                raise PatternRegistryError(
                    f"Pattern name {name!r} is ambiguous; use one of: {', '.join(sorted(p.full_name for p in bare))}."
                )
            close = difflib.get_close_matches(name, self.names(), n=3, cutoff=0.6)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise PatternRegistryError(f"Unknown semantic pattern {name!r}.{hint} Use list_patterns() to see what is available.")

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._items)

    def list(self, *, category: str | None = None, namespace: str | None = None, builtin: bool | None = None) -> list[SemanticPattern]:
        with self._lock:
            items = sorted(self._items.values(), key=lambda p: p.full_name)
        return [
            p for p in items
            if (category is None or p.category == category)
            and (namespace is None or p.namespace == namespace)
            and (builtin is None or p.builtin == builtin)
        ]  # fmt: skip

    def categories(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for p in self.list():
            out.setdefault(p.category, []).append(p.full_name)
        return out

    def search(self, query: str) -> list[SemanticPattern]:
        terms = [t for t in re.split(r"\W+", query.lower()) if t]
        scored: list[tuple[int, str, SemanticPattern]] = []
        for p in self.list():
            haystack = f"{p.full_name} {p.description} {p.category} {p.locale or ''} {' '.join(p.formats)}".lower()
            score = sum(1 for t in terms if t in haystack) + sum(2 for t in terms if t in p.full_name)
            if score and all(t in haystack for t in terms):
                scored.append((-score, p.full_name, p))
        return [p for _, _, p in sorted(scored)]

    # matching -----------------------------------------------------------------------------------------------------
    def matches(self, value: Any) -> list[str]:
        """Names of every pattern the value satisfies (more than one means the format is ambiguous)."""
        return [p.full_name for p in self.list() if p.matches(value)]

    def detect(
        self,
        values: Iterable[Any],
        *,
        min_coverage: float = 0.9,
        min_samples: int = 1,
        exclude_categories: Iterable[str] = ("business_identifier",),
    ) -> list[SemanticDetection]:
        """Rank semantic types by the share of non-missing text values they match.

        Several types can legitimately match the same column (for example digits are both ``integer`` and a postal
        code); inspect ``len(result) > 1`` before trusting the first entry. The ``business_identifier`` convention
        patterns are excluded by default because they share one generic shape and cannot be told apart.
        """
        from veripattern.quality.values import is_empty, is_missing

        skip = set(exclude_categories)
        samples = [v for v in values if not is_missing(v) and not is_empty(v)]
        if len(samples) < max(min_samples, 1):
            return []
        text = [v for v in samples if isinstance(v, str)]
        total = len(samples)
        out: list[SemanticDetection] = []
        if not text:
            return out
        for p in self.list():
            if p.category in skip:
                continue
            matched = sum(1 for v in text if p.matches(v))
            coverage = matched / total
            if matched and coverage >= min_coverage:
                out.append(SemanticDetection(p.full_name, p.category, matched, total, round(coverage, 6)))
        spec = {p.full_name: p.specificity for p in self.list()}
        out.sort(key=lambda d: (-d.coverage, spec.get(d.pattern, 5), d.pattern))
        return out

    # plugins ------------------------------------------------------------------------------------------------------
    def load_plugins(self, group: str = PATTERN_ENTRY_POINT_GROUP) -> list[str]:
        """Explicitly load pattern plugins declared under the ``veripattern.patterns`` entry-point group.

        Each entry point must resolve to a callable ``register(registry)``. Plugins are never loaded implicitly.
        """
        from importlib.metadata import entry_points

        loaded: list[str] = []
        for ep in entry_points(group=group):
            hook = ep.load()
            if not callable(hook):
                raise PatternRegistryError(f"Plugin entry point {ep.name!r} must be a callable taking the registry.")
            hook(self)
            loaded.append(ep.name)
        return loaded


_REGISTRY: PatternRegistry | None = None
_REGISTRY_LOCK = threading.Lock()


def get_registry() -> PatternRegistry:
    """The process-wide registry, populated with the built-in patterns on first use (never at import time)."""
    global _REGISTRY
    if _REGISTRY is None:
        with _REGISTRY_LOCK:
            if _REGISTRY is None:
                from veripattern.patterns.builtins import populate

                registry = PatternRegistry()
                populate(registry)
                _REGISTRY = registry
    return _REGISTRY


def register_pattern(name: str, regex: str | None = None, **kwargs: Any) -> SemanticPattern:
    """Register a custom pattern in the global registry. See :meth:`PatternRegistry.register`."""
    return get_registry().register(name, regex, **kwargs)


def get_pattern(name: str) -> SemanticPattern:
    return get_registry().get(name)


def list_patterns(*, category: str | None = None, namespace: str | None = None) -> list[SemanticPattern]:
    return get_registry().list(category=category, namespace=namespace)


def search_patterns(query: str) -> list[SemanticPattern]:
    return get_registry().search(query)
