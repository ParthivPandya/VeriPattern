"""F15 - ``PatternLearner``: an interpretable, LLM-free pattern learner with a scikit-learn-style interface.

The learning algorithm is the one behind :func:`veripattern.infer_regex` (token-class alignment, structural clustering,
optional-block merging, an alphanumeric-unification rule, a support floor for noise and a decline rule for unstructured
values), exposed as an estimator that can be fitted, updated with more data, queried and explained segment by segment.

What it is not: it is not an online algorithm. ``partial_fit`` accumulates the distinct values seen so far and re-derives the
pattern from them, so the cost of an update grows with the number of distinct values, and ``fit(a + b)`` and
``fit(a).partial_fit(b)`` give the same result by construction (the tests check this). It does not claim statistical
confidence; ``evidence`` is a sample-size indicator only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.inference.regex import LEVELS, InferredRegex, _prepare, infer_regex

_NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                 "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]  # fmt: skip
_SEPARATOR_NAMES = {
    "-": "hyphen", "_": "underscore", ".": "dot", "/": "slash", "\\": "backslash", ":": "colon", ";": "semicolon", ",": "comma",
    "@": "at sign", "#": "hash", "+": "plus sign", "(": "opening parenthesis", ")": "closing parenthesis", "|": "vertical bar",
    "&": "ampersand", "%": "percent sign", "$": "dollar sign", "*": "asterisk", "=": "equals sign", "?": "question mark", "!": "exclamation mark",
}  # fmt: skip


def _count_words(n: int) -> str:
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n)


def _size_phrase(lo: int, hi: int) -> str:
    if lo == hi:
        return _count_words(lo)
    return f"{_count_words(lo)} to {_count_words(hi)}"


def _plural(noun: str, count: int) -> str:
    return noun if count == 1 else noun + "s"


def describe_segment(seg: dict[str, Any]) -> tuple[str, str]:
    """Return ``(role, plain-English description)`` for one segment dict produced by ``infer_regex``; role is ``segment`` or ``separator``."""
    kind, lo, hi = seg.get("kind"), int(seg.get("min_length", 1)), int(seg.get("max_length", 1))
    optional = "Optional: " if seg.get("optional") else ""
    if kind == "punct":
        char = seg.get("separator") or ""
        name = _SEPARATOR_NAMES.get(char, f"'{char}'")
        repeated = "" if lo == hi == 1 else f" (repeated {_size_phrase(lo, hi)} times)"
        return "separator", f"{optional}{name.capitalize()}{repeated}"
    if kind == "space":
        return "separator", f"{optional}Space" + ("" if lo == hi == 1 else f" (repeated {_size_phrase(lo, hi)} times)")
    if kind == "ws":
        return "separator", f"{optional}Whitespace"
    if seg.get("literal") is not None:
        return "segment", f"{optional}The fixed text '{seg['literal']}'"
    description = seg.get("description", "")
    if description.startswith("one of "):
        return "segment", f"{optional}One of {description[len('one of '):]}"
    classes = set(seg.get("classes", ""))
    if kind in {"digit", "ndigit"}:
        noun = "numeric character"
    elif kind == "alpha":
        case = "uppercase " if classes == {"U"} else "lowercase " if classes == {"L"} else ""
        scripts = "non-ASCII " if "W" in classes else ""
        noun = f"{case}{scripts}alphabetic character"
    else:
        noun = "alphanumeric character"
    amount = _size_phrase(lo, hi)
    text = f"{amount} {_plural(noun, hi)}"
    return "segment", optional + (text[0].upper() + text[1:])


class PatternLearner:
    """Learn an interpretable pattern from examples; ``fit`` / ``partial_fit`` / ``explain`` / ``matches``.

    Parameters mirror :func:`veripattern.infer_regex` (``level``, ``max_alternatives``, ``noise_floor``, ``dialect``,
    ``named_groups``, ``max_value_length``, ``min_samples``). After fitting, ``result_`` is the full
    :class:`~veripattern.InferredRegex` and ``regex_`` is the expression (``None`` when none is proposed).
    """

    def __init__(self, *, level: str = "balanced", max_alternatives: int = 5, noise_floor: float | None = 0.02, dialect: str = "python",
                 named_groups: bool = False, max_value_length: int = 256, min_samples: int = 5, max_distinct: int = 100_000) -> None:  # fmt: skip
        if level not in LEVELS:
            raise ConfigurationError(f"level must be one of {LEVELS}, got {level!r}.")
        if max_distinct < 1:
            raise ConfigurationError("max_distinct must be at least 1.")
        self.level, self.max_alternatives, self.noise_floor, self.dialect = level, max_alternatives, noise_floor, dialect
        self.named_groups, self.max_value_length, self.min_samples, self.max_distinct = named_groups, max_value_length, min_samples, max_distinct
        self._counts: Counter[str] = Counter()
        self._negatives: list[str] = []
        self._dropped = 0
        self._result: InferredRegex | None = None

    # learning ---------------------------------------------------------------------------------------------------------
    def fit(self, examples: Iterable[Any], negatives: Iterable[Any] | None = None) -> PatternLearner:
        """Learn from ``examples`` (replacing anything learned before). ``negatives`` are strings the pattern must not match."""
        self._counts, self._dropped, self._negatives = Counter(), 0, []
        return self.partial_fit(examples, negatives)

    def partial_fit(self, examples: Iterable[Any], negatives: Iterable[Any] | None = None) -> PatternLearner:
        """Add more examples and re-derive the pattern from everything seen so far (see the module note on cost)."""
        weights, _excluded, _warnings = _prepare(examples, 10**12, self.max_value_length)
        for text, count in weights.items():
            if text in self._counts or len(self._counts) < self.max_distinct:
                self._counts[text] += count
            else:
                self._dropped += count
        self._negatives.extend(n for n in (negatives or []) if isinstance(n, str))
        self._result = infer_regex(
            self._counts.elements(), negatives=self._negatives, level=self.level, max_alternatives=self.max_alternatives, named_groups=self.named_groups,
            dialect=self.dialect, max_value_length=self.max_value_length, min_samples=self.min_samples, noise_floor=self.noise_floor,
        )
        if self._dropped:
            self._result.warnings.append(f"{self._dropped} example(s) with new distinct values were ignored because max_distinct={self.max_distinct} was reached.")
        return self

    # fitted state -----------------------------------------------------------------------------------------------------
    def _fitted(self) -> InferredRegex:
        if self._result is None:
            raise ConfigurationError("This PatternLearner is not fitted yet; call fit(examples) first.")
        return self._result

    @property
    def result_(self) -> InferredRegex:
        return self._fitted()

    @property
    def regex_(self) -> str | None:
        return self._fitted().regex

    @property
    def n_examples_(self) -> int:
        """Number of usable examples seen (with multiplicity), excluding any ignored because of ``max_distinct``."""
        return sum(self._counts.values())

    @property
    def n_distinct_(self) -> int:
        return len(self._counts)

    # use ---------------------------------------------------------------------------------------------------------------
    def matches(self, value: Any) -> bool:
        """Full-match test against the learned expression; always False when no expression was learned."""
        return self._fitted().matches(value)

    def predict(self, values: Iterable[Any]) -> list[bool]:
        result = self._fitted()
        return [result.matches(v) for v in values]

    def score(self, values: Iterable[Any]) -> float:
        """Share of ``values`` that match (0.0 for an empty input)."""
        flags = self.predict(values)
        return sum(flags) / len(flags) if flags else 0.0

    # explanation -------------------------------------------------------------------------------------------------------
    def segments(self) -> list[list[dict[str, Any]]]:
        """Structured segments of each learned format (see ``infer_regex`` alternatives)."""
        return [[dict(s) for s in alt.segments] for alt in self._fitted().alternatives]

    @staticmethod
    def _renumber(note: str, result: InferredRegex) -> str:
        """Engine notes count every token (separators too); the explanation numbers only segments, so translate or generalise."""
        import re

        numbering: dict[int, int] = {}
        if len(result.alternatives) == 1:
            count = 0
            for seg in result.alternatives[0].segments:
                if describe_segment(seg)[0] == "segment":
                    count += 1
                    numbering[int(seg["index"])] = count
        return re.sub(r"\bsegment (\d+)", lambda m: f"segment {numbering[int(m.group(1))]}" if int(m.group(1)) in numbering else "a segment", note)

    def explain(self) -> str:
        """Plain-English, segment-by-segment description of what was learned, with its assumptions and warnings."""
        result = self._fitted()
        if result.regex is None:
            why = {"unstructured": "the values appear to have no shared structure"}.get(result.reason or "", "there was not enough usable evidence")
            lines = [f"No pattern was learned: {why}."]
            lines.extend(f"! {w}" for w in result.warnings)
            return "\n".join(lines)
        lines = [f"Learned {len(result.alternatives)} format(s) covering {result.matched} of {result.total} example(s) ({result.coverage:.0%}); evidence: {result.evidence}."]
        for number, alt in enumerate(result.alternatives, 1):
            if len(result.alternatives) > 1:
                lines.append(f"\nFormat {number} ({alt.support} example(s)):")
            segment_no = 0
            for seg in alt.segments:
                role, text = describe_segment(seg)
                if role == "segment":
                    segment_no += 1
                    lines.append(f"\nSegment {segment_no}:\n{text}")
                else:
                    lines.append(f"\nSeparator:\n{text}")
        lines.append(f"\nRegular expression: {result.regex}")
        if result.set_aside_count:
            lines.append(f"\nSet aside as likely noise: {result.set_aside_count} example(s); the pattern does not match them.")
        if result.assumptions:
            lines.append("\nAssumptions:")
            lines.extend(f"  * {self._renumber(a, result)}" for a in result.assumptions)
        if result.warnings:
            lines.append("\nWarnings:")
            lines.extend(f"  ! {w}" for w in result.warnings)
        return "\n".join(lines)

    def to_dict(self, *, include_examples: bool = False) -> dict[str, Any]:
        """JSON-friendly summary; example values are excluded unless requested."""
        return {"learner": {"level": self.level, "max_alternatives": self.max_alternatives, "noise_floor": self.noise_floor,
                            "dialect": self.dialect, "n_examples": self.n_examples_, "n_distinct": self.n_distinct_},
                "result": self._fitted().to_dict(include_examples=include_examples)}  # fmt: skip

    def __repr__(self) -> str:
        state = "unfitted" if self._result is None else f"regex={self._result.regex!r}"
        return f"PatternLearner(level={self.level!r}, {state})"
