"""Sample strings from the regular expressions that pattern discovery produces.

Supports the subset VeriPattern itself generates: literals and escapes, character classes (ranges, ``\\d``, ``[^\\W\\d_]``),
alternation, groups and the quantifiers ``? * + {n} {n,m} {n,}``. Anchors are ignored. Anything else (back-references,
look-around, conditionals) raises :class:`UnsupportedPatternError`, because silently producing non-matching text would be
worse than saying so. Unbounded repeats are capped at ``min + 8`` characters and the output length is bounded.

Each pattern is parsed and compiled into a small node tree once (cached), so sampling many values is cheap.
"""

from __future__ import annotations

import random
import string
from functools import lru_cache
from typing import Any

from veripattern.core.exceptions import ConfigurationError

_POOL = string.ascii_letters + string.digits + "_" + " " + string.punctuation
_UNBOUNDED_EXTRA = 8
_MAX_LENGTH = 10_000


class UnsupportedPatternError(ConfigurationError):
    """The regular expression uses a construct the sampler does not support."""


def _category_matches(category: Any, ch: str) -> bool:
    from re import _constants as c

    digit, space, word = ch.isdigit(), ch.isspace(), ch.isalnum() or ch == "_"
    table = {
        c.CATEGORY_DIGIT: digit, c.CATEGORY_NOT_DIGIT: not digit, c.CATEGORY_SPACE: space, c.CATEGORY_NOT_SPACE: not space,
        c.CATEGORY_WORD: word, c.CATEGORY_NOT_WORD: not word,
    }  # fmt: skip
    for attr, value in (("CATEGORY_UNI_DIGIT", digit), ("CATEGORY_UNI_NOT_DIGIT", not digit), ("CATEGORY_UNI_SPACE", space),
                        ("CATEGORY_UNI_NOT_SPACE", not space), ("CATEGORY_UNI_WORD", word), ("CATEGORY_UNI_NOT_WORD", not word)):  # fmt: skip
        if hasattr(c, attr):
            table[getattr(c, attr)] = value
    if category in table:
        return table[category]
    raise UnsupportedPatternError(f"Unsupported character category {category}.")


def _class_pool(items: Any) -> tuple[str, ...]:
    from re import _constants as c

    negate = any(op == c.NEGATE for op, _ in items)

    def member(ch: str) -> bool:
        for op, av in items:
            if op == c.LITERAL and ord(ch) == av:
                return True
            if op == c.RANGE and av[0] <= ord(ch) <= av[1]:
                return True
            if op == c.CATEGORY and _category_matches(av, ch):
                return True
        return False

    pool = tuple(ch for ch in _POOL if member(ch) != negate)
    if pool:
        return pool
    explicit = [chr(av) for op, av in items if op == c.LITERAL] + [chr(rng[0]) for op, rng in items if op == c.RANGE]
    if explicit and not negate:
        return tuple(explicit)  # e.g. a non-ASCII class: fall back to its explicit members
    raise UnsupportedPatternError("A character class has no members the sampler can produce.")


def _compile(sub: Any) -> list[tuple[Any, ...]]:
    from re import _constants as c

    nodes: list[tuple[Any, ...]] = []
    for op, av in sub:
        if op == c.LITERAL:
            nodes.append(("lit", chr(av)))
        elif op == c.NOT_LITERAL:
            nodes.append(("pool", tuple(ch for ch in string.ascii_letters + string.digits if ord(ch) != av)))
        elif op == c.ANY:
            nodes.append(("pool", tuple(string.ascii_letters)))
        elif op == c.IN:
            nodes.append(("pool", _class_pool(av)))
        elif op == c.BRANCH:
            nodes.append(("branch", [_compile(alt) for alt in av[1]]))
        elif op == c.SUBPATTERN:
            nodes.extend(_compile(av[-1]))
        elif op in (c.MAX_REPEAT, c.MIN_REPEAT, getattr(c, "POSSESSIVE_REPEAT", -1)):
            lo, hi, body = av
            nodes.append(("rep", lo, lo + _UNBOUNDED_EXTRA if hi == c.MAXREPEAT else hi, _compile(body)))
        elif op == c.AT:
            continue
        else:
            raise UnsupportedPatternError(f"Unsupported regular-expression construct {op}.")
    return nodes


@lru_cache(maxsize=512)
def _compiled(pattern: str) -> list[tuple[Any, ...]]:
    from re import _parser

    try:
        parsed = _parser.parse(pattern)
    except Exception as exc:
        raise UnsupportedPatternError(f"Cannot parse {pattern!r}: {exc}") from exc
    return _compile(parsed)


def _run(nodes: list[tuple[Any, ...]], rng: random.Random, out: list[str], budget: list[int]) -> None:
    for node in nodes:
        kind = node[0]
        if kind == "lit":
            out.append(node[1])
            budget[0] -= len(node[1])
        elif kind == "pool":
            out.append(rng.choice(node[1]))
            budget[0] -= 1
        elif kind == "branch":
            _run(rng.choice(node[1]), rng, out, budget)
        else:
            for _ in range(rng.randint(node[1], node[2])):
                _run(node[3], rng, out, budget)
                if budget[0] < 0:
                    break
        if budget[0] < 0:
            raise UnsupportedPatternError("The sampled text would exceed the length limit.")


def sample_regex(pattern: str, rng: random.Random) -> str:
    """One random string that fully matches ``pattern`` (see the module notes for the supported subset)."""
    out: list[str] = []
    _run(_compiled(pattern), rng, out, [_MAX_LENGTH])
    return "".join(out)
