"""Static check for regular expressions that can backtrack exponentially.

Python's ``re`` has no timeout, so the only defence for patterns that arrive in contract or rule files is to refuse the
dangerous shapes up front. The textual nested-quantifier test in ``rules.py`` catches ``(a+)+``; this module adds the
case it misses: an alternation inside an unbounded repetition whose alternatives can start with the same character,
such as ``(a|aa)+`` or ``(?:ORD|ORDER)+``. It parses the pattern with the interpreter's own parser, so it is not fooled by
escaping or character classes.

It is a conservative filter, not a proof: it does not decide every ambiguous pattern, and it relies on the private
``re._parser`` module, so any failure to analyse a pattern falls back to "not flagged" (the regex compiler still validates
syntax). Alternations whose branches start with disjoint characters (``(?:a|b)+``, ``(?:ab|cd)+``) are accepted.
"""

from __future__ import annotations

import re
from typing import Any

_BIG_REPEAT = 10  # a bounded repeat above this is treated like an unbounded one
_NESTED_QUANTIFIER = re.compile(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,\d*\})")


def _used_chars(sub: Any) -> list[tuple[int, int]] | None:
    """Every code-point interval a sub-pattern can consume, or ``None`` when that is open-ended (categories, ``.``, negation)."""
    from re import _constants as c

    out: list[tuple[int, int]] = []
    for op, av in sub:
        if op == c.LITERAL:
            out.append((av, av))
        elif op == c.IN:
            for o, a in av:
                if o == c.LITERAL:
                    out.append((a, a))
                elif o == c.RANGE:
                    out.append((a[0], a[1]))
                else:
                    return None
        elif op in (c.ANY, c.NOT_LITERAL, c.CATEGORY):
            return None
        elif op == c.BRANCH:
            for alt in av[1]:
                inner = _used_chars(alt)
                if inner is None:
                    return None
                out.extend(inner)
        elif op == c.SUBPATTERN:
            inner = _used_chars(av[-1])
            if inner is None:
                return None
            out.extend(inner)
        elif op in (c.MAX_REPEAT, c.MIN_REPEAT, getattr(c, "POSSESSIVE_REPEAT", -1)):
            inner = _used_chars(av[2])
            if inner is None:
                return None
            out.extend(inner)
        elif op in (c.AT, c.GROUPREF) or op in (c.ASSERT, c.ASSERT_NOT):
            continue
        else:
            return None
    return out


def _is_delimited(body: Any, ignore_case: bool) -> bool:
    """True when each repetition must start with a literal character that no branch can itself consume.

    ``(?:\\.(?:a|aa))*`` is safe: after a branch finishes, the next iteration needs a ``.``, so the branch cannot be
    re-split across iterations. ``(?:a(?:a|aa))+`` is not, because the branches can also consume the delimiter ``a``.
    """
    from re import _constants as c

    if ignore_case or not len(body):
        return False
    op, av = body[0]
    if op == c.SUBPATTERN and len(body) == 1:
        return _is_delimited(av[-1], ignore_case)
    if op != c.LITERAL:
        return False
    rest = body[1:]
    used = _used_chars(rest)
    return used is not None and not any(lo <= av <= hi for lo, hi in used)


def _walk_containers(av: Any):
    """Yield every parsed sub-pattern nested anywhere inside an opcode argument."""
    from re import _parser

    if isinstance(av, _parser.SubPattern):
        yield av
    elif isinstance(av, list | tuple):
        for item in av:
            yield from _walk_containers(item)


def _first_chars(sub: Any) -> list[tuple[int, int]] | None:
    """Code-point intervals a sub-pattern can start with, or ``None`` when that cannot be determined cheaply."""
    from re import _constants as c

    if not len(sub):
        return None
    op, av = sub[0]
    if op == c.LITERAL:
        return [(av, av)]
    if op == c.IN:
        out: list[tuple[int, int]] = []
        for o, a in av:
            if o == c.LITERAL:
                out.append((a, a))
            elif o == c.RANGE:
                out.append((a[0], a[1]))
            else:
                return None
        return out
    if op == c.SUBPATTERN:
        return _first_chars(av[-1])
    if op == c.BRANCH:
        merged: list[tuple[int, int]] = []
        for alt in av[1]:
            first = _first_chars(alt)
            if first is None:
                return None
            merged.extend(first)
        return merged
    if op in (c.MAX_REPEAT, c.MIN_REPEAT) and av[0] >= 1:
        return _first_chars(av[2])
    return None


def _overlap(sets: list[list[tuple[int, int]]]) -> bool:
    spans = sorted(span for s in sets for span in s)
    return any(spans[i][1] >= spans[i + 1][0] for i in range(len(spans) - 1))


def _has_ambiguous_branch(sub: Any) -> bool:
    from re import _constants as c

    for op, av in sub:
        if op == c.BRANCH:
            firsts = [_first_chars(alt) for alt in av[1]]
            if any(f is None for f in firsts) or _overlap([f for f in firsts if f is not None]):
                return True
        for inner in _walk_containers(av):
            if _has_ambiguous_branch(inner):
                return True
    return False


def _has_duplicate_alternatives(sub: Any) -> bool:
    """Identical alternatives (``(a|a)+`` parses to ``a(?:|)+``) double the number of paths per repetition, delimiter or not."""
    from re import _constants as c

    for op, av in sub:
        if op == c.BRANCH:
            keys = [repr(alt) for alt in av[1]]
            if len(set(keys)) < len(keys):
                return True
        for inner in _walk_containers(av):
            if _has_duplicate_alternatives(inner):
                return True
    return False


def _risky(sub: Any, ignore_case: bool) -> bool:
    from re import _constants as c

    repeats = {c.MAX_REPEAT, c.MIN_REPEAT, getattr(c, "POSSESSIVE_REPEAT", None)} - {None}
    for op, av in sub:
        if op in repeats:
            _lo, hi, body = av
            repeated_many = hi == c.MAXREPEAT or hi >= _BIG_REPEAT
            if repeated_many and (_has_duplicate_alternatives(body) or (_has_ambiguous_branch(body) and not _is_delimited(body, ignore_case))):
                return True
        for inner in _walk_containers(av):
            if _risky(inner, ignore_case):
                return True
    return False


def has_ambiguous_repetition(pattern: str) -> bool:
    """True when ``pattern`` repeats an alternation whose branches can begin with the same character."""
    try:
        from re import _parser

        parsed = _parser.parse(pattern)
        ignore_case = bool(parsed.state.flags & re.IGNORECASE) or re.search(r"\(\?[a-zA-Z]*i", pattern) is not None
        return _risky(parsed, ignore_case)
    except Exception:  # noqa: BLE001 - private API or invalid syntax: let the regex compiler report real errors
        return False


def unsafe_regex_reason(pattern: str) -> str | None:
    """Why ``pattern`` must not be run against untrusted-length input, or ``None`` when no known hazard was found.

    Covers nested quantifiers such as ``(a+)+`` and repeated ambiguous alternation such as ``(a|aa)+``. A ``None`` result is
    not a proof of safety: other ambiguous shapes exist, and Python's ``re`` has no timeout.
    """
    if _NESTED_QUANTIFIER.search(pattern):
        return "contains a nested quantifier such as '(a+)+', which can cause catastrophic backtracking; rewrite it without nested repetition"
    if has_ambiguous_repetition(pattern):
        return (
            "repeats an alternation whose branches can start with the same character, such as '(a|aa)+', which can cause "
            "catastrophic backtracking; make the branches start differently or avoid repeating the group"
        )
    return None
