"""Deterministic, bounded-complexity regular expression inference from examples.

The algorithm is an alignment approach, not alternation of the examples:

1. Tokenize each distinct example into character-class runs (letters, digits, separators, whitespace, ...).
2. Cluster examples with identical token structure; each cluster becomes one regex alternative.
3. Per token position, learn a literal, a small set of literals, or a character class with a length quantifier.
4. Optionally merge two clusters that differ by one contiguous optional block, e.g. ``-A`` suffixes.

Everything is deterministic for identical input and configuration. Generalisation is controlled by ``level``.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.inference.tokenizer import (
    ALNUM,
    ALPHA,
    DIGIT,
    NDIGIT,
    PUNCT,
    SPACE,
    WS,
    Token,
    coarsen,
    signature,
    tokenize,
)
from veripattern.quality.values import is_missing

LEVELS = ("conservative", "balanced", "broad")
DIALECTS = ("python", "pcre", "javascript", "rust")
_MAX_DISTINCT_TEXTS = 64
_SPECIAL = set("\\.^$*+?{}[]|()")


def _esc(text: str) -> str:
    return "".join("\\" + ch if ch in _SPECIAL else ch for ch in text)


@dataclass
class _Pos:
    kind: str
    char: str | None = None
    texts: Counter[str] = field(default_factory=Counter)
    lengths: set[int] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)
    optional: bool = False
    overflow: bool = False

    def add(self, tok: Token, weight: int) -> None:
        if len(self.texts) < _MAX_DISTINCT_TEXTS or tok.text in self.texts:
            self.texts[tok.text] += weight
        else:
            self.overflow = True
        self.lengths.add(tok.length)
        self.classes.update(tok.classes)

    def clone(self) -> _Pos:
        return _Pos(self.kind, self.char, Counter(self.texts), set(self.lengths), set(self.classes), self.optional, self.overflow)

    def merged(self, other: _Pos) -> _Pos:
        out = self.clone()
        for text, count in other.texts.items():
            if len(out.texts) < _MAX_DISTINCT_TEXTS or text in out.texts:
                out.texts[text] += count
            else:
                out.overflow = True
        out.lengths |= other.lengths
        out.classes |= other.classes
        out.overflow = out.overflow or other.overflow
        return out


@dataclass
class _Cluster:
    sig: tuple[str, ...]
    positions: list[_Pos]
    members: list[str] = field(default_factory=list)
    weight: int = 0
    merged: bool = False


@dataclass(frozen=True)
class RegexAlternative:
    """One structural format inside an inferred regular expression."""

    regex: str
    support: int
    distinct_support: int
    examples: tuple[str, ...]
    segments: tuple[dict[str, Any], ...]
    description: str


@dataclass
class InferredRegex:
    """Result of :func:`infer_regex`. ``regex`` is ``None`` when no reliable expression could be inferred."""

    regex: str | None
    status: str  # inferred | partial | inconclusive | conflicting_examples
    reliable: bool
    level: str
    dialect: str
    anchored: bool
    alternatives: list[RegexAlternative]
    total: int  # non-missing, non-empty training examples (with multiplicity)
    matched: int
    unmatched_examples: list[str]
    negatives_total: int = 0
    negatives_matched: int = 0
    negative_matches: list[str] = field(default_factory=list)
    excluded: dict[str, int] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    evidence: str = "insufficient"  # insufficient | limited | adequate (sample size only, not statistical confidence)
    level_used: str = "balanced"
    reason: str | None = None  # machine-readable cause when no expression is proposed, e.g. "unstructured"
    set_aside_count: int = 0  # examples (with multiplicity) left out as likely noise; they are not matched by the expression
    set_aside_examples: list[str] = field(default_factory=list)
    _py_regex: str | None = field(default=None, repr=False)
    _compiled: re.Pattern[str] | None = field(default=None, repr=False)

    @property
    def coverage(self) -> float:
        return self.matched / self.total if self.total else 0.0

    @property
    def pattern(self) -> str | None:
        return self.regex

    def compile(self) -> re.Pattern[str]:
        if self._compiled is None:
            if self._py_regex is None:
                raise ConfigurationError("No regular expression was inferred; check `status` and `warnings`.")
            self._compiled = re.compile(self._py_regex)
        return self._compiled

    def matches(self, value: Any) -> bool:
        """Full-match test using the Python rendering of the expression (never partial matching)."""
        return isinstance(value, str) and self._py_regex is not None and self.compile().fullmatch(value) is not None

    def explain(self) -> str:
        if self.regex is None:
            return "No regular expression could be inferred. " + " ".join(self.warnings)
        lines = [f"Regex ({self.dialect}, level={self.level_used}): {self.regex}", f"Covers {self.matched} of {self.total} training example(s) ({self.coverage:.1%}); status={self.status}."]
        for i, alt in enumerate(self.alternatives, 1):
            lines.append(f"Format {i}: {alt.description}  [{alt.support} example(s)]")
            for seg in alt.segments:
                opt = " (optional)" if seg.get("optional") else ""
                lines.append(f"  - {seg['description']}{opt}  ->  {seg['regex']}")
        if self.assumptions:
            lines.append("Assumptions:")
            lines.extend(f"  * {a}" for a in self.assumptions)
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  ! {w}" for w in self.warnings)
        if self.negatives_total:
            lines.append(f"Negative examples matched: {self.negatives_matched} of {self.negatives_total}.")
        lines.append(f"Evidence: {self.evidence} (sample size indicator, not statistical confidence).")
        return "\n".join(lines)

    def to_dict(self, *, include_examples: bool = True) -> dict[str, Any]:
        return {
            "regex": self.regex, "status": self.status, "reliable": self.reliable, "reason": self.reason, "level": self.level_used, "dialect": self.dialect,
            "anchored": self.anchored, "coverage": round(self.coverage, 6), "total": self.total, "matched": self.matched,
            "negatives_total": self.negatives_total, "negatives_matched": self.negatives_matched, "excluded": dict(self.excluded),
            "assumptions": list(self.assumptions), "warnings": list(self.warnings), "evidence": self.evidence,
            "set_aside": {"count": self.set_aside_count, **({"examples": list(self.set_aside_examples)} if include_examples else {})},
            "alternatives": [
                {"regex": a.regex, "support": a.support, "description": a.description,
                 "segments": [{k: v for k, v in s.items() if include_examples or k != "examples"} for s in a.segments],
                 **({"examples": list(a.examples)} if include_examples else {})}
                for a in self.alternatives
            ],
        }  # fmt: skip

    def __str__(self) -> str:
        return self.regex or ""


# rendering -------------------------------------------------------------------------------------------------------------
def _quant(lengths: set[int], level: str, *, exact_only: bool = False) -> str:
    lo, hi = min(lengths), max(lengths)
    if lo == hi:
        return "" if lo == 1 else f"{{{lo}}}"
    if level == "broad" and not exact_only:
        return "+" if lo == 1 else f"{{{lo},}}"
    return f"{{{lo},{hi}}}"


def _letter_class(flags: set[str], dialect: str) -> str:
    if "W" in flags:
        return "[^\\W\\d_]" if dialect == "python" else "\\p{L}"
    if flags == {"U"}:
        return "[A-Z]"
    if flags == {"L"}:
        return "[a-z]"
    return "[A-Za-z]"


def _digit_class(kind: str, dialect: str) -> str:
    if kind == NDIGIT:
        return "\\d" if dialect == "python" else "\\p{Nd}"
    return "[0-9]"


def _alnum_class(flags: set[str], dialect: str) -> str:
    if flags & {"W", "N"}:
        return "[^\\W_]" if dialect == "python" else "[\\p{L}\\p{Nd}]"
    parts = ("A-Z" if "U" in flags else "") + ("a-z" if "L" in flags else "") + ("0-9" if "D" in flags else "")
    return f"[{parts}]"


def _describe_class(pos: _Pos) -> str:
    lo, hi = min(pos.lengths), max(pos.lengths)
    size = f"{lo}" if lo == hi else f"{lo}-{hi}"
    if pos.kind in {DIGIT, NDIGIT}:
        return f"{size} digit(s)"
    if pos.kind == ALPHA:
        case = "uppercase " if pos.classes == {"U"} else "lowercase " if pos.classes == {"L"} else ""
        return f"{size} {case}letter(s)"
    return f"{size} alphanumeric character(s)"


def _render(pos: _Pos, level: str, dialect: str, idx: int, notes: list[str], support: int, trust_literals: bool = True) -> tuple[str, str, bool]:
    """Return ``(regex piece, description, is_variable)`` for one token position."""
    if pos.kind == PUNCT:
        piece = _esc(pos.char or "") + _quant(pos.lengths, level, exact_only=True)
        return piece, f"separator {pos.char!r}" + ("" if pos.lengths == {1} else " (repeated)"), False
    if pos.kind == SPACE:
        return " " + _quant(pos.lengths, level, exact_only=True), "space", False
    if pos.kind == WS:
        return "\\s" + _quant(pos.lengths, level, exact_only=True), "whitespace", False
    distinct = len(pos.texts)
    constant = distinct == 1 and not pos.overflow
    literal_ok = (
        constant and trust_literals and (level == "conservative" or (level == "balanced" and pos.kind in {ALPHA, ALNUM}))
        and len(next(iter(pos.texts))) <= 32
    )  # fmt: skip
    if literal_ok:
        text = next(iter(pos.texts))
        notes.append(f"'{text}' was constant in all {support} example(s) and is treated as a required literal")
        return _esc(text), f"literal {text!r}", False
    if constant and level != "broad":
        notes.append(f"segment {idx} was always {next(iter(pos.texts))!r} but is generalised to a {pos.kind.lower()} class")
    enum_ok = (
        level != "broad" and pos.kind in {ALPHA, ALNUM} and not pos.overflow and 2 <= distinct <= 3
        and all(c >= 2 and len(t) <= 24 for t, c in pos.texts.items())
    )  # fmt: skip
    if enum_ok:
        options = [t for t, _ in sorted(pos.texts.items(), key=lambda kv: (-kv[1], kv[0]))]
        notes.append(f"segment {idx} is restricted to the observed values {options}")
        return "(?:" + "|".join(_esc(t) for t in options) + ")", "one of " + ", ".join(repr(t) for t in options), True
    if pos.kind == ALPHA:
        base = _letter_class(pos.classes, dialect)
    elif pos.kind in {DIGIT, NDIGIT}:
        base = _digit_class(pos.kind, dialect)
    else:
        base = _alnum_class(pos.classes, dialect)
    quant = _quant(pos.lengths, level)
    lo, hi = min(pos.lengths), max(pos.lengths)
    if level != "broad":
        notes.append(f"segment {idx} had length {lo}" + ("" if lo == hi else f"-{hi}") + "; other lengths will not match")
    return base + quant, _describe_class(pos), True


def _alternative(cluster: _Cluster, level: str, dialect: str, named: bool, prefix: str, support: int, trust_literals: bool = True) -> tuple[str, list[dict[str, Any]], list[str]]:
    notes: list[str] = []
    pieces: list[tuple[str, bool]] = []
    segments: list[dict[str, Any]] = []
    group_no = 0
    for idx, pos in enumerate(cluster.positions, 1):
        piece, desc, variable = _render(pos, level, dialect, idx, notes, support, trust_literals)
        if named and variable:
            group_no += 1
            name = f"{prefix}seg{group_no}"
            piece = (f"(?P<{name}>{piece})" if dialect == "python" else f"(?<{name}>{piece})")
        pieces.append((piece, pos.optional))
        segments.append({
            "index": idx, "description": desc, "regex": piece, "optional": pos.optional,
            "examples": [t for t, _ in pos.texts.most_common(3)] if variable else [],
            "kind": pos.kind.lower(), "min_length": min(pos.lengths), "max_length": max(pos.lengths), "classes": "".join(sorted(pos.classes)),
            "separator": pos.char if pos.kind == PUNCT else None, "literal": next(iter(pos.texts)) if desc.startswith("literal ") else None,
        })  # fmt: skip
    out: list[str] = []
    i = 0
    while i < len(pieces):
        if pieces[i][1]:
            j = i
            while j < len(pieces) and pieces[j][1]:
                j += 1
            out.append("(?:" + "".join(p for p, _ in pieces[i:j]) + ")?")
            i = j
        else:
            out.append(pieces[i][0])
            i += 1
    return "".join(out), segments, notes


# clustering --------------------------------------------------------------------------------------------------------------
def _cluster(weights: Counter[str], coarse: bool) -> list[_Cluster]:
    by_sig: dict[tuple[str, ...], _Cluster] = {}
    for text, weight in weights.items():
        tokens = tokenize(text)
        if coarse:
            tokens = coarsen(tokens)
        sig = signature(tokens)
        cluster = by_sig.get(sig)
        if cluster is None:
            cluster = _Cluster(sig, [_Pos(t.kind, t.char if t.kind == PUNCT else None) for t in tokens])
            by_sig[sig] = cluster
        for pos, tok in zip(cluster.positions, tokens, strict=True):
            pos.add(tok, weight)
        cluster.members.append(text)
        cluster.weight += weight
    return sorted(by_sig.values(), key=lambda c: (-c.weight, c.sig))


def _conflicting_literals(a: _Pos, b: _Pos) -> bool:
    """Two aligned letter segments that are each constant but different (ORD vs ORDER) are different formats."""
    if a.kind not in {ALPHA, ALNUM}:
        return False
    return len(a.texts) == 1 and len(b.texts) == 1 and not a.overflow and not b.overflow and set(a.texts) != set(b.texts)


_MERGE_LIMIT = 64  # only the heaviest formats take part in optional-block merging; merging is pairwise and restarts after each merge


def _merge_optional(clusters: list[_Cluster]) -> list[_Cluster]:
    """Absorb a cluster into a larger one when it equals the larger one minus one contiguous block."""
    ordered = sorted(clusters, key=lambda c: (-c.weight, c.sig))
    merged = _merge_optional_all(ordered[:_MERGE_LIMIT])
    return sorted(merged + ordered[_MERGE_LIMIT:], key=lambda c: (-c.weight, c.sig))


def _merge_optional_all(clusters: list[_Cluster]) -> list[_Cluster]:
    changed = True
    while changed:
        changed = False
        for big in clusters:
            if big.merged:
                continue
            for small in clusters:
                if small is big or small.merged or len(small.sig) >= len(big.sig) or not small.sig:
                    continue
                gap = len(big.sig) - len(small.sig)
                k = next((k for k in (len(small.sig), 0) if small.sig[:k] == big.sig[:k] and small.sig[k:] == big.sig[k + gap :]), None)
                if k is None:
                    continue
                aligned = [(big.positions[i], small.positions[i]) for i in range(k)] + [
                    (big.positions[k + gap + j], small.positions[k + j]) for j in range(len(small.sig) - k)
                ]
                if any(_conflicting_literals(a, b) for a, b in aligned):
                    continue
                positions = [big.positions[i].merged(small.positions[i]) for i in range(k)]
                for i in range(k, k + gap):
                    block = big.positions[i].clone()
                    block.optional = True
                    positions.append(block)
                positions += [big.positions[k + gap + j].merged(small.positions[k + j]) for j in range(len(small.sig) - k)]
                merged = _Cluster(big.sig, positions, big.members + small.members, big.weight + small.weight, merged=True)
                clusters = [c for c in clusters if c is not big and c is not small] + [merged]
                clusters.sort(key=lambda c: (-c.weight, c.sig))
                changed = True
                break
            if changed:
                break
    return clusters


_WORD_KINDS = {ALPHA, DIGIT, NDIGIT, ALNUM}


def _unify_alnum(clusters: list[_Cluster]) -> list[_Cluster]:
    """Merge clusters with the same separators whose word segments differ only by letter/digit/alphanumeric kind.

    A segment that is sometimes all digits and sometimes mixed (UUID groups, random codes) is one alphanumeric segment.
    Groups that differ by letters versus digits alone (no mixed segment involved) are different formats and stay apart.
    """
    groups: dict[tuple[Any, ...], list[_Cluster]] = {}
    for c in clusters:
        groups.setdefault(tuple(("W" if p.kind in _WORD_KINDS else p.kind, p.char, p.optional) for p in c.positions), []).append(c)
    out: list[_Cluster] = []
    for group in groups.values():
        if len(group) < 2:
            out.extend(group)
            continue
        width = len(group[0].positions)
        mixed = [i for i in range(width) if len({c.positions[i].kind for c in group}) > 1]
        if any(group[0].positions[i].kind in _WORD_KINDS and ALNUM not in {c.positions[i].kind for c in group} for i in mixed):
            out.extend(group)
            continue
        positions = [group[0].positions[i].clone() for i in range(width)]
        for c in group[1:]:
            positions = [positions[i].merged(c.positions[i]) for i in range(width)]
        for i in mixed:
            positions[i].kind = ALNUM
        sig = tuple(f"P{p.char}" if p.kind == PUNCT else p.kind for p in positions)
        out.append(_Cluster(sig, positions, [m for c in group for m in c.members], sum(c.weight for c in group), merged=True))
    return sorted(out, key=lambda c: (-c.weight, c.sig))


def _has_interleaving(clusters: list[_Cluster]) -> bool:
    """Cheap precheck: the coarse pass can only change anything if some format has a letter run directly next to a digit run."""
    letters, digits = {ALPHA}, {DIGIT, NDIGIT}
    return any((a in letters and b in digits) or (a in digits and b in letters) for c in clusters for a, b in zip(c.sig, c.sig[1:], strict=False))


def _literal_free(clusters: list[_Cluster], total: int) -> bool:
    """True when no sizeable, repeated format contains a well-supported constant letter segment (a stable literal such as ``ORD``).

    A constant needs real support (at least 3 examples and 5% of the data); a coincidental letter in one or two values is not a literal.
    """
    support = max(3, 0.05 * total)
    for c in clusters:
        if len(c.members) < 2 or c.weight / total < 0.05:
            continue
        if any(p.kind in {ALPHA, ALNUM} and len(p.texts) == 1 and not p.overflow and sum(p.texts.values()) >= support for p in c.positions):
            return False
    return True


def _prepare(samples: Iterable[Any], max_samples: int, max_value_length: int) -> tuple[Counter[str], dict[str, int], list[str]]:
    excluded = {"missing": 0, "empty": 0, "too_long": 0}
    warnings: list[str] = []
    weights: Counter[str] = Counter()
    for raw in samples:
        if is_missing(raw):
            excluded["missing"] += 1
            continue
        text = raw if isinstance(raw, str) else str(raw)
        if text == "":
            excluded["empty"] += 1
        elif len(text) > max_value_length:
            excluded["too_long"] += 1
        else:
            weights[text] += 1
    if len(weights) > max_samples:
        keep = set(random.Random(0).sample(sorted(weights), max_samples))  # nosec B311
        dropped = sum(w for t, w in weights.items() if t not in keep)
        weights = Counter({t: w for t, w in weights.items() if t in keep})
        excluded["sampled_out"] = dropped
        warnings.append(f"More than {max_samples} distinct values; a deterministic sample of distinct values was used.")
    if excluded["too_long"]:
        warnings.append(f"{excluded['too_long']} value(s) longer than {max_value_length} characters were excluded.")
    if excluded["empty"]:
        warnings.append(f"{excluded['empty']} empty string(s) were excluded; the regex does not match the empty string.")
    return weights, {k: v for k, v in excluded.items() if v}, warnings


def _split_noise(clusters: list[_Cluster], total: int, floor: float) -> tuple[list[_Cluster], list[str]]:
    """Set aside formats under a support floor when another format clearly dominates.

    Without this, a few placeholders (``N/A``, ``unknown``, ``???``) form tiny formats that ``_merge_optional`` folds into the
    dominant one, widening it until it accepts values nobody wrote. Returns the kept clusters and the set-aside example texts.
    """
    if len(clusters) < 2 or total == 0 or clusters[0].weight / total < _NOISE_DOMINANCE:
        return clusters, []
    rare = [c for c in clusters[1:] if c.weight / total < floor]
    if not rare:
        return clusters, []
    drop = {id(c) for c in rare}
    return [c for c in clusters if id(c) not in drop], [m for c in rare for m in c.members]


_NOISE_DOMINANCE = 0.9  # a format must cover at least this share before rarer formats are treated as noise


def _build(weights: Counter[str], level: str, dialect: str, anchored: bool, named: bool, max_alternatives: int, noise_floor: float | None = None) -> tuple[str | None, str | None, list[RegexAlternative], list[str], list[str], str, list[str]]:
    """Return (regex, python_regex, alternatives, assumptions, warnings, level_used, set_aside_examples)."""
    coarse = level == "broad"
    first = _cluster(weights, coarse)
    aside: list[str] = []
    if noise_floor is not None:
        first, aside = _split_noise(first, sum(weights.values()), noise_floor)
        if aside:
            dropped = set(aside)
            weights = Counter({t: w for t, w in weights.items() if t not in dropped})
    clusters = _merge_optional(_unify_alnum(first) if coarse else first)
    used_level = level
    warnings: list[str] = []
    if aside:
        warnings.append(
            f"{len(aside)} distinct example(s) in formats under {noise_floor:.0%} of the data were set aside before generalising, because one format dominates "
            f"(at least {_NOISE_DOMINANCE:.0%}). They may be placeholders or errors and the expression does not match them; pass noise_floor=None to include them."
        )
    if not coarse and len(clusters) > 1 and _has_interleaving(clusters) and (len(clusters) > max_alternatives or _literal_free(clusters, sum(weights.values()))):
        unified = _merge_optional(_unify_alnum(_cluster(weights, True)))
        if len(unified) < len(clusters):
            clusters = unified
            warnings.append(
                "Letters and digits were interleaved differently from value to value without a stable literal; "
                "they were merged into alphanumeric segments."
            )
    kept = clusters[:max_alternatives]
    if len(clusters) > max_alternatives:
        rest = sum(c.weight for c in clusters[max_alternatives:])
        warnings.append(f"{len(clusters) - max_alternatives} minor format(s) covering {rest} example(s) were left out; raise max_alternatives to include them.")
    if not kept:
        return None, None, [], [], warnings, used_level, aside
    alts: list[RegexAlternative] = []
    py_parts: list[str] = []
    out_parts: list[str] = []
    assumptions: list[str] = []
    multi = len(kept) > 1
    for n, cluster in enumerate(kept, 1):
        prefix = f"f{n}_" if multi else ""
        trust = len(cluster.members) >= 2 or cluster.weight >= 5 or not multi
        body, segments, notes = _alternative(cluster, used_level, dialect, named, prefix, cluster.weight, trust)
        py_body = _alternative(cluster, used_level, "python", False, "", cluster.weight, trust)[0] if (dialect != "python" or named) else body
        desc = " + ".join(s["description"] for s in segments)
        alts.append(RegexAlternative(body, cluster.weight, len(cluster.members), tuple(cluster.members[:3]), tuple(segments), desc))
        out_parts.append(body)
        py_parts.append(py_body)
        assumptions.extend(notes)
    alts_sorted = alts
    assumptions = list(dict.fromkeys(assumptions))

    def join(parts: list[str]) -> str:
        core = parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"
        return f"^{core}$" if anchored else core

    return join(out_parts), join(py_parts), alts_sorted, assumptions, warnings, used_level, aside


def infer_regex(
    samples: Iterable[Any],
    *,
    negatives: Iterable[Any] | None = None,
    level: str = "balanced",
    anchored: bool = True,
    max_alternatives: int = 5,
    named_groups: bool = False,
    dialect: str = "python",
    max_samples: int = 100_000,
    max_value_length: int = 256,
    max_regex_length: int = 2000,
    min_samples: int = 5,
    exact_enumeration: bool = False,
    noise_floor: float | None = 0.02,
) -> InferredRegex:
    """Infer a readable full-match regular expression from example strings.

    ``level`` controls generalisation: ``conservative`` keeps every constant segment literal, ``balanced`` (default)
    keeps constant letters but generalises digits, ``broad`` generalises everything and allows unbounded lengths.
    ``negatives`` are strings the expression must not match. The result reports coverage, matched negatives,
    assumptions and warnings; it never claims statistical confidence. ``exact_enumeration=True`` explicitly requests an
    alternation of the (distinct) examples instead of a generalised pattern.

    ``noise_floor`` (default 2 %) sets aside formats that each cover less than that share of the examples when a single
    format covers at least 90 %: placeholders such as ``N/A`` or ``unknown`` would otherwise widen the main format. Set-aside
    values are not matched (the result is then ``partial``) and are listed in ``set_aside_examples``. ``None`` disables this.
    A rare but legitimate format is set aside the same way, and a few odd values *inside* the dominant format's structure
    (for example one very long number) can still widen its length range.
    """
    if level not in LEVELS:
        raise ConfigurationError(f"level must be one of {LEVELS}, got {level!r}.")
    if dialect not in DIALECTS:
        raise ConfigurationError(f"dialect must be one of {DIALECTS}, got {dialect!r}.")
    if max_alternatives < 1:
        raise ConfigurationError("max_alternatives must be at least 1.")
    if noise_floor is not None and not 0 <= noise_floor <= 0.5:
        raise ConfigurationError("noise_floor must be between 0 and 0.5, or None to disable it.")
    weights, excluded, warnings = _prepare(samples, max_samples, max_value_length)
    total = sum(weights.values())
    neg_list = [n for n in (negatives or []) if isinstance(n, str)]
    evidence = "insufficient" if len(weights) < min_samples else "limited" if len(weights) < 30 else "adequate"
    base = {"level": level, "dialect": dialect, "anchored": anchored, "excluded": excluded, "evidence": evidence, "negatives_total": len(neg_list)}
    if total == 0:
        return InferredRegex(None, "inconclusive", False, alternatives=[], total=0, matched=0, unmatched_examples=[], warnings=[*warnings, "No usable (non-missing, non-empty) examples were supplied."], level_used=level, **base)
    if evidence == "insufficient":
        warnings.append(f"Only {len(weights)} distinct example(s): the inferred pattern is a hypothesis, not evidence of the real format.")

    if exact_enumeration:
        distinct = sorted(weights)
        if len(distinct) > 500:
            warnings.append("Exact enumeration is limited to 500 distinct values; use generalised inference instead.")
            return InferredRegex(None, "inconclusive", False, alternatives=[], total=total, matched=0, unmatched_examples=[], warnings=warnings, level_used=level, **base)
        core = "|".join(_esc(v) for v in distinct)
        regex = f"^(?:{core})$" if anchored else f"(?:{core})"
        alt = RegexAlternative(regex, total, len(distinct), tuple(distinct[:3]), (), f"exact enumeration of {len(distinct)} value(s)")
        res = InferredRegex(regex, "inferred", True, alternatives=[alt], total=total, matched=total, unmatched_examples=[], warnings=[*warnings, "Exact enumeration will not match any unseen value."], assumptions=["Only the supplied values are accepted."], level_used=level, **base)
        res._py_regex = regex
        _score_negatives(res, neg_list)
        return res

    tried = [level] if level == "conservative" else [level, "conservative"]
    result: InferredRegex | None = None
    for attempt in tried:
        regex, py_regex, alts, assumptions, build_warnings, used, aside = _build(weights, attempt, dialect, anchored, named_groups, max_alternatives, noise_floor)
        if regex is not None and len(regex) > max_regex_length:
            warnings.append(f"The inferred expression exceeded {max_regex_length} characters and was discarded.")
            regex = py_regex = None
        res = InferredRegex(regex, "inconclusive", False, alternatives=alts, total=total, matched=0, unmatched_examples=[], assumptions=assumptions, warnings=[*warnings, *build_warnings], level_used=used, **base)
        res._py_regex = py_regex
        res.set_aside_count = sum(weights[t] for t in aside)
        res.set_aside_examples = aside[:5]
        if py_regex is not None:
            compiled = re.compile(py_regex)
            res._compiled = compiled
            matched = 0
            unmatched: list[str] = []
            for text, weight in weights.items():
                if compiled.fullmatch(text):
                    matched += weight
                elif len(unmatched) < 5:
                    unmatched.append(text)
            res.matched, res.unmatched_examples = matched, unmatched
            res.status = "inferred" if matched == total else "partial"
            res.reliable = True
        _score_negatives(res, neg_list)
        result = res
        if res.negatives_matched == 0:
            if attempt != level:
                res.warnings.append("Generalisation was lowered to 'conservative' to exclude the negative examples.")
            break
    if result is None:  # pragma: no cover - the loop always runs at least once
        raise RuntimeError("regex inference produced no result")
    if result.negatives_matched:
        result.status, result.reliable = "conflicting_examples", False
        result.warnings.append(
            f"{result.negatives_matched} negative example(s) still match; the positive and negative examples cannot be separated by structure alone."
        )
    if (
        result.regex is not None and result.status == "partial" and result.alternatives
        and result.alternatives[0].support / total < _DOMINANT_SHARE and result.matched / total < _MIN_EXPLAINED
    ):
        _decline_unstructured(result, total)
    if result.regex is not None:
        _quality_warnings(result, weights)
    return result


_DOMINANT_SHARE = 0.5  # a format covering at least this share of the examples is "the" format
_MIN_EXPLAINED = 0.75  # without a dominant format, an expression must describe at least this share of its own examples


def _decline_unstructured(res: InferredRegex, total: int) -> None:
    """No dominant format and most examples left unexplained: report that no reliable format exists instead of guessing."""
    res.warnings.append(
        f"No format covers at least {_DOMINANT_SHARE:.0%} of the examples and the expression would describe only {res.matched / total:.0%} of them: "
        "the values appear unstructured (free text, names or random strings), so no regular expression is proposed. "
        "Raise max_alternatives to force a (likely overfitted) expression."
    )
    res.regex = res._py_regex = res._compiled = None
    res.status, res.reliable, res.reason = "inconclusive", False, "unstructured"
    res.matched, res.unmatched_examples, res.alternatives, res.assumptions = 0, [], [], []


def _score_negatives(res: InferredRegex, negatives: list[str]) -> None:
    if not negatives or res._py_regex is None:
        res.negatives_matched = 0
        return
    compiled = re.compile(res._py_regex)
    hits = [n for n in negatives if compiled.fullmatch(n)]
    res.negatives_matched = len(hits)
    res.negative_matches = hits[:5]


def _quality_warnings(res: InferredRegex, weights: Counter[str]) -> None:
    distinct = len(weights)
    if res.level_used == "broad":
        res.warnings.append("Broad generalisation accepts unbounded lengths and any value of each character class (overgeneralisation risk).")
    if len(res.alternatives) >= 3 and distinct >= 5 and all(a.distinct_support == 1 for a in res.alternatives):
        res.warnings.append("Every format was seen once: the expression may be overly specific, or the values may have no shared structure.")
    if res.alternatives and res.alternatives[0].support / max(res.total, 1) < 0.5 and len(res.alternatives) >= 3:
        res.warnings.append("No single format dominates; the values may be unstructured.")
    if len(res.alternatives) >= 2 and res.total >= 50 and res.alternatives[0].support / res.total >= 0.9:
        minor = [a for a in res.alternatives[1:] if a.support / res.total < 0.02]
        if minor:
            res.warnings.append(
                f"{len(minor)} minor format(s) each cover under 2% of the examples (e.g. {minor[0].regex!r}). They may be placeholders or noise such as 'N/A'; "
                "they can also have widened the main format. Clean the examples or review the expression before enforcing it."
            )
