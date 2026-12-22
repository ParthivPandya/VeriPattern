"""Deterministic character-class tokenizer used by regex inference and pattern discovery."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

ALPHA, DIGIT, NDIGIT, SPACE, WS, PUNCT, ALNUM = "ALPHA", "DIGIT", "NDIGIT", "SPACE", "WS", "PUNCT", "ALNUM"


@dataclass(frozen=True)
class Token:
    """A maximal run of one character class.

    ``classes`` holds single-letter flags: U upper ASCII, L lower ASCII, W non-ASCII letter, D ASCII digit,
    N non-ASCII decimal digit. For PUNCT tokens ``text`` is the repeated character and ``length`` the repeat count.
    """

    kind: str
    text: str
    classes: str = ""

    @property
    def length(self) -> int:
        return len(self.text)

    @property
    def char(self) -> str:
        return self.text[0]


def char_kind(ch: str) -> str:
    if ch.isascii():
        if ch.isalpha():
            return ALPHA
        if ch.isdigit():
            return DIGIT
        if ch == " ":
            return SPACE
        if ch.isspace():
            return WS
        return PUNCT
    cat = unicodedata.category(ch)
    if cat[0] in {"L", "M"}:
        return ALPHA
    if cat == "Nd":
        return NDIGIT
    if ch.isspace():
        return WS
    return PUNCT


def _alpha_flags(text: str) -> str:
    flags = set()
    for ch in text:
        if not ch.isascii():
            flags.add("W")
        elif ch.isupper():
            flags.add("U")
        else:
            flags.add("L")
    return "".join(sorted(flags))


def tokenize(value: str) -> list[Token]:
    """Split ``value`` into maximal same-class runs. Repeated punctuation of the same character is one token."""
    tokens: list[Token] = []
    i, n = 0, len(value)
    while i < n:
        kind = char_kind(value[i])
        j = i + 1
        if kind == PUNCT:
            while j < n and value[j] == value[i]:
                j += 1
        else:
            while j < n and char_kind(value[j]) == kind:
                j += 1
        text = value[i:j]
        if kind == ALPHA:
            tokens.append(Token(ALPHA, text, _alpha_flags(text)))
        elif kind == DIGIT:
            tokens.append(Token(DIGIT, text, "D"))
        elif kind == NDIGIT:
            tokens.append(Token(NDIGIT, text, "N"))
        else:
            tokens.append(Token(kind, text))
        i = j
    return tokens


def coarsen(tokens: list[Token]) -> list[Token]:
    """Merge adjacent alphabetic/digit runs (no separator between them) into one ALNUM token."""
    out: list[Token] = []
    run: list[Token] = []

    def flush() -> None:
        if len(run) == 1:
            out.append(run[0])
        elif run:
            classes = "".join(sorted({c for t in run for c in t.classes}))
            out.append(Token(ALNUM, "".join(t.text for t in run), classes))
        run.clear()

    for tok in tokens:
        if tok.kind in {ALPHA, DIGIT, NDIGIT}:
            run.append(tok)
        else:
            flush()
            out.append(tok)
    flush()
    return out


def signature(tokens: list[Token]) -> tuple[str, ...]:
    return tuple(f"P{t.char}" if t.kind == PUNCT else t.kind for t in tokens)
