"""LLM / generative-AI dataset validation. Structural and statistical checks only: nothing here judges factual
correctness or answer quality, and no dataset content leaves the machine. Reports never contain record text."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import statistics
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from veripattern.core.exceptions import ConfigurationError, UnsupportedInputError
from veripattern.llm.formats import (
    FormatSpec,
    get_format,
    messages_of,
    normalize_role,
    resolve,
    strip_fence,
    validate_record,
)
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.results import ResultBuilder, Severity, ValidationIssue, ValidationResult

# PII / secrets -------------------------------------------------------------------------------------------------------------------
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_PHONE = re.compile(
    r"(?<![\w.+])(?:\+\d{1,3}[ .-]?\(?\d{1,4}\)?[ .-]?\d{3,4}[ .-]?\d{3,4}(?!\d)|(?<![\d])\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d))"
)
_SSN = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
_SECRET = re.compile(r"\b(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|sk-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)")


def _luhn(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
        flip = not flip
    return total % 10 == 0


def detect_pii(text: str) -> Counter[str]:
    """Counts of *potential* personal data / secrets by type. Regex-based and incomplete by nature; never returns the matches."""
    found: Counter[str] = Counter()
    found["email"] += len(_EMAIL.findall(text))
    found["phone"] += len(_PHONE.findall(text))
    found["us_ssn"] += len(_SSN.findall(text))
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found["payment_card"] += 1
    found["ipv4"] += len(_IPV4.findall(text))
    found["secret_or_key"] += len(_SECRET.findall(text))
    return +found


# scripts ---------------------------------------------------------------------------------------------------------------------------
_SCRIPT_RANGES = (
    (0x0041, 0x024F, "Latin"), (0x1E00, 0x1EFF, "Latin"), (0x0370, 0x03FF, "Greek"), (0x0400, 0x052F, "Cyrillic"), (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"), (0x0900, 0x097F, "Devanagari"), (0x0E00, 0x0E7F, "Thai"), (0x3040, 0x30FF, "Japanese kana"),
    (0x3400, 0x9FFF, "Han"), (0xAC00, 0xD7AF, "Hangul"),
)  # fmt: skip


def script_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        for lo, hi, name in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] += 1
                break
        else:
            counts["Other"] += 1
    return counts


def dominant_script(text: str) -> str | None:
    counts = script_counts(text)
    total = sum(counts.values())
    if total < 8:
        return None
    name, n = counts.most_common(1)[0]
    return name if n / total >= 0.6 else "Mixed"


# tokens ------------------------------------------------------------------------------------------------------------------------------
def make_token_counter(tokenizer: Any) -> tuple[Callable[[str], int], str]:
    """Return ``(count_fn, method)``. ``method`` states plainly whether counts are exact or estimated."""
    if tokenizer is None:
        return (lambda t: math.ceil(len(t) / 4)), "estimated (characters / 4)"
    if callable(tokenizer) and not hasattr(tokenizer, "encode"):
        return (lambda t: int(tokenizer(t))), "exact (user-supplied counter)"
    if hasattr(tokenizer, "encode"):
        return (lambda t: len(tokenizer.encode(t))), "exact (tokenizer.encode)"
    raise ConfigurationError("tokenizer must be a callable text -> int or an object with .encode(text).")


# loading -----------------------------------------------------------------------------------------------------------------------------
def load_records(data: Any, fmt: str | None = None) -> tuple[list[Any], list[tuple[int, str]], str]:
    """Return ``(records, load_errors, source)``. For JSONL a record index is the zero-based line index."""
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        kind = fmt or os.path.splitext(path)[1].lower().lstrip(".")
        source = os.path.basename(path)
        if kind in {"jsonl", "ndjson"}:
            records: list[Any] = []
            errors: list[tuple[int, str]] = []
            with open(path, encoding="utf-8-sig") as handle:
                for i, line in enumerate(handle):
                    if not line.strip():
                        records.append(None)
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        records.append(None)
                        errors.append((i, f"invalid JSON: {exc.msg} (column {exc.colno})"))
            return records, errors, source
        if kind == "json":
            try:
                with open(path, encoding="utf-8-sig") as handle:
                    payload = json.load(handle)
            except json.JSONDecodeError as exc:
                raise UnsupportedInputError(f"{source} is not valid JSON (line {exc.lineno}): {exc.msg}.") from exc
            if isinstance(payload, Mapping):
                payload = next((v for v in payload.values() if isinstance(v, list)), [payload])
            if not isinstance(payload, list):
                raise UnsupportedInputError(f"{source} must contain a JSON array of records.")
            return payload, [], source
        if kind in {"csv", "tsv", "parquet"}:
            from veripattern.quality.table import load_table

            table = load_table(path, fmt=kind, empty_as_missing=False)
            rows = [{k: _maybe_json(v) for k, v in row.items()} for row in table.iter_rows()]
            return rows, [], source
        raise UnsupportedInputError(f"Unsupported dataset file type {kind!r}; use .jsonl, .json, .csv, .tsv or .parquet.")
    if isinstance(data, Mapping):
        raise UnsupportedInputError("Pass a list of records (or a file path), not a single dict.")
    if hasattr(data, "to_dict") and hasattr(data, "columns"):  # DataFrame
        return data.to_dict("records"), [], "dataframe"
    if hasattr(data, "to_pylist"):
        return data.to_pylist(), [], "arrow"
    if hasattr(data, "__iter__"):
        return list(data), [], "records"
    raise UnsupportedInputError(f"Cannot read records from {type(data).__name__}.")


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in {"[", "{"}:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


# configuration and report ------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMConfig:
    max_tokens: int | None = None
    tokenizer: Any = None
    near_duplicates: bool = True
    near_dup_threshold: float = 0.9
    max_near_dup_records: int = 20_000
    repetition_threshold: float = 0.5
    check_pii: bool = True
    check_scripts: bool = True
    require_metadata: tuple[str, ...] = ()
    fields: Mapping[str, str] | None = None
    max_issues: int = 1000
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.near_dup_threshold <= 1:
            raise ConfigurationError("near_dup_threshold must be in (0, 1].")


class LLMDatasetReport:
    """Result of :func:`validate_dataset`. Contains row indices and counts, never record text."""

    def __init__(self, result: ValidationResult, stats: dict[str, Any], spec: FormatSpec) -> None:
        self.result = result
        self.stats = stats
        self.spec = spec

    @property
    def valid(self) -> bool:
        return self.result.valid

    @property
    def issues(self) -> list[ValidationIssue]:
        return self.result.issues

    def by_code(self, code: str) -> list[ValidationIssue]:
        return [i for i in self.issues if i.code == code]

    @property
    def summary(self) -> dict[str, Any]:
        return {"format": self.spec.key, "valid": self.valid, **{k: v for k, v in self.stats.items() if k in {"records", "valid_records", "invalid_records", "token_count_method"}},
                "errors": self.result.errors, "warnings": self.result.warnings, "infos": self.result.infos, "issues_by_code": dict(sorted(self.result.issues_by_code.items()))}  # fmt: skip

    def format(self) -> str:
        s = self.stats
        lines = [f"LLM dataset check ({self.spec.key}): {'OK' if self.valid else 'PROBLEMS FOUND'} - {s['records']} records, {s['valid_records']} without errors",
                 f"Length (chars): mean {s['chars']['mean']:.0f}, p50 {s['chars']['p50']:.0f}, p95 {s['chars']['p95']:.0f}, max {s['chars']['max']}" if s["chars"] else "Length: n/a",
                 f"Tokens ({s['token_count_method']}): p95 {s['tokens']['p95']:.0f}, max {s['tokens']['max']}" if s["tokens"] else "Tokens: n/a", ""]  # fmt: skip
        by_code = Counter({k: v for k, v in self.result.issues_by_code.items()})
        for code, n in by_code.most_common():
            sample = next((i for i in self.issues if i.code == code), None)
            lines.append(f"  [{sample.severity.value if sample else '?'}] {code} x{n}: {sample.message if sample else ''}")
        lines += ["", "These are structural/statistical checks; they cannot establish factual correctness or answer quality. Report contains no record text."]
        return "\n".join(lines)

    def show(self) -> None:
        print(self.format())

    def to_dict(self, *, include_row_examples: bool = True) -> dict[str, Any]:
        issues = [i.to_dict(include_values=False) for i in self.issues]
        if not include_row_examples:
            for item in issues:
                item["row"] = None
        return to_jsonable({"summary": self.summary, "stats": self.stats, "issues": issues, "privacy": "no record text is included"})

    def to_json(self, *, include_row_examples: bool = True) -> str:
        return json.dumps(self.to_dict(include_row_examples=include_row_examples), indent=2, ensure_ascii=False, allow_nan=False)

    def to_html(self) -> str:
        from veripattern.reporting.html import esc, page, table_html

        rows = [(i.severity.value, i.code, i.row, i.message) for i in self.issues]
        status = '<span class="ok">OK</span>' if self.valid else '<span class="bad">PROBLEMS FOUND</span>'
        body = f"<p>{status} &mdash; {esc(self.spec.key)}: {self.stats['records']} records</p>"
        body += table_html(["severity", "code", "row", "message"], rows) + '<p class="muted">Structural checks only; no record text is shown.</p>'
        return page("VeriPattern LLM dataset report", body)

    def _repr_html_(self) -> str:
        return self.to_html()

    def __repr__(self) -> str:
        return f"LLMDatasetReport(format={self.spec.key!r}, valid={self.valid}, errors={self.result.errors}, warnings={self.result.warnings})"


# analysis helpers ------------------------------------------------------------------------------------------------------------------
def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _fields_text(record: Mapping[str, Any], spec: FormatSpec, found: Mapping[str, str]) -> tuple[str, str, str]:
    """(prompt, completion, full) text of a record for hashing/length purposes."""
    if "messages" in found:
        msgs = [m for m in (messages_of(record, found) or []) if isinstance(m, Mapping)]
        prompt = "\n".join(str(m.get("content") or "") for m in msgs if normalize_role(m.get("role")) in {"system", "user"})
        completion = ""
        for m in reversed(msgs):
            if normalize_role(m.get("role")) == "assistant" and isinstance(m.get("content"), str):
                completion = m["content"]
                break
        full = "\n".join(str(m.get("content") or "") for m in msgs)
        return prompt, completion, full

    def join(names: tuple[str, ...]) -> str:
        parts = []
        for canon in names:
            key = found.get(canon)
            if key is not None:
                value = record.get(key)
                parts.append("\n".join(map(str, value)) if isinstance(value, list) else str(value))
        return "\n".join(parts)

    prompt, completion = join(spec.prompt_fields), join(spec.completion_fields)
    extra = join(tuple(c for c in (*spec.required, *spec.optional) if c not in spec.prompt_fields and c not in spec.completion_fields))
    return prompt, completion, "\n".join(x for x in (prompt, completion, extra) if x)


def _repetition(text: str) -> float:
    words = text.lower().split()
    if len(words) < 30:
        return 0.0
    grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1 - len(set(grams)) / len(grams)


def _percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    s = sorted(values)

    def q(p: float) -> float:
        pos = (len(s) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    return {"mean": statistics.fmean(s), "p50": q(0.5), "p95": q(0.95), "max": s[-1], "min": s[0]}


def _shingles(text: str) -> frozenset[int]:
    words = text.casefold().split()
    if len(words) < 3:
        words = list(text.casefold())
        size = 3
    else:
        size = 3
    return frozenset(zlib.crc32(" ".join(words[i : i + size]).encode("utf-8")) for i in range(max(len(words) - size + 1, 1)))


def _minhash(shingles: frozenset[int], coefs: list[tuple[int, int]]) -> tuple[int, ...]:
    p = (1 << 61) - 1
    return tuple(min((a * s + b) % p for s in shingles) for a, b in coefs)


def _near_duplicate_pairs(texts: list[tuple[int, str]], threshold: float, seed: int, group_of: Mapping[int, str] | None = None) -> list[tuple[int, int, float]]:
    """MinHash + LSH banding candidates, verified with exact Jaccard on word 3-gram shingles."""
    rng = random.Random(seed)  # nosec B311
    bands, rows = 16, 4
    coefs = [(rng.randrange(1, (1 << 61) - 1), rng.randrange(0, (1 << 61) - 1)) for _ in range(bands * rows)]
    sets: dict[int, frozenset[int]] = {}
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for idx, text in texts:
        sh = _shingles(text)
        if not sh:
            continue
        sets[idx] = sh
        sig = _minhash(sh, coefs)
        for b in range(bands):
            digest = hashlib.blake2b(repr(sig[b * rows : (b + 1) * rows]).encode(), digest_size=8).digest()
            buckets[(b, digest)].append(idx)
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, float]] = []
    for members in buckets.values():
        if len(members) < 2 or len(members) > 200:
            continue
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                pair = (a, b) if a < b else (b, a)
                if pair in seen:
                    continue
                seen.add(pair)
                if group_of is not None and group_of[a] == group_of[b]:
                    continue
                inter = len(sets[a] & sets[b])
                jac = inter / len(sets[a] | sets[b])
                if jac >= threshold:
                    out.append((pair[0], pair[1], jac))
    return sorted(out)


# main entry ----------------------------------------------------------------------------------------------------------------------------
def validate_dataset(
    data: Any,
    format: str | FormatSpec = "chat",
    *,
    splits: Mapping[str, Any] | None = None,
    config: LLMConfig | None = None,
    **options: Any,
) -> LLMDatasetReport:
    """Validate a generative-AI dataset (file path, list of records, DataFrame).

    ``format``: ``chat``, ``instruction``, ``prompt_completion``, ``qa``, ``preference``, ``classification``, ``retrieval``,
    ``rag``, ``tool_call`` (optionally ``name@version``) or a custom :class:`FormatSpec`. ``splits`` maps names to other
    datasets (e.g. ``{"test": "test.jsonl"}``) that must not overlap with this one. Options are :class:`LLMConfig` fields.
    """
    if config is not None and options:
        raise ConfigurationError("Pass either config= or individual options, not both.")
    cfg = config or LLMConfig(**options)
    spec = get_format(format)
    count_tokens, token_method = make_token_counter(cfg.tokenizer)
    records, load_errors, source = load_records(data)
    builder = ResultBuilder(max_issues=cfg.max_issues, sample_limit=25)

    def add(code: str, severity: str, message: str, row: int | None = None, column: str | None = None, **evidence: Any) -> None:
        builder.note_rule(code)
        builder.add(ValidationIssue(code, message, Severity.parse(severity), rule_id=code, column=column, row=row, source="llm", evidence=evidence))

    for line, msg in load_errors:
        add("LLM_INVALID_JSON", "error", f"Line {line + 1}: {msg}.", row=line)
    bad_lines = {line for line, _ in load_errors}
    error_rows: set[int] = set(bad_lines)
    prompts: dict[int, str] = {}
    completions: dict[int, str] = {}
    fulls: dict[int, str] = {}
    char_lengths: list[float] = []
    token_lengths: list[float] = []
    pii_rows: dict[str, set[int]] = defaultdict(set)
    pii_total: Counter[str] = Counter()
    scripts: dict[int, str] = {}
    mismatch_rows: list[int] = []
    labels: Counter[str] = Counter()
    metadata_missing: dict[str, int] = {k: 0 for k in cfg.require_metadata}
    valid_structure = 0
    for i, rec in enumerate(records):
        if i in bad_lines or rec is None:
            continue
        findings = validate_record(rec, spec, cfg.fields)
        for f in findings:
            add(f.code, f.severity, f.message, row=i, column=f.field)
            if f.severity == "error":
                error_rows.add(i)
        if not isinstance(rec, Mapping):
            continue
        if not any(f.severity == "error" for f in findings):
            valid_structure += 1
        found = resolve(rec, spec, cfg.fields)
        prompt, completion, full = _fields_text(rec, spec, found)
        prompts[i], completions[i], fulls[i] = prompt, completion, full
        char_lengths.append(len(full))
        tokens = count_tokens(full)
        token_lengths.append(tokens)
        if cfg.max_tokens is not None and tokens > cfg.max_tokens:
            add("LLM_CONTEXT_OVERFLOW", "error" if token_method.startswith("exact") else "warning", f"The record needs about {tokens} tokens (limit {cfg.max_tokens}; {token_method}).", row=i, tokens=tokens, method=token_method)
        if spec.label_field and spec.label_field in found:
            labels[str(rec[found[spec.label_field]])] += 1
        for key in cfg.require_metadata:
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            if rec.get(key) in (None, "") and meta.get(key) in (None, ""):
                metadata_missing[key] += 1
        _text_checks(full, completion, prompt, i, cfg, add, pii_rows, pii_total, scripts, mismatch_rows, found)
    if not records:
        add("LLM_EMPTY_DATASET", "warning", "The dataset contains no records, so nothing was validated; 'valid' here only means no error was found.")
    dup_stats = _duplicates(prompts, completions, fulls, spec, add)
    near_pairs: list[tuple[int, int, float]] = []
    skipped_near = False
    if cfg.near_duplicates and fulls:
        if len(fulls) > cfg.max_near_dup_records:
            skipped_near = True
            add("LLM_NEAR_DUPLICATE_SKIPPED", "info", f"Near-duplicate detection skipped: {len(fulls)} records exceed max_near_dup_records={cfg.max_near_dup_records}.")
        else:
            near_pairs = _near_duplicate_pairs(list(fulls.items()), cfg.near_dup_threshold, cfg.seed)
            exact = {(a, b) for g in dup_stats["groups"] for a in g for b in g if a < b}
            near_only = [p for p in near_pairs if (p[0], p[1]) not in exact]
            if near_only:
                add("LLM_NEAR_DUPLICATE", "warning", f"{len(near_only)} pair(s) of records are near-duplicates (word 3-gram Jaccard >= {cfg.near_dup_threshold:g}); first pair rows {near_only[0][0]} and {near_only[0][1]}.", row=near_only[0][1], pairs=len(near_only))
    split_stats = _split_overlap(splits, spec, cfg, prompts, fulls, add) if splits else {}
    if cfg.check_scripts and scripts:
        dist = Counter(scripts.values())
        top, n_top = dist.most_common(1)[0]
        minority = len(scripts) - n_top
        if minority and len(dist) > 1 and minority / len(scripts) >= 0.05:
            add("LLM_MIXED_SCRIPTS", "info", f"{minority / len(scripts):.0%} of records are mostly written in a different script than the dominant one ({top}). Script-based indicator, not language identification.", scripts=dict(dist))
        if mismatch_rows:
            add("LLM_SCRIPT_MISMATCH", "info", f"{len(mismatch_rows)} record(s) have a prompt and a response in different scripts (first row {mismatch_rows[0]}).", row=mismatch_rows[0], count=len(mismatch_rows))
    for key, missing in metadata_missing.items():
        if missing:
            add("LLM_MISSING_PROVENANCE" if key != "license" else "LLM_MISSING_LICENSE", "warning", f"{missing} of {len(records)} record(s) lack the required metadata field {key!r}.", count=missing, field=key)
    for ptype, rows in pii_rows.items():
        add("LLM_POSSIBLE_PII", "warning", f"Potential {ptype.replace('_', ' ')} found in {len(rows)} record(s) ({pii_total[ptype]} occurrence(s)); first row {min(rows)}. Regex-based and incomplete.", row=min(rows), type=ptype, records=len(rows))
    if spec.label_field and labels:
        rare = {k: v for k, v in labels.items() if v < 5}
        if rare:
            add("LLM_RARE_LABEL", "warning", f"{len(rare)} label(s) have fewer than 5 examples.", labels=sorted(rare))
        if len(labels) == 1:
            add("LLM_RARE_LABEL", "warning", "Only one label is present.")
    stats = {
        "records": len(records), "valid_records": len([i for i, r in enumerate(records) if i not in error_rows and r is not None]), "invalid_records": len(error_rows), "source": source,
        "chars": _percentiles(char_lengths), "tokens": _percentiles(token_lengths), "token_count_method": token_method,
        "duplicates": {k: v for k, v in dup_stats.items() if k != "groups"}, "near_duplicate_pairs": len(near_pairs), "near_duplicates_skipped": skipped_near,
        "pii_records": {k: len(v) for k, v in sorted(pii_rows.items())}, "scripts": dict(Counter(scripts.values())), "labels": dict(labels.most_common(50)),
        "splits": split_stats, "structure_valid": valid_structure,
    }  # fmt: skip
    result = builder.build(total_records=len(records), kind="dataset", source="llm")
    result.invalid_records = len(error_rows)
    return LLMDatasetReport(result, to_jsonable(stats), spec)


def _text_checks(full: str, completion: str, prompt: str, i: int, cfg: LLMConfig, add: Callable[..., None], pii_rows: dict[str, set[int]], pii_total: Counter[str],
                 scripts: dict[int, str], mismatch: list[int], found: Mapping[str, str]) -> None:  # fmt: skip
    if cfg.check_pii and full:
        for ptype, n in detect_pii(full).items():
            pii_rows[ptype].add(i)
            pii_total[ptype] += n
    if cfg.check_scripts and full:
        s = dominant_script(full)
        if s:
            scripts[i] = s
            ps, cs = dominant_script(prompt), dominant_script(completion)
            if ps and cs and ps != cs and "Mixed" not in (ps, cs):
                mismatch.append(i)
    if _repetition(completion or full) > cfg.repetition_threshold:
        add("LLM_EXCESSIVE_REPETITION", "warning", "A large share of 3-word sequences repeat within the text (possible degenerate/looping output).", row=i)
    if full and any(ord(c) < 32 and c not in "\n\r\t" for c in full):
        add("LLM_FORMATTING", "warning", "Control characters are present in the text.", row=i)
    if any(marker in full for marker in ("Ã©", "Ã¨", "â€™", "â€œ", "\ufffd")):
        add("LLM_FORMATTING", "warning", "The text looks mis-decoded (mojibake or replacement characters).", row=i)
    if completion.count("```") % 2 == 1:
        add("LLM_FORMATTING", "info", "The response has an unbalanced code fence.", row=i)
    stripped = completion.strip()
    if stripped[:1] in {"{", "["} or stripped.startswith("```json"):
        try:
            json.loads(strip_fence(completion))
        except json.JSONDecodeError as exc:
            add("LLM_INVALID_STRUCTURED_OUTPUT", "warning", f"The response looks like JSON but does not parse ({exc.msg}).", row=i)
    if "messages" not in found and completion and completion != completion.strip():
        add("LLM_FORMATTING", "info", "The response has leading or trailing whitespace.", row=i)


def _duplicates(prompts: dict[int, str], completions: dict[int, str], fulls: dict[int, str], spec: FormatSpec, add: Callable[..., None]) -> dict[str, Any]:
    out: dict[str, Any] = {"prompt": 0, "completion": 0, "record": 0, "conflicting_answers": 0, "groups": []}
    by_record: dict[str, list[int]] = defaultdict(list)
    for i, text in fulls.items():
        by_record[_norm(text)].append(i)
    groups = [rows for key, rows in by_record.items() if key and len(rows) > 1]
    out["record"] = sum(len(g) - 1 for g in groups)
    out["groups"] = groups
    if out["record"]:
        add("LLM_DUPLICATE_RECORD", "warning", f"{out['record']} record(s) are exact duplicates (ignoring case/whitespace); first duplicated rows {groups[0][:3]}.", row=groups[0][1], count=out["record"])
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, text in prompts.items():
        if text.strip():
            by_prompt[_norm(text)].append(i)
    dup_prompt = sum(len(r) - 1 for r in by_prompt.values() if len(r) > 1)
    out["prompt"] = max(dup_prompt - out["record"], 0)
    if out["prompt"]:
        add("LLM_DUPLICATE_PROMPT", "info", f"{out['prompt']} additional record(s) repeat a prompt seen earlier with a different response.", count=out["prompt"])
    conflicts = 0
    for rows in by_prompt.values():
        answers = {_norm(completions.get(r, "")) for r in rows if completions.get(r, "").strip()}
        if len(rows) > 1 and len(answers) > 1:
            conflicts += 1
    out["conflicting_answers"] = conflicts
    if conflicts:
        add("LLM_CONFLICTING_ANSWERS", "warning", f"{conflicts} prompt(s) appear with different answers; confirm they are not contradictory.", count=conflicts)
    by_completion: dict[str, int] = Counter(_norm(t) for t in completions.values() if len(t.strip()) >= 20)
    dup_completion = sum(c - 1 for c in by_completion.values() if c > 1)
    out["completion"] = dup_completion
    if dup_completion and spec.name != "classification":
        add("LLM_DUPLICATE_COMPLETION", "info", f"{dup_completion} response(s) repeat an earlier response verbatim.", count=dup_completion)
    return out


def _split_overlap(splits: Mapping[str, Any], spec: FormatSpec, cfg: LLMConfig, prompts: dict[int, str], fulls: dict[int, str], add: Callable[..., None]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    base_prompts = {_norm(t) for t in prompts.values() if t.strip()}
    base_full = {_norm(t) for t in fulls.values() if t.strip()}
    for name, other in splits.items():
        recs, errs, _src = load_records(other)
        if errs:
            add("LLM_INVALID_JSON", "error", f"Split {name!r} contains {len(errs)} invalid JSON line(s).", split=name)
        o_prompts, o_full = [], []
        for rec in recs:
            if isinstance(rec, Mapping):
                found = resolve(rec, spec, cfg.fields)
                p, _c, f = _fields_text(rec, spec, found)
                o_prompts.append(_norm(p))
                o_full.append(_norm(f))
        same_prompt = sum(1 for p in o_prompts if p and p in base_prompts)
        same_record = sum(1 for f in o_full if f and f in base_full)
        stats[name] = {"records": len(recs), "overlapping_prompts": same_prompt, "overlapping_records": same_record}
        if same_record:
            add("LLM_SPLIT_OVERLAP", "error", f"{same_record} record(s) in split {name!r} are exact copies of training records.", split=name, count=same_record)
        if same_prompt > same_record:
            add("LLM_SPLIT_OVERLAP", "warning", f"{same_prompt - same_record} more record(s) in split {name!r} reuse a training prompt with a different response.", split=name, count=same_prompt - same_record)
        if cfg.near_duplicates and recs and len(fulls) + len(recs) <= cfg.max_near_dup_records:
            texts: list[tuple[int, str]] = list(fulls.items())
            groups = {i: "base" for i in fulls}
            offset = max(fulls, default=-1) + 1
            for j, f in enumerate(o_full):
                texts.append((offset + j, f))
                groups[offset + j] = name
            cross = _near_duplicate_pairs(texts, cfg.near_dup_threshold, cfg.seed, groups)
            exact_cross = same_record
            if len(cross) > exact_cross:
                add("LLM_SPLIT_OVERLAP", "warning", f"{len(cross) - exact_cross} near-duplicate pair(s) between the training data and split {name!r}.", split=name, pairs=len(cross))
            stats[name]["near_duplicate_pairs"] = len(cross)
    return stats


def validate_iter(records: Iterable[Any], format: str | FormatSpec = "chat", **options: Any) -> LLMDatasetReport:
    return validate_dataset(list(records), format, **options)
