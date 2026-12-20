"""Local near-duplicate, benchmark-contamination and fine-tuning configuration checks.

Reports contain row positions and similarity scores only, never the audited text.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

Verdict = Literal["PASS", "BLOCK", "INSUFFICIENT_EVIDENCE"]
MAX_REPORTED_PAIRS = 100
_TOKEN = re.compile(r"\w+", re.UNICODE)


class OverlapPair(BaseModel):
    reference_index: int
    candidate_index: int
    similarity: float


class TextOverlapReport(BaseModel):
    verdict: Verdict
    reference_rows: int
    candidate_rows: int
    threshold: float
    ngram: int
    overlapping_candidate_rows: int
    overlap_fraction: float
    pairs: list[OverlapPair]
    pairs_truncated: bool
    missing_evidence: list[str]
    limitations: list[str] = [
        "Detects lexical n-gram overlap only; paraphrases and translations are not detected.",
        "A PASS does not prove the absence of training-data contamination.",
    ]


def _shingles(text: str, ngram: int) -> frozenset[str]:
    words = _TOKEN.findall(text.lower())
    if not words:
        return frozenset()
    if len(words) <= ngram:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i:i + ngram]) for i in range(len(words) - ngram + 1))


def audit_text_overlap(
    reference: Sequence[str], candidate: Sequence[str], *, threshold: float = 0.8, ngram: int = 5, min_rows: int = 1,
) -> TextOverlapReport:
    """Find candidate texts that closely overlap any reference text (for example eval rows vs training rows)."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1].")
    if ngram < 1:
        raise ValueError("ngram must be at least 1.")
    for name, rows in (("reference", reference), ("candidate", candidate)):
        if any(not isinstance(item, str) for item in rows):
            raise ValueError(f"{name} must contain only strings; found missing or non-text values.")
    ref_sets = [_shingles(text, ngram) for text in reference]
    index: dict[str, list[int]] = defaultdict(list)
    for ref_idx, shingles in enumerate(ref_sets):
        for shingle in shingles:
            index[shingle].append(ref_idx)

    pairs: list[OverlapPair] = []
    hit_rows = 0
    for cand_idx, text in enumerate(candidate):
        cand = _shingles(text, ngram)
        if not cand:
            continue
        shared: dict[int, int] = defaultdict(int)
        for shingle in cand:
            for ref_idx in index.get(shingle, ()):
                shared[ref_idx] += 1
        row_pairs = []
        for ref_idx, count in shared.items():
            union = len(cand) + len(ref_sets[ref_idx]) - count
            similarity = count / union
            if similarity >= threshold:
                row_pairs.append(OverlapPair(reference_index=ref_idx, candidate_index=cand_idx,
                                             similarity=round(similarity, 4)))
        if row_pairs:
            hit_rows += 1
            pairs.extend(sorted(row_pairs, key=lambda p: (-p.similarity, p.reference_index)))

    missing = []
    if len(reference) < min_rows or len(candidate) < min_rows:
        missing.append(f"At least {min_rows} rows are required on each side.")
    verdict: Verdict = "INSUFFICIENT_EVIDENCE" if missing else ("BLOCK" if hit_rows else "PASS")
    return TextOverlapReport(
        verdict=verdict, reference_rows=len(reference), candidate_rows=len(candidate), threshold=threshold,
        ngram=ngram, overlapping_candidate_rows=hit_rows,
        overlap_fraction=hit_rows / len(candidate) if candidate else 0.0,
        pairs=pairs[:MAX_REPORTED_PAIRS], pairs_truncated=len(pairs) > MAX_REPORTED_PAIRS, missing_evidence=missing,
    )


DEFAULT_CONFIG_KEYS = (
    "base_model", "base_model_revision", "tokenizer", "tokenizer_revision", "chat_template_sha256",
    "lora_r", "lora_alpha", "lora_target_modules",
)


class ConfigFinding(BaseModel):
    key: str
    status: Literal["changed", "missing_in_baseline", "missing_in_current"]
    baseline: Any = None
    current: Any = None


class ConfigDriftReport(BaseModel):
    verdict: Verdict
    checked_keys: list[str]
    findings: list[ConfigFinding]


def compare_training_configs(
    baseline: Mapping[str, Any], current: Mapping[str, Any], *, keys: Sequence[str] = DEFAULT_CONFIG_KEYS,
) -> ConfigDriftReport:
    """Compare fine-tuning provenance fields; changed values block, absent values are insufficient evidence."""
    findings = []
    for key in keys:
        in_base, in_cur = key in baseline, key in current
        if in_base and in_cur:
            if baseline[key] != current[key]:
                findings.append(ConfigFinding(key=key, status="changed", baseline=baseline[key], current=current[key]))
        elif in_base:
            findings.append(ConfigFinding(key=key, status="missing_in_current", baseline=baseline[key]))
        elif in_cur:
            findings.append(ConfigFinding(key=key, status="missing_in_baseline", current=current[key]))
    if any(f.status == "changed" for f in findings):
        verdict: Verdict = "BLOCK"
    elif findings or not any(k in baseline or k in current for k in keys):
        verdict = "INSUFFICIENT_EVIDENCE"
    else:
        verdict = "PASS"
    return ConfigDriftReport(verdict=verdict, checked_keys=list(keys), findings=findings)


class ImagePair(BaseModel):
    reference_index: int
    candidate_index: int
    hamming_distance: int


class ImageOverlapReport(BaseModel):
    verdict: Verdict
    reference_files: int
    candidate_files: int
    max_hamming: int
    pairs: list[ImagePair]
    pairs_truncated: bool
    unreadable: list[int]
    limitations: list[str] = [
        "Perceptual 64-bit difference hash: finds resized or recompressed copies, not crops, rotations or semantic matches.",
    ]


def _dhash(path: Path) -> int:
    from PIL import Image

    with Image.open(path) as img:
        pixels = list(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return bits


def audit_image_overlap(
    reference: Sequence[Path | str], candidate: Sequence[Path | str], *, max_hamming: int = 4,
) -> ImageOverlapReport:
    """Find near-duplicate images between two file lists; requires Pillow."""
    if not 0 <= max_hamming <= 32:
        raise ValueError("max_hamming must be between 0 and 32.")
    try:
        import PIL  # noqa: F401
    except ImportError as exc:
        raise ImportError("Image checks require Pillow: pip install pillow") from exc
    unreadable: list[int] = []

    def hashes(paths: Sequence[Path | str], offset: int) -> dict[int, int]:
        out = {}
        for i, path in enumerate(paths):
            try:
                out[i] = _dhash(Path(path))
            except (OSError, ValueError):
                unreadable.append(offset + i)
        return out

    ref_hashes, cand_hashes = hashes(reference, 0), hashes(candidate, len(reference))
    pairs = [ImagePair(reference_index=r, candidate_index=c, hamming_distance=dist)
             for c, ch in cand_hashes.items() for r, rh in ref_hashes.items()
             if (dist := (rh ^ ch).bit_count()) <= max_hamming]
    pairs.sort(key=lambda p: (p.hamming_distance, p.candidate_index, p.reference_index))
    verdict: Verdict = "INSUFFICIENT_EVIDENCE" if unreadable else ("BLOCK" if pairs else "PASS")
    return ImageOverlapReport(
        verdict=verdict, reference_files=len(reference), candidate_files=len(candidate), max_hamming=max_hamming,
        pairs=pairs[:MAX_REPORTED_PAIRS], pairs_truncated=len(pairs) > MAX_REPORTED_PAIRS, unreadable=unreadable,
    )
