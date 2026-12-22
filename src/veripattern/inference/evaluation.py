"""Held-out accuracy evaluation of pattern inference on synthetic labeled datasets.

Dataset *generation* lives here, deliberately separate from inference logic. Training examples and evaluation
examples are drawn from different random streams, so a pattern is never scored only on the examples that produced it.
"""

from __future__ import annotations

import random
import statistics
import string
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from veripattern.inference.regex import infer_regex

Gen = Callable[[random.Random], str]


def _d(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _u(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(n))


def _l(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def _alnum(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def _date_iso(rng: random.Random) -> str:
    return f"{rng.randint(2000, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def _date_dmy(rng: random.Random) -> str:
    return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2000, 2026)}"


@dataclass(frozen=True)
class LabeledDataset:
    name: str
    description: str
    positive: Gen  # a value that is valid under the (hidden) true format
    negative: Gen | None  # a plausible invalid value; ``None`` when the dataset has no meaningful negatives
    noise: Gen | None = None  # junk injected into TRAINING data only
    noise_rate: float = 0.0
    missing_rate: float = 0.0
    expectation: str = "structured"  # structured | class_only (only a character class is learnable) | unstructured (the right answer is to decline)


def _multi_order(rng: random.Random) -> str:
    return f"ORD-{_d(rng, 4)}-{_d(rng, 6)}" if rng.random() < 0.8 else f"ORDER-{_d(rng, 8)}"


def _mixed_dates(rng: random.Random) -> str:
    return _date_iso(rng) if rng.random() < 0.6 else _date_dmy(rng)


def _sku(rng: random.Random) -> str:
    base = f"{_u(rng, 3)}-{_d(rng, 4)}"
    return base + (f"-{_u(rng, 1)}" if rng.random() < 0.3 else "")


def _rare_legit(rng: random.Random) -> str:
    return f"ACC-{_d(rng, 8)}" + ("-R" if rng.random() < 0.03 else "")


def _formatting(rng: random.Random) -> str:
    return f"usr_{_d(rng, 4)}" if rng.random() < 0.8 else f"USR_{_d(rng, 4)}"


def _multilingual(rng: random.Random) -> str:
    return rng.choice(["Müller", "Иванов", "田中", "García", "Kowalski"]) + f"-{_d(rng, 4)}"


def _phone(rng: random.Random) -> str:
    return f"{_d(rng, 3)}-{_d(rng, 4)}" + (f" x{_d(rng, rng.randint(1, 3))}" if rng.random() < 0.35 else "")


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _uuid(rng: random.Random) -> str:
    return "-".join(_hex(rng, k) for k in (8, 4, 4, 4, 12))


_WORDS = ("the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "then", "runs", "away", "from", "big", "angry", "farmer", "who", "has", "red", "barn")


def _sentence(rng: random.Random) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(2, 9))).capitalize() + rng.choice([".", "", "!"])


DATASETS: tuple[LabeledDataset, ...] = (
    LabeledDataset("customer_id", "Fixed format CUS-######", lambda r: f"CUS-{_d(r, 6)}", lambda r: r.choice([f"C{_d(r, 5)}", f"cus-{_d(r, 6)}", f"CUS-{_d(r, 5)}", f"CUS_{_d(r, 6)}"])),
    LabeledDataset("invoice_number", "INV-YYYY-####", lambda r: f"INV-{r.randint(2019, 2026)}-{_d(r, 4)}", lambda r: r.choice([f"INV{_d(r, 8)}", f"INV-{_d(r, 3)}-{_d(r, 4)}", f"inv-2024-{_d(r, 4)}"])),
    LabeledDataset("order_two_families", "Two valid families: ORD-####-###### (80%) and ORDER-######## (20%)", _multi_order, lambda r: r.choice([f"ORD-{_d(r, 6)}", f"ORD{_d(r, 8)}", f"ORDER-{_d(r, 4)}-{_d(r, 6)}"])),
    LabeledDataset("product_sku_optional", "AAA-#### with optional -A suffix (30%)", _sku, lambda r: r.choice([f"{_d(r, 4)}-{_u(r, 3)}", f"{_u(r, 3)}{_d(r, 4)}", f"{_u(r, 3)}-{_d(r, 3)}"])),
    LabeledDataset("iso_dates", "ISO calendar dates", _date_iso, _date_dmy),
    LabeledDataset("mixed_date_formats", "ISO (60%) and day/month/year (40%) dates", _mixed_dates, lambda r: f"{r.randint(2000, 2026)}.{r.randint(1, 12):02d}.{r.randint(1, 28):02d}"),
    LabeledDataset("numeric_id_fixed", "6-digit numeric identifiers", lambda r: str(r.randint(100000, 999999)), lambda r: r.choice([_d(r, 5), _d(r, 7), _u(r, 6)])),
    LabeledDataset("variable_length_code", "Two letters + 3 to 6 digits", lambda r: f"{_u(r, 2)}{_d(r, r.randint(3, 6))}", lambda r: r.choice([f"{_u(r, 2)}{_d(r, 2)}", f"{_u(r, 2)}{_d(r, 8)}", _d(r, 5)])),
    LabeledDataset("repeated_separators", "word--word with a double hyphen", lambda r: f"{_l(r, 3)}--{_l(r, 4)}", lambda r: r.choice([f"{_l(r, 3)}-{_l(r, 4)}", f"{_l(r, 3)}---{_l(r, 4)}"])),
    LabeledDataset("unicode_prefix", "Cyrillic prefix ИД- plus 5 digits", lambda r: f"ИД-{_d(r, 5)}", lambda r: f"ID-{_d(r, 5)}"),
    LabeledDataset("multilingual_names", "Names in several scripts plus 4 digits", _multilingual, lambda r: f"{_d(r, 4)}-{r.choice(['Müller', 'Иванов'])}"),
    LabeledDataset("optional_extension", "Phone ###-#### with optional ' x##' extension", _phone, lambda r: r.choice([f"{_d(r, 4)}-{_d(r, 3)}", f"{_d(r, 7)}"])),
    LabeledDataset("rare_legit_format", "ACC-######## with a legitimate rare ACC-########-R variant (3%)", _rare_legit, lambda r: f"ACC{_d(r, 8)}"),
    LabeledDataset("noisy_training", "TKT-###### with 5% random noise in training", lambda r: f"TKT-{_d(r, 6)}", lambda r: f"TKT{_d(r, 6)}", noise=lambda r: _alnum(r, r.randint(3, 12)), noise_rate=0.05),
    LabeledDataset("missing_values", "EMP-##### with 20% missing in training", lambda r: f"EMP-{_d(r, 5)}", lambda r: f"EMP-{_d(r, 4)}", missing_rate=0.2),
    LabeledDataset("case_inconsistency", "usr_#### written in two casings (both valid)", _formatting, lambda r: f"user-{_d(r, 4)}"),
    LabeledDataset("uuid_lowercase", "Lowercase hexadecimal UUIDs 8-4-4-4-12", _uuid, lambda r: r.choice([_uuid(r).replace("-", ""), _uuid(r).upper(), f"{_hex(r, 8)}-{_hex(r, 4)}-{_hex(r, 4)}-{_hex(r, 12)}"])),
    LabeledDataset("random_alnum_codes", "Random 4-12 character alphanumeric strings; only a character class and length can be learned", lambda r: _alnum(r, r.randint(4, 12)), None, expectation="class_only"),
    LabeledDataset("free_text_sentences", "Short sentences built from a small vocabulary (no shared format)", _sentence, None, expectation="unstructured"),
)


def make_samples(ds: LabeledDataset, n: int, seed: int, *, train: bool) -> list[str | None]:
    rng = random.Random(f"{ds.name}:{seed}:{'train' if train else 'eval'}")  # nosec B311
    out: list[str | None] = []
    for _ in range(n):
        roll = rng.random()
        if train and roll < ds.missing_rate:
            out.append(None)
        elif train and ds.noise is not None and roll < ds.missing_rate + ds.noise_rate:
            out.append(ds.noise(rng))
        else:
            out.append(ds.positive(rng))
    return out


def make_negatives(ds: LabeledDataset, n: int, seed: int) -> list[str]:
    if ds.negative is None:
        return []
    rng = random.Random(f"{ds.name}:{seed}:neg")  # nosec B311
    return [ds.negative(rng) for _ in range(n)]


def evaluate_dataset(ds: LabeledDataset, *, level: str = "balanced", train_size: int = 50, eval_size: int = 500, seeds: int = 5) -> dict[str, Any]:
    """Infer from ``train_size`` examples; score on fresh held-out positives and negatives, over ``seeds`` repetitions."""
    runs = []
    for seed in range(seeds):
        train = make_samples(ds, train_size, seed, train=True)
        positives = [v for v in make_samples(ds, eval_size, seed + 10_000, train=False) if v is not None]
        negatives = make_negatives(ds, eval_size, seed + 20_000)
        started = time.perf_counter()
        res = infer_regex(train, level=level, max_alternatives=5)
        elapsed = (time.perf_counter() - started) * 1000
        tp = sum(res.matches(p) for p in positives)
        fp = sum(res.matches(n) for n in negatives)
        fn = len(positives) - tp
        tn = len(negatives) - fp
        recall = tp / len(positives) if positives else 0.0
        precision = tp / (tp + fp) if (tp + fp) and negatives else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and (precision + recall) else None
        regex = res.regex or ""
        runs.append(
            {
                "recall": recall, "precision": precision, "f1": f1,
                "fpr": fp / len(negatives) if negatives else None, "fnr": fn / len(positives) if positives else None,
                "specificity": tn / len(negatives) if negatives else None, "train_coverage": res.coverage,
                "unknown": res.status not in {"inferred", "partial"} or res.evidence == "insufficient",
                "regex_length": len(regex), "alternatives": len(res.alternatives), "ms": elapsed,
                "readability": 1.0 if len(regex) <= 60 else 60 / len(regex) if regex else 0.0,
                "regex": regex,
            }
        )  # fmt: skip

    def mean(key: str) -> float | None:
        vals = [r[key] for r in runs if r[key] is not None]
        return statistics.fmean(vals) if vals else None

    f1s = [r["f1"] for r in runs if r["f1"] is not None]
    return {
        "dataset": ds.name, "description": ds.description, "level": level, "train_size": train_size, "eval_size": eval_size, "seeds": seeds,
        "recall": mean("recall"), "precision": mean("precision"), "f1": mean("f1"), "fpr": mean("fpr"), "fnr": mean("fnr"),
        "specificity": mean("specificity"), "train_coverage": mean("train_coverage"),
        "unknown_rate": sum(r["unknown"] for r in runs) / len(runs),
        "f1_stdev": statistics.pstdev(f1s) if len(f1s) > 1 else None,
        "regex_length": mean("regex_length"), "alternatives": mean("alternatives"), "readability": mean("readability"),
        "median_ms": statistics.median(r["ms"] for r in runs), "example_regex": runs[0]["regex"], "expectation": ds.expectation,
    }  # fmt: skip


def run_evaluation(*, levels: tuple[str, ...] = ("conservative", "balanced", "broad"), train_size: int = 50, eval_size: int = 500, seeds: int = 5) -> list[dict[str, Any]]:
    return [evaluate_dataset(ds, level=lv, train_size=train_size, eval_size=eval_size, seeds=seeds) for lv in levels for ds in DATASETS]


def to_markdown(rows: list[dict[str, Any]]) -> str:
    def f(v: Any, pct: bool = True) -> str:
        if v is None:
            return "n/a"
        return f"{v:.1%}" if pct else f"{v:.1f}"

    head = "| dataset | level | recall | precision | F1 | FPR | FNR | unknown | F1 stdev | regex len | alts | median ms | example regex (seed 0) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    body = "\n".join(
        f"| {r['dataset']} | {r['level']} | {f(r['recall'])} | {f(r['precision'])} | {f(r['f1'])} | {f(r['fpr'])} | {f(r['fnr'])} | {f(r['unknown_rate'])} | "
        f"{'n/a' if r['f1_stdev'] is None else format(r['f1_stdev'], '.3f')} | {f(r['regex_length'], False)} | {f(r['alternatives'], False)} | {r['median_ms']:.2f} | `{r['example_regex'].replace('|', chr(92) + '|')}` |"
        for r in rows
    )
    return head + body
