# Pattern discovery and regex generation

## `vp.infer_regex`

```python
samples = ["INV-2024-0001", "INV-2025-0234", "INV-2026-0045"]
pattern = vp.infer_regex(samples)
pattern.regex        # ^INV-[0-9]{4}-[0-9]{4}$
print(pattern.explain())
```

Algorithm (deterministic, bounded): tokenize each distinct example into character-class runs -> cluster examples with the same structure -> per position learn a literal, a small set of literals (`(?:EUR|USD)`) or a class with a length quantifier -> optionally merge a cluster that differs by one trailing/leading block into an optional group `(?: x[0-9]{2})?`. It is *not* an alternation of the examples (`exact_enumeration=True` asks for that explicitly).

| Option | Meaning |
|---|---|
| `level` | `conservative` keeps constants literal; `balanced` (default) keeps constant letters, generalises digits; `broad` generalises everything with open-ended lengths |
| `negatives` | strings that must not match; if they cannot be separated the result is `conflicting_examples` and `reliable=False` |
| `anchored`, `named_groups`, `dialect` | `^...$`; named segments; `python`, `pcre`, `javascript`, `rust` (Unicode classes differ) |
| `max_alternatives`, `max_value_length`, `max_samples`, `max_regex_length` | resource limits |

The result reports coverage, status (`inferred`, `partial`, `inconclusive`, `conflicting_examples`), assumptions, warnings, and an `evidence` indicator (`insufficient` < 5 distinct examples, `limited` < 30, `adequate`) that is a sample-size indicator, **not statistical confidence**. Empty strings and missing values are excluded and reported. Constants seen only in a one-off format are generalised rather than hard-coded.

**Generalisation and declining.** Formats that differ only in how letters and digits interleave, with no well-supported literal letters (at least 3 examples and 5 % of the data), are merged into one alphanumeric segment (random codes, UUID groups). Families with real literals (`ORD` vs `ORDER`) and families that differ by letters versus digits only stay separate. When no format covers 50 % of the examples and the expression would describe fewer than 75 % of them, the result is `inconclusive` with `reason="unstructured"`, no regex and a warning; pass a larger `max_alternatives` to force an expression anyway. Both thresholds are heuristics set on synthetic data (see the [accuracy report](../benchmarks/pattern-inference-accuracy.md)). Text with a consistent shape can still produce an expression, and the merged class is not narrowed (a UUID group becomes `[a-z0-9]`, not hexadecimal).

**Noise.** When one format covers at least 90 % of the examples, formats that each cover under 2 % (`noise_floor=0.02`) are **set aside before generalising**: placeholders such as `N/A`, `unknown` or `???` no longer widen the dominant format into one that accepts `zzz-9999`. Set-aside values are not matched (the result is `partial`, `set_aside_count` / `set_aside_examples` list them, `discover` reports them as unclassified, and a warning says so). `noise_floor=None` disables this. Limits: a rare *legitimate* format is set aside the same way, one extreme value *inside* the dominant structure (for example a 15-digit number among 4-digit ones) can still widen a length range, and a fingerprint deliberately keeps rare formats (it suppresses their literals instead). See [PatternLearner](learner.md) for the estimator interface.

## `vp.discover`

```python
profile = vp.discover(data)                      # list, records, DataFrame/Series, dict of columns, or a CSV/JSON/JSONL/Parquet path
profile.show()                                   # Column / Pattern A / Coverage / Unclassified ...
profile.patterns                                 # list (single column) or {column: [PatternCandidate]}
contract = profile.to_contract()                 # unapproved proposal
```

Each `PatternCandidate` has the regex, a description, support/total/coverage, role (dominant >= 50 %, secondary >= 5 %, minor), examples, assumptions and alternatives at other generalisation levels; its `status` is always `candidate`. Values in formats not listed are **unclassified, not invalid**. A column also reports its inferred type (digit strings with leading zeros stay text identifiers), semantic-type candidates (and the ambiguity when several fit), nulls, limitations and, when sampled (`sample=`, `seed=`), that it was sampled. Exports exclude examples unless you opt in.

## Accuracy evaluation

`veripattern.inference.evaluation` generates seeded labeled datasets (customer ids, invoices, multi-format orders, optional suffixes, mixed dates, unicode prefixes, noise, missing values, rare legitimate formats, unstructured strings) and scores a pattern on **held-out** positives and negatives (recall, precision, F1, FPR/FNR, unknown rate, complexity, readability, time, stability across seeds). Results and known failure modes: [../benchmarks/pattern-inference-accuracy.md](../benchmarks/pattern-inference-accuracy.md).
