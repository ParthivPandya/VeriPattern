# Limitations

Stated plainly, so you can decide what to rely on.

**Scope and positioning**
* VeriPattern's primary identity (v0.12) is ML-leakage auditing and AutoML guardrails. The data-quality layer is new in 0.13, has no production history, and has not been compared against Great Expectations, Pandera, Pydantic, Soda, Deequ, dbt tests or Frictionless in a benchmark. See [competitor analysis](../research/competitor-analysis.md); claims there are based on public documentation, not hands-on testing.
* Native pandas / PyArrow / SQL engines are much faster for simple checks (see [performance](../performance.md)). VeriPattern's value is the semantic registry, inference, fingerprints/drift and reviewable workflows, not raw speed.

**Performance and scale**
* Core loops are pure Python. Measured throughput is in [performance](../performance.md); 10 million rows was not attempted. Streaming/chunking exists only for CSV validation; other features hold the (optionally sampled) column data in memory.
* `import veripattern` is slow (about 10 s on the reference machine) because the pre-existing top-level package eagerly imports the audit/leakage stack (decision D-04).

**Inference**
* Regex inference and semantic detection are evaluated only on synthetic labelled datasets ([accuracy report](../benchmarks/pattern-inference-accuracy.md)). Real-world accuracy is unmeasured. Results are suggestions: formats under 2 % beside a 90 %+ dominant format are set aside as likely noise and reported (a rare legitimate format is set aside too; `noise_floor=None` disables this), but one extreme value *inside* the dominant structure can still widen a length range. Values with no shared format are declined (`status="inconclusive"`, `reason="unstructured"`) when no format covers 50 % of the examples and the expression would describe under 75 % of them; random alphanumeric strings become one class expression. Those thresholds are heuristics chosen on synthetic data, and consistently shaped text (one separator, short words) is not declined because it has a describable shape. A very small sample is reported as insufficient evidence.
* Semantic detection is limited to the built-in/registered patterns; checksums (Luhn, IBAN mod-97) validate structure, not that an identifier exists.
* Observed min/max/uniqueness are descriptions of a sample, never business rules; inferred contracts are proposals until approved, and a result with unapproved proposals reports `status="valid_with_unenforced_constraints"` (use `require_approved=True` for a hard gate).
* **Untrusted regexes.** The execution guard is a parse-tree filter, not a proof. Other ambiguous shapes may exist and Python's `re` has no timeout. Do not load contract files from untrusted sources.

**Later additions (F15-F20)**
* `PatternLearner.partial_fit` re-derives the pattern from all distinct values seen; it is not an online algorithm. Dataset diff compares text and numbers by a canonical form and detects type/format changes on a sample. Synthetic data is structure-faithful, not statistically faithful, and **not a privacy guarantee**. `PatternValidator` learns structure only by default (ranges and allowed sets are opt-in) and does not detect model degradation. The GitHub Action has been run only against stubs, not on a GitHub runner. The browser playground (F20) is not built ([design and blocker](../development/PLAYGROUND_DESIGN.md)).

**Drift**
* Detects *input* drift between two datasets or fingerprints. It does not detect concept drift or model degradation. Thresholds are conventional heuristics, not universal; calibrate on your data. Fingerprint-vs-fingerprint numeric comparison is approximate (quantile sketches), and fingerprints discard exact values by design.

**ML and LLM checks**
* Leakage and association findings are heuristics unless labelled confirmed. Time-series checks verify ordering/regularity only.
* LLM checks verify structure, duplicates, size and indicators. They cannot judge factual correctness, answer quality, toxicity or true language; PII detection is regex-based and incomplete. Token counts are estimates unless you supply a tokenizer.

**Contracts, repair, natural language**
* No Pandera / Pydantic / Open Data Contract Standard conversion (JSON Schema subset only, with a loss report). Contracts cannot express arbitrary code predicates (intentional).
* Repairs cover a deliberately small set of safe transformations; ambiguous cases are reported for manual review, not fixed.
* The deterministic natural-language grammar is limited and documented; anything else is reported as unsupported. AI mode needs an interpreter you provide; quality depends entirely on it, which is why every result needs approval.

**Platform and verification**
* Developed and tested on Windows with Python 3.14 only. Python 3.11-3.13 and Linux/macOS CI were not run locally (the repo's CI matrix covers them). mypy/pyright were not run on the new modules.
* Adapters: lists of records, dict-of-columns, pandas, Polars, PyArrow, CSV/TSV/JSON/JSONL/Parquet/Excel (optional deps). No DuckDB, SQLAlchemy, Hugging Face `datasets` or Spark adapter; custom adapters via `register_adapter`.
