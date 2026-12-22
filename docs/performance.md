# Performance

All numbers below were **measured** with `benchmarks/data_quality/run.py` and are stored in [benchmarks/results.json](benchmarks/results.json). They come from **one machine, one run (median of 5 repeats, 2-3 at 1M rows, after one warm-up)**, so treat them as order-of-magnitude figures, not guarantees.

| | |
|---|---|
| Date | 2026-12-21 |
| Python / OS | 3.14.3, Windows 11 (10.0.26300) |
| CPU | Intel64 Family 6 Model 140, 8 logical cores |
| Libraries | numpy 2.4.4, pandas 3.0.5, veripattern 0.13.0 (data-quality layer) |
| Data | synthetic customer-style rows (7 columns, ~1 % malformed ids, ~2 % missing ages), seed 0 |
| Caveats | The machine was not idle: lint, static analysis and an unrelated local web server ran during parts of the run. Not repeated on another machine, OS or Python version. Memory is the `tracemalloc` peak of Python allocations only (native pandas/NumPy buffers are under-counted). |

## Startup cost (a real weakness)

| Operation | Median |
|---|---|
| `python -c pass` (baseline) | 0.26 s |
| `import veripattern` | 11.4 s |
| `import veripattern.quality` | 12.7 s |
| `import veripattern.patterns` | 13.0 s |
| `python -m veripattern.cli.main --help` | 15.0 s |

Sub-packages cannot be lighter than the parent package, and `veripattern/__init__.py` (pre-existing) eagerly imports the audit and leakage stacks. The data-quality layer itself is imported lazily and was not measured separately from that cost. See decision D-04. For scripts that call the CLI repeatedly, this per-invocation cost dominates everything else on this page.

## Throughput

Rows per second (higher is better) for the 6-rule validation set (`pattern` + `unique`, `int` range, semantic `email`, `allowed`, `float` range, `date`):

| Operation | 1k rows | 10k | 100k | 1M |
|---|---|---|---|---|
| `validate` list of records | 9.7k rows/s | 8.9k | 8.0k | 8.1k (124 s) |
| `validate` pandas DataFrame | 11.7k | 9.3k | 8.2k | 11.8k (84 s) |
| `validate_file` CSV | 9.1k | 7.8k | 10.7k | 8.1k (123 s) |
| `validate_file` CSV, `chunk_size=50_000` | 7.8k | 9.4k | 9.1k | 8.5k (118 s) |
| Contract validation (approved contract) | 5.6k | 6.5k | 5.5k | 4.3k (231 s) |
| `profile` quick | 13.3k | 15.7k | 13.5k | 13.2k (76 s) |
| `profile` standard | 6.6k | 8.2k | 5.1k | not run |
| `profile` detailed | 5.6k | 8.3k | 7.1k | not run |
| `infer_regex` (one column) | 23.8k | 33.1k | 28.0k | not run |
| semantic detection (email column) | 13.7k | 12.2k | 10.8k | not run |
| `discover` (all columns) | 0.8k | 1.6k | 1.1k (90 s) | not run |
| `fingerprint` | 1.7k | 1.6k | 1.9k (54 s) | not run |
| fingerprint comparison (fingerprints current data, then compares) | 1.1k | 1.5k | 1.9k (54 s) | not run |
| CSV load only (`load_table`) | 108k | 135k | 177k | 118k (8.5 s) |

* Cells marked "not run" were capped (1M rows would take minutes to hours); **10 million rows was not attempted**. No claim is made about it.
* Throughput is roughly flat in row count, i.e. cost is linear, as expected from pure-Python loops.
* Peak Python memory (tracemalloc) at 100k rows: validate records 21 MB, DataFrame 46 MB, profile standard 65 MB, fingerprint 17 MB. Chunked CSV validation peaked at 51 MB at 100k rows with 50k-row chunks; a memory advantage for chunking was **not demonstrated** at the sizes tried.

## Honest comparison with native tools (same workload: full-match one regex on one column)

| Rows | native `re.fullmatch` loop | `pandas.Series.str.fullmatch` | `veripattern.validate(values, pattern=...)` |
|---|---|---|---|
| 1,000 | 1.3 ms | 1.0 ms | 12.6 ms |
| 100,000 | 113 ms | 28 ms | 1.4 s |
| 1,000,000 | 0.97 s | 0.24 s | 11.4 s |

VeriPattern is **10-50x slower** than the native options on this task because it builds issue records, counts and reports. A single `validate(value, pattern=...)` scalar call costs about 71 µs versus 0.74 µs for a pre-compiled `re` match. Use native tools for simple, high-volume, pass/fail checks; use VeriPattern when you need the structured, explainable result, semantic types, inference, fingerprints or contracts.

## High-cardinality identifier columns (found and fixed after the first benchmark run)

The 1M-row benchmark used an id column with one dominant format, so it never exercised fragmented columns. Inferring a regex for random UUIDs, where every value has a different letter/digit run structure, showed super-linear growth in `infer_regex` (pairwise optional-block merging of ~one cluster per value). Measured on the same machine, one run each, during unrelated activity (so absolute values carry the noise noted above):

| Random UUID column | Before (unbounded merging) | After (merging limited to the 64 heaviest formats) |
|---|---|---|
| 200 values | 95 ms | 246 ms (timing noise; clustering alone varied 27-101 ms between runs) |
| 800 values | 1.8 s | 0.42 s |
| 1,600 values | 16.7 s | 0.64 s |
| 10,000 values | not completed (stopped after more than 5 minutes) | 2.4 s |
| 100,000 values | not attempted | 24 s (about 4k values/s, linear) |

Growth before the fix was roughly 10x per doubling of rows. After the fix it is linear, but still pure Python: 100k fragmented identifiers take about 24 s. The 200-value row shows the change is not a uniform improvement at small sizes on a noisy machine. The regression test `test_high_cardinality_fragmented_formats_do_not_blow_up` guards the scaling. The earlier `discover` and `fingerprint` rows above were not re-measured; they exercise the same clustering only for columns with several formats.

A related, smaller cost: letters/digits unification needs a second (coarse) clustering pass. It now runs only when some format has a letter run directly next to a digit run. For a 6-format phone-number column (no letters) this halves `infer_regex` time at 100k rows (4.1 s with the check, 7.4 s without; one run each).

## Dataset diff, synthetic generation and the sklearn step (measured in session 4)

One run each on the same machine while other work was running, median of 3 for the diff; five columns (id, name, int, category, float), 100 % of rows keyed by `customer_id`, about 2 % of rows modified. Treat as order of magnitude.

| `vp.diff` (both sides) | 1,000 rows | 10,000 | 100,000 |
|---|---|---|---|
| keyed, rows only (`patterns=False`) | 0.22 s | 2.2 s | 8.5 s |
| keyed + type/format detection (sample 20,000) | 0.14 s | 1.5 s | 6.8 s |
| unkeyed (multiset), rows only | 0.17 s | 1.4 s | 10.4 s |

The "with patterns" rows are not slower than "rows only" because both include converting the input records to columns and the machine was noisy; do not read the difference as a speed-up from detection.

`profile.generate`, three columns (a unique id, an email with 10,000 possible values, an int), with and without `reference=` (the copy check):

| Rows | with reference | no reference |
|---|---|---|
| 10,000 | 1.1 s | 0.9 s |
| 100,000 | 10.9 s | 5.7 s |

Two defects were found and fixed while measuring: the first version took **66 s for 10,000 rows** because the regex sampler re-parsed the pattern for every value (now compiled once and cached), and a unique-looking column whose format has fewer possible values than rows retried 25 times per row (now it stops retrying once exhausted, and the report lists the repeats).

`PatternValidator.transform` costs one `contract.validate` per batch, i.e. the validation throughput in the table above (roughly 5-10k rows per second).

## Not measured

Competing frameworks (Great Expectations, Pandera, Pydantic, Soda, Deequ) were **not** benchmarked, so no speed-up or slow-down claim versus them is made. Multi-core scaling, GPU, Linux/macOS and Python 3.11-3.13 were not measured.

## Reproduce

```text
python benchmarks/data_quality/run.py --sizes 1000 10000 100000 --repeat 5 --out my_results.json
```

The default run (up to 1M rows) took roughly 1.5 hours on the machine above.
