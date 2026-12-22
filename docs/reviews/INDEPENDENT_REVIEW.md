# Independent review of the VeriPattern data-quality layer (F01-F14)

Reviewer role: independent maintainer / data scientist / statistical-computing reviewer.
Scope: working tree on top of `38d8f22` (0.12.0), Windows, CPython 3.14.3 only. Nothing was committed, tagged, versioned or published.

Method: the code was read, then every feature group was exercised with purpose-written probe scripts (normal, unusual and missing data; pandas / Polars / Arrow / records / dict inputs; missing optional dependencies) and with the packaged wheel in a fresh virtual environment. Existing progress reports and docs were treated as claims to be checked, not as evidence. Where a statement below says *verified* it was observed in this session; *read only* means code inspection without a run; *not verified* means not exercised.

## 1. Executive summary

* The layer is real and largely does what it says: all 14 feature groups exist, have a public API, run end to end from the CLI and from a wheel installed in a clean environment, and the documentation is unusually candid about its own limits. The pattern, contract, repair and NL-rule paths enforce an explicit approval step; no destructive transformation was found that runs without it.
* The existing suite passing (570 collected, 3 skipped for external services, exit code 0) is **necessary but not sufficient evidence**. It did not catch the defects below because the tests exercised hand-picked inputs (identical datasets for drift, tidy column names for ML, ISO strings written the canonical way). Roughly a dozen functional and statistical defects were found that produced wrong or misleading results; all of the ones with a safe, non-breaking fix were corrected here with regression tests (section 6).
* The most important statistical defect was a **false-positive drift verdict**: for numeric columns that are mostly null, the significance test used the row count instead of the non-missing count, and the range-expansion rule ignored sample size. On identically distributed data with about 100 usable values per side, 19 of 20 resamples were reported as drifted; after the fixes 3 of 40 are (and 0 of 40 at 2,000 values). The residual rate is a heuristic-threshold effect and should be calibrated by the maintainer (section 5, F-M7).
* Remaining high-priority items need maintainer decisions rather than patches: noisy examples contaminate the *main* inferred regex (not only extra alternatives), `Contract.validate` returns `valid=True` while inferred constraints are unenforced, and the mandatory dependency set / eager top-level import makes a pure-Python pattern validator cost 362 MB of packages and 4-25 s of import time.
* **Release recommendation: not ready to release as a stable 0.13.0.** It is a reasonable candidate for a clearly labelled pre-release once the release-blocking verification gaps (section 8) are closed. It must not be described as production-ready: it has been run on one OS and one Python version, on synthetic data only, with no external review.

## 2. What was run

| Check | Result |
|---|---|
| Full test suite before any change (`pytest tests`) | exit 0; 570 tests collected; 3 skipped (PostgreSQL, S3, mlflow unavailable); slowest test 79 s |
| Data-quality test files alone (14 files) | 378 passed in 30 s |
| `ruff check src tests` (after changes) | clean |
| `python -m build` (sdist + wheel) in a fresh venv | succeeded in 43 s; wheel 578 KB, sdist 651 KB |
| Wheel contents vs `src/veripattern` | identical file sets (no stale or missing modules); no tests packaged; **no `py.typed`** |
| `pip install` of the wheel into a second fresh venv | succeeded; `pip check` clean; 27 packages, about 362 MB on disk (numpy, scipy, pandas, scikit-learn, networkx, pydantic, jsonschema, cryptography, packaging and their dependencies) |
| Wheel smoke test outside the repo | `validate`, `infer_regex`, `discover`, `get_pattern`, `from_text`, `ml.sklearn`, `reporting.html` import and run |
| CLI from the installed wheel | `--help`, `patterns list`, `scan`, `regex`, `fingerprint`, `dq compare`, `contract infer`, `repair --dry-run/--apply`, `ml-check`, `llm-check` run; exit codes 0/1/2/3 behave as documented; `veripattern` without `typer` prints the documented "install veripattern[cli]" message |
| Full suite after the corrections | 594 passed, 3 skipped, 0 failed (section 6) |

Not verified: Python 3.11-3.13, Linux, macOS, real Parquet/Excel files (only the missing-dependency path and in-memory Arrow/Polars were run), YAML loading without PyYAML installed, the 1M-row benchmark (about 1.5 h), any comparison with other libraries, real-world data.

## 3. Feature-by-feature assessment

Legend for status: **Works** = behaves as documented on all probes; **Works, with defects fixed** = defects found and corrected here; **Works, with open findings** = open items listed in section 5.

### F01 Universal validation - `quality/engine.py`, `rules.py`, `results.py`
* API: `vp.validate(data, rules=..., constraints=..., strict=...)`, `validate_file`, `Validator`; returns `ValidationResult` (`valid`, `summary`, `issues`, `to_dict/json/html`). Verified for scalar, list, dict-of-columns, records, pandas, Polars, Arrow.
* Normal/unusual data: bool vs int, numpy scalars, Decimal, NaN/`pd.NA`/`NaT`, infinities, 10^40 integers, 20,000-character strings, Unicode all handled without exceptions. Identical issue lists across all six input kinds on the probe dataset.
* Missing data: explicit `MISSING_VALUE` / `EMPTY_VALUE` semantics; an all-null column passes by default (`nullable=True`), as documented.
* Reports: values are omitted from exports by default (verified: raw email/SSN absent from `to_json()`).
* Open: the nested-quantifier ReDoS guard is a regex heuristic (F-M1). `\d` in user patterns also matches non-ASCII digits (Python semantics; undocumented). A value longer than 10,000 characters is reported as `PATTERN_MISMATCH` without being matched. `validate({}, ...)` treats an empty dict as one record.
* Maintainability: good (single code path for scalars/columns/records); the rule-key surface (27 keys) is large but validated with "did you mean" hints. Status: Works, with open findings.

### F02 Semantic pattern registry - `patterns/registry.py`, `builtins.py`
* API: `register_pattern`, `get_pattern`, `list_patterns`, `search_patterns`, `PatternRegistry.detect/matches`, namespaces, conflict policy, entry-point plugins. Built-ins are protected from silent replacement; examples and invalid examples are checked at registration.
* **Defects fixed:** `date_iso` accepted ISO week dates (`2024-W09-4`); `time_iso` accepted `T13:45` and `24:00`; `datetime_iso8601` accepted `2024-W09-4T12:00`, `20240501T1230`, `2024-05-01T12`, contradicting its own documented limitation; `phone_us` accepted unbalanced parentheses. The cause was delegating to `datetime.fromisoformat`, whose accepted syntax grew in Python 3.11 and is interpreter-dependent.
* Open: `detect()` ranks by coverage then a hand-assigned "specificity"; a column of 5-digit German postcodes reports `currency_amount` first, and 4-digit years report `currency_amount`, `slug`, `decimal`, `integer` (F-M2). The five `*_identifier` / `product_sku` patterns are one identical regex under five names (documented as a convention). Status: Works, with defects fixed.

### F03 Automatic discovery - `inference/discovery.py`
* API: `vp.discover(data_or_path, level=..., sample=...)` returns `DiscoveryProfile` with per-column candidates (`status="candidate"`, never enforced), semantic candidates, ambiguity and limitation notes.
* Verified: leading-zero digit strings are kept as text identifiers; numeric text is typed as "stored as text"; floats are described by range only; a plain `str` argument is read as a path (documented). Coverage is explicitly labelled "not statistical confidence" - the interpretation of confidence is correct.
* Open: discovery inherits the F05 noise behaviour. Throughput about 4,900 rows/s (20k rows in 4.05 s). Status: Works, with open findings.

### F04 Data-quality profiling - `profiling/profile.py`, `reporting/html.py`
* API: `vp.profile(data, mode=...)` returns `DataProfile` with `score` (formula and components disclosed), JSON/HTML/Markdown export.
* **Defect fixed:** duplicate-row and duplicate-column detection hashed `NaN` by object identity, so rows containing NaN were missed whenever the NaN objects differed. The same logical data scored `uniqueness` 0.10 (records), 0.325 (Polars) and 0.55 (pandas). Fixed by hashing all missing values to one sentinel.
* Open: a pandas integer column containing nulls is `float64` before VeriPattern sees it, so it is typed `float` (and the score differs, 0.7475 vs 0.7025); this is pandas behaviour and is now stated in `docs/data-quality/adapters.md`. The quality score is a heuristic composite; it is capped when critical issues exist, which is the right safeguard. Status: Works, with defects fixed.

### F05 Regex inference - `inference/regex.py`, `tokenizer.py`, `evaluation.py`
* API: `vp.infer_regex(examples, level=..., negatives=..., dialect=...)` returns `InferredRegex` (`regex`, `status`, `reason`, `coverage`, `assumptions`, `warnings`, `alternatives`, `explain()`).
* Verified good: fixed-prefix IDs, digit-length ranges, hex/alnum merges, UUIDs, floats, signed ints, special characters, negatives lowering generalisation, free text declined (`reason="unstructured"`), 100k fragmented identifiers in 1.4 s, `insufficient` evidence for fewer than 5 distinct examples.
* **Misleading behaviour (open, F-H1):** with 990 valid `AB-nnnn` values plus 10 placeholders (`N/A`, `???`, `unknown`, `TBD`, `-`, ...) the result is `^(?:[A-Za-z]{1,7}(?:-[0-9]{4})?|[A-Za-z]/[A-Za-z]|-|\?{3})$`, `status="inferred"`, 1000/1000 covered, no warning. The noise does not merely add alternatives (as the docs say): it widened the *dominant* format so that `zzz-9999` and `unknown-1234` are accepted. A warning is now emitted when under-2% formats sit beside a 90%+ dominant format (fixed here); the root cause remains.
* Generalisation assumptions: digit lengths are bounded by the *observed* range (4-5 digits rejects a 6-digit id; the assumption is listed in `assumptions`, but a sample range is a statistical underestimate of the population range). With very few examples, constant letters become literals (`O'Brien` -> `(?:'Brien)?`). `[a-z0-9]{8}` is not narrowed to hex (documented). Structural only: `9999-99-99` matches a date-shaped regex. Anchored output uses `^...$`; `re.match` (not `fullmatch`) accepts a trailing newline, so exported strings are safe only with full-match semantics (the VeriPattern engine uses `fullmatch`).
* Statistics: "evidence" counts *distinct* examples (2,000 rows of two distinct values = `insufficient`), which is conservative and stated as "not statistical confidence". Held-out recall/precision figures in the docs are synthetic only. Status: Works, with open findings.

### F06 Data adapters - `quality/table.py`
* API: `Table.from_any`, `load_table`, `iter_csv_chunks`, `register_adapter`; lazy per-column materialisation.
* Verified: pandas (object, nullable `Int64`, category), Polars, Arrow, records, dict gave identical `validate` issue lists on a mixed-dtype dataset with nulls, empty strings, booleans and datetimes. Discovery and fingerprint types agreed except the documented pandas int-with-NaN case. `.parquet` without `pyarrow` raises `OptionalDependencyError` with the install hint.
* Open: CSV is loaded as text without sniffing (a `;`-delimited file becomes one column `a;b`); rows longer than the header are silently truncated; a non-UTF-8 file raises a raw `UnicodeDecodeError`; an invalid `.xlsx` raises a raw pandas `ValueError`. No DuckDB / SQLAlchemy / Hugging Face / Spark adapters (documented; `register_adapter` exists). Streaming exists for CSV validation only (documented). Status: Works, with open findings.

### F07 Drift detection - `monitoring/drift.py`, `stats.py`
* API: `vp.compare(baseline, new)` / `fingerprint.compare(...)` returns `DriftReport` (`drifted`, `max_severity`, `findings`, `similarity`, JSON/HTML/Markdown). Severity is effect-size driven with Benjamini-Hochberg control across all tests in a report - a sound design that the report states.
* Calibration probes (4 columns, 2,000 rows, identically distributed, 20 resamples): 0 drifted reports. Power: a 0.1 sd mean shift was not detected, 0.3 sd gave `medium`, 1.0 sd `critical`; columns added/removed, small current sample (`insufficient_data`), save/load round trip (identical dict), `inf`/NaN/Unicode/newline values all behaved.
* **Defects fixed:** (1) significance tests and the "enough rows" gate used `n_rows` rather than the non-missing count, so mostly-null columns were declared significant (19/20 iid resamples flagged before; after fixes (1) and (4) 3/40 resamples with about 100 usable values per side are flagged and 0/40 with 2,000 values); (2) pattern drift was reported at 100 % severity `critical` when pandas widened an integer column to float because `str(1.0) != "1"`; (3) a 60/40 -> 40/60 flip of a two-category column was `info` because Jensen-Shannon divergence in bits is only 0.029 for it; severity now also uses total variation once the chi-square test is valid; (4) `range_expansion` fired for about 2 % of iid values when the baseline had about 100 values (expected out-of-range share is about 2/(n+1)); the floor is now the expected share plus three binomial deviations; (5) `dtype_change` always reported `affected_pct=1.0` and `critical`, so 3 stray `94105-1234` values in 500 ZIP codes was a "critical type change affecting 100 %"; it now reports the exact share and a proportionate severity when raw data is available.
* Open: numeric comparison uses a 5 % quantile sketch; the KS p-value is the leading asymptotic term applied to a discretised sketch D (conservative, but tail-only shifts are invisible). Thresholds (PSI 0.1/0.25 etc.) are conventions, not calibrated for this use. `semantic_type_change` compares the top-ranked semantic candidate, which is unstable for ambiguous columns (F-M2; not reproduced as a spurious drift finding, but the mechanism is present). Status: Works, with defects fixed.

### F08 ML readiness - `ml/checks.py`, `ml/sklearn.py`
* API: `vp.ml.check_dataset(data, target, task=...)`, `compare_splits(...)`, `DatasetReadinessGate` (works inside `cross_val_score` pipelines). Findings carry `kind` (`confirmed`/`heuristic`) and investigation steps; nothing is dropped or fitted on evaluation data.
* Verified true positives: target copy, a noisy copy of the target (`r > 0.98`), perfectly separating categorical, train/test overlap, feature shift, unsorted time, duplicate/conflicting rows. Random-feature leakage false-positive rate: 0/200 (n=40) and 3/200 (n=30, 90/10 target).
* **Defects fixed (false-positive warnings):** `IDENTIFIER_LIKE` used a substring match on `"id"` and a vacuous "increasing" test (the list was already sorted), so `width` and a random permutation named `grid_size` were warned as row identifiers; `TARGET_NAME_OVERLAP` was a substring test, so a target called `y` flagged `salary`, `year`, `category`; and CSV input (all text) was classified as `text`, so `amount` was "100 % unique, likely an identifier", dates became "high cardinality", and the numeric correlation, scale and *regression leakage* checks never ran on CSV data. Numeric CSV columns are now typed (leading-zero strings stay text).
* Open: the report headline says `READY` whenever no error/critical exists, even with `POSSIBLE_TARGET_LEAKAGE` warnings; wording is documented but easy to misread (F-M3). Time checks strip time zones instead of converting to UTC. Status: Works, with defects fixed.

### F09 LLM dataset validation - `llm/formats.py`, `validate.py`
* API: `vp.llm.validate_dataset(path_or_records, format=..., max_tokens=..., splits=..., tokenizer=...)` returns `LLMDatasetReport` (9 formats, aliases, custom formats).
* Verified: structural errors (roles, empty messages, no assistant), bad JSONL lines reported with line numbers without stopping, exact duplicates, split overlap = error, PII types reported without text, exact tokenizer switches overflow to error, estimated stays a warning.
* **Defect fixed:** an empty dataset was `valid=True` with no issue at all. It still counts as valid (an existing test asserts this), but now carries a warning `LLM_EMPTY_DATASET`.
* Open: PII detection is regex-based (a SKU `123-45-6788` was reported as an SSN, private IPs as IPv4; documented as "possible"). Throughput about 335 records/s (5,000 two-turn records in 14.9 s). Near-duplicate detection is skipped above `max_near_dup_records` with an info issue (reported, not silent). Quality is structural only; no language identification is claimed. Status: Works, with defects fixed.

### F10 CLI - `cli/quality.py`, `quality_ext.py`, `main.py`
* Verified from the wheel: commands, `--fail-on`, exit codes 0/1/2/3, stdout/stderr separation, `repair --apply` refuses to run without `--approve`, missing `typer` message. `--help` takes 5-9 s because the CLI imports the whole package.
* Open: `python -m veripattern` does not work (no `__main__`); four legacy command names (`discover`, `profile`, `validate`, `compare`) live under `dq` (decision D-03). Status: Works.

### F11 Pattern fingerprinting - `fingerprinting/fingerprint.py`
* API: `vp.fingerprint`, `learn`, `load_fingerprint`, `Fingerprint.save/compare`; versioned `.vpf` JSON (`format_version` major checked on load, no code executed on load).
* Verified: serialisation round trip equality, `allow_nan=False` JSON with `inf`/NaN inputs, 2.9 KB for a 5-column table, `structure` level contains no literal fragments, `standard` stores literal regex fragments backed by at least `min_count` rows plus numeric min/max.
* Documentation corrected: the module docstring said no individual value is ever stored, but numeric min/max (and the 0/100 quantiles) are individual observations in `standard`/`detailed`. Privacy is reduced, not eliminated (the feature matrix already says so). Throughput about 8,700 rows/s. Status: Works.

### F12 Data contracts - `contract/*`
* API: `vp.contract.infer/load`, `Contract.approve/reject/validate/compare/to_json_schema/save`; inferred constraints are unapproved proposals; observed min/max are annotated "not business limits".
* Verified: JSON and YAML round trips are equal, JSON Schema export lists what it omitted, approval records `by`/`reason`.
* Open (F-H2): `Contract.validate` on a freshly inferred contract returns `valid=True` ("All 200 record(s) satisfied 7 rule(s)") while 34 inferred constraints are unenforced; the only signal is a `RULES_NOT_APPROVED` warning. For a CI gate this is a pass without evidence, contrary to the project's own "report NOT_EVALUATED when evidence is missing" principle. Contract files can carry regexes, so the F01 ReDoS heuristic is reachable from a file. Status: Works, with open findings.

### F13 Explainable repair - `repair/plan.py`
* API: `suggest_repairs(data)` returns a dry-run `RepairPlan`; `plan.apply(approved=[...], by=...)` returns a **new** object (verified for pandas, Polars, records; input unchanged), `revert`, audit log, `to_dict/from_dict`.
* Approval: `apply()` without `approved` raises `TypeError`; lossy/business operations (`normalize_semantic_format:email`, `standardize_missing_tokens`, `quarantine_invalid_records`, `convert_units`) carry `requires_confirmation=True` and are excluded from `approved="reversible"`; ambiguous dates, leading-zero identifiers, mixed types and duplicate rows are review-only and raise `RepairNotApplicable` if named. Destructive transformations do require approval.
* **Defect fixed:** above `max_audit_rows` (200,000) originals were silently not retained and `revert()` returned the still-repaired data without error. `apply` now records a warning and `revert` raises `RepairNotApplicable`.
* Open (F-M4): `convert_numeric_strings` is classified `reversible_normalization`, so `approved="reversible"` turns a ZIP/account column such as `94105, 10001, ...` into integers; the leading-zero guard only triggers when a leading zero is present in the sample. `reversible=True` is true only with the audit log retained. Status: Works, with defects fixed.

### F14 Natural-language rules - `nlrules/rules.py`
* API: `vp.from_text(text, columns=..., mode="deterministic"|"ai", interpreter=...)` returns `RuleSet`; nothing is enforced until `approve`/`approve_all(by=...)`; contradictions detected (`min 18` vs `max 10`); unsupported statements are listed rather than guessed; prompt-injection-style text ("Ignore all previous rules...") is simply unsupported; no network client ships.
* Verified correct: ranges, comparison phrases, `one of`, prefix + `six digits`, email/url types, uniqueness, `at least 0 and at most 1` (two statements).
* **Defect fixed:** `Email cannot be empty or missing.` was interpreted with *high* confidence as `forbidden: ["empty", "missing"]` (it would reject the literal word "missing" and leave nulls allowed). It now yields `nullable: False, min_length: 1`. `Status cannot be banned or deleted.` still means a forbidden list.
* Open: grammar is narrow (`cannot be negative`, `18 or older`, `50%`, `1,000` are unsupported - safely). AI mode was only tested with stubs (documented). Status: Works, with defects fixed.

## 4. Cross-cutting findings

### Functional correctness
See section 5; the corrected defects are listed in section 6.

### Architecture recommendations (for maintainer decision; none implemented)
1. **Split the mandatory dependency set** (D-04). F01-F03, F05, F09, F11-F14 need only the standard library; scipy is used for one chi-square tail probability (`monitoring/stats.py`). Today `import veripattern` loads scikit-learn, pandas, scipy and networkx because `veripattern/__init__.py` imports the audit package eagerly (3.9 s warm, 24.5 s on the first import in a fresh venv, measured; 7-9 s for `veripattern --help`). Recommended: make `veripattern` import lazily (the `_LAZY_EXPORTS` mechanism already exists and the new names use it) and move audit/leakage dependencies behind an extra, or ship the data-quality layer as a lean core.
2. **Contract result semantics**: introduce an explicit tri-state (`valid=None` / `not_evaluated` when no constraint is approved) or an `enforced_rules` count in the summary, and have the CLI exit non-zero by default in that case.
3. **ReDoS**: replace the regex-shape heuristic with a bounded execution strategy (the `re2` bindings if acceptable as an extra, or matching in a worker with a time budget) before accepting patterns from contract files.
4. **Typed vs text inputs**: decide one rule for "numeric text" across features. Discovery, profile and fingerprint detect stored-as-text numbers; ML now does for CSV; validation coerces permissively. A single `typed_view(table)` helper would remove the remaining duplication.
5. **Semantic-type ranking**: return the candidate set (already done) and stop using `semantic_candidates[0]` as a scalar `semantic_type` in fingerprints; compare candidate sets in drift instead.
6. Add `py.typed`, run mypy/pyright on the new sub-packages, and add `python -m veripattern`.
7. Unnecessary API surface to review: 27 validation rule keys, five identical business-identifier patterns, both `compare` (module function) and `Fingerprint.compare`, `learn` as a pure alias of `fingerprint`, and legacy-vs-`dq` command duplication.

### Performance observations (single machine, Windows, Python 3.14; 100,000-row, 4-rule frame unless stated)
| Operation | Measured | Reference |
|---|---|---|
| `validate` (pattern, type/range, semantic email, uniqueness; pandas input) | 3.0 s = 33,000 rows/s | equivalent vectorised pandas checks: 0.08 s (about 40x faster) |
| `discover` (20k rows) | 4.05 s = 4,900 rows/s | |
| `fingerprint` (20k rows) | 2.30 s = 8,700 rows/s | |
| `profile` (20k rows) | 0.49 s = 40,700 rows/s | |
| `compare` against a fingerprint (20k rows) | 2.2 s | |
| `infer_regex` (20k IDs) | 0.26 s | |
| `validate_dataset` (5,000 chat records) | 14.9 s = 335 records/s | |
| `import veripattern` | 3.9 s warm, 24.5 s cold in a clean venv | |

The shipped `docs/performance.md` states 10-50x slowdown against native tools and says 10M rows was not attempted; the 40x figure above is consistent with that, so no performance claim in the docs was found to be inflated. The 1M-row benchmark was **not** re-run (about 1.5 h), so those specific numbers remain unreproduced by this review.

### Statistical correctness observations
* Coverage / confidence: the docs consistently say coverage is "the share of sampled values matching a format, not statistical confidence"; this is accurate. `evidence` (`insufficient/limited/adequate`) is a sample-size indicator keyed to *distinct* values, not an interval.
* Extrapolating an observed range (digit lengths, numeric min/max) to the population underestimates it. For iid data the chance that a new value lies outside the baseline range is about 2/(n+1); the drift `range_expansion` rule now respects this, the regex length bounds do not (they are listed as assumptions only).
* Drift severity uses effect sizes with bands that are conventions (PSI 0.1/0.25 comes from credit scoring). Calibration here: no false positives in 20 iid resamples at 2,000 rows; low power for 0.1 sd shifts at 2,000 rows (expected). With sketches at a 5 % grid, tail-only distribution changes are not detectable.
* Multiple testing: Benjamini-Hochberg across all tests of a report is appropriate. The chi-square test is skipped when any expected cell count is below 5 and the finding says so (verified).
* ML leakage heuristics (purity >= 0.99 and 2 points above baseline; |r| >= 0.98) behave sensibly on random data (false-positive rate 0-1.5 % in the probes) and are labelled heuristic; they are not tests.
* The similarity score is a weighted descriptive composite and says so.

### Test and documentation gaps
* Drift tests covered identical and reordered datasets only. There was no iid-resample calibration, no mostly-null column, no int-to-float widening, no two-category frequency flip and no raw-data type-change test. Added (section 6).
* ML tests used tidy column names and in-memory typed data; no CSV path, no short target names, no names containing `id` as a substring.
* ISO-pattern tests used canonical strings only, so interpreter-version leniency went unnoticed; Python 3.11-3.13 were never run.
* `tests/test_examples.py` asserts that examples exit 0 and print selected substrings; it does not assert the examples' numerical output.
* Hypothesis is used for regex inference only. There is no coverage measurement, no mypy/pyright run, and no clean-room install test in CI.
* Only 3 tests are skipped, all for external services (PostgreSQL, S3, mlflow); no disabled or xfail tests were found in the data-quality suites.
* Docs corrected here: fingerprint privacy wording, the "identical summaries" adapter claim (now caveated), datetime-pattern limitations. The docs otherwise disclose their own gaps (no competitor benchmark, synthetic evidence only, no Pandera/Pydantic/ODCS interoperability, no DuckDB/SQLAlchemy/HF/Spark adapters); no advertised-but-absent feature was found.

## 5. Findings by priority

### Release blocking
* **F-R1 Support matrix not verified.** The classifiers claim Python 3.11-3.14 but only 3.14 on Windows was run; several behaviours were interpreter-dependent (F02). CI exists but has not been executed for this work. Run the matrix (3.11, 3.12, 3.13, 3.14; Linux, macOS, Windows) and fix whatever it exposes before any release.
* **F-R2 Maintainer decisions outstanding.** D-01 (positioning), D-03 (CLI naming), D-04 (import weight/dependencies), D-11 (version number) are listed in `docs/development/DECISIONS.md` and gate a release; version strings across the repository must be bumped together by a maintainer.

### High priority
* **F-H1 (F05/F03/F12/F07)** Noisy examples widen the dominant inferred format and the result still reports `status="inferred"`, 100 % coverage. Partially mitigated by a new warning. Fix: down-weight or set aside formats under a support floor *before* merging, and report them as unclassified.
* **F-H2 (F12)** `Contract.validate` is `valid=True` with unenforced inferred constraints (see architecture item 2).
* **F-H3 (cross-cutting)** Mandatory dependencies (nine packages, 362 MB) and an eager top-level import make the lightest features heavy (see architecture item 1).

### Medium priority
* **F-M1 (F01/F12)** Nested-quantifier guard misses alternation-based exponential patterns: `(a|aa)+$` against `"a"*N + "!"` took 0.06 s, 0.09 s and 0.83 s at N = 24, 28, 32 (roughly an order of magnitude per 4 characters), so 45 characters is minutes. `MAX_REGEX_INPUT_LENGTH` (10,000) does not bound exponential time.
* **F-M2 (F02/F07)** Semantic detection ranking: digit-only columns rank `currency_amount` first; the top candidate drives fingerprint `semantic_type` and the MEDIUM `semantic_type_change` drift finding.
* **F-M3 (F08)** `READY` headline despite heuristic leakage warnings; wording.
* **F-M4 (F13)** `convert_numeric_strings` is auto-approved by `approved="reversible"` for fixed-width digit identifiers without leading zeros.
* **F-M5 (F05)** Observed-range generalisation (digit lengths, small-sample literals such as `'Brien`) is stated as an assumption but is a likely source of false rejections when the learned regex is later enforced.
* **F-M6 (F06)** CSV loader robustness: delimiter sniffing, ragged rows, encoding errors, wrapped Excel errors.
* **F-M7 (F07)** Numeric drift relies on a 5 % quantile sketch and a leading-term KS p-value; document the resolution limit in `drift.md` and consider storing a finer or adaptive sketch.
* **F-M8 (F09)** Throughput 335 records/s; regex-PII false positives on SKU-like numbers.

### Low priority
* **F-L1** `python -m veripattern` unsupported. **F-L2** no `py.typed`. **F-L3** ML time checks strip time zones instead of converting to UTC. **F-L4** `Series` named `0` is labelled `values`. **F-L5** whitespace-only strings count as empty, not missing (documented in code, not in the user guide). **F-L6** `\d` accepts non-ASCII digits in user patterns. **F-L7** anchored output `^...$` accepts a trailing newline under `re.match`; consider `\Z` for the Python dialect. **F-L8** `validate({})` counts one record.

### Improvement opportunities
Vectorised fast paths (pandas/Arrow `str.fullmatch`, Arrow compute) behind the same API; a real-data evaluation corpus for F03/F05/F07; property-based calibration tests for drift (type-I error under iid resampling); Pandera / Pydantic / ODCS interoperability (D-07); a public golden-file test of every CLI command; `mkdocs build --strict` in CI.

## 6. Corrections made in this review (non-breaking) and regression tests

All tests are in `tests/test_independent_review_regressions.py` (27 cases).

| Area | Change | Files |
|---|---|---|
| F02 | strict ISO date/time/datetime and balanced-parenthesis `phone_us`; examples/invalid examples extended | `patterns/builtins.py` |
| F05 | warning when under-2 % formats sit beside a 90 %+ dominant format | `inference/regex.py` |
| F07 | significance tests and sample gates use non-missing counts; range-expansion floor scales with sample size; no pattern drift for native numbers; category grading by total variation once chi-square is valid; honest `dtype_change` share and severity | `monitoring/drift.py` |
| F08 | token-based identifier and target-name matching; real increasing check; typed numeric CSV columns in `check_dataset` / `compare_splits` | `ml/checks.py` |
| F09 | `LLM_EMPTY_DATASET` warning (validity unchanged) | `llm/validate.py` |
| F04 | NaN-safe duplicate-row/column detection | `profiling/profile.py` |
| F13 | warning on unretained originals; `revert` raises instead of silently returning repaired data | `repair/plan.py` |
| F14 | `cannot be empty or missing` means non-null | `nlrules/rules.py` |
| Docs | fingerprint privacy wording; adapter-consistency caveat; changelog entry; docs nav entry for this report | `fingerprinting/fingerprint.py`, `docs/data-quality/adapters.md`, `CHANGELOG.md`, `mkdocs.yml` |

Behaviour changes a maintainer should be aware of (all are corrections of wrong results, none removes API): stricter ISO patterns now reject some strings they accepted; drift reports will contain fewer `pattern_drift`/`range_expansion`/`numeric_distribution` findings on sparse or widened columns and may grade category-share flips higher; `dtype_change` severity can be below `critical` and `affected_pct` is `None` when unknown (previously always `1.0`); `ml.check_dataset` on CSV input now runs numeric checks; `RepairPlan.revert` can now raise.

Final verification after the changes: `ruff check src tests` clean; full suite 594 passed, 3 skipped (the same three external-service skips), 0 failed, in 9 min (the last tuning of the range-expansion floor in `monitoring/drift.py` was made while that run was in progress, so the drift, regression, example and CLI test files - 90 tests - were re-run afterwards and passed); the wheel was rebuilt and smoke-tested in a clean environment with the corrected code (before that last tuning).

## 7. Claims checked against reality

| Claim | Finding |
|---|---|
| "No destructive transformation without approval" | True for repair, contracts and NL rules (verified). |
| "Patterns validate format only" | True; limitations are stored per pattern. Datetime patterns were more lenient than documented (fixed). |
| "Inference accuracy 100 % / 100 %" | Reproducible claim only for the synthetic sets; not evidence for real data (docs say so). |
| "Fingerprints never store individual values" (module docstring) | Inaccurate for numeric min/max (corrected). |
| "Adapters give identical summaries" | True on the tested data; false for NaN duplicate rows (fixed) and for pandas int-with-null typing (documented). |
| "Noise becomes extra alternatives" | Incomplete: noise also widens the main alternative (F-H1). |
| "Throughput 10-50x below native" | Consistent with the 40x measured; the 1M-row table was not reproduced. |
| "Verified on Python 3.14 / Windows only" | Accurate and the main reason for F-R1. |

## 8. Release readiness recommendation

**Do not release as stable 0.13.0 yet; do not describe the layer as production-ready.** A passing suite did not prevent the defects fixed above, and the layer has only been run on one OS/interpreter with synthetic data.

Suggested order before a pre-release (the maintainer, not this review, decides and performs any release):
1. Close F-R1 (CI matrix on 3.11-3.14 and three operating systems) and re-run the full suite and the 1M-row benchmark.
2. Decide D-04 and the dependency split; decide the contract tri-state (F-H2); decide the noise-handling approach for F05 (F-H1).
3. Address F-M1 (regex execution bound) before accepting contract files from untrusted sources.
4. Add the calibration/property tests listed in section 4 for drift and for ML heuristics, plus the examples' numeric-output assertions.
5. Bump all version strings together, publish as a pre-release first, and gather feedback on real datasets.
