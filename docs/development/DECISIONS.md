# Decisions

Status values: ACCEPTED (made by the implementing agent within the brief's rules), PROPOSED (needs maintainer approval), OPEN.

## D-01 Positioning of the package (DECIDED by the maintainer, 2026-12-22)

The brief frames VeriPattern as a data-quality/pattern-validation library; the repository was an ML verification/leakage-audit product, and the data-quality layer was added **additively**.

**Decision (maintainer request):** lead with data quality, using the line "Learn the structure of your data, generate validation rules automatically, and detect unexpected changes before they break your AI and data pipelines." The README, `docs/index.md`, the `pyproject.toml` description and the MkDocs site description now lead with it; the ML-leakage audit and verified AutoML are kept in full as "Part 2" of the README and are described as an existing capability, not removed. The layer is labelled Beta with its known limits (independent review) directly under the headline, because the headline describes capabilities that have been verified only on one OS/Python version and synthetic data. Code, APIs and CLI are unchanged by this decision. Open follow-up: the PyPI classifiers/keywords and the project description on GitHub were not changed.

## D-02 New names that avoid collisions (ACCEPTED)

`SemanticPattern` instead of `PatternDefinition`; `quality`/`inference`/`monitoring`/`contract`/`ml`/`llm` as new package names (the existing `validation`, `discovery`, `drift` packages have other meanings); top-level
`vp.validate/profile/discover/compare/fingerprint/learn/infer_regex/from_text/suggest_repairs` are new names (checked against the existing `__all__`).

## D-03 CLI naming (PROPOSED)

The brief's `veripattern validate|discover|profile|compare` collide with legacy commands that have different arguments (`validate PATTERN_ID`, `discover SOURCE`, `profile SOURCE --target`,
`compare PATTERN_A PATTERN_B`). Changing them would break scripts. Decision: all new commands exist under `veripattern dq <command>`; commands without a collision (`scan`, `regex`, `patterns`, `contract`,
`fingerprint`, `ml-check`, `llm-check`, `repair`, `report`) are also available at top level. Promoting `dq validate` to top-level `validate` would be a breaking change and needs approval and a deprecation period.

## D-04 Import weight of `import veripattern` (OPEN)

`veripattern/__init__.py` eagerly imports `veripattern.audit` and `veripattern.leakage` (scikit-learn, pandas, ...). Measured cost: see [../performance.md](../performance.md). Making these lazy would speed up
every sub-package import but changes behaviour because `audit` is both a sub-package and a function (attribute binding depends on import order). Not changed. Recommended: introduce lazy `audit`/`leakage`
exports behind a compatibility test, or move the data-quality layer to a separate lightweight distribution.

## D-05 Contract format and approval model (ACCEPTED)

Contracts are plain data (JSON/YAML). Authored constraints live directly on the column; inferred ones live under `inferred:` and are not enforced until `approve`. `contract_format: 1`. YAML loading uses `yaml.safe_load` (optional
dependency `pyyaml`, extra `yaml`); YAML writing is dependency-free. Custom Python predicates are intentionally not representable in contract files.

## D-06 Fingerprint format (ACCEPTED)

`.vpf` is JSON, `format: veripattern.fingerprint`, `format_version: 1.0`. Compatibility: same major version loads (unknown fields ignored, newer minor loads); a different major raises. No timestamps are stored so identical data gives identical bytes.

## D-07 Interoperability scope (ACCEPTED, with pending items)

Implemented: JSON Schema (2020-12 subset) import/export with a lossy-translation report, including the search-vs-whole-value regex semantic difference. **Not implemented** (semantics not verified closely enough to translate faithfully):
Pandera, Pydantic, Open Data Contract Standard. Recorded as PROPOSED follow-up work.

## D-08 Statistical thresholds are heuristics (ACCEPTED)

Drift severity bands (rate, JS, PSI, standardised shift, pattern share) are conventional rules of thumb exposed in `DriftConfig`. Significance only gates whether small differences can be told from noise (Benjamini-Hochberg across all tests in a report); severity is driven by effect size and affected share.
Numeric drift between two fingerprints is computed from a 5%-quantile sketch and is therefore approximate; the report says so.

## D-09 Repair safety rules (ACCEPTED)

Dry run by default; originals never modified; no operation invents values, strips leading zeros, treats ambiguous dates as a format, or discards rows; operations needing business knowledge are explicitly confirm-only; review-only operations cannot be applied.
`NA`/`-`/`?` are not default missing tokens because they can be real values.

## D-10 Natural-language rules and AI (ACCEPTED)

No AI client is shipped. The AI mode needs an explicitly supplied interpreter object, receives only text and column names, must return schema-valid JSON limited to supported constraint types, and every AI interpretation requires individual human approval. No `eval`/`exec` anywhere in rule handling (tested).

## D-11 Version and release (PROPOSED)

**Decided by the maintainer (2026-12-22): release 0.14.0** as a normal release. The `v0.13.0` GitHub pre-release never reached PyPI (its tag pointed at the 0.12.0 commit). The independent review advised against presenting the data-quality layer as stable, so the README keeps the Beta label.

## D-12 Python 3.11-3.13 not executed locally (OPEN)

Only Python 3.14.3 was available. Run the CI matrix before release.

## D-13 Regex inference declines unstructured values (ACCEPTED, thresholds are heuristics)

`infer_regex` previously returned an overfitted multi-alternative expression for random strings (89.5 % held-out recall) and a partial expression for free text. Two rules were added in `inference/regex.py`:

1. **Alphanumeric unification.** Clusters with identical separators whose word segments differ only by letter/digit/alphanumeric kind are merged into one alphanumeric segment, if the fine formats contain no well-supported literal (a constant letter segment seen in at least 3 examples and 5 % of the data), or there are more formats than `max_alternatives`. Families that differ by real literals (`ORD`/`ORDER`) or by letters versus digits only are not merged. Cost: one extra clustering pass, run only when some format has a letter run directly next to a digit run.
2. **Decline.** If the expression is `partial`, its largest alternative covers under 50 % of the examples and the expression describes under 75 % of them, the result is `inconclusive` with `reason="unstructured"` and no regex. `max_alternatives` can be raised to force an expression.

The 50 % / 75 % thresholds were set from the synthetic evaluation datasets, not from real data; they are module constants (`_DOMINANT_SHARE`, `_MIN_EXPLAINED`) and not yet user-configurable. The merged class is not narrowed (UUID groups become `[a-z0-9]`). Needs maintainer review: whether to expose the thresholds as parameters, and whether declining by default is the desired behaviour for the CLI (`veripattern regex` exits 1 on a decline).

## D-14 Browser-local playground approach (OPEN - blocked, maintainer decision needed)

F20 cannot be built without choosing how the engine runs in the browser: Pyodide (the real package; blocked by D-04 because importing the data-quality layer loads numpy, pandas, scipy, scikit-learn, networkx, pydantic and jsonschema), a JavaScript port (a second implementation of every heuristic), or a localhost server (works, but is not browser-local). Nothing was built. See [PLAYGROUND_DESIGN.md](PLAYGROUND_DESIGN.md). Recommended: decide D-04 first.

## D-15 Contract result semantics (ACCEPTED as additive; default behaviour is OPEN)

The review asked for a tri-state so a contract with unapproved proposals cannot look fully checked. Implemented additively: `ValidationResult.status` (`invalid` / `valid` / `valid_with_unenforced_constraints`), `fully_enforced`, `unenforced_constraints`, and an opt-in `require_approved=True` / `--require-approved` that turns the condition into an error. `valid` and the CLI exit code are **unchanged by default**, because changing them would break existing callers. Open question for the maintainer: should `require_approved` become the default (a breaking change, best done with a deprecation period)?

## D-16 Regex execution guard (ACCEPTED, heuristic, not a proof)

Contract patterns reached the engine pre-compiled and skipped every pattern check. All checks are now one function (`quality/regex_safety.unsafe_regex_reason`) applied to string patterns, compiled patterns, contract loading and NL rules. It rejects nested quantifiers and repeated ambiguous alternation, decided from Python's own parse tree (so escapes and classes do not fool it) and verified against measured timings: `(a|a)+` takes 16.8 s at 26 repetitions and is rejected, while `(?:ORD|ORDER)+`, which Python factors into `ORD(?:|ER)`, is linear and accepted. It relies on the private `re._parser` module and falls back to "not flagged" if that changes. Python's `re` has no timeout, so this does not make untrusted patterns safe. A bounded-execution strategy (the `re2` bindings as an extra, or matching in a worker with a time budget) remains the real fix and needs a dependency decision.

## D-17 Noise floor in regex inference (ACCEPTED, thresholds are heuristics)

Extends D-13. `infer_regex(noise_floor=0.02)` sets aside formats under 2 % of the examples when one format covers at least 90 %, before merging, instead of letting them widen the dominant format (review item F-H1). Behaviour change: such inputs now return `partial` instead of `inferred`. Fingerprints deliberately pass `noise_floor=None` because they record every observed format. Measured: on 5 % random junk the floor only takes effect from about 400 training values (see the accuracy report). The 2 % / 90 % values are not tuned on real data and are parameters (`noise_floor`) but the 90 % dominance is a module constant.

## D-18 PatternValidator learns structure only by default (ACCEPTED)

`PatternValidator(learn=True, approve_by=...)` approves learned types, null behaviour and formats, and skips observed ranges, allowed sets and uniqueness unless `learn_ranges` / `learn_allowed` are set. Reason (measured): enforcing learned min/max bounds made every fold of a 3-fold cross-validation fail. Learning requires a named approver, recorded in the contract's approvals, so inference is still never enforced implicitly.
