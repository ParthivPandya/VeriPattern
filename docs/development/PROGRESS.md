# Progress report

Session date: 2026-12-21. Baseline: `38d8f22` ("Release 0.12.0"). **Nothing was committed, pushed, tagged, versioned or published.** All changes are in the working tree for maintainer review.

## A. Understanding of the repository

VeriPattern 0.12.0 is a verification-first ML-leakage-audit and AutoML package, not a pattern-validation library ([repository audit](../research/repository-audit.md)). The brief's data-quality features were therefore built as an additive layer.

## B. Work completed

* F01-F14 implemented as new sub-packages (see [FEATURE_MATRIX](FEATURE_MATRIX.md)), the CLI commands in the [CLI guide](../data-quality/cli.md), lazy top-level exports and new optional extras.
* Research (5 documents), development records (architecture, decisions D-01..D-12, API compatibility, plan, matrix, this report), 18 data-quality guide pages, performance and inference-accuracy reports, 14 runnable examples, benchmark runner, README section, CHANGELOG "Unreleased", ROADMAP section, CONTRIBUTING section, issue/PR templates, CI extras.

## C. Verification performed

| Check | Result |
|---|---|
| Baseline test suite before changes | 176 collected: 173 passed, 3 skipped (Postgres, S3, mlflow), 0 failed |
| Final full suite (Windows, Python 3.14.3) | 561 collected: **558 passed, 3 skipped** (Postgres, S3 and mlflow unavailable), 0 failed; 17 min. That is 385 more tests than the 176 baseline. |
| `ruff check src tests` | clean |
| `bandit -r src -q` | exit code 0 (seeded, non-cryptographic `random` uses annotated with `# nosec B311`) |
| `mkdocs build --strict` | passes (to a temporary directory) |
| Benchmarks | measured once on one machine ([performance](../performance.md)) |
| Inference accuracy | synthetic only ([report](../benchmarks/pattern-inference-accuracy.md)) |
| Packaging | `pip wheel . --no-deps` builds `veripattern-0.12.0-py3-none-any.whl` containing every new sub-package and the unchanged `veripattern`/`upi` entry points; installed into a venv (with system site packages for dependencies, not a fully clean environment), `import veripattern`, `infer_regex` and `veripattern patterns list` worked. Clean-room install from PyPI-style resolution was not done. |

## D. Not verified

* Python 3.11-3.13, Linux and macOS (CI matrix exists but was not run).
* mypy / pyright on the new modules; line-coverage measurement.
* Accuracy on real data; any comparison with competing frameworks; 10M-row behaviour.
* External security review; the optional AI interpreter against a real model (stubs only).

## E. Known problems found and left as is

* `import veripattern` takes ~11 s and `veripattern --help` ~15 s (pre-existing eager imports; D-04).
* Throughput is 10-50x below native pandas/`re` for simple checks; `discover` and `fingerprint` are the slowest features (~1-2k rows/s).
* Regex inference: noise in training data still becomes extra alternatives. (The overfit-on-random-strings and UUID problems were fixed in session 2, see below.)
* Pandera / Pydantic / Open Data Contract Standard conversion not implemented.

## F. Decisions needing the maintainer

D-01 positioning (data quality as headline vs second capability) · D-03 CLI naming (`dq` namespace vs promoting to top level) · D-04 import weight · D-07 interoperability scope · D-11 version number (suggested 0.13.0) · D-12 Python-version verification · D-13 regex-inference decline thresholds (new). Details in [DECISIONS](DECISIONS.md).

## G. Exact continuation plan

1. Review the working tree and decisions; run CI on 3.11-3.14 and fix anything platform-specific.
2. Decide D-04 and implement lazy top-level imports behind a compatibility test (largest usability gain).
3. Vectorise hot paths (pattern full-match on pandas/Arrow, fingerprint stats; tokenisation in inference/discovery) and re-run `benchmarks/data_quality/run.py` (add a fragmented-identifier column such as UUIDs to it).
4. Build an evaluation set from public real-world data; drop low-support noise alternatives when one format dominates.
5. Benchmark against Great Expectations / Pandera / Pydantic on equal workloads before making any comparative claim.
6. Implement Pandera/Pydantic/ODCS interoperability if wanted (D-07).
7. When satisfied: bump versions together (see the CHANGELOG release notes), tag, publish via the existing OIDC workflow.

---

# Session 2: regex inference robustness (F05)

Selected because it was the highest-priority gap that needed no maintainer decision: item 4 of the plan above, a documented correctness weakness in a flagship feature. Investigating it exposed a larger, pre-existing scalability defect.

## Findings (verified in code and by measurement, not taken from the docs)

1. `infer_regex` returned 4-5 overfitted alternatives for random alphanumeric strings (76-89 % held-out recall depending on sample), 5 alternatives for random UUIDs (an all-digit hex group and a mixed group were counted as different formats) and a partial expression for free text.
2. **Scalability defect (pre-existing, not in the docs):** `_merge_optional` was cubic-ish in the number of distinct formats. Measured: 800 UUIDs 1.5 s, 1,600 UUIDs 16 s, 10,000 UUIDs not finished after 5 minutes. The 1M-row benchmark missed it because its id column had one format. Any fragmented identifier column (UUIDs, tokens) through `infer_regex`, `discover` or `veripattern scan` would have hung.
3. Cluster statistics alone (number of formats, top share) do not separate random strings from legitimate multi-format data such as phone numbers, so a "too many formats" decline rule would have been wrong; the rule uses explained share instead.

## Completed

* Alphanumeric unification (`_unify_alnum`, gated by `_has_interleaving` and `_literal_free`), decline rule (`_decline_unstructured`, `reason="unstructured"`), bounded optional-block merging (`_MERGE_LIMIT = 64`). Decision D-13.
* New public field `InferredRegex.reason` (also in `to_dict()`); no existing field removed or changed in meaning.
* Evaluation framework: `random_unstructured` split into `random_alnum_codes` (class-only) and `free_text_sentences` (unstructured); `uuid_lowercase` added; 19 datasets. The `expectation` value `class_only` is new.
* Tests: 8 new in `tests/test_inference.py`, 1 in `tests/test_cli_quality.py`; one assertion that had encoded the old weakness was replaced; `examples/data_quality/regex_inference.py` and its fragment checks extended.
* Docs: accuracy report rewritten from regenerated results (57 rows; every non-timing field verified identical after the final code change), performance report extended, discovery guide, limitations, troubleshooting, FAQ, API index, roadmap, feature matrix, decisions, changelog.

## Verification

| Check | Result |
|---|---|
| Full suite (Windows, Python 3.14.3) | 570 collected: **567 passed, 3 skipped** (Postgres, S3, mlflow unavailable), 0 failed; 10 min. Session 1 ended at 558 passed, so 9 tests were added. |
| Data-quality modules, run separately before the last two edits | 339 passed |
| `ruff check src tests` | clean |
| `bandit -r src -q` | exit 0 |
| `mkdocs build --strict` | passes |
| Accuracy tables | regenerated after the final code change; every non-timing field identical to the pre-change run |
| Not re-run | the 1M-row benchmark (`benchmarks/data_quality/run.py`, about 1.5 h); Python 3.11-3.13; Linux/macOS |

## Measured (details in [performance](../performance.md) and the [accuracy report](../benchmarks/pattern-inference-accuracy.md))

* Held-out recall / precision on 17 structured synthetic datasets: 100 % / 100 % at conservative and balanced (broad: 100 % / 93.0 %, FPR 13.3 %). Random codes: single class expression, 100 % held-out recall. Free text: declined on all seeds and levels.
* Random UUID column: 1,600 values 16.7 s -> 0.64 s; 10,000 values 2.4 s; 100,000 values 24 s (linear, about 4k values/s). Phone column (6 formats) at 100k rows: 4.1 s with the interleaving gate versus 7.4 s without.

## Remaining issues

* Noise in training data still becomes extra alternatives (`noisy_training`).
* The 50 % / 75 % decline thresholds are heuristics from synthetic data and are not user-configurable yet.
* The merged alphanumeric class is not narrowed to hexadecimal.
* Still pure Python: about 4k values/s on fragmented columns; no real-world evaluation corpus.
* All earlier items in sections D and E, including D-04 (import time of about 11 s), still apply. The 1M-row benchmark was not re-run in this session.

## Next implementation task

Vectorise or cache the tokenisation and clustering used by `infer_regex`/`discover` (they dominate the slowest features: `discover` about 1.1k rows/s, `fingerprint` about 1.9k rows/s), add a fragmented-identifier column to `benchmarks/data_quality/run.py`, and re-measure. Independent of that, D-04 (lazy top-level imports) needs a maintainer decision.

---

# Session 3: README and positioning (D-01)

Context found on resuming: 0.13.0 had been released and merged by the maintainer, and an [independent review](../reviews/INDEPENDENT_REVIEW.md) (which recommended against calling the layer production-ready) had been added. README, `docs/index.md`, the `pyproject.toml` description and the MkDocs description were rewritten to lead with data quality (F01-F14 table with Python and CLI entry points, verified 60-second tour, CLI examples, honest comparison, known limits taken from the review); the ML-leakage/AutoML content is kept as Part 2. D-01 recorded as decided. Verified: README Python blocks execute (`tests/test_readme_examples.py`), all README links and anchors resolve, `mkdocs build --strict` passes, packaging/capability/example tests pass (21). Full suite not re-run (no code changes). Not changed in that session: PyPI classifiers/keywords (done in session 4), the GitHub repository description.

---

# Session 4: review follow-ups and F15-F20

Scope requested: finish the open "compatibility and remaining items" (the independent review's open findings and the unchanged PyPI metadata) and add features F15-F20. Work was done in priority order as separate, tested slices. Every claim below was verified by running code; where something could not be verified it says so.

## Status of the review's open items

| Item | Status | Evidence |
|---|---|---|
| F-M1 regex execution bound | **Mitigated, not solved.** Parse-tree guard for repeated ambiguous alternation, applied everywhere (D-16). A deeper gap was found: contract patterns reached the engine pre-compiled and skipped *all* checks, including the old nested-quantifier one | `tests/test_regex_safety.py` (30 cases); timings behind the rules measured (`(a\|a)+` 16.8 s at n=26) |
| F-H2 contract `valid=True` with unenforced constraints | **Mitigated additively** (D-15): `status`, `fully_enforced`, `require_approved` / `--require-approved`. Default behaviour unchanged, maintainer decision open | `tests/test_review_followups.py` |
| F-H1 noise widens the dominant format | **Mostly fixed** (D-17): `noise_floor`. Effective from about 400 examples at 5 % junk; an extreme value inside the dominant structure still widens a range | `tests/test_inference_noise.py`; table in the accuracy report |
| PyPI classifiers / keywords | **Done** in `pyproject.toml` (keywords, two Trove classifiers) | `test_packaging_extras`, `test_readme_examples` pass |
| GitHub repository description | **Not changed**: a remote-settings change that needs your action (`gh repo edit ParthivPandya/VeriPattern --description "..."`) | - |
| F-R1 CI matrix (3.11-3.14, Linux/macOS/Windows), F-H3 / D-04 import weight, F-M2..F-M8, low items | **Not addressed** in this session | still open |

## Features

| ID | Result |
|---|---|
| F15 | Implemented (`PatternLearner`). The explanation matches the requested format. `partial_fit` is **not** a true online algorithm (stated in code, docs and tests). The research directions (grammar induction, MDL, probabilistic generalisation) are **not** implemented |
| F16 | Implemented (`DiscoveryProfile.generate`). Not a privacy guarantee; structure-faithful only; copy check against a supplied reference. A 66 s-for-10k-rows defect was found by measuring and fixed |
| F17 | Implemented (`vp.diff`, `veripattern diff`) |
| F18 | Implemented (`PatternValidator`). A design flaw was found by running it: learned min/max bounds made every fold of a 3-fold cross-validation fail, so ranges, allowed sets and uniqueness are opt-in (D-18) |
| F19 | Implemented as an in-repo composite action; the script is executed in tests against recording stubs (7 tests, real bash). **Not run on a GitHub-hosted runner**; `require-approved` and the diff step need a release newer than 0.13.0 |
| F20 | **Not built.** Genuine blocker: running the engine in a browser needs a maintainer decision (D-14) and depends on D-04. Design and measured facts in [PLAYGROUND_DESIGN](PLAYGROUND_DESIGN.md) |

## Verification

| Check | Result |
|---|---|
| Full suite (Windows, Python 3.14.3) | 706 collected: **703 passed, 3 skipped** (Postgres, S3, mlflow unavailable), 0 failed; 17 min. The independent review reported 594 passed, so about 109 tests were added in this session |
| `ruff check src tests examples` | clean |
| `bandit -r src -q` | exit 0 (seeded sampling annotated `# nosec B311`) |
| `mkdocs build --strict` | passes |
| README | Python blocks execute; links and anchors resolve (checked after the final edit) |
| Accuracy tables | regenerated after the noise-floor change; no non-timing row changed at the standard 50-example size (a one-in-fifty example is exactly 2 %, not under the floor) |
| Not run | the 1M-row benchmark; Python 3.11-3.13; Linux/macOS; the GitHub Action on a hosted runner; mypy/pyright |

## Defects found by measuring or running (and fixed)

1. Contract regexes bypassed every pattern check (security).
2. My first regex guard flagged the built-in `semantic_version` pattern (false positive) and missed `(a|a)+`; both found by tests and timing, then corrected against measured behaviour.
3. Generation took 66 s for 10k rows (re-parsing per value), then 51 s for 100k rows (retry storm on exhausted unique columns): now 1.1 s and 5.7-11 s.
4. `PatternValidator` with learned ranges broke cross-validation (see F18).
5. The first dataset-diff version reported one edit twice (type and pattern); `str` paths were treated as iterables of characters; key errors named the wrong side.
6. The existing fingerprint test caught that set-aside noise would silently change fingerprint semantics; fingerprints now opt out.

## Remaining issues

* Everything marked "not addressed" in the review table, notably the CI matrix (release-blocking per the review) and D-04.
* The regex guard is a filter, not a proof; a bounded-execution strategy needs a dependency decision.
* `valid` semantics default (D-15) and the 2 % / 90 % and 50 % / 75 % thresholds are heuristics awaiting real-data evaluation.
* The GitHub Action is unverified on a runner; F20 is blocked.

## Next implementation task

Run the CI matrix on 3.11-3.14 and three operating systems (release-blocking, and the only way to verify F19), then decide D-04 (which also unblocks F20). If CI is unavailable to the agent, the next code task is a bounded regex execution strategy (D-16) once you approve a dependency.
