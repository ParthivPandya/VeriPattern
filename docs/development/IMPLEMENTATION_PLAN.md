# Implementation plan

Derived from the master product-engineering brief. Status reflects the work performed in this session (nothing is pushed or released). Phases map to the commit-sized steps a maintainer can review separately.

| Phase | Scope | Status |
|---|---|---|
| 0 | Repository audit (structure, tests, tooling, CLI, packaging, docs, risks), baseline test run, competitor research | Done - [repository-audit](../research/repository-audit.md), [competitor-analysis](../research/competitor-analysis.md) |
| 1 | F01 validation engine, F02 semantic registry | Done |
| 2 | F03 pattern discovery, F05 regex inference, held-out evaluation framework | Done (synthetic evaluation only) |
| 3 | F06 adapters, F04 profiling, F10 CLI | Done |
| 4 | F11 fingerprints, F12 contracts, F07 drift | Done |
| 5 | F08 ML readiness, F09 LLM dataset validation | Done |
| 6 | F13 repair, F14 natural-language rules | Done |
| 7 | Docs, examples, benchmarks, packaging, README, release preparation | Done, except items listed in [PROGRESS](PROGRESS.md) under "Not done" |
| 8 | Hardening from verification (session 2): regex-inference robustness and scalability on fragmented columns (F05) | Done; further hardening items in [PROGRESS](PROGRESS.md) "Next implementation task" |
| 9 | Review follow-ups and new features (session 4): regex execution guard (F-M1), contract enforcement status (F-H2), noise handling (F-H1), F15 pattern learner, F17 dataset diff, F16 synthetic data, F18 scikit-learn step, F19 GitHub Action | Done and tested locally; F19 not run on a GitHub runner |
| 10 | F20 browser-local playground | **Blocked** on maintainer decision D-14 (and D-04); design in [PLAYGROUND_DESIGN](PLAYGROUND_DESIGN.md) |

## Principles applied

* Additive only: existing public API, CLI and output formats unchanged ([API_COMPATIBILITY](API_COMPATIBILITY.md)).
* Inferred is never approved: contracts, rules and repairs require explicit review.
* Honest claims: measurements are labelled synthetic where they are; no competitor was benchmarked; unverifiable statements are in [limitations](../data-quality/limitations.md).
* Decisions needing the maintainer are recorded in [DECISIONS](DECISIONS.md) rather than made silently.

## Test strategy

Each feature has its own test module (see [FEATURE_MATRIX](FEATURE_MATRIX.md)) with unit tests, edge cases (empty, missing, mixed types, Unicode, huge values), safety tests (no eval, redaction, HTML escaping, hostile regexes) and, where relevant, subprocess CLI tests and Hypothesis property tests. Examples are executed by `tests/test_examples.py`; README code is executed by `tests/test_readme_examples.py`.
