# F20 - Browser-local playground: design, blockers and options

**Status: not built. Needs a maintainer decision (D-14).** No placeholder UI or fake demo was added, because the requirement that matters ("data never leaves the user's machine") cannot be met by what exists today, and a page that only looks like it works would be misleading.

## What the feature has to do

Paste or upload examples, generate patterns, validate sample data, upload a CSV, generate a contract, download Python code, compare dataset formats, view reports, and do all of it **in the browser without uploading business data** (the commercial argument in the brief).

## Why it cannot simply be built now

"Browser-local" means the engine runs inside the page. There are two ways to do that, and both are blocked by something concrete:

| Option | What it needs | Blocker, measured or read from the code |
|---|---|---|
| **A. Pyodide (Python in WebAssembly)** running the real `veripattern` | A wheel Pyodide can install, and the dependencies Pyodide provides | Importing even the data-quality sub-packages loads **numpy, pandas, scipy, scikit-learn, networkx, pydantic and jsonschema** (checked with `sys.modules` after `import veripattern.quality, veripattern.inference, veripattern.contract`), because `veripattern/__init__.py` eagerly imports the audit and leakage stack (decision **D-04**). Natively that import takes about 11 s; in WebAssembly it would be slower and would download tens of megabytes before the first interaction. The review measured 362 MB of mandatory packages natively. |
| **B. JavaScript/TypeScript port** of the learning and validation core | A second implementation of the tokenizer, clustering, regex inference, rule engine and sampler | Two implementations of statistical heuristics would drift apart; every threshold (decline rule, noise floor, drift bands) would need parity tests. It is a multi-week project, not a slice, and the TypeScript SDK in `sdk/typescript` is an API client, not an engine. |
| **C. Local server** (`veripattern playground` serving a static page plus a localhost API) | A small web app | Data stays on the user's machine, but it is not "browser-local" and needs Python installed, so it does not serve the stated audience (people who cannot install or upload anything). It is feasible today. |

Option A is the only route to the stated goal without a rewrite, and it becomes realistic once the data-quality layer can be imported without the audit stack. That is exactly D-04 (lazy top-level imports, or a lean core distribution such as `veripattern-core`).

## Recommended path (needs approval)

1. Decide D-04. Make `import veripattern` lazy for `audit`/`leakage` (or split a lean distribution), behind a compatibility test.
2. Check that the lean layer imports with only the pure-Python standard library plus the optional numpy path. The review found F01-F03, F05, F09 and F11-F14 need only the standard library; SciPy is used for one chi-square tail probability in `monitoring/stats.py`.
3. Build a Pyodide prototype of **validate + infer_regex + contract infer + PatternLearner.explain + generate** (all pure Python once the imports are lean) and measure real load time and size in a browser. Drift and profiling can follow.
4. Only then build the UI. Acceptance test: with the browser's network panel open, uploading a CSV produces **zero** network requests after the initial page and Pyodide load.

## Things the UI must not do

* Present inferred rules as enforced: keep the inferred/approved split (the "Download contract" button exports a proposal unless the user approves).
* Claim privacy for generated data (F16 is not a privacy guarantee).
* Load contracts from untrusted URLs (the regex guard is a filter, not a proof; see the limitations page).

## Decision needed

**D-14 (OPEN):** Which of A, B or C do you want, and are you willing to do D-04 first? Until then F20 stays `NOT_STARTED` in the feature matrix. Nothing has been verified about a browser build; the only measured facts above are the import footprint.
