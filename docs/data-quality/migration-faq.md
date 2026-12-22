# Migration and FAQ

## Does this change existing behaviour?

No. Every public name, CLI command and output format that existed in 0.12 is unchanged ([API compatibility](../development/API_COMPATIBILITY.md)). New API names are lazily exported from `veripattern`; new commands live at new names, and `dq validate|discover|profile|compare` avoid clashing with the legacy commands of the same names (decision D-03). `import veripattern` cost is unchanged.

## FAQ

**Is VeriPattern a Great Expectations / Pandera replacement?** Not in general. It overlaps on validation rules but lacks their ecosystems (stores, orchestration integrations, Spark/SQL execution). Its distinct parts are the semantic pattern registry, evidence-based regex inference, privacy-preserving fingerprints with drift, reviewable inferred-vs-approved contracts, and the existing leakage auditor. See the [feature comparison](../research/feature-comparison.md).

**Where do the legacy `validate` / `profile` still work?** Exactly as before: `veripattern validate ...`. The data-quality versions are `veripattern dq validate ...`.

**Can I use my existing regexes?** Yes: `validate(data, rules={"col": {"pattern": r"..."}})`, or register them: `vp.register_pattern(SemanticPattern(...))`. Patterns are full-match.

**Why was my pattern rejected?** Patterns with nested quantifiers or longer than 2,000 characters are refused (ReDoS protection).

**Why does inference not return a regex?** It declines when evidence is insufficient (too few examples) or when the values have no shared format (`reason="unstructured"`). Text with a consistent shape can still yield an expression; see the [accuracy report](../benchmarks/pattern-inference-accuracy.md). See [discovery](discovery.md).

**Are inferred rules enforced?** Never until approved (contracts, NL rules, repairs).

**Which Python versions?** Package metadata supports 3.11+ (as in 0.12); local verification of the new layer was on 3.14 only.

**Where is the benchmark/accuracy evidence?** [performance](../performance.md) and [pattern inference accuracy](../benchmarks/pattern-inference-accuracy.md): measured on synthetic data, on one machine.
