# Technical differentiation (candidates, with caveats)

**Research date:** 2026-12-21. These are design properties this repository aims for. They are **not** claims that competitors lack them, and none is established as
unique. Each one lists how it is (or is not yet) evidenced.

1. **Explicit discovery-to-approval boundary.** Discovered patterns, inferred contract constraints, natural-language interpretations and repair suggestions are
   all *proposals*; only approved items are enforced or applied. Evidence: automated tests (`tests/test_contracts.py`, `tests/test_nl_rules.py`, `tests/test_repair.py`).
   Caveat: [TDDA](https://tdda.readthedocs.io/en/stable/cli.html) already discovers and verifies constraints; workflow-level comparison is pending.
2. **Deterministic, inspectable decisions.** Identical input and configuration give identical regexes, fingerprints and reports (no timestamps in fingerprints); results carry stable
   issue codes, counts that never double-count, and explanations. Evidence: determinism and order-independence tests. Caveat: [Rexpy](https://tdda.readthedocs.io/en/v3.0.01/rexpy-api.html)
   exposes a seed and coverage statistics; end-to-end determinism under all inputs is not proven.
3. **Privacy-preserving structural fingerprints.** A fingerprint summarises schema, types, formats and numeric sketches without raw records, with explicit privacy levels and
   rare-value suppression. Evidence: tests assert that raw values do not appear in serialised fingerprints. Caveat: [whylogs](https://whylabs.github.io/whylogs/index.html) also produces
   mergeable profiles; sketch accuracy of VeriPattern's 5%-quantile grid is limited (approximate PSI/KS, documented).
4. **Local-first, lightweight core with optional adapters.** Validation, discovery, contracts and CLI need no cloud credentials; DataFrame libraries are only used when the caller passes
   them. Caveat: the package still depends on pandas/NumPy/SciPy/scikit-learn because of the pre-existing ML-audit features, and importing `veripattern` is not lightweight (see `docs/performance.md`);
   [OpenRefine](https://openrefine.org/) and [Data Contract CLI](https://cli.datacontract.com/testing/local) are also local.
5. **Reviewable repair rather than silent mutation.** Dry-run by default, per-operation classification (reversible, lossy, needs business knowledge, manual review), audit log and revert.
   Caveat: [OpenRefine](https://openrefine.org/docs/manual/cellediting) offers previews and reversible editing; repair correctness has only been tested on synthetic cases.

## Unverified

* Real-world accuracy of pattern/contract inference beyond the synthetic evaluation set.
* Performance relative to any named tool.
* Whether any combination above is unique, and market demand.
