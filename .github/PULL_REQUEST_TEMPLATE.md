## Summary

## Checklist

- [ ] `ruff check src tests` and `bandit -r src -q` pass
- [ ] Tests added or updated (unit, edge cases, safety); `pytest` passes
- [ ] Existing public API / CLI behaviour unchanged, or the change is described and approved
- [ ] Inferred output is never enforced without explicit approval
- [ ] Docs updated; claims are backed by a test or a reproducible measurement
- [ ] `python scripts/generate_capability_matrix.py` run if CLI commands or tests changed
- [ ] `CHANGELOG.md` updated
