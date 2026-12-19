# External Challenge Contributions

Submit new reproducible leakage or hard-benign scenarios as pure JSON manifests following [`template.json`](template.json).

Validate locally before opening a pull request:

```python
from veripattern.benchmarks.research_programme import validate_challenge_submission

ok, errors = validate_challenge_submission("benchmarks/external_challenges/my_case.json")
assert ok, errors
```

Rules:
- Pure JSON only — executable code (`eval`, `exec`, `subprocess`, `pickle`) is rejected automatically.
- Include an explicit integer `seed`, `license`, `author`, `split_protocol`, `is_leaky` ground-truth flag, and `expected_taxonomy_ids` (`L1`–`L8`).
- Clean / hard-benign false-positive tests (e.g. legitimate domain shifts or high causal correlations) are encouraged alongside subtle leakage traps.
