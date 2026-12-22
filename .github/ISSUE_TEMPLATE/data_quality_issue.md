---
name: Data-quality issue
about: Wrong result, false positive/negative or crash in validation, inference, fingerprints, drift, contracts, repair or the ml/llm checks
title: "[DQ]: "
labels: bug, data-quality
---

## What happened
What you ran, what you expected, what you got. For wrong inferred patterns, say whether the data was noisy, small, or unstructured.

## Minimal reproducible example
Use synthetic or anonymised values only; do not paste personal or confidential data.

```python
import veripattern as vp
# ...
```

## Output
Include the exit code and the JSON/text output (values are redacted by default; leave them redacted).

## Environment
- OS:
- Python version:
- `veripattern` version (`python -c "import veripattern; print(veripattern.__version__)"`):
- Optional packages (pandas / polars / pyarrow / PyYAML):
