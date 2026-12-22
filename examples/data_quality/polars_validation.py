"""Validate and profile a Polars DataFrame (needs `pip install polars`)."""

import sys

try:
    import polars as pl
except ImportError:
    print("Polars is not installed (pip install polars); skipping.")
    sys.exit(0)

import veripattern as vp

frame = pl.DataFrame({"id": ["A-1", "A-2", "bad"], "qty": [1, -5, 3]})
result = vp.validate(frame, rules={"id": {"pattern": r"A-[0-9]"}, "qty": {"min": 0}})
print(result.explanation)
print(vp.profile(frame).format())
