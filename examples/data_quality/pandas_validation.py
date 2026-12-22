"""Validate a pandas DataFrame; the result matches validating the same records as dicts."""

from pathlib import Path

import pandas as pd

import veripattern as vp

frame = pd.read_csv(Path(__file__).parent / "data" / "customers_new.csv")
rules = {
    "customer_id": {"pattern": r"CUS-[0-9]{6}", "unique": True},
    "age": {"type": "int", "min": 18, "max": 100},
    "email": {"semantic_type": "email"},
    "country": {"allowed": ["US", "IN", "DE", "BR"]},
}
result = vp.validate(frame, rules=rules)
print(result.explanation)
print(result.summary["issues_by_code"])
same = vp.validate(frame.to_dict("records"), rules=rules)
print("identical to records result:", same.summary == result.summary)
