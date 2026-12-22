"""Detect structural and statistical drift between a baseline and new data."""

from pathlib import Path

import veripattern as vp

data = Path(__file__).parent / "data"
baseline = vp.learn(data / "customers.csv")
report = baseline.compare(data / "customers_new.csv")
report.show()

# Declare changes as acceptable; they stay listed but no longer count towards `drifted` / `max_severity`:
accepted = baseline.compare(data / "customers_new.csv", accept=["customer_id:*", "age:*", "amount:*"])
print("\naccepted findings:", sum(f.accepted for f in accepted.findings), "of", len(accepted.findings))
print("remaining max severity:", accepted.max_severity.value)
