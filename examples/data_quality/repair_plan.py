"""Suggest repairs (dry run), approve some explicitly, and inspect the audit log. The input is never modified."""

from pathlib import Path

import veripattern as vp
from veripattern.quality import load_table

frame = load_table(Path(__file__).parent / "data" / "customers_messy.csv")
plan = vp.suggest_repairs(frame)
plan.show()

cleaned = plan.apply(approved=["trim_whitespace", "normalize_category_case:country", "convert_numeric_strings:age"], by="example-reviewer")
print("\naudit log:")
for entry in plan.audit_log:
    print(f"  {entry.sequence}. {entry.operation} on {entry.column}: {entry.rows_changed} value(s)")
print("rows before/after:", frame.n_rows, cleaned.n_rows, "(nothing was discarded)")
print("first age value type after repair:", type(cleaned.column("age")[0]).__name__)
