"""Automatic discovery of candidate patterns. Discovered patterns are proposals, never enforced rules."""

from pathlib import Path

import veripattern as vp

orders = ["ORD-2024-000123", "ORD-2023-000456", "ORDER-12345678", "ORD-2022-000999"] * 10 + ["???"]
profile = vp.discover(orders)
profile.show()

csv_path = Path(__file__).parent / "data" / "customers.csv"
if csv_path.exists():
    print()
    vp.discover(csv_path, columns=["customer_id", "email", "signup"]).show()
