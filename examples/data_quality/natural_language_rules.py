"""Natural-language rules -> structured, reviewable rules -> approval -> deterministic validation."""

import veripattern as vp

rules = vp.from_text(
    """
    Customer IDs must start with CUS-
    followed by six digits.

    Age must be between 18 and 100.

    Email cannot be empty.

    Order amount must be positive.
    """
)
rules.preview()

print("\nApproving the confident statements:")
needs_review = rules.approve_all(by="example-reviewer")
print("still need individual review:", needs_review)

data = [
    {"customer_id": "CUS-000001", "age": 30, "email": "a@example.com", "order_amount": 10.0},
    {"customer_id": "CUS-1", "age": 17, "email": "", "order_amount": 0},
]
print(rules.validate(data).explanation)
