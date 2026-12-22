"""Basic validation of a scalar, a list and a dataset with stable issue codes."""

import veripattern as vp

result = vp.validate("CUS-000123", pattern=r"^CUS-[0-9]{6}$")
print(result.valid, "-", result.explanation)

bad = vp.validate("CUS-12", pattern=r"^CUS-[0-9]{6}$")
print(bad.valid, "-", bad.explanation)
print([issue.code for issue in bad.issues])

rows = [
    {"id": "CUS-000001", "age": 34, "email": "a@example.com"},
    {"id": "CUS-0002", "age": 17, "email": None},
    {"id": "CUS-000003", "age": 200, "email": "oops"},
]
report = vp.validate(
    rows,
    rules={
        "id": {"pattern": r"CUS-[0-9]{6}", "unique": True},
        "age": {"type": "int", "min": 18, "max": 100, "nullable": False},
        "email": {"semantic_type": "email", "nullable": False},
    },
)
report.show()
print(report.summary["invalid_records"], "invalid records,", report.summary["issue_occurrences"], "issue occurrences")
