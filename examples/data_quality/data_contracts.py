"""Infer a contract proposal, approve it, save it and validate new data."""

import tempfile
from pathlib import Path

import veripattern as vp

data = Path(__file__).parent / "data"
contract = vp.contract.infer(data / "customers.csv", dataset="customers")
print(contract.summary())

print("\nBefore approval nothing is enforced:")
print(contract.validate(data / "customers_new.csv").explanation)

contract.approve("customer_id", ["type", "pattern"], by="example-reviewer")
contract.approve("age", ["type", "min", "max"], by="example-reviewer", reason="business limits reviewed")
contract.approve("email", ["semantic_type"], by="example-reviewer")

result = contract.validate(data / "customers_new.csv")
print("\nAfter approving some constraints:")
print(result.explanation)
print(result.summary["issues_by_code"])

target = Path(tempfile.mkdtemp()) / "customers.json"
contract.save(target)  # use .yaml/.yml for YAML (reading YAML needs `pip install pyyaml`)
print("\nreloaded equal:", vp.contract.load(target).to_dict() == contract.to_dict())
schema, notes = contract.to_json_schema()
print("JSON Schema properties:", list(schema["properties"]))
print("translation notes:", notes[:2])
