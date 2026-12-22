"""F16: synthetic data from discovered patterns, with a copy check. This is not a privacy guarantee."""

import random

import veripattern as vp

rng = random.Random(0)
original = {
    "customer_id": [f"CUS-{i:06d}" for i in range(500)],
    "email": [f"user{rng.randint(0, 99999)}@example.com" for _ in range(500)],
    "age": [rng.randint(18, 90) for _ in range(500)],
    "plan": [rng.choice(["free", "pro"]) for _ in range(500)],
}

profile = vp.discover(original)
synthetic = profile.generate(rows=1000, seed=42, reference=original)  # deterministic for a given seed

print(synthetic.report.format())
print()
print("first record:", synthetic.records()[0])
print("same seed, same data:", profile.generate(rows=1000, seed=42, reference=original).to_dict() == synthetic.to_dict())
print("ids are new:", not set(synthetic.columns["customer_id"]) & set(original["customer_id"]))
