"""ML dataset readiness checks and train/test split comparison."""

import random

import veripattern as vp

rng = random.Random(0)
train = [{"id": f"a{i}", "x": rng.gauss(0, 1), "plan": rng.choice(["free", "pro"]), "churn": rng.choice([0, 1])} for i in range(300)]
test = [{"id": f"b{i}", "x": rng.gauss(0, 1), "plan": rng.choice(["free", "pro"]), "churn": rng.choice([0, 1])} for i in range(100)]
test[:10] = [dict(r) for r in train[:10]]  # planted overlap

report = vp.ml.check_dataset(train, target="churn", task="classification")
report.show()

splits = vp.ml.compare_splits(train, test, target="churn", id_columns=["id"])
splits.show()
print("ready:", splits.ready)
