"""F18: stop a scikit-learn pipeline when the incoming data no longer has the structure it was trained on."""

import random

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from veripattern.integrations import PatternValidationError, PatternValidator

rng = random.Random(0)


def batch(n, prefix="CUS-"):
    return pd.DataFrame({"customer_id": [f"{prefix}{i:06d}" for i in range(n)], "age": [rng.randint(20, 70) for _ in range(n)],
                         "score": [round(rng.random(), 3) for _ in range(n)]})  # fmt: skip


train = batch(300)
y = (train["score"] > 0.5).astype(int)
pipeline = Pipeline([
    ("validation", PatternValidator(learn=True, approve_by="ml-pipeline")),  # learned, then approved by a named party (audited)
    ("features", FunctionTransformer(lambda d: d[["age", "score"]])),
    ("model", LogisticRegression()),
])
pipeline.fit(train, y)
print("clean batch scored:", pipeline.predict(batch(5)).tolist())

try:
    pipeline.predict(batch(5, prefix="CUSTOMER-"))  # the upstream id format changed
except PatternValidationError as error:
    print("blocked before the model:", error.result.explanation.split(". First")[0])

validator = pipeline.named_steps["validation"]
print("approvals:", validator.contract_.approvals[0]["approved_by"], "| batches seen:", validator.n_batches_, "| violating:", validator.n_violating_batches_)
