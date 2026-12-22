"""F18 - PatternValidator, the scikit-learn pipeline step."""

from __future__ import annotations

import random
import warnings

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
sk_pipeline = pytest.importorskip("sklearn.pipeline")
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import FunctionTransformer

from veripattern.integrations import PatternValidationError, PatternValidator


def _frame(n: int = 200, seed: int = 0, prefix: str = "CUS-") -> pd.DataFrame:
    rng = random.Random(seed)
    return pd.DataFrame({
        "customer_id": [f"{prefix}{i:06d}" for i in range(n)],
        "age": [rng.randint(20, 70) for _ in range(n)],
        "score": [round(rng.uniform(0, 1), 3) for _ in range(n)],
    })  # fmt: skip


def test_the_requested_pipeline_example_runs_and_a_bad_batch_is_stopped_before_the_model():
    train = _frame()
    y = (train["score"] > 0.5).astype(int)
    pipeline = sk_pipeline.Pipeline([
        ("validation", PatternValidator(learn=True, approve_by="ml-pipeline")),
        ("select", FunctionTransformer(lambda d: d[["age", "score"]])),
        ("model", LogisticRegression()),
    ])  # fmt: skip
    pipeline.fit(train, y)
    assert pipeline.predict(_frame(50, seed=1)).shape == (50,)
    broken = _frame(50, seed=2, prefix="CUSTOMER-")  # the upstream id format changed
    with pytest.raises(PatternValidationError, match="violates the approved expectations") as info:
        pipeline.predict(broken)
    assert not info.value.result.valid and "customer_id" in {i.column for i in info.value.result.issues}


def test_learned_expectations_are_approved_explicitly_and_audited():
    validator = PatternValidator(learn=True, approve_by="alice").fit(_frame())
    contract = validator.contract_
    assert contract.pending() == [] and contract.approvals and contract.approvals[0]["approved_by"] == "alice"
    assert "PatternValidator.fit" in str(contract.approvals)
    assert validator.n_features_in_ == 3 and validator.feature_names_in_ == ["customer_id", "age", "score"]


def test_learn_needs_a_named_approver_and_one_source_of_expectations():
    with pytest.raises(ConfigurationError, match="approve_by"):
        PatternValidator(learn=True).fit(_frame())
    with pytest.raises(ConfigurationError, match="needs expectations"):
        PatternValidator().fit(_frame())
    with pytest.raises(ConfigurationError, match="not both"):
        PatternValidator(contract=vp.contract.infer(_frame()), learn=True, approve_by="x").fit(_frame())
    with pytest.raises(ConfigurationError, match="on_violation"):
        PatternValidator(learn=True, approve_by="x", on_violation="explode").fit(_frame())
    with pytest.raises(ConfigurationError, match="max_invalid_share"):
        PatternValidator(learn=True, approve_by="x", max_invalid_share=1.5).fit(_frame())


def test_a_supplied_contract_must_be_approved_and_is_not_mutated():
    proposal = vp.contract.infer(_frame())
    with pytest.raises(ConfigurationError, match="unapproved"):
        PatternValidator(contract=proposal).fit(_frame())
    PatternValidator(contract=proposal, require_approved=False).fit(_frame())  # explicit opt-out
    assert proposal.pending()  # the caller's contract was copied, not changed
    proposal.approve_all(by="owner")
    validator = PatternValidator(contract=proposal).fit(_frame())
    assert validator.transform(_frame(30, seed=5)) is not None and validator.contract_ is not proposal


def test_transform_returns_the_input_unchanged_and_never_learns_from_it():
    validator = PatternValidator(learn=True, approve_by="t").fit(_frame())
    batch = _frame(40, seed=3)
    snapshot = batch.copy()
    assert validator.transform(batch) is batch and batch.equals(snapshot)
    before = validator.contract_.to_json()
    validator.transform(_frame(40, seed=4))
    assert validator.contract_.to_json() == before and validator.n_batches_ == 2 and validator.n_violating_batches_ == 0


def test_warn_and_ignore_modes_and_the_tolerated_share():
    train = _frame()
    bad = _frame(100, seed=6)
    bad.loc[:4, "customer_id"] = "oops"  # 5 % of the rows
    warn = PatternValidator(learn=True, approve_by="t", on_violation="warn").fit(train)
    with pytest.warns(UserWarning, match="violates"):
        warn.transform(bad)
    assert warn.last_result_.invalid_records == 5 and warn.n_violating_batches_ == 1
    ignore = PatternValidator(learn=True, approve_by="t", on_violation="ignore").fit(train)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ignore.transform(bad)  # no warning, no exception ...
    assert ignore.last_result_.invalid_records == 5  # ... but the result is still available for monitoring
    tolerant = PatternValidator(learn=True, approve_by="t", max_invalid_share=0.10).fit(train)
    tolerant.transform(bad)  # 5 % <= 10 %
    with pytest.raises(PatternValidationError):
        PatternValidator(learn=True, approve_by="t", max_invalid_share=0.01).fit(train).transform(bad)


def test_missing_column_always_violates_even_with_a_tolerance():
    validator = PatternValidator(learn=True, approve_by="t", max_invalid_share=0.5).fit(_frame())
    with pytest.raises(PatternValidationError):
        validator.transform(_frame(20, seed=7).drop(columns=["age"]))


def test_numpy_arrays_records_and_dicts_are_accepted():
    arr = np.array([[i, i * 2.0] for i in range(80)])
    validator = PatternValidator(learn=True, approve_by="t").fit(arr)
    assert validator.feature_names_in_ == ["feature_0", "feature_1"]
    validator.transform(arr[:10])
    validator.transform(np.array([[10_000.0, 5.0]]))  # outside the training range: not enforced by default
    ranged = PatternValidator(learn=True, approve_by="t", learn_ranges=True).fit(arr)
    with pytest.raises(PatternValidationError):
        ranged.transform(np.array([[10_000.0, 5.0]]))  # opt in, and the observed range is enforced
    records = [{"a": f"X-{i:03d}", "b": i} for i in range(60)]
    PatternValidator(learn=True, approve_by="t").fit(records).transform(records[:5])
    cols = {"a": [f"X-{i:03d}" for i in range(60)], "b": list(range(60))}
    PatternValidator(learn=True, approve_by="t").fit(cols).transform({"a": ["X-001"], "b": [3]})


def test_unfitted_and_sklearn_compatibility():
    with pytest.raises(ConfigurationError, match="not fitted"):
        PatternValidator(learn=True, approve_by="t").transform(_frame())
    validator = PatternValidator(learn=True, approve_by="t", max_invalid_share=0.2)
    twin = clone(validator)
    assert twin.get_params()["max_invalid_share"] == 0.2 and twin.get_params()["approve_by"] == "t"
    fitted = validator.fit(_frame())
    assert list(fitted.get_feature_names_out()) == ["customer_id", "age", "score"] and list(fitted.get_feature_names_out(["a"])) == ["a"]
    train = _frame(120)
    X = train[["age", "score"]]
    y = (train["score"] > 0.5).astype(int)
    pipe = sk_pipeline.Pipeline([("v", PatternValidator(learn=True, approve_by="cv")), ("m", LogisticRegression())])
    scores = cross_val_score(pipe, X, y, cv=3, error_score="raise")  # held-out folds contain values outside each training fold's range
    assert scores.shape == (3,) and np.isfinite(scores).all()
    ranged = sk_pipeline.Pipeline([("v", PatternValidator(learn=True, approve_by="cv", learn_ranges=True)), ("m", LogisticRegression())])
    with pytest.raises(PatternValidationError):  # the opt-in learned bounds reject legitimate held-out values: the reason they are off by default
        cross_val_score(ranged, X, y, cv=3, error_score="raise")


def test_default_learning_skips_ranges_allowed_sets_and_uniqueness_but_keeps_structure():
    rng = random.Random(1)
    train = pd.DataFrame({"id": [f"CUS-{i:06d}" for i in range(120)], "age": [rng.randint(20, 40) for _ in range(120)],
                          "plan": [rng.choice(["free", "pro", "team", "business", "starter", "legacy"]) for _ in range(120)]})  # fmt: skip
    default = PatternValidator(learn=True, approve_by="t").fit(train).contract_
    approved_keys = {(c, k) for c, col in default.columns.items() for k in col.constraints}
    assert ("id", "pattern") in approved_keys and ("age", "type") in approved_keys and ("id", "nullable") in approved_keys
    assert not {k for _, k in approved_keys} & {"min", "max", "allowed", "unique", "min_length", "max_length"}
    everything = PatternValidator(learn=True, approve_by="t", learn_ranges=True, learn_allowed=True).fit(train).contract_
    keys = {k for col in everything.columns.values() for k in col.constraints}
    assert {"min", "max", "allowed"} <= keys and "unique" not in keys
    novel = train.assign(plan="premium")  # a new category with the same shape (7 lowercase letters)
    PatternValidator(learn=True, approve_by="t").fit(train).transform(novel)
    with pytest.raises(PatternValidationError):
        PatternValidator(learn=True, approve_by="t", learn_allowed=True).fit(train).transform(novel)
