"""F18 - scikit-learn integration: validate the data entering a pipeline against *approved* structural expectations.

.. code-block:: python

    from sklearn.pipeline import Pipeline
    from veripattern.integrations import PatternValidator

    pipeline = Pipeline([
        ("validation", PatternValidator(learn=True, approve_by="ml-pipeline")),
        ("preprocessing", preprocessing),
        ("model", model),
    ])

Two ways to get expectations:

* ``contract=`` - a reviewed and approved :class:`~veripattern.contract.Contract` (the recommended production route).
* ``learn=True, approve_by="<name>"`` - infer a contract from the training data given to ``fit`` and approve it on the named
  party's behalf. Inference alone never enforces anything in VeriPattern; this explicit, audited opt-in is what turns the
  learned structure into enforced expectations, and the approval is recorded in ``contract_.approvals``.

``transform`` validates every batch it sees and returns it unchanged; it never learns from it. What learned expectations mean:
the *structure* of the training data: types, null behaviour and formats (patterns and semantic types). Observed ranges
(``learn_ranges``), allowed category sets (``learn_allowed``) and uniqueness are **not** learned by default: they are properties
of a sample, not rules, and enforcing them rejects legitimate held-out data (this was measured: learned min/max bounds made
every fold of a 3-fold cross-validation fail). Enable them when you know the training data spans the full legitimate range.
One exception to know about: a segment that took only two or three distinct values in training is learned as exactly those
values by the pattern itself (see ``infer_regex``), so a new category in such a column is flagged even with ``learn_allowed=False``.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

from sklearn.base import BaseEstimator, TransformerMixin

from veripattern.contract.model import Contract
from veripattern.core.exceptions import ConfigurationError
from veripattern.quality.results import ValidationResult


class PatternValidationError(ValueError):
    """Raised by :class:`PatternValidator` when a batch violates the expectations; ``result`` holds the details."""

    def __init__(self, message: str, result: ValidationResult) -> None:
        super().__init__(message)
        self.result = result


def _to_columns(X: Any, names: list[str] | None) -> tuple[Any, list[str]]:
    """Return a column-oriented view of ``X`` and its column names (DataFrame, records, dict of columns or 2-D array)."""
    cols = getattr(X, "columns", None)
    if cols is not None:
        return X, [str(c) for c in cols]
    if isinstance(X, dict):
        return X, [str(k) for k in X]
    if isinstance(X, list) and X and isinstance(X[0], dict):
        keys: list[str] = []
        for record in X:
            keys.extend(k for k in record if k not in keys)
        return X, [str(k) for k in keys]
    import numpy as np

    arr = np.asarray(X, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ConfigurationError("PatternValidator expects a DataFrame, records, a dict of columns or a 2-D array.")
    column_names = names if names is not None and len(names) == arr.shape[1] else [f"feature_{i}" for i in range(arr.shape[1])]
    return {n: arr[:, i].tolist() for i, n in enumerate(column_names)}, column_names


class PatternValidator(BaseEstimator, TransformerMixin):
    """Pass-through transformer that validates each batch against approved expectations (see the module notes).

    Parameters
    ----------
    contract : Contract, optional
        Expectations to enforce. Must have no unapproved constraints unless ``require_approved=False``.
    learn : bool
        Learn expectations from the data given to ``fit``. Requires ``approve_by``.
    approve_by : str, optional
        Who or what approves the learned expectations (recorded in the contract's approvals).
    on_violation : {"raise", "warn", "ignore"}
        What ``transform`` does when a batch violates the expectations. ``last_result_`` is always set.
    max_invalid_share : float
        Share of records allowed to fail before the batch counts as violating (default 0: any error). Dataset-level errors
        such as a missing column always count.
    require_approved : bool
        Refuse a ``contract`` that still has unapproved (inferred) constraints.
    strict : bool
        Forbid type coercion and unexpected columns (see :func:`veripattern.validate`).
    learn_ranges, learn_allowed : bool
        Also learn observed numeric/length ranges, or allowed category sets, from the training data (off by default; see the module notes).
    """

    def __init__(self, contract: Contract | None = None, *, learn: bool = False, approve_by: str | None = None, on_violation: str = "raise",
                 max_invalid_share: float = 0.0, require_approved: bool = True, strict: bool = False, learn_ranges: bool = False,
                 learn_allowed: bool = False) -> None:  # fmt: skip
        self.contract = contract
        self.learn = learn
        self.approve_by = approve_by
        self.on_violation = on_violation
        self.max_invalid_share = max_invalid_share
        self.require_approved = require_approved
        self.strict = strict
        self.learn_ranges = learn_ranges
        self.learn_allowed = learn_allowed

    # estimator API ----------------------------------------------------------------------------------------------------------
    def _check_params(self) -> None:
        if self.on_violation not in {"raise", "warn", "ignore"}:
            raise ConfigurationError("on_violation must be 'raise', 'warn' or 'ignore'.")
        if not 0 <= self.max_invalid_share < 1:
            raise ConfigurationError("max_invalid_share must be in [0, 1).")
        if self.contract is not None and self.learn:
            raise ConfigurationError("Pass either contract= or learn=True, not both.")
        if self.contract is None and not self.learn:
            raise ConfigurationError("PatternValidator needs expectations: pass contract=<approved Contract>, or learn=True with approve_by='<name>'.")
        if self.learn and not self.approve_by:
            raise ConfigurationError("learn=True needs approve_by='<name>': learned expectations are only enforced once somebody approves them, and the approval is recorded.")

    def fit(self, X: Any, y: Any = None) -> PatternValidator:
        self._check_params()
        data, names = _to_columns(X, None)
        self.feature_names_in_ = names
        self.n_features_in_ = len(names)
        if self.learn:
            from veripattern.contract.infer import infer

            contract = infer(data, dataset="pipeline")
            skipped = {"unique"}  # uniqueness of a training sample says nothing about a later batch
            if not self.learn_ranges:
                skipped |= {"min", "max", "min_length", "max_length"}  # observed extremes are not business limits and break cross-validation
            if not self.learn_allowed:
                skipped |= {"allowed"}  # a category missing from the training sample is not an error
            for column, key, _value in contract.pending():
                if key in skipped:
                    contract.reject(column, key)
            contract.approve_all(by=str(self.approve_by), reason="structural expectations learned from the training data by PatternValidator.fit")
        else:
            contract = copy.deepcopy(self.contract)
            pending = contract.pending()
            if pending and self.require_approved:
                raise ConfigurationError(f"The contract has {len(pending)} unapproved constraint(s); approve or reject them first, or pass require_approved=False to skip them.")
        self.contract_: Contract = contract
        self.last_result_: ValidationResult | None = None
        self.n_batches_ = 0
        self.n_violating_batches_ = 0
        return self

    def transform(self, X: Any) -> Any:
        if not hasattr(self, "contract_"):
            raise ConfigurationError("This PatternValidator is not fitted yet; call fit(X) first.")
        data, _ = _to_columns(X, list(self.feature_names_in_))
        result = self.contract_.validate(data, strict=self.strict)
        self.last_result_ = result
        self.n_batches_ += 1
        total = max(result.total_records, 1)
        violating = result.dataset_level_errors > 0 or (result.errors > 0 and result.invalid_records / total > self.max_invalid_share)
        if violating:
            self.n_violating_batches_ += 1
            message = f"The batch violates the approved expectations: {result.explanation}"
            if self.on_violation == "raise":
                raise PatternValidationError(message, result)
            if self.on_violation == "warn":
                warnings.warn(message, UserWarning, stacklevel=2)
        return X

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        return input_features if input_features is not None else self.feature_names_in_
