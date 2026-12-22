"""Optional scikit-learn integration: a pass-through transformer that checks the *training* data inside a pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator, TransformerMixin

from veripattern.core.exceptions import ConfigurationError
from veripattern.ml.checks import MLConfig, MLReadinessReport, check_dataset


class DatasetReadinessGate(BaseEstimator, TransformerMixin):
    """Runs :func:`check_dataset` on the data seen by ``fit`` and passes ``X`` through unchanged.

    Only the training data given to ``fit`` is inspected; ``transform`` never looks at (or learns from) evaluation data.
    ``raise_on`` is ``"error"`` (raise if the dataset is not ready), or ``None`` to only store ``report_``.
    """

    def __init__(self, task: str = "classification", raise_on: str | None = "error", config: MLConfig | None = None) -> None:
        self.task = task
        self.raise_on = raise_on
        self.config = config

    def fit(self, X: Any, y: Any = None) -> DatasetReadinessGate:
        if self.raise_on not in {None, "error"}:
            raise ConfigurationError("raise_on must be 'error' or None.")
        self.report_: MLReadinessReport = check_dataset(X, y, task=self.task, config=self.config)
        if self.raise_on == "error" and not self.report_.ready:
            raise ValueError("Training data is not ML-ready:\n" + self.report_.format())
        return self

    def transform(self, X: Any) -> Any:
        return X

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        return input_features
