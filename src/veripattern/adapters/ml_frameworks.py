"""Tested ML ecosystem adapters: XGBoost, LightGBM, PyTorch MLP, Polars/Arrow conversion, and workflow hooks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.pipeline import Pipeline

from veripattern.adapters.integrations import VeriPatternPatternFeatureTransformer
from veripattern.core.models import PatternDefinition


class XGBoostPatternAdapter:
    """Optional XGBoost estimator & pipeline builder keeping model weights separate from Pattern knowledge."""

    @staticmethod
    def is_available() -> bool:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            return False
        return True

    @staticmethod
    def default_estimator(*, is_clf: bool = True, random_state: int = 42, **kwargs: Any) -> Any:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError("XGBoost adapter requires `pip install xgboost` or `veripattern[gbdt]`.") from exc
        if is_clf:
            return xgb.XGBClassifier(
                n_estimators=kwargs.pop("n_estimators", 50),
                max_depth=kwargs.pop("max_depth", 4),
                learning_rate=kwargs.pop("learning_rate", 0.1),
                eval_metric=kwargs.pop("eval_metric", "logloss"),
                random_state=random_state,
                n_jobs=kwargs.pop("n_jobs", 1),
                **kwargs,
            )
        return xgb.XGBRegressor(
            n_estimators=kwargs.pop("n_estimators", 50),
            max_depth=kwargs.pop("max_depth", 4),
            learning_rate=kwargs.pop("learning_rate", 0.1),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", 1),
            **kwargs,
        )

    @classmethod
    def build_pipeline(
        cls,
        patterns: list[PatternDefinition],
        *,
        is_clf: bool = True,
        random_state: int = 42,
        **xgb_kwargs: Any,
    ) -> Pipeline:
        return Pipeline(
            [
                ("veripattern_features", VeriPatternPatternFeatureTransformer(patterns)),
                ("xgb", cls.default_estimator(is_clf=is_clf, random_state=random_state, **xgb_kwargs)),
            ]
        )


class LightGBMPatternAdapter:
    """Optional LightGBM estimator & pipeline builder for tabular pattern validation."""

    @staticmethod
    def is_available() -> bool:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            return False
        return True

    @staticmethod
    def default_estimator(*, is_clf: bool = True, random_state: int = 42, **kwargs: Any) -> Any:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError("LightGBM adapter requires `pip install lightgbm` or `veripattern[gbdt]`.") from exc
        if is_clf:
            return lgb.LGBMClassifier(
                n_estimators=kwargs.pop("n_estimators", 50),
                learning_rate=kwargs.pop("learning_rate", 0.1),
                verbose=kwargs.pop("verbose", -1),
                random_state=random_state,
                n_jobs=kwargs.pop("n_jobs", 1),
                **kwargs,
            )
        return lgb.LGBMRegressor(
            n_estimators=kwargs.pop("n_estimators", 50),
            learning_rate=kwargs.pop("learning_rate", 0.1),
            verbose=kwargs.pop("verbose", -1),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", 1),
            **kwargs,
        )

    @classmethod
    def build_pipeline(
        cls,
        patterns: list[PatternDefinition],
        *,
        is_clf: bool = True,
        random_state: int = 42,
        **lgb_kwargs: Any,
    ) -> Pipeline:
        return Pipeline(
            [
                ("veripattern_features", VeriPatternPatternFeatureTransformer(patterns)),
                ("lgbm", cls.default_estimator(is_clf=is_clf, random_state=random_state, **lgb_kwargs)),
            ]
        )


class PyTorchTabularEstimator(BaseEstimator):
    """
    Lightweight scikit-learn compatible PyTorch MLP estimator operating inside VeriPattern CV folds.
    Keeps neural weights ephemeral per fold—never stored inside verified PatternDefinition objects.
    """

    def __init__(
        self,
        *,
        is_clf: bool = True,
        hidden_dim: int = 32,
        epochs: int = 40,
        lr: float = 0.02,
        random_state: int = 42,
    ) -> None:
        self.is_clf = is_clf
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def _ensure_torch(self) -> Any:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorchTabularEstimator requires `pip install torch` or `veripattern[ml]`.") from exc
        return torch

    def fit(self, X: np.ndarray, y: np.ndarray) -> PyTorchTabularEstimator:
        torch = self._ensure_torch()
        nn = torch.nn
        torch.manual_seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y)
        n_in = X_arr.shape[1]

        if self.is_clf:
            self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
            n_out = len(self.classes_)
            y_tensor = torch.tensor(y_idx, dtype=torch.long)
            loss_fn = nn.CrossEntropyLoss()
        else:
            n_out = 1
            y_tensor = torch.tensor(np.asarray(y_raw, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
            loss_fn = nn.MSELoss()

        model = nn.Sequential(
            nn.Linear(n_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, n_out),
        )
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        x_tensor = torch.tensor(X_arr, dtype=torch.float32)
        model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            preds = model(x_tensor)
            loss = loss_fn(preds, y_tensor)
            loss.backward()
            opt.step()
        model.eval()
        self._model_ = model
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_clf:
            raise AttributeError("predict_proba is only supported when is_clf=True.")
        torch = self._ensure_torch()
        with torch.no_grad():
            logits = self._model_(torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return np.asarray(probs, dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.is_clf:
            probs = self.predict_proba(X)
            return self.classes_[np.argmax(probs, axis=1)]
        torch = self._ensure_torch()
        with torch.no_grad():
            out = self._model_(torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)).cpu().numpy().ravel()
        return np.asarray(out, dtype=float)

    @property
    def _estimator_type(self) -> str:
        return "classifier" if self.is_clf else "regressor"


class PyTorchTabularClassifier(ClassifierMixin, PyTorchTabularEstimator):
    """Explicit sklearn-classifier variant of PyTorchTabularEstimator."""

    def __init__(self, *, hidden_dim: int = 32, epochs: int = 40, lr: float = 0.02, random_state: int = 42) -> None:
        super().__init__(is_clf=True, hidden_dim=hidden_dim, epochs=epochs, lr=lr, random_state=random_state)


class PyTorchTabularRegressor(RegressorMixin, PyTorchTabularEstimator):
    """Explicit sklearn-regressor variant of PyTorchTabularEstimator."""

    def __init__(self, *, hidden_dim: int = 32, epochs: int = 40, lr: float = 0.02, random_state: int = 42) -> None:
        super().__init__(is_clf=False, hidden_dim=hidden_dim, epochs=epochs, lr=lr, random_state=random_state)


def dataframe_to_pandas(obj: Any) -> pd.DataFrame:
    """Convert Pandas, Polars, or PyArrow Table cleanly to Pandas DataFrame without hard Polars dependency."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if hasattr(obj, "to_pandas"):
        return obj.to_pandas()
    if isinstance(obj, (dict, list)):
        return pd.DataFrame(obj)
    raise TypeError(f"Unsupported dataframe object type: {type(obj).__name__}")


def run_pipeline_validation_step(
    data: Any,
    *,
    target: str,
    domain: str = "pipeline_step",
    timestamp: str | None = None,
    validation: str = "auto",
    registry_db: str | None = None,
) -> dict[str, Any]:
    """Orchestrator-ready callable suitable for Airflow @task or Dagster @op steps."""
    from veripattern.analyze import analyze

    df = dataframe_to_pandas(data)
    rep = analyze(
        df,
        target=target,
        domain=domain,
        timestamp=timestamp,
        validation=validation,  # type: ignore[arg-type]
        registry_db=registry_db,
        experiment_name=f"pipeline-{domain}",
    )
    return rep.model_dump(mode="json")


def _extract_dataloader_samples(loader: Any, max_rows: int = 1000) -> np.ndarray | None:
    """Safely extract flattened feature arrays from a PyTorch DataLoader / iterable batch source."""
    rows: list[np.ndarray] = []
    seen = 0
    for batch in loader:
        x_b = batch[0] if isinstance(batch, (list, tuple)) else batch.get("x") if isinstance(batch, dict) else batch
        arr = x_b.detach().cpu().numpy() if hasattr(x_b, "detach") else np.asarray(x_b)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        rows.append(arr.astype(float))
        seen += len(arr)
        if seen >= max_rows:
            break
    return np.vstack(rows)[:max_rows] if rows else None


class PyTorchLightningLeakageCallback:
    """
    Lightweight callback compatible with PyTorch Lightning (`on_fit_start(trainer, pl_module)`)
    that audits `train_dataloader` vs `val_dataloader` for row overlap, cloned samples, and covariate drift.
    Works cleanly with or without `lightning` / `pytorch_lightning` installed.
    """

    def __init__(self, *, fail_on_leakage: bool = True, max_rows: int = 1000) -> None:
        self.fail_on_leakage = fail_on_leakage
        self.max_rows = max_rows
        self.last_report: Any = None

    def audit_dataloaders(self, train_loader: Any, val_loader: Any) -> Any:
        from veripattern.leakage.auditor import LeakageAuditor

        X_tr = _extract_dataloader_samples(train_loader, max_rows=self.max_rows)
        X_va = _extract_dataloader_samples(val_loader, max_rows=self.max_rows)
        if X_tr is None or X_va is None:
            return None
        rep = LeakageAuditor().audit(X_tr, X_test=X_va, non_temporal=True, independent_entities=True, preprocessors=[])
        self.last_report = rep
        if self.fail_on_leakage and rep.has_failures:
            raise RuntimeError(f"PyTorchLightningLeakageCallback blocked fit: {rep.summary}")
        return rep

    def on_fit_start(self, trainer: Any, pl_module: Any = None) -> Any:
        del pl_module
        dm = getattr(trainer, "datamodule", None)
        tr_dl = getattr(trainer, "train_dataloader", None) or (dm.train_dataloader() if dm and hasattr(dm, "train_dataloader") else None)
        va_dl = getattr(trainer, "val_dataloaders", None) or (dm.val_dataloader() if dm and hasattr(dm, "val_dataloader") else None)
        if isinstance(va_dl, (list, tuple)):
            va_dl = va_dl[0] if va_dl else None
        if callable(tr_dl):
            tr_dl = tr_dl()
        if callable(va_dl):
            va_dl = va_dl()
        if tr_dl is not None and va_dl is not None:
            return self.audit_dataloaders(tr_dl, va_dl)
        return None


class HFTrainerLeakageCallback:
    """
    Lightweight callback compatible with Hugging Face `TrainerCallback` (`on_train_begin(args, state, control, **kwargs)`)
    auditing `train_dataset` vs `eval_dataset` text or feature splits prior to fine-tuning.
    Works cleanly with or without `transformers` installed.
    """

    def __init__(self, *, text_field: str = "text", fail_on_leakage: bool = True, max_rows: int = 1000) -> None:
        self.text_field = text_field
        self.fail_on_leakage = fail_on_leakage
        self.max_rows = max_rows
        self.last_report: Any = None

    def audit_datasets(self, train_dataset: Any, eval_dataset: Any) -> Any:
        from veripattern.audit.modalities import audit_text_splits

        def _extract_texts(ds: Any) -> list[str]:
            out: list[str] = []
            for idx, item in enumerate(ds):
                if idx >= self.max_rows:
                    break
                if isinstance(item, dict):
                    out.append(str(item.get(self.text_field, item.get("sentence", item))))
                else:
                    out.append(str(item))
            return out

        tr_texts = _extract_texts(train_dataset)
        ev_texts = _extract_texts(eval_dataset)
        if not tr_texts or not ev_texts:
            return None
        rep = audit_text_splits(tr_texts, ev_texts)
        self.last_report = rep
        if self.fail_on_leakage and rep.has_failures:
            raise RuntimeError(f"HFTrainerLeakageCallback blocked training: {rep.summary}")
        return rep

    leakage_status = "NOT_EVALUATED"

    @staticmethod
    def _dataset_of(kwargs: dict[str, Any], dataset_key: str, loader_key: str) -> Any:
        dataset = kwargs.get(dataset_key)
        if dataset is None:
            dataset = getattr(kwargs.get(loader_key), "dataset", None)
        return dataset

    def audit_trainer(self, trainer: Any) -> Any:
        """Audit a Trainer's datasets before training; use when the Trainer does not expose eval data to callbacks."""
        return self._audit_pair(getattr(trainer, "train_dataset", None), getattr(trainer, "eval_dataset", None))

    def _audit_pair(self, train_dataset: Any, eval_dataset: Any) -> Any:
        if train_dataset is None or eval_dataset is None:
            return None
        rep = self.audit_datasets(train_dataset, eval_dataset)
        if rep is not None:
            self.leakage_status = "FAILED" if rep.has_failures else "CHECKED"
        return rep

    def on_train_begin(self, args: Any = None, state: Any = None, control: Any = None, **kwargs: Any) -> Any:
        del args, state, control
        return self._audit_pair(self._dataset_of(kwargs, "train_dataset", "train_dataloader"),
                                self._dataset_of(kwargs, "eval_dataset", "eval_dataloader"))

    def on_evaluate(self, args: Any = None, state: Any = None, control: Any = None, **kwargs: Any) -> Any:
        del args, state, control
        if self.leakage_status == "NOT_EVALUATED":
            return self._audit_pair(self._dataset_of(kwargs, "train_dataset", "train_dataloader"),
                                    self._dataset_of(kwargs, "eval_dataset", "eval_dataloader"))
        return None

    def __getattr__(self, name: str) -> Any:
        # Trainer dispatches every lifecycle event (on_init_end, on_step_end, ...) to each callback.
        if name.startswith("on_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)
