"""Framework-native training adapters and callbacks for Sklearn, GBDTs, PyTorch, Lightning, HF, and Keras."""

from __future__ import annotations

import hashlib
import inspect
import json
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from veripattern.trainguard.monitoring import TrainingMonitor


def _safe_model_fingerprint(model: Any) -> str:
    """Compute a safe, deterministic SHA-256 fingerprint from model metadata/weights without pickle."""
    h = hashlib.sha256()
    h.update(f"{type(model).__module__}.{type(model).__qualname__}".encode())
    if hasattr(model, "get_params"):
        try:
            params = model.get_params(deep=False)
            h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
        except (TypeError, ValueError, RuntimeError, AttributeError):
            h.update(repr(model).encode("utf-8"))
    if hasattr(model, "state_dict"):
        try:
            sd = model.state_dict()
            for k in sorted(sd.keys()):
                h.update(str(k).encode("utf-8"))
                t = sd[k]
                if hasattr(t, "detach"):
                    h.update(t.detach().cpu().numpy().tobytes())
        except (TypeError, ValueError, RuntimeError, AttributeError):
            h.update(repr(type(model)).encode("utf-8"))
    elif hasattr(model, "coef_"):
        h.update(np.asarray(model.coef_, dtype=float).tobytes())
        if hasattr(model, "intercept_"):
            h.update(np.asarray(model.intercept_, dtype=float).tobytes())
    # Capture fitted tree/boosting structure safely without pickle
    if hasattr(model, "get_booster"):
        try:
            dump = model.get_booster().get_dump(dump_format="json")
            for tree_str in dump:
                h.update(tree_str.encode("utf-8"))
        except (TypeError, ValueError, RuntimeError, AttributeError):
            h.update(b"<xgb_booster_unavailable>")
    elif hasattr(model, "booster_") and hasattr(model.booster_, "model_to_string"):
        try:
            h.update(str(model.booster_.model_to_string()).encode("utf-8"))
        except (TypeError, ValueError, RuntimeError, AttributeError):
            h.update(b"<lgb_booster_unavailable>")
    elif hasattr(model, "feature_importances_"):
        try:
            h.update(np.asarray(model.feature_importances_, dtype=float).tobytes())
        except (TypeError, ValueError, RuntimeError, AttributeError):
            h.update(b"<feature_importances_unavailable>")
    for attr in ("classes_", "n_features_in_", "tree_count_"):
        if hasattr(model, attr):
            try:
                h.update(f"{attr}={getattr(model, attr)}".encode())
            except (TypeError, ValueError, RuntimeError, AttributeError):
                h.update(f"{attr}=<unavailable>".encode())
    if hasattr(model, "estimators_") and isinstance(getattr(model, "estimators_", None), (list, tuple)):
        h.update(f"n_estimators_fitted={len(model.estimators_)}".encode())
    return h.hexdigest()


class TrainerAdapter(ABC):
    """Unified adapter contract delegating training and inference to an underlying ML/DL framework."""

    framework_name: str = "generic"

    @classmethod
    @abstractmethod
    def supports(cls, model: Any) -> bool:
        """Return True if this adapter handles `model`."""

    @abstractmethod
    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        """Train `model` with native framework mechanics and optional TrainingMonitor instrumentation."""

    def predict(self, model: Any, X: Any) -> np.ndarray:
        return np.asarray(model.predict(X))

    def predict_proba(self, model: Any, X: Any) -> np.ndarray | None:
        if hasattr(model, "predict_proba"):
            try:
                return np.asarray(model.predict_proba(X), dtype=float)
            except (TypeError, ValueError, RuntimeError, AttributeError):
                return None
        return None

    def extract_hyperparameters(self, model: Any) -> dict[str, Any]:
        if hasattr(model, "get_params"):
            try:
                raw = model.get_params(deep=False)
                return {str(k): (v if isinstance(v, (bool, int, float, str, type(None))) else str(v)) for k, v in raw.items()}
            except (TypeError, ValueError, RuntimeError, AttributeError):
                return {}
        return {}

    def extract_artifact_info(self, model: Any) -> dict[str, Any]:
        return {
            "framework": self.framework_name,
            "estimator_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "model_sha256": _safe_model_fingerprint(model),
            "parameter_count": None,
            "trainable_parameter_count": None,
        }


class SklearnTrainerAdapter(TrainerAdapter):
    """Adapter for Scikit-learn estimators, Pipelines, and duck-typed `.fit`/`.predict` estimators."""

    framework_name = "scikit-learn"

    @classmethod
    def supports(cls, model: Any) -> bool:
        return hasattr(model, "fit") and (hasattr(model, "predict") or hasattr(model, "transform"))

    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        del seed
        if y_train is None:
            model.fit(X_train, **fit_kwargs)
        else:
            model.fit(X_train, y_train, **fit_kwargs)
        if monitor is not None and y_train is not None and hasattr(model, "score"):
            try:
                tr_score = float(model.score(X_train, y_train))
                va_score = float(model.score(X_val, y_val)) if X_val is not None and y_val is not None else None
                monitor.record_step(1, train_metric=tr_score, val_metric=va_score)
            except (TypeError, ValueError, RuntimeError, AttributeError):
                return model
        return model


class XGBoostTrainerAdapter(SklearnTrainerAdapter):
    """Native XGBoost adapter capturing per-iteration evaluation history."""

    framework_name = "xgboost"

    @classmethod
    def supports(cls, model: Any) -> bool:
        mod = type(model).__module__
        return mod.startswith("xgboost")

    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        del task_type, seed
        kw = dict(fit_kwargs)
        if X_val is not None and y_val is not None and "eval_set" not in kw:
            sig = inspect.signature(model.fit)
            if "eval_set" in sig.parameters:
                kw["eval_set"] = [(X_train, y_train), (X_val, y_val)]
            if "verbose" in sig.parameters and "verbose" not in kw:
                kw["verbose"] = False
        model.fit(X_train, y_train, **kw)
        if monitor is not None and hasattr(model, "evals_result"):
            try:
                res = model.evals_result()
                val_0 = next(iter(res.get("validation_0", {}).values()), [])
                val_1 = next(iter(res.get("validation_1", {}).values()), [])
                for idx, tr_v in enumerate(val_0, start=1):
                    va_v = val_1[idx - 1] if idx - 1 < len(val_1) else None
                    monitor.record_step(idx, train_loss=float(tr_v), val_loss=float(va_v) if va_v is not None else None)
            except (TypeError, ValueError, RuntimeError, AttributeError, KeyError):
                return model
        return model


class LightGBMTrainerAdapter(SklearnTrainerAdapter):
    """Native LightGBM adapter capturing per-iteration evaluation history."""

    framework_name = "lightgbm"

    @classmethod
    def supports(cls, model: Any) -> bool:
        return type(model).__module__.startswith("lightgbm")

    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        del task_type, seed
        kw = dict(fit_kwargs)
        if X_val is not None and y_val is not None and "eval_set" not in kw:
            sig = inspect.signature(model.fit)
            if "eval_set" in sig.parameters:
                kw["eval_set"] = [(X_train, y_train), (X_val, y_val)]
                kw.setdefault("eval_names", ["train", "valid"])
        model.fit(X_train, y_train, **kw)
        if monitor is not None and hasattr(model, "evals_result_") and isinstance(model.evals_result_, dict):
            res = model.evals_result_
            tr_seq = next(iter(res.get("train", {}).values()), [])
            va_seq = next(iter(res.get("valid", {}).values()), [])
            for idx, tr_v in enumerate(tr_seq, start=1):
                va_v = va_seq[idx - 1] if idx - 1 < len(va_seq) else None
                monitor.record_step(idx, train_loss=float(tr_v), val_loss=float(va_v) if va_v is not None else None)
        return model


class CatBoostTrainerAdapter(SklearnTrainerAdapter):
    """Optional CatBoost adapter supporting CatBoostClassifier/CatBoostRegressor."""

    framework_name = "catboost"

    @classmethod
    def supports(cls, model: Any) -> bool:
        return type(model).__module__.startswith("catboost")

    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        del task_type, seed
        kw = dict(fit_kwargs)
        kw.setdefault("verbose", False)
        if X_val is not None and y_val is not None and "eval_set" not in kw:
            kw["eval_set"] = (X_val, y_val)
        model.fit(X_train, y_train, **kw)
        if monitor is not None and hasattr(model, "get_evals_result"):
            try:
                res = model.get_evals_result()
                tr_seq = next(iter(res.get("learn", {}).values()), [])
                va_seq = next(iter(res.get("validation", {}).values()), [])
                for idx, tr_v in enumerate(tr_seq, start=1):
                    va_v = va_seq[idx - 1] if idx - 1 < len(va_seq) else None
                    monitor.record_step(idx, train_loss=float(tr_v), val_loss=float(va_v) if va_v is not None else None)
            except (TypeError, ValueError, RuntimeError, AttributeError, KeyError):
                return model
        return model


class PyTorchTrainerAdapter(TrainerAdapter):
    """Native PyTorch adapter supporting both `torch.nn.Module` and `PyTorchTabularEstimator`."""

    framework_name = "pytorch"

    @classmethod
    def supports(cls, model: Any) -> bool:
        mod = type(model).__module__
        return (
            mod.startswith("torch")
            or hasattr(model, "state_dict") and hasattr(model, "parameters")
            or type(model).__name__ in ("PyTorchTabularEstimator", "PyTorchTabularClassifier", "PyTorchTabularRegressor")
        )

    @staticmethod
    def _ensure_torch() -> Any:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorchTrainerAdapter requires `pip install \"veripattern[ml]\"`.") from exc
        return torch

    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        if hasattr(model, "fit") and not hasattr(model, "forward"):
            model.fit(X_train, y_train, **fit_kwargs)
            return model

        torch = self._ensure_torch()
        torch.manual_seed(int(seed))
        if y_train is None:
            raise ValueError("PyTorch nn.Module training requires target `y_train`.")

        epochs = int(fit_kwargs.get("epochs", 25))
        lr = float(fit_kwargs.get("lr", 0.01))
        batch_size = int(fit_kwargs.get("batch_size", max(16, min(128, len(X_train)))))

        X_tr_arr = np.asarray(X_train, dtype=np.float32)
        y_tr_raw = np.asarray(y_train)
        is_clf = "classification" in task_type
        if is_clf:
            classes, y_idx = np.unique(y_tr_raw, return_inverse=True)
            model._vp_classes_ = classes
            y_tr_t = torch.tensor(y_idx, dtype=torch.long)
            loss_fn = fit_kwargs.get("loss_fn") or torch.nn.CrossEntropyLoss()
        else:
            model._vp_classes_ = None
            y_tr_t = torch.tensor(np.asarray(y_tr_raw, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
            loss_fn = fit_kwargs.get("loss_fn") or torch.nn.MSELoss()
        model._vp_is_clf_ = is_clf

        optimizer = fit_kwargs.get("optimizer") or torch.optim.Adam(model.parameters(), lr=lr)
        x_tr_t = torch.tensor(X_tr_arr, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(x_tr_t, y_tr_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        x_va_t = torch.tensor(np.asarray(X_val, dtype=np.float32), dtype=torch.float32) if X_val is not None else None
        y_va_t: Any = None
        if X_val is not None and y_val is not None:
            if is_clf:
                class_to_idx = {c: i for i, c in enumerate(model._vp_classes_)}
                y_va_idx = [class_to_idx.get(v, 0) for v in np.asarray(y_val)]
                y_va_t = torch.tensor(y_va_idx, dtype=torch.long)
            else:
                y_va_t = torch.tensor(np.asarray(y_val, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)

        for epoch in range(1, epochs + 1):
            model.train()
            batch_losses: list[float] = []
            grad_norms: list[float] = []
            for bx, by in loader:
                optimizer.zero_grad()
                out = model(bx)
                if not is_clf and out.ndim == 1:
                    out = out.unsqueeze(-1)
                loss = loss_fn(out, by)
                loss.backward()
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += float(p.grad.detach().pow(2).sum().item())
                grad_norms.append(float(np.sqrt(total_norm)))
                optimizer.step()
                batch_losses.append(float(loss.detach().item()))

            val_loss_val: float | None = None
            if x_va_t is not None and y_va_t is not None:
                model.eval()
                with torch.no_grad():
                    v_out = model(x_va_t)
                    if not is_clf and v_out.ndim == 1:
                        v_out = v_out.unsqueeze(-1)
                    val_loss_val = float(loss_fn(v_out, y_va_t).item())

            if monitor is not None:
                monitor.record_step(
                    epoch,
                    train_loss=float(np.mean(batch_losses)) if batch_losses else None,
                    val_loss=val_loss_val,
                    gradient_norm=float(np.mean(grad_norms)) if grad_norms else None,
                    learning_rate=lr,
                )
        model.eval()
        return model

    def predict_proba(self, model: Any, X: Any) -> np.ndarray | None:
        if hasattr(model, "predict_proba"):
            return super().predict_proba(model, X)
        if not getattr(model, "_vp_is_clf_", False):
            return None
        torch = self._ensure_torch()
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32))
            if logits.ndim == 1 or logits.shape[1] == 1:
                p1 = torch.sigmoid(logits.reshape(-1)).cpu().numpy()
                return np.column_stack([1.0 - p1, p1])
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, model: Any, X: Any) -> np.ndarray:
        if hasattr(model, "predict"):
            return super().predict(model, X)
        torch = self._ensure_torch()
        model.eval()
        if getattr(model, "_vp_is_clf_", False):
            probs = self.predict_proba(model, X)
            classes = getattr(model, "_vp_classes_", None)
            idx = np.argmax(probs, axis=1)
            return classes[idx] if classes is not None else idx
        with torch.no_grad():
            out = model(torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)).cpu().numpy().ravel()
        return np.asarray(out, dtype=float)

    def extract_hyperparameters(self, model: Any) -> dict[str, Any]:
        if hasattr(model, "get_params"):
            return super().extract_hyperparameters(model)
        return {"architecture": type(model).__name__}

    def extract_artifact_info(self, model: Any) -> dict[str, Any]:
        info = super().extract_artifact_info(model)
        if hasattr(model, "parameters"):
            params = list(model.parameters())
            info["parameter_count"] = sum(int(p.numel()) for p in params)
            info["trainable_parameter_count"] = sum(int(p.numel()) for p in params if p.requires_grad)
        return info


class VeriPatternLightningTrainCallback:
    """
    PyTorch Lightning callback extending pre-fit leakage checks with epoch loss/metric
    telemetry into a VeriPattern TrainingMonitor. Works with or without `lightning` installed.
    """

    def __init__(self, *, monitor: TrainingMonitor | None = None, fail_on_leakage: bool = True, max_rows: int = 1000) -> None:
        from veripattern.adapters.ml_frameworks import PyTorchLightningLeakageCallback

        self.leakage_cb = PyTorchLightningLeakageCallback(fail_on_leakage=fail_on_leakage, max_rows=max_rows)
        self.monitor = monitor or TrainingMonitor(framework="pytorch_lightning")
        self._step = 0

    def on_fit_start(self, trainer: Any, pl_module: Any = None) -> Any:
        self.monitor.start()
        return self.leakage_cb.on_fit_start(trainer, pl_module)

    def on_train_epoch_end(self, trainer: Any, pl_module: Any = None) -> None:
        del pl_module
        self._step += 1
        metrics = getattr(trainer, "callback_metrics", {}) or {}
        tr_loss = metrics.get("train_loss")
        va_loss = metrics.get("val_loss")
        tr_loss_f = float(tr_loss.item()) if hasattr(tr_loss, "item") else (float(tr_loss) if tr_loss is not None else None)
        va_loss_f = float(va_loss.item()) if hasattr(va_loss, "item") else (float(va_loss) if va_loss is not None else None)
        self.monitor.record_step(self._step, train_loss=tr_loss_f, val_loss=va_loss_f)

    def on_fit_end(self, trainer: Any = None, pl_module: Any = None) -> None:
        del trainer, pl_module
        self.monitor.stop()


class VeriPatternHFTrainCallback:
    """
    Hugging Face Trainer callback extending dataset split leakage checks with `on_log`
    and `on_evaluate` history tracking into a VeriPattern TrainingMonitor.
    """

    def __init__(
        self,
        *,
        monitor: TrainingMonitor | None = None,
        text_field: str = "text",
        fail_on_leakage: bool = True,
        max_rows: int = 1000,
    ) -> None:
        from veripattern.adapters.ml_frameworks import HFTrainerLeakageCallback

        self.leakage_cb = HFTrainerLeakageCallback(text_field=text_field, fail_on_leakage=fail_on_leakage, max_rows=max_rows)
        self.monitor = monitor or TrainingMonitor(framework="transformers")
        self._step = 0

    def on_train_begin(self, args: Any = None, state: Any = None, control: Any = None, **kwargs: Any) -> Any:
        self.monitor.start()
        return self.leakage_cb.on_train_begin(args=args, state=state, control=control, **kwargs)

    def on_log(self, args: Any = None, state: Any = None, control: Any = None, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        del args, control, kwargs
        logs = logs or {}
        step = int(getattr(state, "global_step", self._step + 1))
        self._step = step
        tr_loss = logs.get("loss")
        ev_loss = logs.get("eval_loss")
        lr = logs.get("learning_rate")
        grad_norm = logs.get("grad_norm")
        self.monitor.record_step(
            step,
            train_loss=float(tr_loss) if tr_loss is not None else None,
            val_loss=float(ev_loss) if ev_loss is not None else None,
            learning_rate=float(lr) if lr is not None else None,
            gradient_norm=float(grad_norm) if grad_norm is not None else None,
        )

    def on_evaluate(self, args: Any = None, state: Any = None, control: Any = None, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self.leakage_cb.on_evaluate(args, state, control, **kwargs)
        self.on_log(args=args, state=state, control=control, logs=metrics, **kwargs)

    def audit_trainer(self, trainer: Any) -> Any:
        """Audit the Trainer's train/eval datasets before calling `trainer.train()`."""
        return self.leakage_cb.audit_trainer(trainer)

    def __getattr__(self, name: str) -> Any:
        # Trainer dispatches every lifecycle event (on_init_end, on_step_end, ...) to each callback.
        if name.startswith("on_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def on_train_end(self, args: Any = None, state: Any = None, control: Any = None, **kwargs: Any) -> None:
        del args, state, control, kwargs
        self.monitor.stop()


class VeriPatternKerasCallback:
    """Duck-typed TensorFlow/Keras callback capturing epoch loss & validation metrics."""

    def __init__(self, monitor: TrainingMonitor | None = None) -> None:
        self.monitor = monitor or TrainingMonitor(framework="tensorflow")

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        del logs
        self.monitor.start()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs or {}
        tr_loss = logs.get("loss")
        va_loss = logs.get("val_loss")
        tr_acc = logs.get("accuracy", logs.get("acc"))
        va_acc = logs.get("val_accuracy", logs.get("val_acc"))
        self.monitor.record_step(
            epoch + 1,
            train_loss=float(tr_loss) if tr_loss is not None else None,
            val_loss=float(va_loss) if va_loss is not None else None,
            train_metric=float(tr_acc) if tr_acc is not None else None,
            val_metric=float(va_acc) if va_acc is not None else None,
        )

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        del logs
        self.monitor.stop()


class KerasTrainerAdapter(TrainerAdapter):
    """Adapter for TensorFlow/Keras models or duck-typed `.fit(callbacks=...)` trainers."""

    framework_name = "tensorflow"

    @classmethod
    def supports(cls, model: Any) -> bool:
        mod = type(model).__module__
        return mod.startswith(("tensorflow", "keras", "tf_keras"))

    def fit(
        self,
        model: Any,
        X_train: Any,
        y_train: Any | None = None,
        *,
        X_val: Any | None = None,
        y_val: Any | None = None,
        monitor: TrainingMonitor | None = None,
        task_type: str = "classification",
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Any:
        del task_type, seed
        kw = dict(fit_kwargs)
        cb = VeriPatternKerasCallback(monitor=monitor)
        callbacks = list(kw.pop("callbacks", []))
        callbacks.append(cb)
        kw["callbacks"] = callbacks
        if X_val is not None and y_val is not None and "validation_data" not in kw:
            kw["validation_data"] = (X_val, y_val)
        kw.setdefault("verbose", 0)
        model.fit(X_train, y_train, **kw)
        return model


_ADAPTER_PRIORITY: tuple[type[TrainerAdapter], ...] = (
    XGBoostTrainerAdapter,
    LightGBMTrainerAdapter,
    CatBoostTrainerAdapter,
    KerasTrainerAdapter,
    PyTorchTrainerAdapter,
    SklearnTrainerAdapter,
)


def validate_trainer_adapter(adapter: TrainerAdapter, model: Any) -> dict[str, Any]:
    """
    Validate that `adapter` satisfies the common VeriPattern TrainGuard adapter contract
    for `model` (capability check, required methods, hyperparameter extraction, and
    deterministic pickle-free artifact identity).
    """
    checks: dict[str, bool] = {
        "is_trainer_adapter": isinstance(adapter, TrainerAdapter),
        "has_framework_name": bool(getattr(adapter, "framework_name", "")),
        "supports_model": bool(adapter.supports(model)),
        "has_fit": callable(getattr(adapter, "fit", None)),
        "has_predict": callable(getattr(adapter, "predict", None)),
        "has_predict_proba": callable(getattr(adapter, "predict_proba", None)),
    }
    try:
        hp = adapter.extract_hyperparameters(model)
        checks["hyperparameters_json_safe"] = isinstance(hp, dict)
        _ = json.dumps(hp, default=str)
    except (TypeError, ValueError, RuntimeError, AttributeError):
        checks["hyperparameters_json_safe"] = False

    sha_a: str | None = None
    try:
        info_a = adapter.extract_artifact_info(model)
        info_b = adapter.extract_artifact_info(model)
        sha_a = info_a.get("model_sha256")
        sha_b = info_b.get("model_sha256")
        checks["artifact_info_has_sha256"] = bool(isinstance(sha_a, str) and len(sha_a) == 64)
        checks["artifact_identity_deterministic"] = bool(sha_a and sha_a == sha_b)
    except (TypeError, ValueError, RuntimeError, AttributeError):
        checks["artifact_info_has_sha256"] = False
        checks["artifact_identity_deterministic"] = False

    return {
        "valid": all(checks.values()),
        "framework": getattr(adapter, "framework_name", "unknown"),
        "model_sha256": sha_a,
        "checks": checks,
        "failed_checks": [k for k, ok in checks.items() if not ok],
    }


def resolve_trainer_adapter(model: Any) -> TrainerAdapter:
    """Resolve the best framework-native TrainerAdapter for a model instance."""
    for adapter_cls in _ADAPTER_PRIORITY:
        if adapter_cls.supports(model):
            return adapter_cls()
    raise TypeError(
        f"No VeriPattern TrainerAdapter found for model of type '{type(model).__name__}'. "
        "Provide a Scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch, or Keras compatible model, "
        "or pass a custom `TrainerAdapter`."
    )
