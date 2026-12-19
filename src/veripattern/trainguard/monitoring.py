"""Training intelligence & runtime monitoring (loss curves, overfitting, NaNs, gradients, memory, early stopping)."""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Self

from veripattern.trainguard.contracts import MonitorAlert, TrainingEpochMetric, TrainingHistory


class TrainingMonitor:
    """
    Lightweight, framework-agnostic training monitor capturing per-step/epoch telemetry,
    detecting divergence/overfitting/underfitting, and emitting early-stopping advice.
    """

    def __init__(
        self,
        *,
        framework: str = "generic",
        patience: int = 5,
        overfit_gap_warn: float = 0.15,
        grad_norm_warn: float = 100.0,
        track_memory: bool = True,
    ) -> None:
        self.framework = framework
        self.patience = max(2, int(patience))
        self.overfit_gap_warn = float(overfit_gap_warn)
        self.grad_norm_warn = float(grad_norm_warn)
        self.track_memory = track_memory
        self._epochs: list[TrainingEpochMetric] = []
        self._alerts: list[MonitorAlert] = []
        self._start_ts: float | None = None
        self._duration: float = 0.0
        self._peak_mem_mb: float = 0.0
        self._nan_detected: bool = False
        self._early_stop: bool = False
        self._early_stop_reason: str | None = None
        self._started_tracemalloc: bool = False

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def start(self) -> None:
        """Start wall-clock and memory tracking."""
        self._start_ts = time.perf_counter()
        if self.track_memory and not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_tracemalloc = True

    def stop(self) -> TrainingHistory:
        """Finalize duration, peak memory, and post-run diagnostics."""
        if self._start_ts is not None:
            self._duration = max(0.0, time.perf_counter() - self._start_ts)
        if self.track_memory and tracemalloc.is_tracing():
            _, peak = tracemalloc.get_traced_memory()
            self._peak_mem_mb = round(peak / (1024 * 1024), 4)
            if self._started_tracemalloc:
                tracemalloc.stop()
                self._started_tracemalloc = False
        self._finalize_diagnostics()
        return self.to_history()

    @staticmethod
    def _is_bad_number(val: float | None) -> bool:
        return val is not None and (math.isnan(val) or math.isinf(val))

    def record_step(
        self,
        step: int,
        *,
        train_loss: float | None = None,
        val_loss: float | None = None,
        train_metric: float | None = None,
        val_metric: float | None = None,
        gradient_norm: float | None = None,
        learning_rate: float | None = None,
    ) -> None:
        """Record a single training epoch/iteration metric and check for immediate anomalies."""
        for v in (train_loss, val_loss, train_metric, val_metric, gradient_norm):
            if self._is_bad_number(v):
                self._nan_detected = True
                self._early_stop = True
                self._early_stop_reason = f"Non-finite value detected at step {step}."
                self._alerts.append(
                    MonitorAlert(
                        category="optimization",
                        severity="fail",
                        step=step,
                        message=f"NaN or Inf encountered during training at step {step}.",
                        recommendation="Lower learning rate, add gradient clipping, or inspect feature scaling.",
                    )
                )
                break

        if gradient_norm is not None and not self._is_bad_number(gradient_norm) and gradient_norm > self.grad_norm_warn:
            self._alerts.append(
                MonitorAlert(
                    category="deep_learning",
                    severity="warn",
                    step=step,
                    message=f"Exploding gradient norm ({gradient_norm:.2f} > {self.grad_norm_warn:.1f}) at step {step}.",
                    recommendation="Enable gradient norm clipping or reduce learning rate.",
                )
            )

        clean = lambda x: None if (x is None or self._is_bad_number(x)) else round(float(x), 6)
        self._epochs.append(
            TrainingEpochMetric(
                step=int(step),
                train_loss=clean(train_loss),
                val_loss=clean(val_loss),
                train_metric=clean(train_metric),
                val_metric=clean(val_metric),
                gradient_norm=clean(gradient_norm),
                learning_rate=clean(learning_rate),
            )
        )

    def _finalize_diagnostics(self) -> None:
        if len(self._epochs) < 2:
            return
        val_losses = [e.val_loss for e in self._epochs if e.val_loss is not None]
        if len(val_losses) >= self.patience + 1:
            best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
            if len(val_losses) - 1 - best_idx >= self.patience and val_losses[-1] > val_losses[best_idx] * 1.02:
                self._early_stop = True
                self._early_stop_reason = (
                    f"Validation loss degraded from best {val_losses[best_idx]:.4f} (step {best_idx + 1}) "
                    f"to {val_losses[-1]:.4f}."
                )
                self._alerts.append(
                    MonitorAlert(
                        category="overfitting",
                        severity="warn",
                        step=self._epochs[-1].step,
                        message=self._early_stop_reason,
                        recommendation="Trigger early stopping, increase regularization, or inspect validation leakage.",
                    )
                )

        last = self._epochs[-1]
        if last.train_metric is not None and last.val_metric is not None:
            gap = last.train_metric - last.val_metric
            if gap > self.overfit_gap_warn:
                self._alerts.append(
                    MonitorAlert(
                        category="generalization",
                        severity="warn",
                        step=last.step,
                        message=f"Large train/validation metric gap ({gap:.3f} > {self.overfit_gap_warn:.2f}).",
                        recommendation="Reduce model capacity, increase regularization, or add more training samples.",
                    )
                )

        # Detect train-vs-val loss divergence (classic deep-learning overfitting)
        paired_losses = [(e.step, e.train_loss, e.val_loss) for e in self._epochs if e.train_loss is not None and e.val_loss is not None]
        if len(paired_losses) >= 3:
            first_gap = paired_losses[0][2] - paired_losses[0][1]
            last_step, last_tr, last_va = paired_losses[-1]
            last_gap = last_va - last_tr
            if last_tr < paired_losses[0][1] * 0.85 and last_gap > max(0.15, first_gap + 0.15):
                self._alerts.append(
                    MonitorAlert(
                        category="overfitting",
                        severity="warn",
                        step=last_step,
                        message=f"Training loss dropped ({paired_losses[0][1]:.4f}->{last_tr:.4f}) while val-train loss gap widened to {last_gap:.4f}.",
                        recommendation="Apply dropout/weight decay, early stopping, or stronger data augmentation.",
                    )
                )

        # Detect flat plateau / potential underfitting when training loss barely moves
        train_losses = [e.train_loss for e in self._epochs if e.train_loss is not None]
        if len(train_losses) >= max(5, self.patience):
            rel_drop = (train_losses[0] - train_losses[-1]) / max(abs(train_losses[0]), 1e-8)
            if rel_drop < 0.01 and train_losses[-1] > 0.3:
                self._alerts.append(
                    MonitorAlert(
                        category="underfitting",
                        severity="info",
                        step=self._epochs[-1].step,
                        message=f"Training loss plateaued (<1% relative reduction: {train_losses[0]:.4f}->{train_losses[-1]:.4f}).",
                        recommendation="Check learning rate, optimizer schedule, feature scaling, or model capacity.",
                    )
                )

    def to_history(self) -> TrainingHistory:
        """Return immutable Pydantic TrainingHistory summary."""
        return TrainingHistory(
            framework=self.framework,
            steps_recorded=len(self._epochs),
            epochs=list(self._epochs),
            duration_seconds=round(self._duration, 4),
            peak_memory_mb=self._peak_mem_mb,
            nan_or_inf_detected=self._nan_detected,
            early_stop_recommended=self._early_stop,
            early_stop_reason=self._early_stop_reason,
            alerts=list(self._alerts),
        )
