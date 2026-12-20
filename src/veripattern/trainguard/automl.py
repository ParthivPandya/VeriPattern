"""Leakage-safe AutoML model selection & hyperparameter optimization wrapping ecosystem estimators & Optuna."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor
from veripattern.trainguard.contracts import ModelTrainingReport, PolicyMode, ValidationStrategy
from veripattern.trainguard.session import TrainingSession, _as_frame_and_target, _infer_task_kind
from veripattern.validation.engine import deflated_performance_probability


class AutoMLCandidateResult(BaseModel):
    """Cross-validated trial summary for one candidate model/hyperparameter configuration."""

    candidate_name: str
    framework: str
    cv_mean_score: float
    cv_std_score: float
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


class AutoMLReport(BaseModel):
    """Complete AutoML selection report with deflated multiple-testing adjustment & final TrainGuard verification."""

    selected_candidate: str
    task_type: str
    metric_name: str
    n_trials: int
    optimizer_backend: str
    deflated_selection_probability: float
    candidates: list[AutoMLCandidateResult] = Field(default_factory=list)
    training_report: ModelTrainingReport
    summary: str = ""


def _build_default_candidates(is_clf: bool, *, seed: int, include_optional_gbdt: bool = True) -> list[tuple[str, str, Any]]:
    candidates: list[tuple[str, str, Any]] = []
    if is_clf:
        candidates.extend([
            ("LogisticRegression_C1", "scikit-learn", LogisticRegression(max_iter=500, C=1.0, random_state=seed)),
            ("LogisticRegression_C0.2", "scikit-learn", LogisticRegression(max_iter=500, C=0.2, random_state=seed)),
            ("RandomForest_n60", "scikit-learn", RandomForestClassifier(n_estimators=60, max_depth=6, random_state=seed, n_jobs=1)),
            ("HistGradientBoosting", "scikit-learn", HistGradientBoostingClassifier(max_iter=60, random_state=seed)),
        ])
    else:
        candidates.extend([
            ("Ridge_a1", "scikit-learn", Ridge(alpha=1.0)),
            ("Ridge_a10", "scikit-learn", Ridge(alpha=10.0)),
            ("RandomForestRegressor_n60", "scikit-learn", RandomForestRegressor(n_estimators=60, max_depth=6, random_state=seed, n_jobs=1)),
            ("HistGradientBoostingRegressor", "scikit-learn", HistGradientBoostingRegressor(max_iter=60, random_state=seed)),
        ])

    if include_optional_gbdt:
        try:
            import xgboost as xgb

            est_x = (
                xgb.XGBClassifier(n_estimators=40, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=seed, n_jobs=1)
                if is_clf
                else xgb.XGBRegressor(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=seed, n_jobs=1)
            )
            candidates.append(("XGBoost", "xgboost", est_x))
        except ImportError:
            pass
        try:
            import lightgbm as lgb

            est_l = (
                lgb.LGBMClassifier(n_estimators=40, learning_rate=0.1, verbose=-1, random_state=seed, n_jobs=1)
                if is_clf
                else lgb.LGBMRegressor(n_estimators=40, learning_rate=0.1, verbose=-1, random_state=seed, n_jobs=1)
            )
            candidates.append(("LightGBM", "lightgbm", est_l))
        except ImportError:
            pass
    return candidates


def auto_train(
    data: Any,
    y: Any | None = None,
    *,
    target: str | None = None,
    test_data: Any | None = None,
    y_test: Any | None = None,
    task: str = "auto",
    validation: ValidationStrategy = "auto",
    policy: PolicyMode = "strict",
    domain: str = "general",
    n_splits: int = 3,
    n_optuna_trials: int = 0,
    include_optional_gbdt: bool = True,
    evidence_dir: str | None = None,
    seed: int = 42,
    groups: Any | None = None,
    time: Any | None = None,
) -> AutoMLReport:
    """
    Leakage-safe automated model selection & optional Optuna tuning across Scikit-learn/GBDT families.
    Runs pre-training gate first, isolates preprocessing inside CV folds, penalizes selection bias
    via `deflated_performance_probability`, and verifies the winning pipeline on untouched `test_data`.
    """
    X_raw, y_arr, _, _ = _as_frame_and_target(data, y, target=target)
    if y_arr is None:
        raise ValueError("`auto_train` requires target labels (`y` or `target` column).")

    # Pre-training leakage firewall check BEFORE any model selection touches data
    pre_session = TrainingSession(task=task, target=target, validation=validation, policy=policy, domain=domain, seed=seed)  # type: ignore[arg-type]
    pre_session.prepare(data, y, X_test=test_data, y_test=y_test)

    eff_task = _infer_task_kind(y_arr, task)  # type: ignore[arg-type]
    is_clf = "classification" in eff_task
    metric_name = "accuracy" if is_clf else "r2"

    if groups is not None and time is not None:
        raise ValueError("Pass either groups or 	ime, not both.")
    group_arr = np.asarray(groups) if groups is not None else None
    if time is not None:
        order = np.argsort(np.asarray(time), kind="stable")
        if not np.array_equal(order, np.arange(len(order))):
            raise ValueError("	ime must be sorted ascending so TimeSeriesSplit does not look ahead.")
        cv: Any = TimeSeriesSplit(n_splits=n_splits)
    elif group_arr is not None:
        cv = GroupKFold(n_splits=n_splits)
    elif is_clf:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def _cv_eval(est: Any) -> tuple[list[float], float, float]:
        fold_scores: list[float] = []
        for tr_idx, va_idx in cv.split(X_raw, y_arr, group_arr):
            X_tr = X_raw.iloc[tr_idx] if isinstance(X_raw, pd.DataFrame) else X_raw[tr_idx]
            X_va = X_raw.iloc[va_idx] if isinstance(X_raw, pd.DataFrame) else X_raw[va_idx]
            pipe = Pipeline([
                ("prep", VeriPatternTabularPreprocessor(scale=True, add_missing_indicators=True)),
                ("est", clone(est)),
            ])
            pipe.fit(X_tr, y_arr[tr_idx])
            preds = pipe.predict(X_va)
            sc = float(accuracy_score(y_arr[va_idx], preds)) if is_clf else float(r2_score(y_arr[va_idx], preds))
            fold_scores.append(sc)
        return fold_scores, float(np.mean(fold_scores)), float(np.std(fold_scores))

    cand_results: list[AutoMLCandidateResult] = []
    best_name = ""
    best_est: Any = None
    best_score = float("-inf")
    best_folds: list[float] = []

    for name, fw, est in _build_default_candidates(is_clf, seed=seed, include_optional_gbdt=include_optional_gbdt):
        folds, mean_sc, std_sc = _cv_eval(est)
        cand_results.append(
            AutoMLCandidateResult(
                candidate_name=name,
                framework=fw,
                cv_mean_score=round(mean_sc, 5),
                cv_std_score=round(std_sc, 5),
                hyperparameters=est.get_params(deep=False) if hasattr(est, "get_params") else {},
            )
        )
        if mean_sc > best_score:
            best_score = mean_sc
            best_name = name
            best_est = est
            best_folds = folds

    optimizer_backend = "cv_grid"
    if n_optuna_trials > 0:
        try:
            import optuna
        except ImportError as exc:
            raise ImportError(
                'Optuna hyperparameter search requires `pip install "veripattern[optuna]"`. '
                "Set `n_optuna_trials=0` to use built-in CV candidate selection."
            ) from exc

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        optimizer_backend = "optuna"

        def _objective(trial: Any) -> float:
            if is_clf:
                est_o = RandomForestClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 20, 120),
                    max_depth=trial.suggest_int("max_depth", 2, 10),
                    random_state=seed,
                    n_jobs=1,
                )
            else:
                est_o = RandomForestRegressor(
                    n_estimators=trial.suggest_int("n_estimators", 20, 120),
                    max_depth=trial.suggest_int("max_depth", 2, 10),
                    random_state=seed,
                    n_jobs=1,
                )
            folds_o, mean_o, std_o = _cv_eval(est_o)
            t_name = f"Optuna_RF_trial{trial.number}"
            cand_results.append(
                AutoMLCandidateResult(
                    candidate_name=t_name,
                    framework="optuna+scikit-learn",
                    cv_mean_score=round(mean_o, 5),
                    cv_std_score=round(std_o, 5),
                    hyperparameters=est_o.get_params(deep=False),
                )
            )
            nonlocal best_score, best_name, best_est, best_folds
            if mean_o > best_score:
                best_score = mean_o
                best_name = t_name
                best_est = est_o
                best_folds = folds_o
            return mean_o

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(_objective, n_trials=n_optuna_trials)

    n_trials = len(cand_results)
    deflated = deflated_performance_probability(best_folds, n_trials=n_trials)
    best_pipe = Pipeline([
        ("prep", VeriPatternTabularPreprocessor(scale=True, add_missing_indicators=True)),
        ("est", clone(best_est)),
    ])
    pre_session.fit(best_pipe)
    tr_rep = pre_session.evaluate()
    if evidence_dir is not None:
        pre_session.export_evidence(evidence_dir)

    summary = (
        f"AutoML selected '{best_name}' ({optimizer_backend}, n_trials={n_trials}) | "
        f"CV {metric_name}={best_score:.4f} | DeflatedProb={deflated['deflated_probability']:.3f} | "
        f"{tr_rep.overall_verdict}"
    )
    return AutoMLReport(
        selected_candidate=best_name,
        task_type=eff_task,
        metric_name=metric_name,
        n_trials=n_trials,
        optimizer_backend=optimizer_backend,
        deflated_selection_probability=float(deflated["deflated_probability"]),
        candidates=sorted(cand_results, key=lambda c: c.cv_mean_score, reverse=True),
        training_report=tr_rep,
        summary=summary,
    )
