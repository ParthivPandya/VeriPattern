"""Leakage-aware automatic model building for tabular classification and regression.

Scope: single-table classification and regression, with optional group or time-ordered validation.
Clustering, anomaly detection, forecasting-specific models, images, text and recommendation are not built here.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel, Field
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from veripattern import __version__
from veripattern.data_profile import DatasetProfile, profile_dataset
from veripattern.evidence_card import EvidenceItem, build_evidence_card, render_card_html
from veripattern.model_checks import calibration_check, conformal_interval, robustness_check

Status = Literal["READY", "NEEDS_INPUT", "NO_DEFENSIBLE_MODEL", "BLOCKED"]
MIN_ROWS = 100


class CandidateScore(BaseModel):
    name: str
    cv_mean: float | None
    cv_std: float | None
    accepted: bool
    reason: str


class HoldoutResult(BaseModel):
    metric: str
    value: float
    ci_low: float
    ci_high: float
    baseline_value: float
    extra: dict[str, float]


class AutoModelResult(BaseModel):
    status: Status
    profile: DatasetProfile
    split_strategy: str
    decisions: list[str]
    metric: str
    candidates: list[CandidateScore]
    selected: str | None
    tuned_params: dict[str, Any]
    holdout: HoldoutResult | None
    leakage_assessment: str
    warnings: list[str]
    package_dir: str | None
    checks: dict[str, Any] = Field(default_factory=dict)
    note: str = ("Scores are observed estimates on one untouched holdout. The package is not a claim that the model is "
                 "fair, safe, calibrated for your population or fit for deployment without your own review.")


def _to_object(X: Any) -> pd.DataFrame:
    frame = pd.DataFrame(X).astype(object)
    return frame.where(frame.notna(), np.nan)


def _preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        if scale:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("object", FunctionTransformer(_to_object)),
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, max_categories=30,
                                     sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop")


def _candidates(is_clf: bool, balanced: bool, seed: int) -> list[tuple[str, int, Any, bool, dict[str, Any]]]:
    """(name, complexity rank, estimator, needs scaling, tuning distributions)."""
    weight = {"class_weight": "balanced"} if balanced else {}
    if is_clf:
        return [
            ("logistic_regression", 0, LogisticRegression(max_iter=1000, random_state=seed, **weight), True,
             {"model__C": loguniform(1e-2, 1e2)}),
            ("random_forest", 1, RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1, **weight), False,
             {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 3, 5, 10]}),
            ("hist_gradient_boosting", 2, HistGradientBoostingClassifier(random_state=seed, **weight), False,
             {"model__learning_rate": loguniform(0.03, 0.3), "model__max_leaf_nodes": [8, 15, 31],
              "model__l2_regularization": loguniform(1e-3, 1.0)}),
        ]
    return [
        ("ridge", 0, Ridge(), True, {"model__alpha": loguniform(1e-2, 1e2)}),
        ("random_forest", 1, RandomForestRegressor(n_estimators=150, random_state=seed, n_jobs=1), False,
         {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 3, 5, 10]}),
        ("hist_gradient_boosting", 2, HistGradientBoostingRegressor(random_state=seed), False,
         {"model__learning_rate": loguniform(0.03, 0.3), "model__max_leaf_nodes": [8, 15, 31],
          "model__l2_regularization": loguniform(1e-3, 1.0)}),
    ]


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, fn: Any, seed: int, n: int = 300) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        try:
            values.append(fn(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _fingerprint(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()


def automodel(
    data: pd.DataFrame, target: str, *, groups: str | None = None, time: str | None = None,
    task: Literal["auto", "classification", "regression"] = "auto", seed: int = 42, holdout_fraction: float = 0.2,
    n_splits: int = 5, tune: bool = True, accept_defaults: bool = False, out_dir: Path | None = None,
) -> AutoModelResult:
    """Build, compare, verify and optionally package a model; stop and report instead of guessing when evidence is thin."""
    if groups and time:
        raise ValueError("Combined group and time validation is not supported yet; choose one.")
    if not 0.05 <= holdout_fraction <= 0.5:
        raise ValueError("holdout_fraction must be between 0.05 and 0.5.")
    profile = profile_dataset(data, target, groups=groups, time=time)
    decisions: list[str] = []
    warnings = list(profile.warnings)
    is_clf = (profile.task if task == "auto" else task) == "classification"
    if task != "auto" and task != profile.task:
        decisions.append(f"Task set to {task} by the caller (inferred {profile.task}).")
    metric_label = "r2"

    def finish(status: Status, **kw: Any) -> AutoModelResult:
        result = AutoModelResult(
            status=status, profile=profile, split_strategy=kw.pop("split_strategy", "not_run"), decisions=decisions,
            metric=kw.pop("metric", metric_label), candidates=kw.pop("candidates", []), selected=kw.pop("selected", None),
            tuned_params=kw.pop("tuned_params", {}), holdout=kw.pop("holdout", None),
            leakage_assessment=kw.pop("leakage_assessment", "NOT_EVALUATED"), warnings=warnings, package_dir=None)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "report.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return result

    if profile.questions and not accept_defaults:
        warnings.append("Resolve the questions in the profile or pass accept_defaults=True to proceed with a random split.")
        return finish("NEEDS_INPUT")
    if profile.questions:
        decisions.append("Caller accepted defaults despite open questions: " + " | ".join(profile.questions))

    frame = data.loc[data[target].notna()].reset_index(drop=True)
    if len(frame) < len(data):
        decisions.append(f"Dropped {len(data) - len(frame)} rows with a missing target.")
    if len(frame) < MIN_ROWS:
        warnings.append(f"Only {len(frame)} usable rows; at least {MIN_ROWS} are required to build a defensible model.")
        return finish("NO_DEFENSIBLE_MODEL")

    kinds = {c.name: c.kind for c in profile.columns}
    numeric = [c.name for c in profile.columns if c.used_as_feature and kinds[c.name] == "numeric"]
    categorical = [c.name for c in profile.columns if c.used_as_feature and kinds[c.name] in ("categorical", "boolean")]
    features = numeric + categorical
    if not features:
        warnings.append("No usable feature columns.")
        return finish("NO_DEFENSIBLE_MODEL")

    group_values = None
    time_values = None
    if time:
        stamps = frame[time] if pd.api.types.is_numeric_dtype(frame[time]) else pd.to_datetime(frame[time], errors="coerce")
        if stamps.isna().any():
            raise ValueError(f"The time column {time!r} has missing or unparseable values.")
        order = np.argsort(stamps.to_numpy(), kind="stable")
        frame, stamps = frame.iloc[order].reset_index(drop=True), stamps.iloc[order].reset_index(drop=True)
        cut = int(len(frame) * (1 - holdout_fraction))
        dev_idx, hold_idx = np.arange(cut), np.arange(cut, len(frame))
        time_values = stamps.to_numpy()
        strategy = f"time-ordered: first {cut} rows for development, last {len(hold_idx)} untouched holdout; TimeSeriesSplit CV"
    elif groups:
        if frame[groups].isna().any():
            raise ValueError(f"The group column {groups!r} has missing values.")
        group_values = frame[groups].to_numpy()
        dev_idx, hold_idx = next(GroupShuffleSplit(1, test_size=holdout_fraction, random_state=seed)
                                 .split(frame, groups=group_values))
        strategy = f"grouped by {groups!r}: whole groups held out; GroupKFold CV"
    else:
        strat = frame[target] if is_clf and frame[target].value_counts().min() >= 2 else None
        dev_idx, hold_idx = train_test_split(np.arange(len(frame)), test_size=holdout_fraction, random_state=seed,
                                             stratify=strat)
        strategy = "random rows (no group or time structure declared); " + ("Stratified" if is_clf else "") + "KFold CV"
    decisions.append(f"Validation strategy: {strategy}.")

    X_dev, y_dev = frame.iloc[dev_idx][features], frame.iloc[dev_idx][target].to_numpy()
    X_hold, y_hold = frame.iloc[hold_idx][features], frame.iloc[hold_idx][target].to_numpy()
    g_dev = group_values[dev_idx] if group_values is not None else None

    if is_clf:
        counts = pd.Series(y_dev).value_counts()
        if len(counts) < 2 or counts.min() < 2:
            warnings.append("Development data has fewer than two examples of some class.")
            return finish("NO_DEFENSIBLE_MODEL", split_strategy=strategy)
        splits_n = int(min(n_splits, counts.min()))
    else:
        splits_n = n_splits
    if g_dev is not None:
        splits_n = min(splits_n, len(np.unique(g_dev)))
    if splits_n < 2:
        warnings.append("Not enough groups or class members for cross-validation.")
        return finish("NO_DEFENSIBLE_MODEL", split_strategy=strategy)
    if time:
        splitter: Any = TimeSeriesSplit(n_splits=splits_n)
    elif groups:
        splitter = GroupKFold(n_splits=splits_n)
    else:
        splitter = (StratifiedKFold if is_clf else KFold)(n_splits=splits_n, shuffle=True, random_state=seed)
    splits = list(splitter.split(X_dev, y_dev, g_dev))

    balanced = bool(is_clf and profile.minority_fraction is not None and profile.minority_fraction < 0.2)
    if is_clf:
        scoring, metric_label = ("balanced_accuracy", "balanced_accuracy") if balanced else ("accuracy", "accuracy")
        point = balanced_accuracy_score if balanced else accuracy_score
        if balanced:
            decisions.append("Imbalanced classes: class-weighted models, balanced accuracy as the selection metric.")
    else:
        scoring, point = "r2", r2_score
    decisions.append(f"Selection metric: {metric_label}; models must beat a {'prior' if is_clf else 'mean'} baseline.")

    def pipeline(est: Any, scale: bool) -> Pipeline:
        return Pipeline([("prep", _preprocessor(numeric, categorical, scale)), ("model", est)])

    def cv(pipe: Pipeline) -> np.ndarray:
        return cross_val_score(pipe, X_dev, y_dev, cv=splits, scoring=scoring, n_jobs=1)

    base_est = DummyClassifier(strategy="prior") if is_clf else DummyRegressor(strategy="mean")
    base_scores = cv(pipeline(base_est, False))
    scored: list[tuple[CandidateScore, int, Any, bool, dict[str, Any]]] = []
    for name, rank, est, scale, dist in _candidates(is_clf, balanced, seed):
        try:
            sc = cv(pipeline(est, scale))
        except Exception as exc:  # noqa: BLE001 - a failing candidate is evidence, not a crash
            scored.append((CandidateScore(name=name, cv_mean=None, cv_std=None, accepted=False,
                                          reason=f"failed: {type(exc).__name__}"), rank, est, scale, dist))
            continue
        mean, std = float(sc.mean()), float(sc.std(ddof=1)) if len(sc) > 1 else 0.0
        se = std / np.sqrt(len(sc))
        ok = mean - float(base_scores.mean()) > se
        scored.append((CandidateScore(name=name, cv_mean=round(mean, 4), cv_std=round(std, 4), accepted=ok,
                                      reason="accepted" if ok else "not clearly better than the baseline"),
                       rank, est, scale, dist))
    candidates = [s[0] for s in scored]
    accepted = [s for s in scored if s[0].accepted]
    if not accepted:
        warnings.append("No candidate clearly beat the baseline; no model is offered.")
        return finish("NO_DEFENSIBLE_MODEL", split_strategy=strategy, candidates=candidates)
    best = max(accepted, key=lambda s: s[0].cv_mean or -np.inf)
    best_se = (best[0].cv_std or 0.0) / np.sqrt(splits_n)
    eligible = [s for s in accepted if (s[0].cv_mean or -np.inf) >= (best[0].cv_mean or 0.0) - best_se]
    chosen = min(eligible, key=lambda s: s[1])
    decisions.append(f"Selected {chosen[0].name}: simplest candidate within one standard error of the best CV score.")
    final = pipeline(chosen[2], chosen[3])
    tuned: dict[str, Any] = {}
    cv_estimate = float(chosen[0].cv_mean or 0.0)
    if tune:
        search = RandomizedSearchCV(pipeline(chosen[2], chosen[3]), chosen[4], n_iter=8, cv=splits, scoring=scoring,
                                    random_state=seed, n_jobs=1, refit=True)
        search.fit(X_dev, y_dev)
        if search.best_score_ > cv_estimate:
            cv_estimate = float(search.best_score_)
            final, tuned = search.best_estimator_, {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
            decisions.append(f"Tuning improved CV {metric_label} from {chosen[0].cv_mean} to {search.best_score_:.4f}; "
                             "CV scores are now optimistic, so rely on the holdout.")
        else:
            decisions.append("Tuning did not beat the defaults; defaults kept.")

    leak = "NOT_EVALUATED"
    try:
        from veripattern.audit import audit

        kwargs: dict[str, Any] = {"groups": g_dev} if g_dev is not None else {}
        if time_values is not None:
            kwargs["timestamps"] = time_values[dev_idx]
        report = audit(pipeline(chosen[2], chosen[3]), X_dev, y_dev, profile="fast", n_jobs=1, **kwargs)
        leak = report.leakage_report.overall_assessment
        if report.leakage_report.has_failures:
            warnings.append("The leakage audit found issues with the selected pipeline; see report.json.")
            return finish("BLOCKED", split_strategy=strategy, candidates=candidates, selected=chosen[0].name,
                          tuned_params=tuned, leakage_assessment=leak)
    except Exception as exc:  # noqa: BLE001 - recorded as missing evidence rather than silently skipped
        warnings.append(f"Leakage audit could not run ({type(exc).__name__}: {exc}).")

    final.fit(X_dev, y_dev)
    pred = final.predict(X_hold)
    base_final = pipeline(base_est, False).fit(X_dev, y_dev)
    value, base_value = float(point(y_hold, pred)), float(point(y_hold, base_final.predict(X_hold)))
    low, high = _bootstrap_ci(y_hold, pred, point, seed)
    extra: dict[str, float] = {}
    if is_clf:
        extra["accuracy"] = float(accuracy_score(y_hold, pred))
        if len(np.unique(y_dev)) == 2 and hasattr(final, "predict_proba"):
            positive = final.classes_[1]
            extra["brier_score"] = float(brier_score_loss(y_hold == positive, final.predict_proba(X_hold)[:, 1]))
    else:
        extra["mae"] = float(mean_absolute_error(y_hold, pred))
    holdout = HoldoutResult(metric=metric_label, value=round(value, 4), ci_low=round(low, 4), ci_high=round(high, 4),
                            baseline_value=round(base_value, 4), extra={k: round(v, 4) for k, v in extra.items()})
    gap = abs(cv_estimate - value)
    if gap > max(0.05, 3 * (chosen[0].cv_std or 0.0)):
        warnings.append(f"Holdout {metric_label} differs from the CV estimate by {gap:.3f}; the CV estimate is unreliable here.")
    if value <= base_value:
        warnings.append("The selected model did not beat the baseline on the untouched holdout.")
        return finish("NO_DEFENSIBLE_MODEL", split_strategy=strategy, candidates=candidates, selected=chosen[0].name,
                      tuned_params=tuned, holdout=holdout, leakage_assessment=leak)

    result = finish("READY", split_strategy=strategy, candidates=candidates, selected=chosen[0].name,
                    tuned_params=tuned, holdout=holdout, leakage_assessment=leak)
    result.checks = _run_checks(final, X_hold, y_hold, point, is_clf, seed)
    for name, check in result.checks.items():
        if check.get("passed") is False:
            result.warnings.append(f"Check {name} did not pass; see report.json.")
    uncertainty = result.checks.get("uncertainty")
    if out_dir is not None:
        result.package_dir = str(out_dir)
        _write_package(out_dir, result, final, features, frame[features + [target]], seed, uncertainty)
    return result


PREDICT_PY = '''"""Score a CSV: python predict.py input.csv predictions.csv"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).parent
FEATURES = json.loads((HERE / "reproducibility.json").read_text(encoding="utf-8"))["feature_columns"]


def main() -> None:
    frame = pd.read_csv(sys.argv[1])
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    model = joblib.load(HERE / "model.joblib")
    frame["prediction"] = model.predict(frame[FEATURES])
    frame.to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
'''

SERVE_PY = '''"""Prediction API: uvicorn serve:app.

Set VERIPATTERN_API_KEY and send it as the X-API-Key header. Without a key the API refuses requests unless
VERIPATTERN_ALLOW_ANONYMOUS=1 is set (local use only). Requires fastapi and uvicorn.
"""
import hmac
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException

HERE = Path(__file__).parent
FEATURES = json.loads((HERE / "reproducibility.json").read_text(encoding="utf-8"))["feature_columns"]
MODEL = joblib.load(HERE / "model.joblib")
INTERVAL_FILE = HERE / "uncertainty.json"
HALF_WIDTH = json.loads(INTERVAL_FILE.read_text(encoding="utf-8"))["half_width"] if INTERVAL_FILE.exists() else None
MAX_ROWS = int(os.environ.get("VERIPATTERN_MAX_ROWS", "1000"))
app = FastAPI(title="VeriPattern model")


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("VERIPATTERN_API_KEY")
    if not expected:
        if os.environ.get("VERIPATTERN_ALLOW_ANONYMOUS") == "1":
            return
        raise HTTPException(status_code=503, detail="Set VERIPATTERN_API_KEY to enable predictions.")
    if x_api_key is None or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "features": FEATURES}


@app.post("/predict", dependencies=[Depends(require_key)])
def predict(records: list[dict]) -> dict:
    if len(records) > MAX_ROWS:
        raise HTTPException(status_code=413, detail=f"At most {MAX_ROWS} records per request.")
    frame = pd.DataFrame(records)
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required columns: {missing}")
    X = frame[FEATURES]
    pred = MODEL.predict(X)
    out: dict = {"predictions": pred.tolist()}
    if hasattr(MODEL, "predict_proba"):
        out["classes"] = MODEL.classes_.tolist()
        out["probabilities"] = MODEL.predict_proba(X).tolist()
    if HALF_WIDTH is not None:
        out["interval_90"] = [[float(p) - HALF_WIDTH, float(p) + HALF_WIDTH] for p in pred]
    return out
'''


def _run_checks(model: Any, X: pd.DataFrame, y: np.ndarray, point: Any, is_clf: bool, seed: int) -> dict[str, Any]:
    checks: dict[str, Any] = {"robustness": robustness_check(model, X, y, point, higher_is_better=True, seed=seed)}
    if is_clf:
        calibration = calibration_check(model, X, y)
        if calibration is not None:
            checks["calibration"] = calibration
    else:
        interval = conformal_interval(model, X, y, seed=seed)
        if interval is not None:
            checks["uncertainty"] = interval
    return checks


def _check_items(checks: dict[str, Any]) -> list[EvidenceItem]:
    def item(section: str, name: str, key: str, detail: str) -> EvidenceItem:
        check = checks.get(key)
        if check is None:
            return EvidenceItem(section=section, name=name, status="not_evaluated")
        passed = check.get("passed")
        status = "verified" if passed is not False else "failed"
        return EvidenceItem(section=section, name=name, status=status, detail=detail.format(**check))

    return [
        item("robustness", "stress_tests", "robustness",
             "worst relative degradation {worst_relative_degradation} (tolerance {tolerance})"),
        item("robustness", "expected_calibration_error", "calibration", "ECE {expected_calibration_error}"),
        item("robustness", "conformal_interval", "uncertainty",
             "half-width {half_width:.4g}, coverage {observed_coverage_on_verification_half}"),
    ]


def _write_package(out: Path, result: AutoModelResult, model: Pipeline, features: list[str],
                   used: pd.DataFrame, seed: int, uncertainty: dict[str, Any] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if uncertainty is not None:
        (out / "uncertainty.json").write_text(json.dumps(uncertainty, indent=2) + "\n", encoding="utf-8")
    joblib.dump(model, out / "model.joblib")
    (out / "predict.py").write_text(PREDICT_PY, encoding="utf-8")
    (out / "serve.py").write_text(SERVE_PY, encoding="utf-8")
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                "numpy": np.__version__, "joblib": joblib.__version__, "veripattern": __version__}
    repro = {"feature_columns": features, "target": result.profile.target, "seed": seed, "versions": versions,
             "data_sha256": _fingerprint(used), "split_strategy": result.split_strategy,
             "command": " ".join(sys.argv)}
    (out / "reproducibility.json").write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    h = result.holdout
    if h is None:
        raise ValueError("A package requires holdout results.")
    (out / "requirements.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in versions.items() if k in ("scikit-learn", "pandas", "numpy", "joblib")) + "\n",
        encoding="utf-8")
    (out / "MODEL_CARD.md").write_text("\n".join([
        f"# Model card: {result.selected}", "",
        f"- Task: {result.profile.task}; target `{result.profile.target}`; {len(features)} input columns.",
        f"- Validation: {result.split_strategy}.",
        (f"- Untouched holdout {h.metric}: **{h.value}** (95% bootstrap interval {h.ci_low} to {h.ci_high}); "
         f"baseline {h.baseline_value}. Other metrics: {h.extra}."),
        f"- Leakage audit assessment: {result.leakage_assessment}.",
        f"- Tuned parameters: {result.tuned_params or 'defaults'}.", "",
        "## Decisions made automatically", *[f"- {d}" for d in result.decisions], "",
        "## Warnings", *([f"- {w}" for w in result.warnings] or ["- none"]), "",
        "## Not evaluated", "- Fairness across subgroups and drift behaviour. Robustness, calibration and uncertainty are in report.json under `checks`.",
        "- Intended use and population: not specified; the author must add them before relying on this model.", "",
        "## Deployment", "- `pip install -r requirements.txt`; score a file with `python predict.py in.csv out.csv`.",
        "- `serve.py` is a minimal API template; add authentication, input limits and monitoring before exposing it.",
        "- `model.joblib` is a pickle: load only files whose SHA-256 matches `checksums.sha256`, in a matching environment.",
        "", result.note, ""]), encoding="utf-8")
    items = [
        EvidenceItem(section="training", name="selected_model", status="verified", detail=str(result.selected)),
        EvidenceItem(section="dataset", name="data_sha256", status="verified", detail=repro["data_sha256"]),
        EvidenceItem(section="validation", name="split_strategy", status="verified", detail=result.split_strategy),
        EvidenceItem(section="performance", name=f"holdout_{h.metric}", status="verified",
                     detail=f"{h.value} [{h.ci_low}, {h.ci_high}] vs baseline {h.baseline_value}"),
        EvidenceItem(section="reproducibility", name="versions_and_seed", status="verified",
                     detail=json.dumps({**versions, "seed": seed})),
        EvidenceItem(section="leakage", name="leakage_audit",
                     status="verified" if result.leakage_assessment != "NOT_EVALUATED" else "not_evaluated",
                     detail=result.leakage_assessment),
        *_check_items(result.checks),
        EvidenceItem(section="fairness", name="subgroup_evaluation", status="not_evaluated"),
    ]
    card = build_evidence_card(str(result.selected), __version__, items, artifact=out / "model.joblib")
    (out / "evidence_card.json").write_text(card.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out / "evidence_card.html").write_text(render_card_html(card), encoding="utf-8")
    (out / "report.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir())
             if p.is_file() and p.name != "checksums.sha256"]
    (out / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
