"""ML dataset readiness checks. Findings are labelled *confirmed* (a verifiable fact about the data) or *heuristic*
(a pattern that deserves investigation). Nothing here fits preprocessing on evaluation data and no rows or features are
ever removed automatically."""

from __future__ import annotations

import itertools
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from veripattern.core.exceptions import ConfigurationError
from veripattern.inference.discovery import _to_table
from veripattern.quality.jsonable import to_jsonable
from veripattern.quality.results import ResultBuilder, Severity, ValidationIssue, ValidationResult
from veripattern.quality.table import Table
from veripattern.quality.values import is_empty, is_missing

TASKS = ("classification", "regression", "time_series", "unsupervised")
_ID_HINT = ("id", "uuid", "guid", "key", "index", "idx", "hash")


@dataclass(frozen=True)
class MLConfig:
    min_rows: int = 100
    rows_per_feature: float = 10.0  # rule of thumb for regression, flagged as heuristic
    imbalance_warn: float = 0.10  # minority share below which imbalance is mentioned
    rare_class_count: int = 5
    near_constant: float = 0.999
    correlation: float = 0.95
    leakage_purity: float = 0.99
    leakage_corr: float = 0.98
    high_cardinality: int = 50
    scale_ratio: float = 1e6
    max_feature_pairs: int = 400

    def __post_init__(self) -> None:
        if self.min_rows < 1:
            raise ConfigurationError("min_rows must be at least 1.")


class MLReadinessReport:
    """Findings plus context. ``ready`` is False only when an error- or critical-level finding exists."""

    def __init__(self, result: ValidationResult, context: dict[str, Any]) -> None:
        self.result = result
        self.context = context

    @property
    def issues(self) -> list[ValidationIssue]:
        return self.result.issues

    @property
    def ready(self) -> bool:
        return self.result.valid

    @property
    def confirmed(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.evidence.get("kind") == "confirmed"]

    @property
    def heuristic(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.evidence.get("kind") == "heuristic"]

    def by_code(self, code: str) -> list[ValidationIssue]:
        return [i for i in self.issues if i.code == code]

    @property
    def summary(self) -> dict[str, Any]:
        return {**self.context, "ready": self.ready, "errors": self.result.errors, "warnings": self.result.warnings, "infos": self.result.infos,
                "confirmed": len(self.confirmed), "heuristic": len(self.heuristic), "issues_by_code": dict(sorted(self.result.issues_by_code.items()))}  # fmt: skip

    def format(self) -> str:
        c = self.context
        lines = [f"ML readiness ({c.get('task')}): {'READY' if self.ready else 'NOT READY'} - {c.get('rows')} rows, {c.get('features')} features"
                 + (f", target={c['target']}" if c.get("target") else ""), ""]  # fmt: skip
        for i in self.issues:
            tag = i.evidence.get("kind", "?")
            where = f" [{i.column}]" if i.column else ""
            lines.append(f"[{i.severity.value}/{tag}] {i.code}{where}: {i.message}")
            steps = i.evidence.get("investigate")
            if steps:
                lines.append("    investigate: " + "; ".join(steps))
        lines += ["", "Heuristic findings indicate things to investigate, not proof of a problem. Correlation does not prove leakage."]
        return "\n".join(lines)

    def show(self) -> None:
        print(self.format())

    def to_dict(self) -> dict[str, Any]:
        return {"summary": to_jsonable(self.summary), "issues": [i.to_dict() for i in self.issues]}

    def to_json(self) -> str:
        import json

        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)

    def to_html(self) -> str:
        from veripattern.reporting.html import esc, page, table_html

        rows = [(i.severity.value, i.evidence.get("kind"), i.code, i.column, i.message, "; ".join(i.evidence.get("investigate", []))) for i in self.issues]
        status = '<span class="ok">READY</span>' if self.ready else '<span class="bad">NOT READY</span>'
        body = f"<p>{status} &mdash; {esc(self.context)}</p>"
        body += table_html(["severity", "kind", "code", "column", "message", "investigate"], rows)
        body += '<p class="muted">Heuristic findings indicate things to investigate, not proof of a problem.</p>'
        return page("VeriPattern ML readiness report", body)

    def _repr_html_(self) -> str:
        return self.to_html()

    def __repr__(self) -> str:
        return f"MLReadinessReport(ready={self.ready}, errors={self.result.errors}, warnings={self.result.warnings}, infos={self.result.infos})"


class _Reporter:
    def __init__(self) -> None:
        self.builder = ResultBuilder(max_issues=500, sample_limit=50)

    def add(self, code: str, severity: Severity, kind: str, message: str, column: str | None = None, investigate: Iterable[str] = (), **evidence: Any) -> None:
        self.builder.note_rule(code)
        self.builder.add(ValidationIssue(code, message, severity, rule_id=code, column=column, source="ml", evidence={"kind": kind, "investigate": list(investigate), **evidence}, recommendation="; ".join(investigate) or None))

    def build(self, n: int) -> ValidationResult:
        return self.builder.build(total_records=n, kind="dataset", source="ml")


# helpers -------------------------------------------------------------------------------------------------------------------
def _norm_input(data: Any, target: Any) -> tuple[Table, str | None]:
    if isinstance(target, str) or target is None:
        return _to_table(data) if not isinstance(data, Table) else data, target
    values = list(target.tolist() if hasattr(target, "tolist") else target)
    if hasattr(data, "shape") and getattr(data, "ndim", 0) == 2 and not hasattr(data, "columns"):
        cols = {f"x{j}": [row[j] for row in data.tolist()] for j in range(data.shape[1])}
        table = Table.from_columns({**cols, "target": values})
    else:
        base = _to_table(data) if not isinstance(data, Table) else data
        table = Table.from_columns({**{c: base.column(c) for c in base.columns}, "target": values})
    return table, "target"


def _kind(values: list[Any]) -> str:
    present = [v for v in values if not is_missing(v) and not is_empty(v)]
    if not present:
        return "empty"
    types = {type(v).__name__ for v in present}
    if all(isinstance(v, bool) for v in present):
        return "boolean"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) or type(v).__name__.startswith(("int", "float")) for v in present):
        return "numeric"
    if all(isinstance(v, str) for v in present):
        return "text"
    if all(type(v).__name__ in {"datetime", "date", "Timestamp"} for v in present):
        return "datetime"
    if any(isinstance(v, (list, dict, set, tuple)) for v in present):
        return "nested"
    return "mixed" if len(types) > 1 else "other"


def _floats(values: list[Any]) -> list[float]:
    out = []
    for v in values:
        if is_missing(v) or is_empty(v) or isinstance(v, bool):
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


_NUMERIC_TEXT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?|[-+]?\.[0-9]+")
_INTEGER_TEXT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")


def _typed_csv(table: Table) -> Table:
    """CSV/TSV cells are all text, so numeric columns must be typed before kind-specific checks.

    Columns whose every non-empty value is a plain decimal number (no leading zeros, so identifiers such as ZIP codes stay
    text) become ``int``/``float``. Tables that already carry types (DataFrames, JSON, records) are returned unchanged.
    """
    if table.origin not in {"csv", "tsv", "csv-chunk"}:
        return table
    loaders = []
    for i, name in enumerate(table.names):
        col = table._column_at(i)
        texts = [v for v in col if isinstance(v, str) and v.strip() != ""]
        convert = bool(texts) and all(isinstance(v, str) for v in col if not is_missing(v)) and all(_NUMERIC_TEXT.fullmatch(v.strip()) for v in texts)
        if convert:
            integer = all(_INTEGER_TEXT.fullmatch(v.strip()) for v in texts)
            col = [None if is_missing(v) or v.strip() == "" else (int(v) if integer else float(v)) for v in col]
        loaders.append(lambda c=col: c)
    return Table(list(table.names), loaders, table.n_rows, origin=table.origin)


def _name_tokens(name: str) -> list[str]:
    """Lower-case word tokens of a column name (snake_case, kebab-case, spaces and camelCase)."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _id_like_name(col: str, ids: set[str]) -> bool:
    return col in ids or any(t in _ID_HINT for t in _name_tokens(col))


def _is_increasing(values: list[float]) -> bool:
    return all(a < b for a, b in itertools.pairwise(values))


def _key(v: Any) -> Any:
    if is_missing(v):
        return ("<missing>",)
    try:
        hash(v)
        return v
    except TypeError:
        return repr(v)


def _row_keys(table: Table, cols: list[str]) -> list[tuple[Any, ...]]:
    data = [table.column(c) for c in cols]
    return [tuple(_key(d[i]) for d in data) for i in range(table.n_rows)]


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    try:
        return statistics.correlation(xs, ys)
    except statistics.StatisticsError:
        return None


# single dataset ------------------------------------------------------------------------------------------------------------
def check_dataset(
    data: Any,
    target: Any = None,
    *,
    task: str = "classification",
    time_column: str | None = None,
    id_columns: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    config: MLConfig | None = None,
) -> MLReadinessReport:
    """Check whether a dataset looks ready for ML. ``target`` is a column name, or an array-like when ``data`` is ``X``.

    ``task``: ``classification``, ``regression``, ``time_series`` (needs ``time_column``) or ``unsupervised``.
    """
    if task not in TASKS:
        raise ConfigurationError(f"task must be one of {TASKS}, got {task!r}.")
    cfg = config or MLConfig()
    table, target = _norm_input(data, target)
    table = _typed_csv(table)
    if task in {"classification", "regression"} and target is None:
        raise ConfigurationError(f"task={task!r} needs a target column name (or an array-like y).")
    if task == "unsupervised":
        target = None
    if target is not None and not table.has_column(target):
        raise ConfigurationError(f"Target column {target!r} not found. Available: {table.columns}")
    if task == "time_series" and (time_column is None or not table.has_column(time_column)):
        raise ConfigurationError("task='time_series' needs time_column=<name of an existing column>.")
    skip = set(exclude or []) | ({target} if target else set()) | ({time_column} if time_column else set())
    ids = set(id_columns or [])
    features = [c for c in table.columns if c not in skip]
    rep = _Reporter()
    n = table.n_rows
    context = {"task": task, "rows": n, "features": len(features), "target": target}

    if n == 0 or not features and task == "unsupervised":
        rep.add("EMPTY_DATASET", Severity.CRITICAL, "confirmed", "The dataset has no rows or no feature columns.", investigate=["Check the data loading step and filters."])
        return MLReadinessReport(rep.build(n), context)
    if n < cfg.min_rows:
        rep.add("INSUFFICIENT_SAMPLES", Severity.WARNING, "heuristic", f"Only {n} rows (minimum suggested {cfg.min_rows}); estimates will be noisy.", investigate=["Collect more data or use repeated cross-validation and report uncertainty."], rows=n)
    if task == "regression" and features and n < cfg.rows_per_feature * len(features):
        rep.add("FEW_ROWS_PER_FEATURE", Severity.INFO, "heuristic", f"{n} rows for {len(features)} features (< {cfg.rows_per_feature:g} rows per feature, a rule of thumb).", investigate=["Consider regularisation or feature selection inside cross-validation."])

    kinds = {c: _kind(table.column(c)) for c in features}
    for col in features:
        _check_feature(rep, table, col, kinds[col], cfg, ids)
    if target is not None:
        _check_target(rep, table, target, task, cfg)
    if features:
        _check_rows(rep, table, features, target, cfg)
        _check_correlations(rep, table, [c for c in features if kinds[c] == "numeric"], cfg)
        _check_scales(rep, table, [c for c in features if kinds[c] == "numeric"], cfg)
    if target is not None:
        _check_leakage(rep, table, target, features, kinds, task, cfg)
    if task == "time_series":
        _check_time(rep, table, time_column)  # type: ignore[arg-type]
    return MLReadinessReport(rep.build(n), context)


def _check_feature(rep: _Reporter, table: Table, col: str, kind: str, cfg: MLConfig, ids: set[str]) -> None:
    values = table.column(col)
    n = len(values)
    present = [v for v in values if not is_missing(v) and not is_empty(v)]
    miss = n - len(present)
    if kind == "empty":
        rep.add("EMPTY_FEATURE", Severity.WARNING, "confirmed", "The feature has no usable values.", col, ["Drop the column or fix the upstream extraction."])
        return
    if miss:
        rep.add("MISSING_VALUES", Severity.INFO, "confirmed", f"{miss / n:.1%} of values are missing.", col, ["Decide on imputation inside the training fold only."], missing=miss)
    if kind in {"nested", "mixed", "other"}:
        rep.add("UNSUPPORTED_DTYPE", Severity.WARNING, "confirmed", f"The column holds {kind} values that most estimators cannot consume directly.", col, ["Convert to numeric/categorical features or exclude the column."])
        return
    counts = Counter(_key(v) for v in present)
    distinct = len(counts)
    top_share = counts.most_common(1)[0][1] / len(present)
    if distinct == 1:
        rep.add("CONSTANT_FEATURE", Severity.WARNING, "confirmed", "The feature has a single value and carries no information.", col, ["Remove it from the feature set."])
    elif top_share >= cfg.near_constant:
        rep.add("NEAR_CONSTANT_FEATURE", Severity.INFO, "heuristic", f"One value accounts for {top_share:.2%} of rows.", col, ["Check whether the rare values matter before dropping."])
    if kind == "numeric":
        nums = _floats(present)
        bad = [v for v in nums if not math.isfinite(v)]
        if bad:
            rep.add("NON_FINITE_VALUES", Severity.ERROR, "confirmed", f"{len(bad)} infinite value(s); most estimators fail or misbehave.", col, ["Replace infinities explicitly (e.g. clip or flag)."], count=len(bad))
        finite = sorted(v for v in nums if math.isfinite(v))
        if len(finite) >= 8:
            q1, q3 = finite[len(finite) // 4], finite[(3 * len(finite)) // 4]
            iqr = q3 - q1
            if iqr > 0:
                out = sum(1 for v in finite if v < q1 - 3 * iqr or v > q3 + 3 * iqr)
                if out / len(finite) >= 0.01:
                    rep.add("POTENTIAL_OUTLIERS", Severity.INFO, "heuristic", f"{out} value(s) ({out / len(finite):.1%}) lie beyond 3 IQR from the quartiles.", col, ["Inspect before clipping; outliers may be genuine."], count=out)
        if distinct == len(present) and len(present) >= 20 and all(float(v).is_integer() for v in finite) and _is_increasing(nums) and _id_like_name(col, ids):
            rep.add("IDENTIFIER_LIKE", Severity.WARNING, "heuristic", "Unique, increasing integers with an identifier-like name; likely a row id or index.", col, ["Exclude identifiers from the features (they can leak ordering/leaks)."])
    if kind in {"text", "boolean"}:
        ratio = distinct / len(present)
        name_hint = _id_like_name(col, ids)
        if kind == "text" and ratio >= 0.95 and len(present) >= 20:
            rep.add("IDENTIFIER_LIKE", Severity.WARNING, "heuristic", f"{ratio:.0%} of values are unique; likely an identifier or free text.", col, ["Exclude identifiers; use text-specific features for free text."], unique_ratio=round(ratio, 4))
        elif name_hint and ratio > 0.5:
            rep.add("IDENTIFIER_LIKE", Severity.INFO, "heuristic", "The name suggests an identifier and most values are distinct.", col, ["Confirm the column is not an entity key."])
        elif kind == "text" and distinct > cfg.high_cardinality:
            rep.add("HIGH_CARDINALITY", Severity.INFO, "confirmed", f"{distinct} distinct categories; one-hot encoding would be wide.", col, ["Use target-aware encoding inside cross-validation, hashing, or grouping of rare levels."], distinct=distinct)
        if kind == "text":
            groups: dict[str, set[str]] = defaultdict(set)
            for v in counts:
                if isinstance(v, str):
                    groups[v.strip().lower()].add(v)
            variants = {k: sorted(vs) for k, vs in groups.items() if len(vs) > 1}
            if variants:
                rep.add("INCONSISTENT_CATEGORIES", Severity.WARNING, "confirmed", f"{len(variants)} category(ies) differ only by case or whitespace.", col, ["Normalise categories before splitting, using rules that do not depend on the evaluation data."], groups=len(variants))


def _check_target(rep: _Reporter, table: Table, target: str, task: str, cfg: MLConfig) -> None:
    values = table.column(target)
    n = len(values)
    present = [v for v in values if not is_missing(v) and not is_empty(v)]
    miss = n - len(present)
    if miss:
        rep.add("MISSING_TARGET", Severity.ERROR if miss / n >= 0.5 else Severity.WARNING, "confirmed", f"{miss} row(s) ({miss / n:.1%}) have no target value.", target, ["Remove or relabel unlabeled rows explicitly; they are not dropped automatically."], missing=miss)
    if not present:
        rep.add("EMPTY_TARGET", Severity.CRITICAL, "confirmed", "The target has no values.", target)
        return
    if task == "regression":
        nums = _floats(present)
        if len(nums) < len(present):
            rep.add("NON_NUMERIC_TARGET", Severity.ERROR, "confirmed", "A regression target must be numeric.", target, ["Check the task type or clean the target."])
        elif len({*nums}) == 1:
            rep.add("CONSTANT_TARGET", Severity.ERROR, "confirmed", "The target is constant.", target)
        elif any(not math.isfinite(v) for v in nums):
            rep.add("NON_FINITE_TARGET", Severity.ERROR, "confirmed", "The target contains infinite values.", target)
        elif len(nums) > 8 and statistics.pstdev(nums) > 0:
            mean, sd = statistics.fmean(nums), statistics.pstdev(nums)
            skew = sum(((v - mean) / sd) ** 3 for v in nums) / len(nums)
            if abs(skew) > 3:
                rep.add("SKEWED_TARGET", Severity.INFO, "heuristic", f"Target skewness is {skew:.1f}; consider a transform or robust loss.", target, ["Evaluate with metrics suited to heavy tails."])
        return
    counts = Counter(_key(v) for v in present)
    if len(counts) == 1:
        rep.add("SINGLE_CLASS", Severity.ERROR, "confirmed", "Only one class is present.", target, ["Classification needs at least two classes."])
        return
    total = len(present)
    share = min(counts.values()) / total
    if share < cfg.imbalance_warn:
        rep.add("CLASS_IMBALANCE", Severity.WARNING if share < 0.02 else Severity.INFO, "heuristic", f"Smallest class holds {share:.1%} of rows. Imbalance can be legitimate (rare events).", target, ["Use stratified splits and metrics such as PR-AUC/recall; do not rebalance the evaluation data."], class_shares={str(k): round(v / total, 4) for k, v in counts.most_common(10)})
    rare = {str(k): v for k, v in counts.items() if v < cfg.rare_class_count}
    if rare:
        rep.add("RARE_CLASSES", Severity.WARNING, "confirmed", f"{len(rare)} class(es) have fewer than {cfg.rare_class_count} rows; stratified splitting/cross-validation may fail.", target, ["Merge, collect more examples or exclude those classes deliberately."], classes=rare)


def _check_rows(rep: _Reporter, table: Table, features: list[str], target: str | None, cfg: MLConfig) -> None:
    fkeys = _row_keys(table, features)
    full = list(zip(fkeys, [_key(v) for v in table.column(target)] if target else [None] * len(fkeys), strict=True))
    dup_full = len(full) - len(set(full))
    if dup_full:
        rep.add("DUPLICATE_RECORDS", Severity.WARNING, "confirmed", f"{dup_full} row(s) exactly duplicate another row (features{' and target' if target else ''}).", investigate=["Deduplicate before splitting, otherwise copies land on both sides of the split."], count=dup_full)
    if target is not None:
        groups: dict[tuple[Any, ...], set[Any]] = defaultdict(set)
        sizes: Counter[tuple[Any, ...]] = Counter()
        for fk, t in full:
            groups[fk].add(t)
            sizes[fk] += 1
        dup_features = sum(c - 1 for c in sizes.values() if c > 1) - dup_full
        if dup_features > 0:
            rep.add("DUPLICATE_FEATURE_VECTORS", Severity.INFO, "confirmed", f"{dup_features} additional row(s) share a feature vector with another row but have a different target value.", investigate=["Check label noise or missing features."], count=dup_features)
        conflicts = sum(1 for fk, ts in groups.items() if len(ts) > 1)
        if conflicts:
            rep.add("CONFLICTING_LABELS", Severity.WARNING, "confirmed", f"{conflicts} distinct feature vector(s) appear with more than one target value.", investigate=["Review label quality or add distinguishing features."], vectors=conflicts)


def _check_scales(rep: _Reporter, table: Table, numeric: list[str], cfg: MLConfig) -> None:
    spreads: dict[str, float] = {}
    for col in numeric:
        finite = [v for v in _floats(table.column(col)) if math.isfinite(v)]
        if len(finite) > 2:
            sd = statistics.pstdev(finite)
            if sd > 0:
                spreads[col] = sd
    if len(spreads) >= 2:
        widest, narrowest = max(spreads, key=spreads.get), min(spreads, key=spreads.get)  # type: ignore[arg-type]
        ratio = spreads[widest] / spreads[narrowest]
        if ratio > cfg.scale_ratio:
            rep.add("EXTREME_SCALE", Severity.INFO, "heuristic", f"Feature spreads differ by a factor of {ratio:.1e} ({widest!r} vs {narrowest!r}); scale-sensitive models may need standardisation.", widest, ["Standardise inside the training fold."], other=narrowest, ratio=ratio)


def _check_correlations(rep: _Reporter, table: Table, numeric: list[str], cfg: MLConfig) -> None:
    pairs = 0
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            if pairs >= cfg.max_feature_pairs:
                rep.add("CORRELATION_CHECK_LIMITED", Severity.INFO, "confirmed", f"Pairwise correlation was limited to {cfg.max_feature_pairs} pairs.")
                return
            pairs += 1
            xs, ys = [], []
            for x, y in zip(table.column(a), table.column(b), strict=True):
                if not is_missing(x) and not is_missing(y) and not isinstance(x, bool):
                    try:
                        fx, fy = float(x), float(y)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fx) and math.isfinite(fy):
                        xs.append(fx)
                        ys.append(fy)
            r = _pearson(xs, ys)
            if r is not None and abs(r) >= cfg.correlation:
                rep.add("HIGHLY_CORRELATED_FEATURES", Severity.INFO, "heuristic", f"{a!r} and {b!r} are highly correlated (r={r:.3f}).", a, ["Consider dropping or combining one (inside cross-validation)."], other=b, r=round(r, 4))


def _check_leakage(rep: _Reporter, table: Table, target: str, features: list[str], kinds: dict[str, str], task: str, cfg: MLConfig) -> None:
    y = table.column(target)
    ykeys = [_key(v) for v in y]
    for col in features:
        x = table.column(col)
        if kinds[col] in {"nested", "mixed", "other", "empty"}:
            continue
        if [_key(v) for v in x] == ykeys:
            rep.add("TARGET_COPY", Severity.CRITICAL, "confirmed", "The feature is identical to the target.", col, ["Remove it; the model would learn nothing but the copy."])
            continue
        if _name_tokens(target) and set(_name_tokens(target)) <= set(_name_tokens(col)) and col != target:
            rep.add("TARGET_NAME_OVERLAP", Severity.INFO, "heuristic", f"The name contains the target name {target!r}; it may be derived from the target.", col, ["Confirm the feature is available at prediction time."])
        pairs = [(a, b) for a, b in zip(x, y, strict=True) if not is_missing(a) and not is_missing(b)]
        if len(pairs) < 20:
            continue
        if task == "regression" and kinds[col] == "numeric":
            try:
                xs = [float(a) for a, _ in pairs]
                ys = [float(b) for _, b in pairs]
            except (TypeError, ValueError):
                continue
            r = _pearson(xs, ys) if all(map(math.isfinite, xs + ys)) else None
            if r is not None and abs(r) >= cfg.leakage_corr:
                rep.add("POSSIBLE_TARGET_LEAKAGE", Severity.WARNING, "heuristic", f"Near-perfect linear association with the target (r={r:.3f}). Association alone does not prove leakage.", col, ["Check how the feature is produced and whether it exists at prediction time."], r=round(r, 4))
        elif task == "classification":
            by_value: dict[Any, Counter[Any]] = defaultdict(Counter)
            for a, b in pairs:
                by_value[_key(a)][_key(b)] += 1
            distinct = len(by_value)
            if 1 < distinct <= len(pairs) * 0.5:
                purity = sum(max(c.values()) for c in by_value.values()) / len(pairs)
                base = max(Counter(_key(b) for _, b in pairs).values()) / len(pairs)
                if purity >= cfg.leakage_purity and purity - base >= 0.02:
                    rep.add("POSSIBLE_TARGET_LEAKAGE", Severity.WARNING, "heuristic", f"Feature values almost determine the class (purity {purity:.1%} vs baseline {base:.1%}). This can also be a genuine strong predictor.", col, ["Check how the feature is produced and whether it exists at prediction time."], purity=round(purity, 4))
            elif distinct > len(pairs) * 0.5 and kinds[col] == "numeric":
                xs = [float(a) for a, _ in pairs]
                classes = sorted({_key(b) for _, b in pairs}, key=repr)
                if len(classes) == 2 and all(map(math.isfinite, xs)):
                    ys2 = [1.0 if _key(b) == classes[1] else 0.0 for _, b in pairs]
                    r = _pearson(xs, ys2)
                    if r is not None and abs(r) >= cfg.leakage_corr:
                        rep.add("POSSIBLE_TARGET_LEAKAGE", Severity.WARNING, "heuristic", f"Near-perfect point-biserial association with the target (r={r:.3f}). Association alone does not prove leakage.", col, ["Check how the feature is produced and whether it exists at prediction time."], r=round(r, 4))


def _check_time(rep: _Reporter, table: Table, time_col: str) -> None:
    values = table.column(time_col)
    present = [v for v in values if not is_missing(v)]
    if len(present) < len(values):
        rep.add("MISSING_TIMESTAMPS", Severity.ERROR, "confirmed", f"{len(values) - len(present)} row(s) have no timestamp.", time_col, ["Time-series validation needs complete timestamps."])
    stamps = _as_comparable(present)
    if stamps is None:
        rep.add("UNPARSEABLE_TIMESTAMPS", Severity.ERROR, "confirmed", "Timestamps could not be compared (mixed types or unparseable text).", time_col, ["Parse timestamps explicitly (ISO 8601 recommended)."])
        return
    if stamps != sorted(stamps):
        rep.add("UNSORTED_TIME", Severity.WARNING, "confirmed", "Rows are not in chronological order.", time_col, ["Sort by time before building windows; use a time-aware split, not a random one."])
    if len(set(stamps)) != len(stamps):
        rep.add("DUPLICATE_TIMESTAMPS", Severity.INFO, "confirmed", f"{len(stamps) - len(set(stamps))} duplicate timestamp(s).", time_col, ["Confirm whether several entities share a clock or rows are duplicated."])
    ordered = sorted(set(stamps))
    if len(ordered) > 3:
        gaps = [b - a for a, b in itertools.pairwise(ordered)]
        try:
            secs = [g.total_seconds() if hasattr(g, "total_seconds") else float(g) for g in gaps]
        except (TypeError, ValueError):
            return
        med = statistics.median(secs)
        if med > 0 and max(secs) > 5 * med:
            rep.add("IRREGULAR_INTERVALS", Severity.INFO, "heuristic", "Gaps between observations vary widely (largest gap > 5x the median).", time_col, ["Check for missing periods before using lag features."])


def _as_comparable(values: list[Any]) -> list[Any] | None:
    import datetime as dt

    out: list[Any] = []
    for v in values:
        if isinstance(v, dt.datetime):
            out.append(v.replace(tzinfo=None) if v.tzinfo else v)
        elif isinstance(v, dt.date):
            out.append(dt.datetime.combine(v, dt.time()))
        elif isinstance(v, str):
            try:
                parsed = dt.datetime.fromisoformat(v.strip())
            except ValueError:
                return None
            out.append(parsed.replace(tzinfo=None) if parsed.tzinfo else parsed)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(v)
        else:
            return None
    kinds = {type(o).__name__ for o in out}
    return out if len(kinds) <= 1 else None


# splits --------------------------------------------------------------------------------------------------------------------
def compare_splits(
    train: Any,
    test: Any,
    target: str | None = None,
    *,
    validation: Any = None,
    id_columns: Iterable[str] | None = None,
    time_column: str | None = None,
    task: str = "classification",
    config: MLConfig | None = None,
) -> MLReadinessReport:
    """Compare train/test(/validation) splits: overlap, schema consistency, label and feature shift, chronology.

    The training split is only *summarised* (fingerprint); no preprocessing is fitted and the evaluation split is never
    used to learn anything.
    """
    cfg = config or MLConfig()
    splits: dict[str, Table] = {"train": _typed_csv(_to_table(train) if not isinstance(train, Table) else train), "test": _typed_csv(_to_table(test) if not isinstance(test, Table) else test)}
    if validation is not None:
        splits["validation"] = _typed_csv(_to_table(validation) if not isinstance(validation, Table) else validation)
    rep = _Reporter()
    train_t = splits["train"]
    ids = list(id_columns or [])
    feature_cols = [c for c in train_t.columns if c != target and c != time_column and c not in ids]
    context = {"task": task, "rows": {k: t.n_rows for k, t in splits.items()}, "features": len(feature_cols), "target": target}
    for name, t in splits.items():
        if t.n_rows == 0:
            rep.add("EMPTY_SPLIT", Severity.CRITICAL, "confirmed", f"The {name} split has no rows.")
    if any(t.n_rows == 0 for t in splits.values()):
        return MLReadinessReport(rep.build(sum(t.n_rows for t in splits.values())), context)
    if target is not None:
        for name, t in splits.items():
            if not t.has_column(target):
                rep.add("TARGET_MISSING_IN_SPLIT", Severity.ERROR, "confirmed", f"The {name} split has no {target!r} column.", target)
    for name, t in list(splits.items())[1:]:
        _schema_check(rep, train_t, t, name)
        shared = [c for c in feature_cols if t.has_column(c)]
        _overlap_check(rep, train_t, t, name, shared, target if target and t.has_column(target) else None, ids)
        if target and t.has_column(target) and train_t.has_column(target):
            _label_shift(rep, train_t, t, name, target, task, cfg)
        _feature_shift(rep, train_t, t, name, shared)
        if time_column and t.has_column(time_column) and train_t.has_column(time_column):
            _chronology(rep, train_t, t, name, time_column)
    if "validation" in splits:
        _overlap_check(rep, splits["validation"], splits["test"], "test (vs validation)", [c for c in feature_cols if splits["test"].has_column(c) and splits["validation"].has_column(c)], target if target and splits["test"].has_column(target) and splits["validation"].has_column(target) else None, ids)
    return MLReadinessReport(rep.build(sum(t.n_rows for t in splits.values())), context)


def _schema_check(rep: _Reporter, train: Table, other: Table, name: str) -> None:
    missing = [c for c in train.columns if not other.has_column(c)]
    extra = [c for c in other.columns if not train.has_column(c)]
    if missing:
        rep.add("INCONSISTENT_FEATURE_SET", Severity.ERROR, "confirmed", f"The {name} split lacks column(s) present in train: {missing[:10]}.", missing[0], ["Align the schema before evaluating."], missing=missing[:20])
    if extra:
        rep.add("INCONSISTENT_FEATURE_SET", Severity.WARNING, "confirmed", f"The {name} split has extra column(s) not in train: {extra[:10]}.", extra[0], ["Drop or add them consistently."], extra=extra[:20])
    for c in train.columns:
        if other.has_column(c):
            a, b = _kind(train.column(c)), _kind(other.column(c))
            if "empty" not in (a, b) and a != b:
                rep.add("DTYPE_MISMATCH", Severity.WARNING, "confirmed", f"{c!r} is {a} in train but {b} in {name}.", c, ["Check parsing/casting differences between the splits."])


def _overlap_check(rep: _Reporter, a: Table, b: Table, name: str, cols: list[str], target: str | None, ids: list[str]) -> None:
    for id_col in ids:
        if a.has_column(id_col) and b.has_column(id_col):
            ta = {_key(v) for v in a.column(id_col) if not is_missing(v)}
            tb = [_key(v) for v in b.column(id_col) if not is_missing(v)]
            shared = sum(1 for v in tb if v in ta)
            if shared:
                rep.add("ENTITY_OVERLAP", Severity.ERROR, "confirmed", f"{shared} {name} row(s) ({shared / len(tb):.1%}) share an {id_col!r} value with train.", id_col, ["Split by entity (group-aware) so the same entity is on one side only."], rows=shared)
    if not cols:
        return
    ka = set(_row_keys(a, cols))
    kb = _row_keys(b, cols)
    feature_overlap = sum(1 for k in kb if k in ka)
    if target is not None and a.has_column(target):
        full_a = set(zip(_row_keys(a, cols), [_key(v) for v in a.column(target)], strict=True))
        full_b = list(zip(kb, [_key(v) for v in b.column(target)], strict=True))
        exact = sum(1 for k in full_b if k in full_a)
        if exact:
            rep.add("TRAIN_TEST_OVERLAP", Severity.ERROR, "confirmed", f"{exact} {name} row(s) ({exact / len(kb):.1%}) are exact copies (features and target) of training rows.", investigate=["Deduplicate across splits; scores on overlapping rows are inflated."], rows=exact)
        feature_only = feature_overlap - exact
        if feature_only > 0:
            rep.add("FEATURE_VECTOR_OVERLAP", Severity.WARNING, "confirmed", f"{feature_only} {name} row(s) share a feature vector with a training row but have a different target.", investigate=["Review label noise or missing distinguishing features."], rows=feature_only)
    elif feature_overlap:
        rep.add("TRAIN_TEST_OVERLAP", Severity.ERROR, "confirmed", f"{feature_overlap} {name} row(s) ({feature_overlap / len(kb):.1%}) have the same feature vector as a training row.", investigate=["Deduplicate across splits."], rows=feature_overlap)


def _label_shift(rep: _Reporter, train: Table, other: Table, name: str, target: str, task: str, cfg: MLConfig) -> None:
    from veripattern.monitoring import stats

    ta, tb = train.column(target), other.column(target)
    if task == "regression":
        xa, xb = _floats(ta), _floats(tb)
        if len(xa) > 20 and len(xb) > 20:
            sa, sb = sorted(xa), sorted(xb)
            qa = {p / 20: sa[min(int(p / 20 * (len(sa) - 1)), len(sa) - 1)] for p in range(21)}
            qb = {p / 20: sb[min(int(p / 20 * (len(sb) - 1)), len(sb) - 1)] for p in range(21)}
            ks = stats.ks_from_sketches(qa, qb)
            if ks is not None and ks >= 0.2:
                rep.add("TARGET_DISTRIBUTION_SHIFT", Severity.WARNING, "heuristic", f"The target distribution differs between train and {name} (approximate KS {ks:.2f}).", target, ["Check how the splits were drawn; a shift can be genuine if intended."])
        return
    ca = Counter(_key(v) for v in ta if not is_missing(v))
    cb = Counter(_key(v) for v in tb if not is_missing(v))
    unseen = sorted(map(str, set(cb) - set(ca)))
    if unseen:
        rep.add("UNSEEN_CLASSES", Severity.WARNING, "confirmed", f"{name} contains class(es) never seen in train: {unseen[:10]}.", target, ["The model cannot predict them; revisit the split or class definitions."], classes=unseen[:20])
    absent = sorted(map(str, set(ca) - set(cb)))
    if absent:
        rep.add("CLASSES_ABSENT_FROM_SPLIT", Severity.INFO, "confirmed", f"{name} lacks class(es) present in train: {absent[:10]}.", target, ["Per-class metrics will be undefined for those classes."])
    if len(ca) > 1 and cb:
        pa = {str(k): v / sum(ca.values()) for k, v in ca.items()}
        pb = {str(k): v / sum(cb.values()) for k, v in cb.items()}
        jsd = stats.js_divergence(pa, pb)
        if jsd >= 0.05:
            rep.add("LABEL_DISTRIBUTION_SHIFT", Severity.WARNING if jsd >= 0.1 else Severity.INFO, "heuristic", f"Class proportions differ between train and {name} (Jensen-Shannon {jsd:.3f} bits).", target, ["Use stratified splitting unless the shift reflects deployment."], js_divergence=round(jsd, 4))


def _feature_shift(rep: _Reporter, train: Table, other: Table, name: str, cols: list[str]) -> None:
    if not cols:
        return
    from veripattern.fingerprinting import FingerprintConfig, fingerprint
    from veripattern.monitoring.drift import DriftConfig, DriftSeverity, compare

    base = fingerprint(train, columns=cols, config=FingerprintConfig(privacy="structure", max_patterns=3))
    report = compare(base, other, config=DriftConfig(min_rows=30))
    for f in report.findings:
        if f.kind in {"numeric_distribution", "category_distribution", "new_categories", "null_rate_change", "nullability_change", "pattern_drift", "shape_distribution"} and f.severity.rank >= DriftSeverity.MEDIUM.rank:
            rep.add("FEATURE_DISTRIBUTION_SHIFT", Severity.WARNING if f.severity.rank >= DriftSeverity.HIGH.rank else Severity.INFO, "heuristic", f"{f.explanation} (train vs {name}).", f.column, ["Confirm the splits come from the same process; a shift limits how far test scores generalise."], drift_kind=f.kind)


def _chronology(rep: _Reporter, train: Table, other: Table, name: str, time_col: str) -> None:
    ta = _as_comparable([v for v in train.column(time_col) if not is_missing(v)])
    tb = _as_comparable([v for v in other.column(time_col) if not is_missing(v)])
    if ta is None or tb is None or not ta or not tb:
        rep.add("UNPARSEABLE_TIMESTAMPS", Severity.WARNING, "confirmed", "Timestamps could not be compared between splits.", time_col)
        return
    latest = max(ta)
    earlier = sum(1 for t in tb if t <= latest)
    if earlier:
        rep.add("CHRONOLOGICAL_INCONSISTENCY", Severity.ERROR, "confirmed", f"{earlier} {name} row(s) ({earlier / len(tb):.1%}) are not later than the latest training timestamp; evaluation data should come after training data.", time_col, ["Use a time-based split with a gap/embargo if labels look ahead."], rows=earlier)
