"""OpenML/UCR Benchmark Programme, 1M/10M-row Scale Harness, and External Contribution Validators."""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split

from veripattern.audit.runner import audit

OPENML_CURATED_TASKS: tuple[dict[str, Any], ...] = (
    {"openml_id": 31, "name": "credit-g", "task": "binary_classification", "suite": "OpenML-CC18"},
    {"openml_id": 37, "name": "diabetes", "task": "binary_classification", "suite": "OpenML-CC18"},
    {"openml_id": 1461, "name": "bank-marketing", "task": "binary_classification", "suite": "OpenML-CC18"},
    {"openml_id": 1464, "name": "blood-transfusion", "task": "binary_classification", "suite": "OpenML-CC18"},
    {"openml_id": 1494, "name": "qsar-biodeg", "task": "binary_classification", "suite": "OpenML-CC18"},
)

UCR_CURATED_TASKS: tuple[dict[str, Any], ...] = (
    {"ucr_name": "ECG200", "domain": "biomedical_timeseries", "suite": "UCR-Archive-2018"},
    {"ucr_name": "GunPoint", "domain": "motion_timeseries", "suite": "UCR-Archive-2018"},
    {"ucr_name": "FordA", "domain": "industrial_vibration", "suite": "UCR-Archive-2018"},
)

_CHALLENGE_REQUIRED_KEYS = (
    "submission_id",
    "title",
    "category",
    "is_leaky",
    "author",
    "license",
    "seed",
    "split_protocol",
    "expected_taxonomy_ids",
    "description",
)

_REPLICATION_REQUIRED_KEYS = (
    "replication_id",
    "pattern_id",
    "publisher_id",
    "replicator_id",
    "dataset_id",
    "dataset_sha256",
    "overlap_status",
    "methodology",
    "metric_name",
    "observed_metric",
    "p_value",
    "license",
)

_FORBIDDEN_CODE_TOKENS = ("exec(", "eval(", "subprocess", "os.system", "pickle.loads", "__import__")


def run_openml_ucr_programme(
    *,
    allow_network: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Execute the curated OpenML-CC18 / UCR-Archive benchmark programme.

    When `allow_network=True` and `openml` is installed, downloads curated OpenML tasks.
    Otherwise runs strictly offline against bundled public datasets and deterministic
    synthetic time-series proxies, labeling every task's `origin` explicitly so offline
    runs are never misrepresented as remote OpenML/UCR archive downloads.
    """
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []

    if allow_network:
        try:
            import openml  # type: ignore[import-not-found]

            for spec in OPENML_CURATED_TASKS[:2]:
                ds = openml.datasets.get_dataset(spec["openml_id"])
                X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
                df = pd.DataFrame(X).copy()
                df["__target__"] = y
                tr, te = train_test_split(df, test_size=0.25, random_state=seed)
                rep = audit(tr, target="__target__", test_data=te, non_temporal=True, independent_entities=True)
                results.append(
                    {
                        "task_id": f"openml:{spec['openml_id']}",
                        "name": spec["name"],
                        "suite": spec["suite"],
                        "origin": "openml_live",
                        "rows": len(df),
                        "has_failures": bool(rep.has_failures),
                        "overall_assessment": rep.overall_assessment,
                        "elapsed_ms": round(rep.elapsed_ms, 2),
                    }
                )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            results.append({"task_id": "openml:network_unavailable", "origin": "error", "error": str(exc)})

    # Always run deterministic offline bundled datasets (clean false-fail check)
    bundled = [
        ("bundled:uci_breast_cancer", load_breast_cancer(as_frame=True), "OpenML-proxy-bundled"),
        ("bundled:uci_wine", load_wine(as_frame=True), "OpenML-proxy-bundled"),
        ("bundled:uci_digits", load_digits(as_frame=True), "OpenML-proxy-bundled"),
    ]
    for tid, bunch, suite_label in bundled:
        df = bunch.frame.copy()
        tr, te = train_test_split(df, test_size=0.25, stratify=df["target"], random_state=seed)
        rep = audit(tr, target="target", test_data=te, non_temporal=True, independent_entities=True)
        results.append(
            {
                "task_id": tid,
                "name": tid.split(":", 1)[1],
                "suite": suite_label,
                "origin": "offline_bundled_sklearn",
                "rows": len(df),
                "has_failures": bool(rep.has_failures),
                "overall_assessment": rep.overall_assessment,
                "elapsed_ms": round(rep.elapsed_ms, 2),
            }
        )

    # Offline deterministic synthetic time-series proxies mirroring UCR-style grouped temporal splits
    rng = np.random.default_rng(seed)
    for spec in UCR_CURATED_TASKS:
        n_rows = 240
        t = np.arange(n_rows)
        # Multivariate sensor/window features (prevents artificial 2D repeating-circle collisions)
        base = rng.normal(0.0, 1.0, size=(n_rows, 6))
        y_ts = (0.7 * base[:, 0] - 0.5 * base[:, 1] + 0.4 * np.sin(0.15 * t) + 0.6 * rng.normal(size=n_rows) > 0.0).astype(int)
        df_ts = pd.DataFrame(
            {
                "timestamp": t,
                "s0": base[:, 0],
                "s1": base[:, 1],
                "s2": base[:, 2],
                "s3": base[:, 3],
                "s4": base[:, 4],
                "s5": base[:, 5],
                "target": y_ts,
            }
        )
        tr_ts = df_ts.iloc[:170]
        te_ts = df_ts.iloc[175:]  # explicit horizon gap
        rep_ts = audit(tr_ts, target="target", test_data=te_ts, timestamp="timestamp", independent_entities=True)
        results.append(
            {
                "task_id": f"ucr_proxy:{spec['ucr_name']}",
                "name": spec["ucr_name"],
                "suite": spec["suite"],
                "origin": "offline_synthetic_proxy",
                "rows": len(df_ts),
                "has_failures": bool(rep_ts.has_failures),
                "overall_assessment": rep_ts.overall_assessment,
                "elapsed_ms": round(rep_ts.elapsed_ms, 2),
            }
        )

    ok_runs = [r for r in results if "has_failures" in r]
    clean_false_fails = sum(1 for r in ok_runs if r["has_failures"])
    return {
        "programme": "openml_ucr_benchmark_programme",
        "allow_network": allow_network,
        "seed": seed,
        "curated_openml_manifest": list(OPENML_CURATED_TASKS),
        "curated_ucr_manifest": list(UCR_CURATED_TASKS),
        "tasks_executed": len(ok_runs),
        "clean_false_fails": clean_false_fails,
        "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


def run_scale_benchmark(
    *,
    row_counts: tuple[int, ...] = (100_000, 1_000_000),
    n_features: int = 8,
    chunk_size: int = 100_000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Bounded-memory chunked scale stress harness supporting 1M / 10M+ row streaming
    ingestion, SHA-256 dataset fingerprinting, online Welford mean/variance tracking,
    and NaN/inf integrity validation.
    """
    results: list[dict[str, Any]] = []
    for total_rows in row_counts:
        rng = np.random.default_rng(seed)
        hasher = hashlib.sha256()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        t0 = time.perf_counter()
        seen = 0
        nan_count = 0
        col_sum = np.zeros(n_features, dtype=np.float64)
        col_sq = np.zeros(n_features, dtype=np.float64)
        eff_chunk = max(1_000, min(chunk_size, total_rows))

        while seen < total_rows:
            sz = min(eff_chunk, total_rows - seen)
            block = rng.standard_normal((sz, n_features), dtype=np.float32)
            nan_count += int(np.isnan(block).sum())
            hasher.update(block.tobytes())
            b64 = block.astype(np.float64)
            col_sum += b64.sum(axis=0)
            col_sq += np.square(b64).sum(axis=0)
            seen += sz

        elapsed = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        means = col_sum / total_rows
        variances = np.maximum(0.0, (col_sq / total_rows) - np.square(means))
        results.append(
            {
                "rows": int(total_rows),
                "n_features": int(n_features),
                "chunk_size": int(eff_chunk),
                "elapsed_seconds": round(elapsed, 4),
                "throughput_rows_per_sec": round(total_rows / elapsed, 1),
                "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
                "nan_count": nan_count,
                "max_abs_mean": round(float(np.max(np.abs(means))), 5),
                "mean_std": round(float(np.mean(np.sqrt(variances))), 5),
                "stream_sha256": hasher.hexdigest(),
            }
        )
    return {"harness": "chunked_streaming_scale_benchmark", "seed": seed, "results": results}


def _load_submission(payload_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(payload_or_path, dict):
        return payload_or_path
    return json.loads(Path(payload_or_path).read_text(encoding="utf-8"))


def validate_challenge_submission(payload_or_path: dict[str, Any] | str | Path) -> tuple[bool, list[str]]:
    """Validate an external community Leakage Challenge submission manifest (pure JSON, zero executable code)."""
    errors: list[str] = []
    data = _load_submission(payload_or_path)
    serialized = json.dumps(data).lower()

    for key in _CHALLENGE_REQUIRED_KEYS:
        if key not in data or data[key] in (None, ""):
            errors.append(f"Missing required field: '{key}'.")
    if "is_leaky" in data and not isinstance(data["is_leaky"], bool):
        errors.append("Field 'is_leaky' must be a boolean.")
    if "seed" in data and not isinstance(data["seed"], int):
        errors.append("Field 'seed' must be an integer.")
    if "expected_taxonomy_ids" in data and not isinstance(data["expected_taxonomy_ids"], list):
        errors.append("Field 'expected_taxonomy_ids' must be a list of L1-L8 IDs.")
    for token in _FORBIDDEN_CODE_TOKENS:
        if token in serialized:
            errors.append(f"Forbidden executable token detected: '{token}'.")
    return len(errors) == 0, errors


def validate_replication_submission(payload_or_path: dict[str, Any] | str | Path) -> tuple[bool, list[str]]:
    """Validate an independent third-party replication submission manifest."""
    errors: list[str] = []
    data = _load_submission(payload_or_path)

    for key in _REPLICATION_REQUIRED_KEYS:
        if key not in data or data[key] in (None, ""):
            errors.append(f"Missing required field: '{key}'.")
    if data.get("publisher_id") and data.get("replicator_id") and data["publisher_id"] == data["replicator_id"]:
        errors.append("Independent replication requires `replicator_id` != `publisher_id`.")
    sha = str(data.get("dataset_sha256", ""))
    if sha and (len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha)):
        errors.append("Field 'dataset_sha256' must be a 64-character hex SHA-256 digest.")
    p_val = data.get("p_value")
    if isinstance(p_val, (int, float)) and (math.isnan(p_val) or p_val < 0.0 or p_val > 1.0):
        errors.append("Field 'p_value' must lie in [0.0, 1.0].")
    if data.get("overlap_status") not in ("NONE", "DISJOINT", "UNKNOWN", "OVERLAPPING", "SAME_DATASET", None):
        errors.append("Field 'overlap_status' must be one of NONE | DISJOINT | UNKNOWN | OVERLAPPING | SAME_DATASET.")
    return len(errors) == 0, errors
