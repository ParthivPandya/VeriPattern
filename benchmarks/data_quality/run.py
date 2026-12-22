"""Reproducible benchmarks for the data-quality features.

Run:  python benchmarks/data_quality/run.py --sizes 100 1000 10000 100000 1000000 --repeat 5 --out docs/benchmarks/results.json

Only measured numbers are written. Each benchmark has a per-benchmark size cap (heavy features are not run at 1M rows by
default); capped-out cells are reported as "not run". Memory is the peak of ``tracemalloc`` for one run (Python allocations only,
so native pandas/NumPy buffers are under-counted). Competitor comparisons are limited to operations that are the same workload
(regex full-match of one column) against native Python and pandas; no third-party validation framework was benchmarked.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))

COUNTRIES = ["US", "IN", "DE", "FR", "BR", "JP"]


def make_rows(n: int, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        rows.append({
            "customer_id": f"CUS-{i:06d}" if rng.random() > 0.01 else f"CUSTOMER-{i}",
            "age": rng.randint(18, 90) if rng.random() > 0.02 else None,
            "email": f"user{i}@example{rng.randint(1, 5)}.com",
            "country": rng.choice(COUNTRIES),
            "amount": round(rng.expovariate(1 / 120.0), 2),
            "joined": f"20{rng.randint(10, 24)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "note": None if rng.random() > 0.2 else f"note {rng.randint(1, 9)}",
        })
    return rows


RULES = {
    "customer_id": {"pattern": r"CUS-[0-9]{6}", "unique": True},
    "age": {"type": "int", "min": 18, "max": 100},
    "email": {"semantic_type": "email"},
    "country": {"allowed": COUNTRIES},
    "amount": {"type": "float", "min": 0},
    "joined": {"type": "date"},
}


def timed(fn: Callable[[], Any], repeat: int) -> dict[str, float]:
    fn()  # warm-up (imports, regex caches)
    runs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(runs), "min_s": min(runs), "max_s": max(runs), "repeats": repeat}


def peak_mb(fn: Callable[[], Any]) -> float:
    tracemalloc.start()
    fn()
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def subprocess_seconds(args: list[str], repeat: int = 5) -> dict[str, float]:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    runs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, *args], env=env, check=True, capture_output=True)
        runs.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(runs), "min_s": min(runs), "max_s": max(runs), "repeats": repeat}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1_000, 10_000, 100_000, 1_000_000])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("docs/benchmarks/results.json"))
    parser.add_argument("--skip-subprocess", action="store_true")
    args = parser.parse_args()

    import numpy
    import pandas as pd

    import veripattern as vp
    from veripattern.fingerprinting import fingerprint
    from veripattern.inference.regex import infer_regex
    from veripattern.patterns import get_registry
    from veripattern.profiling import ProfileConfig, profile
    from veripattern.quality import load_table, validate, validate_file

    contract = vp.contract.infer(make_rows(2000, seed=99), dataset="bench")
    contract.approve_all(by="benchmark")
    pattern = re.compile(r"CUS-[0-9]{6}")
    results: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "veripattern": vp.__version__, "numpy": numpy.__version__, "pandas": pd.__version__, "date": time.strftime("%Y-%m-%d"),
        },
        "method": {"timer": "time.perf_counter", "warmup_runs": 1, "repeat": args.repeat, "statistic": "median of repeats", "memory": "tracemalloc peak (Python allocations)"},
        "benchmarks": {},
    }

    caps = {"validate_records": 1_000_000, "validate_dataframe": 1_000_000, "regex_native_python": 1_000_000, "regex_pandas": 1_000_000, "regex_veripattern": 1_000_000, "infer_regex": 100_000,
            "discover": 100_000, "profile_quick": 1_000_000, "profile_standard": 100_000, "profile_detailed": 100_000, "contract_validate": 1_000_000, "fingerprint_create": 100_000,
            "fingerprint_compare": 100_000, "csv_load": 1_000_000, "csv_validate_file": 1_000_000, "csv_validate_chunked": 1_000_000, "semantic_detect": 100_000}  # fmt: skip

    def record(name: str, size: int, fn: Callable[[], Any], *, memory: bool = False) -> None:
        if size > caps.get(name, 100_000):
            results["benchmarks"].setdefault(name, {})[str(size)] = "not run (size cap)"
            return
        reps = args.repeat if size <= 100_000 else max(2, args.repeat // 2)
        entry = timed(fn, reps)
        entry["rows_per_second"] = size / entry["median_s"] if entry["median_s"] else None
        if memory and size <= 100_000:
            entry["peak_python_mb"] = peak_mb(fn)
        results["benchmarks"].setdefault(name, {})[str(size)] = entry
        print(f"{name:26s} n={size:>9,}  median {entry['median_s'] * 1000:10.2f} ms", flush=True)

    for n in args.sizes:
        rows = make_rows(n)
        frame = pd.DataFrame(rows)
        ids = [r["customer_id"] for r in rows]
        series = frame["customer_id"]
        base_fp = fingerprint(rows[: min(n, 20_000)])
        cur_rows = make_rows(n, seed=5)
        record("validate_records", n, lambda: validate(rows, rules=RULES), memory=True)
        record("validate_dataframe", n, lambda: validate(frame, rules=RULES), memory=True)
        record("regex_native_python", n, lambda: [pattern.fullmatch(v) is not None for v in ids])
        record("regex_pandas", n, lambda: series.str.fullmatch(r"CUS-[0-9]{6}"))
        record("regex_veripattern", n, lambda: validate(ids, pattern=r"CUS-[0-9]{6}"))
        record("semantic_detect", n, lambda: get_registry().detect([r["email"] for r in rows], min_coverage=0.9))
        record("infer_regex", n, lambda: infer_regex(ids))
        record("discover", n, lambda: vp.discover(rows[: min(n, 100_000)]))
        record("profile_quick", n, lambda: profile(rows, config=ProfileConfig(mode="quick")), memory=True)
        record("profile_standard", n, lambda: profile(rows, config=ProfileConfig(mode="standard")), memory=True)
        record("profile_detailed", n, lambda: profile(rows, config=ProfileConfig(mode="detailed")))
        record("contract_validate", n, lambda: contract.validate(rows))
        record("fingerprint_create", n, lambda: fingerprint(rows), memory=True)
        record("fingerprint_compare", n, lambda: base_fp.compare(cur_rows))
        if n <= caps["csv_load"]:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bench.csv"
                with open(path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows({k: ("" if v is None else v) for k, v in r.items()} for r in rows)
                record("csv_load", n, lambda: load_table(path))
                record("csv_validate_file", n, lambda: validate_file(path, RULES))
                record("csv_validate_chunked", n, lambda: validate_file(path, RULES, chunk_size=50_000), memory=True)
    # scalar validation: per-call cost
    sample = "CUS-000123"
    calls = 20_000
    entry = timed(lambda: [validate(sample, pattern=r"CUS-[0-9]{6}") for _ in range(calls)], args.repeat)
    entry["per_call_us"] = entry["median_s"] / calls * 1e6
    results["benchmarks"]["scalar_validate_per_call"] = entry
    native = timed(lambda: [pattern.fullmatch(sample) for _ in range(calls)], args.repeat)
    native["per_call_us"] = native["median_s"] / calls * 1e6
    results["benchmarks"]["scalar_native_re_per_call"] = native
    print(f"scalar validate: {entry['per_call_us']:.1f} us/call vs native re {native['per_call_us']:.2f} us/call", flush=True)
    if not args.skip_subprocess:
        results["benchmarks"]["import_veripattern"] = subprocess_seconds(["-c", "import veripattern"])
        results["benchmarks"]["import_veripattern_quality"] = subprocess_seconds(["-c", "import veripattern.quality"])
        results["benchmarks"]["import_veripattern_patterns"] = subprocess_seconds(["-c", "import veripattern.patterns"])
        results["benchmarks"]["cli_help_startup"] = subprocess_seconds(["-m", "veripattern.cli.main", "--help"])
        results["benchmarks"]["python_startup_baseline"] = subprocess_seconds(["-c", "pass"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
