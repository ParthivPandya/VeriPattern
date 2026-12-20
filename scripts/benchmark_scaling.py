"""Rare-event detection and runtime/memory scaling for the fast audit.

Synthetic data, maintainer-run. Prints JSON; pass --sizes to change row counts.
Peak memory is the Python-allocator peak from tracemalloc (numpy included), not process RSS.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import tracemalloc

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

import veripattern
from veripattern.audit import audit


def _frame(n: int, positive_rate: float, leaky: bool, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    y = (rng.random(n) < positive_rate).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"f{i}" for i in range(8)])
    X["f0"] += 0.8 * y
    if leaky:
        X["leak"] = y + rng.normal(scale=0.01, size=n)
    return X, y


def _run(n: int, rate: float, leaky: bool, seed: int) -> dict:
    X, y = _frame(n, rate, leaky, np.random.default_rng(seed))
    tracemalloc.start()
    start = time.perf_counter()
    report = audit(LogisticRegression(max_iter=200), X, y, profile="fast", n_jobs=1)
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"rows": n, "positive_rate": rate, "leaky": leaky, "flagged": bool(report.leakage_report.has_failures),
            "assessment": report.leakage_report.overall_assessment, "seconds": round(seconds, 2),
            "peak_mb": round(peak / 2**20, 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    rare = [_run(20_000, 0.01, leaky, seed) for seed in args.seeds for leaky in (False, True)]
    scaling = [_run(n, 0.3, False, 0) for n in args.sizes]
    summary = {
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "veripattern": veripattern.__version__, "platform": platform.platform()},
        "rare_event_1pct": {
            "leaky_detected": f"{sum(r['flagged'] for r in rare if r['leaky'])}/{len(args.seeds)}",
            "clean_false_alarms": f"{sum(r['flagged'] for r in rare if not r['leaky'])}/{len(args.seeds)}",
            "runs": rare,
        },
        "scaling_clean": scaling,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
