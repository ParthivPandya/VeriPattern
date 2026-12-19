"""Reproduce an externally supplied tabular or temporal audit from pinned local data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tracemalloc
from pathlib import Path
from time import perf_counter

from veripattern import __version__, audit
from veripattern.registry.experiments import capture_runtime_environment


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("--train-sha256", required=True, help="Pre-recorded SHA-256 for training data")
    parser.add_argument("--holdout-sha256", required=True, help="Pre-recorded SHA-256 for holdout data")
    parser.add_argument("--dataset-id", required=True, help="Public dataset/split identifier and version")
    parser.add_argument("--target", required=True)
    parser.add_argument("--timestamp")
    parser.add_argument("--groups")
    parser.add_argument("--label-end-times")
    parser.add_argument("--non-temporal", action="store_true")
    parser.add_argument("--independent-entities", action="store_true")
    parser.add_argument("--expect", choices=("leaky", "clean"), required=True, help="Expected outcome specified before running")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_digest, holdout_digest = _digest(args.train), _digest(args.holdout)
    if (train_digest, holdout_digest) != (args.train_sha256.lower(), args.holdout_sha256.lower()):
        parser.error("Dataset hashes do not match the pre-recorded split.")
    if train_digest == holdout_digest:
        parser.error("Independent evaluation requires distinct train and holdout files.")

    tracemalloc.start()
    start = perf_counter()
    try:
        report = audit(
            args.train, target=args.target, test_data=args.holdout, timestamp=args.timestamp,
            groups=args.groups, label_end_times=args.label_end_times, non_temporal=args.non_temporal,
            independent_entities=args.independent_entities, profile="fast",
        )
        elapsed = perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if report.overall_assessment == "INSUFFICIENT_EVIDENCE":
        outcome = "inconclusive"
    else:
        outcome = ("true_positive" if report.has_failures else "false_negative") if args.expect == "leaky" else (
            "false_positive" if report.has_failures else "true_negative"
        )
    args.output.write_text(json.dumps({
        "dataset_id": args.dataset_id,
        "expected": args.expect,
        "outcome": outcome,
        "train_sha256": train_digest,
        "holdout_sha256": holdout_digest,
        "veripattern_version": __version__,
        "environment": capture_runtime_environment(),
        "platform": platform.platform(),
        "elapsed_seconds_with_tracing": elapsed,
        "peak_python_traced_bytes": peak,
        "options": {
            "target": args.target, "timestamp": args.timestamp, "groups": args.groups,
            "label_end_times": args.label_end_times, "non_temporal": args.non_temporal,
            "independent_entities": args.independent_entities, "profile": "fast",
        },
        "report": report.model_dump(mode="json"),
    }, indent=2), encoding="utf-8")
    print(f"{args.dataset_id}: {outcome}; {args.output}")


if __name__ == "__main__":
    main()
