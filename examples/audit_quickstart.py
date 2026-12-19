"""Verify clean, leaky, and incomplete dataset audits on a bundled fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from typer.testing import CliRunner

from veripattern.cli.main import app


def run(output: Path, *, parquet: bool = False) -> dict[str, tuple[int, str]]:
    output.mkdir(parents=True, exist_ok=True)
    wine = load_wine(as_frame=True)
    train, test = train_test_split(wine.frame, test_size=0.25, stratify=wine.target, random_state=42)
    suffix = "parquet" if parquet else "csv"
    for name, frame in (("train", train), ("holdout", test), ("leaky", train.assign(future_target=train["target"]))):
        destination = output / f"{name}.{suffix}"
        if parquet:
            frame.to_parquet(destination, index=False)
        else:
            frame.to_csv(destination, index=False)

    runner = CliRunner()
    outcomes = {}
    holdout = ["--test-data", str(output / f"holdout.{suffix}")]
    expected = {"clean": 0, "leaky": 1, "incomplete": 1, "report_only": 0}
    for name, data, options in (
        ("clean", "train", holdout),
        ("leaky", "leaky", holdout),
        ("incomplete", "train", ["--fail-on-incomplete"]),
        ("report_only", "leaky", [*holdout, "--report-only"]),
    ):
        report_path = output / f"{name}.json"
        result = runner.invoke(app, [
            "gate", str(output / f"{data}.{suffix}"), "--target", "target", "--non-temporal",
            "--independent-entities", "--out", str(report_path), *options,
        ])
        if result.exit_code != expected[name] or not report_path.is_file():
            raise RuntimeError(f"{name}: expected exit {expected[name]}, got {result.exit_code}:\n{result.output}") from result.exception
        report = json.loads(report_path.read_text(encoding="utf-8"))
        outcomes[name] = (result.exit_code, report["verdict"])
        print(f"{name}: exit={result.exit_code}, verdict={report['verdict']}, report={report_path}")
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", action="store_true")
    parser.add_argument("--output", type=Path, help="Keep fixtures and reports under this directory")
    args = parser.parse_args()
    if args.output is not None:
        run(args.output, parquet=args.parquet)
    else:
        with TemporaryDirectory(prefix="veripattern-quickstart-") as tmp:
            run(Path(tmp), parquet=args.parquet)
