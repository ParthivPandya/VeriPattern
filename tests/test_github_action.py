"""F19 - the composite GitHub Action: structure checks plus execution of its script against recording stubs.

This verifies the action's own logic (argument building, input validation, exit-code propagation, injection hygiene). It does
NOT prove the action works on a GitHub-hosted runner: that needs a workflow run and has not been done.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ACTION = Path(__file__).resolve().parent.parent / ".github" / "actions" / "veripattern-data-quality" / "action.yml"


@pytest.fixture(scope="module")
def spec():
    return yaml.safe_load(ACTION.read_text(encoding="utf-8"))


def test_action_is_a_composite_with_documented_inputs(spec):
    assert spec["runs"]["using"] == "composite" and spec["name"] and spec["description"]
    required = {k for k, v in spec["inputs"].items() if v.get("required")}
    assert required == {"dataset", "contract", "package-version"}
    assert all(v.get("description") for v in spec["inputs"].values())
    assert "Not verified on GitHub-hosted runners" in spec["description"]  # the maintainer asked for this to be stated, not implied


def test_every_input_reference_is_defined_and_only_used_through_env(spec):
    text = ACTION.read_text(encoding="utf-8")
    referenced = set(re.findall(r"\$\{\{\s*inputs\.([a-z-]+)\s*\}\}", text))
    assert referenced == set(spec["inputs"])  # nothing referenced is undefined, nothing defined is ignored
    for step in spec["runs"]["steps"]:
        assert "${{" not in step["run"], "inputs must reach the script through env, never by interpolation into the shell script"
        assert step["shell"] == "bash"


def _bash() -> str | None:
    candidates = [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe", "/bin/bash", "/usr/bin/bash", shutil.which("bash")]
    for candidate in candidates:
        if not candidate or not os.path.exists(candidate) or "system32" in candidate.lower().replace("\\", "/"):
            continue  # the Windows System32 launcher is WSL, which cannot see Windows paths
        probe = subprocess.run([candidate, "-c", "echo ok"], capture_output=True, text=True, check=False)
        if probe.returncode == 0 and probe.stdout.strip() == "ok":
            return candidate
    return None


BASH = _bash()


def _run(spec, tmp_path: Path, inputs: dict[str, str], *, veripattern_exit: dict[str, int] | None = None):
    """Run the action's script with stub ``python`` and ``veripattern`` that record their arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    log.write_text("")
    (bin_dir / "python").write_text('#!/usr/bin/env bash\necho "python $*" >> "$VP_LOG"\n')
    (bin_dir / "veripattern").write_text(
        '#!/usr/bin/env bash\necho "veripattern $*" >> "$VP_LOG"\n'
        'case "$1" in dq) exit "${VP_EXIT_VALIDATE:-0}";; diff) exit "${VP_EXIT_DIFF:-0}";; esac\n'
    )
    script = tmp_path / "step.sh"
    script.write_text(spec["runs"]["steps"][0]["run"])
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "VP_LOG": str(log)}
    defaults = {k: str(v.get("default", "")) for k, v in spec["inputs"].items()}
    names = {"dataset": "VP_DATASET", "contract": "VP_CONTRACT", "package-version": "VP_VERSION", "fail-on": "VP_FAIL_ON", "strict": "VP_STRICT",
             "require-approved": "VP_REQUIRE_APPROVED", "report-path": "VP_REPORT", "previous-dataset": "VP_PREVIOUS", "key": "VP_KEY",
             "fail-on-breaking": "VP_FAIL_BREAKING", "diff-report-path": "VP_DIFF_REPORT"}  # fmt: skip
    for key, env_name in names.items():
        env[env_name] = inputs.get(key, defaults.get(key, ""))
    for key, code in (veripattern_exit or {}).items():
        env[f"VP_EXIT_{key.upper()}"] = str(code)
    for exe in ("python", "veripattern"):
        (bin_dir / exe).chmod(0o755)
    done = subprocess.run([BASH, str(script)], capture_output=True, text=True, env=env, check=False)
    return done, [line.strip() for line in log.read_text().splitlines() if line.strip()]


pytestmark_bash = pytest.mark.skipif(BASH is None, reason="no working bash available")


@pytestmark_bash
def test_default_run_installs_the_pinned_version_and_validates(spec, tmp_path):
    done, calls = _run(spec, tmp_path, {"dataset": "data/c.csv", "contract": "contracts/c.yaml", "package-version": "0.13.0"})
    assert done.returncode == 0, done.stderr
    assert calls[0] == "python -m pip install veripattern[dq]==0.13.0"
    assert calls[1] == "veripattern dq validate data/c.csv --contract contracts/c.yaml --fail-on error --format json --output veripattern-validation.json"
    assert len(calls) == 2  # no diff without previous-dataset


@pytestmark_bash
def test_optional_flags_and_the_diff_step(spec, tmp_path):
    done, calls = _run(spec, tmp_path, {"dataset": "d.csv", "contract": "c.yaml", "package-version": "0.14.0rc1", "strict": "true", "require-approved": "true",
                                        "fail-on": "warning", "previous-dataset": "old.csv", "key": "customer_id", "fail-on-breaking": "true"})  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert calls[1].endswith("--fail-on warning --format json --output veripattern-validation.json --strict --require-approved")
    assert calls[2] == "veripattern diff old.csv d.csv --format json --output veripattern-diff.json --key customer_id --fail-on-breaking"


@pytestmark_bash
def test_inputs_are_validated_before_anything_is_installed(spec, tmp_path):
    for bad_version in ("latest", "0.13", "0.13.0; rm -rf /", ""):
        done, calls = _run(spec, tmp_path, {"dataset": "d", "contract": "c", "package-version": bad_version})
        assert done.returncode == 2 and calls == [], bad_version
    done, calls = _run(spec, tmp_path, {"dataset": "d", "contract": "c", "package-version": "0.13.0", "fail-on": "bogus"})
    assert done.returncode == 2 and calls == []


@pytestmark_bash
def test_a_hostile_input_value_is_passed_as_one_argument_not_executed(spec, tmp_path):
    marker = tmp_path / "pwned"
    hostile = f'x"; touch {marker}; echo "'
    done, calls = _run(spec, tmp_path, {"dataset": hostile, "contract": "c.yaml", "package-version": "0.13.0"})
    assert not marker.exists() and done.returncode == 0
    assert any(hostile in c for c in calls)


@pytestmark_bash
def test_exit_codes_propagate_and_validation_failure_takes_precedence(spec, tmp_path):
    base = {"dataset": "d.csv", "contract": "c.yaml", "package-version": "0.13.0"}
    assert _run(spec, tmp_path, base, veripattern_exit={"validate": 1})[0].returncode == 1
    assert _run(spec, tmp_path, base, veripattern_exit={"validate": 3})[0].returncode == 3
    with_diff = {**base, "previous-dataset": "old.csv"}
    done, calls = _run(spec, tmp_path, with_diff, veripattern_exit={"diff": 1})
    assert done.returncode == 1 and len(calls) == 3  # the diff still ran, and its failure is reported
    done, calls = _run(spec, tmp_path, with_diff, veripattern_exit={"validate": 1, "diff": 3})
    assert done.returncode == 1 and len(calls) == 3  # both ran; the validation result wins
