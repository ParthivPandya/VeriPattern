"""Make test subprocesses (CLI, README examples, ...) import this checkout rather than an older installed wheel."""

from __future__ import annotations

import os
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
_existing = os.environ.get("PYTHONPATH", "")
if _SRC not in _existing.split(os.pathsep):
    os.environ["PYTHONPATH"] = _SRC + (os.pathsep + _existing if _existing else "")
