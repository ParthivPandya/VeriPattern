"""One-call export of an analysis report file with data hash, code version and optional Ed25519 signature."""

from __future__ import annotations

import hashlib
import shutil
import subprocess  # nosec B404
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from veripattern._version import __version__
from veripattern.evidence.bundle import _file_sha256, _finalize_checksums_and_signature, _write_json


def hash_data(data: Any) -> str:
    """SHA-256 of a file path's bytes, or of a DataFrame/array's column names, dtypes and values."""
    if isinstance(data, (str, Path)):
        return _file_sha256(Path(data))
    h = hashlib.sha256()
    if isinstance(data, pd.DataFrame):
        h.update("|".join(f"{c}:{t}" for c, t in zip(data.columns, data.dtypes, strict=True)).encode())
        h.update(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes())
    else:
        arr = np.ascontiguousarray(np.asarray(data))
        h.update(str(arr.shape).encode() + str(arr.dtype).encode() + arr.tobytes())
    return h.hexdigest()


def code_version(repo: str | Path | None = None) -> dict[str, Any]:
    """Current git commit and dirty flag, or ``{"commit": None}`` when git or a repository is unavailable."""
    git = shutil.which("git")
    if git is None:
        return {"commit": None, "dirty": None}
    cwd = str(repo) if repo else None
    try:
        commit = subprocess.run([git, "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True,  # nosec B603
                                check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run([git, "status", "--porcelain"], cwd=cwd, capture_output=True, text=True,  # nosec B603
                                    check=True, timeout=10).stdout.strip())
    except (subprocess.SubprocessError, OSError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def export_report_bundle(report_path: str | Path, output_dir: str | Path, *, data: Any = None,
                         extra_files: list[str | Path] | None = None, repo: str | Path | None = None,
                         private_pem: bytes | None = None, signer_id: str = "",
                         metadata: dict[str, Any] | None = None) -> Path:
    """Bundle a report file (and optional extras) with the data hash, git commit and optional signature.

    ``data`` may be the dataset file path, a DataFrame or an array. The result verifies with
    ``verify_evidence_bundle``; any change to a listed file is reported as a checksum mismatch.
    """
    src = Path(report_path)
    if not src.is_file():
        raise FileNotFoundError(f"Report file not found: {src}")
    out = Path(output_dir)
    (out / "files").mkdir(parents=True, exist_ok=True)
    listed = ["evidence.json"]
    for item in [src, *(Path(p) for p in (extra_files or []))]:
        if not item.is_file():
            raise FileNotFoundError(f"File not found: {item}")
        shutil.copy2(item, out / "files" / item.name)
        listed.append(f"files/{item.name}")
    if len(set(listed)) != len(listed):
        raise ValueError("Bundled file names must be unique.")
    cv = code_version(repo)
    _write_json(out / "evidence.json", {
        "bundle_schema_version": "1.0.0", "bundle_type": "report", "veripattern_version": __version__,
        "exported_at": datetime.now(UTC).isoformat(), "report_file": f"files/{src.name}",
        "data_sha256": None if data is None else hash_data(data), "code_version": cv,
        "files": listed[1:], "metadata": metadata or {},
        "limitations": ([] if cv["commit"] else ["code_version_unavailable"]) + (["data_hash_not_recorded"] if data is None else []),
    })
    return _finalize_checksums_and_signature(out, tuple(listed), private_pem=private_pem, signer_id=signer_id)
