"""Portable model evidence card with explicit verified, failed, missing and not-evaluated states."""

from __future__ import annotations

import hashlib
import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

Status = Literal["verified", "failed", "missing", "not_evaluated"]
SECTIONS = (
    "identity", "training", "dataset", "validation", "leakage",
    "performance", "robustness", "fairness", "reproducibility", "attestation",
)


class EvidenceItem(BaseModel):
    section: str
    name: str
    status: Status
    detail: str = ""
    source: str = ""


class ModelEvidenceCard(BaseModel):
    model_name: str
    model_version: str
    artifact_sha256: str | None
    overall: Literal["incomplete", "failed", "complete_as_recorded"]
    items: list[EvidenceItem]
    note: str = (
        "'verified' means the evidence was recorded and passed its own check. It is not independent review, "
        "and the card does not claim the model is accurate, fair or safe."
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_evidence_card(
    model_name: str, model_version: str, items: Sequence[EvidenceItem], *, artifact: Path | None = None,
) -> ModelEvidenceCard:
    """Assemble a card; every standard section without an item is recorded as missing, never omitted."""
    if not model_name or not model_version:
        raise ValueError("model_name and model_version are required.")
    all_items = list(items)
    unknown = {i.section for i in all_items} - set(SECTIONS)
    if unknown:
        raise ValueError(f"Unknown sections: {sorted(unknown)}. Use one of {list(SECTIONS)}.")
    digest = sha256_file(artifact) if artifact is not None else None
    if digest is not None:
        all_items.append(EvidenceItem(section="identity", name="artifact_sha256", status="verified",
                                      detail=digest, source=artifact.name))
    present = {i.section for i in all_items}
    all_items += [EvidenceItem(section=s, name="(no evidence supplied)", status="missing")
                  for s in SECTIONS if s not in present]
    all_items.sort(key=lambda i: SECTIONS.index(i.section))
    statuses = {i.status for i in all_items}
    overall = "failed" if "failed" in statuses else ("incomplete" if statuses & {"missing", "not_evaluated"}
                                                    else "complete_as_recorded")
    return ModelEvidenceCard(model_name=model_name, model_version=model_version, artifact_sha256=digest,
                             overall=overall, items=all_items)


def render_card_html(card: ModelEvidenceCard) -> str:
    esc = html.escape
    rows = "".join(
        f"<tr class='{i.status}'><td>{esc(i.section)}</td><td>{esc(i.name)}</td><td>{esc(i.status)}</td>"
        f"<td>{esc(i.detail)}</td><td>{esc(i.source)}</td></tr>" for i in card.items
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Evidence card: {esc(card.model_name)}</title><style>"
        "body{font-family:system-ui,sans-serif;margin:2rem}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:.4rem;text-align:left}"
        ".failed{background:#fdd}.missing,.not_evaluated{background:#ffd}.verified{background:#dfd}"
        "</style></head><body>"
        f"<h1>{esc(card.model_name)} {esc(card.model_version)}</h1>"
        f"<p>Overall: <strong>{esc(card.overall)}</strong>. Artifact SHA-256: <code>{esc(card.artifact_sha256 or 'not supplied')}</code></p>"
        "<table><tr><th>Section</th><th>Evidence</th><th>Status</th><th>Detail</th><th>Source</th></tr>"
        f"{rows}</table><p>{esc(card.note)}</p></body></html>"
    )


def items_from_dvc_lock(path: Path) -> list[EvidenceItem]:
    """Record DVC stage outputs and dependencies as dataset fingerprints."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Reading dvc.lock requires PyYAML: pip install pyyaml") from exc
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("stages"), dict):
        raise TypeError("dvc.lock must contain a 'stages' mapping.")
    items = []
    for stage, body in raw["stages"].items():
        for kind in ("deps", "outs"):
            for entry in (body or {}).get(kind, []) or []:
                digest = entry.get("md5") or entry.get("sha256")
                if entry.get("path") and digest:
                    items.append(EvidenceItem(section="dataset", name=f"{stage}:{kind}:{entry['path']}",
                                              status="verified", detail=str(digest), source=path.name))
    if not items:
        raise ValueError("dvc.lock contained no hashed dependencies or outputs.")
    return items


def items_from_mlflow_run(run_dir: Path) -> list[EvidenceItem]:
    """Record parameters and latest metrics from an MLflow file-store run directory."""
    params, metrics = run_dir / "params", run_dir / "metrics"
    if not params.is_dir() and not metrics.is_dir():
        raise ValueError(f"{run_dir} is not an MLflow file-store run (no params/ or metrics/ directory).")
    items: list[EvidenceItem] = []
    for file in sorted(params.glob("*")) if params.is_dir() else []:
        items.append(EvidenceItem(section="training", name=file.name, status="verified",
                                  detail=file.read_text(encoding="utf-8").strip(), source=run_dir.name))
    for file in sorted(metrics.glob("*")) if metrics.is_dir() else []:
        lines = [ln.split() for ln in file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines and len(lines[-1]) >= 2:
            items.append(EvidenceItem(section="performance", name=file.name, status="verified",
                                      detail=lines[-1][1], source=run_dir.name))
    return items


def load_items(path: Path) -> list[EvidenceItem]:
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("Evidence items file must be a JSON list.")
    return [EvidenceItem.model_validate(entry) for entry in raw]
