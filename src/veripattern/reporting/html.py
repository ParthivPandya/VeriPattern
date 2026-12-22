"""Self-contained, escaped HTML and Markdown rendering. All user-derived text is HTML-escaped; no external assets."""

from __future__ import annotations

import html as _html
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from veripattern.quality.results import ValidationResult

_STYLE = (
    "body{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:2rem auto;max-width:1000px;color:#1b1f24;padding:0 1rem}"
    "h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #d0d7de;padding-bottom:.2rem}"
    "table{border-collapse:collapse;width:100%;margin:.5rem 0}th,td{border:1px solid #d0d7de;padding:.3rem .5rem;text-align:left;"
    "vertical-align:top}th{background:#f6f8fa}code{background:#f6f8fa;padding:0 .25rem;border-radius:3px}"
    ".ok{color:#1a7f37;font-weight:600}.bad{color:#cf222e;font-weight:600}.warn{color:#9a6700;font-weight:600}"
    ".muted{color:#57606a}.pill{display:inline-block;padding:0 .5rem;border-radius:1rem;background:#eaeef2}"
)


def esc(value: Any) -> str:
    return _html.escape("" if value is None else str(value), quote=True)


def page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>{esc(title)}</title><style>{_STYLE}</style></head><body><h1>{esc(title)}</h1>{body}</body></html>"
    )


def table_html(headers: Sequence[str], rows: Iterable[Sequence[Any]], *, code_cols: Iterable[int] = ()) -> str:
    code = set(code_cols)
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{'<code>' + esc(c) + '</code>' if j in code and c not in (None, '') else esc(c)}</td>" for j, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def table_md(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    def cell(v: Any) -> str:
        return ("" if v is None else str(v)).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def discovery_to_html(profile: Any, *, include_examples: bool = False) -> str:
    body = f'<p class="muted">Source: {esc(profile.source)} &middot; generalisation level: {esc(profile.config.level)} &middot; patterns are <b>candidates</b>, not approved rules.</p>'
    for name, col in profile.columns.items():
        body += f"<h2>{esc(name)} <span class=\"pill\">{esc(col.inferred_type)}</span></h2>"
        body += f"<p>{col.n_rows} rows &middot; {col.null_pct:.1%} missing &middot; {col.n_empty} empty &middot; {col.n_distinct} distinct</p>"
        rows = []
        for p in col.patterns:
            rows.append((p.regex, p.description, f"{p.coverage:.1%}", f"{p.support}/{p.total}", p.role, ", ".join(p.examples) if include_examples else "(redacted)"))
        if rows:
            body += table_html(["pattern", "description", "coverage", "support", "role", "examples"], rows, code_cols=[0])
        if col.unclassified:
            body += f"<p class=\"warn\">Unclassified: {col.unclassified_pct:.1%} ({col.unclassified} value(s)) &mdash; not necessarily invalid.</p>"
        for sem in col.semantic_candidates:
            body += f"<p>Semantic candidate: <code>{esc(sem['pattern'])}</code> ({sem['coverage']:.1%})</p>"
        for note in [*col.ambiguity, *col.limitations]:
            body += f'<p class="muted">{esc(note)}</p>'
    return page("VeriPattern pattern discovery", body)


def profile_body(profile: Any, *, include_values: bool = False) -> str:
    d = profile.dataset
    s = profile.score
    cls = {"ok": "ok", "review": "warn", "attention": "bad", "critical": "bad"}.get(s["status"], "muted")
    body = f'<p>Quality score: <span class="{cls}">{s["score"]:.1%} ({esc(s["status"])})</span>'
    if profile.approximate:
        body += f' &middot; <span class="warn">approximate: {profile.n_rows} of {profile.sampled_from} rows sampled</span>'
    body += "</p>"
    body += "<h2>Dataset</h2>" + table_html(["metric", "value"], [(k, v) for k, v in d.items() if k != "dtype_distribution"] + [("dtypes", ", ".join(f"{k}={v}" for k, v in d["dtype_distribution"].items()))])
    body += "<h2>Score components</h2>" + table_html(["component", "value", "weight"], [(k, f"{v:.1%}", s["weights"][k]) for k, v in s["components"].items()])
    body += f'<p class="muted">Formula: {esc(s["formula"])}</p>'
    rows = [(c.name, c.dtype, f"{c.missing_pct:.1%}", c.unique, c.top_formats[0]["mask"] if c.top_formats else "", c.stats.get("min", c.stats.get("range", {}).get("min", "")), c.stats.get("max", c.stats.get("range", {}).get("max", ""))) for c in profile.columns.values()]
    body += "<h2>Columns</h2>" + table_html(["column", "type", "missing", "unique", "top format", "min", "max"], rows, code_cols=[4])
    if include_values:
        for c in profile.columns.values():
            if c.top_values:
                body += f"<h2>Top values: {esc(c.name)}</h2>" + table_html(["value", "count"], c.top_values)
    else:
        body += '<p class="muted">Raw values are not included. Formats are shown as masks (A upper, a lower, 9 digit).</p>'
    if profile.issues:
        body += "<h2>Issues</h2>" + table_html(["severity", "code", "column", "message"], [(i.severity.value, i.code, i.column, i.message) for i in profile.issues])
    if profile.relationships:
        body += "<h2>Relationships</h2>" + table_html(["kind", "detail"], [(k, v) for k, v in profile.relationships.items() if v])
    return body


def profile_to_html(profile: Any, *, include_values: bool = False) -> str:
    return page(f"VeriPattern data profile: {profile.source}", profile_body(profile, include_values=include_values))


def combined_report_html(title: str, profile: Any | None = None, validation: Any | None = None, drift: Any | None = None, *, include_values: bool = False) -> str:
    """One self-contained page combining the profile, a validation result and a drift report."""
    body = ""
    if profile is not None:
        body += "<section><h2>Data profile</h2>" + profile_body(profile, include_values=include_values).replace("<h2>", "<h3>").replace("</h2>", "</h3>") + "</section>"
    if validation is not None:
        body += "<section><h2>Validation</h2>" + validation_body(validation, include_values=include_values).replace("<h2>", "<h3>").replace("</h2>", "</h3>") + "</section>"
    if drift is not None:
        body += "<section><h2>Drift</h2>" + drift_body(drift).replace("<h2>", "<h3>").replace("</h2>", "</h3>") + "</section>"
    return page(title, body)


def drift_body(report: Any) -> str:
    s = report.summary
    sim = report.similarity["score"]
    body = f"<p>Structural similarity: <b>{'n/a' if sim is None else format(sim, '.0%')}</b> &middot; max severity: <b>{esc(s['max_severity'])}</b> &middot; rows {s['baseline_rows']} &rarr; {s['current_rows']}</p>"
    body += '<p class="muted">Input-data drift only; not evidence of concept drift or model degradation. The similarity score is descriptive, not statistical certainty.</p>'
    body += "<h2>Similarity components</h2>" + table_html(["component", "score", "weight"], [(k, f"{v:.1%}", report.similarity["weights"][k]) for k, v in report.similarity["components"].items()])
    rows = [(f.severity.value, f.column, f.kind, f.explanation, "" if f.affected_pct is None else f"{f.affected_pct:.1%}", "accepted" if f.accepted else "") for f in report.findings]
    body += "<h2>Changes detected</h2>" + (table_html(["severity", "column", "kind", "explanation", "affected", ""], rows) if rows else "<p>None.</p>")
    for note in report.notes:
        body += f'<p class="muted">{esc(note)}</p>'
    return body


def drift_to_html(report: Any) -> str:
    return page("VeriPattern drift report", drift_body(report))


def validation_result_to_html(result: ValidationResult, *, include_values: bool = False) -> str:
    return page("VeriPattern validation report", validation_body(result, include_values=include_values))


def validation_body(result: ValidationResult, *, include_values: bool = False) -> str:
    s = result.summary
    status = '<span class="ok">VALID</span>' if result.valid else '<span class="bad">INVALID</span>'
    summary_rows = [(k, v) for k, v in s.items() if k != "issues_by_code"]
    body = f"<p>{status} &mdash; {esc(result.explanation)}</p>"
    body += "<h2>Summary</h2>" + table_html(["metric", "value"], summary_rows)
    if s["issues_by_code"]:
        body += "<h2>Issues by code</h2>" + table_html(["code", "occurrences"], sorted(s["issues_by_code"].items()))
    rows = []
    for issue in result.issues:
        d = issue.to_dict(include_values=include_values)
        actual = d.get("actual") or {}
        rows.append((d["severity"], d["code"], d["column"], d["row"], d["message"], d["expected"], ", ".join(f"{k}={v}" for k, v in actual.items())))
    body += "<h2>Issues (sample)</h2>" + table_html(["severity", "code", "column", "row", "message", "expected", "actual"], rows)
    if not include_values:
        body += '<p class="muted">Offending values are redacted; only their type and length are shown.</p>'
    return body
