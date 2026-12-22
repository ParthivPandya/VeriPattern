"""Profile a dataset and export terminal, JSON, HTML and Markdown reports (raw values are not included by default)."""

import tempfile
from pathlib import Path

import veripattern as vp

csv_path = Path(__file__).parent / "data" / "customers_messy.csv"
report = vp.profile(csv_path, mode="detailed")
report.show()

out = Path(tempfile.mkdtemp())
report.to_html(out / "profile.html")
report.to_json(out / "profile.json")
(out / "profile.md").write_text(report.to_markdown(), encoding="utf-8")
print("\nquality score:", f"{report.score['score']:.1%}", "-", report.score["status"])
print("score components:", {k: round(v, 3) for k, v in report.score["components"].items()})
print("wrote", sorted(p.name for p in out.iterdir()))
