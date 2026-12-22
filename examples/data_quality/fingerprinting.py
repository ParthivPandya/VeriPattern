"""Create, save, load and compare dataset fingerprints (no raw records are stored)."""

import tempfile
from pathlib import Path

import veripattern as vp

data = Path(__file__).parent / "data"
fingerprint = vp.fingerprint(data / "customers.csv")
print(fingerprint.describe())

out = Path(tempfile.mkdtemp()) / "customers.vpf"
fingerprint.save(out)
print("size on disk:", out.stat().st_size, "bytes; contains the first id?", "CUS-000001" in out.read_text(encoding="utf-8"))

baseline = vp.load_fingerprint(out)
report = baseline.compare(data / "customers_new.csv")
print(f"structural similarity: {report.similarity['score']:.0%}")
for finding in report.findings[:5]:
    print(f"  [{finding.severity.value}] {finding.column}: {finding.kind}")
