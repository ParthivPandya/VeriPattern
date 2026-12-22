"""F17: what changed between two versions of a dataset, and what could break consumers."""

import veripattern as vp

old = [{"customer_id": f"CUS-{i:06d}", "name": f"name{i}", "age": 20 + i % 50, "plan": "free" if i % 2 else "pro"} for i in range(500)]
new = [dict(r) for r in old[20:]]  # 20 customers removed
new += [{"customer_id": f"CUS-{i:06d}", "name": f"name{i}", "age": 30, "plan": "free"} for i in range(500, 530)]  # 30 added
for r in new[:12]:
    r["plan"] = "enterprise"  # 12 modified
for r in new:
    r["country"] = "US"  # a column was added
    r["email"] = f"{r['name']}@example.com"
    del r["name"]  # a column was removed

diff = vp.diff(old, new, key="customer_id")
diff.show()
print()
print("breaking:", [(c["column"], c["kind"]) for c in diff.breaking_changes])
print("values appear in the report only on request:", "name0" not in diff.to_json(), "|", "examples" in diff.to_dict(include_values=True))
