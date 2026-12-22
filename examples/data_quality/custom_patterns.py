"""Register a custom semantic pattern, and look at the built-in registry."""

import veripattern as vp

vp.register_pattern(
    name="customer_id",
    regex=r"CUS-[0-9]{6}",
    description="Customer identifier",
    examples=["CUS-000001"],
    on_conflict="skip",  # re-running the script is harmless
)
print(vp.validate("CUS-000001", pattern="customer_id").valid)
print(vp.validate("CUS-1", pattern="customer_id").valid)

print(vp.get_pattern("email").describe())
print([p.name for p in vp.search_patterns("country")])

# Built-ins can never be replaced silently:
try:
    vp.register_pattern("email", r".+")
except Exception as exc:  # noqa: BLE001
    print(type(exc).__name__, "-", exc)
