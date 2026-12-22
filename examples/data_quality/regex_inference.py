"""Regular-expression inference with explanations, negative examples and generalisation levels."""

import veripattern as vp

samples = ["INV-2024-0001", "INV-2025-0234", "INV-2026-0045"]
pattern = vp.infer_regex(samples)
print(pattern.regex)
print(pattern.explain())

# Optional trailing component and several formats:
print(vp.infer_regex(["555-1234", "555-1234 x12", "555-9999"]).regex)

# Negative examples constrain generalisation; if they cannot be separated the result says so:
conflict = vp.infer_regex(["abc", "def", "ghi", "jkl", "mno"], negatives=["pqr"])
print(conflict.status, "-", conflict.warnings[-1])

# Generalisation levels:
data = ["AB-1", "AB-22", "AB-333"] * 4
for level in ("conservative", "balanced", "broad"):
    print(level, vp.infer_regex(data, level=level).regex)

# Identifiers whose letters and digits interleave without a stable literal become one alphanumeric format:
import random

rng = random.Random(7)
uuids = ["-".join("".join(rng.choice("0123456789abcdef") for _ in range(k)) for k in (8, 4, 4, 4, 12)) for _ in range(40)]
print("uuid:", vp.infer_regex(uuids).regex)

# Values with no shared format are declined instead of overfitted; `reason` says why:
words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "then", "runs", "away", "from", "big", "angry", "farmer", "who", "has", "red", "barn"]
text = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 9))).capitalize() + rng.choice([".", "", "!"]) for _ in range(100)]
declined = vp.infer_regex(text)
print("free text:", declined.status, declined.reason, declined.regex)
