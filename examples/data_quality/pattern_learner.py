"""F15: learn an interpretable pattern from examples, explain it segment by segment, and keep learning."""

import veripattern as vp

learner = vp.PatternLearner()
learner.fit(["AB-2024-001", "CD-2025-002", "EF-2026-003"])
print(learner.explain())

# The pattern is a hypothesis: three examples are "insufficient" evidence. More data refines it:
learner.partial_fit([f"{chr(65 + i % 26)}{chr(66 + i % 25)}-{2020 + i % 7}-{i:03d}" for i in range(60)])
print("after more examples:", learner.regex_, "| examples seen:", learner.n_examples_)
print("matches GH-2027-004:", learner.matches("GH-2027-004"), "| matches gh-2027-004:", learner.matches("gh-2027-004"))

# Placeholders do not distort the main format; they are set aside and reported:
noisy = vp.PatternLearner().fit([f"AB-{i % 9000:04d}" for i in range(990)] + ["N/A"] * 5 + ["???"] * 5)
print("with placeholders:", noisy.regex_, "| set aside:", noisy.result_.set_aside_count)

# Free text has no shared format, and the learner says so instead of overfitting:
words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "then", "runs", "away", "from", "big", "farmer"]
text = [" ".join(words[(i * k) % len(words)] for k in range(1, 2 + i % 8)) + (".", "", "!")[i % 3] for i in range(150)]
print("free text:", vp.PatternLearner().fit(text).explain().splitlines()[0])
