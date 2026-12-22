"""Validate a chat-format training file. Reports contain counts and row numbers, never record text."""

from pathlib import Path

import veripattern as vp

path = Path(__file__).parent / "data" / "chat_sample.jsonl"
report = vp.llm.validate_dataset(path, format="chat", max_tokens=2048)
report.show()
print("\nvalid:", report.valid)
print("token counts are", report.stats["token_count_method"])
