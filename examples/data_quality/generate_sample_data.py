"""Generate the small synthetic sample datasets used by the examples (no real personal data; fixed seed).

Run: python examples/data_quality/generate_sample_data.py
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent / "data"
COUNTRIES = ["US", "IN", "DE", "BR"]


def customers(n: int, seed: int, prefix: str = "CUS", drift: bool = False) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "customer_id": f"{prefix}-{i:06d}",
            "age": rng.randint(18, 67) + (15 if drift else 0),
            "email": f"user{i}@example.com",
            "country": rng.choice(COUNTRIES + (["FR"] if drift else [])),
            "amount": round(rng.expovariate(1 / (120 if not drift else 300)), 2),
            "signup": f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "churned": rng.choice([0, 1]),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    write_csv(HERE / "customers.csv", customers(200, 1))
    new = customers(200, 2, prefix="CUSTOMER", drift=True)
    for i in (3, 17, 42):
        new[i]["email"] = "not-an-email"
    new[5]["age"] = 250
    write_csv(HERE / "customers_new.csv", new)
    messy = customers(60, 3)
    for i, row in enumerate(messy):
        if i % 7 == 0:
            row["country"] = row["country"].lower()
        if i % 5 == 0:
            row["email"] = f"  {row['email'].upper()} "
        row["age"] = str(row["age"])
    write_csv(HERE / "customers_messy.csv", messy)
    rng = random.Random(4)
    topics = ["gardening", "astronomy", "cooking", "chess", "sailing"]
    with open(HERE / "chat_sample.jsonl", "w", encoding="utf-8") as handle:
        for i in range(40):
            topic = rng.choice(topics)
            record = {"messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": f"Give me tip {i} about {topic} for beginners."},
                {"role": "assistant", "content": f"For {topic}: start small and keep notes (tip {i})."},
            ]}
            if i == 11:
                record["messages"][1]["content"] += " Contact me at jane.doe@example.com."
            handle.write(json.dumps(record) + "\n")
        handle.write(json.dumps({"messages": [{"role": "user", "content": "Hello?"}]}) + "\n")


if __name__ == "__main__":
    main()
    print(f"wrote sample data to {HERE}")
