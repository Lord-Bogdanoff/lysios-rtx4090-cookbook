#!/usr/bin/env python3
"""Prepare the full EvalPlus MBPP+ v0.2.0 prompt-only input suite."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="decompressed official MbppPlus v0.2.0 JSONL")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.fixture.read_bytes()
    if hashlib.sha256(data).hexdigest() != "b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad":
        raise ValueError("unexpected official MBPP+ fixture digest")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = {row["task_id"] for row in rows}
    if len(rows) != 378 or len(ids) != 378 or not all(x.startswith("Mbpp/") for x in ids):
        raise ValueError("expected all 378 unique MBPP+ v0.2.0 task IDs")
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            prompt = (
                "Implement the Python function requested below. Return the complete code, "
                "including any imports, in a Python code block.\n\n"
                + "```python\n" + row["prompt"] + "```"
            )
            record = {
                "id": row["task_id"],
                "messages": [
                    {"role": "system", "content": "You are a Python coding assistant."},
                    {"role": "user", "content": prompt},
                ],
            }
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
