#!/usr/bin/env python3
"""Prepare benchmark generations from the pinned public JSONL inputs."""

import argparse
import hashlib
import json
from pathlib import Path


def read_fixture(path, expected_hash, count):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"unexpected SHA-256 for {path.name}")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(rows) != count:
        raise ValueError(f"expected {count} rows in {path.name}")
    return rows


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human_eval", type=Path, help="decompressed official HumanEvalPlus v0.1.10 JSONL")
    parser.add_argument("math500", type=Path, help="pinned HuggingFaceH4 MATH-500 test.jsonl")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    human_eval = read_fixture(
        args.human_eval, "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f", 164,
    )
    math500 = read_fixture(
        args.math500, "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132", 500,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "humaneval-inputs.jsonl", (
        {
            "id": row["task_id"],
            "messages": [
                {"role": "system", "content": "You are a Python coding assistant."},
                {
                    "role": "user",
                    "content": "Complete the following Python function. Return the complete code, including any imports, in a Python code block.\n\n"
                    + "```python\n" + row["prompt"].strip() + "\n```",
                },
            ],
        }
        for row in human_eval
    ))
    save(args.output / "math500-inputs.jsonl", (
        {
            "id": row["unique_id"],
            "messages": [{
                "role": "user",
                "content": "Solve the following problem. Show your work and put the final answer in \\boxed{...}.\n\n" + row["problem"],
            }],
        }
        for row in math500
    ))


if __name__ == "__main__":
    main()
