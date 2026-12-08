#!/usr/bin/env python3
"""Example: Adaptive TIR-Python x Recursive Self-Aggregation (RSA) on a competition math problem."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_cookbook import solve_with_rsa_tir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()

    problem = (
        "How many positive integer divisors of 360000 are NOT divisible by 12? "
        "Put ONLY the final integer inside \\boxed{...}."
    )
    res = solve_with_rsa_tir(problem, endpoint=args.endpoint, model=args.model)
    print(
        f"answer={res['answer']} | mode={res['mode']} | candidates={res['candidates']} "
        f"| tools={res['tool_calls']} | tokens={res['completion_tokens']} | wall={res['wall_s']}s"
    )


if __name__ == "__main__":
    main()
