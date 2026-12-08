#!/usr/bin/env python3
"""Example: Self-Validated Differential Clustering + OracleFuzz on a self-contained coding problem."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_cookbook import solve_coding_diffcluster


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()

    problem = (
        "Given an integer N (1 <= N <= 10^5) and an array A of N integers (1 <= A_i <= 10^9), "
        "find the number of pairs (i, j) with 1 <= i < j <= N such that (A_i - A_j) is divisible by 200.\n"
        "Input:\nLine 1: N\nLine 2: A_1 A_2 ... A_N\nOutput:\nA single integer."
    )
    public_samples = [
        ("6\n123 223 123 523 200 2000\n", "4"),
        ("5\n1 2 3 4 5\n", "0"),
    ]
    res = solve_coding_diffcluster(problem, public_samples, endpoint=args.endpoint, model=args.model)
    print(
        f"picked={res['picked']} | public_pass={res['public_pass']} | oracle_verified={res['oracle_verified']} "
        f"| candidates={res['n_candidates']} | tokens={res['completion_tokens']} | wall={res['wall_s']}s"
    )
    print("\n--- Selected Code ---\n" + res["code"])


if __name__ == "__main__":
    main()
