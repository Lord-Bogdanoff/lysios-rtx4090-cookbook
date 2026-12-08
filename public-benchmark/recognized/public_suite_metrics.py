#!/usr/bin/env python3
"""Summarize local benchmark timing and prepare offline HumanEval scoring input."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def read_rows(file):
    with file.open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def quantile(values, fraction):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(values) - 1) * fraction
    left = int(position)
    return ordered[left] + (ordered[min(left + 1, len(values) - 1)] - ordered[left]) * (position - left)


def timing_summary(rows):
    successful = [row for row in rows if not row.get("error")]
    observed = [row["timing"] for row in successful]
    steady = [t for t in observed if (t.get("decode_s") or 0) > 0 and t["completion_tokens"] > 1]
    first = [t["ttft_s"] for t in observed if t.get("ttft_s") is not None]
    durations = [t["wall_s"] for t in observed if t.get("wall_s") is not None]
    tokens = sum(t["completion_tokens"] - 1 for t in steady)
    decode_s = math.fsum(t["decode_s"] for t in steady)
    rates = [(t["completion_tokens"] - 1) / t["decode_s"] for t in steady]
    end_to_end_rates = [
        t["completion_tokens"] / (t["ttft_s"] + t["decode_s"])
        for t in steady if t.get("ttft_s") is not None
    ]
    return {
        "completed_requests": len(successful),
        "transport_failure_count": len(rows) - len(successful),
        "finish_counts": dict(Counter(row.get("finish_reason") or "missing" for row in rows)),
        "requests_retried": sum(row.get("attempts", 1) > 1 for row in rows),
        "steady_timing_requests": len(steady),
        "prompt_tokens": sum(t["prompt_tokens"] for t in observed),
        "completion_tokens_including_reasoning": sum(t["completion_tokens"] for t in observed),
        "post_first_timed_tokens": tokens,
        "decode_s": decode_s,
        "pooled_steady_decode_tok_s": tokens / decode_s if decode_s else None,
        "mean_per_request_decode_tok_s": statistics.mean(rates) if rates else None,
        "mean_per_request_end_to_end_tok_s": statistics.mean(end_to_end_rates) if end_to_end_rates else None,
        "end_to_end_timing_requests": len(end_to_end_rates),
        "per_request_decode_tok_s_median": statistics.median(rates) if rates else None,
        "per_request_decode_tok_s_p10": quantile(rates, 0.10),
        "per_request_decode_tok_s_p90": quantile(rates, 0.90),
        "ttft_s_median": statistics.median(first) if first else None,
        "ttft_s_p90": quantile(first, 0.90),
        "request_wall_s_sum": math.fsum(durations),
        "request_wall_s_median": statistics.median(durations) if durations else None,
        "request_wall_s_p90": quantile(durations, 0.90),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--evalplus-input", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.generation)
    expected = [row["id"] for row in read_rows(args.inputs)]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or not set(ids) <= set(expected):
        raise ValueError("duplicate or unexpected task ID")
    if args.evalplus_input:
        by_id = {row["id"]: row for row in rows}
        with args.evalplus_input.open("w", encoding="utf-8") as fp:
            for task_id in expected:
                row = by_id.get(task_id, {})
                code_answer = row.get("answer", "") if row.get("finish_reason") == "stop" and not row.get("error") else ""
                fp.write(json.dumps({"task_id": task_id, "solution": code_answer}, ensure_ascii=True) + "\n")
    print(json.dumps({
        "expected_cases": len(expected), "recorded_cases": len(rows), "missing_cases": len(expected) - len(rows),
        **timing_summary(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
