#!/usr/bin/env python3
"""CPU-only exercise for the pinned MATH-500 golds and final-answer policy.

Install into an isolated Python 3.10+ environment:
  python -m pip install 'math-verify[antlr4_13_2]==0.9.0' 'sympy==1.14.0'
Download the official HuggingFaceH4/MATH-500 test.jsonl at revision
6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be and pass its local filename:
  python math_verify_validation.py math-500.jsonl
Add --responses run.jsonl to score a complete attempt under that policy.
Use --expected-ids ids.json for a declared subset, with a JSON array of
official dataset IDs. Scores include every declared item in the denominator.
The JSON report excludes raw prompts, outputs, reasoning, and error text.
Only valid stop/length timings contribute to the pooled decode rate. Every
declared case, including caps, errors, and missing rows, contributes to accuracy.

Pass only the assistant's final content to score(), never its reasoning field.
The accepted output is a terminal balanced LaTeX box, or a terminal
Final answer:/Result: line with one math-delimited result or a plain number.
"""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path

from math_verify import LatexExtractionConfig, parse, verify


DATASET_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
DATASET_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
PACKAGES = {
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "antlr4-python3-runtime": "4.13.2",
    "sympy": "1.14.0",
    "mpmath": "1.3.0",
}
BOX = re.compile(r"(?<!\\)\\boxed\s*\{")
BOX_END = re.compile(r"(?:\s|[.!]|\$|\\\)|\\\])*$")
RESULT = re.compile(r"(?:\*\*)?(?:final\s+answer|result)(?:\*\*)?\s*:\s*(?:\*\*)?(.+)", re.IGNORECASE)
NUMBER = re.compile(r"[+\-−]?\d+(?:\.\d+)?")
MATH_DELIMITERS = (("$$", "$$"), (r"\(", r"\)"), (r"\[", r"\]"), ("$", "$"))
EXTRA_DELIMITER = re.compile(r"(?<!\\)\$|\\[\[\]()]", re.ASCII)
LATEX = [LatexExtractionConfig(boxed_match_priority=-1)]
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens")
SECOND_FIELDS = ("ttft_s", "decode_s", "wall_s")
TERMINAL_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call", "cancelled"}


class ScoringInputError(ValueError):
    """Input error with a diagnostic safe to print."""


def closing_brace(text, opening):
    depth = 1
    escaped = False
    for index in range(opening + 1, len(text)):
        character = text[index]
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def final_result(content):
    if not isinstance(content, str):
        return None
    text = content.rsplit("</think>", 1)[-1].strip()
    if not text or "<think>" in text:
        return None

    last_box = None
    for match in BOX.finditer(text):
        last_box = match
    if last_box:
        end = closing_brace(text, last_box.end() - 1)
        if end is not None and BOX_END.fullmatch(text[end + 1 :]):
            return text[last_box.end() : end].strip()

    last_line = text.splitlines()[-1].strip()
    terminal = RESULT.fullmatch(last_line)
    if not terminal:
        return None
    value = terminal.group(1).strip().removesuffix("**").rstrip(".!").strip()
    if NUMBER.fullmatch(value):
        return value
    for start, end in MATH_DELIMITERS:
        if value.startswith(start) and value.endswith(end):
            expression = value[len(start) : -len(end)].strip()
            if expression and not EXTRA_DELIMITER.search(expression):
                return expression
    return None


def parse_expression(expression):
    if not expression or EXTRA_DELIMITER.search(expression) or BOX.search(expression):
        return []
    return parse(
        f"${expression}$",
        extraction_config=LATEX,
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def normalized_gold(gold):
    # The authoritative answer field on three rows includes inline dollar
    # delimiters inside LaTeX prose. Treat those as formatting.
    return re.sub(r"(?<!\\)\$", "", gold.strip())


def score(gold, answer_content):
    gold_parsed = parse_expression(normalized_gold(gold))
    prediction = parse_expression(final_result(answer_content))
    return bool(gold_parsed and prediction and verify(gold_parsed, prediction))


def read_attempts(path, expected_ids):
    attempts = {}
    duplicates = set()
    input_errors = Counter()
    raw_count = 0
    with path.open("rb") as file:
        for line in file:
            if not line.strip():
                continue
            raw_count += 1
            try:
                record = json.loads(line)
            except ValueError:
                input_errors["malformed_json"] += 1
                continue
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                input_errors["invalid_row"] += 1
                continue
            case_id = record["id"]
            if case_id not in expected_ids:
                input_errors["unexpected_id"] += 1
            elif case_id in attempts:
                duplicates.add(case_id)
                input_errors["duplicate_row"] += 1
            else:
                attempts[case_id] = record
    return attempts, duplicates, raw_count, input_errors


def safe_timing(timing):
    if not isinstance(timing, dict):
        timing = {}
    result = {}
    for name in TOKEN_FIELDS:
        value = timing.get(name)
        result[name] = value if type(value) is int and value >= 0 else None
    for name in SECOND_FIELDS:
        value = timing.get(name)
        valid = type(value) in (int, float) and 0 <= value < math.inf
        result[name] = value if valid else None
    return result


def score_attempt(case_id, record, duplicate, gold_parsed):
    case = {"id": case_id, "correct": False, "terminal_status": None, "score_status": None, "timing": safe_timing(None)}
    if duplicate:
        case.update(terminal_status="duplicate", score_status="duplicate_response")
    elif record is None:
        case.update(terminal_status="missing", score_status="missing_response")
    else:
        case["timing"] = safe_timing(record.get("timing"))
        reason = record.get("finish_reason")
        answer = record.get("answer")
        if record.get("error") or reason in ("error", "transport_error"):
            case.update(terminal_status="error", score_status="transport_error")
        elif not isinstance(reason, str) or not reason:
            case.update(terminal_status="missing", score_status="missing_finish_reason")
        elif reason not in TERMINAL_REASONS:
            case.update(terminal_status="other", score_status="other_finish_reason")
        elif reason != "stop":
            status = "token_cap" if reason == "length" else "non_stop_finish"
            case.update(terminal_status=reason, score_status=status)
        elif not isinstance(answer, str) or not answer.strip():
            case.update(terminal_status="stop", score_status="empty_answer")
        else:
            result = final_result(answer)
            prediction = parse_expression(result)
            correct = bool(prediction and verify(gold_parsed, prediction))
            if not result:
                status = "missing_final_answer"
            elif not prediction:
                status = "unparseable_final_answer"
            else:
                status = "correct" if correct else "incorrect"
            case.update(terminal_status="stop", score_status=status, correct=correct)
    return case


def report_scores(path, gold_by_id, subset_path):
    expected_ids = set(gold_by_id)
    if subset_path:
        subset = json.loads(subset_path.read_bytes())
        if not isinstance(subset, list) or not subset or not all(isinstance(item, str) for item in subset):
            raise ScoringInputError("expected IDs must be a nonempty JSON array of strings")
        expected_ids = set(subset)
        if len(expected_ids) != len(subset) or not expected_ids <= gold_by_id.keys():
            raise ScoringInputError("expected IDs contain duplicates or unknown dataset entries")

    attempts, duplicates, raw_count, input_errors = read_attempts(path, expected_ids)
    cases = [
        score_attempt(case_id, attempts.get(case_id), case_id in duplicates, gold)
        for case_id, gold in gold_by_id.items()
        if case_id in expected_ids
    ]
    correct = sum(case["correct"] for case in cases)
    include_timing = []
    for case in cases:
        if case["terminal_status"] not in ("stop", "length"):
            continue
        timing = case["timing"]
        completion_tokens = timing["completion_tokens"]
        decode_s = timing["decode_s"]
        if completion_tokens is not None and completion_tokens >= 2 and decode_s is not None and decode_s > 0:
            include_timing.append((completion_tokens - 1, decode_s))
    total_tokens = sum(tokens for tokens, _ in include_timing)
    total_decode_s = math.fsum(seconds for _, seconds in include_timing)
    input_complete = len(attempts) == len(expected_ids) and not input_errors
    return {
        "declared_subset": len(expected_ids) != len(gold_by_id),
        "input_complete": input_complete,
        "complete_dataset": input_complete and len(expected_ids) == len(gold_by_id),
        "expected_cases": len(expected_ids),
        "response_rows": raw_count,
        "expected_cases_with_response": len(attempts),
        "missing_cases": len(expected_ids) - len(attempts),
        "input_error_counts": dict(input_errors),
        "correct": correct,
        "accuracy": correct / len(cases),
        "score_status_counts": dict(Counter(case["score_status"] for case in cases)),
        "timing": {
            "timed_cases": len(include_timing),
            "cases_excluded_from_decode_timing": len(cases) - len(include_timing),
            "post_first_tokens": total_tokens,
            "decode_s": total_decode_s,
            "pooled_decode_tok_s": total_tokens / total_decode_s if total_decode_s > 0 else None,
        },
        "cases": cases,
    }


def verify_finals():
    cases = (
        ("plain correct result", "42", "Final answer: 42", True),
        ("earlier correct mention", "42", "We initially get 42. Thus \\boxed{7}.", False),
        ("earlier correct box", "42", "$\\boxed{42}$ is incorrect here. $\\boxed{7}$", False),
        ("earlier correct only", "42", "Maybe \\boxed{42}, but the final result is different.", False),
        ("wrong explicit result", "42", "$\\boxed{42}$\nFinal answer: 7", False),
        ("correct explicit result", "42", "$\\boxed{7}$\n**Final answer:** 42.", True),
        ("ambiguous explicit result", "42", "Final answer: $42$ is wrong; $7$", False),
        ("nested braces", r"\frac{1}{2}", r"$$\boxed{\frac{2}{4}}$$", True),
        ("formatted explicit result", r"\frac{1}{2}", r"Result: $\frac{2}{4}$", True),
        ("malformed final box", "42", r"\boxed{42} then \boxed{\frac{1}{2}", False),
        ("unmarked reasoning", "42", "I tried 42. Then I changed my mind.", False),
        ("inline reasoning closed", "42", r"<think>\boxed{42}</think>\boxed{7}", False),
        ("inline reasoning open", "42", r"<think>\boxed{42}", False),
        ("empty final content", "42", "", False),
    )
    for label, gold, answer, expected in cases:
        if score(gold, answer) != expected:
            raise ValueError(f"synthetic final-answer case failed ({label})")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="path to the pinned test.jsonl")
    parser.add_argument("--responses", type=Path, help="local JSONL with assistant answers and timing")
    parser.add_argument("--expected-ids", type=Path, help="JSON array declaring a subset of official case IDs")
    args = parser.parse_args()
    if args.expected_ids and not args.responses:
        parser.error("--expected-ids requires --responses")
    logging.disable(logging.CRITICAL)
    for package, expected in PACKAGES.items():
        if importlib.metadata.version(package) != expected:
            parser.exit(1, f"dependency mismatch ({package} requires {expected})\n")
    try:
        data = args.dataset.read_bytes()
    except OSError:
        parser.exit(1, "could not read the local dataset\n")
    if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        parser.exit(1, "dataset SHA-256 mismatch\n")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 500 or len({row["unique_id"] for row in rows}) != 500:
        parser.exit(1, "expected 500 distinct dataset rows\n")

    parsed_count = 0
    explicit_box_count = 0
    gold_by_id = {}
    for row in rows:
        gold = row["answer"]
        expression = normalized_gold(gold)
        parsed = parse_expression(expression)
        gold_by_id[row["unique_id"]] = parsed
        parsed_count += bool(parsed)
        boxed = parse_expression(final_result(r"\boxed{" + expression + "}"))
        explicit_box_count += bool(parsed and boxed and verify(parsed, boxed))
    if (parsed_count, explicit_box_count) != (500, 500):
        parser.exit(1, f"gold verification failed ({parsed_count}/500 parsed, {explicit_box_count}/500 boxed)\n")
    try:
        synthetic_count = verify_finals()
    except ValueError as error:
        parser.exit(1, str(error) + "\n")
    report = {
        "benchmark": "MATH-500",
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "dataset_cases": len(rows),
        "math_verify_version": PACKAGES["math-verify"],
        "gold_parsed": parsed_count,
        "gold_matching_as_explicit_box": explicit_box_count,
        "synthetic_final_answer_checks": synthetic_count,
    }
    if args.responses:
        try:
            report.update(report_scores(args.responses, gold_by_id, args.expected_ids))
        except json.JSONDecodeError:
            parser.exit(1, "expected IDs file is not valid JSON\n")
        except UnicodeError:
            parser.exit(1, "expected UTF-8 input\n")
        except OSError:
            parser.exit(1, "could not read local scoring inputs\n")
        except ScoringInputError as error:
            parser.exit(1, str(error) + "\n")
    print(json.dumps(report, allow_nan=False))
    if args.responses and not report["input_complete"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
