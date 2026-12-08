#!/usr/bin/env python3
"""Compare full context and local two-hop retrieval on the same model and questions."""

import argparse
import http.client
import json
import statistics
import time
from pathlib import Path

from long_context_tasks import QUOTE_FIRST_SYS, bm25_retrieve, build_tasks, extract_answer
from run_public_suite import MODEL, PORT, get_json, keep_result, load_jsonl, wait_for_idle


ARMS = ("full_context", "two_hop_retrieval")
SEED = 20261205


def completion(messages):
    payload = {
        "model": MODEL, "messages": messages, "temperature": 0.0, "seed": SEED, "stream": False,
    }
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"completion HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


def measure(task, arm):
    wait_for_idle()
    start = time.perf_counter()
    if arm == "two_hop_retrieval":
        document = "RETRIEVED EXCERPTS:\n" + bm25_retrieve(task["sections"], task["question"], top_k=14)
    else:
        document = "\n".join(task["sections"])
    text = f"{document}\n\nQUESTION:\n{task['question']}"
    prep_s = time.perf_counter() - start
    body = completion([
        {"role": "system", "content": QUOTE_FIRST_SYS},
        {"role": "user", "content": text},
    ])
    elapsed = time.perf_counter() - start
    choice = body["choices"][0]
    stop = choice["finish_reason"]
    actual = extract_answer(choice["message"].get("content") or "")
    usage = body["usage"]
    stats = get_json("/v1/stats").get("last_request") or {}
    stats_match = (
        stats.get("prompt_tokens") == usage["prompt_tokens"]
        and stats.get("generated_tokens") == usage["completion_tokens"]
    )
    return {
        "id": task["id"], "kind": task["kind"], "arm": arm,
        "correct": stop == "stop" and actual == task["answer"].strip(),
        "finish_reason": stop,
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
        "client_prep_s": prep_s, "time_to_answer_s": elapsed,
        "reused_tokens": stats.get("reused_tokens") if stats_match else None,
        "prefill_s": stats.get("prefill_s") if stats_match else None,
    }


def summarize(rows):
    result = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        result[arm] = {
            "tasks": len(group), "passed": sum(r["correct"] for r in group),
            "total_time_s": sum(r["time_to_answer_s"] for r in group),
            "median_time_to_answer_s": statistics.median(r["time_to_answer_s"] for r in group),
            "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in group),
            "median_client_prep_s": statistics.median(r["client_prep_s"] for r in group),
        }
    return {
        "arms": result, "cases": rows,
        "full_context_over_retrieval_total_time_ratio": result[ARMS[0]]["total_time_s"] / result[ARMS[1]]["total_time_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()

    tasks = build_tasks()
    known_ids = {item["id"] for item in tasks}
    rows = load_jsonl(args.checkpoint)
    visited = {(r["id"], r["arm"]) for r in rows}
    if len(visited) != len(rows) or any(i not in known_ids or a not in ARMS for i, a in visited):
        raise ValueError("checkpoint has duplicate or unexpected results")
    for i, task in enumerate(tasks):
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        for arm in order:
            if (task["id"], arm) in visited:
                continue
            row = measure(task, arm)
            keep_result(args.checkpoint, row)
            rows.append(row)
            print(
                f"{i+1}/{len(tasks)} {arm} {row['time_to_answer_s']:.2f}s"
                f" prompt_tokens={row['prompt_tokens']} correct={row['correct']}"
                f" reused_tokens={row['reused_tokens']}", flush=True,
            )
            time.sleep(0.25)
    report = summarize(rows)
    args.summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["arms"]), flush=True)


if __name__ == "__main__":
    main()
