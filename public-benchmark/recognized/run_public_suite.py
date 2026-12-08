#!/usr/bin/env python3
"""Generate one greedy, checkpointed completion per public benchmark task."""

import argparse
import hashlib
import http.client
import json
import os
import time
from pathlib import Path


MODEL = "qwen4-35b-a3b"
PORT = 8080
MAX_TOKENS = 16384
SEED = 17


def get_json(path):
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


def wait_for_idle():
    while True:
        queue = get_json("/v1/stats")["queue"]
        running = queue.get("running")
        waiting = queue.get("waiting")
        if type(running) is not bool or type(waiting) is not int or waiting < 0:
            raise RuntimeError("invalid queue state")
        if not running and waiting == 0:
            return
        time.sleep(2)


def data_events(response):
    lines = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line:
            if lines:
                yield b"\n".join(lines)
                lines.clear()
        elif line.startswith(b"data:"):
            lines.append(line[5:].removeprefix(b" "))


def generate(messages):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": SEED,
        "max_completion_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    answer = []
    reasoning = []
    usage = None
    started_at = time.perf_counter()
    first = last = done = finish = None
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"generation HTTP {response.status}")
        for data in data_events(response):
            arrived = time.perf_counter()
            if data == b"[DONE]":
                done = arrived
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError("server returned a stream error")
            if event.get("usage"):
                usage = event["usage"]
            if not event.get("choices"):
                continue
            choice = event["choices"][0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            reply = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if reply or thought:
                first = arrived if first is None else first
                last = arrived
                answer.append(reply)
                reasoning.append(thought)
    finally:
        connection.close()

    if done is None or not isinstance(usage, dict) or not finish:
        raise RuntimeError("stream omitted completion marker, stop reason, or usage")
    return {
        "answer": "".join(answer),
        "reasoning": "".join(reasoning),
        "finish_reason": finish,
        "error": None,
        "timing": {
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "ttft_s": first - started_at if first is not None else None,
            "decode_s": last - first if first is not None and last > first else None,
            "wall_s": done - started_at,
        },
    }


def load_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()] if path.exists() else []


def keep_result(file, result):
    with file.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(result, ensure_ascii=True) + "\n")
        fp.flush()
        os.fsync(fp.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="explicit pilot record count with a separate output path")
    args = parser.parse_args()
    cases = load_jsonl(args.cases)[:args.limit]
    if not cases or len(cases) != len({case["id"] for case in cases}):
        raise ValueError("suite has no cases or has duplicate IDs")
    suite_hash = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    saved = load_jsonl(args.output)
    ids = {row["id"] for row in saved}
    if len(ids) != len(saved) or any(row["suite_sha256"] != suite_hash for row in saved):
        raise ValueError("output checkpoint has duplicate IDs or different suite input")
    if not ids <= {case["id"] for case in cases}:
        raise ValueError("checkpoint case IDs extend beyond the declared suite")
    models = get_json("/v1/models").get("data", [])
    if not any(item.get("id") == MODEL and item.get("max_model_len") == 131072 for item in models):
        raise RuntimeError("expected Lysios model or context is unavailable")
    print(f"suite={args.cases.name} cases={len(cases)} checkpoint={len(ids)} max_completion_tokens={MAX_TOKENS}", flush=True)
    for index, case in enumerate(cases, 1):
        if case["id"] in ids:
            continue
        wait_for_idle()
        for attempt in range(1, 3):
            try:
                result = generate(case["messages"])
                break
            except (RuntimeError, OSError, KeyError, ValueError, http.client.HTTPException) as error:
                print(f"transient response error index={index} attempt={attempt} type={type(error).__name__}", flush=True)
                if attempt == 2:
                    result = {"answer": "", "reasoning": "", "finish_reason": None, "timing": {}, "error": type(error).__name__}
                else:
                    time.sleep(2)
                    wait_for_idle()
        keep_result(args.output, {**result, "id": case["id"], "suite_sha256": suite_hash, "attempts": attempt})
        if index <= 3 or index % 10 == 0 or index == len(cases) or result["error"]:
            t = result["timing"]
            print(f"{index}/{len(cases)} stop={result['finish_reason']} tokens={t.get('completion_tokens')} error={result['error']}", flush=True)
        time.sleep(0.15)
    wait_for_idle()


if __name__ == "__main__":
    main()
