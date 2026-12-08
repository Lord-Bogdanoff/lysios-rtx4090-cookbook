#!/usr/bin/env python3
"""Benchmark one OpenAI-compatible loopback stream at a time with Python 3.9+.

Supply a JSONL file with one unique, non-sensitive label per line:
  {"label":"proof-1","prompt":"Prove or disprove that the sum is odd."}
  {"label":"code-1","messages":[{"role":"user","content":"Write a parser."}],
   "parameters":{"temperature":0,"reasoning_effort":"high"}}

The second example also belongs on a single line. Request parameters are optional.
Omit token limits when measuring naturally completed workloads. Run requests in
your chosen order and run the same fixture against each build you compare.
Output is JSON with labels, token counts, timings and SHA-256 of generated text.
TTFT and decode timings are client observations of SSE events. Token counts come
from reported usage, and the pooled rate is sum(n - 1) / sum(last - first).
The benchmark needs two separately observed text events. SSE coalescing can
affect timings; streamed tool-call arguments are outside this text benchmark.
"""

import argparse
import hashlib
import http.client
import ipaddress
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


class BenchmarkError(Exception):
    """A safe diagnostic that excludes prompt and response text."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BenchmarkError("endpoint redirected the request")


def completion_url(endpoint):
    try:
        url = urllib.parse.urlsplit(endpoint)
        host = url.hostname
        port = url.port
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        raise BenchmarkError("endpoint must be an HTTP or HTTPS loopback URL") from None
    if not loopback or url.scheme not in ("http", "https") or port == 0:
        raise BenchmarkError("endpoint must be an HTTP or HTTPS loopback URL")
    if url.username is not None or url.password is not None or url.query or url.fragment:
        raise BenchmarkError("endpoint must omit credentials, query and fragment")
    path = url.path.rstrip("/") or "/v1"
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urllib.parse.urlunsplit((url.scheme, url.netloc, path, "", ""))


def load_cases(path):
    labels = set()
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            prefix = f"fixture line {line_number}"
            try:
                case = json.loads(line)
            except ValueError:
                raise BenchmarkError(f"{prefix}: invalid JSON") from None
            if not isinstance(case, dict):
                raise BenchmarkError(f"{prefix}: expected a JSON object")
            label = case.get("label")
            if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", label):
                raise BenchmarkError(f"{prefix}: use a short, non-sensitive label")
            if label in labels:
                raise BenchmarkError(f"{prefix}: duplicate label")
            labels.add(label)

            if ("prompt" in case) == ("messages" in case):
                raise BenchmarkError(f"{prefix}: supply either prompt or messages")
            messages = case.get("messages")
            if "prompt" in case:
                if not isinstance(case["prompt"], str):
                    raise BenchmarkError(f"{prefix}: prompt must be a string")
                messages = [{"role": "user", "content": case["prompt"]}]
            if not isinstance(messages, list) or not messages or not all(
                isinstance(message, dict) for message in messages
            ):
                raise BenchmarkError(f"{prefix}: messages must be a nonempty array of objects")

            parameters = case.get("parameters", {})
            if not isinstance(parameters, dict):
                raise BenchmarkError(f"{prefix}: parameters must be an object")
            if {"model", "messages", "stream", "stream_options", "n"} & parameters.keys():
                raise BenchmarkError(f"{prefix}: parameters contain reserved request fields")
            yield label, messages, parameters


def sse_data(lines):
    """Yield assembled data fields on SSE event boundaries."""
    data = []
    for line in lines:
        line = line.rstrip(b"\r\n")
        if not line:
            if data:
                yield b"\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(b":")
        if field == b"data":
            data.append(value.removeprefix(b" "))


def read_stream(lines, started_at, clock=time.perf_counter):
    reasoning_hash = hashlib.sha256()
    answer_hash = hashlib.sha256()
    usage = None
    first = last = finished_at = None
    for data in sse_data(lines):
        arrived = clock()
        if data == b"[DONE]":
            finished_at = arrived
            break
        try:
            event = json.loads(data)
        except ValueError:
            raise BenchmarkError("invalid SSE JSON event") from None
        if not isinstance(event, dict) or event.get("error"):
            raise BenchmarkError("endpoint returned an invalid or unsuccessful SSE event")
        if event.get("usage") is not None:
            usage = event["usage"]

        choices = event.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise BenchmarkError("expected a single streamed choice")
        if not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise BenchmarkError("expected the first streamed choice")
        delta = choice.get("delta", {})
        if not isinstance(delta, dict):
            raise BenchmarkError("invalid streamed delta")
        if delta.get("tool_calls") or delta.get("function_call"):
            raise BenchmarkError("tool-call deltas are outside this text benchmark")
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        answer = delta.get("content") or ""
        refusal = delta.get("refusal") or ""
        if not all(isinstance(part, str) for part in (reasoning, answer, refusal)):
            raise BenchmarkError("expected text in the streamed delta")
        if reasoning or answer or refusal:
            if first is None:
                first = arrived
            last = arrived
            reasoning_hash.update(reasoning.encode("utf-8"))
            answer_hash.update(answer.encode("utf-8"))
            answer_hash.update(refusal.encode("utf-8"))

    if finished_at is None:
        raise BenchmarkError("stream ended without the SSE completion marker")
    if not isinstance(usage, dict):
        raise BenchmarkError("stream omitted token usage")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise BenchmarkError("stream omitted a valid prompt token count")
    if type(completion_tokens) is not int or completion_tokens < 2:
        raise BenchmarkError("at least two reported generated tokens are needed")
    if first is None or last is None or not started_at <= first < last <= finished_at:
        raise BenchmarkError("need at least two separately timed generated-text events")
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": first - started_at,
        "decode_s": last - first,
        "wall_s": finished_at - started_at,
        "reasoning_sha256": reasoning_hash.hexdigest(),
        "answer_sha256": answer_hash.hexdigest(),
    }


def run_case(opener, url, model, messages, parameters, timeout):
    payload = {
        **parameters,
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "n": 1,
    }
    try:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
    except ValueError:
        raise BenchmarkError("request contains an invalid JSON value") from None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started_at = time.perf_counter()
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise BenchmarkError("endpoint response is not an SSE stream")
            return read_stream(response, started_at)
    except urllib.error.HTTPError as error:
        raise BenchmarkError(f"endpoint returned HTTP {error.code}") from None
    except (OSError, http.client.HTTPException):
        raise BenchmarkError("could not read the loopback endpoint stream") from None


def summarize(results):
    decode_tokens = sum(row["completion_tokens"] - 1 for row in results)
    decode_s = math.fsum(row["decode_s"] for row in results)
    return {
        "request_count": len(results),
        "completion_tokens": sum(row["completion_tokens"] for row in results),
        "decode_tokens": decode_tokens,
        "decode_s": decode_s,
        "pooled_decode_tok_s": decode_tokens / decode_s,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", help="path to a JSONL case file")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1", help="local API base or completions URL")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="endpoint model ID")
    parser.add_argument("--timeout", type=float, default=120, help="socket timeout in seconds")
    args = parser.parse_args()
    label = None
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise BenchmarkError("timeout must be positive and finite")
        url = completion_url(args.endpoint)
        cases = list(load_cases(args.cases))
        if not cases:
            raise BenchmarkError("fixture contains no cases")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        results = []
        for label, messages, parameters in cases:
            row = run_case(opener, url, args.model, messages, parameters, args.timeout)
            results.append({"label": label, **row})
        print(json.dumps(summarize(results), indent=2, allow_nan=False))
    except (OSError, UnicodeError):
        parser.exit(1, "benchmark: could not read or encode benchmark data\n")
    except BenchmarkError as error:
        where = f" ({label})" if label is not None else ""
        parser.exit(1, f"benchmark{where}: {error}\n")


if __name__ == "__main__":
    main()
