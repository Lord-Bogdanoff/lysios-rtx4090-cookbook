#!/usr/bin/env python3
"""Verify a local OpenAI-compatible loopback endpoint (Python 3.9+).

Checks:
  1. /health returns HTTP 200 and reports no active/queued requests (where reported).
  2. /v1/models advertises the expected model alias; opt-in --expected-ctx checks max_model_len
     where supported by the server.
  3. /v1/stats.queue (where supported by Seppia) is verified idle (running=false, waiting=0)
     before probing and after completion.
  4. Deterministic temperature=0 repeat-run parity (two bounded SSE streams produce identical
     completion token counts and identical reasoning + answer SHA-256 digests).
  5. Stochastic fallback smoke test (temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.2).
  6. Optional --verify-wide-spec observational telemetry check (requires Seppia /v1/stats): runs a
     synthetic 12K-token retrieval query, requires well-formed /v1/stats telemetry and the expected
     retrieval output, and records spec_tokens_per_round (tau). Observing tau > 8.0 provides
     evidence of wider (B > 8) speculation on that request, whereas tau <= 8.0 is recorded as
     inconclusive for profile identity (not a release failure, because whole-request average tau
     depends on prompt and reasoning acceptance).

Client post-first-token steady decode rate is reported only when at least two completion tokens
and two separated SSE text timestamps (t_last > t_first) are observed; otherwise null is reported.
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
import urllib.parse


def parse_loopback_base(endpoint: str):
    url = urllib.parse.urlsplit(endpoint)
    host = url.hostname
    if url.scheme != "http" or not (host == "localhost" or ipaddress.ip_address(host).is_loopback):
        raise ValueError("endpoint must be an http:// loopback URL (e.g., http://127.0.0.1:8080)")
    if url.username is not None or url.password is not None or url.path not in ("", "/") or url.query or url.fragment:
        raise ValueError("endpoint must be a loopback origin without credentials, a path, a query or a fragment")
    return host, 80 if url.port is None else url.port


def get_json(host: str, port: int, path: str, timeout: float = 10.0):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return resp.status, None
        return resp.status, (json.loads(body) if body else None)
    finally:
        conn.close()


def assert_seppia_queue_idle(stats_obj: dict, phase: str):
    queue = stats_obj.get("queue")
    if not isinstance(queue, dict):
        sys.exit(f"FAIL: /v1/stats omitted queue object ({phase})")
    running = queue.get("running")
    waiting = queue.get("waiting")
    if type(running) is not bool or type(waiting) is not int or waiting < 0:
        sys.exit(f"FAIL: /v1/stats returned invalid queue state ({phase})")
    if running or waiting:
        sys.exit(f"FAIL: /v1/stats.queue is not idle ({phase})")
    return queue


def stream_completion(host: str, port: int, model: str, messages: list, extra: dict, timeout: float = 180.0):
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    raw_body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    t_first = t_last = None
    r_hash = hashlib.sha256()
    a_hash = hashlib.sha256()
    answer_parts = []
    usage = None
    saw_done = False

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=raw_body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from /v1/chat/completions")
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                a_txt = delta.get("content") or ""
                if r_txt or a_txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    r_hash.update(r_txt.encode("utf-8"))
                    a_hash.update(a_txt.encode("utf-8"))
                    if a_txt:
                        answer_parts.append(a_txt)
    finally:
        conn.close()

    if not saw_done or not isinstance(usage, dict):
        raise RuntimeError("SSE stream ended without [DONE] or usage record")
    comp_toks = int(usage["completion_tokens"])
    if comp_toks >= 2 and t_first is not None and t_last is not None and t_last > t_first:
        steady_rate = round((comp_toks - 1) / (t_last - t_first), 2)
    else:
        steady_rate = None
    return {
        "prompt_tokens": int(usage["prompt_tokens"]),
        "completion_tokens": comp_toks,
        "client_post_first_tok_s": steady_rate,
        "ttft_s": round((t_first - t0), 4) if t_first is not None else None,
        "wall_s": round(time.perf_counter() - t0, 4),
        "reasoning_sha256": r_hash.hexdigest(),
        "answer_sha256": a_hash.hexdigest(),
        "answer_text": "".join(answer_parts),
    }


def build_synthetic_12k_prompt():
    rows = [
        f"[UNIT-{i:04d}] cluster_bay=SECTOR-{(i * 7) % 23:02d} temp_celsius={21 + (i * 13) % 47} "
        f"rail_millivolts={3280 + (i * 19) % 140} checksum_tag={(i * 31 + 5) % 251} "
        f"operational_mode={'ACTIVE_SYNC' if (i % 7) else 'MAINT_DRAIN'}"
        for i in range(320)
    ]
    start_id, end_id = 120, 135
    expected_lines = (rows[start_id], rows[end_id])
    prompt = (
        "Synthetic unit log:\n"
        + "\n".join(rows)
        + f"\n\nOutput only the exact verbatim log lines from [UNIT-{start_id:04d}] through [UNIT-{end_id:04d}] inclusive, with no extra commentary."
    )
    return prompt, expected_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080", help="loopback server base URL")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="expected model ID")
    parser.add_argument(
        "--expected-ctx",
        type=int,
        default=0,
        help="opt-in expected max_model_len check where advertised by /v1/models (0 = do not require)",
    )
    parser.add_argument(
        "--verify-wide-spec",
        "--verify-b16-burst",
        dest="verify_wide_spec",
        action="store_true",
        help="require Seppia /v1/stats and record optional observational wide-speculation telemetry on a 12K prompt",
    )
    args = parser.parse_args()

    host, port = parse_loopback_base(args.endpoint)

    h_code, h_obj = get_json(host, port, "/health")
    if h_code != 200:
        sys.exit(f"FAIL: /health returned HTTP {h_code}")
    if isinstance(h_obj, dict):
        if bool(h_obj.get("running")) or int(h_obj.get("waiting", 0)) > 0:
            sys.exit("FAIL: /health reports active or waiting requests before check")

    m_code, m_obj = get_json(host, port, "/v1/models")
    if m_code != 200 or not isinstance(m_obj, dict) or not m_obj.get("data"):
        sys.exit("FAIL: /v1/models did not return a model list")
    matched = [m for m in m_obj["data"] if m.get("id") == args.model]
    if not matched:
        sys.exit(f"FAIL: model {args.model!r} not advertised by /v1/models")
    adv_ctx = matched[0].get("max_model_len")
    if args.expected_ctx > 0:
        if adv_ctx != args.expected_ctx:
            sys.exit(f"FAIL: advertised max_model_len={adv_ctx!r}, expected {args.expected_ctx}")

    st_code, st_obj = get_json(host, port, "/v1/stats")
    has_seppia_stats = (st_code == 200 and isinstance(st_obj, dict) and "queue" in st_obj)
    if has_seppia_stats:
        assert_seppia_queue_idle(st_obj, "preflight")
    elif args.verify_wide_spec:
        sys.exit("FAIL: --verify-wide-spec requires Seppia /v1/stats telemetry, which is unavailable on this endpoint")

    msg_det = [{"role": "user", "content": "Prove concisely using modular arithmetic mod 4 that no integer of the form 4k + 3 is a sum of two integer squares."}]
    r1 = stream_completion(host, port, args.model, msg_det, {"temperature": 0.0, "max_completion_tokens": 256})
    r2 = stream_completion(host, port, args.model, msg_det, {"temperature": 0.0, "max_completion_tokens": 256})
    if (r1["completion_tokens"] != r2["completion_tokens"]
            or r1["reasoning_sha256"] != r2["reasoning_sha256"]
            or r1["answer_sha256"] != r2["answer_sha256"]):
        sys.exit("FAIL: deterministic T=0 repeat runs diverged")

    r_stoch = stream_completion(
        host,
        port,
        args.model,
        [{"role": "user", "content": "In two short sentences, state why copper conducts heat faster than stainless steel."}],
        {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.2, "max_completion_tokens": 96},
    )
    if r_stoch["completion_tokens"] < 12:
        sys.exit("FAIL: stochastic fallback returned too few tokens")

    wide_spec_canary = None
    if args.verify_wide_spec:
        _, st_pre_wide = get_json(host, port, "/v1/stats")
        if not isinstance(st_pre_wide, dict):
            sys.exit("FAIL: /v1/stats unavailable before wide-speculation canary")
        assert_seppia_queue_idle(st_pre_wide, "pre-wide-canary")

        prompt_12k, expected_lines = build_synthetic_12k_prompt()
        r_12k = stream_completion(
            host,
            port,
            args.model,
            [{"role": "user", "content": prompt_12k}],
            {"temperature": 0.0},
        )
        if not all(line in r_12k["answer_text"] for line in expected_lines):
            sys.exit("FAIL: 12K retrieval answer omitted expected boundary log records")

        _, st_after = get_json(host, port, "/v1/stats")
        if not isinstance(st_after, dict) or not isinstance(st_after.get("last_request"), dict):
            sys.exit("FAIL: /v1/stats omitted last_request record after wide-speculation canary")
        assert_seppia_queue_idle(st_after, "post-wide-canary")
        last_req = st_after["last_request"]
        if int(last_req.get("generated_tokens", -1)) != r_12k["completion_tokens"]:
            sys.exit(
                f"FAIL: /v1/stats last_request token count ({last_req.get('generated_tokens')}) "
                f"did not match SSE usage ({r_12k['completion_tokens']})"
            )
        raw_tau = last_req.get("spec_tokens_per_round")
        if raw_tau is None:
            sys.exit("FAIL: /v1/stats last_request omitted spec_tokens_per_round")
        tau = float(raw_tau)
        if not math.isfinite(tau) or tau <= 0.0:
            sys.exit("FAIL: /v1/stats last_request reported invalid spec_tokens_per_round")
        wide_gt_8 = tau > 8.0
        wide_spec_canary = {
            "prompt_tokens": r_12k["prompt_tokens"],
            "completion_tokens": r_12k["completion_tokens"],
            "client_post_first_tok_s": r_12k["client_post_first_tok_s"],
            "tau": round(tau, 3),
            "wide_speculation_evidence": "observed_b_gt_8" if wide_gt_8 else "inconclusive_tau_le_8",
            "expected_answer_check": True,
        }

    final_queue = None
    if has_seppia_stats:
        _, st_end = get_json(host, port, "/v1/stats")
        if not isinstance(st_end, dict):
            sys.exit("FAIL: /v1/stats unavailable at completion")
        final_queue = assert_seppia_queue_idle(st_end, "final")

    summary = {
        "status": "PASS",
        "model": args.model,
        "advertised_max_model_len": adv_ctx,
        "expected_ctx_checked": args.expected_ctx if args.expected_ctx > 0 else None,
        "seppia_stats_supported": has_seppia_stats,
        "deterministic_t0_repeat_exact": True,
        "deterministic_steady_tok_s": r2["client_post_first_tok_s"],
        "stochastic_fallback_steady_tok_s": r_stoch["client_post_first_tok_s"],
        "wide_speculation_canary": wide_spec_canary,
        "final_queue": final_queue,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
