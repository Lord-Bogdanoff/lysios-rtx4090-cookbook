"""Minimal stdlib OpenAI-compatible client with uncapped streaming and loop_depth support."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

DEFAULT_ENDPOINT = os.environ.get("QWEN4_ENDPOINT", "http://127.0.0.1:8080/v1")
DEFAULT_MODEL = os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b")


def extract_python_block(text: str) -> str:
    """Return the last fenced Python code block in `text`, or empty string."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return blocks[-1].strip() if blocks else ""


def chat_completion(
    messages: list[dict[str, Any]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str | None = "high",
    loop_depth: int | None = None,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int | None = 20,
    seed: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    timeout: float = 420.0,
) -> dict[str, Any]:
    """Uncapped non-streaming chat completion (deliberately omits max_tokens)."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
    }
    if top_k is not None:
        body["top_k"] = top_k
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if loop_depth is not None:
        body["loop_depth"] = loop_depth
    if seed is not None:
        body["seed"] = seed
    if tools is not None:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _has_verbatim_loop(text: str, repeats: int = 3) -> bool:
    if len(text) < 420:
        return False
    tail = text[-1200:]
    for blk in (120, 180, 260, 360):
        if len(tail) < blk * repeats:
            continue
        pat = tail[-blk:]
        if pat.strip() and tail.count(pat) >= repeats:
            return True
    return False


def chat_stream_uncapped(
    messages: list[dict[str, Any]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str | None = "high",
    loop_depth: int | None = None,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int | None = 20,
    seed: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    client_loop_break: bool = False,
    timeout: float = 420.0,
) -> dict[str, Any]:
    """Uncapped SSE streaming completion with optional client-side verbatim-loop fallback."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        body["top_k"] = top_k
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if loop_depth is not None:
        body["loop_depth"] = loop_depth
    if seed is not None:
        body["seed"] = seed
    if tools is not None:
        body["tools"] = tools

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    c_parts: list[str] = []
    r_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = None
    loop_aborted = False
    r_since = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                c_parts.append(delta["content"])
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                r_parts.append(rc)
                r_since += len(rc)
                if client_loop_break and not c_parts and r_since >= 160:
                    r_since = 0
                    if _has_verbatim_loop("".join(r_parts[-160:])):
                        loop_aborted = True
                        break

    return {
        "content": "".join(c_parts),
        "reasoning": "".join(r_parts),
        "usage": usage,
        "finish_reason": finish_reason,
        "loop_aborted": loop_aborted,
    }
