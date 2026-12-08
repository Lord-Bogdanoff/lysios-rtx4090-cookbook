"""Tool-Integrated Reasoning (TIR) & Adaptive Depth-Diverse Recursive Self-Aggregation (RSA)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .client import DEFAULT_ENDPOINT, DEFAULT_MODEL, chat_completion

PYTHON_REPL_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a Python 3 standard-library script (math, fractions, itertools, decimal, "
                "collections, functools, cmath) for exact calculations, small-case brute force, or "
                "verification. Prints stdout/stderr."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Complete Python 3 script to execute. Use print(...) for output.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]

DEFAULT_TIR_SYSTEM = (
    "You are an expert problem solver with access to a Python 3 interpreter (`run_python`). "
    "Use `run_python` (with `fractions.Fraction`, `math`, `itertools`, exact integer arithmetic, or "
    "small-case brute-force verification) to compute and verify calculations instead of error-prone "
    "mental arithmetic. Re-read every condition carefully before finalizing. Put ONLY your final "
    "answer inside \\boxed{...}."
)

DEFAULT_RSA_SYSTEM = (
    "You are a rigorous mathematical and scientific referee with access to a Python 3 interpreter "
    "(`run_python`). You are given a problem and three independent solution attempts that disagreed. "
    "Do NOT blindly follow majority vote: inspect each attempt for misread conditions, algebraic "
    "slips, wrong formulas, unit errors, or buggy code. Use `run_python` to run an independent "
    "verification and settle the discrepancy decisively. Put ONLY the verified final answer inside "
    "\\boxed{...}."
)


def run_python_isolated(code: str, timeout_s: float = 8.0) -> str:
    """Execute Python 3 stdlib code in an isolated temp directory with `-I` flag."""
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "calc.py"
        script.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            out = (p.stdout or "")[:2000]
            err = (p.stderr or "")[:1000]
            if p.returncode != 0:
                return f"ERROR (rc={p.returncode}):\n{err}\n{out}".strip()
            return out.strip() or "(no stdout)"
        except subprocess.TimeoutExpired:
            return f"ERROR: execution timed out after {timeout_s:.0f}s"


def extract_boxed(text: str) -> str:
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return boxed[-1].strip() if boxed else ""


def solve_with_tir_python(
    prompt: str,
    *,
    system: str = DEFAULT_TIR_SYSTEM,
    extract_fn: Callable[[str], str] | None = None,
    reasoning_effort: str = "high",
    loop_depth: int | None = None,
    temperature: float = 0.6,
    seed: int | None = None,
    max_tool_turns: int = 8,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Multi-turn uncapped Tool-Integrated Reasoning with an isolated Python 3 stdlib REPL."""
    ext = extract_fn or extract_boxed
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    t0 = time.perf_counter()
    tot_tok = 0
    tool_calls_used = 0
    tool_log: list[tuple[str, str]] = []
    final_content = ""
    last_reasoning = ""

    for turn in range(max_tool_turns + 1):
        is_final = turn == max_tool_turns
        if is_final:
            msgs.append({
                "role": "user",
                "content": (
                    "You have finished all tool calculations. State your concise final reasoning "
                    "and put ONLY the final answer inside \\boxed{...}."
                ),
            })
        obj = chat_completion(
            msgs,
            endpoint=endpoint,
            model=model,
            reasoning_effort=reasoning_effort,
            loop_depth=loop_depth,
            temperature=temperature,
            seed=(seed + turn) if seed is not None else None,
            tools=None if is_final else PYTHON_REPL_TOOL,
            tool_choice=None if is_final else "auto",
        )
        tot_tok += (obj.get("usage") or {}).get("completion_tokens", 0)
        msg = obj["choices"][0]["message"]
        final_content = msg.get("content") or ""
        last_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tcs = msg.get("tool_calls") or []

        if not tcs or is_final:
            if not ext(final_content or last_reasoning[-400:]) and not is_final:
                msgs.append({"role": "assistant", "content": final_content})
                msgs.append({"role": "user", "content": "State your final answer clearly inside \\boxed{...}."})
                continue
            break

        msgs.append({"role": "assistant", "content": final_content, "tool_calls": tcs})
        for tc in tcs:
            tool_calls_used += 1
            fn = (tc.get("function") or {}).get("name", "")
            raw_args = (tc.get("function") or {}).get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                args = {}
            if fn == "run_python" and isinstance(args.get("code"), str):
                code_str = args["code"]
                res_str = run_python_isolated(code_str)
                tool_log.append((code_str[:600], res_str[:400]))
            else:
                res_str = f"Unsupported tool or missing code: {fn}"
            msgs.append({
                "role": "tool",
                "tool_call_id": tc.get("id", f"call_{tool_calls_used}"),
                "content": res_str,
            })

    wall = time.perf_counter() - t0
    ans = ext(final_content or last_reasoning[-400:])
    return {
        "answer": ans,
        "content": final_content,
        "summary": (final_content or last_reasoning[-1500:])[:2200],
        "tool_log": tool_log[-2:],
        "completion_tokens": tot_tok,
        "tool_calls": tool_calls_used,
        "wall_s": round(wall, 2),
    }


def solve_with_rsa_tir(
    prompt: str,
    *,
    system: str = DEFAULT_TIR_SYSTEM,
    extract_fn: Callable[[str], str] | None = None,
    deep_effort: str = "xhigh",
    deep_loop_depth: int | None = 3,
    seed_base: int = 10000,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Adaptive Depth-Diverse TIR x Recursive Self-Aggregation (RSA):
      - Stage 1: 2 independent fast 40L high TIR-Python traces; early-exits if answers match.
      - Stage 2 (disagreement only): 3rd TIR trace at deep depth (72L) + deep RSA referee with
        Python verification auditing all 3 attempts.
    """
    t0 = time.perf_counter()
    tr1 = solve_with_tir_python(
        prompt,
        system=system,
        extract_fn=extract_fn,
        reasoning_effort="high",
        loop_depth=1,
        temperature=0.6,
        seed=seed_base,
        endpoint=endpoint,
        model=model,
    )
    tr2 = solve_with_tir_python(
        prompt,
        system=system,
        extract_fn=extract_fn,
        reasoning_effort="high",
        loop_depth=1,
        temperature=0.75,
        seed=seed_base + 1000,
        endpoint=endpoint,
        model=model,
    )
    traces = [tr1, tr2]

    if tr1["answer"] and tr1["answer"] == tr2["answer"]:
        return {
            "answer": tr1["answer"],
            "majority_answer": tr1["answer"],
            "mode": "fast_agree2",
            "escalated": False,
            "candidates": [tr1["answer"], tr2["answer"]],
            "content": tr1["content"],
            "completion_tokens": tr1["completion_tokens"] + tr2["completion_tokens"],
            "tool_calls": tr1["tool_calls"] + tr2["tool_calls"],
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    tr3 = solve_with_tir_python(
        prompt,
        system=system,
        extract_fn=extract_fn,
        reasoning_effort=deep_effort,
        loop_depth=deep_loop_depth,
        temperature=0.6,
        seed=seed_base + 2000,
        endpoint=endpoint,
        model=model,
    )
    traces.append(tr3)
    valid = [t["answer"] for t in traces if t["answer"]]
    maj = Counter(valid).most_common(1)[0][0] if valid else ""

    parts = [f"### Problem\n{prompt}\n"]
    for i, tr in enumerate(traces, 1):
        parts.append(f"### Attempt {i} (extracted answer: {tr['answer'] or '(none)'})")
        parts.append(tr["summary"][:1800])
        if tr["tool_log"]:
            parts.append(f"Key Python checks from Attempt {i}:")
            for code_s, out_s in tr["tool_log"]:
                parts.append(f"```python\n{code_s}\n```\nOutput: `{out_s}`")
        parts.append("")
    parts.append(
        "Audit the attempts above carefully, find which is wrong and why, verify independently "
        "with `run_python`, and put ONLY the verified final answer inside \\boxed{...}."
    )

    rsa = solve_with_tir_python(
        "\n".join(parts),
        system=DEFAULT_RSA_SYSTEM,
        extract_fn=extract_fn,
        reasoning_effort=deep_effort,
        loop_depth=deep_loop_depth,
        temperature=0.4,
        seed=seed_base + 3000,
        max_tool_turns=6,
        endpoint=endpoint,
        model=model,
    )
    return {
        "answer": rsa["answer"] or maj,
        "majority_answer": maj,
        "mode": "rsa_deep",
        "escalated": True,
        "candidates": [t["answer"] for t in traces],
        "content": rsa["content"],
        "completion_tokens": sum(t["completion_tokens"] for t in traces) + rsa["completion_tokens"],
        "tool_calls": sum(t["tool_calls"] for t in traces) + rsa["tool_calls"],
        "wall_s": round(time.perf_counter() - t0, 2),
    }
