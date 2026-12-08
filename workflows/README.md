# Zero-Dependency Verified Test-Time Workflows (`qwen4_cookbook`)

Portable Python 3.10+ standard-library workflows (`dependencies = []`) that work against **any OpenAI-compatible local server** (`http://127.0.0.1:8080/v1` by default). On engines with recurrent-depth support (such as the patched Seppia builds documented in [`../IMPLEMENTATION.md`](../IMPLEMENTATION.md) and [`../recipes/01-dynamic-depth-40L-72L.md`](../recipes/01-dynamic-depth-40L-72L.md)), `loop_depth` toggles `40L ↔ 72L` per request with zero weight reloads; on standard OpenAI-compatible servers that ignore custom fields, the workflows still run intact.

---

## Installation

From the cookbook root:

```sh
pip install -e ./workflows
```

Or run the example scripts directly without installing (`examples/` add `workflows/` to `sys.path`).

### Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `QWEN4_ENDPOINT` | `http://127.0.0.1:8080/v1` | Base OpenAI-compatible `/v1` API URL |
| `QWEN4_MODEL` | `qwen4-35b-a3b` | Model ID sent in chat completion requests |

---

## Included Modules & Helpers

1. **`client.py` — Uncapped OpenAI Client & Streaming Loop Guard (`chat_completion`, `chat_stream_uncapped`, `extract_python_block`)**
   - Deliberately omits `max_tokens` / `max_completion_tokens` for uncapped reasoning evaluation.
   - Passes `reasoning_effort`, optional `loop_depth`, and sampling controls (`temperature`, `top_p`, `top_k`, `seed`).
   - `chat_stream_uncapped(..., client_loop_break=True)` provides a client-side verbatim-loop detector fallback (`_has_verbatim_loop`) when an engine does not run an in-engine loop guard.

2. **`tir_rsa.py` — Sandboxed Python TIR & Adaptive Depth-Diverse RSA (`solve_with_tir_python`, `solve_with_rsa_tir`)**
   - **`solve_with_tir_python`**: Multi-turn tool-integrated reasoning using an isolated `python3 -I` stdlib REPL (`run_python`, temporary directory, 8 s timeout, up to 8 tool turns + final answer turn).
   - **`solve_with_rsa_tir`**: Two-stage adaptive consensus:
     - *Stage 1*: Two independent `40L` (`reasoning_effort="high"`, `loop_depth=1`) TIR traces at `T=0.6` and `T=0.75`. Exits immediately on exact agreement.
     - *Stage 2 (disagreement only)*: Escalates to a 3rd TIR trace at `72L` (`loop_depth=3`) plus a `72L` RSA Referee (`run_python`-equipped) that audits all three attempts and runs an independent verification.

3. **`diffcluster.py` — Self-Validated Differential Clustering, `OracleFuzz`, & Arbiter (`solve_coding_diffcluster`)**
   - Generates `72L` candidate(s) with public-sample verification and repair.
   - Builds a fast `40L` differential test suite (`gen_small()`, `gen_edge()`, `brute(inp)`) and **self-validates `brute()` against public samples** before trusting any synthetic expected output.
   - Runs targeted minimal counterexample repair (`CE_fix` / `CE_fix2`), clusters passing candidates by exact output vector, and invokes a `72L` Differential Arbiter whenever top candidates disagree on a valid test input.

4. **`tools_longctx.py` — Low-Think Schema Tool Calling & Lexical Pre-Filter (`call_tools_low_think`, `prefilter_long_context`)**
   - **`call_tools_low_think`**: Pairs `reasoning_effort="low"`, `loop_depth=1`, `temperature=0.0` with a schema-strict system prompt (`TOOL_SCHEMA_SYS`).
   - **`prefilter_long_context`**: Lightweight stdlib lexical chunk scorer for rapid pre-filtering of 32K–128K documents (see also [`../public-benchmark/recognized/long_context_tasks.py`](../public-benchmark/recognized/long_context_tasks.py) for the two-hop identifier-expanding BM25 retriever benchmarked in Round 13).

---

## Quick Examples

```sh
# Adaptive TIR-Python x RSA on a competition math problem
python workflows/examples/demo_rsa_math.py --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b

# Self-Validated Differential Clustering + OracleFuzz on a coding problem
python workflows/examples/demo_diffcluster_code.py --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
```
