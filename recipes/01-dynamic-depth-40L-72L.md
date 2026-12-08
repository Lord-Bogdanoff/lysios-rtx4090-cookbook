# Recipe 01 — Zero-Reload Dynamic Recurrent Depth (`40L ↔ 72L`) & Template Decoupling

## Problem

Running a looped-depth model (`T = 3`, 72 effective layers) permanently halves decode throughput on simple prompts, while serving two separate model instances exceeds a single 24 GB RTX 4090's VRAM budget. Meanwhile, Qwen4's native `reasoning_effort: "xhigh"` chat-template directive triggers severe overthinking bloat (expanding hard coding traces to `60K–100K+` tokens), hurting both latency and accuracy.

## Mechanism

1. **Max-Depth State Allocation (Zero Reload)**:
   - Core layers `12–27` (16 layers) run either `1×` (`loop_depth = 1`, `40L`, adapter bypassed) or `3×` (`loop_depth = 3`, `72L`, 4-stream Hyper-Connection `mlx_t3` adapter).
   - At startup, FP8 KV slots (`num_full = base_full + (max_depth - 1) * core_full`, `18` full-attention FP8 KV layers), GDN recurrent state slots (`54` pass slots), and the decode bump arena are pre-allocated for `max_depth = 3`.
   - Total adapter weight footprint: **`22.81 MiB`**, coexisting alongside `UD-IQ4_XS` (`--embed-host`) and `131,072`-token FP8 KV (`1.34 GB`) inside 24 GB VRAM.
2. **Depth-Keyed CUDA Graphs & Prefix Isolation**:
   - `GraphKey` includes `loop_depth` (`{m, snapshots, sparse_qsa, loop_depth}`), so `40L` and `72L` CUDA graphs coexist without invalidating one another.
   - Switching `loop_depth` across requests cleanly invalidates live prefix KV and gates parked-KV reuse so `40L` activations are never consumed by a `72L` forward pass (and vice versa).
3. **Decoupling Recurrent Depth from the `xhigh` Chat Template**:
   - When `SEPPIA_LOOP_AUTO_EFFORT=1` and a client sends `reasoning_effort: "xhigh"` or `"max"` (or numeric `>= 0.8`), the server sets `loop_depth = 3` (`72L`) **and** normalizes `chat_opts.reasoning_effort` to `"high"` before rendering the chat template.
   - Alternatively, clients can send `{"reasoning_effort": "high", "loop_depth": 3}` explicitly (used by [`../workflows/qwen4_cookbook/diffcluster.py`](../workflows/qwen4_cookbook/diffcluster.py)).
   - On an unseen LiveCodeBench v6 Hard development trace (`abc389_e`, Round 12), decoupling `72L` from the raw `xhigh` template cut trace length from `101.8K` failed tokens down to `29.4K` tokens (`42/42` tests passing).

## Configuration

```powershell
$env:SEPPIA_LOOP_ADAPTER     = "<APP_ROOT>\adapters\loop-adapter\loop_adapter_mlx.safetensors"
$env:SEPPIA_LOOP_DEPTH       = "1"
$env:SEPPIA_LOOP_HIGH_DEPTH  = "1"
$env:SEPPIA_LOOP_AUTO_EFFORT = "1"
```

- **Fast `40L` path**: `"reasoning_effort": "high"` (Round 13 pooled decode up to `539.97 tok/s` across the 12-workload suite; up to `748.1 tok/s` mean on HumanEval).
- **Deep `72L` path (crisp template)**: `"reasoning_effort": "xhigh"` or `{"reasoning_effort": "high", "loop_depth": 3}`.

## Pitfalls

- **Avoid `loop_depth = 2` (`56L`) on `mlx_t3`**: `mlx_t3` was trained for 3 passes; in Round 11 measurements, `depth = 2` lowered DFlash2 acceptance and ran slower (`228 tok/s`) than `depth = 3` (`346 tok/s`).
- **Scratch arena sizing**: Always measure `emit_decode_full` with `max_depth` active during `allocate_scratch()`, otherwise `72L` decode overflows the bump arena by ~262 KB.
