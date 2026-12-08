# Full-Stack Engineering Implementation Specification

This document specifies the memory-budget, kernel, speculative-control, and runtime-guard mechanisms built across the Lysios single-RTX-4090 optimization campaign (Rounds 9–13), culminating in the live native Windows **`lysios-131072-fp8-r13`** profile. It contains **no upstream Seppia source code** so readers can audit, study, or re-implement every technique independently while respecting upstream licensing boundaries (see [`PROVENANCE.md`](PROVENANCE.md) and [`NOTICE.md`](NOTICE.md)).

---

## 1. 24 GB Single-GPU Residency & 131K FP8 KV Architecture

Fitting a 35B MoE hybrid model, a 131,072-token context window, a speculative drafter, a recurrent-depth adapter, and CUDA graph pools inside a single 24 GB RTX 4090 under Windows WDDM (~`23.5 GiB` practical resident ceiling before silent PCIe paging) requires tight memory partitioning:

- **Target Weights (`UD-IQ4_XS` + `--embed-host`)**: Two-shard GGUF (`eb26c602...` + `419b9385...`) with dense layers in INT8, routed experts in `IQ4_XS`/`Q4_K`, the `248,320`-row target LM head in `Q6_K`, and `Q5_K` per-layer embeddings (PLE) streamed from pinned host memory.
- **Context & Recurrent State**: `131,072`-token **FP8 KV cache** (`1.34 GB`) sized for `max_depth = 3` (`18` full-attention FP8 KV layers + `54` Gated DeltaNet `GDN` pass slots).
- **Speculative Drafter**: Stock `RadixArk/Qwen4-35B-A3B-Dflash2` quantized at runtime (`draft=int8`, `65,536`-row `Q6_K` shortlist head).
- **Recurrent-Depth Adapter**: `loop_adapter_mlx.safetensors` (`22.81 MiB` VRAM weights).
- **Measured Footprint**: `23,018 MiB` loaded → **`23,114 MiB` warm** after capturing all 14 bucketed short + sparse CUDA graphs, and **`23,129 MiB`** post-request at **`125,277 / 131,072` tokens (`95.6%` context)**—leaving `>1.4 GiB` of free dedicated VRAM headroom (`24,564 MiB` board total).

---

## 2. Zero-Reload Dynamic Recurrent Depth (`40L ↔ 72L`) & `xhigh` Template Decoupling

To offer both fast `40L` responses and deep `72L` reasoning from one live endpoint without reloading weights:

1. **Max-Depth Startup Allocation**:
   - Core layers `12–27` (16 layers) run either `1×` (`loop_depth = 1`, `40L`, adapter bypassed) or `3×` (`loop_depth = 3`, `72L`, 4-stream Hyper-Connection `mlx_t3` adapter).
   - KV cache, GDN recurrent slots, and the decode bump arena are sized at startup for `max_depth = 3` (including measuring `emit_decode_full` at `max_depth` during `allocate_scratch()`).
2. **Depth-Keyed CUDA Graphs & Prefix Isolation**:
   - `GraphKey` includes `loop_depth` (`{m, snapshots, sparse_qsa, loop_depth}`), allowing `40L` and `72L` CUDA graphs to coexist.
   - Changing `loop_depth` across requests invalidates live prefix KV and gates parked-KV reuse so `40L` activations never leak into a `72L` forward pass.
3. **Decoupling Depth from Qwen4's `xhigh` Prompt Template**:
   - Qwen4's native `xhigh` chat-template directive induces heavy overthinking bloat (`60K–100K+` tokens on hard coding tasks).
   - Setting `SEPPIA_LOOP_AUTO_EFFORT=1` maps `reasoning_effort: "xhigh" | "max"` (or explicit `"loop_depth": 3`) to `72L` recurrent execution while normalizing the rendered chat template to `"high"`—retaining the depth capability jump without the template bloat (see [`recipes/01-dynamic-depth-40L-72L.md`](recipes/01-dynamic-depth-40L-72L.md)).

---

## 3. Engine-Level Reactive 4,096-Token Macro-`ThinkingLoopGuard`

Enabled via `SEPPIA_DEFAULT_LOOP_BREAK=1` (overridable per request via `"loop_break"`):

- **Zero Cost Outside Loops**: Tracks tokens only inside `<think>...</think>` and stays strictly inert outside thinking and post-`</think>`, avoiding the code syntax corruption caused by always-on `DRY` penalties.
- **8,192-Token Thinking Ring / 4,096-Token Lookback**: Evicts `2,048` tokens on wrap and detects both short periodic cycles (`L = 8..512`) and macro-paragraph 8-gram repetition across the preceding `4,096` tokens (`>= 0.25` hard trigger, `>= 0.12` soft warning).
- **Clean Termination**: Injects `</think>` on hard loop detection so generation exits cleanly to the final answer instead of exhausting the `131,072`-token context (see [`recipes/02-macro-loop-guard.md`](recipes/02-macro-loop-guard.md)).

---

## 4. Ada (`sm_89`) Zero-CUB 2-Launch Warp-Bitonic Top-20 Speculative Verifier

For stochastic modes (`temperature > 0`, `1 <= top_k <= 20`), inspired by [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (Apache-2.0 — preserve attribution and notices in any redistribution):

- Replaces Seppia's 16-launch full-vocab CUB radix sort + residual pass (`~120 MB` VRAM traffic per round) with a **2-launch `__ballot_sync` threshold-filtered warp-bitonic top-20 reduction (`~8 MB` read)**.
- **Verified GPU Parity & Speed**: `obs_p0 = 0.4770` vs. `ref_p0 = 0.4795` (`z = -0.32`, `test_kernels_head_sample` `8/8 PASS`), cutting `verify_accept` latency from **`123.8 µs → 90.7 µs` (−26.7%)**.

---

## 5. Width-Invariant `0`-ULP Exactness Across `M = 1..16`

Standard multi-row (`M > 1`) GEMV, MoE, and sparse-attention kernels typically reorder floating-point reductions relative to serial (`M = 1`) decode—for example by quantizing activations to `q8_1`/`dp4a` only at `M > 1`, switching warp-reduction trees at `M >= 4`, or dropping sparse-attention block scorers onto scalar fallbacks. On 35B hybrid linear-attention + fine-grained MoE models, even a `1`-ULP router or logit shift flips near-tie expert selections and causes greedy outputs to diverge from serial `M = 1` decode.

Round 13 enforces **`0`-ULP width invariance (`M = 1..16` bit-identical to `M = 1`)** without sacrificing `cp.async` pipelining:

1. **128-Bit Slot-Bitmask MoE Projections (`SEPPIA_FAST_EXACT_DOWN=1`, `M = 1..16`)**:
   - Mixed-quant GGUFs (`UD-IQ4_XS`) store routed `ffn_down_exps` in `Q4_K`/`Q5_K` and `ffn_gate_exps`/`ffn_up_exps` in `IQ4_XS`.
   - At `M <= 16` with `top_k_experts = 8`, at most `16 * 8 = 128` `(token, slot)` pairs are active per layer. Representing each unique expert's active token-slot occupancy as a 128-bit mask (`uint64_t lo, hi`) scanned via `__ffsll` (`mask &= mask - 1`) lets each CTA stream an expert's quantized super-blocks once via `cp.async`, pre-decode the weight row into registers in the exact `M = 1` lane layout, and compute direct BF16/FP32 products in the exact `M = 1` lane reduction order.
2. **Exact `M = 1` Split-K Predicate Parity on Narrow Dense Projections (`SEPPIA_FAST_EXACT_DENSE=1`)**:
   - 1-warp-per-row `cp.async` exact GEMV kernels accelerate full-width projections (`rows >= 2048`), but narrow projections (`rows <= 512..1024`, such as router/gate/low-rank layers) use multi-warp Split-K (`WarpsPerRow > 1`) at `M = 1` both for SM occupancy and specific Split-K partial-sum reduction order.
   - Mirroring the exact `M = 1` `WarpsPerRow > 1` predicate (`return false` from the 1-warp multi-row fast path whenever `M = 1` selects Split-K) preserves both `0`-ULP Split-K reduction parity and full 128-SM utilization.
3. **`cp.async` Exact `Q6_K` Target LM-Head (`248,320` Rows) & `Q5_K` Per-Layer Embedding GEMV (`SEPPIA_FAST_EXACT_LMHEAD=1`)**:
   - Pre-decodes each `Q6_K` / `Q5_K` super-block tile in shared memory/registers once across `M` active tokens while matching the `M = 1` sub-block accumulation order (`0` bit mismatches across `M in {1, 2, 4, 7, 8}`, saving `55.3 us` at `M = 8` on Qwen4's `248,320`-row `Q6_K` target LM head—distinct from DFlash2's `65,536`-row shortlist head—and `2.59 us/layer` across 30 `Q5_K` PLE layers = `77.8 us/round`).
4. **Unified Tensor-Core Sparse QSA Block Scoring (`pos > 2048`)**:
   - Routes both `M = 1` and `M > 1` through the same `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` tile (`M = 1` placing query heads in the low rows with upper rows zeroed), reading the compressed FP8 key pool once per round with `0`-ULP score parity across `M` and skipping non-positive ReLU scores before shared-memory histogram `atomicAdd`s.

---

## 6. Zero-Resize `B = 16` DFlash2 Widening on Ada Tensor Cores & Bucketed Graphs

Inspecting `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.safetensors`) reveals a **width-agnostic** 5-layer parallel block drafter: it uses shared RoPE and causal depthwise convolution with no fixed `[8, D]` learned block-position embedding table. Widening proposal capacity from `B = 8` (`K_max = 7`) to `B = 16` (`K_max = 15`) therefore requires **zero weight retraining or tensor resizing**—provided three engine bottlenecks are removed:

1. **Decoupling Private Drafter `GpuPaths` from Target `exact_wide` (`SEPPIA_DFLASH_TC=1`)**:
   - Target verifier `exact_wide` disables Tensor-Core activation re-quantization on the 35B target to preserve `M = 1` bit parity, but speculative drafting is verified by the exact target pass—its proposals need high throughput, not `M = 1` draft-logit invariance.
   - Keeping the drafter's private `GpuPaths` on `tensor_core` and adding a dedicated single-pass **`M = 9..16` INT8 MMA kernel** (packing two `m16n8k32.s8` `M`-halves `rows 0..7` and `rows 8..15` per weight read instead of splitting `M = 16` into two `M = 8` launches) cuts 5-layer `M = 16` INT8 linear latency on RTX 4090 from **`585.5 us` down to `214.0 us` (`-371.5 us`)** with `0` bit mismatch against `2 x M=8` MMA.
2. **Single-Pass `M = 9..16` `Q6_K` 65K Shortlist Top-1**:
   - Extends the drafter's 65,536-row shortlist `Q6_K` argmax/confidence kernel to process all `9..16` draft positions in one weight scan (`366.5 us -> 203.8 us` at `M = 11`, `-162.7 us`, `0` ID mismatches).
3. **Bucketed Sparse CUDA-Graph Ladder (`SEPPIA_SPARSE_WIDTHS=1`)**:
   - Capturing dense CUDA graphs for every integer verify width `m = 1..16` across both short and sparse contexts plus duplicate narrow/wide drafter graphs inflates graph pools past the 24 GB WDDM resident ceiling when `131,072`-token FP8 KV (`1.34 GB`) and recurrent-depth slots are allocated.
   - Bucketing active verify widths onto the 7-point ladder $k \in \{1, 2, 3, 5, 7, 11, 15\}$ ($m = k + 1 \in \{2, 3, 4, 6, 8, 12, 16\}$) bounds total graph-capture VRAM across all 14 short + sparse graphs to **`+96 MiB` to `+108 MiB`** (`23,018 MiB -> 23,114 MiB`), leaving `>1.4 GiB` of free dedicated VRAM even at `125,277` active context tokens.

---

## 7. Burst-Gated `B = 16` (`ADAPTIVE_B16=3`) + Calibrated 16-Slot Dinkelbach Policy

### Why Always-Wide `B = 16` Regresses Low-Acceptance Prose
Even with `214 us` Tensor-Core linear layers, running a 16-token parallel draft pass (`draft_us ~ 858 us`) on every round of low-acceptance creative/analytical prose ($\tau \approx 2.0\text{–}2.5$) pays `~60 us/round` more than an 8-token draft pass (`draft_us ~ 796 us`) for slots `8..15` that are immediately truncated by the adaptive width selector. In Stage 8B, always-wide `B = 16` cost `-0.7%` to `-2.1%` on prose workloads.

### Stage 8C Solution: Two-State Burst Gate (`SEPPIA_DFLASH_ADAPTIVE_B16=3`)

Let $r_{\text{prev}}$ denote the number of committed tokens (`accepted + 1`) on the previous speculative round (`commit_rows` in the drafter):

```mermaid
stateDiagram-v2
    [*] --> NarrowB8: "Request start"
    NarrowB8: "Narrow B=8 (K_avail = 7, ~796 us draft)"
    WideB16: "Wide B=16 (K_avail = 15, ~858 us draft)"
    NarrowB8 --> WideB16: "r_prev >= 5 (accepted >= 4)"
    NarrowB8 --> NarrowB8: "r_prev <= 4"
    WideB16 --> WideB16: "r_prev >= 6"
    WideB16 --> NarrowB8: "r_prev <= 5"
```

- **Default state (Narrow `B = 8`, $K_{\text{avail}} = 7$)**: runs the fast `~796 us` 8-token draft graph whenever recent acceptance is low ($r_{\text{prev}} \le 4$), paying zero wide-draft overhead on prose.
- **Promote to Wide (`B = 16`, $K_{\text{avail}} = 15$)**: unlocks on the very next round as soon as $r_{\text{prev}} \ge 5$ (`accepted >= 4`, two tokens earlier than full-block `r_prev == 8` hysteresis), and stays wide while $r_{\text{prev}} \ge 6$. Across mixed workloads, wide drafting activates on `~35.7%` of rounds—capturing high-$\tau$ bursts on math, code, refactoring, and sparse retrieval (`tau = 8.34–9.03`) while keeping prose at `B = 8` speed.

### Offline-Calibrated 16-Slot Logistic Dinkelbach Width Selector
Raw top-1 softmax confidence $c_i \in (0, 1]$ from a 65K shortlist head systematically overestimates true target acceptance in mid-confidence bins (`0.4–0.8`), especially at deeper block offsets $i \ge 4$. Given per-slot confidences $c_0, \dots, c_{K_{\text{avail}}-1}$ (always exported to pinned host memory alongside the existing D2H sync):

1. **Per-Slot Logistic Calibration** (`SEPPIA_AV_INIT_W=0.8966`, `SEPPIA_AV_B_SLOTS`):
   $$\hat{c}_i = \sigma\!\big(w \cdot \operatorname{logit}(c_i) + b_i\big), \qquad i \in \{0, \dots, 15\}$$
   fitted on a strictly disjoint 7-prompt calibration set (`b_slots = [-0.4101, -0.3783, -0.4329, -0.7612, -0.5090, -0.1865, -0.1642, -0.1822, -0.0015, -0.2844, -0.4193, +0.0105, -0.1178, -0.0083, -0.2026, -0.2026]`).
2. **Expected Accepted Tokens & Pure Dinkelbach Objective** (`rho_floor = 0`, `SEPPIA_AV_COSTS`):
   $$G(k) = 1 + \sum_{j=1}^{k} \prod_{i=0}^{j-1} \hat{c}_i, \qquad k^* = \arg\max_{k \in \mathcal{K}_{\text{ladder}} \cap [1, K_{\text{avail}}]} \Big(G(k) - \rho \cdot T_{\text{ctx}}(k)\Big)$$
   where $\rho$ is the running EMA throughput (`tokens/ms`, with no artificial `rho_floor` reserve inflating $\rho$ on prose), $\mathcal{K}_{\text{ladder}} = \{1, 2, 3, 5, 7, 11, 15\}$, and $T_{\text{ctx}}(k)$ is the hardware-profiled RTX 4090 round-cost curve (`ms`, including sunk draft cost at small $k$) split across short dense (`pos <= 2048`, `5.91 ms -> 14.41 ms`) and sparse QSA (`pos > 2048`, `6.58 ms -> 15.21 ms`) context buckets.

---

## 8. Async State Commit/Rollback Overlap & Zero-Allocation `PosRing` History Bypass

- **Deferred Multi-Stream Commit/Rollback (`SEPPIA_OVERLAP_RB=1`)**:
  - Target verification leaves live FP32 recurrent GDN states unmutated during the `M`-token speculative verify pass and defers state advancement/rewind (`pending_acc`) to the start of the next round: accepted hidden taps feed DFlash2 on `stream_main` while multi-layer recurrent, causal-conv, and sparse-indexer state commits execute concurrently on `stream_aux`, joining via CUDA event before Target Layer 0.
- **High-Specificity Verbatim History Bypass (`SEPPIA_HIST_BYPASS=1`, `min_prompt=12`, `min_gen=16`, `max_k=15`)**:
  - Uses a flat **4,096-slot 4-way `PosRing`** for zero-allocation $O(1)$ 4-gram history matching.
  - Overrides neural proposals up to $k = 15$ (setting slot confidences to `1.0`) *only* when the trailing context matches at least `12` prompt tokens or `16` previously generated tokens with rejection cooldown, accelerating class refactoring and structured code edits without undercutting neural $\tau$ on short recurring phrases.

---

## 9. Experimental / Non-Deployed Engine Paths & Open R&D Leads

The Round 13 codebase and parallel R&D branches also explored several additional techniques that are **not enabled in `lysios-131072-fp8-r13`** (documented here so readers can evaluate them separately):

- **Opt-In Flags Kept Disabled in Round 13 Production**:
  - `SEPPIA_FUSED_GREEDY_HEAD=1`: Fused device argmax over `248,320` BF16 target logits (`< 0.1%` round delta, `~15–20 µs` saved on a `7.3 ms` round; must bypass whenever `T > 0` or repetition penalties are active).
  - `SEPPIA_UVA_PLE=1` / `SEPPIA_DIRECT_VERIFY=1`: Experimental zero-copy GPU UVA gather (`ple_uva_gather`) for pinned host `Q5_K` PLE rows instead of host-side copy staging.
- **Experimental Lab R&D Leads (Separate Development Branch, Not Promoted to Round 13)**:
  - **SM89 `L2::evict_first` PTX Emission**: Ensuring streaming weight paths emit SM89 `L2::evict_first` descriptors (`-0.22 ms/round` lossless in isolated lab testing).
  - **Live FP32 GDN State `.cs` Cache-Hint Audit**: SASS inspection showed the 60 MiB live FP32 GDN state (not just the 210 MiB cold FP16 rollback snapshots) using `.cs` evict-first loads/stores—an open lossless optimization lead (`~0.10–0.13 ms/round` estimated potential, untested in Round 13).
  - **Full-Vocab Soft-KL DFlash2 Distillation**: Training DFlash2 on non-templated real prompts against Lysios's full `248,320`-row probability distribution (`kd_temp=1.0`, `KL=0.85`) improved sampled `T=1, top_k=20` lab throughput without touching target weights (`lysios-131072-fp8-r13` deliberately ships 100% public stock DFlash2 weights instead).

---

## 10. Complete `lysios-131072-fp8-r13` Environment Variable Reference

| Variable | Deployed Value | Role |
| --- | --- | --- |
| `SEPPIA_LOOP_ADAPTER` | `<APP_ROOT>\adapters\loop-adapter\loop_adapter_mlx.safetensors` | Path to `mlx_t3` Hyper-Connection adapter |
| `SEPPIA_LOOP_DEPTH` | `1` | Default layer depth (`1` = `40L`, `3` = `72L`) |
| `SEPPIA_LOOP_HIGH_DEPTH` | `1` | Keeps `reasoning_effort="high"` at `40L` |
| `SEPPIA_LOOP_AUTO_EFFORT` | `1` | Maps `xhigh`/`max` to `loop_depth=3` + normalized `high` template |
| `SEPPIA_DEFAULT_LOOP_BREAK` | `1` | Enables 4,096-token reactive macro-`ThinkingLoopGuard` |
| `SEPPIA_VERIFY_THRESHOLD` | `0.25` | Legacy fallback prefix threshold (superseded when `hybridspec` active) |
| `SEPPIA_EXACT_WIDE` | `1` | Enforces `0`-ULP `M = 1..16` bit parity with `M = 1` |
| `SEPPIA_FAST_EXACT_DOWN` | `1` | 128-bit slot-bitmask `cp.async` MoE projections (`IQ4_XS`/`Q4_K`) |
| `SEPPIA_FAST_EXACT_LMHEAD` | `1` | `cp.async` exact `Q6_K` 248K target head & `Q5_K` PLE GEMV |
| `SEPPIA_FAST_EXACT_DENSE` | `1` | Exact `M = 1` Split-K predicate parity on narrow dense layers |
| `SEPPIA_OVERLAP_RB` | `1` | Defers GDN/conv/indexer commit/rewind to `stream_aux` |
| `SEPPIA_HIST_BYPASS` | `1` | Enables 4,096-slot 4-way `PosRing` verbatim history bypass |
| `SEPPIA_HIST_MIN_PROMPT` | `12` | Minimum matched prompt tokens to trigger history bypass |
| `SEPPIA_HIST_MIN_GEN` | `16` | Minimum matched generated tokens to trigger history bypass |
| `SEPPIA_HIST_MAX_K` | `15` | Maximum speculative width overridden by history bypass |
| `SEPPIA_DFLASH_TC` | `1` | Decouples private drafter `GpuPaths` onto Ada INT8 Tensor Cores |
| `SEPPIA_DFLASH_BLOCK_SIZE` | `16` | Enables zero-resize `B = 16` DFlash2 block drafting |
| `SEPPIA_DFLASH_ADAPTIVE_B16` | `3` | Two-state burst gate (`r_prev >= 5` promote, `>= 6` hold) |
| `SEPPIA_SPARSE_WIDTHS` | `1` | Snaps verify widths to 7-point ladder `{1, 2, 3, 5, 7, 11, 15}` |
| `SEPPIA_VERIFY_MODE` | `hybridspec` | Activates calibrated Dinkelbach width selector |
| `SEPPIA_AV_MIN_K` | `1` | Minimum verify draft width (`k >= 1`, `m >= 2`) |
| `SEPPIA_AV_ONLINE_COST` | `0` | Uses offline-profiled RTX 4090 cost table instead of noisy online fit |
| `SEPPIA_AV_LR` | `0.04` | Running throughput EMA / calibration learning rate |
| `SEPPIA_AV_INIT_W` | `0.8966` | Logistic calibration slope $w$ |
| `SEPPIA_AV_B_SLOTS` | 16 floats | Per-slot logistic calibration offsets $b_0 \dots b_{15}$ |
| `SEPPIA_AV_COSTS` | 4-bucket curve | RTX 4090 short-dense & sparse-QSA `T_ctx(k)` round latencies (`ms`) |
