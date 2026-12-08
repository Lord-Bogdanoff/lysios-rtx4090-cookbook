# Lysios: High-Throughput Qwen4-35B-A3B on a Single RTX 4090

![GPU](https://img.shields.io/badge/GPU-RTX%204090%2024%20GB%20(sm__89)-76b900)
![Context](https://img.shields.io/badge/Context-131%2C072%20FP8%20KV-007ec6)
![Weights](https://img.shields.io/badge/Weights-100%25%20Public%20Assets-blue)
![License](https://img.shields.io/badge/Cookbook%20License-MIT-green)

An open engineering cookbook, kernel/runtime specification, zero-dependency Python workflow library, and reproducible benchmark suite for running **`Qwen4-35B-A3B` (`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`, `UD-IQ4_XS`)** at high speed and full accuracy on a **single 24 GB NVIDIA RTX 4090** under native Windows.

---

## What You Get

- **Single-Stream Speed Without Quality Loss**: **`649–748 tok/s` mean decode** across HumanEval, MBPP, and MATH-500 (`539.97 tok/s` pooled across 96 uncapped runs, up to **`823.65 tok/s` / `tau = 9.027`** on 12K structured retrieval), with **`0`-ULP exact width-invariant token-ID parity** against serial `M=1` greedy decode.
- **Full 131,072-Token FP8 Context in 24 GB VRAM**: Verified at **`125,277 / 131,072` tokens (`95.6%` capacity)** with `15,566 tok/s` prefill, `722.55 tok/s` steady decode, and **`23,129 MiB` VRAM**—without triggering Windows WDDM PCIe paging.
- **100% Public Model & Drafter Weights**: Runs entirely on public Hugging Face weights (Target GGUF + unmodified stock `DFlash2` drafter + MIT `mlx_t3` recurrent-depth adapter). No private checkpoints required.
- **Zero-Reload `40L ↔ 72L` Dynamic Depth & Built-In Loop Guard**: Route normal prompts through fast `40L` and hard reasoning/coding through `72L` on the same live server, protected by an in-engine 4,096-token loop guard that stops repetition spirals without corrupting code syntax.
- **39.4% Faster End-to-End Task Completion**: Beats stock `Qwen4-35B-A3B` + `DFlash2` on a 24-task synthetic suite (**`44.04 s` & `21/24` correct** vs. **`72.71 s` & `18/24`**) and speeds 64K–96K retrieval tasks **`5.51×`** (`92.0 s → 16.7 s`).
- **Ready-to-Run Python Workflows Today**: [`workflows/`](workflows/README.md) (`qwen4_cookbook`) has **zero external dependencies** and runs immediately against *any* OpenAI-compatible local server (`TIR-Python`, `TIR × RSA`, `DiffCluster + OracleFuzz`, `low-think-schema` tool calling, and `stream_benchmark.py`).

![Qwen4-35B-A3B on one RTX 4090, with stock task times and public benchmark scores](assets/qwen4-35b-a3b-rtx-4090.png)

---

## Core Innovations & Why They Matter

| Innovation | Problem Solved | How It Works & Measured Impact | Details |
| --- | --- | --- | --- |
| **Zero-Resize `B=16` Burst-Gated DFlash2 + Calibrated Dinkelbach** | Always-wide `B=16` drafting slows prose (`-0.7%` to `-2.1%`), while fixed `B=8` caps structured/long-context speed | Exploits stock DFlash2's shared-RoPE architecture for zero-retrain `B=16` widening; decouples drafter `GpuPaths` onto single-pass `M=9..16` Ada INT8 MMA (`585.5 → 214.0 µs`) and 65K `Q6_K` top-1 (`366.5 → 203.8 µs`); stays at `B=8` on prose ($r_{\text{prev}} \le 4$), bursts to `B=16` ($r_{\text{prev}} \ge 5$), and picks width via calibrated 16-slot Dinkelbach | [`IMPLEMENTATION.md §6–7`](IMPLEMENTATION.md) · [`Recipe 03`](recipes/03-speculative-speed.md) |
| **Width-Invariant `0`-ULP `M=1..16` Exactness** | Multi-token (`M > 1`) GEMV, MoE, and sparse-attention kernels normally reorder reductions, flipping MoE router ties and diverging from serial `M=1` output | 128-bit slot-bitmask `cp.async` MoE (`IQ4_XS`/`Q4_K`), Split-K predicate parity on narrow dense layers, `cp.async` exact `Q6_K` 248K LM head (`-55.3 µs`) & `Q5_K` host PLE, and unified FP8 Tensor-Core sparse QSA block scoring (`0` token-ID diff across `96/96` runs) | [`IMPLEMENTATION.md §5`](IMPLEMENTATION.md) |
| **7-Point Bucketed Sparse CUDA-Graph Ladder** | Capturing dense `M=1..16` short + sparse CUDA graphs alongside 131K FP8 KV (`1.34 GB`) crosses the `~23.5 GiB` WDDM ceiling into `1.8–2.4×` PCIe paging | Snaps active verify widths onto $k \in \{1, 2, 3, 5, 7, 11, 15\}$, capping all 14 short + sparse graphs to **`+96–108 MiB`** (`23,114 MiB` warm) | [`IMPLEMENTATION.md §6`](IMPLEMENTATION.md) |
| **Zero-Reload Dynamic Depth (`40L ↔ 72L`) & Template Decoupling** | Two servers waste 24 GB VRAM; permanent `72L` halves simple-prompt speed; Qwen4's native `xhigh` template triggers 100K-token overthinking | Pre-allocates `max_depth=3` FP8 KV/GDN slots (`22.81 MiB` `mlx_t3` adapter), keys CUDA graphs by `loop_depth`, isolates prefix transitions, and maps `xhigh` / `loop_depth=3` to the crisp `high` template | [`IMPLEMENTATION.md §2`](IMPLEMENTATION.md) · [`Recipe 01`](recipes/01-dynamic-depth-40L-72L.md) |
| **Reactive 4K Macro-`ThinkingLoopGuard` & Warp-Bitonic Top-20** | Long-CoT paragraph repetition spirals exhaust 131K context (`DRY` breaks code syntax); 16-launch CUB sampling burns ~120 MB VRAM traffic/round | `<think>`-scoped 8,192-token ring catches 4,096-token cycles (`6/12 → 0/12` spirals on hard coding slice); 2-launch `__ballot_sync` warp-bitonic verifier cuts `verify_accept` **`123.8 → 90.7 µs` (−26.7%)** | [`IMPLEMENTATION.md §3–4`](IMPLEMENTATION.md) · [`Recipe 02`](recipes/02-macro-loop-guard.md) |
| **Async `stream_aux` Overlap & `PosRing` History Bypass** | Synchronous GDN/QSA state commits stall the main stream; generic suffix trees add CPU overhead every round | Defers state commit/rewind (`pending_acc`) to `stream_aux` behind DFlash2 drafting; O(1) 4,096-slot 4-way `PosRing` overrides up to `k=15` only on `>=12` prompt or `>=16` generated token matches | [`IMPLEMENTATION.md §8`](IMPLEMENTATION.md) |
| **Zero-Dependency Test-Time Workflows (`workflows/`)** | Mental math fails on hard problems; passing 2–3 public coding samples misses edge bugs; long prompts waste prefill time | Sandboxed Python `TIR`, Adaptive `TIR × RSA` (fast `40L` early-exit, `72L` escalation on disagreement only), Self-Validated `DiffCluster + OracleFuzz + CE_fix + Arbiter`, and Two-Hop BM25 | [`workflows/README.md`](workflows/README.md) · [`Recipes 04–05`](recipes/04-tir-and-rsa.md) |

---

## Full-Stack Architecture

```mermaid
flowchart TB
    subgraph Client["Layer 1: Portable Client Workflows (Any OpenAI-Compatible Server)"]
        W1["TIR-Python REPL & Adaptive TIR x RSA (40L early-exit -> 72L referee)"]
        W2["Self-Validated DiffCluster, OracleFuzz, CE-fix & 72L Arbiter"]
        W3["Two-Hop BM25 Retrieval, SQLite Pre-Exec & Low-Think Schema Tools"]
    end

    subgraph Spec["Layer 2: Speculative Control & Width-Invariant Exactness"]
        S1["Burst-Gated Adaptive B=16 (ADAPTIVE_B16=3) + Calibrated 16-Slot Dinkelbach"]
        S2["Zero-Resize B=16 Tensor-Core DFlash2 (M=9..16 INT8 MMA & 65K Q6_K Top-1)"]
        S3["0-ULP M=1..16 Exactness: 128-bit Slot-Bitmask MoE, Split-K Parity & Sparse QSA"]
        S4["Async stream_aux State Commit Overlap & 4,096-Slot PosRing History Bypass"]
    end

    subgraph Runtime["Layer 3: Single-24GB Runtime & Dynamic Depth"]
        R1["23,114 MiB Warm Residency: UD-IQ4_XS + Host PLE + 131K FP8 KV + 7-Point Graphs"]
        R2["Zero-Reload Dynamic Depth (40L <-> 72L mlx_t3) & xhigh Template Decoupling"]
        R3["Reactive 4,096-Token Macro-ThinkingLoopGuard & Ada Warp-Bitonic Top-20"]
    end

    Client --> Spec
    Spec --> Runtime
```

---

## Verified Benchmarks & Speed

### 1. Full Public Benchmarks (Deployed Native Windows Build)

Measured on the live native Windows `lysios-131072-fp8-r13` build on one RTX 4090 at concurrency 1 (`temperature=0`, `seed=17`, `max_completion_tokens=16384`). EvalPlus 0.3.1 scored HumanEval and MBPP in an isolated offline Linux namespace; Math-Verify 0.9.0 scored MATH-500 terminal answers. Decode and end-to-end speeds are arithmetic means across requests, including reasoning tokens.

| Benchmark | Greedy score | Mean decode tok/s | Mean end-to-end tok/s |
| --- | ---: | ---: | ---: |
| HumanEval | **154/164 (93.90%)** | 748.1 | 662.1 |
| HumanEval+ | **147/164 (89.63%)** | 748.1 | 662.1 |
| MBPP base on the EvalPlus tasks | **356/378 (94.18%)** | 649.0 | 597.2 |
| MBPP+ | **283/378 (74.87%)** | 649.0 | 597.2 |
| MATH-500 | **484/500 (96.80%)** | 711.5 | 665.5 |

[Methods, reproduction commands, and per-case ledgers](PUBLIC_BENCHMARKS.md)

### 2. Controlled 96-Run Native Windows Throughput (`A-B-C-D-D-C-B-A`)

Four isolated server configurations ran the same 12 uncapped workloads twice (`30,494` generated tokens / `30,470` post-first decode tokens per arm) on one 24 GB RTX 4090 (`--ctx 131072`, `--quant kv=fp8,draft=int8`, `--embed-host`, loop adapter loaded), measuring client post-first-token steady decode over the identical SSE event interval:

$$\text{Pooled Steady Decode (tok/s)} = \frac{\sum_{i=1}^{24} (N_i - 1)}{\sum_{i=1}^{24} (t_{\text{last},i} - t_{\text{first},i})}$$

| Native Windows Arm | Drafter Weights | Pooled All-12 (`tok/s`) | vs. `B=8` Control (95% Bootstrap CI) | Canonical-6 | Held-Out-6 | Prose-3 | Math/Code-4 | Sparse 12K–16K | Refactor-2 | Pass-1 / Pass-2 | Sealed W1 Greedy IDs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `B=8` Control Baseline (`r12_win_live_base`) | Public stock DFlash2 (`B=8`) | `528.92` | baseline | `577.19` | `475.67` | `347.01` | `622.31` | `644.64` | `627.76` | `529.61` / `528.23` | `24/24` |
| `B=8` + Tensor-Core Drafter (`s7_win_b8_tc`) | Public stock DFlash2 (`B=8`) | `532.71` | `+0.72%` (`[+0.36%, +1.06%]`) | `581.47` | `478.95` | `348.37` | `625.16` | `651.58` | `640.50` | `532.94` / `532.49` | `24/24` |
| Adaptive `B=16` Distilled Ablation (`s7_win_b16_train_ad`) | Private distilled `B16_run1-best` | `538.79` | `+1.87%` (`[+0.82%, +3.04%]`) | **`588.38`** | `484.17` | `344.66` | **`634.45`** | `667.99` | **`677.32`** | `538.93` / `538.66` | `24/24` |
| **Deployed Burst-Gated `B=16` (`s8c_win_b16_stock_cal`)** | **Public stock DFlash2 (`B=16`)** | **`539.97`** | **`+2.09%` (`[+1.19%, +3.07%]`)** | `587.00` | **`487.65`** | `348.09` | `633.68` | **`671.60`** | `659.09` | **`539.91` / `540.02`** | **`24/24`** |

- **Zero divergence on all 24 tested runs**: `24/24` uncapped runs match the sealed Width-1 (`M=1`) greedy integer token-ID ledger with `0` token-ID differences.
- **Peak single-stream speed on public weights**: Reaches **`823.65 tok/s` (`tau = 9.027`)** pooled across two passes on the 12K sparse workload using unmodified public DFlash2 weights, while avoiding the `-0.68%` prose regression seen on the non-deployed distilled ablation (`348.09` vs `347.01 tok/s`).
- **Verified near-limit 131K residency**: At `125,277 / 131,072` tokens (`95.6%` context), prefills `124,892` tokens in `8.02 s` (**`15,566 tok/s`**), decodes `385` tokens at **`722.55 tok/s` (`tau = 7.569`)**, passes its arithmetic verification (`1215`), and samples **`23,129 MiB`** VRAM post-request.

[Full ablation tables, L0 gates, negative results, and RTX 4090 GDDR6X ceiling analysis](RESULTS_AND_ABLATIONS.md)

### 3. End-to-End Task Time & Test-Time Workflow Gains

- **Stock Qwen4 vs. Lysios Workflow (24 synthetic tasks)**: Stock `Qwen4-35B-A3B` + `DFlash2` took **`72.71 s` (`18/24` correct)** vs. SQLite-routed Lysios at **`44.04 s` (`21/24` correct, `39.4%` less time)** on the same RTX 4090 ([`TASK_COMPLETION.md`](TASK_COMPLETION.md)).
- **Long-Context Retrieval (12 synthetic 64K–96K multi-hop tasks)**: Full-context (`79K–122K` tokens) took **`92.0 s` (`12/12`)** vs. client two-hop BM25 retrieval (`1,488–1,795` tokens) at **`16.7 s` (`12/12`, `5.51×` faster)** ([`TASK_COMPLETION.md`](TASK_COMPLETION.md)).

> **Development Slice Caveat:** The capability table below reflects **smaller unseen development slices** (`n=12` to `n=32`, `±8–15 pp` finite-sample variance) used to validate `72L` dynamic depth, the 4K macro-loop guard, and the [`workflows/`](workflows/) recipes—distinct from the full HumanEval+, MBPP+, and MATH-500 benchmarks above.

| Unseen Development Slice | Stock `40L` Baseline | Engine (`72L` + 4K Macro-LG) | + Opt-In [`workflows/`](workflows/) |
| --- | ---: | ---: | ---: |
| **LiveCodeBench v6 Hard** (`n=12` AtCoder Hard, `469` tests) | `16.7%` (`2/12`, 6 spirals) | **`58.3%`** (`7/12`, 0 spirals) | **`66.7%`** (`8/12`, `356/469` tests via [`DiffCluster`](recipes/05-diffcluster-coding.md)) |
| **AIME 2026 Contest 1** (`n=15`, uncapped) | `86.7%` (`13/15`) | `73.3%` text / `86.7%` TIR | **`100.0%`** (`15/15` via [`TIR × RSA`](recipes/04-tir-and-rsa.md)) |
| **GPQA-Diamond** (`n=15`, uncapped) | `86.7%` (`13/15`) | **`93.3%`** (`14/15` at `40L high`) | `86.7%` (`13/15`, **`93.3%`** combined `28/30`) |
| **BFCL v4 Tool Calling** (`n=32`, fresh unseen) | `78.1%` (`25/32`) | — | **`90.6%`** (`29/32` via `call_tools_low_think`) |

---

## Upstream Foundations & Required Inputs

### Upstream Credit
- **[Seppia](https://github.com/sfumato-ai/seppia)** (`2148a150`): Base CUDA inference engine, FP8 KV cache, Gated DeltaNet (`GDN`), sparse QSA, and CUDA graphs.
- **[Looped-Qwen4 (`mlx_t3`)](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)**: 4-stream Hyper-Connection recurrent adapter (`22.81 MiB`, MIT).
- **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**: Parallel block speculative drafter (Apache-2.0).
- **[qwengine](https://github.com/satellitedown/qwengine)**: Inspiration for the Ada warp-bitonic threshold-filtered top-20 sampler (Apache-2.0).

### What You Need to Supply
The endpoint validator (`scripts/verify_endpoint.py`), zero-dependency workflows (`workflows/`), and public benchmark harness (`public-benchmark/`) run against **any OpenAI-compatible local server**. Reproducing the exact native Seppia engine numbers requires supplying your own licensed Seppia source tree and applying the techniques documented in [`IMPLEMENTATION.md`](IMPLEMENTATION.md):

| Required Input | Availability | Required For |
| --- | --- | --- |
| **Lysios `UD-IQ4_XS` GGUF shards (1 & 2)** | Public (`PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF`, Apache-2.0) — hashes in [`PROVENANCE.md`](PROVENANCE.md) | All target inference & benchmarks |
| **DFlash2 drafter (`model.safetensors` + `config.json`)** | Public (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0) — hash in [`PROVENANCE.md`](PROVENANCE.md) | Adaptive `B=16` & `B=8` baselines |
| **Looped Qwen4 recurrent-depth adapter** | Public (`sliderforthewin/Looped-Qwen4-35B-A3B`, MIT) — hash in [`PROVENANCE.md`](PROVENANCE.md) | Recurrent-depth (`xhigh` / `loop_depth=3`) & parity |
| **Seppia engine source / binary (`2148a150...` + documented changes)** | **Reader-supplied / licensed separately** (historical commit has no top-level license; later main branch uses BUSL-1.1 — see [`PROVENANCE.md`](PROVENANCE.md)) | Building/running `seppia.exe` & `/v1/stats` telemetry |
| *Private `B16_run1-best` drafter checkpoint* | *Not required and not distributed* | *Only needed if reproducing the non-deployed distilled ablation row* |

---

## Quickstart

### Option A: Use the Workflows & Benchmarks Today (Any OpenAI-Compatible Local Server)

1. **Smoke-test health, context length, deterministic `T=0` repeat parity, and stochastic fallback**:
   ```powershell
   python .\scripts\verify_endpoint.py --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b
   python .\scripts\verify_endpoint.py --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b --expected-ctx 131072 --verify-wide-spec
   ```

2. **Measure client steady decode throughput on the synthetic fixture**:
   ```powershell
   cmd.exe /c "python .\public-benchmark\generate_benchmark_fixture.py --long > cases.jsonl"
   python .\public-benchmark\stream_benchmark.py cases.jsonl --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
   ```

3. **Run the zero-dependency verified test-time workflows (`workflows/`)**:
   ```sh
   pip install -e ./workflows
   python workflows/examples/demo_rsa_math.py --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
   python workflows/examples/demo_diffcluster_code.py --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
   ```

### Option B: Build & Deploy the Full Native Windows RTX 4090 Stack

Follow [`BUILD_AND_DEPLOY.md`](BUILD_AND_DEPLOY.md) for space-free MSVC + CUDA 12.8 (`sm_89`) compilation, direct foreground launch or optional Scheduled Task cutover (`scripts/promote_profile_template.ps1`), L0 exactness verification, and instant rollback.

---

## Repository Map

- [`recipes/`](recipes/README.md) — Five deep-dive engineering recipes (`01-dynamic-depth-40L-72L.md` through `05-diffcluster-coding.md`).
- [`workflows/`](workflows/README.md) — Zero-dependency Python 3.10+ package (`qwen4_cookbook`) implementing `TIR-Python`, Adaptive `TIR × RSA`, Self-Validated `DiffCluster + OracleFuzz + Arbiter`, `low-think-schema` tool calling, and runnable examples.
- [`IMPLEMENTATION.md`](IMPLEMENTATION.md) — Complete 10-section kernel, memory-budget, speculative-control, and `SEPPIA_*` flag specification.
- [`BUILD_AND_DEPLOY.md`](BUILD_AND_DEPLOY.md) — Native Windows `sm_89` MSVC + CUDA 12.8 build, direct foreground launch, optional Scheduled Task promotion, and instant rollback.
- [`RESULTS_AND_ABLATIONS.md`](RESULTS_AND_ABLATIONS.md) — 96-run counterbalanced benchmark tables, bootstrap CIs, L0 & 125K/131K contract gates, **negative results / rejected paths**, and RTX 4090 GDDR6X ceiling analysis.
- [`PUBLIC_BENCHMARKS.md`](PUBLIC_BENCHMARKS.md) — Full HumanEval, HumanEval+, MBPP, MBPP+, and MATH-500 methodology and reproduction commands.
- [`TASK_COMPLETION.md`](TASK_COMPLETION.md) — Stock Qwen4 vs. Lysios task-time comparison, two-hop BM25 retrieval benchmark, and chart regeneration instructions.
- [`PROVENANCE.md`](PROVENANCE.md) — Exact Hugging Face commits, SHA-256 weight checksums, compiler pins, binary digests, and upstream license boundaries.
- [`public-benchmark/`](public-benchmark/) — Synthetic fixture generator, loopback SSE benchmark client, and isolated EvalPlus / Math-Verify / two-hop BM25 scoring runners.
- [`scripts/`](scripts/) — Endpoint validator (`verify_endpoint.py`) and optional Windows Scheduled Task switcher (`promote_profile_template.ps1`).
- [`ledgers/`](ledgers/) — Machine-readable sanitized benchmark ledgers and [`CHECKSUMS.sha256`](ledgers/CHECKSUMS.sha256) (`shasum -a 256 -c ledgers/CHECKSUMS.sha256`).
- [`LICENSE`](LICENSE) & [`NOTICE.md`](NOTICE.md) — MIT license for original cookbook material, plus upstream model, adapter, sampler, and engine licensing notices.
