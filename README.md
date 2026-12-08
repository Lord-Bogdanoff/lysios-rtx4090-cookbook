# Lysios: Single-RTX-4090 Qwen4-35B-A3B Optimization Cookbook (Round 13)

![GPU](https://img.shields.io/badge/GPU-RTX%204090%2024%20GB%20(sm__89)-76b900)
![Context](https://img.shields.io/badge/Context-131%2C072%20FP8%20KV-007ec6)
![Weights](https://img.shields.io/badge/Weights-100%25%20Public%20Assets-blue)
![License](https://img.shields.io/badge/Cookbook%20License-MIT-green)

Full-stack engineering cookbook, kernel & speculative-control specifications, deep-dive recipes, zero-dependency Python test-time workflows, public benchmark harness, and sanitized measurement ledgers for **Lysios**—this cookbook's name for the optimized `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (`UD-IQ4_XS`) Qwen4-35B-A3B stack—on native Windows with a **single 24 GB RTX 4090 (`sm_89`, GDDR6X)**.

In the comparison ledgers below, **Round 12** (`B=8` stock DFlash2) is the control baseline and **Round 13** (`lysios-131072-fp8-r13`, burst-gated adaptive `B=16`) is the final release configuration, running with a **131,072-token FP8 KV context**, **recurrent-depth loop support (`40L ↔ 72L`)**, and **100% public model and drafter weights**. Readers supply a licensed Seppia engine build with the Round 13 changes documented in [`IMPLEMENTATION.md`](IMPLEMENTATION.md), or use [`workflows/`](workflows/) and [`public-benchmark/`](public-benchmark/) out of the box against any OpenAI-compatible local server.

![Qwen4-35B-A3B on one RTX 4090, with stock task times and public benchmark scores](assets/qwen4-35b-a3b-rtx-4090.png)

---

## Full Public Benchmark Results (Round 13 Live Build)

Measured on the deployed native Windows `lysios-131072-fp8-r13` build on one RTX 4090 at concurrency 1 (`temperature=0`, `seed=17`, `max_completion_tokens=16384`). EvalPlus 0.3.1 scored HumanEval and MBPP in an isolated offline Linux namespace; Math-Verify 0.9.0 scored MATH-500 terminal answers. Decode and end-to-end speeds are arithmetic means across requests, including reasoning tokens.

| Benchmark | Greedy score | Mean decode tok/s | Mean end-to-end tok/s |
| --- | ---: | ---: | ---: |
| HumanEval | **154/164 (93.90%)** | 748.1 | 662.1 |
| HumanEval+ | **147/164 (89.63%)** | 748.1 | 662.1 |
| MBPP base on the EvalPlus tasks | **356/378 (94.18%)** | 649.0 | 597.2 |
| MBPP+ | **283/378 (74.87%)** | 649.0 | 597.2 |
| MATH-500 | **484/500 (96.80%)** | 711.5 | 665.5 |

[Methods, reproduction commands, and per-case ledgers](PUBLIC_BENCHMARKS.md)

---

## Full-Stack Architecture

```mermaid
flowchart TB
    subgraph Client["Layer 1: Zero-Dependency Client Workflows (OpenAI-Compatible)"]
        W1["TIR-Python REPL & Adaptive TIR x RSA (40L early-exit -> 72L referee)"]
        W2["Self-Validated DiffCluster, OracleFuzz, CE-fix & 72L Arbiter"]
        W3["Two-Hop BM25 Retrieval, SQLite Pre-Exec & Low-Think Schema Tools"]
    end

    subgraph Spec["Layer 2: Speculative Control & Width-Invariant Exactness (Round 13)"]
        S1["Burst-Gated Adaptive B=16 (ADAPTIVE_B16=3) + Calibrated 16-Slot Dinkelbach"]
        S2["Zero-Resize B=16 Tensor-Core DFlash2 (M=9..16 INT8 MMA & 65K Q6_K Top-1)"]
        S3["0-ULP M=1..16 Exactness: 128-bit Slot-Bitmask MoE, Split-K Parity & Sparse QSA"]
        S4["Async stream_aux State Commit Overlap & 4,096-Slot PosRing History Bypass"]
    end

    subgraph Runtime["Layer 3: Single-24GB Runtime & Dynamic Depth (Rounds 10–13)"]
        R1["23,114 MiB Warm Residency: UD-IQ4_XS + Host PLE + 131K FP8 KV + 7-Point Graphs"]
        R2["Zero-Reload Dynamic Depth (40L <-> 72L mlx_t3) & xhigh Template Decoupling"]
        R3["Reactive 4,096-Token Macro-ThinkingLoopGuard & Ada Warp-Bitonic Top-20"]
    end

    Client --> Spec
    Spec --> Runtime
```

---

## What Was Built: Novel Contributions vs. Upstream Foundations

### Upstream Foundations (Credited)
- **[Seppia](https://github.com/sfumato-ai/seppia)** (`2148a150`): Base CUDA inference engine, FP8 KV cache, Gated DeltaNet (`GDN`) kernels, sparse QSA attention, and CUDA graph execution.
- **[Looped-Qwen4 (`mlx_t3`)](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)**: 4-stream Hyper-Connection recurrent adapter (`22.81 MiB`, MIT) looping core layers `12–27`.
- **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**: Width-agnostic 5-layer parallel block speculative drafter (Apache-2.0).
- **[qwengine](https://github.com/satellitedown/qwengine)**: Architectural inspiration for the Ada warp-bitonic threshold-filtered top-20 sampler (Apache-2.0).

### Engineering Innovations in This Stack

| Innovation | Where Documented | Summary |
| --- | --- | --- |
| **Zero-Resize `B=16` DFlash2 + Tensor-Core MMA** | [`IMPLEMENTATION.md §6`](IMPLEMENTATION.md) · [`Recipe 03`](recipes/03-speculative-speed.md) | Decouples drafter `GpuPaths` from target `exact_wide`; single-pass `M=9..16` INT8 MMA (`585.5 → 214.0 µs`) & 65K `Q6_K` top-1 (`366.5 → 203.8 µs`) on unmodified stock DFlash2 weights |
| **Burst-Gated `ADAPTIVE_B16=3` + 16-Slot Dinkelbach** | [`IMPLEMENTATION.md §7`](IMPLEMENTATION.md) | Stays at narrow `B=8` on prose ($r_{\text{prev}} \le 4$), promotes to `B=16` on bursts ($r_{\text{prev}} \ge 5$), and selects width via disjoint-calibrated logistic acceptance & profiled RTX 4090 cost curves |
| **Width-Invariant `0`-ULP `M=1..16` Exactness** | [`IMPLEMENTATION.md §5`](IMPLEMENTATION.md) | 128-bit slot-bitmask `cp.async` MoE (`IQ4_XS`/`Q4_K`), Split-K predicate parity on narrow dense layers, `cp.async` `Q6_K` 248K LM head (`-55.3 µs`) & `Q5_K` PLE, unified FP8 Tensor-Core QSA |
| **7-Point Bucketed Sparse CUDA-Graph Ladder** | [`IMPLEMENTATION.md §6`](IMPLEMENTATION.md) | Snaps verify widths onto $k \in \{1,2,3,5,7,11,15\}$, bounding 14 short + sparse graphs to `+96–108 MiB` and eliminating WDDM PCIe paging at 131K context |
| **Async `stream_aux` Commit Overlap & `PosRing`** | [`IMPLEMENTATION.md §8`](IMPLEMENTATION.md) | Overlaps GDN/conv/indexer commit & rewind on `stream_aux` with DFlash2 drafting; O(1) 4,096-slot 4-way `PosRing` verbatim history bypass up to `k=15` |
| **Zero-Reload Dynamic Depth (`40L ↔ 72L`)** | [`IMPLEMENTATION.md §2`](IMPLEMENTATION.md) · [`Recipe 01`](recipes/01-dynamic-depth-40L-72L.md) | Pre-allocates `max_depth=3` FP8 KV/GDN slots with depth-keyed `GraphKey` and decouples `72L` from Qwen4's overthinking `xhigh` chat template |
| **4,096-Token Macro-`ThinkingLoopGuard` & Bitonic Top-20** | [`IMPLEMENTATION.md §3–4`](IMPLEMENTATION.md) · [`Recipe 02`](recipes/02-macro-loop-guard.md) | `<think>`-scoped 8,192-token ring curing paragraph spirals without `DRY` syntax corruption; 2-launch warp-bitonic top-20 verifier (`123.8 → 90.7 µs`) |
| **Zero-Dependency Test-Time Workflows (`workflows/`)** | [`workflows/README.md`](workflows/README.md) · [`Recipes 04–05`](recipes/04-tir-and-rsa.md) | Sandboxed Python `TIR`, Adaptive `TIR × RSA`, Self-Validated `DiffCluster + OracleFuzz + CE_fix + Arbiter`, and `low-think-schema` tool calling |

---

## Headline Verified Native Windows Throughput (96-Run ABBA Comparison)

The throughput table uses a **96-run counterbalanced `A-B-C-D-D-C-B-A` comparison** on one 24 GB RTX 4090 under native Windows (WDDM, `--ctx 131072`, `--quant kv=fp8,draft=int8`, `--embed-host`, loop adapter loaded). Each of four arms ran the same 12 uncapped workloads twice, yielding 30,494 generated tokens and 30,470 post-first decode tokens per arm. The client measured steady decode over the same SSE event interval in every run.

$$\text{Pooled Steady Decode (tok/s)} = \frac{\sum_{i=1}^{24} (N_i - 1)}{\sum_{i=1}^{24} (t_{\text{last},i} - t_{\text{first},i})}$$

| Native Windows Arm | Drafter Weights | Pooled All-12 (`tok/s`) | vs. Live R12 (95% Bootstrap CI) | Canonical-6 | Held-Out-6 | Prose-3 | Math/Code-4 | Sparse 12K–16K | Refactor-2 | Pass-1 / Pass-2 | Sealed W1 Greedy IDs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `r12_win_live_base` (Round 12 control) | Public stock DFlash2 (`B=8`) | `528.92` | baseline | `577.19` | `475.67` | `347.01` | `622.31` | `644.64` | `627.76` | `529.61` / `528.23` | `24/24` |
| `s7_win_b8_tc` (Round 13 `B=8` + TC drafter) | Public stock DFlash2 (`B=8`) | `532.71` | `+0.72%` (`[+0.36%, +1.06%]`) | `581.47` | `478.95` | `348.37` | `625.16` | `651.58` | `640.50` | `532.94` / `532.49` | `24/24` |
| `s7_win_b16_train_ad` (Stage 7 adaptive `B=16`) | Private distilled `B16_run1-best` | `538.79` | `+1.87%` (`[+0.82%, +3.04%]`) | **`588.38`** | `484.17` | `344.66` | **`634.45`** | `667.99` | **`677.32`** | `538.93` / `538.66` | `24/24` |
| **`s8c_win_b16_stock_cal` (Deployed Round 13)** | **Public stock DFlash2 (`B=16`)** | **`539.97`** | **`+2.09%` (`[+1.19%, +3.07%]`)** | `587.00` | **`487.65`** | `348.09` | `633.68` | **`671.60`** | `659.09` | **`539.91` / `540.02`** | **`24/24`** |

### Key Verified Properties of the Deployed Winner (`lysios-131072-fp8-r13`)
- **Exact sealed Width-1 greedy token-ID parity on all 24 tested runs**: `24/24` uncapped runs match the sealed Width-1 (`M=1`) greedy integer token-ID ledger with `0` token-ID differences.
- **100% public model & drafter weights**: achieves the highest pooled all-12 (`539.97 tok/s`), held-out (`487.65 tok/s`, `+2.52%`), and sparse long-context (`671.60 tok/s`, `+4.18%`, reaching **`823.65 tok/s` / `tau=9.027`** pooled across two passes on the 12K sparse workload) throughput using the unmodified public `RadixArk/Qwen4-35B-A3B-Dflash2` weights widened at runtime to `B=16`, while avoiding the `-0.68%` prose regression seen on `s7_win_b16_train_ad` (`348.09` vs `347.01 tok/s` on prose).
- **Near-131K context capacity verified on 24 GB VRAM**: at **`125,277 / 131,072` tokens (`95.6%` of configured context)**, prefills `124,892` tokens in `8.02 s` (**`15,566 tok/s` prefill**) and decodes `385` uncapped tokens at **`722.55 tok/s` post-first-token steady (`tau = 7.569`)**, passing its expected-answer arithmetic check (`1215`) with a **`23,129 MiB` post-request `nvidia-smi` VRAM sample**.
- **Compact warm CUDA-graph footprint**: bucketed sparse CUDA-graph capture (`k in {1, 2, 3, 5, 7, 11, 15}`) adds **`+96 MiB` to `+108 MiB`** across all short and sparse graphs (`23,114 MiB` warm vs `23,143 MiB` on Round 12).

---

## End-to-End Task Time & Test-Time Workflow Results

### Round 13 Stock Comparison & Client Retrieval Benchmarks
The task-time comparison uses timed runs of the original Qwen4 checkpoint and the optimized Lysios setup on the same RTX 4090 ([`TASK_COMPLETION.md`](TASK_COMPLETION.md)):
- **24 synthetic exact-answer tasks (math, Python, SQLite, tool reasoning)**: Stock `Qwen4-35B-A3B` + `DFlash2` took **`72.71 s` (`18/24` correct)** vs. SQLite-routed Lysios Round 13 at **`44.04 s` (`21/24` correct, `39.4%` less time)**.
- **12 synthetic 64K–96K multi-hop retrieval tasks (Round 13)**: Full-context (`79K–122K` tokens) took **`92.0 s` (`12/12`)** vs. client two-hop BM25 retrieval (`1,488–1,795` tokens) at **`16.7 s` (`12/12`, `5.51×` faster)**.

### Rounds 10–12 Unseen Development Slice Progression (Test-Time Workflows)

> **Statistical & Scope Caveat:** The table below summarizes **smaller unseen development slices from Rounds 10–12** (`n=12` to `n=32`, `±8–15 pp` finite-sample variance) evaluated while developing the dynamic depth, loop-guard, and `workflows/` methods—distinct from the full Round 13 public benchmark suites above.

| Unseen Development Slice (Rounds 10–12) | Stock `40L` Baseline | Live Engine (`72L` + 4K Macro-LG) | + Opt-In [`workflows/`](workflows/) |
| --- | ---: | ---: | ---: |
| **LiveCodeBench v6 Hard** (`n=12` AtCoder Hard, `469` tests) | `16.7%` (`2/12`, 6 spirals) | **`58.3%`** (`7/12`, 0 spirals) | **`66.7%`** (`8/12`, `356/469` tests via [`DiffCluster`](recipes/05-diffcluster-coding.md)) |
| **AIME 2026 Contest 1** (`n=15`, uncapped) | `86.7%` (`13/15`) | `73.3%` text / `86.7%` TIR | **`100.0%`** (`15/15` via [`TIR × RSA`](recipes/04-tir-and-rsa.md)) |
| **GPQA-Diamond** (`n=15`, uncapped) | `86.7%` (`13/15`) | **`93.3%`** (`14/15` at `40L high`) | `86.7%` (`13/15`, **`93.3%`** combined `28/30`) |
| **BFCL v4 Tool Calling** (`n=32`, fresh unseen) | `78.1%` (`25/32`) | — | **`90.6%`** (`29/32` via `call_tools_low_think`) |

---

## Inputs a Reader Must Supply

This repository contains original documentation, deep-dive recipes, portable helper/workflow scripts, synthetic workload examples, and sanitized result ledgers. The endpoint verifier (`scripts/verify_endpoint.py`), zero-dependency workflows (`workflows/`), and public benchmark harness (`public-benchmark/`) work out of the box against any OpenAI-compatible local server; reproducing the exact Seppia Round 13 engine throughput numbers requires applying the mechanisms documented in [`IMPLEMENTATION.md`](IMPLEMENTATION.md) to a reader-supplied Seppia source tree.

| Required Input | Availability | Required For |
| --- | --- | --- |
| **Lysios `UD-IQ4_XS` GGUF shards (1 & 2)** | Public (`PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF`, Apache-2.0) — hashes in [`PROVENANCE.md`](PROVENANCE.md) | All target inference & benchmarks |
| **DFlash2 drafter (`model.safetensors` + `config.json`)** | Public (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0) — hash in [`PROVENANCE.md`](PROVENANCE.md) | Deployed `lysios-131072-fp8-r13` winner & `B=8` baselines |
| **Looped Qwen4 recurrent-depth adapter** | Public (`sliderforthewin/Looped-Qwen4-35B-A3B`, MIT) — hash in [`PROVENANCE.md`](PROVENANCE.md) | Recurrent-depth (`reasoning_effort="xhigh"` / `loop_depth=3`) & production parity |
| **Seppia engine source / binary (`2148a150...` + Round 13 changes)** | **Reader-supplied / licensed separately** (historical Seppia tree has no top-level license file; later main branch uses BUSL-1.1 — see [`PROVENANCE.md`](PROVENANCE.md)) | Building or running `seppia.exe` and exercising Seppia `/v1/stats` queue/width telemetry |
| *Private `B16_run1-best` drafter checkpoint* | *Not required and not distributed* | *Only needed if reproducing the non-deployed `s7_win_b16_train_ad` ablation row* |

---

## Quickstart

### Option A: Portable Workflows & Benchmarks (Any OpenAI-Compatible Local Server)

1. **Validate endpoint health, advertised context, deterministic `T=0` repeat parity, and stochastic fallback**:
   ```powershell
   # Generic OpenAI-compatible loopback smoke check:
   python .\scripts\verify_endpoint.py --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b

   # With opt-in advertised context length assertion (e.g. 131,072 tokens) and Seppia wide-spec check:
   python .\scripts\verify_endpoint.py --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b --expected-ctx 131072 --verify-wide-spec
   ```

2. **Generate the synthetic public benchmark fixture and measure client post-first-token steady decode speed**:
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

### Option B: Full Native Windows RTX 4090 Stack

Follow [`BUILD_AND_DEPLOY.md`](BUILD_AND_DEPLOY.md) for space-free MSVC + CUDA 12.8 (`sm_89`) compilation, direct foreground launch or optional Scheduled Task cutover (`scripts/promote_profile_template.ps1`), L0 verification, and one-command rollback to Round 12.

---

## Repository Map

- [`recipes/`](recipes/README.md) — Five deep-dive engineering recipes (`01-dynamic-depth-40L-72L.md` through `05-diffcluster-coding.md`).
- [`workflows/`](workflows/README.md) — Zero-dependency Python 3.10+ package (`qwen4_cookbook`) implementing `TIR-Python`, Adaptive `TIR × RSA`, Self-Validated `DiffCluster + OracleFuzz + Arbiter`, `low-think-schema` tool calling, and runnable examples.
- [`IMPLEMENTATION.md`](IMPLEMENTATION.md) — Full 10-section specification: 24 GB residency, dynamic depth, macro-loop guard, warp-bitonic top-20, `0`-ULP `M=1..16` exactness, zero-resize `B=16` Tensor-Core DFlash2, 7-point sparse CUDA-graph ladder, burst gate + calibrated Dinkelbach, async `stream_aux` overlap, `PosRing`, and all `SEPPIA_*` environment flags.
- [`BUILD_AND_DEPLOY.md`](BUILD_AND_DEPLOY.md) — Native Windows `sm_89` MSVC + CUDA 12.8 build instructions, direct foreground launch, optional Scheduled Task promotion, post-promotion verification, and instant rollback.
- [`RESULTS_AND_ABLATIONS.md`](RESULTS_AND_ABLATIONS.md) — Complete native Windows 96-run counterbalanced benchmark tables (`30,494` tokens/arm), bootstrap CIs, L0 & 125K/131K contract gates, **rejected ideas / negative results across Rounds 10–13**, GDDR6X physical bandwidth ceiling analysis, and disclosed limitations.
- [`PUBLIC_BENCHMARKS.md`](PUBLIC_BENCHMARKS.md) — Complete HumanEval, HumanEval+, MBPP, MBPP+, and MATH-500 suites and reproduction commands.
- [`TASK_COMPLETION.md`](TASK_COMPLETION.md) — Stock Qwen4 vs. Lysios task-time comparison, Round 13 two-hop BM25 long-context retrieval, and chart regeneration instructions.
- [`PROVENANCE.md`](PROVENANCE.md) — Exact Hugging Face commit revisions, weight SHA-256 checksums, compiler/CUDA pins, binary digests, and upstream license boundaries.
- [`public-benchmark/`](public-benchmark/) — Portable synthetic fixture generator, loopback SSE benchmark client, and isolated EvalPlus / Math-Verify / two-hop BM25 scoring runners.
- [`scripts/`](scripts/) — Endpoint validator (`verify_endpoint.py`) and optional Windows Scheduled Task profile promotion & rollback template (`promote_profile_template.ps1`).
- [`ledgers/`](ledgers/) — Machine-readable sanitized benchmark, bootstrap CI, public suite, stock comparison, and task-completion ledgers, plus [`CHECKSUMS.sha256`](ledgers/CHECKSUMS.sha256) (`shasum -a 256 -c ledgers/CHECKSUMS.sha256`).
- [`LICENSE`](LICENSE) & [`NOTICE.md`](NOTICE.md) — MIT license for original cookbook material, plus upstream model, adapter, sampler, and engine licensing notices.
