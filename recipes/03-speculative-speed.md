# Recipe 03 — Ada (`sm_89`) Speculative Speed Arc: Warp-Bitonic Verifier → Adaptive `B=16` DFlash2

## Problem

On a single 24 GB RTX 4090 (`1,008 GB/s` GDDR6X), hybrid GDN + MoE verification cost grows steeply with speculative batch width $M = k + 1$ because each extra draft slot activates additional unique MoE experts across 40 MoE layers, while fixed full-vocab sampling and unbucketed CUDA graphs eat precious memory bandwidth and WDDM VRAM headroom.

## Three-Stage Speculative Speed Architecture

### 1. Zero-CUB 2-Launch Warp-Bitonic Top-20 Speculative Verifier (Round 11+)
- Inspired by [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine)'s threshold-filtered warp-bitonic sampler (Apache-2.0 — preserve attribution and notices in any redistribution).
- Whenever `temperature > 0` and `1 <= top_k <= 20`, bypasses Seppia's 16-launch full-vocab CUB radix sort + residual pass (`~120 MB` VRAM traffic/round) with a 2-launch `__ballot_sync` threshold-filtered warp-bitonic top-20 reduction (`~8 MB` read).
- **Verified GPU parity**: `obs_p0 = 0.4770` vs. `ref_p0 = 0.4795` (`z = -0.32`), `test_kernels_head_sample` **8/8 PASS**.
- **Measured latency win**: `verify_accept` latency fell from **`123.8 µs → 90.7 µs` (−26.7%)**.

### 2. Adaptive Verification Width (`prefp-0.25-mk1` in R10 → Calibrated 16-Slot Dinkelbach in R13)
- **Root discovery (Round 10)**: Stock Seppia v0.5.0 gated `draft_confidences` behind `min_confidence_ > 0` and never consumed them in Qwen4 verification. Always exposing `draft_confidences` via a 28-byte pinned D2H piggyback enabled confidence-aware truncation:
  - *Round 10 baseline (`prefp-0.25-mk1`)*: `SEPPIA_VERIFY_THRESHOLD=0.25`, selecting $k^* = \max(1, \max\{k \in [1..7] : \prod_{i=0}^{k-1} c_i \ge 0.25\})$.
  - *Round 13 upgrade (`hybridspec`)*: replaces the heuristic threshold with **offline-calibrated per-slot logistic confidence** (`SEPPIA_AV_INIT_W=0.8966`, `SEPPIA_AV_B_SLOTS`) and a **pure Dinkelbach throughput maximizer** (`rho_floor = 0`, `SEPPIA_AV_COSTS`) split across short dense (`pos <= 2048`) and sparse QSA (`pos > 2048`) RTX 4090 round-cost curves.

### 3. Zero-Resize `B = 16` Tensor-Core DFlash2, Burst Gate (`ADAPTIVE_B16=3`), & 7-Point CUDA-Graph Ladder (Round 13)
- **Width-agnostic zero-resize `B = 16`**: `RadixArk/Qwen4-35B-A3B-Dflash2` uses shared RoPE and causal depthwise convolution with no fixed `[8, D]` position table, allowing runtime widening to `B = 16` (`K_max = 15`) with zero weight changes.
- **Ada INT8 Tensor-Core & 65K `Q6_K` kernels**: Decoupling the drafter's private `GpuPaths` onto Tensor Cores with a single-pass `M=9..16` INT8 MMA kernel (`585.5 → 214.0 µs`, `−371.5 µs`) and single-pass `M=9..16` `Q6_K` 65K shortlist top-1 (`366.5 → 203.8 µs`, `−162.7 µs`) cuts 5-layer wide draft cost dramatically.
- **Two-state burst gate (`SEPPIA_DFLASH_ADAPTIVE_B16=3`)**: Runs narrow `B = 8` (`~796 µs`) on low-acceptance prose ($r_{\text{prev}} \le 4$), promotes to wide `B = 16` immediately when $r_{\text{prev}} \ge 5$, and holds wide while $r_{\text{prev}} \ge 6$—capturing **`823.65 tok/s` (`tau = 9.027`)** on 12K sparse workloads with zero prose regression (`+0.31%` on prose-3).
- **Bucketed 7-point sparse CUDA-graph ladder (`SEPPIA_SPARSE_WIDTHS=1`)**: Snaps active verify widths onto $k \in \{1, 2, 3, 5, 7, 11, 15\}$, keeping all 14 short + sparse graphs within **`+96–108 MiB`** (`23,114 MiB` warm) so `131,072`-token FP8 KV never hits WDDM PCIe paging.

See [`../IMPLEMENTATION.md`](../IMPLEMENTATION.md) for exact kernel, calibration, and `0`-ULP width-invariance specifications.

## Pitfalls (What Did Not Help)

- **`--drafter hybrid` (suffix + DFlash2)**: Consistently slower than pure `--drafter dflash2` (`541.5` vs. `573.6 tok/s` thinking; `626.1` vs. `676.9 tok/s` code-edit in Round 11) due to per-round suffix-index maintenance. Use `SEPPIA_HIST_BYPASS=1` (zero-allocation 4,096-slot `PosRing`, `min_prompt=12`, `min_gen=16`) instead.
- **Always-wide `B = 16` without burst gating**: Cost `-0.70%` overall and regressed low-acceptance prose by paying wide draft latency on truncated slots.
- **Unbucketed dense `M = 1..16` CUDA graphs**: Pushed WDDM VRAM past `~23.5 GiB` into silent PCIe paging (`1.8–2.4×` slowdown).
