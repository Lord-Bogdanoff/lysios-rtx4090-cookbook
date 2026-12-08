# Sanitized Native Windows Campaign Results, Tradeoffs, Rejected Paths & Limitations

All release decisions were made from **matched native Windows `sm_89` measurements** on the target 24 GB RTX 4090 (GDDR6X) against the untouched live Round 12 baseline (`r12_win_live_base`), with `131,072`-token FP8 KV cache and recurrent-depth loop adapter active across every arm.

---

## 1. Counterbalanced 96-Run Native Windows Evaluation (`A-B-C-D-D-C-B-A`)

### Experimental Design & Hygiene
- **Arms (`4`)**:
  - `A = r12_win_live_base`: prior live Windows Round 12 `seppia.exe` (`4ae460ff...`) + public stock DFlash2 (`B=8`).
  - `B = s7_win_b8_tc`: Round 13 Windows `seppia.exe` (`34059ee4...`) + public stock DFlash2 (`B=8`) + Tensor-Core drafter + Round 13 exact wide kernels & async overlap.
  - `C = s7_win_b16_train_ad`: Round 13 Windows `seppia.exe` + private distilled `B16_run1-best` drafter + Stage 7 `ADAPTIVE_B16=1` (`commit_rows >= 7` promotion) + legacy uncalibrated HybridSpec.
  - `D = s8c_win_b16_stock_cal`: **Deployed Round 13 winner** — Round 13 Windows `seppia.exe` + **100% public stock DFlash2 (`B=16`)** + Stage 8C `ADAPTIVE_B16=3` burst gate (`commit_rows >= 5` promotion) + offline-calibrated 16-slot logistic Dinkelbach (`SEPPIA_AV_B_SLOTS`, `SEPPIA_AV_COSTS`, `rho_floor=0`).
- **Counterbalancing & Clock Discipline**:
  - Executed as a full 2-pass palindrome (`A -> B -> C -> D` forward, `D -> C -> B -> A` reverse = `8` isolated server lifecycles × `12` uncapped workloads = `96` runs; `24` requests per arm emitting `30,494` total generated tokens, or `30,470` post-first-token decode tokens after removing the first token of each request).
  - Between every server lifecycle, WDDM dedicated VRAM was polled below `1,350 MiB` (`626–632 MiB` actual idle), every active verify-width CUDA graph was pre-warmed across short and sparse contexts, and 2 boost-clock lock decodes ran before workload 1. Pass-to-pass pooled drift was **`0.02%` to `0.26%`** across all four arms.
- **Timing & Exactness Contract**:
  - All 12 workloads ran **uncapped** (`max_completion_tokens` omitted) at `temperature = 0.0`.
  - Steady decode throughput was measured identically on the client as `(completion_tokens - 1) / (t_last_sse_token - t_first_sse_token)`.
  - Every run (`96/96`) matched the sealed Width-1 (`M=1`) greedy integer token-ID reference (`0` token-ID differences via `SEPPIA_TRIAL_TOKEN_LEDGER`), and passed zero-execution AST/compile and arithmetic format smoke tests (`24/24` per arm).

### Pooled Throughput by Suite & Workload Family (Client Post-First-Token `tok/s`)

| Metric / Bucket (`runs/arm`, `generated_tokens/arm`) | `r12_win_live_base` | `s7_win_b8_tc` | `s7_win_b16_train_ad` | **`s8c_win_b16_stock_cal`** | Winner vs. R12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All-12 Uncapped (`24` runs, `30,494` gen / `30,470` post-first)** | `528.92` | `532.71` | `538.79` | **`539.97`** | **`+2.09%`** |
| Server Post-First-Token `tok/s` (`sum(n-1)/sum(decode_s)`) | `528.42` | `532.28` | `538.10` | **`539.61`** | **`+2.12%`** |
| Mean Round Latency (`ms/round`, `All-12`) | `7.311` | `7.226` | `7.454` | `7.337` | `+0.36%` |
| Mean Accepted Tokens/Round (`tau`, `All-12`) | `3.866` | `3.849` | `4.014` | **`3.962`** | **`+2.48%`** |
| Pass 1 (`win_p1_fwd`) / Pass 2 (`win_p2_rev`) | `529.61` / `528.23` | `532.94` / `532.49` | `538.93` / `538.66` | **`539.91` / `540.02`** | `0.02%` P1/P2 drift |
| Warm Dedicated VRAM (`MiB`, `nvidia-smi` post-warmup) | `23,143` (`+120`) | `23,140` (`+120`) | `23,126` (`+108`) | **`23,114` (`+96`)** | **`-29 MiB` vs R12** |
| **Canonical-6 Suite (`12` runs, `17,454` gen / `17,442` post-first)** | `577.19` | `581.47` | **`588.38`** | `587.00` | `+1.70%` |
| **Held-Out-6 Suite (`12` runs, `13,040` gen / `13,028` post-first)** | `475.67` | `478.95` | `484.17` | **`487.65`** | **`+2.52%`** |
| **Low-Acceptance Prose-3 (`6` runs, `7,204` gen)** | `347.01` | **`348.37`** | `344.66` (`-0.68%`) | `348.09` | **`+0.31%` (no loss)** |
| **Short Dense Math/Code-4 (`8` runs, `11,324` gen)** | `622.31` | `625.16` | **`634.45`** | `633.68` | `+1.83%` |
| **Sparse Long-Context-3 (`6` runs, `8,744` gen)** | `644.64` | `651.58` | `667.99` | **`671.60`** | **`+4.18%`** |
| **History-Rich Refactor-2 (`4` runs, `3,222` gen)** | `627.76` | `640.50` | **`677.32`** | `659.09` | **`+4.99%`** |

### Paired 24-Stratum Bootstrap 95% Confidence Intervals (`10,000` resamples)
- `s8c_win_b16_stock_cal` vs. `r12_win_live_base`: **`+2.09%`**, `18/24` stratum wins, **95% CI `[+1.19%, +3.07%]`**, $P(\Delta > 0) = 1.0000$.
- `s8c_win_b16_stock_cal` vs. `s7_win_b8_tc`: **`+1.36%`**, `17/24` stratum wins, **95% CI `[+0.71%, +2.11%]`**, $P(\Delta > 0) = 1.0000$.
- `s7_win_b16_train_ad` vs. `r12_win_live_base`: **`+1.87%`**, `16/24` stratum wins, **95% CI `[+0.82%, +3.04%]`**, $P(\Delta > 0) = 0.9999$.
- `s8c_win_b16_stock_cal` vs. `s7_win_b16_train_ad`: **`+0.22%`**, `13/24` stratum wins, **95% CI `[-0.32%, +0.69%]`**, $P(\Delta > 0) = 0.7936$ (statistically tied/slightly ahead overall while using 100% public stock drafter weights and avoiding the prose regression).

### Per-Workload 2-Pass Pooled Breakdown & Tradeoff Analysis

| Workload (`suite`, `category`, `prompt_tok` -> `gen_tok`) | `r12_win_live_base` (`tok/s` / `tau`) | `s7_win_b8_tc` (`tok/s` / `tau`) | `s7_win_b16_train_ad` (`tok/s` / `tau`) | **`s8c_win_b16_stock_cal`** (`tok/s` / `tau`) | R13 Winner vs. R12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uncap_math` (`canonical`, `short_dense`, `45 -> 1196`) | `601.24` (`4.454`) | `602.87` (`4.405`) | **`607.14`** (`4.479`) | `602.39` (`4.413`) | `+0.19%` |
| `uncap_code` (`canonical`, `short_dense`, `50 -> 1397`) | **`623.77`** (`4.688`) | `621.02` (`4.626`) | `620.09` (`4.760`) | `620.72` (`4.752`) | `-0.49%` |
| `uncap_prose` (`canonical`, `low_acc_prose`, `47 -> 1276`) | `393.91` (`2.593`) | **`394.66`** (`2.565`) | `391.28` (`2.567`) | `390.03` (`2.497`) | `-0.98%` |
| `uncap_code_refactor` (`canonical`, `history_rich`, `502 -> 853`) | `624.66` (`4.860`) | `635.25` (`4.874`) | **`668.94`** (`5.649`) | `650.80` (`5.365`) | **`+4.18%`** |
| `uncap_sparse_math_12k` (`canonical`, `sparse_long`, `12631 -> 334`) | `758.54` (`6.816`) | `761.75` (`6.887`) | `794.28` (`8.146`) | **`823.65` (`9.027`)** | **`+8.58%`** |
| `uncap_sparse_code_16k` (`canonical`, `sparse_long`, `16696 -> 3671`) | `627.98` (`5.309`) | `637.26` (`5.363`) | `649.43` (`5.718`) | **`650.52` (`5.745`)** | **`+3.59%`** |
| `heldout_prose_acoustics` (`heldout`, `low_acc_prose`, `63 -> 664`) | `348.52` (`2.177`) | **`350.24`** (`2.166`) | `342.31` (`2.177`) | `347.99` (`2.128`) | `-0.15%` |
| `heldout_prose_maritime` (`heldout`, `low_acc_prose`, `58 -> 1662`) | `317.45` (`2.037`) | `318.98` (`2.016`) | `316.58` (`2.007`) | **`321.59` (`1.974`)** | **`+1.30%`** |
| `heldout_math_mod8` (`heldout`, `short_dense`, `57 -> 1838`) | `640.44` (`4.862`) | `643.13` (`4.812`) | **`656.67`** (`5.106`) | `652.42` (`5.049`) | **`+1.87%`** |
| `heldout_code_kahn` (`heldout`, `short_dense`, `67 -> 1231`) | `615.62` (`4.681`) | `626.24` (`4.716`) | `647.04` (`5.151`) | **`654.10` (`5.129`)** | **`+6.25%`** |
| `heldout_refactor_lease` (`heldout`, `history_rich`, `388 -> 758`) | `631.28` (`4.954`) | `646.51` (`4.987`) | **`687.00`** (`5.831`) | `668.67` (`5.615`) | **`+5.92%`** |
| `heldout_sparse_grid_13k` (`heldout`, `sparse_long`, `14869 -> 367`) | `740.52` (`6.796`) | `718.99` (`6.554`) | `778.39` (`8.156`) | **`796.52` (`8.341`)** | **`+7.56%`** |

**Tradeoff Summary**:
- `s8c_win_b16_stock_cal` delivers its largest gains on **long-context sparse retrieval/coding (`+3.6%` to `+8.6%`, `650.52–823.65 tok/s` pooled two-pass)**, **class refactoring (`+4.2%` to `+5.9%`, `650.80–668.67 tok/s`)**, and **held-out algorithmic coding/math (`+1.9%` to `+6.3%`, `652.42–654.10 tok/s`)**.
- On short creative prose (`uncap_prose`), calibrated truncation trims 1–2 low-probability tail slots slightly earlier than uncalibrated HybridSpec (`390.03` vs `393.91 tok/s`, `-0.98%`), which pays back `+1.30%` on longer analytical prose (`heldout_prose_maritime`, `1,662` tokens, `321.59` vs `317.45 tok/s`) for a net **`+0.31%` gain across the 3-workload prose bucket**.
- Compared to `s7_win_b16_train_ad`, `s8c_win_b16_stock_cal` trades ~`2.7%` on the two short class-refactor workloads (`659.09` vs `677.32`) in exchange for `+1.0%` faster prose (`348.09` vs `344.66`), `+0.72%` faster out-of-sample held-out performance (`487.65` vs `484.17`), `+0.54%` faster sparse long-context (`671.60` vs `667.99`), `-12 MiB` lower warm VRAM, and **zero dependency on private distilled drafter weights**.

---

## 2. Native Windows Contract, L0, and Near-131K Capacity Gates

| Gate | Configuration / Condition | Verified Native Windows Result |
| --- | --- | --- |
| **L0 Stage 6 (`Q6_K` `248,320`-row target head & `Q5_K` PLE)** | `M in {1, 2, 4, 7, 8}` vs `M=1` reference | `bit_mismatch = 0`; target `Q6_K` `M=8` `645.1 -> 589.8 us` (`-55.3 us`) |
| **L0 Stage 7 (`M=9..16` INT8 MMA & `65K` drafter shortlist)** | `M = 9..16` linear + `65,536`-row drafter `Q6_K` top-1 | `bit_mismatch = 0`, `id_mismatch = 0`; 5L `M=16` `585.5 -> 214.0 us` (`-371.5 us`) |
| **1A: Cold First-Boot vs. Warmed Graph** | `prompt = 2,050 > 2,048` sparse QSA boundary | Cold `519.35 tok/s` (`tau=5.773`), Warm `604.80 tok/s` (`+108 MiB`), `0` token-ID diff, sealed W1 SHA exact |
| **1B: Parked Prefix Restore (`A -> B -> A + suffix`)** | `--kv-host-budget 2gb`, unequal `A` and `B` | `reuse = "parked"`, `reused = 1,966`, `prefilled = 0`, `645.19 tok/s`, **`0` token-ID diff vs. Round 12** |
| **1C: Stochastic + Penalty & Loop Effort** | `T=0.7, top_p=0.95, top_k=20, presence_penalty=0.2`; `effort="high"` | Stochastic `489.73 tok/s` (`tau=3.958`); Loop high-effort `725.79 tok/s` |
| **1D: Near-131K Context Capacity (`95.6%`)** | **`124,892` prompt + `385` uncapped gen = `125,277 / 131,072`** | Prefill `8.02 s` (**`15,566 tok/s`**), steady decode **`722.55 tok/s` (`tau=7.569`)**, post-request sampled VRAM **`23,129 MiB`**, expected-answer check (`1215`) passed |
| **Post-Cutover Live `:8080` Verification** | Scheduled Task live `lysios-131072-fp8-r13` | `exe_sha = 34059ee4...`; single-run 12K sparse wide-speculation canary **`848.95 tok/s` (`tau = 9.278 > 8.0`, `36` rounds)** (separate from the `823.65 tok/s` pooled two-pass ABBA rate); sealed W1 SHA exact; `/v1/stats.queue` idle |

---

## 3. Rejected Paths, Negative Results, and Physical Ceiling Audit

Publishing negative results prevents wasted re-exploration on single-GPU hybrid GDN/MoE deployments:

| Tested Hypothesis / Path | Measured Outcome | Root Cause & Verdict |
| --- | --- | --- |
| **Fixed unadaptive `M = 16` (`force_max_draft=15`, history bypass off)** | **`482.35 tok/s` (`10.556 ms/round`)** vs `578.52 tok/s` (`8.011 ms/round`) on Stage 7B adaptive trained arm (`-16.6%`) | Forcing full width across low/moderate-acceptance segments activates substantially more unique MoE experts for rejected tail tokens (also seen separately in the Stage 8A clean width microbenchmark curve, where isolated short-context round cost climbs from `5.91 ms` at $k=1$ and `7.46 ms` at $k=5$ to `14.41 ms` at $k=15$). **Rejected.** |
| **Unbucketed dense `M = 1..16` CUDA-graph capture on 24 GB WDDM** | `1.8–2.4×` fixed-prompt prefill & decode slowdown | Capturing all 16 short + 16 sparse target graphs alongside 131K FP8 KV (`1.34 GB`) and recurrent-depth pass slots crosses the ~23.5 GiB WDDM resident ceiling into silent PCIe paging. Solved by `SEPPIA_SPARSE_WIDTHS=1` (`+96 MiB`). **Rejected dense capture.** |
| **Stage 6 2-stream LM-head chunk overlap (`stream_aux`)** | **`-8.3 us` to `-12.3 us` net regression** in L0 | Qwen4's `248,320`-row `Q6_K` target LM-head GEMV is already GDDR6X-bandwidth saturated; concurrent auxiliary-stream memory reads contend for DRAM pages and add event-sync overhead. **Rejected.** |
| **Stage 8B `exp6` always-wide `B = 16` + `rho_floor = 0.48` reserve** | `529.93 tok/s` vs `533.68 tok/s` Stage 7 on WSL (`-0.70%`) | The always-wide arm added about `41 us/round` of draft time across the 12 workloads (`858.2` vs `817.3 us`). Stage 8C used burst gating (`ADAPTIVE_B16=3`) and removed the reserve (`rho_floor = 0`). **Rejected `exp6`.** |
| **Fused greedy LM-head argmax (`SEPPIA_FUSED_GREEDY_HEAD=1`)** | Neutral (`< 0.1%` round delta, ~`15–20 us` saved on `7.3 ms` round) | Device argmax over `248,320` BF16 target logits is `< 0.3%` of a `7.3 ms` MoE verify round and must still bypass whenever `T > 0` or repetition penalties are active. Kept optional, **not enabled in production profile**. |
| **Reaching `1,000+ tok/s` via kernel micro-tuning alone at current $\tau \approx 4.0$** | Bounded by RTX 4090 `1,008 GB/s` GDDR6X DRAM physical ceiling | At `UD-IQ4_XS` (`~0.56 B/param`) + dense + `248,320`-row `Q6_K` target head + recurrent state traffic, an average verify round (`U ~ 22–28` unique active experts/layer across 40 MoE layers) reads `~5.5–6.2 GB` of weights (`~6.2–7.3 ms` at `82–88%` effective GDDR6X bandwidth). At `7.3 ms/round`, `1,000 tok/s` algebraically requires **mean $\tau > 7.3$ accepted tokens/round** across all workloads (which Round 13 exceeds on structured sparse retrieval at `tau = 7.57–9.28` -> `723–849 tok/s`, whereas open-ended prose has drafter $\tau \approx 2.0–2.5$). Further `2×` all-workload gains require higher-$\tau$ multi-step/distilled drafting rather than verifier GEMV micro-tuning. |

### Earlier-Round Rejected Paths (Rounds 10–12)

| Tested Hypothesis / Path | Measured Outcome | Root Cause & Verdict |
| --- | --- | --- |
| **Always-on `DRY = 0.8` anti-repetition penalty** | Corrupted Python syntax and bloated healthy traces to `~20K` tokens | Penalizing n-grams globally harms valid syntactic repetition in code and structured output; replaced by `<think>`-scoped reactive 4,096-token `ThinkingLoopGuard` (`SEPPIA_DEFAULT_LOOP_BREAK=1`). **Rejected.** |
| **Stock `--drafter hybrid` (suffix index + DFlash2)** | `-1.3%` mixed (`494.9 → 488.3`), `-7.3%` thinking (`660.1 → 611.7 tok/s` in R10); slower than pure `dflash2` across R11 | Per-round suffix-index maintenance added CPU overhead without matching `T > 0` gains; replaced by zero-allocation `PosRing` (`SEPPIA_HIST_BYPASS=1`) in Round 13. **Rejected.** |
| **Intermediate recurrent depth `loop_depth = 2` (`56L`) on `mlx_t3`** | `228 tok/s` vs. `346 tok/s` at `depth = 3` (`72L`) in R11 | `mlx_t3` weights were trained for 3 passes; 2 passes reduced DFlash2 acceptance and ran slower than full `72L`. Production uses `depth = 1` (`40L`) or `depth = 3` (`72L`). **Rejected `depth = 2`.** |
| **Single-draft in-place `OracleFuzz` patching** | `0/4` in-place fixes despite `4/4` bug-detection precision in R11 | Sunk-cost anchoring to the initial buggy algorithm prevented structural fixes; replaced by clean independent candidates + targeted `CE_fix` + `Arbiter` (`8/12` in R12). **Rejected.** |
| **Unconditional 3-sample `orthogonal-consensus` as default** | Tied `focused-loopbreak` at `27/30` (`90.0%`) while costing `3.23×` wall time (`2,786.3 s` vs. `863.1 s`) | Burning 3× tokens on unanimous easy items wasted latency; replaced by 2-sample agreement early-exit + `72L` escalation only on disagreements (`TIR × RSA`, `28/30`). **Rejected as default.** |

### Parallel Lab R&D Falsifications & Open Leads (Not Deployed in Round 13)

- **`B12/N16` Causal Drafter Planner Study**: Evaluated **61** non-baseline tree-ranking policies (transition temperature, unary/transition blend, depth prior, two-step subtree value, confidence-gated backbone, fitted coverage discount) under leave-one-workload-out validation on `5` certified workloads (`990` tokens). Zero candidates beat the `B12/N16` engine baseline (`245` rounds / `4.041` tokens/round), and `56/61` regressed on at least one workload—confirming that same-lattice re-ranking cannot recover missing top-16 first-slot candidates on prose (`16/20` misses). **Not promoted.**
- **`SEPPIA_GDN_L2_PERSIST_MB={32, 48, 60}` L2 Pinning**: Pinning GDN state in the RTX 4090's `72 MiB` L2 cache regressed round latency by `+0.12` to `+1.03 ms/round` by starving KV and activation working sets. **Rejected.**
- **2-Branch `M = 8` Tree Verification**: Hard-caps max emitted tokens per round at `5`, hurting high-$\tau$ math/code (`tau > 6`) while offering at most `~+0.17` $\tau$ on prose at high GDN/QSA/commit complexity. **Deprioritized.**
- **`draft = int4` Drafter Quantization**: Dropped `~0.2–0.3` $\tau$ relative to `draft = int8`. **Rejected.**
- **Open Lossless / Distillation Leads (Outside Deployed Round 13)**: Separate lab branches verified SM89 `L2::evict_first` PTX emission (`-0.22 ms/round` in lab), identified that live `60 MiB` FP32 GDN state loads/stores still emit `.cs` evict-first hints (`~0.10–0.13 ms/round` unverified headroom), and measured `+8.3%` sampled `T=1, top_k=20` lab gains from full-vocab soft-KL DFlash2 distillation (`kd_temp=1.0`, `KL=0.85` on real non-templated prompts)—whereas deployed Round 13 (`lysios-131072-fp8-r13`) deliberately uses 100% unmodified public DFlash2 weights.

---

## 4. Disclosed Limitations

1. **Workload Sample Size & Hardware Scope**: The native release evaluation covers 12 uncapped tasks (`6` canonical + `6` held-out, `96` total runs, `30,494` generated tokens/arm) on a single 24 GB RTX 4090. While pass-to-pass repeatability (`0.02%–0.26%`) and 24-stratum paired bootstrap CIs (`[+1.19%, +3.07%]`) cleanly resolve 1–2% engine deltas on this suite, absolute `tok/s` varies strongly with workload acceptance ($\tau \in [1.97, 9.28]$).
2. **Deterministic Parity & Quality Scope**: At `temperature = 0`, deterministic comparison to the base configuration was established via **matched sealed Width-1 greedy integer token IDs (`0` diff across all 24 runs of the winning arm / 96 runs total)**; AST/compile and expected-answer checks served strictly as zero-execution smoke tests rather than broad behavioral benchmark claims across all sampling modes. Near-limit (`125,277 / 131,072`) VRAM (`23,129 MiB`) reflects a discrete post-request `nvidia-smi` sample rather than a continuous WDDM residency trace.
3. **Windows `seppia.exe` Offline SASS Inspection**: On Windows MSVC + `nvcc 12.8` builds, `cuobjdump` on the final linked `seppia.exe` reports no embedded fatbin section in the top-level PE check, so zero-spill (`0 B` stack frame) verification for the wide CUDA specializations rests on the identical-source WSL `sm_89` ELF (`cuobjdump --dump-resource-usage` `spill_violations = 0`) paired with native Windows L0 exactness/latency passes (`test_stage6_lmhead_overlap.exe` and `test_stage7_m16_exact.exe`).
4. **Upstream Seppia Source Redistribution**: Because historical Seppia commit `2148a15002255eb58bd53e8c94fce6c7acf689c2` lacks a license file in its exact tree and later commits adopted BUSL-1.1, patches containing upstream Seppia context lines are excluded from this public repository for licensing reasons. The Round 12-to-Round 13 patch digest (`SHA-256: 9dd9f6b1ec8b078c1591352164f850d1941246bd66f4c766f68e53685c2bd27d`) is recorded solely for release verification; readers with licensed Seppia access can re-implement the changes from [`IMPLEMENTATION.md`](IMPLEMENTATION.md).
