# Engineering Recipes (`Lysios` Single-RTX-4090 Stack)

These five recipes break down the core engine and test-time compute innovations developed across Rounds 9–13 of the Lysios (`Qwen4-35B-A3B-OBLITERATED` `UD-IQ4_XS`) single-RTX-4090 campaign:

| Recipe | Layer | Core Mechanism |
| --- | --- | --- |
| [`01-dynamic-depth-40L-72L.md`](01-dynamic-depth-40L-72L.md) | Runtime / Architecture | Zero-reload per-request recurrent depth (`40L ↔ 72L`), `GraphKey` depth isolation, and `xhigh` template decoupling |
| [`02-macro-loop-guard.md`](02-macro-loop-guard.md) | Runtime / Guardrail | Engine-level reactive 4,096-token macro-`ThinkingLoopGuard` curing paragraph spirals without `DRY` syntax corruption |
| [`03-speculative-speed.md`](03-speculative-speed.md) | CUDA / Speculation | Zero-CUB warp-bitonic top-20 verifier (`satellitedown/qwengine` attribution), `prefp-0.25-mk1` (R10), and Round 13's `0`-ULP exact `B=16` burst-gated DFlash2 + calibrated Dinkelbach |
| [`04-tir-and-rsa.md`](04-tir-and-rsa.md) | Test-Time Compute | Sandboxed Python stdlib TIR (`solve_with_tir_python`) and Adaptive Depth-Diverse `TIR × RSA` (`solve_with_rsa_tir`) |
| [`05-diffcluster-coding.md`](05-diffcluster-coding.md) | Test-Time Compute | Self-Validated Differential Clustering, `OracleFuzz`, counterexample repair (`CE_fix`), and `72L` Arbiter (`solve_coding_diffcluster`) |

For the complete Round 13 kernel-level and deployment specification, see [`../IMPLEMENTATION.md`](../IMPLEMENTATION.md) and [`../BUILD_AND_DEPLOY.md`](../BUILD_AND_DEPLOY.md). For full public benchmarks and Rounds 10–12 unseen development slices, see [`../PUBLIC_BENCHMARKS.md`](../PUBLIC_BENCHMARKS.md) and [`../RESULTS_AND_ABLATIONS.md`](../RESULTS_AND_ABLATIONS.md).
