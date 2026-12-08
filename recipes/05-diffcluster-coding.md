# Recipe 05 — Self-Validated Differential Clustering, `OracleFuzz` & Arbiter for Hard Coding

## Problem

On hard algorithmic problems, passing 2–3 public samples is a weak filter—subtle logic or overflow bugs routinely pass all public samples and fail hidden cases. Meanwhile, naive LLM-generated stress testers frequently crash (`rc=1`) or implement a buggy brute-force oracle, poisoning candidate selection.

## Mechanism ([`../workflows/qwen4_cookbook/diffcluster.py`](../workflows/qwen4_cookbook/diffcluster.py))

1. **Generate `72L` Candidate `K1`** (`reasoning_effort="high"`, `loop_depth=3`, up to 1 public-sample repair).
2. **Build & Strictly Self-Validate a Differential Test Suite (fast `40L high`)**:
   - Generates `gen_small()` (25 corner/small inputs), `gen_edge()` (8 boundary/large-constraint inputs), and `brute(inp)` (naive exact reference solver).
   - **Self-validation gate**: Executes `brute()` on every small public sample (`len <= 300`). Sets `oracle_verified = True` **only** if `brute()` runs cleanly and matches **100%** of tested public samples (1 auto-fix pass allowed). Any `brute()` that disagrees with a public sample is **rejected** and never used for grading.
3. **Oracle-First Early Exit**:
   - If `K1` passes `100% public + 100% self-validated brute() + 100% edge`, exit immediately.
4. **Targeted Counterexample Repair (`CE_fix`) Before Blind Resampling**:
   - If `oracle_verified = True` and `K1` fails any small input, immediately show `K1` the minimal `(input, expected, actual)` counterexample and run a targeted `72L` repair pass (`CE_fix` / `CE_fix2`).
5. **Differential Clustering & `72L` Arbiter**:
   - Escalate to `K2` / `K3` (`72L` with orthogonal algorithmic hints) if not yet oracle-verified.
   - Run all public-passing candidates on all `small + edge` inputs, cluster by exact output vector, and whenever top distinct candidates disagree on a valid input, invoke a **`72L` Differential Arbiter** given both candidates and the exact disagreeing input.

## Measured Rounds 11–12 Slice Results

> **Scope note:** Measured blind to private tests on an **unseen LiveCodeBench v6 Hard development slice (`n = 12` AtCoder Hard problems, `469` hidden tests, offline bubblewrap sandbox)** in Rounds 11–12 (`±8–15 pp` finite-sample variance). See [`../PUBLIC_BENCHMARKS.md`](../PUBLIC_BENCHMARKS.md) for the full Round 13 HumanEval (`154/164`), HumanEval+ (`147/164`), MBPP (`356/378`), and MBPP+ (`283/378`) suites.

- **Stock `40L` 1-shot baseline**: `2/12 (16.7%)`, `127/220` tests (6 runaway spirals).
- **`72L` + 4K Macro-LoopGuard (`OracleSearch-3`, Round 11)**: `7/12 (58.3%)`, `311/469` tests (`0` spirals).
- **This Recipe (`72L (high+depth3)` + Self-Validated `DiffCluster` + `CE-fix` + `Arbiter`, Round 12)**: **`8/12 (66.7%)`**, **`356/469` tests**, **`8/8 (100.0%)` blind selection efficiency**.

## Usage & Adaptation

```sh
python workflows/examples/demo_diffcluster_code.py --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
```

For general software repositories where a 20-line `brute(inp)` oracle does not exist, replace `brute()` with your existing unit/integration tests plus Hypothesis/property-based invariants while keeping the same **self-validated gate → minimal counterexample repair → differential arbitration** loop.
