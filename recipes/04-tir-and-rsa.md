# Recipe 04 — Tool-Integrated Reasoning (TIR) & Adaptive Depth-Diverse RSA

## Problem

Pure-text chain-of-thought on competition math and quantitative science wastes tens of thousands of tokens on error-prone mental arithmetic. Conversely, naive `Best-of-N` burns `N×` compute even on easy problems and still fails 3-way splits where majority vote has no winner.

## Mechanism ([`../workflows/qwen4_cookbook/tir_rsa.py`](../workflows/qwen4_cookbook/tir_rsa.py))

### Level 1 — Fast Sandboxed Python TIR (`solve_with_tir_python`)
- Exposes a single `run_python` stdlib REPL tool (`python3 -I`, isolated temp directory, `8 s` timeout, up to 8 tool turns + final answer turn).
- **Measured Round 11 impact** (unseen 30-item slice: 15 AIME 2026 Contest 1 + 15 GPQA-Diamond, uncapped): cut total wall time **`2.83×`** (`1,178.7 s → 416.8 s`) and total tokens **`2.95×`** (`502,016 → 169,954`), solving AIME #15 which every pure-text arm missed.

### Level 2 — Adaptive Depth-Diverse `TIR × RSA` (`solve_with_rsa_tir`)
1. **Stage 1 (Fast 2-Sample Consensus)**: Run 2 independent `40L` (`reasoning_effort="high"`, `loop_depth=1`) TIR traces (`T=0.6`, `T=0.75`). If both extract the exact same answer, **exit immediately** (`23/30` items finished in `2.7–43.6 s` in Round 12).
2. **Stage 2 (Escalation on Disagreement Only)**:
   - Run a 3rd TIR trace at **`72L`** (`loop_depth=3`).
   - Feed all 3 attempts' reasoning summaries and key Python checks into a **`72L` RSA Referee** (also equipped with `run_python`) tasked with auditing derivations for misread conditions or bugs and running an independent decisive check.

## Measured Rounds 11–12 Slice Results

> **Scope note:** These results are from **unseen Rounds 11–12 development slices** (`n=15` AIME 2026 Contest 1 + `n=15` GPQA-Diamond = `30` items, uncapped; `±8–15 pp` finite-sample variance), separate from the full Round 13 public benchmark suites (`HumanEval`, `MBPP`, `MATH-500`) documented in [`../PUBLIC_BENCHMARKS.md`](../PUBLIC_BENCHMARKS.md).

- **AIME 2026 Contest 1 (`n=15`)**: **`15/15 (100.0%)`** (`72L + TIR` went `5/5` on escalated AIME disagreements).
- **Combined AIME + GPQA-Diamond (`n=30`)**: **`28/30 (93.3%)`** vs. 3-sample Majority Vote `27/30 (90.0%)` and Round 10 baseline `26/30 (86.7%)`.
- **3-way tie resolution**: On a `[B / C / A]` GPQA split where Majority Vote had no winner, the `72L` RSA Referee audited all three traces and resolved `C`.

## Usage

```sh
python workflows/examples/demo_rsa_math.py --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
```

- **Use `solve_with_tir_python`** whenever speed matters and exact computation helps (math, finance, engineering, data analysis).
- **Use `solve_with_rsa_tir`** on high-stakes quantitative or diagnostic problems with an extractable verdict where escalating disagreements avoids silent errors.
