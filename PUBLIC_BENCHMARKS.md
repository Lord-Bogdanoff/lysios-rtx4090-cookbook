# Public benchmark results for Lysios (`lysios-131072-fp8-r13`)

Measured on the deployed `lysios-131072-fp8-r13` profile on December 8, 2026, with one 24 GB RTX 4090 on native Windows. The service used the pinned Lysios `UD-IQ4_XS` weights, FP8 KV at 131,072 context, the stock DFlash2 drafter with adaptive `B=16`, and the production loop adapter. The listener executable SHA-256 was `34059ee451ef137d1bee191b365085d646cb7925090e48b91edcbf467a8fd8aa`. [Model and runtime provenance](PROVENANCE.md)

| Full public benchmark | Score | Mean decode tok/s | Mean end-to-end tok/s | Pooled decode tok/s | Median TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval, base tests | **154/164 (93.90%)** | 748.1 | 662.1 | 654.0 | 59 ms |
| HumanEval+, base and extended tests | **147/164 (89.63%)** | 748.1 | 662.1 | 654.0 | 59 ms |
| MBPP base tests on the EvalPlus tasks | **356/378 (94.18%)** | 649.0 | 597.2 | 577.7 | 54 ms |
| MBPP+, base and extended tests | **283/378 (74.87%)** | 649.0 | 597.2 | 577.7 | 54 ms |
| MATH-500, final-answer accuracy | **484/500 (96.80%)** | 711.5 | 665.5 | 640.5 | 51 ms |

HumanEval and HumanEval+ share 164 generations. MBPP base and MBPP+ share the same 378 tasks in the EvalPlus release. All coding generations stopped naturally. On MATH-500, 499 requests stopped naturally and one reached the token cap. The score counts 10 incorrect answers, three missing terminal answers, two unparseable terminal answers, and the capped response as incorrect. All three suites completed with zero transport failures or retries.

[Capability graphic](assets/qwen4-35b-a3b-rtx-4090.png) · [Task completion benchmarks](TASK_COMPLETION.md)

## What the numbers measure

- Each problem received one scored zero-shot greedy completion through the native loopback API at concurrency 1. Requests used temperature 0, seed 17, top-p 0.95, top-k 20, a 16,384-token completion budget, and the release's default thinking behavior. The runner waited for an idle queue between requests and allowed one retry for a transport failure. Pilot requests warmed the server and verified output format before the scored runs.
- **Mean decode tok/s** averages each request's tokens after the first divided by its first-to-last token interval. **Mean end-to-end tok/s** averages each request's total generated tokens divided by its request-start-to-last-token interval, including time to first token. Both count reasoning tokens. **Pooled decode tok/s** divides the sum of post-first tokens by the sum of decode intervals and gives longer runs more weight. The client times streamed events and reads token counts from server usage. [NVIDIA per-user throughput metrics](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference) · [Artificial Analysis output speed methodology](https://artificialanalysis.ai/methodology)
- HumanEval used complete-function chat prompts with the canonical problem stubs from HumanEval+ v0.1.10. Official EvalPlus 0.3.1 sanitized the completions and ran the base and extended test suites in an offline Linux namespace. A HumanEval+ pass requires both test suites. This run uses a local prompt wrapper and completion budget. [Dataset release](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [Official EvalPlus scorer](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/evaluate.py)
- MBPP used all 378 tasks in MBPP+ v0.2.0, retaining the public example in each official prompt. EvalPlus 0.3.1 scored both the original tests for those tasks and the extended tests. The generation wrapper asked for complete Python functions. [MBPP+ release](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0) · [Isolated scoring instructions](public-benchmark/recognized/evalplus/mbpp/README.md)
- MATH-500 used the full HuggingFaceH4 test split at revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` and asked for a boxed answer. Math-Verify 0.9.0 compared the extracted terminal boxed answer or explicitly marked terminal result with the reference. Grading used the final answer stream. Transport failures, missing or empty answers, and length-limited responses stay in the denominator. [Pinned MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) · [Math-Verify 0.9.0](https://pypi.org/project/math-verify/0.9.0/)

The benchmark ledgers carry per-case status and timing. During part of MATH-500, one low-priority CPU worker graded the separate HumanEval suite. The GPU accepted one benchmark request at a time. [HumanEval ledger](ledgers/public_humaneval.json) · [MBPP ledger](ledgers/public_mbpp.json) · [MATH-500 ledger](ledgers/public_math500.json)

## Reproduce the run

Download and decompress the [official HumanEval+ file](https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz) as `HumanEvalPlus-v0.1.10.jsonl` and the [official MBPP+ file](https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz) as `MbppPlus-v0.2.0.jsonl`. Save the [pinned MATH-500 test file](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl) as `math-500.jsonl`. The preparation tools verify the dataset hashes and write prompt-only generation inputs.

From the cookbook root, use the native Windows host with the released profile serving on port 8080.

```powershell
python .\public-benchmark\recognized\prepare_public_inputs.py HumanEvalPlus-v0.1.10.jsonl math-500.jsonl benchmark-inputs
python .\public-benchmark\recognized\prepare_mbpp_inputs.py MbppPlus-v0.2.0.jsonl benchmark-inputs\mbpp-inputs.jsonl
python .\public-benchmark\recognized\run_public_suite.py benchmark-inputs\humaneval-inputs.jsonl humaneval-results.jsonl
python .\public-benchmark\recognized\run_public_suite.py benchmark-inputs\mbpp-inputs.jsonl mbpp-results.jsonl
python .\public-benchmark\recognized\run_public_suite.py benchmark-inputs\math500-inputs.jsonl math500-results.jsonl
```

Reusing the same output filename and input suite resumes from its recorded task IDs. Verify the release binary before resuming to keep the checkpoint tied to one build. Keep the raw output files local. The metrics helper emits aggregate timing and can write one code answer per task for the official sandboxed grader.

```sh
python public-benchmark/recognized/public_suite_metrics.py humaneval-results.jsonl benchmark-inputs/humaneval-inputs.jsonl --evalplus-input answers-for-scoring.jsonl
python public-benchmark/recognized/public_suite_metrics.py mbpp-results.jsonl benchmark-inputs/mbpp-inputs.jsonl --evalplus-input mbpp-answers-for-scoring.jsonl
python public-benchmark/recognized/public_suite_metrics.py math500-results.jsonl benchmark-inputs/math500-inputs.jsonl
```

Follow the [isolated HumanEval setup](public-benchmark/recognized/evalplus/README.md) to score `answers-for-scoring.jsonl` and the [isolated MBPP setup](public-benchmark/recognized/evalplus/mbpp/README.md) to score `mbpp-answers-for-scoring.jsonl`. Use a separate Python 3.10 or later environment for Math-Verify.

```sh
python -m pip install 'math-verify[antlr4_13_2]==0.9.0' 'latex2sympy2-extended==1.11.0' 'antlr4-python3-runtime==4.13.2' 'sympy==1.14.0' 'mpmath==1.3.0'
python public-benchmark/recognized/math_verify_validation.py math-500.jsonl --responses math500-results.jsonl > math500-scored.json
```
