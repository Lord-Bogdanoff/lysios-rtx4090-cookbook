# Time to a completed task

Throughput measures how quickly tokens arrive. End-to-end task time also includes preparing the input, processing it, and producing the final answer. These comparisons measure elapsed time and report the number of correct answers alongside it.

## Stock Qwen4 versus Lysios

The stock measurement used the original Qwen4-35B-A3B checkpoint in Unsloth's `UD-IQ4_XS` quantization with native Seppia v0.5.0 and public DFlash2. The Lysios measurements used the tuned checkpoint and production runtime. Both setups used the same RTX 4090, native Windows, and a 131,072-token FP8 KV cache. The stock runs were recorded on December 5, 2026. The Lysios replays ran on December 8, 2026. [Original Qwen4 model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Stock GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Lysios provenance](PROVENANCE.md)

| Comparison | Stock time | Lysios time | Time saved | Stock correct | Lysios correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 reasoning tasks, route only supplied SQLite scripts to the helper | **72.71 s** | **44.04 s** | **39.4%** | **18/24** | **21/24** |
| 24 reasoning tasks, matched request settings | 72.71 s | 44.06 s | 39.4% | 18/24 | 17/24 |
| Same 24 tasks, SQLite-assisted workflow | 72.71 s | 61.73 s | 15.1% | 18/24 | 21/24 |
| 16 mock tool-workflow runs, both with final-answer repair | 13.64 s | 13.11 s | 3.9% | 12/16 | 11/16 |

The 24 exact-answer tasks cover math, Python, SQLite, and interpreting tool results. The matched-request arms use the same prompts and verifier, high reasoning effort, temperature 0.65, top-p 0.95, top-k 20, a 4,096-token limit, and the same per-task seeds. Among the 15 tasks both setups answered correctly, total time fell from 30.32 s to 18.19 s. The SQLite-assisted workflow uses greedy sampling, a 6,144-token limit, a revised instruction, and local execution of the supplied SQL on six questions. It retained all 18 stock successes.

The headline workflow selects the SQLite policy only when the prompt contains a complete SQLite script. Run that script in a bounded in-memory database, pass the resulting rows to the model as data, and ask for the requested answer. The other 18 prompts use the matched request settings. Routing uses the prompt before grading. The 17 tasks solved correctly by both stock and routed Lysios took 42.88 s and 24.46 s respectively. The router ran in the benchmark client.

For each arm, total time sums serial client elapsed times across every attempt, including errors and incorrect answers. It covers request handling, generation, and any timed local tool work. Timings came from separate benchmark sessions with their own client paths. Hardware and task content were held fixed. These figures compare complete setups, and stock accuracy for the public coding and math suites was outside this experiment. [Stock comparison ledger](ledgers/stock_completion.json) · [Public benchmark results](PUBLIC_BENCHMARKS.md)

## Other workflow measurements

| Workflow comparison | Baseline time | Workflow time | Speedup | Correct answers |
| --- | ---: | ---: | ---: | --- |
| Full context vs. two-hop BM25 retrieval | 92.0 s | 16.7 s | 5.51× | 12/12 in each arm |
| Text-only reasoning vs. Python-assisted reasoning | 1,178.7 s | 416.8 s | 2.83× | 26/30 in each arm |

## Long-context retrieval workflow

The benchmark used 12 deterministic synthetic tasks about policy revisions, cross-document arithmetic, and repository bug localization. Both arms used the same live RTX 4090 build, question, and quote-first instruction. The baseline sent the complete document. The retrieval arm ranked sections locally, expanded identifiers in a second hop, and sent up to 14 excerpts. The request timer included that client preparation. The run used one request at a time, temperature 0, seed `20261205`, and no explicit completion cap.

Treatment order alternated by task, with six tasks starting in each arm. Timing covers each attempt. Scoring checked final answers against fixed exact answers. Full-context prompts ranged from 79,165 to 121,623 tokens. Retrieved prompts ranged from 1,488 to 1,795 tokens. The server reported zero reused prompt tokens in all 24 runs. Median time fell from 7.47 s to 1.55 s. The measured accuracy applies to these synthetic tasks. [Task completion ledger](ledgers/task_completion.json)

The retrieval workflow runs in the client. You can reproduce the synthetic comparison on the local service from the cookbook root.

```powershell
python .\public-benchmark\recognized\run_long_context_workflow.py workflow-cases.jsonl workflow-measured.json
```

## Python-assisted reasoning workflow

This earlier comparison used the same 30 tasks from AIME 2026 and GPQA Diamond on the RTX 4090. The baseline arm used a text-only runtime (`Round 10` in the ledger). The assisted arm ran on the updated runtime (`Round 11` in the ledger) with an opt-in Python tool, and reported wall time included tool calls. The comparison changed both the runtime release and the workflow. Median case time was 5.3 s and 5.2 s, respectively. The batch gain reflects the shorter tail of difficult requests. The two arms matched in total correct answers.

## Regenerate the capability graphic

With Matplotlib installed, run this command from the cookbook root. [Chart data](ledgers/graphic_measurements.json)

```sh
python public-benchmark/recognized/render_public_benchmarks.py ledgers/graphic_measurements.json assets/qwen4-35b-a3b-rtx-4090.png
```
