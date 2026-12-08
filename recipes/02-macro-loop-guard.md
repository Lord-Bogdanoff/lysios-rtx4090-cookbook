# Recipe 02 — Engine-Level Reactive 4,096-Token Macro-`ThinkingLoopGuard`

## Problem

Long-CoT reasoning models—especially with recurrent depth enabled—occasionally fall into **paragraph-scale repetition spirals**, repeating `600–3,000`-token derivation blocks verbatim until hitting the 131K context limit:

- Always-on `DRY` repetition penalties (`DRY = 0.8` tested in Round 11) corrupt valid Python syntax and bloat healthy traces.
- Short-window loop detectors (`256–512` tokens) completely miss macro-paragraph cycles (for example, `arc193_a` hit `71.73%` 8-gram repetition under a 512-token detector).

## Mechanism

1. **Strictly Scoped & Reactive**:
   - Tracks tokens **only inside `<think>...</think>`** and stays completely inert outside thinking blocks and after `</think>`—zero speed tax and zero syntax corruption on code or JSON outputs.
2. **8,192-Token Ring / 4,096-Token Lookback Window**:
   - Maintains an `8,192`-token circular thinking history (evicting `2,048` tokens on wrap).
   - Evaluates both short exact periodic cycles (`L = 8..512`) and macro 8-gram overlap across the preceding `4,096` tokens (`>= 0.25` hard trigger, `>= 0.12` soft warning).
3. **Clean Exit**:
   - On hard loop detection, cleanly closes `<think>` with `</think>` so the model immediately emits its best-so-far final answer rather than burning 100K+ tokens into a context timeout.

## Configuration

```powershell
$env:SEPPIA_DEFAULT_LOOP_BREAK = "1"
```

Can also be overridden per request via `"loop_break": true | false`. For OpenAI-compatible servers that lack an in-engine loop guard, [`../workflows/qwen4_cookbook/client.py`](../workflows/qwen4_cookbook/client.py) provides a client-side streaming fallback (`chat_stream_uncapped(..., client_loop_break=True)`).

## Measured Impact (Rounds 11 Development Slices)

- **Unseen LiveCodeBench v6 Hard development slice (`n = 12`, AtCoder Hard)**:
  - Runaway spirals / timeouts dropped from **`6/12 (50%)` to `0/12 (0%)`**.
  - Macro-paragraph repetition (`rep8`) collapsed on `abc389_e` (`43.47% → 1.42%`), `abc393_e` (`84.12% → 1.19%`), and `arc193_a` (`71.73% → 1.88%`).
- **Uncapped AIME 2026 + GPQA-Diamond slice (`n = 30`, Round 11 `high` arm)**: mean `rep8` stayed at **`0.60%`**.

*(Note: LiveCodeBench v6 Hard `n=12` and AIME/GPQA `n=30` are Rounds 11–12 unseen development slices rather than full Round 13 leaderboard suites; see [`../RESULTS_AND_ABLATIONS.md`](../RESULTS_AND_ABLATIONS.md) and [`../PUBLIC_BENCHMARKS.md`](../PUBLIC_BENCHMARKS.md).)*
