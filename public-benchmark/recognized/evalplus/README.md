# Isolated HumanEval+ scoring

This wrapper runs the official EvalPlus 0.3.1 scorer against HumanEval+ v0.1.10. It accepts one raw Python answer per task, sanitizes each answer with the pinned EvalPlus sanitizer, and runs base and extra tests. The output contains both pass@1 scores, per-task statuses, and the SHA-256 digests of the raw samples, sanitized samples, and dataset.

The runner was verified on Linux x86-64 with glibc 2.39, CPython 3.12.3, and bubblewrap 0.9.0. The verified versions and executable hashes are in `verified-runtime.txt`. `requirements.lock` pins the complete Python dependency graph and release hashes. The namespace uses one CPU scoring worker and exposes an ephemeral scratch filesystem, read-only runtime paths, and a read-only dataset file. It has a private loopback interface, no inherited environment, and no GPU device.

## Stage the public dependencies

From this directory, use an existing CPython 3.12, `uv`, and bubblewrap installation. Stage the dependency tree and official dataset before launching the network-isolated scorer.

```sh
uv pip install --no-config --cache-dir .uv-cache --target runtime \
  --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --require-hashes --exclude-newer 2025-01-01 -r requirements.lock

curl --fail --location \
  https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz \
  --output HumanEvalPlus.jsonl.gz
printf '%s\n' '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101  HumanEvalPlus.jsonl.gz' | sha256sum -c -
gzip -dc HumanEvalPlus.jsonl.gz > HumanEvalPlus-v0.1.10.jsonl
printf '%s\n' '42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f  HumanEvalPlus-v0.1.10.jsonl' | sha256sum -c -

export EVALPLUS_BWRAP=/usr/bin/bwrap
sha256sum /usr/bin/python3.12 "$EVALPLUS_BWRAP" > runtime-host.sha256
```

The bubblewrap binary can be selected through `EVALPLUS_BWRAP`. Record its verified path and hash in `runtime-host.sha256` before scoring. The wrapper requires user namespaces and private tmpfs support. Some distributions restrict unprivileged user namespaces by default.

## Score all 164 tasks

Supply a JSONL file with exactly one row per official task ID. Use the complete answer as `solution`, including any Markdown fences. Preserve missing and failed generations as an empty `solution`. The wrapper hashes and sanitizes answer data inside the namespace before invoking `python -m evalplus.evaluate --dataset humaneval --samples /tmp/samples.jsonl --parallel 1`.

```sh
./run-score.sh < solutions.jsonl > score.json 2> evaluator.log
```

`humaneval_pass_at_1` counts base passes. `humaneval_plus_pass_at_1` counts completions that pass both suites. The denominator is 164 in both cases. The controlled run with one fenced reference answer and 163 empty answers passed exactly one task in each suite and finished in 32 seconds. Model code runs in the namespace shared by the official grader and the public fixtures.

[Official EvalPlus evaluator](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/evaluate.py) · [Official sanitizer](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/sanitize.py) · [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)
