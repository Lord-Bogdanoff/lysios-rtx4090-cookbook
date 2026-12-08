# Isolated MBPP+ scoring

This wrapper runs EvalPlus 0.3.1 on the full MBPP+ v0.2.0 release. It accepts one Python answer per official task ID, sanitizes the answer with EvalPlus, and uses the official MBPP evaluator for both suites. The result records per-task statuses, pass@1 for each suite, and hashes of the dataset and samples.

The scoring environment uses Linux x86-64, CPython 3.12 and bubblewrap 0.9.0. The namespace exposes read-only runtime paths and the pinned fixture, private scratch and shared memory, and its own loopback interface. It clears the environment and runs a single CPU worker. The official evaluator computes a reference-output cache in the private scratch filesystem, which has a 2 GiB ceiling and a 1.5 GiB per-file limit. The worker shares the scoring namespace with the official grader and public fixture. See [runtime versions and executable hashes](../verified-runtime.txt).

## Stage the runtime and fixture

From this directory, use an existing CPython 3.12, `uv`, and bubblewrap installation. Stage the public dependencies before launching the offline runner.

```sh
uv pip install --no-config --cache-dir .uv-cache --target runtime \
  --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --require-hashes --exclude-newer 2025-01-01 -r ../requirements.lock

curl --fail --location \
  https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz \
  --output MbppPlus.jsonl.gz
printf '%s\n' 'af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63  MbppPlus.jsonl.gz' | sha256sum -c -
gzip -dc MbppPlus.jsonl.gz > MbppPlus-v0.2.0.jsonl
printf '%s\n' 'b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad  MbppPlus-v0.2.0.jsonl' | sha256sum -c -

export EVALPLUS_BWRAP=/usr/bin/bwrap
sha256sum /usr/bin/python3.12 "$EVALPLUS_BWRAP" > runtime-host.sha256
```

`EVALPLUS_RUNTIME` can point to an existing dependency tree installed from the same lock. The wrapper mounts it read-only. The host must support user namespaces and private tmpfs mounts.

## Score 378 answers

Use one UTF-8 JSONL row per task. Pass through the official sparse `Mbpp/` IDs. Use `solution` for the complete Python answer, including any Markdown fences, and an empty string for a missing answer. Keep the problem statement and public example assertion when preparing generation prompts.

```sh
./run-score.sh < solutions.jsonl > score.json 2> evaluator.log
```

Inside the sandbox the wrapper runs `python -m evalplus.evaluate --dataset mbpp --samples /tmp/samples.jsonl --parallel 1`. `mbpp_pass_at_1` counts base-test passes. `mbpp_plus_pass_at_1` counts answers that passed both base and extended tests. The denominator is 378 in both cases.

On the verified environment, a controlled run with one fenced reference answer and 377 empty answers finished in 52 seconds. Exactly one answer passed each suite.

[Official release](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0) · [Official dataset loader](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/data/mbpp.py) · [Official evaluator](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/evaluate.py)
