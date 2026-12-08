# Benchmark the local endpoint

Generate a public synthetic fixture and run it against an installed build. The short fixture covers math, code, prose, and repeated code refactoring. Add `--long` for a synthetic long-context retrieval case. These workloads are intended to verify your setup. The release ledger used a different suite.

```powershell
python .\generate_benchmark_fixture.py > cases.jsonl
python .\stream_benchmark.py cases.jsonl --endpoint http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
```

The example uses PowerShell 7. In Windows PowerShell 5.1, run the fixture command as `cmd.exe /c "python .\generate_benchmark_fixture.py > cases.jsonl"` to avoid UTF-16 redirection. The benchmark emits a JSON summary to standard output. It accepts a user-supplied UTF-8 JSONL fixture with one case per line. Keep case labels public-safe.

Run one request at a time. For a paired comparison, use the same model files, fixture, sampling options, power settings, and scoring convention for both builds. Compare warmed runs in alternating order and record the first cold request separately. Report the pooled rate as the sum of completion tokens after the first token divided by the sum of decode intervals. Record time to first token and the rate by workload.

The helper times the first and last generated-text events observed by the client, including reasoning. The server supplies token counts. Compare the reasoning and answer SHA-256 fields and token counts at temperature zero. Use a raw token ledger where supported to establish exact token-ID parity. Keep stochastic smoke tests, long-context checks, and restored-prefix checks in the release validation record.
