import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


EXPECTED_TASKS = 378
DATASET = Path("/fixture/MbppPlus-v0.2.0.jsonl")
DATASET_SHA256 = "b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad"
MAX_SAMPLE_BYTES = 16 * 1024 * 1024


def check_isolation():
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise SystemExit("The scorer must run as the unprivileged namespace user.")
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise SystemExit("Unexpected network interface inside the scoring namespace.")
    for path in ("/mnt", "/root", "/home", "/run", "/init", "/dev/dxg", "/usr/lib/wsl"):
        if Path(path).exists():
            raise SystemExit(f"Unexpected path inside the sandbox: {path}")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if int(status["CapEff"], 16) or int(status["CapBnd"], 16):
        raise SystemExit("Unexpected Linux capabilities inside the scoring namespace.")


def read_samples(expected_ids):
    content = sys.stdin.buffer.read(MAX_SAMPLE_BYTES + 1)
    if len(content) > MAX_SAMPLE_BYTES:
        raise SystemExit("Samples exceed the 16 MiB input limit.")
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    sample_ids = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) not in ({"task_id", "solution"}, {"task_id", "completion"}):
            raise SystemExit("Each row must contain task_id and exactly one solution or completion string.")
        task_id = row["task_id"]
        code = row.get("solution", row.get("completion"))
        if not isinstance(task_id, str) or not isinstance(code, str) or task_id in sample_ids:
            raise SystemExit("Each task ID must be unique and its sample must be a string.")
        sample_ids.add(task_id)
    if sample_ids != expected_ids:
        raise SystemExit("Expected one sample for each of the 378 official MBPP+ task IDs.")
    return content, rows


def sanitize_samples(rows, problems):
    from evalplus.sanitize import sanitize

    clean = []
    for row in rows:
        task_id = row["task_id"]
        problem = problems[task_id]
        if "solution" in row:
            code = row["solution"]
        else:
            completion = row["completion"]
            code = problem["prompt"] + completion if completion.strip() else ""
        solution = sanitize(code, entrypoint=problem["entry_point"]) if code.strip() else ""
        clean.append(json.dumps({"task_id": task_id, "solution": solution}))
    return ("\n".join(clean) + "\n").encode()


def main():
    check_isolation()
    if importlib.metadata.version("evalplus") != "0.3.1":
        raise SystemExit("The official EvalPlus 0.3.1 package is required.")
    fixture = DATASET.read_bytes()
    dataset_sha256 = hashlib.sha256(fixture).hexdigest()
    if dataset_sha256 != DATASET_SHA256:
        raise SystemExit("MBPP+ fixture hash mismatch.")
    problems = {row["task_id"]: row for row in (json.loads(line) for line in fixture.splitlines())}
    if len(problems) != EXPECTED_TASKS:
        raise SystemExit("Unexpected MBPP+ fixture task count.")
    samples, rows = read_samples(problems.keys())
    os.umask(0o077)
    Path("/tmp/home").mkdir()
    samples_path = Path("/tmp/samples.jsonl")
    clean_samples = sanitize_samples(rows, problems)
    samples_path.write_bytes(clean_samples)
    subprocess.run(
        [sys.executable, "-P", "-m", "evalplus.evaluate", "--dataset", "mbpp", "--samples", str(samples_path), "--parallel", "1"],
        stdin=subprocess.DEVNULL,
        stdout=sys.stderr,
        check=True,
    )
    results = json.loads(Path("/tmp/samples_eval_results.json").read_text())
    if results["hash"] != hashlib.md5(fixture).hexdigest() or results["eval"].keys() != problems.keys():
        raise SystemExit("The official scorer returned an unexpected dataset or result set.")
    statuses = {}
    for task_id, entries in sorted(results["eval"].items()):
        if len(entries) != 1 or entries[0]["task_id"] != task_id:
            raise SystemExit("Unexpected sample multiplicity in official results.")
        base = entries[0]["base_status"]
        plus = entries[0]["plus_status"]
        if base not in {"pass", "fail", "timeout"} or plus not in {"pass", "fail", "timeout"}:
            raise SystemExit("Unexpected status from the official grader.")
        statuses[task_id] = {"base": base, "plus": plus}

    n = len(statuses)
    base_correct = sum(row["base"] == "pass" for row in statuses.values())
    plus_correct = sum(row["base"] == row["plus"] == "pass" for row in statuses.values())
    print(json.dumps({
        "evalplus": "0.3.1",
        "dataset": "MbppPlus-v0.2.0",
        "dataset_sha256": dataset_sha256,
        "samples_sha256": hashlib.sha256(samples).hexdigest(),
        "sanitized_samples_sha256": hashlib.sha256(clean_samples).hexdigest(),
        "python": sys.version.split()[0],
        "sandbox": {"uid": os.getuid(), "gid": os.getgid(), "network_interfaces": ["lo"], "gpu_devices": False},
        "n": n,
        "mbpp_passed": base_correct,
        "mbpp_pass_at_1": base_correct / n,
        "mbpp_plus_passed": plus_correct,
        "mbpp_plus_pass_at_1": plus_correct / n,
        "statuses": statuses,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
