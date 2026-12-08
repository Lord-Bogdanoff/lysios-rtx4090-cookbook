"""Self-Validated Differential Clustering, OracleFuzz, and Arbiter for Algorithmic Coding."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .client import DEFAULT_ENDPOINT, DEFAULT_MODEL, chat_completion, extract_python_block

SYS_SOLVE = (
    "You are an expert competitive programmer. Solve the problem using ONLY the Python 3 standard library "
    "(no numpy, scipy, or third-party packages), reading from stdin and writing to stdout. "
    "Ensure optimal asymptotic time complexity and EXACT integer arithmetic (use math.isqrt, integer "
    "binary search, or Fraction — never float pow/cbrt/sqrt on large integers). "
    "Provide your final complete runnable Python 3 code inside a single ```python ... ``` code block."
)

ALT_HINTS = [
    "",
    (
        "\n\nApproach cleanly from first principles: identify the exact mathematical invariant "
        "(DP, greedy exchange argument, binary search on the answer, graph/DSU, or number theory), "
        "check boundary cases (N=1, ties, extremal bounds), and use exact integer arithmetic."
    ),
    (
        "\n\nTry a completely fresh angle or alternative decomposition (reverse/offline processing, "
        "coordinate compression, complementary counting, meet-in-the-middle, or algebraic reformulation) "
        "and hand-verify on small cases before writing code."
    ),
]

SYS_SUITE = (
    "You are a competitive programming test engineer writing a Python 3 stdlib differential test module.\n"
    "Given a problem statement, output ONLY one ```python ... ``` block defining THREE functions:\n"
    "1. `gen_small() -> list[str]`: returns 25 diverse valid small input strings (starting with minimal "
    "corner cases: N=1, N=2, ties, all-equal, sorted, reverse-sorted, small random cases with N<=6..7).\n"
    "2. `gen_edge() -> list[str]`: returns 8 valid boundary / large-value input strings (including max "
    "numeric constraints and medium-large sizes that an optimal Python solution solves in <1s).\n"
    "3. `brute(inp: str) -> str`: a dead-simple, obviously-correct brute-force reference solver that "
    "takes an input string `inp` and returns the exact expected output string for small inputs. "
    "Must NOT read sys.stdin or print to stdout.\n"
    "Use `random.Random(42)` for determinism. Keep total runtime under 3 seconds. Stdlib only."
)

SYS_ARBITER = (
    "You are a competitive programming grandmaster auditing two candidate Python 3 solutions that both "
    "passed all public samples, yet produce DIFFERENT outputs on a valid test input. "
    "Identify the exact mathematical, algorithmic, boundary, or precision bug and output the single "
    "verified optimal Python 3 stdlib solution inside a ```python ... ``` code block."
)

_SUITE_RUNNER = r"""
import json, sys, traceback
payload = json.loads(sys.stdin.read())
sys.path.insert(0, payload["mod_dir"])
try:
    import suite_mod
except Exception:
    print(json.dumps({"ok": False, "err": "import_error: " + traceback.format_exc()[-600:]}))
    sys.exit(0)

res = {"ok": True, "err": "", "small": [], "edge": [], "oracle_tested": 0, "oracle_matched": 0, "oracle_mismatch": "", "small_expected": []}
try:
    small = [str(x) for x in suite_mod.gen_small() if isinstance(x, str) and x.strip()][:25]
    edge = [str(x) for x in suite_mod.gen_edge() if isinstance(x, str) and x.strip()][:8]
    res["small"] = small
    res["edge"] = edge
except Exception:
    print(json.dumps({"ok": False, "err": "gen_error: " + traceback.format_exc()[-600:]}))
    sys.exit(0)

def norm(s): return "\n".join(l.strip() for l in str(s).strip().splitlines())

for idx, (inp, exp) in enumerate(payload["public"], 1):
    if len(inp) > 300:
        continue
    try:
        got = suite_mod.brute(inp)
        res["oracle_tested"] += 1
        if norm(got) == norm(exp):
            res["oracle_matched"] += 1
        elif not res["oracle_mismatch"]:
            res["oracle_mismatch"] = f"Public #{idx} mismatch: expected={norm(exp)[:120]!r} brute_got={norm(got)[:120]!r}"
    except Exception:
        res["oracle_tested"] += 1
        if not res["oracle_mismatch"]:
            res["oracle_mismatch"] = f"Public #{idx} exception: " + traceback.format_exc()[-300:]

if res["oracle_tested"] > 0 and res["oracle_matched"] == res["oracle_tested"]:
    exps = []
    for s_inp in small:
        try:
            exps.append(norm(suite_mod.brute(s_inp)))
        except Exception:
            exps.append(None)
    res["small_expected"] = exps

print(json.dumps(res))
"""


def _norm(s: str) -> str:
    return "\n".join(line.strip() for line in s.strip().splitlines())


def _run_code_on_inputs(code: str, inputs: list[str], timeout_s: float = 2.5) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        prog = Path(td) / "main.py"
        prog.write_text(code, encoding="utf-8")
        for inp in inputs:
            t0 = time.perf_counter()
            try:
                p = subprocess.run(
                    [sys.executable, "-I", str(prog)],
                    input=inp.encode("utf-8"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_s,
                    cwd=td,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                out = p.stdout.decode("utf-8", "replace")
                err = p.stderr.decode("utf-8", "replace")
                if p.returncode != 0:
                    rows.append({"ok": False, "err": f"rc={p.returncode}: {err[:240]}", "out": "", "ms": ms})
                elif len(out) > 262144:
                    rows.append({"ok": False, "err": "output_limit", "out": "", "ms": ms})
                else:
                    rows.append({"ok": True, "err": "", "out": _norm(out), "ms": ms})
            except subprocess.TimeoutExpired:
                rows.append({"ok": False, "err": f"timeout>{timeout_s}s", "out": "", "ms": timeout_s * 1000.0})
    return rows


def check_public_samples(code: str, public_pairs: list[tuple[str, str]]) -> tuple[bool, str]:
    if not code.strip():
        return False, "No ```python``` code block extracted."
    runs = _run_code_on_inputs(code, [p[0] for p in public_pairs], timeout_s=4.0)
    ok_all = True
    diag = []
    for idx, ((inp, exp), r) in enumerate(zip(public_pairs, runs), 1):
        if not r["ok"]:
            ok_all = False
            diag.append(f"Sample #{idx}: ERROR ({r['err']})")
        elif r["out"] != _norm(exp):
            ok_all = False
            diag.append(
                f"Sample #{idx}: WRONG ANSWER\nInput:\n{inp[:300]}\nExpected:\n{_norm(exp)[:300]}\nGot:\n{r['out'][:300]}"
            )
        else:
            diag.append(f"Sample #{idx}: PASS ({r['ms']:.0f}ms)")
    return ok_all, "\n---\n".join(diag)


def _validate_suite(suite_code: str, public_pairs: list[tuple[str, str]]) -> dict[str, Any]:
    if not suite_code.strip():
        return {"ok": False, "err": "empty suite code"}
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "suite_mod.py").write_text(suite_code, encoding="utf-8")
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", _SUITE_RUNNER],
                input=json.dumps({"mod_dir": td, "public": public_pairs}).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=12.0,
                cwd=td,
            )
            if p.returncode != 0 or not p.stdout.strip():
                return {"ok": False, "err": f"runner rc={p.returncode}"}
            return json.loads(p.stdout.decode("utf-8"))
        except subprocess.TimeoutExpired:
            return {"ok": False, "err": "suite validation timed out"}


def _eval_candidate(code: str, suite: dict[str, Any]) -> dict[str, Any]:
    small = suite.get("small", [])
    edge = suite.get("edge", [])
    small_exp = suite.get("small_expected", [])
    oracle_verified = bool(suite.get("oracle_verified"))

    small_runs = _run_code_on_inputs(code, small, timeout_s=2.0) if small else []
    edge_runs = _run_code_on_inputs(code, edge, timeout_s=3.0) if edge else []
    edge_ok = sum(1 for r in edge_runs if r["ok"] and r["out"] != "")
    oracle_total = 0
    oracle_pass = 0
    first_ce = None

    if oracle_verified:
        for inp, exp, r in zip(small, small_exp, small_runs):
            if exp is None:
                continue
            oracle_total += 1
            if r["ok"] and r["out"] == exp:
                oracle_pass += 1
            elif first_ce is None:
                got = r["out"] if r["ok"] else f"ERROR({r['err']})"
                first_ce = (inp, exp, got)

    vec = tuple((r["ok"], r["out"]) for r in small_runs) + tuple((r["ok"], r["out"]) for r in edge_runs)
    avg_ms = sum(r["ms"] for r in small_runs + edge_runs) / max(len(small_runs) + len(edge_runs), 1)
    return {
        "small_runs": small_runs,
        "edge_runs": edge_runs,
        "edge_ok": edge_ok,
        "edge_n": len(edge),
        "oracle_pass": oracle_pass,
        "oracle_total": oracle_total,
        "oracle_all": (oracle_verified and oracle_total > 0 and oracle_pass == oracle_total),
        "first_ce": first_ce,
        "vec": vec,
        "avg_ms": round(avg_ms, 1),
    }


def solve_coding_diffcluster(
    problem_text: str,
    public_samples: list[tuple[str, str]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    deep_effort: str = "high",
    deep_loop_depth: int | None = 3,
    seed_base: int = 50000,
) -> dict[str, Any]:
    """Solve a stdin/stdout algorithmic problem using 72L candidates, a self-validated
    differential test suite + brute-force oracle, counterexample repair, and arbitration.
    """
    t0 = time.perf_counter()
    tot_tok = 0
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    k1_code = ""

    def _call(msgs, *, effort, ldepth, temp, seed):
        nonlocal tot_tok
        obj = chat_completion(
            msgs,
            endpoint=endpoint,
            model=model,
            reasoning_effort=effort,
            loop_depth=ldepth,
            temperature=temp,
            seed=seed,
        )
        tot_tok += (obj.get("usage") or {}).get("completion_tokens", 0)
        return obj["choices"][0]["message"].get("content") or ""

    def _gen_cand(k: int, temp: float):
        nonlocal k1_code
        msgs = [
            {"role": "system", "content": SYS_SOLVE},
            {"role": "user", "content": problem_text + ALT_HINTS[k]},
        ]
        raw = _call(msgs, effort=deep_effort, ldepth=deep_loop_depth, temp=temp, seed=seed_base + k * 10)
        code = extract_python_block(raw)
        if k == 0:
            k1_code = code
        pub_ok, report = check_public_samples(code, public_samples)
        label = f"K{k+1}"
        if not pub_ok:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({
                "role": "user",
                "content": (
                    f"Your code failed the public sample tests:\n{report}\n\n"
                    "Diagnose the root cause and provide the complete fixed Python 3 stdlib code "
                    "inside a single ```python ... ``` block."
                ),
            })
            raw2 = _call(msgs, effort=deep_effort, ldepth=deep_loop_depth, temp=0.3, seed=seed_base + k * 10 + 1)
            code2 = extract_python_block(raw2)
            if code2:
                code = code2
            pub_ok, _ = check_public_samples(code, public_samples)
            label = f"K{k+1}_fix"
        if code and code not in seen:
            seen.add(code)
            candidates.append({"label": label, "code": code, "pub_ok": pub_ok})

    suite: dict[str, Any] = {"ok": False, "oracle_verified": False, "small": [], "edge": []}

    def _ensure_suite():
        nonlocal suite
        if suite.get("_built"):
            return
        msgs = [{"role": "system", "content": SYS_SUITE}, {"role": "user", "content": problem_text}]
        raw = _call(msgs, effort="high", ldepth=1, temp=0.3, seed=seed_base + 500)
        val = _validate_suite(extract_python_block(raw), public_samples)
        ok1 = val.get("ok") and val.get("oracle_tested", 0) > 0 and val.get("oracle_matched") == val.get("oracle_tested")
        if not val.get("ok") or not ok1 or len(val.get("small", [])) < 8:
            err_msg = val.get("err") or val.get("oracle_mismatch") or "too few small inputs"
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({
                "role": "user",
                "content": f"Your test module failed self-validation:\n{err_msg}\nFix it cleanly inside ```python ... ```.",
            })
            raw2 = _call(msgs, effort="high", ldepth=1, temp=0.2, seed=seed_base + 501)
            val2 = _validate_suite(extract_python_block(raw2), public_samples)
            ok2 = val2.get("ok") and val2.get("oracle_tested", 0) > 0 and val2.get("oracle_matched") == val2.get("oracle_tested")
            if (ok2 and not ok1) or (val2.get("ok") and not val.get("ok")):
                val = val2
        val["oracle_verified"] = bool(
            val.get("ok")
            and val.get("oracle_tested", 0) > 0
            and val.get("oracle_matched") == val.get("oracle_tested")
            and any(x is not None for x in val.get("small_expected", []))
        )
        val["_built"] = True
        suite = val

    def _eval_pub() -> list[dict[str, Any]]:
        pcs = [c for c in candidates if c["pub_ok"]]
        if pcs:
            _ensure_suite()
            for c in pcs:
                if "eval" not in c:
                    c["eval"] = _eval_candidate(c["code"], suite)
        return pcs

    def _is_verified_pass(c: dict[str, Any]) -> bool:
        ev = c.get("eval")
        if not ev or not suite.get("oracle_verified"):
            return False
        return bool(ev["oracle_all"] and (ev["edge_n"] == 0 or ev["edge_ok"] == ev["edge_n"]))

    def _try_ce_fix(pub_cands: list[dict[str, Any]], label: str, seed: int) -> bool:
        best = max(pub_cands, key=lambda c: (c["eval"]["oracle_pass"], c["eval"]["edge_ok"]))
        ce = best["eval"]["first_ce"]
        if not ce:
            return False
        inp_ce, exp_ce, got_ce = ce
        msgs = [
            {"role": "system", "content": SYS_SOLVE},
            {"role": "user", "content": problem_text},
            {"role": "assistant", "content": f"```python\n{best['code']}\n```"},
            {
                "role": "user",
                "content": (
                    "Your solution passed public samples, but a verified brute-force oracle found a "
                    f"SMALL COUNTEREXAMPLE:\nInput:\n{inp_ce[:600]}\nExpected:\n{exp_ce[:300]}\nGot:\n{got_ce[:300]}\n\n"
                    "Fix the exact bug and output the complete corrected Python 3 stdlib code inside ```python ... ```."
                ),
            },
        ]
        raw = _call(msgs, effort=deep_effort, ldepth=deep_loop_depth, temp=0.2, seed=seed)
        code = extract_python_block(raw)
        pub_ok, _ = check_public_samples(code, public_samples)
        if pub_ok and code and code not in seen:
            seen.add(code)
            c_ce = {"label": label, "code": code, "pub_ok": True}
            c_ce["eval"] = _eval_candidate(code, suite)
            candidates.append(c_ce)
            pub_cands.append(c_ce)
            return _is_verified_pass(c_ce)
        return False

    # Stage 1: K1 + self-validated oracle early-exit / targeted counterexample repair
    _gen_cand(0, 0.0)
    pub_cands = _eval_pub()
    verified = any(_is_verified_pass(c) for c in pub_cands)

    if not verified:
        if pub_cands and suite.get("oracle_verified"):
            verified = _try_ce_fix(pub_cands, "CE_fix", seed_base + 700)
        for k, temp in ((1, 0.6), (2, 0.75)):
            if verified:
                break
            _gen_cand(k, temp)
            pub_cands = _eval_pub()
            if any(_is_verified_pass(c) for c in pub_cands):
                verified = True
                break

    # Stage 2: Second CE-fix + Differential Clustering & Arbiter
    if pub_cands:
        if suite.get("oracle_verified") and not any(c["eval"]["oracle_all"] for c in pub_cands):
            _try_ce_fix(pub_cands, "CE_fix2", seed_base + 710)

        vec_counts = Counter(c["eval"]["vec"] for c in pub_cands)
        for c in pub_cands:
            c["cluster_sz"] = vec_counts[c["eval"]["vec"]]

        eligible = (
            [c for c in pub_cands if c["eval"]["oracle_all"]]
            if (suite.get("oracle_verified") and any(c["eval"]["oracle_all"] for c in pub_cands))
            else pub_cands
        )
        distinct_vecs: dict[Any, dict[str, Any]] = {}
        for c in eligible:
            distinct_vecs.setdefault(c["eval"]["vec"], c)

        if len(distinct_vecs) >= 2 and (suite.get("small") or suite.get("edge")):
            reps = sorted(
                distinct_vecs.values(),
                key=lambda c: (c["eval"]["oracle_all"], c["eval"]["oracle_pass"], c["eval"]["edge_ok"], c["cluster_sz"], -c["eval"]["avg_ms"]),
                reverse=True,
            )
            cA, cB = reps[0], reps[1]
            all_inps = suite.get("small", []) + suite.get("edge", [])
            runsA = cA["eval"]["small_runs"] + cA["eval"]["edge_runs"]
            runsB = cB["eval"]["small_runs"] + cB["eval"]["edge_runs"]
            diff_idx = next((i for i, (a, b) in enumerate(zip(runsA, runsB)) if (a["ok"], a["out"]) != (b["ok"], b["out"])), None)
            if diff_idx is not None:
                outA = runsA[diff_idx]["out"] if runsA[diff_idx]["ok"] else f"ERROR({runsA[diff_idx]['err']})"
                outB = runsB[diff_idx]["out"] if runsB[diff_idx]["ok"] else f"ERROR({runsB[diff_idx]['err']})"
                arb_msgs = [
                    {"role": "system", "content": SYS_ARBITER},
                    {
                        "role": "user",
                        "content": (
                            f"### Problem\n{problem_text}\n\n"
                            f"### Candidate A ({cA['label']})\n```python\n{cA['code']}\n```\n\n"
                            f"### Candidate B ({cB['label']})\n```python\n{cB['code']}\n```\n\n"
                            f"### Disagreement Input\n{all_inps[diff_idx][:800]}\n"
                            f"- Candidate A output: `{outA[:300]}`\n"
                            f"- Candidate B output: `{outB[:300]}`\n\n"
                            "Output the single verified optimal Python 3 stdlib solution inside ```python ... ```."
                        ),
                    },
                ]
                raw_arb = _call(arb_msgs, effort=deep_effort, ldepth=deep_loop_depth, temp=0.0, seed=seed_base + 800)
                code_arb = extract_python_block(raw_arb)
                pub_arb, _ = check_public_samples(code_arb, public_samples)
                if pub_arb and code_arb:
                    c_arb = {"label": "Arbiter", "code": code_arb, "pub_ok": True}
                    c_arb["eval"] = _eval_candidate(code_arb, suite)
                    candidates.append(c_arb)
                    pub_cands.append(c_arb)
                    vec_counts = Counter(c["eval"]["vec"] for c in pub_cands)
                    for c in pub_cands:
                        c["cluster_sz"] = vec_counts[c["eval"]["vec"]]

        winner = max(
            pub_cands,
            key=lambda c: (
                1 if c["eval"]["oracle_all"] else 0,
                c["eval"]["oracle_pass"] if suite.get("oracle_verified") else 0,
                1 if (c["eval"]["edge_n"] > 0 and c["eval"]["edge_ok"] == c["eval"]["edge_n"]) else 0,
                c["eval"]["edge_ok"],
                c["cluster_sz"],
                1 if c["label"] == "Arbiter" else 0,
                -c["eval"]["avg_ms"],
            ),
        )
        pick_label = winner["label"]
    else:
        winner = {"label": "fallback_K1", "code": k1_code, "pub_ok": False}
        pick_label = "fallback_K1"

    return {
        "code": winner["code"],
        "picked": pick_label,
        "public_pass": bool(winner.get("pub_ok")),
        "oracle_verified": bool(suite.get("oracle_verified")),
        "n_candidates": len(candidates),
        "completion_tokens": tot_tok,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
