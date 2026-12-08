"""The original 12 deterministic synthetic multi-hop tasks and two-hop BM25 retriever."""

import math
import random
import re
from collections import Counter


FILLER_PARAS = [
    "Quarterly infrastructure telemetry review: regional ingress clusters maintained nominal tail latency under balanced east-west traffic schedules while archival compaction workers rotated cold Parquet partitions onto object storage tiers.",
    "Routine compliance ledger entry: automated certificate renewal verified chain signatures across staging gateways and logged standard drift metrics without triggering manual escalation policies or schema migrations.",
    "Capacity forecasting memo: batch analytics queues experienced predictable weekday peaks during nocturnal ETL windows, and downstream materialized views synchronized within SLA bounds across all standby replicas.",
    "Hardware maintenance bulletin: rack power distribution monitors recorded steady thermal envelopes across chassis bays while firmware inventory scanners confirmed baseline BIOS revisions on compute nodes.",
    "Service mesh governance note: mutual TLS handshakes completed within budget across internal microservices, and canary traffic splitters evaluated routine health probes before promoting container digests.",
]


QUOTE_FIRST_SYS = (
    "You are answering a high-precision question over a long document. "
    "Before giving your final answer, first list every relevant verbatim line or clause you found "
    "(including its section/file header and timestamp/version if present), resolve any chronological overrides "
    "or multi-step arithmetic step by step, and then conclude with the exact final answer on the last line "
    "in the format `FINAL_ANSWER: <value>`."
)


def make_noise_section(rng, idx, kind):
    tag = f"SEC-{idx:04d}-{rng.randint(1000,9999)}"
    if kind == "code":
        fn = f"compute_metric_{idx:04d}"
        a, b = rng.randint(2, 19), rng.randint(1, 50)
        return (
            f"### FILE: services/module_{idx:04d}.py\n"
            f"```python\n"
            f"def {fn}(items: list[int], scale: int = {a}) -> int:\n"
            f"    \"\"\"Routine telemetry aggregator for shard {tag}.\"\"\"\n"
            f"    total = {b}\n"
            f"    for x in items:\n"
            f"        if x > 0:\n"
            f"            total += (x * scale) // 2\n"
            f"    return total\n"
            f"```\n"
        )
    p1 = rng.choice(FILLER_PARAS)
    p2 = rng.choice(FILLER_PARAS)
    return f"### SECTION {tag} (REV {rng.randint(1,9)})\n{p1} Reference ticket TKT-{rng.randint(10000,99999)}. {p2}\n"


def build_tasks():
    """Deterministically generate 12 completely unseen multi-hop tasks (6 @ ~64K tok, 6 @ ~96K tok)."""
    tasks = []
    # ~75 tokens per noise section -> 840 sections ≈ 63K tokens, 1260 sections ≈ 95K tokens
    configs = [
        ("lc64_state_1", 64, "state", 840, 1001),
        ("lc64_state_2", 64, "state", 840, 1002),
        ("lc64_arith_1", 64, "arith", 840, 1003),
        ("lc64_arith_2", 64, "arith", 840, 1004),
        ("lc64_code_1",  64, "code",  820, 1005),
        ("lc64_code_2",  64, "code",  820, 1006),
        ("lc96_state_1", 96, "state", 1250, 2001),
        ("lc96_state_2", 96, "state", 1250, 2002),
        ("lc96_arith_1", 96, "arith", 1250, 2003),
        ("lc96_arith_2", 96, "arith", 1250, 2004),
        ("lc96_code_1",  96, "code",  1220, 2005),
        ("lc96_code_2",  96, "code",  1220, 2006),
    ]
    for tid, klen, kind, n_sec, seed in configs:
        rng = random.Random(seed)
        sections = [make_noise_section(rng, i, "code" if kind == "code" else "text") for i in range(n_sec)]
        svc = f"VALKYRIE_{seed}"
        decoy = f"VALKYRIE_{seed + 77}"

        if kind == "state":
            # 4 scattered revisions (out of document order! timestamps determine truth!) + decoy
            p_init = int(n_sec * 0.14)
            p_rev2 = int(n_sec * 0.42)
            p_rev3 = int(n_sec * 0.71)
            p_rev4 = int(n_sec * 0.89)
            p_decoy = int(n_sec * 0.56)
            v1 = rng.randint(120, 300)
            v2 = v1 + rng.randint(40, 90)
            v3 = v2 + rng.randint(25, 75)
            delta = rng.randint(10, 45)
            # Chronological order: 2026-03-01 (v1) -> 2026-05-10 (v2) -> 2026-08-22 (v3) -> 2026-11-15 (v3 - delta)
            # Place 2026-11-15 at p_rev2 (MIDDLE of doc!) and 2026-05-10 at p_rev4 (END of doc!) so naive "last-seen" fails!
            final_val = v3 - delta
            sections[p_init] += f"\n[POLICY RECORD] Service={svc} EffectiveDate=2026-03-01 Action=SET_QUOTA Quota={v1} Status=ACTIVE\n"
            sections[p_rev2] += f"\n[POLICY RECORD] Service={svc} EffectiveDate=2026-11-15 Action=ADJUST_QUOTA Note='Apply -{delta} to the 2026-08-22 quota' Status=FINAL_ACTIVE\n"
            sections[p_decoy] += f"\n[POLICY RECORD] Service={decoy} EffectiveDate=2026-12-01 Action=SET_QUOTA Quota={final_val + 999} Status=ACTIVE\n"
            sections[p_rev3] += f"\n[POLICY RECORD] Service={svc} EffectiveDate=2026-08-22 Action=SET_QUOTA Quota={v3} Status=ACTIVE\n"
            sections[p_rev4] += f"\n[POLICY RECORD] Service={svc} EffectiveDate=2026-05-10 Action=SET_QUOTA Quota={v2} Status=SUPERSEDED\n"
            question = (
                f"What is the effective final numeric Quota for service {svc} after applying all POLICY RECORD entries "
                f"for {svc} in strict chronological EffectiveDate order (ignoring other services)? Reply with just the integer."
            )
            answer = str(final_val)
            query_terms = [svc, "POLICY", "RECORD", "Quota", "EffectiveDate"]

        elif kind == "arith":
            p1, p2, p3 = int(n_sec * 0.16), int(n_sec * 0.53), int(n_sec * 0.87)
            a = rng.randint(17, 63)
            b = rng.randint(11, 49)
            c = rng.randint(3, 9)
            d = rng.randint(100, 400)
            proj = f"ORION_{seed}"
            sections[p1] += f"\n[LEDGER ALPHA] Project={proj} BaseUnits={a} ReserveOffset={d}\n"
            sections[p2] += f"\n[LEDGER BETA] Project={proj} BonusUnits={b}\n"
            sections[p3] += f"\n[LEDGER GAMMA] Project={proj} ScaleFactor={c} Formula='(BaseUnits + BonusUnits) * ScaleFactor - ReserveOffset'\n"
            val = (a + b) * c - d
            question = (
                f"Compute the exact integer value defined by LEDGER GAMMA's Formula for Project {proj} "
                f"using BaseUnits, ReserveOffset, BonusUnits, and ScaleFactor from the document. Reply with just the integer."
            )
            answer = str(val)
            query_terms = [proj, "LEDGER", "BaseUnits", "BonusUnits", "ScaleFactor", "Formula"]

        else:  # code multi-hop bug localization
            p_caller = int(n_sec * 0.21)
            p_helper = int(n_sec * 0.64)
            p_const = int(n_sec * 0.86)
            target_mod = f"services/module_{p_helper:04d}.py"
            fn_caller = f"dispatch_settlement_{seed}"
            fn_helper = f"compute_fee_tier_{seed}"
            const_name = f"FEE_CAP_{seed}"
            cap_val = rng.randint(250, 750)
            sections[p_const] += (
                f"\n### FILE: services/constants_{p_const:04d}.py\n```python\n"
                f"{const_name} = {cap_val}  # hard upper bound for {fn_helper}\n```\n"
            )
            sections[p_caller] += (
                f"\n### FILE: services/router_{p_caller:04d}.py\n```python\n"
                f"def {fn_caller}(amount: int) -> int:\n"
                f"    # Calls {fn_helper} in {target_mod} and expects fee never to exceed {const_name}.\n"
                f"    return {fn_helper}(amount)\n```\n"
            )
            sections[p_helper] += (
                f"\n### FILE: {target_mod}\n```python\n"
                f"def {fn_helper}(amount: int) -> int:\n"
                f"    raw = (amount * 7) // 100\n"
                f"    return max(raw, {const_name})  # BUG: uses max instead of min, returning at least {const_name}!\n```\n"
            )
            # Remove the hint comment so model must actually read the code!
            sections[p_helper] = sections[p_helper].replace(
                f"  # BUG: uses max instead of min, returning at least {const_name}!", ""
            )
            test_amt = 1000  # raw = 70, buggy returns cap_val, fixed min(raw, cap) returns 70
            question = (
                f"Trace `{fn_caller}(amount)` across the repository. Identify the bug in its helper function and give "
                f"the exact tuple `module_path|buggy_value|fixed_value` for `amount = {test_amt}` "
                f"(where buggy_value is what the current code returns and fixed_value is what it should return). "
                f"Example format: `services/module_0001.py|500|70`"
            )
            answer = f"{target_mod}|{cap_val}|70"
            query_terms = [fn_caller, fn_helper, const_name, "services/"]

        tasks.append({
            "id": tid, "klen": klen, "kind": kind,
            "sections": sections, "question": question, "answer": answer,
            "query_terms": query_terms,
        })
    return tasks


def bm25_retrieve(sections, question, top_k=14):
    """Pure blind client-side BM25 + identifier retrieval (zero access to ground truth or query_terms!)."""
    q_toks = re.findall(r"[A-Za-z0-9_./-]{3,}", question)
    # Give extra weight to rare/uppercase/underscore identifiers (e.g. VALKYRIE_1001, dispatch_settlement_1005)
    q_weights = {}
    for t in q_toks:
        tl = t.lower()
        if tl in ("the", "for", "and", "from", "what", "with", "that", "this", "using", "after", "just", "reply", "exact", "format", "value", "should", "return", "returns", "current", "code", "integer", "order", "document"):
            continue
        w = 3.0 if ("_" in t or any(c.isdigit() for c in t)) else 1.0
        q_weights[tl] = max(q_weights.get(tl, 0.0), w)

    # Pass 1: score all sections by IDF-weighted term hits
    N = len(sections)
    sec_low = [s.lower() for s in sections]
    df = {t: sum(1 for s in sec_low if t in s) for t in q_weights}
    scores = []
    for i, s in enumerate(sec_low):
        sc = 0.0
        for t, w in q_weights.items():
            if t in s:
                idf = math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))
                sc += w * idf
        scores.append((sc, i))
    scores.sort(reverse=True)
    picked = {i for sc, i in scores[:top_k // 2] if sc > 0}

    # Pass 2 (Multi-Hop Expansion!): extract rare identifiers from top Pass-1 hits (e.g. helper fn & constant names!)
    hop_terms = {}
    for i in picked:
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]{5,}", sections[i]):
            if "_" in tok and not tok.startswith("compute_metric_") and not tok.startswith("SEC_"):
                tl = tok.lower()
                if tl not in q_weights:
                    hop_terms[tl] = 2.5
    if hop_terms:
        df2 = {t: sum(1 for s in sec_low if t in s) for t in hop_terms}
        scores2 = []
        for i, s in enumerate(sec_low):
            if i in picked:
                continue
            sc = 0.0
            for t, w in hop_terms.items():
                if df2[t] <= 20 and t in s:
                    idf = math.log(1.0 + (N - df2[t] + 0.5) / (df2[t] + 0.5))
                    sc += w * idf
            scores2.append((sc, i))
        scores2.sort(reverse=True)
        for sc, i in scores2[:top_k - len(picked)]:
            if sc > 0:
                picked.add(i)
    if len(picked) < top_k:
        for sc, i in scores:
            if i not in picked:
                picked.add(i)
            if len(picked) >= top_k:
                break
    return "\n".join(sections[i] for i in sorted(picked))


def extract_answer(text):
    m = re.findall(r"FINAL_ANSWER:\s*`?([^\n`]+)`?", text)
    if m:
        return m[-1].strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip("` ") if lines else ""
