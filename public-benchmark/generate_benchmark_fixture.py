#!/usr/bin/env python3
"""Emit original smoke-test cases as JSONL for stream_benchmark.py.

Use --long to append a synthetic sparse retrieval case. Every request sets
temperature to zero and uses a fixed seed. Requests have no forced token cap.
These prompts exercise the setup and output format. They use a different
workload mix from the release benchmark and cannot reproduce its figures.
"""

import argparse
import json


CASES = (
    (
        "dense-math",
        """A circular dial has 17 positions numbered 0 through 16. Starting at 0,
you take 17 moves. On move k, for k from 1 through 17, you advance by k positions.
After each move you write down the new position. Which positions appear exactly
twice in the resulting list, and which never appear? Give a proof using residues
modulo 17 and a short independent arithmetic check.""",
    ),
    (
        "dense-code",
        """Implement merge_windows(windows) in Python. Its input is an unsorted
iterable of pairs of integer endpoints representing half-open time windows.
Merge overlaps and windows that touch. Ignore empty windows and raise ValueError
on reversed endpoints. Return sorted disjoint pairs, leaving any input list
unchanged. Use O(n log n) time and include examples for unsorted overlaps, negative
endpoints, and empty input. Explain the invariant maintained during the merge.""",
    ),
    (
        "prose",
        """Write a three-paragraph field note for a volunteer opening a small
neighborhood tool library on its first Saturday. Include a concrete method
for handling late returns, one thing the volunteer should check before lending
a drill, and a closing detail that shows why a neighbor came back. Use a plain,
observant tone and invent all people and places.""",
    ),
    (
        "patterned-refactor",
        """Refactor the following JavaScript functions into a shared helper.
Preserve all four exported names, event strings, property names, and return
values. Return a complete replacement module and one short usage example.

export function openValve(id, at) {
  return { entity: id, transition: "valve-opened", time: at, acknowledged: false };
}
export function closeValve(id, at) {
  return { entity: id, transition: "valve-closed", time: at, acknowledged: false };
}
export function startPump(id, at) {
  return { entity: id, transition: "pump-started", time: at, acknowledged: false };
}
export function stopPump(id, at) {
  return { entity: id, transition: "pump-stopped", time: at, acknowledged: false };
}
""",
    ),
)


def sparse_prompt():
    planted = {
        59: "alias amber-lantern belongs to machine kappa-731.",
        402: "machine kappa-731 last reported an alarm under run delta-284.",
        824: "run delta-284 was resolved by replacing gasket prism-619.",
    }
    records = []
    for row in range(900):
        if row in planted:
            records.append(f"Log {row:04d}: {planted[row]}")
        else:
            records.append(
                f"Log {row:04d}: station aux-{row:03d} inspected valve "
                f"v-{(row * 13) % 907:03d}. No alarm. Crate "
                f"c-{(row * 29) % 911:03d} remained in the staging rack."
            )
    return (
        "Below is a synthetic maintenance log. Combine the relevant entries to "
        "identify the part replaced to resolve the last alarm for alias "
        "'amber-lantern'. Give the part and the supporting log numbers.\n\n"
        + "\n".join(records)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="append a longer sparse retrieval case")
    args = parser.parse_args()
    cases = CASES + (("sparse-retrieval", sparse_prompt()),) if args.long else CASES
    for label, prompt in cases:
        print(json.dumps({
            "label": label,
            "prompt": prompt,
            "parameters": {"temperature": 0, "seed": 17},
        }))


if __name__ == "__main__":
    main()
