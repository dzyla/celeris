# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The pytest arguments of one shard of a CI list, the shards balanced by measured time.

    files=$(python tests/ci_shard.py tests/ci_cpu.txt 1 4) && pytest -q $files        # shard 1 of 4
    python tests/ci_shard.py --times junit1.xml junit2.xml                 # rewrite tests/ci_times.json

Files go to the shards longest first, each to the shard with the least time so far (seconds per file in
tests/ci_times.json, for the browser list in tests/ci_browser_times.json; a file without a time counts as the median).
Every shard gets the list's --deselect lines. Standard library only: it runs before anything is installed."""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TIMES = os.path.join(HERE, "ci_times.json")


def times_for(path: str) -> dict:
    """Seconds per file for one list: tests/ci_<list>_times.json when it exists (the browser list's files are also in
    ci_cpu.txt, where they skip in a second; their times as browser tests are kept apart), else tests/ci_times.json."""
    own = os.path.join(os.path.dirname(os.path.abspath(path)), os.path.basename(path)[:-4] + "_times.json")
    for f in (own, TIMES):
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                return json.load(fh)
    return {}


def entries(path: str) -> tuple:
    """(test arguments, --deselect words) of a list file."""
    tests, des = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            words = line.split("#", 1)[0].split()
            if words:
                (des if words[0].startswith("--deselect") else tests).extend(words)
    return tests, des


def shard(tests: list, times: dict, k: int, n: int) -> list:
    """The tests of shard k (1-based) of n, in the list's order."""
    if not 1 <= k <= n:
        raise ValueError(f"shard {k} of {n}")
    mid = statistics.median(times.values()) if times else 1.0
    cost = [float(times.get(t.split("::", 1)[0], mid)) for t in tests]
    load, mine = [0.0] * n, set()
    for i in sorted(range(len(tests)), key=lambda i: (-cost[i], i)):
        j = min(range(n), key=lambda j: (load[j], j))
        load[j] += cost[i]
        if j == k - 1:
            mine.add(i)
    return [t for i, t in enumerate(tests) if i in mine]


def times_of(xmls: list) -> dict:
    """{tests/test_x.py: seconds} from pytest --junitxml files."""
    import xml.etree.ElementTree as ET
    out: dict = {}
    for x in xmls:
        for c in ET.parse(x).getroot().iter("testcase"):
            parts = c.get("classname", "").split(".")
            f = next((p for p in parts if p.startswith("test_")), None)
            if f:
                out[f"tests/{f}.py"] = out.get(f"tests/{f}.py", 0.0) + float(c.get("time") or 0)
    return {k: round(v, 1) for k, v in sorted(out.items())}


def main(argv: list) -> int:
    if argv and argv[0] == "--times":
        old = json.load(open(TIMES, encoding="utf-8")) if os.path.exists(TIMES) else {}
        new = {**old, **times_of(argv[1:])}
        new = {k: v for k, v in sorted(new.items()) if os.path.exists(os.path.join(HERE, os.path.basename(k)))}
        with open(TIMES, "w", encoding="utf-8") as f:
            json.dump(new, f, indent=0)
            f.write("\n")
        return 0
    path, k, n = argv[0], int(argv[1]), int(argv[2])
    times = times_for(path)
    tests, des = entries(path)
    mine = shard(tests, times, k, n)
    if not mine:                                    # pytest without files would run every test
        print(f"shard {k} of {n} of {path} is empty", file=sys.stderr)
        return 1
    sys.stdout.write(" ".join(mine + des))          # no line end: Windows' "\r" would join the last name
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
