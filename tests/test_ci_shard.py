# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tests/ci_shard.py: the shards of every CI list hold each file once, carry the --deselect lines and are balanced."""
import glob
import json
import os
import subprocess
import sys

import pytest

import ci_shard

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = [p for p in sorted(glob.glob(os.path.join(HERE, "ci_*.txt"))) if not p.endswith("ci_excluded.txt")]


@pytest.mark.parametrize("path", LISTS, ids=os.path.basename)
def test_every_file_is_in_exactly_one_shard(path):
    with open(ci_shard.TIMES, encoding="utf-8") as f:
        times = json.load(f)
    tests, _ = ci_shard.entries(path)
    for n in (1, 3, 8):
        parts = [ci_shard.shard(tests, times, k, n) for k in range(1, n + 1)]
        assert sorted(t for p in parts for t in p) == sorted(tests)


def test_shards_are_balanced_and_unknown_files_count_as_the_median():
    tests = [f"tests/test_{i}.py" for i in range(9)]
    times = {t: s for t, s in zip(tests, (90, 50, 40, 5, 5, 5, 5, 5))}         # the last file has no time: 5 s
    cost = [sum(times.get(t, 5) for t in ci_shard.shard(tests, times, k, 2)) for k in (1, 2)]
    assert abs(cost[0] - cost[1]) <= 10
    with pytest.raises(ValueError):
        ci_shard.shard(tests, times, 3, 2)


def test_command_line(tmp_path):
    """Every shard gets the --deselect lines; an empty shard is an error (pytest without files runs every test)."""
    path = tmp_path / "ci_x.txt"
    path.write_text("# a comment\ntests/test_a.py   # why\ntests/test_b.py\n\n--deselect=tests/test_a.py::test_x\n")
    run = lambda k, n: subprocess.run([sys.executable, ci_shard.__file__, str(path), str(k), str(n)],     # noqa: E731
                                      capture_output=True, text=True)
    out = [run(k, 2) for k in (1, 2)]
    assert sorted(r.stdout.split()[0] for r in out) == ["tests/test_a.py", "tests/test_b.py"]
    assert all(r.returncode == 0 and r.stdout.split()[1:] == ["--deselect=tests/test_a.py::test_x"] for r in out)
    assert run(3, 3).returncode == 1


def test_times_of_junit_files(tmp_path):
    x = tmp_path / "j.xml"
    x.write_text('<testsuites><testsuite><testcase classname="tests.test_a" name="t1" time="1.5"/>'
                 '<testcase classname="tests.test_a.TestX" name="t2" time="2"/></testsuite></testsuites>')
    assert ci_shard.times_of([str(x)]) == {"tests/test_a.py": 3.5}
