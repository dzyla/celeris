# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Log panel's pure parts (web/logview.js, run with node): the rows drawn for a scroll position, stepping through
hits (wrapping, from a line, inclusive), the search's highlight segments, the time stamp's length and lines taken
from cached chunks. The panel itself is checked in a browser (scripts/dashboard_layout.py)."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import gallery

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "logview.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    src = f"const L = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_rows_in_view():
    got = run("return [L.rowsInView(0, 360, 18, 100000, 30), L.rowsInView(18000, 360, 18, 100000, 30), L.rowsInView(1800000, 360, 18, 100000, 30),"
              " L.rowsInView(0, 360, 18, 5, 30), L.rowsInView(9, 18, 18, 0, 30)];")
    assert got[0] == [0, 50]                    # 20 rows in view + 30 below
    assert got[1] == [970, 1050]
    assert got[2] == [99970, 100000]            # past the end: cut at n
    assert got[3] == [0, 5] and got[4] == [0, 0]


def test_next_hit():
    got = run("const h = [3, 10, 50]; return [L.nextHit(h, 0, 1), L.nextHit(h, 10, 1), L.nextHit(h, 10, 1, true), L.nextHit(h, 60, 1),"
              " L.nextHit(h, 10, -1), L.nextHit(h, 10, -1, true), L.nextHit(h, 2, -1), L.nextHit([], 5, 1)];")
    assert got == [0, 2, 1, 0, 0, 1, 2, -1]


def test_segments():
    got = run("return [L.segments('Error: NaN to integer; nan to INTEGER', 'nan to integer'), L.segments('abc', ''), L.segments('abc', 'x'),"
              " L.segments('aaa', 'a'), L.segments('', 'a')];")
    assert got[0] == [["Error: ", False], ["NaN to integer", True], ["; ", False], ["nan to INTEGER", True]]
    assert got[1] == [["abc", False]] and got[2] == [["abc", False]]
    assert got[3] == [["a", True], ["a", True], ["a", True]]
    assert got[4] == [["", False]]
    assert "".join(t for t, _ in got[0]) == "Error: NaN to integer; nan to INTEGER"


def test_stamp_len():
    got = run("return ['2026-11-01 01:30:05 started', '2026-11-01 01:30:05 -0700 x', '  File \"x\"', '2026-11-01 01:30', '2026-11-01 01:30:05'].map(L.stampLen);")
    assert got == [20, 26, 0, 0, 19]


def test_merge_lines():
    got = run("""const c = new Map([[0, ['a', 'b', 'c']], [1, ['d', 'e', 'f']]]);
                 return [L.mergeLines(c, 1, 4, 3), L.mergeLines(c, 2, 2, 3), L.mergeLines(c, 4, 7, 3), L.mergeLines(c, 6, 6, 3)];""")
    assert got == ["b\nc\nd\ne", "c", None, None]
