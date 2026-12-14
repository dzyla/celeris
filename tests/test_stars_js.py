# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The page-free part of web/stars.js (CelerisStars.core, run with node): the scale bar agrees with starred.nice_bar_a,
tags are cleaned as stars.clean_tags cleans them, stepping through only the starred micrographs, the poll's merge
(an unchanged answer keeps the state), tag filters and counts as the server's."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import gallery, starred, stars

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "stars.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    src = f"const C = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_scale_bar_as_the_server():
    widths = [37.0, 120.0, 999.0, 1000.0, 4096 * 0.83, 5760 * 1.06, 11520 * 0.5, 2.5e5]
    got = run("return D.map(w => [C.niceBar(w), C.barLabel(C.niceBar(w))]);", widths)
    assert [g[0] for g in got] == [starred.nice_bar_a(w) for w in widths]
    assert [g[1] for g in got] == [starred.bar_label(starred.nice_bar_a(w)) for w in widths]
    assert run("return C.niceBar(0);") == 0


def test_tags_as_the_server():
    cases = ["publication, picking", " a , b;A,  c   d", ["x", "X", " y "], "", None, [f"t{i}" for i in range(20)], "z" * 60]
    got = run("return D.map(t => C.cleanTags(t));", cases)
    assert got == [stars.clean_tags(c) for c in cases]


def test_step_and_merge_and_filter():
    out = run("""
      const ok = k => [1, 4, 6].includes(k);
      const steps = [C.step(8, 1, 1, true, ok), C.step(8, 4, 1, true, ok), C.step(8, 6, 1, true, ok), C.step(8, 6, -1, true, ok),
                     C.step(8, 0, -1, false, ok), C.step(8, 7, 1, false, ok), C.step(8, 3, 1, false, ok), C.step(0, 0, 1, true, ok)];
      let s = {rev: null, by: new Map(), tags: []};
      s = C.merge(s, {rev: 3, project: '/p', stars: D.rows, tags: ['publication']});
      const same = C.merge(s, {rev: 3, unchanged: true}) === s;
      return {steps, n: s.by.size, rev: s.rev, same, key: [...s.by.keys()].map(k => k.split('\\u0000')),
              pub: C.filter(D.rows, ['Publication']).map(r => r.name), un: C.filter(D.rows, ['untagged']).map(r => r.name),
              all: C.filter(D.rows, []).length, counts: C.tagCounts(D.rows)};
    """, {"rows": [dict(kind="micrograph", name="a", tags=["publication"]), dict(kind="micrograph", name="b", tags=[]),
                   dict(kind="tilt_series", name="a", tags=["picking", "publication"])]})
    assert out["steps"] == [4, 6, 6, 4, 0, 7, 4, 0]
    assert out["n"] == 3 and out["rev"] == 3 and out["same"]                 # a micrograph and a tilt series of one name
    assert out["pub"] == ["a", "a"] and out["un"] == ["b"] and out["all"] == 3
    rows = [dict(tags=["publication"]), dict(tags=[]), dict(tags=["picking", "publication"])]
    assert out["counts"] == stars.tag_counts(rows)
