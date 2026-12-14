# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model editing page following the worker's re-checks (web/checkfollow.js, run with node): every edit's check is
asked for and shown, also after the worker ended when idle and a new one numbers its edits from 1 again (the page had
shown 5: the old loop never asked again and left a finished request in its place, so no later edit was followed until
a reload); an answer of the worker before is dropped.

    pytest -q tests/test_checkfollow.py
"""
import json
import os
import shutil
import subprocess

import pytest

JS = os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "checkfollow.js")
NODE = shutil.which("node")

SCENARIOS = r"""
const F = require(process.argv[1]);
const tick = () => new Promise(r => setTimeout(r, 5));
async function settle(f) { for (let k = 0; k < 200 && f.waiting; k++) await tick(); await tick(); }
function worker() {            // op "checked": the edits handed in and checked so far
  const w = {calls: [], gen: 0, hold: null};
  w.call = (gen, since) => { w.calls.push([gen, since]);
    const r = {gen: w.gen, checking: false, problems: {items: [{r: w.gen}], counts: {}}, from: w.name};
    if (w.hold) return new Promise(res => { w.hold.push(() => res(r)); });
    return Promise.resolve(r); };
  return w;
}
(async () => {
  const out = {};
  // 1. five edits followed, the worker ends when idle, a new one numbers from 1
  let cur = Object.assign(worker(), {name: 'old'});
  const shown = [], done = [];
  const f = F.make({call: (g, s) => cur.call(g, s), show: r => shown.push([r.from, r.gen]), done: () => done.push(f.shown)});
  for (let g = 1; g <= 5; g++) { cur.gen = g; f.follow(g); await settle(f); }
  out.old = {shown: shown.slice(), calls: cur.calls.slice(), pending: f.pending};
  cur = Object.assign(worker(), {name: 'new'});
  for (let g = 1; g <= 2; g++) { cur.gen = g; f.follow(g); await settle(f); }
  out.restarted = {shown: shown.slice(5), calls: cur.calls.slice(), pending: f.pending, waiting: f.waiting};
  // 2. a new worker while the old one's answer is still on its way: that answer is not shown
  cur = Object.assign(worker(), {name: 'old2', hold: []});
  const shown2 = [];
  const f2 = F.make({call: (g, s) => cur.call(g, s), show: r => shown2.push([r.from, r.gen]), done: () => {}});
  cur.gen = 7; f2.follow(7); await tick();
  const late = cur;
  cur = Object.assign(worker(), {name: 'new2'});
  cur.gen = 1; f2.follow(1); await settle(f2);
  late.hold.forEach(go => go()); await tick(); await settle(f2);
  out.late = {shown: shown2, gen: f2.gen, shown_gen: f2.shown, pending: f2.pending};
  // 3. a failing request: no loop of requests; the next edit asks again
  let n = 0;
  const f3 = F.make({call: () => { n++; return Promise.reject(new Error('worker gone')); }, show: () => {}, done: () => {}});
  f3.follow(3); await settle(f3);
  out.failed = {calls: n, pending: f3.pending, waiting: f3.waiting};
  process.stdout.write(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_every_edit_is_followed_across_a_new_worker():
    r = subprocess.run([NODE, "-e", SCENARIOS, os.path.abspath(JS)], capture_output=True, text=True, timeout=120,
                       encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["old"]["shown"] == [["old", g] for g in range(1, 6)] and not out["old"]["pending"]
    assert [c[1] for c in out["old"]["calls"]] == [0, 1, 2, 3, 4]            # (since: what the page showed)
    rs = out["restarted"]
    assert rs["shown"] == [["new", 1], ["new", 2]], rs
    assert rs["calls"] == [[1, 0], [2, 1]] and not rs["pending"] and not rs["waiting"], rs
    assert out["late"]["shown"] == [["new2", 1]] and out["late"]["shown_gen"] == 1 and not out["late"]["pending"], out["late"]
    assert out["failed"]["calls"] == 1 and out["failed"]["pending"] and not out["failed"]["waiting"], out["failed"]
