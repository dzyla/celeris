#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project switches in a headless browser against a running dashboard, timed.

    python scripts/switch_bench.py URL ROOT1 ROOT2 [ROOT3 ...] [--rounds 5] [--json out.json] [-v] [--nojob]

The page opens on ROOT1; each round then switches to every other root and back (openProject, what the header's
project list and the Open dialog call) and records the milliseconds from the call to the job list drawn (#pname names
the project and the rail's first row is its newest job), to the home overview drawn, and - after that - to the
newest finished job's page drawn. -v prints every request of a switch: its start, duration, queueing (q), wait for
the first byte (w), body transfer (r) and the dashboard's Server-Timing steps (webtiming.py). The first switch to a
project is the cold one (its first open in this dashboard); the summary gives the first value and the median of the
others. Needs python playwright and its chromium (`playwright install chromium`).
"""
import argparse
import json
import os
import statistics
import time

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("roots", nargs="+")
ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--json", default="")
ap.add_argument("--nojob", action="store_true")
ap.add_argument("--verbose", "-v", action="store_true")
ap.add_argument("--pause", type=float, default=1.0)
a = ap.parse_args()

JS_SWITCH = """async (root) => {
  performance.clearResourceTimings();
  const name = root.split('/').filter(Boolean).pop();
  const t0 = performance.now();
  const p = openProject(root);
  const out = {};
  const until = (f) => new Promise(res => { const step = () => { if (f()) res(performance.now() - t0); else requestAnimationFrame(step); }; step(); });
  out.list = await until(() => document.querySelector('#pname').textContent === name && PROJECT === root && document.querySelectorAll('#list .job').length > 0 && jobs.length && document.querySelector('#list .job').dataset.n === jobs.slice().sort((x, y) => y.id - x.id)[0].name);
  out.home = await until(() => { const h = document.querySelector('#homeoverview'); return h && h.querySelector('.homehead'); });
  await p;
  out.done = performance.now() - t0;
  out.res = performance.getEntriesByType('resource').map(e => [e.name.replace(location.origin, '').slice(0, 90), Math.round(e.startTime - t0), Math.round(e.duration), 'q' + Math.round(e.requestStart - e.startTime) + ' w' + Math.round(e.responseStart - e.requestStart) + ' r' + Math.round(e.responseEnd - e.responseStart) + ' | ' + (e.serverTiming || []).map(x => x.name + '=' + Math.round(x.duration)).join(' ')]);
  out.t0 = t0;
  return out;
}"""
JS_JOB = """async () => {
  const j = jobs.filter(x => x.status === 'finished').sort((x, y) => y.id - x.id)[0] || jobs[jobs.length - 1];
  performance.clearResourceTimings();
  const t0 = performance.now();
  showJob(j.name);
  const until = (f) => new Promise(res => { const step = () => { if (f()) res(performance.now() - t0); else requestAnimationFrame(step); }; step(); });
  const ms = await until(() => current === j.name && !document.querySelector('#main .skstage') && document.querySelector('#main').textContent.length > 50);
  return {ms, job: j.name, res: performance.getEntriesByType('resource').map(e => [e.name.replace(location.origin, '').slice(0, 90), Math.round(e.startTime - t0), Math.round(e.duration), 'q' + Math.round(e.requestStart - e.startTime) + ' w' + Math.round(e.responseStart - e.requestStart) + ' r' + Math.round(e.responseEnd - e.responseStart) + ' | ' + (e.serverTiming || []).map(x => x.name + '=' + Math.round(x.duration)).join(' ')])};
}"""

rec = []
with sync_playwright() as pw:
    br = pw.chromium.launch()
    pg = br.new_page(viewport=dict(width=1440, height=900))
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(a.url + "/project?project=" + a.roots[0])
    pg.wait_for_function("typeof openProject === 'function' && projectLoaded", timeout=120000)
    time.sleep(2)
    for r in range(a.rounds):
        for root in a.roots[1:] + a.roots[:1]:
            out = pg.evaluate(JS_SWITCH, root)
            if not a.nojob:
                time.sleep(0.3)
                job = pg.evaluate(JS_JOB)
            else:
                job = {"ms": None, "res": []}
            slow = sorted(out["res"], key=lambda x: -x[2])[:4]
            print(f"round {r} {os.path.basename(root.rstrip('/')):12s} list {out['list']:7.0f} ms  home {out['home']:7.0f} ms  "
                  f"done {out['done']:7.0f} ms  job {job['ms'] or 0:7.0f} ms  slow: " + ", ".join(f"{u.split('?')[0]} {d}" for u, s, d, *_ in slow), flush=True)
            rec.append(dict(round=r, root=root, list=out["list"], home=out["home"], done=out["done"], job=job["ms"], res=out["res"], jobres=job["res"]))
            if a.verbose:
                for tag, lst in (("switch", out["res"]), ("job", job["res"])):
                    for u, s0, d, *st in sorted(lst, key=lambda x: x[1]):
                        print(f"   {tag:6s} {s0:6d} +{d:6d}  {u[:70]:70s} {st[0] if st else ''}")
            time.sleep(a.pause)
    br.close()
if errors:
    print(f"{len(errors)} page errors:", *sorted(set(errors))[:10], sep="\n  ")
for root in a.roots:
    xs = [x for x in rec if x["root"] == root]
    for k in ("list", "home", "done", "job"):
        v = [x[k] for x in xs if x[k] is not None]
        if v:
            print(f"{os.path.basename(root.rstrip('/')):12s} {k:5s} first {v[0]:7.0f}  median {statistics.median(v):7.0f}  rest-median {statistics.median(v[1:]) if len(v) > 1 else float('nan'):7.0f} ms")
if a.json:
    json.dump(rec, open(a.json, "w"))
