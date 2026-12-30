# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A cold page load: the job list is asked for from the page's <head>, before its 120 scripts are loaded, and dash.js
api() takes that answer for its first /api/project call (measured over a 10 Mbit/s link: asked 1.8 s -> 0.05 s after
the navigation, drawn 2.4 s -> 1.9 s); a model page does not wait for Plotly (4.6 MB) before it asks for its map
(1.3 s -> 0.14 s after the click). node, a second."""
import json
import os
import re
import shutil
import subprocess

import pytest

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def _read(name):
    return open(os.path.join(WEB, name), encoding="utf-8").read()


def _head_script():
    page = _read("project.html")
    head = page[:page.index("</head>")]
    inline = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", head, re.S)
    assert len(inline) == 1 and "celerisFirst" in inline[0], "the first request's script is in the page's <head>"
    assert page.index("celerisFirst") < page.index('<script src="/web/'), "before every script file"
    return inline[0]


RUN = r"""
const [headJs, apiJs] = [process.argv[1], process.argv[2]];
const out = {};
function page(search, kept, hidden = false, status = 200) {
  const sent = [];
  const win = {};
  const env = {window: win, location: {search}, sessionStorage: {getItem: () => kept}, document: {hidden},
    fetch: (url, o) => { sent.push([url, (o && o.headers) || {}]); const st = sent.length === 1 ? status : 200;
      return Promise.resolve({ok: st < 400, status: st, statusText: 'no', headers: {get: () => 'tag'}, text: async () => '{"detail": "busy"}', json: async () => ({root: '/p', jobs: [], n: sent.length})}); }};
  new Function(...Object.keys(env), headJs)(...Object.values(env));
  return {sent, win, env};
}
(async () => {
  // the head's request: the tab's project in the header; none when the address names a project
  let p = page('', '/data/prj é');
  out.head = p.sent; out.kept = p.win.celerisFirst && p.win.celerisFirst.project;
  out.named = page('?project=%2Fother', '/data/prj').sent.length;
  // api(): the first /api/project call takes the head's answer; the next one asks; another project asks
  const api = (win, env, PROJECT) => new Function('window', 'fetch', 'PROJECT', 'document', 'homeForget', 'taskAnswer', 'projectClosed', 'location',
    apiJs + '; return api;')(win, env.fetch, PROJECT, {hidden: false}, () => {}, null, () => {}, {});
  p = page('', '/data/prj');
  let a = api(p.win, p.env, '/data/prj');
  const d1 = await a('/api/project'), n1 = p.sent.length, d2 = await a('/api/project'), n2 = p.sent.length;
  out.first = [d1.n, n1, d1._etag]; out.second = [d2.n, n2]; out.cleared = p.win.celerisFirst === null;
  p = page('', '/data/prj');
  a = api(p.win, p.env, '/data/other');
  const d3 = await a('/api/project'); out.other = [d3.n, p.sent.length];
  p = page('', '/data/prj');
  a = api(p.win, p.env, '/data/prj');
  await a('/api/project/queue'); out.otherUrl = [p.sent.length, p.win.celerisFirst !== null];
  p = page('', '/data/prj'); p.win.celerisFirst.promise = Promise.reject(new Error('offline')); p.win.celerisFirst.promise.catch(() => {});
  a = api(p.win, p.env, '/data/prj');
  const d5 = await a('/api/project'); out.failed = [d5.n, p.sent.length];
  // a request for the project a page was opened in, whichever the tab shows now (a save sent as the page closes)
  p = page('', '/data/prj'); p.win.celerisFirst = null;
  a = api(p.win, p.env, '/data/shown');
  await a('/api/project/queue', undefined, {project: '/data/opened'}); await a('/api/project/queue');
  out.at = [p.sent[1][1]['X-Celeris-Project'], p.sent[2][1]['X-Celeris-Project']];
  // a tab that keeps no project: the dashboard's default project can change before the answer is read - not asked ahead
  out.noProject = page('', null).sent.length;
  // a hidden tab says so, as api() does
  out.hiddenHead = page('', '/data/prj', true).sent[0][1]['X-Celeris-Hidden'];
  // only a 200 is taken: an error, a task or a login answer of that moment is asked again
  for (const st of [503, 401, 202]) {
    p = page('', '/data/prj', false, st);
    a = api(p.win, p.env, '/data/prj');
    const d = await a('/api/project'); out['s' + st] = [d.n, p.sent.length];
  }
  // ... and not an old one
  p = page('', '/data/prj'); p.win.celerisFirst.at -= 60000;
  a = api(p.win, p.env, '/data/prj');
  const d6 = await a('/api/project'); out.old = [d6.n, p.sent.length];
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_job_list_is_asked_from_the_head_and_taken_once():
    dash = _read("dash.js")
    a = dash.index("async function api(url, body, {signal, project: at, ack} = {}) {")
    api = "const FIRST_MAX_MS = 15000;\n" + dash[a:dash.index("\n// the answer of a long request", a)]
    p = subprocess.run(["node", "-e", RUN, _head_script(), api], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["head"] == [["/api/project", {"X-Celeris-Tasks": "1", "X-Celeris-Project": "%2Fdata%2Fprj%20%C3%A9"}]], out
    assert out["kept"] == "/data/prj é" and out["named"] == 0 and out["noProject"] == 0 and out["hiddenHead"] == "1"
    assert out["first"] == [1, 1, "tag"] and out["second"] == [2, 2] and out["cleared"], out      # no second request for the first call
    assert out["other"] == [2, 2], out               # the tab shows another project: its own request
    assert out["otherUrl"] == [2, True], out         # another call leaves the head's answer for /api/project
    assert out["failed"] == [2, 2], out              # the head's request failed: asked again
    for k in ("s503", "s401", "s202", "old"):
        assert out[k] == [2, 2], (k, out)
    assert "\nconst FIRST_MAX_MS = 15000;\nasync function api(" in dash
    assert out["at"] == ["%2Fdata%2Fopened", "%2Fdata%2Fshown"], out


def test_a_model_page_does_not_wait_for_plotly():
    mr = _read("modelreport.js")
    assert "await window.CelerisPlots.plotly()" not in mr
    for name in ("drawRes", "drawFsc", "drawRama", "drawCmp"):
        assert f"if (plotLater({name})) return;" in mr, name
    assert mr.index("const plotsCame = ") < mr.index("await o.openViewer(host, j, [{path: mapPath}]")


def test_a_running_jobs_page_does_not_ask_twice_or_in_a_row():
    """stageLive's tick: the log is asked for beside the live picture (it waited for that answer), and the first tick
    asks only the job's state, not the whole job showJob had just fetched."""
    d = _read("dash.js")
    tick = d[d.index("  const tick = async () => {\n    clearTimeout(liveTimer);"):d.index("// FilamentNet's micrograph views")]
    asked, lived, got = tick.index("const logAsked = api(`/api/project/log?"), tick.index("await live3d()"), tick.index("const d = await logAsked;")
    assert asked < lived < got
    # every tick asks the job's state (status, progress, figures: a few hundred bytes), never the whole job; the whole
    # job's file list only when the open Plots tab has a figure count to catch up
    assert "const jj = await api('/api/project/jobstate?job='" in tick
    whole = [i for i in range(len(tick)) if tick.startswith("api('/api/project/job?job='", i)]
    assert all("tab === 'plots'" in tick[max(0, i - 400):i] for i in whole), "the whole job is asked outside the Plots tab"


def test_kept_map_payload_is_asked_again_when_its_job_changed():
    """dash.js volumeBlob keeps a map's 3D payload for the tab's session by its address - and by the `updated` of the
    jobs its paths lie in (volKey): a job resumed after a stop writes another map at the same path, and its 3D view
    showed the map of before until the page was loaded again. Another job's change asks for nothing."""
    if not shutil.which("node"):
        pytest.skip("needs node")
    js = _read("dash.js")
    part = js[js.index("function volKey(url) {"):js.index("// the map as a still picture")]
    run = r"""
const part = process.argv[1];
(async () => {
  const sent = [], jobs = [{id: 12, name: '012_refine3d_a', updated: 100}, {id: 7, name: '007_extract_b', updated: 50}];
  let n = 0;
  const fetch = url => { sent.push(url); return Promise.resolve({ok: true, blob: async () => 'map ' + (++n)}); };
  const URL_ = {createObjectURL: b => 'blob:' + b, revokeObjectURL: () => {}};
  const {volumeBlob, volKey, volDone} = new Function('fetch', 'URL', 'jobs', 'volCache', 'volDone',
    part + '; return {volumeBlob, volKey, volDone};')(fetch, URL_, jobs, new Map(), new Set());
  const url = '/api/project/volume?path=' + encodeURIComponent('jobs/012_refine3d_a/map.mrc') + '&size=256&project=' + encodeURIComponent('/lab/data/2025/prj');
  const out = {};
  out.first = [await volumeBlob(url), await volumeBlob(url), sent.length, volDone.has(volKey(url))];
  jobs[1].updated = 60;                                   // another job changed
  out.other = [await volumeBlob(url), sent.length];
  jobs[0].updated = 200;                                  // this map's job ran on: its map is asked for again
  out.came = volDone.has(volKey(url));
  out.again = [await volumeBlob(url), await volumeBlob(url), sent.length, volDone.has(volKey(url))];
  const cmp = '/api/project/compare?paths=' + encodeURIComponent('jobs/012_refine3d_a/a.mrc\ndata/7/b.mrc');
  await volumeBlob(cmp); jobs[1].updated = 70; await volumeBlob(cmp);
  out.compare = sent.filter(u => u === cmp).length;
  console.log(JSON.stringify(out));
})();
"""
    r = subprocess.run(["node", "-e", run, part], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["first"] == ["blob:map 1", "blob:map 1", 1, True]
    assert out["other"] == ["blob:map 1", 1]
    assert out["came"] is False and out["again"] == ["blob:map 2", "blob:map 2", 2, True]
    assert out["compare"] == 2                          # (a comparison: any of its maps' jobs)
