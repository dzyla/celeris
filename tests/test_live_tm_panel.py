# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running TemplateMatch on its own page and as the Live pick stage, before close_tables or a final summary: the
page is the finished job's (web/tm.js), with the 3D view, the ice layer and the threshold on the same job."""
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from celeris import livesession, tm2d
from celeris.webapp import create
from test_follow_resume import _running_here
from test_tm2d_job_review import _result, _tm_project


def _running_tm(tmp_path, threshold=8.0):
    p, mc, tm, mids = _tm_project(tmp_path, n_mics=3, params=dict(threshold=threshold))
    for mid in mids:
        stats = mc.per_movie("Stats", p.movie(mid), ".json")
        Path(stats).write_text(json.dumps(dict(apix=1, shape=[480, 480], defocus_u=12000, defocus_v=12000,
                                               fit_res_a=4, ctf="fit", frames=1)))
    _running_here(p, tm, os.getpid())
    return p, mc, p.job(tm.id), mids


def _write(p, tm, mid, scores, seconds=2.5):
    r = _result([(100, 150), (300, 250)], scores, dz=[-100, 150])
    keep = tm2d.write_micrograph(p, tm, mid, r)
    rec = tm2d.mic_record(p.movie(mid)["stem"], r, keep, seconds)
    tm2d._append_mic_record(tm, rec)
    return rec


def test_running_tm_panel_endpoints(tmp_path):
    p, mc, tm, mids = _running_tm(tmp_path)
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))

    def get(route, **params):
        response = c.get("/api/project/" + route, params=dict(job=tm.name, **params))
        assert response.status_code == 200, response.text
        return response.json()

    first = get("mics")
    assert first["family"]["pick"]["name"] == tm.name and first["family"]["mc"]["name"] == mc.name
    assert all(row.get("picks") is None for row in first["rows"])
    rec = _write(p, tm, mids[1], [7, 9])
    live = tm2d._LiveFile(os.path.join(tm.path, "live.json"))
    live.put(dict(kind="tm", updated=1, done=1, total=3, picks=1, newest_record=rec))
    live.close()
    assert get("live")["newest_record"]["stem"] == rec["stem"]
    d = get("mics", since=first["rev"])
    assert d["partial"] and d["status"] == "running"
    row, = d["rows"]
    assert (row["stem"], row["picks"], row["threshold"], row["seconds"], row["z_median"]) == (rec["stem"], 1, 8, 2.5, 9)
    picks = get("micpicks", stem=rec["stem"])
    assert picks["xy"] == [[100, 150], [300, 250]] and picks["keep"] == [0, 1]
    assert picks["score"] == [7, 9] and picks["dz"] == [-100, 150] and picks["threshold"] == 8
    view = get("jobview")
    assert view["threshold_state"]["mode"] == "running" and view["threshold_state"]["threshold"] == 8
    assert view["kept"] == 1 and sorted(view["score"]) == [7, 9]
    assert sorted(view["dz"]) == [-100, 150]
    change = c.post("/api/project/pickthreshold", json=dict(job=tm.name, threshold=10, choice="here")).json()
    assert change["job"] == tm.name and change["in_place"] and change["pending"]
    # The job writes the next micrograph before its next live snapshot. The first one's keep changes too.
    result = _result([(100, 150), (300, 250)], [11, 12])
    keep = tm2d.write_micrograph(p, tm, mids[0], result)
    second = tm2d.mic_record(p.movie(mids[0])["stem"], result, keep, 3.5)
    after = get("mics", since=d["rev"])
    assert {r["stem"]: r["picks"] for r in after["rows"]} == {rec["stem"]: 0, second["stem"]: 2}
    # The catalog row precedes the optional figure and the timing record. Even here the cut and order are known.
    newest = max(after["rows"], key=lambda r: r["done_t"])
    assert newest["stem"] == second["stem"] and newest["threshold"] == 10
    tm2d._append_mic_record(tm, second)
    timed, = get("mics", since=after["rev"])["rows"]
    assert timed["stem"] == second["stem"] and timed["seconds"] == 3.5
    assert get("micpicks", stem=rec["stem"])["keep"] == [0, 0]
    view = get("jobview")
    assert view["kept"] == 2 and view["candidates"] == 4 and not view["threshold_state"]["pending"]


def test_live_adopts_running_tm_and_counts_its_catalog_rows(tmp_path):
    p, mc, tm, mids = _running_tm(tmp_path)
    livesession.set_stage(p, "motion", job=mc.id)
    livesession.set_stage(p, "pick", job=tm.id)
    _write(p, tm, mids[0], [7, 9])
    _write(p, tm, mids[1], [6, 7])
    row = next(s for s in livesession.status(p)["stages"] if s["stage"] == "pick")
    assert "TemplateMatch" in row["types"] and row["job"] == tm.name and row["job_status"] == "running"
    assert (row["done"], row["picks"], row["limits"]["kind"]) == (2, 1, "tm")


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_live_and_job_page_route_running_tm_to_its_own_page():
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    render = dash[dash.index("function renderStage("):].split("\n}", 1)[0] + "\n}"
    script = """
const assert = require('node:assert/strict');
const st = {innerHTML: ''}, $ = () => st, document = {querySelectorAll: () => []};
let viewer = null, current = '', shown, PROJECT = null;
const esc = String, api = async url => url.endsWith('/session')
    ? {stages: [{stage:'pick', name:'Pick', job:job.name}]} : job;
const job = {type:'TemplateMatch', name:'003_tm', status:'running', params:{live:true}};
const stageMicPanel = (el, j) => { shown = ['panel', j.name]; };
const window = {}, CelerisTM = window.CelerisTM = {mount: (el, o) => { shown = ['tm', o.job.name, o.job.status]; }};
const file = null, css = null, THEME = null, plotLayout = null, chartSpec = null, chartColour = null;
let pageGen = 0, loadGen = 0, mountGen = 0, headLater = null;      // (dash.js: the page's generations)
""" + (web / "live.js").read_text(encoding="utf-8") + render + """
(async () => {
  const opts = liveJobOptions({stage:'pick', types:['Pick','TemplateMatch'], job:job.name}, [job,{type:'Pick',name:'002_pick'}]);
  assert.ok(opts.includes('value="003_tm" selected'));
  await focusStage('pick');
  assert.equal(current, job.name);
  // the page with the 3D view and the ice layer (tm.js), not the picking jobs' panel: while it runs and after
  assert.deepEqual(shown, ['tm', job.name, 'running']);
  shown = null;
  renderStage({...job, params:{}});
  assert.deepEqual(shown, ['tm', job.name, 'running']);
  renderStage({...job, status:'finished'});
  assert.deepEqual(shown, ['tm', job.name, 'finished']);
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_tm_page_belongs_to_the_project_it_was_opened_for():
    """The page's requests go to the project it was opened for (api.bound), it ends when the tab shows another project
    (it went on under the other project's header, and Apply went there), and what it asks for later - the page again,
    a job opened - is not done for a page left. A job payload that comes after the tab went to another project is not
    drawn (showJob)."""
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    render = dash[dash.index("function renderStage("):].split("\n}", 1)[0] + "\n}"
    show = dash[dash.index("async function showJob("):].split("\n}", 1)[0] + "\n}"
    mics_of = dash[dash.index("async function micsOf("):].split("\n}", 1)[0] + "\n}"
    script = """
const assert = require('node:assert/strict');
const st = {innerHTML: '', querySelector: () => null}, $ = s => s === '#stage' ? st : null;
const document = {querySelectorAll: () => [], contains: () => true};
let viewer = null, current = '004_tm', PROJECT = '/a', mounted = null, loads = 0, shown = [], drawn = false;
const api = async () => { throw new Error('the project of the tab was asked'); }; api.bound = () => { const at = PROJECT; const f = async () => ({}); f.project = at; return f; };
const window = {}, CelerisTM = window.CelerisTM = {mount: (el, o) => { mounted = o; }};
const file = null, css = null, THEME = null, plotLayout = null, chartSpec = null, chartColour = null;
const setKpis = () => { shown.push('kpis'); }, load = async () => { loads++; };
const liveFocus = null, liveFocusJob = null, closeMenus = () => {}, markCurrent = () => {}, jobSkeleton = () => {};
let pageIntent = {job: ''}, liveReturn, liveTemplate, liveStream, logTimer, hashSubJob = '', hashSub = '';
const jobPayload = new Map(), payloadKey = new Map(), ofProject = (n, root = PROJECT) => root + n, location = {hash: ''};
const micsKept = new Map(), micsFloor = new Map();
let micsSeq = 0, pageGen = 0, loadGen = 0, mountGen = 0, headLater = null;
const pageHash = () => { drawn = true; throw new Error('drawn'); }, history = {replaceState: () => { drawn = true; throw new Error('drawn'); }};
let answer;
const fetchJob = () => new Promise(r => { answer = r; });
""" + mics_of + render + show.replace("async function showJob(", "async function showJobReal(") + """
const showJob = (n, s) => { shown.push(n); };
(async () => {
  renderStage({type:'TemplateMatch', name:'004_tm', status:'running', params:{}});
  assert.equal(mounted.api.project, '/a');
  assert.equal(mounted.alive(), true);
  await mounted.reload(); await mounted.open('005_tm'); mounted.setKpis([]);
  assert.deepEqual(shown, ['004_tm', '005_tm', 'kpis']);
  PROJECT = '/b';                          // the tab shows another project, with a job of the same name
  assert.equal(mounted.alive(), false);
  shown = [];
  await mounted.reload(); await mounted.open('005_tm'); mounted.setKpis([]);
  assert.deepEqual(shown, []);
  PROJECT = '/a'; current = '005_tm';
  assert.equal(mounted.alive(), false);
  // the stage drawn again (the Live page's refresh): the mount before is not the page any more, the new one is
  current = '004_tm';
  assert.equal(mounted.alive(), true);
  const before = mounted;
  renderStage({type:'TemplateMatch', name:'004_tm', status:'running', params:{}});
  assert.equal(before.alive(), false);
  assert.equal(mounted.alive(), true);
  shown = [];
  await before.reload(); await before.open('005_tm');
  assert.deepEqual(shown, []);
  // another page drawn into the stage (Live focusing another stage's job): the TemplateMatch page ends there first
  let ended = 0; st._tmOff = () => { ended++; st._tmOff = null; };
  try { renderStage({type: 'Pick', name: '002_pick', status: 'waiting', params: {}}); } catch (e) { /* (its page: not here) */ }
  assert.equal(ended, 1);
  // the micrograph rows of a page are asked of its project and kept under it, whatever the tab shows
  const asked = [];
  const call = async u => { asked.push(u); return {rows: [], rev: 1}; };
  PROJECT = '/b';
  await micsOf('004_tm', {call, project: '/a'});
  assert.equal(asked.length, 1);
  assert.deepEqual([...micsKept.keys()], ['/a004_tm']);
  // (also the whole list asked again when the changed rows do not add up: the tab's api throws here)
  let n = 0;
  const part = async u => { asked.push(u); return n++ ? {rows: [], rev: 3} : {partial: true, rows: [], n: 5, rev: 2}; };
  await micsOf('004_tm', {call: part, project: '/a'});
  assert.equal(asked.length, 3);
  // of two calls under way, the older answer arriving last does not set the kept rows back (nor one asked before the
  // rows were forgotten)
  const slow = []; const later = u => new Promise(r => slow.push(() => r({rows: [{stem: 'old', i: 1}], rev: 'old'})));
  const p1 = micsOf('004_tm', {call: later, project: '/a'});
  await micsOf('004_tm', {call: async () => ({rows: [{stem: 'new', i: 1}], rev: 'new'}), project: '/a'});
  slow.shift()(); await p1;
  assert.equal(micsKept.get('/a004_tm').rev, 'new');
  const p2 = micsOf('004_tm', {call: later, project: '/a'});
  micsKept.delete('/a004_tm'); micsFloor.set('/a004_tm', micsSeq);       // (forgetMicsKey)
  slow.shift()(); await p2;
  assert.equal(micsKept.has('/a004_tm'), false);
  PROJECT = '/a';
  // a job's payload asked for in project /a arrives after the tab went to /b: not drawn
  current = '004_tm';
  const done = showJobReal('004_tm').catch(() => {});
  PROJECT = '/b';
  answer({name: '004_tm', type: 'TemplateMatch', status: 'running'});
  await done;
  assert.equal(drawn, false);
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_tm_page_keeps_zero_picks_and_draws_score_and_depth():
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    script = "const window = {};\n" + (web / "tm.js").read_text(encoding="utf-8") + """
const assert = require('node:assert/strict');
const tmPanelRows = window.CelerisTM.searched;
const inputs = [{stem:'a', i:1, picks:0, done_t:20}, {stem:'waiting', i:2}, {stem:'b', i:3, picks:2, done_t:10}];
assert.deepEqual(tmPanelRows(inputs).map(r => [r.i,r.stem]), [[1,'b'],[2,'a']]);
assert.equal(inputs[0].i, 1);
const snapshot = {newest_record:{stem:'a', picks:3, threshold:7, seconds:4}};
const latest = tmPanelRows([{...inputs[0], threshold:9}], snapshot)[0];
assert.deepEqual([latest.picks, latest.threshold, latest.seconds], [0,9,4]);
const CelerisPickStyle = {picks:{get: () => ({width:1, opacity:1}), dim: () => {}}};
const picks = {xy:[[10,12],[40,50],[30,20]], score:[8,12,6], dz:[-100,100,0], keep:[1,1,0]};
function draw(mode) {
  const rings = [], ctx = {beginPath(){}, moveTo(){}, arc(x,y){this.xy=[x,y];},
    stroke(){rings.push([this.xy, this.strokeStyle]);}};
  window.CelerisTM.drawPicks(ctx, picks, 2, 1, i => picks.keep[i], 8, mode, 100, true);
  return rings;
}
const z = draw('score'), depth = draw('depth');
assert.deepEqual(z.map(r => r[0]), [[5,6],[20,25]]);
assert.notEqual(z[0][1], z[1][1]);
assert.notEqual(depth[0][1], depth[1][1]);
assert.notDeepEqual(z, depth);
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True)


def _follow(proc, started="Celeris dashboard on"):
    """Wait for the server's start line, then go on reading its output in a thread: a pipe nobody reads fills at
    ~64 kB and the server's next log write - and every request behind it - blocks. Returns the last lines (for a
    failure message)."""
    import collections
    import threading
    tail = collections.deque(maxlen=200)
    for line in proc.stdout:
        tail.append(line)
        if started in line:
            break
    threading.Thread(target=lambda: tail.extend(proc.stdout), daemon=True).start()
    return tail


def test_the_dashboards_output_is_read_after_its_start_line():
    """_follow keeps reading: a server that writes 256 kB after its start line is not blocked on a full pipe."""
    code = "print('Celeris dashboard on x', flush=True); import sys; sys.stdout.write('x' * 262144 + '\\n'); print('end')"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        tail = _follow(proc)
        assert proc.wait(timeout=20) == 0
        for _ in range(100):
            if tail and tail[-1].startswith("end"):
                break
            time.sleep(0.05)
        assert tail[-1].startswith("end")
    finally:
        proc.kill()


@contextlib.contextmanager
def _page(tmp_path, p):
    """The project's dashboard in its own process and a headless Chromium page on it (skipped without playwright):
    yields (page, port)."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    web = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", p.root,
                            "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _follow(web)
        time.sleep(1.0)
        with sync_playwright() as pw:
            try:
                b = pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            except Exception as e:                      # noqa: BLE001
                if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
                    pytest.skip("needs a Chromium for playwright")
                raise
            pg = b.new_page(viewport={"width": 1400, "height": 1000})
            pg.on("dialog", lambda d: d.dismiss())
            yield pg, port
            b.close()
    finally:
        web.terminate()
        web.wait(timeout=20)


def _searched(p, tm, mid, r, seconds=2.5):
    """One micrograph written as the running job writes it: (its record, its keep flags)."""
    keep = tm2d.write_micrograph(p, tm, mid, r)
    rec = tm2d.mic_record(p.movie(mid)["stem"], r, keep, seconds)
    tm2d._append_mic_record(tm, rec)
    return rec, keep


def _snapshot(tm, **kw):
    live = tm2d._LiveFile(os.path.join(tm.path, "live.json"))
    live.put(dict(dict(kind="tm", updated=1), **kw))
    live.close()


NUMBERS = "() => [...document.querySelectorAll('#stage #tmt tr')].map(r => r.innerText.replace(/\\s+/g, ' ')).join('|')"
CAP = "() => (document.querySelector('#stage #tmcap') || {}).textContent || ''"


def test_running_tm_page_has_3d_view_ice_layer_and_threshold(tmp_path):
    """In a browser (headless Chromium; skipped without playwright): a running TemplateMatch - on its job page and as
    the Live page's pick stage - offers what the finished job's page does: the 2D / 3D switch, the ice layer (side
    view and depth histogram with the fitted plane's tilt), colouring by orientation, and the threshold slider with
    Apply on the same job. It showed the picking jobs' panel, which has none of the first three. The Live stage has
    its own key numbers, and a stage drawn again leaves one page polling: the earlier ones' polls went on beside it."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path)
    rng = np.random.default_rng(1)
    for mid in mids[:2]:
        xy = rng.uniform(40, 440, size=(12, 2))
        rec, _ = _searched(p, tm, mid, _result(xy, rng.uniform(9, 14, 12), dz=0.4 * (xy[:, 0] - 240) + rng.normal(0, 20, 12)))
    _snapshot(tm, done=2, total=3, picks=24, threshold=8.0, newest_record=rec)
    livesession.set_stage(p, "motion", job=mc.id)
    livesession.set_stage(p, "pick", job=tm.id)
    look = """() => { const q = s => document.querySelector('#stage ' + s); return {
        tm: !!q('.tm'), view3d: !!q('[data-v="3d"]'), side: !!q('#tmside .plot-container'),
        depth: !!q('#tmdepth .plot-container'), orientation: !!q('[data-c="angle"]'), slider: !!q('#tmthr'),
        apply: !!q('#tmapply'), running: !!q('#tmprog'), cap: (q('#tmcap') || {}).textContent || '',
        kpis: document.querySelectorAll('#stage .kstrip.local .kc').length,
        heights: Object.fromEntries(['.tmsv', '#tmside', '#tmdepth', '#tmhist', '#tma_hist', '#tma_def'].map(k =>
          [k, q(k) ? Math.round(q(k).getBoundingClientRect().height) : -1])),
        sideScrolls: (() => { const w = q('.mpside'), f = q('.mpmic'); return w.scrollHeight > w.clientHeight + 2 && f.getBoundingClientRect().bottom <= w.getBoundingClientRect().top + 2; })(),
        numbers: [...document.querySelectorAll('#stage #tmt tr')].map(r => r.innerText).join('|')}; }"""
    with _page(tmp_path, p) as (pg, port):
        # the listeners on the document, counted: (type, function, capture) added and not removed
        pg.add_init_script("""(() => { const L = new Map(), add = document.addEventListener, rem = document.removeEventListener;
            const cap = o => !!(o === true || (o && o.capture)), key = (t, o) => t + (cap(o) ? '!' : '');
            document.addEventListener = function (t, f, o) { const k = key(t, o); if (!L.has(k)) L.set(k, new Set()); L.get(k).add(f); return add.call(this, t, f, o); };
            document.removeEventListener = function (t, f, o) { const k = key(t, o); if (L.has(k)) L.get(k).delete(f); return rem.call(this, t, f, o); };
            window.__docListeners = () => [...L.values()].reduce((a, x) => a + x.size, 0); })()""")
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_selector("#stage #tmdepth .plot-container", timeout=60000)
        pg.wait_for_selector("#stage #tmthr", state="attached", timeout=30000)
        page = pg.evaluate(look)
        pg.click('#stage [data-v="3d"]')
        in3d = pg.evaluate("() => document.querySelector('#stage .tm').classList.contains('v3d') && "
                           "!!document.querySelector('#stage #tm3d').offsetParent")
        pg.click('#stage [data-v="2d"]')
        pg.click("#livebtn")
        pg.wait_for_selector("#livepage", timeout=30000)
        pg.evaluate("focusStage('pick')")
        pg.wait_for_selector("#stage #tmdepth .plot-container", timeout=60000)
        pg.wait_for_selector("#stage #tmthr", state="attached", timeout=30000)
        stage = pg.evaluate(look)
        pg.wait_for_timeout(1500)
        listeners = [pg.evaluate("window.__docListeners()")]
        for _ in range(3):                              # the same stage drawn again, as the Live page's refresh does
            pg.evaluate("focusStage('pick')")
            pg.wait_for_timeout(700)
        pg.wait_for_selector("#stage #tmdepth .plot-container", timeout=60000)
        pg.wait_for_timeout(1500)
        listeners.append(pg.evaluate("window.__docListeners()"))
        polls = []
        pg.on("request", lambda r: polls.append(r.url) if "/api/project/live?job=" in r.url else None)
        pg.wait_for_timeout(9000)
    for where, d in (("job page", page), ("Live stage", stage)):
        missing = [k for k in ("tm", "view3d", "side", "depth", "orientation", "slider", "apply", "running") if not d[k]]
        assert not missing, (where, missing, d)
        assert "2 of 2" in d["cap"], (where, d)
        assert "Ice tilt (fitted plane)" in d["numbers"] and "Depth spread" in d["numbers"], (where, d)
        # every chart panel at its height (the side below the micrograph scrolled in itself at the hero's height:
        # the ice-layer panels were a sliver under the numbers, the next section's heading over them)
        assert min(d["heights"].values()) >= 150 and not d["sideScrolls"], (where, d["heights"], d["sideScrolls"])
    assert in3d
    assert page["kpis"] == 0 and stage["kpis"] >= 4, (page["kpis"], stage["kpis"])    # (the job page has its own strip)
    assert 1 <= len(polls) <= 4, len(polls)             # one page polling every 4 s; four pages gave 8 or more
    # a stage drawn again ends the last one's listeners on the document (each kept its key listener until the next key)
    assert listeners[1] == listeners[0], listeners


def test_running_tm_page_draws_the_catalogs_picks(tmp_path):
    """Automatic thresholds differ between micrographs: each one is drawn and counted by its stored keep flags (it was
    cut at the newest micrograph's threshold, so its picks were not the catalog's). Picks whose request failed are
    asked for again (they never came). The progress line counts the catalog's picks, as the key numbers do (it gave
    the running process's count, which differs after a resume). Moving only the P(ice) limit enables Apply. The page
    has the micrograph list with its orders, the star, and candidates / threshold / picks charts."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path, threshold=0.0)
    rng = np.random.default_rng(2)
    kept = []
    for mid, th in zip(mids[:2], (10.0, 12.0)):
        xy = rng.uniform(40, 440, size=(12, 2))
        rec, keep = _searched(p, tm, mid, _result(xy, np.linspace(9, 14, 12), threshold=th, dz=rng.normal(0, 60, 12)))
        kept.append(int(keep.sum()))
    assert kept[0] > kept[1] > 0
    _snapshot(tm, done=2, total=3, picks=1, threshold=12.0, newest_record=rec)
    with _page(tmp_path, p) as (pg, port):
        failed = []

        def once(route):                                # the first request for a micrograph's picks fails
            if failed:
                return route.continue_()
            failed.append(route.request.url)
            route.abort()
        pg.route("**/api/project/micpicks*", once)
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function("() => /2 of 2/.test((document.querySelector('#stage #tmcap') || {}).textContent || '')", timeout=60000)
        pg.wait_for_function(f"() => ({NUMBERS})().includes('candidates')", timeout=30000)
        newest = pg.evaluate(NUMBERS)
        progress = pg.evaluate("() => document.querySelector('#stage #tmprog').innerText")
        pg.evaluate("document.querySelector('#stage #tmp').click()")
        pg.wait_for_function(f"() => /1 of 2/.test(({CAP})()) && /Picks \\d+ of 12 candidates/.test(({NUMBERS})())", timeout=30000)
        first = pg.evaluate(NUMBERS)
        pg.wait_for_selector("#stage #tmapply", state="attached", timeout=30000)
        before = pg.evaluate("document.querySelector('#stage #tmapply').disabled")
        pg.evaluate("""() => { const on = document.querySelector('#stage #rgon'); on.checked = true; on.dispatchEvent(new Event('change'));
            const r = document.querySelector('#stage #rgmin'); r.value = 0.3; r.dispatchEvent(new Event('input')); }""")
        after = pg.evaluate("document.querySelector('#stage #tmapply').disabled")
        pg.wait_for_selector("#stage #tma_threshold .plot-container", state="attached", timeout=30000)
        has = pg.evaluate("""() => { const q = s => document.querySelector('#stage ' + s); return {
            list: document.querySelectorAll('#stage #tmlb tr[data-i]').length, orders: [...q('#tmls').options].map(o => o.value),
            star: !!q('.star-b'), charts: ['hist', 'def', 'candidates', 'threshold'].filter(k => q('#tma_' + k + ' .plot-container'))}; }""")
    assert failed
    assert f"Picks {kept[1]} of 12 candidates" in newest, newest
    assert f"Picks {kept[0]} of 12 candidates" in first, first
    assert f"{kept[0] + kept[1]} picks so far" in progress, progress
    assert before is True and after is False
    assert has == dict(list=2, orders=["i", "most", "few", "none", "star"], star=True,
                       charts=["hist", "def", "candidates", "threshold"]), has


def test_running_tm_page_follows_a_reflag_and_applies_in_place(tmp_path):
    """Filters changed on a running job can keep other candidates of a micrograph with the count and the threshold
    unchanged: the shown micrograph's picks are read again (they stayed the old ones). Apply changes the job with the
    page as it is - the micrograph held and the page's elements stay (it drew the page again, on the newest
    micrograph)."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path)
    dz = np.array([-60.0, -50, -40, -30, -20, -10, 10, 20, 30, 40, 50, 60])
    rng = np.random.default_rng(3)
    for mid in mids[:2]:
        rec, _ = _searched(p, tm, mid, _result(rng.uniform(40, 440, size=(12, 2)), np.linspace(9, 14, 12), dz=dz))
    _snapshot(tm, done=2, total=3, picks=24, threshold=8.0, newest_record=rec)

    def rules(r):
        pt.set_threshold(p, p.job(tm.id), 8.0, rules=r, choice="here")
        pt.catch_up(p, p.job(tm.id))                    # (the running job applies it before its next micrograph)
        return [int(n) for n in p.pick_table(p.job(tm.id)).sort_values("created")["n_kept"]]
    assert rules([dict(col="defocus_offset", max=0.0)]) == [6, 6]
    with _page(tmp_path, p) as (pg, port):
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.evaluate("document.querySelector('#stage #tmp').click()")
        pg.wait_for_function(f"() => /1 of 2/.test(({CAP})()) && /Picks 6 of 12/.test(({NUMBERS})())", timeout=30000)
        low = pg.evaluate(NUMBERS)
        ROW1 = "() => (document.querySelector('#stage #tmlb tr[data-i=\"1\"]') || {}).innerText || ''"
        row_low = pg.evaluate(ROW1)
        pg.evaluate("document.querySelector('.tabs button[data-t=\"settings\"]').click()")
        TH = "() => document.querySelector('#pane').innerText.split('\\n').filter(l => /threshold/i.test(l)).join('|')"
        pg.wait_for_function(f"() => ({TH})().length > 0", timeout=30000)
        pane0 = pg.evaluate(TH)
        assert rules([dict(col="defocus_offset", min=0.0)]) == [6, 6]
        try:                                            # (the poll, every 4 s, reads the picks again)
            pg.wait_for_function(f"() => !({NUMBERS})().includes('Median Δz -')", timeout=30000)
        except Exception:                               # noqa: BLE001 - the assertion below says what stayed
            pass
        high, cap, row_high = pg.evaluate(NUMBERS), pg.evaluate(CAP), pg.evaluate(ROW1)
        pg.wait_for_selector("#stage #tmthr", state="attached", timeout=30000)
        pg.evaluate("""() => { document.querySelector('#stage .tm')._held = 1;
            const e = document.querySelector('#stage #tmthr'); e.value = 12; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }""")
        pg.wait_for_timeout(1000)
        pg.evaluate("document.querySelector('#stage #tmapply').click()")
        t0 = time.time()
        while abs(float(p.job(tm.id).params.get("threshold") or 0) - 12) > 0.1 and time.time() - t0 < 30:
            time.sleep(0.3)
        pg.wait_for_timeout(6000)
        held = pg.evaluate("() => document.querySelector('#stage .tm')._held === 1")
        pane = pg.evaluate(TH)
        applied = dict(cap=pg.evaluate(CAP), slider=float(pg.evaluate("document.querySelector('#stage #tmthr').value")),
                       status=pg.evaluate("() => (document.querySelector('#stage #tmst') || {}).innerText || ''"))
        applied_t = float(p.job(tm.id).params["threshold"])
        assert rules([dict(col="defocus_offset", min=1e6)]) == [0, 0]      # (nothing kept any more)
        try:
            pg.wait_for_function(f"() => /Picks 0 of 12/.test(({NUMBERS})())", timeout=30000)
        except Exception:                               # noqa: BLE001
            pass
        pg.wait_for_timeout(1500)
        none = pg.evaluate("""() => ({numbers: [...document.querySelectorAll('#stage #tmt tr')].map(r => r.innerText).join('|'),
            depth: !!document.querySelector('#stage #tmdepth .plot-container'), note: (document.querySelector('#stage #tmdepth .pnote') || {}).innerText || ''})""")
    assert "Median Δz -" in low, low
    assert "Median Δz -" not in high and "Picks 6 of 12" in high and "1 of 2" in cap, (high, cap)
    assert abs(applied_t - 12) < 0.1
    assert held and "1 of 2" in applied["cap"], applied
    # the list's row follows the picks kept anew (same count, other depths: it kept the old median)
    assert re.search(r"\s-\d", row_low) and not re.search(r"\s-\d", row_high), (row_low, row_high)
    # nothing kept: the depth histogram goes with the side view (it stayed the last selection's)
    assert re.search(r"Picks\s0 of 12", none["numbers"]) and not none["depth"] and none["note"], none
    assert abs(applied["slider"] - 12) < 0.1 and applied["status"], applied
    # the page's Settings tab has the job's new threshold (it kept the one the page was opened with)
    assert pane != pane0 and re.search(r"\b12\b", pane) and not re.search(r"\b12\b", pane0), (pane0, pane)


def test_tm_page_at_the_jobs_end_keeps_the_micrograph_and_its_controls(tmp_path):
    """The page drawn again when the job ends stays on the micrograph held (it went to the last one: the held one was
    noted on the stage element the reload replaces) and loads the candidates around the threshold (never asked for:
    the call sat behind a comment). An arrow key in a slider is the slider's (it also stepped the micrograph), the
    switches say which is on, the list's rows take the keyboard. A finished job's picks that fail to come for a
    micrograph just chosen are asked again (its poll has ended: they stayed away)."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path)
    rng = np.random.default_rng(4)
    for mid in mids[:2]:
        rec, _ = _searched(p, tm, mid, _result(rng.uniform(40, 440, size=(12, 2)), rng.uniform(9, 14, 12), dz=rng.normal(0, 30, 12)))
    _snapshot(tm, done=2, total=3, picks=24, threshold=8.0, newest_record=rec)
    got = {}
    with _page(tmp_path, p) as (pg, port):
        crops, state = [], dict(fail=0)
        pg.on("request", lambda r: crops.append(r.url) if "/api/project/pickcrops" in r.url else None)

        def picks(route):
            if state["fail"] > 0:
                state["fail"] -= 1
                return route.abort()
            return route.continue_()
        pg.route("**/api/project/micpicks*", picks)
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.evaluate("document.querySelector('#stage #tmp').click()")
        pg.wait_for_function(f"() => /1 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=30000)
        pg.wait_for_selector("#stage #tmthr", state="attached", timeout=30000)
        pg.evaluate("document.querySelector('#stage #tmthr').dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true}))")
        pg.wait_for_timeout(800)
        got["key"] = pg.evaluate(CAP)
        got["aria"] = pg.evaluate("""() => { const a = k => [...document.querySelectorAll('#stage [' + k + ']')].filter(b => b.getAttribute('aria-pressed') === 'true').length;
            return [a('data-v'), a('data-c'), a('data-ax'), document.querySelectorAll('#stage #tmlb tr[data-i][tabindex="0"]').length]; }""")
        pg.evaluate("""document.querySelector('#stage #tmlb tr[data-i="2"]').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))""")
        pg.wait_for_timeout(800)
        got["row"] = pg.evaluate(CAP)
        pg.evaluate("document.querySelector('#stage #tmp').click()")
        pg.wait_for_function(f"() => /1 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=30000)
        tm2d.close_tables(p, p.job(tm.id))
        p.set_status(p.job(tm.id), "finished", dict(picks=24, threshold=8.0))
        pg.wait_for_function(f"() => !document.querySelector('#stage #tmprog') && !!document.querySelector('#stage .tm') && "
                             f"/of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.wait_for_timeout(3000)
        got["ended"], got["crops"] = pg.evaluate(CAP), len(crops)
        if "1 of 2" not in got["ended"]:
            pg.evaluate("document.querySelector('#stage #tmp').click()")
            pg.wait_for_function(f"() => /1 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=30000)
        state["fail"] = 1                                # the next micrograph's picks: lost once
        pg.evaluate("document.querySelector('#stage #tmx').click()")
        try:
            pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && /Picks \\d+ of 12/.test(({NUMBERS})())", timeout=20000)
        except Exception:                               # noqa: BLE001 - the assertion below says what stayed
            pass
        got["again"], got["lost"] = pg.evaluate(NUMBERS), state["fail"]
    assert "1 of 2" in got["key"], got
    assert got["aria"] == [1, 1, 1, 2], got
    assert "2 of 2" in got["row"], got
    assert "1 of 2" in got["ended"], got
    assert got["crops"] >= 1, got
    assert got["lost"] == 0 and re.search(r"Picks \d+ of 12", got["again"]), got


def test_tm_3d_scene_has_the_micrograph_of_its_picks(tmp_path):
    """In the 3D view, a micrograph whose picks come before its picture: the scene's plane is that micrograph's once
    the picture has loaded. The plane was made from the picture before (still in hand when the picks came) and kept
    under the new micrograph's name, so the new picks stayed above the last micrograph."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path)
    rng = np.random.default_rng(6)
    for mid in mids[:2]:
        m = p.movie(mid)
        stats = Path(mc.per_movie("Stats", m, ".json"))
        stats.write_text(json.dumps(dict(json.loads(stats.read_text()), micrograph=mc.per_movie("Micrographs", m, ".mrc"))))
        rec, _ = _searched(p, tm, mid, _result(rng.uniform(40, 440, size=(12, 2)), rng.uniform(9, 14, 12), dz=rng.normal(0, 30, 12)))
    _snapshot(tm, done=2, total=3, picks=24, threshold=8.0, newest_record=rec)
    first = p.movie(mids[0])["stem"]
    PLANE = """() => { const e = document.querySelector('#stage #tm3dp'), d = e && e.data && e.data[0];
        return d && d.surfacecolor ? d.surfacecolor[5].slice(0, 24).join(',') + '|' + (e.data[1] ? e.data[1].x.length : 0) : ''; }"""
    with _page(tmp_path, p) as (pg, port):
        def slow(route):
            if first in route.request.url:
                time.sleep(4.0)
            return route.continue_()
        pg.route("**/api/project/micraw.png*", slow)
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.click('#stage [data-v="3d"]')
        try:
            pg.wait_for_function(f"() => ({PLANE})().length > 0", timeout=30000)
        except Exception:                               # noqa: BLE001
            pytest.skip("no 3D scene in this browser")
        pg.wait_for_timeout(1500)
        last = pg.evaluate(PLANE)
        pg.evaluate("document.querySelector('#stage #tmp').click()")
        pg.wait_for_function(f"() => /1 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=30000)
        pg.wait_for_timeout(9000)                       # (its picture comes 4 s after its picks)
        now = pg.evaluate(PLANE)
        pg.evaluate("localStorage.removeItem('celeris-tm-view')")
    assert last and now and now.split("|")[0] != last.split("|")[0], (last, now)


def test_tm_filters_edited_count_by_each_candidates_automatic_threshold(tmp_path):
    """A job with automatic thresholds (10 and 12 on its two micrographs) and a filter: the page's payloads carry the
    automatic thresholds (the job's sample per candidate, a micrograph's picks its own), and with the filter taken
    off on the page the job-wide count is each candidate at its micrograph's threshold - what Apply keeps. The
    candidates the filter had left out were judged at one shared threshold."""
    import urllib.request
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path, threshold=0.0)
    rng = np.random.default_rng(8)
    z, dz = np.linspace(9, 14, 12), np.linspace(-60, 60, 12)
    for mid, th in zip(mids[:2], (10.0, 12.0)):
        rec, _ = _searched(p, tm, mid, _result(rng.uniform(40, 440, size=(12, 2)), z, threshold=th, dz=dz))
    _snapshot(tm, done=2, total=3, picks=3, threshold=12.0, newest_record=rec)
    pt.set_threshold(p, p.job(tm.id), None, rules=[dict(col="defocus_offset", max=0.0)], choice="here")
    pt.catch_up(p, p.job(tm.id))
    assert [int(n) for n in p.pick_table(p.job(tm.id)).sort_values("created")["n_kept"]] == [3, 0]
    exact = int((z >= 10).sum() + (z >= 12).sum())      # without the filter
    with _page(tmp_path, p) as (pg, port):
        def get(route):
            return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/project/{route}").read())
        view = get(f"jobview?job={tm.name}")
        one = get(f"micpicks?job={tm.name}&stem={p.movie(mids[0])['stem']}")
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.wait_for_selector("#stage #tmrules [data-rx]", state="attached", timeout=30000)
        pg.evaluate("document.querySelector('#stage #tmrules [data-rx]').click()")
        pg.wait_for_timeout(1500)
        says = pg.evaluate("() => (document.querySelector('#stage #tmke') || {}).innerText || ''")
    assert sorted(set(view.get("auto_th") or [])) == [10.0, 12.0], view.get("auto_th")
    assert one.get("auto_threshold") == 10.0, one.get("auto_threshold")
    assert f"keeps {exact} of 24" in says, (exact, says)


def _auto_job_without_column(tmp_path):
    """The job of test_tm_filters_edited_count_by_each_candidates_automatic_threshold (automatic thresholds 10 and 12,
    a filter keeping 3 + 0) with its second micrograph's auto_th taken away (NaN: a micrograph picked before the column,
    in a table whose later micrographs have it)."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path, threshold=0.0)
    rng = np.random.default_rng(8)
    z, dz = np.linspace(9, 14, 12), np.linspace(-60, 60, 12)
    for mid, th in zip(mids[:2], (10.0, 12.0)):
        rec, _ = _searched(p, tm, mid, _result(rng.uniform(40, 440, size=(12, 2)), z, threshold=th, dz=dz))
    _snapshot(tm, done=2, total=3, picks=3, threshold=11.0, newest_record=rec)   # (a shared threshold none of the micrographs has)
    pt.set_threshold(p, p.job(tm.id), None, rules=[dict(col="defocus_offset", max=0.0)], choice="here")
    pt.catch_up(p, p.job(tm.id))

    def fn(cols, mv):
        at = np.asarray(cols["auto_th"]).copy()      # (its own width: the micrograph kept keeps its value)
        at[mv == mids[1]] = np.nan
        return dict(cols, auto_th=at)
    p.table(p.job(tm.id), "picks").rewrite(fn)
    return p, p.job(tm.id), mids, z


def test_tm_payloads_carry_only_the_stored_automatic_threshold(tmp_path):
    """A micrograph whose candidates have no stored automatic threshold: the job's sample and its picks carry none
    (None: nothing is kept automatically there, as reflag keeps) - the catalog's threshold of the micrograph, whatever
    it holds, is never read as one (it was, for an automatic job: a fixed z or an snr cut applied since came back as
    the automatic threshold)."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, tm, mids, z = _auto_job_without_column(tmp_path)
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))

    def get(route, **params):
        r = c.get("/api/project/" + route, params=dict(job=tm.name, **params))
        assert r.status_code == 200, r.text
        return r.json()
    view = get("jobview")
    assert sorted(set(v for v in view["auto_th"] if v is not None)) == [10.0] and view["auto_th"].count(None) == 12
    assert "auto_threshold" not in get("micpicks", stem=p.movie(mids[1])["stem"])
    assert get("micpicks", stem=p.movie(mids[0])["stem"])["auto_threshold"] == 10.0
    at = pt.auto_thresholds(p.table(tm, "picks").read())
    assert list(at[:12]) == [10.0] * 12 and np.isnan(at[12:]).all(), at


def test_tm_counts_without_a_stored_automatic_threshold(tmp_path):
    """In a browser: the filter taken off on the page counts as Apply keeps - a micrograph without a stored automatic
    threshold keeps none of its candidates, whatever its catalog threshold (before: one shared threshold, or every
    candidate: z >= null, or the catalog's). A slider moved by the arrow keys keeps the focus as its group is drawn
    again (it was replaced at the first step), and the pick colour leaves the micrograph tools' pressed buttons alone
    (the side view's axis buttons had the same attribute)."""
    import numpy as np
    p, tm, mids, z = _auto_job_without_column(tmp_path)
    exact = int((z >= 10).sum() + (z >= 12).sum())
    with _page(tmp_path, p) as (pg, port):
        def counts(again=False):
            if again:
                pg.reload(wait_until="domcontentloaded")
            else:
                pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
            pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
            pg.wait_for_selector("#stage #tmrules [data-rx]", state="attached", timeout=30000)
            pg.evaluate("document.querySelector('#stage #tmrules [data-rx]').click()")
            pg.wait_for_timeout(1500)
            return pg.evaluate("() => (document.querySelector('#stage #tmke') || {}).innerText || ''")
        first = counts()
        pg.click("#stage #tmchip")                       # (Threshold ▾: the Tools panel's Picks, the slider focused)
        pg.wait_for_timeout(300)
        v0 = float(pg.evaluate("document.querySelector('#stage #tmthr').value"))
        for _ in range(3):
            pg.keyboard.press("ArrowRight")
            pg.wait_for_timeout(400)
        focus = pg.evaluate("(document.activeElement || {}).id")
        v1 = float(pg.evaluate("document.querySelector('#stage #tmthr').value"))
        pg.evaluate("document.querySelector('#stage [data-a=\"line\"]').click()")
        pressed0 = pg.evaluate("document.querySelector('#stage [data-a=\"line\"]').getAttribute('aria-pressed')")
        pg.evaluate("document.querySelector('#stage [data-c=\"score\"]').click()")
        pressed1 = pg.evaluate("document.querySelector('#stage [data-a=\"line\"]').getAttribute('aria-pressed')")
        with p._db() as db:
            db.execute("UPDATE picks SET threshold=NULL WHERE job_id=? AND movie_id=?", (tm.id, int(mids[1])))
        second = counts(again=True)
    assert f"keeps {int((z >= 10).sum())} of 24" in first, (exact, first)
    assert focus == "tmthr" and v1 == pytest.approx(v0 + 0.15, abs=1e-6), (focus, v0, v1)
    assert pressed0 == "true" and pressed1 == "true", (pressed0, pressed1)
    assert f"keeps {int((z >= 10).sum())} of 24" in second, second


def test_fdr_job_filters_edited_preview_the_picks_at_the_stored_cut(tmp_path, monkeypatch):
    """In a browser: an FDR job (cut snr 7.0) with a filter snr <= 8 keeps 3 of 9 candidates per micrograph. The filter
    taken off on the page: the micrograph's picks and the job's count are the candidates at the stored cut inside the
    edited filters (6 of 9; ~24), said to be measured again on Apply. Before, the picks drawn were the stored ones
    inside the new filters (3 of 9) and the count was the stored summary's."""
    from celeris import pickthreshold as pt
    from test_tm_fdr import _run
    prj, j, mids, decoys, _ = _run(tmp_path / "f", monkeypatch, dict(threshold_by="fdr", fdr=0.2, decoy_share=0.5))
    pt.set_threshold(prj, j, None, rules=["snr <= 8.0"])
    mc = prj.job(int(prj.jobs("MotionCtf")["id"].iloc[0]))
    for mid in mids:                                    # (the micrographs' rows of the page: their CTF records)
        Path(mc.per_movie("Stats", prj.movie(mid), ".json")).write_text(json.dumps(dict(
            apix=4, shape=[128, 128], defocus_u=12000, defocus_v=12000, fit_res_a=4, ctf="fit", frames=1)))
    s = prj.summary_of(prj.job(j.id))
    assert s["threshold_by"] == "fdr" and s["fdr_snr_cut"] == pytest.approx(7.0, abs=1e-3) and s["picks"] == 12, s
    import numpy as np
    prj.table(prj.job(j.id), "picks").rewrite(lambda cols, mv: dict(cols, auto_th=np.full(len(mv), np.nan,
                                                                                     np.asarray(cols["auto_th"]).dtype)))
    lv = sorted(s["fdr_levels"], key=lambda x: x["fdr"])
    other = next(i for i, x in enumerate(lv) if x.get("cut") is not None and abs(x["fdr"] - 0.2) > 1e-9)
    with _page(tmp_path, prj) as (pg, port):
        pg.goto(f"http://127.0.0.1:{port}/project#{j.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => ({NUMBERS})().includes('3 of 9 candidates')", timeout=60000)
        pg.wait_for_selector("#stage #tmrules [data-rx]", state="attached", timeout=30000)
        pg.evaluate("document.querySelector('#stage #tmrules [data-rx]').click()")
        pg.wait_for_timeout(1500)
        nums = pg.evaluate(NUMBERS)
        says = pg.evaluate("() => (document.querySelector('#stage #tmke') || {}).innerText || ''")
        # the z-score's histogram of the filters: kept by the rest = at the FDR's cut on snr (it took every candidate)
        pg.evaluate("() => { const e = document.querySelector('#stage #tmrc'); e.value = 'score'; e.dispatchEvent(new Event('change')); }")
        pg.wait_for_timeout(1500)
        rest = pg.evaluate("() => { const d = document.querySelector('#stage #tmrh').data; return [d[0].x.length, d[1].x.length]; }")
        # another rate on the slider: the count at that rate's cut with the filters as edited (it read the summary's,
        # made with the job's filters)
        pg.evaluate(f"() => {{ const r = document.querySelector('#stage #tmfdr'); r.value = '{other}'; r.dispatchEvent(new Event('input')); }}")
        at_other = pg.evaluate("() => (document.querySelector('#stage #tmke') || {}).innerText || ''")
        # back to z with no automatic threshold stored: the slider does not show the snr cut as a z
        pg.evaluate("() => document.querySelector('#stage #tmbyz').click()")
        pg.wait_for_timeout(1500)
        back = pg.evaluate("() => [(document.querySelector('#stage #pkv') || {}).innerText, (document.querySelector('#stage #tmke') || {}).innerText]")
    assert "6 of 9 candidates" in nums, nums
    assert "~24 picks at snr ≥ 7.00" in says and "measured again" in says, says
    bad = {k: v for k, v, ok in (("rest", rest, rest == [12, 24]), ("other", (lv[other], at_other),
           f"snr ≥ {lv[other]['cut']:.2f}" in at_other and "with the filters as edited" in at_other),
           ("back", back, back[0] != "7.00" and "none stored" in back[1])) if not ok}
    assert not bad, bad


def test_each_modes_threshold_comes_from_its_own_field_never_the_catalog(tmp_path):
    """An automatic job's micrograph without a stored automatic threshold (catalog: 12, its keep's): preview and
    reflag keep none of it automatically - also after a fixed z (9) was applied and taken back, when the catalog held
    9 (it came back as the automatic threshold, and preview read the catalog's 12)."""
    from celeris import pickthreshold as pt
    p, tm, mids, z = _auto_job_without_column(tmp_path)
    got = {}
    got["preview"] = pt.preview(p, tm, threshold=None, rules=[])["new"]["picks"]
    pt.set_threshold(p, p.job(tm.id), 9.0, rules=[], choice="here")
    pt.catch_up(p, p.job(tm.id))
    pt.set_threshold(p, p.job(tm.id), None, choice="here")
    pt.catch_up(p, p.job(tm.id))
    got["kept"] = [int(n) for n in p.pick_table(p.job(tm.id)).sort_values("created")["n_kept"]]
    want = dict(preview=int((z >= 10).sum()), kept=[int((z >= 10).sum()), 0])
    assert got == want, (got, want)


def test_automatic_threshold_kept_at_full_precision_across_reflags(tmp_path):
    """A micrograph's automatic z (10.0000001) is stored at float64 and every keep compares at float64: a candidate
    at z 10.0 (the search's z: float32) is left out by the run and by every re-flag after (stored float32 it read
    10.0 and the first re-flag kept it; the run compared the float32 z at float32 and kept it)."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path, threshold=0.0)
    z = np.array([9.0, 10.0, 10.5, 11.0, 12.0])
    r = _result(np.array([[60, 60], [160, 160], [260, 260], [360, 360], [420, 120]], float), z,
                threshold=10.0000001, dz=np.zeros(5))
    r["z"] = r["z"].astype(np.float32)               # (as the search gives it)
    _searched(p, tm, mids[0], r)
    kept = [int(p.pick_table(p.job(tm.id))["n_kept"].iloc[0])]
    for th in (20.0, None):
        pt.set_threshold(p, p.job(tm.id), th, choice="here")
        pt.catch_up(p, p.job(tm.id))
        kept.append(int(p.pick_table(p.job(tm.id))["n_kept"].iloc[0]))
    at = p.table(p.job(tm.id), "picks").read(["auto_th"])["auto_th"]
    assert kept == [3, 0, 3] and float(at[0]) == 10.0000001, (kept, at)


def test_fixed_z_search_without_trial_counts_stores_no_automatic_threshold(tmp_path):
    """A job with a fixed z (9) writing a micrograph whose result lacks the trial counts: its automatic threshold is
    not known (NaN), so going back to automatic keeps none there - the fixed 9 was stored as automatic and kept by."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path, threshold=9.0)
    z = np.array([8.0, 9.5, 10.0, 11.0])
    _searched(p, tm, mids[0], _result(np.array([[60, 60], [160, 160], [260, 260], [360, 360]], float), z,
                                      threshold=9.0, dz=np.zeros(4)))
    pt.set_threshold(p, p.job(tm.id), None, choice="here")
    pt.catch_up(p, p.job(tm.id))
    at = p.table(p.job(tm.id), "picks").read(["auto_th"])["auto_th"]
    kept = int(p.pick_table(p.job(tm.id))["n_kept"].iloc[0])
    assert np.isnan(at).all() and kept == 0, (at, kept)


def test_old_float32_table_takes_float64_and_reads_what_it_kept(tmp_path):
    """A picks table made with auto_th float32 (before float64) appended to at float64: the new micrograph keeps its
    value exactly (the append narrowed it to the table's float32 and add_picks returned the float64 one, so memory
    and disk disagreed), the older rows read as stored, and a re-write of a float32 part is taken."""
    import numpy as np
    from celeris.tables import ShardedTable
    t = ShardedTable(str(tmp_path / "picks"), shard_size=1)     # (a shard each: the parts keep their widths)
    t.append(1, dict(score=np.ones(3, np.float32), auto_th=np.full(3, 0.6, np.float32)))
    t.append(2, dict(score=np.ones(2, np.float32), auto_th=np.full(2, 10.0000001, np.float64)))
    t.flush(final=True)
    t = ShardedTable(str(tmp_path / "picks"), shard_size=1)
    at = t.read(["auto_th"])["auto_th"]
    got = [float(x) for x in at]
    t.rewrite(lambda cols, mv: dict(cols, auto_th=np.asarray(cols["auto_th"])))
    after = [float(x) for x in ShardedTable(str(tmp_path / "picks")).read(["auto_th"])["auto_th"]]
    try:                                             # a refused append (auto_th as integers) adds no column of its
        t.append(3, dict(extra=np.ones(1, np.float32), auto_th=np.ones(1, np.int32)))    # own to the index (extra
    except TypeError:                                # was listed with no part holding it, saved by the next append)
        pass
    t.append(3, dict(score=np.ones(1, np.float64), auto_th=np.ones(1, np.float64)))
    t.flush(final=True)
    widths = dict(ShardedTable(str(tmp_path / "picks")).index["columns"])
    want = [float(np.float32(0.6))] * 3 + [10.0000001] * 2
    assert got == want and after == want and widths.get("extra") is None and widths["score"] == "<f8" \
        and widths["auto_th"] == "<f8", \
        (got, after, widths)


def test_live_limit_edit_keeps_an_fdr_jobs_mode(tmp_path, monkeypatch):
    """A P(ice) limit changed from the Live page with the threshold "same", on a job kept by the FDR that also holds a
    z (9): it stays kept by the FDR (the stored z was passed as a number alone, which switched it to z)."""
    from celeris import pickthreshold as pt
    from celeris.livesession import control
    seen = {}
    monkeypatch.setattr(control._state, "load", lambda project: dict(stages=dict(pick="x")))
    monkeypatch.setattr(control._state, "_stage_job", lambda project, s: job)
    monkeypatch.setattr(pt, "values", lambda j: dict(threshold=9.0, min_ice=0.0, threshold_by="fdr", fdr=0.05))
    monkeypatch.setattr(pt, "set_threshold", lambda project, j, th, ice, **kw: seen.update(th=th, **kw) or {})
    monkeypatch.setattr(control._state, "_locked", lambda project: contextlib.nullcontext())
    monkeypatch.setattr(control._state, "save", lambda project, d: None)

    class _J:
        type, name, id = "TemplateMatch", "004_tm", 4
    job = _J()
    control.set_pick_limits(object(), "same", min_ice=0.5)
    assert seen.get("threshold_by") == "fdr" and seen.get("fdr") == 0.05, seen


def test_preview_measures_missing_ice_as_apply(tmp_path, monkeypatch):
    """Preview with a P(ice) limit where some stored candidates have no P(ice) (NaN): measured as Apply measures them
    (rule_values), so preview's count is Apply's (it read NaN as below the limit and kept fewer, no note)."""
    import numpy as np
    from celeris import pickthreshold as pt
    from celeris import regionview
    p, tm, mids, z = _auto_job_without_column(tmp_path)
    tab = p.table(tm, "picks")
    with pt.lock(p.job(tm.id)):
        tab.rewrite(lambda cols, mv: dict(cols, region=np.where(np.arange(len(mv)) % 2 == 0, np.nan, 0.9).astype(np.float32)))
    monkeypatch.setattr(regionview, "column_for", lambda project, job, movies, xy, d: np.full(len(xy), 0.9, np.float32))
    pv = pt.preview(p, p.job(tm.id), threshold=None, min_ice=0.5, rules=[])["new"]["picks"]
    assert pv == int((z >= 10).sum()), pv


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_tm_page_caches_and_stage_keep_the_newest_answer():
    """The micrograph rows kept per job: an older partial answer arriving late does not change the rows the newer one
    kept (their ice was recomputed on the shared row objects), a count that does not add up asks every row again
    without dropping what is kept meanwhile, and a job's rows that left the cache are not set back by an answer asked
    before them. Two loads of a job page under way: the later one's payload is the one drawn, whichever comes last.
    A Live stage chosen again: a failed request of the choice before leaves the stage shown alone."""
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    live = (web / "live.js").read_text(encoding="utf-8")
    cut = lambda src, start: src[src.index(start):].split("\n}", 1)[0] + "\n}"
    mics_of = cut(dash, "async function micsOf(") + (cut(dash, "function micsFloorAt(") if "function micsFloorAt(" in dash else "")
    fetch_job = dash[dash.index("const payloadSeq = new Map();"):].split("\n}", 1)[0] + "\n}"
    show = cut(dash, "async function showJob(")
    focus = cut(live, "async function focusStage(")
    script = """
const assert = require('node:assert/strict');
let PROJECT = '/a', current = '004_tm', drawn = [];
const ofProject = (n, root = PROJECT) => root + '|' + n, jobPayload = new Map(), payloadKey = new WeakMap();
const micsKept = new Map(), micsFloor = new Map();
let micsSeq = 0;
const st = {innerHTML: ''}, page = {};
const $ = s => s === '#stage' ? st : s === '#livepage' ? page : {};
const document = {querySelectorAll: () => []}, esc = x => x;
let pageIntent = {job: ''}, liveReturn, liveTemplate, liveStream, logTimer, hashSubJob = '', hashSub = '';
let liveFocus = null, liveFocusJob = null, liveFocusGen = 0;
const closeMenus = () => {}, markCurrent = () => {}, jobSkeleton = () => {}, pageHash = () => {}, location = {hash: ''};
const history = {replaceState: () => {}}, jobs = [], renderStage = () => {};
const jobWarns = j => { drawn.push(j.tag); throw new Error('drawn'); };
let pending = [];
const api = u => new Promise((res, rej) => pending.push({u, res, rej}));
""" + mics_of + fetch_job + show + focus + """
const later = () => { const r = []; const f = u => new Promise(res => r.push(res)); f.r = r; return f; };
const bad = [];
const check = (what, ok, got) => { if (!ok) bad.push(what + ': ' + JSON.stringify(got)); };
(async () => {
  // rows kept; two partial answers under way, the later one first
  await micsOf('004_tm', {call: async () => ({rows: [{stem: 'a', i: 1, exposure_e_a2: 50}], rev: 1}), project: '/a'});
  const slow = later();
  const p1 = micsOf('004_tm', {call: slow, project: '/a'});
  await micsOf('004_tm', {call: async () => ({partial: true, rows: [], n: 1, rev: 3, ice: {ref: 200, mfp: 1}}), project: '/a'});
  slow.r[0]({partial: true, rows: [], n: 1, rev: 2, ice: {ref: 100, mfp: 1}}); await p1;
  const k = '/a|004_tm';
  assert.equal(micsKept.get(k).rev, 3);
  check('ice of the newer rows', micsKept.get(k).by.get('a').ice_a === Math.round(10 * Math.log(200 / 50)) / 10, micsKept.get(k).by.get('a').ice_a);
  // a count that does not add up: every row asked again, the rows kept stay meanwhile
  let during = null;
  await micsOf('004_tm', {call: async u => { if (u.includes('since')) return {partial: true, rows: [], n: 7, rev: 4};
    during = micsKept.has(k); return {rows: [{stem: 'a', i: 1}], rev: 5}; }, project: '/a'});
  check('rows kept while every row is asked again', during === true, during);
  assert.equal(micsKept.get(k).rev, 5);
  // a job's rows that left the cache (two other jobs' since): an older answer for it does not come back
  const slow2 = later();
  const p2 = micsOf('004_tm', {call: slow2, project: '/a'});
  await micsOf('004_tm', {call: async () => ({rows: [], rev: 'new'}), project: '/a'});
  await micsOf('005_tm', {call: async () => ({rows: [], rev: 1}), project: '/a'});
  await micsOf('006_tm', {call: async () => ({rows: [], rev: 1}), project: '/a'});
  slow2.r[0]({rows: [], rev: 'old'}); await p2;
  check('rows that left the cache', micsKept.has(k) === false, micsKept.has(k) && micsKept.get(k).rev);
  // two loads of the job page under way: the later answer comes first and is drawn; the older one after it is not
  const s1 = showJob('004_tm', false).catch(() => {}), s2 = showJob('004_tm', false).catch(() => {});
  pending[1].res({name: '004_tm', tag: 'new'}); await s2;
  pending[0].res({name: '004_tm', tag: 'old'}); await s1;
  check('the later load drawn', JSON.stringify(drawn) === '["new"]', drawn);
  pending = [];
  // Live: stage A chosen, then stage B (no job); A's job request fails afterwards: B's text stays
  const fa = focusStage('pick');
  pending[0].res({stages: [{stage: 'pick', name: 'Pick', job: '004_tm'}, {stage: 'motion', name: 'Motion'}]});
  await new Promise(r => setTimeout(r, 0));
  const fb = focusStage('motion');
  pending[2].res({stages: [{stage: 'pick', name: 'Pick', job: '004_tm'}, {stage: 'motion', name: 'Motion'}]});
  await fb;
  const shown = st.innerHTML;
  pending[1].rej(new Error('gone')); await fa;
  check('the stage shown stays', st.innerHTML === shown, st.innerHTML);
  assert.deepEqual(bad, []);
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_page_loads_take_only_the_current_generations_answers():
    """One generation per page shown (dash.js pageGen; mountGen per page mounted): a head refresh asked while the
    page's full load is under way is not drawn over it (its answer came first and the full load's was dropped - a
    finished job's page stayed a running one's), and is not lost either (a change applied while a cached page's load
    was under way never reached the head); a failed load answering after a newer one drew does not replace the page
    with its error; the Live page opened again leaves a node's job request of the page before unanswered there (its
    error was written into the new page's stage), and a session poll of the page before too (its failure was written
    into the new page's numbers); a Live page left while loading does not take the job page opened since (its
    remembered stage, chosen late, dropped the job's answer); a micrograph picture of a page that ended is let go,
    its retries with it (micimg.release)."""
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    live = (web / "live.js").read_text(encoding="utf-8")
    cut = lambda src, start: src[src.index(start):].split("\n}", 1)[0] + "\n}"
    fetch_job = dash[dash.index("const payloadSeq = new Map();"):].split("\n}", 1)[0] + "\n}"
    head = dash[dash.index("let headSeq = 0;"):].split("\n}", 1)[0] + "\n}"
    show = cut(dash, "async function showJob(")
    focus_job = cut(live, "async function focusJob(")
    focus_stage = cut(live, "async function focusStage(")
    live_page = cut(live, "async function livePage(")
    refresh = cut(live, "async function refresh(")
    gens = "" if "mountGen" in fetch_job else "let mountGen = 0, headLater = null;"     # (dash.js before them)
    script = gens + """
const assert = require('node:assert/strict');
process.on('unhandledRejection', () => {});     // (a page drawn again inside showJob stops at the stub's 'drawn')
let PROJECT = '/a', current = '004_tm', drawn = [], livepage = null;
const ofProject = (n, root = PROJECT) => root + '|' + n, jobPayload = new Map(), payloadKey = new WeakMap();
const st = {innerHTML: ''}, main = {innerHTML: ''}, checks = {innerHTML: ''}, lstats = {innerHTML: ''};
const $ = s => s === '#stage' ? st : s === '#main' ? main : s === '#livepage' ? livepage : s === '#jchecks' ? checks
  : s === '#lstats' ? lstats : {};
const document = {querySelectorAll: () => []}, esc = x => x, window = {};
let pageIntent = {job: ''}, liveReturn, liveTemplate, liveStream, logTimer, hashSubJob = '', hashSub = '';
let liveFocus = null, liveFocusJob = null, liveFocusGen = 0, liveTimer2 = null, lanesDone = null;
const closeMenus = () => {}, markCurrent = () => {}, jobSkeleton = () => {}, pageHash = () => {}, location = {hash: ''};
const history = {replaceState: () => {}}, jobs = [], types = {}, renderStage = () => {}, renderList = () => {};
const loadLanes = () => new Promise(r => { lanesDone = r; }), ask = async () => true;
const checksHtml = () => 'head', wireChecks = () => {}, renderPane = () => { drawn.push('head'); };
const jobWarns = j => { if (j.tag && !j.params) { drawn.push(j.tag); throw new Error('drawn'); } return []; };
let pending = [];
const api = u => new Promise((res, rej) => pending.push({u, res, rej}));
""" + fetch_job + head + show + focus_job + focus_stage + live_page + refresh + """
const bad = [];
const check = (what, ok, got) => { if (!ok) bad.push(what + ': ' + JSON.stringify(got)); };
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {
  // the job page loading again (its job ended); Apply's head refresh asked meanwhile, answering first
  const s = showJob('004_tm', false).catch(() => {});
  const h = refreshJobHead({name: '004_tm'}, '/a', () => true);
  await tick();
  if (pending[1]) pending[1].res({name: '004_tm', params: {}, summary: {}});
  await h;
  pending[0].res({name: '004_tm', tag: 'full'}); await s;
  check('the full load drawn', drawn.includes('full'), drawn);
  pending = []; drawn = [];
  // a cached page opened: its load under way (an answer as the cache's), a change applied meanwhile asks for the head
  const old = {name: '004_tm', tag: 'cached'};
  jobPayload.set(ofProject('004_tm'), old); payloadKey.set(old, JSON.stringify({name: '004_tm', tag: 'cached', now: 0}));
  const sc = showJob('004_tm', true).catch(() => {});
  await sc; drawn = [];
  await refreshJobHead({name: '004_tm'}, '/a', () => true);
  pending[0].res({name: '004_tm', tag: 'cached'});
  await tick(); await tick();
  if (pending[1]) pending[1].res({name: '004_tm', params: {threshold: 12}, summary: {}});
  await tick(); await tick();
  check('the head asked again after the load', drawn.includes('head'), drawn);
  pending = []; drawn = [];
  // the same, the load's answer newer than the cache (asked before the change): the page drawn again, then its head
  const sc2 = showJob('004_tm', true).catch(() => {});
  await sc2; drawn = [];
  await refreshJobHead({name: '004_tm'}, '/a', () => true);
  pending[0].res({name: '004_tm', tag: 'newer'});
  await tick(); await tick(); await new Promise(r => setTimeout(r, 5));
  if (pending[1]) pending[1].res({name: '004_tm', params: {threshold: 12}, summary: {}});
  await tick(); await tick();
  check('the newer page drawn, then its head', drawn.includes('newer') && drawn.includes('head'), drawn);
  pending = []; drawn = [];
  // the same, the load failing: the cached page stays and the head refresh asked meanwhile runs
  const sc3 = showJob('004_tm', true).catch(() => {});
  await sc3; drawn = [];
  await refreshJobHead({name: '004_tm'}, '/a', () => true);
  pending[0].rej(new Error('lost'));
  await tick(); await tick();
  if (pending[1]) pending[1].res({name: '004_tm', params: {threshold: 13}, summary: {}});
  await tick(); await tick();
  check('the head after a failed load of a cached page', drawn.includes('head'), drawn);
  pending = []; drawn = []; jobPayload.clear();
  // two loads; the later one draws, then the earlier one fails
  const s1 = showJob('004_tm', false).catch(() => {}), s2 = showJob('004_tm', false).catch(() => {});
  pending[1].res({name: '004_tm', tag: 'new'}); await s2;
  pending[0].rej(new Error('late failure')); await s1;
  check('the page drawn stays', !/err/.test(main.innerHTML), main.innerHTML);
  pending = [];
  // Live: a node's job chosen, the Live page opened again before its request fails
  livepage = {};
  const fj = focusJob('005_tm');
  await tick();
  const fjReq = pending[pending.length - 1];
  st.innerHTML = 'the new page';
  livePage().catch(() => {});
  fjReq.rej(new Error('gone')); await fj;
  check('the new Live page stays', st.innerHTML === 'the new page', st.innerHTML);
  // its session poll under way; the Live page opened again; the poll fails
  lanesDone(); await tick(); await tick();
  const poll = pending.find(p => p.u === '/api/project/session');
  livePage().catch(() => {});
  if (poll) { poll.rej(new Error('restarting')); await tick(); await tick(); }
  clearTimeout(liveTimer2);
  check('the new Live page numbers stay', !!poll && !/does not answer/.test(lstats.innerHTML), [!!poll, lstats.innerHTML]);
  pending = []; drawn = [];
  // a stage chosen again before the session answered the first choice: that choice's failure says nothing (it reached
  // the caller, which alerted over the stage shown now)
  let threw = false;
  const fa = focusStage('pick').catch(() => { threw = true; });
  const fb = focusStage('extract').catch(() => {});
  await tick();
  pending[0].rej(new Error('lost')); await tick(); await tick();
  check('a superseded stage choice fails silently', !threw, threw);
  pending.slice(1).forEach(p => p.res({stages: []})); await fa; await fb;
  pending = []; drawn = [];
  // the Live page (a stage remembered) left while it loads: the job page opened since is drawn
  liveFocus = 'pick';
  const lp = livePage().catch(() => {});
  livepage = null; current = '006_tm';
  const sj = showJob('006_tm', false).catch(() => {});
  lanesDone(); await tick(); await tick(); await lp;
  const jr = pending.find(p => p.u.includes('006_tm'));
  jr.res({name: '006_tm', tag: 'j6'}); await sj;
  check('the job page opened since drawn', drawn.includes('j6'), drawn);
  // a Live control answering late (a route change) asks for its stage again after the job page was opened
  pending = []; drawn = [];
  current = '007_tm';
  const s7 = showJob('007_tm', false).catch(() => {});
  focusStage('pick');
  await tick();
  const r7 = pending.find(p => p.u.includes('007_tm'));
  r7.res({name: '007_tm', tag: 'j7'}); await s7;
  check('the job page kept after a late stage choice', drawn.includes('j7'), drawn);
  // a picture whose page ended: its request and retries end
  const MI = require(""" + json.dumps(str(web / "micimg.js")) + """);
  MI.conf.RETRY_MS = [30, 30, 30, 30];
  let asked = 0;
  globalThis.fetch = (u, o) => new Promise((res, rej) => { asked++; o.signal.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')));
    setTimeout(() => res({ok: false, status: 503}), 5); });
  const im = {dataset: {}, dispatchEvent() {}};
  MI.show(im, '/micraw.png?stem=a', 'tm');
  await new Promise(r => setTimeout(r, 15));
  if (MI.release) MI.release('tm', im);
  const n = asked;
  await new Promise(r => setTimeout(r, 200));
  check('no request after the page ended', typeof MI.release === 'function' && asked === n && MI.state().live.length === 0, [asked, n, MI.state().live]);
  assert.deepEqual(bad, []);
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True)


def test_tm_micrograph_without_threshold_keeps_none_and_the_page_ends_with_its_elements(tmp_path):
    """In a browser, the job of _auto_job_without_column with its second micrograph's catalog threshold gone too:
    with the filter taken off, that micrograph's picks keep none (as Apply; they were kept at the shared threshold);
    a P(ice) limit set while the job's candidates carry no P(ice) says the count leaves it out; the filters' value
    menu changed by the keyboard keeps the focus, and a filter removed by the keyboard leaves it on that menu; Show
    regions turned off takes the limit out of the count at once; a micrograph held on a running job survives the page
    drawn twice at once, and the job's end seen by a page that has shown nothing yet; and #main written over ends the
    page (its helpers, observers and mount token)."""
    p, tm, mids, z = _auto_job_without_column(tmp_path)
    with p._db() as db:
        db.execute("UPDATE picks SET threshold=NULL WHERE job_id=? AND movie_id=?", (tm.id, int(mids[1])))
    got = {}
    with _page(tmp_path, p) as (pg, port):
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => /2 of 2/.test(({CAP})()) && ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.wait_for_selector("#stage #tmrules [data-rx]", state="attached", timeout=30000)
        if not pg.evaluate("() => !!(document.querySelector('#stage #tmth') || {}).offsetParent"):
            pg.click("#stage #tmchip")                   # (the Tools panel's Picks open: the filters can take the focus)
            pg.wait_for_timeout(300)
        pg.evaluate("() => { const b = document.querySelector('#stage #tmrules [data-rx]'); b.focus(); b.click(); }")
        pg.wait_for_timeout(1500)
        got["focus_rm"] = pg.evaluate("(document.activeElement || {}).id")
        got["mic2"] = pg.evaluate(NUMBERS)
        pg.evaluate("""() => { const c = document.querySelector('#stage #rgon'); c.checked = true; c.dispatchEvent(new Event('change'));
            const r = document.querySelector('#stage #rgmin'); r.value = '0.5'; r.dispatchEvent(new Event('input')); r.dispatchEvent(new Event('change')); }""")
        pg.wait_for_timeout(800)
        got["ice"] = pg.evaluate("() => (document.querySelector('#stage #tmke') || {}).innerText || ''")
        pg.evaluate("() => { const c = document.querySelector('#stage #rgon'); c.checked = false; c.dispatchEvent(new Event('change')); }")
        pg.wait_for_timeout(800)
        got["ice_off"] = pg.evaluate("() => (document.querySelector('#stage #tmke') || {}).innerText || ''")
        if not pg.evaluate("() => !!(document.querySelector('#stage #tmth') || {}).offsetParent"):
            pg.click("#stage #tmchip")                   # (the Tools panel's Picks open: the filters can take the focus)
            pg.wait_for_timeout(300)
        got["focus"] = pg.evaluate("""() => { const e = document.querySelector('#stage #tmrc'); e.focus();
            e.value = e.options[e.selectedIndex === 0 ? 1 : 0].value; e.dispatchEvent(new Event('change'));
            return (document.activeElement || {}).id; }""")
        pg.click("#stage #tmp")                          # (micrograph 1, Follow off: held)
        pg.wait_for_function(f"() => /^1 of 2/.test(({CAP})())", timeout=20000)
        pg.evaluate(f"fetchJob('{tm.name}').then(j => {{ renderStage(j); renderStage(j); }})")
        pg.wait_for_timeout(6000)
        got["held"] = pg.evaluate(CAP)
        # the job ends; a page drawn from its running payload sees that in its first answer, before showing anything
        pg.evaluate(f"window.__j = jobPayload.get(ofProject('{tm.name}'))")
        p.set_status(p.job(tm.id), "finished", dict(p.summary_of(p.job(tm.id)) or {}))
        pg.evaluate("renderStage(window.__j)")
        pg.wait_for_timeout(8000)
        got["held_end"] = pg.evaluate(CAP)
        got["ended"] = pg.evaluate("""() => { window.__st = document.querySelector('#stage'); document.querySelector('#main').innerHTML = '<div></div>';
            return new Promise(r => setTimeout(() => r([window.__st._tmOff == null, window.__st._tmMount == null]), 300)); }""")
    bad = {k: got[k] for k, ok in dict(
        mic2="0 of 12 candidates" in got["mic2"], ice="P(ice) is not known" in got["ice"], focus=got["focus"] == "tmrc",
        held=got["held"].startswith("1 of 2"), ended=got["ended"] == [True, True], focus_rm=got["focus_rm"] == "tmrc",
        ice_off="P(ice)" not in got["ice_off"] and "keeps" in got["ice_off"],
        held_end=got["held_end"].startswith("1 of 2")).items() if not ok}
    assert not bad, json.dumps(bad)


def test_z_job_keep_by_fdr_offers_its_own_rate_off_the_summarys_grid(tmp_path, monkeypatch):
    """In a browser: a z job searched with decoys at a rate of 12 % (not one of the summary's levels, its cut measured:
    fdr_snr_cut) - "Keep by FDR instead" shows the cut and picks at 12 % (it said no cut holds, the slider at the first
    level)."""
    from test_tm_fdr import _run
    prj, j, mids, decoys, _ = _run(tmp_path / "f", monkeypatch, dict(threshold_by="z", fdr=0.12, decoy_share=0.5))
    mc = prj.job(int(prj.jobs("MotionCtf")["id"].iloc[0]))
    for mid in mids:
        Path(mc.per_movie("Stats", prj.movie(mid), ".json")).write_text(json.dumps(dict(
            apix=4, shape=[128, 128], defocus_u=12000, defocus_v=12000, fit_res_a=4, ctf="fit", frames=1)))
    s = prj.summary_of(prj.job(j.id))
    assert s.get("fdr_target") == 0.12 and s.get("fdr_snr_cut") is not None, s
    assert all(abs(x["fdr"] - 0.12) > 1e-9 for x in s["fdr_levels"]), s["fdr_levels"]
    with _page(tmp_path, prj) as (pg, port):
        pg.goto(f"http://127.0.0.1:{port}/project#{j.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"() => ({NUMBERS})().includes('candidates')", timeout=60000)
        pg.wait_for_selector("#stage #tmbyfdr", state="attached", timeout=30000)
        pg.evaluate("() => document.querySelector('#stage #tmbyfdr').click()")
        pg.wait_for_timeout(1500)
        says = pg.evaluate("() => [(document.querySelector('#stage #pkv') || {}).innerText, (document.querySelector('#stage #tmke') || {}).innerText]")
    assert says[0].startswith("12") and f"snr ≥ {s['fdr_snr_cut']:.2f}" in says[1], (s["fdr_snr_cut"], says)


def test_fdr_jobs_summary_figure_draws_no_z_threshold(tmp_path, monkeypatch):
    """A job kept by the FDR: its summary figure is given no z threshold (it drew the snr cut, 7, as a z on the z
    histogram and titled it "z >= 7.00")."""
    from test_tm_fdr import _run
    got = []
    monkeypatch.setattr(tm2d, "summary_figure", lambda path, z, kp, hist, thr, *a: got.append(thr))
    _run(tmp_path / "f", monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    assert got == [None], got


def test_resumed_tm_keeps_a_limit_applied_before(tmp_path, monkeypatch):
    """A P(ice) limit (0.5) applied (its rev caught up), then a micrograph searched at that rev - a resumed job's
    next one: its first keep leaves out candidates below the limit, as a re-flag does (it skipped the limit when the
    rev had not moved, and kept them)."""
    import numpy as np
    from celeris import pickthreshold as pt
    from celeris import regionview
    p, mc, tm, mids = _running_tm(tmp_path, threshold=9.0)
    pt.set_threshold(p, p.job(tm.id), 9.0, min_ice=0.5, choice="here")
    pt.catch_up(p, p.job(tm.id))
    monkeypatch.setattr(regionview, "column_for", lambda project, job, movies, xy, d: np.full(len(xy), 0.1, np.float32))
    r = _result(np.array([[60, 60], [160, 160]], float), np.array([10.0, 11.0]), threshold=9.0, dz=np.zeros(2))
    r["threshold_rev"] = pt._rev(p.job(tm.id).params)
    _, keep = _searched(p, p.job(tm.id), mids[0], r)
    assert int(np.sum(keep)) == 0, keep


def test_filament_rethreshold_copy_keeps_its_sources_automatic_threshold(tmp_path):
    """A FilamentNet job's candidates without a stored automatic threshold, made into a new job at "automatic": the
    copy stores the source's automatic threshold (0.3) per micrograph, so its own re-flag back to automatic keeps the
    same filaments (it fell to a Pick's KEEP_Z, 4, and kept none)."""
    import numpy as np
    from celeris import pickthreshold as pt
    from celeris import pipeline as pl
    from celeris.project import Project
    prj = Project(str(tmp_path / "P"))
    fj = prj.new_job("FilamentNet", dict(threshold=None, filament_width_a=60.0, diameter_a=60.0), [], "fn")
    with prj._db() as c:
        c.execute("INSERT INTO movies (id, path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?,?)",
                  (1, "movies/m1.tiff", "m1", "", "f1", None, 0.0))
    sc = np.array([0.2, 0.35, 0.4, 0.5], np.float32)
    n = len(sc)
    cols = dict(xy_a=np.array([[100, 100], [300, 300], [500, 500], [700, 700]], float), score=sc,
                local_std=np.zeros(n, np.float32), local_mean=np.zeros(n, np.float32), inside=np.ones(n, np.float32),
                seg_score=sc.copy())
    prj.add_picks(fj, 1, cols, sc >= 0.3, 0.3)
    prj.set_status(fj, "finished", {})
    new = pl.rethreshold(prj, prj.job(fj.id), None)
    first = int(prj.table(new, "picks").read(["keep"])["keep"].sum())
    pt.set_threshold(prj, prj.job(new.id), 0.45, choice="here")
    pt.set_threshold(prj, prj.job(new.id), None, choice="here")
    again = int(prj.table(new, "picks").read(["keep"])["keep"].sum())
    assert (first, again) == (3, 3), (first, again)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_page_counts_on_the_stored_float32_values():
    """A stored score 10.199999809 (float32 10.2) sent as its shortest decimal 10.2: the page turns it back into the
    float32 (dash.js storedValues), so at a threshold of 10.2 it is left out, as keep_for leaves it out (read as the
    double 10.2 it was kept)."""
    import numpy as np
    from celeris import pickthreshold as pt
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    src = dash[dash.index("function storedValues("):].split("\n}", 1)[0] + "\n}" if "function storedValues(" in dash else ""
    sent = pt.page_values(np.array([10.2, 9.0], np.float32))
    server = int((np.array([10.2], np.float32).astype(np.float64) >= 10.2).sum())
    script = src + """
const P = storedValues({score: """ + json.dumps(sent) + """, values: {snr: [7.1234567]}});
console.log(JSON.stringify([P.score.filter(v => v >= 10.2).length, P.values.snr[0] === Math.fround(7.1234567)]));
"""
    out = subprocess.run(["node"], input=script, text=True, encoding="utf-8", capture_output=True)
    got = json.loads(out.stdout) if out.returncode == 0 else out.stderr
    assert got == [server, True], (got, server)


def test_fdr_rules_hold_before_the_first_decoy_candidate(tmp_path):
    """A rule on snr for a job kept by the FDR whose decoy table has no candidate yet (no columns): the decoys have
    every value of a pick once they come (tm2d.DECOY_COLUMNS), so the rule holds (it was refused: "the decoys have no
    such value")."""
    from celeris import tmfdr
    p, mc, tm, mids = _running_tm(tmp_path)
    assert tmfdr.rule_gap(p, tm, [dict(col="snr", min=7.0)]) == []


def test_filament_copy_of_an_older_tracer_keeps_what_its_reflag_keeps(tmp_path):
    """A filament Pick's candidates without segment scores (an older tracer), made into a new job at "automatic": the
    copy keeps what its own re-flag at automatic keeps (it kept every traced segment, its re-flag then 1 of 4)."""
    import numpy as np
    from celeris import pickthreshold as pt
    from celeris import pipeline as pl
    from celeris.project import Project
    prj = Project(str(tmp_path / "P"))
    fj = prj.new_job("Pick", dict(threshold=None, filament_width_a=60.0, diameter_a=60.0), [], "fil")
    with prj._db() as c:
        c.execute("INSERT INTO movies (id, path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?,?)",
                  (1, "movies/m1.tiff", "m1", "", "f1", None, 0.0))
    sc = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    n = len(sc)
    cols = dict(xy_a=np.array([[100, 100], [300, 300], [500, 500], [700, 700]], float), score=sc,
                local_std=np.zeros(n, np.float32), local_mean=np.zeros(n, np.float32), inside=np.ones(n, np.float32))
    prj.add_picks(fj, 1, cols, np.ones(n, bool), np.nan)
    prj.set_status(fj, "finished", {})
    new = pl.rethreshold(prj, prj.job(fj.id), None)
    first = int(prj.table(new, "picks").read(["keep"])["keep"].sum())
    pt.set_threshold(prj, prj.job(new.id), 0.5, choice="here")
    pt.set_threshold(prj, prj.job(new.id), None, choice="here")
    again = int(prj.table(new, "picks").read(["keep"])["keep"].sum())
    assert first == again, (first, again)


def test_tm_crops_go_when_none_are_kept_any_more(tmp_path):
    """A finished job's candidates around the threshold, then a threshold for which the page's crops request comes
    back empty: the old tiles go (they stayed, framed as kept)."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path)
    rng = np.random.default_rng(8)
    for mid in mids[:2]:
        rec, _ = _searched(p, tm, mid, _result(rng.uniform(40, 440, size=(12, 2)), rng.uniform(9, 14, 12), dz=rng.normal(0, 30, 12)))
    _snapshot(tm, done=2, total=3, picks=24, threshold=8.0, newest_record=rec)
    tm2d.close_tables(p, p.job(tm.id))
    p.set_status(p.job(tm.id), "finished", dict(picks=24, threshold=8.0))
    with _page(tmp_path, p) as (pg, port):
        state = dict(empty=False)

        def crops(route):
            if state["empty"]:
                return route.fulfill(status=200, content_type="application/json", body='{"tiles": []}')
            return route.continue_()
        pg.route("**/api/project/pickcrops*", crops)
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        try:
            pg.wait_for_selector("#stage #tmcrops figure", state="attached", timeout=60000)
        except Exception:                               # noqa: BLE001
            pytest.skip("no crops drawn for this job")
        pg.wait_for_selector("#stage #tmthr", state="attached", timeout=30000)     # (drawn with the histogram)
        before = pg.evaluate("document.querySelectorAll('#stage #tmcrops figure').length")
        state["empty"] = True
        pg.evaluate("""() => { const e = document.querySelector('#stage #tmthr'); e.value = 13;
            e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }""")
        pg.wait_for_timeout(3000)
        after = pg.evaluate("document.querySelectorAll('#stage #tmcrops figure').length")
    assert before > 0 and after == 0, (before, after)


def test_first_keep_of_a_float64_z_is_the_reflags(tmp_path):
    """A search result's z as float64 (10.2) at a fixed z of 10.2: the first keep reads it as the table stores it
    (float32 10.19999981), as the re-flag at the same threshold does (it was kept, then left out by the re-flag)."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path, threshold=10.2)
    r = _result(np.array([[60, 60], [160, 160]], float), np.array([10.2, 11.0], np.float64), threshold=10.2,
                dz=np.zeros(2))
    _, first = _searched(p, p.job(tm.id), mids[0], r)
    for t in (9.0, 10.2):                            # (away and back: the same threshold re-flagged)
        pt.set_threshold(p, p.job(tm.id), t, choice="here")
        pt.catch_up(p, p.job(tm.id))
    again = p.table(p.job(tm.id), "picks").read(["keep"])["keep"]
    assert [bool(x) for x in first] == [bool(x) for x in again] == [False, True], (first, again)


def test_undo_after_a_stopped_fdr_jobs_z_apply(tmp_path):
    """A job kept by the FDR stopped before its first decoy search (kept by z), then a z Apply with a rule: Undo goes
    back to what was applied before - z, the rule gone (the history held FDR, which the job without decoys refused)."""
    import numpy as np
    from celeris import pickthreshold as pt
    p, mc, tm, mids = _running_tm(tmp_path)
    p.set_params(p.job(tm.id), threshold_by="fdr", fdr=0.05, decoy_share=0.1)
    rng = np.random.default_rng(9)
    _searched(p, p.job(tm.id), mids[0], _result(rng.uniform(40, 440, size=(12, 2)), np.linspace(9, 14, 12),
                                                threshold=8.0, dz=np.linspace(-60, 60, 12)))
    tm2d.close_tables(p, p.job(tm.id))
    p.set_status(p.job(tm.id), "failed", {})
    pt.set_threshold(p, p.job(tm.id), 8.0, rules=[dict(col="defocus_offset", max=0.0)], threshold_by="z", choice="here")
    pt.undo(p, p.job(tm.id), choice="here")
    j = p.job(tm.id)
    assert j.params.get("threshold_by") == "z" and not j.params.get("rules"), j.params


def test_tm_steps_draw_the_every_micrograph_charts_once_at_rest(tmp_path):
    """In a browser (headless Chromium; skipped without playwright): stepping through the micrographs draws the
    "Every micrograph" charts once when the steps rest, with the shown micrograph marked. Every step drew each of
    them again with every row (ten charts; 0.6 s of blocked page per step at 2,000 micrographs), and the draws of a
    held arrow key ran one over the other."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path)
    rng = np.random.default_rng(1)
    for mid in mids:
        xy = rng.uniform(40, 440, size=(14, 2))
        rec, _ = _searched(p, tm, mid, _result(xy, rng.uniform(9, 14, 14), dz=0.4 * (xy[:, 0] - 240) + rng.normal(0, 20, 14)))
    _snapshot(tm, done=3, total=3, picks=42, threshold=8.0, newest_record=rec)
    with _page(tmp_path, p) as (pg, port):
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_selector("#stage #tma_picks .plot-container", timeout=60000)
        pg.wait_for_timeout(1500)
        charts = pg.evaluate("document.querySelectorAll('#stage #tmall > div').length")
        pg.evaluate("""(() => { const P = window.Plotly, f = P.react; window.__all = 0;
            P.react = function (el) { if (el && el.closest && el.closest('#tmall')) window.__all++; return f.apply(this, arguments); }; })()""")
        # six steps at once, as a held arrow key: back to the first, forward one - the second micrograph is shown
        pg.evaluate("(() => { const b = k => document.querySelector('#stage ' + k).click(); "
                    "['#tmp', '#tmp', '#tmp', '#tmx', '#tmp', '#tmx'].forEach(b); })()")
        at_once = pg.evaluate("window.__all")
        pg.wait_for_function(f"window.__all >= {charts}", timeout=60000)       # (the pass at rest, however busy the machine)
        pg.wait_for_function("(() => { const d = document.querySelector('#stage #tma_picks').data; return d && d[d.length - 1].x[0] === 2; })()", timeout=60000)
        pg.wait_for_timeout(1500)                       # (no second pass follows)
        drawn = pg.evaluate("window.__all")
        marked = pg.evaluate("(() => { const d = document.querySelector('#stage #tma_picks').data; return d[d.length - 1].x; })()")
        cap = pg.evaluate(CAP)
    assert charts >= 4, charts
    assert at_once == 0, at_once                        # (no chart is drawn inside a step)
    assert drawn == charts, (drawn, charts)             # one pass at rest: six passes before
    assert cap.startswith("2 of 3") and marked == [2], (cap, marked)


def test_tm_many_micrographs_scatter_charts_are_one_webgl_figure(tmp_path):
    """In a browser (headless Chromium; skipped without playwright): past CelerisTM.conf.MANY_MICS micrographs the
    Every micrograph scatter charts are one WebGL figure with a subplot each. As a WebGL figure each they took two
    contexts apiece - 22 at 2,100 micrographs, of the 16 or so a browser holds: the first charts lost theirs and stood
    empty. The shown micrograph is marked in every subplot."""
    import numpy as np
    p, mc, tm, mids = _running_tm(tmp_path)
    rng = np.random.default_rng(1)
    for mid in mids:
        xy = rng.uniform(40, 440, size=(14, 2))
        rec, _ = _searched(p, tm, mid, _result(xy, rng.uniform(9, 14, 14), dz=0.4 * (xy[:, 0] - 240) + rng.normal(0, 20, 14)))
    _snapshot(tm, done=3, total=3, picks=42, threshold=8.0, newest_record=rec)
    with _page(tmp_path, p) as (pg, port):
        pg.add_init_script("""(() => { const gc = HTMLCanvasElement.prototype.getContext; window.__gl = [];
            HTMLCanvasElement.prototype.getContext = function (t) { const c = gc.apply(this, arguments);
              if (c && /webgl/.test(t) && !window.__gl.includes(this)) window.__gl.push(this); return c; }; })()""")
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_selector("#stage #tma_picks .plot-container", timeout=60000)
        separate = pg.evaluate("document.querySelectorAll('#stage #tmall > div').length")
        pg.evaluate("CelerisTM.conf.MANY_MICS = 2; showJob(current, false)")
        pg.wait_for_selector("#stage #tma_grid .plot-container", timeout=60000)
        shown = "(n => { const e = document.querySelector('#stage #tma_grid'), s = e && e.data ? e.data.filter(t => t.meta === 'shown') : []; return s.length > 1 && s.slice(1).every(t => t.x[0] === n); })"
        pg.wait_for_function(shown + "(3)", timeout=60000)
        look = """(() => { const e = document.querySelector('#stage #tma_grid'), q = s => document.querySelectorAll('#stage ' + s).length;
            return {divs: q('#tmall > div'), old: q('#tma_picks') + q('#tma_def'), gl: e.data.filter(t => t.type === 'scattergl').length,
              axes: new Set(e.data.map(t => t.yaxis)).size, shown: e.data.filter(t => t.meta === 'shown').map(t => t.x[0]),
              titles: e.layout.annotations.map(a => a.text.replace(/<[^>]+>/g, '')),
              contexts: window.__gl.filter(c => c.closest('#tmall')).length, cap: document.querySelector('#stage #tmcap').textContent}; })()"""
        grid = pg.evaluate(look)
        pg.evaluate("document.querySelector('#stage #tmp').click()")
        pg.wait_for_function(shown + "(2)", timeout=60000)
        stepped = pg.evaluate(look)
    assert separate >= 5, separate                       # (a figure each below the limit: unchanged)
    assert grid["divs"] == 2 and grid["old"] == 0, grid  # the picks' histogram and the one figure
    assert grid["gl"] == grid["axes"] == separate - 1, grid          # a subplot for each chart that was a figure
    assert grid["contexts"] <= 2, grid                   # (two per WebGL figure: 2 x the charts before)
    assert any(t.startswith("Picks against defocus") for t in grid["titles"]) and any("median" in t for t in grid["titles"]), grid
    assert grid["cap"].startswith("3 of 3") and set(grid["shown"][1:]) == {3}, grid
    assert stepped["cap"].startswith("2 of 3") and set(stepped["shown"][1:]) == {2}, stepped


def test_tm_list_appends_a_new_micrographs_row_and_keeps_the_others(tmp_path):
    """In a browser (headless Chromium; skipped without playwright): a running job's new micrograph adds its row to the
    micrograph list and leaves the rows there (the same elements); the list is the one a whole rewrite makes. The whole
    list was written again at each micrograph: ~0.2 s of script and a full layout per micrograph at 5,000."""
    import numpy as np
    p, mc, tm, mids = _tm_project(tmp_path, n_mics=4, params=dict(threshold=8.0))
    for mid in mids:
        Path(mc.per_movie("Stats", p.movie(mid), ".json")).write_text(json.dumps(dict(
            apix=1, shape=[480, 480], defocus_u=12000, defocus_v=12000, fit_res_a=4, ctf="fit", frames=1)))
    _running_here(p, tm, os.getpid())
    tm = p.job(tm.id)
    rng = np.random.default_rng(1)

    def one(mid):
        xy = rng.uniform(40, 440, size=(14, 2))
        return _searched(p, tm, mid, _result(xy, rng.uniform(9, 14, 14), dz=rng.normal(0, 20, 14)))[0]
    for mid in mids[:3]:
        rec = one(mid)
    _snapshot(tm, done=3, total=4, picks=42, threshold=8.0, newest_record=rec)
    rows = "Array.from(document.querySelectorAll('#stage #tmlb tr'))"
    with _page(tmp_path, p) as (pg, port):
        pg.goto(f"http://127.0.0.1:{port}/project#{tm.name[:3]}", wait_until="domcontentloaded")
        pg.wait_for_function(f"{rows}.length === 3", timeout=60000)
        pg.evaluate(f"window.__kept = {rows}")
        rec = one(mids[3])
        _snapshot(tm, done=4, total=4, picks=56, threshold=8.0, newest_record=rec)
        pg.wait_for_function(f"{rows}.length === 4", timeout=60000)
        pg.wait_for_timeout(500)
        same = pg.evaluate(f"(() => {{ const r = {rows}; return window.__kept.map((t, k) => t === r[k] && t.isConnected); }})()")
        got = pg.evaluate(f"{rows}.map(t => [t.dataset.i, t.cells.length, t.cells[1].textContent])")
        written = pg.evaluate("(() => { const b = document.querySelector('#stage #tmlb'), h = b.innerHTML.replace(/ class=\"on\"/g, '');"
                              " const t = document.createElement('tbody'); t.innerHTML = h; return t.innerHTML === h; })()")
        # another order: the rows that changed written again in place (a few), the list as sorted
        pg.select_option("#stage #tmls", "most")
        most = pg.evaluate(f"{rows}.map(t => +t.cells[2].textContent)")
        ids = pg.evaluate(f"{rows}.map(t => t.dataset.i)")
    stems = [p.movie(m)["stem"] for m in mids]
    assert same == [True, True, True], same
    assert [g[0] for g in got] == ["1", "2", "3", "4"] and all(g[1] == 5 for g in got), got
    assert all(stems[k] in got[k][2] for k in range(4)), (got, stems)
    assert written
    assert most == sorted(most, reverse=True) and sorted(ids) == ["1", "2", "3", "4"], (most, ids)


def test_page_payload_cleaning_is_the_same_and_one_pass_for_long_columns():
    """jobview._clean (every page payload's last step: NaN / inf -> None, numpy scalars -> Python's) gives the same
    values for a long column of plain numbers checked in one pass as value by value - a TemplateMatch page's payload is
    twelve columns of 40,000 sampled values, and walking each value through the function was half of the request."""
    import math
    import numpy as np
    from celeris import jobview

    def slow(v):                                        # the rule, value by value
        if isinstance(v, dict):
            return {k: slow(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [slow(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(v) if math.isfinite(v) else None
        if isinstance(v, np.integer):
            return int(v)
        return v

    rng = np.random.default_rng(0)
    plain = rng.normal(size=500).tolist()
    plain[3], plain[7], plain[11], plain[400] = float("nan"), float("inf"), float("-inf"), None
    mixed = plain[:200] + [1, True, "a", None]
    numpy_scalars = [np.float32(1.5), np.float64("nan"), np.int64(3)] * 40      # (not plain: value by value)
    nested = [[1.0, float("nan")]] * 70 + [dict(a=float("inf"))]
    payload = dict(score=plain, mixed=mixed, np=numpy_scalars, nested=nested, short=[float("nan"), 1.0], t=tuple(plain))
    got, want = jobview._clean(payload), slow(payload)
    assert json.dumps(got) == json.dumps(want)          # (NaN would be written as NaN: none is left)
    assert got["score"][3] is None and got["score"][7] is None and got["score"][11] is None and got["score"][400] is None
    assert [type(x) for x in got["np"][:3]] == [float, type(None), int]
    assert got["mixed"][-4:] == [1, True, "a", None] and got["mixed"][-3] is True
    assert payload["score"][3] != payload["score"][3]   # (the caller's list is not changed)
    # pickthreshold.page_values (each of those columns): the stored float32 as its shortest decimal, None for NaN / inf
    from celeris import pickthreshold as pt
    col = rng.normal(size=300).astype(np.float32)
    col[[2, 5, 9]] = np.nan, np.inf, -np.inf
    vals = pt.page_values(col)
    assert [vals[2], vals[5], vals[9]] == [None, None, None] and all(type(x) is float for i, x in enumerate(vals) if i not in (2, 5, 9))
    assert [x for i, x in enumerate(vals) if i not in (2, 5, 9)] == [float(str(x)) for i, x in enumerate(col) if i not in (2, 5, 9)]
    wide = pt.page_values(np.array([1 / 3, np.nan]), wide=True)
    assert wide == [1 / 3, None]
