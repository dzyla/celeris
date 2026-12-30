# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's layout pieces (web/layout.css, the rail's grip, the micrograph list's filament counts): served and
wired. The rendering itself is checked with scripts/dashboard_layout.py against a running dashboard (playwright)."""
import re
import numpy as np


def _node_check(script):
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    subprocess.run([node, "-"], input=script, check=True, capture_output=True, text=True, timeout=15, encoding="utf-8")


def test_failed_poll_keeps_project_and_recovers_automatically():
    """Run the real polling functions with a failed transport, then let their scheduled retry reconnect."""
    from pathlib import Path
    source = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    polling = source[source.index("const HIDDEN_POLL_MS ="):source.index("function renderPulse()")]
    _node_check(r"""
const assert = require('node:assert/strict');
const initial = [{id:1,name:'001_import',status:'finished',key:'one movie'}];
let jobs = initial, noProject = false, PROJECT = '/case-a', current = '001_import', pollTimer;
let queue = {running:[],queued:[],waiting:[]}, autoSelect, types = {Import:{}}, online = false, malformed = false;
const timers = [], nodes = new Map();
for (const id of ['#pname','#ppath','#connection','#connection-message','#connection-time']) nodes.set(id,{textContent:'case-a',hidden:true});
const $ = id => nodes.get(id), window = {}, document = {hidden:false,addEventListener(){},documentElement:{style:{setProperty(){}}}};
const setTimeout = (fn,delay) => (timers.push({fn,delay}),timers.length), clearTimeout = () => {};
const setProject = root => {PROJECT = root;}, tidyKey = x => x, servedMenu = () => {};
const catalogBanner = () => {}, loginBanner = () => {}, liveButton = () => {}, renderPulse = () => {}, renderAsks = () => {}, renderQueue = () => {}, renderList = () => {};
async function api(url) { if (!online) throw Error('disconnected'); return url.endsWith('/queue') ? queue : malformed ? {} : {root:'/case-a',jobs:initial}; }
""" + polling + r"""
(async () => {
  await load();
  assert.equal(noProject,false); assert.equal(jobs,initial); assert.equal(PROJECT,'/case-a');
  assert.equal($('#pname').textContent,'case-a'); assert.equal($('#connection').hidden,false);
  assert.equal(timers.at(-1).delay,1500);
  online = true;
  malformed = true;
  await timers.at(-1).fn();
  assert.equal(jobs,initial); assert.equal(noProject,false); assert.equal(timers.at(-1).delay,3000);
  malformed = false;
  await timers.at(-1).fn();
  assert.equal(noProject,false); assert.equal(jobs,initial); assert.equal($('#connection').hidden,true);
  assert.equal(connectionFailures,0); assert.equal(timers.at(-1).delay,20000);
  assert.equal(current,'001_import');
})().catch(e => {console.error(e);process.exitCode=1;});
""")


def test_missing_half_set_evidence_is_neutral_and_masks_are_exempt():
    from pathlib import Path
    source = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    checks = source[source.index("const VALWORD ="):source.index("function wireChecks(")]
    _node_check(r"""
const assert = require('node:assert/strict');
const esc = x => String(x), EXTRACT_ALIGNED = [];
const types = {Refine3D: {holds: ['poses', 'map', 'halves']}, MaskCreate: {holds: ['mask']}, ImportMap: {holds: ['map', 'halves']}};   // (the served holds: halfRecordType)
""" + checks + r"""
const legacy = checkItems({type:'Refine3D',summary:{}},[]);
assert.equal(legacy.length,1); assert.equal(legacy[0].k,'info');
assert.match(legacy[0].t,/unavailable/);
assert.deepEqual(checkItems({type:'MaskCreate',summary:{}},[]),[]);
assert.equal(checkItems({type:'Refine3D',summary:{validation:{status:'compromised'}}},[])[0].k,'bad');
assert.equal(checkItems({type:'Refine3D',summary:{validation:{status:'verified'}}},[])[0].k,'good');
assert.equal(checkItems({type:'ImportMap',summary:{validation_scope:{assessed:false}}},[])[0].t,'Half-set separation not assessed');
""")


def test_layout_css_served_and_linked(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/web/layout.css")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/css")
    css = r.text
    assert "container: jp / inline-size" in css and "--rail-now" in css and "prefers-reduced-motion" in css
    assert c.get("/web/layout.py").status_code == 404 and c.get("/web/nope.css").status_code == 404
    html = c.get("/project").text
    assert re.search(r'<link rel="stylesheet" href="/web/layout\.css\?v=[0-9a-f]+">', html)   # (stamped: webfiles)
    assert 'id="railgrip"' in html and 'role="separator"' in html and 'id="railfold"' in html
    js = c.get("/web/dash.js").text
    assert "function applyRail" in js and "celeris-rail-w" in js and 'id="jcards"' in js


def test_run_strip_stages_wrap_and_detail_goes_under_the_bar():
    """dash.js runStrip: each stage a cell of the wrapping grid (layout.css "the run strip": auto-fit cells, so 8 or 12
    stages take more rows instead of running past the page's right edge - a Structor job's 8 stages did at 2000 px);
    the running stage's detail ("rotamers placed: 5 of 48 residue groups") a line of its own under its bar, not a
    column beside its name; a done stage says so in its title. The rendering itself: scripts/dashboard_layout.py
    --fixture runstrip (tests/test_runstrip_browser.py)."""
    from pathlib import Path
    web = Path(__file__).parents[1] / "celeris/web"
    css = (web / "layout.css").read_text(encoding="utf-8")
    assert "repeat(auto-fit, minmax(min(100%, var(--rs-cell)), 1fr))" in css and ".rsub {" in css
    assert "grid-auto-flow: column" not in (web / "project.html").read_text(encoding="utf-8").split(".runstrip {")[1][:400]
    source = (web / "dash.js").read_text(encoding="utf-8")
    fn = source[source.index("function runStrip(j)"):source.index("// a running 3D job's half-map FSC")]
    _node_check(r"""
const assert = require('node:assert/strict');
const props = {}, classes = new Set();
const nodes = {'#rsteps': {innerHTML: '', style: {setProperty: (k, v) => { props[k] = v; }},
                           classList: {toggle: (c, on) => { if (on) classes.add(c); else classes.delete(c); }}},
               '#reta': {textContent: ''}, '#lel': {textContent: ''}};
const $ = s => nodes[s], fmt = x => String(x), window = {};
const esc = x => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
""" + fn + r"""
const rs = runStrip({params: {run_started: 1000}, now: 2000});
const st = ['Map and weights', 'Find C-alphas', 'Trace and thread', 'Backbone', 'Refine', 'Side chains', 'Refine again', 'Report'];
rs.progress({stages: st.map((l, i) => ['s' + i, l]), stage: 's5', t: 1990, left_s: 100,
  loop: {label: 'rotamers placed', it: 5, n: 48, what: 'residue group', per: 1}});
const h = nodes['#rsteps'].innerHTML;
assert.equal((h.match(/class="rstep[ "]/g) || []).length, 8);
const now = h.slice(h.indexOf('class="rstep now"'));
assert.ok(now.indexOf('class="rsub">rotamers placed: 5 of 48 residue groups</div>') > now.indexOf('class="bar"'));
assert.ok(!/class="muted"/.test(h));                       // nothing squeezed beside a stage's name
assert.match(h, /class="rstep done" title="Map and weights: done"/);
assert.equal((h.match(/class="rsub"/g) || []).length, 1);  // only the running stage has a detail line
// each name in its own element (two lines at most, layout.css); the cells sized by the longest name (16 characters
// here: one line in a cell of 8.5rem, no two-line heads)
assert.equal((h.match(/<b class="rsn">/g) || []).length, 8);
assert.equal(props['--rs-name'], '16');
assert.ok(!classes.has('rs2'));
// a mask job's 12 long names: the cells wider (--rs-name 35), every head two lines tall
const long = ['Reading the map and its half maps', 'Low-pass filter at the resolution', 'Threshold from the noise',
  'Connected pieces and dust', 'Holes filled inside the molecule', "Regions inside the user's shapes",
  'Soft edge by a raised cosine', "Mask against the half maps' FSC", 'Second pass at the finer resolution',
  'Local resolution inside the mask', 'Figures and their data files', 'Report and the summary'];
rs.progress({stages: long.map((l, i) => ['s' + i, l]), stage: 's9', t: 1990, left_s: 100});
assert.equal(props['--rs-name'], '35');
assert.ok(classes.has('rs2'));
assert.ok(nodes['#rsteps'].innerHTML.includes('<b class="rsn">Second pass at the finer resolution</b>'));
""")
    # the cell's width from that length, up to two lines of a name, an ellipsis only past them
    assert "--rs-cell: clamp(8.5rem, calc(3rem + var(--rs-name, 0) * 0.25rem), 13rem)" in css
    assert "-webkit-line-clamp: 2" in css and ".rsteps.rs2 .rsh { min-height: 2.5em; }" in css


def test_runstrip_fixture_jobs_run_in_a_process_of_their_own(tmp_path):
    """scripts/layout_fixtures.py runstrip: its running jobs belong to a holder process (alive, not the dashboard's), so
    the reaper never fails them as "never started" (it did after 60 s when they were marked under the dashboard's own
    pid), and the holder writes their progress.json again with its times moved on (the time left stays as it was)."""
    import importlib.util
    import json
    import os
    import signal
    import time
    from pathlib import Path
    from celeris.project import Project
    spec = importlib.util.spec_from_file_location("layout_fixtures", Path(__file__).parents[1] / "scripts/layout_fixtures.py")
    lf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lf)
    root = str(tmp_path / "prj")
    names = lf.runstrip(root)
    prj = Project(root)
    jobs = [prj.job(int(n)) for n in names]
    pid = jobs[0].params["run_pid"]
    try:
        assert len(jobs) == 3 and all(j.params["run_pid"] == pid for j in jobs) and pid != os.getpid()
        assert all(j.status == "running" and prj.is_running(j) and not prj._never_started(j, after_s=0) for j in jobs)
        path = os.path.join(jobs[2].path, "progress.json")
        t0 = json.load(open(path, encoding="utf-8"))
        deadline = time.time() + 20
        while time.time() < deadline:
            time.sleep(0.5)
            try:
                t1 = json.load(open(path, encoding="utf-8"))
            except ValueError:                          # (being replaced)
                continue
            if t1["t"] > t0["t"]:
                break
        assert t1["t"] > t0["t"] and t1["left_s"] == t0["left_s"]
        dt = t1["t"] - t0["t"]
        assert all(abs(t1["starts"][k] - t0["starts"][k] - dt) < 1e-6 for k in t0["starts"])
        assert prj.reap_stale() == []
    finally:
        os.kill(pid, signal.SIGTERM)


def test_filament_counts(tmp_path):
    """Kept filaments per micrograph of a filament picking job; none for particle picking."""
    import pandas as pd
    from celeris import micview

    class Job:
        path, params = str(tmp_path / "j"), {"filament_width_a": 180.0}

    class Table:
        def read(self, cols):
            return {"movie": np.array([1, 1, 1, 1, 2, 2, 3], np.uint32), "filament_id": np.array([1, 1, 2, 3, 1, 1, 0], np.float32),
                    "keep": np.array([1, 1, 1, 0, 0, 0, 1], bool)}

    class Prj:
        def table(self, job, name):
            return Table()

    tab = pd.DataFrame(dict(movie_id=[1, 2, 3], stem=["a", "b", "c"], n_kept=[3, 0, 1], created=[1.0, 2.0, 3.0]))
    assert micview._filament_counts(Prj(), Job(), tab) == {"a": 2, "b": 0, "c": 0}
    Job.params = {}
    micview._fil_cache.clear()
    assert micview._filament_counts(Prj(), Job(), tab) == {}


def test_zero_meaning_reads_the_clause_of_a_settings_help():
    """A setting whose 0 (a number) or empty value (a text) means something says it beside its box (dash.js
    zeroMeaning): the clause after "0:" / "Empty:" to its end - not cut at a decimal point, an aside closed or left out."""
    from pathlib import Path
    source = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    fn = source[source.index("function zeroMeaning(f)"):source.index("for (const ev of ['input', 'change'])")]
    _node_check(r"""
const assert = require('node:assert/strict');
""" + fn + r"""
const n = help => zeroMeaning({kind: 'float', help}), t = help => zeroMeaning({kind: 'str', help});
assert.equal(n('Applied B-factor; negative sharpens. 0: automatic from a Guinier fit.'), '0 → automatic from a Guinier fit');
assert.equal(n('The low-pass (0: the corrected masked FSC at 0.143). More text.'), '0 → the corrected masked FSC at 0.143');
assert.equal(n('Step (0: automatic (about 6°) for templates).'), '0 → automatic (about 6°) for templates');
assert.equal(n('Start (0: the job\'s resolution (at least 8 Å'), '0 → the job\'s resolution');
assert.equal(n('A width in Å.'), '');
assert.equal(t('Components by name. Empty: every protein component with a sequence.'), 'empty → every protein component with a sequence');
assert.equal(blankish(true, 0), true); assert.equal(blankish(true, ''), false); assert.equal(blankish(true, '0.0'), true);
assert.equal(blankish(false, ''), true); assert.equal(blankish(false, ' a '), false); assert.equal(blankish(false, []), true);
""")


def test_responsive_plot_keeps_its_layout_height():
    """plots.js: a responsive Plotly figure with a layout height in a div marked data-fit-height gets that height (plus
    a border-box frame) as its div's min-height, so a div sized by its content no longer cuts the figure's foot (the
    micrograph panel's 200 px plots showed 120 px); an unmarked div, a figure without a layout height or not responsive
    is left alone; release() purges the figure and drops the min-height (a note in its place)."""
    from pathlib import Path
    src = (Path(__file__).parents[1] / "celeris/web/plots.js").read_text(encoding="utf-8")
    _node_check(r"""
const assert = require('node:assert/strict');
let purged = 0;
const window = {Plotly: {Plots: {resize() {}}, purge(gd) { purged++; delete gd._fullLayout; }, react(gd, d, l, c) { gd._fullLayout = {height: l && l.height ? l.height + 2 : 300}; return Promise.resolve(gd); },
  newPlot(gd) { return Promise.resolve(gd); }}};
class ResizeObserver { observe() {} unobserve() {} }
const document = {getElementById: () => null, createElement: () => ({}), head: {appendChild() {}}};
const getComputedStyle = el => el.cs;
const div = (cs, mark = true) => ({style: {}, dataset: mark ? {fitHeight: ''} : {}, isConnected: true, cs: Object.assign({boxSizing: 'content-box'}, cs || {})});
""" + src + r"""
(async () => {
  const P = await window.CelerisPlots.plotly();
  const a = div(); await P.react(a, [], {height: 200}, {responsive: true}); await new Promise(r => setTimeout(r, 0));
  assert.equal(a.style.minHeight, '202px');                       // Plotly's own height when it draws taller
  const b = div({boxSizing: 'border-box', borderTopWidth: '1px', borderBottomWidth: '1px', paddingTop: '0px', paddingBottom: '0px'});
  await P.react(b, [], {height: 200}, {responsive: true}); await new Promise(r => setTimeout(r, 0));
  assert.equal(b.style.minHeight, '204px');                       // a border-box's border counted
  const c = div(); await P.react(c, [], {}, {responsive: true});
  assert.equal(c.style.minHeight, undefined);
  const d = div(); await P.react(d, [], {height: 200}, {responsive: false});
  assert.equal(d.style.minHeight, undefined);
  const e = div({}, false); await P.react(e, [], {height: 200}, {responsive: true});
  assert.equal(e.style.minHeight, undefined);                     // opt-in only
  window.CelerisPlots.release(a);
  assert.equal(a.style.minHeight, ''); assert.equal(purged, 1); assert.equal(a._cfWatched, false);
})().catch(e => { console.error(e); process.exit(1); });
""")


def _js_function(path, name):
    """The source of a top-level `function name(...) {...}` of a web file (closed by the first line that is `}`)."""
    import re
    from pathlib import Path
    src = (Path(__file__).parents[1] / "celeris/web" / path).read_text(encoding="utf-8")
    m = re.search(rf"^function {name}\(.*?^\}}$", src, re.S | re.M)
    assert m, f"{name} not in {path}"
    return m.group(0)


def test_header_project_name_gives_way():
    """layout.css: in a desktop window a long project name shortens with an ellipsis instead of pushing the header past
    the window (a 36-character folder name made every page 172 px wider than a 1280 px window); the chips beside it keep
    their width."""
    import re
    from pathlib import Path
    css = (Path(__file__).parents[1] / "celeris/web/layout.css").read_text(encoding="utf-8")
    m = re.search(r"@media \(min-width: 901px\) \{(.*?)\n\}", css, re.S)
    assert m, "no desktop header rules"
    block = m.group(1)
    assert re.search(r"\.top \.proj \{[^}]*flex-shrink: 1;[^}]*min-width: 0;[^}]*overflow: hidden", block)
    assert re.search(r"\.top \.proj \.name \{[^}]*text-overflow: ellipsis", block)
    assert re.search(r"\.top \.proj > button \{ flex: none; \}", block)
    assert re.search(r"\.top \.proj > \.smpchip \{[^}]*text-overflow: ellipsis", block)   # a full bar: "Sam…", not "Sam"


def test_manualpick_bars_inside_the_first_screen():
    """picker.js: the micrograph leaves its Prev / Next / Accept and eraser bars inside the window (they sat 70-120 px
    below a 1080 px window under the page head), never under half the window or 320 px, never over 72 % of it."""
    _node_check(_js_function("picker.js", "pkCanvasHeight") + r"""
const assert = require('node:assert/strict');
const h = pkCanvasHeight(1080, 341, 92);
assert.ok(341 + h + 92 <= 1080, h);                      // the bars end inside the window
assert.ok(h >= 540);
assert.equal(pkCanvasHeight(1080, 60, 92), 1080 * 0.72); // room enough: 72 % as before
assert.equal(pkCanvasHeight(600, 400, 92), 320);         // a short window: never under 320 px
""")


def test_fsc_legend_rows_follow_the_card_width():
    """dash.js legendRows: the FSC card's legend below the plot wraps by the card's width (its height grows by a row
    each past three, so a narrow card at 1280 px did not cut off its last entries); traces without an entry left out."""
    _node_check("\n".join(_js_function("dash.js", f) for f in ("legendWidth", "legendRows", "legendWrap")) + r"""
const assert = require('node:assert/strict');
// an entry wider than the card on two lines at a space near its middle, never inside a tag; a short one as it is
const long = 'regularised halves (secondary) <b>10.94</b> Å';
const two = legendWrap(long, 200);
assert.equal(two.split('<br>').length, 2, two);
assert.ok(legendWidth(two) <= 200, two);
assert.ok(two.includes('<b>10.94</b>'));
assert.equal(legendWrap('tight mask', 200), 'tight mask');
// narrower than either half: as many lines as it takes, each inside w (sideFSC asks again when the drawn legend is wider)
const more = legendWrap(long, 130);
assert.ok(more.split('<br>').length >= 3, more);
assert.ok(legendWidth(more) <= 130, more);
assert.ok(more.includes('<b>10.94</b>'));
assert.equal(legendRows([{name: two}], 2000), 2);
const tr = ['masked, corrected <b>2.20</b> Å', 'tight mask', 'loose mask', 'no mask', 'regularised halves (secondary)',
            'phases randomised'].map(name => ({name}));
tr.push({name: 'x', showlegend: false});
assert.equal(legendRows(tr, 2000), 1);
assert.ok(legendRows(tr, 250) >= 5);
assert.ok(legendRows(tr, 250) > legendRows(tr, 600));
""")
