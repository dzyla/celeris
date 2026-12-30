# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live DeepPick progress counts the whole collection, including single arrivals after a batch."""
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from celeris import deeppick, webapp
from test_live_deeppick import _mic, _mics, _project, _reuse, _trained

HANG_S = 300.0     # a hang guard: the waits return as soon as the work ends (GitHub's 4-core runners are slower)


def test_deeppick_single_arrival_after_batch(tmp_path, monkeypatch):
    p, _, mc, _, _ = _project(tmp_path, 3)
    ids = list(map(int, p.movies()["id"]))
    _mics(p, mc, ids[:2])
    pk = _reuse(p, mc, _trained(p, mc))
    p.update_params(pk, live=True)
    p.set_status(p.job(mc.id), "running")
    p.set_status(p.job(pk.id), "running")
    polls = []

    def poll(seconds):
        polls.append(seconds)
        if len(polls) == 1:
            _mic(p, mc, ids[2])
            return
        assert len(polls) == 2
        assert p.summary_of(pk)["live"]["done"] == 3
        with TestClient(webapp.create(str(tmp_path / "web"), p.root, view_only=True)) as client:
            job = client.get("/api/project/job", params={"job": pk.name}).json()
            rail = next(r for r in client.get("/api/project").json()["jobs"] if r["name"] == pk.name)
            mics = client.get("/api/project/mics", params={"job": pk.name}).json()
            for pg in (job["progress"], rail["prog"], mics["family"]["pick"]["prog"]):
                assert pg["i"] == 3 and "3 micrographs picked" in pg["text"]
                assert "waiting for new micrographs" in pg["text"].lower()
                assert "left" not in pg and "left_s" not in pg
        p.set_status(p.job(mc.id), "finished")
        p.update_params(p.job(pk.id), live_end=True)

    monkeypatch.setattr(deeppick, "time", SimpleNamespace(time=time.time, sleep=poll))
    deeppick.run_deeppick(p, pk, log=lambda *a: None)
    assert len(polls) == 2


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_run_strip_live_and_finite_loop():
    dash = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    strip = dash[dash.index("function runStrip(j)"):dash.index("// a running 3D job's half-map FSC")]
    script = """
const assert = require('node:assert/strict');
const nodes = {'#rsteps': {}, '#reta': {}}, $ = s => nodes[s], esc = String, fmt = String;
""" + strip + """
const live = runStrip({params:{live:true}, type:'DeepPick'});
live.progress({live:'waiting', i:3, text:'3 micrographs picked · Waiting for new micrographs'});
assert.match($('#rsteps').textContent, /3 micrographs picked.*Waiting for new micrographs/);
assert.doesNotMatch($('#reta').textContent, /estimating|left/);
const finite = runStrip({params:{}});
finite.progress({loop:{it:2, n:7, label:'micrographs picked'}, t:Date.now()/1000, left_s:60});
assert.match($('#rsteps').innerHTML, /2 of 7/);
assert.match($('#reta').textContent, /left/);
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=HANG_S)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_live_panel_when_picks_arrive_out_of_order():
    """The newest input already has picks, so its index doesn't change when a previous micrograph finishes."""
    dash = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    panel = dash[dash.index("function stageMicPanel("):]
    poll = panel[panel.index("  const kpis = d =>"):panel.index("\n  lpText();")]
    newest = panel[panel.index("  const newest ="):panel.index("  const micTable =")]
    script = """
const assert = require('node:assert/strict');
const j = {type:'DeepPick', params:{live:true}, status:'running'}, dnCv = {isConnected:true};
const nodes = {'#mpstate':{},'#mpn':{}}, $ = s => nodes[s], esc = String, st = {};
const pickMode = true, exMode = false, dnPage = false, filMode = false, tmMode = false, name = 'pk', current = name;
let fam, rows, liveTimer, pk, thKey, running = true, lastN = -1, lastPk = -1, lastTotal, sel = 1, offset = 0;
const tabHidden = () => false, setTimeout = () => {}, api = async () => null;
const med = () => 0, fv = String, spark = () => '', sets = [], setKpis = k => sets.push(k);
const pickPlots = () => {}, limitsBar = pickPlots, thBar = pickPlots, micList = pickPlots, charts = pickPlots;
const data = [{t:1}, {t:2,picks:5}], prog = {i:1, text:'1 micrograph picked'};
const micsOf = async () => ({status:'running', rows:data, total:9, family:{pick:{name, status:'running', prog}}});
""" + newest + poll + """
(async () => {
  await tick();
  data[0].picks = 0;
  prog.i = 2; prog.text = '2 micrographs picked · Waiting for new micrographs';
  await tick();
  assert.deepEqual(sets.map(k => k[0].v), ['1','2']);
  assert.doesNotMatch(JSON.stringify(sets), /min left/);
  assert.match($('#mpn').textContent, /2 micrographs picked.*Waiting for new micrographs/);
})().catch(e => {console.error(e);process.exitCode=1;});
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=HANG_S)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_home_overview_follows_the_queue():
    """The project's home page (Overview) said "Nothing running · The queue is empty" beside a running job: it was
    drawn once, before the first queue answer, and never again. drawProjectList (every job list and queue answer)
    now draws it again when the jobs or the queue change, and only then."""
    dash = (Path(webapp.__file__).parent / "web" / "dash.js").read_text(encoding="utf-8")
    i = dash.index("function drawProjectList(d)")
    fn = dash[i:dash.index("\nconst projectPollDelay", i)]
    script = fn + r"""
const assert = require('node:assert/strict');
let projectSeen = new Map(), listSig = '', listDrawn = 0, jobs = [], queue = {running: [], queued: [], waiting: []};
const homes = [], page = {};
const $ = s => s === '#homeoverview' ? page : null;
const renderPulse = () => {}, renderAsks = () => {}, renderQueue = () => {}, renderList = () => {}, homeForget = () => {};
const showHome = refresh => homes.push(refresh);
drawProjectList({_etag: 'e1', root: 'r'});                       // the job list, before the queue answer
assert.deepEqual(homes, []);
queue = {running: ['007_initialmodel'], queued: ['008_refine3d'], waiting: []};
drawProjectList({_etag: 'e1', root: 'r'});                       // the queue answer: a job runs
assert.deepEqual(homes, [true]);
drawProjectList({_etag: 'e1', root: 'r'});                       // the same answer again: not drawn again
assert.deepEqual(homes, [true]);
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=HANG_S)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_2d_time_left_follows_the_growing_box():
    """A CPU tutorial 2D (6,195 particles) said "16 of 40, ~48 min left": the mean pace of its first 16 iterations
    (116 s), while those at box 92 took 200-450 s. The time left is now the last iterations' cost per unit of work
    (box^2 x rotations x shifts) times the present work, per iteration left; history_rows keeps box / n_rot / n_trans
    for it."""
    from celeris.session import history_rows
    row = history_rows([dict(it=1, res=20.0, time=9.4, n=6195, box=32, n_rot=48, n_trans=25)])[0]
    assert (row["box"], row["n_rot"], row["n_trans"]) == (32, 48, 25)
    dash = (Path(webapp.__file__).parent / "web" / "dash.js").read_text(encoding="utf-8")
    i = dash.index("function twoDLeft(")
    fn = dash[i:dash.index("\nfunction runStrip", i)]
    script = fn + r"""
const assert = require('node:assert/strict');
// iterations 1-16 of the walk: times as logged, the box growing 32 -> 84
const t = [9.4, 17.8, 31.5, 46.5, 68.1, 77.3, 83.3, 111.1, 134.5, 136.5, 134.0, 168.8, 158.3, 164.3, 191.2, 217.8];
const h = t.map((s, i) => ({it: i + 1, time: s, box: 32 + Math.round(52 * i / 15), n_rot: 153, n_trans: 81}));
const mean = 24 * t.reduce((a, b) => a + b, 0) / 16, left = twoDLeft(h, 40);
assert.ok(left > 1.6 * mean, `${left} vs mean ${mean}`);         // ~48 min by the mean; ~80 min here
assert.ok(Math.abs(left - 24 * 212) < 24 * 25, String(left));   // the recent pace at the present box
// fewer shifts from the next iteration on (trans 9x9 -> 5x5): the present work counts
const h2 = h.concat([{it: 17, time: 120, box: 84, n_rot: 153, n_trans: 25}]);
assert.ok(twoDLeft(h2, 40) < left);
assert.equal(twoDLeft([], 40), null);
assert.equal(twoDLeft(h, 16), null);
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=HANG_S)
