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
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=20)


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
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=20)
