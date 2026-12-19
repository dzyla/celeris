# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running TemplateMatch on its own page and as the Live pick stage, before close_tables or a final summary."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from celeris import livesession, tm2d
from celeris.webapp import create
from test_follow_resume import _running_here
from test_tm2d_job_review import _result, _tm_project


def _running_tm(tmp_path):
    p, mc, tm, mids = _tm_project(tmp_path, n_mics=3, params=dict(threshold=8.0))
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
def test_live_and_job_page_route_running_tm_to_pick_panel():
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    render = dash[dash.index("function renderStage("):].split("\n}", 1)[0] + "\n}"
    script = """
const assert = require('node:assert/strict');
const st = {innerHTML: ''}, $ = () => st, document = {querySelectorAll: () => []};
let viewer = null, current = '', shown;
const esc = String, api = async url => url.endsWith('/session')
    ? {stages: [{stage:'pick', name:'Pick', job:job.name}]} : job;
const job = {type:'TemplateMatch', name:'003_tm', status:'running', params:{live:true}};
const stageMicPanel = (el, j) => { shown = ['panel', j.name]; };
const window = {}, CelerisTM = window.CelerisTM = {mount: (el, o) => { shown = ['finished', o.job.name]; }};
const file = null, css = null, THEME = null, plotLayout = null, chartSpec = null, chartColour = null;
""" + (web / "live.js").read_text(encoding="utf-8") + render + """
(async () => {
  const opts = liveJobOptions({stage:'pick', types:['Pick','TemplateMatch'], job:job.name}, [job,{type:'Pick',name:'002_pick'}]);
  assert.ok(opts.includes('value="003_tm" selected'));
  await focusStage('pick');
  assert.equal(current, job.name);
  assert.deepEqual(shown, ['panel', job.name]);
  shown = null;
  renderStage({...job, params:{}});
  assert.deepEqual(shown, ['panel', job.name]);
  renderStage({...job, status:'finished'});
  assert.deepEqual(shown, ['finished', job.name]);
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_tm_panel_keeps_zero_picks_and_draws_score_and_depth():
    web = Path(__file__).resolve().parents[1] / "celeris" / "web"
    dash = (web / "dash.js").read_text(encoding="utf-8")
    rows = dash[dash.index("function tmPanelRows("):dash.index("function stageMicPanel(")]
    script = "const window = {};\n" + (web / "tm.js").read_text(encoding="utf-8") + rows + """
const assert = require('node:assert/strict');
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
