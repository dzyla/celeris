# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live template route, using ordinary queued jobs on a single simulated GPU."""
import time

import pytest

from celeris import gpulock, livesession as L, scheduler as q
from test_gpulock import _gpus, env as ledger_env  # noqa: F401 - pytest fixture
from test_live_audit import _session, _rows


def test_session_share_overrides_auto_and_resets(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, gb=16)
    assert L.status(p)["jobs_per_gpu"] == 0 and ex.params["jobs_per_gpu"] == 2
    p.set_params(mc, jobs_per_gpu=1, live_share=False)
    L.configure(p, jobs_per_gpu=4)
    assert L.gpu_share(p) == dict(movies=4, class2d=4, three_d=4)
    assert [p.job(j.id).params["jobs_per_gpu"] for j in (mc, pk, ex)] == [1, 4, 4]
    assert L.status(p)["jobs_per_gpu"] == 4
    with pytest.raises(ValueError):
        L.configure(p, jobs_per_gpu=9)
    L.configure(p, jobs_per_gpu=0)
    assert p.job(ex.id).params["jobs_per_gpu"] == 2


def test_route_choice(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, picker="DeepPick")
    assert tuple(_rows(p)) == L.STAGES
    with pytest.raises(ValueError, match="TemplateMatch"):
        L.configure(p, route="template")
    L.set_stage(p, "pick", job="")
    L.configure(p, route="template")
    assert list(_rows(p)) == ["import", "motion", "micgate", "pick", "extract", "reconstruct", "refine"]
    with pytest.raises(ValueError, match="TemplateMatch"):
        L.set_stage(p, "pick", job=pk.id)
    L.configure(p, route="classical")
    assert tuple(_rows(p)) == L.STAGES


def _route(p, pk, ex, monkeypatch):
    L.configure(p, route="template", jobs_per_gpu=4)
    p.set_params(pk, sym="D2")
    for j in (pk, ex):
        p.set_status(j, "running")
    counts = [100]
    orig = L._so_far
    monkeypatch.setattr(L.counts, "_so_far", lambda p, j: (1, counts[0]) if j.id == ex.id else orig(p, j))
    L.set_stage(p, "reconstruct", state="running", options=dict(step=100, every_s=60, min_fit=7.5))
    L.set_stage(p, "refine", state="running")
    # Keep the movie chain in flight. Run the real dispatch, readiness, job creation and status paths.
    for k in ("_t_import", "_t_micgate", "_t_chain"):
        monkeypatch.setattr(L.movies, k, lambda t: None)
    return counts


def _tick(p):
    L.tick(p)
    rows = _rows(p)
    assert not {k: s["error"] for k, s in rows.items() if s.get("error")}
    return L._Tick(p, print)


def test_template_route(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    n = _route(p, pk, ex, monkeypatch)
    t = _tick(p)
    rec = t.job("reconstruct")
    assert rec.type == "Reconstruct" and rec.params["particles"] == ex.id and rec.params["poses"] == pk.id
    assert rec.params["min_fit"] == 7.5 and rec.params["pose_defocus"] and rec.params["sym"] == "D2"
    assert rec.params["jobs_per_gpu"] == 4 and q.live_ready(rec, q.input_status(p), p)
    assert not q.live_ready(rec, {ex.id: "running"}, p)
    assert not t.job("refine")
    p.set_status(rec, "finished", dict(particles=81, resolution_a=6.))
    rf = _tick(p).job("refine")
    assert rf.type == "Refine3D" and rf.params["live"] and rf.params["jobs_per_gpu"] == 4
    assert rf.params["poses"] == rf.params["reference"] == rec.id
    assert rf.params["live_round"]["particles"] == rec.id and rf.params["live_round"]["n"] == 81
    assert rf.params["sym"] == "D2"
    assert q.next_job(p, accept=lambda j: j.id == rf.id), (rf.inputs, rf.params["particles"])
    assert not set(p.jobs().type) & {"Class2D", "Select", "InitialModel"}
    with pytest.raises(ValueError, match="Stop"):
        L.configure(p, route="classical")
    p.set_status(rf, "running")
    L.set_stage(p, "refine", state="paused")
    assert p.job(rf.id).params["live_paused"]
    n[0] += 99
    assert _tick(p).job("reconstruct").id == rec.id
    n[0] += 1
    rec2 = _tick(p).job("reconstruct")
    assert rec2.id != rec.id
    p.set_status(rec2, "finished", dict(particles=170, resolution_a=8.))
    assert _tick(p).job("refine").params["live_round"]["particles"] == rec.id
    L.set_stage(p, "refine", state="running")
    t = _tick(p)
    assert t.st["reconstruct"]["best"] == rec.id
    assert t.job("refine").id == rf.id and t.job("refine").params["live_round"]["particles"] == rec2.id
    assert not t.job("refine").params.get("live_end")
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    p.set_status(ex, "finished")
    assert _tick(p).job("refine").params["live_end"]


def test_reconstruct_timer_and_best_seed(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    n = _route(p, pk, ex, monkeypatch)
    L.set_stage(p, "refine", state="stopped")
    rec = _tick(p).job("reconstruct")
    p.set_status(rec, "finished", dict(particles=81, resolution_a=6.))
    p.set_params(rec, live_at=1)
    assert _tick(p).job("reconstruct").id == rec.id
    n[0] += 1
    rec2 = _tick(p).job("reconstruct")
    assert rec2.id != rec.id
    p.set_status(rec2, "finished", dict(particles=82, resolution_a=7.))
    L.set_stage(p, "refine", state="running")
    rf = _tick(p).job("refine")
    assert rf.params["poses"] == rf.params["reference"] == rec.id
    assert rf.params["live_round"]["particles"] == rec2.id


def test_session_controls_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris.webapp import create, stop_background

    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    client = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    # (the dashboard's own queue would start the session's queued jobs, which the stand-in GPU makes startable: a
    # started job is no longer configure's to change, and the share then came only from a live tick racing the assert)
    stop_background()
    url = "/api/project/session"
    assert client.get(url).json()["route"] == "classical"
    response = client.post(url + "/kind", json=dict(kind="template", rev=client.get(url).json()["kind_rev"]))
    assert response.status_code == 200, response.text
    response = client.post(url, json=dict(jobs_per_gpu=3))
    assert response.status_code == 200, response.text
    rows = {s["stage"]: s for s in response.json()["stages"]}
    assert rows["pick"]["types"] == ["TemplateMatch"]
    assert rows["reconstruct"]["options"]["pose_defocus"] is True
    assert p.job(ex.id).params["jobs_per_gpu"] == 3
    assert client.post(url, json=dict(jobs_per_gpu=1.5)).status_code == 400
    assert client.post(url, json=dict(stage="class2d", state="running")).status_code == 400


def test_real_map_and_live_refinement(tmp_path_factory, monkeypatch):
    """Exercise the image loader, not just the queue. Only the z >= 9.5 cohort reaches refinement."""
    import test_reconstruct as sim
    from types import SimpleNamespace
    from celeris import jobs, jobs_refine3d, reconstruct

    monkeypatch.setattr(sim, "N", 300)
    data = sim.sim.__wrapped__(tmp_path_factory)
    p, pk, ex = data["prj"], data["tm"], data["ex"]
    # Publish only two of the four complete stacks at first, as in a streaming extraction.
    with p._db() as c:
        chunks = c.execute("SELECT * FROM chunks WHERE job_id=? ORDER BY movie_id", (ex.id,)).fetchall()[2:]
        c.executemany("DELETE FROM chunks WHERE job_id=? AND movie_id=?", [r[:2] for r in chunks])
    p.set_params(ex, picks=pk.id)
    for j in (pk, ex):
        p.set_status(j, "running")
    L.configure(p, route="template")
    L.set_stage(p, "pick", job=pk.id)
    L.set_stage(p, "extract", job=ex.id)
    L.set_stage(p, "reconstruct", state="running", options=dict(step=100, min_fit=9.5))
    L.set_stage(p, "refine", state="running", options=dict(settings=dict(n_iter=1, sharpen=False, rescue_frac=0.)))
    t = L._Tick(p, print)
    L._t_reconstruct(t)
    rec = q.next_job(p)
    assert rec.id == t.job("reconstruct").id and reconstruct.default_poses(p, p.job(ex.id)).id == pk.id
    p.set_status(rec, "running")
    reconstruct.run_reconstruct(p, rec, log=sim.Q)
    assert p.summary_of(rec)["particles"] == 50
    t = L._Tick(p, print)
    L._t_reconstruct(t)
    L._t_refine(t)
    rf = q.next_job(p)
    assert rf.id == t.job("refine").id
    p.set_status(rf, "running")

    def arrive(seconds):
        assert p.summary_of(rf)["live"]["rounds"] == 1 and not p.job(rf.id).params.get("live_end")
        with p._db() as c:
            c.executemany("INSERT INTO chunks VALUES (" + ",".join("?" for _ in chunks[0]) + ")", chunks)
        p.set_status(ex, "finished")
        monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
        t = L._Tick(p, print)
        L._t_reconstruct(t)
        last = q.next_job(p)
        assert last.type == "Reconstruct" and last.id != rec.id
        p.set_status(last, "running")
        reconstruct.run_reconstruct(p, last, log=sim.Q)
        t = L._Tick(p, print)
        L._t_reconstruct(t)
        L._t_refine(t)
        assert p.job(rf.id).params["live_end"]

    clock = SimpleNamespace(time=time.time, sleep=arrive, perf_counter=time.perf_counter)
    monkeypatch.setattr(jobs_refine3d, "time", clock)
    out = jobs.run_refine3d(p, rf, log=sim.Q)
    assert out["live"]["rounds"] == 2 and out["start"] == "half maps"
    assert [r["particles"] for r in out["live"]["history"]] == [50, 100]


def test_route_cards():
    from test_live_previews import _node

    _node(r"""
const assert = require('node:assert/strict');
const esc = String, jobs = [], types = {}, laneOptions = () => '';
const s = {state:'stopped', auto:true, help:{}, template_route:true};
const pick = card({...s, stage:'pick', types:['TemplateMatch'], options:{}});
assert.match(pick, /3D map \(TemplateMatch\)/);
assert.doesNotMatch(pick, /blob|DeepPick|FilamentNet|traced filaments/);
const map = card({...s, stage:'reconstruct', types:['Reconstruct'],
  options:{sym:'', step:200, every_s:30, min_fit:7, pose_defocus:true}});
assert.match(map, /Template bias/);
assert.match(map, /data-o="sym"/);
assert.match(map, /data-o="pose_defocus"/);
assert.doesNotMatch(map, /\+new|data-cfg/);
let liveReturn, form;
function jobForm(type,p) {form = [type,p];}
newPicker({route:'template', stages:[]});
assert.deepEqual(form, ['TemplateMatch',{}]);
""")


def test_live_tm_threshold_stop_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import deeppick, pickthreshold, tm2d
    from test_live_deeppick import _mic
    from test_tm2d_job_review import _search_result

    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    a, b = map(int, p.movies()["id"])
    _mic(p, mc, a)
    p.set_status(mc, "running")
    p.set_status(pk, "running")
    calls, polls = [], []

    def search(self, *args, **kwargs):
        calls.append(True)
        return _search_result([[512., 512.], [1024., 1024.]], [9., 11.], threshold=self.s.threshold or 8.)

    def poll(seconds):
        polls.append(seconds)
        assert len(polls) < 6
        if len(polls) == 1:
            assert p.picks(pk, a)["keep"].sum() == 2
            change = L.set_pick_limits(p, threshold=10.)
            assert change["in_place"] and change["pending"]
        elif len(polls) == 2:
            assert not pickthreshold.pending(p.job(pk.id))
            assert p.picks(pk, a)["keep"].sum() == 1
            p.set_params(pk, live_stop=True)

    monkeypatch.setattr(tm2d.Search, "run", search)
    monkeypatch.setattr(tm2d, "summary_figure", lambda *a: None)
    monkeypatch.setattr(deeppick, "time", SimpleNamespace(time=tm2d.time.time, sleep=poll))
    tm2d.run_templatematch(p, pk, log=lambda *a: None)
    assert p.job(pk.id).status == "cancelled"
    _mic(p, mc, b)
    p.set_status(mc, "finished")
    p.set_params(pk, live_end=True, live_stop=False)
    p.set_status(pk, "running")
    tm2d.run_templatematch(p, p.job(pk.id), log=lambda *a: None)
    assert p.job(pk.id).status == "finished"
    assert len(calls) == 2 and L._so_far(p, pk) == (2, 2)


def test_tail_and_replacement_extraction(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    n = _route(p, pk, ex, monkeypatch)
    n[0] = 90
    assert not _tick(p).job("reconstruct")
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    p.set_status(ex, "finished")
    rec = _tick(p).job("reconstruct")
    p.set_status(rec, "finished", dict(particles=80, resolution_a=5.))
    rf = _tick(p).job("refine")
    assert rf.params["live_round"]["particles"] == rec.id
    other = q.queue_job(p, "Extract", dict(picks=pk.id), dict(micrograph_limits="none"))
    L.set_stage(p, "extract", job=other.id)
    t = _tick(p)
    assert p.job(rf.id).status == "cancelled"
    assert not t.job("refine") and not t.st["reconstruct"].get("best")


def test_stopped_refinement_resumes_first_round(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    _route(p, pk, ex, monkeypatch)
    rec = _tick(p).job("reconstruct")
    p.set_status(rec, "finished", dict(particles=80, resolution_a=6.))
    rf = _tick(p).job("refine")
    L.set_stage(p, "refine", state="stopped")
    assert p.job(rf.id).status == "cancelled"
    L.set_stage(p, "refine", state="running")
    assert _tick(p).job("refine").status == "queued"


def test_refine_yields_to_reconstruction_on_one_gpu(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    n = _route(p, pk, ex, monkeypatch)
    rec = _tick(p).job("reconstruct")
    p.set_status(rec, "finished", dict(particles=80, resolution_a=6.))
    rf = _tick(p).job("refine")
    p.set_params(rf, run_gpus=[0])
    p.set_status(rf, "running", dict(live=dict(state="waiting", history=[dict(round=1, select=rec.id)])))
    n[0] += 100
    rec2 = _tick(p).job("reconstruct")
    p.write_summary(rec2, dict(gpu_wait="GPU 0 full"))
    monkeypatch.setattr(q, "stop", lambda p, j: p.set_status(j, "cancelled"))
    assert _tick(p).job("refine").params["live_yield"]
    p.set_status(rec2, "finished", dict(particles=180, resolution_a=5.))
    r = _tick(p).job("refine")
    assert r.id == rf.id and r.status == "queued" and r.params["live_round"]["particles"] == rec2.id


def test_explicit_share_until_reset_on_multiple_cards(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0, 1, 2])
    monkeypatch.setattr(L.gpus, "_movies_over", lambda p: True)
    L.configure(p, jobs_per_gpu=2)
    assert L._share_params(p, None, "three_d", new=True) == dict(jobs_per_gpu=2, live_share=True)
    L.configure(p, jobs_per_gpu=0)
    assert L.gpu_share(p) == dict(movies=3, class2d=None, three_d=None)
    assert L._share_params(p, None, "three_d", new=True) == {}


def test_failed_map_waits_until_settings_are_corrected(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    _route(p, pk, ex, monkeypatch)
    rec = _tick(p).job("reconstruct")
    p.set_status(rec, "failed", dict(error="too few particles above the score cutoff"))
    L.tick(p)
    assert L._Tick(p, print).job("reconstruct").id == rec.id
    L.set_stage(p, "reconstruct", options=dict(min_fit=6., sym="C2", pose_defocus=False))
    new = _tick(p).job("reconstruct")
    assert new.id != rec.id and new.params["min_fit"] == 6.
    assert new.params["sym"] == "C2" and not new.params["pose_defocus"]


def test_live_page_uses_session_controls(tmp_path, monkeypatch):
    import json
    from test_live_previews import _node

    p, *_ = _session(tmp_path, monkeypatch, gb=16)
    classical = L.status(p)
    L.configure(p, route="template", jobs_per_gpu=3)
    _node("const sessions = " + json.dumps([classical, L.status(p)]) + r""";
const assert = require('node:assert/strict');
const esc = String, jobs = [], types = {}, laneOptions = () => '', tidyKey = String;
const window = {}, document = {querySelectorAll: () => [], getElementById: () => null}, elements = {}, $ = id => elements[id] ||= {classList: {toggle() {}, add() {}, remove() {}}, querySelectorAll: () => [], querySelector: () => null, style: {}, dataset: {}};
const setTimeout = () => 0, posted = [];
let session = sessions[0], pageGen = 0, mountGen = 0;      // (dash.js: the page's generations)
let refuse = null, reads = 0;
const busy = [];
const choose = v => { const k = $('#lkindsel'); k.value = v; return k.onchange({target: k}); };   // (the menu itself)
const alerted = [], alert = m => alerted.push(m);
async function api(path, body) {
  if (body) {
    posted.push([path, body]);
    if (path === '/api/project/session/kind') {
      busy.push($('#lkindsel').disabled === true);   // (the menu waits for the answer)
      if (refuse) { session = sessions[1]; const e = new Error(refuse); e.status = 409; throw e; }   // (another choice landed first)
      if (body.kind === 'template') session = sessions[1];
      if (leaveOnKind) mountGen++;                // (another page opened while the kind's request was under way)
    }
  } else if (path === '/api/project/session') reads++;
  return path.endsWith('/queue') ? {jobs_per_gpu:1, n_gpus:1} : session;
}
let PROJECT = '/a', leaveOnKind = false;
const bound = [];       // (dash.js api.bound: requests sent to the project they were made in)
api.bound = () => { const at = PROJECT; return (path, body) => { bound.push([path, body, at]); return api(path, body); }; };
(async () => {
  await refresh();
  assert.match($('#lkind').innerHTML, /value="spa" selected/);
  assert.match($('#lgpu').innerHTML, /value="0">Auto/);
  assert.match($('#lgpu').innerHTML, /GPU yielding \(experimental\)/);
  assert.doesNotMatch($('#lgpu').innerHTML, /id="lyield" checked/);
  await $('#lyield').onchange({target:{checked:true}});
  assert.deepEqual(posted.pop(), ['/api/project/session',{gpu_yield:true,brief:true}]);
  await choose('template');
  await refresh();
  assert.match($('#lgrid').innerHTML, /Template bias/);
  assert.doesNotMatch($('#lgrid').innerHTML, /data-s="(gate|select|class2d|abinitio)"/);
  assert.match($('#lgpu').innerHTML, /selected>3</);
  assert.match($('#lgpu').innerHTML, /6 GB/);
  await $('#ljpg').onchange({target:{value:'4'}});
  // one request carries the kind and the route, with the revision of the choice the page read
  assert.deepEqual(posted, [['/api/project/session/kind',{kind:'template',rev:0}],['/api/project/session',{jobs_per_gpu:4,brief:true}]]);
  // it goes to the project the choice was made in
  assert.deepEqual(bound, [['/api/project/session/kind',{kind:'template',rev:0},'/a']]);
  // from tomography to template poses, another page opened while the request was under way: still one request
  session = Object.assign({}, sessions[1], {kind: 'sta', route: 'classical', kind_rev: 3});
  await refresh();
  bound.length = 0; leaveOnKind = true;
  await choose('template');
  assert.deepEqual(bound, [['/api/project/session/kind',{kind:'template',rev:3},'/a']]);
  // a choice from an older revision is refused: the plain message, the menu back to the session's kind, the page
  // reads the session again, the menu usable again
  leaveOnKind = false; session = sessions[0];
  await refresh();
  refuse = "The session's kind was changed meanwhile: the page now shows it as it is";
  const before = reads, sel = $('#lkindsel');
  await choose('sta');
  assert.deepEqual(alerted, [refuse]);
  assert.equal(sel.value, 'spa');
  assert.ok(!sel.disabled && busy.length === 3 && busy.every(Boolean), busy);
  assert.ok(reads > before, 'the page reads the session again');
  for (let i = 0; i < 50; i++) await new Promise(r => setImmediate(r));     // (the page's read, not awaited, ends)
  assert.match($('#lkind').innerHTML, /value="template" selected/);   // (the choice that landed first, as it is now)
})().catch(e => {console.error(e); process.exitCode = 1;});
""")


def test_kind_and_route_change_together_with_a_revision(tmp_path, monkeypatch):
    """The Live page's kind menu is one call (livesession.set_kind_route, POST /api/project/session/kind): from
    tomography to template poses with a DeepPick on the Pick card, the route is refused and the kind stays - before,
    the kind went through and the route was refused, the session left half changed. A choice made from an older
    revision (another landed first, or two arrived out of order) is refused with a plain message, nothing changed."""
    from fastapi.testclient import TestClient
    from celeris import audit, livesta
    from celeris.webapp import create, stop_background

    p, mc, pk, ex = _session(tmp_path, monkeypatch, picker="DeepPick")
    client = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    stop_background()
    url = "/api/project/session"
    rev = client.get(url).json()["kind_rev"]
    assert rev == 0
    r = client.post(url + "/kind", json=dict(kind="sta", rev=rev))
    assert r.status_code == 400 and "stop the session first" in r.json()["detail"], r.text
    for k in ("import", "motion", "pick", "extract"):                # (the kind changes with every stage stopped)
        L.set_stage(p, k, state="stopped")
    r = client.post(url + "/kind", json=dict(kind="sta", rev=rev))
    assert r.status_code == 200 and r.json()["kind"] == "sta" and r.json()["kind_rev"] == 1, r.text
    r = client.post(url + "/kind", json=dict(kind="template", rev=1))
    assert r.status_code == 400 and "TemplateMatch" in r.json()["detail"], r.text
    assert livesta.kind(p) == "sta" and L.load(p).get("route", "classical") == "classical"
    assert client.get(url).json()["kind_rev"] == 1                  # (refused: nothing changed)
    r = client.post(url + "/kind", json=dict(kind="spa", rev=1))
    assert r.status_code == 200 and r.json()["kind"] == "spa" and r.json()["kind_rev"] == 2, r.text
    # two quick choices from the page at revision 2, arriving out of order: the first to land wins, the other is
    # refused and changes nothing
    L.set_stage(p, "pick", job="")
    r = client.post(url + "/kind", json=dict(kind="template", rev=2))
    assert r.status_code == 200 and r.json()["route"] == "template" and r.json()["kind_rev"] == 3, r.text
    r = client.post(url + "/kind", json=dict(kind="sta", rev=2))
    assert r.status_code == 409 and "changed meanwhile" in r.json()["detail"], r.text
    assert livesta.kind(p) == "spa" and L.load(p)["route"] == "template" and L.load(p)["kind_rev"] == 3
    # the same choice again: nothing to change, no revision used
    r = client.post(url + "/kind", json=dict(kind="template", rev=3))
    assert r.status_code == 200 and r.json()["kind_rev"] == 3
    # a change made another way counts as a revision too (a page that read 3 is refused)
    L.configure(p, route="classical")
    assert client.post(url + "/kind", json=dict(kind="template", rev=3)).status_code == 409
    for bad in (dict(kind="tomo", rev=4), dict(kind="spa"), dict(kind="spa", rev="x"), dict(kind="spa", rev=True)):
        assert client.post(url + "/kind", json=bad).status_code == 400, bad
    # the two old calls are gone
    assert client.post(url, json=dict(route="template")).status_code == 400
    assert client.post(url, json=dict(kind="sta")).status_code == 400
    changes = [e["details"] for e in audit.entries(p, action="live.session_changed")]
    assert [c.get("kind") for c in changes if c.get("kind")][:2] == ["sta", "spa"], changes
    assert any(c.get("route") == "template" for c in changes), changes


def test_stopped_hand_selection_does_not_lock_route(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    j = p.new_job("Select", dict(source=ex.id), [ex], "hand")
    p.set_status(j, "waiting")
    L.set_stage(p, "select", job=j.id, state="stopped")
    L.configure(p, route="template")
    assert "select" not in _rows(p)
    L.configure(p, route="classical")
    assert _rows(p)["select"]["job"] == j.name and p.job(j.id).status == "waiting"


@pytest.mark.parametrize("transient", [None, "database is locked", "exit code -9"])
@pytest.mark.parametrize("yielded", [False, True])
def test_final_map_failure_retries_or_ends_refinement(tmp_path, monkeypatch, transient, yielded):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    n = _route(p, pk, ex, monkeypatch)
    first = _tick(p).job("reconstruct")
    p.set_status(first, "finished", dict(particles=81, resolution_a=6.))
    rf = _tick(p).job("refine")
    p.set_status(rf, "running", dict(live=dict(state="waiting", history=[dict(select=first.id)])))
    n[0] += 1
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    p.set_status(ex, "finished")
    last = _tick(p).job("reconstruct")
    assert last.id != first.id
    if yielded:
        L.configure(p, gpu_yield=True)
        p.set_params(rf, live_yield=True)
        p.set_status(rf, "cancelled", dict(live=dict(best_round=1, history=[dict(select=first.id)])))
    if transient:
        for _ in range(L.MAX_RETRIES):
            p.set_status(last, "failed", dict(error=transient))
            t = _tick(p)
            assert t.job("reconstruct").id != last.id
            assert not t.job("refine").params.get("live_end")
            last = t.job("reconstruct")
    p.set_status(last, "failed", dict(error=transient or "bad map"))
    L.tick(p)
    t = L._Tick(p, print)
    assert t.job("reconstruct").id == last.id and t.st["reconstruct"].get("gave_up")
    if yielded:
        assert t.job("refine").status == "queued"
        assert not t.job("refine").params.get("live_yield")
        assert p.summary_of(rf)["live"]["best_round"] == 1
    assert t.job("refine").params["live_end"]
    assert not L._final_selection(t, first)
    L.set_stage(p, "reconstruct", once=True)
    t = _tick(p)
    assert t.job("reconstruct").id != last.id
    assert not t.st["reconstruct"].get("once")
    assert not t.job("refine").params.get("live_end")


def test_live_share_warns_below_automatic_memory_budget(tmp_path, monkeypatch):
    p, *_ = _session(tmp_path, monkeypatch, gb=16)
    L.configure(p, jobs_per_gpu=5)
    assert "6 GB" in L.status(p)["gpu_warning"]
    L.configure(p, jobs_per_gpu=2)
    assert not L.status(p).get("gpu_warning")


def test_reconstruction_waits_for_host_memory_and_counts_its_start(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    _route(p, pk, ex, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 2.)
    t = _tick(p)
    assert not t.job("reconstruct") and "memory" in t.st["reconstruct"]["why"]
    before = L._starting_gb(t)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 8.)
    t = _tick(p)
    assert t.job("reconstruct").status == "queued"
    assert L._starting_gb(t) == pytest.approx(before + 3.)


def _last_snapshot_due(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    n = _route(p, pk, ex, monkeypatch)
    L.set_stage(p, "refine", options=dict(grow=2.))  # 82 after 81 needs the final-round exception
    first = _tick(p).job("reconstruct")
    p.set_status(first, "finished", dict(particles=81, resolution_a=6.))
    rf = _tick(p).job("refine")
    p.set_status(rf, "running", dict(live=dict(state="waiting", history=[dict(select=first.id)])))
    n[0] += 1
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    p.set_status(ex, "finished")
    return p, rf, first


@pytest.mark.parametrize("yielded", [False, True])
def test_disk_wait_keeps_refinement_open_until_last_snapshot(tmp_path, monkeypatch, yielded):
    p, rf, first = _last_snapshot_due(tmp_path, monkeypatch)
    last = _tick(p).job("reconstruct")
    if yielded:
        L.configure(p, gpu_yield=True)
        p.set_params(rf, live_yield=True)
        p.set_status(rf, "cancelled", dict(live=dict(history=[dict(select=first.id)])))
    p.set_status(last, "failed", dict(error="No space left on device"))
    monkeypatch.setattr(L.jobs, "_disk_of", lambda *a: (p.root, 0.))
    L.tick(p)
    t = L._Tick(p, print)
    assert t.st["reconstruct"]["gave_up"] and t.job("reconstruct").id == last.id
    assert not t.job("refine").params.get("live_end")
    assert t.job("refine").status == ("cancelled" if yielded else "running")
    monkeypatch.setattr(L.jobs, "_disk_of", lambda *a: (p.root, L.DISK_RESUME_GB + 1))
    retry = _tick(p).job("reconstruct")
    assert retry.id != last.id
    p.set_status(retry, "finished", dict(particles=82, resolution_a=6.))
    rf = _tick(p).job("refine")
    assert rf.params["live_round"]["select"] == retry.id and rf.params["live_end"]


def test_final_reconstruction_can_reclaim_memory_from_idle_refinement(tmp_path, monkeypatch):
    p, rf, first = _last_snapshot_due(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 3.)
    t = _tick(p)
    assert t.job("reconstruct").id == first.id
    assert t.job("refine").status == "cancelled"
    assert t.job("refine").params["live_yield_mem"]
    assert _tick(p).job("refine").status == "cancelled"
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 10.)
    last = _tick(p).job("reconstruct")
    assert last.id != first.id and last.status == "queued"
    p.set_status(last, "finished", dict(particles=82, resolution_a=6.))
    resumed = _tick(p).job("refine")
    assert resumed.id == rf.id and resumed.status == "queued"
    assert resumed.params["live_round"]["select"] == last.id and resumed.params["live_end"]


def test_disk_recovery_counts_runs_not_polls_waiting_for_memory(tmp_path, monkeypatch):
    p, rf, first = _last_snapshot_due(tmp_path, monkeypatch)
    last = _tick(p).job("reconstruct")
    p.set_status(last, "failed", dict(error="No space left on device"))
    monkeypatch.setattr(L.jobs, "_disk_of", lambda *a: (p.root, L.DISK_RESUME_GB + 1))
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 3.)
    for _ in range(L.MAX_RETRIES + 2):
        L.tick(p)
        t = L._Tick(p, print)
        assert t.job("reconstruct").id == last.id
        assert not t.job("refine").params.get("live_end")
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 10.)
    retry = _tick(p).job("reconstruct")
    assert retry.id != last.id and retry.status == "queued"


@pytest.mark.parametrize("launch", ["no-ledger", "running", "queued", "after", "last-map-ready"])
def test_final_reconstruct_beside_waiting_refinement(tmp_path, monkeypatch, ledger_env, launch, request):
    from test_live_gate import _over

    table = gpulock.gpu_table
    ledger_env(gpus=_gpus(n=1, total=49152))
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    if launch == "no-ledger":
        monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    elif gpulock.fcntl is None:
        pytest.skip("the machine ledger requires flock")
    else:
        monkeypatch.setattr(gpulock, "gpu_table", table)
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    n = _route(p, pk, ex, monkeypatch)
    L.configure(p, jobs_per_gpu=0)
    L.set_stage(p, "refine", options=dict(min_particles=50000))
    n[0] = 60000
    first = _tick(p).job("reconstruct")
    p.set_status(first, "finished", dict(particles=n[0], resolution_a=6.))

    def start(rf):
        if launch != "no-ledger":
            held = q.claim_job(p, rf, [0])
            assert held and held.hold
            request.addfinalizer(held.release)
            assert held.hold.share == 5
        p.set_params(rf, run_gpus=[0])
        p.set_status(rf, "running", dict(live=dict(state="waiting", history=[dict(select=first.id)])))

    if launch != "after":
        rf = _tick(p).job("refine")
        assert rf.params["jobs_per_gpu"] == 5
        if launch in ("no-ledger", "running"):
            start(rf)

    n[0] += 1
    for j in (mc, pk, ex):
        p.set_status(j, "finished")
    _over(p)
    # _route disables the movie tick, which normally records the end of collection.
    t = L._Tick(p, print)
    t.set("import", over=True)
    t.flush()
    t = _tick(p)
    final = t.job("reconstruct")
    assert final.id != first.id and final.params["live_extracted"] == 60001
    if launch == "last-map-ready":
        # The reconstruction starts first. The queued refinement can then use the whole card.
        p.set_status(final, "finished", dict(particles=n[0], resolution_a=6.))
        last = _tick(p).job("refine")
        assert last.params["live_end"] and last.params["live_round"]["select"] == final.id
        assert q.job_limit(last, 1) == 1
        return
    if launch in ("queued", "after"):
        rf = t.job("refine")
        assert rf.status == "queued"
        if launch == "queued":
            assert q.next_job(p).id == rf.id  # older refinement gets the first claim
        start(rf)
    t = _tick(p)  # the next tick also updates the queued job's share
    assert not t.job("refine").params.get("live_end")
    placed = q.claim_job(p, t.job("reconstruct"), [0])
    assert placed and placed.gpus == [0], p.summary_of(final)
    placed.release()
    p.set_status(final, "finished", dict(particles=n[0], resolution_a=6.))
    last = _tick(p).job("refine")
    assert last.id == rf.id and last.params["live_round"]["select"] == final.id
    assert last.params["live_end"]
