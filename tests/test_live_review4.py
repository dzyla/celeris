# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live release defaults and transitions, on CPU with simulated GPU claims."""
import pytest

from celeris import livesession as L, micfree, scheduler as q
from test_live_audit import _session, _rows
from test_live_deeppick import _mic
from test_live_sim_fixes import _two_waiting


def test_session_yield_setting(tmp_path, monkeypatch):
    from celeris.webapp import create
    from fastapi.testclient import TestClient
    p, *_ = _session(tmp_path, monkeypatch)
    folder = tmp_path / "web"
    folder.mkdir()
    monkeypatch.setattr(q, "claim_job", lambda *a, **k: None)
    client = TestClient(create(str(folder), project_dir=p.root))
    url = "/api/project/session"
    assert client.get(url).json()["gpu_yield"] is False
    assert client.post(url, json={"gpu_yield": "false"}).status_code == 400
    for value in (True, False):
        assert client.post(url, json={"gpu_yield": value}).json()["gpu_yield"] is value
        assert L.load(p)["gpu_yield"] is value
    client.close()


def test_single_card_keeps_slots_and_explains_wait(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    for j in (mc, pk):
        p.set_status(j, "running", dict(live=dict(state="waiting")), pid=12340000 + j.id)
        p.set_params(j, run_gpus=[0], run_live=True)
    _mic(p, mc, int(p.movies()["id"].iloc[0]))
    # A picker with no output yet still needs its unread micrograph during cleanup.
    p.write_summary(pk, dict(live=dict(state="waiting")))
    waiter = p.new_job("InitialModel", {}, [], "ready")
    p.set_status(waiter, "queued", dict(gpu_wait="GPU 0: 2 of 2 slots used"))
    L.set_stage(p, "abinitio", job=waiter.id, state="running")
    L.set_stage(p, "motion", auto=False)
    assert q.claim_job(p, ex, [0]) is None
    L._yield_movies(L._Tick(p, print))
    assert not p.job(pk.id).params.get("live_yield")
    assert pk.id in micfree._readers(p, mc, p.jobs())[0]
    why = _rows(p)["extract"]["why"]
    assert "2 of 2 slots" in why and "Live → Jobs per GPU" in why and "stop a stage" in why
    L.configure(p, jobs_per_gpu=3)
    assert q.claim_job(p, p.job(ex.id), [0]).limit == 3


def test_card_distinguishes_gpu_memory_and_queue_order_from_full_slots(tmp_path, monkeypatch):
    p, _, _, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    for wait in ("GPU 0: 1 of 2 slots used (3.0 GB free, need 4 GB)",
                 "GPU 0: kept for project A job 012, waiting longer"):
        p.write_summary(ex, dict(gpu_wait=wait))
        why = _rows(p)["extract"]["why"]
        assert wait in why and "Jobs per GPU" not in why
    p.write_summary(ex, dict(gpu_wait="GPU 0: project A job 012, {t:12345}"))
    assert "Live → Jobs per GPU" in _rows(p)["extract"]["why"]


@pytest.mark.parametrize("stage", ["class2d", "refine"])
def test_waiting_round_releases_for_movie_stage(tmp_path, monkeypatch, stage):
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    p.set_status(mc, "queued", dict(gpu_wait="GPU 3 full"))
    j = p.job((rf if stage == "refine" else c2).id)
    t = L._Tick(p, print)
    if stage == "refine":
        L._refine_live(t, t.job("select"), j)
    else:
        L._t_class2d(t)
    assert p.job(j.id).status == "cancelled"
    assert p.job(j.id).params.get("live_yield")


def test_paused_yielded_class2d_finishes_without_more_particles(tmp_path, monkeypatch):
    from test_live_gate import _over
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    assert not L.load(p)["gpu_yield"]
    sel = L._Tick(p, print).job("select")
    p.set_params(sel, source=c2.id, source_round=1)
    p.set_status(ex, "running")
    p.set_status(rf, "queued", dict(gpu_wait="GPU 3: 2 of 2 slots used"))
    L.tick(p)
    assert p.job(c2.id).params.get("live_yield")
    p.set_status(rf, "running", dict(live=dict(state="waiting", history=[dict(select=sel.id)])))
    L.set_stage(p, "class2d", state="paused")
    L.tick(p)
    assert p.job(c2.id).status == "cancelled" and p.job(c2.id).params.get("live_yield")
    L.set_stage(p, "class2d", state="running")
    _over(p)
    for j in (mc, ex):
        p.set_status(j, "finished")
    L.tick(p)
    assert p.job(c2.id).status == "queued" and not p.job(c2.id).params.get("live_yield")
    assert not p.job(rf.id).params.get("live_end")
    p.set_status(c2, "finished", dict(round=1))
    L.tick(p)
    assert p.job(rf.id).params.get("live_end")


def test_paused_yielded_refine_resumes_after_class2d_retry(tmp_path, monkeypatch):
    from test_live_faults import _fail
    from test_live_gate import _over
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    assert not L.load(p)["gpu_yield"]
    previous = L._Tick(p, print).job("select")
    ab = p.new_job("InitialModel", dict(select=previous.id), [previous])
    p.set_status(ab, "finished")
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    p.set_params(c2, live_extracted=60)  # retry with 90 particles now available
    _fail(p, c2, "database is locked")
    L.tick(p)
    assert p.job(c2.id).status == "queued"
    p.write_summary(c2, dict(gpu_wait="GPU 3: 2 of 2 slots used"))
    L.tick(p)
    assert p.job(rf.id).params.get("live_yield")
    L.set_stage(p, "refine", state="paused")
    L.tick(p)
    assert p.job(rf.id).status == "cancelled" and p.job(rf.id).params.get("live_yield")
    L.set_stage(p, "refine", state="running")
    _over(p)
    p.set_status(mc, "finished")
    p.set_status(p.job(ex.id), "finished")   # (the movie jobs end: no selection is final while the extraction runs)
    p.set_status(c2, "finished", dict(round=2, live=dict(extracted=90)))
    sel = p.new_job("Select", dict(source=c2.id, source_round=2), [c2])
    p.set_status(sel, "finished", dict(particles=61))
    L.set_stage(p, "select", job=sel.id)
    L.tick(p)
    assert L.load(p)["stages"]["refine"]["job"] == rf.id
    resumed = p.job(rf.id)
    assert resumed.status == "queued" and resumed.params["live_round"]["select"] == sel.id
    assert resumed.params.get("live_end") and not resumed.params.get("live_yield")


def test_paused_yielded_movie_waits_for_play(tmp_path, monkeypatch):
    _, p, mc, ex, _, _ = _two_waiting(tmp_path, monkeypatch)
    p.set_params(mc, live_yield=ex.id)
    p.set_status(mc, "cancelled")
    L.set_stage(p, "motion", state="paused")
    L.tick(p)
    assert p.job(mc.id).status == "cancelled" and p.job(mc.id).params.get("live_yield") == ex.id
    L.set_stage(p, "motion", state="running")
    L.tick(p)
    assert p.job(mc.id).status == "queued" and not p.job(mc.id).params.get("live_yield")


@pytest.mark.parametrize("disable", [False, True])
def test_clear_suspensions_on_upgrade_or_disable(tmp_path, monkeypatch, disable):
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    old = p.new_job("Class2D", dict(live=True, stream=True, particles=ex.id), [ex])
    if disable:
        L.configure(p, gpu_yield=True)
    for j in (mc, c2, rf, old):
        p.set_params(j, live_yield=True)
        p.set_status(p.job(j.id), "cancelled", p.summary_of(j))
    if disable:
        L.configure(p, gpu_yield=False)
    else:
        L.tick(p)
    assert q.job_status(p.job(mc.id)) == "queued"
    # An active round that made room resumes when work arrives, unless explicitly reset.
    for j in (c2, rf):
        assert q.job_status(p.job(j.id)) == ("queued" if disable else "suspended")
    assert q.job_status(p.job(old.id)) == "cancelled"
    assert not any(p.job(j.id).params.get("live_yield") for j in (mc, old))


@pytest.mark.parametrize("yielding", [False, True])
def test_replace_extract_after_wait_keeps_old_classes_without_suspension(tmp_path, monkeypatch, yielding):
    from pathlib import Path
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=yielding)
    seeds = Path(c2.out("classes.mrcs"))
    seeds.write_bytes(b"previous classes")
    p.set_status(mc, "queued", dict(gpu_wait="GPU 3 full"))
    L._t_class2d(L._Tick(p, print))
    assert q.job_status(p.job(c2.id)) == "suspended"
    replacement = q.queue_job(p, "Extract", dict(picks=ex.params["picks"]), dict(particle_a=180.))
    L.set_stage(p, "extract", job=replacement.id)
    assert q.job_status(p.job(c2.id)) == "cancelled"
    L._t_class2d(L._Tick(p, print))
    assert not p.job(c2.id).params.get("live_yield")
    assert L.load(p)["stages"]["class2d"]["state"] == "running"
    assert seeds.read_bytes() == b"previous classes"


def test_full_size_extraction_wait_does_not_suspend_refine(tmp_path, monkeypatch):
    _, p, _, ex, rf, _ = _two_waiting(tmp_path, monkeypatch)
    sel = p.new_job("Select", {}, [ex])
    p.set_status(sel, "finished", dict(particles=100))
    full = p.new_job("Extract", dict(live_snapshot=True), [sel])
    p.set_status(full, "queued", dict(gpu_wait="GPU 3 full"))
    p.set_params(rf, live_round=dict(select=sel.id, particles=full.id, n=100))
    p.write_summary(rf, dict(live=dict(state="waiting_particles", waiting_for=full.name)))
    t = L._Tick(p, print)
    L._refine_live(t, sel, p.job(rf.id))
    t.flush()
    assert "Live → Jobs per GPU" in _rows(p)["refine"]["why"]
    assert p.job(rf.id).status == "running"
    assert not p.job(rf.id).params.get("live_yield")


@pytest.mark.parametrize("error", ["database is locked", "No space left on device", "bad settings"])
def test_live_extract_failure_waits_for_terminal_decision(tmp_path, monkeypatch, error):
    from test_live_faults import _fail
    _, p, _, ex, _, _ = _two_waiting(tmp_path, monkeypatch)
    batch = q.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=2))
    _fail(p, ex, error)
    monkeypatch.setattr(L.jobs, "_disk_of", lambda *a: (p.root, 0.))
    assert q.next_job(p, accept=lambda j: j.id == batch.id) is None
    assert p.job(batch.id).status == "queued" and ex.id not in q.stopped_kept(p)
    t = L._Tick(p, print)
    result = L._retry(t, "extract", p.job(ex.id))
    t.flush()
    if error == "bad settings":
        assert result is None and ex.id in t.terminal
        assert q.next_job(p, accept=lambda j: j.id == batch.id).id == batch.id
        # A new failure of the same job needs its own decision.
        p.set_status(p.job(ex.id), "running")
        _fail(p, ex, "database is locked")
    else:
        assert result == (1 if error == "database is locked" else None)
    assert q.input_status(p)[ex.id] == "waiting"
    assert q.next_job(p, accept=lambda j: j.id == batch.id) is None
    assert p.job(batch.id).status == "queued"
    L.set_stage(p, "extract", state="stopped")
    assert q.input_status(p)[ex.id] == "finished"
    assert q.next_job(p, accept=lambda j: j.id == batch.id).id == batch.id


@pytest.mark.parametrize("state", ["retry", "disk", "suspended"])
def test_cleanup_protects_unread_first_micrograph(tmp_path, monkeypatch, state):
    from test_live_faults import _fail
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    L.set_stage(p, "extract", state="stopped")
    mid = int(p.movies()["id"].iloc[0])
    _mic(p, mc, mid)
    if state == "suspended":
        L.configure(p, gpu_yield=True)
        p.set_params(pk, live_yield=ex.id)
        p.set_status(pk, "cancelled")
    else:
        _fail(p, pk, "No space left on device" if state == "disk" else "database is locked")
        monkeypatch.setattr(L.jobs, "_disk_of", lambda *a: (p.root, 0.))
        t = L._Tick(p, print)
        L._retry(t, "pick", p.job(pk.id))
        t.flush()
    assert not micfree.plan(p, mc)["ids"]
    assert pk.id in micfree._readers(p, mc, p.jobs())[0]
    L.set_stage(p, "pick", state="stopped")
    assert micfree.plan(p, mc)["ids"] == [mid]


def test_stream_releases_only_slot_for_adopted_extract_retry(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import jobs_class2d as c
    from test_live_deeppick import _project

    p, imp, mc, _, _ = _project(tmp_path)
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    L.configure(p, jobs_per_gpu=1)
    p.set_status(mc, "finished")
    pk = q.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.))
    p.set_status(pk, "finished")
    ex = q.queue_job(p, "Extract", dict(picks=pk.id), {})
    p.set_status(ex, "running", pid=123456789)
    p.set_params(ex, run_gpus=[0], run_live=False)
    stream = q.queue_job(p, "Class2D", dict(particles=ex.id), dict(stream=True, n_classes=2))
    assert q.beside(p, stream).id == ex.id and q.claim_job(p, stream, [0]) is not None
    p.set_params(stream, run_gpus=[0])
    polls = []

    def poll(_):
        assert not polls, "stream still holds the only slot while Extract waits to retry"
        polls.append(1)
        for k, j in zip(("import", "motion", "pick", "extract"), (imp, mc, pk, ex)):
            L.set_stage(p, k, job=j.id, state="running")
        p.set_status(p.job(ex.id), "failed", dict(error="database is locked"))
        t = L._Tick(p, print)
        L._chain_live(t, "extract", p.job(ex.id), False, 0, 0)
        assert p.job(ex.id).status == "queued" and q.claim_job(p, p.job(ex.id), [0]) is None

    monkeypatch.setattr(c, "time", SimpleNamespace(time=c.time.time, sleep=poll))
    monkeypatch.setattr(c, "particle_source", lambda *a: SimpleNamespace(N=0))
    with pytest.raises(RuntimeError, match="failed"):
        q.run_job(p, stream, log=lambda *a: None)
    assert polls and p.job(stream.id).status == "failed"
    assert q.next_job(p, claim=lambda j: q.claim_job(p, j, [0])).id == ex.id
    assert q.claim_job(p, p.job(ex.id), [0]).gpus == [0]


@pytest.mark.parametrize("end", ["cancelled", "failed"])
@pytest.mark.parametrize("kind", ["Pick", "Extract", "Denoise"])
def test_follow_on_retained_output_finishes(tmp_path, kind, end):
    import numpy as np
    from test_denoise import _project as denoise_project, SMALL
    from test_follow_resume import _project, _add_mic, _picks, DIAM

    if kind == "Denoise":
        p, up = denoise_project(tmp_path, n_mics=4, finished=False)
        inputs, settings = dict(micrographs=up.id), dict(SMALL, steps=2)
    else:
        p, up, ids = _project(tmp_path, 2)
        rng = np.random.default_rng(5)
        _add_mic(p, up, ids[0], rng)
        inputs = dict(micrographs=up.id)
        settings = dict(diameter_a=DIAM, figures="none", region_filter=False)
        if kind == "Extract":
            p.set_status(up, "finished")
            up = q.queue_job(p, "Pick", inputs, settings)
            _picks(p, up, ids[0], rng)
            inputs, settings = dict(picks=up.id), dict(particle_a=DIAM, raw_box=90, micrograph_limits="none")
    p.set_status(up, "running", pid=123456789)
    p.set_status(p.job(up.id), end, dict(error="stopped by the user" if end == "cancelled" else "bad settings"))
    job = q.queue_job(p, kind, inputs, settings, params=dict(follow=True))
    assert job.params["follow"] and q.next_job(p).id == job.id
    q.run_job(p, job, log=lambda *a: None)
    assert p.job(job.id).status == "finished", p.summary_of(job)
    if kind == "Denoise":
        assert p.summary_of(job)["denoised"] == 4
    else:
        assert q.done_count(p, job) == 1


@pytest.mark.parametrize("end", ["cancelled", "failed"])
def test_follow_observes_end_between_start_and_first_poll(tmp_path, monkeypatch, end):
    from celeris import pipeline
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick")
    p.set_status(mc, "running", pid=123456789)
    p.set_params(pk, live=False, follow=True)
    p.set_status(pk, "running")
    p.set_status(p.job(mc.id), end)
    assert pipeline.followed(p, [p.job(pk.id)]).id == mc.id


def test_follow_form_hides_beside_on_live_input():
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    dash = Path(L.__file__).parent.with_name("web").joinpath("dash.js").read_text(encoding="utf-8")
    form = dash[dash.index("function followForm("):dash.index("const followValue")]
    form += dash[dash.index("const followsOf ="):dash.index("const resumableType")]       # (followUp, followInputs)
    subprocess.run([node, "-"], input=form + """
const assert = require('node:assert/strict');
const jobs = [{id:2, name:'002_motion', status:'running', type:'MotionCtf', live_stage:true}];
const types = {Pick:{type:'Pick', follows:['MotionCtf'], inputs:[{name:'micrographs', types:['MotionCtf']}]}}, esc = String;   // (served)
const slot = {querySelector:()=>null}, sel = {value:'2',addEventListener:()=>{}};
const $ = id => ({'#fwslot':slot,'#in_micrographs':sel})[id];
followForm('Pick', {});
assert.equal(slot.innerHTML, '');
jobs[0].live_stage = false;
followForm('Pick', {});
assert.match(slot.innerHTML, /now beside it/);
""", text=True, encoding="utf-8", check=True)


def test_regular_2d_warns_only_on_running_live_extract():
    from pathlib import Path
    from test_live_previews import _node
    dash = Path(L.__file__).parent.with_name("web").joinpath("dash.js").read_text(encoding="utf-8")
    _node(dash[dash.index("function followForm("):dash.index("const followValue")] + """
const assert = require('node:assert/strict');
const LANES = {lanes:[{scope:'user'}]}, jobs = [{id:4, type:'Extract', live_stage:true, status:'running'}];
const slot = {}, sel = {value:'4',addEventListener:(e,f)=>sel.draw=f};
const stream = {checked:false,addEventListener:(e,f)=>stream.draw=f};
const $ = id => ({'#fwslot':slot,'#in_particles':sel,'#f_stream':stream})[id];
followForm('Class2D', {});
assert.match(slot.innerHTML, /wait.*Live extraction.*end/i);
stream.checked = true; stream.draw();
assert.doesNotMatch(slot.innerHTML, /wait/i);
stream.checked = false; jobs[0].status = 'finished'; sel.draw();
assert.equal(slot.innerHTML, '');
""")
