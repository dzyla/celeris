# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live on one card, including the Windows queue without flock. CPU only."""
import os
import socket
import sys
from types import SimpleNamespace

import pytest

from celeris import gpulock, livesession as L, pipeline as pl, scheduler as q, tm2d
from test_gpulock import _gpus, env as ledger_env, fake_job  # noqa: F401 - pytest fixtures
from test_live_deeppick import _project, _mic
from test_tm2d_job_review import _template, _search_result, COARSE


def _session(tmp_path, monkeypatch, picker="TemplateMatch", gb=48):
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [dict(index=0, total_gb=gb, free_gb=gb)])
    monkeypatch.setattr(q, "free_gb_nvidia", lambda g: gb)
    p, imp, mc, _, _ = _project(tmp_path, 2)
    opts = dict(figures="none", template_file=_template(tmp_path), **COARSE) if picker == "TemplateMatch" else {}
    pk = q.queue_job(p, picker, dict(micrographs=mc.id), dict(diameter_a=120., **opts))
    ex = q.queue_job(p, "Extract", dict(picks=pk.id), dict(micrograph_limits="none"))
    for k, j in zip(("import", "motion", "pick", "extract"), (imp, mc, pk, ex)):
        L.set_stage(p, k, job=j.id, state="running")
    return p, *(p.job(j.id) for j in (mc, pk, ex))


def _rows(p):
    return {s["stage"]: s for s in L.status(p)["stages"]}


@pytest.mark.parametrize("picker", ["Pick", "DeepPick", "TemplateMatch"])
def test_live_share_and_follow(tmp_path, monkeypatch, picker):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, picker)
    for j in (mc, pk, ex):
        assert j.params["live"] and j.params["jobs_per_gpu"] == 5
        assert q.live_ready(j, q.input_status(p), p)
    assert pk.params["follow"] and ex.params["follow"]
    assert q.job_count(pk) == 1
    L.set_stage(p, "extract", state="paused")
    assert p.job(ex.id).params["live_paused"]
    L.set_stage(p, "extract", state="running")
    assert not p.job(ex.id).params["live_paused"]


def test_tm_needs_map_and_pick_needs_classes(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick")
    for j, key in [(pk, "templates"), (ex, "select"), (ex, "recenter"),
                   (p.new_job("TemplateMatch", dict(live=True), [mc], "tm"), "template")]:
        p.set_params(j, **{key: 99})
        status = {mc.id: "running", pk.id: "running", 99: "queued"}
        assert not q.live_ready(p.job(j.id), status, p)
        status[99] = "finished"
        assert q.live_ready(p.job(j.id), status, p)
        p.set_params(j, **{key: 0})


@pytest.mark.parametrize("continuous", [True, False])
def test_tm_stream_publishes_before_ending(tmp_path, monkeypatch, continuous):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    a, b = map(int, p.movies()["id"])
    p.set_status(mc, "running")
    p.set_status(pk, "running")
    p.set_params(pk, live=continuous)
    monkeypatch.setattr(tm2d.Search, "run", lambda *a, **k: _search_result([[512., 512.]], [10.]))
    monkeypatch.setattr(tm2d, "summary_figure", lambda *a: None)
    monkeypatch.setattr(pl, "followed", lambda *args: p.job(mc.id))
    monkeypatch.setattr(p, "is_running", lambda j: True)
    if not continuous:
        _mic(p, mc, a)
    steps = []

    def poll(seconds):
        steps.append(seconds)
        assert len(steps) < 9
        if continuous and len(steps) == 1:
            _mic(p, mc, a)
            L.set_stage(p, "pick", state="paused")
        elif continuous and len(steps) == 2:
            assert not q.done_count(p, pk)
            L.set_stage(p, "pick", state="running")
        elif b not in pl._ids_of(p, mc):
            assert p.job(pk.id).status == "running"
            assert q.beside(p, ex).id == pk.id
            assert pl._live_input(p, ex)[0] == [a]
            assert p.picks(pk, a)["keep"].sum() == 1
            assert _rows(p)["pick"]["picks"] == 1
            if continuous:
                p.set_status(ex, "running")
                pl._run(p, [p.job(ex.id)], [a], log=lambda *a: None, finish_jobs=False)
                assert L._so_far(p, ex) == (1, 1)
            _mic(p, mc, b)
            p.set_status(mc, "finished")
            p.set_params(pk, live_end=True)

    from celeris import deeppick
    monkeypatch.setattr(deeppick, "time", SimpleNamespace(time=tm2d.time.time, sleep=poll))
    out = tm2d.run_templatematch(p, pk, log=lambda *a: None)
    assert p.job(pk.id).status == "finished" and out["micrographs"] == 2
    assert pl._ids_of(p, pk) == [a, b] and out["picks"] == 2
    p.set_status(pk, "cancelled")
    assert q.input_status(p)[pk.id] == "finished"


def test_windows_no_ledger_share_and_wait(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    monkeypatch.setattr(gpulock, "fcntl", None)
    assert gpulock.ledger() is None
    monkeypatch.setattr(q, "gpus_in_use", lambda *args: {0: 2})
    assert q.claim_job(p, ex, [0]) is None
    assert "GPU 0" in p.summary_of(ex)["gpu_wait"] and "GPU 0" in _rows(p)["extract"]["why"]
    monkeypatch.setattr(q, "gpus_in_use", lambda *args: {0: 1})
    monkeypatch.setattr(q, "free_gb_nvidia", lambda g: 3.0)
    assert q.claim_job(p, ex, [0]) is None
    assert "3.0 GB free" in _rows(p)["extract"]["why"]
    monkeypatch.setattr(q, "free_gb_nvidia", lambda g: 8.0)
    assert q.claim_job(p, ex, [0]).gpus == [0]
    assert not p.summary_of(ex).get("gpu_wait")
    launched = {}
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])

    def launch(cmd, **kw):
        launched.update(kw["env"])
        return SimpleNamespace(pid=os.getpid())
    monkeypatch.setattr(q.subprocess, "Popen", launch)
    q.start(p, ex, gpus=[0], stdout=None)
    assert launched["CELERIS_GPU_SHARE"] == "2" and "pass_fds" not in launched


def test_live_form_assigns_before_queue_launch(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, mc, pk, old = _session(tmp_path, monkeypatch, "Pick")
    web = tmp_path / "web"
    web.mkdir()
    monkeypatch.setattr(q, "claim_job", lambda *a, **kw: None)
    client = TestClient(create(str(web), project_dir=p.root))
    body = dict(type="Extract", inputs=dict(picks=pk.id), settings=dict(raw_box=220), live_stage="extract")
    result = client.post("/api/project/new", json=body)
    assert result.status_code == 200, result.text
    ex = p.job(result.json()["job"])
    assert L.load(p)["stages"]["extract"]["job"] == ex.id
    assert ex.params["live"] and ex.params["follow"] and ex.params["jobs_per_gpu"] == 5
    assert p.job(old.id).status == "cancelled"
    edit = dict(job=ex.name, settings=dict(raw_box=224), live_stage="extract", gpu_share=dict(jobs_per_gpu=2))
    result = client.post("/api/project/edit", json=edit)
    assert result.status_code == 200, result.text
    assert p.job(ex.id).params["jobs_per_gpu"] == 2
    assert not p.job(ex.id).params.get("live_share")
    wrong = q.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=90.))
    retry = dict(body, inputs=dict(picks=wrong.id), request_id="retry-on-live-input")
    assert client.post("/api/project/new", json=retry).status_code == 400
    assert L.load(p)["stages"]["extract"]["job"] == ex.id
    retry["inputs"] = body["inputs"]
    result = client.post("/api/project/new", json=retry)
    assert result.status_code == 200 and p.job(result.json()["job"]).params["live"]
    client.close()


def test_single_card_idle_movie_makes_room(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    L.configure(p, gpu_yield=True)
    ids = list(map(int, p.movies()["id"]))
    for m in ids:
        _mic(p, mc, m)
    for j in (mc, pk):
        p.set_status(j, "running", dict(live=dict(state="waiting")))
        p.set_params(j, run_gpus=[0], run_live=True, run_pid=10000 + j.id, run_host=socket.gethostname())
    p.write_summary(ex, dict(gpu_wait="GPU 0: 2 of 2 slots used"))
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")   # (their processes hold the card's slots)
    L.tick(p)
    assert not p.job(mc.id).params.get("live_yield")  # Extract has nothing to do yet
    import numpy as np
    p.add_picks(pk, ids[0], dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0, 1])
    L.tick(p)
    assert not p.job(mc.id).params.get("live_yield")
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    for stage in ("motion", "pick"):
        L.set_stage(p, stage, auto=False)
    L.tick(p)
    assert not p.job(mc.id).params.get("live_yield") and not p.job(pk.id).params.get("live_yield")
    for stage in ("motion", "pick"):
        L.set_stage(p, stage, auto=True)
    L.tick(p)
    assert p.job(mc.id).params["live_yield"] == ex.id
    assert not p.job(pk.id).params.get("live_yield")
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.01)
    monkeypatch.setattr(pl, "finish", lambda project, j, status: p.set_status(j, status))
    assert pl._live(p, [p.job(mc.id)])["status"] == "cancelled"
    L.tick(p)  # the queue has not had a pass since motion returned its slot
    assert not p.job(pk.id).params.get("live_yield")
    p.set_status(ex, "running")
    L.tick(p)
    assert p.job(mc.id).status == "cancelled"  # no work yet, do not take the slot back
    folder = tmp_path / "movies"
    (folder / "next.tif").write_bytes(b"x" * 2048)
    p.import_movies([str(folder / "next.tif")], job=p.ancestor(mc, "Import"), live=True)
    L.tick(p)
    assert p.job(mc.id).status == "queued" and not p.job(mc.id).params.get("live_yield")


def test_live_full_size_extraction_takes_selection_without_waiting_for_picker(tmp_path, monkeypatch):
    from test_live_control import _session as collected
    p, imp, mc, pk, ex, folder = collected(tmp_path)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])
    p.set_status(pk, "running")
    sel = p.select(ex, L._extracted_uids(p, ex))
    j = L._reextract(L._Tick(p, print), sel, 300.)
    j = p.job(j.id)
    assert j.params["jobs_per_gpu"] == 5 and not j.params.get("live")
    assert q.next_job(p).id == j.id
    assert pl.followed(p, [j]) is None
    p.set_status(sel, "queued")
    assert q.next_job(p, accept=lambda job: job.id == j.id) is None


def test_windows_reused_pid_does_not_hold_gpu(monkeypatch, tmp_path):
    import ctypes
    from celeris.project import Project
    p = Project(str(tmp_path / "Live project"))
    pid = 998899
    params = dict(run_pid=pid, run_host=socket.gethostname(), run_proc=dict(pid=pid, start=10))
    kernel = SimpleNamespace(OpenProcess=lambda *a: 3, WaitForSingleObject=lambda *a: 0x102, CloseHandle=lambda h: None)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    monkeypatch.setattr(q, "_windows_command_line", lambda _: None)
    monkeypatch.setattr(q, "proc_record", lambda n: dict(pid=n, start=11))
    monkeypatch.setattr(sys, "platform", "win32")
    assert not q._job_process_alive(p, params)
    params["run_proc"]["start"] = 11
    assert q._job_process_alive(p, params)


def test_windows_project_path_matches_only_its_own_worker(monkeypatch):
    from celeris import pathmap
    monkeypatch.setattr(pathmap, "_windows", lambda: True)
    cmd = ["python", "-m", "celeris.scheduler", r"C:\Live Project", "10"]
    assert q._runs_job_of(cmd, "c:/live project")
    assert not q._runs_job_of(cmd, "c:/live project 2")


def test_live_form_inputs_and_template_picker():
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    src = Path(L.__file__).parent.with_name("web").joinpath("live.js").read_text(encoding="utf-8")
    subprocess.run([node, "-"], input=src + """
const assert = require('node:assert/strict');
let liveReturn, form;
const jobs = [{name:'mc',id:7},{name:'tm',id:8},{name:'other',id:10}];
const d = {stages:[{stage:'motion',job:'mc'},{stage:'pick',job:'tm'}]};
function jobForm(type,p) {form = [type,p];}
livePick.kind = 'tm';
newPicker(d);
assert.equal(liveReturn, 'pick');
assert.deepEqual(form, ['TemplateMatch',{micrographs:7}]);
assert.deepEqual(liveInputs(d,'extract'), {picks:8});
""", encoding="utf-8", check=True)


@pytest.mark.parametrize("empty", [True, False])
def test_yield_does_not_finalize_tm_thresholds(tmp_path, monkeypatch, empty):
    from celeris import tmfdr
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(pk, "running")
    if empty:
        p.set_params(pk, live_yield=ex.id)
    else:
        from celeris import deeppick
        _mic(p, mc, int(p.movies()["id"].iloc[0]))
        monkeypatch.setattr(tm2d.Search, "run", lambda *a, **k: _search_result([[512., 512.]], [10.]))
        monkeypatch.setattr(deeppick, "time", SimpleNamespace(time=tm2d.time.time,
                                                             sleep=lambda _: p.set_params(pk, live_yield=ex.id)))
    monkeypatch.setattr(tmfdr, "finish", lambda *a: pytest.fail("premature FDR"))
    tm2d.run_templatematch(p, p.job(pk.id), log=lambda *a: None)
    assert p.job(pk.id).status == "cancelled"
    assert p.summary_of(pk)["picks"] == (0 if empty else 1)
    q.resume_job(p, pk.id, alone=True)
    assert not p.job(pk.id).params.get("live_yield")


def test_missing_live_input_is_not_queued_forever(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(pk, "deleted")
    assert q.next_job(p, accept=lambda j: j.id == ex.id) is None
    assert p.job(ex.id).status == "failed"


def test_live_card_names_pending_template(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    template = p.new_job("InitialModel", {}, [], "pending")
    p.set_status(template, "queued")
    p.set_params(pk, template=template.id)
    assert template.name in _rows(p)["pick"]["why"]


def test_single_card_round_jobs_release_for_abinitio_and_full_extract(tmp_path, monkeypatch):
    from test_live_sim_fixes import _two_waiting
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")   # (their processes hold the card's slots)
    sel = L._Tick(p, print).job("select")
    ab = p.new_job("InitialModel", {}, [sel], "live")
    p.set_status(ab, "queued", dict(gpu_wait="GPU 3 full"))
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    assert L._yield_to(L._Tick(p, print), p.job(c2.id), dict(state="waiting")) is None
    L.configure(p, gpu_yield=True)
    assert L._yield_to(L._Tick(p, print), p.job(c2.id), dict(state="waiting")).id == ab.id
    p.set_status(ab, "finished")
    new = p.new_job("Select", {}, [ex], "s2")
    p.set_status(new, "finished", dict(particles=100))
    full = p.new_job("Extract", dict(live_snapshot=True), [new], "full")
    p.set_status(full, "queued", dict(gpu_wait="GPU 3 full"))
    p.set_params(rf, live_round=dict(select=new.id, particles=full.id, n=100))
    p.write_summary(rf, dict(live=dict(state="waiting_particles", waiting_for=full.name,
                                       history=[dict(round=1, select=sel.id)])))
    L._refine_live(L._Tick(p, print), new, p.job(rf.id))
    assert p.job(rf.id).status == "cancelled"
    L._yielded_refine(L._Tick(p, print), new, p.job(rf.id))
    assert p.job(rf.id).status == "cancelled"
    p.set_status(full, "finished")
    L._yielded_refine(L._Tick(p, print), new, p.job(rf.id))
    assert p.job(rf.id).status == "queued" and p.job(rf.id).params["live_round"]["particles"] == full.id


def test_live_and_batch_movie_jobs_have_separate_lifetimes(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick")
    assert [j.id for j in q.movie_chain(p, mc)] == [mc.id, pk.id, ex.id]
    p.set_params(ex, live=False, follow=False)
    assert [j.id for j in q.movie_chain(p, mc)] == [mc.id, pk.id]
    p.set_params(mc, live=False)
    assert [j.id for j in q.movie_chain(p, mc)] == [mc.id]


@pytest.mark.skipif(gpulock.fcntl is None, reason="the machine ledger requires flock")
@pytest.mark.parametrize("picker", ["TemplateMatch", "DeepPick"])
def test_single_gpu_linux_ledger_limits_the_whole_session(tmp_path, monkeypatch, ledger_env, fake_job, picker):
    table = gpulock.gpu_table
    ledger_env(gpus=_gpus(n=1, total=49152))
    p, mc, pk, ex = _session(tmp_path, monkeypatch, picker)
    monkeypatch.setattr(gpulock, "gpu_table", table)
    extra = []
    for typ, key in [("Class2D", "class2d"), ("InitialModel", "three_d"), ("Refine3D", "three_d")]:
        j = p.new_job(typ, L._share_params(p, None, key, new=True))
        p.set_status(j, "queued")
        extra.append(p.job(j.id))
    held = []
    try:
        for j in [mc, pk, ex, *extra[:2]]:
            where = q.claim_job(p, j, [0])
            assert where is not None and where.gpus == [0] and where.hold.share == 5
            held.append(where)
        assert q.claim_job(p, extra[2], [0]) is None
        assert p.summary_of(extra[2])["gpu_wait"]
        held.pop().release()  # ab initio finished, refinement can start
        held.append(q.claim_job(p, extra[2], [0]))
        assert held[-1].gpus == [0]
        proc = q.start(p, extra[2], gpus=[0], hold=held[-1].hold)
        assert proc.wait(timeout=120) == 0
        assert not p.summary_of(extra[2]).get("gpu_wait")
    finally:
        for where in held:
            if where is not None:
                where.release()


@pytest.mark.parametrize("published", [False, True])
def test_batch_extract_waits_across_live_picker_yield(tmp_path, monkeypatch, published):
    import numpy as np
    from celeris import deeppick

    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    batch = q.queue_job(p, "Extract", dict(picks=pk.id), {}, params=dict(follow=False))
    p.set_status(mc, "running")
    p.set_status(pk, "running")
    if published:
        mid = int(p.movies()["id"].iloc[0])
        _mic(p, mc, mid)
        p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    p.set_params(pk, live_yield=ex.id)
    status, error = deeppick._live_loop(p, pk, mc, None, None, lambda *a: None)
    assert not error
    p.set_status(pk, status)
    assert q.next_job(p, accept=lambda j: j.id == batch.id) is None
    assert p.job(batch.id).status == "queued"
    assert q.live_ready(ex, q.input_status(p), p)
    assert pk.id not in q.stopped_kept(p)
    # A deliberate stop makes any published rows available to ordinary jobs again.
    L.set_stage(p, "pick", state="stopped")
    assert q.input_status(p)[pk.id] == ("finished" if published else "cancelled")


@pytest.mark.parametrize("request_gpus,expected", [("auto", "motion"), ("1", "pick")])
def test_live_yield_on_two_saturated_cards(tmp_path, monkeypatch, request_gpus, expected):
    import numpy as np

    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0, 1])
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    L.configure(p, jobs_per_gpu=1)
    p.set_params(ex, gpus=request_gpus)
    mid = int(p.movies()["id"].iloc[0])
    _mic(p, mc, mid)
    p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    for card, j in enumerate((mc, pk)):
        p.set_status(j, "running", dict(live=dict(state="waiting")))
        p.set_params(j, run_gpus=[card], run_live=True, run_pid=10000 + j.id, run_host=socket.gethostname())
    assert q.claim_job(p, p.job(ex.id), [0, 1]) is None
    L.tick(p)
    assert [k for k, j in (("motion", mc), ("pick", pk)) if p.job(j.id).params.get("live_yield") == ex.id] == [expected]


@pytest.mark.parametrize("per,waits", [(1, True), (2, False)])
def test_a_stale_refusal_on_the_only_card_makes_no_worker_yield(tmp_path, monkeypatch, per, waits):
    """One card: a queued job whose note of a refused slot is older than the slot that came free since was read as
    waiting (the fit was asked only with several candidate cards), and an idle movie worker gave its slot up for a
    job the queue starts anyway. With the card full it waits, as before."""
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    L.configure(p, jobs_per_gpu=per)
    p.set_status(mc, "running", dict(live=dict(state="waiting")))
    p.set_params(mc, run_gpus=[0], run_live=True, run_pid=10000 + mc.id, run_host=socket.gethostname())
    import numpy as np
    mid = int(p.movies()["id"].iloc[0])
    _mic(p, mc, mid)                                               # (work for the Extract: it would wait for a slot)
    p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    p.set_status(pk, "finished")
    p.write_summary(p.job(ex.id), dict(p.summary_of(p.job(ex.id)), gpu_wait="GPU 0 is in use"))   # (noted earlier)
    t = L._Tick(p, lambda *a: None, (), per)
    got = L._gpu_waiter(t, [p.job(ex.id)], {0}, local_only=True)
    assert (got is not None and got.id == ex.id) if waits else got is None


def test_job_stop_wins_over_pending_movie_yield(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(pk, "running")
    p.set_params(pk, live_yield=ex.id)
    q.stop(p, pk.id)
    L.tick(p)
    assert L.load(p)["stages"]["pick"]["state"] == "paused"
    assert q.input_status(p)[pk.id] == "cancelled"


@pytest.mark.parametrize("deleted", [True, False])
def test_missing_later_live_round_fails_queued_refinement(tmp_path, monkeypatch, deleted):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(ex, "running")
    snap = p.new_job("Reconstruct", {}, [ex])
    p.set_status(snap, "deleted")
    missing = snap.id if deleted else 9999
    rf = p.new_job("Refine3D", dict(live=True, live_tm_extract=ex.id, live_round=dict(particles=missing)), [ex])
    previous = dict(best_round=1, history=[dict(round=1, select=ex.id, resolution_a=6.)])
    p.set_status(rf, "queued", dict(live=previous, resolution_a=6.))
    assert q.next_job(p, accept=lambda j: j.id == rf.id) is None
    assert p.job(rf.id).status == "failed"
    assert p.summary_of(rf).get("live") == previous
    assert p.summary_of(rf)["resolution_a"] == 6.
    assert str(missing) in p.summary_of(rf)["error"]


def test_windows_yield_counts_other_served_projects(tmp_path, monkeypatch):
    import numpy as np

    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    folder = tmp_path / "other"
    folder.mkdir()
    other, _, worker, _, _ = _project(folder)
    monkeypatch.setattr(gpulock, "fcntl", None)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0, 1])
    L.configure(p, jobs_per_gpu=1)
    mid = int(p.movies()["id"].iloc[0])
    _mic(p, mc, mid)
    p.set_status(mc, "finished")
    p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    for card, (prj, j) in enumerate(((p, pk), (other, worker))):
        monkeypatch.setattr(prj, "is_running", lambda j: j.status == "running")
        prj.set_status(j, "running", dict(live=dict(state="waiting")))
        prj.set_params(j, run_gpus=[card], run_live=True, run_pid=10000 + card, run_host=socket.gethostname())
    assert q.claim_job(p, p.job(ex.id), [0, 1], also=[other]) is None
    L.tick(p, also=[other])
    assert p.job(pk.id).params.get("live_yield") == ex.id
    p.set_status(pk, "cancelled")
    assert q.claim_job(p, p.job(ex.id), [0, 1], also=[other]).gpus == [0]


@pytest.mark.parametrize("change", ["stop", "shared_stop", "restart"])
def test_yield_rechecks_the_whole_process_after_selecting_a_waiter(tmp_path, monkeypatch, change):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick", 16)
    L.configure(p, gpu_yield=True)
    for j in (mc, pk):
        p.set_status(j, "running", dict(live=dict(state="waiting")))
        p.set_params(j, run_gpus=[0], run_live=True)
    if change == "stop":
        p.set_params(pk, run_pid=123456789)
    original = L._gpu_waiter

    def interleave(t, candidates, held):
        if change == "restart":
            p.set_params(pk, run_started=1.)
        else:
            q.stop(p, mc.id if change == "stop" else pk.id)
        return ex

    monkeypatch.setattr(L.gpus, "_gpu_waiter", interleave)
    L._yield_movies(L._Tick(p, print))
    monkeypatch.setattr(L.gpus, "_gpu_waiter", original)
    assert not any(p.job(j.id).params.get("live_yield") for j in (mc, pk))
    if change == "stop":
        L.tick(p)
        assert L.load(p)["stages"]["motion"]["state"] == "paused"
    if change == "shared_stop":
        assert p.job(pk.id).params["live_stop"]
        pl.finish(p, pk, "cancelled")
        L.tick(p)
        assert L.load(p)["stages"]["pick"]["state"] == "paused"


@pytest.mark.parametrize("change", ["stop", "stop_at_end", "restart"])
def test_shared_worker_publishes_only_its_own_run_with_the_latest_stop(tmp_path, monkeypatch, change):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick")
    for j in (mc, pk):
        p.set_status(j, "running")
        p.set_params(j, run_live=True, live_yield=ex.id if change != "stop_at_end" else False)
    transaction = p.transaction

    def before_publish():
        patch.setattr(p, "transaction", transaction)
        if change != "restart":
            q.stop(p, pk.id)
        else:
            p.set_status(p.job(pk.id), "running", dict(new_run=True), pid=123456789)
        return transaction()

    with monkeypatch.context() as patch:
        patch.setattr(p, "transaction", before_publish)
        pl.finish(p, pk, "finished" if change == "stop_at_end" else "cancelled")
    if change == "restart":
        assert p.job(pk.id).status == "running" and p.summary_of(pk).get("new_run")
    else:
        assert p.job(pk.id).status == "cancelled" and not p.job(pk.id).params.get("live_yield")
        assert p.summary_of(pk).get("error") == "stopped by the user"
        L.tick(p)
        assert L.load(p)["stages"]["pick"]["state"] == "paused"
    assert p.job(mc.id).status == "running"


@pytest.mark.parametrize("change", ["yield", "restart"])
def test_shared_stop_rechecks_the_target_after_scanning_peers(tmp_path, monkeypatch, change):
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick")
    for j in (mc, pk):
        p.set_status(j, "running")
        p.set_params(j, run_live=True)
    jobs = p.jobs

    def scan():
        rows = jobs()
        patch.setattr(p, "jobs", jobs)
        if change == "yield":
            for j in (mc, pk):
                p.set_params(j, live_yield=ex.id)
            pl._live(p, [mc, pk])
        else:
            p.set_status(pk, "running", pid=123456789)
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(p, "jobs", scan)
        stopped = q.stop(p, pk.id)
    if change == "restart":
        assert stopped.status == "running" and not p.job(pk.id).params.get("live_stop")
    else:
        assert stopped.status == "cancelled" and not stopped.params.get("live_yield")
        assert p.summary_of(pk).get("error") == "stopped by the user"
        assert p.job(mc.id).params["live_yield"] == ex.id
        L.tick(p)
        assert L.load(p)["stages"]["pick"]["state"] == "paused"


@pytest.mark.parametrize("action", ["stop", "cancel", "during_resume"])
def test_stop_while_a_live_movie_has_released_its_slot(tmp_path, monkeypatch, action):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(mc, "running")
    p.set_params(mc, live_yield=ex.id)
    _mic(p, mc, int(p.movies()["id"].iloc[0]))
    p.set_status(mc, "cancelled", dict(live=dict(done=1)))
    if action == "during_resume":
        verify = pl.verify_tail

        def stop_before_queue(*args, **kwargs):
            checked = verify(*args, **kwargs)
            q.stop(p, mc.id)
            return checked

        monkeypatch.setattr(pl, "verify_tail", stop_before_queue)
        L.tick(p)
    else:
        (q.stop if action == "stop" else q.cancel)(p, mc.id)
    assert p.job(mc.id).status == "cancelled" and not p.job(mc.id).params.get("live_yield")
    assert p.summary_of(mc).get("error") == "stopped by the user"
    assert p.summary_of(mc)["live"]["done"] == 1
    L.tick(p)
    assert L.load(p)["stages"]["motion"]["state"] == "paused"
    with pytest.raises(ValueError):
        q.stop(p, mc.id)


@pytest.mark.parametrize("stage,typ", [("class2d", "Class2D"), ("refine", "Refine3D")])
@pytest.mark.parametrize("action", ["stop", "stage_stop", "retire", "during_resume"])
def test_end_a_yielded_live_round(tmp_path, monkeypatch, stage, typ, action):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    j = p.new_job(typ, dict(live=True, particles=ex.id), [ex])
    L.set_stage(p, stage, job=j.id, state="running")
    p.set_status(j, "running")
    p.set_params(j, live_yield=True)
    q.stop(p, j.id)  # the session stops its process to release the slot
    assert p.job(j.id).params["live_yield"]
    if action == "retire":
        L._retire(p, j.id)
        assert p.job(j.id).params.get("live_replaced")
    elif action == "stage_stop":
        L.set_stage(p, stage, state="stopped")
    else:
        if action == "during_resume":
            def stop_before_queue(t, typ):
                q.stop(p, j.id)

            monkeypatch.setattr(L.jobs, "_mem_down", stop_before_queue)
            t = L._Tick(p, print)
            if stage == "class2d":
                L._class2d_live(t, ex, p.job(j.id), 50000, t.st[stage]["options"])
            else:
                sel = p.new_job("Select", {}, [ex])
                p.set_status(sel, "finished", dict(particles=50000))
                L._yielded_refine(t, sel, p.job(j.id))
        else:
            q.stop(p, j.id)
        L.tick(p)
        assert L.load(p)["stages"][stage]["state"] == "paused"
    assert p.job(j.id).status == "cancelled" and not p.job(j.id).params.get("live_yield")


def test_yield_completes_while_stop_checks_process(tmp_path, monkeypatch):
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(pk, "running", pid=123456789)
    p.set_params(pk, live_yield=ex.id)

    def ended(j):
        p.set_status(pk, "cancelled")
        return False

    with monkeypatch.context() as patch:
        patch.setattr(p, "is_running", ended)
        q.stop(p, pk.id)
    assert q.input_status(p)[pk.id] == "cancelled"
    L.tick(p)
    assert L.load(p)["stages"]["pick"]["state"] == "paused"


@pytest.mark.parametrize("race", ["between_passes", "before_start", "already_requeued", "stopped", "ordinary", "chained"])
def test_running_extract_follows_through_picker_yield(tmp_path, monkeypatch, race):
    import numpy as np

    p, mc, pk, ex = _session(tmp_path, monkeypatch, "Pick", gb=16)
    batch = q.queue_job(p, "Extract", dict(picks=pk.id), dict(micrograph_limits="none"), params=dict(follow=True))
    child = p.new_job("Class2D", dict(particles=batch.id), [batch])
    p.set_status(child, "queued")
    p.set_status(pk, "running", pid=123456789)
    p.set_status(batch, "running")
    a, b = map(int, p.movies()["id"])

    def publish(mid):
        _mic(p, mc, mid)
        p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1), local_std=np.ones(1)), np.ones(1, bool), 0.)

    publish(a)
    pl._run(p, [batch], [a], log=lambda *a: None, finish_jobs=False)
    assert pl._ids_of(p, batch) == [a]
    up = pl.followed(p, [batch])
    assert up.id == pk.id
    p.set_params(pk, live_yield=ex.id)
    p.set_status(pk, "cancelled")
    if race == "before_start":
        up = pl.followed(p, [batch])
        assert up is not None
    if race == "already_requeued":
        p.set_status(pk, "queued")
        p.set_params(pk, live_yield=False)
    if race in ("ordinary", "chained"):
        # A Pick chained behind a following refit has no follow flag of its own.
        # An old live.json must have no bearing on either ordinary case.
        p.set_params(pk, live=False, follow=race == "ordinary", live_yield=False)
        p.set_status(pk, "queued")
    polls = []

    def advance(_):
        assert not polls
        polls.append(1)
        assert q.input_status(p)[batch.id] == "running"
        assert not p.job(batch.id).params.get("live_yield")
        assert q.next_job(p, accept=lambda j: j.id == child.id) is None
        assert p.job(child.id).status == "queued"
        p.set_params(pk, live_yield=False)
        if race == "stopped":
            p.set_status(pk, "cancelled")
        else:
            publish(b)
            p.set_status(pk, "finished")

    monkeypatch.setattr(pl, "time", SimpleNamespace(time=pl.time.time, sleep=advance))
    pl._follow(p, [batch], up, log=lambda *a: None)
    assert polls and not p.job(batch.id).params.get("live_yield")
    if race == "stopped":
        assert p.job(batch.id).status == "cancelled"
        assert p.summary_of(batch)["error"] == f"stopped with {pk.name}"
        return
    assert p.job(batch.id).status == "finished"
    assert pl._ids_of(p, batch) == [a, b]
    assert q.next_job(p, accept=lambda j: j.id == child.id).id == child.id


def test_template_follower_waits_when_live_motion_yields(tmp_path, monkeypatch):
    from celeris import deeppick
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_params(pk, live=False)
    p.set_status(pk, "running")
    p.set_params(mc, live_yield=ex.id)
    p.set_status(mc, "cancelled")
    mid = int(p.movies()["id"].iloc[0])
    seen = []

    def advance(_):
        assert not seen
        _mic(p, mc, mid)
        p.set_params(mc, live_yield=False)
        p.set_status(mc, "finished")

    monkeypatch.setattr(deeppick, "time", SimpleNamespace(time=pl.time.time, sleep=advance))
    status, _ = deeppick._follow_loop(p, pk, mc, lambda ids, **kw: seen.extend(ids), print)
    assert status == "finished" and seen == [mid]
    assert not p.job(pk.id).params.get("live_yield")


@pytest.mark.parametrize("cards,limit", [([0], 2), ([0, 1], 1)])
def test_ledger_off_movie_slots_reach_extract_then_class2d(tmp_path, monkeypatch, cards, limit):
    """Replay the two occupied slots, including the queue's actual refusal and subsequent placement."""
    import numpy as np
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    L.configure(p, gpu_yield=True)
    monkeypatch.setattr(gpulock, "fcntl", None)
    monkeypatch.setattr(q, "queue_gpus", lambda: cards)
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    if len(cards) > 1:
        L.configure(p, jobs_per_gpu=limit)
    for j in (mc, pk, ex):
        assert p.job(j.id).params["jobs_per_gpu"] == limit
    for mid in map(int, p.movies()["id"]):
        _mic(p, mc, mid)
        p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1), local_std=np.ones(1)),
                    np.ones(1, bool), 0.)

    def start(j):
        placed = q.claim_job(p, p.job(j.id), cards)
        assert placed and placed.limit == limit
        p.set_status(j, "running", dict(live=dict(state="waiting")), pid=10000000 + j.id)
        p.set_params(j, run_gpus=placed.gpus, run_live=True)

    def release(waiter, owner):
        assert q.claim_job(p, p.job(waiter.id), cards) is None
        L._yield_movies(L._Tick(p, print))
        assert p.job(owner.id).params["live_yield"] == waiter.id
        p.set_status(owner, "cancelled")
        p.set_params(owner, run_finished=1.)  # the dashboard has had time to offer the returned slot
        assert q.input_status(p)[owner.id] == "suspended"
        start(waiter)

    start(mc)
    start(pk)
    release(ex, mc)
    pl._run(p, [p.job(ex.id)], list(map(int, p.movies()["id"])), log=lambda *a: None, finish_jobs=False)
    assert L._so_far(p, ex) == (2, 2)
    c2 = p.new_job("Class2D", dict(live=True, stream=True, particles=ex.id, jobs_per_gpu=limit), [ex])
    p.set_status(c2, "queued")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    assert q.live_ready(c2, q.input_status(p), p)
    release(c2, pk)
    assert q.gpus_in_use(p, cards) == {g: limit for g in cards}


@pytest.mark.parametrize("state", ["cancelled", "queued"])
@pytest.mark.parametrize("training", [False, True])
def test_denoise_waits_across_live_motion_yield(tmp_path, monkeypatch, state, training):
    from celeris import denoise as dn, jobs
    from test_denoise import _project as denoise_project, SMALL

    p, mc = denoise_project(tmp_path, n_mics=2, finished=False)
    p.set_status(mc, "running", pid=123456789)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), SMALL)
    p.set_params(j, follow=True)
    p.set_status(j, "running")
    p.set_params(mc, live=True, live_yield=state == "cancelled")
    p.set_status(mc, state)
    polls = []

    def advance(_):
        assert not polls and p.job(j.id).status == "running"
        polls.append(1)
        p.set_params(mc, live_yield=False)
        p.set_status(mc, "finished")

    monkeypatch.setattr(dn, "time", SimpleNamespace(time=pl.time.time, sleep=advance))
    src = dn.source_of(p, j)
    if training:
        assert len(dn._wait_training(p, j, src, dn.DenoiseSettings(**SMALL), mc, print)) == 2
    else:
        status, error = dn._follow_loop(p, j, mc, src, lambda *a, **kw: None, print)
        assert status == "finished" and not error
    assert polls and not p.job(j.id).params.get("live_yield")


@pytest.mark.parametrize("state", ["cancelled", "queued"])
def test_streaming_class2d_keeps_round_across_extract_yield(tmp_path, monkeypatch, state):
    import numpy as np
    from celeris import jobs_class2d as c

    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    p.set_status(ex, "running", pid=123456789)
    j = p.new_job("Class2D", dict(particles=ex.id, stream=True, n_classes=2), [ex])
    p.set_status(j, "running")
    seeds = np.arange(32, dtype=np.float32).reshape((2, 4, 4))
    initial = []

    def classify(*a, init_from, **kw):
        initial.append(init_from)
        if len(initial) == 1:
            p.set_params(ex, live=True, live_yield=state == "cancelled")
            p.set_status(ex, state)

    ses = SimpleNamespace(clf=SimpleNamespace(class_images=lambda: seeds, history=[]),
                          classify=classify, results={"2d": None})
    monkeypatch.setattr(c, "particle_source", lambda *a: SimpleNamespace(N=5000, apix=2.))
    monkeypatch.setattr(c, "class2d_params", lambda *a: {})
    monkeypatch.setattr(c, "class2d_diameter", lambda *a: 100.)
    for name in ("class2d_unique", "class2d_iterations", "_class2d_outputs"):
        monkeypatch.setattr(c, name, lambda *a: None)

    def advance(_):
        assert p.job(j.id).status == "running" and not p.job(j.id).params.get("live_yield")
        p.set_params(ex, live_yield=False)
        p.set_status(ex, "finished")

    monkeypatch.setattr(c, "time", SimpleNamespace(time=c.time.time, sleep=advance))
    monkeypatch.setattr(c, "_session", lambda *a, **kw: (SimpleNamespace(**vars(ses)), None))
    cur = {}
    c._stream_class2d(p, p.job(j.id), c.Class2DSettings(n_classes=2, stream=True), cur)
    assert [r["round"] for r in cur["rounds"]] == [1, 2]
    assert len(initial) == 2 and initial[0] is None
    np.testing.assert_array_equal(initial[1], seeds)


@pytest.mark.parametrize("ledger", [False, True])
def test_idle_session_releases_for_another_projects_denied_worker(tmp_path, monkeypatch, ledger_env, ledger):
    if ledger and gpulock.fcntl is None:
        pytest.skip("machine ledger requires flock")
    table = gpulock.gpu_table
    ledger_env(gpus=_gpus(n=1))
    if not ledger:
        monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    a, owner, _, _ = _session(tmp_path, monkeypatch, gb=16)
    L.configure(a, gpu_yield=True)
    folder = tmp_path / "other"
    folder.mkdir()
    b, worker, _, _ = _session(folder, monkeypatch, gb=16)
    monkeypatch.setattr(gpulock, "gpu_table", table)
    for p in (a, b):
        L.configure(p, jobs_per_gpu=1)
        monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    assert owner.id == worker.id
    placed = q.claim_job(a, a.job(owner.id), [0])
    assert placed
    try:
        a.set_status(owner, "running", dict(live=dict(state="waiting")), pid=123456789)
        a.set_params(owner, run_gpus=[0], run_live=True)
        assert q.claim_job(b, b.job(worker.id), [0], also=[a]) is None
        assert b.summary_of(worker)["gpu_wait"]
        b.set_params(worker, live_paused=True)
        L._yield_movies(L._Tick(a, print, also=[b]))
        assert not a.job(owner.id).params.get("live_yield")
        b.set_params(worker, live_paused=False)
        t = L._Tick(a, print, also=[b])
        t.made_room.add(owner.id)  # a local job with the same number
        L._yield_movies(t)
        assert a.job(owner.id).params.get("live_yield") == gpulock.job_key(b.root, worker.id)
        a.set_status(owner, "cancelled")
    finally:
        placed.release()
    admitted = q.claim_job(b, b.job(worker.id), [0], also=[a])
    assert admitted and admitted.gpus == [0]
    admitted.release()


@pytest.mark.parametrize("restart", [False, True])
def test_stop_between_shared_members_final_writes(tmp_path, monkeypatch, restart):
    p, mc, pk, _ = _session(tmp_path, monkeypatch, "Pick")
    for j in (mc, pk):
        p.set_status(j, "running")
        p.set_params(j, run_live=True, live_end=True, figures="none")
    monkeypatch.setattr(pl, "_live_input", lambda p, j: ([], None))
    finish = pl.finish

    def after_first(project, j, *args, **kwargs):
        result = finish(project, j, *args, **kwargs)
        if j.id == mc.id:
            q.stop(p, pk.id)
            assert p.job(pk.id).status == "cancelled"
            if restart:
                p.set_status(p.job(pk.id), "running", dict(new_run=True), pid=123456789)
        return result

    monkeypatch.setattr(pl, "finish", after_first)
    pl._live(p, [mc, pk])
    assert p.job(mc.id).status == "finished"
    if restart:
        assert p.job(pk.id).status == "running" and p.summary_of(pk) == dict(new_run=True)
    else:
        assert p.job(pk.id).status == "cancelled" and "stopped by the user" in p.summary_of(pk)["error"]


def test_idle_session_releases_for_peer_beside_running_batch_input(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    a, owner, _, _ = _session(tmp_path, monkeypatch, "Pick", gb=16)
    L.configure(a, gpu_yield=True)
    folder = tmp_path / "other"
    folder.mkdir()
    b, _, mc, _, _ = _project(folder, 2)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0, 1])
    for p in (a, b):
        monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    a.set_status(owner, "running", dict(live=dict(state="waiting")), pid=123456789)
    a.set_params(owner, run_live=True, run_gpus=[0])
    b.set_status(mc, "running", pid=123456788)
    b.set_params(mc, run_gpus=[1])
    _mic(b, mc, int(b.movies()["id"].iloc[0]))
    pk = q.queue_job(b, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.), params=dict(follow=True))
    b.set_params(pk, gpus="0")
    assert q.next_job(b).id == pk.id
    assert q.claim_job(b, b.job(pk.id), [0, 1], per=1, also=[a]) is None
    L._yield_movies(L._Tick(a, print, also=[b], per=1))
    assert a.job(owner.id).params.get("live_yield") == gpulock.job_key(b.root, pk.id)


@pytest.mark.skipif(gpulock.fcntl is None, reason="the machine ledger requires flock")
@pytest.mark.parametrize("launch", ["running", "queued", "after"])
def test_final_class2d_retry_beside_waiting_refinement(tmp_path, monkeypatch, ledger_env, launch):
    from test_live_faults import _fail
    from test_live_gate import _over
    from test_live_sim_fixes import _two_waiting

    ledger_env(gpus=_gpus(n=1, total=49152))
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    p.set_params(rf, run_gpus=[0], **L._share_params(p, rf, "three_d"))
    p.set_params(c2, run_gpus=[0], **L._share_params(p, c2, "class2d"))
    if launch == "running":
        held = q.claim_job(p, p.job(rf.id), [0])
        assert held and held.hold.share == 5
    else:
        if launch == "after":
            # A previous selection and its ab initio map already allow a first round.
            L.set_stage(p, "refine", job="")
            previous = L._Tick(p, print).job("select")
            p.set_params(previous, source=c2.id, source_round=1)
            p.write_summary(previous, dict(particles=51000))
            ab = p.new_job("InitialModel", dict(select=previous.id), [previous])
            p.set_status(ab, "finished")
            L.set_stage(p, "abinitio", job=ab.id, state="running")
        else:
            p.set_status(rf, "queued")
        p.set_status(mc, "finished")
        _over(p)
        L.tick(p)
        rf = L._Tick(p, print).job("refine")
        assert rf and rf.status == "queued", L.load(p)["stages"]["refine"]
        _fail(p, c2, "database is locked")
        held = q.claim_job(p, rf, [0])  # scheduler runs before the retry tick
        assert held and held.hold.share == 1
        p.set_params(rf, run_gpus=[0])
        p.set_status(rf, "running", dict(live=dict(state="waiting", rounds=1, best_round=1,
                                                  history=[dict(select=rf.params["live_round"]["select"])])))
    try:
        if launch == "running":
            p.set_status(mc, "finished")
            _over(p)
            _fail(p, c2, "database is locked")
        L.tick(p)
        assert L._movies_over(p) and p.job(c2.id).status == "queued"
        assert not p.job(rf.id).params.get("live_end")
        retry = q.claim_job(p, p.job(c2.id), [0])
        if launch != "running":
            assert retry is None and p.summary_of(c2)["gpu_wait"]
            L.tick(p)
            assert p.job(rf.id).status == "cancelled" and p.job(rf.id).params.get("live_yield")
            held.release()  # the stopped worker exits
            L.tick(p)
            assert p.job(rf.id).status == "cancelled"  # no new selection yet
            retry = q.claim_job(p, p.job(c2.id), [0])
        assert retry is not None, p.summary_of(c2)
        retry.release()
        p.set_status(c2, "finished", dict(round=2))
        sel = p.new_job("Select", dict(source=c2.id, source_round=2), [c2])
        p.set_status(sel, "finished", dict(particles=51001))
        L.set_stage(p, "select", job=sel.id)
        L._t_refine(L._Tick(p, print))
        assert p.job(rf.id).params["live_round"]["select"] == sel.id
        assert p.job(rf.id).params["live_end"]
        assert p.job(rf.id).status == ("running" if launch == "running" else "queued")
    finally:
        held.release()


def test_round_jobs_release_for_a_node_round_without_gpu_yielding(tmp_path, monkeypatch):
    from celeris import livebranch
    from test_live_sim_fixes import _two_waiting
    _, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")   # (their processes hold the card's slots)
    dm = p.new_job("DensityModify", {}, [], "node")
    p.set_status(dm, "queued", dict(gpu_wait="GPU 3 full"))
    monkeypatch.setattr(livebranch, "round_waiters", lambda t: [p.job(dm.id)])
    assert not L.load(p)["gpu_yield"]
    w = L._yield_to(L._Tick(p, print), p.job(c2.id), dict(state="waiting"))
    assert w is not None and w.id == dm.id


def test_a_card_full_by_its_holders_limit_is_counted_as_its_jobs_for_the_leaving(tmp_path, monkeypatch):
    """A card with 3 jobs, its holders allowing 3, and a waiter that runs alone (jobs_per_gpu 1): the full card was
    counted as the waiter's own limit (1), so one continuous job leaving read as room - and it was stopped for a
    waiter that still could not start. The jobs really there decide what leaving frees."""
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    monkeypatch.setattr(q, "queue_gpus", lambda: [0])
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")
    L.configure(p, jobs_per_gpu=1)
    p.set_status(mc, "running", dict(live=dict(state="waiting")))
    p.set_params(mc, run_gpus=[0], run_live=True, run_pid=10000 + mc.id, run_host=socket.gethostname())
    import numpy as np
    mid = int(p.movies()["id"].iloc[0])
    _mic(p, mc, mid)
    p.add_picks(pk, mid, dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    p.set_status(pk, "finished")
    p.write_summary(p.job(ex.id), dict(p.summary_of(p.job(ex.id)), gpu_wait="GPU 0 is in use"))

    class Led:
        def snapshot(self, table=None, indices=None):
            return dict(gpus=[dict(index=0, used=3, limit=3, excluded=False, foreign=False)])

        def settings(self):                                        # (the waiter's own limit: it runs alone)
            return dict(jobs_per_gpu=1)
    monkeypatch.setattr(gpulock, "ledger", lambda: Led())
    monkeypatch.setattr(gpulock, "claim_table", lambda **k: None)
    t = L._Tick(p, lambda *a: None, (), 1)
    assert L._gpu_waiter(t, [p.job(ex.id)], {0}, local_only=True, leaving={0: 1}) is None   # (2 stay: it waits)
    t = L._Tick(p, lambda *a: None, (), 1)
    got = L._gpu_waiter(t, [p.job(ex.id)], {0}, local_only=True, leaving={0: 3})           # (all go: it starts)
    assert got is not None and got.id == ex.id


def test_a_movie_worker_does_not_yield_for_a_waiter_2d_is_ending_for(tmp_path, monkeypatch):
    """2D was stopped between rounds for a queued job and its process is still ending: the next tick's movie workers
    gave up a slot for the same job (what 2D was ending for was restored only later in the tick, for 2D's own turn)."""
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    c2 = p.new_job("Class2D", dict(n_classes=10), [ex], "live")
    p.set_status(c2, "running", dict(live=dict(state="waiting")))
    p.set_params(c2, live_yield=True, live_yield_for=["gpu", 999])
    L.set_stage(p, "class2d", job=c2.id)
    t = L._Tick(p, lambda *a: None)
    L._yield_movies(t)
    assert 999 in t.made_room
