# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A classification or refinement that dies keeps its last completed iteration on disk (celeris/lastiter.py,
data/NNN/last_iteration): a Class2D killed by SIGKILL (then reaped: "the process ended without finishing") or ending
on an error leaves its class averages, gallery and per-particle classes / poses; the failed job's page shows them
with a note, a Select of its classes works (marked partial), a restart keeps the old record until the new run keeps
its own, and a finished job has none. 3D jobs (live.live_maps) keep their current maps the same way. CPU only:

    CELERIS_DEVICE=cpu pytest -q tests/test_last_iteration.py
"""
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch

from celeris import jobs, lastiter
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project

BOX, APIX, MICS, PER = 32, 2.0, 4, 90
N_KILLED = 5000                                      # (iterations asked of the killed run: never reached)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUIET = dict(log=lambda *a, **k: None)


def _images(n, rng):
    """Two particle types (three / two blobs) at random in-plane angles, white on noise."""
    r = (np.arange(BOX) - BOX // 2).astype(np.float32)
    y, x = np.meshgrid(r, r, indexing="ij")
    shapes = [[(-6, 0), (6, 0), (0, 6)], [(-5, -5), (5, 5)]]
    out = np.empty((n, BOX, BOX), np.float32)
    for i in range(n):
        a = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(a), np.sin(a)
        img = sum(np.exp(-((x - (c * cx - s * cy)) ** 2 + (y - (s * cx + c * cy)) ** 2) / (2 * 2.5 ** 2))
                  for cx, cy in shapes[i % 2])
        out[i] = img + rng.normal(0, 0.8, (BOX, BOX))
    return out


def _project(tmp_path) -> tuple:
    rng = np.random.default_rng(5)
    prj = Project(str(tmp_path / "prj"))
    files = []
    for i in range(MICS):
        f = tmp_path / "mov" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"m" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(15000.0 + 100 * i, 14000.0 + 100 * i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=40.0,
                                     dark=False, picks=0), [mc], "ex")
    for k, mid in enumerate(mids):        # (centres 60 A apart: no duplicates)
        xy = np.stack([60.0 + 60.0 * np.arange(PER), np.full(PER, 400.0 + 10 * k)], 1)
        prj.add_particles(ex, mid, xy, _images(PER, rng), APIX, columns=dict(score=np.arange(PER) + 10.0 * k))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=MICS * PER, box=BOX))
    return prj, prj.job(ex.id)


def _class2d(prj, ex, n_iter):
    return jobs.new_job(prj, "Class2D", {"particles": ex.id}, dict(
        n_classes=4, min_per_class=20, n_iter=n_iter, diameter_a=48.0, max_res_a=8.0, scratch="off", gpus="0"))


@pytest.fixture(scope="module")
def killed(tmp_path_factory):
    """A Class2D run in a child process, SIGKILLed after it has kept its second iteration (one with particles in two
    classes or more, if one comes within a minute), then reaped."""
    tmp = tmp_path_factory.mktemp("killed")
    prj, ex = _project(tmp)
    j = _class2d(prj, ex, N_KILLED)
    code = ("from celeris import lastiter\nlastiter.EVERY_S = 0.0\nfrom celeris.project import Project\n"
            "from celeris.jobs import run_class2d\n"
            f"run_class2d(Project({prj.root!r}), {j.id}, log=lambda *a, **k: print(*a, flush=True))\n")
    env = dict(os.environ, CELERIS_DEVICE="cpu", PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = open(tmp / "child.log", "w", encoding="utf-8")
    posix = os.name == "posix"                      # (the whole tree: a python launcher's child dies too)
    p = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=out, stderr=subprocess.STDOUT,
                         **({"start_new_session": True} if posix else {}))

    def kill():
        """SIGKILL to its process group; on Windows the whole tree (a python.exe launcher starts the real one), until
        every process of it is gone (as tests/test_hostmem.py)."""
        if posix:
            with __import__("contextlib").suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            return
        from celeris import monitor
        from celeris.project import is_process_alive
        tree = monitor.proc_tree(p.pid, monitor._children())
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        end = time.monotonic() + 20
        while any(map(is_process_alive, tree)) and time.monotonic() < end:
            time.sleep(0.02)
        assert not any(map(is_process_alive, tree))
    try:
        prj.set_status(prj.job(j.id), "running")     # (marked running by the child's process, as the queue does)
        prj.update_params(prj.job(j.id), run_pid=p.pid, run_host=socket.gethostname(), run_started=time.time())
        t0 = time.time()
        while True:
            rec = lastiter.read(prj.job(j.id))
            if rec is not None and rec["it"] >= 2 and (sum(x > 0 for x in rec["pops"]) >= 2 or time.time() - t0 > 60):
                break
            if p.poll() is not None or time.time() - t0 > 600:
                pytest.fail("no last-iteration record before the child ended: "
                            + open(tmp / "child.log", encoding="utf-8").read()[-3000:])
            time.sleep(0.5)
        kill()
        p.wait(30)
        from celeris.project import is_process_alive
        for _ in range(100):
            if not is_process_alive(p.pid):
                break
            time.sleep(0.1)
    finally:
        if p.poll() is None:
            kill()
        out.close()
    assert j.name in prj.reap_stale()                # the dashboard's reaper: a running row whose process is gone
    return prj, ex, prj.job(j.id)


def test_a_killed_class2d_keeps_its_last_iteration(killed):
    prj, ex, j = killed
    assert j.status == "failed" and "ended without finishing" in prj.summary_of(j)["error"]
    rec = lastiter.read(j)
    assert rec is not None and rec["kind"] == "2d" and rec["it"] >= 2 and rec["n_iter"] == N_KILLED
    from celeris.maputil import read_mrc
    imgs, apix = read_mrc(rec["paths"]["classes"])
    b = imgs.shape[-1]                               # (the working box, as a finished job's classes.mrcs)
    assert imgs.shape == (rec["classes"], b, b) and b <= BOX and apix == pytest.approx(BOX * APIX / b, rel=1e-3)
    assert os.path.getsize(rec["paths"]["gallery"]) > 1000
    t = lastiter.particles(rec)
    src = jobs.particle_source(prj, ex)
    assert sorted(t["uid"].tolist()) == sorted(src.parts["celUid"].to_numpy(np.int64).tolist())
    assert t["cls"].min() >= -1 and t["cls"].max() < rec["classes"] and (t["cls"] >= 0).sum() == rec["visited"]
    assert {"psi", "shift_x_a", "shift_y_a", "maxprob"} <= set(t)
    assert rec["pops"] == np.bincount(t["cls"][t["cls"] >= 0].astype(int), minlength=rec["classes"]).tolist()
    assert rec["input"] == ex.id                     # (the particles it was made from: a record of other inputs is unused)
    # every file the record names is whole (a kill while an older record's files were removed may leave orphans)
    assert set(rec["files"].values()) <= set(os.listdir(lastiter.record_dir(j)))


def test_the_failed_job_page_shows_its_last_classes(killed):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, ex, j = killed
    rec = lastiter.read(j)
    c = TestClient(webapp.create(os.path.join(os.path.dirname(prj.root), "web"), project_dir=prj.root))
    d = c.get("/api/project/job", params=dict(job=j.name)).json()
    li = d["last_iteration"]
    assert li["kind"] == "2d" and li["it"] == rec["it"] and not li["previous_run"]
    assert li["note"] == f"The job stopped at iteration {rec['it']} of {N_KILLED}; these are its last classes."
    assert f"init_refs {j.id}" in li["use"] and "Save selection" in li["use"]
    g = c.get("/api/project/classes", params=dict(job=j.name)).json()
    assert g["kind"] == "2d" and g["partial"]["it"] == rec["it"] and len(g["classes"]) == rec["classes"]
    assert sum(x["n"] for x in g["classes"]) == rec["visited"]
    dash = open(os.path.join(REPO, "celeris", "web", "dash.js"), encoding="utf-8").read()
    assert "if (li && li.kind === '2d' && j.type === 'Class2D') return stageGallery(st, j);" in dash
    assert "esc(j.last_iteration.note)" in dash
    # a running job's page has no such note (its live view shows the iteration)
    import copy
    jr = copy.copy(j)
    jr.status = "running"
    assert lastiter.usable(jr) is None


def test_a_select_of_the_last_classes_works(killed):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, ex, j = killed
    rec = lastiter.read(j)
    t = lastiter.particles(rec)
    pops = np.bincount(t["cls"][t["cls"] >= 0].astype(int), minlength=rec["classes"])
    pick = [int(np.flatnonzero(pops)[0]) + 1]        # (one class: the others' particles are the left-out output)
    c = TestClient(webapp.create(os.path.join(os.path.dirname(prj.root), "web2"), project_dir=prj.root))
    r = c.post("/api/project/select", json=dict(job=j.name, classes=pick))
    assert r.status_code == 200, r.text
    s = prj.job(r.json()["job"])
    assert s.type == "Select" and s.status == "finished" and s.params["classes"] == pick
    got = np.sort(prj.table(s, "particles").read(["uid"])["uid"])
    want = np.sort(t["uid"][np.isin(t["cls"], np.asarray(pick) - 1)])
    assert np.array_equal(got, want)
    w = prj.summary_of(s).get("warnings") or []
    assert any(f"iteration {rec['it']} of {N_KILLED}" in x and "stopped before finishing" in x for x in w), w
    from celeris import review
    assert "partial_classes" in [x["code"] for x in prj.summary_of(s)["review"]["reasons"]]
    assert s.params["partial"]["it"] == rec["it"] and s.params["partial"]["run_started"] == rec["run_started"]
    assert review.CHECKS["partial_classes"][0] in lastiter.partial_warning(j, rec)
    # the left-out output: the other classes' particles, not those no iteration had reached
    want = np.sort(t["uid"][(t["cls"] >= 0) & ~np.isin(t["cls"], np.asarray(pick) - 1)])
    if len(want):
        rj = prj.job(s.params["rejected_job"])
        got = np.sort(prj.table(rj, "particles").read(["uid"])["uid"])
        assert np.array_equal(got, want) and rj.params["partial"]["it"] == rec["it"]
    else:                                            # (every particle in the class chosen: nothing left out)
        assert "rejected_job" not in s.params
    assert s.find("selected_classes.mrcs") and s.find("kept.png")
    # the gallery of the Select (its source's last classes) and a new Class2D starting from those classes
    assert c.get("/api/project/classes", params=dict(job=s.name)).json()["chosen"] == pick
    refs = jobs.class2d_init_refs(jobs.Class2DSettings(init_refs=f"{j.id}:{pick[0]}"), prj)
    assert refs and refs[0]["number"] == pick[0]


def test_an_error_keeps_the_very_last_iteration_and_a_finished_job_has_none(tmp_path, monkeypatch):
    from celeris import engine
    prj, ex = _project(tmp_path)
    it0 = engine.Classifier2D.iterate

    def iterate(self, it):
        if it == 3:
            raise RuntimeError("simulated crash")
        return it0(self, it)
    monkeypatch.setattr(engine.Classifier2D, "iterate", iterate)
    j = _class2d(prj, ex, 8)
    with pytest.raises(RuntimeError, match="simulated crash"):
        jobs.run_class2d(prj, j, **QUIET)
    rec = lastiter.read(prj.job(j.id))
    assert rec is not None and rec["it"] == 3          # (EVERY_S: the error's own record, the 3rd iteration's)
    # a job that finishes: it kept records while it ran (the snapshot thread, every 2 s), and has none at the end
    monkeypatch.setattr(lastiter, "EVERY_S", 0.0)
    written = []
    w0 = lastiter.write_2d

    def write_2d(*a, **k):
        r = w0(*a, **k)
        written.append(r is not None)
        return r
    monkeypatch.setattr(lastiter, "write_2d", write_2d)

    def slow(self, it):
        out = it0(self, it)
        t1 = time.time()                             # (the first iteration waits for the snapshot thread's record)
        while it == 0 and not any(written) and time.time() - t1 < 60:
            time.sleep(0.05)
        return out
    monkeypatch.setattr(engine.Classifier2D, "iterate", slow)
    j2 = _class2d(prj, ex, 2)
    jobs.run_class2d(prj, j2, **QUIET)
    assert any(written)
    assert prj.job(j2.id).status == "finished" and lastiter.read(prj.job(j2.id)) is None
    assert not os.path.exists(lastiter.record_dir(prj.job(j2.id)))


class _Clf:
    """What write_2d reads of a classifier: its last iteration's state (with its classes) and the classes now."""
    def __init__(self, uid_rows, it, K=3):
        n = len(uid_rows)
        g = np.random.default_rng(it)
        self.iteration_state = dict(it=it, n_iter=20, res=9.5, rows=np.asarray(uid_rows),
                                    cls=(np.arange(n) % K).astype(np.int16), psi=g.uniform(0, 360, n).astype(np.float32),
                                    offsets=g.normal(size=(n, 2)).astype(np.float32),
                                    maxprob=g.uniform(size=n).astype(np.float32),
                                    classes=g.normal(size=(K, BOX, BOX)).astype(np.float32))
        self.box_a = BOX * APIX
        self.p = type("P", (), dict(n_iter=20))()
        self.K = K

    def class_images(self, ft=None):                 # (the engine's: real-space images of ft, else of the classes now)
        return np.asarray(ft if ft is not None else np.zeros((self.K, BOX, BOX)), np.float32)


def test_the_record_pairs_each_row_with_its_own_particle_and_its_iterations_classes(tmp_path):
    """Rows of the classifier (a shuffled subset, active rows) map to the uids given with its session, every column in
    the same order, and the classes are those of the iteration's state, not the classifier's classes now."""
    prj, ex = _project(tmp_path)
    j = _class2d(prj, ex, 20)
    n = 200
    c = _Clf(np.random.default_rng(1).permutation(n)[:150], 5)
    c.row_uids = np.random.default_rng(2).permutation(np.arange(10_000, 10_000 + n)).astype(np.int64)
    c.row_copies = None
    c.iteration_state["cls"][:7] = -1                 # (not reached yet)
    rec = lastiter.write_2d(prj, prj.job(j.id), c)
    st = c.iteration_state
    t = lastiter.particles(rec)
    assert np.array_equal(t["uid"], c.row_uids[st["rows"]]) and np.array_equal(t["cls"], st["cls"])
    assert np.array_equal(t["psi"], st["psi"]) and np.array_equal(t["shift_y_a"], st["offsets"][:, 1])
    assert rec["visited"] == 143 and rec["particles"] == 150 and rec["it"] == 5 and rec["n_iter"] == 20
    from celeris.maputil import read_mrc
    assert np.allclose(read_mrc(rec["paths"]["classes"])[0], st["classes"])


def test_particles_not_reached_yet_are_in_neither_output_of_a_select(tmp_path):
    """A Select of a stopped job's last classes keeps the chosen classes' particles; its left-out output holds the
    other classes' - not the particles no iteration had reached (cls -1), which belong to no class."""
    prj, ex = _project(tmp_path)
    j = _class2d(prj, ex, 20)
    src = jobs.particle_source(prj, ex)
    c = _Clf(np.arange(src.N), 6)
    c.iteration_state["cls"][:30] = -1
    lastiter.write_2d(prj, prj.job(j.id), c, src)
    prj.set_status(prj.job(j.id), "failed", dict(error="killed"))
    sel = jobs.select_classes(prj, j.id, [1])
    t = lastiter.particles(lastiter.read(prj.job(j.id)))
    got = np.sort(prj.table(sel, "particles").read(["uid"])["uid"])
    assert np.array_equal(got, np.sort(t["uid"][t["cls"] == 0]))
    rj = prj.job(prj.job(sel.id).params["rejected_job"])
    got = np.sort(prj.table(rj, "particles").read(["uid"])["uid"])
    assert np.array_equal(got, np.sort(t["uid"][t["cls"] >= 1])) and len(got) + (t["cls"] == 0).sum() == src.N - 30
    # an InitialModel does not start from these classes (the class route reads a finished job's session)
    from celeris import jobs_initial
    assert not jobs_initial._has_2d_classes(prj, prj.job(sel.id))
    with pytest.raises(ValueError, match="stopped before finishing: start from the particles"):
        jobs_initial._start_of(prj, prj.job(sel.id), jobs.InitialModelSettings(start="classes"))
    # a record naming particles its extraction no longer holds is refused, not selected with micrograph 0
    c2 = _Clf(np.arange(src.N), 7)
    c2.row_uids = src.parts["celUid"].to_numpy(np.int64).copy()
    c2.row_uids[0] = 987654321
    c2.row_copies = None
    lastiter.write_2d(prj, prj.job(j.id), c2)
    k = int(c2.iteration_state["cls"][0]) + 1
    with pytest.raises(ValueError, match="no longer in"):
        jobs.select_classes(prj, j.id, [k])


def test_a_restart_keeps_the_old_record_until_the_new_run_keeps_its_own(tmp_path):
    from celeris import scheduler
    prj, ex = _project(tmp_path)
    j = _class2d(prj, ex, 20)
    src = jobs.particle_source(prj, ex)
    prj.update_params(j, run_started=111.0)
    old = lastiter.write_2d(prj, prj.job(j.id), _Clf(np.arange(src.N), 7), src)
    prj.set_status(prj.job(j.id), "failed", dict(error="the process ended without finishing (crashed or killed)"))
    j = scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    assert j.status == "queued"
    rec = lastiter.read(j)                              # moved to the Trash with the run, and linked back
    assert rec is not None and rec["carried"] and rec["it"] == 7 and rec["files"] == old["files"]
    trash = [d for d in os.listdir(os.path.join(prj.root, "Trash")) if d.startswith(j.name)]
    assert len(trash) == 1 and os.path.exists(os.path.join(prj.root, "Trash", trash[0], "data", lastiter.DIR,
                                                            lastiter.RECORD))
    # the new run fails before its first iteration: its page shows the old record, said to be the previous run's
    prj.set_status(prj.job(j.id), "failed", dict(error="out of memory"))
    j = prj.job(j.id)
    assert lastiter.page(prj, j)["note"] == ("Its previous run stopped at iteration 7 of 20; these are that run's last "
                                             "classes, kept until this run keeps its own.")
    # restore the old run: the carried copy gives way to it
    prj.clear_run(j, reason="test")                     # (this run to the Trash too; its record carried again)
    assert lastiter.only_carried(prj.job(j.id))
    prj.restore_run(j.id, os.path.join(prj.root, "Trash", trash[0]))
    rec = lastiter.read(prj.job(j.id))
    assert rec is not None and not rec.get("carried") and rec["it"] == 7
    # the new run's own first record replaces the carried one (its files go)
    prj.clear_run(prj.job(j.id), reason="test")
    carried = lastiter.read(prj.job(j.id))
    assert carried["carried"]
    # a carried record of other particles (the job's input changed) is not used: its uids are another job's
    prj.update_params(prj.job(j.id), particles=ex.id + 1000)
    jj = prj.job(j.id)
    jj.status = "failed"
    assert lastiter.read(jj) is not None and lastiter.usable(jj) is None
    prj.update_params(prj.job(j.id), particles=ex.id)
    lastiter.open_run(prj.job(j.id))
    new = lastiter.write_2d(prj, prj.job(j.id), _Clf(np.arange(src.N), 1), src)
    rec = lastiter.read(prj.job(j.id))
    assert rec["it"] == 1 and not rec.get("carried") and rec["files"] == new["files"]
    left = os.listdir(lastiter.record_dir(prj.job(j.id)))
    assert set(new["files"].values()) <= set(left) and not set(carried["files"].values()) & set(left)


def test_a_3d_job_keeps_its_last_maps(tmp_path, monkeypatch):
    """The maps still waiting for the writer when the job fails are its record (the writer is held on a live-view
    write while the second step comes and the job fails); the failed page and its picture show them; a job finished
    inside live_maps has none."""
    from celeris import abinitio
    from celeris.live import live_maps
    monkeypatch.setattr(lastiter, "MAPS_EVERY_S", 0.0)
    prj, ex = _project(tmp_path)
    j = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "r")
    prj.set_status(j, "running")
    v1, v2 = torch.rand(20, 20, 20), torch.rand(20, 20, 20)
    held, release = threading.Event(), threading.Event()
    wm = prj.write_mrc

    def write_mrc(path, *a, **k):
        if "live3d_m" in os.path.basename(path) and not held.is_set():
            held.set()
            release.wait(30)
        return wm(path, *a, **k)
    monkeypatch.setattr(prj, "write_mrc", write_mrc)
    from celeris import bgthreads
    sj = bgthreads.stop_join

    def stop_join(thread, stop=None, timeout=30.0):  # (the writer let go once the job has failed and stopped it)
        if stop is not None:
            stop()
        release.set()
        return sj(thread, None, timeout)
    monkeypatch.setattr(bgthreads, "stop_join", stop_join)
    with pytest.raises(RuntimeError, match="died"):
        with live_maps(prj, prj.job(j.id), every_s=0.0):
            abinitio._live("refine", 3, 10, [v1], [7.5], 2.4)
            assert held.wait(30)                     # (step 3's maps written, its live view held)
            abinitio._live("refine", 4, 10, [v2], [7.0], 2.4)
            raise RuntimeError("died")
    prj.set_status(prj.job(j.id), "failed", dict(error="died"))
    rec = lastiter.read(prj.job(j.id))
    assert rec is not None and rec["kind"] == "3d" and rec["it"] == 4 and rec["models"] == 1
    from celeris.maputil import read_mrc
    m, apix = read_mrc(lastiter.map_paths(rec)[0])
    assert m.shape == (20, 20, 20) and apix == pytest.approx(2.4) and np.allclose(m, v2.numpy(), atol=1e-6)
    pg = lastiter.page(prj, prj.job(j.id))
    assert pg["note"] == "The job stopped at iteration 4 of 10 (refinement); this is its last map."
    assert pg["maps"] == [prj.rel(lastiter.map_paths(rec)[0])] and "reference_map" in pg["use"]
    dash = open(os.path.join(REPO, "celeris", "web", "dash.js"), encoding="utf-8").read()
    assert "if (li && li.kind === '3d' && (li.maps || []).length) return stageVolume(" in dash
    from fastapi.testclient import TestClient
    from celeris import webapp
    c = TestClient(webapp.create(os.path.join(os.path.dirname(prj.root), "web3"), project_dir=prj.root))
    r = c.get("/api/project/mapinfo", params=dict(ref=str(j.id)))      # (the page's still picture: this map)
    assert r.status_code == 200 and r.json()["file"] == os.path.basename(lastiter.map_paths(rec)[0]), r.text
    # finished inside live_maps: the record goes with the status
    j2 = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "r2")
    prj.set_status(j2, "running")
    with live_maps(prj, prj.job(j2.id), every_s=0.0):
        abinitio._live("refine", 1, 2, [v1], [7.5], 2.4)
        t0 = time.time()
        while lastiter.read(prj.job(j2.id)) is None and time.time() - t0 < 30:
            time.sleep(0.05)
        assert lastiter.read(prj.job(j2.id)) is not None
        prj.set_status(prj.job(j2.id), "finished", {})
        assert lastiter.read(prj.job(j2.id)) is None
        abinitio._live("refine", 2, 2, [v1], [7.5], 2.4)    # (a step after the finish: written by no one)
        assert lastiter.write_3d(prj, prj.job(j2.id), [v1.numpy()], 2.4, dict(stage="refine", it=2, n_iter=2)) is None
    assert not os.path.exists(lastiter.record_dir(prj.job(j2.id)))


def test_two_jobs_in_live_maps_at_once_keep_no_maps(tmp_path, monkeypatch):
    """abinitio.LIVE is one per process: while two jobs are inside live_maps, neither keeps maps (they could be the
    other's); the outer job's hook comes back when the inner one ends, and keeps its maps again."""
    from celeris import abinitio
    from celeris.live import live_maps
    monkeypatch.setattr(lastiter, "MAPS_EVERY_S", 0.0)
    prj, ex = _project(tmp_path)
    a, b = (prj.new_job("Refine3D", dict(particles=ex.id), [ex], x) for x in ("a", "b"))
    v = torch.rand(12, 12, 12)
    with pytest.raises(RuntimeError):
        with live_maps(prj, prj.job(a.id), every_s=0.0):
            outer = abinitio.LIVE
            with pytest.raises(RuntimeError):
                with live_maps(prj, prj.job(b.id), every_s=0.0):
                    abinitio._live("refine", 1, 4, [v], [9.0], 3.0)
                    raise RuntimeError("b died")
            assert abinitio.LIVE is outer and lastiter.read(prj.job(b.id)) is None
            assert lastiter.read(prj.job(a.id)) is None
            abinitio._live("refine", 2, 4, [v], [9.0], 3.0)     # (alone again: kept)
            raise RuntimeError("a died")
    assert abinitio.LIVE is None
    rec = lastiter.read(prj.job(a.id))
    assert rec is not None and rec["it"] == 2 and lastiter.read(prj.job(b.id)) is None
