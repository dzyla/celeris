# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Continuous Live stages (CPU, instant; fake movies and synthetic particles as tests/test_live_control.py): one job
per movie stage for the whole session (pipeline._live: a movie after the stage caught up is taken by the same job,
no new job, no Resume), pause / stop / end obeyed by the running job, the chain queued at once (scheduler.HOLD) and a
process that never runs a job it was marked running for (the 23:17:07 race), continuous 2D (rounds of one Class2D job),
continuous refinement (rounds of one Refine3D job, halves fixed per uid), the stage cards, a dashboard restart.

    pytest -q tests/test_live_continuous.py
"""
import json
import os
import threading
import time

import numpy as np
import pytest

from celeris import jobs as J
from celeris import livesession as L
from celeris import pipeline as pl
from celeris import scheduler
from celeris.jobs_class2d import CLASS2D_ITERATIONS
from celeris.project import Project


def _project(tmp_path, n_movies=2):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    return p, imp, folder, rng


def _chain(p, imp, live=True):
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    if live:
        for j in (mc, pk, ex):
            p.update_params(j, live=True)
    return mc, pk, ex


class _FakeRun:
    """pipeline._run stand-in: every movie of `todo` done by every job of the chain (a micrograph, picks, particles)."""

    def __init__(self, p, per=10):
        self.p, self.per, self.calls = p, per, []

    def __call__(self, project, jobs, todo, log=print, stop=None, progress=None, finish_jobs=True):
        self.calls.append(([j.type for j in jobs], list(todo)))
        rng = np.random.default_rng(len(self.calls))
        for m in todo:
            for j in jobs:
                j = project.job(j.id)
                if j.type == "MotionCtf":
                    path = j.per_movie("Micrographs", project.movie(m), ".mrc")
                    project.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
                    project.add_micrograph(j, m, path, 1.0, (64, 64))
                elif j.type == "Pick":
                    xy = rng.uniform(100, 4000, (self.per, 2))
                    project.add_picks(j, m, dict(xy_a=xy, score=rng.uniform(0, 1, self.per)),
                                      np.ones(self.per, bool), 0.1)
                else:           # (a jittered grid 300 A apart: no duplicates, which every 2D / 3D job leaves out)
                    g = np.arange(self.per)
                    xy = np.stack([200 + 300 * (g % 12), 200 + 300 * (g // 12)], 1) + rng.uniform(-20, 20, (self.per, 2))
                    project.add_particles(j, m, xy, rng.standard_normal((self.per, 8, 8)).astype(np.float32), 4.0,
                                          columns=dict(score=rng.uniform(0, 1, self.per).astype(np.float32)))
        return dict(processed=len(todo))


def _more(p, imp, folder, rng, fake, jobs, name):
    """One more movie, imported and done by these jobs."""
    (folder / name).write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / name)], job=imp, live=True)
    fake(p, [p.job(j.id) for j in jobs], [int(p.movies()["id"].max())])


def _done(p, j):
    return len(pl._done_ids(p, p.job(j.id)))


# (the bounds catch a thread that never ends; they are not the speed under test. On a loaded network file system a
# catalog commit took up to ~1.3 s and the 10 / 20 s bounds failed tests that pass in 3 - 5 s on it otherwise)
JOIN_S = 90.0


def _wait(cond, timeout=90.0, what=""):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.1)
    monkeypatch.setattr(pl, "LIVE_REFRESH_S", 0.0)
    monkeypatch.setattr(pl, "finish", lambda project, job, status="finished": project.set_status(
        project.job(job.id), status, dict(project.summary_of(job), status=status)))


def _start_live(p, jobs, fake, monkeypatch):
    monkeypatch.setattr(pl, "_run", fake)
    for j in jobs:
        p.set_status(p.job(j.id), "running", {})
    stop = threading.Event()
    out = {}
    th = threading.Thread(target=lambda: out.update(pl._live(p, [p.job(j.id) for j in jobs], lambda *a: None, stop)),
                          daemon=True)
    th.start()
    return th, stop, out


def test_live_chain_takes_new_movies_in_the_same_job(tmp_path, fast, monkeypatch):
    """A movie that lands after the chain caught up is done by the same running jobs: no new job, no resume; the
    jobs end only when the session sets live_end (and their input has nothing more)."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    fake = _FakeRun(p)
    n_jobs = len(p.jobs())
    th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
    _wait(lambda: _done(p, ex) == 2, what="the first two movies")
    _wait(lambda: (p.summary_of(p.job(ex.id)).get("live") or {}).get("state") == "waiting", what="waiting")
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    _wait(lambda: _done(p, ex) == 3, what="the new movie")
    assert len(p.jobs()) == n_jobs                           # the same jobs: none made, none queued again
    assert all(p.job(j.id).status == "running" for j in (mc, pk, ex))
    assert fake.calls[-1] == (["MotionCtf", "Pick", "Extract"], [int(p.movies()["id"].max())])
    for j in (mc, pk, ex):
        p.update_params(p.job(j.id), live_end=True)
    th.join(JOIN_S)
    assert not th.is_alive() and out["status"] == "finished"
    assert all(p.job(j.id).status == "finished" for j in (mc, pk, ex))


def test_live_pass_opens_one_catalog_connection(tmp_path, fast, monkeypatch):
    """A waiting live chain's pass looks at the catalog through one kept connection (pipeline._Looks), not one per
    catalog call: on a network file system each opening is a stat, an open and pragmas (117 per pass here before, 1.1
    now)."""
    from celeris import catalogdb
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    fake = _FakeRun(p)
    monkeypatch.setattr(pl, "_run", fake)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "running", {})
    opened, connect = [], catalogdb.connect

    def counted(*a, **k):
        if threading.current_thread().name == "livepass":
            opened.append(1)
        return connect(*a, **k)
    monkeypatch.setattr(catalogdb, "connect", counted)

    class Stop(threading.Event):
        waits = 0

        def wait(self, timeout=None):
            Stop.waits += 1
            return super().wait(timeout)
    stop = Stop()
    th = threading.Thread(target=lambda: pl._live(p, [p.job(j.id) for j in (mc, pk, ex)], lambda *a: None, stop),
                          name="livepass", daemon=True)
    th.start()
    _wait(lambda: (p.summary_of(p.job(ex.id)).get("live") or {}).get("state") == "waiting", what="waiting")
    _wait(lambda: Stop.waits >= 3, what="passes")
    n0, w0 = len(opened), Stop.waits
    _wait(lambda: Stop.waits >= w0 + 10, what="ten more passes")
    per_pass = (len(opened) - n0) / (Stop.waits - w0)
    stop.set()
    th.join(JOIN_S)
    assert not th.is_alive()
    assert per_pass <= 1.5, f"{per_pass:.1f} catalog connections per pass"


def test_live_pause_and_stop_one_job(tmp_path, fast, monkeypatch):
    """Paused: the job takes nothing new (the ones before it go on), ▶ catches it up in the same job. A stop of one
    job of the chain (scheduler.stop on a live job sharing the process) ends that job within a poll; the others go
    on."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    fake = _FakeRun(p)
    th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
    _wait(lambda: _done(p, ex) == 2, what="the first movies")
    p.update_params(p.job(ex.id), live_paused=True)
    _wait(lambda: (p.summary_of(p.job(ex.id)).get("live") or {}).get("state") == "paused", what="paused")
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    _wait(lambda: _done(p, pk) == 3, what="Pick on the new movie")
    time.sleep(0.4)
    assert _done(p, ex) == 2                                  # paused: not taken
    p.update_params(p.job(ex.id), live_paused=False)
    _wait(lambda: _done(p, ex) == 3, what="Extract catching up")
    for j in (mc, pk, ex):                                    # one process for the three (as start() records them)
        p.update_params(p.job(j.id), run_pid=os.getpid() + 100000, run_host=__import__("socket").gethostname())
    scheduler.stop(p, p.job(pk.id))
    assert p.job(pk.id).params.get("live_stop") and p.job(mc.id).status == "running"
    _wait(lambda: p.job(pk.id).status == "cancelled", what="the stopped Pick ending")
    _wait(lambda: p.job(ex.id).status == "cancelled" and p.summary_of(p.job(ex.id)).get("error") ==
          f"stopped with {pk.name}", what="its Extract leaving the process with it")   # (not the user: started again)
    assert p.job(mc.id).status == "running"
    assert p.job(ex.id).params.get("live_released") and not p.job(ex.id).params.get("live_stop")
    n = len(fake.calls)
    (folder / "m10.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m10.tif")], job=imp, live=True)
    _wait(lambda: _done(p, mc) == 4, what="Motion on the next movie")
    time.sleep(0.4)
    # the micrograph its Pick has not picked is not extracted (MotionCtf + Extract as one run cut it with no picks:
    # no particles, done for good)
    assert all("Extract" not in types for types, _ in fake.calls[n:]) and _done(p, ex) == 3
    stop.set()
    th.join(JOIN_S)
    assert not th.is_alive()


def test_a_pause_that_lands_with_new_movies_is_kept(tmp_path, fast, monkeypatch):
    """A pause and new movies landing together after a pass read its jobs' state (a cluster node's inbox brings both in
    one transaction): the pass reads the jobs again after the input's rows and leaves the paused job alone - before,
    it read the state once, first, and processed the new movies on a job paused a second before (tests/test_live_
    cluster.py "a paused stage took new movies on the node", a loaded machine). ▶ catches it up."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    fake = _FakeRun(p)
    real = pl._live_input
    armed = threading.Event()

    def landing(project, j):                    # the inbox lands between the pass's state read and its input read
        if armed.is_set() and j.id == mc.id:
            armed.clear()
            project.update_params(project.job(mc.id), live_paused=True)
            (folder / "m9.tif").write_bytes(rng.bytes(2048))
            project.import_movies([str(folder / "m9.tif")], job=imp, live=True)
        return real(project, j)
    monkeypatch.setattr(pl, "_live_input", landing)
    th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
    _wait(lambda: _done(p, ex) == 2, what="the first movies")
    _wait(lambda: (p.summary_of(p.job(ex.id)).get("live") or {}).get("state") == "waiting", what="waiting")
    armed.set()
    _wait(lambda: not armed.is_set(), what="the landing")
    time.sleep(0.6)                                           # (several passes)
    assert _done(p, mc) == 2, fake.calls                      # paused: the new movie not taken
    p.update_params(p.job(mc.id), live_paused=False)
    _wait(lambda: _done(p, ex) == 3, what="the chain catching up after ▶")
    stop.set()
    th.join(JOIN_S)
    assert not th.is_alive()


def test_live_end_waits_for_input_in_another_process(tmp_path, fast, monkeypatch):
    """A live Pick following a MotionCtf that runs in another process ends only once that MotionCtf has ended and
    the Pick has done all its micrographs (live_end alone is not enough)."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    p.set_status(p.job(mc.id), "running", {})
    fake = _FakeRun(p)
    fake(p, [p.job(mc.id)], [int(m) for m in p.movies()["id"]][:1])      # one micrograph so far
    th, stop, out = _start_live(p, (pk, ex), fake, monkeypatch)
    _wait(lambda: _done(p, ex) == 1, what="the first micrograph")
    for j in (pk, ex):
        p.update_params(p.job(j.id), live_end=True)
    time.sleep(0.4)
    assert th.is_alive()                                       # its MotionCtf still runs
    fake(p, [p.job(mc.id)], [int(m) for m in p.movies()["id"]][1:])
    p.set_status(p.job(mc.id), "finished", {})
    th.join(JOIN_S)
    assert not th.is_alive() and _done(p, ex) == 2


def test_race_chain_never_left_running_under_a_process_that_does_not_run_it(tmp_path, monkeypatch):
    """23:17:07: the queue's start() chose the chain [MotionCtf] (Pick / Extract queued a moment later), its process
    then took the Pick and Extract too while they stayed queued - or they were marked running for a process that ran
    the MotionCtf alone and were reaped as failed when it ended, which the session counted as a failed retry. Now: the
    process the queue starts runs only the jobs claimed for it (claimed_only), a job marked running for it that it
    does not run goes back to the queue (_not_mine), the session queues a chain under scheduler.HOLD, and a job reaped
    without ever running is no failure of the stage."""
    import socket
    p, imp, folder, rng = _project(tmp_path)
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    me = dict(run_pid=os.getpid(), run_host=socket.gethostname())
    p.set_status(p.job(mc.id), "running", {})
    p.update_params(p.job(mc.id), **me)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    # the queue's process: only the jobs start() claimed for it
    chain = scheduler.movie_chain(p, p.job(mc.id), claimed_only=True)
    assert [c.id for c in chain] == [mc.id]
    assert [c.id for c in scheduler.movie_chain(p, p.job(mc.id))] == [mc.id, pk.id, ex.id]   # (run by hand: all)
    # a job marked running for this process that the chain does not run: back in the queue, not reaped later
    p.set_status(p.job(pk.id), "running", {})
    p.update_params(p.job(pk.id), **me)
    scheduler._not_mine(p, chain, lambda *a: None)
    assert p.job(pk.id).status == "queued"
    # start() claimed all three (one statement: set_run_pid) -> the process waits for its own number, then all three
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "running", {})
        p.update_params(p.job(j.id), run_pid=os.getppid(), run_host=socket.gethostname())
    monkeypatch.setattr(scheduler, "_FROM_QUEUE", True)
    threading.Timer(0.3, lambda: p.set_run_pid([mc.id, pk.id, ex.id], os.getpid())).start()
    j = scheduler._own_pid(p, p.job(mc.id))
    assert j.params["run_pid"] == os.getpid()
    assert [c.id for c in scheduler.movie_chain(p, j, claimed_only=True)] == [mc.id, pk.id, ex.id]
    # HOLD: the session's chain is queued as one (the queue's start loop holds it too)
    got = []
    with scheduler.HOLD:
        t = threading.Thread(target=lambda: (scheduler.HOLD.acquire(), got.append(1), scheduler.HOLD.release()))
        t.start()
        time.sleep(0.1)
        assert not got
    t.join(2)
    assert got
    # a job reaped without having run in that process is not a failure of the stage
    p.set_status(p.job(pk.id), "failed", dict(error="the process ended without finishing (crashed or killed)"))
    p.update_params(p.job(pk.id), run_started=time.time() + 60)
    assert L._never_ran(p, p.job(pk.id))
    p.update_params(p.job(pk.id), run_started=time.time() - 3600)
    with open(p.job(pk.id).log_path, "a", encoding="utf-8") as f:
        f.write("ran\n")
    assert not L._never_ran(p, p.job(pk.id))


def test_session_makes_movie_jobs_live_and_keeps_their_settings(tmp_path):
    """The session's movie stage jobs are live (one job for the session; Pick / Extract follow their input), their
    settings untouched - the Pick's threshold as the user set it -, a pause reaches the running job and ▶ clears it,
    and the end of the collection is handed to them (live_end) instead of a new job."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    p.update_params(p.job(pk.id), threshold=0.37)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    for j in (mc, pk, ex):
        assert p.job(j.id).params.get("live") is True
    assert p.job(pk.id).params.get("follow") and p.job(ex.id).params.get("follow")
    assert p.job(pk.id).params["threshold"] == 0.37
    n = len(p.jobs())
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "running", {})
    L.tick(p)
    L.tick(p)
    assert len(p.jobs()) == n                                  # nothing made or queued again while they run
    assert p.job(pk.id).params["threshold"] == 0.37
    L.set_stage(p, "pick", state="paused")
    assert p.job(pk.id).params.get("live_paused") is True
    L.set_stage(p, "pick", state="running")
    assert p.job(pk.id).params.get("live_paused") is False
    st = {s["stage"]: s for s in L.status(p)["stages"]} if isinstance(L.status(p).get("stages"), list) else None
    assert st is None or "pick" in st


def test_uid_halves_are_fixed_and_balanced():
    u = np.arange(100000, 140000)
    h = J.uid_half(u)
    assert set(np.unique(h)) == {0, 1} and abs(h.mean() - 0.5) < 0.01
    assert np.array_equal(h[5000:6000], J.uid_half(u[5000:6000]))        # by uid alone, not by position
    assert np.array_equal(J.uid_half(u[::-1]), h[::-1])


def test_live_class2d_rounds_in_one_job(tmp_path, monkeypatch):
    """Continuous 2D: rounds of the same Class2D job as particles come (the first at live_min, the next at live_step
    more), each from the last round's classes, the summary / classes updated after each round; live_end with its
    extraction ended: a last round, then the job finishes. The session makes it once, then only hands over options."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    fake = _FakeRun(p, per=30)
    fake(p, [p.job(mc.id), p.job(pk.id), p.job(ex.id)], [int(m) for m in p.movies()["id"]])
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    p.set_status(p.job(ex.id), "running", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=50, step=30, every_s=3600,
                                                             settings=dict(n_classes=2)))
    L.tick(p)
    c2 = [p.job(int(i)) for i in p.jobs("Class2D")["id"]]
    assert len(c2) == 1 and c2[0].params.get("live") and c2[0].params.get("live_min") == 50
    c2 = c2[0]
    calls = []

    class Ses:
        def __init__(self, src):
            self.src = src
            self.clf = type("C", (), {"class_images": lambda s: f"classes after {len(calls)}",
                                      "p": type("P", (), {"n_iter": 25})()})()

        def classify(self, name, K, seeds, init_from):
            calls.append(dict(n=self.src.N, init=init_from, seeds=seeds, n_iter=self.clf.p.n_iter))

    from celeris import jobs_class2d  # (split: patched where used)
    for _mod in (J, jobs_class2d):
        monkeypatch.setattr(_mod, "LIVE_2D_POLL_S", 0.05)
    from celeris import jobs_sources, jobs_class2d, jobs_initial  # (split: patched where used)
    for _mod in (J, jobs_sources, jobs_class2d, jobs_initial):
        monkeypatch.setattr(_mod, "_session", lambda project, job, src, *a, **k: (Ses(src), {}))
    from celeris import jobs_class2d  # (split: patched where used)
    for _mod in (J, jobs_class2d):
        monkeypatch.setattr(_mod, "_class2d_results", lambda project, job, s, ses, src, *a, **k: dict(
            particles=int(src.N), classes=2, table=[]))
    from celeris import jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero  # (split: patched where used)
    for _mod in (J, jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero):
        monkeypatch.setattr(_mod, "release_cache", lambda: None)
    s = J.settings_of(p.job(c2.id), J.Class2DSettings)
    out = {}
    logs = []

    def run():
        try:
            out.update(J._live_class2d(p, p.job(c2.id), s, {}, time.time(), logs.append))
        except Exception as e:                                  # noqa: BLE001
            out["error"] = repr(e)
    th = threading.Thread(target=run, daemon=True)
    p.set_status(p.job(c2.id), "running", {})
    th.start()
    _wait(lambda: len(calls) == 1 or "error" in out or len(logs) > 3, what="round 1")
    assert "error" not in out and calls, (out, logs)
    assert calls[0]["init"] is None and calls[0]["n"] == 60
    assert calls[0]["n_iter"] == CLASS2D_ITERATIONS                    # a Live round iterates as a Class2D job does
    _wait(lambda: p.summary_of(p.job(c2.id)).get("round") == 1, what="round 1's summary")
    _more(p, imp, folder, rng, fake, (mc, pk, ex), "m5.tif")                            # +30 particles
    _wait(lambda: len(calls) == 2, what="round 2")
    assert calls[1]["init"] == "classes after 1" and calls[1]["n"] == 90
    _wait(lambda: p.summary_of(p.job(c2.id)).get("round") == 2, what="round 2's summary")
    L.set_stage(p, "class2d", options=dict(step=1000))         # options reach the running job
    L.tick(p)
    assert p.job(c2.id).params["live_step"] == 1000
    assert len(p.jobs("Class2D")) == 1
    p.set_status(p.job(ex.id), "finished", {})
    _more(p, imp, folder, rng, fake, (mc, pk, ex), "m6.tif")                            # +30 (< step)
    p.update_params(p.job(c2.id), live_end=True)
    th.join(JOIN_S)
    assert not th.is_alive()
    assert len(calls) == 3 and calls[2]["n"] == 120             # the last round on what came last
    assert out["live"]["state"] == "ended"
    # started again (▶ after a stop, a crash, the next collection): the same job goes on from its last round's
    # classes and count, not from round 1 (the replay: killed in round 3, it went on from round 2's classes)
    import numpy as np
    p.write_mrc(p.job(c2.id).out("classes.mrcs"), np.ones((2, 8, 8), np.float32), 1.0)
    p.update_params(p.job(c2.id), live_end=False, live_step=30)
    logs.clear()
    out.clear()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    _wait(lambda: any("goes on from round 3" in str(x) for x in logs) or "error" in out, what="resume")
    assert any("(120 particles extracted then)" in str(x) for x in logs), logs
    _more(p, imp, folder, rng, fake, (mc, pk, ex), "m7.tif")                            # +30
    _wait(lambda: len(calls) == 4 or "error" in out, what="round 4")
    assert isinstance(calls[3]["init"], np.ndarray) and calls[3]["init"].shape == (2, 8, 8) and calls[3]["n"] == 150
    p.update_params(p.job(c2.id), live_end=True)
    th.join(JOIN_S)
    assert not th.is_alive() and "error" not in out, out
    assert p.summary_of(p.job(c2.id)).get("round") == 4 and len(p.jobs("Class2D")) == 1


def test_live_refine_rounds_in_one_job_keep_halves(tmp_path, monkeypatch):
    """Continuous refinement: one Refine3D job, a round per selection the session hands it; each later round from the
    job's own best round (poses and half maps of this job), old particles keep their halves, new ones get theirs by
    uid; a worse round does not replace the best one's results."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    p.set_status(p.job(ex.id), "finished", {})
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=ex.id, particles=ex.id, n=100))
    p.set_status(p.job(rf.id), "running", {})
    seen = []
    res = iter([6.0, 7.5, 5.0])

    def fake_round(project, job, log, s, inputs, known_halves=None, directional=True):
        pj, qj, rj = inputs
        seen.append(dict(pj=pj.id, qj=qj and qj.id, rj=rj and rj.id, known=known_halves, search_new=s.search_new,
                         directional=directional))
        n = 40 * len(seen)
        uid = np.arange(n, dtype=np.int64) + 1000
        half = J.uid_half(uid)
        if known_halves is not None:                             # the old ones as before
            ku, kh = known_halves[:2]
            m = np.isin(uid, ku)
            half[m] = kh[np.searchsorted(ku, uid[m])]
        project.table(job, "particles").write(dict(uid=uid, half=half), np.zeros(n, np.int64))
        r = next(res)
        with open(os.path.join(job.path, "map.mrc"), "w", encoding="utf-8") as f:
            f.write(f"round {len(seen)} {r}")
        return dict(particles=n, resolution_a=r, validation=dict(status="verified"))

    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (J, jobs_refine3d):
        monkeypatch.setattr(_mod, "_refine3d_round", fake_round)
    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (J, jobs_refine3d):
        monkeypatch.setattr(_mod, "LIVE_3D_POLL_S", 0.05)
    out = {}
    def run():
        try:
            out.update(J._live_refine3d(p, p.job(rf.id), lambda *a: None))
        except Exception as e:                                  # noqa: BLE001
            import traceback
            out["error"] = traceback.format_exc()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    _wait(lambda: "error" in out or len(seen) == 1 and (p.summary_of(p.job(rf.id)).get("live") or {}).get("rounds") == 1,
          what="round 1")
    assert "error" not in out, out["error"]
    z = np.load(os.path.join(p.job(rf.id).data_path, "live", "halves.npz"))
    first = dict(zip(z["uid"].tolist(), z["half"].tolist()))
    for sel, n in ((9001, 200), (9002, 300)):
        p.update_params(p.job(rf.id), live_round=dict(select=sel, particles=ex.id, n=n))
        _wait(lambda: (p.summary_of(p.job(rf.id)).get("live") or {}).get("rounds") == len(seen) == (2 if n == 200 else 3),
              what=f"round for {sel}")
    assert seen[1]["qj"] == rf.id and seen[1]["rj"] == rf.id and seen[1]["search_new"]   # from its own best round
    z = np.load(os.path.join(p.job(rf.id).data_path, "live", "halves.npz"))
    now = dict(zip(z["uid"].tolist(), z["half"].tolist()))
    assert all(now[u] == h for u, h in first.items())          # old particles kept their halves
    sm = p.summary_of(p.job(rf.id))
    assert [r.get("worse", False) for r in sm["live"]["history"]] == [False, True, False]
    assert sm["live"]["best_round"] == 3 and sm["resolution_a"] == 5.0
    assert open(os.path.join(p.job(rf.id).path, "map.mrc"), encoding="utf-8").read() == "round 3 5.0"
    assert os.path.exists(os.path.join(p.job(rf.id).data_path, "live", "r02", "map.mrc"))
    assert not any(x["directional"] for x in seen)             # (rounds: no directional FSC, CPU minutes)
    made = []
    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (J, jobs_refine3d):
        monkeypatch.setattr(_mod, "_directional_now", lambda project, job, summ, log=print: made.append(job.id) or dict(
            summ, directional_fsc=dict(cfar=0.5)))
    p.update_params(p.job(rf.id), live_end=True)
    th.join(JOIN_S)
    assert not th.is_alive() and out["live"]["state"] == "ended"
    assert made == [rf.id] and out["directional_fsc"]["cfar"] == 0.5    # the best round's, once, at the end


def test_live_refine_from_the_lattice_goes_on_from_its_map(tmp_path, monkeypatch):
    """A continuous helical refinement from the lattice: its first round starts from the lattice (no poses, no map),
    later rounds from its best round's map and poses (helical_start map): a lattice start again would throw them away."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    p.set_status(p.job(ex.id), "finished", {})
    rf = p.new_job("Refine3D", dict(sym="C1", helical_rise_a=5.06, helical_twist_deg=-101.21, helical_start="lattice",
                                    n_iter=15), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=ex.id, particles=ex.id, n=100))
    p.set_status(p.job(rf.id), "running", {})
    seen = []

    def fake_round(project, job, log, s, inputs, known_halves=None, directional=True):
        pj, qj, rj = inputs
        seen.append(dict(qj=qj and qj.id, start=s.helical_start, search_new=s.search_new))
        uid = np.arange(40, dtype=np.int64) + 1000
        project.table(job, "particles").write(dict(uid=uid, half=J.uid_half(uid)), np.zeros(40, np.int64))
        with open(os.path.join(job.path, "map.mrc"), "w", encoding="utf-8") as f:
            f.write(f"round {len(seen)}")
        return dict(particles=40, resolution_a=6.0 - len(seen), validation=dict(status="verified"))

    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (J, jobs_refine3d):
        monkeypatch.setattr(_mod, "_refine3d_round", fake_round)
    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (J, jobs_refine3d):
        monkeypatch.setattr(_mod, "LIVE_3D_POLL_S", 0.05)
    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (J, jobs_refine3d):
        monkeypatch.setattr(_mod, "_directional_now", lambda project, job, summ, log=print: summ)
    out = {}

    def run():
        try:
            out.update(J._live_refine3d(p, p.job(rf.id), lambda *a: None))
        except Exception:                                       # noqa: BLE001
            import traceback
            out["error"] = traceback.format_exc()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    _wait(lambda: "error" in out or len(seen) == 1, what="round 1")
    p.update_params(p.job(rf.id), live_round=dict(select=9001, particles=ex.id, n=200))
    _wait(lambda: "error" in out or len(seen) == 2, what="round 2")
    p.update_params(p.job(rf.id), live_end=True)
    th.join(JOIN_S)
    assert "error" not in out, out.get("error")
    assert seen[0] == dict(qj=None, start="lattice", search_new=False), seen
    assert seen[1]["qj"] == rf.id and seen[1]["start"] == "map" and seen[1]["search_new"], seen


def test_a_round_handed_while_the_job_writes_its_params_is_kept(tmp_path):
    """The session hands the next round (live_round) while the running job writes a parameter of its own from an older
    read (_live_refine3d: particles after its first round): the handed round stays. Read before the write lock, the
    session's write committed in between was put back - the refinement never went on to round 2."""
    from celeris import catalogdb
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=ex.id, particles=ex.id, n=100))
    stale = p.job(rf.id)                                     # (the job's own read)
    c = catalogdb.connect(p.db_path)
    c.execute("BEGIN IMMEDIATE")                             # the session's write, not committed yet
    cur = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (rf.id,)).fetchone()[0])
    cur["live_round"] = dict(select=9001, particles=ex.id, n=200)
    c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(cur), rf.id))
    th = threading.Thread(target=lambda: p.update_params(stale, particles=ex.id), daemon=True)
    th.start()
    time.sleep(0.5)                                          # (the job's write waits for the lock meanwhile)
    c.commit()
    c.close()
    th.join(JOIN_S)
    assert not th.is_alive()
    P = p.job(rf.id).params
    assert P["live_round"]["select"] == 9001 and P["particles"] == ex.id, P


def test_a_pause_handed_while_the_job_writes_its_params_keeps_its_write(tmp_path):
    """The session pauses a running live job (set_stage -> _pause_live) while the job writes a parameter of its own:
    both stay. Written as the whole parameter set of the session's earlier read (update_params), the job's write
    committed in between was put back."""
    from celeris import catalogdb
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    L.set_stage(p, "motion", job=mc.id)
    p.set_status(p.job(mc.id), "running")
    assert p.job(mc.id).params.get("live") and not p.job(mc.id).params.get("live_paused")
    c = catalogdb.connect(p.db_path)
    c.execute("BEGIN IMMEDIATE")                             # the job's own write, not committed yet
    cur = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (mc.id,)).fetchone()[0])
    cur["run_pid"] = 424242
    c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(cur), mc.id))
    th = threading.Thread(target=lambda: L.set_stage(p, "motion", state="paused"), daemon=True)
    th.start()
    time.sleep(0.5)                                          # (the session read the job; its write waits for the lock)
    c.commit()
    c.close()
    th.join(JOIN_S)
    assert not th.is_alive()
    P = p.job(mc.id).params
    assert P["live_paused"] is True and P["run_pid"] == 424242, P


def test_follow_set_on_a_queued_job_that_started_keeps_its_write(tmp_path):
    """The session sets follow on a queued Pick (_follow_on) from a read made before the queue started it and the job
    wrote its own parameters: both stay. Written as the whole parameter set of that read (update_params), the job's
    run_pid was put back."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    j = p.job(pk.id)                                         # the session's read, while queued
    assert j.status == "queued" and not j.params.get("follow")
    p.set_params(p.job(pk.id), run_pid=424242)               # the job's own write, after that read
    L._follow_on(p, "pick", j)
    P = p.job(pk.id).params
    assert P["follow"] is True and P["run_pid"] == 424242, P


def test_worse_round_put_back(tmp_path, monkeypatch):
    """After a worse round the job folder holds the best round's results again (the next round starts from them)."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    rf = p.job(rf.id)
    with open(os.path.join(rf.path, "map.mrc"), "w", encoding="utf-8") as f:
        f.write("best")
    J._keep_round(rf, os.path.join(rf.data_path, "live", "best"))
    with open(os.path.join(rf.path, "map.mrc"), "w", encoding="utf-8") as f:
        f.write("worse")
    with open(os.path.join(rf.path, "extra.txt"), "w", encoding="utf-8") as f:
        f.write("only in the worse round")
    J._put_back(rf, os.path.join(rf.data_path, "live", "best"))
    assert open(os.path.join(rf.path, "map.mrc"), encoding="utf-8").read() == "best"
    assert not os.path.exists(os.path.join(rf.path, "extra.txt"))
    assert os.path.exists(os.path.join(rf.path, "job.json"))


def test_gpu_share_by_count(monkeypatch):
    from celeris import gpulock
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [])          # card size unknown: by count alone
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
    assert L.gpu_share() == dict(movies=5, class2d=5, three_d=5)
    for gb, k in ((15.92, 2), (23.89, 3), (31.84, 5), (47.99, 5), (71.62, 5), (95.59, 5)):   # 16 - 96 GB cards: never
        # under SHARE_MIN_GB a job, never more than the session's five (a 96 GB card: 18.5 GB each)
        monkeypatch.setattr(gpulock, "gpu_table", lambda *a, gb=gb, **kw: [dict(index=0, total_gb=gb)])
        assert L.gpu_share() == dict(movies=k, class2d=k, three_d=k), gb
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [dict(index=0, total_gb=15.92), dict(index=1, total_gb=95.59)])
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0, 1])
    assert L.gpu_share() == dict(movies=2, class2d=2, three_d=2)          # two cards: the smaller sets it
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [])
    assert L.gpu_share() == dict(movies=3, class2d=3, three_d=3)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0, 1, 2])
    assert L.gpu_share() == dict(movies=3, class2d=None, three_d=None)


def test_new_session_jobs_get_their_share(tmp_path, monkeypatch):
    """The replay's ab initio waited queued beside the four running session jobs on one GPU: it had no jobs_per_gpu
    (the machine's 1). Every job the session makes gets the share, also when made from a template that holds it, and
    a queued one without it (made by hand, or before) gets it at the next tick; the user's own value stays."""
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
    from celeris import gpulock
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [])          # card size unknown (not this machine's): 5
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    p.update_params(p.job(ex.id), jobs_per_gpu=5, live_share=True)
    assert L._share_params(p, p.job(ex.id), "three_d") == {}                       # (has it)
    assert L._share_params(p, p.job(ex.id), "three_d", new=True) == dict(jobs_per_gpu=5, live_share=True)
    p.update_params(p.job(pk.id), jobs_per_gpu=2, live_share=False)                 # the user's own
    assert L._share_params(p, p.job(pk.id), "three_d") == {}
    assert L._share_params(p, p.job(pk.id), "three_d", new=True) == dict(jobs_per_gpu=2)

    class T:
        pass
    t = T()
    t.p = p
    p.update_params(p.job(mc.id), jobs_per_gpu=None, live_share=None)
    p.set_status(p.job(mc.id), "queued", {})
    L._share_queued(t, "abinitio", p.job(mc.id), "three_d")
    assert p.job(mc.id).params.get("jobs_per_gpu") == 5


def test_live_job_starts_whatever_its_input_does(tmp_path):
    """A case from a session: a live Pick queued while its MotionCtf is stopped showed "queued - waiting for 002_motionctf
    (cancelled)" for ever. A live movie job starts whatever state its input is in (running, finished, stopped, failed,
    not started): it does what that input has made and waits for more. Not a job that is not live (it fails as
    before), nor one whose input is gone."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    for st in ("cancelled", "failed", "queued", "running", "finished"):
        p.set_status(p.job(mc.id), st, {})
        p.set_status(p.job(pk.id), "queued", {})
        got = scheduler.next_job(p, where="local", accept=lambda j: j.type == "Pick")
        assert got is not None and got.id == pk.id, st
        assert p.job(pk.id).status == "queued"
    p.update_params(p.job(pk.id), live=False)
    p.set_status(p.job(mc.id), "cancelled", {})
    scheduler.next_job(p, where="local", accept=lambda j: j.type == "Pick")
    assert p.job(pk.id).status == "failed"                      # (not live: as before)


def test_stopping_one_stage_leaves_the_others_and_play_resumes_the_same_job(tmp_path, monkeypatch):
    """Stopping the motion stage stops its job only; the Pick and Extract stages' jobs stay as they are and are not
    held back ("waiting for ... (cancelled)"); a stage whose job has ended is started again with that same job
    (resumed, live) - no new job - and ▶ on the stopped stage resumes its own job."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: (
        stopped.append(project.job(j).id), project.set_status(project.job(j), "cancelled",
                                                              dict(error="stopped by the user"))))
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "running", {})
    L.set_stage(p, "motion", state="stopped")
    assert stopped == [mc.id]
    assert p.job(pk.id).status == "running" and p.job(ex.id).status == "running"
    n = len(p.jobs())
    p.set_status(p.job(ex.id), "finished", {})                   # (it ended, e.g. a crash after its last micrograph)
    L.tick(p)
    st = L.load(p)["stages"]
    assert "cancelled" not in str(st["pick"].get("why") or "") and "cancelled" not in str(st["extract"].get("why") or "")
    assert p.job(ex.id).status == "queued" and p.job(ex.id).params.get("live")    # the same job, live again
    assert p.job(mc.id).status == "cancelled"                    # the stopped stage is left alone
    assert len(p.jobs()) == n
    monkeypatch.setattr(scheduler, "resume_job", lambda project, j, log=print, **kw: project.set_status(
        project.job(j), "queued", {}))
    L.set_stage(p, "motion", state="running")
    L.tick(p)
    assert p.job(mc.id).status == "queued" and len(p.jobs()) == n


def _chain_process(p):
    """A stand-in for the queue's process of a movie chain (`python -m celeris.scheduler <root>`: what
    scheduler._job_process_alive takes for a job process of this project), alive until killed."""
    import subprocess
    import sys
    if not os.path.exists("/proc/self/cmdline"):
        pytest.skip("a job process is told by its /proc command line")
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", "celeris.scheduler", p.root])


@pytest.mark.parametrize("stage", ["motion", "pick", "extract"])
@pytest.mark.parametrize("how", ["stage", "page"])
def test_stop_then_play_of_one_stage_of_a_shared_chain_resumes_it(tmp_path, fast, monkeypatch, stage, how):
    """0.4.3 item 4: the session's MotionCtf -> Pick -> Extract run in ONE process (the queue's chain). Stopping one of
    them (■ on its card, or Stop on its own page) ends that job only (scheduler.stop: live_stop; pipeline._live drops it
    and goes on with the others). ▶ then must resume that same job and it must take new movies - it waited for ever:
    resume_job refused "its process ... is still ending" at every tick, the process being the chain's, which runs on
    for the other stages. The other two stages keep running in the old process throughout."""
    import socket
    monkeypatch.setattr(pl, "finish", lambda project, job, status="finished": project.set_status(   # (as finish: a
        project.job(job.id), status, dict(project.summary_of(job), status=status, **(      # live_stop's error)
            dict(error="stopped by the user") if project.job(job.id).params.get("live_stop") else {}))))
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    jobs = dict(motion=mc, pick=pk, extract=ex)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    fake = _FakeRun(p)
    proc = _chain_process(p)
    try:
        th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
        t0 = time.time()
        for j in (mc, pk, ex):                       # (as start() records one process for the three)
            p.update_params(p.job(j.id), run_pid=proc.pid, run_host=socket.gethostname(), run_started=t0)
        _wait(lambda: _done(p, ex) == 2, what="the first movies")
        j = jobs[stage]
        if how == "stage":
            L.set_stage(p, stage, state="stopped")
        else:
            scheduler.stop(p, p.job(j.id))
        assert p.job(j.id).params.get("live_stop")
        _wait(lambda: p.job(j.id).status == "cancelled", what="the stopped job ending in the chain's process")
        others = [o for o in (mc, pk, ex) if o.id != j.id]
        with_it = []
        if stage == "pick":                           # (its Extract leaves the process with it: MotionCtf + Extract
            _wait(lambda: p.job(ex.id).status == "cancelled" and "stopped with" in         # as one run would cut
                  p.summary_of(p.job(ex.id)).get("error", ""), what="the Extract stopped with its Pick")   # unpicked
            others, with_it = [mc], [ex]
        assert all(p.job(o.id).status == "running" for o in others)       # the chain's process goes on with them
        assert th.is_alive() and proc.poll() is None
        if how == "page":
            L.tick(p)                                 # stopped on its page: the stage is paused
            assert L.load(p)["stages"][stage]["state"] == "paused"
        time.sleep(0.01)
        L.set_stage(p, stage, state="running")        # ▶
        L.tick(p)
        s = L.load(p)["stages"][stage]
        assert p.job(j.id).status == "queued", (s.get("why"), p.job(j.id).status)
        assert "still ending" not in str(s.get("why") or "")
        rj = p.job(j.id)
        assert not rj.params.get("live_stop") and rj.params.get("live") and not rj.params.get("live_paused")
        assert all(p.job(o.id).status == "running" for o in others)
        # the queue starts it in a process of its own (claimed alone: the old process keeps the other two)
        assert [c.id for c in scheduler.movie_chain(p, rj, claimed_only=True)] == [j.id]
        again = [j]
        if with_it:                                   # the Extract stopped with its Pick: started again by the
            for _ in range(3):                        # session (never "stopped on its page"), one chain with it
                if p.job(ex.id).status == "queued":
                    break
                L.tick(p)
            assert L.load(p)["stages"]["extract"]["state"] == "running" and p.job(ex.id).status == "queued"
            assert [c.id for c in scheduler.movie_chain(p, rj)] == [pk.id, ex.id]
            again = [pk, ex]
        for a in again:
            p.set_status(p.job(a.id), "running", {})
        out2 = {}
        th2 = threading.Thread(target=lambda: out2.update(pl._live(p, [p.job(a.id) for a in again],
                                                                   lambda *a_: None, stop)), daemon=True)
        th2.start()
        (folder / "m9.tif").write_bytes(rng.bytes(2048))
        p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
        _wait(lambda: all(_done(p, x) == 3 for x in (mc, pk, ex)), what="the new movie through every stage")
        stop.set()
        th.join(JOIN_S)
        th2.join(JOIN_S)
        assert not th.is_alive() and not th2.is_alive()
    finally:
        proc.kill()
        proc.wait()


def _user_stop_finish(project, job, status="finished"):
    """pipeline.finish as the tests need it: a job with live_stop ends "stopped by the user" (finish's last write)."""
    return project.set_status(project.job(job.id), status, dict(project.summary_of(job), status=status, **(
        dict(error="stopped by the user") if project.job(job.id).params.get("live_stop") else {})))


@pytest.mark.parametrize("how", ["stage", "page"])
def test_an_extract_stopped_with_its_pick_waits_without_a_slot_while_the_pick_is_stopped(tmp_path, fast, monkeypatch,
                                                                                         how):
    """A Pick stopped out of the chain's process takes its Extract with it ("stopped with"). While the Pick stays
    stopped the session does not start that Extract alone: queued, it took a GPU slot to wait for picks, and the Pick,
    given ▶, then waited for a slot. ▶ on the Pick starts both again."""
    import socket
    monkeypatch.setattr(pl, "finish", _user_stop_finish)
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    fake = _FakeRun(p)
    proc = _chain_process(p)
    try:
        th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
        t0 = time.time()
        for j in (mc, pk, ex):
            p.update_params(p.job(j.id), run_pid=proc.pid, run_host=socket.gethostname(), run_started=t0)
        _wait(lambda: _done(p, ex) == 2, what="the first movies")
        if how == "stage":
            L.set_stage(p, "pick", state="stopped")
        else:
            scheduler.stop(p, p.job(pk.id))
        _wait(lambda: p.job(ex.id).status == "cancelled" and
              p.summary_of(p.job(ex.id)).get("error") == f"stopped with {pk.name}", what="the Extract stopped with it")
        for _ in range(3):
            L.tick(p)
        assert p.job(pk.id).status == "cancelled"
        s = L.load(p)["stages"]["extract"]
        assert p.job(ex.id).status == "cancelled", s.get("why")       # not queued alone (a GPU slot held for nothing)
        assert pk.name in str(s.get("why") or "")
        time.sleep(0.01)
        L.set_stage(p, "pick", state="running")                         # ▶ on the Pick: both again, one chain
        for _ in range(3):
            L.tick(p)
            if p.job(ex.id).status == "queued":
                break
        assert p.job(pk.id).status == "queued" and p.job(ex.id).status == "queued"
        assert [c.id for c in scheduler.movie_chain(p, p.job(pk.id))] == [pk.id, ex.id]
        stop.set()
        th.join(JOIN_S)
        assert not th.is_alive()
    finally:
        proc.kill()
        proc.wait()


def test_a_user_stop_of_the_extract_while_its_pick_is_ending_is_kept(tmp_path, fast, monkeypatch):
    """The user stops the Extract while the chain's process is ending its stopped Pick (a Pick's table takes seconds
    to close). The Extract ends "stopped by the user", never "stopped with" the Pick: that reads as resumable, and the
    session started an Extract the user had stopped."""
    import socket
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    fake = _FakeRun(p)
    proc = _chain_process(p)
    stopped = []

    def finish(project, job, status="finished"):
        if job.id == pk.id and status == "cancelled" and not stopped:   # the user's Stop on the Extract meanwhile
            stopped.append(scheduler.stop(project, project.job(ex.id)))
        return _user_stop_finish(project, job, status)
    monkeypatch.setattr(pl, "finish", finish)
    try:
        th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
        for j in (mc, pk, ex):
            p.update_params(p.job(j.id), run_pid=proc.pid, run_host=socket.gethostname(), run_started=time.time())
        _wait(lambda: _done(p, ex) == 2, what="the first movies")
        scheduler.stop(p, p.job(pk.id))
        _wait(lambda: p.job(ex.id).status == "cancelled", what="the Extract ending")
        time.sleep(0.5)                                               # (a few passes: nothing writes over it)
        assert stopped and p.job(ex.id).params.get("live_stop")
        assert p.summary_of(p.job(ex.id)).get("error") == "stopped by the user"
        assert p.job(mc.id).status == "running"
        stop.set()
        th.join(JOIN_S)
        assert not th.is_alive()
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("stage", ["motion", "pick", "extract"])
def test_play_before_the_chain_has_let_the_stopped_job_go(tmp_path, fast, monkeypatch, stage):
    """■ then ▶ while the chain's process has not looked at its jobs again (it reads live_stop between passes; a pass
    over a movie takes minutes): the ▶ takes the stop back - the job runs on in the chain, the stage runs, new movies
    go through it. Before, the process ended the job after the ▶, the next tick read that as "stopped on its page"
    and paused the stage again."""
    import socket
    monkeypatch.setattr(pl, "finish", lambda project, job, status="finished": project.set_status(
        project.job(job.id), status, dict(project.summary_of(job), status=status, **(
            dict(error="stopped by the user") if project.job(job.id).params.get("live_stop") else {}))))
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    j = dict(motion=mc, pick=pk, extract=ex)[stage]
    for k, x in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=x.id, state="running")
    fake = _FakeRun(p)
    proc = _chain_process(p)
    between, resume = threading.Event(), threading.Event()
    try:
        th, stop, out = _start_live(p, (mc, pk, ex), fake, monkeypatch)
        for x in (mc, pk, ex):
            p.update_params(p.job(x.id), run_pid=proc.pid, run_host=socket.gethostname(), run_started=time.time())
        _wait(lambda: _done(p, ex) == 2, what="the first movies")
        # (the chain's loop waits on `stop` between its passes, after it has looked at its jobs: held there, it does
        # not look at live_stop again until the test lets it)
        wait = stop.wait

        def held(timeout=None):
            between.set()
            resume.wait(JOIN_S)
            return wait(timeout)
        monkeypatch.setattr(stop, "wait", held)
        assert between.wait(JOIN_S), "the chain's process did not come to its next wait"
        L.set_stage(p, stage, state="stopped")
        assert p.job(j.id).params.get("live_stop") and p.job(j.id).status == "running"
        L.set_stage(p, stage, state="running")        # ▶ at once
        assert not p.job(j.id).params.get("live_stop")
        resume.set()

        def running_again():                          # (the chain's process takes its next look at its jobs when it
            L.tick(p)                                 # can; a stage paused again never gets here)
            return (L.load(p)["stages"][stage]["state"] == "running"
                    and p.job(j.id).status == "running")
        _wait(running_again, what="the job running on after the stop was taken back")
        (folder / "m9.tif").write_bytes(rng.bytes(2048))
        p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
        _wait(lambda: all(_done(p, x) == 3 for x in (mc, pk, ex)), what="the new movie through every stage")
        L.tick(p)
        assert L.load(p)["stages"][stage]["state"] == "running"
        stop.set()
        th.join(JOIN_S)
        assert not th.is_alive()
    finally:
        resume.set()
        if "stop" in locals():
            stop.set()                               # (a failed assertion leaves no polling thread behind)
        proc.kill()
        proc.wait()


def test_a_stopped_chain_job_whose_process_still_runs_it_is_still_ending(tmp_path):
    """The other side of the stop / play fix: a job of a chain still marked live_stop but not yet dropped by its
    process (status running), or one stopped by killing its process (no live_stop: that process is ending) is not
    resumed while that process lives - two processes would write its files."""
    import socket
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp)
    proc = _chain_process(p)
    try:
        for j in (mc, pk, ex):
            p.update_params(p.job(j.id), run_pid=proc.pid, run_host=socket.gethostname(), run_started=time.time())
        p.set_status(p.job(pk.id), "cancelled", dict(error="stopped by the user"))
        assert scheduler._process_ending(p, p.job(pk.id))           # killed, its process still ending
        with pytest.raises(ValueError, match="still ending"):
            scheduler.resume_job(p, p.job(pk.id), alone=True)
        p.update_params(p.job(pk.id), live_stop=True)               # live_stop, but its process did not drop it
        assert scheduler._process_ending(p, p.job(pk.id))
    finally:
        proc.kill()
        proc.wait()


def test_directional_fsc_of_the_best_round(tmp_path):
    """_directional_now: the directional FSC of the half maps in the job's folder, into the summary and files."""
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    rf = p.job(p.new_job("Refine3D", dict(sym="C1"), [ex], "live").id)
    n = 32
    z, y, x = np.mgrid[:n, :n, :n] - n // 2
    sig = np.exp(-(x ** 2 + 2 * y ** 2 + 3 * z ** 2) / 40.0).astype(np.float32)
    g = np.random.default_rng(0)
    for k in (1, 2):
        p.write_mrc(rf.out(f"half{k}_unfil.mrc"), sig + 0.05 * g.standard_normal(sig.shape).astype(np.float32), 2.0)
    p.write_mrc(rf.out("mask.mrc"), (x ** 2 + y ** 2 + z ** 2 < 12 ** 2).astype(np.float32), 2.0)
    out = J._directional_now(p, rf, dict(resolution_a=5.0, warnings=[]), log=lambda *a: None)
    d = out["directional_fsc"]
    assert "cfar" in d and "sphericity" in d and p.summary_of(rf)["directional_fsc"] == d
    assert rf.find("fsc_directional.json")


def test_batch_reads_each_summary_once(tmp_path):
    """Project.batch(): one catalog connection, each summary.json read once (the Live page on a 9p drive read some
    three times); this thread's writes are seen at once, another writer's at the next batch; callers get copies."""
    p, imp, folder, rng = _project(tmp_path)
    j = p.job(imp.id)
    p.write_summary(j, dict(a=1))
    path = os.path.join(j.path, "summary.json")
    with p.batch():
        assert p.summary_of(j) == dict(a=1)
        with open(path, "w", encoding="utf-8") as f:                               # another process's write
            json.dump(dict(a=2), f)
        assert p.summary_of(j) == dict(a=1)                     # (read once in this batch)
        s = p.summary_of(j)
        s["a"] = 99                                              # a copy: the cache stays as read
        assert p.summary_of(j) == dict(a=1)
        p.write_summary(j, dict(a=3))                            # this thread's write: seen at once
        assert p.summary_of(j) == dict(a=3)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(a=4), f)
    assert p.summary_of(j) == dict(a=4)                         # outside a batch: always read
    with p.batch():
        assert p.summary_of(j) == dict(a=4)


def test_a_refinements_round_is_its_selection_and_particle_job():
    """A confirmed re-extraction of the same selection is a new round (livesession.refine._round_done); the kept
    history holds the best round however many rounds ran (jobs_refine3d._history)."""
    from celeris import jobs_refine3d as R
    done = L.refine._round_done
    assert done([dict(select=5, source=5)], dict(select=5, particles=5))
    assert not done([dict(select=5, source=5)], dict(select=5, particles=9))     # (the re-extraction: new round)
    assert done([dict(select=5)], dict(select=5, particles=9))                   # (recorded before rounds kept it)
    assert not done([dict(select=4, source=4)], dict(select=5))
    assert not done([], dict(select=5))
    rounds = [dict(round=i) for i in range(1, 61)]
    h = R._history(rounds, rounds[0])
    assert h[0] is rounds[0] and len(h) == 51 and h[-1]["round"] == 60
    assert R._history(rounds, rounds[-1]) == rounds[-50:]
    assert R._nrounds(R._history(rounds, rounds[0])) == 60


def test_the_half_set_record_is_replaced_whole(tmp_path, monkeypatch):
    """halves.npz (the half of every particle a continuous refinement ever refined) is written beside and renamed: a
    stop during the write leaves the record of the round before, readable, not a truncated zip in its place."""
    from celeris import jobs_refine3d as jr
    f = str(tmp_path / "halves.npz")
    jr._save_halves(f, uid=np.arange(4), half=np.array([0, 1, 0, 1]))
    assert sorted(os.listdir(tmp_path)) == ["halves.npz"]
    real = np.savez

    def killed(path, **cols):                       # the process stopped part-way through the file
        real(path, **cols)
        size = os.path.getsize(path)
        with open(path, "r+b") as fh:
            fh.truncate(size // 2)
        raise KeyboardInterrupt
    monkeypatch.setattr(np, "savez", killed)
    with pytest.raises(KeyboardInterrupt):
        jr._save_halves(f, uid=np.arange(9), half=np.arange(9) % 2)
    monkeypatch.setattr(np, "savez", real)
    with np.load(f) as z:
        assert z["uid"].tolist() == [0, 1, 2, 3] and z["half"].tolist() == [0, 1, 0, 1]
    jr._save_halves(f, uid=np.arange(9), half=np.arange(9) % 2)     # (a part left by the stop is written over)
    with np.load(f) as z:
        assert len(z["uid"]) == 9
    assert sorted(os.listdir(tmp_path)) == ["halves.npz"]
