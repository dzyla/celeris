# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A trained learned picker (DeepPick) used again and in the Live session (CPU, a few seconds; synthetic micrographs, a
tiny network written as a trained job's picknet.pt): a DeepPick job with another job's network (network) trains nothing
and takes that job's threshold and diameter; a job resumed or started again keeps its picks and its own network; a live
DeepPick picks micrographs that come after it started, obeys live_paused / live_end / live_stop; one beside a running
MotionCtf follows it and ends with it; an Extract follows a running DeepPick; the Live page's pick stage takes a
trained DeepPick (a new job with its network on the motion stage's micrographs), stops the former Pick and gives the
extract stage a new Extract on the new picks; on a cluster lane the stage's DeepPick is queued again when it lags.

    pytest -q tests/test_live_deeppick.py
"""
import os
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import deeppick as dp
from celeris import livesession as L
from celeris import picknet as pn
from celeris import pipeline as pl
from celeris import scheduler
from celeris.project import Project

APIX, SIZE, DIAM = 4.0, 384, 120.0


def _project(tmp_path, n_movies=4):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    return p, imp, mc, folder, rng


def _mic(p, mc, m, seed=0):
    """A micrograph of movie m for MotionCtf job mc: noise and dark discs, with a CTF row."""
    rng = np.random.default_rng(seed + int(m))
    img = rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for _ in range(12):
        x, y = rng.uniform(40, SIZE - 40, 2)
        img -= 2.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (DIAM / APIX / 2) ** 2)
    j = p.job(mc.id)
    path = j.per_movie("Micrographs", p.movie(int(m)), ".mrc")
    p.write_mrc(path, img, APIX)
    ctf = SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0, fit_res_a=5.0)
    p.add_micrograph(j, int(m), path, APIX, img.shape, ctf)


def _mics(p, mc, ids):
    for m in ids:
        _mic(p, mc, m)


def _trained(p, mc, threshold_auto=0.3, label="trained"):
    """A finished DeepPick that trained a (tiny) network: picknet.pt, its automatic threshold, a diameter."""
    sel = p.new_job("Select", {}, [mc], "good")
    p.set_status(sel, "finished", {})
    j = p.new_job("DeepPick", dict(dp.params_of(dp.DeepPickSettings(diameter_a=DIAM)), micrographs=mc.id,
                                   positives=sel.id, threshold_used=threshold_auto, threshold_auto=threshold_auto),
                  [mc, sel], label)
    torch.manual_seed(0)
    net = pn.PickNet((8, 8, 8, 8, 8))
    torch.save(net.state_dict(), p.job(j.id).out("picknet.pt"))
    p.set_status(p.job(j.id), "finished", dict(picks=0, model="new", positives=10))
    return p.job(j.id)


def _done(p, j):
    return pl._done_ids(p, p.job(j.id))


def _wait(cond, timeout=30.0, what=""):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def no_training(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("trained a network")
    monkeypatch.setattr(pn, "fine_tune", boom)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.05)
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.05)
    monkeypatch.setattr(pl, "LIVE_REFRESH_S", 0.0)


def _reuse(p, mc, src, **kw):
    return dp.deeppick_job(p, mc, None, dp.DeepPickSettings(network=src.id, **kw))


# ------------------------------------------------------------------------------------------------ train once, pick many
def test_a_job_with_another_jobs_network_trains_nothing(tmp_path, no_training):
    """model = a trained DeepPick: its diameter now, its threshold (as set on its page) and weights at the run; good
    particles together with it, another diameter or contrast are refused when the job is made."""
    p, imp, mc, folder, rng = _project(tmp_path, 3)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    assert j.params["network"] == src.id and src.id in j.inputs and j.params["diameter_a"] == DIAM
    assert j.params["positives"] is None
    with pytest.raises(ValueError, match="good particles and"):
        dp.deeppick_job(p, mc, src.params["positives"], dp.DeepPickSettings(network=src.id))
    with pytest.raises(ValueError, match="trained for a 120"):
        _reuse(p, mc, src, diameter_a=200.0)
    with pytest.raises(ValueError, match="dark"):
        _reuse(p, mc, src, dark=False)
    p.set_params(p.job(src.id), threshold=0.45)          # the trained job's threshold changed on its page
    s = dp.run_deeppick(p, j, log=lambda *a: None)
    j = p.job(j.id)
    assert j.status == "finished" and s["model"] == "reused" and s["network_from"] == src.name
    assert j.params["threshold_used"] == pytest.approx(0.45) and s["micrographs"] == 3
    assert not j.find("picknet.pt")                       # nothing of its own
    z = p.table(j, "picks").read()
    assert np.allclose(z["auto_th"], 0.45)                # "automatic" = the network's threshold as its job had it
    # a job reusing the reusing job: the same network (followed down), its threshold
    j2 = _reuse(p, mc, j)
    assert dp.network_source(p, j2).id == src.id
    assert dp.reused_network(p, j2)["threshold"] == pytest.approx(0.45)
    a, b = dp.load_network(src.find("picknet.pt")).state_dict(), pn.PickNet((8, 8, 8, 8, 8)).state_dict()
    assert a.keys() == b.keys()


def test_reuse_refused_before_the_network_exists(tmp_path):
    p, imp, mc, folder, rng = _project(tmp_path, 1)
    _mics(p, mc, p.movies()["id"])
    sel = p.new_job("Select", {}, [mc], "good")
    src = p.new_job("DeepPick", dict(dp.params_of(dp.DeepPickSettings(diameter_a=DIAM)), micrographs=mc.id,
                                     positives=sel.id), [mc, sel], "untrained")
    j = _reuse(p, mc, src)                                 # made: it waits for src (an input)
    with pytest.raises(ValueError, match="not trained its network yet"):
        dp.run_deeppick(p, j, log=lambda *a: None)


def test_resumed_job_keeps_its_picks_and_its_network(tmp_path, no_training, monkeypatch):
    """A trained job run again (resumed, started again live, re-queued on a lane): the micrographs it picked are kept
    and not picked again, its own network is loaded, not trained again."""
    p, imp, mc, folder, rng = _project(tmp_path, 3)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids[:2])
    src = _trained(p, mc)
    calls = []
    real = pn.score_map
    monkeypatch.setattr(pn, "score_map", lambda net, img, *a, **k: (calls.append(1), real(net, img, *a, **k))[1])
    p.set_status(p.job(src.id), "queued", {})
    dp.run_deeppick(p, src, log=lambda *a: None)
    assert _done(p, src) == set(ids[:2]) and len(calls) == 2
    _mics(p, mc, ids[2:])
    p.set_status(p.job(src.id), "queued", {})
    s = dp.run_deeppick(p, src, log=lambda *a: None)
    assert _done(p, src) == set(ids) and len(calls) == 3   # only the new one
    assert s["micrographs"] == 3 and s["model"] == "new"


# ------------------------------------------------------------------------------------------------ live and beside
def _run_thread(p, j):
    out = {}
    th = threading.Thread(target=lambda: out.update(dp.run_deeppick(p, j, log=lambda *a: None)), daemon=True)
    th.start()
    return th, out


def test_live_deeppick_picks_what_comes_and_obeys_the_session(tmp_path, fast, no_training):
    """A live DeepPick (a Live session's pick stage): every micrograph so far, then each one its MotionCtf adds after it
    started, in the same job; paused it takes nothing new, ▶ catches up; live_end ends it once its MotionCtf has ended
    and every micrograph is picked."""
    p, imp, mc, folder, rng = _project(tmp_path, 4)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids[:2])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(mc.id), "running", {})
    p.set_status(p.job(j.id), "running", {})
    th, out = _run_thread(p, p.job(j.id))
    _wait(lambda: _done(p, j) == set(ids[:2]), what="the first micrographs")
    _wait(lambda: (p.summary_of(p.job(j.id)).get("live") or {}).get("state") == "waiting", what="waiting")
    _mics(p, mc, ids[2:3])                                 # a micrograph after it started
    _wait(lambda: ids[2] in _done(p, j), what="the new micrograph")
    p.update_params(p.job(j.id), live_paused=True)
    _wait(lambda: (p.summary_of(p.job(j.id)).get("live") or {}).get("state") == "paused", what="paused")
    _mics(p, mc, ids[3:])
    time.sleep(0.4)
    assert ids[3] not in _done(p, j)                       # paused: not taken
    p.update_params(p.job(j.id), live_paused=False)
    _wait(lambda: ids[3] in _done(p, j), what="catching up after ▶")
    p.update_params(p.job(j.id), live_end=True)
    time.sleep(0.3)
    assert th.is_alive()                                   # its MotionCtf still runs
    p.set_status(p.job(mc.id), "finished", {})
    th.join(20)
    assert not th.is_alive() and p.job(j.id).status == "finished" and out["micrographs"] == 4
    assert p.summary_of(p.job(j.id))["live"]["state"] == "ended"


def test_live_deeppick_stop_and_threshold(tmp_path, fast, no_training):
    """live_stop ends it (cancelled, picks kept); a threshold changed on its page while it waits is applied by the job
    itself (pickthreshold: same job, rev, catch_up)."""
    from celeris import pickthreshold as pt
    p, imp, mc, folder, rng = _project(tmp_path, 2)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids)
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(mc.id), "running", {})
    p.set_status(p.job(j.id), "running", {})
    th, out = _run_thread(p, p.job(j.id))
    _wait(lambda: _done(p, j) == set(ids), what="the micrographs")
    r = pt.set_threshold(p, p.job(j.id), 0.99)
    assert r["in_place"] and r["pending"]                 # running: the job applies it
    _wait(lambda: not pt.pending(p.job(j.id)), what="the job applying the threshold")
    z = p.table(p.job(j.id), "picks").read()
    assert not z["keep"][z["score"] < 0.99].any()
    p.update_params(p.job(j.id), live_stop=True)
    th.join(20)
    assert not th.is_alive() and p.job(j.id).status == "cancelled" and _done(p, j) == set(ids)


def test_deeppick_beside_a_running_motionctf(tmp_path, fast, no_training):
    """follow (scheduler.FOLLOWS: DeepPick on a MotionCtf): the queue starts it beside its running MotionCtf once that
    has a micrograph; it picks what comes and ends as its MotionCtf did."""
    p, imp, mc, folder, rng = _project(tmp_path, 3)
    ids = [int(i) for i in p.movies()["id"]]
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), follow=True)
    p.set_status(p.job(mc.id), "running", {})
    p.update_params(p.job(mc.id), run_pid=os.getpid() + 100000, run_host=socket.gethostname())
    p.set_status(p.job(j.id), "queued", {})
    assert scheduler.beside(p, p.job(j.id)) is None        # no micrograph yet
    _mics(p, mc, ids[:1])
    assert scheduler.beside(p, p.job(j.id)).id == mc.id
    p.set_status(p.job(j.id), "running", {})
    import celeris.project as P
    orig = P.Project.is_running
    P.Project.is_running = lambda self, job: True if job.id == mc.id else orig(self, job)
    try:
        th, out = _run_thread(p, p.job(j.id))
        _wait(lambda: _done(p, j) == set(ids[:1]), what="the first micrograph")
        _mics(p, mc, ids[1:])
        _wait(lambda: _done(p, j) == set(ids), what="the micrographs that came")
        assert th.is_alive()
        p.set_status(p.job(mc.id), "finished", {})
        th.join(20)
    finally:
        P.Project.is_running = orig
    assert not th.is_alive() and p.job(j.id).status == "finished"
    assert p.summary_of(p.job(j.id))["follows"] == mc.name


def test_extract_follows_a_live_deeppick_and_stopped_one_is_kept(tmp_path, no_training):
    """An Extract takes a running DeepPick's micrographs as they are picked (beside it; live: pipeline._live_input),
    a stopped DeepPick's picks are an input like a finished one's, and it resumes as the same job."""
    p, imp, mc, folder, rng = _project(tmp_path, 2)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids)
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.set_status(p.job(j.id), "queued", {})
    dp.run_deeppick(p, j, log=lambda *a: None)
    ex = scheduler.queue_job(p, "Extract", dict(picks=j.id), dict(particle_a=150.0))
    p.update_params(p.job(ex.id), live=True, follow=True)
    assert pl._live_input(p, p.job(ex.id)) == (ids, p.job(j.id))
    p.set_status(p.job(j.id), "running", {})
    assert scheduler.beside(p, p.job(ex.id)).id == j.id
    p.set_status(p.job(j.id), "cancelled", dict(error="stopped by the user"))
    assert j.id in scheduler.stopped_kept(p)               # its picks: usable
    assert scheduler.resumable(p, p.job(j.id))
    r = scheduler.resume_job(p, p.job(j.id), alone=True)
    assert r.id == j.id and p.job(j.id).status == "queued"


def test_live_ready_waits_for_the_network(tmp_path):
    """A live DeepPick starts whatever its MotionCtf does, but not before the job whose network it takes has finished
    (nor fails for a stopped MotionCtf)."""
    p, imp, mc, folder, rng = _project(tmp_path, 1)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(j.id), "queued", {})
    p.set_status(p.job(mc.id), "cancelled", {})
    p.set_status(p.job(src.id), "running", {})
    net = p.job(src.id).find("picknet.pt")
    os.rename(net, net + ".away")                          # running, its network not written yet: waits
    assert scheduler.next_job(p, where="local", accept=lambda x: x.type == "DeepPick") is None
    assert p.job(j.id).status == "queued"
    p.set_status(p.job(src.id), "finished", {})
    got = scheduler.next_job(p, where="local", accept=lambda x: x.type == "DeepPick")
    assert got is not None and got.id == j.id


def test_live_ready_takes_the_network_of_a_running_live_job(tmp_path):
    """The job whose network a live DeepPick takes is itself running live (it picks on after training): the DeepPick
    starts once that network (picknet.pt) is written, as for a finished one (it waited for the end of the session)."""
    p, imp, mc = _project(tmp_path, 1)[:3]
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    p.update_params(p.job(src.id), live=True)
    net = p.job(src.id).find("picknet.pt")
    os.rename(net, net + ".away")
    p.set_status(p.job(src.id), "running", {})
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(j.id), "queued", {})
    assert scheduler.next_job(p, where="local", accept=lambda x: x.type == "DeepPick") is None
    os.rename(net + ".away", net)
    got = scheduler.next_job(p, where="local", accept=lambda x: x.type == "DeepPick")
    assert got is not None and got.id == j.id
    assert scheduler.ready_count(p) >= 1


# ------------------------------------------------------------------------------------------------ the Live page
def _session(p, imp, mc):
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=DIAM, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=150.0))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    return pk, ex


def test_live_pick_stage_takes_a_trained_deeppick(tmp_path, monkeypatch):
    """The pick stage set to a trained DeepPick made on another MotionCtf: a new DeepPick with its network on the
    motion stage's micrographs (nothing trained), live and following; the former Pick is stopped; at the next tick
    the extract stage gets a new Extract (same settings) on the new picks, and its former job is stopped."""
    p, imp, mc, folder, rng = _project(tmp_path, 2)
    _mics(p, mc, p.movies()["id"])
    other = p.new_job("MotionCtf", dict(apix=1.0), [imp], "other")
    src = _trained(p, other)
    pk, ex = _session(p, imp, mc)
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: (
        stopped.append(project.job(j).id), project.set_status(project.job(j), "cancelled",
                                                              dict(error="stopped by the user"))))
    p.set_status(p.job(pk.id), "running", {})
    p.set_status(p.job(ex.id), "running", {})
    L.set_stage(p, "pick", job=src.id)
    st = L.load(p)["stages"]
    new = p.job(st["pick"]["job"])
    assert new.type == "DeepPick" and new.id != src.id and new.params["network"] == src.id
    assert new.params["micrographs"] == mc.id and new.params.get("live") and new.params.get("follow")
    assert new.status == "queued" and stopped == [pk.id]
    assert any("network" in e["text"] for e in L.load(p)["events"])
    n = len(p.jobs())
    L.tick(p)
    st = L.load(p)["stages"]
    ex2 = p.job(st["extract"]["job"])
    assert ex2.id != ex.id and ex2.type == "Extract" and int(ex2.params["picks"]) == new.id
    assert ex2.params.get("live") and ex2.params["particle_a"] == 150.0 and stopped == [pk.id, ex.id]
    assert len(p.jobs()) == n + 1
    L.tick(p)
    assert len(p.jobs()) == n + 1                          # nothing more made
    rows = {r["stage"]: r for r in L.status(p)["stages"]}
    assert rows["pick"]["job_type"] == "DeepPick" and "DeepPick" in rows["pick"]["types"]
    assert rows["extract"]["job"] == ex2.name


def test_live_pick_stage_deeppick_on_its_own_micrographs_and_curate(tmp_path, monkeypatch):
    """A DeepPick made on the motion stage's micrographs is the stage's job itself (live, resumed by the tick when it
    has ended); the micrographs its Curate job leaves out are not counted as left for it."""
    p, imp, mc, folder, rng = _project(tmp_path, 2)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    pk, ex = _session(p, imp, mc)
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: project.set_status(
        project.job(j), "cancelled", dict(error="stopped by the user")))
    L.set_stage(p, "pick", job=src.id)
    assert L.load(p)["stages"]["pick"]["job"] == src.id and p.job(src.id).params.get("live")
    p.set_status(p.job(mc.id), "running", {})
    p.set_status(p.job(src.id), "finished", {})
    L.tick(p)
    assert p.job(src.id).status == "queued"                 # the same job again, live
    cur = p.new_job("Curate", {"micrographs": mc.id}, [mc], "cur")
    p.update_params(p.job(src.id), curate=cur.id)
    from celeris import curate
    monkeypatch.setattr(curate, "accepted", lambda project, job, m: int(m) == int(p.movies()["id"].min()))
    assert L._gate_left(L._Tick(p, print), "pick", p.job(src.id)) == 1


def test_cluster_lane_deeppick_is_queued_again_when_it_lags(tmp_path, monkeypatch, no_training):
    """On a cluster lane the stage's jobs are not live: a finished DeepPick that lags its MotionCtf is queued again
    (as a Pick there), and that run picks only the new micrographs with the network it has."""
    p, imp, mc, folder, rng = _project(tmp_path, 3)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids[:2])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), lane=dict(name="hpc"))
    p.set_status(p.job(j.id), "queued", {})
    dp.run_deeppick(p, j, log=lambda *a: None)
    pk, ex = _session(p, imp, mc)
    monkeypatch.setattr(scheduler, "stop", lambda project, jj, grace=15.0: project.set_status(
        project.job(jj), "cancelled", dict(error="stopped by the user")))
    L.set_stage(p, "pick", job=j.id)
    assert not p.job(j.id).params.get("live")             # a cluster lane: batch
    p.set_status(p.job(mc.id), "finished", {})
    _mics(p, mc, ids[2:])
    L.tick(p)
    assert p.job(j.id).status == "queued"
    s = dp.run_deeppick(p, p.job(j.id), log=lambda *a: None)
    assert s["micrographs"] == 3 and _done(p, j) == set(ids)


def test_a_started_job_writes_its_saved_filters(tmp_path, no_training, monkeypatch):
    """A P(ice) limit and a rule applied on the page before the job (re)starts, revision marked applied: DeepPick's own
    first selection used regions.MIN_ICE and no rules, and job_write (same revision) kept it - candidates below the
    saved 0.8 limit or outside the rule written as kept. The run's selection takes the job's saved filters."""
    from celeris import regions as rg
    monkeypatch.setattr(rg.RegionMap, "ice_margin",                  # P(ice) 0.5 / 0.9 alternately
                        lambda self, xy, r: np.where(np.arange(len(xy)) % 2, 0.9, 0.5).astype(np.float32))
    p, imp, mc, folder, rng = _project(tmp_path, 2)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc, threshold_auto=0.0)
    j = _reuse(p, mc, src)
    p.set_params(p.job(j.id), region_filter=True, region_min=0.8, rules=[dict(col="score", min=0.0, max=0.2)],
                 threshold_rev=1, threshold_applied=dict(rev=1, n=0))
    dp.run_deeppick(p, j, log=lambda *a: None)
    z = p.table(p.job(j.id), "picks").read(["keep", "region", "score"])
    k = np.asarray(z["keep"], bool)
    assert k.any() and (np.asarray(z["score"]) > 0.2).any()
    assert (np.asarray(z["region"])[k] >= 0.8).all(), np.asarray(z["region"])[k].min()
    assert (np.asarray(z["score"])[k] <= 0.2).all()


def test_a_job_without_the_region_filter_key_keeps_the_default_filter(tmp_path, no_training, monkeypatch):
    """A DeepPick job whose params have no region_filter (made before the setting, or by hand): the settings default
    (True, at regions.MIN_ICE) applies (reading the absent key as off kept candidates off ice).
    Started, then resumed on new micrographs."""
    from celeris import regions as rg
    monkeypatch.setattr(rg.RegionMap, "ice_margin",                  # P(ice) 0.01 / 0.9 alternately
                        lambda self, xy, r: np.where(np.arange(len(xy)) % 2, 0.9, 0.01).astype(np.float32))
    p, imp, mc, folder, rng = _project(tmp_path, 3)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids[:2])
    sel = p.new_job("Select", {}, [mc], "good")
    p.set_status(sel, "finished", {})
    par = dict(dp.params_of(dp.DeepPickSettings(diameter_a=DIAM)), micrographs=mc.id, positives=sel.id,
               threshold_used=0.0, threshold_auto=0.0, threshold=0.0)
    par.pop("region_filter")
    j = p.new_job("DeepPick", par, [mc, sel], "nokey")
    torch.manual_seed(0)
    torch.save(pn.PickNet((8, 8, 8, 8, 8)).state_dict(), p.job(j.id).out("picknet.pt"))
    assert "region_filter" not in p.job(j.id).params
    for batch in (ids[:2], ids[2:]):                                 # start, then resume with a new micrograph
        if batch == ids[2:]:
            _mics(p, mc, batch)
        p.set_status(p.job(j.id), "queued", {})
        dp.run_deeppick(p, j, log=lambda *a: None)
        z = p.table(p.job(j.id), "picks").read(["keep", "region"])
        k = np.asarray(z["keep"], bool)
        assert k.any() and (np.asarray(z["region"])[k] >= rg.MIN_ICE).all()
    assert _done(p, j) == set(ids)


def test_follower_drains_micrographs_published_during_network_load(tmp_path, monkeypatch, no_training):
    p, _, mc, _, _ = _project(tmp_path, 2)
    a, b = map(int, p.movies()["id"])
    p.set_status(mc, "running", pid=123456789)
    _mic(p, mc, a)
    j = _reuse(p, mc, _trained(p, mc))
    p.set_params(j, follow=True)
    p.set_status(j, "running")
    network = dp._network

    def load(*args, **kwargs):
        _mic(p, mc, b)
        p.set_status(mc, "finished")
        return network(*args, **kwargs)

    monkeypatch.setattr(dp, "_network", load)
    dp.run_deeppick(p, p.job(j.id), log=lambda *a: None)
    assert p.job(j.id).status == "finished"
    assert _done(p, j) == {a, b}
