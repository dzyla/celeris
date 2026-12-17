# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A trained learned filament picker (FilamentNet) used again and in the Live session (CPU, a few seconds; synthetic
micrographs, a randomly initialised network written as a trained job's filamentnet.pt, the tracing replaced by fixed
filaments so the bookkeeping is what is tested): a FilamentNet with another job's network (network) trains nothing and
takes that job's width and contrast; a job run again keeps its micrographs and its own network; a live FilamentNet traces
micrographs that come after it started and obeys live_paused / live_end / live_stop; a threshold changed on its page
while it runs keeps or drops whole filaments (pickthreshold); one beside a running MotionCtf follows it and ends with
it; an Extract follows a running FilamentNet, a stopped one's picks are an input and it resumes as the same job; the
Live page's pick stage takes a trained FilamentNet made elsewhere (a new FilamentNet with its network on the motion
stage's micrographs), stops the former Pick and gives the extract stage a new Extract boxed for the filaments.

    pytest -q tests/test_live_filamentnet.py
"""
import os
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import filament as fl
from celeris import filamentnet as fn
from celeris import livesession as L
from celeris import pipeline as pl
from celeris import scheduler
from celeris.project import Project

APIX, SIZE, WIDTH, STEP = 4.0, 384, 100.0, 40.0


def _project(tmp_path, n_movies=4):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=APIX, dose_total=40, figures="none"))
    return p, imp, mc


def _mic(p, mc, m):
    rng = np.random.default_rng(int(m))
    img = rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
    j = p.job(mc.id)
    path = j.per_movie("Micrographs", p.movie(int(m)), ".mrc")
    p.write_mrc(path, img, APIX)
    ctf = SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0, fit_res_a=5.0)
    p.add_micrograph(j, int(m), path, APIX, img.shape, ctf)


def _mics(p, mc, ids):
    for m in ids:
        _mic(p, mc, m)


def _done(p, j):
    return pl._done_ids(p, p.job(j.id))


def _wait(cond, timeout=30.0, what=""):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _trained(p, mc, label="trained"):
    """A finished FilamentNet that trained a network: filamentnet.pt (random weights), its width / step / threshold."""
    pos = p.new_job("Select", {}, [mc], "trusted")
    p.set_status(pos, "finished", {})
    s = fn.FilamentNetSettings(filament_width_a=WIDTH, filament_step_a=STEP)
    j = p.new_job("FilamentNet", dict(fn.params_of(s), micrographs=mc.id, positives=pos.id, diameter_a=WIDTH),
                  [mc, pos], label)
    torch.manual_seed(0)
    torch.save(fn.FilamentUNet().state_dict(), p.job(j.id).out("filamentnet.pt"))
    p.set_status(p.job(j.id), "finished", dict(picks=0, model="new"))
    return p.job(j.id)


def _fake_candidates(calls):
    """fn.candidates stand-in: two straight filaments per micrograph, scores 0.4 and 0.8 (5 segments each)."""
    def cand(net, img, wa, width_a, step_a, threshold=0.5, **k):
        calls.append(float(threshold))
        n = 5
        xy = np.concatenate([np.stack([np.linspace(300, 300 + (n - 1) * step_a, n), np.full(n, y)], 1)
                             for y in (500.0, 1000.0)])
        fid = np.repeat([1, 2], n)
        return fl.FilamentCandidates(xy, np.repeat([0.4, 0.8], n), np.ones(2 * n), np.zeros(2 * n),
                                     psi_prior_deg=np.zeros(2 * n), filament_id=fid,
                                     track_len_a=np.tile(np.arange(n) * step_a, 2), bend_deg=np.zeros(2 * n),
                                     edge=np.zeros(2 * n), default_threshold=float(threshold))
    return cand


@pytest.fixture
def fake(monkeypatch):
    calls = []
    monkeypatch.setattr(fn, "candidates", _fake_candidates(calls))

    def boom(*a, **k):
        raise AssertionError("trained a network")
    monkeypatch.setattr(fn, "train", boom)
    return calls


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.05)
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.05)
    monkeypatch.setattr(pl, "LIVE_REFRESH_S", 0.0)


def _reuse(p, mc, src, **kw):
    return fn.filamentnet_job(p, mc, None, fn.FilamentNetSettings(network=src.id, **kw))


def _whole_filaments(z):
    for key in set(zip(z["movie"].tolist(), z["filament_id"].tolist())):
        k = (z["movie"] == key[0]) & (z["filament_id"] == key[1])
        assert len(set(z["keep"][k].tolist())) == 1, key


# ------------------------------------------------------------------------------------------------ train once, trace many
def test_a_job_with_another_jobs_network_trains_nothing(tmp_path, fake):
    """network = a trained FilamentNet: its width, step and contrast when made, its weights at the run; filaments you
    trust together with it, another width or contrast are refused."""
    p, imp, mc = _project(tmp_path, 3)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    assert j.params["network"] == src.id and src.id in j.inputs and j.params["positives"] is None
    assert j.params["filament_width_a"] == WIDTH and j.params["filament_step_a"] == STEP and j.params["diameter_a"] == WIDTH
    with pytest.raises(ValueError, match="both given"):
        fn.filamentnet_job(p, mc, src.params["positives"], fn.FilamentNetSettings(network=src.id))
    with pytest.raises(ValueError, match="trained for a 100"):
        _reuse(p, mc, src, filament_width_a=150.0)
    with pytest.raises(ValueError, match="dark"):
        _reuse(p, mc, src, dark=False)
    with pytest.raises(ValueError, match="filaments you trust"):
        fn.filamentnet_job(p, mc, None, fn.FilamentNetSettings())
    assert _reuse(p, mc, src, filament_step_a=60.0).params["filament_step_a"] == 60.0   # (the step is free)
    s = fn.run_filamentnet(p, j, log=lambda *a: None)
    j = p.job(j.id)
    assert j.status == "finished" and s["model"] == "reused" and s["network_from"] == src.name
    assert s["micrographs"] == 3 and s["picks"] == 30 and s["filaments"] == 6 and not j.find("filamentnet.pt")
    z = p.table(j, "picks").read()
    assert {"psi_prior_deg", "filament_id", "track_len_a"} <= set(z) and z["keep"].sum() == 30   # (threshold 0.3)
    assert fake == [pytest.approx(0.3)] * 3
    j2 = _reuse(p, mc, j)                                  # a job reusing the reusing job: the same network
    assert fn.network_source(p, j2).id == src.id


def test_probability_map_of_a_job_with_another_jobs_network(tmp_path, fake):
    """A probability map the job did not save (map_png makes it then) of a job tracing with another job's network: the
    weights are that job's (the job itself has no filamentnet.pt) - it raised "has no trained network"."""
    import shutil
    p, imp, mc = _project(tmp_path, 1)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    fn.run_filamentnet(p, j, log=lambda *a: None)
    j = p.job(j.id)
    shutil.rmtree(os.path.join(j.data_path, "prob"), ignore_errors=True)
    stem = str(p.movies()["stem"].iloc[0])
    png = fn.map_png(p, j, stem)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_reuse_refused_before_the_network_exists(tmp_path, fake):
    p, imp, mc = _project(tmp_path, 1)
    _mics(p, mc, p.movies()["id"])
    pos = p.new_job("Select", {}, [mc], "trusted")
    src = p.new_job("FilamentNet", dict(fn.params_of(fn.FilamentNetSettings(filament_width_a=WIDTH)),
                                        micrographs=mc.id, positives=pos.id), [mc, pos], "untrained")
    j = _reuse(p, mc, src)                                 # made: it waits for src (an input)
    with pytest.raises(ValueError, match="not trained its network yet"):
        fn.run_filamentnet(p, j, log=lambda *a: None)


def test_resumed_job_keeps_its_micrographs_and_its_network(tmp_path, fake):
    """A trained job run again (resumed, started again live): the micrographs it traced are kept and not traced again,
    its own network is loaded, not trained again."""
    p, imp, mc = _project(tmp_path, 3)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids[:2])
    src = _trained(p, mc)
    p.set_status(p.job(src.id), "queued", {})
    fn.run_filamentnet(p, src, log=lambda *a: None)
    assert _done(p, src) == set(ids[:2]) and len(fake) == 2
    _mics(p, mc, ids[2:])
    p.set_status(p.job(src.id), "queued", {})
    s = fn.run_filamentnet(p, src, log=lambda *a: None)
    assert _done(p, src) == set(ids) and len(fake) == 3    # only the new one
    assert s["micrographs"] == 3 and s["model"] == "own"


# ------------------------------------------------------------------------------------------------ live and beside
def _run_thread(p, j):
    out = {}
    th = threading.Thread(target=lambda: out.update(fn.run_filamentnet(p, j, log=lambda *a: None)), daemon=True)
    th.start()
    return th, out


def test_live_filamentnet_traces_what_comes_and_obeys_the_session(tmp_path, fast, fake):
    """A live FilamentNet (a Live session's pick stage): every micrograph so far, then each one its MotionCtf adds after
    it started, in the same job; paused it takes nothing new, ▶ catches up; a threshold changed on its page while it
    waits is applied by the job itself to whole filaments, and later micrographs are traced at it; live_end ends it
    once its MotionCtf has ended and every micrograph is traced."""
    from celeris import pickthreshold as pt
    p, imp, mc = _project(tmp_path, 4)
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
    r = pt.set_threshold(p, p.job(j.id), 0.6)              # on its page while it runs: the job applies it
    assert r["in_place"] and r["pending"]
    _wait(lambda: not pt.pending(p.job(j.id)), what="the job applying the threshold")
    z = p.table(p.job(j.id), "picks").read()
    _whole_filaments(z)
    assert z["keep"].sum() == 10 and (z["score"][z["keep"]] == 0.8).all()
    _mics(p, mc, ids[2:3])                                 # a micrograph after it started
    _wait(lambda: ids[2] in _done(p, j), what="the new micrograph")
    assert fake[-1] == pytest.approx(0.6)                  # traced at the threshold it has now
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
    assert out["filaments"] == 4 and p.summary_of(p.job(j.id))["live"]["state"] == "ended"


def test_live_filamentnet_stop(tmp_path, fast, fake):
    """live_stop ends it (cancelled, its picks kept: an input like a finished job's, and it resumes)."""
    p, imp, mc = _project(tmp_path, 2)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids)
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(mc.id), "running", {})
    p.set_status(p.job(j.id), "running", {})
    th, out = _run_thread(p, p.job(j.id))
    _wait(lambda: _done(p, j) == set(ids), what="the micrographs")
    p.update_params(p.job(j.id), live_stop=True)
    th.join(20)
    assert not th.is_alive() and p.job(j.id).status == "cancelled" and _done(p, j) == set(ids)
    assert j.id in scheduler.stopped_kept(p) and scheduler.resumable(p, p.job(j.id))
    r = scheduler.resume_job(p, p.job(j.id), alone=True)
    assert r.id == j.id and p.job(j.id).status == "queued"


def test_filamentnet_beside_a_running_motionctf(tmp_path, fast, fake):
    """follow (scheduler.FOLLOWS: FilamentNet on a MotionCtf): the queue starts it beside its running MotionCtf once that
    has a micrograph; it traces what comes and ends as its MotionCtf did."""
    p, imp, mc = _project(tmp_path, 3)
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


def test_extract_follows_a_live_filamentnet(tmp_path, fake):
    """An Extract takes a running FilamentNet's micrographs as they are traced (beside it; live: pipeline._live_input),
    and its segments keep the filament columns."""
    p, imp, mc = _project(tmp_path, 2)
    ids = [int(i) for i in p.movies()["id"]]
    _mics(p, mc, ids)
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.set_status(p.job(j.id), "queued", {})
    fn.run_filamentnet(p, j, log=lambda *a: None)
    ex = scheduler.queue_job(p, "Extract", dict(picks=j.id), dict(raw_box=64))
    p.update_params(p.job(ex.id), live=True, follow=True)
    assert pl._live_input(p, p.job(ex.id)) == (ids, p.job(j.id))
    p.set_status(p.job(j.id), "running", {})
    assert scheduler.beside(p, p.job(ex.id)).id == j.id
    p.update_params(p.job(ex.id), live=False)
    p.set_status(p.job(j.id), "finished", {})
    pl.run(p, [p.job(ex.id)])
    df = p.particles(p.job(ex.id))
    assert len(df) == 20 and {"psi_prior_deg", "filament_id", "track_len_a"} <= set(df.columns)


def test_live_ready_waits_for_the_network(tmp_path):
    """A live FilamentNet starts whatever its MotionCtf does, but not before the job whose network it takes has
    finished (nor fails for a stopped MotionCtf)."""
    p, imp, mc = _project(tmp_path, 1)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(j.id), "queued", {})
    p.set_status(p.job(mc.id), "cancelled", {})
    p.set_status(p.job(src.id), "running", {})
    net = p.job(src.id).find("filamentnet.pt")
    os.rename(net, net + ".away")                          # running, its network not written yet: waits
    assert scheduler.next_job(p, where="local", accept=lambda x: x.type == "FilamentNet") is None
    assert p.job(j.id).status == "queued"
    p.set_status(p.job(src.id), "finished", {})
    got = scheduler.next_job(p, where="local", accept=lambda x: x.type == "FilamentNet")
    assert got is not None and got.id == j.id


def test_live_ready_takes_the_network_of_a_running_live_job(tmp_path):
    """The job whose network a live FilamentNet takes is itself running live (it picks on after training): the FilamentNet
    starts once that network (filamentnet.pt) is written, as for a finished one (it waited for the end of the session)."""
    p, imp, mc = _project(tmp_path, 1)[:3]
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    p.update_params(p.job(src.id), live=True)
    net = p.job(src.id).find("filamentnet.pt")
    os.rename(net, net + ".away")
    p.set_status(p.job(src.id), "running", {})
    j = _reuse(p, mc, src)
    p.update_params(p.job(j.id), live=True)
    p.set_status(p.job(j.id), "queued", {})
    assert scheduler.next_job(p, where="local", accept=lambda x: x.type == "FilamentNet") is None
    os.rename(net + ".away", net)
    got = scheduler.next_job(p, where="local", accept=lambda x: x.type == "FilamentNet")
    assert got is not None and got.id == j.id
    assert scheduler.ready_count(p) >= 1


# ------------------------------------------------------------------------------------------------ the Live page
def test_live_pick_stage_takes_a_trained_filamentnet(tmp_path, monkeypatch):
    """The pick stage set to a trained FilamentNet made on another MotionCtf: a new FilamentNet with its network (its
    threshold as set on its page) on the motion stage's micrographs, live and following; the former (blob) Pick is
    stopped; at the next tick the extract stage gets a new Extract on the new picks whose box is made for the filaments
    (the old one's was for 150 A particles) at the old extraction's pixel size, and its former job is stopped."""
    p, imp, mc = _project(tmp_path, 2)
    _mics(p, mc, p.movies()["id"])
    other = p.new_job("MotionCtf", dict(apix=APIX), [imp], "other")
    src = _trained(p, other)
    p.set_params(p.job(src.id), threshold=0.55)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0, box_px=64))
    for k, jj in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=jj.id, state="running")
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: (
        stopped.append(project.job(j).id), project.set_status(project.job(j), "cancelled",
                                                              dict(error="stopped by the user"))))
    p.set_status(p.job(pk.id), "running", {})
    p.set_status(p.job(ex.id), "running", {})
    L.set_stage(p, "pick", job=src.id)
    st = L.load(p)["stages"]
    new = p.job(st["pick"]["job"])
    assert new.type == "FilamentNet" and new.id != src.id and new.params["network"] == src.id
    assert new.params["micrographs"] == mc.id and new.params.get("live") and new.params.get("follow")
    assert new.params["threshold"] == pytest.approx(0.55) and new.params["filament_width_a"] == WIDTH
    assert new.status == "queued" and stopped == [pk.id]
    L.tick(p)
    st = L.load(p)["stages"]
    ex2 = p.job(st["extract"]["job"])
    assert ex2.id != ex.id and int(ex2.params["picks"]) == new.id and ex2.params.get("live")
    assert stopped == [pk.id, ex.id]
    old, now = p.job(ex.id).params, ex2.params
    assert now["particle_a"] == pytest.approx(1.3 * WIDTH)            # the box of the filaments, not of 180 A particles
    assert abs(now["out_apix"] / old["out_apix"] - 1) < 0.15          # at about the old pixel size
    rows = {r["stage"]: r for r in L.status(p)["stages"]}
    assert rows["pick"]["job_type"] == "FilamentNet" and "FilamentNet" in rows["pick"]["types"]


def test_live_pick_stage_filamentnet_on_its_own_micrographs(tmp_path, monkeypatch):
    """A FilamentNet made on the motion stage's micrographs is the stage's job itself (live, the same job again when it
    has ended)."""
    p, imp, mc = _project(tmp_path, 2)
    _mics(p, mc, p.movies()["id"])
    src = _trained(p, mc)
    L.set_stage(p, "import", job=imp.id, state="running")
    L.set_stage(p, "motion", job=mc.id, state="running")
    L.set_stage(p, "pick", job=src.id, state="running")
    assert L.load(p)["stages"]["pick"]["job"] == src.id and p.job(src.id).params.get("live")
    p.set_status(p.job(mc.id), "running", {})
    L.tick(p)
    assert p.job(src.id).status == "queued"                # the same job again, live


def test_a_filamentnet_made_before_region_filter_keeps_the_stain_default(tmp_path, monkeypatch):
    """A FilamentNet job without region_filter in its settings (made before it) on negative stain: the Live pick stage's
    copy of it on the stage's micrographs, and a change of its settings in the queue, both leave the cut off (as it
    runs: filamentnet.cuts_at_junk), not the form's default on; a FilamentNet with traced micrographs refuses a change
    of region_filter (its traces stay as they were)."""
    p, imp, mc = _project(tmp_path, 2)
    p.set_params(p.job(mc.id), stain=True)
    _mics(p, mc, p.movies()["id"])
    other = p.new_job("MotionCtf", dict(apix=APIX, stain=True), [imp], "other")
    src = _trained(p, other)
    p.set_params(p.job(src.id), threshold=0.55, _remove=("region_filter",))
    assert "region_filter" not in p.job(src.id).params and not fn.cuts_at_junk(p, p.job(src.id))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    for k, jj in (("import", imp), ("motion", mc), ("pick", pk)):
        L.set_stage(p, k, job=jj.id, state="running")
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: project.set_status(
        project.job(j), "cancelled", dict(error="stopped by the user")))
    p.set_status(p.job(pk.id), "running", {})
    L.set_stage(p, "pick", job=src.id)
    new = p.job(L.load(p)["stages"]["pick"]["job"])
    assert new.type == "FilamentNet" and new.params["network"] == src.id and new.params["region_filter"] is False
    q = p.new_job("FilamentNet", dict({k: v for k, v in p.job(src.id).params.items() if k != "region_filter"},
                                      micrographs=mc.id, network=src.id), [mc], "requeued")
    p.set_status(p.job(q.id), "queued", {})
    scheduler.change_settings(p, p.job(q.id), dict(threshold=0.6))
    assert p.job(q.id).params["region_filter"] is False and p.job(q.id).params["threshold"] == pytest.approx(0.6)
    m0 = int(p.movies()["id"].iloc[0])
    p.add_picks(p.job(q.id), m0, dict(xy_a=np.zeros((1, 2)), score=np.ones(1), filament_id=np.ones(1)),
                np.ones(1, bool), 0.6)
    with pytest.raises(ValueError, match="region_filter"):
        scheduler.change_settings(p, p.job(q.id), dict(region_filter=True))


def test_follower_drains_micrographs_published_during_network_load(tmp_path, monkeypatch, fake):
    p, _, mc = _project(tmp_path, 2)
    a, b = map(int, p.movies()["id"])
    p.set_status(mc, "running", pid=123456789)
    _mic(p, mc, a)
    j = _reuse(p, mc, _trained(p, mc))
    p.set_params(j, follow=True)
    p.set_status(j, "running")
    network = fn._network

    def load(*args, **kwargs):
        _mic(p, mc, b)
        p.set_status(mc, "finished")
        return network(*args, **kwargs)

    monkeypatch.setattr(fn, "_network", load)
    fn.run_filamentnet(p, p.job(j.id), log=lambda *a: None)
    assert p.job(j.id).status == "finished"
    assert _done(p, j) == {a, b}
