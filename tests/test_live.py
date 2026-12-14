# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The live session (livesession.py) and the queue's GPU placement (scheduler.place): CPU only, instant."""
import os

import numpy as np
import pytest

from celeris import livesession as L
from celeris import pipeline as pl
from celeris.project import Project
from celeris.scheduler import job_gpus, place


class _J:
    def __init__(self, gpus="auto", type="Class2D"):
        self.params = dict(gpus=gpus)
        self.type = type


def test_place_on_free_gpus():
    use = {0: 1, 1: 0, 2: 0, 3: 0}                         # GPU 0 busy
    assert job_gpus(_J()) is None and job_gpus(_J("2, 0")) == [0, 2]
    assert place(_J(), use) == [1]                          # auto: one free GPU, whoever waits
    assert place(_J("all"), use) == [1, 2, 3]               # all, nobody waiting: every idle GPU
    assert place(_J("all"), use, others_waiting=True) == [1]   # others waiting: one, so they can run beside it
    assert place(_J("any:2"), use) == [1, 2]                # two free ones
    assert place(_J("any:3"), {0: 1, 1: 1, 2: 0, 3: 0}) is None   # all or none: it waits for three
    free = {0: 2.0, 1: 22.0, 2: 9.0, 3: 22.5}
    assert place(_J(), {0: 0, 1: 0, 2: 0, 3: 0}, free_gb=free.get) == [3]   # the idle one with the most free memory
    assert place(_J("any:2"), {0: 0, 1: 0, 2: 0, 3: 1}, free_gb=free.get) == [1, 2]
    assert place(_J("2"), use) == [2]
    assert place(_J("0"), use) is None                      # its GPU is taken: it waits
    assert place(_J("0"), use, per_gpu=2, free_gb=lambda g: 10.0) == [0]     # sharing, memory to spare
    assert place(_J("0"), use, per_gpu=2, free_gb=lambda g: 2.0) is None
    assert place(_J(), {0: 1}) is None and place(_J(), {0: 1}, per_gpu=2) == [0]
    assert place(_J("5"), use) is None                      # no such GPU
    assert place(_J(type="MotionCtf"), use) == [1]          # the movie pipeline uses one GPU: the others stay free
    assert place(_J(type="Polish"), use) == [1]             # so does polishing


def test_queue_gpus_are_physical_numbers(monkeypatch, tmp_path):
    """A dashboard given GPUs 0, 2, 3 of a shared machine (CELERIS_GPUS, or CUDA_VISIBLE_DEVICES) places its jobs only
    on those, by their nvidia-smi numbers, never on the GPU it was not given."""
    from celeris import scheduler
    for k in ("CELERIS_GPUS", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CELERIS_GPUS", "3, 0,2")
    assert scheduler.queue_gpus() == [0, 2, 3]
    monkeypatch.delenv("CELERIS_GPUS")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2,3")
    assert scheduler.queue_gpus() == [0, 2, 3]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-ccc")
    monkeypatch.setattr(scheduler, "_nvidia_index", lambda ids: [{"GPU-aaa": 0, "GPU-ccc": 2}[x] for x in ids])
    assert scheduler.queue_gpus() == [0, 2]
    use = scheduler.gpus_in_use(Project(str(tmp_path / "prj")), [0, 2, 3])
    assert use == {0: 0, 2: 0, 3: 0} and place(_J("all"), use) == [0, 2, 3] and place(_J("1"), use) is None


def test_live_stages_and_movie_chain(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(3):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=40, figures="none"))
    p.set_status(mc, "finished", {})
    st = L.status(p)
    assert [s["stage"] for s in st["stages"]] == list(L.STAGES) and not st["running"]
    with pytest.raises(ValueError, match="not MotionCtf"):
        L.set_stage(p, "motion", job=imp.id)
    L.set_stage(p, "import", job=imp.id, state="running")
    L.set_stage(p, "motion", job=mc.id, state="running")
    L.set_stage(p, "class2d", options=dict(min_particles=1000, grow=2))
    assert L.load(p)["stages"]["class2d"]["options"] == dict(min_particles=1000, first_after_s=180.0, min_first=2000, continuous=True, step=10000, every_s=300.0, grow=2.0, subset_cap=0, settings={}, lane="")
    # MotionCtf has none of the 3 movies: queued again
    did = L.tick(p)
    assert p.job(mc.id).status == "queued" and any("Motion" in d for d in did)
    # a new movie in the folder is taken in once its size has been stable (stable_s)
    L.set_stage(p, "import", options=dict(stable_s=0.0))
    (folder / "m3.tif").write_bytes(rng.bytes(2048))
    L.tick(p)                                               # first sighting: its size noted
    L.tick(p)
    assert len(p.movies(imp)) == 4
    # paused: nothing triggers
    p.set_status(p.job(mc.id), "finished", {})
    L.set_stage(p, "motion", state="paused")
    L.tick(p)
    assert p.job(mc.id).status == "finished"
    assert os.path.exists(L.path(p)) and L.status(p)["events"]


def test_movie_chain_in_its_own_process(tmp_path):
    """start() marks a chain's Pick / Extract running for the chain's process: that process still runs them (they
    were left out, the chain ran MotionCtf alone and they were then failed as crashed)."""
    from celeris import scheduler
    rng = np.random.default_rng(1)
    folder = tmp_path / "movies"
    folder.mkdir()
    (folder / "m0.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    assert [c.id for c in scheduler.movie_chain(p, mc)] == [mc.id, pk.id, ex.id]          # queued: the chain
    for c in (mc, pk, ex):                                  # as start() leaves them for the chain's process
        p.set_status(p.job(c.id), "running", pid=4242)
    assert [c.id for c in scheduler.movie_chain(p, mc)] == [mc.id, pk.id, ex.id]
    p.set_status(p.job(pk.id), "running", pid=999)         # another process's: not this chain's
    assert [c.id for c in scheduler.movie_chain(p, mc)] == [mc.id]


def test_session_and_live_classes_are_separate_routes(tmp_path):
    """The live session's API (/api/project/session) must not shadow the running Class2D's live classes
    (/api/project/live?job=): both were once GET /api/project/live and the classes never showed."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    Project(str(tmp_path / "prj"))
    c = TestClient(create(str(tmp_path / "web"), project_dir=str(tmp_path / "prj")))
    assert "stages" in c.get("/api/project/session").json()
    from celeris import access                    # (flat_routes: the included routers' routes too)
    paths = [p for p, r in access.flat_routes(c.app.routes) if getattr(r, "methods", None) and "GET" in r.methods]
    assert "/api/project/session" in paths and "/api/project/results" in paths      # (results: an included router)
    assert len(paths) == len(set(paths)), [p for p in paths if paths.count(p) > 1]


def test_place_leaves_one_gpu_per_other_ready_job(tmp_path):
    """With a count of the other ready jobs, an auto job takes the idle GPUs but one for each (3 idle, a Polish
    beside: 2 + 1), not one each with the third idle; jobs still waiting for their inputs do not count."""
    from celeris.scheduler import ready_count
    use = {0: 0, 2: 0, 3: 0}
    assert place(_J("all"), use, others_waiting=1) == [0, 2]
    assert place(_J("all"), use, others_waiting=0) == [0, 2, 3]
    assert place(_J("all"), use, others_waiting=5) == [0]
    assert place(_J(type="Polish"), use, others_waiting=1) == [0]
    p = Project(str(tmp_path / "prj"))
    a = p.new_job("Extract", {}, [], "a")
    p.set_status(a, "finished", {})
    r1 = p.new_job("Refine3D", {}, [a], "r1")
    r2 = p.new_job("Refine3D", {}, [r1], "r2")                   # waits for r1: not ready
    for j in (r1, r2):
        p.set_status(j, "queued", {})
    assert ready_count(p) == 1


def test_one_device_takes_the_first_of_a_list(monkeypatch):
    """A one-GPU job (MapScore, DeepPick) given gpus "0,3" (the queue's own list) uses the first, translated to this
    process's numbering; it crashed on int("0,3")."""
    from celeris import gpu
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    monkeypatch.setattr(gpu, "default", lambda: "cuda")
    monkeypatch.setenv("CELERIS_GPU_MAP", "0,3")
    assert gpu.one_device("0,3") == "cuda:0" and gpu.one_device("3") == "cuda:1"
    assert gpu.one_device("auto") == "cuda" and gpu.one_device("") == "cuda"


def test_live_round_takes_only_particles_whose_stack_is_in_the_catalog(tmp_path):
    """A cluster job writes its particle table into the shared folder before the dashboard takes the catalog rows
    (chunks: the stacks) in; a live 2D round made in between must not hold particles without a stack (the round's
    catalog copy had none for them: their stack path read "nan" and the particle loading failed)."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(2):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    ex = p.new_job("Extract", {}, [imp], "x")
    mv = p.movies(imp)["id"].tolist()
    u0 = p.add_particles(ex, mv[0], np.array([[10.0, 10.0], [50.0, 50.0]]), np.zeros((2, 8, 8), np.float32), 2.0)
    p.add_particles(ex, mv[1], np.array([[20.0, 20.0]]), np.zeros((1, 8, 8), np.float32), 2.0)
    with p._db() as c:                                       # the second micrograph's catalog row not taken in yet
        c.execute("DELETE FROM chunks WHERE job_id=? AND movie_id=?", (ex.id, mv[1]))
    assert sorted(L._extracted_uids(p, ex)) == sorted(u0)
    assert len(p.table(ex, "particles").read(["uid"])["uid"]) == 3


def test_a_tick_never_undoes_a_stop(tmp_path):
    """A tick that read a stage as running and pauses it (its job was stopped) after the user stopped the whole
    session meanwhile: the stop stands (the tick's "paused" overwrote "stopped")."""
    p = Project(str(tmp_path / "prj"))
    L.set_stage(p, "refine", state="running")
    t = L._Tick(p, log=lambda *a: None)                       # the tick has read "running"
    L.set_stage(p, "refine", state="stopped")                 # the user stops it meanwhile
    t.set("refine", state="paused")
    t.note("Refine: its job was stopped on its page - the stage is paused")
    t.flush()
    assert L.load(p)["stages"]["refine"]["state"] == "stopped"
    L.set_stage(p, "refine", state="running")
    t = L._Tick(p, log=lambda *a: None)
    t.set("refine", state="paused")
    t.flush()
    assert L.load(p)["stages"]["refine"]["state"] == "paused"   # running: the tick's pause applies


def test_gpus_settings(tmp_path, monkeypatch):
    """The gpus values: "all" and "any:n" crashed int() in pick_devices; a setting the queue can never give is said."""
    import pytest

    from celeris import gpu
    from celeris.cli import pick_devices
    from celeris.scheduler import can_ever_start, gpu_inventory
    assert gpu.named("auto") is None and gpu.named("all") is None and gpu.named("any:2") is None
    assert gpu.named("2, 0") == [0, 2] and gpu.wanted("auto") == 1 and gpu.wanted("any:3") == 3 and gpu.wanted("all") is None
    with pytest.raises(ValueError):
        gpu.named("many")
    assert isinstance(gpu.one_device("any:2"), str) and isinstance(gpu.one_device("all"), str)
    with pytest.raises(ValueError, match="asks for 3 GPUs"):
        can_ever_start(_J("any:3"), {0: 0, 2: 0})
    with pytest.raises(ValueError, match="asks for GPU 1"):
        can_ever_start(_J("1"), {0: 0, 2: 0, 3: 0})
    assert can_ever_start(_J("any:2"), {0: 0, 2: 0})
    assert [g["index"] for g in gpu_inventory([0, 2, 3])] == [0, 2, 3]   # the queue's numbers, not 0, 1, 2
    if gpu.count():
        for spec in ("all", "any:1"):
            assert pick_devices(spec, 10)
