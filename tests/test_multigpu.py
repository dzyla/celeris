# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Jobs that share their movies / micrographs among GPUs (multigpu.py, pipeline._run with several devices, DeepPick's
picking), on the CPU with CELERIS_FAKE_DEVICES=3 standing in for three GPUs (gpu.count() is 1 there): every movie is
done once, by several worker threads, the results are the same bytes as with one device (micrographs, CTF values, picks,
particle stacks), the job's tables and catalog rows are written by one writer thread, never by a GPU worker, an error
on one worker fails the run after the others stop, a Pick's automatic blob shape is voted for by the same micrographs,
and the queue gives a movie job as many GPUs as its gpus setting asks for (auto: one). CPU, ~1-2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_multigpu.py
"""
import hashlib
import os
import threading
import time

import numpy as np
import pytest

from celeris import gpu, multigpu, scheduler
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Job, Project

APIX, DIAM = 2.0, 120.0
cpu_only = pytest.mark.skipif(gpu.available(), reason="the fake devices stand in on the CPU (CELERIS_DEVICE=cpu)")


@pytest.fixture
def three(monkeypatch):
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")


# ------------------------------------------------------------------------------------------------ devices, work sharing
@cpu_only
def test_job_devices_from_the_gpus_setting(three):
    assert len(gpu.job_devices("auto")) == 1
    assert len(gpu.job_devices("")) == 1
    assert len(gpu.job_devices("all")) == 3
    assert len(gpu.job_devices("any:2")) == 2
    assert len(gpu.job_devices("any:9")) == 3
    assert len(gpu.job_devices("0,1")) == 2


@cpu_only
def test_map_devices_shares_the_items_and_writes_on_the_caller(three):
    devs = gpu.job_devices("all")
    workers, writers, seen = set(), set(), []
    gate = threading.Barrier(3, timeout=10)

    def work(dev, x):
        workers.add(threading.get_ident())
        if x < 3:
            gate.wait()                              # the first three items are held by three workers at once
        return x * x

    def done(x, r):
        writers.add(threading.get_ident())
        seen.append((x, r))
    n = multigpu.map_devices(devs, list(range(20)), work, done)
    assert n == 20 and sorted(seen) == [(x, x * x) for x in range(20)]
    assert len(workers) == 3 and threading.get_ident() not in workers
    assert writers == {threading.get_ident()}


@cpu_only
def test_map_devices_error_stops_the_others(three):
    devs = gpu.job_devices("all")
    ran = []

    def work(dev, x):
        if x == 2:
            raise RuntimeError("boom on 2")
        time.sleep(0.01)
        ran.append(x)
        return x
    with pytest.raises(RuntimeError, match="boom on 2"):
        multigpu.map_devices(devs, list(range(200)), work)
    assert len(ran) < 199                            # the others stopped after their current item


def test_one_device_is_a_plain_loop():
    me = threading.get_ident()
    got = []
    multigpu.map_devices([gpu.default()], [1, 2, 3], lambda d, x: (threading.get_ident(), x),
                         lambda x, r: got.append(r))
    assert got == [(me, 1), (me, 2), (me, 3)]


# ------------------------------------------------------------------------------------------------ the movie chain
def _movies(root, n, seed=0):
    """n small TIFF movies (4 frames, drifting dark blobs on Poisson noise)."""
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(seed)
    out = []
    size = 512
    yy, xx = np.mgrid[:size, :size]
    for k in range(n):
        base = np.full((size, size), 6.0)
        for x, y in rng.uniform(DIAM / APIX, size - DIAM / APIX, (14, 2)):
            base -= 3.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (DIAM / APIX / 4) ** 2))
        fr = np.stack([rng.poisson(np.roll(base, (f, f), (0, 1)).clip(0.1)) for f in range(4)]).astype(np.uint8)
        f = os.path.join(root, "raw", f"mov{k:02d}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tifffile.imwrite(f, fr)
        out.append(f)
    return out


def _md5(path):
    """md5 of an image file's data: a micrograph (MRC; its header's label holds the time it was written) or a particle
    stack in any of the project's formats (.mrcs, .npy, .i8z), read through particlestore."""
    if not path.endswith(".mrc"):
        from celeris import particlestore
        d = particlestore.read_images(path)
        return hashlib.md5(np.ascontiguousarray(d).tobytes()).hexdigest() + str(d.shape)
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return hashlib.md5(np.ascontiguousarray(f.data).tobytes()).hexdigest() + str(f.data.shape)


def _chain(root, paths, gpus, blob_shape="disk", ctf="fit"):
    """MotionCtf -> Pick -> Extract on the movies (ctf none where the CTF fit is not the point: ~15 s a movie on the CPU)."""
    prj = Project(str(root))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none", gpus=gpus, ctf=ctf,
                                                    defocus_min_a=5000, defocus_max_a=40000))
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False, blob_shape=blob_shape))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=1.3 * DIAM, box_px=64,
                                                     micrograph_limits="none"))   # (the panel's default limits leave
    return prj, [mc, pk, ex]                                                      # out these synthetic micrographs)


def _results(prj, jobs):
    mc, pk, ex = (prj.job(j.id) for j in jobs)
    stems = dict(zip(prj.movies()["id"].astype(int), prj.movies()["stem"]))
    mi = prj.micrographs(mc).sort_values("movie_id")
    mics = {stems[int(r.movie_id)]: (_md5(prj.abs(r.path)), round(float(r.defocus_u), 3), round(float(r.defocus_v), 3))
            for r in mi.itertuples()}
    picks = {}
    for m in mi["movie_id"].astype(int):
        z = prj.picks(pk, m)
        picks[stems[m]] = (np.round(z["xy_a"], 3).tolist(), np.round(z["score"], 5).tolist(), z["keep"].tolist())
    parts = prj.particles(ex)
    stacks = {}
    for st in sorted(set(parts["stack"])):
        stacks[os.path.basename(st)] = _md5(prj.abs(st))
    return mics, picks, stacks, len(parts)


@cpu_only
def test_movie_chain_on_three_devices_matches_one(tmp_path, three, monkeypatch):
    paths = _movies(tmp_path, 6)
    p1, j1 = _chain(tmp_path / "one", paths, "auto")
    out1 = pl.run(p1, j1, log=lambda *a: None)
    assert "gpus" not in out1
    writers, gpu_threads = set(), set()
    for name in ("add_micrograph", "add_picks", "add_particles"):       # who writes the job's rows
        orig = getattr(Project, name)

        def rec(self, *a, _o=orig, **k):
            writers.add(threading.current_thread().name)
            return _o(self, *a, **k)
        monkeypatch.setattr(Project, name, rec)
    orig_motion = pl.process_movie_motion

    def motion(*a, **k):
        gpu_threads.add(threading.current_thread().name)
        return orig_motion(*a, **k)
    monkeypatch.setattr(pl, "process_movie_motion", motion)
    p3, j3 = _chain(tmp_path / "three", paths, "all")
    lines = []
    out3 = pl.run(p3, j3, log=lambda *a: lines.append(" ".join(map(str, a))))
    assert out3["processed"] == out1["processed"] == 6
    assert out3["gpus"] == 3 and sum(out3["movies_per_gpu"]) == 6
    assert len(gpu_threads) >= 2 and all(t.startswith("movies-gpu") for t in gpu_threads), gpu_threads
    assert len(writers) == 1 and not any(t.startswith("movies-gpu") for t in writers), writers   # one writer thread
    r1, r3 = _results(p1, j1), _results(p3, j3)
    assert r1[0] == r3[0]                            # micrographs (bytes) and CTF values
    assert r1[1] == r3[1]                            # picks
    assert r1[2] == r3[2] and r1[3] == r3[3] > 0     # particle stacks (bytes)
    for j in j3:                                     # one catalog row per movie, all finished
        assert p3.job(j.id).status == "finished"
    from celeris.project import PER_MOVIE
    with p3._db() as c:
        for j in j3:
            ids = [r[0] for r in c.execute(f"SELECT movie_id FROM {PER_MOVIE[j.type]} WHERE job_id=?", (j.id,))]
            assert len(ids) == len(set(ids)) == 6


@cpu_only
def test_automatic_blob_shape_votes_as_with_one_device(tmp_path, three):
    """blob_shape auto: the first SHAPE_VOTES micrographs choose the shape; with several workers they are picked in the
    run's order while it is open (pipeline._InOrder), so the same ones vote and every later one uses the chosen shape."""
    paths = _movies(tmp_path, 11, seed=3)
    p1, j1 = _chain(tmp_path / "one", paths, "auto", blob_shape="auto", ctf="none")
    pl.run(p1, j1, log=lambda *a: None)
    p3, j3 = _chain(tmp_path / "three", paths, "all", blob_shape="auto", ctf="none")
    pl.run(p3, j3, log=lambda *a: None)
    a, b = p1.job(j1[1].id).params, p3.job(j3[1].id).params
    assert a["shape_votes"] == b["shape_votes"] and a["shape_voted"] == b["shape_voted"] == pl.SHAPE_VOTES
    assert a["blob_shape"] == b["blob_shape"] != "auto"
    assert _results(p1, j1)[1] == _results(p3, j3)[1]
    n1, n3 = pl.noise_picks(p1.job(j1[1].id)), pl.noise_picks(p3.job(j3[1].id))    # one noise-check line per micrograph,
    assert len(n1) == 11 and {k: v["above"] for k, v in n1.items()} == {k: v["above"] for k, v in n3.items()}  # (workers)


@cpu_only
def test_a_failing_worker_fails_the_run(tmp_path, three, monkeypatch):
    paths = _movies(tmp_path, 6)
    p3, j3 = _chain(tmp_path / "three", paths, "all", ctf="none")
    orig = pl.process_movie_pick
    stem = dict(zip(p3.movies()["id"].astype(int), p3.movies()["stem"]))

    def pick(project, job, i, **k):
        if stem[int(i)] == "mov03":
            raise RuntimeError("picking failed on mov03")
        return orig(project, job, i, **k)
    monkeypatch.setattr(pl, "process_movie_pick", pick)
    opened = []                                      # the decoded movies' shared blocks this process opened
    orig_open = pl._open_decoded

    def open_(name, shape, dt):
        opened.append(name)
        return orig_open(name, shape, dt)
    monkeypatch.setattr(pl, "_open_decoded", open_)
    with pytest.raises(RuntimeError, match="mov03"):
        pl.run(p3, j3, log=lambda *a: None, finish_jobs=False)
    assert opened and not [n for n in opened if os.path.exists(os.path.join("/dev/shm", n.lstrip("/")))]   # all freed


@cpu_only
def test_pick_and_extract_alone_on_three_devices(tmp_path, three):
    """Pick -> Extract on micrographs made earlier (no movie reading): the same picks and particles as with one."""
    paths = _movies(tmp_path, 6, seed=5)
    p1, j1 = _chain(tmp_path / "one", paths, "auto", ctf="none")
    pl.run(p1, j1[:1], log=lambda *a: None)
    pl.run(p1, j1[1:], log=lambda *a: None)
    p3, j3 = _chain(tmp_path / "three", paths, "auto", ctf="none")
    pl.run(p3, j3[:1], log=lambda *a: None)
    for j in j3[1:]:
        p3.update_params(j, gpus="all")
    out = pl.run(p3, [p3.job(j.id) for j in j3[1:]], log=lambda *a: None)
    assert out["gpus"] == 3
    r1, r3 = _results(p1, j1), _results(p3, j3)
    assert r1[1] == r3[1] and r1[2] == r3[2]


# ------------------------------------------------------------------------------------------------ DeepPick
@cpu_only
def test_deeppick_general_model_on_three_devices(tmp_path, three):
    from celeris import deeppick as dp
    paths = [str(tmp_path / f"m{k}.tif") for k in range(4)]      # stand-in movies: the micrographs are written here
    for p_ in paths:
        with open(p_, "wb") as f:
            f.write(b"x")
    out = {}
    for gpus in ("auto", "all"):
        prj = Project(str(tmp_path / gpus))
        imp = prj.import_movies(paths)
        mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
        r = np.random.default_rng(1)
        for m in prj.movies()["id"].astype(int):
            yy, xx = np.mgrid[:768, :768]
            img = 0.8 * r.standard_normal((768, 768)).astype(np.float32)
            for x, y in r.uniform(80, 690, (20, 2)):
                img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 15.0 ** 2)).astype(np.float32)
            path = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
            prj.write_mrc(path, img, APIX, "float32")
            prj.add_micrograph(mc, m, path, APIX, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
        prj.set_status(mc, "finished")
        j = dp.deeppick_job(prj, mc, None, dp.DeepPickSettings(diameter_a=DIAM, gpus=gpus))
        summ = dp.run_deeppick(prj, j, log=lambda *a: None)
        assert summ["gpus"] == (3 if gpus == "all" else 1)
        out[gpus] = {int(m): (np.round(prj.picks(j, m)["xy_a"], 3).tolist(), prj.picks(j, m)["keep"].tolist())
                     for m in prj.movies()["id"].astype(int)}
    assert out["auto"] == out["all"]


# ------------------------------------------------------------------------------------------------ the queue
def test_queue_gives_movie_jobs_what_their_gpus_setting_asks():
    def job(typ, gpus):
        return Job(id=1, type=typ, name="001", label="", params=dict(gpus=gpus), inputs=[], status="queued", root="")
    for typ in ("MotionCtf", "Pick", "Extract", "DeepPick"):
        assert scheduler.job_count(job(typ, "auto")) == 1
        assert scheduler.job_count(job(typ, "any:3")) == 3
        assert scheduler.job_count(job(typ, "all")) is None
        use = {0: 0, 1: 0, 2: 1, 3: 0}
        assert scheduler.place(job(typ, "auto"), use) == [0]
        assert scheduler.place(job(typ, "all"), use) == [0, 1, 3]
        assert scheduler.place(job(typ, "any:2"), use) == [0, 1]
        assert scheduler.place(job(typ, "1,3"), use) == [1, 3]
    for typ in ("Polish",):                                       # SHARED_GPU too: auto is one GPU
        assert scheduler.job_count(job(typ, "auto")) == 1
        assert scheduler.job_count(job(typ, "any:3")) == 3
        assert scheduler.job_count(job(typ, "all")) is None
    assert scheduler.job_count(job("Sieve", "all")) == 1          # still one GPU (ONE_GPU)


# ------------------------------------------------------------------------------------------------ lazy linalg loader
def test_threads_per_gpu_warm_up_first(monkeypatch):
    """torch loads libtorch_cuda_linalg lazily and two threads doing it at once raise "lazy wrapper should be called at
    most once" (MotionCtf on 4 GPUs; TemplateMatch's svd_basis eigh on 2 GPUs on a cluster). Every place that starts
    one thread per GPU calls multigpu.warm_up on its own thread first; warm_up does each device once per process."""
    import inspect
    from celeris import abinitio, tm2d
    for fn, start in ((tm2d.run_templatematch, "bgthreads.start(worker"), (abinitio.on_devices, "threading.Thread(")):
        src = inspect.getsource(fn)
        assert "warm_up(" in src and src.index("warm_up(") < src.index(start), fn.__name__
    calls = []
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(gpu, "use", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(gpu, "synchronize", lambda d=None: calls.append(d))
    monkeypatch.setattr(gpu, "wide", lambda d: __import__("torch").float64)
    monkeypatch.setattr(multigpu, "_WARM", set())
    multigpu.warm_up(["cpu", "cpu"])
    multigpu.warm_up(["cpu"])
    assert calls == ["cpu"]


# ------------------------------------------------------------------------------------------------ the current device
def test_one_share_runs_with_its_device_current(monkeypatch):
    """abinitio.on_devices with one share ran on the caller's thread without making its device current: a run on GPU 2
    (an inline job, GPU 0 current) had Triton refuse every fused kernel (it launches on the current device)."""
    from celeris import abinitio
    entered = []

    class Use:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            entered.append(self.d)

        def __exit__(self, *a):
            entered.append(None)

    monkeypatch.setattr(gpu, "use", Use)
    clf = type("C", (), dict(devs=["cuda:2"]))()
    monkeypatch.setattr(abinitio, "_devices", lambda c: c.devs)
    out = abinitio.on_devices(clf, 10, lambda lo, hi, d: (list(entered), lo, hi, d))
    assert out == [(["cuda:2"], 0, 10, "cuda:2")] and entered == ["cuda:2", None]


def test_release_cache_waits_for_every_gpu_it_used(monkeypatch):
    """release_cache unmaps the cached blocks of every GPU: it waited for the current device only (GPU 0, while the
    run's kernels were on GPU 2). Now every GPU with reserved memory, and none it never used."""
    from celeris import engine
    synced, emptied = [], []
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "count", lambda: 4)
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    monkeypatch.setattr(gpu, "memory_reserved", lambda d: 1 << 30 if d in ("cuda:0", "cuda:2") else 0)
    monkeypatch.setattr(gpu, "synchronize", lambda dev=None: synced.append(dev))
    from types import SimpleNamespace
    monkeypatch.setattr(gpu, "_mod", lambda dev=None: SimpleNamespace(empty_cache=lambda: emptied.append(list(synced))))
    engine.release_cache()
    assert synced == ["cuda:0", "cuda:2"] and emptied == [["cuda:0", "cuda:2"]]


RELEASE_RACE = """
import torch
from celeris import abinitio
dev = torch.device("cuda:1")                      # the run's GPU; GPU 0 stays the current device (an inline API run)
torch.manual_seed(0)
for t in range(20):
    a = torch.randn(240, 240, 240, device=dev)
    for _ in range(4):
        a = torch.fft.irfftn(torch.fft.rfftn(a) * 1.0001, s=a.shape)
        abinitio._free(dev)                       # release_cache: wait, then unmap the cached blocks
    torch.cuda.synchronize(dev)
print("ok")
"""


@pytest.mark.skipif(not gpu.available() or gpu.count() < 2, reason="needs two GPUs")
def test_release_cache_on_a_gpu_that_is_not_current(tmp_path):
    """The illegal memory access of inline Refine3D runs on GPU 1 / 2 comes from a release_cache that waits for the
    current device (GPU 0) and unmaps GPU 2's cached blocks (expandable segments) while its inverse FFT still uses
    them (Xid 31, FAULT_PDE write). On an RTX PRO 4000 that failure shows in this loop's first pass. Own process: an
    illegal access spoils the CUDA context."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", RELEASE_RACE], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CELERIS_GPU_LOCKS="off"))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


def test_every_cache_release_waits_for_the_gpus_it_unmaps(monkeypatch):
    """gpu.empty_cache itself waits (multigpu.release and other direct callers released GPU 2's blocks without it);
    not inside a worker thread of several GPUs (nothing released there)."""
    calls = []
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "count", lambda: 3)
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    monkeypatch.setattr(gpu, "memory_reserved", lambda d: 1 << 30 if d == "cuda:2" else 0)
    monkeypatch.setattr(gpu, "synchronize", lambda dev=None: calls.append(("sync", dev)))
    from types import SimpleNamespace
    monkeypatch.setattr(gpu, "_mod", lambda dev=None: SimpleNamespace(empty_cache=lambda: calls.append(("empty",))))
    gpu.empty_cache()
    assert calls == [("sync", "cuda:2"), ("empty",)]
    calls.clear()
    gpu._SHARED.on = True
    try:
        gpu.empty_cache()
    finally:
        gpu._SHARED.on = False
    assert calls == []
