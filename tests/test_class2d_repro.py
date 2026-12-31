# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The same seed gives the same 2D classes whatever the loader's timing (CPU; CELERIS_DEVICE=cpu).

Classification starts while the background loader still streams particles in. If the early online-EM subsets were drawn
from whichever particles had been read so far, a run whose stacks came in slower (another job on the disk, a cold
page cache) would classify other particles from the first iteration on. Here the same synthetic stack is read once
at full speed and once by a loader that stalls between files with random delays: the subsets, and the classes of a
short run, must be the same.
"""
import random
import time

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris.engine import Classifier2D, Optics, Params

BOX, APIX, PER_FILE = 24, 10.0, 200


class _Source:
    """In-memory particle stack in files of PER_FILE images; chunks() yields them in seeded file order like
    sources._StackReader, waiting up to `delay` seconds (unseeded jitter) before each file."""
    kind, polarity_hint, parts = None, None, None

    def __init__(self, images, delay=0.0):
        self.images, self.delay = images, delay
        self.N, self.box, self.apix = len(images), BOX, APIX
        self.ctf = np.zeros((self.N, 6), np.float32)
        self.optics = Optics(voltage_kv=300.0, cs_mm=2.7, q0=0.1, no_ctf=True)

    def chunks(self, threads=8, shuffle_seed=None, native16=False):
        groups = [np.arange(i, min(i + PER_FILE, self.N)) for i in range(0, self.N, PER_FILE)]
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed).shuffle(groups)
        jitter = random.Random()                      # not seeded: the timing differs from run to run
        for g in groups:
            if self.delay:
                time.sleep(self.delay * jitter.random())
            yield g, self.images[g]


@pytest.fixture(scope="module")
def images():
    g = torch.Generator().manual_seed(5)
    n = 24_000                       # more than the 20,000 particles a run waits for before it starts
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    shapes = torch.stack([torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 8.0) for cx, cy in ((-4, 0), (4, 3), (0, -5))])
    lab = torch.randint(0, 3, (n,), generator=g)
    return (shapes[lab] + 0.8 * torch.randn(n, BOX, BOX, generator=g)).numpy().astype(np.float32)


def _clf(images, delay, **kw):
    p = Params(n_classes=4, diameter_a=160.0, max_res_a=25.0, seed=3, polarity=1, **kw)
    return Classifier2D(_Source(images, delay), p, devices=[gpu.default()], log=lambda *a: None)


def test_subsets_do_not_depend_on_load_timing(images):
    fast = _clf(images, 0.0)
    fast._wait_loaded(fast.N)
    slow = _clf(images, 0.03)
    a = [fast._sample(n) for n in (300, 300, 2000, 300)]
    b = [slow._sample(n) for n in (300, 300, 2000, 300)]
    assert slow._n_loaded < slow.N, "the slow loader finished before the subsets were drawn: no test"
    for u, v in zip(a, b):
        assert torch.equal(u, v)


def test_same_seed_same_classes_while_loading(images):
    kw = dict(n_iter=4, n_full_iter=0, batch_per_class=100, hard_pose=True, class_prior=False)
    runs = []
    for delay in (0.0, 0.02):
        clf = _clf(images, delay, **kw)
        if not delay:
            clf._wait_loaded(clf.N)
        clf.run()
        runs.append((clf.cls.clone(), clf.psi.clone(), clf.classes.clone()))
    (c0, p0, k0), (c1, p1, k1) = runs
    assert torch.equal(c0, c1)
    assert torch.equal(p0, p1)
    torch.testing.assert_close(k0, k1, rtol=0, atol=0)


def test_plane_fit_same_bits_every_call():
    """engine._wls3 (the re-centring's background plane, Params.recenter_detrend) gives the same bits for the same input
    on every call and the weighted least-squares plane: torch.linalg.lstsq on the CPU did not (its last bits changed
    from call to call, and two runs of one seed ended with other classes: test_same_seed_same_classes_while_loading)."""
    from celeris import engine
    g = torch.Generator().manual_seed(4)
    b = 40
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    basis = torch.stack([torch.ones_like(x), x, y], -1).reshape(-1, 3)
    rr = (x * x + y * y).sqrt()
    w = ((rr >= 12) & (rr <= 18)).float().reshape(-1) * torch.rand(b * b, generator=g)
    img = torch.randn(7, b * b, generator=g) + (basis @ torch.randn(3, 7, generator=g)).T
    got = engine._wls3(basis, w, img)
    assert all(torch.equal(engine._wls3(basis.clone(), w.clone(), img.clone()), got) for _ in range(20))
    sw = w.double().sqrt()[:, None]
    want = torch.linalg.lstsq(basis.double() * sw, img.double().T * sw).solution
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)
    assert torch.equal(engine._wls3(basis, torch.zeros(b * b), img), torch.zeros(3, 7))     # nothing to fit


@pytest.mark.parametrize("dim,shape", [(0, (5,)), (0, (5, 6, 4)), (1, (3, 7))])
@pytest.mark.parametrize("complex_", [False, True])
def test_one_hot_sums_equal_index_add(monkeypatch, dim, shape, complex_):
    """engine._iadd's GPU path (a one-hot product: fixed summation order) gives index_add_'s sums."""
    from celeris import engine
    g = torch.Generator().manual_seed(2)
    m = 40
    idx = torch.randint(0, shape[dim], (m,), generator=g)
    src_shape = (m,) + shape[1:] if dim == 0 else shape[:-1] + (m,)
    dt = torch.complex64 if complex_ else torch.float32
    src = torch.randn(src_shape, generator=g, dtype=dt)
    want = torch.zeros(shape, dtype=dt).index_add_(dim, idx, src)
    monkeypatch.setattr(engine.gpu, "is_gpu", lambda d: True)
    got = engine._iadd(torch.zeros(shape, dtype=dt), dim, idx, src)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cap", [True, False])
def test_align_cap_setting(images, cap):
    """Params.align_cap (default on) keeps a full pass's alignment limit at the last online batch's; off, the full pass
    follows the classes' resolution."""
    clf = _clf(images, 0.0, n_iter=10, n_full_iter=2, align_cap=cap)   # max_res_a 25
    clf.align_cap = 40.0                       # what the online batches reached
    clf.est_res = 15.0                         # what the classes now support
    it = clf.p.n_iter - 1 - 1                  # a full pass, not the polish
    res = clf._iter_settings(it)["res"]
    assert res == pytest.approx(40.0 if cap else 25.0)
    assert Params().align_cap is True


def test_stop_loading_ends_the_loader(images):
    """Classifier2D.stop_loading ends the background loader (the particles read so far stay); a wait for unread ones
    raises LoadStoppedError with how far it got."""
    from celeris.engine import LoadStoppedError
    clf = _clf(images, 0.05)
    clf.stop_loading(timeout=60)
    assert not clf._loader.is_alive()
    assert clf._n_loaded < clf.N
    with pytest.raises(LoadStoppedError, match=rf"^particle loading stopped after {clf._n_loaded} of {clf.N} particles$"):
        clf._wait_loaded(clf.N)


@pytest.mark.skipif(not gpu.is_gpu(gpu.default()), reason="the loader's multi-GPU path needs a GPU")
def test_stop_loading_ends_a_multi_gpu_load(images, monkeypatch):
    """The multi-GPU loader (packed store, a worker thread per GPU: here two on one GPU) stops too. Its workers ended
    on a stop while the producer waited in the queue's put (full when the GPU work is the bottleneck: slowed steps
    here), so the loader never ended: stop_loading timed out with the thread alive and _wait_loaded spun for ever."""
    import time
    from celeris import engine
    from celeris.engine import LoadStoppedError
    plain = engine._on_device

    def slow(*a, **k):
        for x in plain(*a, **k):
            time.sleep(0.2)
            yield x
    monkeypatch.setattr(engine, "_on_device", slow)
    d = gpu.default()
    p = Params(n_classes=4, diameter_a=160.0, max_res_a=25.0, seed=3, polarity=1, store_bits=8)
    logged = []
    clf = Classifier2D(_Source(images, 0.0), p, devices=[d, d], log=logged.append)
    t0 = time.time()
    while clf._n_loaded == 0 and time.time() - t0 < 60:
        time.sleep(0.05)
    assert any("2 GPUs load the images" in str(x) for x in logged), logged    # (the multi-GPU path: no test else)
    time.sleep(0.5)
    t0 = time.time()
    clf.stop_loading(timeout=10)
    assert not clf._loader.is_alive() and time.time() - t0 < 10
    assert clf._n_loaded < clf.N
    with pytest.raises(LoadStoppedError, match=r"^particle loading stopped after \d+ of 24000 particles$"):
        clf._wait_loaded(clf.N)


def test_exit_while_the_loader_runs_does_not_abort(tmp_path):
    """A script that makes a Classifier2D and ends before the load does exits cleanly: the loader (a daemon thread in
    torch calls) was ended by pthread_exit at the interpreter's finalisation, and the forced unwind through torch's
    GIL-release destructor aborted the process (exit 134, "terminate called without an active exception") on CUDA;
    engine._stop_loaders_at_exit stops and joins it first. The child says whether its load was still running when
    exit began (its own atexit handler runs before the engine's: registered later), so a pass is not one without a
    running load."""
    import os
    import subprocess
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    script = tmp_path / "exit_while_loading.py"
    script.write_text(
        "import atexit, sys\n"
        f"sys.path.insert(0, {here!r})\n"
        "import numpy as np\n"
        "from test_class2d_repro import _Source, BOX\n"
        "from celeris import gpu\n"
        "from celeris.engine import Classifier2D, Params\n"
        "x = np.random.default_rng(0).standard_normal((24000, BOX, BOX)).astype(np.float32)\n"
        "p = Params(n_classes=4, diameter_a=160.0, max_res_a=25.0, seed=3, polarity=1)\n"
        "clf = Classifier2D(_Source(x, 0.05), p, devices=[gpu.default()], log=lambda *a: None)\n"
        "atexit.register(lambda: print('loading at exit', clf._loader.is_alive() and clf._n_loaded < clf.N, flush=True))\n"
        "print('made', flush=True)\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(here), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300, env=env)
    assert "made" in r.stdout and "loading at exit True" in r.stdout, (r.stdout[-500:], r.stderr[-2000:])
    assert r.returncode == 0 and "terminate called" not in r.stderr, (r.returncode, r.stderr[-2000:])


def test_session_load_stops_the_previous_load(images, tmp_path):
    """Session.load replacing a dataset still loading stops the old Classifier2D's loader (it kept reading, holding
    the old object and its GPU store)."""
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(_Source(images, 0.05), diameter=160.0, max_res=25.0, gpus="0")
    first = s.clf
    assert first._loader.is_alive()
    s.load(_Source(images[:2000], 0.0), diameter=160.0, max_res=25.0, gpus="0")
    assert not first._loader.is_alive() and first._n_loaded < first.N
    s.clf._wait_loaded(s.clf.N)


# --- the multi-GPU loader's queue protocol (engine._queue_load), every ordering on the CPU with stub groups ---------

class _Gate:
    """Stub GPU groups: each worker's step waits on `release`; `started` counts the steps begun."""

    def __init__(self):
        import threading
        self.release, self.lock, self.done = threading.Event(), threading.Lock(), []
        self.cond = threading.Condition(self.lock)
        self.started = 0

    def step(self, it, fail=None):
        with self.cond:
            self.started += 1
            self.cond.notify_all()
        assert self.release.wait(10), "stub step never released"
        if fail is not None:
            raise fail
        with self.lock:
            self.done.append(it)

    def wait_started(self, k):
        with self.cond:
            assert self.cond.wait_for(lambda: self.started >= k, 10), f"{self.started} of {k} steps began"


class _MarkerQueue:
    """queue.Queue that releases the stub steps once the producer has put one end marker per worker: a fixed point in
    the producer's end phase (nothing else touches the queue while the steps wait), so every run takes the same path."""

    def __new__(cls, n, gate):
        import queue

        class Q(queue.Queue):
            def put(self, item, block=True, timeout=None):
                super().put(item, block, timeout)
                if item is None:
                    self.markers += 1
                    if self.markers >= n:
                        gate.release.set()
        q = Q(maxsize=n)
        q.markers = 0
        return q


class _Errs(list):
    """errs that tells the producer when a worker has failed."""

    def __init__(self):
        import threading
        super().__init__()
        self.failed = threading.Event()

    def append(self, e):
        super().append(e)
        self.failed.set()


def _run_protocol(items, bodies, stop, errs, qu):
    """engine._queue_load on a thread of its own; returns (ended, errors)."""
    import threading
    from celeris import engine
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("errs", engine._queue_load(items, bodies, stop, errs,
                                                                                    timeout=0.05, qu=qu)),
                          daemon=True)
    th.start()
    th.join(15)
    return not th.is_alive(), out.get("errs")


def _bodies(n, gate, fail=lambda i, it: None):
    def body(i):
        def run(take):
            while (it := take()) is not None:
                gate.step(it, fail(i, it))
        return run
    return [body(i) for i in range(n)]


def test_load_queue_stop_just_after_a_take_ends():
    """2 workers mid-step, one group in the queue, the stop set as the producer reads the next one: the load ends.
    The failure guarded against: the producer's end phase drops a marker it had put, one worker waits in get for ever
    and the producer in join."""
    import threading
    n, gate, stop = 2, _Gate(), threading.Event()

    def items():
        yield 0
        yield 1
        gate.wait_started(2)      # both workers inside a step
        yield 2                   # queue 1 of 2
        stop.set()                # the stop lands while the producer reads group 3
        yield 3
    ended, errs = _run_protocol(items(), _bodies(n, gate), stop, [], _MarkerQueue(n, gate))
    assert ended, "the loader hung after a stop"
    assert errs == [] and sorted(gate.done) == [0, 1]


def test_load_queue_one_of_three_failing_ends_with_the_error():
    """3 workers, one fails while the other two are mid-step with one group in the queue: the load ends with the
    error; the failure guarded against is a load that hangs for ever instead of reporting it."""
    n, gate, errs = 3, _Gate(), _Errs()
    import threading
    stop = threading.Event()
    boom = RuntimeError("boom on one GPU")
    holding, go = threading.Event(), threading.Event()

    def bodies():
        ok = _bodies(n, gate)

        def failing(take):
            take()
            holding.set()             # holds its group: no worker is free to take group 3
            assert go.wait(10)
            raise boom
        return [ok[0], ok[1], failing]

    def items():
        yield from (0, 1, 2)
        gate.wait_started(2)      # the other two inside their steps
        assert holding.wait(10)
        yield 3                   # put: queue 1 of 3
        go.set()                  # the error lands while the producer reads group 4
        assert errs.failed.wait(10)
        yield 4
    ended, out = _run_protocol(items(), bodies(), stop, errs, _MarkerQueue(n, gate))
    assert ended, "the loader hung after one GPU's error"
    assert out == [boom]
    assert len(gate.done) == 2


def test_load_queue_every_worker_failing_ends():
    import threading
    n, gate, errs, stop = 3, _Gate(), _Errs(), threading.Event()
    bodies = _bodies(n, gate, fail=lambda i, it: RuntimeError(f"gpu {i}"))

    def items():
        yield from (0, 1, 2)
        gate.wait_started(3)      # every worker inside its first step
        gate.release.set()        # then every one fails
        yield from range(3, 20)
    ended, out = _run_protocol(items(), bodies, stop, errs, None)
    assert ended and sorted(map(str, out)) == ["gpu 0", "gpu 1", "gpu 2"] and gate.done == []


def test_load_queue_stop_racing_the_last_group_ends():
    """The stop set after the last group was put, workers mid-step, the queue full: the end phase drops the rest
    and every worker gets its marker."""
    import threading
    n, gate, stop = 2, _Gate(), threading.Event()

    def items():
        yield from (0, 1)
        gate.wait_started(2)
        yield from (2, 3)         # queue full
        stop.set()                # set as the generator ends: the loop leaves normally, stopped
    ended, errs = _run_protocol(items(), _bodies(n, gate), stop, [], _MarkerQueue(n, gate))
    assert ended and errs == [] and sorted(gate.done) == [0, 1]


def test_load_queue_stop_inside_a_group_ends():
    """A worker's group raising _LoadStopped (the stop seen between GPU steps) ends only that group."""
    import threading
    from celeris import engine
    n, gate, stop = 2, _Gate(), threading.Event()
    gate.release.set()

    def fail(i, it):
        if it == 5:
            stop.set()
            return engine._LoadStopped()
    ended, errs = _run_protocol(iter(range(40)), _bodies(n, gate, fail), stop, [], None)
    assert ended and errs == [] and 5 not in gate.done and len(gate.done) < 40


def test_load_queue_normal_load_processes_every_group_once():
    import threading
    n, gate, stop = 3, _Gate(), threading.Event()
    gate.release.set()
    ended, errs = _run_protocol(iter(range(50)), _bodies(n, gate), stop, [], None)
    assert ended and errs == []
    assert sorted(gate.done) == list(range(50))


def test_a_load_ending_between_the_waits_checks_says_it_was_stopped():
    """The loader sets its error and ends between a wait's error check and its is_alive check: the wait raises the
    load's own LoadStoppedError, not the generic "particle loader stopped early"."""
    import types
    from celeris import engine
    Clf = engine.Classifier2D

    def stub():
        c = types.SimpleNamespace(N=10, Na=10, _n_loaded=0, _load_err=None, _pool_target=0, log=print,
                                  _row_loaded=torch.zeros(10, dtype=torch.bool), _load_lock=__import__("threading").Lock(),
                                  _loaded={}, active_mask=torch.ones(10, dtype=torch.bool),
                                  rng=torch.Generator().manual_seed(0))
        for name in ("_load_failure", "_ended_early", "_pool", "_raise_write_error"):
            setattr(c, name, getattr(Clf, name).__get__(c))

        def is_alive():          # the loader ends right after the wait's error check, its error set
            c._load_err = engine.LoadStoppedError("particle loading stopped after 0 of 10 particles")
            return False
        c._loader = types.SimpleNamespace(is_alive=is_alive)
        return c
    for call in (lambda c: Clf._wait_loaded(c, 5), lambda c: Clf._wait_rows(c, [1, 2]),
                 lambda c: Clf._sample(c, 5)):
        with pytest.raises(engine.LoadStoppedError, match="stopped after 0 of 10"):
            call(stub())


from celeris.session import Session as _RealSession


class _FakeSession:
    """Stands in for the new Session of a dashboard / MCP load: records the load, loads nothing."""

    def __init__(self, wd, log=None):
        self.wd, self.clf, self.loaded = wd, None, []

    def load(self, path, **kw):
        self.loaded.append(path)
        return dict(particles=0, source="fake")

    def unload(self, timeout=60.0):
        pass


def _loading_session(images, tmp_path):
    s = _RealSession(str(tmp_path / "old"), log=lambda *a: None)
    s.load(_Source(images, 0.05), diameter=160.0, max_res=25.0, gpus="0")
    assert s.clf._loader.is_alive()
    return s, s.clf


def test_mcp_load_particles_stops_the_previous_load(images, tmp_path, monkeypatch):
    """MCP's load_particles makes a new Session per load: the old one's loader is stopped (otherwise it keeps
    reading and keeps its store on the GPU)."""
    m = pytest.importorskip("celeris.mcp_server")
    old, clf = _loading_session(images, tmp_path)
    monkeypatch.setattr(m, "_session", old)
    monkeypatch.setattr(m, "Session", _FakeSession)
    stack = tmp_path / "next.mrcs"
    stack.write_bytes(b"")
    m.load_particles(str(stack), workdir=str(tmp_path / "new"))
    assert not clf._loader.is_alive() and clf._n_loaded < clf.N and old.clf is None
    assert m._session.loaded == [str(stack)]


def test_dashboard_load_stops_the_previous_load(images, tmp_path, monkeypatch):
    """The dashboard's /api/load makes a new Session per load: the old one's loader is stopped."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from celeris import webapp
    apps = []

    class App(webapp.App):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            apps.append(self)
    monkeypatch.setattr("celeris.webapp_settings.App", App)
    from celeris import session as session_mod
    monkeypatch.setattr(session_mod, "Session", _FakeSession)     # create() imports it from there
    c = TestClient(webapp.create(str(tmp_path / "web")))
    old, clf = _loading_session(images, tmp_path)
    st = apps[0]
    st.session = old
    stack = tmp_path / "next.mrcs"
    stack.write_bytes(b"")
    r = c.post("/api/load", json=dict(path=str(stack), workdir=str(tmp_path / "new")))
    assert r.status_code == 200, r.text
    t0 = time.time()
    while not st.job.get("done") and time.time() - t0 < 90:
        time.sleep(0.05)
    assert st.job.get("done") and st.job.get("error") is None, st.job
    assert not clf._loader.is_alive() and clf._n_loaded < clf.N and old.clf is None
    assert st.session.loaded == [str(stack)]


def test_a_device_threads_cannot_share_is_loaded_before_the_work(images, monkeypatch):
    """On a device two threads may not share (gpu.shared_by_threads False: MPS), the constructor returns only once every
    particle is loaded, so none of the caller's GPU work runs beside the loader's (a 1,000,000-particle Class2D on an M4
    Pro aborted in the loading window, 2 of 3 runs)."""
    monkeypatch.setattr(gpu, "shared_by_threads", lambda dev: False)
    logged = []
    p = Params(n_classes=4, diameter_a=160.0, max_res_a=25.0, seed=3, polarity=1)
    clf = Classifier2D(_Source(images, 0.03), p, devices=[gpu.default()], log=logged.append)
    assert clf._n_loaded == clf.N
    assert any("loaded before the work starts" in str(m) for m in logged)


def test_other_devices_start_while_loading(images):
    """Elsewhere the work starts while the loader still reads (the early start is kept)."""
    assert gpu.shared_by_threads(torch.device("cpu"))
    clf = _clf(images, 0.05)
    assert clf._n_loaded < clf.N
    clf.stop_loading(timeout=60)
