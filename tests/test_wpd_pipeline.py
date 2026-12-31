# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The movie pipeline's files (pipeline.py): movies with dots in their names keep one micrograph and one particle stack
each through Pick -> Extract (needs a CUDA GPU for picking; a few seconds), and a movie that cannot be decoded leaves
no shared-memory block behind (CPU). The Windows handoff of decoded movies (a mapping lives while a handle is open) is
imitated on Linux; native Windows is not run here.

    pytest -q tests/test_wpd_pipeline.py
"""
import os
import sys

import numpy as np
import pytest

from celeris import gpu, movie_worker
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project

APIX, DIAM = 2.0, 120.0


def _micrograph(rng, n=30, size=1024):
    yy, xx = np.mgrid[:size, :size]
    pos = []
    while len(pos) < n:
        p = rng.uniform(DIAM / APIX, size - DIAM / APIX, 2)
        if all(np.hypot(*(p - q)) > 1.3 * DIAM / APIX for q in pos):
            pos.append(p)
    img = np.zeros((size, size), np.float32)
    s = DIAM / APIX / 4
    for x, y in pos:
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + 1.5 * rng.standard_normal(img.shape).astype(np.float32)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_dotted_movie_names_keep_their_own_files(tmp_path):
    """grid1.0001.tif, grid1.0002.tif, ...: one stem "grid1" for all once, so every movie's micrograph and particle
    stack went to the same file (data/NNN/Micrographs/grid1.mrc, data/NNN/Particles/grid1.mrcs)."""
    rng = np.random.default_rng(0)
    names = ["grid1.0001.tif", "grid1.0002.tif", "grid1.0003.tif"]
    movies = []
    for n in names:
        f = tmp_path / "raw" / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    ctf = pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {})
    for mid in prj.movies()["id"]:
        img = _micrograph(rng)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, img, APIX, "float16")
        prj.add_micrograph(mc, mid, path, APIX, img.shape, ctf)
    pl.finish(prj, mc)
    # the region filter (on by default) calls these synthetic micrographs not ice: every pick goes, and the job says so
    rf = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none"))
    pl.run(prj, [rf])
    assert pl.region_drop_share(prj, prj.job(rf.id)) > pl.REGION_WARN_SHARE
    assert any("region filter removed" in w for w in prj.summary_of(prj.job(rf.id)).get("warnings", []))
    pj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    pl.run(prj, [pj, ex])
    assert pl.region_drop_share(prj, prj.job(pj.id)) is None and not prj.summary_of(prj.job(pj.id)).get("warnings")
    from celeris import micview                      # the page scales picks by the micrograph's size: every picker has it
    sh = micview.picks_of(prj, prj.job(pj.id), names[0][:-4]).get("shape")
    assert sh and sh[0] > 0 and sh[1] > 0, sh
    stems = [n[:-4] for n in names]
    assert sorted(os.listdir(os.path.join(mc.data_path, "Micrographs"))) == [s + ".mrc" for s in stems]
    # (a stack per movie in the job's particle_format: .mrcs, .npy or .i8z - new projects write int8-zstd, 421270eb)
    from celeris.particlestore import ext_for, job_format
    ext = ext_for(job_format(prj.job(ex.id)))
    assert sorted(f for f in os.listdir(os.path.join(prj.job(ex.id).data_path, "Particles"))
                  if f.endswith(ext)) == [s + ext for s in stems]
    df = prj.particles(ex)
    assert sorted(df["stem"].unique()) == stems and df.groupby("stem")["stack"].nunique().eq(1).all()
    assert df["stack"].nunique() == 3
    keys = prj.particle_keys(df)
    hit = prj.find(str(keys[-1]))                               # a key decodes back to its movie
    assert hit and hit["uid"] == int(df["uid"].iloc[-1]) and hit["extractions"][0]["stem"] == df["stem"].iloc[-1]


def test_undecodable_movie_leaves_no_shared_memory(tmp_path):
    """_decode_shm made the shared block, then the TIFF read failed (a truncated movie): the block was never unlinked
    and stayed in /dev/shm (a movie's size each) until the job's process ended."""
    tifffile = pytest.importorskip("tifffile")
    if not os.path.isdir("/dev/shm"):
        pytest.skip("no /dev/shm")
    a = np.random.default_rng(0).integers(0, 5, (6, 256, 256), dtype=np.uint8)
    good, bad = str(tmp_path / "m.tif"), str(tmp_path / "cut.tif")
    tifffile.imwrite(good, a)
    with open(good, "rb") as f:
        data = f.read()
    with open(bad, "wb") as f:
        f.write(data[:len(data) // 2])
    before = set(os.listdir("/dev/shm"))
    with pytest.raises((ValueError, OSError, EOFError)):
        pl._decode_shm(bad)
    assert not {f for f in set(os.listdir("/dev/shm")) - before if f.startswith("psm_")}


def test_truncated_movie_is_skipped_not_mis_weighted(tmp_path):
    """A partly downloaded TIFF reads as fewer frames (EMPIAR-10204: 1 and 43 of 49): it was motion-corrected with
    dose_total / its own frames (or as a one-frame micrograph). Now it is refused and the run skips it."""
    rng = np.random.default_rng(0)
    paths = []
    for n in ("a.tif", "b.tif"):
        f = tmp_path / "raw" / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        paths.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))
    ids = list(prj.movies()["id"])
    fr = rng.poisson(2.0, (6, 128, 128)).astype(np.uint8)
    pl._motion(prj, mc, prj.movie(ids[0]), frames=fr, ctf=False)
    assert prj.job(mc.id).params["movie_frames"] == 6
    with pytest.raises(ValueError, match="truncated"):
        pl._motion(prj, mc, prj.movie(ids[1]), frames=fr[:1], ctf=False)


def _corrupt_lzw_tiff(path, seed=0):
    """A 4-frame LZW TIFF whose second frame has a corrupt strip (a download damaged in transfer)."""
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("imagecodecs")
    a = np.random.default_rng(seed).poisson(1.0, (4, 256, 256)).astype(np.uint8)
    tifffile.imwrite(path, a, compression="lzw", rowsperstrip=64, photometric="minisblack")
    b = bytearray(open(path, "rb").read())
    with tifffile.TiffFile(path) as t:
        off, n = t.pages[1].dataoffsets[1], t.pages[1].databytecounts[1]
    b[off + 2:off + n - 2] = b"\xff" * (n - 4)
    open(path, "wb").write(bytes(b))
    return a


def test_corrupt_lzw_movie_is_an_error_the_parent_can_receive(tmp_path):
    """A corrupt LZW strip raises imagecodecs.ImcdError in the decoding worker; that class does not pickle back to the
    parent ('attribute lookup ImcdError on imagecodecs failed'), so the pool reported a PicklingError and a Live
    session's MotionCtf, Pick and Extract failed on one damaged movie of 200 (E2 panel). The worker
    raises an OSError the parent skips the movie on."""
    import pickle
    bad = str(tmp_path / "bad.tif")
    _corrupt_lzw_tiff(bad)
    with pytest.raises(OSError, match="ImcdError") as e:
        pl._decode_shm(bad)
    assert isinstance(pickle.loads(pickle.dumps(e.value)), OSError)
    assert pl._unreadable(MemoryError()) is None and pl._unreadable(KeyboardInterrupt()) is None
    assert pl._unreadable(ValueError("x")) is None                        # (picklable: the parent skips it as it is)
    for bug in (TypeError("x"), KeyError("x"), AttributeError("x"), IndexError("x"), RuntimeError("x")):
        assert pl._unreadable(bug) is None                                # (a bug in the reading code: not skipped)
    import tifffile

    def inside_tifffile():                               # an IndexError raised in the decoder's own code
        exec("[][0]", {"__name__": "tifffile.tifffile"})
    try:
        inside_tifffile()
    except IndexError as ie:
        assert isinstance(pl._unreadable(ie), OSError)
    cut = tifffile.TiffFileError("cut")                  # (a ValueError that pickles: the parent skips it as it is)
    assert isinstance(cut, ValueError) and pl._unreadable(cut) is None


def test_a_bug_in_the_movie_reader_still_fails_the_job(tmp_path, monkeypatch):
    """Only decoder errors and errors that cannot reach the parent become "unreadable" - a TypeError
    of the reading code propagates from the worker function and the run fails, instead of every movie being skipped."""
    tifffile = pytest.importorskip("tifffile")
    from celeris import movieio
    f = str(tmp_path / "m.tif")
    tifffile.imwrite(f, np.random.default_rng(0).integers(0, 5, (4, 64, 64), dtype=np.uint8))

    def broken(*a, **kw):
        raise TypeError("a bug in the reader")
    monkeypatch.setattr(movieio, "tiff_into", broken)
    with pytest.raises(TypeError, match="a bug in the reader"):
        pl._decode_shm(f)
    from concurrent.futures import Future
    paths = []
    for n in ("a", "b"):
        g = str(tmp_path / "raw" / f"{n}.tif")
        os.makedirs(os.path.dirname(g), exist_ok=True)
        tifffile.imwrite(g, np.random.default_rng(0).integers(0, 5, (4, 64, 64), dtype=np.uint8))
        paths.append(g)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))

    class Pool:                                          # a process pool in this process: the worker's exception kept
        def submit(self, fn, *a, **kw):
            fu = Future()
            try:
                fu.set_result(fn(*a, **kw))
            except BaseException as e:                   # noqa: BLE001
                fu.set_exception(e)
            return fu

        def shutdown(self, wait=True, cancel_futures=False):
            pass
    monkeypatch.setattr(pl, "_decode_pool", lambda n: Pool())
    done = []
    monkeypatch.setattr(pl, "process_movie_motion", lambda project, job, i, frames=None, **kw: done.append(i))
    with pytest.raises(RuntimeError, match="reading movies failed"):
        pl.run(prj, [mc], log=lambda *a: None, finish_jobs=False)
    assert not done


def test_every_movie_unreadable_fails_the_job(tmp_path, monkeypatch):
    """Damaged movies are skipped one by one, but a run whose movies are all undecodable fails
    (NoMoviesProcessed) instead of finishing with no micrograph."""
    pytest.importorskip("tifffile")
    paths = []
    for k in range(pl.NONE_READ_STOP):
        f = str(tmp_path / "raw" / f"m{k}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        _corrupt_lzw_tiff(f, seed=k)
        paths.append(f)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))
    done, lines = [], []
    monkeypatch.setattr(pl, "process_movie_motion", lambda project, job, i, frames=None, **kw: done.append(i))
    with pytest.raises(pl.NoMoviesProcessed):
        pl.run(prj, [mc], log=lambda *a: lines.append(" ".join(map(str, a))), finish_jobs=False)
    assert not done and sum("skipped" in x for x in lines) >= pl.NONE_READ_STOP, lines


def test_corrupt_movie_is_skipped_through_the_worker_processes(tmp_path, monkeypatch):
    """The same through the real movie-reading processes: the damaged movie is skipped, the others are processed."""
    tifffile = pytest.importorskip("tifffile")
    paths = []
    for n in ("a", "b", "c"):
        f = str(tmp_path / "raw" / f"{n}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        if n == "b":
            _corrupt_lzw_tiff(f)
        else:
            tifffile.imwrite(f, np.random.default_rng(1).poisson(1.0, (4, 256, 256)).astype(np.uint8),
                             compression="lzw", rowsperstrip=64, photometric="minisblack")
        paths.append(f)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))
    done, lines = [], []
    monkeypatch.setattr(pl, "process_movie_motion", lambda project, job, i, frames=None, **kw: done.append(i))
    pl.run(prj, [mc], log=lambda *a: lines.append(" ".join(map(str, a))), finish_jobs=False)
    stem = dict(zip(prj.movies()["id"], prj.movies()["stem"]))
    assert sorted(stem[i] for i in done) == ["a", "c"], lines
    assert any("skipped b" in x and "ImcdError" in x for x in lines), lines


def test_writer_queue_is_bounded():
    """The movie pipeline's I/O thread takes at most max_pending writes ahead of it (each holds its images): a fast
    extraction waits for the disk instead of holding every micrograph's particles in RAM (75 GB on a full-size
    re-centred extraction)."""
    import threading
    import time
    from celeris.pipeline import _Writer
    w = _Writer(max_pending=3)
    seen, lock = [], threading.Lock()

    def slow(i):
        time.sleep(0.02)
        with lock:
            seen.append(i)
    most = 0
    for i in range(20):
        w.submit(slow, i)
        most = max(most, sum(not f.done() for f in w.futs))
    w.shutdown(wait=True)
    w.check()
    assert most <= 3 and seen == list(range(20))


def test_a_reading_worker_that_dies_is_replaced(tmp_path, monkeypatch):
    """A movie-reading worker process that ended abruptly (on a cluster node: killed, or a bus error reading a
    network file) broke the process pool and failed the whole run ("reading movies failed"): now new workers read
    the movies again, and a movie that breaks them twice is skipped like an unreadable one."""
    tifffile = pytest.importorskip("tifffile")
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    paths = []
    for n in ("a", "b", "c", "d"):
        f = str(tmp_path / "raw" / f"{n}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tifffile.imwrite(f, np.random.default_rng(0).integers(0, 5, (4, 64, 64), dtype=np.uint8))
        paths.append(f)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))
    breaks = {"b.tif": 1, "c.tif": 2}                     # b breaks its pool once, c every time it is read

    class Pool:                                          # a process pool in this process, broken as asked
        broken = False

        def submit(self, fn, *a, **kw):
            if self.broken:
                raise BrokenProcessPool("a child process terminated abruptly")
            fu = Future()
            name = os.path.basename(a[0])
            if breaks.get(name, 0) > 0:
                breaks[name] -= 1
                self.broken = True
                fu.set_exception(BrokenProcessPool("a child process terminated abruptly"))
                return fu
            fu.set_result(fn(*a, **kw))
            return fu

        def shutdown(self, wait=True, cancel_futures=False):
            pass
    monkeypatch.setattr(pl, "_decode_pool", lambda n: Pool())
    done, lines = [], []
    monkeypatch.setattr(pl, "process_movie_motion", lambda project, job, i, frames=None, **kw: done.append(i))
    pl.run(prj, [mc], log=lambda *a: lines.append(" ".join(map(str, a))), finish_jobs=False)
    stem = dict(zip(prj.movies()["id"], prj.movies()["stem"]))
    assert sorted(stem[i] for i in done) == ["a", "b", "d"]
    assert any("worker process ended abruptly" in x for x in lines)
    assert any("skipped c" in x and "twice" in x for x in lines), lines


# ---------------------------------------------------------------------------------------------- Windows shared memory
# On Windows a named mapping is destroyed when its last handle closes (in any process); POSIX keeps it until unlink. _WinLike
# gives Linux Windows' rule: unlink does nothing, and the block goes when the handles open on it (counted across processes in
# files under a lock) fall to zero. The movie-reading workers get it from _win_like_worker; the test's own process by
# monkeypatch.
_WIN_DIR = [None]


def _win_lock():
    import contextlib
    import fcntl

    @contextlib.contextmanager
    def held():
        with open(os.path.join(_WIN_DIR[0], "lock"), "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    return held()


def _win_count(name, d):
    p = os.path.join(_WIN_DIR[0], name.lstrip("/"))
    n = int(open(p, encoding="utf-8").read()) if os.path.exists(p) else 0
    n += d
    with open(p, "w", encoding="utf-8") as f:
        f.write(str(n))
    return n


def _win_like_class():
    from multiprocessing import shared_memory

    class _WinLike(shared_memory.SharedMemory):
        def __init__(self, name=None, create=False, size=0):
            with _win_lock():
                super().__init__(name=name, create=create, size=size)
                self._handle_open = True
                _win_count(self.name, +1)

        def close(self):
            if not getattr(self, "_handle_open", False):
                return
            with _win_lock():
                super().close()             # (a BufferError leaves the handle open, as on Windows)
                self._handle_open = False
                if _win_count(self.name, -1) == 0:
                    try:
                        super().unlink()    # (POSIX unlink: the block goes)
                    except FileNotFoundError:
                        pass

        def unlink(self):                   # (Windows: nothing)
            pass
    return _WinLike


def _win_like_worker(d):
    """A movie-reading worker on Windows' rules; its handles close when it ends, as Windows closes a process's handles."""
    from multiprocessing import shared_memory, util
    _WIN_DIR[0] = d
    shared_memory.SharedMemory = _win_like_class()
    movie_worker._WIN_HANDLES = True
    sys.platform = "win32"          # (code that asks sys.platform at each decode takes its Windows branch here)

    def end():
        for shm, _ in list(getattr(movie_worker, "_WORKER_SHM", None) or []):
            shm.close()
        old = getattr(movie_worker, "_WORKER_SHM", None)          # (the code before kept one handle, not a list)
        if old is not None and not isinstance(old, list):
            old.close()
    util.Finalize(None, end, exitpriority=10)


def _win_like_here(monkeypatch, d):
    from multiprocessing import shared_memory
    _WIN_DIR[0] = d
    monkeypatch.setattr(shared_memory, "SharedMemory", _win_like_class())
    monkeypatch.setattr(movie_worker, "_WIN_HANDLES", True)


def _open(name, shape, dt):
    """The parent's open (_open_decoded; before it the reader opened the block inline, which this repeats)."""
    if hasattr(pl, "_open_decoded"):
        return pl._open_decoded(name, shape, dt)
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    return shm, np.ndarray(shape, np.dtype(dt), buffer=shm.buf)


def _tifs(tmp_path, n):
    tifffile = pytest.importorskip("tifffile")
    out = []
    for k in range(n):
        f = str(tmp_path / "raw" / f"m{k}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tifffile.imwrite(f, np.full((3, 32, 48), k + 1, np.uint8))
        out.append(f)
    return out


@pytest.mark.parametrize("workers", [1, 2])
def test_windows_blocks_live_until_the_parent_has_opened_them(tmp_path, monkeypatch, workers):
    """U06: on Windows a worker kept one handle and closed it when it finished its next decode; the reader keeps two movies
    decoding ahead, so with the parent late (the GPU loop busy) a worker finished movie 2 before the parent opened movie 1,
    whose mapping then went with its only handle. Now each handle stays until the parent acknowledges it, and acknowledged
    ones are closed (the memory is given back) at the worker's next decode or its end."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    if not hasattr(os, "fork"):
        pytest.skip("POSIX shared memory needed to imitate Windows")
    d = str(tmp_path / "win")
    os.makedirs(d)
    paths = _tifs(tmp_path, 2 * workers + 1)
    pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_win_like_worker, initargs=(d,))
    _win_like_here(monkeypatch, d)
    try:
        futs = [pool.submit(pl._decode_shm, p) for p in paths[:2 * workers]]
        res = [f.result(timeout=120) for f in futs]      # every worker has finished its next movie: the parent is late
        opened = []
        for k, (name, shape, dt) in enumerate(res):
            shm, a = _open(name, shape, dt)               # (FileNotFoundError before: the block had gone)
            assert a.shape == (3, 32, 48) and int(a[0, 0, 0]) == k + 1 and int(a[-1, -1, -1]) == k + 1
            opened.append((shm, a))
        while opened:                                      # the GPU loop's _release when it is done with a movie
            shm, a = opened.pop()
            del a
            pl._release(shm)
        if workers == 1:                                   # its next decode closes the acknowledged handles: memory back
            name, shape, dt = pool.submit(pl._decode_shm, paths[-1]).result(timeout=120)
            for old, _, _ in res:
                with pytest.raises(FileNotFoundError):
                    _open(old, shape, dt)
            shm, a = _open(name, shape, dt)
            del a
            pl._release(shm)
            res.append((name, shape, dt))
    finally:
        pool.shutdown(wait=True)
    for name, _, _ in res:                                 # nothing left once the workers have ended
        assert not os.path.exists(os.path.join("/dev/shm", name.lstrip("/")))


@pytest.mark.skipif(sys.platform == "win32", reason="on Windows a worker keeps a handle (test_windows_* here)")
def test_linux_workers_keep_no_handle(tmp_path):
    """Off Windows the worker closes its handle at once (the block lives until the parent unlinks it) and keeps no list."""
    paths = _tifs(tmp_path, 2)
    res = [pl._decode_shm(p) for p in paths]
    assert not movie_worker._WIN_HANDLES and movie_worker._WORKER_SHM == []
    for k, (name, shape, dt) in enumerate(res):
        shm, a = pl._open_decoded(name, shape, dt)
        assert int(a[0, 0, 0]) == k + 1 and shm.size == a.nbytes      # (no ack byte off Windows)
        del a
        pl._release(shm)


def test_a_block_that_cannot_be_opened_costs_one_movie_not_the_run(tmp_path, monkeypatch):
    """A decoded block that is gone when the parent opens it (the Windows race, or any other loss) failed the whole reader
    ("reading movies failed"). Now that movie is read once more; if its block is gone again it is skipped as unreadable
    (and noted in the job's `unreadable`), and the other movies go on."""
    from concurrent.futures import Future
    paths = _tifs(tmp_path, 4)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))

    class Pool:                                          # in this process
        def submit(self, fn, *a, **kw):
            fu = Future()
            fu.set_result(fn(*a, **kw))
            return fu

        def shutdown(self, wait=True, cancel_futures=False):
            pass
    monkeypatch.setattr(pl, "_decode_pool", lambda n: Pool())
    gone = {"m1.tif": 1, "m2.tif": 99}                   # m1's block is lost once, m2's every time
    by_name = {}
    real = pl._decode_shm

    def decode(path, **kw):
        r = real(path, **kw)
        by_name[r[0]] = os.path.basename(path)
        return r
    monkeypatch.setattr(pl, "_decode_shm", decode)
    real_open = pl._open_decoded

    def lossy(name, shape, dt):
        f = by_name[name]
        if gone.get(f, 0) > 0:
            gone[f] -= 1
            pl._release_name(name)
            raise FileNotFoundError(2, "The system cannot find the file specified", name)
        return real_open(name, shape, dt)
    monkeypatch.setattr(pl, "_open_decoded", lossy)
    done, lines = [], []
    monkeypatch.setattr(pl, "process_movie_motion", lambda project, job, i, frames=None, **kw: done.append(int(frames[0, 0, 0])))
    pl.run(prj, [mc], log=lambda *a: lines.append(" ".join(map(str, a))), finish_jobs=False)
    assert sorted(done) == [1, 2, 4]                      # m0, m1 (read again), m3
    assert any("reading it again" in x for x in lines), lines
    assert any("skipped m2" in x and "gone before" in x for x in lines), lines
    assert prj.job(mc.id).params["unreadable"] == {"m2": 1}
    left = [f for f in os.listdir("/dev/shm") if f in {n.lstrip("/") for n in by_name}] if os.path.isdir("/dev/shm") else []
    assert not left


def test_per_job_counters_are_per_project(tmp_path):
    """The movie pipeline's process-wide counters (even / odd halves kept, live figures drawn, gains reported) were
    keyed by job number alone: a second project in the same process with a MotionCtf of the same number inherited the
    first one's counts and kept no halves, drew no figures, wrote no gain report. They are keyed by the job's folder."""
    from celeris import pipeline_movie as pm
    from celeris.project import Project
    jobs = []
    for k in range(2):
        prj = Project(str(tmp_path / f"p{k}"))
        jobs.append(prj.new_job("MotionCtf", {}))
    assert jobs[0].id == jobs[1].id
    assert [pm._keep_halves(j, 1) for j in jobs] == [True, True]
    assert [pm._keep_halves(j, 1) for j in jobs] == [False, False]
    assert [pm._live_figure(j, 1) for j in jobs] == [True, True]


def test_region_and_membrane_files_written_atomically(tmp_path, monkeypatch):
    """Pick / DeepPick wrote their Regions / Membranes .npz straight to the final name: a process killed while writing
    left a truncated file that the page and membranepick then failed on. They go through save_regions (a temporary
    name, then os.replace): an interrupted write leaves the previous file whole."""
    from celeris import pipeline_movie as pm
    p = str(tmp_path / "Regions" / "m.npz")
    os.makedirs(os.path.dirname(p))
    pm.save_regions(p, dict(a=np.arange(3)))

    def broken(path, **kw):
        with open(path if str(path).endswith(".npz") else f"{path}.npz", "wb") as f:
            f.write(b"PK\x03\x04 cut short")
        raise OSError("killed")
    monkeypatch.setattr(pm.np, "savez_compressed", broken)
    with pytest.raises(OSError):
        pm.save_regions(p, dict(a=np.arange(5)))
    monkeypatch.undo()
    assert np.load(p)["a"].tolist() == [0, 1, 2]
    import inspect
    from celeris import deeppick
    for mod in (pm, deeppick):                    # every per-micrograph .npz of these goes through it
        assert "np.savez_compressed(job.per_movie" not in inspect.getsource(mod)


def test_one_named_gpu_runs_the_chain_there(tmp_path, monkeypatch):
    """gpus "1" (one GPU, not the first) run inline (api inline, MCP, Session): job_devices gave ["cuda:1"], but with
    one device the worker made no device current and every stage ran on gpu.default() - GPU 0. The single worker now
    runs inside gpu.use(devs[0])."""
    import contextlib
    from celeris import gpu, movie_worker
    rng = np.random.default_rng(0)
    f = tmp_path / "raw" / "m.tif"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(rng.bytes(4096))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    for mid in prj.movies()["id"]:
        img = _micrograph(rng)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, img, APIX, "float16")
        prj.add_micrograph(mc, mid, path, APIX, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    pj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    used, picked = [], []
    real_use = gpu.use

    @contextlib.contextmanager
    def use(dev):
        used.append(str(dev))
        with real_use(gpu.default()):
            yield
    monkeypatch.setattr(gpu, "use", use)
    monkeypatch.setattr(gpu, "job_devices", lambda spec: ["cuda:1"])
    real_pick = pl.process_movie_pick
    monkeypatch.setattr(pl, "process_movie_pick", lambda *a, **k: (picked.append(list(used)), real_pick(*a, **k))[1])
    pl.run(prj, [pj], log=lambda *a: None)
    assert picked and all("cuda:1" in u for u in picked), (used, picked)


def test_gain_estimate_runs_on_the_chains_gpu(tmp_path, monkeypatch):
    """MotionCtf inline with gpus "1" and gain estimation: the estimate (gainest.ensure: gpu.default()) ran before the
    chain's device was made current - on GPU 0, or on the CPU when GPU 0 was full. It runs inside gpu.use(devs[0])."""
    import contextlib
    from celeris import gainest as ge
    from celeris import gpu, movie_worker
    rng = np.random.default_rng(0)
    f = tmp_path / "raw" / "m.tif"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(rng.bytes(4096))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none", gain=ge.ESTIMATE))
    used, seen = [], []
    real_use = gpu.use

    @contextlib.contextmanager
    def use(dev):
        used.append(str(dev))
        try:
            with real_use(gpu.default()):
                yield
        finally:
            used.pop()
    monkeypatch.setattr(gpu, "use", use)
    monkeypatch.setattr(gpu, "job_devices", lambda spec: ["cuda:1"])

    class Stop(Exception):
        pass

    def ensure(project, job, log=print):
        seen.append(list(used))
        raise Stop
    monkeypatch.setattr(ge, "ensure", ensure)
    with pytest.raises(Stop):
        pl.run(prj, [prj.job(mc.id)], log=lambda *a: None)
    assert seen == [["cuda:1"]], seen


def test_atomic_region_write_with_a_long_file_name(tmp_path):
    """save_regions' temporary name was the destination's plus a pid / thread suffix: a micrograph name near the file
    system's 255-byte limit fit on disk but its temporary name did not (ENAMETOOLONG). The temporary name is short and
    independent of the destination's."""
    from celeris.pipeline_movie import save_regions
    p = tmp_path / ("m" * 246 + ".npz")
    save_regions(str(p), dict(a=np.arange(3)))
    assert np.array_equal(np.load(str(p))["a"], np.arange(3))
    assert sorted(os.listdir(tmp_path)) == [p.name]
def test_writer_check_never_drops_a_write_that_ends_while_it_looks():
    """_Writer.check asked each future done() twice - once for the failed ones, once for the ones to keep: a write
    ending between the two passes was in neither list, and its error (a full disk) was lost. Each future is asked
    once."""
    from concurrent.futures import Future
    from celeris.pipeline_movie import _Writer

    class Flips(Future):                             # not done at the first look, done (failed) from then on
        def __init__(self):
            super().__init__()
            self.looks = 0

        def done(self):
            self.looks += 1
            if self.looks == 2 and not super().done():
                self.set_exception(OSError("disk full"))
            return super().done()
    w = _Writer()
    try:
        w.futs = [Flips()]
        try:
            w.check()
        except RuntimeError as e:
            assert isinstance(e.__cause__, OSError)
            return
        assert w.futs, "the failed write was dropped without its error"
        with pytest.raises(RuntimeError):
            w.check()
    finally:
        w.shutdown()
