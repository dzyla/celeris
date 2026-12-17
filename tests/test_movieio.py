# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movie files read one at a time on a spinning disk (movieio.py): the file read whole by one reader thread per disk,
the bytes decoded from memory by the same tifffile / mrcfile / EER code - the frames are the same bit for bit as when
each decoder reads its own file (TIFF of several layouts, MRC, EER); the disk's kind found through partitions and
LVM / md slaves (a fake sysfs); CELERIS_MOVIE_READ overrides the choice; the raw blocks in shared memory are freed;
a MotionCtf chain and Polish's movie reader give the same results either way. CPU, ~15 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_movieio.py
"""
from pathlib import Path
import io
import os
import threading

import numpy as np
import pytest

from celeris import movieio
from celeris import pipeline as pl
from celeris import preprocess as pp

tifffile = pytest.importorskip("tifffile")


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    """A CELERIS_MOVIE_READ of the shell running the tests overrides nothing here (tests set it themselves)."""
    monkeypatch.delenv("CELERIS_MOVIE_READ", raising=False)


@pytest.fixture
def sequential(monkeypatch):
    monkeypatch.setenv("CELERIS_MOVIE_READ", "sequential")


@pytest.fixture
def parallel(monkeypatch):
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")


def _tiffs(root, rng):
    """TIFF movies of the layouts tifffile reads differently: deflate strips (few and one row each), deflate tiles,
    uncompressed, uint16, one frame; LZW (EPU's movies) where imagecodecs can write it."""
    os.makedirs(root, exist_ok=True)
    a8 = rng.poisson(1.5, (5, 192, 160)).astype(np.uint8)
    kinds = [("zlib_few", a8, dict(compression="zlib", rowsperstrip=96)),
             ("zlib_many", a8, dict(compression="zlib", rowsperstrip=1)),
             ("zlib_tiles", a8, dict(compression="zlib", tile=(64, 64))),
             ("plain", a8, {}),
             ("u16", rng.poisson(40, (3, 96, 128)).astype(np.uint16), dict(compression="zlib")),
             ("single", a8[0], {})]
    try:
        import imagecodecs  # noqa: F401
        kinds.append(("lzw", a8, dict(compression="lzw", rowsperstrip=16)))
    except ImportError:
        pass
    out = []
    for name, data, kw in kinds:
        p = os.path.join(root, f"{name}.tif")
        tifffile.imwrite(p, data, photometric="minisblack", **kw)
        out.append(p)
    return out


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def _same_counts(a, b):
    """b holds a's frames: in a's dtype, or as uint8 when a's integer counts all fit 0 - 255 (movieio.tiff_into, a
    decoded movie the reader holds)."""
    small = a.dtype.kind in "ui" and a.size and 0 <= a.min() and a.max() <= 255
    return (a.dtype == b.dtype or (small and b.dtype == np.uint8)) and a.shape == b.shape and np.array_equal(a, b)


# ------------------------------------------------------------------------------------------------ reading and decoding
def test_memfile_reads_like_a_file(tmp_path):
    data = bytes(range(256)) * 40
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    with open(p, "rb") as f, movieio.MemFile(bytearray(data), str(p)) as m:
        for off, n in ((0, 10), (100, 0), (5000, 9999), (len(data) - 3, 10), (len(data) + 5, 4)):
            f.seek(off)
            m.seek(off)
            assert m.read(n) == f.read(n) and m.tell() == f.tell()
        m.seek(-7, io.SEEK_END)
        assert m.read() == data[-7:]
        m.seek(10)
        m.seek(5, io.SEEK_CUR)
        buf = bytearray(20)
        assert m.readinto(buf) == 20 and bytes(buf) == data[15:35]
        assert m.name == str(p) and m.seekable() and m.readable()
        with pytest.raises(OSError):
            m.fileno()                            # (tifffile: not a file it could memory-map)


@pytest.mark.parametrize("chunk", [1000, movieio.CHUNK])
def test_read_into_reads_the_whole_file(tmp_path, chunk):
    data = np.random.default_rng(1).integers(0, 255, 123_457, dtype=np.uint8).tobytes()
    p = str(tmp_path / "f.bin")
    with open(p, "wb") as f:
        f.write(data)
    assert bytes(movieio.read_bytes(p, chunk=chunk)) == data
    assert bytes(movieio.read_bytes(p, chunk=chunk, direct=True)) == data      # (O_DIRECT, or buffered where refused)
    assert bytes(movieio.fetch(p)) == data
    small = bytearray(1000)
    with pytest.raises(OSError, match="larger than"):
        movieio.read_into(p, small, chunk=chunk, direct=False)


def test_decoded_from_memory_is_the_file_tiff(tmp_path, parallel):
    for p in _tiffs(str(tmp_path), np.random.default_rng(2)):
        a = pp.read_movie(p)
        with tifffile.TiffFile(p) as tf:
            ref = tf.series[0].asarray()
        b = movieio.decode(p, movieio.read_bytes(p))
        assert _same(ref, b) and _same(a, b), p
        got = {}

        def alloc(shape, dt):
            got["a"] = np.full(shape, 255, dt)
            return got["a"]
        c = movieio.decode(p, movieio.read_bytes(p), alloc=alloc)
        assert c is got["a"] and _same_counts(ref, c), p


def test_decoded_from_memory_is_the_file_mrc(tmp_path):
    mrcfile = pytest.importorskip("mrcfile")
    rng = np.random.default_rng(3)
    for name, a in (("f32.mrc", rng.random((4, 64, 80)).astype(np.float32)),
                    ("i8.mrcs", rng.integers(0, 9, (6, 50, 70)).astype(np.int8)),
                    ("u16.mrc", rng.integers(0, 900, (3, 32, 48)).astype(np.uint16))):
        p = str(tmp_path / name)
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(a)
        with mrcfile.open(p, permissive=True) as m:
            ref = np.asarray(m.data).copy()
        assert _same(ref, pp.read_movie(p, movie_read="parallel"))
        data = movieio.read_bytes(p)
        assert _same(ref, movieio.decode(p, data))
        target = np.empty_like(ref)
        assert movieio.decode(p, data, alloc=lambda *_: target) is target
        assert _same(ref, target)


def test_decoded_from_memory_is_the_file_eer(tmp_path, parallel):
    pytest.importorskip("imagecodecs")
    from test_wpc_eer import _events, write_eer
    shape = (64, 48)
    p = str(tmp_path / "m.eer")
    write_eer(p, _events(np.random.default_rng(4), 30, shape, 0.05), shape)
    for g, up in ((12, 1), (10, 2)):
        a = pp.read_movie(p, eer_grouping=g, eer_upsampling=up)
        assert _same(a, movieio.decode(p, movieio.read_bytes(p), g, up)), (g, up)


def test_read_movie_sequential_is_parallel(tmp_path, monkeypatch):
    paths = _tiffs(str(tmp_path), np.random.default_rng(5))
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    want = [pp.read_movie(p) for p in paths]
    fetched = []
    real = movieio.fetch
    monkeypatch.setattr(movieio, "fetch", lambda p: (fetched.append(p), real(p))[1])
    monkeypatch.setenv("CELERIS_MOVIE_READ", "sequential")
    seen = []
    real_drop = pp.drop_cache
    monkeypatch.setattr(pp, "drop_cache", lambda p: (seen.append(p), real_drop(p)))
    for p, a in zip(paths, want):
        assert _same(a, pp.read_movie(p)), p
    assert fetched == paths and seen == paths     # read by the disk's reader; its pages dropped as before
    gz = str(tmp_path / "x.mrc.gz")               # a format read from its file (not from memory): as before
    assert not movieio.sequential(gz) and movieio.sequential(paths[0])


def test_threads_take_turns_on_the_disk(tmp_path, sequential, monkeypatch):
    """Several threads reading movies of one disk (gainest's readers): one file read at a time, every movie right."""
    paths = _tiffs(str(tmp_path), np.random.default_rng(6))
    want = {p: tifffile.imread(p) for p in paths}
    busy, most = [0], [0]
    lk = threading.Lock()
    real = movieio.read_bytes

    def counted(p, *a, **k):
        with lk:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        try:
            return real(p, *a, **k)
        finally:
            with lk:
                busy[0] -= 1
    monkeypatch.setattr(movieio, "read_bytes", counted)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        got = dict(zip(paths * 3, ex.map(pp.read_movie, paths * 3)))
    assert most[0] == 1
    for p in paths:
        assert _same(want[p], got[p])


# ------------------------------------------------------------------------------------------------ which disks
def _fake_sysfs(root):
    """sda (rotational, partition sda1), nvme0n1 (not), md0 over sda1 + nvme0n1, dm-0 (LVM) over md0, dm-1 over nvme."""
    b = os.path.join(root, "block")

    def disk(name, rot):
        os.makedirs(os.path.join(b, name, "queue"))
        with open(os.path.join(b, name, "queue", "rotational"), "w", encoding="utf-8") as f:
            f.write(f"{rot}\n")
    disk("sda", 1)
    disk("nvme0n1", 0)
    os.makedirs(os.path.join(b, "sda", "sda1"))
    open(os.path.join(b, "sda", "sda1", "partition"), "w", encoding="utf-8").close()
    for name, slaves in (("md0", ("sda/sda1", "nvme0n1")), ("dm-0", ("md0",)), ("dm-1", ("nvme0n1",))):
        disk(name, 0)
        os.makedirs(os.path.join(b, name, "slaves"))
        for s in slaves:
            os.symlink(os.path.join(b, s), os.path.join(b, name, "slaves", os.path.basename(s)))
    return b


def test_disks_follow_partitions_and_slaves(tmp_path):
    b = _fake_sysfs(str(tmp_path))
    name = lambda ds: sorted(os.path.basename(d) for d in ds)       # noqa: E731
    assert name(movieio._disks(os.path.join(b, "sda", "sda1"))) == ["sda"]
    assert name(movieio._disks(os.path.join(b, "md0"))) == ["nvme0n1", "sda"]
    assert name(movieio._disks(os.path.join(b, "dm-0"))) == ["nvme0n1", "sda"]
    assert name(movieio._disks(os.path.join(b, "dm-1"))) == ["nvme0n1"]


def test_mode_auto_and_overrides(tmp_path, monkeypatch):
    p = str(tmp_path / "m.tif")
    open(p, "wb").close()
    monkeypatch.delenv("CELERIS_MOVIE_READ", raising=False)
    for kind, want in (("rotational", "sequential"), ("ssd", "parallel"), ("network", "parallel"),
                       ("unknown", "parallel")):
        monkeypatch.setattr(movieio, "disk_kind", lambda path, k=kind: k)
        assert movieio.mode(p) == want, kind
        assert movieio.mode(p, "parallel") == "parallel" and movieio.mode(p, "sequential") == "sequential"
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    assert movieio.mode(p) == "parallel" and movieio.mode(p, "sequential") == "parallel"
    monkeypatch.setenv("CELERIS_MOVIE_READ", "sequential")
    monkeypatch.setattr(movieio, "disk_kind", lambda path: "ssd")
    assert movieio.mode(p) == "sequential"
    assert movieio.disk_kind(p) in ("ssd",)
    monkeypatch.undo()
    assert movieio.disk_kind(p) in movieio.KINDS                   # this machine's real answer
    assert movieio.disk_kind(str(tmp_path / "missing.tif")) == "unknown"


def test_network_file_systems_are_parallel(monkeypatch, tmp_path):
    p = str(tmp_path / "m.tif")
    open(p, "wb").close()
    movieio._kind_cache.clear()
    for fs in ("nfs4", "cifs", "fuse.sshfs", "9p", "lustre", "beegfs"):
        monkeypatch.setattr(movieio, "mount_of", lambda path, t=fs: ("/data", t, "server:/data"))
        movieio._kind_cache.clear()
        assert movieio.disk_kind(p) == "network", fs
        assert movieio.mode(p) == "parallel"
    movieio._kind_cache.clear()


def test_stacked_mounts_take_the_top_one(monkeypatch, tmp_path):
    """autofs under its NFS mount on one mount point: the NFS one (mounted last) holds the files."""
    lines = "systemd-1 /mnt/data autofs rw 0 0\nserver:/data /mnt/data nfs rw 0 0\n/dev/sda1 / ext4 rw 0 0\n"
    real_open = open

    def fake_open(f, *a, **k):
        return io.StringIO(lines) if f == "/proc/self/mounts" else real_open(f, *a, **k)
    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(os.path, "realpath", lambda p: p)
    assert movieio.mount_of("/mnt/data/movies/a.tif")[1] == "nfs"
    assert movieio.mount_of("/home/x")[1] == "ext4"


# ------------------------------------------------------------------------------------------------ decoding processes
def test_fetching_decodes_in_workers_and_frees_the_bytes(tmp_path, monkeypatch):
    paths = _tiffs(str(tmp_path), np.random.default_rng(7))
    want = [tifffile.imread(p) for p in paths]
    made, freed = [], []
    real_read, real_free = movieio.read_shared, movieio.free
    monkeypatch.setattr(movieio, "read_shared", lambda p: (lambda r: (made.append(r[0].name), r)[1])(real_read(p)))
    monkeypatch.setattr(movieio, "free", lambda shm: (freed.append(shm.name), real_free(shm)))
    pool = pl._decode_pool(2)
    try:
        f = movieio.Fetching(pool, pl._decode_shm, setting="sequential")
        futs = [f.submit(p) for p in paths]
        for p, fu, a in zip(paths, futs, want):
            name, shape, dt = fu.result(timeout=60)
            shm, b = pl._open_decoded(name, shape, dt)
            assert _same_counts(a, b), p
            del b
            pl._release(shm)
        bad = str(tmp_path / "bad.tif")
        with open(bad, "wb") as fh:
            fh.write(b"II*\x00" + b"\x00" * 50)    # a broken TIFF: the decoder's error, the bytes freed
        with pytest.raises(Exception):
            f.submit(bad).result(timeout=60)
        with pytest.raises(OSError):
            f.submit(str(tmp_path / "missing.tif")).result(timeout=60)
        assert sorted(made) == sorted(freed) and len(made) == len(paths) + 1
        f.close()                                  # closed: a movie asked for later is not read
        late = f.submit(paths[0])
        with pytest.raises(BaseException):
            late.result(timeout=60)
        assert len(made) == len(freed)
        p = movieio.Fetching(pool, pl._decode_shm, setting="parallel")   # each worker reads its own file
        name, shape, dt = p.submit(paths[0]).result(timeout=60)
        assert len(made) == len(paths) + 1
        shm, b = pl._open_decoded(name, shape, dt)
        assert _same_counts(want[0], b)
        del b
        pl._release(shm)
    finally:
        pool.shutdown()
    leftovers = [n for n in made if os.path.exists(f"/dev/shm/{n.lstrip('/')}")]
    assert not leftovers


def test_files_read_ahead_are_read_once_in_order_and_freed(tmp_path, monkeypatch):
    """Fetching.read_ahead: the disk reads the next files while the decoders are busy - each file read once, in the
    order asked, within the byte budget; a movie asked for later is decoded from those bytes (the same frames); the
    files read ahead and never asked for are freed by close()."""
    paths = _tiffs(str(tmp_path), np.random.default_rng(11))
    want = {p: tifffile.imread(p) for p in paths}
    made, freed, order = [], [], []
    real_read, real_free = movieio.read_shared, movieio.free
    monkeypatch.setattr(movieio, "read_shared",
                        lambda p: (lambda r: (made.append(r[0].name), order.append(p), r)[2])(real_read(p)))
    monkeypatch.setattr(movieio, "free", lambda shm: (freed.append(shm.name), real_free(shm)))
    pool = pl._decode_pool(2)
    try:
        f = movieio.Fetching(pool, pl._decode_shm, setting="sequential")
        size = [movieio.file_size(p) for p in paths]
        budget = size[1] + size[2] + size[3]           # three files fit, the fourth does not
        assert f.read_ahead(paths[1:], budget) == 3
        assert f.read_ahead(paths[1:], budget) == 0    # (asked again: nothing read twice, nothing beyond the budget)
        for p in paths[:3]:
            name, shape, dt = f.submit(p).result(timeout=60)
            shm, b = pl._open_decoded(name, shape, dt)
            assert _same_counts(want[p], b), p
            del b
            pl._release(shm)
        room, fit = budget - size[3], 0                # two claimed: their room for the next files, in order
        for k in range(4, len(paths)):
            if size[k] > room:
                break
            room, fit = room - size[k], fit + 1
        assert fit >= 1 and f.read_ahead(paths[3:], budget) == fit
        f.close()
        f2 = movieio.Fetching(pool, pl._decode_shm, setting="parallel")
        assert f2.read_ahead(paths, 1e12) == 0         # parallel mode: each worker reads its own file
    finally:
        pool.shutdown()
    import time
    for _ in range(100):                               # (a read still running at close is freed when it ends)
        if len(freed) == len(made):
            break
        time.sleep(0.05)
    assert order[:3] == paths[1:4] and paths[0] in order and len(order) == len(set(order))
    assert sorted(made) == sorted(freed)
    assert not [n for n in made if os.path.exists(f"/dev/shm/{n.lstrip('/')}")]


def test_fetching_decodes_in_the_pool_it_was_asked_of(tmp_path, monkeypatch):
    """A read still waiting for the disk when its owner replaced a broken pool ends with that pool (an error) and is
    never decoded in the new one: decoded there, a movie that ends its workers broke the new pool as well and the loss
    was counted for the next movie read (pipeline._run: a good movie skipped as "ended its worker twice", 1 in 6 runs
    of tests/test_wpd_pipeline.py::test_a_reading_worker_that_dies_is_replaced on a busy machine)."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    paths = _tiffs(str(tmp_path), np.random.default_rng(3))
    go = threading.Event()
    real_read = movieio.read_shared
    monkeypatch.setattr(movieio, "read_shared", lambda p: (go.wait(30), real_read(p))[1])

    class Pool:
        def __init__(self, broken):
            self.broken, self.asked = broken, []

        def submit(self, fn, *a, **kw):
            self.asked.append(os.path.basename(a[0]))
            if self.broken:
                raise BrokenProcessPool("a child process terminated abruptly")
            fu = Future()
            fu.set_result(fn(*a, **kw))
            return fu
    pools = [Pool(True)]
    f = movieio.Fetching(lambda: pools[-1], pl._decode_shm, setting="sequential")
    late = f.submit(paths[0])                      # waits for the disk
    pools.append(Pool(False))                      # the owner renews the pool meanwhile
    go.set()
    with pytest.raises(BrokenProcessPool):
        late.result(timeout=60)
    assert pools[0].asked == [os.path.basename(paths[0])] and pools[1].asked == []
    name, shape, dt = f.submit(paths[1]).result(timeout=60)    # asked after the renewal: the new pool
    assert pools[1].asked == [os.path.basename(paths[1])]
    pl._release_name(name)


def test_motion_chain_sequential_matches_parallel(tmp_path, monkeypatch):
    """MotionCtf -> Pick -> Extract with the movies read one at a time: the same micrographs, picks and stacks."""
    from test_multigpu import _chain, _movies, _results
    paths = _movies(tmp_path, 4)
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    p1, j1 = _chain(tmp_path / "par", paths, "auto", ctf="none")
    lines1 = []
    out1 = pl.run(p1, j1, log=lambda *a: lines1.append(" ".join(map(str, a))))
    monkeypatch.setenv("CELERIS_MOVIE_READ", "sequential")
    read = []
    real = movieio.read_shared
    monkeypatch.setattr(movieio, "read_shared", lambda p: (read.append(p), real(p))[1])
    p2, j2 = _chain(tmp_path / "seq", paths, "auto", ctf="none")
    lines2 = []
    out2 = pl.run(p2, j2, log=lambda *a: lines2.append(" ".join(map(str, a))))
    assert out1["processed"] == out2["processed"] == 4
    assert sorted(read) == sorted(paths)           # every movie read once, by the parent's disk reader (the
    assert 0 <= out2["disk_busy"] <= 1 and "disk_busy" not in out1     # 4th read ahead of the decoders)
    assert any("one at a time" in ln for ln in lines2) and not any("one at a time" in ln for ln in lines1)
    r1, r2 = _results(p1, j1), _results(p2, j2)
    assert r1 == r2


def test_polish_movie_reader_sequential(tmp_path, sequential, monkeypatch):
    from celeris.polish import _MovieReader
    paths = _tiffs(str(tmp_path), np.random.default_rng(8))[:4]
    want = [tifffile.imread(p) for p in paths]
    read = []
    real = movieio.read_shared
    monkeypatch.setattr(movieio, "read_shared", lambda p: (read.append(p), real(p))[1])
    pool = pl._decode_pool(2)
    try:
        r = _MovieReader(pool, lambda m: paths[m], range(len(paths)), 2, {})
        assert r.ahead == 3                        # one more file read while both processes decode
        for m in range(3):
            shm, b = r.get(m)
            assert _same(want[m], b)
            del b
            pl._release(shm)
        r.close()                                  # the movie decoded but not taken: its block freed
    finally:
        pool.shutdown()
    assert set(read) <= set(paths) and len(read) >= 3


def test_disk_kind_without_linux_block_devices(tmp_path, monkeypatch):
    """Windows has no os.major / os.minor and macOS no /sys: the disk kind is "unknown" there and movies are read in
    parallel, never an AttributeError (a Polish on native Windows failed on os.major)."""
    from celeris import movieio
    f = tmp_path / "m.tiff"
    f.write_bytes(b"x")
    monkeypatch.setattr(movieio, "_kind_cache", {})
    monkeypatch.delattr(movieio.os, "major", raising=False)
    monkeypatch.delattr(movieio.os, "minor", raising=False)
    monkeypatch.setattr(movieio.sys, "platform", "win32")
    assert movieio.disk_kind(str(f)) in ("unknown", "network")
    monkeypatch.delenv("CELERIS_MOVIE_READ", raising=False)
    assert movieio.mode(str(f)) == "parallel"


def _verified_movie(path: Path, high: float) -> np.ndarray:
    rng = np.random.default_rng(560)
    x = rng.integers(0, high, size=(4, 192, 130), dtype=np.uint16)
    tifffile.imwrite(path, x, metadata=None, photometric="minisblack", compression=8, rowsperstrip=1)
    return x


@pytest.mark.parametrize("high", [256, 65536])
def test_verified_tiff_exact_values(tmp_path: Path, high: int, sm80_device: str) -> None:
    from celeris import nvcomp_tiff as nv
    from importlib.metadata import PackageNotFoundError, version
    dev = sm80_device
    try:
        version("nvidia-libnvcomp-cu12")
    except PackageNotFoundError:
        pytest.skip("requires nvCOMP")
    file = tmp_path / "test.tiff"
    x = _verified_movie(file, high)
    got = nv._decode(nv._prepare(file, {nv.verify(file)}), dev).cpu().numpy()
    np.testing.assert_array_equal(got, x)
    assert got.dtype == (np.uint8 if high <= 256 else np.uint16)


def test_verified_reader_falls_back_when_file_changes(tmp_path: Path) -> None:
    from celeris import nvcomp_tiff as nv
    file = tmp_path / "movie.tiff"
    _verified_movie(file, 200)
    manifest = tmp_path / "hashes"
    manifest.write_text(nv.verify(file) + "\n")
    changed = _verified_movie(file, 251)
    log = []
    reader = nv.Reader(lambda _: file, [1], manifest, "cpu", lambda _: changed, log.append)
    try:
        block, result = reader.get(1)
        assert block is None and result is changed and "not verified" in log[0]
    finally:
        reader.close()
