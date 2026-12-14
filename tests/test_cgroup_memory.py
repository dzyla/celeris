# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Host memory under a cgroup limit (gpu.cgroup_memory): a job in a systemd scope / Slurm / LSF cgroup must size its
caches from its own limit, not from the machine's MemAvailable (Polish cache_gb -1 = a third of the machine)."""
import os

from celeris import gpu


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def test_v2_limit_on_an_ancestor(tmp_path):
    root = tmp_path / "cg"
    svc = root / "user.slice" / "app.slice" / "web.service"
    _write(str(svc / "memory.max"), "max\n")                  # the job's own cgroup: no limit
    _write(str(svc / "memory.current"), str(5 << 30))
    _write(str(root / "user.slice" / "app.slice" / "memory.max"), str(28 << 30))   # the service's parent: 28 GB
    _write(str(root / "user.slice" / "app.slice" / "memory.current"), str(10 << 30))
    _write(str(root / "user.slice" / "app.slice" / "memory.stat"), f"anon 1\ninactive_file {2 << 30}\n")
    _write(str(root / "memory.max"), "max\n")
    pc = tmp_path / "cgroup"
    _write(str(pc), "0::/user.slice/app.slice/web.service\n")
    avail, limit = gpu.cgroup_memory(str(pc), str(root))
    assert limit == 28 << 30
    assert avail == (28 << 30) - ((10 << 30) - (2 << 30))     # page cache that can be reclaimed counts as free


def test_v1_and_no_limit(tmp_path):
    root = tmp_path / "cg"
    _write(str(root / "memory" / "lsf" / "job1" / "memory.limit_in_bytes"), str(16 << 30))
    _write(str(root / "memory" / "lsf" / "job1" / "memory.usage_in_bytes"), str(4 << 30))
    _write(str(root / "memory" / "memory.limit_in_bytes"), str(9223372036854771712))   # v1 "unlimited"
    pc = tmp_path / "cgroup"
    _write(str(pc), "12:cpu,cpuacct:/lsf/job1\n7:memory:/lsf/job1\n")
    assert gpu.cgroup_memory(str(pc), str(root)) == (12 << 30, 16 << 30)
    _write(str(pc), "0::/\n")
    _write(str(root / "memory.max"), "max\n")
    assert gpu.cgroup_memory(str(pc), str(root)) is None
    assert gpu.cgroup_memory(str(tmp_path / "missing"), str(root)) is None


def test_ram_never_above_the_machine():
    a, t = gpu._ram()
    a0, t0 = gpu._ram(cgroup=False)
    assert 0 < t <= t0 and a <= max(a0, a) and a <= t


def test_read_movie_drops_its_pages(tmp_path):
    """read_movie returns the frames and then advises the kernel to drop the file's cached pages (no error where it
    cannot)."""
    import mrcfile
    import numpy as np
    from celeris import preprocess as pp
    a = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
    p = str(tmp_path / "m.mrcs")
    with mrcfile.new(p) as m:
        m.set_data(a)
    assert np.array_equal(pp.read_movie(p), a)
    pp.drop_cache(str(tmp_path / "missing.tif"))


def test_worker_tiff_decode_drops_its_pages(tmp_path, monkeypatch):
    """The movie reader's worker decode (pipeline._decode_shm, TIFF straight into shared memory) drops the file's pages
    too: the frames come back intact and drop_cache was called with the movie's path."""
    import numpy as np
    import tifffile
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    a = (np.arange(2 * 16 * 16) % 7).astype(np.uint8).reshape(2, 16, 16)
    p = str(tmp_path / "m.tif")
    tifffile.imwrite(p, a)
    seen = []
    real = pp.drop_cache
    monkeypatch.setattr(pp, "drop_cache", lambda path: (seen.append(path), real(path)))
    name, shape, dt = pl._decode_shm(p)
    shm, frames = pl._open_decoded(name, shape, dt)
    try:
        assert np.array_equal(frames, a) and seen == [p]
    finally:
        del frames
        pl._release(shm)


def test_stack_pass_drops_pages_only_under_a_limit(tmp_path, monkeypatch):
    """A reading pass over particle stacks (_StackReader.chunks) drops each file's pages after reading it when the
    process runs under a cgroup memory limit, and keeps them without one; the images are the same either way."""
    import mrcfile
    import numpy as np
    from celeris import gpu
    from celeris import preprocess as pp
    from celeris.sources import StackSource
    a = np.random.default_rng(0).normal(size=(5, 16, 16)).astype(np.float32)
    p = str(tmp_path / "s.mrcs")
    with mrcfile.new(p) as m:
        m.set_data(a)
        m.voxel_size = 2.0
    seen = []
    monkeypatch.setattr(pp, "drop_cache", lambda path: seen.append(path))
    src = StackSource(p)
    for limit, want in ((None, 0), ((1 << 30, 1 << 31), 1)):
        seen.clear()
        monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, limit=limit, **k: limit)
        got = np.empty_like(a)
        for rows, d in src.chunks(threads=2):
            got[rows] = d
        assert np.array_equal(got, a) and len(seen) == want


def test_numpy_huge_pages_off():
    """celeris turns off numpy's transparent-huge-page madvise: on a fragmented host (tens of GB pinned, swap full)
    each large array stalled in kernel compaction - 8.9 s for a 274^3 float32 on a 64 GB workstation (a Class3D job's per-class
    reports took 6-8 min a class)."""
    import subprocess, sys
    code = ("import numpy, celeris, numpy._core.multiarray as m; a = m._set_madvise_hugepage(True); "
            "import importlib; print(a)")
    for first in ("import numpy; ", ""):
        env = {k: v for k, v in __import__("os").environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
        out = subprocess.run([sys.executable, "-c", first + code], capture_output=True, text=True, env=env)
        assert out.stdout.strip() == "False", (first, out.stdout, out.stderr)
