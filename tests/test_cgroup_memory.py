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
    keep = (28 << 30) // 32                                   # (FILE_KEEP_B or 1/32 of the limit, the smaller)
    assert avail == (28 << 30) - ((10 << 30) - ((2 << 30) - keep))   # page cache that can be reclaimed counts as free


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


G = 1 << 30


def _v2(tmp_path, limit, current, stat):
    root = tmp_path / "cg"
    job = root / "system.slice" / "run-u1.scope"
    _write(str(job / "memory.max"), f"{limit}\n")
    _write(str(job / "memory.current"), f"{current}\n")
    _write(str(job / "memory.stat"), "".join(f"{k} {v}\n" for k, v in stat.items()))
    _write(str(root / "memory.max"), "max\n")
    pc = tmp_path / "cgroup"
    _write(str(pc), "0::/system.slice/run-u1.scope\n")
    return str(pc), str(root)


def _v1(tmp_path, limit, usage, stat):
    root = tmp_path / "cg"
    job = root / "memory" / "slurm" / "job7"
    _write(str(job / "memory.limit_in_bytes"), f"{limit}\n")
    _write(str(job / "memory.usage_in_bytes"), f"{usage}\n")
    _write(str(job / "memory.stat"), "".join(f"{k} {v}\n" for k, v in stat.items()))
    _write(str(root / "memory" / "memory.limit_in_bytes"), "9223372036854771712\n")
    pc = tmp_path / "cgroup"
    _write(str(pc), "11:memory:/slurm/job7\n4:cpu,cpuacct:/slurm/job7\n")
    return str(pc), str(root)


def test_v2_active_page_cache_is_free(tmp_path):
    """A job that read tens of GB of movies under a 46 GB limit: memory.current at the limit, 5 GB anonymous, 44 GB of
    active page cache. The cache is reclaimable: about 41 GB is available (the old usage - inactive_file gave 0)."""
    pc, root = _v2(tmp_path, 46 * G, 46 * G, {"anon": 5 * G, "file": 44 * G, "shmem": 0, "active_file": 44 * G,
                                              "inactive_file": 0, "file_dirty": 0, "file_writeback": 0})
    avail, limit = gpu.cgroup_memory(pc, root)
    assert limit == 46 * G
    assert avail == 46 * G - 5 * G                            # never below what anon + shmem take
    assert avail > 2.8e9                                      # the 2.8 GB tomogram fits
    pc, root = _v2(tmp_path, 46 * G, 46 * G, {"anon": 4 * G, "shmem": 0, "active_file": 40 * G,
                                              "inactive_file": 1 * G, "file_dirty": 0, "file_writeback": 0})
    assert gpu.cgroup_memory(pc, root)[0] == 46 * G - (46 * G - (41 * G - gpu.FILE_KEEP_B))


def test_v2_anonymous_memory_still_refuses(tmp_path):
    """Anonymous memory and pinned (shared) memory are not page cache: a cgroup full of them has no room."""
    pc, root = _v2(tmp_path, 46 * G, 45 * G, {"anon": 43 * G, "shmem": 0, "active_file": G, "inactive_file": G // 2,
                                              "file_dirty": 0, "file_writeback": 0})
    avail, _ = gpu.cgroup_memory(pc, root)
    assert avail == 46 * G - (45 * G - (G + G // 2 - gpu.FILE_KEEP_B))
    assert avail < 2.8e9                                      # the 2.8 GB tomogram is refused
    pc, root = _v2(tmp_path, 46 * G, 44 * G, {"anon": 2 * G, "shmem": 40 * G, "active_file": 4 * G,
                                              "inactive_file": 0})
    assert gpu.cgroup_memory(pc, root)[0] == 4 * G           # pinned host memory counts in full


def test_v2_dirty_pages_are_not_free(tmp_path):
    """Dirty pages and pages under writeback must be written before they can be dropped: they count as used."""
    pc, root = _v2(tmp_path, 32 * G, 30 * G, {"anon": 4 * G, "shmem": 0, "active_file": 10 * G,
                                              "inactive_file": 16 * G, "file_dirty": 6 * G, "file_writeback": 2 * G})
    clean = 26 * G - 8 * G - gpu.FILE_KEEP_B
    assert gpu.cgroup_memory(pc, root)[0] == 32 * G - (30 * G - clean)


def test_v1_page_cache_is_free_and_rss_is_not(tmp_path):
    """cgroup v1 (Slurm / LSF): the total_* keys of memory.stat; total_rss + total_shmem are never free."""
    pc, root = _v1(tmp_path, 46 * G, 46 * G, {"cache": 44 * G, "rss": G, "total_cache": 44 * G, "total_rss": 5 * G,
                                              "total_shmem": 0, "total_active_file": 44 * G,
                                              "total_inactive_file": 0, "total_dirty": 0, "total_writeback": 0})
    assert gpu.cgroup_memory(pc, root) == (41 * G, 46 * G)
    pc, root = _v1(tmp_path, 46 * G, 45 * G, {"total_rss": 41 * G, "total_shmem": 2 * G, "total_cache": 4 * G,
                                              "total_active_file": G, "total_inactive_file": G // 2,
                                              "total_dirty": 0, "total_writeback": 0})
    avail = gpu.cgroup_memory(pc, root)[0]
    assert avail == 46 * G - (45 * G - (G + G // 2 - gpu.FILE_KEEP_B)) and avail < 2.8e9


def test_host_budget_follows_the_cgroup(tmp_path, monkeypatch):
    """engine._host_available (the budget every host-side size check reads) gets the page-cache-aware cgroup figure,
    never more than the machine's own MemAvailable."""
    import functools
    from celeris import engine
    for k in ("CELERIS_HOST_GB", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CELERIS_HOST_LEDGER", "off")
    if not os.path.exists("/proc/meminfo"):
        return
    machine = gpu._ram(cgroup=False)[0]
    pc, root = _v2(tmp_path, 46 * G, 46 * G, {"anon": 5 * G, "shmem": 0, "active_file": 44 * G, "inactive_file": 0})
    monkeypatch.setattr(gpu, "cgroup_memory", functools.partial(gpu.cgroup_memory, pc, root))
    got = engine._host_available()
    assert abs(got - min(machine, 41 * G)) < 2e9              # (MemAvailable moves between the two reads)
    pc, root = _v2(tmp_path, 46 * G, 46 * G, {"anon": 45 * G, "shmem": 0, "active_file": G, "inactive_file": 0})
    monkeypatch.setattr(gpu, "cgroup_memory", functools.partial(gpu.cgroup_memory.func, pc, root))
    assert engine._host_available() <= G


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
    from celeris import movieio
    a = (np.arange(2 * 16 * 16) % 7).astype(np.uint8).reshape(2, 16, 16)
    p = str(tmp_path / "m.tif")
    tifffile.imwrite(p, a)
    seen = []
    real = movieio.drop_cache
    monkeypatch.setattr(movieio, "drop_cache", lambda path, keep=0: (seen.append((path, keep)), real(path, keep)))
    name, shape, dt = pl._decode_shm(p)
    shm, frames = pl._open_decoded(name, shape, dt)
    try:
        assert np.array_equal(frames, a) and seen == [(p, 0)]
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


def test_a_batch_jobs_memory_request_caps_what_it_sizes_from(monkeypatch):
    """A batch system that enforces no memory cgroup (LSF: memory.limit_in_bytes unlimited under -M / rusage[mem])
    left a job sizing its host memory from the whole node. The request - CELERIS_HOST_GB from a lane's job script,
    else Slurm's own variables - is the cap, less what the process already holds; never above the cgroup's."""
    for k in ("CELERIS_HOST_GB", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(k, raising=False)
    assert gpu.requested_memory() is None
    assert gpu.requested_memory({"SLURM_MEM_PER_NODE": "65536"}) == 64 << 30
    assert gpu.requested_memory({"SLURM_MEM_PER_CPU": "4096", "SLURM_CPUS_ON_NODE": "8"}) == 32 << 30
    assert gpu.requested_memory({"CELERIS_HOST_GB": "48", "SLURM_MEM_PER_NODE": "65536"}) == 48 << 30
    assert gpu.requested_memory({"CELERIS_HOST_GB": "nonsense"}) is None and gpu.requested_memory({"CELERIS_HOST_GB": "0"}) is None
    if not os.path.exists("/proc/meminfo"):
        return
    total = gpu._ram(cgroup=False)[1]
    monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, **k: None)
    monkeypatch.setattr(gpu, "_own_rss", lambda *a, **k: 1 << 30)
    monkeypatch.setenv("CELERIS_HOST_GB", "3")
    assert gpu._ram() == (min(gpu._ram(cgroup=False)[0], 2 << 30), 3 << 30)
    assert gpu._ram(cgroup=False)[1] > 3 << 30                    # (the monitor still shows the machine)
    from celeris import engine
    assert engine._host_available() <= 2 << 30
    monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, **k: (1 << 30, 2 << 30))     # a tighter cgroup wins
    assert gpu._ram() == (1 << 30, 2 << 30)
    monkeypatch.setenv("CELERIS_HOST_GB", str(4 * total / (1 << 30)))                 # a request above the machine
    monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, **k: None)
    assert gpu._ram()[1] == gpu._ram(cgroup=False)[1]
