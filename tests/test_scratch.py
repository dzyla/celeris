# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Scratch disk (scratch.py): particle stacks copied to a local cache and read from there; stale copies never served;
LRU eviction under a quota that spares files a live job holds; several processes sharing the cache; fallback to the
original files when scratch is missing, unwritable or full. CPU only, a few seconds."""
import errno
import os
import subprocess
import sys
import textwrap
import time

import mrcfile
import numpy as np
import pandas as pd
import pytest

from celeris import scratch
from celeris.sources import RelionSource
from celeris.star import write_star

BOX, PER = 32, 40
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for n in scratch.ENV_DIR + scratch.ENV_GB:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "user_lanes.yaml"))   # the user's setting: the test's own file
    monkeypatch.setattr(scratch, "_default", None)
    yield


def _stacks(d, n_files=5, seed=0):
    """n_files stacks of PER images and a RELION star over them (particles interleaved across the files)."""
    os.makedirs(os.path.join(d, "Particles"), exist_ok=True)
    g = np.random.default_rng(seed)
    names, truth = [], {}
    for f in range(n_files):
        a = g.normal(size=(PER, BOX, BOX)).astype(np.float32)
        p = os.path.join(d, "Particles", f"mic{f:03d}.mrcs")
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(a)
            m.voxel_size = 2.0
        for i in range(PER):
            names.append(f"{i + 1:06d}@Particles/mic{f:03d}.mrcs")
            truth[names[-1]] = a[i]
    star = os.path.join(d, "particles.star")
    write_star(star, {"particles": pd.DataFrame({"rlnImageName": names})})
    return star, truth


def _read_all(star, root):
    src = RelionSource(star, project_dir=root, no_ctf=True)
    out = np.zeros((src.N, BOX, BOX), np.float32)
    for rows, im in src.chunks(threads=3, shuffle_seed=1):
        out[rows] = im
    return src, out


def _cache_files(sdir):
    d = os.path.join(sdir, f"celeris-{os.getuid()}", "files")
    return sorted(n for _, _, names in os.walk(d) for n in names)


def test_config(tmp_path, monkeypatch):
    assert not scratch.config().on
    prj = tmp_path / "prj"
    prj.mkdir()
    (prj / "project.json").write_text('{"name": "x"}', encoding="utf-8")
    scratch.set_project_setting(str(prj), str(tmp_path / "s"), 12)
    c = scratch.config(str(prj))
    assert c.dir == str(tmp_path / "s") and c.gb == 12 and c.source == "project"
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "env"))
    monkeypatch.setenv("CELERIS_SCRATCH_GB", "3.5")
    c = scratch.config(str(prj))
    assert (c.dir, c.gb, c.source) == (str(tmp_path / "env"), 3.5, "env")
    monkeypatch.setenv("CELERIS_SCRATCH", "")                                # set but empty: off, even with a project
    assert not scratch.config(str(prj)).on
    assert scratch.job_env("/local/x", 50) == {"CELERIS_SCRATCH": "/local/x", "CELERIS_SCRATCH_GB": "50"}


def test_one_setting_env_project_user(tmp_path, monkeypatch):
    """The Compute & storage page's one scratch setting: saved for all projects (lanes.yaml local) or for one project
    (project.json), stored in one place; the environment wins, then the project, then the user; the local job
    process gets what scratch.config says (lanes.local_env), so job and dashboard agree."""
    from celeris import lanes
    prj = tmp_path / "prj"
    prj.mkdir()
    (prj / "project.json").write_text('{"name": "x", "scratch": {"dir": "", "gb": 0}}', encoding="utf-8")   # an older page's "off"
    assert scratch.migrate(str(prj)) and "scratch" not in open(prj / "project.json", encoding="utf-8").read()
    assert not scratch.config(str(prj)).on and lanes.local_env(str(prj)) == {}
    u, p = str(tmp_path / "u"), str(tmp_path / "p")
    d = scratch.set_setting(str(prj), u, 20, "user")
    assert d["source"] == "user" and d["user"] == {"dir": u, "gb": 20.0} and lanes.local_settings()["scratch"] == u
    assert scratch.config().source == "user"                                 # no project (CLI): the user's too
    assert lanes.local_env(str(prj)) == {"CELERIS_SCRATCH": u, "CELERIS_SCRATCH_GB": "20"}
    d = scratch.set_setting(str(prj), p, 5, "project")                        # this project only: it wins
    assert d["source"] == "project" and d["dir"] == p and d["user"]["dir"] == u
    assert lanes.local_env(str(prj)) == {"CELERIS_SCRATCH": p, "CELERIS_SCRATCH_GB": "5"}
    assert lanes.local_env(None)["CELERIS_SCRATCH"] == u
    d = scratch.set_setting(str(prj), u, 30, "user")                          # back to all projects: stored once
    assert d["source"] == "user" and d["project"]["dir"] == "" and "scratch" not in open(prj / "project.json", encoding="utf-8").read()
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "env"))              # the dashboard's environment wins and
    assert scratch.config(str(prj)).source == "env" and lanes.local_env(str(prj)) == {}   # is inherited, not replaced
    monkeypatch.delenv("CELERIS_SCRATCH")
    scratch.set_setting(str(prj), "", 0, "user")                              # off everywhere
    assert not scratch.config(str(prj)).on and lanes.local_settings()["scratch"] == ""
    with pytest.raises(ValueError):
        scratch.set_setting(str(prj), u, 0, "everywhere")


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_copy_then_reuse(tmp_path):
    star, truth = _stacks(str(tmp_path / "data"))
    sdir = str(tmp_path / "scratch")
    logs = []
    with scratch.job_scope(None, "off", logs.append):
        _, ref = _read_all(star, str(tmp_path / "data"))
    assert not _cache_files(sdir)
    os.environ["CELERIS_SCRATCH"] = sdir
    try:
        with scratch.job_scope(None, "auto", logs.append) as s:      # the same filesystem: auto does not copy
            assert not s.wants(os.stat(star))
            _read_all(star, str(tmp_path / "data"))
        assert not _cache_files(sdir)
        logs.clear()
        with scratch.job_scope(None, "on", logs.append) as s:
            src, a = _read_all(star, str(tmp_path / "data"))
        assert np.array_equal(a, ref)
        assert s.stats.copy_files == 5 and s.stats.hit_files == 0
        assert len(_cache_files(sdir)) == 5 and not any(f.endswith(".part") for f in _cache_files(sdir))
        assert any("copied to scratch" in str(m) and "MB/s" in str(m) for m in logs), logs
        logs.clear()
        with scratch.job_scope(None, "on", logs.append) as s:
            src, b = _read_all(star, str(tmp_path / "data"))
            # outputs keep the original paths
            assert all(str(tmp_path / "data") in n for n in src.image_names())
        assert np.array_equal(b, ref) and s.stats.hit_files == 5 and s.stats.copy_files == 0
        assert any("all 5 stack files" in str(m) for m in logs), logs
        # local_path: the copy, also through a link to the same file
        os.symlink(str(tmp_path / "data" / "Particles"), str(tmp_path / "link"))
        with scratch.job_scope(None, "on", logs.append):
            lp = scratch.local_path(str(tmp_path / "link" / "mic000.mrcs"))
        assert lp.startswith(sdir) and len(_cache_files(sdir)) == 5
    finally:
        del os.environ["CELERIS_SCRATCH"]


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_copies_in_a_folder_per_job(tmp_path):
    """<project>/<job's folder> for a project's stacks (one copy for all jobs reading them), outside/<directory> for
    others; an old flat copy stays in use; a removed file's empty folders go."""
    root = tmp_path / "proj"
    (root / "jobs" / "007_Extract_all").mkdir(parents=True)
    (root / "data" / "007" / "stacks").mkdir(parents=True)
    (tmp_path / "ext").mkdir()
    a = root / "data" / "007" / "stacks" / "a.mrcs"
    b = tmp_path / "ext" / "b.mrcs"
    for f in (a, b):
        f.write_bytes(b"x" * 1000)
    assert scratch._folder(str(a)) == os.path.join("proj", "007_Extract_all")
    assert scratch._folder(str(b)) == os.path.join("outside", "ext")
    c = scratch.Cache(scratch.Config(str(tmp_path / "s"), 0, "test"))
    pa, why = c.copy(str(a), os.stat(a))
    assert why == "" and pa.endswith(os.path.join("files", "proj", "007_Extract_all", os.path.basename(pa)))
    assert c.lookup(str(a), os.stat(a)) == pa and c.usage()["files"] == 1
    st = os.stat(b)
    flat = os.path.join(c.files, f"{c.key(str(b), st)}_b.mrcs")
    with open(flat, "wb") as f:
        f.write(b"x" * 1000)
    assert c.lookup(str(b), st) == flat and c.usage()["files"] == 2
    c.close()
    c = scratch.Cache(scratch.Config(str(tmp_path / "s"), 0, "test"))
    assert c.clear()["removed_files"] == 2 and os.listdir(c.files) == []
    c.close()


def test_copy_progress_in_the_log(tmp_path):
    lines = []
    p = scratch._Progress(lines.append, 1 << 30, 3, every=0.02)
    p.begin()
    p.add(1 << 28)
    time.sleep(0.12)                                     # a running copy reports by itself; then no data is coming
    p.end(True)
    p.close()
    assert any("256 MB" in x or "268" in x for x in lines) and all(x.startswith("[scratch] copying: ") for x in lines)
    assert "25 %" in lines[0] and "of 3 files" in lines[0]
    assert any("no data for" in x for x in lines) and p.done_files == 1
    n = len(lines)
    time.sleep(0.06)
    assert len(lines) == n                               # closed: quiet


def test_stacks_read_without_scratch_are_said_once(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_SCRATCH", "")
    f = tmp_path / "a.mrcs"
    f.write_bytes(b"x" * 100)
    lines = []
    with scratch.job_scope(None, "auto", lines.append):
        scratch.stage([str(f)]).close()
        scratch.stage([str(f)]).close()
    assert sum("no scratch folder set" in x for x in lines) == 1
    lines.clear()
    with scratch.job_scope(None, "off", lines.append):
        scratch.stage([str(f)]).close()
    assert lines == []                                   # the user's choice: nothing to say


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_stale_copy_never_served(tmp_path, monkeypatch):
    star, _ = _stacks(str(tmp_path / "data"))
    sdir = str(tmp_path / "scratch")
    monkeypatch.setenv("CELERIS_SCRATCH", sdir)
    with scratch.job_scope(None, "on", print):
        _read_all(star, str(tmp_path / "data"))
    p = str(tmp_path / "data" / "Particles" / "mic002.mrcs")
    new = np.full((PER, BOX, BOX), 7.0, np.float32)
    with mrcfile.new(p, overwrite=True) as m:          # rewritten in place: same size, new contents
        m.set_data(new)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    with scratch.job_scope(None, "on", print) as s:
        src, a = _read_all(star, str(tmp_path / "data"))
    rows = np.flatnonzero(src.file_idx == src.file_list.index("Particles/mic002.mrcs"))
    assert np.all(a[rows] == 7.0)
    assert s.stats.copy_files == 1 and s.stats.hit_files == 4
    assert len(_cache_files(sdir)) == 6                # the old copy stays until evicted, never read


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_eviction_spares_leased_files(tmp_path, monkeypatch):
    star, _ = _stacks(str(tmp_path / "data"), n_files=6)
    sdir = str(tmp_path / "scratch")
    size = os.path.getsize(str(tmp_path / "data" / "Particles" / "mic000.mrcs"))
    monkeypatch.setenv("CELERIS_SCRATCH", sdir)
    monkeypatch.setenv("CELERIS_SCRATCH_GB", str(3.5 * size / 1e9))     # room for 3 files
    paths = [str(tmp_path / "data" / "Particles" / f"mic{f:03d}.mrcs") for f in range(6)]
    with scratch.job_scope(None, "on", print) as s:
        for p in paths[:3]:
            assert scratch.local_path(p).startswith(sdir)
        assert scratch.local_path(paths[3]) == paths[3]        # full: this job holds all three, none can go
        assert "full" in s._said
    time.sleep(0.05)
    old = scratch.Cache(scratch.config())                       # another job holds mic001
    rp = os.path.realpath(paths[1])
    assert rp in old.acquire([(rp, os.stat(rp))])
    try:
        with scratch.job_scope(None, "on", print):
            os.utime(scratch.local_path(paths[2]))              # mic002 used last: mic000 is the oldest free one
            assert scratch.local_path(paths[4]).startswith(sdir)     # evicts mic000 (least recently used, free)
            assert scratch.local_path(paths[5]) == paths[5]          # mic001 is held, mic002 / mic004 by this job
        names = " ".join(_cache_files(sdir))
        assert "mic000" not in names and "mic001" in names and "mic004" in names
    finally:
        old.close()
    u = scratch.usage()
    assert u["files"] == 3 and u["in_use_files"] == 0
    assert scratch.clear()["removed_files"] == 3 and not _cache_files(sdir)


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_fallbacks(tmp_path, monkeypatch):
    star, truth = _stacks(str(tmp_path / "data"))
    with scratch.job_scope(None, "off", print):
        _, ref = _read_all(star, str(tmp_path / "data"))
    # not a directory
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "afile"))
    logs = []
    with scratch.job_scope(None, "on", logs.append) as s:
        _, a = _read_all(star, str(tmp_path / "data"))
    assert np.array_equal(a, ref) and s.cache is None and any("not usable" in m for m in logs)
    # unwritable
    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(ro, 0o500)
    try:
        if not os.access(ro, os.W_OK):                  # (root can write anyway)
            monkeypatch.setenv("CELERIS_SCRATCH", str(ro))
            logs.clear()
            with scratch.job_scope(None, "on", logs.append) as s:
                _, a = _read_all(star, str(tmp_path / "data"))
            assert np.array_equal(a, ref) and s.cache is None and any("not usable" in m for m in logs)
    finally:
        os.chmod(ro, 0o700)
    # disk full: the space reservation fails
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "s"))

    def full(fd, off, n):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(os, "posix_fallocate", full, raising=False)     # (macOS: none)
    logs.clear()
    with scratch.job_scope(None, "on", logs.append) as s:
        _, a = _read_all(star, str(tmp_path / "data"))
    assert np.array_equal(a, ref) and s.stats.orig_files == 5
    assert any("is full" in m for m in logs) and not _cache_files(str(tmp_path / "s"))
    monkeypatch.undo()
    # a copy that fails half way (the disk fills while writing): no partial file left, the original read
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "s"))
    real = scratch._same_ends
    monkeypatch.setattr(scratch, "_same_ends", lambda *a: False)
    with scratch.job_scope(None, "on", logs.append) as s:
        _, a = _read_all(star, str(tmp_path / "data"))
    assert np.array_equal(a, ref) and not _cache_files(str(tmp_path / "s"))
    monkeypatch.setattr(scratch, "_same_ends", real)


_WORKER = textwrap.dedent("""
    import os, sys, numpy as np
    sys.path.insert(0, {root!r})
    from celeris import scratch
    from celeris.sources import RelionSource
    with scratch.job_scope(None, "on", lambda *m: None) as s:
        src = RelionSource({star!r}, project_dir={data!r}, no_ctf=True)
        out = np.zeros((src.N, {box}, {box}), np.float32)
        for rows, im in src.chunks(threads=4, shuffle_seed=int(sys.argv[1])):
            out[rows] = im
        np.save(sys.argv[2], out)
        print(s.stats.copy_files, s.stats.hit_files, s.stats.orig_files, flush=True)
        if sys.argv[3] == "crash":                  # dies holding its leases, without cleaning up
            os._exit(0)
""")


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_two_processes_share_the_cache(tmp_path, monkeypatch):
    star, _ = _stacks(str(tmp_path / "data"), n_files=12)
    with scratch.job_scope(None, "off", print):
        _, ref = _read_all(star, str(tmp_path / "data"))
    sdir = str(tmp_path / "scratch")
    w = tmp_path / "w.py"
    w.write_text(_WORKER.format(root=ROOT, star=star, data=str(tmp_path / "data"), box=BOX), encoding="utf-8")
    env = dict(os.environ, CELERIS_SCRATCH=sdir, CELERIS_DEVICE="cpu")
    procs = [subprocess.Popen([sys.executable, str(w), str(i), str(tmp_path / f"o{i}.npy"), "crash" if i else "ok"],
                              env=env, stdout=subprocess.PIPE, text=True) for i in range(2)]
    outs = [p.communicate(timeout=120)[0].split() for p in procs]
    assert all(p.returncode == 0 for p in procs)
    for i in range(2):
        assert np.array_equal(np.load(tmp_path / f"o{i}.npy"), ref)
    copies = sum(int(o[0]) for o in outs)
    assert copies >= 12 and sum(int(o[0]) + int(o[1]) + int(o[2]) for o in outs) == 24
    files = _cache_files(sdir)
    assert len(files) == 12 and not any(f.endswith(".part") for f in files)       # one copy per file
    # the crashed worker's lease file is still there, but its lock went with it: nothing is held
    leases = os.listdir(os.path.join(sdir, f"celeris-{os.getuid()}", "leases"))
    assert len(leases) == 1
    monkeypatch.setenv("CELERIS_SCRATCH", sdir)
    assert scratch.usage()["in_use_files"] == 0
    assert scratch.clear()["removed_files"] == 12
    assert not os.listdir(os.path.join(sdir, f"celeris-{os.getuid()}", "leases"))


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_logged_job_uses_its_setting(tmp_path, monkeypatch):
    from celeris.project import Project, logged
    star, _ = _stacks(str(tmp_path / "data"))
    sdir = str(tmp_path / "scratch")
    prj = Project(str(tmp_path / "prj"))
    scratch.set_project_setting(prj, sdir, 0)
    assert scratch.config(prj).source == "project"

    @logged
    def run_x(project, job, log=print):
        assert scratch.current().mode == job.params.get("scratch", "auto")
        _read_all(star, str(tmp_path / "data"))
        scratch.local_path(str(tmp_path / "data" / "Particles" / "mic000.mrcs"))

    j = prj.new_job("Class2D", dict(scratch="on"))
    run_x(prj, j)
    assert len(_cache_files(sdir)) == 5
    log = open(j.log_path, encoding="utf-8").read()
    assert "[scratch]" in log and "copied to scratch" in log and "this job:" in log
    j2 = prj.new_job("Class2D", dict(scratch="off"))
    run_x(prj, j2)
    assert "[scratch]" not in open(j2.log_path, encoding="utf-8").read()
    assert scratch.current() is not None and not scratch._scopes


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_dashboard_api(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    d = c.get("/api/project/scratch").json()
    assert d["configured"] is False and d["project"] == {"dir": "", "gb": 0.0}
    sdir = str(tmp_path / "scratch")
    d = c.post("/api/project/scratch", json={"dir": sdir, "gb": 5}).json()
    assert d["configured"] and d["source"] == "project" and d["files"] == 0 and d["quota_gb"] == 5
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    assert c.post("/api/project/scratch", json={"dir": str(tmp_path / "afile")}).status_code == 400
    star, _ = _stacks(str(tmp_path / "data"))
    with scratch.job_scope(prj, "on", print):
        _read_all(star, str(tmp_path / "data"))
    d = c.get("/api/project/scratch").json()
    assert d["files"] == 5 and d["bytes"] > 0 and d["in_use_files"] == 0
    d = c.post("/api/project/scratch/clear", json={}).json()
    assert d["removed_files"] == 5 and d["files"] == 0
    assert c.post("/api/project/scratch", json={"dir": ""}).json()["configured"] is False
    d = c.post("/api/project/scratch", json={"dir": sdir, "gb": 7, "scope": "user"}).json()     # for all projects
    assert d["source"] == "user" and d["user"]["dir"] == sdir and d["project"]["dir"] == ""
    assert c.post("/api/project/scratch", json={"dir": sdir, "scope": "x"}).status_code == 400
    assert c.post("/api/project/scratch", json={"dir": sdir, "gb": -1}).status_code == 400
    js = c.get("/web/compute.js").text                     # one page: Project > Compute & storage
    assert "computePage" in js and "/api/project/scratch" in js and "/api/project/lanes" in js
    assert c.get("/web/scratch.js").status_code == 404
    html = c.get("/project").text
    assert "Compute &amp; storage" in html and "scratchbtn" not in html
    m = c.get("/api/project/machine").json()
    assert {"gpus", "n_gpus", "jobs_per_gpu", "kind"} <= set(m) and len(m["gpus"]) == m["n_gpus"]
    r = c.get("/docs/clusters", follow_redirects=False)      # the guide, or (no docs folder) the repository's copy
    if os.path.isdir(os.path.join(ROOT, "docs")):
        assert r.status_code == 200 and "Define a cluster" in r.text
    else:
        assert r.status_code == 302 and r.headers["location"].endswith("/docs/clusters.md")
    assert c.get("/docs/nothing").status_code == 404


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_auto_does_not_copy_to_a_network_scratch(tmp_path, monkeypatch):
    """A scratch directory on a network / shared drive (a Windows drive under WSL is 9p): auto reads the originals
    (the copy goes over the same kind of link); on still copies."""
    from celeris import scratch
    monkeypatch.setattr(scratch, "_on_network", lambda p: True)
    cfg = scratch.Config(dir=str(tmp_path / "s"), gb=1.0, source="test")
    s = scratch.Scope(cfg, "auto", log=lambda *a: None)
    assert s.cache is None and "network" in s.why_not
    s2 = scratch.Scope(cfg, "on", log=lambda *a: None)
    assert s2.cache is not None


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_a_new_owner_lease_is_not_taken_for_a_dead_one(tmp_path, monkeypatch):
    """A Cache opens its lease file and then locks it; another owner's _live() (under the node lock) in between found
    it unlocked and removed it, so the new owner's leases went to a deleted file and its copies could be evicted while
    it read them. The lease file is now made and locked under the node lock."""
    import threading
    cfg = scratch.Config(str(tmp_path / "scr"), 0.0, "env")
    b = scratch.Cache(cfg)
    real_flock, done = scratch.fcntl.flock, []

    def flock(f, op):
        name = getattr(f, "name", "")
        if isinstance(name, str) and name.endswith(".lease") and not done:   # the new owner, just before its lock
            done.append(1)

            def other():
                with b._locked():
                    b._live()
            th = threading.Thread(target=other)
            th.start()
            th.join(0.5)
            done.append(th)
        return real_flock(f, op)
    monkeypatch.setattr(scratch.fcntl, "flock", flock)
    a = scratch.Cache(cfg)
    monkeypatch.setattr(scratch.fcntl, "flock", real_flock)
    done[1].join(5)
    assert os.path.exists(a._lease_path)
    with b._locked():
        _, live = b._live()
    assert a.owner in live
    a.close()
    b.close()


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_a_copy_is_on_the_disk_before_it_takes_its_name(tmp_path, monkeypatch):
    """A copy's .part file is preallocated to the full size (posix_fallocate),
    then renamed to its final name without an fsync. After a power cut or a kernel crash the rename can survive while
    the data does not: a file of the right size holding zeros, which lookup / acquire serve by size alone - wrong
    particle images, silently. The part is synced before the rename (as tables.py's shards and index)."""
    star, _ = _stacks(str(tmp_path / "data"), n_files=2)
    synced, events = set(), []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        synced.add(os.readlink(f"/proc/self/fd/{fd}"))
        return real_fsync(fd)

    def replace(a, b):
        events.append((str(a), str(a) in synced))
        return real_replace(a, b)
    monkeypatch.setattr(scratch.os, "fsync", fsync)
    monkeypatch.setattr(scratch.os, "replace", replace)
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "scratch"))
    with scratch.job_scope(None, "on", lambda *a: None) as s:
        _read_all(star, str(tmp_path / "data"))
    assert s.stats.copy_files == 2
    parts = [e for e in events if e[0].endswith(".part")]
    assert len(parts) == 2 and all(ok for _, ok in parts), parts


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_a_storage_error_at_the_sync_leaves_no_copy(tmp_path, monkeypatch):
    """An EIO from fsync is the copy not written - no cached file takes
    the name, the job reads the originals (only "not supported" errors are passed over)."""
    star, truth = _stacks(str(tmp_path / "data"), n_files=2)

    def eio(fd):
        raise OSError(errno.EIO, "Input/output error")
    monkeypatch.setattr(scratch.os, "fsync", eio)
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "scratch"))
    with scratch.job_scope(None, "on", lambda *a: None) as s:
        src, a = _read_all(star, str(tmp_path / "data"))
    assert s.stats.copy_files == 0
    assert not [f for f in _cache_files(str(tmp_path / "scratch")) if not f.endswith(".part")]
    names = src.image_names()
    for i, n in enumerate(names):
        k = n.split("@")[0] + "@Particles/" + n.split("/")[-1]
        assert np.array_equal(a[i], truth[k])


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_two_owners_together_stay_inside_the_quota(tmp_path):
    """_reserve trusted each owner's own estimate of the cache's size
    for USAGE_TTL (10 s) after it measured it. Two owners (two jobs) that had both measured recently each reserved
    against their own estimate, blind to the other's reservations: together past the quota. A reservation now marks
    the cache (a counter in it) and an owner's estimate stands only while the mark is the one it last saw."""
    src = tmp_path / "src"
    src.mkdir()
    files = {}
    for name, n in (("small", 10), ("a", 60), ("b", 60)):
        p = src / name
        p.write_bytes(os.urandom(n))
        files[name] = (str(p), os.stat(p))
    cfg = scratch.Config(str(tmp_path / "s"), 100e-9, "test")      # a quota of 100 bytes
    one, two = scratch.Cache(cfg), scratch.Cache(cfg)
    assert two.copy(*files["small"])[0]                              # (two measures the cache now: 0, then 10)
    assert one.copy(*files["a"])[0]                                  # 10 + 60
    got, why = two.copy(*files["b"])                                 # 70 + 60: over the quota
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(cfg.dir)) for f in fs
                if not f.endswith((".lease", "lock")) and "files" in d)
    assert got is None and why == "full" and total <= 100, (got, why, total)


@pytest.mark.skipif(sys.platform == "win32", reason="no scratch copies on Windows (docs/portability.md)")
def test_two_owners_stay_inside_the_quota_without_preallocation(tmp_path, monkeypatch):
    """Where posix_fallocate is not supported (EOPNOTSUPP), a reserved copy's .part file of length 0 until its first
    write would let a second owner scanning count nothing for it and reserve the same room again. The .part has its
    full length from the reservation on. Forced: the second owner
    copies while the first one's copy is reserved and not yet written."""
    import errno
    src = tmp_path / "src"
    src.mkdir()
    files = {}
    for name in ("a", "b"):
        p = src / name
        p.write_bytes(os.urandom(60))
        files[name] = (str(p), os.stat(p))

    def unsupported(fd, off, n):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")
    monkeypatch.setattr(os, "posix_fallocate", unsupported, raising=False)
    cfg = scratch.Config(str(tmp_path / "s"), 100e-9, "test")      # a quota of 100 bytes
    one, two = scratch.Cache(cfg), scratch.Cache(cfg)
    real, seen = scratch._copy_stripes, {}

    def stripes(path, dst, size, progress=None):
        if not seen:
            seen["in"] = True                                        # (two's own copy passes straight through)
            seen["b"] = two.copy(*files["b"])                        # (the first copy reserved, nothing written yet)
        return real(path, dst, size, progress)
    monkeypatch.setattr(scratch, "_copy_stripes", stripes)
    assert one.copy(*files["a"])[0]
    got, why = seen["b"]
    assert got is None and why == "full", seen["b"]
