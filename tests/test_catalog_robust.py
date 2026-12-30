# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The catalog's file (catalogdb.py): journal mode by file system (WAL on a local disk, the rollback journal on a network
one, an existing WAL catalog switched only when no other connection holds it, nothing lost), backups (online backup
API, checked, rotated, counted by storage), damage found at open and writes refused, repair of deliberately damaged
copies (sqlite3 .recover when installed, else the row-by-row salvage; rows lost filled from the newest intact backup,
job rows from job.json), the rebuild from the folders, the writer lease of a dashboard on another machine, and a
chained cluster job's members finished as soon as the node's copy says so. CPU only, a few seconds.

    pytest -q tests/test_catalog_robust.py
"""
import sys
import gc
import glob
import json
import os
import shutil
import socket
import sqlite3
import time

import pytest

from celeris import catalogdb, cluster, lanes, scheduler
from celeris.project import Project


@pytest.fixture
def network(monkeypatch):
    """Every folder taken for a network file system."""
    monkeypatch.setattr(catalogdb, "on_network", lambda p: True)
    catalogdb._refusals.clear()
    yield
    catalogdb._lease_release_all()
    catalogdb._refusals.clear()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("CELERIS_CATALOG_JOURNAL", raising=False)
    monkeypatch.delenv("CELERIS_CATALOG_LEASE", raising=False)
    catalogdb._refusals.clear()
    catalogdb._opened.clear()
    catalogdb._suspected.clear()
    catalogdb._pending.clear()
    catalogdb._walheld.clear()
    yield


def _mode(db):
    c = sqlite3.connect(db)
    try:
        return c.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        c.close()


def _project(root, n_jobs=6, n_chunks=1500, stacks=True):
    """A project with Import / Extract jobs, movies and many chunks rows (several B-tree pages), dummy stack files."""
    p = Project(str(root))
    paths = [f"/nowhere/movies/m{i:05d}.tif" for i in range(n_chunks)]
    imp = p.import_movies(paths, root="/nowhere/movies", fingerprint="path")
    ex = []
    for k in range(n_jobs - 1):
        j = p.new_job("Extract", dict(picks=imp.id, note="x" * 200), [imp], f"e{k}")
        p.set_status(j, "finished", dict(particles=n_chunks))
        ex.append(j)
    j = ex[0]
    movies = p.movies()
    rows = []
    for mid, stem in zip(movies["id"].astype(int), movies["stem"]):
        sp = os.path.join("data", f"{j.id:03d}", "Particles", f"{stem}.mrcs")
        if stacks:
            full = os.path.join(p.root, sp)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            open(full, "wb").close()
        rows.append((j.id, int(mid), "particles", sp, 10, 64, 1.0, time.time()))
    with p._db() as c:
        c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", rows)
    return p, imp, ex


def _pages(db, marker: bytes, kinds=(0x0D,)):
    """Page numbers (1-based) of db whose bytes hold marker and whose B-tree page type is one of kinds."""
    with open(db, "rb") as f:
        data = f.read()
    ps = int.from_bytes(data[16:18], "big") or 65536
    out = []
    for k in range(len(data) // ps):
        page = data[k * ps:(k + 1) * ps]
        typ = page[100] if k == 0 else page[0]
        if marker in page and typ in kinds:
            out.append(k + 1)
    return out, ps


def _zero_page(db, page, ps):
    with open(db, "r+b") as f:
        f.seek((page - 1) * ps)
        f.write(b"\0" * ps)


# ---------------------------------------------------------------------------------------------- journal mode
def test_local_disk_keeps_wal(tmp_path, monkeypatch):
    monkeypatch.setattr(catalogdb, "on_network", lambda p: False)
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "a")
    assert _mode(p.db_path) == "wal" and catalogdb.journal_for(p.db_path) == "wal"


def test_an_automounted_share_is_its_network_file_system(monkeypatch):
    """autofs lists its trigger on the mount point first and the NFS share mounted over it after: the one on top."""
    import io

    from celeris import fsinfo
    info = ("22 1 0:21 / / rw - ext4 /dev/sda1 rw\n"
            "119 22 0:50 / /mnt/data1 rw,relatime - autofs systemd-1 rw,direct\n"
            "121 119 0:52 / /mnt/data1 rw,noatime - nfs 192.0.2.1:/mnt/data1 rw,vers=3\n"
            "130 22 0:60 / /mnt/data1/sub rw - ext4 /dev/sdb1 rw\n")
    monkeypatch.setattr(fsinfo, "open", lambda *a, **k: io.StringIO(info), raising=False)
    monkeypatch.setattr(fsinfo.os.path, "realpath", lambda p: p)
    assert fsinfo.fs_type("/mnt/data1/prj/project.db") == "nfs"
    assert fsinfo.fs_type("/mnt/data1/sub/prj") == "ext4" and fsinfo.fs_type("/home/x") == "ext4"


def test_network_fs_uses_the_rollback_journal(tmp_path, network):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Import", {}, [], "a")
    p.set_status(j, "finished", {})
    assert _mode(p.db_path) == "delete" and not os.path.exists(p.db_path + "-wal")
    c = catalogdb.connect(p.db_path)
    assert c.execute("PRAGMA synchronous").fetchone()[0] == 2           # FULL
    c.close()


def test_override_by_environment(tmp_path, network, monkeypatch):
    monkeypatch.setenv("CELERIS_CATALOG_JOURNAL", "wal")
    p = Project(str(tmp_path / "prj"))
    assert _mode(p.db_path) == "wal"


def _wal_project(root, monkeypatch, n=5):
    """A project whose catalog is in WAL (made on a local disk, or by older code), then taken for one on a network FS."""
    monkeypatch.setattr(catalogdb, "on_network", lambda p: False)
    p = Project(str(root))
    for k in range(n):
        p.set_status(p.new_job("Import", {}, [], f"a{k}"), "finished", {})
    assert _mode(p.db_path) == "wal"
    monkeypatch.setattr(catalogdb, "on_network", lambda p: True)
    catalogdb._refusals.clear()
    return p


def _holder(db, readonly=False, hold_s=None):
    """Another process with the catalog open (a read done: in WAL its connection holds the file); it closes when told
    (a line on stdin) or after hold_s."""
    import subprocess
    import sys
    target = f"{catalogdb._ro_uri(db)!r}, uri=True" if readonly else repr(db)
    wait = f"time.sleep({hold_s})" if hold_s else "sys.stdin.readline()"
    code = (f"import sqlite3, sys, time\nc = sqlite3.connect({target})\nc.execute('SELECT COUNT(*) FROM jobs').fetchone()\n"
            f"print('ready', flush=True)\n{wait}\nc.close()\n")
    pr = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert pr.stdout.readline().strip() == "ready"
    return pr


def test_a_wal_catalog_held_by_another_process_is_not_written(tmp_path, monkeypatch):
    """Network FS, catalog in WAL, a second process holding it: reads work, a write waits for the switch
    (SWITCH_WAIT_S) and is refused - naming the holder - with nothing written; further writes are refused at once."""
    p = _wal_project(tmp_path / "prj", monkeypatch)
    monkeypatch.setattr(catalogdb, "SWITCH_WAIT_S", 1.0)
    h = _holder(p.db_path)
    try:
        q = Project(p.root)                              # opens (the schema is there: nothing to write)
        assert len(q.jobs()) == 5                         # reads work
        t0 = time.monotonic()
        with pytest.raises(catalogdb.CatalogRefused, match="WAL mode on a network file system" + ("" if os.name == "nt" else f".*pid {h.pid}")):
            q.new_job("Import", {}, [], "refused")
        assert 0.9 < time.monotonic() - t0 < 10
        t0 = time.monotonic()
        with pytest.raises(catalogdb.CatalogRefused):
            q.update_params(q.job(1), x=1)
        assert time.monotonic() - t0 < 0.5                # (refused at once now)
        assert "WAL" in catalogdb.write_refusal(p.root)   # (the dashboard's banner / queue see it)
        assert _mode(p.db_path) == "wal" and len(q.jobs()) == 5 and "x" not in q.job(1).params
        assert not os.path.isdir(os.path.join(p.root, "jobs", "006_import_refused"))
    finally:
        h.communicate("\n", timeout=30)
    catalogdb._walheld.clear()
    catalogdb._refusals.clear()
    j = q.new_job("Import", {}, [], "after")              # the holder gone: switched, written
    assert _mode(p.db_path) == "delete" and q.job(j.id).label == "after" and len(q.jobs()) == 6
    from celeris import audit
    assert audit.verify(q)["ok"]


def test_a_sole_process_switches_at_once(tmp_path, monkeypatch):
    """No other process holds the catalog: the switch to the rollback journal needs no wait - a write that finds the
    catalog still in WAL switches it at its first try, never backing off, and the whole takes about what the same open
    and write take with no switch to make. (It was an absolute 2 s: 2.03 s on a loaded GPU shard of our cluster; then
    3x the no-switch time + 1 s: 2.10 s against 0.04 s on a workstation running a full suite beside other jobs - the
    switch's checkpoint and syncs on a busy disk. A wait is now seen where it happens: every sleep of this thread.)"""
    import threading
    p = _wal_project(tmp_path / "prj", monkeypatch)
    waiting, tries, slept = [], [], []
    me, real_sleep = threading.get_ident(), time.sleep

    def spy_sleep(s):
        if threading.get_ident() == me:
            slept.append(s)
        return real_sleep(s)
    switch, wait_switch = catalogdb._switch, catalogdb._wait_switch

    def spy_switch(c, want, *a, **k):
        got = switch(c, want, *a, **k)
        if waiting:
            tries.append(got)
        return got

    def spy_wait(*a, **k):
        waiting.append(1)
        try:
            return wait_switch(*a, **k)
        finally:
            waiting.pop()
    monkeypatch.setattr(catalogdb, "_switch", spy_switch)
    monkeypatch.setattr(catalogdb, "_wait_switch", spy_wait)
    monkeypatch.setattr(time, "sleep", spy_sleep)
    t0 = time.monotonic()
    q = Project(p.root)
    q.new_job("Import", {}, [], "b")
    dt = time.monotonic() - t0
    monkeypatch.setattr(time, "sleep", real_sleep)
    assert all(t == "delete" for t in tries), tries       # (each failed try is followed by a back-off sleep)
    assert not slept, slept                               # no back-off, no poll: nothing waited for
    assert _mode(p.db_path) == "delete" and not catalogdb.migration_pending(p.db_path)
    t0 = time.monotonic()                                 # no other wait either: the same open and write with no
    Project(p.root).new_job("Import", {}, [], "c")        # switch to make, timed on the same machine now (a wait
    assert dt < 3 * (time.monotonic() - t0) + 5.0, dt     # inside SQLite: its busy handler; the first back-off of a
                                                          # failed switch alone is 0.05 s, seen above)
    assert not os.path.exists(p.db_path + "-wal") and len(q.jobs()) == 7


def test_a_wal_catalog_held_by_readers_switches_when_they_close(tmp_path, monkeypatch):
    """Readers only (read-only connections of two processes): the write waits, they close, it switches and writes."""
    p = _wal_project(tmp_path / "prj", monkeypatch)
    monkeypatch.setattr(catalogdb, "SWITCH_WAIT_S", 30.0)
    hs = [_holder(p.db_path, readonly=True, hold_s=1.5), _holder(p.db_path, readonly=True, hold_s=2.5)]
    t0 = time.monotonic()
    j = p.new_job("Import", {}, [], "waited")
    dt = time.monotonic() - t0
    for h in hs:
        h.wait(timeout=30)
    assert 1.0 < dt < 20 and _mode(p.db_path) == "delete" and p.job(j.id).label == "waited"
    assert not catalogdb.check(p.db_path, full=True)


def test_copies_start_in_the_rollback_journal(tmp_path, monkeypatch):
    """copy_catalog / backup-catalog --to / copy-project: a copy of a WAL catalog is written in the rollback journal
    (a .backup inherits WAL from the source's header), consistent, with the audit chain verifying."""
    p = _wal_project(tmp_path / "src", monkeypatch)
    raw = str(tmp_path / "raw.db")                       # (what sqlite3's .backup alone gives)
    s, d = sqlite3.connect(p.db_path), sqlite3.connect(raw)
    s.backup(d)
    s.close()
    assert d.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    d.close()
    out = catalogdb.copy_catalog(p.db_path, str(tmp_path / "one.db"))
    assert _mode(out) == "delete"
    from celeris import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["copy-project", p.root, str(tmp_path / "dst"), "--data", "none"])
    assert e.value.code == 0
    dst = str(tmp_path / "dst")
    assert catalogdb.journal_mode(os.path.join(dst, "project.db")) == "delete"
    assert not os.path.exists(os.path.join(dst, "project.db-wal")) and not os.path.exists(os.path.join(dst, "backups"))
    q = Project(dst)
    assert len(q.jobs()) == 5 and q.job(3).name == p.job(3).name
    from celeris import audit
    assert audit.verify(q)["ok"]
    with pytest.raises(FileExistsError):
        catalogdb.copy_project(p.root, dst)
    with pytest.raises(ValueError, match="inside"):
        catalogdb.copy_project(p.root, os.path.join(p.root, "jobs", "sub"))
    j = p.new_job("Import", {}, [], "busy")              # (running: this process)
    os.makedirs(os.path.join(p.root, "data", f"{j.id:03d}"))
    with pytest.raises(RuntimeError, match="running, queued or waiting"):
        catalogdb.copy_project(p.root, str(tmp_path / "dst2"))
    assert not os.path.exists(str(tmp_path / "dst2"))
    r = catalogdb.copy_project(p.root, str(tmp_path / "dst2"), data="link", force=True, log=lambda *a: None)
    q2 = Project(str(tmp_path / "dst2"))
    assert r["cancelled"] == [j.name] and q2.job(j.id).status == "cancelled" and p.job(j.id).status == "running"
    link = os.path.join(q2.root, "data", f"{j.id:03d}")
    assert os.path.islink(link) and not os.path.islink(os.path.join(q2.root, "data"))   # (new jobs: folders of their own)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_one_waiter_per_machine(tmp_path, monkeypatch):
    """While one process (or thread) waits for the switch, another one's write is refused at once (both waiting would
    hold the file against each other's switch)."""
    p = _wal_project(tmp_path / "prj", monkeypatch)
    h = _holder(p.db_path)
    lk = catalogdb._waiter_lock(os.path.abspath(p.db_path))
    try:
        assert lk is not None
        t0 = time.monotonic()
        with pytest.raises(catalogdb.CatalogRefused, match="being switched"):
            p.new_job("Import", {}, [], "x")
        assert time.monotonic() - t0 < 1.0 and _mode(p.db_path) == "wal"
    finally:
        lk.close()
        h.communicate("\n", timeout=30)


def test_statement_classification():
    w = catalogdb._writes
    assert w("insert into t values (1)") and w("  -- note\n REPLACE INTO t VALUES (1)") and w("/* x */ update t set a=1")
    assert w("WITH x AS (SELECT 1)\nINSERT INTO t SELECT * FROM x") and w("PRAGMA optimize") and w("pragma user_version=3")
    assert w("BEGIN IMMEDIATE") and w("PRAGMA wal_checkpoint(TRUNCATE)")
    assert not w("SELECT * FROM jobs") and not w("PRAGMA busy_timeout=100") and not w("PRAGMA table_info(jobs)")
    assert not w("WITH x AS (SELECT 1) SELECT * FROM x") and not w("PRAGMA journal_mode") and not w("PRAGMA data_version")


# ---------------------------------------------------------------------------------------------- backups
def test_backup_is_consistent_rotated_and_counted(tmp_path, monkeypatch):
    p, imp, ex = _project(tmp_path / "prj", n_jobs=3, n_chunks=50)
    b = catalogdb.backup(p.root)
    assert b and os.path.basename(b).startswith("project-") and not catalogdb.check(b)
    c = sqlite3.connect(b)
    assert c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 50
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    c.close()
    d = catalogdb.backup_dir(p.root)
    assert not [n for n in os.listdir(d) if ".part" in n]
    from celeris import audit                            # the backup's audit chain verifies (a page copy)
    q = tmp_path / "restored"
    q.mkdir()
    shutil.copyfile(b, q / "project.db")
    ver = audit.verify(Project(str(q)), anchors=False)
    assert ver["ok"] and ver["entries"] >= len(p.jobs())
    # rotation: the newest 24, plus the newest of each of the last 7 days
    now = time.time()
    for h in range(3, 24 * 10, 3):                       # every 3 h for 10 days
        shutil.copyfile(b, os.path.join(d, time.strftime("project-%Y%m%d-%H%M.db", time.localtime(now - h * 3600))))
    catalogdb.prune(p.root)
    have = catalogdb.backups(p.root)
    assert len(have) <= catalogdb.KEEP_RECENT + catalogdb.KEEP_DAYS + 1
    days = {time.strftime("%Y%m%d", time.localtime(t)) for t, _ in have}
    assert len(days) >= catalogdb.KEEP_DAYS and all(now - t < 8 * 86400 for t, _ in have)
    # after a job: one backup at most every AFTER_JOB_S (the tests' default: automatic backups off)
    monkeypatch.setenv("CELERIS_CATALOG_BACKUPS", "on")
    shutil.rmtree(d)
    p.set_status(p.job(ex[0].id), "finished", {})
    assert len(catalogdb.backups(p.root)) == 1
    p.set_status(p.job(ex[1].id), "finished", {})
    assert len(catalogdb.backups(p.root)) == 1                # (rate-limited)
    from celeris import storage
    r = storage._measure(p, {})
    assert r["kinds"]["backups"] > 0 and r["backups"] == r["kinds"]["backups"]


def test_backups_in_one_second_never_replace_each_other(tmp_path, monkeypatch):
    """Two backups in the same second (a pre-repair snapshot just after the last good one) both stay, named -2 after
    the first, and the listing orders them newest first with the older minute-named ones after."""
    p, imp, ex = _project(tmp_path / "prj", n_jobs=2, n_chunks=5)
    orig, now = time.strftime, time.localtime()                  # (every name in the same second)
    monkeypatch.setattr(catalogdb.time, "strftime", lambda fmt, t=None: orig(fmt, now if t is None else t))
    b1 = catalogdb.backup(p.root)
    with p._db() as c:
        c.execute("UPDATE jobs SET label='changed'")
    b2 = catalogdb.backup(p.root)
    b3 = catalogdb.backup(p.root)
    assert len({b1, b2, b3}) == 3 and all(os.path.exists(b) for b in (b1, b2, b3))
    assert os.path.basename(b2) == os.path.basename(b1)[:-3] + "-2.db" and b3.endswith("-3.db")
    with sqlite3.connect(b1) as c:
        assert "changed" not in {r[0] for r in c.execute("SELECT label FROM jobs")}
    old = os.path.join(catalogdb.backup_dir(p.root), "project-20200101-1200.db")
    shutil.copyfile(b1, old)
    assert [x for _, x in catalogdb.backups(p.root)] == [b3, b2, b1, old]


def test_minute_named_backups_keep_their_minute(tmp_path):
    """An older minute-named backup (project-YYYYmmdd-HHMM.db) is read as that minute: strptime's seconds format
    also takes "1234" as 12:03:04, which put 12:34 before a 12:20:00 backup of the same day (repair took the older
    copy, prune kept the wrong one of a day)."""
    d = catalogdb.backup_dir(str(tmp_path))
    os.makedirs(d)
    for n in ("project-20261206-1234.db", "project-20261206-122000.db", "project-20261206-1234-2.db"):
        open(os.path.join(d, n), "wb").close()
    k = catalogdb._backup_key(os.path.join(d, "project-20261206-1234.db"))
    assert time.localtime(k[0])[3:6] == (12, 34, 0) and k[1] == 0
    assert catalogdb._backup_key(os.path.join(d, "project-20261206-1234-2.db"))[1] == 2
    assert [os.path.basename(x) for _, x in catalogdb.backups(str(tmp_path))] == [
        "project-20261206-1234-2.db", "project-20261206-1234.db", "project-20261206-122000.db"]


# ---------------------------------------------------------------------------------------------- damage and repair
def _damage(p, what=("chunks",)):
    """Zero B-tree pages of the catalog: a chunks leaf in the middle, the jobs table's leaves, the jobs name index."""
    db = p.db_path
    c = sqlite3.connect(db)
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()
    out = []
    if "chunks" in what:
        pages, ps = _pages(db, os.path.join("Particles", "m0").encode())
        assert len(pages) > 4
        out.append(pages[len(pages) // 2])
        _zero_page(db, pages[len(pages) // 2], ps)
    if "jobs" in what:
        pages, ps = _pages(db, b"_extract_e")
        for pg in pages:
            _zero_page(db, pg, ps)
            out.append(pg)
    if "index" in what:
        pages, ps = _pages(db, b"_extract_e", kinds=(0x0A,))
        for pg in pages:
            _zero_page(db, pg, ps)
            out.append(pg)
    return out


@pytest.mark.parametrize("how", ["salvage", "recover"])
def test_damaged_catalog_refuses_writes_and_is_repaired(tmp_path, monkeypatch, how):
    if how == "salvage":
        monkeypatch.setattr(catalogdb, "_sqlite_cli", lambda: None)
    elif catalogdb._sqlite_cli() is None:
        pytest.skip("no sqlite3 program with .recover here")
    p, imp, ex = _project(tmp_path / "prj")
    bk = catalogdb.backup(p.root)
    with p._db() as c:                                   # rows added after the backup
        c.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                  (ex[1].id, 1, "particles", "data/late.mrcs", 1, 64, 1.0, time.time()))
    open(os.path.join(p.root, "data", "late.mrcs"), "wb").close()
    with sqlite3.connect(bk) as c:
        before = {(r[0], r[1]) for r in c.execute("SELECT job_id, movie_id FROM chunks")}
    n_jobs = len(p.jobs())
    _damage(p, ("chunks", "jobs", "index"))
    catalogdb._opened.clear()
    assert catalogdb.check_on_open(p.root)               # quick_check finds it, records it
    assert catalogdb.damaged(p.root)
    p2 = Project(p.root)                                 # still opens
    with pytest.raises(catalogdb.CatalogRefused, match="damaged"):
        p2.new_job("Import", {}, [], "refused")
    assert "damaged" in catalogdb.status(p.root)["refusal"]

    rep = catalogdb.repair(p.root, wait_s=1, log=lambda *a: None)
    assert rep["status"] == "repaired", rep
    assert rep["how"] == ("row-by-row salvage" if how == "salvage" else "sqlite3 .recover")
    assert not catalogdb.check(p.db_path, full=True) and not catalogdb.damaged(p.root)
    aside = os.path.join(p.root, rep["aside"])
    assert os.path.exists(os.path.join(aside, "project.db")) and os.path.exists(os.path.join(aside, "repair.json"))
    assert os.path.exists(os.path.join(aside, "replaced", "project.db"))      # the damaged file: renamed, kept
    p3 = Project(p.root)
    assert len(p3.jobs()) == n_jobs                      # (rows from job.json / the backup)
    with p3._db() as c:
        after = {(r[0], r[1]) for r in c.execute("SELECT job_id, movie_id FROM chunks")}
    assert before <= after                               # every row the backup held is back
    assert rep["filled"] and rep["filled"]["rows"].get("chunks", 0) > 0
    j = p3.new_job("Import", {}, [], "after-repair")     # writes again
    assert p3.job(j.id).label == "after-repair"
    assert os.path.exists(os.path.join(catalogdb.backup_dir(p.root), "repairs.jsonl"))
    # the audit trail: the repair is an entry of its own, with the chain's check as it was found (entries lost with
    # the damaged pages are a gap it reports), and the head anchored again; no earlier entry is changed
    from celeris import audit
    e = audit.entries(p3, action="catalog.repaired")
    assert len(e) == 1 and e[0]["details"]["chain"] == rep["audit"]
    assert rep["audit"]["ok"] or rep["audit"]["problems"]
    with sqlite3.connect(bk) as c:                       # every entry the backup held is back, unchanged
        old = {r[0]: r[1] for r in c.execute("SELECT seq, hash FROM audit")}
    with p3._db() as c:
        now = {r[0]: r[1] for r in c.execute("SELECT seq, hash FROM audit")}
    assert all(now.get(k) == v for k, v in old.items())
    anc = open(os.path.join(p.root, "audit", "anchors.jsonl"), encoding="utf-8").read().splitlines()
    assert json.loads(anc[-1])["why"] == "catalog.repaired"


def test_repair_of_a_sound_catalog_changes_nothing(tmp_path):
    p, _, _ = _project(tmp_path / "prj", n_jobs=2, n_chunks=20)
    catalogdb.mark_damaged(p.root, ["a transient read error"], "test")
    rep = catalogdb.repair(p.root, wait_s=1, log=lambda *a: None)
    assert rep["status"] == "intact" and not catalogdb.damaged(p.root)
    assert len(p.jobs()) == 2


def test_repair_waits_for_other_holders(tmp_path, monkeypatch):
    p, _, _ = _project(tmp_path / "prj", n_jobs=2, n_chunks=20)
    monkeypatch.setattr(catalogdb, "holders", lambda db: [424242])
    with pytest.raises(catalogdb.CatalogBusy):
        catalogdb.repair(p.root, wait_s=0.2, log=lambda *a: None)
    assert not os.path.exists(os.path.join(p.root, catalogdb.REPAIRING))


def test_rebuild_from_the_folders(tmp_path):
    p, imp, ex = _project(tmp_path / "prj", n_jobs=3, n_chunks=40)
    from celeris.tables import ShardedTable
    import numpy as np
    t = ShardedTable(os.path.join(ex[0].path, "particles"))      # a particle table for the chunks rows
    mids = p.movies()["id"].astype(int).to_numpy()[:5]
    for m in mids:
        t.append(int(m), dict(uid=np.arange(3, dtype=np.int64), x_a=np.zeros(3, np.float32)))
    t.close()
    n = len(p.jobs())
    os.remove(p.db_path)
    for s in ("-wal", "-shm"):
        if os.path.exists(p.db_path + s):
            os.remove(p.db_path + s)
    rep = catalogdb.rebuild(str(tmp_path / "prj"), log=lambda *a: None, wait_s=0.5)
    assert rep["status"] == "rebuilt" and rep["rows"]["jobs"] == n and rep["rows"]["movies"] == 40
    assert rep["rows"]["chunks"] == 5 and any("stars" in x for x in rep["not_rebuilt"])
    q = Project(str(tmp_path / "prj"))
    assert q.job(ex[0].id).name == ex[0].name and q.job(ex[0].id).status == "finished"
    assert any("audit trail" in x for x in rep["not_rebuilt"])
    from celeris import audit                            # a new chain, beginning with the rebuild, says so
    acts = [e["action"] for e in audit.entries(q)]
    assert acts[:2] == ["audit.started", "catalog.rebuilt"] and audit.verify(q)["ok"]


# ---------------------------------------------------------------------------------------------- writer lease
def test_a_dashboard_on_another_machine_owns_the_writes(tmp_path, network, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    catalogdb.release_lease(p.root)                      # (a process of this machine that holds no writer lease)
    rec = dict(host="other-node", pid=1234, start=None, url="http://other-node:8765/project", beat=time.time())
    with open(os.path.join(p.root, catalogdb.OWNER), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    catalogdb._refusals.clear()
    assert len(p.jobs()) == 0                            # reads work
    with pytest.raises(catalogdb.CatalogRefused, match="other-node"):
        p.new_job("Import", {}, [], "x")
    assert catalogdb.hold(p.root) is False               # this dashboard does not take it over
    monkeypatch.setenv("CELERIS_CATALOG_LEASE", "off")
    catalogdb._refusals.clear()
    p.new_job("Import", {}, [], "override")
    monkeypatch.delenv("CELERIS_CATALOG_LEASE")
    rec["beat"] = time.time() - catalogdb.OWNER_STALE_S - 5     # gone: taken for stale
    with open(os.path.join(p.root, catalogdb.OWNER), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    catalogdb._refusals.clear()
    p.new_job("Import", {}, [], "stale-owner")
    assert catalogdb.hold(p.root, "http://here:1/project")      # now this one
    assert catalogdb.owner(p.root)["host"] == socket.gethostname()
    assert not catalogdb.write_refusal(p.root)
    catalogdb.release(p.root)
    assert catalogdb.owner(p.root) is None


def test_same_machine_writers_are_allowed(tmp_path, network):
    p = Project(str(tmp_path / "prj"))
    assert catalogdb.hold(p.root, "http://here:1/project")
    other = dict(catalogdb.owner(p.root), pid=os.getppid())     # another dashboard of this machine: live
    with open(os.path.join(p.root, catalogdb.OWNER), "w", encoding="utf-8") as f:
        json.dump(other, f)
    catalogdb._refusals.clear()
    p.new_job("Import", {}, [], "same-host")             # (SQLite's locks hold on one machine)
    assert catalogdb.hold(p.root) is True


OTHER_MACHINE = """
import socket, sys
socket.gethostname = lambda: sys.argv[2]               # (a process of the machine named)
from celeris import catalogdb
catalogdb.on_network = lambda p: True
from celeris.project import Project
p = Project(sys.argv[1])
try:
    p.new_job("Import", {}, [], "from-" + sys.argv[2])
    print("WROTE")
except catalogdb.CatalogRefused as e:
    print("REFUSED", e)
"""


def _as_machine(root, host):
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""), CELERIS_DEVICE="cpu")
    r = subprocess.run([sys.executable, "-c", OTHER_MACHINE, root, host], env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip().splitlines()[-1]


def test_writers_of_another_machine_are_refused_by_the_writer_lease(tmp_path, network):
    """With no dashboard, processes of two machines writing one catalog on a network file system whose locks are
    per machine would corrupt it in seconds. The first write takes the project's writer lease for this
    machine; a process of another machine is refused (reads work) until the lease is released or has lapsed."""
    here = socket.gethostname()
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "here")
    rec = catalogdb.writer_lease(p.root)
    assert rec["host"] == here and os.getpid() in [h["pid"] for h in rec["holders"]]
    out = _as_machine(p.root, "node-b")
    assert out.startswith("REFUSED") and here in out, out
    assert sorted(p.jobs()["label"]) == ["here"]
    assert _as_machine(p.root, here) == "WROTE"                  # a process of this machine joins, and leaves at its end
    assert [h["pid"] for h in catalogdb.writer_lease(p.root)["holders"]] == [os.getpid()]
    catalogdb.release_lease(p.root)                               # this machine's last writer is done: no lease
    assert catalogdb.writer_lease(p.root) is None
    assert _as_machine(p.root, "node-b") == "WROTE"
    assert catalogdb.writer_lease(p.root) is None                 # (node-b's only writer ended)
    stale = dict(host="node-c", user="u", holders=[dict(pid=7, start=None)], since=0,
                 beat=time.time() - catalogdb.WRITER_STALE_S - 5)
    with open(os.path.join(p.root, catalogdb.WRITER), "w", encoding="utf-8") as f:
        json.dump(stale, f)
    catalogdb._refusals.clear()
    p.new_job("Import", {}, [], "after-lapse")                    # a lapsed lease of another machine: taken over
    assert catalogdb.writer_lease(p.root)["host"] == here
    catalogdb.release_lease(p.root)
    with open(os.path.join(p.root, catalogdb.WRITER), "w", encoding="utf-8") as f:
        json.dump(dict(stale, beat=time.time()), f)
    catalogdb._refusals.clear()
    with pytest.raises(catalogdb.CatalogRefused, match="node-c"):
        p.new_job("Import", {}, [], "refused")
    assert "node-c" in catalogdb.write_refusal(p.root)
    os.remove(os.path.join(p.root, catalogdb.WRITER))
    catalogdb._refusals.clear()
    p.new_job("Import", {}, [], "holder")                 # the lease comes before another machine's dashboard: its
    with open(os.path.join(p.root, catalogdb.OWNER), "w", encoding="utf-8") as f:     # holder goes on writing, the
        json.dump(dict(host="node-d", pid=1, start=None, url="", beat=time.time()), f)  # dashboard waits (a holder
    catalogdb._refusals.clear()                           # giving it up mid-transaction would let two machines write)
    p.new_job("Import", {}, [], "still-holder")
    assert _as_machine(p.root, "node-d").startswith("REFUSED")
    catalogdb.release(p.root)                             # (a dashboard that stops serving drops its lease too)
    catalogdb.release_lease(p.root)
    assert catalogdb.writer_lease(p.root) is None
    catalogdb._refusals.clear()
    with pytest.raises(catalogdb.CatalogRefused, match="node-d"):    # without the lease: that dashboard's
        p.new_job("Import", {}, [], "refused-too")
    assert catalogdb.take_lease(p.root) and catalogdb.writer_lease(p.root) is None   # (and no lease taken past it)
    os.remove(os.path.join(p.root, catalogdb.OWNER))
    catalogdb._refusals.clear()
    assert sorted(p.jobs()["label"]) == sorted(["after-lapse", "from-node-b", "from-" + here, "here", "holder",
                                                "still-holder"])
    assert not glob.glob(os.path.join(p.root, catalogdb.WRITER + ".*"))   # (no set-aside or temporary file left)


def test_a_dashboard_that_stops_serving_drops_its_lease_once_idle(tmp_path, network, monkeypatch):
    """A dashboard that stops serving a project gives its writer lease up - not at once (one of its requests may still
    be in a transaction, and another machine taking the lease then would write beside it) but at the first beat after
    a beat's time without a write."""
    monkeypatch.setattr(catalogdb, "OWNER_BEAT_S", 0.2)
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "a")
    assert catalogdb.writer_lease(p.root)
    catalogdb.release(p.root)
    assert catalogdb.writer_lease(p.root)                          # (still held right after)
    end = time.time() + 10
    while catalogdb.writer_lease(p.root) and time.time() < end:
        time.sleep(0.05)
    assert catalogdb.writer_lease(p.root) is None


def test_the_writer_lease_is_only_for_network_file_systems(tmp_path, monkeypatch):
    monkeypatch.setattr(catalogdb, "on_network", lambda p: False)
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "a")
    assert catalogdb.writer_lease(p.root) is None


# ---------------------------------------------------------------------------------------------- chained cluster jobs
def test_chain_member_finished_from_the_nodes_copy(tmp_path, monkeypatch):
    """A cluster job running VolumeTools -> MaskCreate: the node's copy says the first finished - it is finished here
    at once (cluster_state ended), the second stays running, and a local job queued on the first may start."""
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setattr(cluster, "_lease", lambda project, now=None: True)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, dict(name="fake", kind="slurm", queue="gpu", python="python", poll_s=5))
    vt = p.new_job("VolumeTools", dict(lane=dict(name="fake")), [], "a")
    m1 = p.new_job("MaskCreate", dict(lane=dict(name="fake"), map=vt.id), [vt], "b")
    for j in (vt, m1):
        p.update_params(j, run_device="cluster", cluster_id="4242", cluster_state="running", cluster_lane="fake",
                        cluster_head=vt.id, cluster_chain=[vt.id, m1.id], cluster_submitted=time.time())
        p.set_status(p.job(j.id), "running")
    later = p.new_job("MaskCreate", dict(map=vt.id), [vt], "local")
    p.set_status(later, "queued")
    d = cluster.cluster_dir(p.job(vt.id))
    os.makedirs(d, exist_ok=True)
    snap = os.path.join(d, "progress.db")
    cluster._copy_catalog(p.db_path, snap)
    c = sqlite3.connect(snap)
    c.execute("UPDATE jobs SET status='finished' WHERE id=?", (vt.id,))
    c.commit()
    c.close()
    assert scheduler.next_job(p, where="local") is None or scheduler.next_job(p, where="local").id != later.id
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"4242": dict(state="running", where="node1")})
    cluster.poll(p, force=True, log=lambda *a: None)
    v, m = p.job(vt.id), p.job(m1.id)
    assert v.status == "finished" and v.params["cluster_state"] == "ended"
    assert m.status == "running" and m.params["cluster_state"] == "running"
    nxt = scheduler.next_job(p, where="local")
    assert nxt is not None and nxt.id == later.id
    cluster.poll(p, force=True, log=lambda *a: None)          # followed on through the member still running
    assert p.job(m1.id).status == "running" and p.job(vt.id).status == "finished"


def test_summary_is_written_before_the_status(tmp_path, monkeypatch):
    """On a cluster node (a private catalog copy) Project.set_status writes summary.json before the row says finished:
    the node publishes its copy at any moment, and a job seen finished there has its summary."""
    p0 = Project(str(tmp_path / "prj"))
    j = p0.new_job("Import", {}, [], "a")
    copy = str(tmp_path / "node.db")
    cluster._copy_catalog(p0.db_path, copy)
    monkeypatch.setenv("CELERIS_CATALOG", copy)
    monkeypatch.setenv("CELERIS_CATALOG_ROOT", p0.root)
    p = Project(p0.root)
    assert p.remote
    j = p.job(j.id)
    seen = []
    orig = Project.write_summary

    def spy(self, job, summary):
        with self._db() as c:
            seen.append(c.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0])
        return orig(self, job, summary)
    monkeypatch.setattr(Project, "write_summary", spy)
    p.set_status(j, "finished", dict(movies=1))
    assert seen == ["running"] and p.job(j.id).status == "finished"


def test_salvage_past_a_damaged_first_page(tmp_path):
    """The row-by-row salvage goes on past a damaged first leaf page (rowids probed from 0 up)."""
    db = str(tmp_path / "t.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE t (a INTEGER, b TEXT)")
    c.executemany("INSERT INTO t VALUES (?, ?)", [(i, "y" * 200) for i in range(2000)])
    c.commit()
    c.close()
    pages, ps = _pages(db, b"y" * 50)
    _zero_page(db, pages[0], ps)
    c = sqlite3.connect(db)
    rows = catalogdb._salvage_table(c, "t", ["a", "b"])
    c.close()
    assert 1500 < len(rows) < 2000 and rows[-1][0] == 1999


def test_two_repairs_never_both_take_the_marker(tmp_path, monkeypatch):
    """A second repair that looks while the first has created the marker but not yet written its record read it empty,
    took it for a dead repair's, removed it and made its own: both went on to build and swap catalogs. The second
    look comes exactly in that window here (from the first's json.dump of its record)."""
    root = str(tmp_path / "prj")
    os.makedirs(root)
    monkeypatch.setattr(catalogdb, "CLAIM_WAIT_S", 0.3, raising=False)
    dump, second = json.dump, []

    def dump_and_look(obj, f, *a, **kw):
        if not second and isinstance(obj, dict) and obj.get("pid") == os.getpid():
            second.append("looked")
            try:
                catalogdb._claim(root)
                second.append("took it")
            except catalogdb.CatalogBusy as e:
                second.append(str(e))
        return dump(obj, f, *a, **kw)
    monkeypatch.setattr(catalogdb.json, "dump", dump_and_look)
    catalogdb._claim(root)
    monkeypatch.setattr(catalogdb.json, "dump", dump)
    assert second[:1] == ["looked"] and "took it" not in second, second
    assert catalogdb._read_json(os.path.join(root, catalogdb.REPAIRING))["pid"] == os.getpid()
    catalogdb._unclaim(root)
    assert not os.path.exists(os.path.join(root, catalogdb.REPAIRING))


def test_a_repairs_staged_catalog_left_in_the_root_is_moved_to_the_backups(tmp_path):
    """A repair that dies mid-swap leaves project.db.new<pid> (a full catalog copy) in the project's root;
    the next swap moves it into its backups folder (editors only), never deletes it."""
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "a")
    left = os.path.join(p.root, catalogdb.DB_NAME + ".new99999")
    catalogdb.copy_catalog(p.db_path, left)
    fresh = str(tmp_path / "fresh.db")
    catalogdb.copy_catalog(p.db_path, fresh)
    aside = catalogdb._new_aside(p.root, "repair")
    catalogdb._swap(p.root, fresh, aside, log=lambda *a: None)
    assert not glob.glob(os.path.join(p.root, catalogdb.DB_NAME + ".new*"))
    assert os.path.isfile(os.path.join(aside, "replaced", catalogdb.DB_NAME + ".new99999"))
    assert list(p.jobs()["label"]) == ["a"]


def test_one_repair_at_a_time(tmp_path):
    p, _, _ = _project(tmp_path / "prj", n_jobs=2, n_chunks=10)
    with open(os.path.join(p.root, catalogdb.REPAIRING), "w", encoding="utf-8") as f:
        json.dump(dict(host=socket.gethostname(), pid=os.getppid(), start=None, time=time.time()), f)
    with pytest.raises(catalogdb.CatalogBusy, match="another repair"):
        catalogdb.repair(p.root, wait_s=0.2, log=lambda *a: None)
    assert os.path.exists(os.path.join(p.root, catalogdb.REPAIRING))      # (the other's marker stays)
    os.remove(os.path.join(p.root, catalogdb.REPAIRING))
    a = catalogdb._new_aside(p.root, "damaged")
    b = catalogdb._new_aside(p.root, "damaged")
    assert a != b and os.path.isdir(a) and os.path.isdir(b)


def test_a_repair_marker_of_another_machine_lapses_without_its_beat(tmp_path, monkeypatch):
    """A repair killed on one machine leaves its marker; writes from another machine are not refused for 24 h,
    and a repair there can take it over. A running repair renews its marker every OWNER_BEAT_S; another
    machine's marker without a beat for REPAIR_STALE_S is a dead repair's."""
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "a")
    marker = os.path.join(p.root, catalogdb.REPAIRING)

    def put(age):
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(dict(host="node-that-crashed", pid=4242, start=None, time=time.time() - age), f)
        catalogdb._refusals.clear()
    put(60)                                                    # (young: a repair that may still run)
    with pytest.raises(catalogdb.CatalogRefused, match="lapses"):
        p.new_job("Import", {}, [], "refused")
    with pytest.raises(catalogdb.CatalogBusy, match="lapses"):
        catalogdb.repair(p.root, wait_s=0.2, log=lambda *a: None)
    put(3600)                                                  # (an hour without a beat: a dead repair's)
    p.new_job("Import", {}, [], "after")
    assert catalogdb.repair(p.root, wait_s=0.2, log=lambda *a: None)["status"] == "intact"
    assert not os.path.exists(marker)
    monkeypatch.setattr(catalogdb, "OWNER_BEAT_S", 0.05)      # a running repair's marker is renewed
    catalogdb._claim(p.root)
    t0 = catalogdb._read_json(marker)["beat"]
    end = time.time() + 10
    while catalogdb._read_json(marker)["beat"] == t0 and time.time() < end:
        time.sleep(0.02)
    assert catalogdb._read_json(marker)["beat"] > t0
    catalogdb._unclaim(p.root)
    assert not os.path.exists(marker) and not catalogdb._marker_beats


def test_a_commit_during_a_backup_is_backed_up_next_time(tmp_path, monkeypatch):
    """if_changed compares the catalog's time with the backup file's; a backup file stamped after the snapshot's check
    and copy would take a commit in that window as backed up. The backup file carries the catalog's time at the
    snapshot's start."""
    p = Project(str(tmp_path / "prj"))
    p.new_job("Import", {}, [], "before")
    real = shutil.copyfile

    def slow_copy(a, b, *k, **kw):
        if os.path.basename(b).startswith(".project-"):        # (the copy into backups/: after the snapshot)
            Project(p.root).new_job("Import", {}, [], "during")
            time.sleep(1.1)
        return real(a, b, *k, **kw)
    monkeypatch.setattr(catalogdb.shutil, "copyfile", slow_copy)
    first = catalogdb.backup(p.root)
    monkeypatch.setattr(catalogdb.shutil, "copyfile", real)
    assert first and "during" not in [r[0] for r in sqlite3.connect(first).execute("SELECT label FROM jobs")]
    gc.collect()                                     # (the writer's connection closed and the log checkpointed now,
    c = sqlite3.connect(p.db_path)                   # not between the backups below: a checkpoint moves the file's
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")     # time, as a commit does)
    c.close()
    time.sleep(1.1)
    second = catalogdb.backup(p.root, if_changed=True)
    assert second and "during" in [r[0] for r in sqlite3.connect(second).execute("SELECT label FROM jobs")]
    time.sleep(1.1)
    assert catalogdb.backup(p.root, if_changed=True) is None   # (unchanged since: no backup)


def test_a_finished_cluster_head_keeps_its_folder_while_its_chain_runs(tmp_path):
    p = Project(str(tmp_path / "prj"))
    vt = p.new_job("VolumeTools", {}, [], "a")
    m1 = p.new_job("MaskCreate", {}, [vt], "b")
    for j in (vt, m1):
        p.update_params(j, run_device="cluster", cluster_id="9", cluster_head=vt.id, cluster_chain=[vt.id, m1.id])
    p.set_status(p.job(vt.id), "finished", {})
    p.set_status(p.job(m1.id), "running")
    with pytest.raises(ValueError, match="cluster folder"):
        p.rename(vt.id, "new")
    p.set_status(p.job(m1.id), "finished", {})
    assert p.rename(vt.id, "new").label == "new"


def test_dashboard_banner_and_repair_button(tmp_path):
    """The dashboard: a damaged catalog shows in /api/project's `catalog` note (the banner), and POST
    /api/project/catalog/repair mends it."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    p, _, ex = _project(tmp_path / "prj", n_jobs=3, n_chunks=600)
    catalogdb.backup(p.root)
    _damage(p, ("chunks",))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    r = c.get("/api/project").json()
    assert r["catalog"] and r["catalog"]["damaged"] and r["catalog"]["repairable"]
    st = c.get("/api/project/catalog").json()
    assert st["damaged"] and st["backups"] >= 1
    rep = c.post("/api/project/catalog/repair", json={"wait_s": 1}).json()
    assert rep["status"] == "repaired", rep
    time.sleep(5.1)                                      # (the note is looked at every 5 s)
    assert c.get("/api/project").json()["catalog"] is None
    assert c.post("/api/project/catalog/check", json={"full": True}).json()["ok"]


# ---------------------------------------------------------------------------------------------- failing writers, recovery
@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in sqlite3 is a shell script")
def test_recover_cli_failing_writer_falls_back(tmp_path, monkeypatch):
    """sqlite3 .recover | sqlite3 dst: a writer that fails (disk full, a statement refused) leaves dst made but short -
    not taken as the recovered catalog (only the reader's exit status was looked at)."""
    exe = tmp_path / "fake_sqlite3"
    exe.write_text('#!/bin/sh\nfor a in "$@"; do [ "$a" = ".recover" ] && { echo "CREATE TABLE t(x);"; exit 0; }; done\n'
                   'cat > /dev/null; : > "$1"; exit 1\n', encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setattr(catalogdb, "_sqlite_cli", lambda: str(exe))
    src, dst = tmp_path / "src.db", tmp_path / "dst.db"
    sqlite3.connect(src).close()
    assert catalogdb._recover_cli(str(src), str(dst), log=lambda *a: None) is False
    assert os.path.exists(dst)                         # (made by the writer: existence said nothing)


@pytest.mark.parametrize("link_error", [None, "EPERM", "EXDEV", "EMLINK"])
def test_swap_never_leaves_the_catalog_missing(tmp_path, monkeypatch, link_error):
    """The repaired file goes over project.db in one rename, the old one kept aside by a hard link: at no rename is
    project.db missing (it was renamed aside first, then the new one in). Where the hard link fails - BeeGFS refuses
    one between folders (EPERM), another file system (EXDEV), a link limit (EMLINK) - the old file is kept by a copy,
    and project.db is still never missing (the old fallback renamed it aside first)."""
    import errno
    from contextlib import closing                       # (Windows replaces no file that is open)
    if link_error:
        def no_link(a, b, *k, **kw):
            raise OSError(getattr(errno, link_error), os.strerror(getattr(errno, link_error)), a, None, b)
        monkeypatch.setattr(os, "link", no_link)
    root = tmp_path / "prj"
    root.mkdir()
    db = root / catalogdb.DB_NAME
    with closing(sqlite3.connect(db)) as c:
        c.execute("CREATE TABLE old(x)")
    new = tmp_path / "new.db"
    with closing(sqlite3.connect(new)) as c:
        c.execute("CREATE TABLE fresh(x)")
    (root / (catalogdb.DB_NAME + "-journal")).write_bytes(b"stale")
    aside = tmp_path / "aside"
    real = os.replace

    def watched(a, b):
        assert os.path.exists(db), f"project.db missing before {a} -> {b}"
        real(a, b)
    monkeypatch.setattr(os, "replace", watched)
    catalogdb._swap(str(root), str(new), str(aside))
    monkeypatch.setattr(os, "replace", real)
    assert (aside / "replaced" / (catalogdb.DB_NAME + "-journal")).exists()   # (before sqlite opens it: it removes it)
    assert not (root / (catalogdb.DB_NAME + "-journal")).exists()
    with closing(sqlite3.connect(db)) as c:
        assert {r[0] for r in c.execute("SELECT name FROM sqlite_master")} == {"fresh"}
    with closing(sqlite3.connect(aside / "replaced" / catalogdb.DB_NAME)) as c:      # the old file kept
        assert {r[0] for r in c.execute("SELECT name FROM sqlite_master")} == {"old"}


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root opens any file")
def test_waiter_lock_on_another_users_file(tmp_path, monkeypatch):
    """The machine-wide waiter file made by another user without write permission for this one (0644 by umask, or
    fs.protected_regular): a lock of this user's own, not a PermissionError out of a catalog write. A new waiter file
    is made 0666, so other users' processes share it."""
    path = tmp_path / "w.switch"
    monkeypatch.setattr(catalogdb, "_waiter_path", lambda key: str(path))
    lk = catalogdb._waiter_lock("k")
    assert lk is not None and (path.stat().st_mode & 0o777) == 0o666
    lk.close()
    path.chmod(0o444)                                  # (as another user's file looks to this one)
    lk = catalogdb._waiter_lock("k")
    assert lk is not None
    assert catalogdb._waiter_lock("k") is None         # (still one waiter at a time among this user's)
    lk.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_waiter_lock_is_never_in_tmpdir(tmp_path, monkeypatch):
    """The WAL switch's waiter file is in this machine's turn folder (TURN_DIR), not $TMPDIR: a batch system gives each
    job its own $TMPDIR (two jobs of a node were two waiters) and on GPFS clusters it is on the parallel file system,
    shared between nodes. Where turns are off (the folder on a network file system) it is beside the catalog; a file
    system without flock gives no waiter lock, never a refusal."""
    import tempfile
    jobtmp = tmp_path / "jobtmp"
    jobtmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(jobtmp))
    monkeypatch.setattr(tempfile, "tempdir", None)          # (gettempdir() reads TMPDIR again)
    turns = tmp_path / "turns"
    monkeypatch.setattr(catalogdb, "TURN_DIR", str(turns))
    on_net = catalogdb.fsinfo.on_network
    monkeypatch.setattr(catalogdb.fsinfo, "on_network",
                        lambda p: str(p).startswith(str(tmp_path / "nfs")) or
                        (not str(p).startswith(str(tmp_path)) and on_net(p)))
    prj = tmp_path / "prj"
    prj.mkdir()
    key = str(prj / catalogdb.DB_NAME)
    lk = catalogdb._waiter_lock(key)
    try:
        assert lk is not None and catalogdb._waiter_lock(key) is None          # (one waiter)
        assert os.path.dirname(catalogdb._waiter_path(key)) == str(turns)
        assert os.path.exists(catalogdb._waiter_path(key))
    finally:
        lk.close()
    assert os.listdir(jobtmp) == [], os.listdir(jobtmp)
    monkeypatch.setattr(catalogdb, "TURN_DIR", str(tmp_path / "nfs" / "turns"))   # turns off: beside the catalog
    lk = catalogdb._waiter_lock(key)
    try:
        assert lk is not None and catalogdb._waiter_path(key) == str(prj / catalogdb.CATALOG_SWITCH)
        assert (prj / catalogdb.CATALOG_SWITCH).exists() and catalogdb._waiter_lock(key) is None
    finally:
        lk.close()
    assert os.listdir(jobtmp) == []
    import fcntl

    def no_flock(f, op):
        raise OSError(38, "Function not implemented")          # (ENOSYS: Lustre mounted without flock)
    monkeypatch.setattr(fcntl, "flock", no_flock)
    lk = catalogdb._waiter_lock(key)
    assert lk is not None
    lk.close()


def test_table_movies_skips_a_foreign_staging_file(tmp_path):
    """A staging file that is not <movie id>.npz is skipped alone: the micrographs staged after it still count (the
    ValueError ended the whole generator, and the backup's picks rows of those micrographs were dropped)."""
    d = tmp_path / "jobs" / "007_pick_x" / "picks"
    (d / "staging").mkdir(parents=True)
    (d / "index.json").write_text(json.dumps(dict(shards=[dict(movies=[1, 2])])), encoding="utf-8")
    for name in ("00000003.npz", "checkpoint.npz", "00000004.npz", "00000005.npz"):
        (d / "staging" / name).write_bytes(b"")
    assert catalogdb._table_movies(str(tmp_path), 7, "picks") == {1, 2, 3, 4, 5}


def test_a_busy_catalog_does_not_fail_a_summary_write(tmp_path, monkeypatch, capsys):
    """write_summary's touch of the catalog row (a hint for the dashboard) is skipped with a line when another
    connection holds the write lock past the busy timeout: a job's follow / live loop goes on (a DeepPick beside a
    running MotionCtf failed on it while the hasher, idle I/O class, held the lock - test_audit.test_hasher_io_classes).
    Other writes keep failing as before."""
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Sharpen", {}, [], "")
    orig = catalogdb.connect
    monkeypatch.setattr(catalogdb, "connect", lambda p, timeout=catalogdb.BUSY_S, **k: orig(p, timeout=0.2, **k))
    hold = sqlite3.connect(prj.db_path, timeout=5)
    hold.execute("BEGIN IMMEDIATE")
    try:
        prj.write_summary(j, dict(picks=7))
        assert prj.summary_of(j)["picks"] == 7
        assert "not marked updated" in capsys.readouterr().err
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with prj._db() as c:
                c.execute("UPDATE jobs SET label='x' WHERE id=?", (j.id,))
    finally:
        hold.rollback()
        hold.close()
    prj.write_summary(j, dict(picks=8))
    assert prj.summary_of(j)["picks"] == 8
    assert catalogdb.busy(sqlite3.OperationalError("database is locked"))
    assert not catalogdb.busy(sqlite3.OperationalError("no such table: x"))


def test_transaction_commits_once_and_undoes_a_failed_block_alone(tmp_path, monkeypatch):
    """Project.transaction: the catalog blocks inside share one connection and one commit; a block that raises is
    undone alone (savepoint) and its error propagates, what the others wrote is committed all the same (as their own
    commits did before); after_commit work runs once committed, a nested transaction is part of the outer one; another
    connection sees nothing before the end. set_status is one such transaction (one commit; six before), its refusal
    (_when) writes nothing; a catalog this process may not write keeps the old per-block behaviour."""
    prj = Project(str(tmp_path / "prj"))
    a = prj.new_job("Sharpen", {}, [], "a")
    b = prj.new_job("Sharpen", {}, [], "b")
    commits = []
    orig = catalogdb.connect

    def connect(*k, **kw):
        c = orig(*k, **kw)
        c.set_trace_callback(lambda s: commits.append(s) if s.lstrip().upper().startswith("COMMIT") else None)
        return c
    monkeypatch.setattr(catalogdb, "connect", connect)
    seen = []
    other = sqlite3.connect(prj.db_path, timeout=5)
    with pytest.raises(RuntimeError, match="boom"):
        with prj.transaction():
            prj.set_params(prj.job(a.id), x=1)
            with prj.transaction():                 # nested: the same transaction
                prj.set_params(prj.job(b.id), x=2)
            prj.after_commit(lambda: seen.append(prj.job(a.id).params.get("x")))
            assert other.execute("SELECT json_extract(params, '$.x') FROM jobs WHERE id=?", (a.id,)).fetchone()[0] is None
            try:
                with prj._db() as c:
                    c.execute("UPDATE jobs SET label='gone' WHERE id=?", (a.id,))
                    raise ValueError("block fails")
            except ValueError:
                pass
            assert prj.job(a.id).label == "a"       # that block alone undone
            prj.set_params(prj.job(b.id), y=3)
            raise RuntimeError("boom")
    assert len(commits) == 1, commits
    assert seen == []                               # (the body raised: after_commit work is not run)
    assert prj.job(a.id).params["x"] == 1 and prj.job(b.id).params["x"] == 2 and prj.job(b.id).params["y"] == 3
    with prj.transaction():
        prj.set_params(prj.job(a.id), x=5)
        prj.after_commit(lambda: seen.append(
            other.execute("SELECT json_extract(params, '$.x') FROM jobs WHERE id=?", (a.id,)).fetchone()[0]))
    assert seen == [5]                              # committed before the after_commit work
    commits.clear()
    prj.set_status(prj.job(a.id), "finished", dict(n=1))
    assert len(commits) <= 2, commits                # the transaction + the results' checksum rows
    assert prj.job(a.id).status == "finished" and prj.summary_of(a)["n"] == 1
    actions = [r[0] for r in other.execute("SELECT action FROM audit WHERE job_id=?", (a.id,))]
    assert "job.finished" in actions
    with pytest.raises(ValueError, match="not set"):
        prj.set_status(prj.job(b.id), "queued", _when=("cancelled",))
    assert prj.job(b.id).status == "running"
    other.close()
    monkeypatch.setattr(catalogdb, "write_refusal", lambda root: "being repaired")
    with prj.transaction():                         # read-only: each block alone, reads work
        assert prj.job(a.id).status == "finished"


# ------------------------------------------------------------------------------------------- the writer's turn
def _turn_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CATALOG_JOURNAL", "delete")          # (the rollback journal, as on a network FS)
    db = str(tmp_path / "turn.db")
    c = catalogdb.connect(db)
    c.execute("CREATE TABLE t (k INTEGER, i INTEGER, t0 REAL)")
    c.commit()
    return db, c


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_writers_take_turns(tmp_path, monkeypatch):
    """In the rollback journal a write first takes this machine's writer's turn, held to the end of its transaction:
    another connection's write waits for the turn up to its busy timeout, then for SQLite's lock (at least
    TURN_REST_S), and is refused as "database is locked" while the holder still writes; commit, rollback, the context
    manager and close give the turn back; reads never wait."""
    db, a = _turn_db(tmp_path, monkeypatch)
    assert a._turn and not a._turn_held
    b = catalogdb.connect(db, timeout=0.3)
    a.execute("BEGIN IMMEDIATE")
    assert a._turn_held
    t0 = time.monotonic()
    with pytest.raises(sqlite3.OperationalError) as e:
        b.execute("INSERT INTO t VALUES (1, 1, 0)")
    assert catalogdb.busy(e.value) and 0.55 < time.monotonic() - t0 < 5 and not b._turn_held
    assert b.execute("PRAGMA busy_timeout").fetchone()[0] == 300                # (restored after SQLite's wait)
    b.rollback()                                                                # (the implicit transaction begun)
    assert b.execute("SELECT count(*) FROM t").fetchone()[0] == 0     # reads do not wait
    a.commit()
    assert not a._turn_held
    b.execute("INSERT INTO t VALUES (1, 1, 0)")                         # (an implicit transaction: held to its end)
    assert b._turn_held and b.in_transaction
    b.rollback()
    assert not b._turn_held
    with a:
        a.execute("INSERT INTO t VALUES (2, 1, 0)")
        assert a._turn_held
    assert not a._turn_held
    a.execute("UPDATE t SET i = 2")
    a.close()                                                           # (closed in a transaction: given back)
    b.execute("INSERT INTO t VALUES (3, 1, 0)")
    b.commit()
    assert [r[0] for r in b.execute("SELECT k FROM t ORDER BY k")] == [2, 3]
    b.close()


def test_writers_take_turns_deferred_transaction_does_not_wait(tmp_path, monkeypatch):
    """A connection inside a deferred transaction (it may hold the shared lock the turn's holder needs to commit) tries
    the turn once and goes on to SQLite's own wait: it never waits for the turn."""
    db, a = _turn_db(tmp_path, monkeypatch)
    b = catalogdb.connect(db, timeout=0.3)
    b._turn_wait = 20.0
    a.execute("BEGIN IMMEDIATE")
    b.execute("BEGIN")
    b.execute("SELECT count(*) FROM t").fetchone()
    t0 = time.monotonic()
    with pytest.raises(sqlite3.OperationalError) as e:
        b.execute("INSERT INTO t VALUES (1, 1, 0)")
    assert time.monotonic() - t0 < 5 and not b._turn_held
    b.rollback()
    a.rollback()
    a.close()
    b.close()


def _turn_fd(db, what="writer"):
    """A file description of the catalog's turn file of the test's own (as another process's)."""
    return os.open(catalogdb._turn_base(os.path.abspath(db)) + "." + what, os.O_RDONLY)


def _free(fd) -> bool:
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    fcntl.flock(fd, fcntl.LOCK_UN)
    return True


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_a_turn_held_without_sqlites_lock_costs_a_wait_not_the_write(tmp_path, monkeypatch):
    """The writer's turn is a fairness aid only. One held by a file description that has no
    SQLite lock (another user's flock, a forgotten connection, a forked child) delays a write by the busy timeout, then
    the write goes on with SQLite's own wait and succeeds; the connection's busy timeout is restored."""
    import fcntl
    db, a = _turn_db(tmp_path, monkeypatch)
    a.close()
    fd = _turn_fd(db)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        b = catalogdb.connect(db, timeout=0.3)
        t0 = time.monotonic()
        b.execute("INSERT INTO t VALUES (1, 1, 0)")
        b.commit()
        assert 0.25 < time.monotonic() - t0 < 5 and not b._turn_held
        assert b.execute("PRAGMA busy_timeout").fetchone()[0] == 300
        b.execute("BEGIN IMMEDIATE")                   # (an explicit transaction too)
        b.execute("INSERT INTO t VALUES (2, 1, 0)")
        b.commit()
        assert [r[0] for r in b.execute("SELECT k FROM t ORDER BY k")] == [1, 2]
        b.close()
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_a_failed_first_write_gives_the_turn_back(tmp_path, monkeypatch):
    """The writer's turn: a connection in a deferred transaction wins its one try for it, then its
    write is refused as busy against a writer that takes no turn (another machine's): it holds only SQLite's shared
    lock, and gives the turn back at once instead of keeping it until it rolls back."""
    db, a = _turn_db(tmp_path, monkeypatch)
    a._turn = None                                     # (a writer of another machine: no turn)
    a.execute("BEGIN IMMEDIATE")
    b = catalogdb.connect(db, timeout=0.3)
    b.execute("BEGIN")
    b.execute("SELECT count(*) FROM t").fetchall()
    with pytest.raises(sqlite3.OperationalError) as e:
        b.execute("INSERT INTO t VALUES (1, 1, 0)")
    assert catalogdb.busy(e.value) and b.in_transaction and not b._turn_held
    fd = _turn_fd(db)
    assert _free(fd)
    os.close(fd)
    b.rollback()
    a.rollback()
    a.close()
    b.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_an_interrupt_while_taking_the_turn_keeps_nothing(tmp_path, monkeypatch):
    """The writer's turn: an interrupt (KeyboardInterrupt, a signal handler that raises) landing just
    after the flock that took the turn leaves neither the turn nor the queue locked."""
    db, a = _turn_db(tmp_path, monkeypatch)
    orig = catalogdb._flock_until

    def interrupted(fd, end, once=False):
        got = orig(fd, end, once)
        if got and fd == a._turn_fd:
            raise KeyboardInterrupt
        return got
    monkeypatch.setattr(catalogdb, "_flock_until", interrupted)
    with pytest.raises(KeyboardInterrupt):
        a.execute("INSERT INTO t VALUES (1, 1, 0)")
    assert not a._turn_held and not a.in_transaction
    for what in ("writer", "queue"):
        fd = _turn_fd(db, what)
        assert _free(fd), what
        os.close(fd)
    monkeypatch.setattr(catalogdb, "_flock_until", orig)
    a.execute("INSERT INTO t VALUES (2, 1, 0)")
    a.commit()
    assert not a._turn_held
    a.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_a_connection_with_rows_still_to_read_does_not_wait_for_the_turn(tmp_path, monkeypatch):
    """The writer's turn: a connection outside a transaction with a read not yet read to its end holds
    SQLite's shared lock, which the turn's holder needs to commit. Its write tries the turn once and goes on with
    SQLite's own wait, which refuses it at once while another connection writes (before: it waited for the turn while
    the holder's commit waited for it). A read read to its end, closed or replaced no longer counts."""
    db, a = _turn_db(tmp_path, monkeypatch)
    for k in range(3):
        a.execute("INSERT INTO t VALUES (?, 1, 0)", (k,))
    a.commit()
    b = catalogdb.connect(db, timeout=0.3)
    b._turn_wait = 20.0
    cur = b.cursor()
    cur.execute("SELECT k FROM t")
    assert cur.fetchone() is not None and catalogdb._reads_open(b)
    a.execute("BEGIN IMMEDIATE")
    t0 = time.monotonic()
    with pytest.raises(sqlite3.OperationalError) as e:
        b.execute("UPDATE t SET i = 5")
    assert catalogdb.busy(e.value) and time.monotonic() - t0 < 5 and not b._turn_held
    b.rollback()
    cur.close()
    assert not catalogdb._reads_open(b)
    a.execute("UPDATE t SET i = 7")
    a.commit()                                         # (no shared lock left in its way)
    cur = b.cursor()
    for read in (lambda: list(cur), lambda: cur.fetchall(), lambda: cur.fetchmany(10),
                 lambda: [cur.fetchone() for _ in range(4)]):
        cur.execute("SELECT k FROM t")
        assert catalogdb._reads_open(b)
        read()
        assert not catalogdb._reads_open(b)
    cur.execute("SELECT k FROM t")
    cur.execute("SELECT count(*) FROM t")
    cur.fetchone()
    assert catalogdb._reads_open(b)
    del cur                                            # (a cursor gone: its statement reset)
    assert not catalogdb._reads_open(b)
    b.execute("UPDATE t SET i = 8")
    b.commit()
    a.close()
    b.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_turn_files_live_in_a_fixed_local_folder(tmp_path, monkeypatch):
    """The writer's turn files are in one fixed folder of the machine (TURN_DIR, made 1777), not
    in $TMPDIR (a batch system gives each job its own); files 0644 (a flock needs read only). Turns are off - SQLite's
    own wait alone - when the folder is on a network file system, is a link or cannot be made; a FIFO or another
    user's file where a turn file should be is passed over for this user's own."""
    import stat
    monkeypatch.setenv("CELERIS_CATALOG_JOURNAL", "delete")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "jobtmp"))
    turns, nfs, real = tmp_path / "turns", tmp_path / "nfs", tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    on_net = catalogdb.fsinfo.on_network
    monkeypatch.setattr(catalogdb.fsinfo, "on_network",
                        lambda p: str(p).startswith(str(nfs)) or (not str(p).startswith(str(tmp_path)) and on_net(p)))

    def write(name):
        c = catalogdb.connect(str(tmp_path / name))
        c.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER)")
        c.execute("INSERT INTO t VALUES (1)")
        held = c._turn_held
        c.commit()
        out = c._turn is not None, held
        c.close()
        return out

    monkeypatch.setattr(catalogdb, "TURN_DIR", str(turns))
    assert write("a.db") == (True, True)
    assert catalogdb.turn_dir() == str(turns) and stat.S_IMODE(os.stat(turns).st_mode) == 0o1777
    base = catalogdb._turn_base(str(tmp_path / "a.db"))
    for what in ("writer", "queue"):
        assert stat.S_IMODE(os.stat(f"{base}.{what}").st_mode) == 0o644
    assert not (tmp_path / "jobtmp").exists()
    base_b = catalogdb._turn_base(str(tmp_path / "b.db"))
    os.mkfifo(base_b + ".writer")
    assert write("b.db") == (True, True)
    assert os.path.isfile(f"{base_b}.writer.u{os.getuid()}")
    for d in (nfs, tmp_path / "link"):
        monkeypatch.setattr(catalogdb, "TURN_DIR", str(d))
        assert write(f"off_{d.name}.db") == (False, False) and catalogdb.turn_dir() == "", d
    assert not nfs.exists() and not os.listdir(real)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_a_forked_child_neither_keeps_nor_frees_the_parents_turn(tmp_path, monkeypatch):
    """The writer's turn: a child forked without exec inherits its parent's open turn file. Closing the
    parent's connection there must not free the turn the parent holds, and the child must not hold the turn after the
    parent has died (every local writer would wait for it)."""
    import signal
    import subprocess
    import sys
    db, a = _turn_db(tmp_path, monkeypatch)
    a.close()
    code = f"""
import os, time
from celeris import catalogdb
c = catalogdb.connect({db!r})
c.execute("BEGIN IMMEDIATE")
assert c._turn_held
pid = os.fork()
if pid == 0:
    ok = c._turn_fd is None and not c._turn_held
    catalogdb._turn_close(c)                  # (what closing the parent's connection does to the turn)
    with open({str(tmp_path / "child.tmp")!r}, "w") as f:
        f.write("ok" if ok else "kept")
    os.replace({str(tmp_path / "child.tmp")!r}, {str(tmp_path / "child.txt")!r})
    time.sleep(60)
    os._exit(0)
print(pid, flush=True)
time.sleep(60)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(p.stdout.readline())
    fd = _turn_fd(db)
    try:
        end = time.monotonic() + 30
        while not (tmp_path / "child.txt").exists() and time.monotonic() < end:
            time.sleep(0.01)
        assert (tmp_path / "child.txt").read_text(encoding="utf-8") == "ok"
        assert not _free(fd)                           # the parent still holds its turn
        p.kill()
        p.wait()
        assert _free(fd)                               # its forked child lives on, without the turn
        c = catalogdb.connect(db, timeout=5)
        t0 = time.monotonic()
        c.execute("INSERT INTO t VALUES (1, 1, 0)")
        c.commit()
        assert time.monotonic() - t0 < 2
        c.close()
    finally:
        os.close(fd)
        p.kill()
        try:
            os.kill(child, signal.SIGKILL)
        except OSError:
            pass


def test_reads_look_again_while_a_writer_commits(tmp_path, monkeypatch):
    """In the rollback journal a read waits only while a writer holds the file exclusively (its commit); it looks again
    every 1-4 ms, after the first READ_FAST_S every 10-20 ms, up to the busy timeout (then "database is locked"), with
    the connection's busy timeout restored after. After a hold of about 1 s the read comes within READ_LAG_S of the
    release (SQLite's own wait looks only every 100 ms by then: of four holds 25 ms apart one at least comes 75 ms
    late)."""
    import threading
    db, a = _turn_db(tmp_path, monkeypatch)
    a.execute("INSERT INTO t VALUES (1, 1, 0)")
    a.commit()
    b = catalogdb.connect(db, timeout=0.5)
    a.execute("BEGIN EXCLUSIVE")                       # (readers locked out, as during a commit)
    t0 = time.monotonic()
    with pytest.raises(sqlite3.OperationalError) as e:
        b.execute("SELECT count(*) FROM t").fetchone()
    assert catalogdb.busy(e.value) and 0.45 < time.monotonic() - t0 < 5
    assert b.execute("PRAGMA busy_timeout").fetchone()[0] == 500
    b.close()
    a.rollback()
    a.close()
    b = catalogdb.connect(db, timeout=5)
    lags = []
    for k in range(4):
        held, out = threading.Event(), {}

        def hold(s=0.9 + 0.025 * k):                   # (a connection of its own thread: sqlite3 refuses others)
            w = catalogdb.connect(db)
            w.execute("BEGIN EXCLUSIVE")
            held.set()
            time.sleep(s)
            w.rollback()
            out["released"] = time.monotonic()
            w.close()
        th = threading.Thread(target=hold)
        th.start()
        assert held.wait(10)
        t0 = time.monotonic()
        assert b.execute("SELECT count(*) FROM t").fetchone()[0] == 1
        t1 = time.monotonic()
        th.join()
        assert t1 - t0 > 0.8
        lags.append(round(t1 - out["released"], 4))
    assert max(lags) < READ_LAG_S, lags
    b.close()


READ_LAG_S = 0.05


def _turn_writer(db, k, n, hold, out, turns=True):
    from celeris import catalogdb as cdb
    c = cdb.connect(db, timeout=30)
    if not turns:                             # (SQLite's own wait alone: the comparison, not the test)
        c._turn = None
    open(os.path.join(out, f"ready{k}"), "w", encoding="utf-8").close()
    while not os.path.exists(os.path.join(out, "go")):
        time.sleep(0.005)
    waits, err = [], ""
    try:
        for i in range(n):                    # back to back: the turn given back and asked for again at once
            t0 = time.monotonic()
            c.execute("BEGIN IMMEDIATE")
            waits.append(time.monotonic() - t0)
            c.execute("INSERT INTO t VALUES (?, ?, ?)", (k, i, t0))
            time.sleep(hold)
            c.commit()
    except Exception as e:                    # noqa: BLE001
        err = repr(e)
    with open(os.path.join(out, f"w{k}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(waits=waits, err=err), f)


def turn_runs(db, out, turns=True, writers=4, n=15, hold=0.02) -> dict:
    """writers processes, n transactions each back to back holding the lock `hold` s, started together: the rows,
    the longest run of one writer's consecutive transactions while every writer still had some to make, the longest
    wait for BEGIN, the errors."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_turn_writer, args=(db, k, n, hold, out, turns)) for k in range(writers)]
    for p in ps:
        p.start()
    end = time.monotonic() + 120
    while not all(os.path.exists(os.path.join(out, f"ready{k}")) for k in range(writers)) and time.monotonic() < end:
        time.sleep(0.01)
    open(os.path.join(out, "go"), "w", encoding="utf-8").close()
    for p in ps:
        p.join(120)
    res = [json.load(open(os.path.join(out, f"w{k}.json"), encoding="utf-8")) for k in range(writers)]
    c = sqlite3.connect(db)
    order = [r[0] for r in c.execute("SELECT k FROM t ORDER BY rowid")]
    c.close()
    last = [max(i for i, x in enumerate(order) if x == k) for k in range(writers) if k in order]
    both = order[:min(last) + 1] if last else []          # (while every writer still had transactions to make)
    run = best = 0
    for i, k in enumerate(both):
        run = run + 1 if i and both[i - 1] == k else 1
        best = max(best, run)
    return dict(rows=len(order), longest_run=best, max_wait=max(max(r["waits"] or [0]) for r in res),
                errors=[r["err"] for r in res if r["err"]])


@pytest.mark.skipif(sys.platform == "win32", reason="Windows: the writers of a catalog do not take turns (SQLite's own waiting)")
def test_writers_take_turns_back_to_back(tmp_path, monkeypatch):
    """Four processes writing back to back (each transaction holding the lock 20 ms) take turns: one that gives the
    turn back and asks again at once queues behind the writer already waiting. With SQLite's own wait alone the one
    that just committed takes the lock again before a waiter's next look (every 0.1 s after a while): runs of a whole
    writer's transactions, a waiter's wait growing to its busy timeout on a slow file system."""
    db, a = _turn_db(tmp_path, monkeypatch)
    a.close()
    r = turn_runs(db, str(tmp_path))
    assert not r["errors"] and r["rows"] == 60, r
    assert r["longest_run"] <= 4, r


@pytest.mark.parametrize("npages", [1, 3, 8, 30, "gaps"])
def test_the_row_by_row_salvage_loses_only_unreadable_rows(tmp_path, npages):
    """After consecutive damaged leaf pages, a salvage going on from the first good probe of a growing rowid step
    would drop readable rows past the damage. It probes rowid by rowid, then bisects back to the first
    readable rowid: every row that can be read one by one is salvaged ("gaps": damaged pages with readable ones
    between, which a growing step stepped over; also the rows next to the damage, which the scan's read-ahead lost)."""
    import random
    db = str(tmp_path / "src.db")
    c = sqlite3.connect(db)
    c.execute("PRAGMA page_size=4096")
    catalogdb._schema(c)
    rnd = random.Random(str(npages))
    c.executemany("INSERT INTO audit (seq,t,action,job_id,actor,details,prev,hash) VALUES (?,?,?,?,?,?,?,?)",
                  [(i, i, "job.made", i % 50, "{}", json.dumps(dict(pad="y" * rnd.randint(100, 500))), f"p{i - 1}",
                    f"p{i}") for i in range(1, 6001)])
    c.commit()
    try:
        leaves = [r[0] for r in c.execute("SELECT pageno FROM dbstat WHERE name='audit' AND pagetype='leaf' "
                                          "ORDER BY pageno")]
    except sqlite3.OperationalError:
        pytest.skip("this SQLite has no dbstat table")
    finally:
        c.close()
    if npages == "gaps":
        start = rnd.randrange(10, len(leaves) - 20)
        hit = leaves[start:start + 9:2]                       # (every other leaf: readable ones between)
    else:
        start = rnd.randrange(10, len(leaves) - npages - 10)
        hit = leaves[start:start + npages]
    with open(db, "r+b") as f:
        for pg in hit:
            f.seek((pg - 1) * 4096)
            f.write(os.urandom(4096))
    c = sqlite3.connect(db)
    truth = set()
    for i in range(1, 6001):
        try:
            if c.execute("SELECT seq FROM audit WHERE rowid=?", (i,)).fetchone():
                truth.add(i)
        except sqlite3.DatabaseError:
            pass
    rows = catalogdb._salvage_table(c, "audit", ["seq"])
    c.close()
    assert len(truth) < 6000                                  # (rows were lost to the damage)
    assert truth <= {r[0] for r in rows}, len(truth - {r[0] for r in rows})
