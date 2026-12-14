# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression tests of the operations review (queue, GPU ledger, storage, cluster copies, self-update): each a defect
found with a small reproduction. CPU, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_review_ops.py
"""
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading

import pytest

from celeris.project import Project

LINKED = "links out of the project|in another project"     # (the second: the test's own folder lies inside a project)


@pytest.mark.skipif(sys.platform == "win32", reason="no GPU ledger on Windows (docs/portability.md)")
def test_a_gate_that_cannot_be_opened_gives_the_ledger_lock_back(tmp_path):
    """The GPU ledger's folder went (a temporary-file cleaner) or no descriptor was left: the thread that met the error
    kept the ledger's thread lock, and every other thread of the dashboard waited for it for ever."""
    from celeris import gpulock
    d = str(tmp_path / "ledger")
    os.makedirs(d)
    led = gpulock.Ledger(d)
    with led._gate():
        pass
    shutil.rmtree(d)
    seen = []

    def claim():
        try:
            with led._gate():
                pass
        except OSError as e:
            seen.append(type(e).__name__)
    t = threading.Thread(target=claim)
    t.start()
    t.join()
    assert seen == ["FileNotFoundError"]
    os.makedirs(d)                                  # (back again: the ledger works as before)
    assert led._lock.acquire(timeout=2)
    led._lock.release()
    with led._gate():
        pass


def _linked_motion(tmp_path):
    """Project A whose MotionCtf keeps data/NNN on another disk (a link, marked as A's by a run), with 3 micrographs
    and their previews; B = a copy of A (cp -a): its link reaches A's folder."""
    def put(p, n):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"\0" * n)
    a = Project(str(tmp_path / "A"))
    imp = a.new_job("Import", dict(movies="x"), [], "syn")
    mc = a.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    disk2 = str(tmp_path / "disk2" / "A_mc")
    os.makedirs(disk2)
    if os.path.isdir(mc.data_path):
        os.rmdir(mc.data_path)
    os.makedirs(os.path.dirname(mc.data_path), exist_ok=True)
    os.symlink(disk2, mc.data_path)
    a.set_status(mc, "running", {})                 # (a run through the link marks the folder as A's)
    for i in range(3):
        mp = str(tmp_path / "movies" / f"m{i}.tif")
        put(mp, 10)
        with a._db() as c:
            m = c.execute("INSERT INTO movies (path, stem, import_job) VALUES (?,?,?)", (mp, f"m{i}", imp.id)).lastrowid
        p = os.path.join(mc.data_path, "Micrographs", f"m{i}.mrc")
        put(p, 100_000)
        for k in (".png", ".ps.png", ".json"):
            put(os.path.join(mc.data_path, "Preview", f"m{i}{k}"), 300)
        with a._db() as c:
            c.execute("INSERT INTO micrographs (job_id, movie_id, path, created) VALUES (?,?,?,?)",
                      (mc.id, m, a.rel(p), 1.0 + i))
    a.set_status(imp, "finished", {})
    a.set_status(mc, "finished", {})
    shutil.copytree(a.root, str(tmp_path / "B"), symlinks=True)
    return a, Project(str(tmp_path / "B")), mc.id, disk2


def test_a_copied_project_frees_and_clears_nothing_behind_the_original_s_link(tmp_path):
    """Free micrographs and Clear caches in a copy of a project went through the copied link and deleted the
    original's micrographs and previews (Project.purge refused already)."""
    from celeris import micfree, storage
    a, b, mc, disk2 = _linked_motion(tmp_path)
    with pytest.raises(ValueError, match=LINKED):
        b.purge(b.job(mc))
    p = micfree.plan(b, mc)
    assert p["n"] == 0 and re.search(LINKED, p["refused"])
    with pytest.raises(ValueError, match=LINKED):
        micfree.free(b, mc, previews=False, log=lambda *x: None)
    out = storage.clear_caches(b, [mc])
    assert out["files"] == 0 and re.search(LINKED, out["skipped"][0]["why"])
    assert len(os.listdir(os.path.join(disk2, "Micrographs"))) == 3 and len(os.listdir(os.path.join(disk2, "Preview"))) == 9
    assert micfree.plan(a, mc)["n"] == 3            # the original itself: as before
    assert storage.clear_caches(a, [mc])["files"] == 9


def test_a_restore_whose_catalog_write_fails_can_be_done_again(tmp_path):
    """A quarantine's restore renamed every file back, then wrote all rows in one transaction: with the catalog locked
    the first file was back in place and its row still "quarantined" - "exists already" at every later restore, the
    micrograph purged for good."""
    from celeris import storage
    prj = Project(str(tmp_path / "p"))
    imp = prj.new_job("Import", dict(movies="x"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    ids = []
    for i in range(3):
        mp = tmp_path / "movies" / f"m{i}.tif"
        mp.parent.mkdir(exist_ok=True)
        mp.write_bytes(os.urandom(10))
        p = os.path.join(mc.data_path, "Micrographs", f"m{i}.mrc")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(os.urandom(5000))
        with prj._db() as c:
            ids.append(c.execute("INSERT INTO movies (path, stem, import_job) VALUES (?,?,?)",
                                 (str(mp), f"m{i}", imp.id)).lastrowid)
            c.execute("INSERT INTO micrographs (job_id, movie_id, path, created) VALUES (?,?,?,?)",
                      (mc.id, ids[-1], prj.rel(p), 1.0 + i))
    prj.set_status(imp, "finished", {})
    prj.set_status(mc, "finished", {})
    storage.quarantine(prj, ids, "t1", confirm=3, kinds=("micrograph",), log=lambda *a: None)
    mics = os.path.join(mc.data_path, "Micrographs")
    assert sorted(storage.purged_movies(prj)) == ids and not os.listdir(mics)
    real, n = prj._db, [0]

    def locked():                                   # the catalog refuses the first row's write
        n[0] += 1
        if n[0] == 2:                               # (1: purged_rows' read)
            raise sqlite3.OperationalError("database is locked")
        return real()
    prj._db = locked
    with pytest.raises(sqlite3.OperationalError):
        storage.restore(prj, "t1", log=lambda *a: None)
    prj._db = real
    assert not os.listdir(mics) and sorted(storage.purged_movies(prj)) == ids     # held, as its rows say
    out = storage.restore(prj, "t1", log=lambda *a: None)
    assert out["restored"] == 3 and out["n_failed"] == 0
    assert len(os.listdir(mics)) == 3 and not storage.purged_movies(prj)
    # a file an older version's failed restore left in place with its row still quarantined: taken as restored
    storage.quarantine(prj, ids[:1], "t2", confirm=1, kinds=("micrograph",), log=lambda *a: None)
    row = storage.purged_rows(prj, "t2", states=("quarantined",))[0]
    os.rename(row["held"], row["path"])
    out = storage.restore(prj, "t2", log=lambda *a: None)
    assert out["restored"] == 1 and out["n_failed"] == 0 and not storage.purged_movies(prj)



def test_a_part_s_last_catalog_copy_is_not_replaced_by_an_older_one(tmp_path, monkeypatch):
    """A cluster part's last copy of its catalog and its publisher thread's copy wrote the same temporary file: the
    published progress.db was a mix of both or the older one, after done.json said the part was complete."""
    from celeris import cluster
    work, part = str(tmp_path / "work"), str(tmp_path / "part00")
    os.makedirs(work)
    os.makedirs(part)
    db = os.path.join(work, "catalog.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE micrographs (job_id, movie_id, pad)")
    c.executemany("INSERT INTO micrographs VALUES (1, ?, ?)", [(i, "x" * 2000) for i in range(10)])
    c.commit()
    real = shutil.copyfile
    started, go = threading.Event(), threading.Event()

    def slow(src, dst, *a, **k):                    # the publisher's copy onto a network file system takes a while
        if threading.current_thread().name == "publisher":
            with open(src, "rb") as f, open(dst, "wb") as o:
                o.write(f.read(4096))
                o.flush()
                started.set()
                go.wait(1.5)
                o.write(f.read())
            return dst
        return real(src, dst, *a, **k)
    monkeypatch.setattr(cluster.shutil, "copyfile", slow)
    errs = []

    def publisher():
        try:
            cluster._publish(db, part, work)
        except Exception as e:                      # noqa: BLE001
            errs.append(repr(e))
    t = threading.Thread(target=publisher, name="publisher")
    t.start()
    assert started.wait(10)
    c.executemany("INSERT INTO micrographs VALUES (1, ?, ?)", [(i, "x" * 2000) for i in range(10, 20)])
    c.commit()
    c.close()
    cp = cluster._publish(db, part, work)           # the part's last copy (then done.json)
    go.set()
    t.join()
    assert not errs
    k = sqlite3.connect(os.path.join(part, "progress.db"))
    assert k.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    assert k.execute("SELECT COUNT(*) FROM micrographs").fetchone()[0] == 20
    k.close()
    assert cp["size"] == os.path.getsize(os.path.join(part, "progress.db"))


def test_jobs_submitted_with_a_head_are_claimed_like_it(tmp_path):
    """A job packed into another's cluster submission was marked running without a check that it was still queued:
    another submitter that had claimed it as its own head meanwhile submitted it too (two cluster jobs running one job
    in one folder), and a job stopped in that moment was set running again."""
    from celeris import cluster
    prj = Project(str(tmp_path / "p"))
    head, b, c, d = (prj.new_job("VolumeTools", {}, [], x) for x in "abcd")
    e = prj.new_job("VolumeTools", {}, [c], "e")                      # (queued on c)
    for j in (head, b, c, d, e):
        prj.set_status(j, "queued")
    prj.set_status(prj.job(head.id), "running")                      # the head: claimed by this submitter
    prj.set_status(prj.job(c.id), "running")                         # c: another submitter's head meanwhile
    prj.set_status(prj.job(d.id), "cancelled")                       # d: cancelled by the user meanwhile
    taken = []
    chain = cluster._claim_rest(prj, prj.job(head.id), [head, b, c, e, d], "a1", taken)
    assert [j.id for j in chain] == [head.id, b.id] and taken == [b.id]
    assert prj.job(b.id).status == "running" and prj.job(b.id).params["cluster_attempt"] == "a1"
    assert prj.job(c.id).params.get("cluster_attempt") != "a1"       # the other submitter's, untouched
    assert prj.job(d.id).status == "cancelled" and prj.job(e.id).status == "queued"


def test_a_restart_that_fails_before_the_exec_lets_requests_through_again(tmp_path, monkeypatch):
    """An error between the drain and the exec that is not the exec's own (here: the state hook; the guard's cache
    folder that cannot be made is another) left the dashboard draining: 503 to every change, its Restart button
    included, until it was killed."""
    from celeris import _rescue
    from celeris import selfupdate as su
    monkeypatch.setattr(su, "verify_code", lambda: (True, ""))
    monkeypatch.setattr(su, "restart", lambda state: pytest.fail("restarted"))
    monkeypatch.setattr(_rescue, "amend", lambda *a, **k: None)
    flags = dict(draining=False)

    def state():
        assert flags["draining"]
        raise RuntimeError("no state")
    hooks = dict(quiet=lambda: (lambda: None), context=lambda: dict(blocks=[], notes=[]), state=state,
                 drain=lambda: flags.__setitem__("draining", True) or True,
                 undrain=lambda: flags.__setitem__("draining", False), log=lambda s: None)
    u = su.Updates(str(tmp_path / "work"), host="127.0.0.1", served=True, hooks=hooks, port=8765)
    monkeypatch.setattr(u, "_record", lambda inst, **e: "e1")
    u.progress = dict(phase="starting", log=[], error="", auto=False, restart=True)
    u._work(requested=dict(by={}))
    assert u.progress["phase"] == "failed" and "no state" in u.progress["error"]
    assert flags["draining"] is False


def test_a_job_that_finishes_while_it_is_being_stopped_stays_finished(tmp_path, monkeypatch):
    """scheduler.stop read the job, looked at its process (a /proc read, perhaps a `ps` call) and wrote "cancelled"
    whatever the job was by then: one that finished in between became "stopped by the user", and the jobs queued on it
    failed "input did not finish"."""
    from celeris import scheduler
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Sharpen", {}, [], "ends")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        p.set_status(j, "running", pid=proc.pid)
        real = Project.is_running

        def finishes(self, job):                    # the window: the job's own process records its end
            alive = real(self, job)
            self.set_status(self.job(j.id), "finished", dict(resolution_a=3.0))
            return alive
        monkeypatch.setattr(Project, "is_running", finishes)
        out = scheduler.stop(p, j.id, grace=1)
        monkeypatch.setattr(Project, "is_running", real)
        assert out.status == "finished" and p.job(j.id).status == "finished"
        assert p.summary_of(p.job(j.id)).get("resolution_a") == 3.0 and "error" not in p.summary_of(p.job(j.id))
        assert proc.poll() is None                  # nothing was signalled
    finally:
        proc.kill()
        proc.wait()


def test_an_upload_with_a_very_long_file_name_is_refused_with_a_reason(tmp_path):
    """A file name near the file system's 255 bytes: the temporary name's mkstemp raised ENAMETOOLONG and the upload
    answered 500. Now a 400 that says so; a name of ordinary length uploads as before, nothing is left behind."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = Project(str(tmp_path / "p"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root), raise_server_exceptions=False)
    hd = {"X-Celeris-Project": prj.root}
    for n in (251, 230):
        r = c.post(f"/api/project/upload?kind=model&name={'a' * n}.pdb", content=b"ATOM\n", headers=hd)
        assert r.status_code == 400 and "too long" in r.json()["detail"], (n, r.status_code, r.text)
    assert os.listdir(os.path.join(prj.root, "models")) == []
    r = c.post(f"/api/project/upload?kind=model&name={'a' * 150}.pdb", content=b"ATOM\n", headers=hd)
    assert r.status_code == 200, r.text


def test_dependencies_after_one_with_an_extra_are_read(monkeypatch):
    """selfupdate._project_needs cut pyproject's dependency list at the first "]": after "uvicorn[standard]" nothing was
    read, so pip did not run when a later dependency changed. Both readers (tomllib, and the one for a Python without it)."""
    import builtins
    from celeris import selfupdate
    text = ('[project]\nname = "x"\ndependencies = ["numpy", "uvicorn[standard]>=0.3",  # the server\n'
            "    'gemmi', \"mcp>=2\"]\n\n[project.scripts]\ncel = \"celeris.cli:main\"\n\n[tool.x]\ny = [1]\n")
    want = {"numpy", "uvicorn[standard]>=0.3", "gemmi", "mcp>=2"}
    deps, scripts = selfupdate._project_needs(text)
    assert deps == want and len(scripts) == 1
    real = builtins.__import__

    def no_tomllib(name, *a, **k):
        if name == "tomllib":
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_tomllib)
    deps, scripts = selfupdate._project_needs(text)
    assert deps == want and len(scripts) == 1
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml"), encoding="utf-8") as f:
        ours = f.read()
    old = selfupdate._project_needs(ours)
    monkeypatch.setattr(builtins, "__import__", real)
    assert selfupdate._project_needs(ours)[0] == old[0] and "numpy" in old[0]


def test_a_run_clear_or_rename_the_catalog_refuses_leaves_the_job_as_it_was(tmp_path, monkeypatch):
    """Project.clear_run (Restart in place) and Project.rename moved / renamed the job's folder, then wrote the catalog;
    when that write failed (catalog busy, a full disk) the job kept its status and rows with no folder (clear_run: an
    empty page, its run in Trash) or a folder the catalog does not name (rename). Both now put the folder back, as
    delete_job does."""
    from celeris import audit
    p = Project(str(tmp_path / "p"))
    j = p.new_job("VolumeTools", {}, [], "a")
    with open(os.path.join(j.path, "map.mrc"), "wb") as f:
        f.write(b"x" * 100)
    os.makedirs(j.data_path)
    with open(os.path.join(j.data_path, "big.bin"), "wb") as f:
        f.write(b"y" * 10)
    p.set_status(j, "failed", dict(error="x", resolution_a=3.0))
    real = audit.append

    def boom(c, action, *a, **k):
        if action in ("job.run_cleared", "job.renamed"):
            raise sqlite3.OperationalError("database is locked")
        return real(c, action, *a, **k)
    monkeypatch.setattr(audit, "append", boom)
    with pytest.raises(sqlite3.OperationalError):
        p.clear_run(j.id)
    q = p.job(j.id)
    assert q.status == "failed" and os.path.isfile(os.path.join(q.path, "map.mrc"))
    assert os.path.isfile(os.path.join(q.data_path, "big.bin")) and p.summary_of(q).get("resolution_a") == 3.0
    trash = os.path.join(p.root, "Trash")
    assert not os.path.isdir(trash) or os.listdir(trash) == []
    with pytest.raises(sqlite3.OperationalError):
        p.rename(j.id, "other")
    q = p.job(j.id)
    assert q.name == j.name and os.path.isfile(os.path.join(q.path, "map.mrc"))
    assert not os.path.exists(os.path.join(p.root, "jobs", f"{j.id:03d}_volumetools_other"))
    monkeypatch.setattr(audit, "append", real)                  # the catalog back: both work
    assert p.rename(j.id, "other").name.endswith("_other")
    dst = p.clear_run(j.id)
    assert os.path.isfile(os.path.join(dst, "job", "map.mrc")) and os.path.isfile(os.path.join(dst, "data", "big.bin"))


def _three_micrographs(tmp_path):
    prj = Project(str(tmp_path / "p"))
    imp = prj.new_job("Import", dict(movies="x"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    ids = []
    for i in range(3):
        mp = tmp_path / "movies" / f"m{i}.tif"
        mp.parent.mkdir(exist_ok=True)
        mp.write_bytes(os.urandom(10))
        p = os.path.join(mc.data_path, "Micrographs", f"m{i}.mrc")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(os.urandom(5000))
        with prj._db() as c:
            ids.append(c.execute("INSERT INTO movies (path, stem, import_job) VALUES (?,?,?)",
                                 (str(mp), f"m{i}", imp.id)).lastrowid)
            c.execute("INSERT INTO micrographs (job_id, movie_id, path, created) VALUES (?,?,?,?)",
                      (mc.id, ids[-1], prj.rel(p), 1.0 + i))
    prj.set_status(imp, "finished", {})
    prj.set_status(mc, "finished", {})
    return prj, ids, os.path.join(mc.data_path, "Micrographs")


def test_emptying_a_quarantine_whose_catalog_write_fails_can_be_finished(tmp_path, monkeypatch):
    """empty_quarantine deleted every file inside one transaction: when its commit failed the files were gone and every
    row still said "quarantined" - a second run skipped them (no held file), so the quarantine stayed "held" for ever
    with nothing in it. Now rows are written in batches and a row whose file is gone is recorded by the next run."""
    from celeris import storage
    prj, ids, mics = _three_micrographs(tmp_path)
    storage.quarantine(prj, ids, "t1", confirm=3, kinds=("micrograph",), log=lambda *a: None)
    monkeypatch.setattr(storage, "EMPTY_BATCH", 1, raising=False)
    real, n = prj._db, [0]

    def locked():                                   # the catalog refuses the second file's row
        n[0] += 1
        if n[0] == 3:                               # (1: purged_rows' read, 2: the first row)
            raise sqlite3.OperationalError("database is locked")
        return real()
    prj._db = locked
    with pytest.raises(sqlite3.OperationalError):
        storage.empty_quarantine(prj, "t1", confirm=3, log=lambda *a: None)
    prj._db = real
    rows = storage.purged_rows(prj, "t1", states=None)
    assert sorted(r["state"] for r in rows) == ["deleted", "quarantined", "quarantined"]     # the first was recorded
    assert sum(os.path.lexists(r["held"]) for r in rows) == 1                                 # two files are gone
    out = storage.empty_quarantine(prj, "t1", confirm=2, log=lambda *a: None)
    assert out["deleted"] == 2
    assert {r["state"] for r in storage.purged_rows(prj, "t1", states=None)} == {"deleted"}
    assert storage.quarantines(prj)[0]["state"] == "deleted"


def test_a_quarantine_killed_between_a_file_s_row_and_its_move_loses_no_file(tmp_path, monkeypatch):
    """quarantine renamed a file, then wrote its row: a process killed in between left the file in Purged/<tag> with no
    row - off every list, and restore did not bring it back. The row is now written first: nothing lies in the quarantine
    without a row (killed between the row and the move, the file is still in its place, which restore takes as back)."""
    from celeris import storage
    prj, ids, mics = _three_micrographs(tmp_path)
    real, n = storage._rename, [0]

    class Killed(BaseException):
        pass

    def rename(src, dst):
        n[0] += 1
        real(src, dst)
        if n[0] == 2:                               # the process dies just after the second file's move
            raise Killed()
    monkeypatch.setattr(storage, "_rename", rename)
    with pytest.raises(Killed):
        storage.quarantine(prj, ids, "t1", confirm=3, kinds=("micrograph",), log=lambda *a: None)
    monkeypatch.setattr(storage, "_rename", real)
    rows = storage.purged_rows(prj, "t1", states=None)
    held = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(prj.root, storage.QUARANTINE)) for f in fs
            if f != "manifest.json"]
    assert len(held) == 2 and {r["held"] for r in rows} >= set(held)       # every held file has its row
    assert len(os.listdir(mics)) == 1
    out = storage.restore(prj, "t1", log=lambda *a: None)
    assert out["n_failed"] == 0 and len(os.listdir(mics)) == 3 and not storage.purged_movies(prj)
    # a move that fails (not a kill) leaves no row behind

    def refuse(src, dst):
        raise PermissionError("no")
    monkeypatch.setattr(storage, "_rename", refuse)
    out = storage.quarantine(prj, ids[:1], "t2", confirm=1, kinds=("micrograph",), log=lambda *a: None)
    assert out["moved"] == 0 and out["n_failed"] == 1
    # (and no "none" row either: its file is in place, so the micrograph is not purged; recorded as
    # purged, it would be left out of later passes)
    assert storage.purged_rows(prj, "t2", states=None) == [] and ids[0] not in storage.purged_movies(prj)
