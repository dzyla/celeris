# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data-safety regression tests, Project.delete_job:
- A queued job's folder was moved to the Trash before its status changed: a queue pass (this dashboard's thread or
  a second dashboard) could claim it meanwhile and start it in the Trash. Now it is cancelled in one statement first.
- The folders were moved first and the catalog written after; when that write failed (catalog busy past BUSY_S,
  a full disk, a kill) the Trash held a job the catalog still listed as finished, and Empty Trash deleted it as "a
  deleted job". Now the folders go back.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_delete.py
"""
import os
import sqlite3

import pytest

import celeris.project as P
from celeris import clearing, mapcatalog, scheduler
from celeris.project import Project


def test_a_queued_job_being_deleted_cannot_be_claimed(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    prj.set_status(prj.job(j.id), "queued")
    claimed = []
    real_move = P.shutil.move

    def move(src, dst, *a, **k):                 # the queue pass, while the folder is being moved
        if not claimed:
            claimed.append(scheduler._claim(prj, prj.job(j.id)))
        return real_move(src, dst, *a, **k)
    monkeypatch.setattr(P.shutil, "move", move)
    try:
        prj.delete_job(j.id)
    except ValueError:
        pass                                     # refused: what a fix may do
    st = prj.job(j.id).status
    assert claimed == [False], f"the queue started the job while it was being deleted (status now {st!r})"


Q = dict(log=lambda *a: None)


def _file(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * n)


def _locked(*a, **k):
    raise sqlite3.OperationalError("database is locked")


def _project(base):
    prj = Project(os.path.join(base, "P"))
    ex = prj.new_job("Extract", {}, [], "x")
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 10_000)
    _file(os.path.join(ex.path, "particles", "index.json"), 10)
    prj.set_status(ex, "finished", {})
    return prj, ex


def test_a_delete_the_catalog_refuses_leaves_the_job_where_it_was(tmp_path, monkeypatch):
    prj, ex = _project(str(tmp_path))
    monkeypatch.setattr(mapcatalog, "drop_job", _locked)
    with pytest.raises(sqlite3.OperationalError):
        prj.delete_job(ex.id)
    monkeypatch.undo()
    j = prj.job(ex.id)
    moved = not os.path.isfile(os.path.join(ex.data_path, "Particles", "m0.mrcs"))
    assert not (moved and j.status != "deleted"), \
        f"the folders went to the Trash but the catalog still has {j.name} as {j.status}"


def test_empty_trash_never_deletes_a_job_the_catalog_still_has(tmp_path, monkeypatch):
    prj, ex = _project(str(tmp_path))
    monkeypatch.setattr(mapcatalog, "drop_job", _locked)
    with pytest.raises(sqlite3.OperationalError):
        prj.delete_job(ex.id)
    monkeypatch.undo()
    assert prj.job(ex.id).status == "finished"
    ents = clearing.trash_entries(prj)
    try:
        clearing.empty_trash(prj, len(ents), **Q)
    except ValueError:
        pass
    alive = os.path.isfile(os.path.join(ex.data_path, "Particles", "m0.mrcs")) or any(
        os.path.isfile(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(prj.root, "Trash")) for f in fs
        if f == "m0.mrcs")
    assert alive, "Empty Trash deleted the stacks of a job the catalog still lists as finished"


@pytest.mark.parametrize("status", ["cancelled", "failed"])
def test_delete_and_clear_refuse_while_the_jobs_process_lives(tmp_path, status):
    """A stopped job's process still ending (SIGTERM, SIGKILL after 15 s), or one reaped as failed while it
    lives, writes into its folder; delete_job and clear_run (Restart in place) moved that folder to the Trash from under
    it. Both refuse while the job process start() made (`python -m celeris.scheduler <project> ...`) is alive, and
    go ahead once it has ended."""
    import subprocess
    import sys
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler", prj.root,
                             str(j.id)])
    try:
        prj.set_status(prj.job(j.id), "running", pid=proc.pid)
        prj.set_status(prj.job(j.id), status, dict(error="stopped by the user"))
        for act in (lambda: prj.clear_run(j.id), lambda: prj.delete_job(j.id)):
            with pytest.raises(ValueError, match="still ending"):
                act()
            assert os.path.isdir(prj.job(j.id).path) and prj.job(j.id).status == status
    finally:
        proc.kill()
        proc.wait()
    assert prj.job(j.id).status == status
    prj.clear_run(j.id)                          # its process gone: both go ahead
    prj.delete_job(j.id)
    assert prj.job(j.id).status == "deleted"


def test_a_refusal_for_a_shared_process_names_the_jobs_it_still_runs(tmp_path):
    """A job of a movie chain / Live process stopped while the process runs the chain's other
    jobs was refused with "ends within ~15 s" - it lasts while those run. The message names them."""
    import subprocess
    import sys
    prj = Project(str(tmp_path / "prj"))
    a = prj.new_job("Refine3D", dict(sym="C1"), [], "a")
    b = prj.new_job("Refine3D", dict(sym="C1"), [], "b")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler", prj.root,
                             str(a.id)])
    try:
        for x in (a, b):
            prj.set_status(prj.job(x.id), "running", pid=proc.pid)
        prj.set_status(prj.job(a.id), "cancelled", dict(error="stopped by the user"))
        with pytest.raises(ValueError) as e:
            prj.delete_job(a.id)
        msg = str(e.value)
        assert prj.job(b.id).name in msg and "while that job runs" in msg and "15 s" not in msg
    finally:
        proc.kill()
        proc.wait()


def test_a_job_run_inside_a_long_lived_process_is_not_held(tmp_path):
    """A job run inside another process (a dashboard, an MCP server, a script: not a job process) is deleted as
    before once it is not running, though that process lives on."""
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Select", dict(source=0), [], "s")
    prj.set_status(prj.job(j.id), "running", pid=os.getppid())   # (the test runner's parent: alive, no job process)
    prj.set_status(prj.job(j.id), "finished", {})
    prj.delete_job(j.id)
    assert prj.job(j.id).status == "deleted"


def test_a_deleted_job_is_not_deleted_again(tmp_path):
    """delete_job of a job already deleted (a second click, a second tab) was
    accepted: an empty Trash/<name>_2 entry listed as "a deleted job" and a second job.deleted record."""
    prj, ex = _project(str(tmp_path))
    prj.delete_job(ex.id)
    with pytest.raises(ValueError, match="deleted"):
        prj.delete_job(ex.id)
    assert sorted(os.listdir(os.path.join(prj.root, "Trash"))) == [ex.name]


def test_a_job_queued_again_while_its_folders_move_is_not_marked_deleted(tmp_path, monkeypatch):
    """The status was checked before the folders moved and written after, without
    a condition: a failed job resumed by another request meanwhile (queued) was marked deleted over it, its queued run
    lost and its folder in the Trash. Now the catalog write takes only the status it saw; the folders go back."""
    prj, ex = _project(str(tmp_path))
    prj.set_status(prj.job(ex.id), "failed", {})
    other = Project(prj.root)
    real_move = P.shutil.move
    done = []

    def move(src, dst, *a, **k):
        if not done:                              # another dashboard / tab resumes it while its folder moves
            done.append(1)
            with other._db() as c:
                c.execute("UPDATE jobs SET status='queued' WHERE id=?", (ex.id,))
        return real_move(src, dst, *a, **k)
    monkeypatch.setattr(P.shutil, "move", move)
    with pytest.raises(ValueError):
        prj.delete_job(ex.id)
    monkeypatch.undo()
    j = prj.job(ex.id)
    assert j.status == "queued"
    assert os.path.isfile(os.path.join(ex.data_path, "Particles", "m0.mrcs")) and os.path.isdir(ex.path)


def test_a_restore_the_catalog_refuses_leaves_the_run_in_the_trash(tmp_path, monkeypatch):
    """restore_run removed the job's fresh folder and moved the run's folders
    back before its catalog write; when that write failed the job held the run's folders without its rows, the rows'
    file stayed behind and no later restore could run ("the folder holds a run"). Now the folders go back where they
    were, so the restore can be tried again."""
    prj, ex = _project(str(tmp_path))
    with prj._db() as c:
        c.execute("INSERT INTO chunks (job_id, movie_id, n) VALUES (?, ?, ?)", (ex.id, 1, 5))
    prj.set_status(prj.job(ex.id), "failed", {})
    dst = prj.clear_run(ex.id)
    real_db = Project._db
    state = {"n": 0}

    import contextlib

    @contextlib.contextmanager
    def refusing(self):
        with real_db(self) as c:
            if os.path.lexists(ex.data_path):     # (the restore's own write: its folders are back by then)
                state["n"] += 1
                raise sqlite3.OperationalError("database is locked")
            yield c
    monkeypatch.setattr(Project, "_db", refusing)
    with pytest.raises(sqlite3.OperationalError):
        prj.restore_run(ex.id, dst)
    monkeypatch.undo()
    assert state["n"] == 1
    assert os.path.isfile(os.path.join(dst, P.RUN_ROWS)) and os.path.isdir(os.path.join(dst, "job"))
    assert os.path.isfile(os.path.join(dst, "data", "Particles", "m0.mrcs"))
    assert not os.path.lexists(ex.data_path) and os.path.isfile(os.path.join(ex.path, "job.json"))
    prj.restore_run(ex.id, dst)                    # tried again: the run back whole
    assert os.path.isfile(os.path.join(ex.data_path, "Particles", "m0.mrcs"))
    with prj._db() as c:
        assert c.execute("SELECT n FROM chunks WHERE job_id=?", (ex.id,)).fetchone()[0] == 5


def test_a_data_folder_that_cannot_move_leaves_the_job_where_it_was(tmp_path, monkeypatch):
    """delete_job moved the job folder and then the data folder before its
    rollback began: a data folder that could not move (no write permission in data/, a full disk on another file
    system) left the job folder in the Trash, the data where it was and the catalog unchanged."""
    import shutil
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Sharpen", {}, [], "s")
    prj.set_status(prj.job(j.id), "finished", {})
    j = prj.job(j.id)
    os.makedirs(j.data_path, exist_ok=True)
    open(os.path.join(j.data_path, "x.npy"), "w", encoding="utf-8").close()
    open(os.path.join(j.path, "summary_extra.txt"), "w", encoding="utf-8").close()
    real = shutil.move

    def move(a, b, *x, **k):
        if os.path.abspath(a) == os.path.abspath(j.data_path):
            raise PermissionError(13, "Permission denied", a)
        return real(a, b, *x, **k)
    monkeypatch.setattr(P.shutil, "move", move)
    with pytest.raises(OSError):
        prj.delete_job(j.id)
    assert os.path.exists(os.path.join(j.path, "summary_extra.txt"))
    assert os.path.exists(os.path.join(j.data_path, "x.npy"))
    assert prj.job(j.id).status == "finished"


def _failed_with_run(prj, label):
    j = prj.new_job("Refine3D", dict(sym="C1"), [], label)
    prj.set_status(prj.job(j.id), "failed", dict(error="x"))
    j = prj.job(j.id)
    open(os.path.join(j.path, "run_output.txt"), "w", encoding="utf-8").close()
    os.makedirs(j.data_path, exist_ok=True)
    open(os.path.join(j.data_path, "half1.mrc"), "w", encoding="utf-8").close()
    return j


def test_a_queued_job_is_not_cleared(tmp_path):
    """clear_run checked only that the job was not running: a second
    Restart that had read the job failed reached clear_run after the first had queued it, and moved the queued job's
    folder to the Trash under the queue (which may claim it at any moment). A queued / waiting job is refused."""
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    assert prj.job(j.id).status == "queued"
    open(os.path.join(prj.job(j.id).path, "queued_marker.txt"), "w", encoding="utf-8").close()
    with pytest.raises(ValueError):
        prj.clear_run(j.id)
    assert os.path.exists(os.path.join(prj.job(j.id).path, "queued_marker.txt"))


@pytest.mark.parametrize("second", ["clear", "delete"])
def test_a_job_being_cleared_is_neither_cleared_again_nor_deleted(tmp_path, monkeypatch, second):
    """Two Restarts of one failed job (two tabs) both passed clear_run's
    check; the second moved and wrote while the first was moving the run's folders (the rows of the run copied by one,
    deleted by the other; a folder made for the new run taken for the old one). The same for a delete meanwhile. A
    clear now reserves the job in the catalog first (params `clearing`, set only over no live reservation): a second
    clear or a delete is refused until it ends. Forced: the second request runs while the first is between its moves."""
    import shutil
    import threading
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    real = shutil.move
    first_moving, second_done = threading.Event(), threading.Event()
    out = {}

    def move(a, b, *x, **k):
        if threading.current_thread().name == "first" and not first_moving.is_set():
            first_moving.set()
            second_done.wait(2.0)                  # (the second request now, if it can)
        return real(a, b, *x, **k)
    monkeypatch.setattr(P.shutil, "move", move)

    def first():
        out["first"] = prj.clear_run(j.id)

    def other():
        first_moving.wait(5)
        try:
            out["second"] = (Project(prj.root).clear_run(j.id) if second == "clear"
                             else Project(prj.root).delete_job(j.id))
        except ValueError as e:
            out["second"] = e
        second_done.set()
    ts = [threading.Thread(target=first, name="first"), threading.Thread(target=other, name="second")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    assert isinstance(out.get("second"), ValueError), out
    dst = out["first"]
    assert os.path.exists(os.path.join(dst, "job", "run_output.txt")) and os.path.exists(
        os.path.join(dst, "data", "half1.mrc"))
    k = prj.job(j.id)
    assert k.status == "failed" and "clearing" not in k.params
    prj.delete_job(j.id)                         # (the reservation is gone: a delete now goes ahead)


def test_a_clear_after_a_delete_started_is_refused(tmp_path, monkeypatch):
    """If delete_job only looked for a clear's reservation, then moved the job folder, a clear starting after that look
    could reserve the job, move its data folder to a Trash entry of its own and release, and the delete then pass its
    final check - the job's files split over two Trash entries. A delete reserves the job as a clear does. Forced: the clear runs just after the delete moved the job folder."""
    import shutil
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    real = shutil.move
    out = {}

    def move(a, b, *x, **k):
        got = real(a, b, *x, **k)
        if not out:
            out["at"] = True
            try:
                out["clear"] = Project(prj.root).clear_run(j.id)
            except ValueError as e:
                out["clear"] = e
        return got
    monkeypatch.setattr(P.shutil, "move", move)
    dst = prj.delete_job(j.id)
    monkeypatch.setattr(P.shutil, "move", real)
    assert isinstance(out.get("clear"), ValueError), out
    assert os.path.exists(os.path.join(dst, "data", "half1.mrc")) and os.path.exists(os.path.join(dst, "run_output.txt"))
    assert prj.job(j.id).status == "deleted"


@pytest.mark.parametrize("what", ["delete", "clear"])
def test_a_move_across_file_systems_cut_short_leaves_the_files_whole_in_one_place(tmp_path, monkeypatch, what):
    """With data/ on another file system, shutil.move copies the data folder into the Trash and then removes it file
    by file; a failure there (an unwritable sub-folder) comes before the move is registered for the undo, and the job
    would keep an incomplete data folder beside a copy in the Trash. Across file systems the folder is copied whole and its original removed only after the catalog write. Forced: data/
    reads as another file system, and a move of it removes one file and fails as such a move would."""
    import shutil
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    for i in range(3):
        open(os.path.join(j.data_path, f"part{i}.mrc"), "w", encoding="utf-8").close()
    want = sorted(os.listdir(j.data_path))
    real_move, real_same = shutil.move, getattr(P, "_same_fs", None)

    def move(a, b, *x, **k):
        if os.path.abspath(a) == os.path.abspath(j.data_path):       # (shutil.move across file systems: the copy,
            shutil.copytree(a, b)                                    # then the source removed file by file - cut
            os.remove(os.path.join(a, "part0.mrc"))                  # short)
            raise PermissionError(13, "Permission denied", os.path.join(a, "part1.mrc"))
        return real_move(a, b, *x, **k)
    monkeypatch.setattr(P.shutil, "move", move)
    if real_same is not None:
        monkeypatch.setattr(P, "_same_fs", lambda src, d: os.path.abspath(src) != os.path.abspath(j.data_path))
    try:
        dst = prj.delete_job(j.id) if what == "delete" else prj.clear_run(j.id)
    except OSError:
        dst = None
    monkeypatch.setattr(P.shutil, "move", real_move)
    here = sorted(os.listdir(j.data_path)) if os.path.isdir(j.data_path) else []
    there = sorted(os.listdir(os.path.join(dst, "data"))) if dst and os.path.isdir(os.path.join(dst, "data")) else []
    assert (here, there) in ((want, []), ([], want)), f"data here {here}, in the Trash {there}"


def test_a_reservation_is_released_whatever_sqlite_reads_its_time_back_as(tmp_path, monkeypatch):
    """A reservation compared by its time, a float, through SQLite's JSON fails: SQLite 3.46 reads 1796575367.283234
    back as 1796575367.2832341, so the release (and a later take-over and Delete's final write) matches no row and the
    job stays reserved for good. The mark is compared by a text token. (A time comparison fails only where SQLite's
    JSON loses that digit, 3.46.1 here; newer SQLite reads it back.)"""
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    monkeypatch.setattr(P.time, "time", lambda: 1796575367.283234)
    scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    assert "clearing" not in prj.job(j.id).params
    prj.delete_job(j.id)
    monkeypatch.undo()
    assert prj.job(j.id).status == "deleted"


def test_a_restart_writes_nothing_after_its_reservation_is_released(tmp_path, monkeypatch):
    """A release that wrote job.json after taking the reservation's mark off would let a Delete between the two move
    the (queued) job's folder to the Trash, and the write make the folder again with status queued - a catalog rebuild
    reads it as a live job. job.json is written while the mark still holds the job. Forced: a Delete at the release's job.json write."""
    import inspect
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    real, seen = prj._write_job_json, {}

    def write(job):
        if not seen and any(f.function == "_release_clearing" for f in inspect.stack()):
            seen["at"] = True
            try:
                prj.delete_job(job.id)
                seen["deleted"] = True
            except ValueError as e:
                seen["refused"] = str(e)
        return real(job)
    monkeypatch.setattr(prj, "_write_job_json", write)
    scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    k = prj.job(j.id)
    assert seen.get("at")
    assert not (k.status == "deleted" and os.path.exists(os.path.join(k.path, "job.json"))), \
        "the deleted job's folder was made again by the restart's release"


def test_a_clear_whose_original_cannot_be_removed_queues_nothing(tmp_path, monkeypatch):
    """Across file systems, a run copied to the Trash, the catalog cleared and the job queued before the original is
    removed would leave a folder that cannot be removed (an undeletable sub-folder) only logged, and the job would run
    with the old files at its data path. The originals go before the catalog is touched; one that cannot go stops the clear, and the copy puts it back whole."""
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    for i in range(3):
        open(os.path.join(j.data_path, f"part{i}.mrc"), "w", encoding="utf-8").close()
    want = sorted(os.listdir(j.data_path))
    real = P._remove_tree

    def remove(p):
        if os.path.abspath(p) == os.path.abspath(j.data_path):
            os.remove(os.path.join(p, "part0.mrc"))
            raise PermissionError(13, "Permission denied", os.path.join(p, "part1.mrc"))
        return real(p)
    monkeypatch.setattr(P, "_same_fs", lambda src, d: os.path.abspath(src) != os.path.abspath(j.data_path))
    monkeypatch.setattr(P, "_remove_tree", remove)
    try:
        scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    except OSError:
        pass
    monkeypatch.setattr(P, "_remove_tree", real)
    k = prj.job(j.id)
    assert k.status == "failed", f"the job was {k.status} over a data folder that was not cleared"
    assert sorted(os.listdir(j.data_path)) == want
    assert os.path.isfile(os.path.join(j.path, "run_output.txt"))
    assert "clearing" not in k.params


def test_a_failed_job_json_write_still_releases_the_reservation(tmp_path, monkeypatch):
    """A release writing job.json and then removing the mark in one try: a full disk at the job.json write would skip
    the catalog's release, and Delete / Restart / Change settings would be refused for an hour. The release runs
    whatever that write did."""
    import errno
    import inspect
    prj = Project(str(tmp_path / "p"))
    j = _failed_with_run(prj, "r")
    real = prj._write_job_json

    def write(job):
        if any(f.function == "_release_clearing" for f in inspect.stack()):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(job)
    monkeypatch.setattr(prj, "_write_job_json", write)
    scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    monkeypatch.undo()
    assert "clearing" not in prj.job(j.id).params
    prj.delete_job(j.id)
    assert prj.job(j.id).status == "deleted"


def test_an_input_change_planned_before_a_delete_keeps_the_delete_s_reservation(tmp_path):
    """An input change of an upstream job plans the queued jobs after it (their whole parameters, read then) and writes
    them later; a Delete of one of them that reserves it in between must not lose its token to that write, roll its
    moves back and leave the job cancelled. The write keeps the catalog's
    reservation as it is."""
    prj = Project(str(tmp_path / "p"))
    up = prj.new_job("Sharpen", {}, [], "up")
    prj.set_status(prj.job(up.id), "finished", {})
    leaf = prj.new_job("MaskCreate", dict(map=up.id), [up], "leaf")
    prj.set_status(prj.job(leaf.id), "queued", {})
    leaf = prj.job(leaf.id)
    plan = [(leaf.id, list(leaf.inputs), dict(leaf.params))]     # (the plan: made from this read)
    token = prj._reserve_clearing(leaf, "deleted")               # (a Delete reserves the leaf)
    scheduler._repoint_apply(prj, plan)                          # (the plan is written)
    assert (prj.job(leaf.id).params.get("clearing") or {}).get("id") == token
