# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""`celeris jobs` / `celeris job` (jobhistory.py): the job list and one job, read only.

    CELERIS_DEVICE=cpu pytest -q tests/test_cli_jobs.py
"""
import hashlib
import json
import os

import numpy as np
import pytest

import celeris as cel
from celeris import cli, jobs, jobspec
from celeris.project import Project

N = 20


def _tree(root):
    """Every file's hash, but a WAL catalog's -wal / -shm (SQLite's own, made by any reader of a WAL catalog)."""
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(("-wal", "-shm")):
                continue
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


@pytest.fixture()
def prj_path(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", dict(picks=99, micrographs=98, box=24, out_apix=2.0, box_a_used=48.0, particle_a=30.0,
                                     dark=True), [], "beads")
    prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64), x_a=np.zeros(N, np.float32),
                                          y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
    prj.set_status(ex, "finished", dict(particles=N, box=24))
    params = jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=7)
    c2 = prj.new_job("Class2D", params, [ex], "first2d")
    with open(c2.log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"line {i}" for i in range(40)) + "\n")
    prj.set_status(c2, "finished", dict(particles=N, classes=7))
    bad = prj.new_job("Class2D", params, [ex], "broken")
    prj.set_status(bad, "failed", dict(error="out of memory"))
    return str(tmp_path / "prj")


def run(capsys, *a):
    try:
        rc = cli.main(list(a))
    except SystemExit as e:
        rc = e.code
    return rc, capsys.readouterr().out


def test_jobs_table(prj_path, capsys):
    before = _tree(prj_path)
    rc, out = run(capsys, "jobs", prj_path)
    assert rc == 0
    for w in ("beads", "first2d", "broken", "failed", "finished"):
        assert w in out
    assert out.index("beads") < out.index("first2d") < out.index("broken")
    assert f"{N}" in out and "7" in out                      # key numbers
    assert "Extract:" in out or "Extract particles:" in out or ": " in out.split("\n\n")[-1]
    desc = out.strip().split("\n\n")[-1].splitlines()
    assert len(desc) == 2                                    # one line per job type present
    assert all(len(x) > 20 for x in desc)
    assert _tree(prj_path) == before


def test_jobs_filters_and_json(prj_path, capsys):
    rc, out = run(capsys, "jobs", prj_path, "--json", "--status", "finished")
    rows = json.loads(out)
    assert [r["label"] for r in rows] == ["beads", "first2d"]
    assert rows[1]["inputs"] == [1] and rows[1]["description"]
    rc, out = run(capsys, "jobs", prj_path, "--type", "Class2D", "--json")
    assert len(json.loads(out)) == 2
    rc, out = run(capsys, "jobs", prj_path, "--type", "Class2D", "--status", "running")
    assert out.startswith("no jobs match")


def test_narrow_terminal(prj_path, monkeypatch):
    from celeris import jobhistory
    out = jobhistory.table(prj_path, width=60)
    assert max(len(x) for x in out.split("\n\n")[0].splitlines()) <= 60


def test_job_shows_settings_inputs_log(prj_path, capsys):
    before = _tree(prj_path)
    rc, out = run(capsys, "job", prj_path, "2", "--log", "5")
    assert rc == 0
    assert "first2d" in out and "n_classes = 7" in out
    assert "(other settings at their defaults)" in out
    assert "001  " in out and "beads" in out                  # the input job
    assert "line 39" in out and "line 34" not in out and "line 35" in out
    assert "classes: 7" in out
    rc, out = run(capsys, "job", prj_path, "2", "--json")
    d = json.loads(out)
    assert d["settings_changed"]["n_classes"] == 7 and d["inputs"][0]["label"] == "beads" and len(d["log"]) == 20
    rc, out = run(capsys, "job", prj_path, "99")
    assert rc == 1 and "no job 99" in out
    assert _tree(prj_path) == before


def test_job_lists_required_settings(tmp_path, capsys):
    """A settings class with a required field (MotionCtf: apix) has no default to compare with: its settings were all
    reported as "none differ" (a tutorial MotionCtf with a gain, 200 kV and flip_y read as all defaults)."""
    from celeris import moviejobs, pipeline
    prj = Project(str(tmp_path / "prj"))
    mov = prj.new_job("Import", jobspec.params_of(moviejobs.ImportSettings(movies="m/*.tiff")), [], "movies")
    prj.set_status(mov, "finished", dict(movies=2))
    p = jobspec.params_of(pipeline.MotionSettings(apix=0.885, kv=200.0, flip_y=True)) | dict(movies=mov.id)
    mc = prj.new_job("MotionCtf", p, [mov], "mc")
    prj.set_status(mc, "finished", dict(micrographs=2))
    rc, out = run(capsys, "job", str(tmp_path / "prj"), str(mc.id))
    assert rc == 0
    part = out.split("Settings that differ from the defaults:")[1].split("Summary")[0]
    assert "apix = 0.885" in part and "kv = 200.0" in part and "flip_y = True" in part
    assert "cs_mm" not in part                                # at its default


def test_no_project(tmp_path, capsys):
    rc, out = run(capsys, "jobs", str(tmp_path))
    assert rc == 1 and "no Celeris project" in out
    assert not os.listdir(tmp_path)


def _wal_catalog(root):
    import sqlite3
    root.mkdir()
    w = sqlite3.connect(root / "project.db")
    w.execute("PRAGMA journal_mode=WAL")
    w.execute("PRAGMA wal_autocheckpoint=0")
    w.execute("CREATE TABLE jobs (id INTEGER, type TEXT, name TEXT, label TEXT, status TEXT, inputs TEXT, params TEXT,"
              " created REAL, updated REAL)")
    w.execute("INSERT INTO jobs VALUES (1, 'Class2D', '001_class2d_a', 'a', 'finished', '[]', '{}', 1, 2)")
    w.commit()
    return w


def _no_shm(monkeypatch):
    """No connection to the live catalog can map its shared memory (a Windows drive seen from WSL): the read-only open
    and the backup-API snapshot fail."""
    import sqlite3
    from celeris import catalogdb, jobhistory

    def no_shm(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(jobhistory, "_select", no_shm)
    monkeypatch.setattr(catalogdb, "snapshot", no_shm)
    monkeypatch.setattr(jobhistory, "COPY_PAUSE_S", 0.0)


def test_wal_catalog_without_shared_memory_read_from_identical_copies(tmp_path, monkeypatch, capsys):
    """No read-only open, no snapshot, no dashboard reachable: the catalog and its WAL are copied twice and read when
    the two copies are byte-identical (the WAL's commits seen); the project's files as they were."""
    from celeris import jobhistory
    root = tmp_path / "prj"
    w = _wal_catalog(root)                        # kept open: the row lives only in the WAL
    assert (root / "project.db-wal").stat().st_size > 0
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    _no_shm(monkeypatch)
    assert [r["label"] for r in jobhistory._Store(str(root)).rows()] == ["a"]
    assert "identical consecutive copies" in capsys.readouterr().err
    after = {p.name: p.read_bytes() for p in root.iterdir()}
    w.close()
    assert after == before


def _mutating_copies(monkeypatch, bad):
    """shutil.copyfile in jobhistory, with copies number `bad` (0-based, of project.db) changed by one byte - as a
    commit landing during that copy would."""
    from celeris import jobhistory
    real, n = jobhistory.shutil.copyfile, [0]

    def copy(src, dst):
        real(src, dst)
        if os.path.basename(dst) == "project.db":
            k = n[0]
            n[0] += 1
            if k in bad:
                with open(dst, "r+b") as f:
                    f.seek(100 + k)
                    b = f.read(1)
                    f.seek(100 + k)
                    f.write(bytes([b[0] ^ 0xFF]))
    monkeypatch.setattr(jobhistory.shutil, "copyfile", copy)
    return n


def test_changing_copies_are_retried_then_refused(tmp_path, monkeypatch, capsys):
    """Copies that differ (a write between or during them) are not read: copies 0 and 1 changed, 2 and 3 identical ->
    read at the fourth; every copy changed -> refused after COPY_TRIES, with the reasons and the hint."""
    from celeris import jobhistory
    root = tmp_path / "prj"
    w = _wal_catalog(root)
    _no_shm(monkeypatch)
    n = _mutating_copies(monkeypatch, bad={0, 1})
    assert [r["label"] for r in jobhistory._Store(str(root)).rows()] == ["a"] and n[0] == 4
    n = _mutating_copies(monkeypatch, bad=set(range(10)))
    with pytest.raises(RuntimeError, match="no two consecutive copies"):
        jobhistory._Store(str(root)).rows()
    rc, out = run(capsys, "jobs", str(root))
    assert rc == 1 and "backup API" in out and "--host" in out and "mirrored networking" in out
    w.close()


def test_wsl_same_host_owner_uses_the_heartbeat(monkeypatch):
    """WSL shares the Windows hostname: a Windows dashboard's owner record looks like this machine's, its pid is not
    visible here. On WSL the heartbeat decides (live within OWNER_STALE_S), elsewhere the pid as before."""
    import time
    from celeris import catalogdb, jobhistory
    rec = dict(host=catalogdb._host(), pid=2 ** 22 - 3, beat=time.time() - 5)
    monkeypatch.setattr(jobhistory, "_in_wsl", lambda: True)
    assert jobhistory.owner_live(rec)
    assert not jobhistory.owner_live(dict(rec, beat=time.time() - 2 * catalogdb.OWNER_STALE_S))
    monkeypatch.setattr(jobhistory, "_in_wsl", lambda: False)
    assert not jobhistory.owner_live(rec)


def test_live_catalog_read_through_catalogdb_read_only(prj_path, monkeypatch):
    """A live catalog (rollback journal: no -wal while a dashboard writes it) is opened through catalogdb.connect
    read-only (mode=ro, SQLite's locks kept), never immutable=1."""
    import sqlite3
    from celeris import catalogdb, jobhistory
    db = os.path.join(prj_path, "project.db")
    c = sqlite3.connect(db)
    c.execute("PRAGMA journal_mode=DELETE")                   # (as on a network file system)
    c.close()
    seen, real = [], sqlite3.connect

    def spy(db, *a, **k):
        seen.append(str(db))
        return real(db, *a, **k)
    monkeypatch.setattr(sqlite3, "connect", spy)
    rows = jobhistory._Store(prj_path).rows()
    assert [r["label"] for r in rows] == ["beads", "first2d", "broken"]
    assert seen and all("immutable" not in u for u in seen) and all("mode=ro" in u for u in seen), seen
    assert seen[0] == catalogdb._ro_uri(db)
    assert not os.path.exists(db + "-wal") and not os.path.exists(db + "-shm")


def test_snapshot_through_the_backup_api(tmp_path, monkeypatch):
    """The read-only connection fails: the backup API's snapshot (a consistent copy) is read, the WAL's commits in it."""
    import sqlite3
    from celeris import jobhistory
    root = tmp_path / "prj"
    w = _wal_catalog(root)

    def fail(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(jobhistory, "_select", fail)
    before = {p: (root / p).read_bytes() for p in ("project.db", "project.db-wal")}
    assert [r["label"] for r in jobhistory._Store(str(root)).rows()] == ["a"]
    assert {p: (root / p).read_bytes() for p in before} == before
    w.close()


@pytest.mark.parametrize("name", ["p%23q", "p%3fq", "p%2fq", "p#r", "p%q"] + ["p?q#r"] * (os.name != "nt"))     # (no ? in a Windows name)
def test_project_paths_with_uri_characters(tmp_path, name):
    """%, ? and # in a project's folder name are encoded: the catalog opened is the one in that folder."""
    from celeris import catalogdb, jobhistory
    root = tmp_path / name
    _wal_catalog(root).close()
    assert [r["label"] for r in jobhistory._Store(str(root)).rows()] == ["a"]
    assert "%25" in catalogdb.file_uri(str(tmp_path / "a%b")) and "#" not in catalogdb.file_uri(str(tmp_path / "a#b"))


def test_windows_file_uri():
    from celeris import catalogdb
    assert catalogdb.file_uri("C:\\Data\\a%23 b#\\project.db", nt=True, mode="ro") == \
        "file:///C:/Data/a%2523%20b%23/project.db?mode=ro"
    assert catalogdb.file_uri("\\\\server\\share\\p.db", nt=True) == "file:////server/share/p.db"


def _owner_server(rows, root_name, params):
    """A minimal dashboard: GET /api/project (the job list, as webapp's: inputs by name) and /api/project/job."""
    import http.server
    import threading
    from urllib.parse import parse_qs, urlsplit

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urlsplit(self.path)
            if u.path == "/api/project":
                names = {r["id"]: r["name"] for r in rows}
                body = dict(root="E:\\\\data\\\\" + root_name, open=True, jobs=[
                    dict(id=r["id"], name=r["name"], type=r["type"], label=r["label"], status=r["status"],
                         inputs=[names[i] for i in r["inputs"]], created=r["created"], updated=r["updated"])
                    for r in rows])
            elif u.path == "/api/project/job":
                body = dict(params=params[int(parse_qs(u.query)["job"][0])])
            else:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_unreadable_catalog_is_read_through_its_dashboard(prj_path, monkeypatch, capsys):
    """A set-up seen in use: a WAL catalog on a Windows drive seen from WSL, a Windows dashboard serving it - neither a
    read-only connection nor a backup-API snapshot works here. The job list and one job's settings come from the
    dashboard recorded in .catalog-owner.json (its read-only GET routes); a dashboard gone, or with another project
    open, gives the refusal."""
    import sqlite3
    import time
    from celeris import catalogdb, jobhistory
    rows = jobhistory._Store(prj_path).rows(True)
    params = {r["id"]: r["params"] for r in rows}
    _no_shm(monkeypatch)

    def busy(*a, **k):                            # (the catalog keeps changing: no identical copies either)
        raise jobhistory.CatalogUnreadable("no two consecutive copies were identical")
    monkeypatch.setattr(jobhistory, "_stable_copy", busy)
    srv = _owner_server(rows, os.path.basename(prj_path), params)
    owner = os.path.join(prj_path, catalogdb.OWNER)

    def record(beat=None, url=None):
        with open(owner, "w", encoding="utf-8") as f:
            json.dump(dict(host="windows-box", pid=4242, url=url or f"http://127.0.0.1:{srv.server_port}/project",
                           beat=time.time() if beat is None else beat), f)
    try:
        record()
        rc, out = run(capsys, "jobs", prj_path)
        assert rc == 0 and out.index("beads") < out.index("first2d") < out.index("broken")
        rc, out = run(capsys, "job", prj_path, "2", "--log", "5")
        assert rc == 0 and "n_classes = 7" in out and "001  " in out and "line 39" in out
        record(beat=time.time() - 2 * catalogdb.OWNER_STALE_S)            # the dashboard is gone
        rc, out = run(capsys, "jobs", prj_path)
        assert rc == 1 and "backup API" in out and "not running" in out
        record(url="http://127.0.0.1:9/project")                           # recorded, but nothing answers
        rc, out = run(capsys, "jobs", prj_path)
        assert rc == 1 and "could not be read" in out
    finally:
        srv.shutdown()
    os.remove(owner)
    rc, out = run(capsys, "jobs", prj_path)                                # no dashboard recorded
    assert rc == 1 and "no dashboard" in out
