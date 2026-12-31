# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An open that fails says why on the page (CPU, seconds): a catalog file this account cannot write (which one, whose),
a project file cut short (which one) and any other error each answer a JSON detail in words - never a bare "Internal
Server Error" - and the traceback goes to the dashboard's terminal (the uvicorn.error logger). The error's own words,
account names and commands only for the OS account running the dashboard; a project's users get fixed words.

    CELERIS_DEVICE=cpu pytest -q tests/test_project_open_errors.py
"""
import json
import logging
import os
import socket
import sqlite3
import time

import pytest

from celeris import webapp, webapp_open
from celeris.project import Project

needs_modes = pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0,
                                 reason="a file this account cannot write (POSIX, not root)")


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def dash(tmp_path, monkeypatch):
    """A served dashboard (as celeris-web runs it) and its test client; server errors answered, not raised."""
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    port = _port()
    monkeypatch.setenv(webapp.PORT_ENV, str(port))
    app = webapp.create(str(tmp_path / "w"), served=True, port=port)
    yield app, TestClient(app, raise_server_exceptions=False)
    webapp.stop_background()


ACCOUNT = hasattr(os, "getuid")    # (a client is taken for the dashboard's OS account by its socket's uid: not on Windows,
                                   # where webapp _is_account never matches - those checks run on Linux / macOS only)


def _as_account(app, monkeypatch):
    """A client the dashboard takes for its own OS account (a loopback socket of this uid: webapp _is_account)."""
    from fastapi.testclient import TestClient
    monkeypatch.setattr("celeris.webapp_security.peer_uid", lambda *a: os.getuid())
    return TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))


@pytest.fixture
def terminal():
    """The records the dashboard's terminal gets (uvicorn's error logger)."""
    got = []

    class H(logging.Handler):
        def emit(self, rec):
            got.append(rec)
    h, lg = H(level=logging.DEBUG), logging.getLogger("uvicorn.error")
    old = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    yield got
    lg.removeHandler(h)
    lg.setLevel(old)


def _detail(r):
    assert r.headers.get("content-type", "").startswith("application/json"), (r.status_code, r.text)
    d = r.json()["detail"]
    assert "Internal Server Error" not in d, d
    return d


@needs_modes
def test_a_catalog_file_this_account_cannot_write_is_named(tmp_path, dash, monkeypatch):
    """project.db made read-only (a -wal / -shm can be removed by SQLite at any moment: the route is checked with the
    catalog itself, the -wal below in a folder SQLite does not use)."""
    app, c = dash
    p = Project(str(tmp_path / "p"))
    db = os.path.join(p.root, "project.db")
    mode = os.stat(db).st_mode & 0o777
    os.chmod(db, 0o444)
    try:
        if os.access(db, os.W_OK):
            pytest.skip("this account writes a read-only file (capabilities)")
        r = c.post("/api/project/open", json=dict(root=p.root))
        assert r.status_code == 503, r.text
        d = _detail(r)                             # a project's user: which file, no accounts, no command
        assert "catalog file project.db:" in d and "cannot read and write" in d and "ask the person" in d, d
        assert "chmod" not in d and "chown" not in d and p.root not in d, d
        assert p.root not in app.state.serving
        ca = _as_account(app, monkeypatch)
        d = _detail(ca.post("/api/project/open", json=dict(root=p.root)))
        assert "catalog file project.db:" in d and "chmod u+rw" in d, d
        monkeypatch.setattr(webapp_open, "_account_of", lambda path: "someone_else")     # (a file of another account)
        d = _detail(ca.post("/api/project/open", json=dict(root=p.root)))
        assert "belongs to the account someone_else" in d and "sudo chown" in d and "start the dashboard as" in d, d
    finally:                                       # (a -wal / -shm SQLite made meanwhile took project.db's mode)
        for f in webapp_open.CATALOG_FILES:
            if os.path.exists(os.path.join(p.root, f)):
                os.chmod(os.path.join(p.root, f), mode)
    r = c.post("/api/project/open", json=dict(root=p.root))
    assert r.status_code == 200 and r.json()["root"] == p.root, r.text


@needs_modes
def test_a_wal_of_another_account_is_named(tmp_path):
    root = str(tmp_path / "q")
    os.makedirs(root)
    for name in ("project.db", "project.db-wal"):
        open(os.path.join(root, name), "wb").close()
    wal = os.path.join(root, "project.db-wal")
    assert webapp_open.catalog_file_problem(root) == ""
    os.chmod(wal, 0o444)
    try:
        if os.access(wal, os.W_OK):
            pytest.skip("this account writes a read-only file (capabilities)")
        d = webapp_open.catalog_file_problem(root)
        assert "catalog file project.db-wal" in d and "ask the person" in d, d
        assert "chmod u+rw" in webapp_open.catalog_file_problem(root, account=True)
        # the same file met as SQLite's own error (a -wal made after the look): named too
        code, d = webapp_open.open_failure(root, sqlite3.OperationalError("attempt to write a readonly database"))
        assert code == 503 and "project.db-wal" in d, d
    finally:
        os.chmod(wal, 0o644)
    os.remove(wal)                                 # (gone meanwhile: no problem)
    assert webapp_open.catalog_file_problem(root) == ""


def test_a_truncated_job_file_is_named(tmp_path, dash, monkeypatch, terminal):
    app, c = dash
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Select", {}, [], "s0")
    jf = os.path.join(j.path, "job.json")
    os.makedirs(j.path, exist_ok=True)
    with open(jf, "w", encoding="utf-8") as f:     # cut short, as by a crash or a full disk
        f.write('{"name": "s0", "ty')
    good = os.path.join(p.root, "project.json")    # (a sound file held by the same reader: never the one named)
    looked = []                                    # (every file the module opens to check it)
    monkeypatch.setattr(webapp_open, "open", lambda f, *a, **k: looked.append(f) or open(f, *a, **k), raising=False)
    orig = Project.__init__

    def reads_it(self, root, *a, **kw):            # (a reader of the job file inside the open: its path in a local)
        if os.path.abspath(root) == p.root:
            db, other, path = os.path.join(root, "project.db"), good, jf    # noqa: F841 - frame locals looked at
            with open(path, encoding="utf-8") as fh:
                json.load(fh)
        return orig(self, root, *a, **kw)
    monkeypatch.setattr(Project, "__init__", reads_it)
    r = c.post("/api/project/open", json=dict(root=p.root))
    assert r.status_code == 500, r.text
    d = _detail(r)
    assert os.path.relpath(jf, p.root) in d and "backup" in d and "JSONDecodeError" not in d, d
    assert any(rec.exc_info and rec.exc_info[0] is json.JSONDecodeError and p.root in rec.getMessage()
               for rec in terminal), terminal
    assert p.root not in app.state.serving
    assert os.path.normpath(jf) in [os.path.normpath(f) for f in looked], looked     # (jobs/NNN joined: \ and / on Windows)
    assert not any(os.path.basename(f).startswith("project.db") for f in looked), looked
    if ACCOUNT:
        d = _detail(_as_account(app, monkeypatch).post("/api/project/open", json=dict(root=p.root)))
        assert os.path.relpath(jf, p.root) in d and "JSONDecodeError" in d, d
    monkeypatch.setattr(Project, "__init__", orig)
    r = c.post("/api/project/open", json=dict(root=p.root))           # the open itself does not read job files
    assert r.status_code == 200 and r.json()["root"] == p.root, r.text


def test_any_other_error_is_said_and_logged(tmp_path, dash, monkeypatch, terminal):
    app, c = dash
    p = Project(str(tmp_path / "p"))
    orig = Project.__init__
    slow = []

    def boom(self, root, *a, **kw):
        if os.path.abspath(root) == p.root:
            if slow:
                time.sleep(1.5)                    # (past FIRST_WAIT_S: the page gets 202, then the answer by poll)
            raise RuntimeError("something odd in /elsewhere/private/thing")
        return orig(self, root, *a, **kw)
    monkeypatch.setattr(Project, "__init__", boom)
    r = c.post("/api/project/open", json=dict(root=p.root))
    assert r.status_code == 500, r.text
    d = _detail(r)
    assert d.startswith("An unexpected error stopped the open (RuntimeError).") and "terminal" in d, d
    assert "/elsewhere" not in d, d
    assert "elsewhere" not in json.dumps(c.get("/api/status").json()), "the error went to the page's log"
    assert any(rec.exc_info and rec.exc_info[0] is RuntimeError and p.root in rec.getMessage() for rec in terminal)
    slow.append(1)
    r = c.post("/api/project/open", json=dict(root=p.root), headers={"X-Celeris-Tasks": "1"})
    assert r.status_code == 202 and r.json()["task"], r.text
    for _ in range(40):
        q = c.get("/api/task", params={"id": r.json()["task"]})
        if q.status_code != 202:
            break
    assert q.status_code == 500 and "An unexpected error stopped the open (RuntimeError)" in _detail(q), q.text
    slow.clear()
    if ACCOUNT:
        d = _detail(_as_account(app, monkeypatch).post("/api/project/open", json=dict(root=p.root)))
        assert "RuntimeError: something odd in /elsewhere/private/thing" in d, d
    assert p.root not in app.state.serving


def test_open_failure_words(tmp_path):
    """Each known cause in words; the error's own words only for the OS account running the dashboard."""
    import errno
    from celeris import catalogdb
    root = str(tmp_path / "p")
    os.makedirs(root)
    e = RuntimeError("bad thing near a private folder")
    code, d = webapp_open.open_failure(root, e)
    assert code == 500 and "(RuntimeError)" in d and "private" not in d, d
    assert "RuntimeError: bad thing near a private folder" in webapp_open.open_failure(root, e, account=True)[1]
    code, d = webapp_open.open_failure(root, OSError(errno.ENOSPC, "No space left on device"))
    assert code == 503 and "disk that holds the project is full" in d, d
    code, d = webapp_open.open_failure(root, sqlite3.DatabaseError("database disk image is malformed"))
    assert code == 503 and "celeris check-catalog" in d and "celeris repair-catalog" in d and "malformed" not in d, d
    assert "malformed" in webapp_open.open_failure(root, sqlite3.DatabaseError("database disk image is malformed"),
                                                   account=True)[1]
    refused = catalogdb.CatalogRefused("held by process 4242 of another machine")
    code, d = webapp_open.open_failure(root, refused)
    assert code == 503 and "4242" not in d and "cannot be written now" in d, d
    assert "4242" in webapp_open.open_failure(root, refused, account=True)[1]
    try:                                           # raised from: the cause counts
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError as x:
            raise RuntimeError("write failed") from x
    except RuntimeError as x:
        assert "disk that holds the project is full" in webapp_open.open_failure(root, x)[1]
    try:                                           # an error handled and replaced (from None): not its cause
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError:
            raise RuntimeError("something else") from None
    except RuntimeError as x:
        assert "disk that holds" not in webapp_open.open_failure(root, x)[1]
    try:                                           # a ValueError that is no decode error names no file
        bad = os.path.join(root, "x.json")
        with open(bad, "w") as f:
            f.write("{")
        raise ValueError(f"a setting refused while {bad} was open")
    except ValueError as x:
        code, d = webapp_open.open_failure(root, x)
        assert code == 500 and "x.json" not in d and "backup" not in d, d
    import logging
    logging.disable(logging.CRITICAL)              # (the traceback it logs holds the surrogate: a captured log that
    try:                                           # pytest-xdist cannot send from its worker - an INTERNALERROR)
        code, d = webapp_open.failure_answer(root, RuntimeError("name \udcff"), account=True)
    finally:
        logging.disable(logging.NOTSET)
    assert code == 500 and d.encode("utf-8")       # (a lone surrogate: still a JSON answer)
