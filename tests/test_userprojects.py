# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""userprojects: one project list per user, shared by every dashboard and cel.open."""
import json
import os
import threading

import pytest


def test_add_forget_adopt_and_concurrent_writers(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_PROJECTS", raising=False)
    from celeris import userprojects as up
    assert up.path() == os.path.join(str(tmp_path / "cfg"), "projects.json")
    up.add(str(tmp_path / "a"))
    up.add(str(tmp_path / "b"))
    up.add(str(tmp_path / "a"))                                   # again: moved to the top, not doubled
    assert [os.path.basename(x["root"]) for x in up.read()] == ["a", "b"]
    assert all(x["host"] for x in up.read())
    old = tmp_path / "workdir" / "projects.json"                  # an older dashboard's own list
    old.parent.mkdir()
    old.write_text(json.dumps(dict(projects=[dict(root=str(tmp_path / "c"), opened=1.0)])), encoding="utf-8")
    up.adopt(str(old))
    up.forget(str(tmp_path / "c"))
    up.adopt(str(old))                                            # once per file: a forgotten one stays forgotten
    assert "c" not in [os.path.basename(x["root"]) for x in up.read()]
    ts = [threading.Thread(target=up.add, args=(str(tmp_path / f"p{i}"),)) for i in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len({x["root"] for x in up.read()}) == 22              # every writer kept its project
    assert not os.path.exists(up.path() + ".lock")


def test_open_remembers_and_dashboards_share(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_PROJECTS", raising=False)
    import celeris as cel
    from celeris import webapp
    cel.open(str(tmp_path / "proj"), create=True)
    assert [x["root"] for x in cel.projects()] == [os.path.normpath(str(tmp_path / "proj"))]
    assert cel.projects()[0]["exists"]
    one, two = webapp.Projects(str(tmp_path / "w1")), webapp.Projects(str(tmp_path / "w2"))
    os.makedirs(tmp_path / "w1", exist_ok=True)
    one.add(str(tmp_path / "other"))
    roots = [x["root"] for x in two.list()]                       # the second dashboard sees the first one's
    assert os.path.normpath(str(tmp_path / "other")) in roots and roots[1].endswith("proj")


def test_restart_without_project_resumes_only_its_own_live_session(tmp_path, monkeypatch):
    """A dashboard restarted without --project reopens the project it had open itself when that project's live
    session runs (webapp.create), not the last one any dashboard opened (the shared list's first)."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_PROJECTS", raising=False)
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    mine, other = Project(str(tmp_path / "mine")), Project(str(tmp_path / "other"))
    for p in (mine, other):
        json.dump(dict(stages={"motion": dict(state="running")}), open(os.path.join(p.root, "live.json"), "w", encoding="utf-8"))
    w1, w2 = str(tmp_path / "w1"), str(tmp_path / "w2")
    TestClient(webapp.create(w1, project_dir=mine.root))
    TestClient(webapp.create(w2, project_dir=other.root))            # the shared list's first is now "other"
    c = TestClient(webapp.create(w1))                                # w1 restarted without --project
    assert c.get("/api/project").json()["root"] == mine.root


def test_a_read_error_never_empties_the_list(tmp_path, monkeypatch):
    """A transient read error (a network file system) left read() at [], and add() then wrote a list of one project
    over everyone else's; a corrupt file is kept as .corrupt before the list starts again."""
    import builtins
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_PROJECTS", raising=False)
    from celeris import userprojects as up
    for n in "abc":
        up.add(str(tmp_path / n))
    real_open = builtins.open

    def flaky(f, *a, **k):
        if str(f) == up.path() and not (a and "w" in a[0]) and "w" not in k.get("mode", ""):
            raise OSError(116, "Stale file handle")
        return real_open(f, *a, **k)
    monkeypatch.setattr(builtins, "open", flaky)
    up.add(str(tmp_path / "d"))
    monkeypatch.setattr(builtins, "open", real_open)
    assert sorted(os.path.basename(x["root"]) for x in up.read()) == ["a", "b", "c"]
    with real_open(up.path(), "w") as fh:
        fh.write("{not json")
    up.add(str(tmp_path / "e"))
    assert [os.path.basename(x["root"]) for x in up.read()] == ["e"]
    assert os.path.exists(up.path() + ".corrupt")


@pytest.mark.skipif(os.name == "nt", reason="POSIX project groups")
@pytest.mark.parametrize("allow_folder", [False, True])
def test_project_open_reports_group_assignment_failure(tmp_path, monkeypatch, allow_folder):
    import errno
    import grp
    from fastapi.testclient import TestClient
    from celeris import webapp

    root = tmp_path / "shared"
    group = grp.getgrgid(os.getegid()).gr_name
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    def chown(path, uid, gid):
        if not allow_folder or str(path) != str(root):
            raise PermissionError(errno.EPERM, "Operation not permitted", path)
    monkeypatch.setattr(os, "chown", chown)
    client = TestClient(webapp.create(str(tmp_path / "web")))
    result = client.post("/api/project/open", json={"root": str(root), "create": True, "group": group})
    assert result.status_code == 400
    assert group in result.json()["detail"]
    if not allow_folder:
        assert not (root / "project.db").exists()


def test_project_info_when_the_wal_goes(tmp_path, monkeypatch):
    """SQLite removes project.db-wal when its last connection closes: a -wal seen by exists() but gone at the stat
    must not fail the project list (it answered 404 "not on disk: project.db-wal")."""
    import os
    from celeris import webapp
    db = tmp_path / "project.db"
    db.write_bytes(b"")
    (tmp_path / "project.db-wal").write_bytes(b"")
    real = os.path.getmtime

    def gone(p):
        if str(p).endswith("-wal"):
            raise FileNotFoundError(2, "No such file", str(p))
        return real(p)
    monkeypatch.setattr(os.path, "getmtime", gone)
    info = webapp.project_info(str(tmp_path))
    assert info["updated"] == real(db)
