# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which files the dashboard serves and writes (filesend.py, access.cache_path), one test per rule:

KEYS-1  the session keys where CELERIS_CONFIG_DIR puts them and the --password-file are never served, inside the project
        or out
LINK-1  a link at the top made by the project folder's owner is an area when its target is that account's (and not in
        the dashboard account's home); another account's is not, and is logged
LINK-2  no area in a hidden folder or a private one (~/.ssh as the area itself), nothing hidden below one
LINK-3  a Windows directory junction counts as a link, and is an area when its target's owner is the project folder's (or
        cannot be read) or it lies in a folder the project registered; never into a hidden folder
OPEN-1  what a response or a reader (map views, 3D payloads, header, log) opens is checked again on its descriptor: a
        folder turned into a link after the check serves nothing
VIEW-2  a view-only server writes nothing into the project: its caches in its own folder (bounded, removed after it),
        projects opened read-only, no reaping, no map sync; writing GETs refused there (409)
GET-1   the GETs that write (flowchart, projection atlas, latent volume; mode check, contacts where they write) need the
        dashboard's provenance"""
import logging
import os

import pytest
from fastapi.testclient import TestClient

from celeris import filesend, webapp

posix = pytest.mark.skipif(os.name == "nt", reason="symbolic links and accounts by uid")


def _app(tmp_path, monkeypatch, **kw):
    from celeris.project import Project
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_SESSION_KEYS", raising=False)
    monkeypatch.delenv("CELERIS_WEB_PASSWORD_FILE", raising=False)
    monkeypatch.delenv("CELERIS_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("CELERIS_LOCAL_USERS", raising=False)
    monkeypatch.delenv(webapp.TRUSTED_PROXY_ENV, raising=False)
    p = Project(str(tmp_path / "prj"))
    filesend._areas_cache.clear()
    return webapp.create(str(tmp_path / "work"), project_dir=p.root, **kw), p


def _get(c, path):
    return c.get("/api/project/file", params=dict(path=path))


def _write(p, text="x"):
    os.makedirs(os.path.dirname(str(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------------------------- KEYS-1
def test_session_keys_in_a_config_folder_inside_the_project_are_not_served(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    cfg = os.path.join(p.root, "settings")                                 # a plain (not hidden) config folder inside
    monkeypatch.setenv("CELERIS_CONFIG_DIR", cfg)
    _write(os.path.join(cfg, "session_keys", "k1"), "signing key")
    _write(os.path.join(cfg, "lanes.yaml"))
    c = TestClient(app)
    r = _get(c, "settings/session_keys/k1")
    assert r.status_code == 404 and "signing key" not in r.text
    assert _get(c, "settings/lanes.yaml").status_code == 200


def test_the_password_file_is_not_served_anywhere(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    pw = os.path.join(p.root, "pw.txt")
    _write(pw, "hunter2")
    monkeypatch.setenv("CELERIS_WEB_PASSWORD_FILE", pw)
    r = _get(TestClient(app), "pw.txt")
    assert r.status_code == 404 and "hunter2" not in r.text


# ---------------------------------------------------------------------------------------------- LINK-1 / LINK-2
@posix
def test_links_of_the_project_folders_owner_are_areas_only_to_its_own_files(tmp_path, monkeypatch, caplog):
    app, p = _app(tmp_path, monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "dashboard_home"))          # (the dashboard account's home: elsewhere)
    disk = tmp_path / "disk"
    _write(disk / "f.txt", "data")
    os.symlink(disk, os.path.join(p.root, "linked"))
    me = os.getuid()
    c = TestClient(app)
    monkeypatch.setattr(os, "getuid", lambda: me + 4242)                  # the dashboard runs as another account than
    filesend._areas_cache.clear()                                          # the one owning the folder and the link
    assert filesend._link_trust(os.path.join(p.root, "linked"), os.stat(p.root).st_uid) == "owner"
    assert _get(c, "linked/f.txt").text == "data"
    caplog.set_level(logging.WARNING, logger="celeris.filesend")
    filesend._logged.clear()
    real_stat = os.stat

    def stat_as(q, *a, **k):                                               # the link's target: another account's files
        st = real_stat(q, *a, **k)
        if os.path.realpath(str(q)) == os.path.realpath(str(disk)):
            return type("S", (), dict(st_uid=me + 9, st_mode=st.st_mode, st_ino=st.st_ino, st_dev=st.st_dev))()
        return st
    monkeypatch.setattr(os, "stat", stat_as)
    filesend._areas_cache.clear()
    assert _get(c, "linked/f.txt").status_code == 404
    assert any("does not own" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(os, "stat", real_stat)
    monkeypatch.setenv("HOME", str(tmp_path))                              # its target in the dashboard account's home
    filesend._areas_cache.clear()
    assert _get(c, "linked/f.txt").status_code == 404
    monkeypatch.setenv("HOME", str(tmp_path / "dashboard_home"))
    monkeypatch.setattr(os, "stat", lambda q, *a, **k: type("S", (), dict(st_uid=me + 7))()
                        if os.path.abspath(str(q)) == os.path.abspath(p.root) and not a and not k else real_stat(q, *a, **k))
    filesend._areas_cache.clear()                                          # a third account owns the project folder
    filesend._logged.clear()
    assert _get(c, "linked/f.txt").status_code == 404
    assert any("another account" in r.getMessage() for r in caplog.records)


@posix
def test_no_hidden_or_private_folder_is_an_area(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    c = TestClient(app)
    hid = tmp_path / ".store" / "x"                                        # an own link into a hidden folder
    _write(hid / "m.txt", "m")
    os.symlink(hid, os.path.join(p.root, "mine"))
    assert _get(c, "mine/m.txt").status_code == 404
    ssh = tmp_path / ".ssh"                                                # .ssh as the area itself (HOME = tmp_path)
    _write(ssh / "id_rsa", "private key")
    os.symlink(ssh, os.path.join(p.root, "keys"))
    filesend._areas_cache.clear()
    r = _get(c, "keys/id_rsa")
    assert r.status_code == 404 and "private key" not in r.text
    plain = tmp_path / "plain"                                             # nothing hidden below an area either
    _write(plain / "ok.txt", "ok")
    _write(plain / ".git" / "config", "secret")
    os.symlink(plain, os.path.join(p.root, "plain"))
    filesend._areas_cache.clear()
    assert _get(c, "plain/ok.txt").text == "ok"
    assert _get(c, "plain/.git/config").status_code == 404
    moved = tmp_path / "moved_cfg"                                         # the default Celeris folder stays private
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(moved))                   # when CELERIS_CONFIG_DIR moves it
    assert any(n.endswith(os.path.join(".config", "celeris")) for n in filesend._never(True))
    raw = tmp_path / ".raw"                                                # an import from a hidden folder is no area
    _write(raw / "a.tiff", "movie")
    p.import_movies([str(raw / "a.tiff")], fingerprint="path")
    filesend._areas_cache.clear()
    assert all(not a.endswith(".raw") for a in filesend._areas(p.root, 0))


@posix
def test_relative_catalog_folders_are_read_from_the_project_root(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    import sqlite3
    raw = os.path.join(p.root, "..", "rawrel")
    _write(os.path.join(raw, "a.tiff"), "movie")
    p.import_movies([os.path.join(raw, "a.tiff")], fingerprint="path")
    with sqlite3.connect(os.path.join(p.root, "project.db")) as c:
        c.execute("UPDATE movies SET path = ?", ("../rawrel/a.tiff",))
    filesend._areas_cache.clear()
    assert os.path.realpath(os.path.join(p.root, "..", "rawrel")) in \
        [os.path.realpath(a) for a in filesend._areas(p.root, 0)]


# ---------------------------------------------------------------------------------------------- LINK-3
def test_a_windows_junction_counts_as_a_link_and_only_into_registered_folders(tmp_path, monkeypatch, caplog):
    d = tmp_path / "j"
    d.mkdir()
    st = os.lstat(d)
    monkeypatch.setattr(os.path, "isjunction", lambda q: os.path.abspath(str(q)) == str(d), raising=False)
    assert filesend._is_link(str(d), st)
    assert not filesend._is_link(str(tmp_path), os.lstat(tmp_path))
    assert filesend._link_trust(str(d), None) == "junction"
    from celeris.project import Project
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    p = Project(str(tmp_path / "prj"))
    reg, other, own, unknown = (tmp_path / n for n in ("registered", "other", "own_d", "unknown"))
    _write(reg / "sub" / "m.tiff", "m")
    for d_ in (other, own, unknown):
        _write(d_ / "f.txt", "f")
    p.import_movies([str(reg / "sub" / "m.tiff")], fingerprint="path")
    monkeypatch.setattr(filesend, "_link_areas", lambda root: [(str(q), "junction") for q in (reg / "sub", other, own,
                                                                                             unknown)])
    sids = {os.path.normcase(os.path.realpath(p.root)): "S-1-5-21-owner", os.path.normcase(os.path.realpath(other)):
            "S-1-5-21-someone-else", os.path.normcase(os.path.realpath(own)): "S-1-5-21-owner"}
    monkeypatch.setattr(filesend, "_owner_sid", lambda q: sids.get(os.path.normcase(os.path.realpath(q))))
    caplog.set_level(logging.WARNING, logger="celeris.filesend")
    filesend._areas_cache.clear()
    filesend._logged.clear()
    got = filesend._areas(p.root, 0)
    n = lambda q: os.path.normcase(os.path.realpath(q))                    # noqa: E731
    assert n(reg / "sub") in got                                           # (into a registered folder)
    assert n(own) in got                                                   # (jobs/ on D: of the project's owner)
    assert n(unknown) in got                                               # (an owner Windows cannot tell: as before)
    assert n(other) not in got                                             # (another account's folder)
    assert any("junction" in r.getMessage() for r in caplog.records)
    hid = tmp_path / ".hidden_d"                                           # never into a hidden folder
    _write(hid / "f.txt", "f")
    monkeypatch.setattr(filesend, "_link_areas", lambda root: [(str(hid), "junction")])
    filesend._areas_cache.clear()
    assert n(hid) not in filesend._areas(p.root, 0)


# ---------------------------------------------------------------------------------------------- OPEN-1
@posix
def test_a_folder_turned_into_a_link_after_the_check_serves_nothing(tmp_path, monkeypatch):
    import asyncio
    from fastapi import HTTPException
    app, p = _app(tmp_path, monkeypatch)
    d = os.path.join(p.root, "jobs", "001_x", "d")
    _write(os.path.join(d, "f.txt"), "ok")
    _, real = filesend.project_file(p.root, os.path.join(d, "f.txt"))       # approved
    with filesend.pinned(p.root, os.path.join(d, "f.txt")) as fp:
        with open(fp, encoding="utf-8") as fh:
            assert fh.read() == "ok"
    out = tmp_path / "outside"
    _write(out / "f.txt", "secret")
    os.rename(d, d + "_old")                                               # swapped between the check and the open
    os.symlink(out, d)
    r = filesend.SnapshotFileResponse(real, root=p.root)
    sent = []

    async def send(m):
        sent.append(m)

    async def recv():
        return {"type": "http.request"}
    with pytest.raises(HTTPException) as e:
        asyncio.run(r({"type": "http", "method": "GET", "headers": []}, recv, send))
    assert e.value.status_code == 404 and not sent
    with pytest.raises(HTTPException):
        with filesend.pinned(p.root, os.path.join(d, "f.txt")):            # (resolved again: outside, refused)
            pass
    fd = os.open(real, os.O_RDONLY)
    try:
        with pytest.raises(HTTPException):
            filesend.check_open(p.root, fd, real)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------------------------- VIEW-2
def test_view_only_caches_go_to_the_servers_own_folder(tmp_path, monkeypatch):
    from celeris import access
    work = tmp_path / "work"
    assert access.cache_path(os.path.join(str(tmp_path), "data", "001", "snapshots")) == \
        os.path.join(str(tmp_path), "data", "001", "snapshots")
    host = access.process_tag().split("~", 1)[0]
    dead = work / "viewer-cache" / f"{host}~999999999~dead"                # a viewer of this host whose process ended
    elsewhere = work / "viewer-cache" / "node-b~999999999~live"            # another host's viewer: kept
    dead.mkdir(parents=True)
    elsewhere.mkdir(parents=True)
    d = access.open_viewer_cache(str(work))
    assert not dead.exists() and elsewhere.exists() and d.startswith(str(work))
    if os.name != "nt":                                                    # (Windows: the work folder's own rights)
        assert oct(os.stat(d).st_mode & 0o777) == "0o700"
    tok = access._viewer.set(d)
    try:
        q = access.cache_path(os.path.join(str(tmp_path), "data", "001", "snapshots"))
        assert q.startswith(d) and q.endswith(os.path.join("data", "001", "snapshots"))
        _write(os.path.join(q, "a.bin"), "x" * 1000)
        assert access.viewer_ref(os.path.join(q, "a.bin")).startswith(access.VIEWER_REF)
        assert access.viewer_file(access.viewer_ref(os.path.join(q, "a.bin"))) == os.path.realpath(os.path.join(q, "a.bin"))
        assert access.viewer_file(access.VIEWER_REF + "../../etc/passwd") is None
        full, real = filesend.project_file(str(tmp_path / "prj"), access.viewer_ref(os.path.join(q, "a.bin")))
        assert real == os.path.realpath(os.path.join(q, "a.bin"))
        monkeypatch.setenv("CELERIS_VIEWER_CACHE_GB", str(500 / (1 << 30)))   # over the budget: the oldest go
        access._viewer_pruned.clear()
        access.cache_path(q)
        assert not os.path.exists(os.path.join(q, "a.bin"))
    finally:
        access._viewer.reset(tok)
    assert access.viewer_file(os.path.join(q, "a.bin")) is None            # (no viewer's request: no such file)
    access.close_viewer_cache(d)
    assert not os.path.exists(d)


def test_the_render_viewer_works_on_disk_not_in_the_temporary_folder(tmp_path, monkeypatch):
    from celeris import access, render
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))
    base = tmp_path / "cache" / "viewers"
    host = access.process_tag().split("~", 1)[0]
    mine_dead = base / f"{host}~999999999~x"                               # this host, process ended: removed
    other_host = base / "another-node~999999999~x"                        # another node of a shared home: kept
    legacy = base / "123_abc"                                              # (a name of no known form: kept)
    for d_ in (mine_dead, other_host, legacy):
        d_.mkdir(parents=True)
    w = render._work_dir()
    assert w.startswith(str(base)) and os.path.basename(w).startswith(access.process_tag())
    assert not mine_dead.exists() and other_host.exists() and legacy.exists()


def _tree(root):
    """(path, size, mtime) of everything in root but SQLite's -wal / -shm files: the job list's kept read connection
    (webapp _rows) holds them while it is open; they go with it."""
    out = []
    for top, dirs, files in os.walk(root):
        for n in dirs + files:
            if n.endswith(("-wal", "-shm")):
                continue
            st = os.stat(os.path.join(top, n))
            out.append((os.path.join(top, n), st.st_size if n in files else 0, st.st_mtime_ns))
    return sorted(out)


def _map_project(tmp_path, monkeypatch, **kw):
    import numpy as np
    from celeris.maputil import write_mrc
    app, p = _app(tmp_path, monkeypatch, **kw)
    j = p.new_job("ImportMap", {}, label="m")
    yy, xx, zz = np.mgrid[:32, :32, :32]
    write_mrc(os.path.join(j.path, "map.mrc"), np.exp(-((xx - 16) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2) / 20.0)
              .astype(np.float32), 2.0)
    return app, p, j


def test_view_only_map_pages_write_nothing_into_the_project(tmp_path, monkeypatch):
    app, p, j = _map_project(tmp_path, monkeypatch, view_only=True)
    rel = p.rel(os.path.join(j.path, "map.mrc"))
    before = _tree(p.root)
    c = TestClient(app)
    r = c.get("/api/project/mapviews", params=dict(path=rel))
    assert r.status_code == 200, r.text
    assert r.json().get("name") == "map.mrc"
    assert c.get("/api/project/volume", params=dict(path=rel, size=48)).status_code == 200
    assert c.get("/api/project").status_code in (200, 304)                  # (the job list: no reaping in a viewer)
    assert _tree(p.root) == before                                         # (names, sizes and times: nothing written)
    assert app.state.viewer_cache and os.listdir(app.state.viewer_cache)   # (its caches: in its own folder)


def test_map_routes_read_the_checked_file(tmp_path, monkeypatch):
    import gzip
    import json
    import struct
    app, p, j = _map_project(tmp_path, monkeypatch)
    rel = p.rel(os.path.join(j.path, "map.mrc"))
    c = TestClient(app)
    r = c.get("/api/project/volume", params=dict(path=rel, size=48))
    assert r.status_code == 200, r.text
    data = r.content
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    n = struct.unpack("<I", data[:4])[0]
    assert json.loads(data[4:4 + n])["name"] == "map.mrc"                  # (its own name, not the descriptor's)
    r = c.get("/api/project/mapfile", params=dict(ref=j.name))
    assert r.status_code == 200 and r.json()["box"] == [32, 32, 32], r.text


def test_a_viewer_opens_projects_read_only(tmp_path, monkeypatch):
    from celeris import access, catalogdb, mapcatalog
    from celeris.project import Project
    _, p = _app(tmp_path, monkeypatch)
    tok = access._viewer.set(str(tmp_path / "vc"))
    try:
        q = Project(p.root)
        assert q.read_only
        with pytest.raises(catalogdb.CatalogRefused):
            with q._db() as c:
                c.execute("UPDATE jobs SET label = 'x'")
        assert mapcatalog.sync(q)["indexed"] == 0
    finally:
        access._viewer.reset(tok)
    assert not Project(p.root).read_only


def test_write_branches_of_gets_need_rights_and_provenance(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from celeris import access

    class Req:
        def __init__(self, h):
            self.headers, self.url = h, type("U", (), dict(scheme="http"))()
    webapp.guard_write_branch(Req({"host": "127.0.0.1:8765", "x-celeris-client": "s"}), "x")
    with pytest.raises(HTTPException) as e:
        webapp.guard_write_branch(Req({"host": "127.0.0.1:8765", "referer": "http://evil.example/"}), "x")
    assert e.value.status_code == 403
    tok = access._viewer.set(str(tmp_path))
    try:
        with pytest.raises(HTTPException) as e:
            webapp.guard_write_branch(Req({"host": "127.0.0.1:8765", "x-celeris-client": "s"}), "x")
        assert e.value.status_code == 409
    finally:
        access._viewer.reset(tok)


# ---------------------------------------------------------------------------------------------- GET-1
def test_writing_gets_need_provenance(tmp_path, monkeypatch):
    for path in ("/api/project/flow", "/api/project/projections/atlas", "/api/project/latent/volume"):
        assert path in webapp.SIDE_EFFECT_GETS
    app, _ = _app(tmp_path, monkeypatch)
    c = TestClient(app)
    c.headers.pop("X-Celeris-Client", None)
    for path in ("/api/project/flow", "/api/project/projections/atlas", "/api/project/latent/volume"):
        assert c.get(path, params=dict(job="001", z="0"), headers={"Referer": "http://evil.example/"}).status_code == 403
        assert c.get(path, params=dict(job="001", z="0")).status_code == 403          # (names no page at all)


def test_a_viewer_does_not_make_filament_maps(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from celeris import access, filamentnet
    _, p = _app(tmp_path, monkeypatch)
    j = p.new_job("FilamentNet", {}, label="f")
    tok = access._viewer.set(str(tmp_path / "vc"))
    try:
        with pytest.raises(HTTPException) as e:
            filamentnet.map_png(p, j.name, "mic01")
        assert e.value.status_code == 409
    finally:
        access._viewer.reset(tok)
    assert not os.path.exists(os.path.join(j.data_path, "prob"))


@posix
def test_report_bundles_read_through_the_checked_descriptor(tmp_path, monkeypatch):
    import time
    import zipfile
    from celeris import jobreport
    _, p = _app(tmp_path, monkeypatch)
    j = p.new_job("Select", {}, label="x")
    f = os.path.join(j.path, "data", "small.json")
    _write(f, '{"a": 1}')
    os.utime(f, (1.7e9, 1.7e9))
    secret = tmp_path / "secret.txt"
    _write(secret, "private")
    os.symlink(secret, os.path.join(j.path, "data", "planted.txt"))          # a planted link: not served, not packed
    z_path = tmp_path / "b.zip"
    with zipfile.ZipFile(z_path, "w", zipfile.ZIP_DEFLATED) as z:
        assert jobreport._add_checked(z, p.root, f, "data/small.json")
        assert not jobreport._add_checked(z, p.root, os.path.join(j.path, "data", "planted.txt"), "data/planted.txt")
    with zipfile.ZipFile(z_path) as z:
        assert z.namelist() == ["data/small.json"] and z.read("data/small.json") == b'{"a": 1}'
        zi = z.getinfo("data/small.json")
        assert zi.compress_type == zipfile.ZIP_DEFLATED and zi.date_time == time.localtime(1.7e9)[:6]
    if os.path.lexists(j.log_path):
        os.remove(j.log_path)
    os.makedirs(os.path.dirname(j.log_path), exist_ok=True)
    os.symlink(secret, j.log_path)                                          # a log that is a planted link: no excerpt
    assert jobreport.log_excerpt(j) == []
    os.remove(j.log_path)
    _write(j.log_path, "line 1\nline 2\n")
    assert jobreport.log_excerpt(j) == ["line 1", "line 2"]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the mock reads the descriptor's path from /proc")
def test_macos_paths_in_the_spelling_on_disk_are_the_projects(tmp_path, monkeypatch):
    """macOS (mocked): F_GETPATH names the opened file in the disk's spelling (here upper case), the root is kept as
    typed; the root is resolved in that spelling, and paths are compared up to case and Unicode form."""
    from fastapi import HTTPException
    _, p = _app(tmp_path, monkeypatch)
    f = os.path.join(p.root, "jobs", "001_x", "f.txt")
    _write(f, "ok")
    disk = lambda q: q.upper()                                            # noqa: E731 - the spelling on disk
    monkeypatch.setattr(filesend, "_fd_path", lambda fd: disk(os.readlink(f"/proc/self/fd/{fd}")))
    filesend._roots.clear()
    with pytest.raises(HTTPException):                                     # (not macOS: another spelling is outside)
        with filesend.open_checked(p.root, f):
            pass
    monkeypatch.setattr(filesend, "_mac", lambda: True)
    filesend._roots.clear()
    with filesend.open_checked(p.root, f) as fh:                           # the root resolved in the disk's spelling
        assert fh.read() == b"ok"
    assert filesend._root_real(p.root) == disk(os.path.realpath(p.root))
    filesend._roots[(p.root, os.path.realpath(p.root))] = os.path.realpath(p.root)   # the typed spelling kept: the fold
    with filesend.open_checked(p.root, f) as fh:
        assert fh.read() == b"ok"
    import unicodedata
    assert filesend._fold(unicodedata.normalize("NFD", "/Data/Café")) == "/data/café"
    secret = tmp_path / "secret.txt"                                       # outside stays outside, in any spelling
    _write(secret, "no")
    with pytest.raises(HTTPException):
        filesend._real_allowed(p.root, disk(str(secret)), "x")
    filesend._roots.clear()


def test_a_junction_to_an_administrators_owned_folder(tmp_path, monkeypatch):
    from celeris.project import Project
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    p = Project(str(tmp_path / "prj"))
    tgt = tmp_path / "made_elevated"
    _write(tgt / "f.txt", "f")
    n = lambda q: os.path.normcase(os.path.realpath(q))                    # noqa: E731
    monkeypatch.setattr(filesend, "_link_areas", lambda root: [(str(tgt), "junction")])
    owners = {n(p.root): "S-1-5-21-jane", n(tgt): filesend.ADMINS_SID}
    monkeypatch.setattr(filesend, "_owner_sid", lambda q: owners.get(n(q)))
    member = {"S-1-5-21-jane": False}
    monkeypatch.setattr(filesend, "_admin_member", lambda sid: member.get(sid, False))
    filesend._areas_cache.clear()
    assert n(tgt) not in filesend._areas(p.root, 0)                        # (a project owner who is no admin)
    member["S-1-5-21-jane"] = True
    filesend._areas_cache.clear()
    assert n(tgt) in filesend._areas(p.root, 0)                            # (an admin's elevated prompt made it)
    member["S-1-5-21-jane"] = False
    owners[n(p.root)] = filesend.ADMINS_SID
    filesend._areas_cache.clear()
    assert n(tgt) in filesend._areas(p.root, 0)                            # (the project folder is Administrators')


@posix
def test_a_project_link_moved_to_another_folder_is_resolved_again(tmp_path, monkeypatch):
    import shutil
    _, p = _app(tmp_path, monkeypatch)
    f_rel = os.path.join("jobs", "001_x", "f.txt")
    _write(os.path.join(p.root, f_rel), "ok")
    b = tmp_path / "moved_copy"                                            # the project copied to another disk
    shutil.copytree(p.root, b)
    link = tmp_path / "prj_link"
    os.symlink(p.root, link)
    filesend._roots.clear()
    with filesend.open_checked(str(link), f_rel) as fh:
        assert fh.read() == b"ok"
    os.remove(link)                                                        # the link retargeted while it is served
    os.symlink(b, link)
    with filesend.open_checked(str(link), f_rel) as fh:
        assert fh.read() == b"ok"
    filesend._roots.clear()


def test_a_tls_proxy_without_x_forwarded_proto_is_named(tmp_path, monkeypatch, caplog):
    h = {"host": "cel.lab.example", "origin": "https://cel.lab.example"}
    assert not webapp.change_allowed(h, "http")
    caplog.set_level(logging.WARNING, logger="celeris.webapp")
    webapp._PROXY_HINTED.clear()
    hint = webapp.proxy_scheme_hint(h, "http")
    assert "X-Forwarded-Proto" in hint
    assert any("X-Forwarded-Proto" in r.getMessage() for r in caplog.records)
    assert webapp.proxy_scheme_hint(dict(h, origin="https://evil.example"), "http") == ""        # (another site)
    assert webapp.proxy_scheme_hint(dict(h, **{"x-forwarded-proto": "https"}), "http") == ""    # (the proxy says it)
    assert webapp.proxy_scheme_hint(dict(h, **{"sec-fetch-site": "cross-site"}), "http") == ""  # (cross-site: the
    #                                                                     header would not let it through - no hint)
    app, _ = _app(tmp_path, monkeypatch)
    c = TestClient(app, base_url="http://cel.lab.example")
    c.headers.pop("X-Celeris-Client", None)
    monkeypatch.setenv("CELERIS_ALLOWED_HOSTS", "cel.lab.example")
    r = c.post("/api/project/new", json={}, headers={"Origin": "https://cel.lab.example"})
    assert r.status_code == 403 and "X-Forwarded-Proto" in r.json()["detail"], r.text
