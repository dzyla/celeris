# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard hardening, one test per rule:

- a change needs a same-origin Origin, else a same-origin Referer, else a header of the dashboard's own (scripts:
  webauth.client_headers); the scheme counts; X-Forwarded-Host only from a trusted proxy
- the generated password and a login link go to a terminal only; the redactor takes token= / password= /
  Authorization / URL credentials out of the update log and the server's log lines
- a view-only server refuses every change but the permission table's reads
- a project file is served only where its path, as written and resolved through links, is the project's or data
  the project linked or imported (filesend.project_file)
- GET /logout ends nothing; the page's POST does"""
import io
import json
import logging
import os
import sys

import pytest
from fastapi.testclient import TestClient

from celeris import webapp

posix = pytest.mark.skipif(os.name == "nt", reason="symbolic links and accounts by uid")


def _app(tmp_path, monkeypatch, password="", **kw):
    from celeris.project import Project
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("CELERIS_LOCAL_USERS", raising=False)
    monkeypatch.delenv(webapp.TRUSTED_PROXY_ENV, raising=False)
    p = Project(str(tmp_path / "prj"))
    return webapp.create(str(tmp_path / "work"), project_dir=p.root, password=password, **kw), p


def _browser(app, **kw):
    """A TestClient without the script header conftest gives every TestClient: a browser's request."""
    c = TestClient(app, **kw)
    c.headers.pop("X-Celeris-Client", None)
    return c


# ---------------------------------------------------------------------------------------------- same-origin changes
def test_change_allowed_needs_provenance(monkeypatch):
    monkeypatch.delenv(webapp.TRUSTED_PROXY_ENV, raising=False)
    ok = webapp.change_allowed
    h = {"host": "127.0.0.1:8765"}
    assert not ok(h)                                                      # neither Origin nor Referer: refused
    assert ok(dict(h, origin="http://127.0.0.1:8765"))
    assert ok(dict(h, referer="http://127.0.0.1:8765/project#jobs"))
    assert not ok(dict(h, referer="http://evil.example/x"))
    assert ok(dict(h, **{"x-celeris-client": "script"}))                 # scripts (webauth.client_headers)
    assert ok(dict(h, **{"x-celeris-password": "pw"}))
    assert ok(dict(h, **{"x-celeris-project": "/p"}))                     # (any X-Celeris-*: preflighted for a browser)
    assert not ok(dict(h, origin="http://evil.example", **{"x-celeris-client": "s"}))   # a wrong Origin stays wrong
    assert not ok(dict(h, **{"sec-fetch-site": "cross-site", "x-celeris-client": "s"}))
    assert ok(dict(h, **{"sec-fetch-site": "same-origin"}))
    assert not ok(dict(h, origin="null", **{"x-celeris-client": "s"}))
    # the scheme: an http page cannot post to the https dashboard of the same name (default ports stripped)
    assert not ok({"host": "lab.example", "origin": "http://lab.example"}, scheme="https")
    assert ok({"host": "lab.example", "origin": "https://lab.example"}, scheme="https")
    assert not ok({"host": "lab.example", "origin": "http://lab.example", "x-forwarded-proto": "https"})
    assert ok({"host": "lab.example", "origin": "https://lab.example", "x-forwarded-proto": "https"})
    # X-Forwarded-Host: only when a proxy in front is trusted (CELERIS_TRUSTED_PROXY, --base-url)
    fwd = {"host": "upstream:8765", "x-forwarded-host": "lab.example", "origin": "https://lab.example"}
    assert not ok(fwd)
    assert ok(fwd, trust_proxy=True)
    monkeypatch.setenv(webapp.TRUSTED_PROXY_ENV, "1")
    assert ok(fwd)
    assert not ok(dict(fwd, **{"x-forwarded-proto": "http"}))


def test_a_browser_post_without_origin_or_referer_is_refused(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    c = _browser(app)
    up = dict(name="x.pdb", kind="model")
    r = c.post("/api/project/upload", params=up, content=b"REMARK\n")
    assert r.status_code == 403, r.text
    assert not os.path.exists(os.path.join(p.root, "models", "x.pdb"))
    assert c.post("/api/project/upload", params=up, content=b"REMARK\n",
                  headers={"Referer": "http://evil.example/page"}).status_code == 403
    r = c.post("/api/project/upload", params=up, content=b"REMARK\n", headers={"Referer": "http://testserver/project"})
    assert r.status_code == 200, r.text
    r = c.post("/api/project/upload", params=dict(up, name="y.pdb"), content=b"REMARK\n",
               headers={"Origin": "http://testserver"})
    assert r.status_code == 200, r.text
    from celeris import webauth                                             # a script: the header it sends
    r = c.post("/api/project/upload", params=dict(up, name="z.pdb"), content=b"REMARK\n",
               headers=webauth.client_headers())
    assert r.status_code == 200, r.text


def test_a_password_dashboard_takes_the_script_password_without_origin(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch, password="pw-hard-1")
    c = _browser(app)
    assert c.post("/login", data=dict(password="pw-hard-1"), follow_redirects=False).status_code == 403
    assert c.post("/login", data=dict(password="pw-hard-1"), follow_redirects=False,
                  headers={"Origin": "http://testserver"}).status_code == 303
    up = dict(name="x.pdb", kind="model")
    assert c.post("/api/project/upload", params=up, content=b"R\n").status_code == 403     # the cookie alone: no
    r = _browser(app).post("/api/project/upload", params=up, content=b"R\n", headers={"X-Celeris-Password": "pw-hard-1"})
    assert r.status_code == 200, r.text


# ---------------------------------------------------------------------------------------------- no secrets in logs
class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_login_secrets_go_to_a_terminal_only(tmp_path):
    from celeris import webauth
    own = tmp_path / "own.log"                       # a private file: still a log
    with open(own, "w", encoding="utf-8") as fh:
        os.chmod(own, 0o600)
        assert not webauth.safe_to_print(fh)
        webapp._print_login("secret-pw-123", "generated", "http://127.0.0.1:1", out=fh)
    text = own.read_text(encoding="utf-8")
    assert "secret-pw-123" not in text and "token=" not in text and "--show-password" in text, text
    pipe = io.StringIO()                             # (a pipe or a journal: no isatty)
    webapp._print_login("secret-pw-123", "generated", "http://127.0.0.1:1", out=pipe)
    assert "secret-pw-123" not in pipe.getvalue() and "token=" not in pipe.getvalue()
    tty = _Tty()
    webapp._print_login("secret-pw-123", "generated", "http://127.0.0.1:1", out=tty)
    assert "secret-pw-123" in tty.getvalue() and "/login?token=" in tty.getvalue()


def test_one_redactor_for_logs():
    from celeris import _rescue, selfupdate
    assert selfupdate.scrub is _rescue.scrub
    s = _rescue.scrub("git fetch https://me:ghp_secret@github.com/x.git; GET /login?token=17.ab.cd&next=/project; "
                      "pip --index-url https://bot:sekret@mirror:8080/simple; Authorization: Bearer abc.def; "
                      "X-Celeris-Password: hunter2; password=pw1&next=/; GITHUB_TOKEN=t0k")
    for bad in ("ghp_secret", "17.ab.cd", "sekret", "abc.def", "hunter2", "pw1", "t0k"):
        assert bad not in s, (bad, s)
    assert "github.com/x.git" in s and "next=/project" in s
    assert _rescue.scrub("a passwordless start, 5 tokens") == "a passwordless start, 5 tokens"


def test_server_log_lines_lose_the_login_token():
    webapp.redact_server_logs()
    lg = logging.getLogger("uvicorn.access")
    got = []

    class H(logging.Handler):
        def emit(self, record):
            got.append(record.getMessage())
    h = H()
    lg.addHandler(h)
    old = lg.level
    lg.setLevel(logging.INFO)
    try:
        lg.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", "GET", "/login?token=99.aa.bb&next=/project", "1.1", 303)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    assert got and "99.aa.bb" not in got[0] and "next=/project" in got[0], got


# ---------------------------------------------------------------------------------------------- view-only server
def test_view_only_refuses_changes_centrally(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch, view_only=True)
    c = TestClient(app)
    r = c.post("/api/project/new", json=dict(type="Select", inputs={}, settings={}))
    assert r.status_code == 403 and "view-only" in r.text, r.text
    r = c.post("/api/project/upload", params=dict(name="x.pdb", kind="model"), content=b"R\n")
    assert r.status_code == 403 and not os.path.exists(os.path.join(p.root, "models", "x.pdb"))
    assert c.post("/api/project/audit/export", json={}).status_code == 403          # a read that writes the trail
    assert c.get("/api/project/jobreport", params=dict(job="001")).status_code == 403
    assert c.post("/api/project/view/resolve", json={}).status_code != 403            # a read rule: computed
    assert c.get("/api/project").status_code == 200


# ---------------------------------------------------------------------------------------------- logout
def test_logout_is_a_post(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch, password="pw-out-1")
    c = TestClient(app)
    assert c.post("/login", data=dict(password="pw-out-1"), follow_redirects=False).status_code == 303
    assert c.get("/api/projects").status_code == 200
    r = c.get("/logout", follow_redirects=False)
    assert r.status_code == 200 and 'method="post"' in r.text and 'action="/logout"' in r.text
    assert c.get("/api/projects").status_code == 200                     # a GET (a link, an image) ends nothing
    assert _browser(app).post("/logout", follow_redirects=False,
                              headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.post("/logout", follow_redirects=False).status_code == 303
    assert c.get("/api/projects").status_code == 401


# ---------------------------------------------------------------------------------------------- project files
def _get(c, path):
    return c.get("/api/project/file", params=dict(path=path))


@posix
def test_project_files_are_contained_by_their_resolved_path(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    c = TestClient(app)
    secret = tmp_path / "secret.txt"
    secret.write_text("private key", encoding="utf-8")
    job = os.path.join(p.root, "jobs", "001_Import_x")
    os.makedirs(job)
    with open(os.path.join(job, "ok.txt"), "w", encoding="utf-8") as fh:
        fh.write("ok")
    assert _get(c, "jobs/001_Import_x/ok.txt").text == "ok"
    os.symlink(secret, os.path.join(job, "planted.txt"))                  # a link to any other file: not served
    assert _get(c, "jobs/001_Import_x/planted.txt").status_code == 404
    os.symlink(tmp_path, os.path.join(job, "up"))
    assert _get(c, "jobs/001_Import_x/up/secret.txt").status_code == 404
    assert _get(c, "../secret.txt").status_code == 404
    os.makedirs(os.path.join(p.root, ".celeris"), exist_ok=True)          # the user list through a link: refused
    with open(os.path.join(p.root, ".celeris", "users.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")
    os.symlink(os.path.join(p.root, ".celeris"), os.path.join(job, "c"))
    assert _get(c, "jobs/001_Import_x/c/users.json").status_code == 404


@posix
def test_linked_and_imported_data_stay_viewable(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    c = TestClient(app)
    disk = tmp_path / "other_disk"                                         # data/ on another disk: a link at the top
    (disk / "003" / "Preview").mkdir(parents=True)
    (disk / "003" / "Preview" / "m1.png").write_bytes(b"png")
    (disk / ".hidden").write_text("no", encoding="utf-8")
    os.symlink(disk, os.path.join(p.root, "data"))
    assert _get(c, "data/003/Preview/m1.png").content == b"png"
    assert _get(c, "data/.hidden").status_code == 404                     # (a dot name: refused as written)
    raw = tmp_path / "raw"                                                 # raw movies imported from outside
    raw.mkdir()
    (raw / "a.tiff").write_bytes(b"movie")
    (raw / "sub").mkdir()
    (raw / ".ssh").mkdir()
    (raw / ".ssh" / "id").write_text("key", encoding="utf-8")
    j = p.import_movies([str(raw / "a.tiff")], fingerprint="path")
    os.symlink(raw, os.path.join(j.path, "raw"))                           # a link in a job folder into the import
    from celeris import filesend
    filesend._areas_cache.clear()                                          # (looked up again after AREAS_RECHECK_S)
    assert _get(c, f"{j.dir}/raw/a.tiff").content == b"movie"
    assert _get(c, f"{j.dir}/raw/.ssh/id").status_code == 404             # nothing hidden outside the project
    os.symlink(tmp_path / "secret_dir", os.path.join(j.path, "elsewhere"))
    (tmp_path / "secret_dir").mkdir()
    (tmp_path / "secret_dir" / "s.txt").write_text("s", encoding="utf-8")
    filesend._areas_cache.clear()
    assert _get(c, f"{j.dir}/elsewhere/s.txt").status_code == 404        # not imported, not a link at the top
    os.symlink(tmp_path / "secret_dir", os.path.join(p.root, "linked_by_me"))      # a link this account made at the top
    filesend._areas_cache.clear()
    assert _get(c, "linked_by_me/s.txt").text == "s"
    cfg = tmp_path / "cfg" / "dashboard"                                    # this account's Celeris folder: never, even
    cfg.mkdir(parents=True, exist_ok=True)                                  # through a link this account made
    (cfg / "password").write_text("pw", encoding="utf-8")
    os.symlink(tmp_path / "cfg", os.path.join(p.root, "cfglink"))
    filesend._areas_cache.clear()
    assert _get(c, "cfglink/dashboard/password").status_code == 404


@posix
def test_direct_file_routes_use_the_resolver(tmp_path, monkeypatch):
    from celeris import filesend
    app, p = _app(tmp_path, monkeypatch)
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")
    d = os.path.join(p.root, "studio", "movies")
    os.makedirs(os.path.dirname(d))
    os.symlink(tmp_path, d)                                                # a parent folder that is a link
    (tmp_path / "m.mp4").write_bytes(b"mp4")
    with pytest.raises(Exception) as e:
        filesend.served(p.root, os.path.join(d, "m.mp4"))
    assert getattr(e.value, "status_code", None) == 404
    assert filesend.servable(p.root, os.path.join(p.root, "project.db"))
    assert not filesend.servable(p.root, os.path.join(p.root, "..", "secret.txt"))
    r = TestClient(app).get("/api/project/studio/movie/file", params=dict(name="m.mp4"))
    assert r.status_code == 404, r.text


# ---------------------------------------------------------------------------------------------- more cases
def test_redactor_quoted_values_and_rendered_log_lines():
    from celeris import _rescue
    s = _rescue.scrub('{"password": "hunter 2", "user": "a"} password="abc def" https://x.org?b=c@d')
    assert "hunter" not in s and "abc def" not in s and '"user": "a"' in s and "https://x.org?b=c@d" in s, s
    webapp.redact_server_logs()
    lg = logging.getLogger("uvicorn.error")
    got = []

    class H(logging.Handler):
        def emit(self, record):
            got.append(record.getMessage())
    h = H()
    lg.addHandler(h)
    old = lg.level
    lg.setLevel(logging.INFO)
    try:
        lg.info("password=%s user=%s", "pw-secret-9", "ann")      # (a placeholder never redacted before rendering)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    assert got == ["password=[redacted] user=ann"], got


def test_view_only_refuses_the_model_editor_worker_and_atlas(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch, view_only=True)
    c = TestClient(app)
    assert c.post("/api/project/modelzone/open", json=dict(job="001")).status_code == 403
    assert c.post("/api/project/modelzone/op", json=dict(job="001", op="info")).status_code == 403
    assert c.get("/api/project/projections/atlas", params=dict(job="001")).status_code == 403
    assert c.get("/api/project/latent/volume", params=dict(job="001", z="0")).status_code == 403


def test_side_effect_get_with_a_foreign_referer_is_refused(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    c = _browser(app)
    for path in sorted(webapp.SIDE_EFFECT_GETS):
        r = c.get(path, params=dict(job="001"), headers={"Referer": "http://evil.example/x"})
        assert r.status_code == 403, path


@posix
def test_job_log_through_a_planted_link_is_refused(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    secret = tmp_path / "secret.txt"
    secret.write_text("private key", encoding="utf-8")
    j = p.new_job("Select", {}, label="x")
    if os.path.lexists(j.log_path):
        os.remove(j.log_path)
    os.makedirs(os.path.dirname(j.log_path), exist_ok=True)
    os.symlink(secret, j.log_path)
    r = TestClient(app).get("/api/project/log", params=dict(job=j.name))
    assert r.status_code == 404 and "private key" not in r.text, r.text


@posix
def test_private_folders_and_hidden_area_roots(tmp_path, monkeypatch):
    from celeris import filesend
    app, p = _app(tmp_path, monkeypatch)
    c = TestClient(app)
    hid = tmp_path / ".hidden_store"                                      # an area rooted in a hidden folder
    hid.mkdir()
    (hid / "m.png").write_bytes(b"png")
    os.symlink(hid, os.path.join(p.root, "store"))
    filesend._areas_cache.clear()
    assert _get(c, "store/m.png").status_code == 404
    cfg = os.path.join(p.root, "cfg_inside")                             # a config folder inside the project
    os.makedirs(os.path.join(cfg, "dashboard"))
    with open(os.path.join(cfg, "dashboard", "password"), "w", encoding="utf-8") as fh:
        fh.write("pw")
    with open(os.path.join(cfg, "lanes.yaml"), "w", encoding="utf-8") as fh:
        fh.write("x")
    monkeypatch.setenv("CELERIS_CONFIG_DIR", cfg)
    assert _get(c, "cfg_inside/dashboard/password").status_code == 404
    assert _get(c, "cfg_inside/lanes.yaml").status_code == 200           # (Studio's own project lives in it)


@posix
def test_a_relative_linked_import_stays_viewable(tmp_path, monkeypatch):
    from celeris import filesend
    app, p = _app(tmp_path, monkeypatch)
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "a.mrc").write_bytes(b"map")
    j = p.new_job("ImportMap", {"path": "../maps/a.mrc", "link": True}, label="m")
    p.set_status(j, "finished", {})
    os.makedirs(j.path, exist_ok=True)
    os.symlink(maps / "a.mrc", os.path.join(j.path, "a.mrc"))
    filesend._areas_cache.clear()
    assert _get(TestClient(app), f"{j.dir}/a.mrc").content == b"map"


@posix
def test_only_finished_imports_add_areas_and_a_linked_source_adds_its_target(tmp_path, monkeypatch):
    from celeris import filesend
    app, p = _app(tmp_path, monkeypatch)
    c = TestClient(app)
    other = tmp_path / "other"
    other.mkdir()
    (other / "s.txt").write_text("s", encoding="utf-8")
    j = p.new_job("ImportMap", {"path": str(other / "s.txt"), "link": True}, label="never_run")
    p.set_status(j, "queued")
    os.makedirs(j.path, exist_ok=True)
    os.symlink(other / "s.txt", os.path.join(j.path, "s.txt"))
    filesend._areas_cache.clear()
    assert _get(c, f"{j.dir}/s.txt").status_code == 404                  # settings of a job that never ran: no area
    p.set_status(j, "failed", {})
    filesend._areas_cache.clear()
    assert _get(c, f"{j.dir}/s.txt").status_code == 404
    p.set_status(j, "finished", {})
    filesend._areas_cache.clear()
    assert _get(c, f"{j.dir}/s.txt").text == "s"
    real, picked = tmp_path / "real", tmp_path / "picked"                # the source chosen is itself a link
    real.mkdir()
    picked.mkdir()
    (real / "b.mrc").write_bytes(b"map b")
    os.symlink(real / "b.mrc", picked / "b.mrc")
    k = p.new_job("ImportMap", {"path": str(picked / "b.mrc"), "link": True}, label="linked")
    p.set_status(k, "finished", {})
    os.makedirs(k.path, exist_ok=True)
    os.symlink(picked / "b.mrc", os.path.join(k.path, "b.mrc"))
    filesend._areas_cache.clear()
    assert _get(c, f"{k.dir}/b.mrc").content == b"map b"


@posix
def test_a_report_figure_reads_no_planted_light_sidecar(tmp_path, monkeypatch):
    from celeris import jobreport
    _, p = _app(tmp_path, monkeypatch)
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"private key")
    d = os.path.join(p.root, "jobs", "001_Refine3D_x")
    os.makedirs(d)
    with open(os.path.join(d, "fsc.png"), "wb") as fh:
        fh.write(b"\x89PNG dark")
    os.symlink(secret, os.path.join(d, "fsc.light.png"))
    os.symlink(secret, os.path.join(d, "fsc.plot.json"))
    b, how = jobreport.Pictures(p).figure("jobs/001_Refine3D_x/fsc.png")
    assert b == b"\x89PNG dark" and how == "dark", (b, how)


def test_a_side_effect_get_needs_a_page_of_the_dashboard(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    c = _browser(app)
    for path in sorted(webapp.SIDE_EFFECT_GETS):                          # plain http: no Sec-Fetch-Site, no Referer
        assert c.get(path, params=dict(job="001")).status_code == 403, path
        assert c.get(path, params=dict(job="001"), headers={"Referer": "http://testserver/project"}).status_code != 403, path


@posix
def test_the_edited_model_is_opened_by_its_resolved_path(tmp_path, monkeypatch):
    app, p = _app(tmp_path, monkeypatch)
    disk = tmp_path / "disk"
    (disk / "001" / "model_edit").mkdir(parents=True)
    (disk / "001" / "model_edit" / "current.cif").write_bytes(b"data_model\n")
    os.symlink(disk, os.path.join(p.root, "data"))
    opened, open0 = [], os.open

    def track(name, *a, **kw):
        opened.append(os.fspath(name))
        return open0(name, *a, **kw)
    monkeypatch.setattr(os, "open", track)
    r = TestClient(app).get("/api/project/file", params=dict(path="data/001/model_edit/current.cif"))
    assert r.status_code == 200 and r.content == b"data_model\n", r.text
    assert os.path.realpath(disk / "001" / "model_edit" / "current.cif") in opened
    assert os.path.join(p.root, "data", "001", "model_edit", "current.cif") not in opened


def test_access_lines_keep_their_five_arguments():
    from uvicorn.logging import AccessFormatter
    webapp.redact_server_logs()
    lg = logging.getLogger("uvicorn.access")
    rec = lg.makeRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                        ("127.0.0.1:5", "GET", "/login?token=99.aa.bb&next=/project", "1.1", 303), None)
    assert all(f.filter(rec) for f in lg.filters)
    assert len(rec.args) == 5
    line = AccessFormatter("%(client_addr)s %(request_line)s %(status_code)s", use_colors=False).format(rec)
    assert "99.aa.bb" not in line and "next=/project" in line and "303" in line, line


def test_redactor_header_values_escapes_and_spaced_settings():
    from celeris import _rescue
    for t in ['{"password": "it\'s \\"q\\" here"}', "password = s3cret next", 'Authorization: Digest username="a", '
              'response="d1g"', "GET /x?token=t1,t2;t3&next=1"]:
        s = _rescue.scrub(t)
        assert not any(x in s for x in ("it's", "q\\", "s3cret", "d1g", "t1", "t2", "t3")), (t, s)
