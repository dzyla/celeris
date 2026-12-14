# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard without a password answers the API only for Host names a DNS-rebinding page cannot send (localhost,
IP addresses, this machine's name, CELERIS_ALLOWED_HOSTS); with a password any name (the cookie guards it)."""
import socket

from fastapi.testclient import TestClient

from celeris import webapp


def test_host_allowed(monkeypatch):
    monkeypatch.delenv("CELERIS_ALLOWED_HOSTS", raising=False)
    for h in ("localhost:8765", "127.0.0.1:8765", "[::1]:8765", "192.0.2.20", "a.localhost", "testserver",
              socket.gethostname()):
        assert webapp.host_allowed(h), h
    for h in ("evil.example", "evil.example:8765", "127.0.0.1.nip.io", ""):
        assert not webapp.host_allowed(h), h
    monkeypatch.setenv("CELERIS_ALLOWED_HOSTS", "lab-box.example.org, other")
    assert webapp.host_allowed("lab-box.example.org:8765") and not webapp.host_allowed("evil.example")


def test_rebound_name_refused_without_password(tmp_path, monkeypatch):
    monkeypatch.delenv("CELERIS_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))             # (the per-user project list and settings)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))          # (~ on Windows)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))      # (Windows' home)
    app = webapp.create(str(tmp_path / "work"))
    c = TestClient(app)
    assert c.get("/api/browse", params=dict(path=str(tmp_path)), headers={"Host": "evil.example"}).status_code == 403
    assert c.post("/api/project/update/setting", json=dict(check=True),
                  headers={"Host": "evil.example", "Sec-Fetch-Site": "same-origin"}).status_code == 403
    assert c.get("/api/browse", params=dict(path=str(tmp_path)), headers={"Host": "localhost:8765"}).status_code != 403


def test_a_cross_site_link_does_not_open_a_project(tmp_path, monkeypatch):
    """With no project open, a page's ?project= opens it - but not from another site's link or image tag (it would pick
    the project whose queue runs)."""
    import os
    from celeris.project import Project
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))          # (~ on Windows)
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    p = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "work")))
    c.get("/api/project", params=dict(project=p.root), headers={"Sec-Fetch-Site": "cross-site"})
    assert not c.get("/api/projects").json()["current"]
    c.get("/api/project", params=dict(project=p.root), headers={"Sec-Fetch-Site": "same-origin"})
    assert os.path.samefile(c.get("/api/projects").json()["current"], p.root)
