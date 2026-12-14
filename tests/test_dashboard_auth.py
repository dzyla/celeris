# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard behind its password, and the requests a page must not be tricked into or fail on: every route needs
the login, wrong passwords are slow by any door, requests from other sites change nothing, a GET does not switch the
open project, project paths outside Latin-1 reach the server.

    pytest -q tests/test_dashboard_auth.py
"""
import os
import re
import time
from urllib.parse import quote

import pytest

PW = "test-password"


def _client(tmp_path, root=None, password=PW):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    os.makedirs(tmp_path / "web", exist_ok=True)
    return TestClient(create(str(tmp_path / "web"), project_dir=root, password=password), raise_server_exceptions=False,
                      follow_redirects=False)


def _project(path):
    from celeris.project import Project
    return Project(str(path))


def test_every_route_needs_the_login(tmp_path):
    c = _client(tmp_path, _project(tmp_path / "a").root)
    paths = c.get("/openapi.json", headers={"X-Celeris-Password": PW}).json()["paths"]
    assert len(paths) > 100
    for p, methods in paths.items():
        if p in ("/login", "/logout", "/favicon.svg", "/favicon.ico"):
            continue
        if p == "/api/ping":                    # (public: whether a dashboard answers - its pid and port, nothing else)
            r = c.get(p)
            assert r.status_code == 200 and set(r.json()) == {"app", "pid", "port"}, r.text
            continue
        for m in methods:
            assert c.request(m.upper(), re.sub(r"\{[^}]+\}", "x", p)).status_code == 401, p
    for p in ("/web/dash.js", "/project", "/openapi.json", "/docs", "/login/../api/project", "/api/project/"):
        assert c.get(p).status_code == 401, p


def test_login_cookie(tmp_path):
    c = _client(tmp_path)
    r = c.post("/login", content=f"password={PW}&next=/project", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 303 and "samesite=lax" in r.headers["set-cookie"].lower() and "httponly" in r.headers["set-cookie"].lower()
    assert c.get("/api/projects").status_code == 200


def test_odd_credentials_are_refused_not_a_crash(tmp_path):
    c = _client(tmp_path)
    assert c.get("/api/projects", headers={"Cookie": "celeris_session=é".encode("latin-1")}).status_code == 401
    r = c.post("/login", content=b"password=\xff\xfe", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 200 and b"Wrong password" in r.content


def test_wrong_password_header_is_slow(tmp_path, monkeypatch):
    """A wrong password in the header waits the server's second (webapp's slow(): an asyncio sleep); the right one and
    no credentials at all wait nothing. The server's asyncio sleeps are recorded: a wall-clock limit on the fast
    requests failed on a loaded machine (0.915 s against 0.9). The slow one's elapsed time is a lower bound, which load
    cannot break."""
    import asyncio
    waits = []
    sleep = asyncio.sleep

    async def recorded(delay, *a, **k):
        if delay >= 0.1:                                 # (the event loop's own zero-length sleeps are not waits)
            waits.append(delay)
        return await sleep(delay, *a, **k)
    monkeypatch.setattr(asyncio, "sleep", recorded)
    c = _client(tmp_path)
    t0 = time.monotonic()
    assert c.get("/api/projects", headers={"X-Celeris-Password": "guess"}).status_code == 401
    assert time.monotonic() - t0 >= 0.9                  # as slow as a wrong password at /login
    assert len(waits) == 1 and waits[0] >= 0.9, waits
    waits.clear()
    assert c.get("/api/projects", headers={"X-Celeris-Password": PW}).status_code == 200
    assert c.get("/api/projects").status_code == 401     # no credentials at all: refused at once
    assert waits == [], waits


@pytest.mark.parametrize("password", [PW, ""])
def test_other_sites_change_nothing(tmp_path, password):
    """A POST another site's page makes without a preflight (no JSON body: scratch/clear, upload): refused where the
    browser says where it comes from. Also without a password (localhost: any web page could reach it)."""
    a = _project(tmp_path / "a")
    c = _client(tmp_path, a.root, password)
    hd = {"X-Celeris-Password": PW} if password else {}
    url = "/api/project/upload?name=m.pdb"
    for site in ("cross-site", "same-site"):
        assert c.post(url, content=b"ATOM", headers={**hd, "Sec-Fetch-Site": site}).status_code == 403
    assert not os.path.exists(os.path.join(a.root, "models", "m.pdb"))
    assert c.get("/api/projects", headers={**hd, "Sec-Fetch-Site": "cross-site"}).status_code == 200   # a link: fine
    assert c.post(url, content=b"ATOM", headers={**hd, "Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert c.post("/api/project/upload?name=n.pdb", content=b"ATOM", headers=hd).status_code == 200    # a script


def test_a_get_does_not_switch_the_project(tmp_path):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    c = _client(tmp_path, a.root, "")
    assert c.get("/api/project", params={"root": b.root}).json()["root"] == b.root       # that project's list ...
    assert c.get("/api/projects").json()["current"] == a.root                            # ... the open one stays
    assert c.get("/api/project", params={"root": str(tmp_path / "none")}).status_code == 404


def test_unknown_job_is_a_404(tmp_path):
    c = _client(tmp_path, _project(tmp_path / "a").root, "")
    for u in ("/api/project/job", "/api/project/log", "/api/project/mics", "/api/project/live", "/api/project/flow"):
        r = c.get(u, params={"job": "nope"})
        assert r.status_code == 404 and "no job" in r.json()["detail"], u
    r = c.post("/api/project/final", json={"job": "nope"})
    assert r.status_code == 404 and "no job" in r.json()["detail"]


def test_project_path_outside_latin1(tmp_path):
    """fetch() throws on a header outside Latin-1: the page sends the path percent-encoded (a folder named β-gal)."""
    a = _project(tmp_path / "β-gal 100%")
    c = _client(tmp_path, a.root, "")
    r = c.get("/api/project", headers={"X-Celeris-Project": quote(a.root, safe="")})
    assert r.status_code == 200 and r.json()["root"] == a.root
    b = _project(tmp_path / "other")
    assert c.get("/api/project", headers={"X-Celeris-Project": quote(b.root, safe="")}).json()["root"] == b.root
    assert c.get("/api/project", headers={"X-Celeris-Project": quote(a.root, safe="")}).json()["root"] == a.root
    web = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")
    for f in ("dash.js", "maskedit.js"):
        with open(os.path.join(web, f), encoding="utf-8") as fh:
            sets = re.findall(r"'X-Celeris-Project': *([^}]*)\}", fh.read())
        assert sets and all("encodeURIComponent" in s for s in sets), (f, sets)


def test_picker_keys_have_one_action_each():
    """A repeated key in the picker's key map silently loses the first action (Z, the zone pen)."""
    with open(os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "picker.js"), encoding="utf-8") as fh:
        block = re.search(r"const map = \{(.*?)\n    \};", fh.read(), re.S).group(1)
    keys = re.findall(r"(?:^|[\s,])([a-z]):\s", block)
    assert keys.count("z") == 1 and "z" in keys
