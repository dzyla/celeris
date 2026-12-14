# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard below a URL prefix (basepath.py, celeris-web --base-url): the rewrite rules, and the real app behind a
prefix as Open OnDemand's /rnode/ proxy serves it - login redirect, form login, cookie path, the project page and every
script it loads with no URL left at the root, the API, and files passed through untouched. CPU only."""
import re

import pytest

from celeris import basepath as bp

PFX = "/rnode/node7/8765"
PW = "test-password-basepath"
LEFT = re.compile(r"""["'`(=]\s*/(api|web|docs|project|studio|login|logout)(?=[/?#"'`)\s])""")


def test_normal():
    assert bp.normal(" rnode/h/1/ ") == "/rnode/h/1"
    assert bp.normal("") == "" and bp.normal("/") == ""
    for bad in ("/a//b", "/a?x", "/a b", '/a"'):
        with pytest.raises(ValueError):
            bp.normal(bad)


def test_rewrite_rules():
    t = bp.rewrite_text
    assert t("fetch('/api/project/job?x=1')", PFX) == f"fetch('{PFX}/api/project/job?x=1')"
    assert t('<script src="/web/dash.js">', PFX) == f'<script src="{PFX}/web/dash.js">'
    assert t("u = `/api/project/${k}`", PFX) == f"u = `{PFX}/api/project/${{k}}`"
    assert t("background: url(/web/x.png)", PFX) == f"background: url({PFX}/web/x.png)"
    assert t("location.href = '/project#12'", PFX) == f"location.href = '{PFX}/project#12'"
    assert t("x === '/login'", PFX) == f"x === '{PFX}/login'"
    for same in ("'/projects/x'", "'/data/api/x'", "'https://h/api/x'", "'/apiary'", "a/api/b", "fileOf(/projections/)"):
        assert t(same, PFX) == same, same
    assert bp.rewrite_text('{"url": "/api/x", "p": "/home/u/api/y"}', PFX, json=True) == \
        f'{{"url": "{PFX}/api/x", "p": "/home/u/api/y"}}'
    ref = '{"ref": "/docs/guide-sta#reconstruction"}'
    assert bp.rewrite_text(ref, PFX, json=True) == ref
    assert bp.rewrite_text(ref, PFX, json=True, learn=True) == f'{{"ref": "{PFX}/docs/guide-sta#reconstruction"}}'
    assert bp.rewrite_location("/project", PFX) == PFX + "/project"
    assert bp.rewrite_location(PFX + "/project", PFX) == PFX + "/project"
    assert bp.rewrite_location("https://x/y", PFX) == "https://x/y"


def _app(tmp_path):
    from fastapi.testclient import TestClient
    from celeris.project import Project
    from celeris.webapp import create
    root = Project(str(tmp_path / "proj")).root
    (tmp_path / "web").mkdir(exist_ok=True)
    app = bp.BasePath(create(str(tmp_path / "web"), project_dir=root, password=PW), PFX)
    return TestClient(app, base_url="https://ondemand.example.org", raise_server_exceptions=False,
                      follow_redirects=False)


def test_dashboard_behind_the_prefix(tmp_path):
    c = _app(tmp_path)
    r = c.get(PFX + "/project", headers={"accept": "text/html"})
    assert r.status_code == 303 and r.headers["location"].startswith(PFX + "/login?next="), r.headers
    r = c.get(PFX + "/login")
    assert r.status_code == 200 and not LEFT.search(r.text), LEFT.findall(r.text)[:5]
    # the Connect button of the Open OnDemand app: a same-origin form post through the proxy
    r = c.post(PFX + "/login", data={"password": PW, "next": "/project"},
               headers={"origin": "https://ondemand.example.org", "x-forwarded-host": "ondemand.example.org"})
    assert r.status_code == 303 and r.headers["location"] == PFX + "/project", (r.status_code, r.text[:300])
    cookies = r.headers.get_list("set-cookie")
    assert cookies and all(f"Path={PFX}/" in ck or "Max-Age=0" in ck for ck in cookies), cookies
    r = c.get(PFX + "/project")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    left = LEFT.findall(r.text)
    assert not left, left[:10]
    scripts = re.findall(r'<script[^>]+src="([^"]+)"', r.text) + re.findall(r'<link[^>]+href="([^"]+\.css)"', r.text)
    ours = [s for s in scripts if s.startswith(PFX + "/")]
    assert len(ours) >= 5, scripts
    for s in ours:
        rs = c.get(s)
        assert rs.status_code == 200, s
        left = LEFT.findall(rs.text)
        assert not left, (s, left[:5])
        if rs.headers.get("content-encoding") != "gzip":               # (httpx unzips: .content is the plain text)
            assert int(rs.headers["content-length"]) == len(rs.content)
    r = c.get(PFX + "/api/project")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    assert c.get("/api/ping").status_code == 200                    # the port itself still answers (start-up ping)


def test_files_pass_through(tmp_path):
    from fastapi.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse, Response, StreamingResponse
    from starlette.routing import Route

    blob = b"x'/api/raw" * 1000

    async def stream(req):
        async def gen():
            for i in range(0, len(blob), 997):
                yield blob[i:i + 997]
        return StreamingResponse(gen(), media_type="application/octet-stream")

    async def gz(req):
        return Response(b"'/api/x'", media_type="application/json", headers={"content-encoding": "x-other"})

    async def gzjs(req):
        import gzip
        return Response(gzip.compress(b"x = '/web/b.js'"), media_type="text/javascript", headers={"content-encoding": "gzip"})

    async def js(req):
        return PlainTextResponse("fetch('/api/x')", media_type="text/javascript")

    app = Starlette(routes=[Route("/api/stream", stream), Route("/api/gz", gz), Route("/web/gz.js", gzjs), Route("/web/a.js", js, methods=["GET", "HEAD"])])
    c = TestClient(bp.BasePath(app, PFX))
    assert c.get(PFX + "/api/stream").content == blob
    assert c.get(PFX + "/api/gz").content == b"'/api/x'"            # (another encoding: sent on as it came)
    r = c.get(PFX + "/web/gz.js")
    assert r.text == f"x = '{PFX}/web/b.js'" and r.headers["content-encoding"] == "gzip"
    r = c.get(PFX + "/web/a.js")
    assert r.text == f"fetch('{PFX}/api/x')" and r.headers["content-length"] == str(len(r.content))
    h = c.head(PFX + "/web/a.js")
    assert h.status_code == 200 and h.content == b""


def test_json_prefix_rewrites_links_and_preserves_filesystem_paths():
    import asyncio
    import json

    from starlette.responses import JSONResponse

    async def projects(scope, receive, send):
        response = JSONResponse({"root": "/project/lab/run1", "path": "/api/raw/run1",
                                 "recent": ["/project/lab/run2"],
                                 "file": {"url": "/api/project/file?name=map.mrc", "path": "/web/maps/map.mrc",
                                          "guide": "/docs/guide-spa#compute-and-records",
                                          "guide_helical": "/docs/guide-helical#helical-refinement"},
                                 "detail": 'The JSON value was {"url": "/api/raw"}.'})
        await response(scope, receive, send)

    messages = []

    async def send(message):
        messages.append(message)

    asyncio.run(bp.BasePath(projects, PFX)({"type": "http", "path": PFX + "/api/projects"}, None, send))
    data = json.loads(messages[1]["body"])
    assert data == {"root": "/project/lab/run1", "path": "/api/raw/run1", "recent": ["/project/lab/run2"],
                    "file": {"url": PFX + "/api/project/file?name=map.mrc", "path": "/web/maps/map.mrc",
                             "guide": PFX + "/docs/guide-spa#compute-and-records",
                             "guide_helical": PFX + "/docs/guide-helical#helical-refinement"},
                    "detail": 'The JSON value was {"url": "/api/raw"}.'}
