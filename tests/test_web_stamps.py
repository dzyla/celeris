# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project page names its scripts with their versions (/web/dash.js?v=<tag>, webfiles.stamped): such a URL is kept
by the browser for good (immutable), so a reload asks nothing for ~120 scripts; a plain URL is still revalidated
(no-cache, 304). The page itself is never cached and comes gzip-compressed. CPU, a second."""
import re

from fastapi.testclient import TestClient

from celeris import webapp, webfiles
from celeris.project import Project


def test_stamped_scripts_are_immutable_and_the_page_is_compressed(tmp_path):
    prj = Project(str(tmp_path / "proj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/project", headers={"accept-encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    assert r.headers["cache-control"] == "no-store"
    srcs = re.findall(r'<script[^>]+src="(/web/[^"]+)"', r.text)
    assert len(srcs) > 50 and all("?v=" in s for s in srcs), [s for s in srcs if "?v=" not in s][:5]
    dash = next(s for s in srcs if s.startswith("/web/dash.js?"))
    assert dash == "/web/dash.js?v=" + webfiles.stamp("dash.js")
    css = re.findall(r'href="(/web/layout\.css[^"]*)"', r.text)
    assert css and "?v=" in css[0]
    s = c.get(dash, headers={"accept-encoding": "gzip"})
    assert s.status_code == 200 and "immutable" in s.headers["cache-control"]
    assert s.headers["content-encoding"] == "gzip"
    plain = c.get("/web/dash.js")
    assert plain.status_code == 200 and plain.headers["cache-control"] == "no-cache"
    again = c.get("/web/dash.js", headers={"if-none-match": plain.headers["etag"]})
    assert again.status_code == 304
    # an old stamp (a page from before the file changed) is not kept for good: the browser asks again next time
    old = c.get("/web/dash.js?v=0000", headers={"accept-encoding": "identity"})
    assert old.status_code == 200 and old.headers["cache-control"] == "no-cache"
    r = c.get("/project", headers={"accept-encoding": "identity"})
    assert r.status_code == 200 and "content-encoding" not in r.headers and "?v=" in r.text


def test_json_answers_are_gzipped_when_large():
    """webfiles.JsonGzip: a JSON answer of 2 kB or more goes gzip-compressed (its ETag marked), a small one, another
    type, a streamed one and a client without gzip get it as it is."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route
    big = {"atoms": [{"name": "CA", "x": i * 0.1} for i in range(500)]}
    app = Starlette(routes=[
        Route("/big", lambda r: JSONResponse(big, headers={"ETag": '"abc"'})),
        Route("/small", lambda r: JSONResponse({"ok": 1})),
        Route("/png", lambda r: Response(b"\x89PNG" + b"0" * 5000, media_type="image/png")),
        Route("/stream", lambda r: StreamingResponse(iter([b'{"a": "' + b"x" * 3000, b'"}']), media_type="application/json")),
    ])
    app.add_middleware(webfiles.JsonGzip)
    c = TestClient(app)
    r = c.get("/big", headers={"accept-encoding": "gzip"})
    assert r.headers["content-encoding"] == "gzip" and r.json() == big and r.headers["etag"] == '"abc-gz"'
    assert int(r.headers["content-length"]) < 3000 and r.headers["vary"] == "Accept-Encoding"
    r = c.get("/big", headers={"accept-encoding": "identity"})
    assert "content-encoding" not in r.headers and r.json() == big and r.headers["etag"] == '"abc"'
    for path in ("/small", "/png", "/stream"):
        r = c.get(path, headers={"accept-encoding": "gzip"})
        assert "content-encoding" not in r.headers, path
    assert c.get("/stream").json() == {"a": "x" * 3000}


def test_json_gzip_keeps_vary_and_compresses_large_answers_off_the_loop(monkeypatch):
    """An answer's own Vary is kept, Accept-Encoding added once; one above JSON_GZIP_THREAD is compressed in a worker
    thread (the same bytes)."""
    import threading
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    big = {"atoms": [{"name": "CA", "x": i * 0.1} for i in range(500)]}
    app = Starlette(routes=[
        Route("/v", lambda r: JSONResponse(big, headers={"Vary": "Cookie"})),
        Route("/both", lambda r: JSONResponse(big, headers={"Vary": "Cookie, accept-encoding"})),
    ])
    app.add_middleware(webfiles.JsonGzip)
    c = TestClient(app)
    assert c.get("/v", headers={"accept-encoding": "gzip"}).headers["vary"] == "Cookie, Accept-Encoding"
    assert c.get("/both", headers={"accept-encoding": "gzip"}).headers["vary"] == "Cookie, accept-encoding"
    import gzip as gz
    seen = []
    real = gz.compress
    monkeypatch.setattr(gz, "compress", lambda *a, **k: seen.append(threading.current_thread().name) or real(*a, **k))
    main = c.get("/v", headers={"accept-encoding": "gzip"})
    monkeypatch.setattr(webfiles, "JSON_GZIP_THREAD", 1000)
    off = c.get("/v", headers={"accept-encoding": "gzip"})
    assert main.json() == off.json() == big and len(seen) == 2 and seen[0] != seen[1]


def test_no_stylesheet_from_another_site_holds_the_first_paint():
    """An external stylesheet (the font's) is loaded without blocking the first paint (media=print, swapped on load):
    without internet - a VPN, a cluster node - the page waited for that request to fail before drawing."""
    import os
    for page in ("project.html", "studio.html"):
        html = open(os.path.join(webfiles.WEB, page), encoding="utf-8").read()
        head = re.sub(r"<noscript>.*?</noscript>", "", html, flags=re.S)
        links = re.findall(r'<link[^>]+rel="stylesheet"[^>]*>', head)
        ext = [x for x in links if 'href="http' in x]
        assert ext and all('media="print"' in x and "onload=" in x for x in ext), (page, ext)


def test_local_plotly_is_sent_compressed_with_an_etag(tmp_path, monkeypatch):
    """/web/plotly.js from the plotly package (offline): gzip-compressed for a browser that takes it, a 304 for its
    ETag (4.6 MB sent raw at every first figure of a page load before)."""
    import sys
    pkg = tmp_path / "plotly"
    (pkg / "package_data").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    body = b"/* plotly */ var Plotly = {};" * 4000
    (pkg / "package_data" / "plotly.min.js").write_bytes(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "plotly", raising=False)
    prj = Project(str(tmp_path / "proj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/web/plotly.js", headers={"accept-encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip" and r.content == body
    assert int(r.headers["content-length"]) < len(body) / 10
    again = c.get("/web/plotly.js", headers={"accept-encoding": "gzip", "if-none-match": r.headers["etag"]})
    assert again.status_code == 304 and not again.content
    plain = c.get("/web/plotly.js", headers={"accept-encoding": "identity"})
    assert plain.status_code == 200 and "content-encoding" not in plain.headers and plain.content == body


def test_gzip_negotiation_and_etag_matching_follow_the_rfc():
    """takes_gzip: q values, case and * (gzip;q=0 is a refusal); etag_matches: W/, *, one tag per encoding; answer_tag:
    the tag of the representation JsonGzip sends (tag-gz from 2 kB to a client taking gzip)."""
    t = webfiles.takes_gzip
    assert t("gzip, deflate, br") and t("GZIP") and t(b"br;q=1.0, gzip;q=0.8") and t("*")
    assert not t("") and not t("gzip;q=0, identity") and not t("br") and not t("*, gzip;q=0") and not t("*;q=0")
    m = webfiles.etag_matches
    assert m('"abc"', '"abc"') and m('W/"abc"', '"abc"') and m('"x", W/"abc"', '"abc"') and m("*", '"abc"')
    assert not m('"abd"', '"abc"') and not m("", '"abc"') and not m('"abc"', "")
    assert not m('"abc-gz"', '"abc"') and not m('"abc"', '"abc-gz"')           # (one tag per encoding)
    a = webfiles.answer_tag
    assert a('"abc"', 5000, "gzip") == '"abc-gz"' and a('"abc"', 100, "gzip") == '"abc"'
    assert a('"abc"', 5000, "identity") == '"abc"' and a('"abc"', 17 << 20, "gzip") == '"abc"'


def test_a_file_replaced_by_one_as_long_with_its_time_kept_is_not_a_304(tmp_path):
    """SnapshotFileResponse's ETag names the bytes of a file read whole: same size and mtime, other content - a new
    tag, the new content (Starlette's tag of mtime and size alone gave 304 and the browser kept the old data)."""
    import os
    from starlette.applications import Starlette
    from starlette.routing import Route
    from celeris.filesend import SnapshotFileResponse
    p = tmp_path / "r.json"
    p.write_text('{"a": 1}')
    st = os.stat(p)
    app = Starlette(routes=[Route("/f", lambda req: SnapshotFileResponse(str(p), media_type="application/json"))])
    c = TestClient(app)
    r1 = c.get("/f")
    p.write_text('{"a": 2}')
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    r2 = c.get("/f", headers={"if-none-match": r1.headers["etag"]})
    assert r2.status_code == 200 and r2.json() == {"a": 2} and r2.headers["etag"] != r1.headers["etag"]
    assert c.get("/f", headers={"if-none-match": r2.headers["etag"]}).status_code == 304


def test_a_small_json_file_compressed_still_revalidates(tmp_path):
    """A 2-8 kB JSON file (report.json): SnapshotFileResponse compresses it with its own tag-gz, not JsonGzip after the
    304 check (that check compared the plain tag, so the file was sent whole at every revisit)."""
    import json as _json
    from starlette.applications import Starlette
    from starlette.routing import Route
    from celeris.filesend import SnapshotFileResponse
    p = tmp_path / "r.json"
    p.write_text(_json.dumps({"rows": list(range(1200))}))
    assert 2048 < p.stat().st_size < 8192
    app = Starlette(routes=[Route("/f", lambda req: SnapshotFileResponse(str(p), media_type="application/json"))])
    app.add_middleware(webfiles.JsonGzip)
    c = TestClient(app)
    r = c.get("/f", headers={"accept-encoding": "gzip"})
    assert r.headers["content-encoding"] == "gzip" and r.headers["etag"].endswith('-gz"')
    assert c.get("/f", headers={"accept-encoding": "gzip", "if-none-match": r.headers["etag"]}).status_code == 304


def test_a_json_answer_compressed_on_the_way_out_still_revalidates(tmp_path):
    """An endpoint's ETag that JsonGzip turned into tag-gz: sent back, it gets 304 (the plain tag was compared, so a
    2-32 kB poll answer was sent whole every time)."""
    from fastapi import FastAPI, Header
    from fastapi.responses import Response
    app = FastAPI()
    body = b'{"rows": [' + b",".join(b'{"x": %d}' % i for i in range(400)) + b"]}"

    @app.get("/j")
    def j(if_none_match: str = Header(""), accept_encoding: str = Header("")):
        sent = webfiles.answer_tag('"t1"', len(body), accept_encoding)
        if webfiles.etag_matches(if_none_match, sent):
            return Response(status_code=304, headers={"ETag": sent})
        return Response(body, media_type="application/json", headers={"ETag": '"t1"'})
    app.add_middleware(webfiles.JsonGzip)
    c = TestClient(app)
    r = c.get("/j", headers={"accept-encoding": "gzip"})
    assert r.headers["etag"] == '"t1-gz"' and r.headers["content-encoding"] == "gzip"
    r304 = c.get("/j", headers={"accept-encoding": "gzip", "if-none-match": r.headers["etag"]})
    assert r304.status_code == 304 and r304.headers["etag"] == '"t1-gz"'        # (the compressed one's tag again)
    assert c.get("/j", headers={"accept-encoding": "gzip", "if-none-match": '"t1"'}).status_code == 200
    assert "content-encoding" not in c.get("/j", headers={"accept-encoding": "gzip;q=0"}).headers
