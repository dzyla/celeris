# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Files the dashboard sends go out as they were when the request opened them.

A dashboard logged "h11 LocalProtocolError: Too much data for declared Content-Length" from Starlette's
BaseHTTPMiddleware: starlette.responses.FileResponse takes Content-Length from os.stat() and then reads the file to its
end, so a file that grows in between (a figure a running job is saving - matplotlib truncates and writes in place -,
a log, a JSON a job rewrites) sends more bytes than declared and the connection fails. filesend.SnapshotFileResponse
opens the file first and sends exactly what that descriptor holds; plotstyle.themed saves figures through a temporary
file and os.replace.

Each test drives the ASGI app with a `send` that feeds h11 - the protocol state uvicorn's h11 server uses - and that
appends to the file the moment the response's headers go out, i.e. after the length was decided and before the body
is read.

    pytest -q tests/test_file_snapshot.py
"""
import asyncio
import os
import re

import h11
import pytest
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse
from starlette.routing import Route

from celeris import filesend


def _drive(app, path, grow_file, grow_by=b"", method="GET", headers=()):
    """Run one request through app; at http.response.start append grow_by to grow_file. Returns (status, headers,
    body) as an h11 client parsed them; raises h11.LocalProtocolError where uvicorn's server would have."""
    server = h11.Connection(h11.SERVER)
    client = h11.Connection(h11.CLIENT)
    req = h11.Request(method=method, target=path, headers=[("Host", "127.0.0.1")] + list(headers))
    server.receive_data(client.send(req) + client.send(h11.EndOfMessage()))
    assert isinstance(server.next_event(), h11.Request)
    server.next_event()
    wire = []

    asked = []

    async def receive():                             # the request once, then nothing until the response is done
        if not asked:
            asked.append(1)
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.Event().wait()

    async def send(msg):
        if msg["type"] == "http.response.start":
            if grow_by:
                with open(grow_file, "ab") as fh:
                    fh.write(grow_by)
            wire.append(server.send(h11.Response(status_code=msg["status"], headers=msg.get("headers", []))))
        elif msg["type"] == "http.response.body":
            body = msg.get("body", b"")
            if method == "HEAD":
                body = b""
            if body:
                wire.append(server.send(h11.Data(data=body)))
            if not msg.get("more_body", False):
                wire.append(server.send(h11.EndOfMessage()))

    q, _, rest = path.partition("?")
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": q, "raw_path": q.encode(), "query_string": rest.encode(), "root_path": "",
             "headers": [(b"host", b"127.0.0.1")] + [(k.lower().encode(), v.encode()) for k, v in headers],
             "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8765)}
    asyncio.run(app(scope, receive, send))
    client.receive_data(b"".join(wire))
    resp, body = None, b""
    while True:
        ev = client.next_event()
        if isinstance(ev, h11.Response):
            resp = ev
        elif isinstance(ev, h11.Data):
            body += bytes(ev.data)
        elif isinstance(ev, (h11.EndOfMessage, h11.NEED_DATA)):
            break
    return resp.status_code, {k.decode().lower(): v.decode() for k, v in resp.headers}, body


class _Pass(BaseHTTPMiddleware):                    # as the dashboard's @app.middleware("http") functions
    async def dispatch(self, request, call_next):
        return await call_next(request)


def _app(cls, path):
    app = Starlette(routes=[Route("/f", lambda req: cls(path, media_type="image/png"))])
    app.add_middleware(_Pass)
    return app


def test_starlette_file_response_breaks_on_a_growing_file(tmp_path):
    """The failure itself, so the test below tests something: Starlette's own FileResponse."""
    p = tmp_path / "fig.png"
    p.write_bytes(b"a" * 1000)
    with pytest.raises(h11.LocalProtocolError, match="Too much data for declared Content-Length"):
        _drive(_app(FileResponse, str(p)), "/f", str(p), b"b" * 500)


@pytest.mark.parametrize("size", [1000, 3 * 2 ** 20])
def test_snapshot_sends_the_file_as_opened(tmp_path, monkeypatch, size):
    """Small files are read whole before the headers; large ones are streamed and cut at the size they had when
    opened (the small limit lowered so the second case streams)."""
    monkeypatch.setattr(filesend, "SMALL_BYTES", 2 ** 20)
    p = tmp_path / "fig.png"
    data = os.urandom(size)
    p.write_bytes(data)
    status, hdr, body = _drive(_app(filesend.SnapshotFileResponse, str(p)), "/f", str(p), b"b" * 70000)
    assert status == 200 and body == data and int(hdr["content-length"]) == size
    assert "accept-ranges" not in hdr                # (ranges are not served: a Range request gets the whole file)
    assert hdr["content-type"] == "image/png" and hdr.get("etag") and hdr.get("last-modified")


@pytest.mark.skipif(os.name == "nt", reason="no open file is replaced on Windows")
def test_snapshot_survives_a_replace_while_sending(tmp_path, monkeypatch):
    """A writer that replaces the file (temp + os.replace) after the response opened it: the old contents go out."""
    monkeypatch.setattr(filesend, "SMALL_BYTES", 1024)
    p = tmp_path / "live.json"
    old = b"x" * 300000
    p.write_bytes(old)
    app = _app(filesend.SnapshotFileResponse, str(p))
    tmp = tmp_path / "live.json.tmp"
    tmp.write_bytes(b"y" * 500000)

    real_open = open

    def swap(path, mode="r", *a, **k):            # _drive's append: the file replaced instead
        if path == str(p) and mode == "ab":
            os.replace(tmp, p)
            return real_open(os.devnull, "ab")
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", swap)
    status, hdr, body = _drive(app, "/f", str(p), b"!")
    assert status == 200 and body == old and int(hdr["content-length"]) == len(old)


def test_snapshot_head_and_disposition(tmp_path):
    p = tmp_path / "methods.md"
    p.write_bytes(b"# methods\n")
    app = Starlette(routes=[Route("/f", lambda req: filesend.SnapshotFileResponse(
        str(p), media_type="text/markdown", filename="methods.md", content_disposition_type="inline"),
        methods=["GET", "HEAD"])])
    status, hdr, body = _drive(app, "/f", str(p), method="HEAD")
    assert status == 200 and body == b"" and hdr["content-length"] == "10"
    assert hdr["content-disposition"] == 'inline; filename="methods.md"'


def test_dashboard_file_endpoint_on_a_figure_being_written(tmp_path):
    """/api/project/file (job figures, logs, JSON) through the dashboard's whole middleware stack."""
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Class2D", {})
    fig = os.path.join(j.path, "figures", "fsc.png")
    os.makedirs(os.path.dirname(fig), exist_ok=True)
    with open(fig, "wb") as fh:
        fh.write(b"\x89PNG" + b"0" * 5000)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    status, hdr, body = _drive(app, "/api/project/file?path=" + prj.rel(fig), fig, b"1" * 9000)
    assert status == 200 and len(body) == 5004 and int(hdr["content-length"]) == 5004


def test_no_plain_file_response_in_the_package():
    """Every file the dashboard sends goes through filesend (a new endpoint with starlette's FileResponse would bring
    the race back)."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris")
    bad = []
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".py") and f != "filesend.py":
                src = open(os.path.join(d, f), encoding="utf-8").read()
                if re.search(r"(?<![\w.])FileResponse\b", src):
                    bad.append(os.path.relpath(os.path.join(d, f), root))
    assert not bad, f"use filesend.SnapshotFileResponse in {bad}"


def test_themed_figures_are_replaced_not_rewritten(tmp_path):
    """plotstyle.themed: a figure appears whole (temporary file + os.replace), never truncated and rewritten in place;
    no temporary file is left, the format follows the real name and x.plot.json is still written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris import plotstyle

    seen = []
    real = os.replace

    @plotstyle.themed
    def fig(path):
        f, ax = plt.subplots()
        ax.plot([0, 1], [1, 0])
        f.savefig(path)

    out = tmp_path / "figures" / "line.png"
    out.parent.mkdir()
    out.write_bytes(b"old")
    os.replace = lambda a, b: seen.append((str(a), str(b))) or real(a, b)
    try:
        fig(str(out))
    finally:
        os.replace = real
    assert out.read_bytes()[:4] == b"\x89PNG"
    assert any(b == str(out) for a, b in seen)
    assert sorted(os.listdir(out.parent)) == ["line.plot.json", "line.png"]


def test_snapshot_answers_304_and_gzips_text(tmp_path):
    """A revisit with the file's ETag gets 304 and no body (a model page's report.json, figures: sent whole at every
    visit before); a text file read whole goes gzip-compressed to a browser that takes it, under its own ETag; a
    picture is sent as it is."""
    import gzip
    p = tmp_path / "report.json"
    data = (b'{"residue": "ALA", "score": 0.5}, ' * 2000)
    p.write_bytes(data)
    app = Starlette(routes=[Route("/f", lambda req: filesend.SnapshotFileResponse(str(p), media_type="application/json"))])
    app.add_middleware(_Pass)
    status, hdr, body = _drive(app, "/f", str(p))
    assert status == 200 and body == data and "content-encoding" not in hdr and hdr["vary"] == "Accept-Encoding"
    status, hz, bz = _drive(app, "/f", str(p), headers=[("Accept-Encoding", "gzip, deflate")])
    assert status == 200 and hz["content-encoding"] == "gzip" and gzip.decompress(bz) == data
    assert len(bz) < len(data) / 10 and int(hz["content-length"]) == len(bz) and hz["etag"] != hdr["etag"]
    status, h304, b304 = _drive(app, "/f", str(p), headers=[("If-None-Match", hdr["etag"])])
    assert status == 304 and b304 == b"" and h304["etag"] == hdr["etag"]
    status, _, b = _drive(app, "/f", str(p), headers=[("Accept-Encoding", "gzip"), ("If-None-Match", 'W/' + hz["etag"])])
    assert status == 304 and b == b""
    status, _, b = _drive(app, "/f", str(p), headers=[("If-None-Match", '"other"')])
    assert status == 200 and b == data
    png = tmp_path / "fig.png"
    png.write_bytes(os.urandom(20000))
    status, hp, _ = _drive(_app(filesend.SnapshotFileResponse, str(png)), "/f", str(png), headers=[("Accept-Encoding", "gzip")])
    assert status == 200 and "content-encoding" not in hp
