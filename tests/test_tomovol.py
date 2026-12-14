# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Tomogram view's planes cut in the browser (web/tomovol.js, run with node) against the server's pictures
(tomoview.slice_u8 / slice_oblique + oblique_u8) on the same 8-bit view volume: z, y and x planes and their slab means
byte for byte; oblique planes (with slabs) within one grey level on a few pixels; the coarse copy's planes when bricks
are missing; the brick order; and the endpoints that serve bricks and the coarse copy (shapes, caching headers, ETag
304, a tomogram made again answers 409 and a new identity, as does another bricks layout); the pure helpers that
decide which picture a view keeps (accept, planeReady); a view volume kept for a file dated in the future. CPU, quick."""
import base64
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import tomoview as tv

JS = os.path.join(os.path.dirname(tv.__file__), "web", "tomovol.js")
SLICE = os.path.join(os.path.dirname(tv.__file__), "web", "tomoslice.js")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data):
    """Runs JS with T = tomovol, S = tomoslice, D = the data (vol: base64 bytes); returns a JSON value."""
    src = ("const T = require(process.argv[1]); const S = require(process.argv[2]);"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "const b64 = s => new Uint8Array(Buffer.from(s, 'base64'));"
           "const enc = a => Buffer.from(a.buffer, a.byteOffset, a.length).toString('base64');\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, JS, SLICE], input=json.dumps(data), capture_output=True, text=True,
                       timeout=300, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def tomogram_like(shape, seed=0):
    """An 8-bit volume like a view volume: smoothed noise with a few dense balls, stretched over 0 .. 255."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    a = ndimage.gaussian_filter(rng.normal(size=shape), 1.2) + 0.6 * rng.normal(size=shape)
    zz, yy, xx = np.indices(shape)
    for _ in range(5):
        c = rng.uniform(0, 1, 3) * np.array(shape)
        a -= 2.5 * (((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < 16)
    lo, hi = np.percentile(a, [0.1, 99.9])
    return np.clip((a - lo) / (hi - lo) * 255 + 0.5, 0, 255).astype(np.uint8)


@pytest.fixture()
def vol(monkeypatch):
    v = tomogram_like((29, 41, 47))
    head = dict(shape=list(v.shape), bin=1, apix=10.0)
    monkeypatch.setattr(tv, "view_volume", lambda project, path: (v, head))
    return v


def js_head(v, planes, f):
    sh = [n // f for n in v.shape]
    blk = v[:sh[0] * f, :sh[1] * f, :sh[2] * f].astype(np.float32).reshape(sh[0], f, sh[1], f, sh[2], f).mean((1, 3, 5))
    c = np.round(blk).astype(np.uint8)
    n = -(-v.shape[0] // planes)
    head = dict(shape=list(v.shape), planes=planes, n=n, id="x", coarse=dict(shape=list(c.shape), bin=f))
    bricks = [base64.b64encode(np.ascontiguousarray(v[i * planes:(i + 1) * planes]).tobytes()).decode() for i in range(n)]
    return dict(head=head, bricks=bricks, coarse=base64.b64encode(c.tobytes()).decode()), c


LOAD = ("const V = T.volume(D.head); D.bricks.forEach((b, i) => { if (!D.drop || !D.drop.includes(i)) T.setBrick(V, i, b64(b)); });"
        "T.setCoarse(V, b64(D.coarse));")


@needs_node
def test_orthogonal_planes_byte_for_byte(vol):
    v = vol
    data, _ = js_head(v, planes=8, f=2)
    cases = [("z", 0, 1), ("z", 14, 1), ("z", 28, 1), ("z", 13, 5), ("z", 1, 7), ("z", 27, 9),
             ("y", 0, 1), ("y", 20, 3), ("y", 40, 5), ("x", 0, 1), ("x", 23, 1), ("x", 46, 7), ("x", 5, 21)]
    data["cases"] = cases
    got = run(LOAD + "return D.cases.map(([a, i, t]) => { const p = T.plane(V, a, i, t); "
                     "return {w: p.w, h: p.h, full: p.full, ext: p.ext, data: enc(p.data)}; });", data)
    for (axis, index, thick), g in zip(cases, got):
        ref = tv.slice_u8(None, "x", axis, index, thick)
        assert g["full"] and (g["h"], g["w"]) == ref.shape and g["ext"] == [ref.shape[1], ref.shape[0]], (axis, index)
        a = np.frombuffer(base64.b64decode(g["data"]), np.uint8).reshape(ref.shape)
        assert np.array_equal(a, ref), (axis, index, thick, int((a != ref).sum()))


@needs_node
def test_missing_bricks_coarse_and_mixed_planes(vol):
    v = vol
    data, c = js_head(v, planes=8, f=2)
    data["drop"] = [1, 2]                            # planes 8 .. 23 not here
    got = run(LOAD + "const out = {}; for (const [k, a, i, t] of [['z', 'z', 12, 1], ['zok', 'z', 3, 3], ['y', 'y', 20, 1], ['x', 'x', 30, 3]]) {"
                     " const p = T.plane(V, a, i, t); out[k] = {w: p.w, h: p.h, full: p.full, ext: p.ext, need: p.need, data: enc(p.data)}; }"
                     "out.none = T.plane(T.volume(D.head), 'z', 3, 1); return out;", data)
    z = got["z"]                                       # a z plane in a missing brick: the coarse plane (its grid)
    assert not z["full"] and z["need"] == [1] and (z["h"], z["w"]) == c.shape[1:] and z["ext"] == [c.shape[2] * 2, c.shape[1] * 2]
    cz = np.frombuffer(base64.b64decode(z["data"]), np.uint8).reshape(c.shape[1:]).astype(float)
    assert np.corrcoef(cz.ravel(), c[6].ravel().astype(float))[0, 1] > 0.99
    assert got["zok"]["full"]                         # (its own brick is here)
    for k, axis, index in (("y", "y", 20), ("x", "x", 30)):   # y / x planes: the bricks' rows, the coarse copy's elsewhere
        g = got[k]
        ref = tv.slice_u8(None, "x", axis, index, 1 if k == "y" else 3).astype(float)
        a = np.frombuffer(base64.b64decode(g["data"]), np.uint8).reshape(ref.shape).astype(float)
        assert not g["full"] and g["need"] == [1, 2] and a.shape == ref.shape
        rows = np.r_[0:8, 24:29]
        part = (a[rows] if k == "y" else a[:, rows]).ravel(), (ref[rows] if k == "y" else ref[:, rows]).ravel()
        assert np.corrcoef(*part)[0, 1] > 0.98
    assert got["none"] is None                         # nothing here yet: the page asks the server


@needs_node
def test_oblique_planes_match_the_server(vol):
    v = vol
    data, _ = js_head(v, planes=8, f=2)
    rng = np.random.default_rng(5)
    dims = [v.shape[2], v.shape[1], v.shape[0]]
    cases = []
    for k in range(14):
        c = (rng.uniform(0.2, 0.8, 3) * (np.array(dims) - 1)).tolist()
        ang = [float(rng.uniform(-180, 180)), float(rng.uniform(0, 180)), float(rng.uniform(-180, 180))]
        if k == 0:
            ang = [0.0, 0.0, 0.0]                      # the XY preset: the z plane itself
        cases.append(dict(c=c, ang=ang, thick=int(rng.choice([1, 1, 3, 5, 11, 25])), step=float(rng.choice([1, 1, 2, 0.5]))))
    data["cases"] = cases
    got = run(LOAD + "return D.cases.map(x => { const M = S.frame(...x.ang), r = S.rect(x.c, M, [V.nx, V.ny, V.nz], 512, x.step);"
                     " if (!r) return null; const p = T.oblique(V, x.c, M, x.thick, r); return {r, full: p.full, data: enc(p.data)}; });", data)
    worst = 0
    for x, g in zip(cases, got):
        if g is None:
            continue
        r = g["r"]
        ref = tv.oblique_u8(tv.slice_oblique(None, "x", x["c"], x["ang"], x["thick"], 512, r))
        a = np.frombuffer(base64.b64decode(g["data"]), np.uint8).reshape(ref.shape)
        d = np.abs(a.astype(int) - ref.astype(int))
        assert g["full"] and d.max() <= 1, (x, int(d.max()))
        worst = max(worst, float((d > 0).mean()))
    assert worst < 0.002                               # (rounding in the frame's last bits: a grey level on a few pixels)
    # with a brick it reads missing: the coarse copy at the same pixels
    data["drop"] = [1]
    data["cases"] = [dict(c=[23, 20, 14], ang=[30, 60, 0], thick=1, step=1)]
    g = run(LOAD + "const x = D.cases[0], M = S.frame(...x.ang), r = S.rect(x.c, M, [V.nx, V.ny, V.nz], 512, 1);"
                   "const p = T.oblique(V, x.c, M, 1, r); return {r, full: p.full, need: p.need, data: enc(p.data)};", data)
    ref = tv.oblique_u8(tv.slice_oblique(None, "x", [23, 20, 14], [30, 60, 0], 1, 512, g["r"])).astype(float)
    a = np.frombuffer(base64.b64decode(g["data"]), np.uint8).reshape(ref.shape).astype(float)
    assert not g["full"] and g["need"] == [1] and np.corrcoef(a[ref > 0], ref[ref > 0])[0, 1] > 0.7


@needs_node
def test_which_picture_a_view_keeps():
    """A late server picture for an older oblique plane never replaces a newer picture (the browser's full
    cut of the plane wanted now); an answer for the plane wanted now replaces anything but its own full cut; with no
    picture of the wanted plane yet, an answer newer than the one shown is taken (a drag over a server-only view
    moves). planeReady: every brick a full plane reads is here."""
    got = run("const P = (key, gen, q) => ({key, gen, q});"
              "return ["
              " T.accept(P('B', 2, 3), P('A', 1), P('B', 2)),"      # late A over B's full cut: no
              " T.accept(P('B', 2, 1), P('A', 1), P('B', 2)),"      # late A over B's coarse cut: no
              " T.accept(P('A', 1, 2), P('B', 2), P('B', 2)),"      # B's answer, A shown: yes
              " T.accept(P('B', 2, 1), P('B', 2), P('B', 2)),"      # B's answer over B coarse: yes
              " T.accept(P('B', 2, 3), P('B', 2), P('B', 2)),"      # B's answer over B full: no
              " T.accept(P('B', 2, 2.5), P('B', 2), P('B', 2)),"    # B's answer over B's drag cut: no
              " T.accept(P('A', 1, 2), P('B', 2), P('C', 3)),"      # B (older than C wanted) over A: yes
              " T.accept(P('B', 2, 2), P('A', 1), P('C', 3)),"      # A over B (both older than C): no
              " T.accept(null, P('A', 1), P('C', 3)),"              # nothing shown: yes
              "];", {})
    assert got == [False, False, True, True, False, False, True, False, True]
    r = run("const V = T.volume({shape: [20, 4, 4], planes: 5, n: 4, id: 'x', coarse: {shape: [20, 4, 4], bin: 1}});"
            "T.setBrick(V, 0, new Uint8Array(80)); T.setBrick(V, 1, new Uint8Array(80));"
            "return [T.planeReady(V, 'z', 3, 1), T.planeReady(V, 'z', 9, 1), T.planeReady(V, 'z', 9, 3),"
            " T.planeReady(V, 'z', 12, 1), T.planeReady(V, 'y', 1, 1)];", {})
    assert r == [True, True, False, False, False]


@needs_node
def test_percentile_and_order():
    rng = np.random.default_rng(2)
    for n in (1, 2, 3, 7, 200, 1001):
        x = np.sort(rng.normal(size=n).astype(np.float32))
        got = run("const x = Float32Array.from(D.x); return [0.5, 99.5, 50, 5, 99.9].map(q => T.percentile(k => x[k], x.length, q));",
                  dict(x=x.tolist()))
        assert got == np.percentile(x, [0.5, 99.5, 50, 5, 99.9]).tolist(), n     # (as the server: q a list)
    o = run("const V = {nz: 100, planes: 10, n: 10}; return [T.order(V, 45, 0), T.order(V, 45, 1), T.order(V, 45, -1), T.order(V, 0, -1)];", {})
    assert o[0] == [4, 3, 5, 2, 6]
    assert o[1][0] == 4 and set(o[1]) == {2, 3, 4, 5, 6, 7, 8} and o[1].index(8) < o[1].index(2)
    assert o[2][0] == 4 and set(o[2]) == {0, 1, 2, 3, 4, 5, 6}
    assert o[3] == [0, 1, 2]


# ------------------------------------------------------------------ the endpoints
@pytest.fixture(scope="module")
def project(tmp_path_factory):
    import mrcfile

    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("tomovol")
    P = Project(str(tmp / "proj"))
    p = os.path.join(P.root, "data", "007", "Tomograms", "TS_b.mrc")
    os.makedirs(os.path.dirname(p))
    with mrcfile.new(p, overwrite=True) as m:
        m.set_data(np.random.default_rng(1).normal(size=(40, 96, 80)).astype(np.float32))
        m.voxel_size = 10.0
    return P, p


def test_bricks_and_coarse_endpoints(project, monkeypatch):
    import time

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from celeris import tomoview_api
    P, path = project
    monkeypatch.setattr(tv, "BRICK_BYTES", 96 * 80 * 6)        # 6 planes a brick: 7 bricks
    app = FastAPI()
    app.include_router(tomoview_api.router(lambda: P))
    monkeypatch.setattr(tv, "tilt_set", lambda prj, j: (None, type("S", (), {"series": [dict(name="TS_b")]})()))
    monkeypatch.setattr(tv, "tomograms", lambda prj, j: {"TS_b": dict(path=path)})
    monkeypatch.setattr(P, "job", lambda name: name)
    c = TestClient(app)
    q = dict(job="007", ts=0)
    h = c.get("/api/project/tomo/bricks", params=q)
    assert h.status_code == 200 and "app;dur=" in h.headers["server-timing"]
    H = h.json()
    assert H["shape"] == [40, 96, 80] and H["planes"] == 6 and H["n"] == 7 and H["bytes"] == 40 * 96 * 80
    assert H["coarse"]["bin"] == 1 and H["coarse"]["shape"] == [40, 96, 80]
    v = np.array(tv.view_volume(P, path)[0])                 # (a copy: Windows replaces no mapped file)
    r = c.get("/api/project/tomo/brick", params=dict(q, i=6, v=H["id"]))
    assert r.status_code == 200 and "immutable" in r.headers["cache-control"] and r.headers["etag"]
    assert np.array_equal(np.frombuffer(r.content, np.uint8).reshape(-1, 96, 80), v[36:40])     # (the last: 4 planes)
    assert "app;dur=" in r.headers["server-timing"]
    r2 = c.get("/api/project/tomo/brick", params=dict(q, i=6, v=H["id"]), headers={"If-None-Match": r.headers["etag"]})
    assert r2.status_code == 304 and r2.headers["etag"] == r.headers["etag"]
    assert c.get("/api/project/tomo/brick", params=dict(q, i=7, v=H["id"])).status_code == 400
    r = c.get("/api/project/tomo/coarse", params=dict(q, v=H["id"]), headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip" and len(r.content) == 40 * 96 * 80
    # a smaller coarse copy: binned in x, y and z - another layout, so another identity (URLs, ETags, IndexedDB keys)
    monkeypatch.setattr(tv, "COARSE_VOXELS", 40 * 96 * 80 / 8)
    h2 = c.get("/api/project/tomo/bricks", params=q).json()
    assert h2["coarse"]["bin"] == 2 and h2["coarse"]["shape"] == [20, 48, 40] and h2["id"] != H["id"] and h2["format"] == tv.BRICK_FORMAT
    assert c.get("/api/project/tomo/brick", params=dict(q, i=0, v=H["id"])).status_code == 409
    H = h2
    cz = np.frombuffer(c.get("/api/project/tomo/coarse", params=dict(q, v=H["id"])).content, np.uint8).reshape(20, 48, 40)
    ref = np.round(np.asarray(v, np.float32).reshape(20, 2, 48, 2, 40, 2).mean((1, 3, 5))).astype(np.uint8)
    assert np.array_equal(cz, ref)
    # the coarse copy is named by the view volume's identity: one file, the other layout's removed
    tvdir = os.path.join(P.root, "data", "007", "TomoView")
    coarse = sorted(f for f in os.listdir(tvdir) if f.endswith(".coarse.npy"))
    assert coarse == [os.path.basename(tv.coarse_path(tv._view_files(P, path)[2], H["id"]))] and H["id"] in coarse[0]
    assert not [f for f in os.listdir(tvdir) if ".part" in f or ".tmp" in f]
    # the tomogram made again: a new identity, the old one's bricks answer 409 with it
    time.sleep(0.02)
    os.utime(path)
    h3 = c.get("/api/project/tomo/bricks", params=q).json()
    assert h3["id"] != H["id"]
    r = c.get("/api/project/tomo/brick", params=dict(q, i=0, v=H["id"]))
    assert r.status_code == 409 and r.json()["id"] == h3["id"]
    assert c.get("/api/project/tomo/coarse", params=dict(q, v=H["id"])).status_code == 409
    assert c.get("/api/project/tomo/brick", params=dict(q, i=0, v=h3["id"])).status_code == 200
    # display pictures: WebP for looking at, PNG by default
    assert c.get("/api/project/tomo/slice.png", params=dict(q, axis="z", index=3)).headers["content-type"] == "image/png"
    w = c.get("/api/project/tomo/slice.png", params=dict(q, axis="z", index=3, fmt="webp"))
    assert w.status_code == 200 and w.headers["content-type"] in ("image/webp", "image/jpeg")
    assert c.get("/api/project/tomo/slice.png", params=dict(q, axis="z", fmt="gif")).status_code == 400


def test_view_volume_kept_for_a_file_dated_in_the_future(tmp_path, monkeypatch):
    """A tomogram whose modification time lies in the future (clock skew, another machine's disk) is newer
    than any view volume made from it; the view volume records the file's size and mtime and is kept while they hold
    (made again at every call before, so the page reopened for ever on 409s). Made / kept is counted by the calls that
    make it: a view made again within the file system's timestamp step (Linux 5.15 + ext4: 4 ms) keeps its mtime."""
    import mrcfile
    import time

    from celeris.project import Project
    P = Project(str(tmp_path / "proj"))
    p = os.path.join(P.root, "data", "003", "Tomograms", "TS_f.mrc")
    os.makedirs(os.path.dirname(p))
    with mrcfile.new(p, overwrite=True) as m:
        m.set_data(np.random.default_rng(3).normal(size=(12, 32, 24)).astype(np.float32))
        m.voxel_size = 10.0
    future = time.time() + 86400
    os.utime(p, (future, future))
    made = []
    make = tv._make_view
    monkeypatch.setattr(tv, "_make_view", lambda *a, **k: made.append(1) or make(*a, **k))
    tv.view_volume(P, p)
    npy = tv._view_files(P, p)[2]
    t0, id0 = os.stat(npy).st_mtime_ns, tv.view_id(npy)
    assert len(made) == 1
    tv.view_volume(P, p)
    assert len(made) == 1 and os.stat(npy).st_mtime_ns == t0 and tv.view_id(npy) == id0     # (not made again)
    os.utime(p, (future + 5, future + 5))                                 # (the file itself changed: made again)
    tv.view_volume(P, p)
    assert len(made) == 2


# ------------------------------------------------------------------ a running extraction: no / some ptilts rows yet
class _Table:
    def __init__(self, cols):
        self.cols = cols

    def read(self):
        return {k: np.asarray(v).copy() for k, v in self.cols.items()}


def _extraction(tmp_path, monkeypatch, ptilts, particles, status="running"):
    """A TomoExtract (2 series of 3 tilts) whose tables are ptilts / particles; a table never written reads as
    ShardedTable does: only its `movie` column, empty."""
    class Ex:
        id, name, params, path, data_path = 9, "009_tomoextract", {}, str(tmp_path / "job"), str(tmp_path / "data")
    Ex.status = status

    class S:
        series = [dict(name="TS_1"), dict(name="TS_2")]
        tilts = dict(tilt_uid=np.array([11, 12, 13, 21, 22, 23]), tilt_deg=np.array([-3.0, 0.0, 3.0, -3.0, 0.0, 3.0]))

        @staticmethod
        def rows(ts):
            return [3 * ts, 3 * ts + 1, 3 * ts + 2]

    class P:
        root = str(tmp_path)

        def table(self, job, name):
            return _Table(ptilts if name == "ptilts" else particles)

        def summary_of(self, j):
            return {}
    monkeypatch.setattr(tv, "extraction_of", lambda prj, job: Ex)
    monkeypatch.setattr(tv, "tilt_set", lambda prj, j: (None, S))
    monkeypatch.setattr(tv, "left_out", lambda prj, ex, s, ts: [""] * 3)
    monkeypatch.setattr(tv, "Project", lambda root: P())
    tv._ptilts.cache_clear()
    return P(), Ex


def test_particle_views_of_an_extraction_with_no_particles_yet(tmp_path, monkeypatch):
    """A running TomoExtract with nothing written (0 of 24 series): the Particle images view answers "no particles
    extracted for this series yet" (no KeyError 'tilt_uid'), the gallery and a particle's images refuse with a
    sentence, and the stacks are not called missing while the job runs."""
    empty = dict(movie=np.zeros(0, np.uint32))
    P, Ex = _extraction(tmp_path, monkeypatch, empty, empty)
    d = tv.extract_tilts(P, "009", 0)
    assert d["tilts"] == [] and d["note"] == tv.NO_PARTICLES + " (the job is running)" and not d["gone"]
    with pytest.raises(ValueError, match="no particles extracted"):
        tv.gallery_png(P, "009", 0, 11)
    Ex.status = "finished"
    tv._ptilts.cache_clear()
    assert tv.extract_tilts(P, "009", 0)["note"] == tv.NO_PARTICLES
    assert "not on disk" in tv.stacks_gone(Ex)


def test_particle_views_of_a_partly_written_extraction(tmp_path, monkeypatch):
    """Series 0 cut, series 1 not yet: series 0 has its tilts, series 1 the note; a particle with no tilt rows yet
    refuses with a sentence."""
    pt = dict(movie=np.array([0, 0, 0], np.uint32), uid=np.array([5, 5, 5]), tilt_uid=np.array([11, 12, 13]),
              frame=np.array([0, 1, 2]), defocus_u=np.full(3, 2e4, np.float32), defocus_v=np.full(3, 2e4, np.float32),
              depth_a=np.zeros(3, np.float32), pre_exposure=np.array([3.0, 0.0, 6.0], np.float32))
    pa = dict(movie=np.array([0, 1], np.uint32), uid=np.array([5, 6]), number=np.array([0, 0]), first=np.array([0, 0]))
    P, Ex = _extraction(tmp_path, monkeypatch, pt, pa)
    d0 = tv.extract_tilts(P, "009", 0)
    assert [t["particles"] for t in d0["tilts"]] == [1, 1, 1] and d0["note"] is None
    d1 = tv.extract_tilts(P, "009", 1)
    assert d1["tilts"] == [] and d1["note"].startswith(tv.NO_PARTICLES)
    with pytest.raises(ValueError, match="no particles extracted"):
        tv.gallery_png(P, "009", 1, 21)
    os.makedirs(os.path.join(Ex.data_path, "Stacks"))
    with pytest.raises(ValueError, match="no tilt images of particle 6"):
        tv.particle_png(P, "009", 6)


def test_a_missing_column_is_not_shown_as_its_bare_name(monkeypatch, project, caplog):
    """The page shows an endpoint's error as is: a KeyError of a table column reads as a sentence, not "'tilt_uid'";
    "still writing it" only while the job runs; a finished job's KeyError is a bug, its traceback in the log."""
    import logging

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from celeris import tomoview_api
    P, _ = project
    app = FastAPI()
    app.include_router(tomoview_api.router(lambda: P))
    job = type("J", (), {"name": "007_tomoextract", "status": "running"})()
    monkeypatch.setattr(P, "job", lambda name: job)
    monkeypatch.setattr(tv, "extract_tilts", lambda prj, j, ts: (_ for _ in ()).throw(KeyError("tilt_uid")))
    c = TestClient(app)
    with caplog.at_level(logging.ERROR, logger="celeris.tomoview"):
        r = c.get("/api/project/tomo/extract", params=dict(job="007", ts=0))
        assert r.status_code == 400 and r.json()["detail"] != "'tilt_uid'" and "still writing it" in r.json()["detail"]
        assert not caplog.records
        job.status = "finished"
        r = c.get("/api/project/tomo/extract", params=dict(job="007", ts=0))
    d = r.json()["detail"]
    assert r.status_code == 400 and "tilt_uid" in d and "still writing" not in d and "log" in d
    assert caplog.records and caplog.records[0].exc_info and "007_tomoextract" in caplog.records[0].getMessage()


def test_a_rows_stack_not_there_is_a_sentence(tmp_path, monkeypatch):
    """TomoExtract writes the tables after every stack file of its pass is closed (under the exclusive
    tables lock, which the readers share), so a row names a written stack - unless that file went later (an old
    generation removed, data cleared): gallery_png / particle_png then answer a sentence, not the raw path."""
    pt = dict(movie=np.array([0, 0], np.uint32), uid=np.array([5, 5]), tilt_uid=np.array([11, 12]), frame=np.array([0, 1]),
              defocus_u=np.full(2, 2e4, np.float32), defocus_v=np.full(2, 2e4, np.float32), depth_a=np.zeros(2, np.float32),
              pre_exposure=np.zeros(2, np.float32))
    pa = dict(movie=np.array([0], np.uint32), uid=np.array([5]), number=np.array([0]), first=np.array([0]), gen=np.array([3]))
    P, Ex = _extraction(tmp_path, monkeypatch, pt, pa)
    os.makedirs(os.path.join(Ex.data_path, "Stacks"))                  # (the folder, not this series' file)
    for fn in (lambda: tv.particle_png(P, "009", 5), lambda: tv.gallery_png(P, "009", 0, 11)):
        with pytest.raises(ValueError) as e:
            fn()
        assert "particle images of TS_1 are not written yet (the job is running)" in str(e.value)
        assert Ex.data_path not in str(e.value)
    Ex.status = "finished"
    with pytest.raises(ValueError, match="not on disk"):
        tv.particle_png(P, "009", 5)


def test_extraction_writes_tables_after_its_stacks():
    """The write order the readers rely on, in tomo_extract.run: the tables are written under the
    exclusive tables lock after map_devices (every series' stacks cut, written and closed)."""
    import inspect

    from celeris import tomo_extract as te
    src = inspect.getsource(te)
    i_cut = src.index("map_devices(devs, [t for t, _ in items if t not in kept]")
    i_lock = src.index('with job_lock(job, "tables", exclusive=True)')
    i_write = src.index("project.table(job, name).write(data, movie)")
    assert i_cut < i_lock < i_write
    one = inspect.getsource(te._extract_one)                    # (a series' file closed in the cutting, no table write)
    assert "series_stack.close()" in one and ".write(data" not in one and ".append(m" not in one


def test_orphaned_temporary_files_are_removed(tmp_path):
    """A writer killed while writing leaves *.tmp<pid>_<tid> / *.part<pid>_<tid>; those older
    than a day whose pid runs no process here go; younger ones, those of a live pid (this test's own, however old) and
    the view files stay."""
    import subprocess
    import sys
    import time
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    dead, me = p.pid, os.getpid()                      # (a pid that ran and ended: no process now)
    names = ["a.u8.npy", "a.u8.json", f"a.u8.npy.part{dead}_456", f"a.u8.json.tmp{dead}_456", f"a.x.coarse.npy.tmp{dead}_8.npy",
             f"c.u8.npy.part{me}_1", f"b.u8.npy.part{dead}_88"]
    for nm in names:
        (tmp_path / nm).write_bytes(b"x")
    old = time.time() - 2 * 86400
    for nm in names[:6]:
        os.utime(tmp_path / nm, (old, old))
    os.utime(tmp_path / names[6], (time.time() - 2 * 3600,) * 2)       # (two hours: younger than a day)
    assert tv.sweep_orphans(str(tmp_path)) == 3
    assert sorted(os.listdir(tmp_path)) == sorted(["a.u8.json", "a.u8.npy", f"b.u8.npy.part{dead}_88", f"c.u8.npy.part{me}_1"])


def test_sweep_uses_the_projects_process_check(tmp_path, monkeypatch):
    """Re-review: the orphan sweep asks project.is_process_alive (OpenProcess on Windows; os.kill(pid, 0) there would
    send a console Ctrl+C) and keeps a file when the check itself fails."""
    import time

    from celeris import project as pj
    asked = []
    monkeypatch.setattr(pj, "is_process_alive", lambda pid: asked.append(pid) or pid == 11)
    monkeypatch.setattr(tv.os, "kill", lambda *a: pytest.fail("os.kill called"))
    for nm in ("a.part11_1", "a.part12_1", "a.part13_1"):
        (tmp_path / nm).write_bytes(b"x")
        os.utime(tmp_path / nm, (time.time() - 2 * 86400,) * 2)
    assert tv.sweep_orphans(str(tmp_path)) == 2 and sorted(asked) == [11, 12, 13]
    assert os.listdir(tmp_path) == ["a.part11_1"]
    monkeypatch.setattr(pj, "is_process_alive", lambda pid: (_ for _ in ()).throw(OSError("no")))
    assert tv.sweep_orphans(str(tmp_path)) == 0


def test_a_stack_removed_while_read_and_a_busy_writer(tmp_path, monkeypatch):
    """Re-review: a stack file removed between the check and the read (drop_old_generations) is the same sentence; a
    reader finding the tables locked by the writer answers "try again in a moment" after ~0.25 s instead of waiting."""
    import time

    from celeris import flocks as fcntl
    from celeris import tomo_extract as te
    pt = dict(movie=np.array([0], np.uint32), uid=np.array([5]), tilt_uid=np.array([11]), frame=np.array([0]),
              defocus_u=np.full(1, 2e4, np.float32), defocus_v=np.full(1, 2e4, np.float32), depth_a=np.zeros(1, np.float32),
              pre_exposure=np.zeros(1, np.float32))
    pa = dict(movie=np.array([0], np.uint32), uid=np.array([5]), number=np.array([0]), first=np.array([0]))
    P, Ex = _extraction(tmp_path, monkeypatch, pt, pa, status="finished")
    os.makedirs(os.path.join(Ex.data_path, "Stacks"))
    monkeypatch.setattr(tv, "_stack_file", lambda ex, layout, name, number, gen: os.path.join(ex.data_path, "gone.mrcs"))
    with pytest.raises(ValueError, match="particle images of TS_1 are not on disk"):
        tv.particle_png(P, "009", 5)
    fd = te._lock_fd(Ex, "tables")                     # (the writer's exclusive lock, from another descriptor)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="try again in a moment"):
            tv.particle_png(P, "009", 5)
        assert time.perf_counter() - t0 < 2.0
    finally:
        os.close(fd)
