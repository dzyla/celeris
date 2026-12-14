# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Tomogram view's oblique slicer: the plane's arithmetic in web/tomoslice.js (run with node) against
tomoview.oblique_frame / oblique_rect, and tomoview.slice_oblique on a small view volume - the three presets give the
orthogonal views' pictures voxel for voxel, a slab is the mean of its planes, a plane across or along a line through the
volume shows it as a dot or as a straight line, the endpoint's pictures have the size the page asked for (CPU, quick)."""
import io
import json
import math
import os
import shutil
import subprocess

import mrcfile
import numpy as np
import pytest
from PIL import Image

from celeris import tomoview as tv
from celeris.project import Project

JS = os.path.join(os.path.dirname(tv.__file__), "web", "tomoslice.js")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = tomoslice, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_frame_and_angles_match_python():
    rng = np.random.default_rng(0)
    ang = np.c_[rng.uniform(-180, 180, 60), rng.uniform(0, 180, 60), rng.uniform(-180, 180, 60)]
    ang[:4, 1] = [0, 180, 0, 180]                             # the poles: rot and psi share one turn
    got = run("return D.map(a => { const M = G.frame(...a), A = G.angles(M), M2 = G.frame(A.rot, A.tilt, A.psi);"
              " return [M.u, M.v, M.n, M2.u, M2.v, M2.n]; });", ang.tolist())
    for a, (u, v, n, u2, v2, n2) in zip(ang, got):
        M = tv.oblique_frame(*a)
        assert np.allclose(M, np.c_[u, v, n], atol=1e-12)
        assert np.allclose(np.cross(u, v), n, atol=1e-12)     # right-handed: n = u x v
        assert np.allclose(np.c_[u2, v2, n2], M, atol=1e-9)   # angles(frame(a)) gives the same frame back
    # the presets are the orthogonal views' pictures: columns along u, rows along v
    pre = run("return Object.fromEntries(Object.entries(G.PRESETS).map(([k, a]) => [k, G.frame(...a)]));")
    want = dict(xy=([1, 0, 0], [0, 1, 0]), xz=([1, 0, 0], [0, 0, 1]), yz=([0, 0, 1], [0, 1, 0]))
    for k, (u, v) in want.items():
        assert np.allclose(pre[k]["u"], u, atol=1e-12) and np.allclose(pre[k]["v"], v, atol=1e-12), k


@needs_node
def test_rect_and_lining_up_match_python():
    rng = np.random.default_rng(1)
    dims = [128, 112, 40]
    cases = [dict(c=rng.uniform(0, 1, 3) * (np.array(dims) - 1), a=[rng.uniform(-180, 180), rng.uniform(0, 180),
                                                                       rng.uniform(-180, 180)],
                  size=int(rng.choice([64, 256, 1024])), step=float(rng.choice([0, 1, 2]))) for _ in range(40)]
    cases = [dict(c=x["c"].tolist(), a=x["a"], size=x["size"], step=x["step"]) for x in cases]
    cases.append(dict(c=[63.5, 55.5, 300.0], a=[0, 0, 0], size=1024, step=0))           # misses the box
    got = run("return D.cases.map(x => G.rect(x.c, G.frame(...x.a), D.dims, x.size, x.step));", dict(cases=cases, dims=dims))
    for x, r in zip(cases, got):
        want = tv.oblique_rect(x["c"], tv.oblique_frame(*x["a"]), dims[::-1], x["size"], x["step"])
        if want is None:
            assert r is None
            continue
        assert (r["w"], r["h"]) == (want["w"], want["h"]) and max(r["w"], r["h"]) <= x["size"]
        assert np.allclose([r["a0"], r["b0"], r["step"]], [want["a0"], want["b0"], want["step"]], atol=2e-3)
    # an XY plane through voxel centres samples the voxels themselves
    xy = run("return G.rect([63.5, 55.5, 20], G.frame(0, 0, 0), [128, 112, 40], 1024, 1);")
    assert xy == dict(a0=-63.5, b0=-55.5, step=1, w=128, h=112)
    # across: the normal is the axis; along: the axis lies in the plane, up in the picture; both right-handed
    ax = (np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])).tolist()
    out = run("const M = G.frame(20, 30, 40), a = G.across(D, M), b = G.along(D, M);"
              " return [a, b, G.angles(a), G.angles(b)];", ax)
    a, b, aa, ba = out
    assert np.allclose(a["n"], ax) and np.allclose(np.cross(a["u"], a["v"]), a["n"])
    assert np.allclose(b["v"], -np.array(ax)) and abs(np.dot(b["n"], ax)) < 1e-12 and np.allclose(np.cross(b["u"], b["v"]), b["n"])
    assert np.allclose(tv.oblique_frame(aa["rot"], aa["tilt"], aa["psi"])[:, 2], ax, atol=1e-9)


@pytest.fixture(scope="module")
def vol(tmp_path_factory):
    """A small tomogram (z, y, x) of noise with a bright line through it; its view volume is the file itself (bin 1)."""
    tmp = tmp_path_factory.mktemp("tomoslice")
    P = Project(str(tmp / "proj"))
    rng = np.random.default_rng(2)
    nz, ny, nx = 40, 96, 112
    a = rng.normal(0, 1, (nz, ny, nx)).astype(np.float32)
    c = np.array([55.0, 47.0, 19.0])                           # x, y, z
    d = np.array([0.6, 0.3, 0.5]) / np.linalg.norm([0.6, 0.3, 0.5])
    zz, yy, xx = np.mgrid[:nz, :ny, :nx]
    X = np.stack([xx, yy, zz], -1) - c
    r = np.linalg.norm(X - (X @ d)[..., None] * d, axis=-1)
    a += 8 * np.exp(-r ** 2 / 2)                               # the line, ~2 voxels wide
    path = os.path.join(P.root, "data", "001", "tomo.mrc")
    os.makedirs(os.path.dirname(path))
    with mrcfile.new(path) as m:
        m.set_data(a)
        m.voxel_size = 10.0
    v, head = tv.view_volume(P, path)
    assert head["bin"] == 1 and v.shape == (nz, ny, nx)
    return P, path, np.asarray(v, np.float32), c, d


def test_presets_are_the_orthogonal_slices(vol):
    P, path, v, _, _ = vol
    nz, ny, nx = v.shape
    cen = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2]
    for (ang, cc), want in [(([0, 0, 0], [cen[0], cen[1], 17]), v[17]),                   # XY: rows y, columns x
                            (([-90, 90, 90], [cen[0], 30, cen[2]]), v[:, 30, :]),         # XZ: rows z, columns x
                            (([180, 90, 180], [41, cen[1], cen[2]]), v[:, :, 41].T)]:     # YZ: rows y, columns z
        M = tv.oblique_frame(*ang)
        got = tv.slice_oblique(P, path, cc, ang, rect=tv.oblique_rect(cc, M, v.shape, 1024, 1))
        assert got.shape == want.shape and np.allclose(got, want, atol=1e-3), ang
    # a slab: the mean of its planes (thick 3 at z 17: planes 16, 17, 18)
    got = tv.slice_oblique(P, path, [cen[0], cen[1], 17], [0, 0, 0], thick=3,
                           rect=tv.oblique_rect([cen[0], cen[1], 17], tv.oblique_frame(0, 0, 0), v.shape, 1024, 1))
    assert np.allclose(got, v[16:19].mean(0), atol=1e-3)
    # the default picture: the whole plane at <= size px; outside the volume NaN
    got = tv.slice_oblique(P, path, cen, [30, 50, 0], size=64)
    assert max(got.shape) <= 64 and np.isfinite(got).any() and not np.isfinite(got).all()
    with pytest.raises(ValueError):
        tv.slice_oblique(P, path, [cen[0], cen[1], 500.0], [0, 0, 0])                     # misses the volume


def test_across_and_along_a_line(vol):
    """The plane across the line shows it as one bright spot at the centre; the plane along it (the line up in the
    picture) as a bright vertical stripe through the centre, the rest noise."""
    P, path, v, c, d = vol
    # the frames as the page makes them (web/tomoslice.js across / along), here from the Python formulas
    n = d
    u = np.cross([0, 1, 0], n); u /= np.linalg.norm(u)
    M_across = np.c_[u, np.cross(n, u), n]
    vv = -d
    nn = np.cross(vv, [1, 0, 0]); nn /= np.linalg.norm(nn)
    M_along = np.c_[np.cross(vv, nn), vv, nn]

    def angles(M):
        tilt = math.degrees(math.acos(np.clip(M[2, 2], -1, 1)))
        return [math.degrees(math.atan2(M[1, 2], M[0, 2])), tilt, math.degrees(math.atan2(M[2, 1], -M[2, 0]))]

    for M, kind in ((M_across, "across"), (M_along, "along")):
        ang = angles(M)
        assert np.allclose(tv.oblique_frame(*ang), M, atol=1e-9)
        r = tv.oblique_rect(c, M, v.shape, 1024, 1)
        img = tv.slice_oblique(P, path, c, ang, rect=r)
        i0, j0 = round(-r["a0"]), round(-r["b0"])                                   # the centre's pixel
        bg, sd = np.nanmedian(img), np.nanstd(img[np.abs(img - np.nanmedian(img)) < 60])   # 8-bit noise about its median
        if kind == "across":
            assert img[j0, i0] > bg + 4 * sd
            assert np.unravel_index(np.nanargmax(img), img.shape) in [(j0 + dj, i0 + di) for dj in (-1, 0, 1) for di in (-1, 0, 1)]
        else:
            col = img[:, i0]
            rows = np.isfinite(col)
            assert rows.sum() > 20 and np.median(col[rows]) > bg + 4 * sd                 # the line along the column
            beside = img[:, i0 + 6][np.isfinite(img[:, i0 + 6])]
            assert abs(np.median(beside) - bg) < sd                                        # beside it: noise


def test_endpoint(vol, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris import tomoview_api
    P, path, v, c, _ = vol
    monkeypatch.setattr(tv, "tilt_set", lambda prj, j: (None, type("S", (), {"series": [dict(name="TS")]})()))
    monkeypatch.setattr(tv, "tomograms", lambda prj, j: {"TS": dict(path=path)})
    monkeypatch.setattr(P, "job", lambda name: type("J", (), {"name": name})())
    app = FastAPI()
    app.include_router(tomoview_api.router(lambda: P))
    cl = TestClient(app)
    base = dict(job="001", ts=0, cx=c[0], cy=c[1], cz=c[2], rot=10, tilt=60, psi=0)
    r = cl.get("/api/project/tomo/oblique.png", params=dict(base, a0=-20, b0=-15, step=1.5, w=33, h=21, thick=3))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert np.asarray(Image.open(io.BytesIO(r.content))).shape == (21, 33)
    r = cl.get("/api/project/tomo/oblique.png", params=dict(base, size=50))
    assert r.status_code == 200 and max(np.asarray(Image.open(io.BytesIO(r.content))).shape) <= 50
    assert cl.get("/api/project/tomo/oblique.png", params=dict(base, a0=0, b0=0, step=1, w=5000, h=10)).status_code == 400
    assert cl.get("/api/project/tomo/oblique.png", params=dict(base, cz=900, tilt=0)).status_code == 400
