# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The angular distribution shared by every job (celeris/angdist.py, web/angdist.js): bins of equal solid angle
(uniform directions give a flat density), a preferred view shows at its place, the figures of the 3D jobs and of
template matching draw through it and keep their counts in plot.json, the export gives a PNG of the size asked for, an
SVG and a PDF in the colour map chosen, the route checks what it is sent, and the page's numbers and colours are the
module's."""
import io
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from celeris import angdist, figjson, plots3d
from celeris.plotstyle import _TOKENS

WEB = os.path.join(os.path.dirname(figjson.__file__), "web")


def _uniform(n, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.rad2deg(np.arctan2(v[:, 1], v[:, 0])), np.rad2deg(np.arccos(v[:, 2]))


def _around(n, rot0, tilt0, kappa=200.0, seed=1):
    v = np.random.default_rng(seed).normal(size=(n, 3)) / np.sqrt(kappa) + angdist.directions(rot0, tilt0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.rad2deg(np.arctan2(v[:, 1], v[:, 0])), np.rad2deg(np.arccos(v[:, 2]))


def test_bins_hold_equal_solid_angle():
    """Uniform random directions: every bin expects the same count (chi-square against one flat expectation, at the
    saved bins and at every coarser size), the poles' rows included; a grid of equal tilt steps fails the same test."""
    rot, tilt = _uniform(400000)
    H, le, ze = angdist.histogram(rot, tilt)
    assert H.shape == (72, 36) and H.sum() == 400000 and np.allclose(np.diff(ze), 2 / 36) and np.allclose(np.diff(le), 5)
    for f in (1, 2, 3, 4, 6):
        R = angdist.rebin(H, f)
        e = R.sum() / R.size
        chi2, dof = float(((R - e) ** 2 / e).sum()), R.size - 1
        assert abs(chi2 - dof) < 5 * np.sqrt(2 * dof), (f, chi2, dof)          # (5 sd of a chi-square)
        rows = R.sum(0) / (R.sum() / R.shape[1])                              # the rows of bins: the poles as the equator
        assert np.abs(rows - 1).max() < 0.03 * f ** 0 + 5 / np.sqrt(e * R.shape[0]), (f, rows)
        d = angdist.density(R)
        assert abs(d.mean() - 1) < 1e-9
        assert np.isclose(angdist.density(R, "sr").sum() * 4 * np.pi / R.size, 400000)       # integrates to N
    G = np.histogram2d(rot, tilt, bins=[np.linspace(-180, 180, 73), np.linspace(0, 180, 37)])[0]    # equal angles
    e = G.sum() / G.size
    assert ((G - e) ** 2 / e).sum() > 20 * G.size                              # ... are far from flat (small at the poles)


def test_a_preferred_view_at_its_place():
    """Particles around rot 60, tilt 35 on a uniform background: the busiest bin is there, many times uniform; the
    values of the fixed scale stop at 8x, the full one reaches the bin; a bin with no particle is none, not few."""
    r0, t0 = _uniform(20000)
    r1, t1 = _around(20000, 60, 35)
    H, _, _ = angdist.histogram(np.concatenate([r0, r1]), np.concatenate([t0, t1]))
    rot, tilt, x = angdist.busiest(H)
    assert abs(rot - 60) < 8 and abs(tilt - 35) < 8 and x > 20, (rot, tilt, x)
    i, j = np.unravel_index(np.argmax(H), H.shape)
    assert -180 + 5 * i <= 62.5 <= -180 + 5 * (i + 2) and abs(np.rad2deg(np.arccos(-1 + (j + 0.5) / 18)) - 35) < 8
    sc, full = angdist.scale_of([H]), angdist.scale_of([H], full=True)
    assert (sc["vmin"], sc["vmax"]) == (-3, 3) and full["vmax"] == int(np.ceil(np.log2(x))) > 3
    assert np.nanmax(angdist.values(H, sc=sc)) == 3 and np.isclose(np.nanmax(angdist.values(H, sc=full)), np.log2(x))
    P, _, _ = angdist.histogram(r1[:300], t1[:300])
    v = angdist.values(P)
    assert np.isnan(v[P == 0]).all() and np.isfinite(v[P > 0]).all()
    with pytest.raises(ValueError, match="bin size"):
        angdist.bin_factor(H.shape, 25)


def test_figures_draw_through_it_and_keep_their_counts(tmp_path, monkeypatch):
    """views.png, views_classes.png and template matching's summary: each map is angdist.sky_axes (no dots), and
    plot.json "angdist" holds the counts per bin - the same numbers views.json has."""
    from celeris import diagnostics as dg
    from celeris import tm2d
    calls = []
    real = angdist.sky_axes
    monkeypatch.setattr(angdist, "sky_axes", lambda *a, **k: (calls.append(k.get("label")), real(*a, **k))[1])
    rot, tilt = _around(3000, -100, 120, 30.0)
    plots3d.views_figure(str(tmp_path / "views.png"), rot, tilt, "job", {"scf": 0.5}, sym="D2")
    a = json.load(open(tmp_path / "views.plot.json", encoding="utf-8"))["angdist"]
    assert a["whole"] and a["sym"] == "D2" and len(a["panels"]) == 1 and a["panels"][0]["n"] == 3000
    assert a["panels"][0]["counts"] == dg.angular_histogram(rot, tilt)["counts"]
    plots3d.views_grid_figure(str(tmp_path / "grid.png"), [("class 1", rot, tilt, {}), ("class 2", rot[:500], tilt[:500], {})],
                              "job")
    g = json.load(open(tmp_path / "grid.plot.json", encoding="utf-8"))["angdist"]
    assert g["whole"] and [p["label"] for p in g["panels"]] == ["class 1", "class 2"] and g["panels"][1]["n"] == 500
    z = np.random.default_rng(0).normal(7, 1.5, 4000)
    kept = z > 7.4
    n = int(kept.sum())
    tm2d.summary_figure(str(tmp_path / "tm.png"), z, kept, None, 7.4, np.zeros(n), rot[:n], tilt[:n], "fast", "C2")
    spec = json.load(open(tmp_path / "tm.plot.json", encoding="utf-8"))
    t = spec["angdist"]
    assert not t["whole"] and t["sym"] == "C2" and t["panels"][0]["n"] == n
    assert np.array_equal(np.asarray(t["panels"][0]["counts"]), angdist.histogram(rot[:n], tilt[:n])[0])
    assert not any(p.get("scatter") for p in spec["panels"])                 # (the orientations were dots)
    assert calls == ["job", "class 1", "class 2", "kept picks"]
    # an older views.json (counts only) draws again, and reads as one panel
    dg.write_views(str(tmp_path / "views.json"), rot, tilt, {})
    assert np.asarray(angdist.from_plot_json(str(tmp_path / "views.json"))["panels"][0]["counts"]).sum() == 3000


def _png(data):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def test_export_formats_size_and_colour_map(tmp_path):
    """PNG: the width asked for at the dpi asked for, white page; the colour map chosen colours the map (a uniform
    distribution is the middle of the scale: that colour of the map chosen); SVG and PDF are what they say; the dark
    page is dark; the command line writes the same from a plot.json."""
    import matplotlib
    H = np.full((72, 36), 40)
    panels = [dict(label="", counts=H.tolist())]
    for cmap in ("viridis", "magma", "cividis", "turbo"):
        im = _png(angdist.render(panels, "png", dpi=300, width_mm=120, cmap=cmap, caption=False))
        assert abs(im.shape[1] - 120 / 25.4 * 300) <= 1, im.shape
        assert (im[2, 2] == 255).all()                                        # a white page
        want = np.asarray(matplotlib.colormaps[cmap](0.5)[:3]) * 255
        px = im[im.shape[0] // 2 - im.shape[0] // 6, int(0.4 * im.shape[1])]   # inside the map, off its labels
        assert np.abs(px.astype(float) - want).max() <= 3, (cmap, px, want)
    assert abs(_png(angdist.render(panels, "png", dpi=600, width_mm=85)).shape[1] - 85 / 25.4 * 600) <= 1
    dark = _png(angdist.render(panels, "png", dpi=100, theme="dark"))
    assert dark[2, 2].tolist() == [int(_TOKENS["dark"]["surface"][i:i + 2], 16) for i in (1, 3, 5)]
    svg = angdist.render(panels, "svg", cmap="inferno", title="J001")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg") and float(root.attrib["width"].rstrip("pt")) == pytest.approx(180 / 25.4 * 72, abs=0.5)
    assert b"<image" in svg and b"<path" in svg                               # the bins a picture, axes and text paths
    pdf = angdist.render(panels, "pdf", scale="linear", quantity="sr", bin_deg=15)
    assert pdf[:5] == b"%PDF-" and b"%%EOF" in pdf[-64:]
    grid = angdist.render([dict(label=f"class {k}", counts=H.tolist()) for k in range(1, 6)], "png", dpi=100)
    assert abs(_png(grid).shape[1] - 180 / 25.4 * 100) <= 1
    js = tmp_path / "views.plot.json"
    js.write_text(json.dumps(dict(angdist=dict(sym="C1", whole=True, panels=panels))), encoding="utf-8")
    angdist.main([str(js), "-o", str(tmp_path / "v.pdf"), "--cmap", "greys", "--bin-deg", "10"])
    assert (tmp_path / "v.pdf").read_bytes()[:5] == b"%PDF-"


def test_requests_are_checked():
    H = np.ones((72, 36)).tolist()
    ok = angdist.clean(dict(panels=[dict(label="a", counts=H)]))
    assert ok["cmap"] == "celeris" and ok["fmt"] == "png" and ok["dpi"] == 300 and ok["theme"] == "light" and ok["bin_deg"] == 5
    bad = [dict(), dict(panels=[]), dict(panels=[dict(counts=[[1, 2], [3]])]), dict(panels=[dict(counts=[[1, 2, 3]])]),
           dict(panels=[dict(counts=[[-1], [1]])]), dict(panels=[dict(counts=H)], cmap="jet"),
           dict(panels=[dict(counts=H)], format="exe"), dict(panels=[dict(counts=H)], dpi=99999),
           dict(panels=[dict(counts=H)], dpi="nan"), dict(panels=[dict(counts=H)], width_mm=5),
           dict(panels=[dict(counts=H)], bin_deg=7), dict(panels=[dict(counts=H)], dpi=1200, width_mm=400),
           dict(panels=[dict(counts=H)], scale="sqrt"), dict(panels=[dict(counts=H)], theme="pink"),
           dict(panels=[dict(counts=H)] * 25), dict(panels=[dict(counts=H), dict(counts=np.ones((36, 18)).tolist())]),
           dict(panels=[dict(counts=np.ones((720, 360)).tolist())]), dict(panels="x"), dict(panels=[dict(counts="x")])]
    for b in bad:
        with pytest.raises(ValueError):
            angdist.clean(b)


def test_route_draws_what_the_page_sends(tmp_path, monkeypatch):
    """POST /api/project/angdist/image: the file in the format, size and colour map asked for; a bad request is a 400
    with its reason; the route is in the access table as a read."""
    pytest.importorskip("httpx")
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from fastapi.testclient import TestClient
    from celeris import access, webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    assert ("POST", "/api/project/angdist/image") in access.ROUTES
    H = np.full((72, 36), 3).tolist()
    r = c.post("/api/project/angdist/image", json=dict(panels=[dict(label="x", counts=H)], format="png", dpi=150,
                                                       width_mm=85, cmap="viridis"))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png", r.text[:300]
    assert abs(_png(r.content).shape[1] - 85 / 25.4 * 150) <= 1 and "attachment" in r.headers["content-disposition"]
    r = c.post("/api/project/angdist/image", json=dict(panels=[dict(counts=H)], format="svg", cmap="magma"))
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml") and b"<svg" in r.content[:600]
    r = c.post("/api/project/angdist/image", json=dict(panels=[dict(counts=H)], format="pdf"))
    assert r.status_code == 200 and r.content[:5] == b"%PDF-"
    r = c.post("/api/project/angdist/image", json=dict(panels=[dict(counts=H)], cmap="jet"))
    assert r.status_code == 400 and "colour map" not in r.text and "cmap" in r.text
    assert c.post("/api/project/angdist/image", json=dict(panels=[dict(counts=H)], dpi=5000)).status_code == 400


NODE = """
const A = require(process.argv[1]);
const H = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = {};
for (const [scale, quantity, full] of [['log', 'uniform', false], ['log', 'uniform', true], ['linear', 'uniform', false], ['log', 'sr', false], ['linear', 'sr', false]]) {
  for (const f of [1, 3]) {
    const R = A.rebin(H, f), sc = A.scaleOf([R], scale, quantity, full);
    out[[scale, quantity, full, f].join()] = {sc, v: A.values(R, scale, quantity, sc)};
  }
}
out.stops = {};
for (const c of A.COLORMAPS) for (const th of ['dark', 'light']) out.stops[c + th] = [0, 0.1, 0.37, 0.5, 0.83, 1].map(t => [A.colourAt(c, t, th, 'log', 'uniform'), A.colourAt(c, t, th, 'linear', 'uniform')]);
out.bins = [[0, 0], [0.5, 0.3], [-0.2, -0.8], [0.9, 0.9]].map(([u, v]) => A.binAt(u, v, 72, 36));
out.defaults = A.DEFAULTS;
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_page_numbers_and_colours_are_the_modules():
    """web/angdist.js run with node: its rebin / density / scale / values are angdist.py's on the same counts, its
    colour maps matplotlib's (and the themes' own stops plotstyle's), and the place
    under the pointer is the bin the Mollweide projection puts there."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    r0, t0 = _uniform(5000)
    r1, t1 = _around(5000, 60, 35)
    H, _, _ = angdist.histogram(np.concatenate([r0, r1]), np.concatenate([t0, t1]))
    H[5:9, 3:6] = 0
    p = subprocess.run(["node", "-e", NODE, os.path.join(WEB, "angdist.js")], input=json.dumps(H.astype(int).tolist()),
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout)
    for scale, quantity, full in (("log", "uniform", False), ("log", "uniform", True), ("linear", "uniform", False),
                                  ("log", "sr", False), ("linear", "sr", False)):
        for f in (1, 3):
            R = angdist.rebin(H, f)
            sc = angdist.scale_of([R], scale, quantity, full)
            got = out[f"{scale},{quantity},{str(full).lower()},{f}"]
            for k in ("vmin", "vmax", "log", "label", "ticklabels"):
                assert got["sc"][k] == pytest.approx(sc[k]) if k in ("vmin", "vmax") else got["sc"][k] == sc[k], (k, got["sc"], sc)
            assert got["sc"]["ticks"] == pytest.approx(sc["ticks"])
            v = np.array([[np.nan if x is None else x for x in row] for row in got["v"]], float)
            assert np.allclose(v, angdist.values(R, scale, quantity, sc), equal_nan=True, rtol=1e-9, atol=1e-9)
    for c in angdist.COLORMAPS:
        for th in ("dark", "light"):
            for k, t in enumerate((0, 0.1, 0.37, 0.5, 0.83, 1)):
                for which, (scale) in enumerate(("log", "linear")):
                    if c == "celeris":
                        cm = LinearSegmentedColormap.from_list("x", _TOKENS[th]["views" if scale == "log" else "ramp"])
                    elif c == "greys":
                        cm = matplotlib.colormaps["Greys" if th == "light" else "Greys_r"]
                    else:
                        cm = matplotlib.colormaps[c]
                    want = np.asarray(cm(float(t))[:3]) * 255
                    assert np.abs(np.asarray(out["stops"][c + th][k][which]) - want).max() <= 4, (c, th, t, scale)
    # the bin under a place of the map: the direction the Mollweide projection draws there
    for (u, v), got in zip([(0, 0), (0.5, 0.3), (-0.2, -0.8), (0.9, 0.9)], out["bins"]):
        th = np.arcsin(v)
        if abs(u) > np.cos(th):
            assert got is None
            continue
        lon, z = np.pi * u / np.cos(th), (2 * th + np.sin(2 * th)) / np.pi
        assert got == [int((lon + np.pi) / (2 * np.pi) * 72), int((z + 1) / 2 * 36)]
    assert out["defaults"]["cmap"] == "celeris" and out["defaults"]["theme"] == "light" and out["defaults"]["dpi"] == 600
    js = open(os.path.join(WEB, "angdist.js"), encoding="utf-8").read()
    assert re.search(r"localStorage\.setItem\(KEY", js) and "'celeris-angdist'" in js      # the choice is kept
    assert set(re.findall(r"const COLORMAPS = \[(.*?)\]", js)[0].replace("'", "").split(", ")) == set(angdist.COLORMAPS)
    html = open(os.path.join(WEB, "project.html"), encoding="utf-8").read()
    assert "/web/angdist.js" in html
