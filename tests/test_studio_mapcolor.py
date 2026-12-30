# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's map tools (studio-maps; celeris/studio_maps.py, web/studiomaps.js, docs/studio.md "Maps"):

    - the new map keys (colourings, centre / axis, the zone's atoms, blur, segment) round-trip and bad ones are refused;
    - the page's geometric fields (radial, cylindrical, height) hold the distance at each texel's centre in A, and their
      automatic range is over the drawn surface; the potential's bytes and the regions' colours as the shaders read them;
    - the volume forms of the command line (color radial / cylindrical / height / zone / electrostatic, palette, blur,
      reverse) set the map object as the panel does, and refuse what they cannot do;
    - the live preview equals the payload's own filtering of the shown grid (B, Gaussian, smoothing);
    - segmentation of three blobs: three regions, joined to two across the highest saddle; a region as a mask on the
      map's own grid; dust gets no number;
    - arithmetic: subtract with the scale that leaves the least, a map on another grid resampled in A, a zone copy;
    - the Coulombic field at a map's surface: positive near a Lys, negative near an Asp;
    - the routes answer (binary headers, gzip) and write only into studio/maps/ and studio/masks/;
    - in a browser (playwright, SwiftShader): a map coloured radially with its key, regions drawn and hidden, the blur
      slider previews live and lands one undo step.
"""
import json
import math
import os
import shutil
import struct
import subprocess

import numpy as np
import pytest

from celeris import studio_maps as sm
from celeris import viewspec

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def node(js: str) -> dict:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, cwd=os.path.abspath(WEB), timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def _blobs(n=48, apix=2.0, centres=((14, 24, 24), (24, 24, 24), (34, 24, 24)), sigma=2.2, heights=(1.0, 0.8, 1.0)):
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32)
    v = np.zeros((n, n, n), np.float32)
    for (cz, cy, cx), h in zip(centres, heights):
        v += h * np.exp(-((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))
    return v


def _write(path, v, apix, origin=(0.0, 0.0, 0.0)):
    from celeris.maputil import write_mrc
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_mrc(path, v, apix, origin_a=list(origin))


def _prj(tmp_path):
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "uploads"), exist_ok=True)
    return prj


# ---------------------------------------------------------------------------------------------- spec
def test_map_keys_round_trip_and_refusals():
    sp = viewspec.normalize({"version": viewspec.SPEC_VERSION, "objects": [
        {"map": {"path": "a.mrc"}, "color_by": "radial", "color_center": [1, 2, 3], "colormap": "rainbow_r", "blur": 1.5,
         "segment": {"level": 0.5, "regions": 12, "hidden": [3, 1, 3], "smooth": 2}},
        {"map": {"path": "b.mrc"}, "color_by": "cylindrical", "color_axis": [0, 1, 1], "color_center": "#3/A"},
        {"map": {"path": "c.mrc"}, "color_by": "model", "model_select": "#3/B", "model_radius": 3},
        {"model": {"path": "m.pdb"}}]})
    assert not sp.get("_problems")
    o = sp["objects"]
    assert o[0]["color_by"] == "radial" and o[0]["color_center"] == [1.0, 2.0, 3.0] and o[0]["colormap"] == "rainbow_r"
    assert o[0]["blur"] == 1.5 and o[0]["segment"] == {"level": 0.5, "regions": 12, "hidden": [1, 3], "smooth": 2.0}
    assert o[1]["color_axis"] == [0.0, 1.0, 1.0] and o[1]["color_center"] == "#3/A"
    assert o[2]["model_select"] == "#3/B"
    assert viewspec.normalize(sp) == sp
    # an older scene has none of them
    old = viewspec.normalize({"objects": [{"map": {"path": "a.mrc"}}]})["objects"][0]
    assert not {"color_center", "color_axis", "model_select", "blur", "segment"} & set(old)
    for bad, why in [({"color_by": "spherical"}, "color_by"), ({"color_axis": [0, 0, 0]}, "color_axis"),
                     ({"color_axis": "w"}, "color_axis"), ({"blur": 50}, "blur"), ({"colormap": "jet"}, "colormap"),
                     ({"segment": {"regions": 3}}, "segment"), ({"segment": {"level": 1, "hidden": [0]}}, "hidden"),
                     ({"segment": {"level": 1, "regions": 2.5}}, "regions"), ({"color_center": "a;b"}, "color_center")]:
        with pytest.raises(ValueError, match=why):
            viewspec.normalize({"objects": [dict({"map": {"path": "a.mrc"}}, **bad)]})


# ---------------------------------------------------------------------------------------------- the page's pure parts
def test_fields_and_bytes_in_node():
    r = node("""
      const M = require('./studiomaps.js');
      const hd = {shape: [20, 20, 20], crop_start: [0, 0, 0], crop_size: [40, 40, 40], apix_file: 1.5, origin: [10, 20, 30]};
      // texel (z, y, x) centre: origin + apix (cs + (k + 0.5) cz / m - 0.5)
      const at = k => [10 + 1.5 * ((k[2] + 0.5) * 2 - 0.5), 20 + 1.5 * ((k[1] + 0.5) * 2 - 0.5), 30 + 1.5 * ((k[0] + 0.5) * 2 - 0.5)];
      const c = [40, 50, 60], out = {};
      for (const kind of ['radial', 'cylindrical', 'height']) {
        const F = M.field(kind, hd, {center: c, axis: [0, 0, 1]}), k = [3, 11, 17], i = (k[0] * 20 + k[1]) * 20 + k[2];
        const p = at(k), want = M.valueAt(kind, p, c, [0, 0, 1]);
        out[kind] = {shape: F.shape, got: F.lo + F.data[i] / 255 * (F.hi - F.lo), want, step: (F.hi - F.lo) / 255};
      }
      // a sphere of radius 8 voxels about the grid's centre: the radial range over its surface is about 8 x 3 A
      const d = new Uint8Array(20 * 20 * 20);
      for (let z = 0; z < 20; z++) for (let y = 0; y < 20; y++) for (let x = 0; x < 20; x++) d[(z * 20 + y) * 20 + x] = Math.hypot(z - 9.5, y - 9.5, x - 9.5) < 8 ? 200 : 0;
      const ctr = at([9.5, 9.5, 9.5]);
      out.range = M.surfaceRange('radial', {center: ctr}, hd, d, 100);
      out.pot = Array.from(M.potentialBytes(Int16Array.from([-3000, 0, 1000, 5000])));
      out.cols = [1, 2, 255, 256].map(M.regionColour);
      out.codes = [0, 1, 254, 255, 256].map(M.regionCode);
      out.pal = [M.palName('bluewhitered'), M.palName('viridis', true), M.palName('magma_r', true)];
      const L = new Uint16Array(125); L[62] = 3; out.grown = Array.from(M.grownLabels(L, [5, 5, 5])).filter(v => v === 3).length;
      out.claims = [M.claims(['#2', 'color', 'radial']), M.claims(['#2', 'color', 'red']), M.claims(['subtract', '#1', '#2']), M.claims(['#2', 'colormap', 'turbo']), M.claims(['#2', 'blur', '2'])];
      console.log(JSON.stringify(out));""")
    for kind in ("radial", "cylindrical", "height"):
        x = r[kind]
        assert x["shape"] == [20, 20, 20] and abs(x["got"] - x["want"]) <= x["step"] / 2 + 1e-6, (kind, x)
    lo, hi = r["range"]
    assert 20 < lo < hi < 27, r["range"]                    # (8 voxels x 3 A, the voxels at the sphere's edge)
    assert r["pot"] == [0, 128, 170, 255]                   # (-30 .. +30 kT/e over 0 .. 255)
    assert r["codes"] == [0, 1, 254, 1, 2] and r["cols"][0] == r["cols"][2] and r["cols"][0] != r["cols"][1]   # (254 colours, then again)
    assert r["pal"] == ["redwhiteblue_r", "viridis_r", "magma"]
    assert r["grown"] == 25                                  # (a region grown two voxels, 6-connected, for its colours)
    assert r["claims"] == [True, False, True, False, True]


def _fake_ctx_js(objects):
    return """
      const C = require('./studiocmd.js');
      require('./studiomaps.js').register(C);
      let sp = {objects: %s, reps: [], graphics: {}};
      const ctx = {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map(o => ({type: o.type})),
        change: async (fn) => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); sp = n; return m; }, colour: () => null};
      const run = async l => { try { return await C.run(l, ctx); } catch (e) { return 'ERROR ' + e.message; } };
    """ % json.dumps(objects)


def test_volume_forms_set_the_map_object():
    r = node(_fake_ctx_js([{"type": "map"}, {"type": "model"}]) + """
      (async () => {
        const out = {};
        out.m1 = await run('volume #1 color radial center models palette viridis range 10,80');
        out.a = sp.objects[0];
        out.m2 = await run('volume #1 color cylindrical axis 0,1,0 reverse'); out.b = sp.objects[0];
        out.m3 = await run('volume #1 color zone #2/A radius 3'); out.c = sp.objects[0];
        out.m4 = await run('volume #1 colorBy electrostatic'); out.d = sp.objects[0];   // (its own palette: the default red-white-blue)
        out.m5 = await run('volume #1 blur 1.2 sharpen -40'); out.e = sp.objects[0];
        out.m6 = await run('volume #1 blur 0'); out.f = sp.objects[0];
        out.m7 = await run('volume #1 color height center 1,2,3'); out.g = sp.objects[0];
        out.bad = [await run('volume #2 color radial'), await run('volume #1 color radial palette jet'), await run('volume #1 color radial range 3'),
                   await run('volume subtract #1 #1'), await run('volume subtract #1 #2'), await run('volume #1 color radial frobnicate'),
                   await run('volume subtract #1 #3')];
        out.help = C.help('volume'); out.seg = C.help('segment');
        console.log(JSON.stringify(out));
      })();""")
    assert r["a"]["color_by"] == "radial" and r["a"]["color_center"] == "models" and r["a"]["colormap"] == "viridis" and r["a"]["color_range"] == [10, 80]
    assert r["b"]["color_by"] == "cylindrical" and r["b"]["color_axis"] == [0, 1, 0] and r["b"]["colormap"] == "rainbow_r" and "color_range" not in r["b"]   # (a new colouring: its own palette, reversed)
    assert r["c"]["color_by"] == "model" and r["c"]["model_select"] == "#2/A" and r["c"]["model_radius"] == 3
    assert r["d"]["color_by"] == "electrostatic" and "model_select" not in r["d"] and "colormap" not in r["d"]
    assert r["e"]["blur"] == 1.2 and r["e"]["sharpen"] == -40 and "blur" not in r["f"]
    assert r["g"]["color_by"] == "height" and r["g"]["color_center"] == [1, 2, 3]
    assert all(x.startswith("ERROR") for x in r["bad"]), r["bad"]
    assert "color radial" in r["help"] and "subtract" in r["help"] and "regions" in r["seg"]


# ---------------------------------------------------------------------------------------------- server parts
def test_preview_matches_the_payloads_filter(tmp_path):
    """The live preview (the shown grid's spectrum weighted) against the payload's path (the whole map filtered, then
    cut and downsampled) on the same grid: the same map within the crop's edge effects."""
    from celeris import gallery
    v = _blobs(64)
    p = str(tmp_path / "m.mrc")
    _write(p, v, 1.5)
    crop = dict(crop_start=[0, 0, 0], crop_size=[64, 64, 64], shape=[64, 64, 64])
    for b in (-60.0, 0.0, 80.0):
        h, q = sm.preview(p, crop, b, 0.0, False)
        got = np.frombuffer(q, np.uint8).reshape(64, 64, 64).astype(np.float32) * (h["max"] - h["min"]) / 255 + h["min"]
        want = gallery.display_filter(v, 1.5, b, 0.0) if b else v
        cc = np.corrcoef(got.ravel(), want.ravel())[0, 1]
        assert cc > 0.999, (b, cc)
        assert abs(h["max"] - float(np.percentile(want[::2, ::2, ::2], 99.995))) < 0.02 * abs(h["max"]) + 1e-3
    # a Gaussian of sigma s is B = 8 pi^2 s^2 (the page's blur)
    h1, q1 = sm.preview(p, crop, 8 * math.pi ** 2 * 1.5 ** 2, 0.0, False)
    from scipy import ndimage
    g = ndimage.gaussian_filter(v, 1.5 / 1.5, mode="wrap")
    got = np.frombuffer(q1, np.uint8).astype(np.float32)
    assert np.corrcoef(got, g.ravel())[0, 1] > 0.999
    assert h1["preview_s"] < 5


def test_segment_blobs_regions_and_mask(tmp_path):
    prj = _prj(tmp_path)
    v = _blobs(48, centres=((17, 24, 24), (24, 24, 24), (31, 24, 24)))   # (three blobs that touch at this level)
    v[2:4, 2:4, 2] = 0.9                                     # (dust: 4 voxels alone)
    p = os.path.join(prj.root, "uploads", "b.mrc")
    _write(p, v, 2.0, origin=(10.0, 0.0, 0.0))
    crop = dict(crop_start=[0, 0, 0], crop_size=[48, 48, 48], shape=[48, 48, 48])
    s = sm.segment(p, crop, 0.25, 3, 0)
    assert len(s["regions"]) == 3 and s["n_maxima"] == 3, s["regions"]
    # by the peaks alone (regions 0): the weaker middle blob (its peak 0.3 above the saddle, under PERSIST of the
    # level-to-peak range) joins a neighbour
    assert len(sm.segment(p, crop, 0.25, 0, 0)["regions"]) == 2
    assert s["labels"][3, 3, 3] == 0                         # (the dust has no region)
    # the centres in A (x, y, z): blob at voxel (z 17, y 24, x 24) -> x = 10 + 48, y = 48, z = 34
    cz = sorted(r["centre_a"][2] for r in s["regions"])
    assert np.allclose(cz, [34, 48, 62], atol=1.5) and all(abs(r["centre_a"][0] - 58) < 0.6 for r in s["regions"])
    # two regions: the weaker middle blob joins a neighbour (the highest saddle)
    s2 = sm.segment(p, crop, 0.25, 2, 0)
    assert len(s2["regions"]) == 2 and s2["regions"][0]["voxels"] > 1.5 * s2["regions"][1]["voxels"]
    # a region as a mask on the map's own grid
    r = sm.region_mask(prj, "uploads/b.mrc", s, [1])
    from celeris.maputil import read_mrc, mrc_origin
    m, ap = read_mrc(os.path.join(prj.root, r["path"]))
    assert r["path"].startswith("studio/masks/") and m.shape == v.shape and ap == pytest.approx(2.0)
    assert np.allclose(mrc_origin(os.path.join(prj.root, r["path"]), ap), (10, 0, 0))
    assert m.sum() == r["voxels"] == s["regions"][0]["voxels"] and set(np.unique(m)) == {0.0, 1.0}
    with pytest.raises(ValueError):
        sm.region_mask(prj, "uploads/b.mrc", s, [9])


def test_segment_at_a_level_of_dust_only(tmp_path):
    """Every piece above the level under MIN_REGION_VOXELS: refused with a message (was an IndexError from the
    percentile of an empty mask)."""
    prj = _prj(tmp_path)
    v = np.zeros((24, 24, 24), np.float32)
    v[2:4, 2:4, 2] = 0.9
    p = os.path.join(prj.root, "uploads", "d.mrc")
    _write(p, v, 2.0)
    with pytest.raises(ValueError, match="dust"):
        sm.segment(p, dict(crop_start=[0, 0, 0], crop_size=[24, 24, 24], shape=[24, 24, 24]), 0.5)


def test_arithmetic_and_zone_copy(tmp_path):
    from celeris.maputil import read_mrc, mrc_origin
    prj = _prj(tmp_path)
    a = _blobs(40, centres=((20, 20, 12), (20, 20, 28)), heights=(1.0, 1.0))
    b = _blobs(40, centres=((20, 20, 28),), heights=(1.0,))
    _write(os.path.join(prj.root, "uploads", "a.mrc"), a, 2.0)
    _write(os.path.join(prj.root, "uploads", "b.mrc"), 0.5 * b, 2.0)
    r = sm.arithmetic(prj, "subtract", "uploads/a.mrc", "uploads/b.mrc", "auto")
    d, _ = read_mrc(os.path.join(prj.root, r["path"]))
    assert r["same_grid"] and abs(r["scale"] - 2.0) < 0.1                 # (the half-height copy scaled back)
    assert d[20, 20, 28] < 0.1 < d[20, 20, 12]
    # b on another grid (half the voxels, twice the pixel size, its origin 4 A off): resampled in A
    from scipy import ndimage
    b2 = ndimage.zoom(b, 0.5, order=1)
    _write(os.path.join(prj.root, "uploads", "b2.mrc"), b2, 4.0, origin=(0.0, 0.0, 0.0))
    r2 = sm.arithmetic(prj, "maximum", "uploads/a.mrc", "uploads/b2.mrc", "auto")
    m, ap = read_mrc(os.path.join(prj.root, r2["path"]))
    assert not r2["same_grid"] and m.shape == a.shape and ap == pytest.approx(2.0) and m[20, 20, 28] >= a[20, 20, 28] - 1e-5
    assert os.path.basename(r2["path"]) != os.path.basename(r["path"])
    with pytest.raises(ValueError):
        sm.arithmetic(prj, "divide", "uploads/a.mrc", "uploads/b.mrc")
    # a zone copy: within 5 A of an atom at the first blob
    z = sm.zone_copy(prj, "uploads/a.mrc", [[24.0, 40.0, 40.0]], 5.0)
    c, _ = read_mrc(os.path.join(prj.root, z["path"]))
    assert c[20, 20, 12] == pytest.approx(a[20, 20, 12]) and c[20, 20, 28] == 0 and z["voxels_kept"] > 0
    assert z["voxels_kept"] == int((c != 0).sum()) or z["voxels_kept"] >= int((c != 0).sum())
    assert np.allclose(mrc_origin(os.path.join(prj.root, z["path"]), 2.0), (0, 0, 0))


def test_potential_field_sign(tmp_path):
    """A Lys and an Asp far apart, a map blob over each: the potential at the Lys's blob is positive, at the Asp's
    negative (molcolor's charges and Coulomb law at the map's surface)."""
    from celeris import modelval as mv
    prj = _prj(tmp_path)
    os.makedirs(os.path.join(prj.root, "models"))
    def res(name, atoms, at, num):
        return [(name, a, e, np.array(at) + off, num) for a, e, off in atoms]
    lys = res("LYS", [("N", "N", (0, 0, 0)), ("CA", "C", (1.4, 0, 0)), ("C", "C", (2.0, 1.3, 0)), ("O", "O", (3.2, 1.4, 0)),
                      ("CB", "C", (2.0, -1.3, 0)), ("CG", "C", (3.4, -1.4, 0)), ("CD", "C", (4.0, -2.7, 0)), ("CE", "C", (5.5, -2.8, 0)),
                      ("NZ", "N", (6.1, -4.1, 0))], (16.0, 30.0, 30.0), 1)
    asp = res("ASP", [("N", "N", (0, 0, 0)), ("CA", "C", (1.4, 0, 0)), ("C", "C", (2.0, 1.3, 0)), ("O", "O", (3.2, 1.4, 0)),
                      ("CB", "C", (2.0, -1.3, 0)), ("CG", "C", (3.4, -1.4, 0)), ("OD1", "O", (4.0, -2.5, 0)), ("OD2", "O", (4.0, -0.3, 0))],
              (40.0, 30.0, 30.0), 20)
    rows = lys + asp
    n = len(rows)
    m = mv.Model(xyz=np.array([r[3] for r in rows], float), element=np.array([r[2] for r in rows]), b=np.full(n, 20.0, np.float32),
                 occ=np.ones(n, np.float32), name=np.array([r[1] for r in rows]), resname=np.array([r[0] for r in rows]),
                 chain=np.array(["A"] * n), resseq=np.array([str(r[4]) for r in rows]), het=np.zeros(n, bool))
    mv.write_pdb(os.path.join(prj.root, "models", "two.pdb"), m)
    vol = mv.model_map(m, 64, 1.0, dev="cpu").cpu().numpy()
    _write(os.path.join(prj.root, "uploads", "two.mrc"), vol, 1.0)
    crop = dict(crop_start=[0, 0, 0], crop_size=[64, 64, 64], shape=[64, 64, 64])
    f = sm.potential_field(prj, "uploads/two.mrc", crop, float(vol.max()) * 0.15, [("models/two.pdb", None)],
                           cache=os.path.join(prj.root, "studio", "cache"), cells=64)
    vals = f["values"].astype(np.float32) * 0.01
    assert f["size"] == [64, 64, 64] and f["charges"] >= 2
    # the field's cells near each side chain's charged end (x y z A -> cells z y x at 1 A)
    near = lambda p: vals[int(p[2]), int(p[1]), int(p[0])]
    assert near((22.1, 25.9, 30.0)) > 1.0 and near((44.0, 28.6, 30.0)) < -1.0
    g = sm.potential_field(prj, "uploads/two.mrc", crop, float(vol.max()) * 0.15, [("models/two.pdb", None)],
                           cache=os.path.join(prj.root, "studio", "cache"), cells=64)
    assert g.get("cached") and np.array_equal(g["values"], f["values"])
    with pytest.raises(ValueError):
        sm.potential_field(prj, "uploads/two.mrc", crop, float(vol.max()) * 10, [("models/two.pdb", None)])


def test_routes(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from celeris import access, webapp
    prj = _prj(tmp_path)
    _write(os.path.join(prj.root, "uploads", "a.mrc"), _blobs(32, centres=((16, 16, 10), (16, 16, 22)), heights=(1, 1)), 2.0)
    _write(os.path.join(prj.root, "uploads", "b.mrc"), _blobs(32, centres=((16, 16, 22),), heights=(1,)), 2.0)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    c = TestClient(app)
    crop = dict(crop_start=[0, 0, 0], crop_size=[32, 32, 32], shape=[32, 32, 32])

    def binary(r):
        assert r.status_code == 200, r.text
        b = r.content
        n = struct.unpack("<I", b[:4])[0]
        pad = (8 - (4 + n) % 8) % 8
        return json.loads(b[4:4 + n]), b[4 + n + pad:]
    h, data = binary(c.post("/api/project/studio/segment", json=dict(map="uploads/a.mrc", crop=crop, level=0.3)))
    lab = np.frombuffer(data, "<u2").reshape(32, 32, 32)
    assert h["dtype"] == "uint16" and len(h["regions"]) == 2 and set(np.unique(lab)) == {0, 1, 2}
    h, data = binary(c.get("/api/project/studio/preview", params=dict(path="uploads/a.mrc", cs="0,0,0", cz="32,32,32", shape="32,32,32", bfac=50)))
    assert h["shape"] == [32, 32, 32] and len(data) == 32 ** 3
    r = c.post("/api/project/studio/maparith", json=dict(op="subtract", a="uploads/a.mrc", b="uploads/b.mrc", scale="auto"))
    assert r.status_code == 200 and r.json()["path"].startswith("studio/maps/")
    r = c.post("/api/project/studio/mapzone", json=dict(map="uploads/a.mrc", atoms=[[20, 32, 32]], radius=4))
    assert r.status_code == 200 and r.json()["path"].startswith("studio/maps/")
    r = c.post("/api/project/studio/segment/mask", json=dict(map="uploads/a.mrc", crop=crop, level=0.3, keep=[2], name="right"))
    assert r.status_code == 200 and r.json()["path"] == "studio/masks/right.mrc"
    # the maps and the mask made are listed with the project's map files (the Open list), so a later session opens them
    made = {r_["path"] for r_ in c.get("/api/project/studio/sources").json()["map_files"]}
    assert "studio/masks/right.mrc" in made and sum(p.startswith("studio/maps/") for p in made) == 2, made
    # refusals: no such map, a path out of the project, a bad grid
    for u, b in [("/api/project/studio/segment", dict(map="uploads/none.mrc", crop=crop, level=0.3)),
                 ("/api/project/studio/maparith", dict(op="subtract", a="../a.mrc", b="uploads/b.mrc")),
                 ("/api/project/studio/segment", dict(map="uploads/a.mrc", crop=dict(crop, shape=[2, 2]), level=0.3))]:
        assert c.post(u, json=b).status_code == 400
    # every changing route has its rule (tests/test_multiuser.py walks them all; these are the new ones)
    for path in ("/api/project/studio/segment/mask", "/api/project/studio/maparith", "/api/project/studio/mapzone",
                 "/api/project/studio/fit", "/api/project/studio/fit/global", "/api/project/studio/fit/cancel"):
        assert access.ROUTES[("POST", path)].perm == "edit"


# ---------------------------------------------------------------------------------------------- the page
def test_map_tools_in_a_browser(tmp_path):
    """A map coloured radially (its key: distances over the surface), cylindrically and back; segmented into regions
    (colours, one hidden and shown again, one selected) and off; the blur slider previews live (the drawn voxels
    replaced, nothing in the scene) and lands one step when let go; a new map of two drawn in their place."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _prj(tmp_path)
    _write(os.path.join(prj.root, "uploads", "a.mrc"), _blobs(48, heights=(1.0, 1.0, 1.0)), 2.0)
    _write(os.path.join(prj.root, "uploads", "b.mrc"), _blobs(48, centres=((24, 24, 24),), heights=(0.8,)), 2.0)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    spec = "() => window.celerisStudio.spec()"
    field = "() => { const h = window.celerisStudio.scene.viewer.head; return h.color && h.color.field; }"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg.wait_for_function("() => window.celerisStudio")
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }",
                        {"version": viewspec.SPEC_VERSION, "objects": [{"map": {"path": "uploads/a.mrc"}, "level": 0.3, "size": 96},
                                                                        {"map": {"path": "uploads/b.mrc"}, "visible": False}]})
            pg.wait_for_function(idle, timeout=120000)
            assert not pg.evaluate(cmd, "volume #1 color radial center map").startswith("ERROR")
            pg.wait_for_function(idle)
            assert pg.evaluate(field) == "radial"
            key = pg.evaluate("() => window.celerisStudio.scene.legend")
            assert key and key[-1]["title"] == "Distance from the centre" and key[-1]["unit"] == "Å"
            lo, hi = key[-1]["range"]
            # (three blobs along z, 20 A apart, their surface 6.8 A from their centres; the box's centre 1.7 A off the
            # middle one's)
            assert 3 <= lo < 8 and 25 < hi < 30, key
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.state.cmap") == 2          # (rainbow)
            pg.evaluate(cmd, "volume #1 color cylindrical axis x palette viridis")
            pg.wait_for_function(idle)
            assert pg.evaluate(field) == "cylindrical" and pg.evaluate("() => window.celerisStudio.scene.viewer.state.cmap") == 4
            pg.evaluate(cmd, "volume #1 colorBy single")
            pg.wait_for_function(idle)
            assert not pg.evaluate(field) and not pg.evaluate("() => window.celerisStudio.scene.legend.length")
            # regions
            assert not pg.evaluate(cmd, "segment #1").startswith("ERROR")
            pg.wait_for_function(idle)
            pg.wait_for_function("() => (" + field + ")() === 'regions'", timeout=60000)
            sel_one = pg.evaluate(cmd, "segment #1 select 2")
            assert "selected" in sel_one, sel_one
            seg = pg.evaluate(spec)["objects"][0]["segment"]
            assert seg["level"] == pytest.approx(0.3, abs=1e-3)
            data0 = pg.evaluate("() => Array.from(window.celerisStudio.scene.viewer.state.data).filter(v => v > 100).length")
            pg.evaluate(cmd, "segment #1 hide 1")
            pg.wait_for_function(idle)
            data1 = pg.evaluate("() => Array.from(window.celerisStudio.scene.viewer.state.data).filter(v => v > 100).length")
            assert pg.evaluate(spec)["objects"][0]["segment"]["hidden"] == [1] and data1 < data0
            pg.evaluate(cmd, "segment #1 show all")
            pg.wait_for_function(idle)
            assert "hidden" not in pg.evaluate(spec)["objects"][0]["segment"]
            pg.evaluate(cmd, "segment #1 off")
            pg.wait_for_function(idle)
            assert not pg.evaluate(field)
            # the blur slider: live (drawn voxels replaced, the scene unchanged), one step when let go
            pg.click('#objs li[data-i="0"]')
            pg.wait_for_selector("#mblurr")
            pg.evaluate("() => { window._d0 = window.celerisStudio.scene.viewer.state.data; const e = document.querySelector('#mblurr'); e.value = 2; e.dispatchEvent(new Event('input')); }")
            pg.wait_for_function("() => window.celerisStudio.scene.viewer.state.data !== window._d0", timeout=30000)
            assert "blur" not in pg.evaluate(spec)["objects"][0]
            pg.dispatch_event("#mblurr", "change")
            pg.wait_for_function("() => window.celerisStudio.spec().objects[0].blur === 2", timeout=30000)
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.head.filter.bfactor") == pytest.approx(8 * math.pi ** 2 * 4, abs=0.1)
            pg.evaluate(cmd, "undo")
            pg.wait_for_function(idle)
            assert "blur" not in pg.evaluate(spec)["objects"][0]
            # a new map of two: drawn as the scene's map, its sources hidden
            msg = pg.evaluate(cmd, "volume subtract #1 #2")
            assert not msg.startswith("ERROR"), msg
            pg.wait_for_function(idle)
            o = pg.evaluate(spec)["objects"]
            assert len(o) == 3 and o[2]["source"]["path"].startswith("studio/maps/") and not o[0]["visible"] and not o[1]["visible"]
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
