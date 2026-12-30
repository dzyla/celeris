# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Placed molecules in the Studio (a placement object: a PlaceMolecules job; viewspec PLACEMENT_KEYS, studio.py
resolve_placement, web/studioplace.js, the slab's cut and caps in web/placescene.js / placegeom.js, the molecules and
slab commands): the scene spec's form and refusals, the resolved frame of a real job on the synthetic tilt series of
test_tomoview (with a membrane label map), smoothed surfaces keeping their volume, the palette / slab / copy rules and
the tracer's cut rule in node, the commands on a stand-in for the page, and the page itself in a browser (SwiftShader)
when playwright is installed. CPU only."""
import base64
import io
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import jobs, studio, viewspec
from celeris import placemol as pm
from celeris.maputil import write_mrc

from test_studiocmd import CTX
from test_tomoview import tomo_project  # noqa: F401  (the fixture)

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

WEB = os.path.join(os.path.dirname(studio.__file__), "web")
NODE = shutil.which("node")


def node(src, *files, data=None):
    r = subprocess.run([NODE, "-e", src, *[os.path.join(WEB, f) for f in files]], input=json.dumps(data or {}),
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ------------------------------------------------------------------------------------------------ the scene spec
def test_placement_spec_round_trip_and_refusals():
    sp = {"version": 7, "render_mode": "cellular", "objects": [{
        "placement": "31", "tomogram": "TS_026", "palette": "cellular", "color_by": "membrane", "bound_a": 150,
        "types": {"t1": {"colour": "#AA66CC", "opacity": 0.5, "outline": False, "smooth_a": 15, "show": "bound",
                         "bound_colour": "#ff0000", "level": 0.02}},
        "segments": {"s1": {"color": "#eee4cc", "by_label": False, "outline": True}},
        "slab": {"axis": "y", "normal": [0, 0, 2], "pos": 0.25, "thick_a": 300, "caps": True},
        "tomo": {"mode": "slice", "axis": "z", "pos": 0.4, "contrast": [0.1, 0.9]}, "detail": 2, "box": True}]}
    a = viewspec.normalize(sp)
    o = a["objects"][0]
    assert o["type"] == "placement" and o["source"] == {"job": "31"} and a["version"] == viewspec.SPEC_VERSION == 16
    assert o["types"]["t1"] == {"color": "#aa66cc", "opacity": 0.5, "outline": False, "level": 0.02, "smooth_a": 15.0,
                                "show": "bound", "bound_color": "#ff0000"}
    assert o["slab"] == {"axis": "y", "pos": 0.25, "thick_a": 300.0, "caps": True, "normal": [0.0, 0.0, 1.0]}
    assert viewspec.normalize(a) == a                               # (a saved scene reopens exactly)
    assert viewspec.normalize({"objects": [{"placement": {"job": "31"}, "slab": None}]})["objects"][0]["slab"] is None
    bad = [({"placement": "31", "types": {"t1": {"colr": "#ffffff"}}}, "did you mean 'color'"),
           ({"placement": "31", "types": {"t1": {"show": "half"}}}, "show"),
           ({"placement": "31", "slab": {"normal": [0, 0, 0]}}, "not [0, 0, 0]"),
           ({"placement": "31", "tomo": {"contrast": [0.8, 0.2]}}, "lo < hi"),
           ({"placement": "31", "palette": "rainbow"}, "palette"),
           ({"placement": "31", "level": 2}, "unknown keys"),
           ({"placement": ["31"]}, "PlaceMolecules job"),
           ({"placement": "31", "types": {"t1": {"level": 0}}}, "not a level")]
    for obj, why in bad:
        with pytest.raises(ValueError, match=why.replace("[", r"\[").replace("]", r"\]")):
            viewspec.normalize({"objects": [obj]})
    # an older scene (no placement could be in it) keeps its version's look: nothing to migrate
    old = viewspec.normalize({"objects": [{"model": {"path": "models/x.pdb"}}], "version": 6})
    assert old["version"] == viewspec.SPEC_VERSION and old["objects"][0]["type"] == "model"


# ------------------------------------------------------------------------------------------------ a real job
@pytest.fixture(scope="module")
def placed_job(tomo_project, tmp_path_factory):  # noqa: F811
    """A PlaceMolecules job on the synthetic tilt series: ball copies at the picks and a membrane (a label map: a
    spherical shell about the tomogram's centre plus a flat sheet) as its segmentation."""
    P, j1, j2, j3, balls = tomo_project
    tmp = tmp_path_factory.mktemp("place")
    n = 24
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    mp = str(tmp / "ball.mrc")
    write_mrc(mp, np.exp(-(g ** 2).sum(0) / 18.0).astype(np.float32), 10.0)
    j0 = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False})
    jobs.registry()["PlaceMolecules"].run(P, j0)
    u = pm.scene_of(P, P.job(j0.id))["units"][0]
    shape = tuple(int(x) for x in u["shape"])                       # z, y, x of the tomogram's grid
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]].astype(np.float32)
    c = np.array(shape, np.float32) / 2
    r = np.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2)
    lab = ((np.abs(r - 0.3 * shape[1]) < 1.6) | (np.abs(y - 0.12 * shape[1]) < 1.2)).astype(np.float32)
    seg = str(tmp / f"{u['name']}_membranes.mrc")
    write_mrc(seg, lab, float(u["apix"]))
    j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False, "segmentation": [seg]})
    jobs.registry()["PlaceMolecules"].run(P, j)
    return P, P.job(j.id), u, j3


def test_resolve_placement_and_sources(placed_job):
    P, j, u, j3 = placed_job
    src = studio.sources(P)
    assert any(e["job"] == j.id for e in src["placements"]) and not any(e["job"] == j.id for e in src["maps"])
    r = studio.resolve(P, {"objects": [{"placement": str(j.id), "palette": "cellular"}]}, str(P.root))
    f = r["frame"]
    assert f["kind"] == "placement" and f["job"] == j.name and f["unit"] == u["name"] and r["trace"] is None
    assert [t["key"] for t in f["types"]] == ["t1"] and f["types"][0]["lods"] and f["membranes"]
    assert f["segments"] and u["name"] in f["segments"][0]["units"] and "path" not in f["units"][0]
    assert f["units"][0]["counts"]["t1"] > 0 and f["units"][0]["origin_a"] == u["origin_a"]
    # every copy has its distance to the membrane (membrane-bound / free)
    ins = pm.instances_of(P, j, u["name"])["types"]["t1"]
    assert len(ins["membrane_a"]) == ins["n"] and np.isfinite(np.asarray(ins["membrane_a"], float)).any()
    # drawn alone: a model in the same scene is named and left out; a tomogram it does not have is named
    r2 = studio.resolve(P, {"objects": [{"placement": str(j.id), "tomogram": "TS_nope"}, {"map": {"path": "x.mrc"}}]}, str(P.root))
    w = " ".join(r2["warnings"])
    assert "drawn alone" in w and "no tomogram TS_nope" in w and r2["frame"]["unit"] == u["name"]
    with pytest.raises(ValueError, match="not PlaceMolecules"):
        studio.resolve(P, {"objects": [{"placement": str(j3.id)}]}, str(P.root))


def test_segment_meshes_and_smoothing(placed_job, tmp_path):
    """A job's segmentation surface smoothed keeps where it was and drops small pieces; the same label map meshed on the
    placement's unit frame (placeseg.unit_meshes: what a project membrane is made with) is the job's surface again."""
    from celeris import placeseg as ps
    P, j, u, _ = placed_job
    sc = pm.scene_of(P, j)
    seg_path = P.abs(sc["segments"][0]["units"][u["name"]]["path"])
    b0 = ps.seg_mesh(P, j, "s1", u["name"], 0)
    b1 = ps.seg_mesh(P, j, "s1", u["name"], 0, 20)
    m0, m1 = pm.read_mesh_bytes(b0), pm.read_mesh_bytes(b1)
    c0, c1 = m0["V"].mean(0), m1["V"].mean(0)
    assert np.linalg.norm(c0 - c1) < 0.05 * np.ptp(m0["V"], axis=0).max() and m1["head"]["smooth"] == 20
    assert len(m1["T"]) <= len(m0["T"]) and np.allclose(np.linalg.norm(m1["N"], axis=1), 1, atol=0.02)
    # the same label map as a project membrane (its frame from the placement's unit): the job's surface again
    bb = ps.unit_meshes(seg_path, sc["units"][0], "m9")
    mb = pm.read_mesh_bytes(bb[0])
    assert len(mb["T"]) == len(m0["T"]) and np.allclose(mb["V"], m0["V"], atol=1e-3)
    with pytest.raises(ValueError):
        ps.seg_mesh(P, j, "s1", u["name"], 0, 999)


def test_project_membranes_offered_and_served(placed_job, tmp_path):
    """A finished MembraneSegment job on the placement's tomogram that the job did not take is offered from the project
    (studio.project_membranes, in resolve's frame: key m<id>, project) and its surface served on request by
    /api/project/studio/membranes, made once into the Studio's cache, smoothed on request; a job the placement took is
    not offered; a wrong tomogram is a 404, a wrong level of detail, smoothing or job a 400."""
    from fastapi.testclient import TestClient
    from celeris import placeseg as ps, webapp
    P, j, u, _ = placed_job
    sc = pm.scene_of(P, j)
    m = P.new_job("MembraneSegment", {})
    try:
        d = os.path.join(m.data_path, "Membranes")
        os.makedirs(d, exist_ok=True)
        seg = ps.sources(P, [sc["segments"][0]["ref"]], [u["name"]])[0]["files"][u["name"]]   # (the fixture's label map)
        shutil.copy(seg, os.path.join(d, f"{u['name']}_labels.mrc"))
        P.set_status(m, "finished", {})
        offered = studio.project_membranes(P, j, sc, sc["units"])
        assert [g["key"] for g in offered] == [f"m{m.id}"] and offered[0]["project"] and u["name"] in offered[0]["units"]
        took = dict(sc, segments=[{"kind": "membranes", "ref": str(m.id)}])
        assert studio.project_membranes(P, j, took, sc["units"]) == []
        f = studio.resolve(P, {"objects": [{"placement": str(j.id)}]}, str(P.root))["frame"]
        assert f"m{m.id}" in [g["key"] for g in f["segments"]]

        c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=P.root))
        H = {"x-celeris-project": P.root}
        q = dict(placement=str(j.id), job=str(m.id), unit=u["name"], lod=0)
        r = c.get("/api/project/studio/membranes", params=q, headers=H)
        assert r.status_code == 200, r.text
        got, want = pm.read_mesh_bytes(r.content), pm.read_mesh_bytes(ps.unit_meshes(
            os.path.join(d, f"{u['name']}_labels.mrc"), sc["units"][0], f"m{m.id}")[0])
        assert len(got["T"]) == len(want["T"]) > 0 and np.allclose(got["V"], want["V"])
        cached = os.path.join(P.root, studio.CACHE, "membranes", f"{j.id}_{m.id}", f"{u['name']}_lod0.bin")
        assert os.path.exists(cached)
        assert c.get("/api/project/studio/membranes", params=q, headers=H).content == r.content
        sm = c.get("/api/project/studio/membranes", params=dict(q, smooth=5), headers=H)
        assert sm.status_code == 200 and pm.read_mesh_bytes(sm.content)["head"]["smooth"] == 5
        for k, v, code in (("unit", "TS_nope", 404), ("lod", 99, 400), ("smooth", 999, 400), ("job", str(j.id), 400)):
            r = c.get("/api/project/studio/membranes", params=dict(q, **{k: v}), headers=H)
            assert r.status_code == code, (k, v, r.status_code, r.text)
    finally:
        P.delete_job(m.id, force=True)


def _uv_sphere(c, r, nu=24, nv=16):
    V, T = [], []
    for i in range(nv + 1):
        th = np.pi * i / nv
        for j in range(nu):
            ph = 2 * np.pi * j / nu
            V.append([c[0] + r * np.sin(th) * np.cos(ph), c[1] + r * np.sin(th) * np.sin(ph), c[2] + r * np.cos(th)])
    for i in range(nv):
        for j in range(nu):
            a, b, cc, d = i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu
            T += [[a, b, cc], [b, d, cc]]
    return np.array(V, float), np.array(T, np.int64)


def _two_spheres():
    Vb, Tb = _uv_sphere([1000.0, 1200.0, 900.0], 300.0)                # 408 vertices: smoothed
    Vs, Ts = _uv_sphere([3000.0, 3000.0, 3000.0], 20.0, 6, 4)          # 30 vertices: below the smoothing size
    return Vb, Tb, Vs, Ts


def test_smoothing_keeps_the_small_pieces_as_segmented():
    """Smoothing never hides a segmented piece: a piece below the smoothing size stays, with its vertices, normals and
    labels as segmented, and only the large pieces are smoothed. A vertex in no triangle is left out (with no
    neighbours Taubin pulled it toward 0 every round, and the page frames on every vertex of a mesh)."""
    from celeris import placeseg as ps
    Vb, Tb, Vs, Ts = _two_spheres()
    lone = np.array([[5000.0, 5000.0, 5000.0]])                        # in no triangle
    V = np.concatenate([Vs, Vb, lone]); T = np.concatenate([Ts, Tb + len(Vs)])
    cen = np.where(np.arange(len(V))[:, None] < len(Vs), [3000.0, 3000.0, 3000.0], [1000.0, 1200.0, 900.0])
    N = V - cen
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    lab = np.r_[np.full(len(Vs), 7), np.full(len(Vb), 3), [9]].astype(np.uint8)
    b = pm.mesh_bytes(dict(V=V, T=T, N=N, lab=lab, grid=4, level=0.5))
    out = ps.smoothed_bytes(b, 30)
    m = pm.read_mesh_bytes(out)
    nv = m["head"]["nv"]
    assert nv == len(Vb) + len(Vs) and m["head"]["nt"] == len(Tb) + len(Ts) and m["head"]["labels"] is True
    assert set(np.unique(m["T"])) == set(range(nv))                   # (every vertex is in a triangle)
    ns = len(Vs)
    assert np.allclose(m["V"][:ns], Vs, atol=1e-2)                     # the small piece: where it was segmented
    assert np.allclose(m["N"][:ns], N[:ns], atol=0.02)
    d = np.linalg.norm(m["V"][ns:] - [1000.0, 1200.0, 900.0], axis=1)
    assert d.min() > 200 and d.max() < 400, (d.min(), d.max())         # (none pulled toward 0)
    assert not np.allclose(m["V"][ns:], Vb, atol=1e-2)                 # the large piece: smoothed
    labs = np.frombuffer(out, np.uint8, nv, len(out) - ((nv + 3) // 4) * 4)
    assert (labs[:ns] == 7).all() and (labs[ns:] == 3).all()


def test_a_surface_of_small_pieces_only_shows_them_all_when_smoothed():
    """A tomogram whose membranes are all small vesicles (every piece below the smoothing size, as at the coarse
    level of detail): with smoothing on every one of them is in the mesh (the smoothed mesh was empty)."""
    from celeris import placeseg as ps
    cens = [[500.0 * i, 300.0 * (i % 3), 200.0 * (i % 2)] for i in range(7)]
    Vs, Ts, off = [], [], 0
    for c in cens:
        v, t = _uv_sphere(c, 40.0, 8, 6)
        Vs.append(v); Ts.append(t + off); off += len(v)
    V, T = np.concatenate(Vs), np.concatenate(Ts)
    N = np.concatenate([v - c for v, c in zip(Vs, cens)])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    b = pm.mesh_bytes(dict(V=V, T=T, N=N, lab=np.ones(len(V), np.uint8), grid=4, level=0.5))
    assert len(ps.big_pieces(T, len(V))) == 0                          # (none reaches the smoothing size)
    for rounds in (10, 80):
        m = pm.read_mesh_bytes(ps.smoothed_bytes(b, rounds))
        assert m["head"]["nt"] == len(T) and m["head"]["nv"] == len(V)
        for c in cens:
            assert (np.linalg.norm(m["V"] - c, axis=1) < 45.0).sum() == len(Vs[0])
        assert np.allclose(m["V"], V, atol=1e-2)


def test_the_smoothing_size_is_300_vertices_and_a_piece_under_it_is_shown_unsmoothed():
    """At the smoothing size exactly: a piece of 299 vertices is shown as segmented (every vertex, triangle and normal
    where it was), one of 300 vertices is smoothed; neither is dropped."""
    from celeris import placeseg as ps
    assert ps.SMOOTH_MIN_PIECE == 300
    Va, Ta = _uv_sphere([0.0, 0.0, 0.0], 300.0, 23, 12)                # 13 x 23 = 299 vertices
    Vb, Tb = _uv_sphere([2000.0, 0.0, 0.0], 300.0, 25, 11)             # 12 x 25 = 300 vertices
    assert (len(Va), len(Vb)) == (299, 300)
    V = np.concatenate([Va, Vb]); T = np.concatenate([Ta, Tb + len(Va)])
    N = V - np.where(np.arange(len(V))[:, None] < len(Va), [0.0, 0.0, 0.0], [2000.0, 0.0, 0.0])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    b = pm.mesh_bytes(dict(V=V, T=T, N=N, lab=np.ones(len(V), np.uint8), grid=4, level=0.5))
    m = pm.read_mesh_bytes(ps.smoothed_bytes(b, 30))
    assert m["head"]["nv"] == len(V) and m["head"]["nt"] == len(T)
    na = len(Va)
    assert np.array_equal(m["T"][:len(Ta)], Ta)
    assert np.allclose(m["V"][:na], Va, atol=1e-2) and np.allclose(m["N"][:na], N[:na], atol=0.02)
    assert not np.allclose(m["V"][na:], Vb, atol=1e-2)                 # (the 300-vertex piece: smoothed)


def test_smoothed_surfaces_keep_their_volume(placed_job):
    P, j, u, _ = placed_job
    sc = pm.scene_of(P, j)
    t = sc["types"][0]
    plain = pm.read_mesh_bytes(pm.mesh_of(P, j, "t1", 0))
    smooth = pm.read_mesh_bytes(pm.mesh_of(P, j, "t1", 0, 0.0, 30.0))
    r0 = np.linalg.norm(plain["V"], axis=1).mean()
    r1 = np.linalg.norm(smooth["V"], axis=1).mean()
    assert abs(r1 - r0) < 0.12 * r0, (r0, r1)                      # (the same enclosed volume: about the same size)
    assert smooth["head"].get("smooth_a") == 30.0
    v, a = pm._read(P.abs(t["map"]))
    vs, lv = pm.smoothed(v, a, float(t["level"]), 30.0)
    assert abs(int((vs >= lv).sum()) - int((v >= float(t["level"])).sum())) <= 1
    with pytest.raises(ValueError):
        pm.mesh_of(P, j, "t1", 0, 0.0, 500.0)


def test_cold_mesh_requests_at_once_make_it_once(placed_job, monkeypatch):
    """Two requests for a surface not cached yet, at the same time from the dashboard's threads (the page asks for
    several levels of detail at once): one makes it, the other waits and reads it; before, both made it into the same
    temp file and one's os.replace failed."""
    import threading
    import time
    from celeris import placeseg as ps
    P, j, u, _ = placed_job
    made = {"mol": 0, "seg": 0}
    lod_meshes, smoothed = pm.lod_meshes, ps.smoothed_bytes

    def slow_lod(*a, **k):
        made["mol"] += 1
        time.sleep(0.3)
        return lod_meshes(*a, **k)

    def slow_smooth(*a, **k):
        made["seg"] += 1
        time.sleep(0.3)
        return smoothed(*a, **k)
    monkeypatch.setattr(pm, "lod_meshes", slow_lod)
    monkeypatch.setattr(ps, "smoothed_bytes", slow_smooth)
    calls = [lambda: pm.mesh_of(P, j, "t1", 0, 0.0, 12.5), lambda: pm.mesh_of(P, j, "t1", 1, 0.0, 12.5),
             lambda: ps.seg_mesh(P, j, "s1", u["name"], 0, 7), lambda: ps.seg_mesh(P, j, "s1", u["name"], 0, 7)]
    out, errs = [None] * len(calls), []

    def go(i):
        try:
            out[i] = calls[i]()
        except Exception as e:                                         # noqa: BLE001 - the test reports it
            errs.append(repr(e))
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(calls))]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs, errs
    assert made == {"mol": 1, "seg": 1}, made
    assert all(out) and out[2] == out[3]
    assert pm.read_mesh_bytes(out[0])["head"]["lod"] == 0


# ------------------------------------------------------------------------------------------------ node: rules
pytestmark_node = pytest.mark.skipif(NODE is None, reason="needs node")


@pytestmark_node
def test_palettes_slab_and_copies():
    got = node("""const P = require(process.argv[1]);
      const types = [{key: 't1', color: '#111111'}, {key: 't2', color: '#222222'}, {key: 't3'}];
      const head = {shape: [50, 200, 400]}, unit = {apix: 10, origin_a: [0, 0, 0]};
      const inst = {n: 4, membrane_a: [10, 300, null, -40]};
      process.stdout.write(JSON.stringify({
        job: P.typeColours(types, 'job', {}, {t2: '#abcdef'}), cell: P.typeColours(types, 'cellular', {t3: {color: '#00ff00'}}),
        z: P.slabCut({axis: 'z', pos: 0.5, thick_a: 100}, head, unit), x: P.slabCut({axis: 'x', pos: -1, thick_a: 400, caps: false}, head, unit),
        n: P.slabCut({normal: [0, 3, 4], thick_a: 100}, head, unit),
        bound: Array.from(P.keepOf(inst, 'bound', 50).keep), free: Array.from(P.keepOf(inst, 'free', 50).keep),
        none: P.keepOf({n: 2}, 'bound', 50), all: P.keepOf(inst, 'all', 50).keep}));""", "studioplace.js")
    assert got["job"] == {"t1": "#111111", "t2": "#abcdef", "t3": "#cccccc"}
    assert got["cell"]["t1"] == "#8E6BBF" and got["cell"]["t2"] == "#E3A33B" and got["cell"]["t3"] == "#00ff00"
    z = got["z"]                                   # box: x 1, y 0.5, z 0.125 across; 10 A voxels, 400 a side: 1/4000 per A
    assert z["n"] == [0, 0, 1] and z["caps"] is True
    assert z["lo"] == pytest.approx(0.5 * 0.0625 - 0.5 * 100 / 4000) and z["hi"] == pytest.approx(0.5 * 0.0625 + 0.5 * 100 / 4000)
    assert got["x"]["n"] == [1, 0, 0] and got["x"]["lo"] == pytest.approx(-0.5 - 0.05) and got["x"]["caps"] is False
    assert got["n"]["n"] == pytest.approx([0, 0.6, 0.8])
    assert got["bound"] == [1, 0, 0, 1] and got["free"] == [0, 1, 1, 0]
    assert got["none"]["keep"] is None and "no membrane distances" in got["none"]["why"] and got["all"] is None


@pytestmark_node
def test_tracer_cut_and_caps():
    """A spherical shell (outer surface outward, inner one inward: a closed solid) cut by a slab |z| < 10 A: a ray down
    through the wall enters the slab inside the solid - its hit is the cap on the plane z = 10 with the plane's normal;
    without caps it meets nothing in the slab; a ray through the hollow meets nothing; outside the slab's interval a
    surface is not hit (FS_TRACE's rule, placegeom traceRay)."""
    got = node(r"""const G = require(process.argv[1]);
      function sphere(r, nu, nv, inward) {
        const V = [], N = [], I = [];
        for (let i = 0; i <= nv; i++) for (let j = 0; j < nu; j++) {
          const th = Math.PI * i / nv, ph = 2 * Math.PI * j / nu, n = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
          V.push(r * n[0], r * n[1], r * n[2]); N.push(...n.map(x => Math.round((inward ? -127 : 127) * x)));
        }
        for (let i = 0; i < nv; i++) for (let j = 0; j < nu; j++) {
          const a = i * nu + j, b = i * nu + (j + 1) % nu, c = (i + 1) * nu + j, d = (i + 1) * nu + (j + 1) % nu;
          I.push(a, b, c, b, d, c);
        }
        return {V, N, I};
      }
      const A = sphere(100, 48, 24, false), B = sphere(80, 48, 24, true), off = A.V.length / 3;
      const V = new Float32Array(A.V.concat(B.V)), N = new Int8Array(A.N.concat(B.N)), I = new Uint32Array(A.I.concat(B.I.map(k => k + off)));
      const bl = G.meshBlas(V, I, N, null), P = G.packBlas([bl]);
      const one = {buf: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]), n: 1, rgba: new Uint8Array([200, 200, 200, 255]), base: 0, blas: 0, opacity: 1};
      const T = G.sceneTlas([Object.assign({mode: 4}, one)], [bl], P.roots), T0 = G.sceneTlas([one], [bl], P.roots);
      const cut = {n: [0, 0, 1], lo: -10, hi: 10, caps: true}, down = [0, 0, -1];
      const wall = G.traceRay(T, P, [90, 0.5, 500], down, 1e9, null, cut), nocap = G.traceRay(T, P, [90, 0.5, 500], down, 1e9, null, Object.assign({}, cut, {caps: false}));
      const hollow = G.traceRay(T, P, [0.5, 0.7, 500], down, 1e9, null, cut), plain = G.traceRay(T0, P, [0.5, 0.7, 500], down, 1e9, null, cut);
      const side = G.traceRay(T, P, [-500, 0.5, 0.3], [1, 0, 0], 1e9, null, cut);
      process.stdout.write(JSON.stringify({wall, nocap, hollow, plain, side}));""", "placegeom.js")
    assert got["wall"]["cap"] and got["wall"]["t"] == pytest.approx(490, abs=1e-3) and got["wall"]["normal"] == [0, 0, 1]
    assert got["nocap"]["copy"] == -1
    assert got["hollow"]["copy"] == -1
    assert not got["plain"]["cap"] and got["plain"]["t"] == pytest.approx(400, abs=2)     # (not cut: the outer sphere's top)
    assert not got["side"]["cap"] and got["side"]["t"] == pytest.approx(400, abs=2)       # (in the slab: the outer surface)


# a stand-in for placescene.js (what studioplace.js asks of it) and the placemol routes: frames of two jobs, A with
# types t1 - t3 and membrane s1, B with t1 only; a request can be held back (`hold`) and answered later
SWITCH = r"""
const types = new Map(), order = [];
const T = k => { if (!types.has(k)) { types.set(k, {key: k, visible: true, opacity: 1, n: 0, meshes: []}); order.push(k); } return types.get(k); };
const fake = {state: {types, order}, setUnit() {}, setType(k, o) { Object.assign(T(k), o); }, set() {}, highlight() {},
  setMesh(k, lod, ab) { T(k).meshes[lod] = ab.tag; }, clearMeshes(k) { if (types.has(k)) types.get(k).meshes = []; },
  setInstances(k, buf) { T(k).n = buf.length / 12; }, setColours() {}, setVisible(k, on) { T(k).visible = !!on; },
  setOpacity(k, a) { T(k).opacity = a; }, wanted: () => ({}), pick: () => null, dispose() {}};
globalThis.window = {CelerisPlaceScene: {attach: () => fake}};
const held = [];
let hold = null;
const job = u => decodeURIComponent((/[?&](?:job|placement)=([^&]*)/.exec(u) || [])[1] || '');
globalThis.fetch = async u => {
  const tag = job(u) + ' ' + u.split('?')[0].split('/').pop();
  if (hold && hold(u)) await new Promise(r => held.push(r));
  return {ok: true, json: async () => ({types: Object.fromEntries((job(u) === 'A' ? ['t1', 't2', 't3'] : ['t1']).map(k =>
      [k, {n: 2, xyz: [0, 0, 0, 10, 10, 10], q: [1, 0, 0, 0, 1, 0, 0, 0]}]))}),
    arrayBuffer: async () => Object.assign(new ArrayBuffer(4), {tag})};
};
const viewer = {head: {shape: [50, 100, 100]}, software: false, async load() {}, redraw() {}, setOutlines() {}};
const unit = {name: 'TS_01', apix: 10, origin_a: [0, 0, 0]};
const ty = k => ({key: k, label: k, lods: [{}, {}], radius_a: 40, color: '#888888', level: 0.5});
const frame = (j, keys, segs) => ({job: j, unit: 'TS_01', units: [unit], types: keys.map(ty), edits: {},
  segments: segs.map(k => ({key: k, label: k, color: '#cccccc', units: {TS_01: {lods: [{}], radius_a: 0}}}))});
const A = frame('A', ['t1', 't2', 't3'], ['s1']), B = frame('B', ['t1'], []);
const E = {graphics: {}, lighting: 'simple', outlines: false};
const ob = {type: 'placement', types: {}, segments: {}};
const P = require(process.argv[1]), p = P.create(viewer, null, {url: u => u});
const tick = async () => { for (let i = 0; i < 20; i++) await new Promise(r => setTimeout(r, 0)); };
const drawn = () => [...types.values()].filter(t => t.visible && t.n && t.opacity > 0).map(t => t.key).sort();
"""


@pytestmark_node
def test_placement_job_switch_drops_the_old_jobs_molecules():
    """Another PlaceMolecules job in the same Studio view: the first job's types and membranes
    that the second lacks are no longer drawn, and a surface asked for the first job that answers after the switch
    lands nowhere (type keys t1, t2 ... are the same in every job)."""
    got = node(SWITCH + """(async () => {
      await p.load(A, ob); p.style(ob, E, new Set());
      const before = drawn();
      await p.load(B, ob); p.style(ob, E, new Set());
      const after = drawn();
      // the race: A's surfaces held back, then B loaded; A's answers come in last
      hold = u => job(u) === 'A' && /mesh|membranes/.test(u);
      const a = p.load(A, ob); await tick();
      const b = p.load(B, ob); await b;
      hold = null; held.splice(0).forEach(r => r()); await a; await tick();
      p.style(ob, E, new Set());
      process.stdout.write(JSON.stringify({before, after, raced: drawn(), t1: types.get('t1').meshes,
        frame: p.frame.job, s1: types.get('s1').meshes}));
    })();""", "studioplace.js")
    assert got["before"] == ["s1", "t1", "t2", "t3"]
    assert got["after"] == ["t1"], got
    assert got["raced"] == ["t1"] and got["frame"] == "B", got
    assert got["t1"] and all(m == "B mesh" for m in got["t1"]), got["t1"]
    assert not got["s1"], got["s1"]


@pytestmark_node
def test_molecules_and_slab_commands():
    src = CTX + r"""
      (async () => {
        const out = await runAll(['molecules palette cellular', 'molecules colorBy membrane', 'molecules tomogram TS_02',
          'molecules type ribosome color purple opacity 0.5 smooth 15 copies bound boundColor #ff0000 outline false',
          'molecules type all level 0.03', 'molecules membrane all color ivory byLabel false outline true', 'molecules boundDistance 120',
          'molecules detail 2', 'molecules greys slice axis y position 0.3', 'molecules box true',
          'slab thickness 300 position 0.25 axis x caps false', 'slab axis view', 'slab #4 thickness 200',
          'molecules type nope color red', 'molecules tomogram TS_99', 'slab #1 off', 'molecules type all', 'transparency #4 50',
          'molecules palette job', 'molecules type all smooth off copies all boundColor off level default']);
        process.stdout.write(JSON.stringify(out)); })();"""
    got = node(src, "studiocmd.js", "lightpad.js")
    out = got["out"]
    errs = [(i, o[1]) for i, o in enumerate(out) if o[0] == "err"]
    assert [i for i, _ in errs] == [13, 14, 15, 16, 17], errs
    assert "no type 'nope'" in errs[0][1] and "no TS_99" in errs[1][1] and "not a placement" in errs[2][1]
    assert "give a setting" in errs[3][1] and "opacity per type" in errs[4][1]
    pl = got["sp"]["objects"][3]
    assert "palette" not in pl and pl["color_by"] == "membrane" and pl["tomogram"] == "TS_02" and pl["bound_a"] == 120
    assert pl["types"]["t1"] == {"color": "#800080", "opacity": 0.5, "outline": False} and pl["types"]["t2"] == {}
    assert pl["segments"]["s1"] == {"color": "#fffff0", "by_label": False}      # (outline true: the default, no key - as the panel)
    assert pl["detail"] == 2 and pl["box"] is True and pl["tomo"] == {"mode": "slice", "axis": "y", "pos": 0.3}
    assert pl["slab"] == {"axis": "x", "pos": 0.25, "thick_a": 200, "caps": False, "normal": [0, 0.6, 0.8]}
    # the spec the commands wrote is one the server takes
    viewspec.normalize({"objects": [dict({k: v for k, v in pl.items() if k not in ("type", "source")}, placement="31")]})


# ------------------------------------------------------------------------------------------------ the page
def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_placement_in_the_studio_page(placed_job, tmp_path):
    """The Studio on a real (view-only) server, opened from the job (?job=N as the job page's Open in Studio): the
    placement drawn (copies and the membrane), the panel's rows, a slab with caps through the commands (each one undo
    step), the cellular look, an export path traced (SwiftShader: a few samples) that is not blank, with the outline
    layer over it."""
    import socket
    import threading
    import time
    import uvicorn
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    P, j, u, _ = placed_job
    app = webapp.create(str(tmp_path / "web"), project_dir=P.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)

    def img(url):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1100, "height": 720})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(P.root)}&job={j.id}")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
                                 " && window.celerisStudio.scene.placement && window.celerisStudio.scene.placement.instances",
                                 timeout=180000)
            st = pg.evaluate("""() => { const s = window.celerisStudio, pl = s.scene.placement;
                return {kind: s.scene.resolved.frame.kind, spec: s.spec(), counts: pl.counts(), rows: document.querySelectorAll('#objset .ptype').length,
                        mode: s.spec().render_mode}; }""")
            assert st["kind"] == "placement" and st["mode"] == "cellular" and st["spec"]["objects"][0]["palette"] == "cellular"
            assert st["counts"]["t1"] > 0 and st["counts"]["s1"] == 1 and st["rows"] == 2       # (a type and the membrane)
            pg.wait_for_function("() => window.celerisStudio.scene.placement.pending === 0", timeout=120000)
            whole = pg.evaluate("async () => { await window.celerisStudio.command('raytrace off'); return window.celerisStudio.scene.snapshot({scale: 1, background: 'white'}); }")
            msgs = [pg.evaluate("async l => await window.celerisStudio.command(l)", ln) for ln in (
                "slab thickness 150 axis z", "molecules type all color #aa00ff", "molecules membrane all color #eee4cc")]
            assert msgs[0].startswith("slab 150") and all(msgs)
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            cut = pg.evaluate("() => window.celerisStudio.scene.placement.scene.state.cut")
            assert cut["n"] == [0, 0, 1] and cut["hi"] > cut["lo"] and cut["caps"] is True
            sl = img(pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1, background: 'white'})"))
            a0 = img(whole)
            lit = lambda x: float((np.abs(x - 255).max(-1) > 30).mean())                   # noqa: E731
            assert 0.001 < lit(sl) < lit(a0)                     # (the slab: less drawn than the whole scene, not nothing)
            purple = ((sl[..., 0] > 120) & (sl[..., 2] > 150) & (sl[..., 1] < 110)).mean()
            assert purple > 0.0002, purple                       # (the copies in their colour)
            undo = pg.evaluate("async () => { await window.celerisStudio.undo(); await window.celerisStudio.undo(); await window.celerisStudio.undo(); return window.celerisStudio.spec().objects[0].slab || null; }")
            assert undo is None
            pg.evaluate("async () => { await window.celerisStudio.redo(); }")
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            t0 = time.time()
            url = pg.evaluate("async () => await window.celerisStudio.exportPng({width: 360, height: 240, samples: 4, download: false, fit: true, trace: true})")
            ex = pg.evaluate("() => window.celerisStudio.lastExport")
            x = img(url)
            assert x.shape == (240, 360, 3) and ex["traced"] and lit(x) > 0.002, ex
            assert time.time() - t0 < 300
            # a supersampled export (2 x, as a GPU's export at a small size) frames the placement as the 1x one, regular
            # and path traced (a release render had the picture in a quarter of the frame at 960 x 540; not reproduced)
            ss = pg.evaluate("""async () => { const S = window.celerisStudio.scene, out = {};
                for (const t of ['off', 'on']) { await window.celerisStudio.command('raytrace ' + t);
                  out[t] = [];
                  for (const k of [1, 2]) { out[t].push(await S.snapshot({scale: 1, background: 'white', samples: 4, supersample: k}));
                    out[t].push(t === 'on' ? S.viewer.raytrace.lastExport.supersample : S.viewer.state.lastSupersample); } }
                return out; }""")

            def box(u):
                y, x_ = np.nonzero(np.abs(img(u) - 255).max(-1) > 30)
                return np.array([x_.min(), y.min(), x_.max(), y.max()])
            for t, (u1, k1, u2, k2) in ss.items():
                assert (k1, k2) == (1, 2) and img(u1).shape == img(u2).shape, (t, k1, k2)
                assert np.abs(box(u1) - box(u2)).max() <= 3, (t, box(u1), box(u2))
            # the page's own export at a fixed size below the viewport (drawn at k x that size, then averaged down)
            ex = pg.evaluate("""async () => { const C = window.celerisStudio, out = {};
                for (const t of [false, true]) { out[t] = [];
                  for (const k of [1, 2]) { out[t].push(await C.exportPng({width: 480, height: 270, samples: 4, background: 'white',
                      supersample: k, trace: t, download: false}));
                    out[t].push(!!(C.scene.lastExport && C.scene.lastExport.traced)); } }
                return out; }""")
            for t, (u1, r1, u2, r2) in ex.items():
                assert img(u1).shape[:2] == img(u2).shape[:2] == (270, 480), (t, img(u1).shape, img(u2).shape)
                assert r1 == r2 == (t == "true"), (t, r1, r2)
                assert np.abs(box(u1) - box(u2)).max() <= 3, (t, box(u1), box(u2))
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)
    # a saved scene with a placement renders from Python (render.py: the standalone view draws it with studioscene.js)
    from celeris import render
    info = {}
    try:
        out = render.render(P, {"version": viewspec.SPEC_VERSION, "render_mode": "cellular", "objects": [
            {"placement": str(j.id), "palette": "cellular", "slab": {"axis": "z", "thick_a": 150}}]},
            str(tmp_path / "placed.png"), width=320, height=200, browser="software", info=info, samples=2)
        x = np.asarray(Image.open(out).convert("RGB"), float)
        assert x.shape == (200, 320, 3) and float((np.abs(x - 255).max(-1) > 30).mean()) > 0.002, info
    finally:
        render.close()


def test_a_binned_segmentation_file_lands_on_the_tomograms_voxels():
    """A segmentation made on the tomogram binned 2 or 4 times (a file with its own voxel size): its surface and the
    distances to it are where the full-size segmentation's are. Centring the coarse grid by n // 2 placed it half a
    tomogram voxel off on every axis (5 A at 10 A voxels; 15 A at bin 4)."""
    from celeris import placeseg as ps
    nz, ny, nx, A = 32, 48, 64, 10.0
    U = dict(name="t", shape=(nz, ny, nx), apix=A, origin_a=[-(nx // 2) * A, -(ny // 2) * A, -(nz // 2) * A + 70.0])
    c = np.array([27.5, 19.5, 15.5])                                    # (x, y, z voxels: on a corner of the bin-4 blocks)
    z, y, x = np.mgrid[:nz, :ny, :nx]
    lab = (((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) < 8.0 ** 2).astype(np.int32)
    want = np.asarray(U["origin_a"]) + c * A
    assert np.allclose(ps.frame(lab.shape, A, U), U["origin_a"])        # the same grid: the tomogram's origin
    for b in (2, 4):
        coarse = ps.binned(lab, b)
        o = ps.frame(coarse.shape, b * A, U)
        m = ps.surfaces(coarse, b * A, o, bins=(1,))[0]
        assert np.abs(m["V"].mean(0) - want).max() < 1.0, (b, m["V"].mean(0) - want)
        d = ps.distances(coarse, b * A, o, np.array([want, want + [200.0, 0, 0]]), b=1)
        assert d[0] == 0.0 and abs(d[1] - (200.0 - 8 * A)) <= b * A
    # a volume of its own at the coarser pixel, centred like the tomogram (seg_grid centred): voxel n // 2 on N // 2
    assert np.allclose(ps.frame(lab.shape, A, U, grid="centred"), U["origin_a"])
    for b, shape in ((2, (16, 24, 32)), (4, (8, 12, 16)), (2, (17, 25, 33))):
        o = ps.frame(shape, b * A, U, grid="centred")
        centre = o + np.array(shape[::-1]) // 2 * b * A
        assert np.allclose(centre, np.asarray(U["origin_a"]) + np.array([nx // 2, ny // 2, nz // 2]) * A)
    assert np.allclose(ps.frame((16, 24, 32), 20.0, U, grid="centred") - ps.frame((16, 24, 32), 20.0, U), -5.0)
    with pytest.raises(ValueError, match="binned, centred"):
        ps.frame((16, 24, 32), 20.0, U, grid="other")
    # a MembraneSegment job's labels (their reconstruction's z offset known): that grid's own centre, as before
    assert np.allclose(ps.frame((16, 24, 32), 20.0, U, 70.0), [-320.0, -240.0, -160.0 + 70.0])


def test_membrane_labels_without_a_known_z_offset_stay_on_their_reconstructions_grid(tmp_path, monkeypatch):
    """seg_grid is for segmentation files: a MembraneSegment job's labels whose z offset is not known are placed on
    their reconstruction's centred grid, whatever seg_grid says (they took the binned-file rule)."""
    from types import SimpleNamespace
    from celeris import placeseg as ps
    seen = []
    real = ps.frame
    monkeypatch.setattr(ps, "frame", lambda *a, **k: seen.append(a[4] if len(a) > 4 else k.get("grid")) or real(*a, **k))
    monkeypatch.setattr(ps, "surfaces", lambda *a, **k: [])
    monkeypatch.setattr(ps, "read_labels", lambda p, level=0.5: (np.zeros((16, 24, 32), np.int32), 20.0, "labels"))
    U = dict(name="t", shape=(32, 48, 64), apix=10.0, origin_a=[-320.0, -240.0, -160.0])
    for kind, want in (("membranes", "centred"), ("file", "binned")):
        monkeypatch.setattr(ps, "sources", lambda P, refs, units, kind=kind: [
            dict(key="s0", label="x", kind=kind, ref="7", files={"t": "x.mrc"}, z_offset_a={})])
        seen.clear()
        ps.build(None, SimpleNamespace(data_path=str(tmp_path)), ["7"], {"t": U}, {}, log=lambda *a: None,
                 grid="binned")
        assert seen == [want], (kind, seen)
