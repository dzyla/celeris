# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The standalone 3D view and render.py: the view spec checked and completed (viewspec.normalize, pure Python), the spec
resolved against a project (view_api.resolve: a job's map, its local-resolution / mask companions, a model job's trace
and contour, a model file placed on a map), the view-only dashboard's routes (no queue, nothing written into the
project), and - when playwright and its Chromium are installed - a tiny synthetic map and model rendered to PNGs."""
import json
import os

import numpy as np
import pytest

from celeris import viewspec


def test_normalize_defaults_and_forms():
    sp = viewspec.normalize({"map": 48})
    assert sp["maps"] == [{"job": "48"}] and sp["model"] is None
    assert sp["level"] == "default" and sp["style"] == "default" and sp["size"] == 256 and sp["dust"] is True
    assert set(sp) == set(viewspec.KEYS)
    sp = viewspec.normalize({"maps": ["25:2", "jobs/003_x/maps/j003_map.mrc", {"job": 7, "which": "sharpened", "level": "3sigma",
                                                                                "color": "#AABBCC"}],
                             "level": 0.02, "style": "Paper", "background": "white",
                             "camera": {"axis": "z", "turn_deg": [0, 30, 0], "zoom": 1.5}, "map_by_model": True})
    assert sp["maps"][0] == {"job": "25:2"} and sp["maps"][1] == {"path": "jobs/003_x/maps/j003_map.mrc"}
    assert sp["maps"][2] == {"job": "7", "which": "sharpened", "level": {"sigma": 3.0}, "color": "#aabbcc"}
    assert sp["level"] == 0.02 and sp["style"] == "paper" and sp["camera"]["axis"] == "z"
    assert sp["map_by_model"] == {"on": True, "radius": 4.0}
    assert viewspec.level_of({"sigma": 2}) == {"sigma": 2.0} and viewspec.level_of("2.5 σ") == {"sigma": 2.5}
    assert viewspec.level_of("0.1") == 0.1 and viewspec.level_of("default") == "default"
    q = viewspec.normalize({"model": "54", "camera": {"quat": [0, 0, 0, 2], "residue": "A:161"}})["camera"]
    assert q["quat"] == [0, 0, 0, 1.0] and q["residue"] == "A:161"
    assert viewspec.normalize(json.dumps({"model": {"path": "models/x.cif", "map": "jobs/1_a/maps/j001_map.mrc"}}))["model"]["path"]
    assert viewspec.normalize({"maps": ["1"], "colour_by": "q", "bg": "transparent"})["color_by"] == "q"


@pytest.mark.parametrize("bad, why", [
    ({}, "nothing to show"),
    ({"maps": ["1"], "styl": "paper"}, "did you mean 'style'"),
    ({"maps": ["1"], "lighting": "dim"}, "lighting"),
    ({"maps": ["1"], "size": 200}, "size"),
    ({"maps": ["1"], "camera": {"quat": [0, 0, 0, 1], "axis": "z"}}, "not both"),
    ({"maps": ["1"], "camera": {"residue": "A:5"}}, "needs a model"),
    ({"maps": ["1"], "colors": {"base": "red"}}, "#rrggbb"),
    ({"maps": [str(i) for i in range(9)]}, "at most 8"),
    ({"maps": ["1"], "level": "high"}, "not a level"),
])
def test_normalize_refuses(bad, why):
    with pytest.raises(ValueError, match=why):
        viewspec.normalize(bad)
    out = viewspec.normalize(dict(bad, maps=bad.get("maps") or ["1"]), strict=False)
    assert "_problems" in out or why == "nothing to show"


@pytest.mark.parametrize("bad, why", [
    ({"maps": ["1"], "raytrace": "best"}, "raytrace.quality"),
    ({"maps": ["1"], "raytrace": {"smples": 8}}, "did you mean 'samples'"),
    ({"maps": ["1"], "raytrace": {"samples": 0}}, "raytrace.samples"),
    ({"maps": ["1"], "raytrace": {"lights": "disco"}}, "raytrace.lights"),
    ({"maps": ["1"], "raytrace": {"look": "modern"}}, "only 'classic'"),
    ({"maps": ["1"], "graphics": {"expsure": 1}}, "did you mean 'exposure'"),
    ({"maps": ["1"], "graphics": {"fov": 400}}, "graphics.fov"),
    ({"maps": ["1"], "camera": {"fov_deg": 1}}, "camera.fov_deg"),
    ({"maps": ["1"], "camera": {"projection": "fisheye"}}, "camera.projection"),
])
def test_raytrace_and_graphics_keys_refuse(bad, why):
    with pytest.raises(ValueError, match=why):
        viewspec.normalize(bad)


def test_raytrace_and_graphics_keys():
    """rt-quality: raytrace (a quality, true, or a dict of the tracer's options) and graphics become volume.js
    setGraphics keys; normalising twice gives the same spec (render.py passes a normalised spec to the page, which
    normalises again); the camera's lens keys; render's samples / rt_quality over a spec."""
    n = viewspec.normalize
    assert n({"maps": ["1"]})["raytrace"] is False and n({"maps": ["1"]})["graphics"] == {}
    assert n({"maps": ["1"], "raytrace": True})["raytrace"] == {"raytrace": "progressive", "rtQuality": "figure", "rtSamples": 128}
    assert n({"maps": ["1"], "raytrace": "poster"})["raytrace"]["rtSamples"] == 1024
    rt = n({"maps": ["1"], "raytrace": {"samples": 300, "lights": "Sun", "material": "matte", "tone": "exponential",
                                        "denoise": 0.5, "ao_radius_a": 12, "ao_strength": 0.7, "bounces": 2, "qmc": False}})["raytrace"]
    assert rt == {"raytrace": "progressive", "rtLights": "sun", "rtTone": "exponential", "rtRoughness": 1.0, "rtReflectivity": 0.0,
                  "rtSamples": 300, "rtBounces": 2, "rtDenoise": 0.5, "rtAoRadius": 12.0, "rtAoStrength": 0.7, "rtQmc": False}
    cl = n({"maps": ["1"], "raytrace": {"look": "classic"}})["raytrace"]
    assert cl["rtLights"] == "key_dome" and cl["rtDenoise"] == 0 and cl["rtQmc"] is False and cl["rtRoughness"] == 0.55
    sp = n({"maps": ["1"], "raytrace": "preview", "graphics": {"exposure": 0.4, "rtLights": "soft", "outlineColor": "#0E1014"},
            "camera": {"fov_deg": 20, "projection": "orthographic"}})
    assert sp["graphics"] == {"exposure": 0.4, "rtLights": "soft", "outlineColor": "#0e1014"}
    assert sp["camera"] == {"fov_deg": 20.0, "projection": "orthographic"}
    again = n({k: v for k, v in sp.items() if v not in (None, [], {})})
    assert again["raytrace"] == sp["raytrace"] and again["graphics"] == sp["graphics"] and again["camera"] == sp["camera"]


def test_graphics_keys_match_the_viewer():
    """Every numeric setting volume.js bounds (GRAPHICS_RANGES) and every choice (GRAPHICS_CHOICES) is a spec graphics key
    with the same range / choices, so a spec reaches each viewer setting."""
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("node"):
        pytest.skip("needs node")
    js = Path(viewspec.__file__).parent / "web/volume.js"
    src = ("global.window = {}; require(process.argv[1]); const G = window.CelerisVolume; "
           "process.stdout.write(JSON.stringify({r: G.GRAPHICS_RANGES, c: G.GRAPHICS_CHOICES, d: Object.keys(G.GRAPHICS_DEFAULTS)}));")
    d = json.loads(subprocess.run(["node", "-e", src, str(js)], capture_output=True, text=True, timeout=20, check=True, encoding="utf-8").stdout)
    for k, (lo, hi) in d["r"].items():
        assert tuple(viewspec.GRAPHICS[k]) == (lo, hi), k
    for k, ch in d["c"].items():
        if k == "rtBounces":
            assert viewspec.GRAPHICS[k] == (1, 2)
        else:
            assert set(viewspec.GRAPHICS_CHOICES[k]) == set(ch), k
    covered = set(viewspec.GRAPHICS) | set(viewspec.GRAPHICS_CHOICES)
    assert set(d["d"]) <= covered, set(d["d"]) - covered


def test_masked_map_corners_are_not_noise():
    """A masked map whose outside kept ~1e-5 (resampled by an alignment) gets percent-of-peak levels, not a '5 sigma' of
    that residue (~0: PlaceMolecules drew every copy as the mask's sphere); real noise keeps sigma levels."""
    from celeris import gallery
    rng = np.random.default_rng(0)
    corners = rng.normal(0, 1e-5, 4000)
    inside = np.concatenate([corners, rng.normal(0, 0.01, 20000)])        # the map: its density spread far above the corners
    lv, dflt, _ = gallery._noise_levels(corners, 0.05, inside)             # surface rule 2 (the map given)
    assert dflt == "20%" and abs(lv["20%"] - 0.01) < 1e-9
    lv, dflt, _ = gallery._noise_levels(corners, 0.05)                     # rule 1 (old jobs: no map): sigma levels, as before
    assert dflt == "5σ"
    noise = rng.normal(0, 0.01, 4000)                                      # peak = 10 sigma: a real map's noise
    lv, dflt, _ = gallery._noise_levels(noise, 0.1, np.concatenate([noise, rng.normal(0, 0.012, 20000)]))
    assert dflt == "5σ"


def test_help_lists_every_key():
    t = viewspec.help_text()
    assert all(k in t for k in viewspec.KEYS)


def _blob(n=48, centres=((0, 0, 0),), s=4.0):
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) - n / 2
    return sum(np.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s * s)) for c in centres).astype(np.float32)


def _project(tmp_path):
    """A project with a Refine3D-like map job (map, mask, local resolution) and a FitModel-like model job on it."""
    from celeris import modelval as mv
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Refine3D", {})
    v = _blob(48, ((0, 0, 0), (0, 0, 10)))
    prj.write_mrc(j.out("map.mrc"), v, 2.0)
    prj.write_mrc(j.out("mask.mrc"), (v > 0.1).astype(np.float32), 2.0)
    prj.write_mrc(j.out("localres.mrc"), np.full_like(v, 6.0), 2.0)
    prj.set_status(j, "finished", {})
    k = 5
    xyz = np.array([[48.0, 48.0, 48.0], [52.0, 48.0, 48.0], [48.0, 52.0, 48.0], [48.0, 48.0, 52.0], [50.0, 50.0, 56.0]])
    m = mv.Model(xyz=xyz, element=np.array(["C"] * k), b=np.full(k, 20.0, np.float32), occ=np.ones(k, np.float32),
                 name=np.array(["CA"] * k), resname=np.array(["ALA"] * k), chain=np.array(["A"] * k),
                 resseq=np.array([str(i + 1) for i in range(k)]), het=np.zeros(k, bool))
    f = prj.new_job("FitModel", {})
    os.makedirs(os.path.join(prj.root, "models"), exist_ok=True)
    mv.write_pdb(os.path.join(prj.root, "models", "frag.pdb"), m)
    mv.write_trace(f.out("model_trace.json"), m, 2.0, (0.0, 0.0, 0.0), prj.rel(j.find("map.mrc")))
    prj.set_status(f, "finished", {"contour": 0.2})
    return prj, j, f


def test_resolve_and_routes(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import view_api, webapp
    prj, j, f = _project(tmp_path)
    r = view_api.resolve(prj, {"maps": [str(j.id)], "localres": True})
    m = r["maps"][0]
    assert m["path"].endswith("j001_map.mrc") and m["localres"].endswith("localres.mrc") and m["mask"].endswith("mask.mrc")
    r = view_api.resolve(prj, {"model": str(f.id)})
    assert r["maps"][0]["path"] == m["path"] and r["model"]["contour"] == 0.2 and r["model"]["query"] == f"job={f.id}"
    r = view_api.resolve(prj, {"model": "models/frag.pdb", "maps": [str(j.id)]})
    t = view_api.trace(prj, path="models/frag.pdb", map=r["maps"][0]["path"])
    assert t["n_atoms"] == 5 and abs(t["xyz"][0] - 24.0) < 0.01           # voxel = (x - origin) / apix
    with pytest.raises(ValueError, match="no job"):
        view_api.resolve(prj, {"maps": ["99"]})
    with pytest.raises(ValueError, match="has no"):
        view_api.resolve(prj, {"maps": [{"job": str(j.id), "which": "sharpened"}]})
    before = sorted(os.listdir(prj.root))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    try:
        c = TestClient(app)
        H = {"x-celeris-project": prj.root}
        assert "/web/view.js" in c.get("/view").text
        assert c.get("/web/view.js").status_code == 200
        res = c.post("/api/project/view/resolve", json={"spec": {"model": str(f.id)}}, headers=H).json()
        assert res["model"]["job"] == f.name
        assert c.get("/api/project/view/trace?" + res["model"]["query"], headers=H).json()["n_atoms"] == 5
        assert c.post("/api/project/view/resolve", json={"spec": {"maps": ["1"], "styl": 1}}, headers=H).status_code == 400
        vol = c.get("/api/project/volume", params=dict(path=res["maps"][0]["path"], size=96), headers=H)
        assert vol.status_code == 200
        assert not os.path.exists(os.path.join(prj.root, "data", "001", "volumes"))   # view-only: no payload cache on disk
        assert sorted(os.listdir(prj.root)) == before
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)



def test_view_only_open_writes_no_map_rows(tmp_path):
    """A view-only dashboard (render.py) opening a project whose finished jobs are not in the map catalog yet leaves
    the catalog as it was: the open's mapcatalog.sync thread runs only on a full dashboard (the viewer resolves map
    files by job, not through the catalog), so no map rows are written and no project.db-wal / -shm is left behind."""
    import hashlib
    import sqlite3
    import threading
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, j, f = _project(tmp_path)
    db = os.path.join(prj.root, "project.db")
    con = sqlite3.connect(db)
    with con:
        con.execute("DELETE FROM maps")
        con.execute("DELETE FROM maps_indexed")
    con.close()
    assert not os.path.exists(db + "-wal") and not os.path.exists(db + "-shm")
    digest = hashlib.sha256(open(db, "rb").read()).hexdigest()
    before = sorted(os.listdir(prj.root))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    try:
        c = TestClient(app)
        H = {"x-celeris-project": prj.root}
        res = c.post("/api/project/view/resolve", json={"spec": {"maps": [str(j.id)]}}, headers=H)
        assert res.status_code == 200 and res.json()["maps"][0]["path"].endswith("j001_map.mrc")
        for t in threading.enumerate():
            if t.name in ("project-opened", "project-summaries"):
                t.join(30)
        assert sorted(os.listdir(prj.root)) == before
        assert hashlib.sha256(open(db, "rb").read()).hexdigest() == digest
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            assert con.execute("SELECT COUNT(*) FROM maps").fetchone()[0] == 0
        finally:
            con.close()
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)

def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_render_pngs(tmp_path):
    from PIL import Image
    from celeris import render
    prj, j, f = _project(tmp_path)
    try:
        info = {}
        p = render.render(prj.root, {"maps": [str(j.id)], "style": "paper", "background": "white"}, out=str(tmp_path / "map.png"),
                          width=300, height=200, browser="software", info=info)
        img = np.asarray(Image.open(p).convert("RGB")).astype(int)
        assert img.shape == (200, 300, 3) and info["renderer"] == "software"
        assert (img.sum(2) == 765).mean() > 0.5 and (img.sum(2) < 600).mean() > 0.01     # white around a drawn map
        rt = render.render(prj.root, {"maps": [str(j.id)], "style": "paper", "background": "white"}, out=str(tmp_path / "rt.png"),
                           width=160, height=120, browser="software", info=info, samples=4)          # path traced (rt-quality)
        im2 = np.asarray(Image.open(rt).convert("RGB")).astype(int)
        assert info["raytrace"]["samples"] == 4 and not info["raytrace"]["reason"], info["raytrace"]
        assert (im2.sum(2) < 600).mean() > 0.01 and (im2.sum(2) == 765).mean() > 0.3
        p2 = render.render(prj.root, {"model": str(f.id), "background": "transparent", "camera": {"axis": "z"}},
                           out=str(tmp_path / "model.png"), width=256, browser="software", info=info)
        a = np.asarray(Image.open(p2))
        assert a.shape == (256, 256, 4) and (a[..., 3] == 0).any() and (a[..., 3] == 255).any()
        assert info["residues"] == 5 and info["level"] == 0.2 and not info["page_errors"]       # the job's contour
        render.render(prj.root, {"model": str(f.id), "model_mode": "sticks", "map_by_model": True, "camera": {"residue": "A:3"}},
                      out=str(tmp_path / "focus.png"), width=128, browser="software", info=info)
        assert not info["warnings"] and not info["page_errors"]
        # a residue in focus with a transparent map, path traced: traced (it fell back to the regular renderer silently
        # before rt-quality), the sticks and the see-through map both drawn
        fr = render.render(prj.root, {"model": str(f.id), "model_mode": "sticks", "surface": "transparent", "transparency": 0.6,
                                      "camera": {"residue": "A:3"}, "background": "white"},
                           out=str(tmp_path / "focus_rt.png"), width=160, height=120, browser="software", info=info, samples=6)
        assert info["raytrace"]["samples"] == 6 and not info["raytrace"]["reason"] and not info["warnings"], info["raytrace"]
        im3 = np.asarray(Image.open(fr).convert("RGB")).astype(int)
        assert (im3.sum(2) < 700).mean() > 0.02 and len({tuple(x) for x in im3.reshape(-1, 3)[::7]}) > 30
        # an export larger than the tracer allows is refused, not cut silently (16 M pixels: 5000 x 5000 is 25 M)
        with pytest.raises(RuntimeError, match="limited to"):
            render.render(prj.root, {"maps": [str(j.id)]}, out=str(tmp_path / "huge.png"), width=5000, height=5000,
                          browser="software", samples=1)
        assert "spec=" in render.view_url(prj.root, {"maps": [str(j.id)]})
    finally:
        render.close()
