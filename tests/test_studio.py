# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio (studio.py, studio_api.py, web/studio.html + studio.js + studioscene.js): a Studio scene's view spec checked
and round-tripped (viewspec objects, reps, labels, distances, interface, graphics), a scene resolved against a project
(the frame: a visible map, else the models' molecular surface; every model joined into one trace on the frame's grid),
the interfaces payload of a two-chain model with a known salt bridge / hydrogen bond (atoms as trace indices), the routes
(changing ones in access.ROUTES, a view-only server writes nothing into the project), `celeris studio` targets, and - when
playwright and its Chromium are installed - the page in a browser: a model without a map, with a map, the map hidden,
and an export that is not black."""
import base64
import io
import json
import os
import shutil

import numpy as np
import pytest

from celeris import studio, viewspec
import jsparts
import volumejs
from test_interfaces import _pair

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"


SCENE = {"objects": [{"model": {"path": "models/pair.pdb"}, "style": "cartoon", "color_by": "chain"},
                     {"map": {"path": "uploads/pair_map.mrc"}, "visible": False, "level": {"sigma": 2},
                      "surface": "transparent", "zone": {"select": "A:10", "radius": 3}}],
         "reps": [{"select": "A:11", "style": "ball"}, {"select": "B:21", "style": "spheres", "color": "#de6fb6"}],
         "labels": [{"select": "A:10"}, {"select": "B", "text": "chain B"}],
         "distances": [{"a": "A:11:CD1", "b": "B:21:CD1"}],
         "interface": {"object": 0, "a": "A", "b": "B"},
         "graphics": {"raytrace": "progressive", "rtSamples": 128}, "render_mode": "figure",
         "camera": {"quat": [0, 0, 0, 1], "dist": 0.8, "pan": [0, 0], "center": [0.01, 0, 0]}}


def _project(tmp_path):
    """A project with a two-chain model (a Lys - Asp salt bridge across chains A / B) in models/ and a map of it."""
    from celeris import interfaces as ifc
    from celeris.importmap import _write
    from celeris.interfacejob import surface_map
    from celeris.modelval import write_pdb
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    os.makedirs(os.path.join(prj.root, "uploads"))
    m = _pair()
    write_pdb(os.path.join(prj.root, "models", "pair.pdb"), m)
    A = ifc.Atoms(m)
    vol, sp, origin = surface_map(A.xyz[A.heavy], A.radius[A.heavy] * 1.3, 1.0, k=1.0, dev="cpu")
    _write(os.path.join(prj.root, "uploads", "pair_map.mrc"), vol, sp, origin)
    return prj


def test_scene_spec_round_trip():
    sp = viewspec.normalize(SCENE)
    assert sp["objects"][0] == {"type": "model", "source": {"path": "models/pair.pdb"}, "name": "", "visible": True,
                                "color": None, "transparency": None, "style": "cartoon", "color_by": "chain"}
    assert sp["objects"][1]["level"] == {"sigma": 2.0} and sp["objects"][1]["zone"] == {"select": "A:10", "radius": 3.0}
    # (unversioned: an old scene - its atom styles replaced the cartoon, as they are drawn still: viewspec version 10)
    assert sp["reps"][1] == {"select": "B:21", "style": "spheres", "color": "#de6fb6", "cartoon": False}
    assert sp["interface"] == {"object": 0, "a": "A", "b": "B", "residues": True, "bonds": True, "lengths": True, "full_residues": True}
    now = viewspec.normalize(dict(SCENE, version=viewspec.SPEC_VERSION))
    assert now["reps"][1] == {"select": "B:21", "style": "spheres", "color": "#de6fb6"} and "full_residues" not in now["interface"]
    assert sp["graphics"] == {"raytrace": "progressive", "rtSamples": 128} and sp["render_mode"] == "manuscript_traced"   # (figure: its old name)
    # the normalised spec (what the page saves, camera included) normalises to itself: a scene reopens exactly
    assert viewspec.normalize(sp) == sp
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(sp)))) == sp
    # a fetched entry by id; aliases
    o = viewspec.normalize({"objects": [{"model": {"pdb": "7a4m"}}, {"map": {"emdb": "EMD-11638"}, "colour": "#AABBCC"}]})["objects"]
    assert o[0]["source"] == {"pdb": "7A4M"} and o[1]["source"] == {"emdb": "11638"} and o[1]["color"] == "#aabbcc"


# every render setting the Studio's Render tab writes (viewer graphics: all of viewspec.GRAPHICS and GRAPHICS_CHOICES)
ALL_GRAPHICS = {"quality": "ultra", "ao": 0.8, "radius": 1.5, "shadow": 0.4, "softness": 2.0, "azimuth": -40.0, "elevation": 60.0,
                "ambient": 1.1, "key": 0.7, "specular": 0.2, "outlineWidth": 2.2, "outlineSensitivity": 0.006,
                "outlineColor": "#102030", "outlineTint": 0.5, "dof": 0.3, "focus": -0.2, "focusRange": 0.3, "focusA": -4.0, "focusRangeA": 12.0, "blur": 4.0, "fog": 0.2,
                "fogStart": -0.4, "exposure": 0.45, "contrast": 1.05, "saturation": 0.9, "fov": 30.0,
                "projection": "orthographic", "raytrace": "progressive", "rtQuality": "custom", "rtSamples": 256,
                "rtBounces": 2, "rtDenoise": 0.6, "rtLights": "soft", "rtTone": "filmic", "rtRoughness": 0.5,
                "rtReflectivity": 0.04, "rtLightSize": 0.25, "rtEnvironment": 1.2, "rtAoRadius": 12.0, "rtAoStrength": 0.9,
                "rtQmc": False, "rtFill": 2.0, "rtRim": 0.5, "rtEnv": "sunset", "rtEnvStrength": 1.4, "rtFloor": "catcher",
                "rtFloorY": -1.2, "bloom": 0.15, "bgGradient": "#202838", "meshLayers": "front",
                "rtCloud": "alone", "rtCloudDensity": 2.5, "rtCloudLo": 0.25, "rtCloudHi": 1.5, "rtCloudColor": "#c0d0e0", "rtCloudG": 0.3,
                "rtHaze": "on", "rtHazeDensity": 0.6, "rtHazeColor": "#fff0dc", "rtHazeG": 0.5,
                "rtSpecks": "on", "rtSpeckAmount": 0.8, "rtSpeckSize": 3, "rtSpeckUnit": "px", "rtSpeckGlow": 0.7,
                "rtSpeckBright": 2, "rtSpeckColor": "#ffd9a0", "rtSpeckSpread": "shell", "rtSpeckSeed": 7, "rtSpeckLight": 4.5}


def test_render_settings_round_trip():
    """Every render setting of the Render tab (a preset, the scene's own settings over it, per-object finishes, chain
    colours, the export) is checked, kept and normalises to itself: a saved scene renders the same picture."""
    assert set(ALL_GRAPHICS) == set(viewspec.GRAPHICS) | set(viewspec.GRAPHICS_CHOICES)
    src = dict(SCENE, render_mode="publication", lighting="full", outlines=True, material="flat", look="dim_rim", fog=0.3,
               chain_colors="okabe_ito", colors={"bg": "#FAFAFA", "base": "#7fa6cf"}, background="transparent",
               graphics=ALL_GRAPHICS, export={"width": 2102, "height": 1401, "dpi": 600, "samples": 512, "fit": False},
               version=viewspec.SPEC_VERSION)                  # (the volumetric media: version 6 on, specks 11)
    src["objects"] = [dict(SCENE["objects"][0], roughness=0.25, reflectivity=0.08), dict(SCENE["objects"][1], roughness=1)]
    sp = viewspec.normalize(src)
    assert sp["graphics"] == dict(ALL_GRAPHICS, outlineColor="#102030")
    assert (sp["render_mode"], sp["lighting"], sp["outlines"], sp["material"], sp["look"], sp["fog"]) == \
        ("publication", "full", True, "flat", "dim_rim", 0.3)
    assert sp["chain_colors"] == "okabe_ito" and sp["colors"] == {"bg": "#fafafa", "base": "#7fa6cf"}
    assert sp["export"] == {"width": 2102, "height": 1401, "dpi": 600, "samples": 512, "fit": False}
    assert sp["objects"][0]["roughness"] == 0.25 and sp["objects"][0]["reflectivity"] == 0.08
    assert sp["objects"][1]["roughness"] == 1.0 and "reflectivity" not in sp["objects"][1]
    assert viewspec.normalize(sp) == sp
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(sp)))) == sp
    # unset: no keys of their own (older scenes normalise as before; material / look are the preset's)
    plain = viewspec.normalize(dict(SCENE, version=viewspec.SPEC_VERSION))
    assert plain["chain_colors"] is None and plain["export"] == {} and plain["material"] is None and plain["look"] is None
    assert "roughness" not in plain["objects"][0]
    # a PNG's print resolution (render.py png_dpi; studio.js pngDpi writes the same chunk)
    from PIL import Image
    from celeris.render import png_dpi
    b = io.BytesIO()
    Image.new("RGB", (8, 6)).save(b, "PNG")
    im = Image.open(io.BytesIO(png_dpi(png_dpi(b.getvalue(), 300), 600)))
    assert im.size == (8, 6) and round(im.info["dpi"][0]) == 600


# compact() of a scene saved before the Render tab (normalize + compact of that version): material / look were defaulted then
OLD_SCENE = {"camera": {"quat": [0.0, 0.0, 0.0, 1.0], "dist": 0.8}, "graphics": {"raytrace": "progressive", "rtSamples": 64},
             "objects": [{"type": "model", "source": {"path": "models/pair.pdb"}, "name": "", "visible": True, "color": None,
                          "transparency": None, "style": "cartoon", "color_by": "chain"}], "render_mode": "coot"}


def test_old_scenes_keep_their_look():
    """A scene saved before the Render tab (no version) keeps the soft / bright model it was drawn with, whatever its
    preset names now (coot's own is matte / coot); a scene of this version leaves them to its preset, and both forms
    normalise to themselves."""
    old = viewspec.normalize(json.loads(json.dumps(OLD_SCENE)))
    assert (old["material"], old["look"], old["version"]) == ("soft", "bright", viewspec.SPEC_VERSION)
    assert viewspec.normalize(old) == old and viewspec.normalize(studio.compact(old)) == old
    new = viewspec.normalize(dict(OLD_SCENE, version=viewspec.SPEC_VERSION))
    assert (new["material"], new["look"]) == (None, None)
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(new)))) == new
    own = viewspec.normalize(dict(OLD_SCENE, material="full"))          # (an old scene's own choice is kept)
    assert (own["material"], own["look"]) == ("full", "bright")
    # every unversioned scene is migrated, whatever its preset's name (the old normaliser took any name: 'cartoon' too)
    cart = viewspec.normalize(dict(OLD_SCENE, render_mode="cartoon"))
    assert (cart["material"], cart["look"]) == ("soft", "bright")


def _studio_js(body):
    """JS with V = volume.js, SS = studioscene.js (no DOM: their pure parts) and PNG helpers; returns a JSON value."""
    web = os.path.join(os.path.dirname(studio.__file__), "web")
    src = ("global.window = {}; require(process.argv[1]); window.CelerisModelGeom = require(process.argv[2]); "
           "require(process.argv[3]); const V = window.CelerisVolume, SS = window.CelerisStudioScene; "
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8')); "
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    import subprocess
    if shutil.which("node") is None:            # (callers in other files have no skip mark of their own)
        pytest.skip("needs node")
    r = subprocess.run(["node", "-e", src, volumejs.bundle(), os.path.join(web, "modelgeom.js"), jsparts.bundle("studioscene.js")],
                       input=json.dumps(getattr(_studio_js, "data", None)), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_quality_and_raytrace_layers():
    """A trace quality chosen over a preset gives that quality's samples / bounces / denoiser (the preset's own values
    are under it, not over it); a spec's raytrace goes over its graphics; the scene's own samples over a quality."""
    out = _studio_js("""const e = s => SS.effective(s).graphics, pick = g => [g.rtSamples, g.rtBounces, g.rtDenoise];
      return {poster: pick(e({render_mode: 'matte', graphics: {rtQuality: 'poster'}})),
              preview: pick(e({render_mode: 'matte', graphics: {rtQuality: 'preview'}})),
              custom: pick(e({render_mode: 'matte', graphics: {rtQuality: 'custom', rtSamples: 300}})),
              preset: pick(e({render_mode: 'matte'})),
              rt: pick(e({render_mode: 'matte', graphics: {rtSamples: 64}, raytrace: {raytrace: 'progressive', rtSamples: 32}}))};""")
    assert out["poster"] == [1024, 2, 0.5] and out["preview"] == [32, 1, 1]
    assert out["custom"] == [300, 2, 1] and out["preset"] == [128, 2, 1] and out["rt"][0] == 32


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_surface_finish_takes_no_water():
    """The finish volume of molecular surfaces (modelview surfaceAtomKeep): an atom takes part only if its residue has a
    surface's code and is no water (waters make no surface density; studio.py's surface leaves them out) - a water of
    surface A beside surface B's carbon took B's cells."""
    web = os.path.join(os.path.dirname(studio.__file__), "web")
    src = ("global.window = {}; require(process.argv[1]); window.CelerisModelGeom = require(process.argv[2]); require(process.argv[3]);"
           "const T = {n_atoms: 3, element: ['C', 'O', 'C'], res: [0, 1, 2], xyz: new Array(9).fill(0),"
           "  residues: {key: ['A:1:ALA', 'W:2:HOH', 'B:3:ALA'], name: ['ALA', 'HOH', 'ALA'], chain: ['A', 'W', 'B']}};"
           "const keep = window.CelerisModelView.surfaceAtomKeep(T, [5, 5, 9]);"
           "process.stdout.write(JSON.stringify([0, 1, 2].map(keep)));")
    import subprocess
    r = subprocess.run(["node", "-e", src, volumejs.bundle(), os.path.join(web, "modelgeom.js"), jsparts.bundle("modelview.js")],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [True, False, True]        # (the water out; hydrogens: colourZone skips them)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_layers_stay_apart():
    """Graphics and raytrace are separate layers: a saved preview quality over graphics with their own bounces /
    denoiser gives the preview's 32 / 1 / 1 (flattened into one layer: 32 / 2 / 0.2)."""
    out = _studio_js("""const g = SS.effective({render_mode: 'matte', graphics: {rtBounces: 2, rtDenoise: 0.2},
        raytrace: {raytrace: 'progressive', rtQuality: 'preview', rtSamples: 32}}).graphics; return [g.rtSamples, g.rtBounces, g.rtDenoise];""")
    assert out == [32, 1, 1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_map_histogram_is_counted_once():
    """The map panel's histogram and rmsd (studioscene histOf / rmsOf) are counted once per map array: asked again they
    come back as the same counts without a scan (each scan of a 256^3 map was ~45 ms of every change of the scene while
    a map was in it); an array changed in place (a series' frames mixed into it) is counted again."""
    out = _studio_js("""const d = new Uint8Array(64 ** 3); for (let i = 0; i < d.length; i++) d[i] = (i * 7919) % 251;
      const h1 = SS.histOf(d), h2 = SS.histOf(d), sum = h1.reduce((a, b) => a + b, 0), r1 = SS.rmsOf(d, -1, 1);
      let n = 0, m = 0, v = 0; for (const x of d) { n++; m += x; } m /= n; for (const x of d) v += (x - m) ** 2;
      const want = Math.sqrt(v / n) / 255 * 2;
      d.fill(9); const h3 = SS.histOf(d);
      return {same: h1 === h2, sum, n: d.length, r1, want, again: h3 !== h1, nine: h3[9], other: SS.histOf(new Uint8Array(8)) !== h3};""")
    assert out["same"] and out["sum"] == out["n"] and abs(out["r1"] - out["want"]) < 1e-12
    assert out["again"] and out["nine"] == out["n"] and out["other"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_mesh_lines_wait_for_a_dragged_level():
    """The map's mesh lines (volume.js meshSettle) wait while the threshold is dragged (state.levelLive: the last step of
    the panel's slider or histogram; an extraction of a 256^3 map is ~0.2 s, at every step ~5 frames a second) until it
    rests 250 ms, and are made at once when no drag is on (a typed level, a command, undo, an export: levelLive 0)."""
    out = _studio_js("return [V.meshSettle(0, 5000), V.meshSettle(5000, 5000), V.meshSettle(5000, 5168), V.meshSettle(5000, 5250), V.meshSettle(5000, 9000)];")
    assert out == [0, 250, 82, 0, 0]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_within_matches_every_pair():
    """'within d of X' (studioscene within: cells in the box of X's atoms grown by d) marks the same residues as a test of
    every pair of atoms, at several distances, for a mask of one residue and of many, in A and on a voxel grid (apix)."""
    out = _studio_js("""let s = 12345; const rnd = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
      const na = 3000, nr = 600, X = new Float32Array(3 * na), res = new Int32Array(na);
      for (let i = 0; i < na; i++) { res[i] = Math.floor(i / 5); for (let a = 0; a < 3; a++) X[3 * i + a] = 60 * rnd() - 10; }
      const mk = apix => ({n_atoms: na, xyz: X, res, apix, residues: {key: Array.from({length: nr}, (_, r) => 'A:' + r)}});
      const brute = (T, mask, d) => { const out = new Uint8Array(nr), dv = d / (T.apix || 1);
        for (let i = 0; i < na; i++) for (let j = 0; j < na; j++) if (mask[res[j]]) {
          const dx = X[3 * i] - X[3 * j], dy = X[3 * i + 1] - X[3 * j + 1], dz = X[3 * i + 2] - X[3 * j + 2];
          if (dx * dx + dy * dy + dz * dz <= dv * dv) { out[res[i]] = 1; break; } }
        return out; };
      const one = new Uint8Array(nr); one[7] = 1; const many = new Uint8Array(nr); for (let r = 0; r < nr; r += 9) many[r] = 1;
      const bad = [], counts = [];
      for (const apix of [1, 1.3]) for (const mask of [one, many, new Uint8Array(nr)]) for (const d of [2.5, 5, 9]) {
        const T = mk(apix), a = SS.within(T, mask, d), b = brute(T, mask, d);
        counts.push(a.reduce((x, y) => x + y, 0)); if (a.some((v, r) => v !== b[r])) bad.push([apix, d]); }
      return {bad, counts};""")
    assert out["bad"] == [] and max(out["counts"]) > 50 and 0 in out["counts"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_png_dpi_in_the_browser_replaces_resolution():
    """studio.js's PNG resolution (studioscene pngDpi): exactly one pHYs, an older one (96 dpi) replaced, again and again."""
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (5, 4)).save(b, "PNG", dpi=(96, 96))
    _studio_js.data = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    out = _studio_js("return SS.pngDpi(SS.pngDpi(D, 600), 600);")
    _studio_js.data = None
    raw = base64.b64decode(out.split(",", 1)[1])
    assert raw.count(b"pHYs") == 1
    im = Image.open(io.BytesIO(raw))
    assert im.size == (5, 4) and round(im.info["dpi"][0]) == 600


def test_render_arguments_win_over_the_scene(tmp_path, monkeypatch):
    """celeris render's samples / rt_quality go into the spec's top layer (raytrace) over a Studio scene's graphics and
    saved raytrace: samples keep the saved quality's bounces / denoiser (preview + 64 samples: 64 / 1 / 1); a quality
    replaces the saved one with its own samples / bounces / denoiser; the scene's export background stays."""
    from celeris import render
    got = {}

    def shot(page, spec, *a, **k):
        got["spec"] = spec
        import struct
        import zlib
        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 120, 80, 8, 2, 0, 0, 0)) + \
            chunk(b"IDAT", zlib.compress(b"\x00" * (1 + 3 * 120) * 80)) + chunk(b"IEND", b"")
        return "data:image/png;base64," + base64.b64encode(png).decode(), {}
    monkeypatch.setattr(render, "_shot", shot)
    monkeypatch.setattr(render, "serve", lambda root: "http://127.0.0.1:1")
    prj = _project(tmp_path)
    scene = {"objects": [{"model": {"path": "models/pair.pdb"}}], "render_mode": "matte", "version": viewspec.SPEC_VERSION,
             "raytrace": {"quality": "preview"}, "graphics": {"rtBounces": 2, "rtDenoise": 0.2},
             "export": {"width": 120, "height": 80, "samples": 500, "background": "shown"}}

    def eff():
        if not shutil.which("node"):
            return None
        _studio_js.data = got["spec"]
        out = _studio_js("const g = SS.effective(D).graphics; return [g.rtSamples, g.rtBounces, g.rtDenoise];")
        _studio_js.data = None
        return out
    render.render(prj.root, scene, out=str(tmp_path / "a.png"), samples=64)
    assert got["spec"]["graphics"] == {"rtBounces": 2, "rtDenoise": 0.2} and got["spec"]["raytrace"]["rtSamples"] == 64
    assert "samples" not in got["spec"]["export"] and got["spec"]["export"]["background"] == "shown"
    assert eff() in (None, [64, 1, 1])
    render.render(prj.root, scene, out=str(tmp_path / "b.png"), rt_quality="poster")
    assert got["spec"]["raytrace"]["rtQuality"] == "poster" and eff() in (None, [1024, 2, 0.5])
    render.render(prj.root, scene, out=str(tmp_path / "c.png"))            # nothing asked: the scene's own
    assert got["spec"]["export"]["samples"] == 500 and eff() in (None, [32, 1, 1])


@pytest.mark.parametrize("bad, why", [
    ({"objects": [{"model": "1"}], "export": {"background": "pink"}}, "export.background"),
    ({"objects": [{"model": "1"}], "chain_colors": "rainbow"}, "chain_colors"),
    ({"objects": [{"model": "1"}], "export": {"width": 99999}}, "export.width"),
    ({"objects": [{"model": "1"}], "export": {"zoom": 2}}, "export: unknown key"),
    ({"objects": [{"model": "1", "roughness": 0}]}, "roughness"),
    ({"objects": [{"map": "1", "reflectivity": 2}]}, "reflectivity"),
    ({"objects": [{"model": "1"}], "material": "plastic"}, "material"),
    ({"objects": [{"model": "1"}], "graphics": {"rtLights": "disco"}}, "rtLights"),
    ({"maps": ["1"], "chain_colors": "pastel"}, "belong to a Studio scene"),
])
def test_render_settings_refused(bad, why):
    with pytest.raises(ValueError, match=why):
        viewspec.normalize(bad)


@pytest.mark.parametrize("bad, why", [
    ({"objects": [{"model": "1", "map": "2"}]}, "or {'map'"),
    ({"objects": [{"model": "1", "style": "ribbon"}]}, "style"),
    ({"objects": [{"model": "1", "colour_by": "sunset"}]}, "color_by"),
    ({"objects": [{"map": {"pdb": "7A4M"}}]}, "emdb for a map"),
    ({"objects": [{"model": "1"}], "maps": ["2"]}, "not both"),
    ({"objects": [{"model": "1"}], "reps": [{"select": "A:1;drop", "style": "sticks"}]}, "not a selection"),
    ({"objects": [{"model": "1"}], "distances": [{"a": "A:1", "b": "B:2:CA"}]}, "not an atom"),
    ({"objects": [{"map": "1"}], "interface": {"a": "A", "b": "B"}}, "not a model"),
    ({"maps": ["1"], "labels": [{"select": "A:1"}]}, "belong to a Studio scene"),
    ({"objects": [{"model": "1"}], "graphics": {"raytrace": [1]}}, "renderer setting"),
])
def test_scene_spec_refuses(bad, why):
    with pytest.raises(ValueError, match=why):
        viewspec.normalize(bad)


def test_resolve_frames_and_trace(tmp_path):
    prj = _project(tmp_path)
    cache = os.path.join(prj.root, studio.CACHE)
    # a model alone: the molecular surface is the frame (hidden: the model is in cartoon), the trace on its grid
    r = studio.resolve(prj, {"objects": [{"model": "models/pair.pdb"}]}, cache)
    f = r["frame"]
    assert f["kind"] == "surface" and f["hidden"] and f.get("empty") and studio.empty_file(cache, f["key"])   # (no surface made)
    T = r["trace"]
    assert T["n_atoms"] == 25 and len(T["xyz"]) == 75 and T["residues"]["key"][0] == "A:10:LYS"
    assert T["name"][0] == "NZ" and set(T["residues"]["obj"]) == {0} and T["residues"]["b"][0] == 30.0
    assert T["residues"]["hydro"][0] == -3.9 and T["residues"]["entity"] == [1, 1, 2, 2]
    x0 = (np.array(T["xyz"][:3]) * f["apix"]) + np.array(f["origin"])
    assert np.allclose(x0, [0, 0, 0], atol=0.02)                        # NZ at the origin: voxel * apix + origin
    # surface style: the surface shown, on the same grid (the camera keeps its units)
    r2 = studio.resolve(prj, {"objects": [{"model": "models/pair.pdb", "style": "surface"}]}, cache)
    assert not r2["frame"]["hidden"] and r2["frame"]["origin"] == f["origin"] and r2["frame"]["key"] != f["key"]
    # a hidden map stays the frame (hiding it moves nothing); two models joined, the second's chains renamed
    r3 = studio.resolve(prj, SCENE, cache)
    assert r3["frame"]["kind"] == "map" and r3["frame"]["hidden"] and r3["frame"]["path"] == "uploads/pair_map.mrc"
    two = dict(SCENE, objects=[SCENE["objects"][0], {"model": {"path": "models/pair.pdb"}}], interface=None)
    r4 = studio.resolve(prj, two, cache)
    R = r4["trace"]["residues"]
    assert r4["trace"]["n_atoms"] == 50 and R["chain"] == ["A", "A", "B", "B", "A2", "A2", "B2", "B2"]
    assert R["chain0"][4:] == ["A", "A", "B", "B"] and R["obj"] == [0] * 4 + [1] * 4
    assert r4["ranges"][1] == {"object": 1, "atom0": 25, "n_atoms": 25, "res0": 4, "n_res": 4}
    assert max(r4["trace"]["bonds"]) >= 25 and min(r4["trace"]["ca"][2:]) >= 0
    with pytest.raises(ValueError, match="no model file"):
        studio.resolve(prj, {"objects": [{"model": "models/none.pdb"}]}, cache)
    with pytest.raises(ValueError, match="not fetched"):
        studio.resolve(prj, {"objects": [{"model": {"pdb": "1ABC"}}]}, cache)


def test_interfaces_payload(tmp_path):
    """The Lys NZ (chain A) - Asp OD1 (chain B) pair 2.9 A apart: one interface with a hydrogen bond and a salt bridge,
    their atoms as indices of the model's trace (NZ the first atom, OD1 the first of chain B)."""
    prj = _project(tmp_path)
    d = studio.interfaces_of(os.path.join(prj.root, "models", "pair.pdb"))
    assert [m["label"] for m in d["molecules"]] == ["A", "B"] and len(d["interfaces"]) == 1
    f = studio.pick_interface(d, "B", "A")
    assert f is d["interfaces"][0] and f["area"] > 30 and f["n_hbonds"] >= 1 and f["n_salt_bridges"] >= 1
    kinds = {(b["kind"], b["n1"], b["n2"], b["t1"], b["t2"]) for b in f["bonds"]}
    assert ("salt_bridge", "NZ", "OD1", 0, 13) in kinds and ("hbond", "NZ", "OD1", 0, 13) in kinds
    assert all(b["d"] == pytest.approx(2.9, abs=0.01) for b in f["bonds"])
    assert {x["key"] for x in f["residues"]} == {"A:10:LYS", "A:11:LEU", "B:20:ASP", "B:21:LEU"}
    # in a scene: the bonds' atoms shifted into the joined trace (a second model before it)
    two = {"objects": [{"model": "models/pair.pdb"}, {"model": "models/pair.pdb"}], "interface": {"object": 1, "a": "A", "b": "B"}}
    r = studio.resolve(prj, two, os.path.join(prj.root, studio.CACHE))
    g = r["interface"]
    assert g["object"] == 1 and {(b["t1"], b["t2"]) for b in g["bonds"]} == {(25, 38)}
    assert r["trace"]["name"][25] == "NZ" and r["trace"]["name"][38] == "OD1"
    assert [x["label"] for x in r["interfaces"]["list"]] == ["A + B"]
    r = studio.resolve(prj, dict(two, interface={"object": 0, "a": "A", "b": "C"}), os.path.join(prj.root, studio.CACHE))
    assert r["interface"] is None and any("no interface between A and C" in w for w in r["warnings"])


def test_routes_scenes_and_view_only(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import access, webapp
    prj = _project(tmp_path)
    for m, p in (("POST", "/api/project/studio/resolve"), ("POST", "/api/project/studio/interfaces")):
        assert access.ROUTES[(m, p)].perm == "read"
    for p in ("fetch", "scene/save", "scene/delete"):
        assert access.ROUTES[("POST", "/api/project/studio/" + p)].perm == "edit"
    H = {"x-celeris-project": prj.root}
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    try:
        c = TestClient(app)
        assert "/web/studio.js" in c.get("/studio").text and c.get("/web/studioscene.js").status_code == 200
        src = c.get("/api/project/studio/sources", headers=H).json()
        assert [f["path"] for f in src["model_files"]] == ["models/pair.pdb"]
        assert [f["path"] for f in src["map_files"]] == ["uploads/pair_map.mrc"] and not src["view_only"]
        r = c.post("/api/project/studio/resolve", json={"spec": {"objects": [{"model": "models/pair.pdb", "style": "surface"}]}},
                   headers=H).json()
        v = c.get("/api/project/studio/volume", params=dict(key=r["frame"]["key"], size=96), headers=H)
        assert v.status_code == 200 and len(v.content) > 1000
        assert c.get("/api/project/studio/volume", params=dict(key="../../x"), headers=H).status_code == 404
        i = c.post("/api/project/studio/interfaces", json={"source": {"path": "models/pair.pdb"}}, headers=H).json()
        assert i["interfaces"][0]["n_salt_bridges"] >= 1
        assert c.post("/api/project/studio/resolve", json={"spec": {"objects": [{"model": "models/x.pdb"}]}},
                      headers=H).status_code == 400
        # scenes: saved with the camera, reopened as the same spec
        spec = viewspec.normalize(SCENE)
        s = c.post("/api/project/studio/scene/save", json={"name": "fig 1", "spec": spec}, headers=H).json()
        assert s["path"] == "studio/scenes/fig 1.json" and os.path.isfile(os.path.join(prj.root, s["path"]))
        assert c.get("/api/project/studio/scene", params={"name": "fig 1"}, headers=H).json()["spec"] == spec
        assert c.post("/api/project/studio/scene/save", json={"name": "../x", "spec": spec}, headers=H).status_code == 400
        assert [x["name"] for x in c.get("/api/project/studio/sources", headers=H).json()["scenes"]] == ["fig 1"]
        # render.py takes a saved scene file (relative to the project) as its spec
        from celeris import render
        assert render.spec_of("studio/scenes/fig 1.json", prj.root) == spec
        assert c.post("/api/project/studio/scene/delete", json={"name": "fig 1"}, headers=H).json()["ok"]
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
    # a view-only server (render.py's): its surfaces in its work folder, nothing written into the project
    shutil.rmtree(os.path.join(prj.root, "studio"), ignore_errors=True)
    before = _tree(prj.root)
    app = webapp.create(str(tmp_path / "web2"), project_dir=prj.root, view_only=True)
    try:
        c = TestClient(app)
        r = c.post("/api/project/studio/resolve", json={"spec": {"objects": [{"model": "models/pair.pdb"}]}}, headers=H)
        assert r.status_code == 200
        assert c.get("/api/project/studio/volume", params=dict(key=r.json()["frame"]["key"], size=64), headers=H).status_code == 200
        assert c.post("/api/project/studio/fetch", json={"pdb": "1BRS"}, headers=H).status_code == 403
        assert c.post("/api/project/studio/scene/save", json={"name": "x", "spec": SCENE}, headers=H).status_code == 403
        assert _tree(prj.root) == before                    # no file made, changed or removed, at any depth
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def _tree(root):
    """Every file and folder under root with its size and modification time (nested writes and rewrites show)."""
    out = {}
    for d, dirs, files in os.walk(root):
        for n in dirs + files:
            p = os.path.join(d, n)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size if n in files else -1, st.st_mtime_ns)
    return out


def _app(tmp_path, root, name, view_only=True):
    from celeris import webapp
    return webapp.create(str(tmp_path / name), project_dir=root, view_only=view_only)


def _close(app):
    from celeris import webapp
    app.state.stop_loops(5.0)
    if app.state.stop_loops in webapp._running:
        webapp._running.remove(app.state.stop_loops)


def test_tasks_are_kept_apart_by_project_and_server(tmp_path, monkeypatch):
    """The same request body to two servers (two projects, one process) at the same time is two tasks: each
    answers for its own project; a view-only server refuses a fetch before any task (it cannot join a running one)."""
    import threading
    import time
    from fastapi.testclient import TestClient
    pa, pb = _project(tmp_path / "a"), _project(tmp_path / "b")
    calls = []

    def slow(prj, spec, cache, log=None, binary=False):
        calls.append(prj.root)
        time.sleep(1.0)
        return {"root": prj.root}
    monkeypatch.setattr(studio, "resolve", slow)
    fetched = []
    monkeypatch.setattr(studio, "fetch", lambda prj, *a, **k: (time.sleep(1.0), fetched.append(prj.root), {"objects": []})[2])
    A, B = _app(tmp_path, pa.root, "wa", view_only=False), _app(tmp_path, pb.root, "wb")
    try:
        ca, cb = TestClient(A), TestClient(B)
        body = {"spec": {"objects": [{"model": "models/pair.pdb"}]}}
        out = {}
        ta = threading.Thread(target=lambda: out.__setitem__("a", ca.post("/api/project/studio/resolve", json=body, headers={"x-celeris-project": pa.root}).json()))
        ta.start()
        time.sleep(0.3)
        out["b"] = cb.post("/api/project/studio/resolve", json=body, headers={"x-celeris-project": pb.root}).json()
        ta.join()
        assert out["a"]["root"] == pa.root and out["b"]["root"] == pb.root and sorted(calls) == sorted([pa.root, pb.root])
        tf = threading.Thread(target=lambda: ca.post("/api/project/studio/fetch", json={"pdb": "1BRS"}, headers={"x-celeris-project": pa.root}))
        tf.start()
        time.sleep(0.3)
        assert cb.post("/api/project/studio/fetch", json={"pdb": "1BRS"}, headers={"x-celeris-project": pb.root}).status_code == 403
        tf.join()
        assert fetched == [pa.root]
    finally:
        _close(A)
        _close(B)


def test_scene_files_are_written_safely(tmp_path):
    """A scene is written through a temporary file of its own (a planted link at the old fixed temporary
    name is not followed; 16 saves of one name at once all succeed and leave valid JSON, no temporary left); a scenes
    folder that is a link out of the project is refused."""
    import threading
    prj = _project(tmp_path)
    spec = viewspec.normalize(SCENE)
    d = os.path.join(prj.root, studio.SCENES)
    os.makedirs(d)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    os.symlink(victim, os.path.join(d, "fig.json.part"))
    studio.save_scene(prj, "fig", spec)
    assert victim.read_text(encoding="utf-8") == "keep me"
    errs = []

    def save(k):
        try:
            studio.save_scene(prj, "same", dict(spec, camera={"dist": 1.0 + k}))
        except Exception as e:                       # noqa: BLE001
            errs.append(repr(e))
    th = [threading.Thread(target=save, args=(k,)) for k in range(16)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs, errs
    assert studio.scene(prj, "same")["spec"]["camera"]["dist"] >= 1.0
    assert not [f for f in os.listdir(d) if f.startswith("same") and f != "same.json"]
    shutil.rmtree(d)
    out = tmp_path / "elsewhere"
    out.mkdir()
    os.symlink(out, d)
    with pytest.raises(ValueError, match="link"):
        studio.save_scene(prj, "fig", spec)
    assert not os.listdir(out)


def _mrc(path, n=8, cut=0):
    from celeris.importmap import _write
    _write(str(path), np.ones((n, n, n), np.float32), 1.0)
    if cut:
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) - cut)


def test_emdb_fetch_is_atomic(tmp_path, monkeypatch):
    """A failed download / unpack leaves no map in studio/fetched/ (the next fetch tries again), a truncated
    map already there is fetched anew, a good one is reused."""
    from celeris import importmap, voltools
    prj = _project(tmp_path)
    monkeypatch.setattr(importmap, "emdb_contour", lambda e: 0.5)
    calls = []

    def bad(eid, out_dir, halves=True, log=print, **k):
        calls.append(eid)
        _mrc(os.path.join(out_dir, f"emd_{eid}.mrc"), cut=500)      # an unpack that stopped half way
        raise ValueError("not a valid gzip-compressed MRC map")
    monkeypatch.setattr(voltools, "fetch_emdb", bad)
    with pytest.raises(ValueError):
        studio.fetch(prj, emdb="1234")
    assert not os.path.exists(os.path.join(prj.root, studio.FETCHED, "emd_1234.mrc"))
    assert not [f for f in os.listdir(os.path.join(prj.root, studio.FETCHED)) if not f.startswith("emd_1234.json")]

    def good(eid, out_dir, halves=True, log=print, **k):
        calls.append(eid)
        _mrc(os.path.join(out_dir, f"emd_{eid}.mrc"))
        return {"emdb_id": eid}
    monkeypatch.setattr(voltools, "fetch_emdb", good)
    _mrc(os.path.join(prj.root, studio.FETCHED, "emd_1234.mrc"), cut=500)     # a truncated map from before
    r = studio.fetch(prj, emdb="1234")
    assert r["objects"][0]["map"]["path"] == "studio/fetched/emd_1234.mrc" and calls == ["1234", "1234"]
    assert studio.valid_map(os.path.join(prj.root, studio.FETCHED, "emd_1234.mrc"))
    studio.fetch(prj, emdb="1234")
    assert calls == ["1234", "1234"]                                    # (a good map: reused)


def test_download_limits(tmp_path, monkeypatch):
    """A model download is read and unpacked within limits (more: refused, nothing written); an EMDB map's
    unpacking stops at its limit and leaves no partial file."""
    import gzip
    import io
    import urllib.request
    from celeris import modelval as mv
    from celeris import siteconfig, voltools
    # no administrator's policy: the machine's own (C:\ProgramData\Celeris on a Windows runner) refused downloads there
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(tmp_path / "no_policy" / "celeris.yaml"))
    big = gzip.compress(b"_atom_site.\n" + b"x" * 3_000_000)

    class R(io.BytesIO):
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: R(big))
    monkeypatch.setattr(mv, "MAX_MODEL_BYTES", 1_000_000)
    with pytest.raises(ValueError, match="limit"):
        mv.fetch_model("1ABC", str(tmp_path / "m"))
    assert not os.listdir(tmp_path / "m")
    src = tmp_path / "a.gz"
    src.write_bytes(gzip.compress(b"\0" * 3_000_000))
    with pytest.raises(ValueError, match="limit"):
        voltools.gunzip_limited(str(src), str(tmp_path / "a.mrc"), 1_000_000)
    assert not os.path.exists(tmp_path / "a.mrc")
    voltools.gunzip_limited(str(src), str(tmp_path / "b.mrc"), 4_000_000)
    assert os.path.getsize(tmp_path / "b.mrc") == 3_000_000


def test_entry_ids_are_strict(tmp_path):
    """One rule for PDB ids (4 characters, a digit first; or pdb_ and 8 letters / digits) in fetch, the
    view spec and the CLI; a bad id is refused before anything is downloaded or written."""
    from celeris import modelval as mv
    for good in ("7A4M", "1brs", "pdb_00001abc"):
        assert mv.is_pdb_id(good)
    for bad in ("pdb_/../../x", "pdb_!!!!!!!!", "pdb_0001abc_", "A4M7", "7A4", "7A4M/"):
        assert not mv.is_pdb_id(bad), bad
    prj = _project(tmp_path)
    before = _tree(prj.root)
    for bad in ("pdb_/../../x", "pdb_!!!!!!!!"):
        with pytest.raises(ValueError):
            studio.fetch(prj, pdb=bad)
        with pytest.raises(ValueError):
            viewspec.normalize({"objects": [{"model": {"pdb": bad}}]})
    with pytest.raises(ValueError):
        studio.fetch(prj, pdb="7A4M", emdb="12x")                       # (both checked before any download)
    assert _tree(prj.root) == before


def test_scene_budget(tmp_path, monkeypatch):
    """At most MAX_OBJECTS objects; a scene over the atom budget is refused before traces are made."""
    with pytest.raises(ValueError, match="at most"):
        viewspec.normalize({"objects": [{"model": "models/pair.pdb"}] * (viewspec.MAX_OBJECTS + 1)})
    prj = _project(tmp_path)
    monkeypatch.setattr(studio, "MAX_ATOMS", 40)
    with pytest.raises(ValueError, match="atoms"):
        studio.resolve(prj, {"objects": [{"model": "models/pair.pdb"}, {"model": "models/pair.pdb"}]},
                       os.path.join(prj.root, studio.CACHE))


def test_cli_targets(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    prj = _project(tmp_path)
    assert studio.target(prj.root) == (prj.root, "")
    assert studio.target(os.path.join(prj.root, "models", "pair.pdb")) == (prj.root, "load=models/pair.pdb")
    out = tmp_path / "loose.pdb"
    shutil.copy(os.path.join(prj.root, "models", "pair.pdb"), out)
    root, q = studio.target(str(out), cwd=str(tmp_path))
    assert root == studio.home_project() and q == "load=uploads/loose.pdb"
    assert os.path.isfile(os.path.join(root, "uploads", "loose.pdb"))
    assert studio.target("7a4m", cwd=prj.root) == (prj.root, "load=7A4M")
    assert studio.target("EMD-11638", cwd=str(tmp_path))[1] == "load=EMD-11638"
    with pytest.raises(ValueError, match="not a project folder"):
        studio.target("not-a-thing", cwd=str(tmp_path))


def test_labels_do_not_overlap():
    """web/modelgeom.js placeLabels: 40 crowded lines (a fan through one point, as an interface's bonds): no two labels
    shown overlap, the first ones are kept, and the dropped ones are reported (shown false) for the page's hover."""
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    js = os.path.join(os.path.dirname(studio.__file__), "web", "modelgeom.js")
    src = ("const G = require(process.argv[1]); const it = [];"
           "for (let k = 0; k < 40; k++) { const a = k * 0.37, r = 20 + (k % 5) * 6;"
           "  it.push({x0: 200 - r * Math.cos(a), y0: 150 - r * Math.sin(a), x1: 200 + r * Math.cos(a), y1: 150 + r * Math.sin(a), w: 38, h: 14}); }"
           "process.stdout.write(JSON.stringify(G.placeLabels(it)));")
    r = subprocess.run([node, "-e", src, js], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    boxes = json.loads(r.stdout)
    shown = [b for b in boxes if b["shown"]]
    assert boxes[0]["shown"] and 3 <= len(shown) < len(boxes)
    for i, a in enumerate(shown):
        for b in shown[i + 1:]:
            assert a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"] or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"]


def _overlap(a, b):
    return not (a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"] or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"])


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_page_in_a_browser(tmp_path):
    """The page on a real server: a model without a map (the hidden molecular surface as the frame), with a map, the
    map hidden (frame kept), an interface's bonds, and a small export (path traced) that is not black."""
    import socket
    import threading
    import time
    import uvicorn
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris import modelval as mv
    prj = _project(tmp_path)
    fit = prj.new_job("FitModel", {})                     # a model job: opened by ?job=<number>
    mv.write_cif(fit.out("fitted.cif"), _pair(), name=fit.name)
    prj.set_status(fit, "finished", {})
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)

    def lit(url):                                       # the share of the picture that is not the background (its corner)
        im = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
        return float((np.abs(im - im[1, 1]).max(-1) > 40).mean())
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model && window.celerisStudio.scene.model.residues === 4",
                                 timeout=120000)
            f = pg.evaluate("() => window.celerisStudio.scene.resolved.frame")
            assert f["kind"] == "surface" and f["hidden"]
            shot = pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1})")
            assert lit(shot) > 0.002                                   # the model alone, drawn
            # a new scene starts in Crisp (thin outlines in the surface's own colour, the model lighting); a scene opened
            # keeps its own preset - none (saved before Crisp, unversioned or not) and a named one alike
            new = pg.evaluate("""() => { const st = window.celerisStudio, g = st.scene.viewer.graphics;
                return {mode: st.spec().render_mode, tint: g.outlineTint, sens: g.outlineSensitivity, outline: !!st.scene.viewer.state.outline,
                        material: st.scene.model.state.material}; }""")
            assert new == {"mode": "crisp", "tint": 0.7, "sens": 0.02, "outline": True, "material": "full"}, new
            for old_mode, keep_version in ((None, True), (None, False), ("publication", True)):
                got = pg.evaluate("""async ([m, v]) => { const st = window.celerisStudio, s = st.spec(); s.render_mode = m;
                    if (!v) { delete s.version; delete s.render_mode; }
                    await st.apply(s); const g = st.scene.viewer.graphics;
                    return {mode: st.spec().render_mode, tint: g.outlineTint}; }""", [old_mode, keep_version])
                assert got == {"mode": old_mode, "tint": 0}, (old_mode, keep_version, got)
            # an older scene's focus offset (box units, no control shows it): moved into focusA (A of the scene's box) in the
            # spec itself when it loads - the panel, the saved scene and the view agree; undo / redo keep it
            mig = pg.evaluate("""async () => { const st = window.celerisStudio, s = st.spec();
                s.graphics = Object.assign({}, s.graphics, {focus: 0.1, focusA: 0}); delete s.version;
                await st.apply(s); const g = st.spec().graphics, v = st.scene.viewer, out = {focus: g.focus ?? null, focusA: g.focusA,
                    want: v.legacyFocusA(0.1, 0), view: v.graphics.focusA, viewFocus: v.graphics.focus};
                await st.undo(); await st.redo(); const g2 = st.spec().graphics; out.redo = [g2.focus ?? null, g2.focusA];
                const s2 = st.spec(); s2.graphics.focusA = 0; await st.apply(s2); return out; }""")
            assert mig["focus"] is None and mig["want"] > 0 and abs(mig["focusA"] - mig["want"]) < 1e-9, mig
            assert abs(mig["view"] - mig["want"]) < 1e-9 and mig["viewFocus"] == 0 and mig["redo"] == [None, mig["focusA"]], mig
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.render_mode = null; await window.celerisStudio.apply(s); }")
            # with the map: added, shown (the frame), then hidden - the frame stays and the model is drawn alone
            pg.select_option("#src", "vpath:uploads/pair_map.mrc")
            pg.click("#add")
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.resolved.frame.kind === 'map'", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.scene.model.mapHidden") is False
            with_map = lit(pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1})"))
            pg.click('[data-eye="1"]')
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.resolved.frame.hidden === true", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.scene.model.mapHidden") is True
            hidden = lit(pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1})"))
            assert with_map > hidden > 0.002                        # the map covered more of the picture than the model
            # export fitted to the drawn model (5 % margins, the picture's shape): it fills >= 80 % of the image across its
            # limiting side, whatever the view's zoom; without fit the view as it is (here zoomed out: much smaller)
            pg.evaluate("() => window.celerisStudio.scene.viewer.setDist(window.celerisStudio.scene.viewer.state.dist * 2.5)")

            def bbox(url):
                im = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA"))
                ys, xs = np.nonzero(im[..., 3] > 0)
                return (xs.max() - xs.min() + 1) / im.shape[1], (ys.max() - ys.min() + 1) / im.shape[0], im.shape
            fx, fy, shape = bbox(pg.evaluate("async () => await window.celerisStudio.exportPng({width: 300, height: 200, background: 'transparent', download: false, fit: true})"))
            assert shape[:2] == (200, 300) and max(fx, fy) >= 0.8 and fx <= 1 and fy <= 1, (fx, fy)
            nx, ny, _ = bbox(pg.evaluate("async () => await window.celerisStudio.exportPng({width: 300, height: 200, background: 'transparent', download: false, fit: false})"))
            assert max(nx, ny) < 0.6 * max(fx, fy), (nx, ny, fx, fy)
            # crowded distances: the labels drawn never overlap; distance_labels false keeps the dashes, drops every label
            pg.evaluate("""async () => { const s = window.celerisStudio.spec(); s.distances = [];
                for (const a of ['A:10:NZ', 'A:10:CE', 'A:10:CD', 'A:11:CD1', 'A:11:CG']) for (const b of ['B:20:OD1', 'B:20:CG', 'B:20:OD2', 'B:21:CD1'])
                  s.distances.push({a, b});
                await window.celerisStudio.apply(s); }""")
            pg.wait_for_function("() => !window.celerisStudio.busy && (window.celerisStudio.scene.model.overlays.dashes || []).length === 20", timeout=60000)
            pg.evaluate("() => { window.celerisStudio.scene.model.redraw(); }")
            time.sleep(0.5)
            boxes = pg.evaluate("() => window.celerisStudio.scene.model.labelBoxes")
            assert 1 <= len(boxes) < 20 and not any(_overlap(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.distance_labels = false; await window.celerisStudio.apply(s); }")
            time.sleep(0.5)
            assert pg.evaluate("() => [window.celerisStudio.scene.model.labelBoxes.length, window.celerisStudio.scene.model.overlays.dashes.length]") == [0, 20]
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.distances = []; s.distance_labels = true; await window.celerisStudio.apply(s); }")
            # the interface: its residues in sticks, the bond dashed
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.interface = {object: 0, a: 'A', b: 'B'}; await window.celerisStudio.apply(s); }")
            pg.wait_for_function("() => (window.celerisStudio.scene.model.overlays.dashes || []).length === 1", timeout=60000)
            # a small path-traced export, white background (the figure preset): not black, not empty
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.render_mode = 'figure'; s.graphics = {raytrace: 'progressive'}; await window.celerisStudio.apply(s); }")
            url = pg.evaluate("async () => await window.celerisStudio.exportPng({width: 240, height: 160, samples: 4, download: false})")
            im = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
            assert im.shape == (160, 240, 3) and im.mean() > 60 and im.std() > 3
            # a path-traced export runs the tracer to its samples (not the regular picture's fallback)
            prog = pg.evaluate("""async () => { const S = window.celerisStudio.scene, out = [];
                S.viewer.setGraphics({raytrace: 'progressive'});
                await S.snapshot({scale: 0.5, samples: 3, onProgress: p => out.push(p)});
                S.viewer.setGraphics({raytrace: 'off'}); return out; }""")
            assert prog and prog[-1]["samples"] >= 3 and prog[-1]["target"] == 3, prog[-3:]
            # keyboard: an object chosen with Enter shows its settings; the tabs are tabs
            pg.focus('#objs [data-i="1"]')
            pg.keyboard.press("Enter")
            assert "pair_map" in pg.inner_text("#objset h2").lower()
            assert pg.get_attribute('.tabs button[data-t="gfx"]', "aria-selected") == "true"
            # removing the model keeps the map (the same volume) and takes the model away
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.objects[1].visible = true; await window.celerisStudio.apply(s); }")
            pg.click('[data-x="0"]')
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.resolved.objects.length === 1", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.scene.model") is None
            # a map alone: its transparency is the object's
            alpha = pg.evaluate("""async () => { const out = [];
                for (const t of [0.2, 0.8]) { const s = window.celerisStudio.spec(); s.objects[0].surface = 'transparent'; s.objects[0].transparency = t;
                  await window.celerisStudio.apply(s); out.push(window.celerisStudio.scene.viewer.state.salpha); } return out; }""")
            assert abs(alpha[0] - 0.8) < 0.01 and abs(alpha[1] - 0.2) < 0.01, alpha
            # an older answer arriving after a newer one does not overwrite it: a second engine whose first
            # request is held back
            last = pg.evaluate("""async (root) => {
                const host = document.createElement('div'); host.style.cssText = 'position:fixed;left:0;top:0;width:240px;height:160px'; document.body.appendChild(host);
                const wp = u => u + (u.includes('?') ? '&' : '?') + 'project=' + encodeURIComponent(root);
                const api = async (p, b) => { if (b && b.spec && b.spec._slow) await new Promise(r => setTimeout(r, 2500));
                  const r = await fetch(wp(p), {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)}); return r.json(); };
                const E = window.CelerisStudioScene.create(host, {api, url: wp});
                const a = E.apply({objects: [{model: {path: 'models/pair.pdb'}}], _slow: 1});
                await new Promise(r => setTimeout(r, 200));
                const b = E.apply({objects: [{model: {path: 'models/pair.pdb'}}, {map: {path: 'uploads/pair_map.mrc'}}]});
                const out = await Promise.allSettled([a, b]);
                return [E.resolved.objects.length, E.spec().objects.length, out.map(o => o.status)]; }""", prj.root)
            assert last[0] == 2 and last[1] == 2, last
            # ?job=<number> opens that job's model (a number is a job, never an EMDB id)
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&job={fit.id}")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.spec().objects.map(o => o.source)") == [{"job": str(fit.id)}]
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_render_presets_in_a_browser(tmp_path):
    """The Render tab: every setting group built; each Studio preset applied to a scene and a small path-traced export
    made - not black, and the tracer itself reports it ran to the asked samples (the verified check); every preset's
    settings are valid view-spec graphics (a scene saved with them normalises); a setting of the scene's own marked and
    given back by Reset to preset; the export's dpi written into the PNG."""
    import socket
    import threading
    import time
    import uvicorn
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)

    def image(url):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA"), float)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb,uploads/pair_map.mrc")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model",
                                 timeout=120000)
            pg.click('.tabs button[data-t="gfx"]')
            assert pg.evaluate("() => [...document.querySelectorAll('#rctl details')].map(d => d.dataset.g)") == [
                "Lighting", "Material", "Ambient occlusion & shadows", "Outlines", "Camera", "Atmosphere", "Colour", "Effects", "Volumetric", "Mesh", "Path tracing"]
            assert pg.evaluate("() => document.querySelectorAll('#rctl .rc').length") >= 45
            presets = pg.evaluate("() => window.CelerisStudioScene.presets().filter(p => p.group !== 'Dashboard viewer looks').map(p => p.name)")
            assert {"matte", "publication", "flat_outline", "satin_grey", "dark", "glossy", "volumetric", "manuscript_traced"} <= set(presets)
            for name in presets:
                eff = pg.evaluate("""async name => { const s = window.celerisStudio.spec(); s.render_mode = name; s.graphics = {raytrace: 'progressive'};
                    await window.celerisStudio.apply(s); return window.celerisStudio.scene.effective(); }""", name)
                errs_g = []
                viewspec.graphics_of(eff["graphics"], errs_g)          # (the preset's settings: valid spec graphics)
                assert not errs_g, (name, errs_g)
                assert eff["material"] in viewspec.MATERIALS and eff["chain_colors"] in viewspec.CHAIN_COLORS, (name, eff)
                url = pg.evaluate("async () => await window.celerisStudio.exportPng({width: 96, height: 64, samples: 2, background: 'transparent', download: false, fit: true})")
                assert url, (name, pg.inner_text("#rnote"))
                info = pg.evaluate("() => window.celerisStudio.lastExport")
                assert info["traced"] and info["samples"] == 2 and info["target"] == 2 and (info["w"], info["h"]) == (96, 64), (name, info)
                assert "verified" in pg.inner_text("#rver"), name
                im = image(url)
                cover = im[..., 3] > 0
                assert cover.mean() > 0.05 and im[..., :3][cover].mean() > 30, (name, cover.mean())
            # a setting of the scene's own: marked, in the spec, and given back by Reset to preset
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.render_mode = 'matte'; s.graphics = {}; await window.celerisStudio.apply(s); }")
            pg.click('#rctl details[data-g="Colour"] > summary')
            row = '#rctl .rc[data-k="exposure"]'
            pg.eval_on_selector(f"{row} input", "el => { el.value = '1.25'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
            assert pg.evaluate("() => window.celerisStudio.spec().graphics.exposure") == 1.25
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.graphics.exposure") == 1.25
            assert "own" in pg.get_attribute(row, "class")
            pg.click("#rreset")
            pg.wait_for_function("() => !window.celerisStudio.busy && !('exposure' in (window.celerisStudio.spec().graphics || {}))", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.graphics.exposure") == \
                pytest.approx(pg.evaluate("() => window.CelerisStudioScene.modeOf('matte').graphics.exposure"))
            # the export's print resolution
            url = pg.evaluate("async () => await window.celerisStudio.exportPng({width: 120, height: 80, samples: 1, download: false, dpi: 600})")
            assert round(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).info["dpi"][0]) == 600
            assert not errs, errs
            b.close()
        # celeris render draws a saved scene with its look and its export: size, samples, dpi; the trace verified
        from celeris import render
        info = {}
        out = render.render(prj.root, {"objects": [{"model": {"path": "models/pair.pdb"}}], "render_mode": "glossy",
                                       "export": {"width": 120, "height": 80, "dpi": 300, "samples": 2, "fit": True}},
                            out=str(tmp_path / "scene.png"), browser="software", info=info)
        im = Image.open(out)
        assert im.size == (120, 80) and round(im.info["dpi"][0]) == 300
        assert info["raytrace"]["traced"] and info["raytrace"]["samples"] == 2, info["raytrace"]
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def _review_project(tmp_path):
    """_project, plus a copy of the pair 30 A along x (models/pair2.pdb) and a smooth sphere map (uploads/sphere.mrc:
    radius 14 voxels in a 48^3 box, its surface at 0)."""
    from celeris.importmap import _write
    prj = _project(tmp_path)
    out = []
    for line in open(os.path.join(prj.root, "models", "pair.pdb"), encoding="utf-8"):
        if line.startswith(("ATOM", "HETATM")):
            line = f"{line[:30]}{float(line[30:38]) + 30.0:8.3f}{line[38:]}"
        out.append(line)
    open(os.path.join(prj.root, "models", "pair2.pdb"), "w", encoding="utf-8").write("".join(out))
    z, y, x = np.mgrid[:48, :48, :48] - 23.5
    _write(os.path.join(prj.root, "uploads", "sphere.mrc"), np.clip(14.0 - np.sqrt(x * x + y * y + z * z), -3, 3).astype(np.float32), 1.0)
    return prj


def _serve(prj, tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from celeris import webapp
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)

    def stop():
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
    return sock.getsockname()[1], stop


def _png(url):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA"), float)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_render_review_in_a_browser(tmp_path):
    """The Render tab: presets exported untouched (their renderer, samples and background);
    a quality chosen in the tab gives its samples; a saved scene reopens to the same settings; the occlusion reach shows
    a saved 200 A; an object's inherited finish follows the scene's; two molecular surfaces keep their own finishes (and
    the traced picture differs only on the one changed); the export's "as shown" background survives celeris render;
    exports the view cancels itself are retried (not one the page cancels, at most four tries), and a picture the tracer
    did not make is not called traced; outlines: one ring around a sphere (no second line on its steep flank) and none
    along a mesh's lines."""
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    prj = _review_project(tmp_path)
    port, stop = _serve(prj, tmp_path)
    js = lambda pg, body, arg=None: pg.evaluate(body, arg)
    apply = "async s => { await window.celerisStudio.apply(s); return window.celerisStudio.scene.effective(); }"
    pair = {"objects": [{"model": {"path": "models/pair.pdb"}}], "version": viewspec.SPEC_VERSION}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model", timeout=120000)
            # untouched presets: their own renderer, sample count and background
            for name in js(pg, "() => window.CelerisStudioScene.presets().filter(p => p.group !== 'Viewer looks').map(p => p.name)"):
                eff = js(pg, apply, dict(pair, render_mode=name))
                url = js(pg, "async () => await window.celerisStudio.exportPng({width: 48, height: 32, download: false})")
                info = js(pg, "() => window.celerisStudio.lastExport")
                assert info["asked"] == (eff["graphics"]["raytrace"] == "progressive"), name
                # (128 samples; the volumetric look's media converge slower: 256)
                assert not info["asked"] or (info["traced"] and info["target"] == eff["graphics"]["rtSamples"] == (256 if name == "volumetric" else 128)), (name, info)
                corner = _png(url)[0, 0]
                want = {"white": [255, 255, 255], "shown": [int(eff["bg"][i:i + 2], 16) for i in (1, 3, 5)]}[eff["background"]]
                if eff["graphics"].get("rtHaze") != "on":      # (the volumetric look's haze lies over its background)
                    assert np.abs(corner[:3] - want).max() <= 8 and corner[3] == 255, (name, corner, want)     # (shown: as the view grades it)
            # an unversioned scene (saved before the Render tab, here imported as JSON): soft / bright, whatever its preset
            eff = js(pg, apply, dict(OLD_SCENE, objects=[{"model": {"path": "models/pair.pdb"}}]))
            assert (eff["material"], eff["look"]) == ("soft", "bright"), eff
            assert js(pg, "() => window.celerisStudio.spec().version") == viewspec.SPEC_VERSION
            # graphics and raytrace stay two layers through opening: a saved preview over graphics' own bounces / denoiser
            eff = js(pg, apply, dict(pair, render_mode="matte", graphics={"rtBounces": 2, "rtDenoise": 0.2},
                                     raytrace={"raytrace": "progressive", "rtQuality": "preview", "rtSamples": 32}))
            assert [eff["graphics"][k] for k in ("rtSamples", "rtBounces", "rtDenoise")] == [32, 1, 1]
            # saved (compact JSON) and opened again: the same picture
            js(pg, apply, dict(pair, render_mode="cartoon", chain_colors="okabe_ito", graphics={"outlineWidth": 3}))
            shot0 = "async () => await window.celerisStudio.exportPng({width: 96, height: 64, download: false, fit: false})"
            a0 = _png(js(pg, shot0))
            saved_c = json.loads(json.dumps(studio.compact(viewspec.normalize(js(pg, "() => window.celerisStudio.scene.spec()")))))
            js(pg, apply, dict(pair, render_mode="dark"))
            js(pg, apply, saved_c)
            assert np.abs(_png(js(pg, shot0)) - a0).mean() < 1.0
            # a cleared export background: the look's again (the scene's old override no longer counts)
            js(pg, apply, dict(pair, render_mode="matte", export={"background": "transparent"}))
            pg.click('.tabs button[data-t="exp"]')
            pg.select_option("#rexbg", "")
            pg.fill("#rw", "64"); pg.dispatch_event("#rw", "change"); pg.fill("#rh", "48"); pg.dispatch_event("#rh", "change")
            pg.fill("#rsamp", "1"); pg.dispatch_event("#rsamp", "change")
            corner = _png(js(pg, "async () => await window.celerisStudio.exportTab({download: false})"))[0, 0]
            assert corner[3] == 255 and corner[:3].min() > 245, corner
            # "use the preset's" on the renderer of an imported scene: its raytrace layer goes too (cartoon: off again)
            js(pg, apply, dict(pair, render_mode="cartoon", raytrace={"raytrace": "progressive", "rtQuality": "preview", "rtSamples": 32}))
            assert js(pg, "() => window.celerisStudio.scene.effective().graphics.raytrace") == "progressive"
            pg.click('.tabs button[data-t="gfx"]')           # (the Graphics panel holds the renderers' settings)
            pg.click('#rctl details[data-g="Path tracing"] > summary')
            pg.click('#rctl .rc[data-k="raytrace"] .ov')
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.effective().graphics.raytrace === 'off'", timeout=60000)
            assert not js(pg, "() => window.celerisStudio.spec().raytrace")
            pg.click('#rctl details[data-g="Path tracing"] > summary')      # (closed again)
            # a quality chosen in the tab: its samples (the preset's own count is under it)
            js(pg, apply, dict(pair, render_mode="matte"))
            pg.click('.tabs button[data-t="gfx"]')
            pg.click('#rctl details[data-g="Path tracing"] > summary')
            pg.select_option('#rctl .rc[data-k="rtQuality"] select', "poster")
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.viewer.graphics.rtSamples === 1024", timeout=60000)
            assert js(pg, "() => window.celerisStudio.spec().graphics") == {"rtQuality": "poster"}
            # a saved scene reopens to the same settings
            before = js(pg, "() => window.celerisStudio.scene.effective()")
            assert js(pg, apply, js(pg, "() => window.celerisStudio.scene.spec()")) == before
            # the occlusion reach of a saved scene: 200 A shown as 200
            js(pg, apply, dict(pair, render_mode="matte", graphics={"rtAoRadius": 200}))
            pg.click('#rctl details[data-g="Ambient occlusion & shadows"] > summary')
            assert pg.input_value('#rctl .rc[data-k="rtAoRadius"] input') == "200"
            # an object's inherited reflectivity follows the scene's (live, no restyle)
            js(pg, apply, dict(pair, render_mode="matte", objects=[dict(pair["objects"][0], roughness=0.3)]))
            dec = "() => { const c = window.celerisStudio.scene.model.finish.codes[0] - 1; return [c % 256, Math.floor(c / 256)]; }"
            assert js(pg, dec) == [int(255 * 0.3 + 0.5), 0]
            js(pg, "() => { const s = window.celerisStudio.spec(); s.graphics = {rtReflectivity: 0.5}; window.celerisStudio.scene.regraph(s); }")
            assert js(pg, dec) == [int(255 * 0.3 + 0.5), int(255 * 0.5 + 0.5)]
            # two molecular surfaces, each its own finish; the traced picture changes on the changed one only
            two = lambda f: dict(render_mode="matte", version=viewspec.SPEC_VERSION, camera={"axis": "z"}, objects=[
                {"model": {"path": "models/pair.pdb"}, "style": "surface", "color_by": "single", "color": "#808080", "roughness": 1, "reflectivity": 0},
                dict({"model": {"path": "models/pair2.pdb"}, "style": "surface", "color_by": "single", "color": "#808080"}, **f)])
            # (an atom of no surface - a cartoon model on top of the surface one - takes no cell of the finish volume)
            js(pg, apply, dict(render_mode="matte", version=viewspec.SPEC_VERSION, objects=[
                {"model": {"path": "models/pair.pdb"}, "style": "surface", "roughness": 0.2, "reflectivity": 0.6},
                {"model": {"path": "models/pair.pdb"}, "style": "cartoon"}]))
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.model.mapByModelState.ms > 0", timeout=60000)
            js(pg, "() => window.celerisStudio.exportPng({width: 32, height: 24, samples: 1, download: false})")
            grid = js(pg, "() => window.celerisStudio.scene.model.finish.grid")
            assert grid and grid["cells"] > 0 and grid["inherited"] == 0, grid
            js(pg, apply, two({"roughness": 0.2, "reflectivity": 0.6}))
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.model.mapByModelState.ms > 0", timeout=60000)
            codes = js(pg, "() => window.celerisStudio.scene.model.finish.surface")
            R = js(pg, "() => window.celerisStudio.scene.trace.residues.obj")
            assert {c for c, o in zip(codes, R) if o == 0} == {1 + 255} and {c for c, o in zip(codes, R) if o == 1} == {1 + 51 + 256 * 153}
            shot = "async () => await window.celerisStudio.exportPng({width: 160, height: 64, samples: 8, download: false, background: 'white', fit: true})"
            metal = _png(js(pg, shot))
            js(pg, apply, two({"roughness": 1, "reflectivity": 0}))
            matte = _png(js(pg, shot))
            diff = np.abs(metal[..., :3] - matte[..., :3]).mean(-1)
            assert diff[:, 80:].mean() > 3 * max(diff[:, :80].mean(), 0.5), (diff[:, :80].mean(), diff[:, 80:].mean())
            # the export's "as shown" background, saved: a custom background over a white preset
            js(pg, apply, dict(pair, render_mode="matte", colors={"bg": "#2050a0"}))
            pg.click('.tabs button[data-t="exp"]')
            pg.select_option("#rexbg", "shown")
            saved = js(pg, "() => window.celerisStudio.scene.spec()")
            saved["export"] = dict(js(pg, "() => window.celerisStudio.spec().export"), width=64, height=48, samples=1)
            assert saved["export"]["background"] == "shown"
            # retries: two aborts of the view's own, then the picture; four aborts: given up; the page's cancel: not retried
            js(pg, apply, dict(pair, render_mode="matte"))
            stub = """n => { const v = window.celerisStudio.scene.viewer, real = v.snapshotAsync.bind(v); window._calls = 0;
                v.snapshotAsync = async o => { window._calls++; await new Promise(r => setTimeout(r, 200));
                  if (o.signal && o.signal.aborted) throw new DOMException('cancelled', 'AbortError');
                  if (window._calls <= n) throw new DOMException('Ray-traced export cancelled.', 'AbortError'); return real(o); }; }"""
            js(pg, stub, 2)
            ok = js(pg, "async () => await window.celerisStudio.exportPng({width: 48, height: 32, samples: 1, download: false})")
            assert ok and js(pg, "() => [window._calls, window.celerisStudio.lastExport.traced]") == [3, True]
            js(pg, stub, 99)
            assert js(pg, "async () => await window.celerisStudio.exportPng({width: 48, height: 32, samples: 1, download: false})") is None
            assert js(pg, "() => window._calls") == 4 and pg.inner_text("#rnote") == "Cancelled."
            js(pg, stub, 99)
            got = js(pg, """async () => { const p = window.celerisStudio.exportPng({width: 48, height: 32, samples: 1, download: false});
                await new Promise(r => setTimeout(r, 50)); document.querySelector('#rcancel').click(); return [await p, window._calls]; }""")
            assert got == [None, 1]
            # a picture the tracer did not make (the regular one, its export count unchanged): not called traced
            js(pg, "() => { const v = window.celerisStudio.scene.viewer; v.snapshotAsync = async o => v.snapshot({background: o.background, scale: o.scale}); }")
            assert js(pg, "async () => await window.celerisStudio.exportPng({width: 48, height: 32, samples: 1, download: false})")
            assert js(pg, "() => window.celerisStudio.lastExport.traced") is False and "Not path traced" in pg.inner_text("#rver")
            # outlines: a sphere's one ring (none on its steep flank); a mesh's lines are not outlined
            sphere = lambda surf, outl: {"objects": [{"map": {"path": "uploads/sphere.mrc"}, "level": 0.0, "surface": surf, "color": "#d8d8d8"}],
                                         "version": viewspec.SPEC_VERSION, "render_mode": "cartoon", "outlines": outl, "camera": {"axis": "z"},
                                         "graphics": {"outlineSensitivity": 0.002} if surf == "mesh" else {}}   # (a mesh: the lowest sensitivity)
            raster = "async () => await window.celerisStudio.exportPng({width: 200, height: 200, download: false, fit: false, background: 'white'})"
            js(pg, apply, sphere("solid", True))
            im = _png(js(pg, raster))[..., :3].mean(-1)
            cov = im < 250
            ys, xs = np.nonzero(cov)
            cy, cx, R = ys.mean(), xs.mean(), np.sqrt(cov.sum() / np.pi)
            dy, dx = np.nonzero(im < 90)
            r = np.hypot(dy - cy, dx - cx)
            assert len(r) > 0.5 * 2 * np.pi * R and r.min() > 0.85 * R, (len(r), r.min() / R)
            dark = []
            for outl in (True, False):
                js(pg, apply, sphere("mesh", outl))
                dark.append((_png(js(pg, raster))[..., :3].mean(-1) < 90).mean())
            assert dark[0] - dark[1] < 0.004, dark
            assert not errs, errs
            b.close()
        # celeris render of the saved scene: its "as shown" (blue) background
        from celeris import render
        from PIL import Image
        out = render.render(prj.root, saved, out=str(tmp_path / "shown.png"), browser="software")
        assert np.abs(np.asarray(Image.open(out).convert("RGB"), float)[0, 0] - [0x20, 0x50, 0xa0]).max() <= 12   # (as the view grades it; white before)
    finally:
        stop()


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_view_string_in_a_browser(tmp_path):
    """Set view (web/viewmatrix.js) on the Studio page: an orthographic view pasted goes into the scene's graphics, so
    a later restyle keeps it and the scene as saved holds it; the same string copied back; Copy link carries the scene
    shown (opened with ?load= of the model, the map added after: both files in the link) and opens the same view."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote, urlparse, parse_qs
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    copy = """async (w) => { const el = document.querySelector('#vmat'); el.querySelector(`[data-v="${w}"]`).click();
        await new Promise(r => setTimeout(r, 300)); return el.querySelector('.cvm-t').value; }"""
    put = """(t) => { const el = document.querySelector('#vmat'); el.querySelector('.cvm-t').value = t;
        el.querySelector('[data-v="set"]').click(); return el.querySelector('.cvm-m').textContent; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.select_option("#src", "vpath:uploads/pair_map.mrc")
            pg.click("#add")
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.resolved.objects.length === 2", timeout=60000)
            s = pg.evaluate(copy, "copy")
            assert s.startswith("celeris view 1 camera ") and " fov " in s
            ortho = s.split(" fov ")[0] + " ortho 40 center " + s.split(" center ")[1]
            assert pg.evaluate(put, ortho) == "View set"
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.spec().graphics.projection") == "orthographic"
            # a restyle (lighting changed) keeps the lens; the scene as saved (the engine's spec) holds it
            pg.evaluate("() => { const e = document.querySelector('#rctl .rc[data-k=\"top:lighting\"] select'); e.value = 'simple'; e.dispatchEvent(new Event('change')); }")  # (the Graphics panel's lighting)
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            time.sleep(0.5)
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.graphics.projection") == "orthographic"
            assert pg.evaluate("() => window.celerisStudio.scene.spec().graphics.projection") == "orthographic"
            back = pg.evaluate(copy, "copy")
            assert " ortho 40 " in back and back.split(" center ")[1] == ortho.split(" center ")[1]
            assert pg.evaluate("() => document.querySelector('#rfit').checked") is False
            link = pg.evaluate(copy, "link")
            q = parse_qs(urlparse(link).query)
            assert q["load"] == ["models/pair.pdb,uploads/pair_map.mrc"] and q["view"][0].startswith("celeris view 1 ")
            # the link opens the same scene and view
            pg.goto(link)
            pg.wait_for_function(idle + " && window.celerisStudio.scene.resolved.objects.length === 2", timeout=120000)
            pg.wait_for_function("() => window.celerisStudio.scene.viewer.graphics.projection === 'orthographic'", timeout=30000)
            again = pg.evaluate(copy, "copy")
            assert " ortho 40 " in again and again.split(" center ")[1] == back.split(" center ")[1]
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_colour_key_and_fields_in_a_browser(tmp_path):
    """A scene without a version keeps its old hydrophobicity ramp and no colour key, a new one has the current ramp
    and the key; two models' Coulombic surfaces each take their own range (a change of the second's range redraws);
    an invalidated scene resolves again on the server (an alignment saved again under its name)."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    apply = "async (s) => { await window.celerisStudio.apply(s); return window.celerisStudio.scene.legend; }"
    one = {"model": {"path": "models/pair.pdb"}, "color_by": "hydrophobicity"}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            resolves = []
            pg.on("request", lambda r: resolves.append(r.url) if r.url.split("?")[0].endswith("/studio/resolve") else None)
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            # a scene of version 1 or 2 (none given): the old ramp, no key drawn; version 3: the current ramp and the key
            old = pg.evaluate(apply, {"objects": [one]})
            assert old[0]["stops"] == ["#4D8FF0", "#F4F6F8", "#F2B33D"]
            assert pg.evaluate("() => window.celerisStudio.spec().legend") is False
            new = pg.evaluate(apply, {"objects": [one], "version": 3})
            assert new[0]["stops"] == ["#1F8F94", "#F4F6F8", "#C98A1B"]
            assert pg.evaluate("() => window.celerisStudio.spec().legend") == "bottom-right"
            # two models, each its own Coulombic range
            two = {"version": 3, "objects": [
                {"model": {"path": "models/pair.pdb"}, "style": "surface", "color_by": "coulombic", "color_range": [-10, 10]},
                {"model": {"path": "models/pair.pdb"}, "style": "surface", "color_by": "coulombic", "color_range": [-5, 5]}]}
            pg.evaluate(apply, two)
            pg.wait_for_function("() => !!window.celerisStudio.scene.fieldSig", timeout=60000)
            sig = pg.evaluate("() => window.celerisStudio.scene.fieldSig")
            assert "[-10,10]" in sig and "[-5,5]" in sig
            two["objects"][1]["color_range"] = [-3, 3]
            pg.evaluate(apply, two)
            assert "[-3,3]" in pg.evaluate("() => window.celerisStudio.scene.fieldSig")
            # a restyle answers without the server; after invalidate() the same scene is resolved again
            n0 = len(resolves)
            pg.evaluate("async () => { await window.celerisStudio.change(s => { s.distance_labels = false; }); }")
            assert len(resolves) == n0
            pg.evaluate("async () => { window.celerisStudio.scene.invalidate(); await window.celerisStudio.change(s => { s.distance_labels = true; }); }")
            assert len(resolves) == n0 + 1
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def test_alignment_saved_again_is_read_again(tmp_path):
    """The same alignment name saved with other contents: a new revision, and the conservation read from the new file
    (the page then resolves the scene again: tests/test_studio.py's browser part checks invalidate())."""
    prj = _project(tmp_path)
    a = studio.save_alignment(prj, "fam", ">r\nACDEF\n>s\nACDEF\n")
    cons1 = studio.alignment(prj, "fam")[1]
    b = studio.save_alignment(prj, "fam", ">r\nACDEF\n>s\nWCDEY\n")
    cons2 = studio.alignment(prj, "fam")[1]
    assert a["revision"] != b["revision"] and cons1[0] == 1.0 and cons2[0] < 1.0
    # the same size and the same file time (a file system with coarse times, or two saves in one tick): still read again
    p = os.path.join(prj.root, "studio", "alignments", "fam.fasta")
    st = os.stat(p)
    studio.save_alignment(prj, "fam", ">r\nACDEF\n>s\nACDEF\n")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.path.getsize(p) == st.st_size and studio.alignment(prj, "fam")[1][0] == 1.0
    # the file's extension gives the format: insertions of an A3M dropped, residues of a FASTA kept
    c = studio.save_alignment(prj, "fam2", ">r\nACDEF\n>s\nACdDEF\n", "a3m")
    assert c["format"] == "a3m" and c["columns"] == 5
    with pytest.raises(ValueError, match="different lengths"):
        studio.save_alignment(prj, "fam3", ">r\nACDEF\n>s\nACdDEF\n", "fasta")


def test_upload_and_alignment_routes(tmp_path, monkeypatch):
    """Uploads never replace a file (the same bytes reuse it, other bytes get name_2), an alignment over the limit is
    refused from its declared size, the file name's extension gives the alignment's format, and the GET that may make
    the Studio's own project is guarded like the other GETs that write."""
    from fastapi.testclient import TestClient
    from celeris import molcolor, webapp
    prj = _project(tmp_path)
    H = {"x-celeris-project": prj.root}
    assert "/api/studio/home" in webapp.SIDE_EFFECT_GETS
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    try:
        c = TestClient(app)
        up = lambda data: c.post("/api/project/studio/upload", params={"name": "m.pdb"}, content=data, headers=H).json()  # noqa: E731
        a, b, d = up(b"ATOM one"), up(b"ATOM one"), up(b"ATOM two")
        assert a["path"] == "uploads/m.pdb" and b["path"] == a["path"] and b["reused"]
        assert d["path"] == "uploads/m_2.pdb" and d["renamed"] and not d["reused"]
        assert open(os.path.join(prj.root, "uploads", "m.pdb"), "rb").read() == b"ATOM one"
        assert not [f for f in os.listdir(os.path.join(prj.root, "uploads")) if f.endswith(".part")]
        r = c.post("/api/project/studio/alignment/save", headers=H,
                   json={"name": "fam", "text": ">r\nACDEF\n>s\nACdDEF\n", "filename": "fam.a3m"}).json()
        assert r["format"] == "a3m" and r["columns"] == 5 and r["revision"]
        monkeypatch.setattr(molcolor, "MAX_ALIGNMENT_BYTES", 1000)
        big = c.post("/api/project/studio/alignment/save", headers=H, json={"name": "big", "text": ">r\n" + "A" * 80000})
        assert big.status_code == 413
        assert not os.path.exists(os.path.join(prj.root, "studio", "alignments", "big.fasta"))
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_alignment_dialog_and_legacy_range_in_a_browser(tmp_path):
    """The alignment dialog passes the chosen file's own name (fam.a3m: A3M, its lower-case insertions left out, 4
    columns), and a version 1 scene honours an explicit colour range in its old palette."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    aln = tmp_path / "fam.a3m"
    aln.write_text(">r\nACdEF\n>s\nACeEF\n", encoding="utf-8")
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1400, "height": 860})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            # a version 1 scene: an explicit range is honoured (the key shows it, in the old palette)
            key = pg.evaluate("""async () => { await window.celerisStudio.apply({objects: [{model: {path: 'models/pair.pdb'},
                color_by: 'hydrophobicity', color_range: [0, 1000]}]}); return window.celerisStudio.scene.legend; }""")
            assert key[0]["range"] == [0, 1000] and key[0]["stops"] == ["#4D8FF0", "#F4F6F8", "#F2B33D"]
            # the dialog: Colour by conservation with no alignment opens it; the file chosen keeps its name
            pg.click('#objs li[data-i="0"] .nm')
            pg.select_option("#ocby", "conservation")
            pg.wait_for_selector("#alnm:not([hidden])")
            pg.set_input_files("#alnfile", str(aln))
            pg.wait_for_function("() => document.querySelector('#alntext').value.includes('ACdEF')")
            assert pg.input_value("#alnfmt") == "a3m"
            pg.click("#alntext")                         # an edit of the text keeps the file's format
            pg.keyboard.press("End")
            pg.keyboard.type("\n")
            pg.click("#alnsave")
            pg.wait_for_function("() => document.querySelector('#alnm').hidden", timeout=30000)
            saved = open(os.path.join(prj.root, "studio", "alignments", "fam.fasta"), encoding="utf-8").read().split()
            assert saved == [">r", "ACEF", ">s", "ACEF"], saved
            # an .a3m chosen, then a .txt (aligned FASTA with lower case) in the same dialog: the format goes back to
            # automatic, the lower-case residues are kept (5 columns)
            txt = tmp_path / "new.txt"
            txt.write_text(">r\nACdEF\n>s\nACeEF\n", encoding="utf-8")
            pg.click('#objs li[data-i="0"] .nm')
            pg.click("#oalnadd")
            pg.wait_for_selector("#alnm:not([hidden])")
            pg.set_input_files("#alnfile", str(aln))
            pg.wait_for_function("() => document.querySelector('#alnfmt').value === 'a3m'")
            pg.set_input_files("#alnfile", str(txt))
            pg.wait_for_function("() => document.querySelector('#alntext').value.includes('ACeEF') && document.querySelector('#alnfmt').value === ''")
            pg.fill("#alnname", "fam2")
            pg.click("#alnsave")
            pg.wait_for_function("() => document.querySelector('#alnm').hidden", timeout=30000)
            saved = open(os.path.join(prj.root, "studio", "alignments", "fam2.fasta"), encoding="utf-8").read().split()
            assert saved == [">r", "ACDEF", ">s", "ACEEF"], saved
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def test_terminal_hydrogens_reach_the_charges(tmp_path):
    """A free ALA numbered 100 with its amine hydrogens H1-H3: +1 on N in the trace's residue charge and in the
    Coulombic grid (charges are given on every atom, then the hydrogens left out); without them, neutral."""
    from celeris.modelval import Model, write_pdb
    prj = _project(tmp_path)
    names = ["N", "H1", "H2", "H3", "CA", "C", "O"]
    xyz = np.array([[0, 0, 0], [-0.5, 0.8, 0], [-0.5, -0.8, 0], [-0.9, 0, 0.3], [1.46, 0, 0], [2.0, 1.4, 0], [1.3, 2.4, 0]], float)
    for tag, keep in (("h", list(range(7))), ("noh", [0, 4, 5, 6])):
        m = Model(xyz=xyz[keep], element=np.array([n[0] for n in names])[keep], b=np.zeros(len(keep)), occ=np.ones(len(keep)),
                  name=np.array(names)[keep], resname=np.full(len(keep), "ALA"), chain=np.full(len(keep), "A"),
                  resseq=np.full(len(keep), "100"), het=np.zeros(len(keep), bool))
        write_pdb(os.path.join(prj.root, "models", f"ala_{tag}.pdb"), m)
        r = studio.resolve(prj, {"objects": [{"model": {"path": f"models/ala_{tag}.pdb"}, "style": "surface"}]},
                           str(tmp_path / f"cache_{tag}"))
        assert r["trace"]["residues"]["charge"] == ([1.0] if tag == "h" else [0.0]), tag
        g = studio.coulombic_grid(prj, str(tmp_path / f"cache_{tag}"), r["frame"]["key"])
        assert (g["charges"], g["net"]) == ((1, 1.0) if tag == "h" else (0, 0.0)), (tag, g["charges"], g["net"])


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_commands_layers_and_undo_in_a_browser(tmp_path):
    """Commands follow the panel's rule for an imported raytrace layer (the keys they set leave it; path tracing off drops
    it), and undo brings back the export panel's values with the scene (an export then keeps them)."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    apply = "async (s) => { await window.celerisStudio.apply(s); }"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    eff = "() => window.celerisStudio.scene.effective().graphics"
    one = [{"model": {"path": "models/pair.pdb"}}]
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            layer = {"raytrace": "progressive", "rtQuality": "preview", "rtSamples": 32, "azimuth": -90}
            pg.evaluate(apply, {"version": 3, "objects": one, "render_mode": "matte", "raytrace": layer})
            assert pg.evaluate(eff)["rtSamples"] == 32 and pg.evaluate(eff)["azimuth"] == -90
            assert not pg.evaluate(cmd, "raytrace on samples 256").startswith("ERROR")
            assert pg.evaluate(eff)["rtSamples"] == 256 and pg.evaluate(eff)["raytrace"] == "progressive"
            assert not pg.evaluate(cmd, "lighting three-point").startswith("ERROR")
            assert pg.evaluate(eff)["azimuth"] == 45                  # (the imported -90 gone)
            assert not pg.evaluate(cmd, "raytrace off").startswith("ERROR")
            assert pg.evaluate(eff)["raytrace"] == "off" and not pg.evaluate("() => window.celerisStudio.spec().raytrace")
            # a key a command sets with the value graphics already holds still leaves the imported layer
            pg.evaluate(apply, {"version": 3, "objects": one, "graphics": {"raytrace": "off"}, "raytrace": dict(layer)})
            assert pg.evaluate(eff)["raytrace"] == "progressive"
            assert not pg.evaluate(cmd, "raytrace off").startswith("ERROR")
            assert pg.evaluate(eff)["raytrace"] == "off" and not pg.evaluate("() => window.celerisStudio.spec().raytrace")
            pg.evaluate(apply, {"version": 3, "objects": one, "graphics": {"raytrace": "progressive", "rtSamples": 256}, "raytrace": dict(layer)})
            assert pg.evaluate(eff)["rtSamples"] == 32
            assert not pg.evaluate(cmd, "raytrace on samples 256").startswith("ERROR")
            assert pg.evaluate(eff)["rtSamples"] == 256 and pg.evaluate(eff)["raytrace"] == "progressive"
            tp = pg.evaluate("() => window.CelerisVolume.LIGHT_PRESETS.three_point.graphics")
            pg.evaluate(apply, {"version": 3, "objects": one, "graphics": dict(tp),
                                "raytrace": {"raytrace": "progressive", "azimuth": -90, "rtFill": 0.5, "rtRim": 0.3}})
            assert pg.evaluate(eff)["azimuth"] == -90 and pg.evaluate(eff)["rtFill"] == 0.5
            assert not pg.evaluate(cmd, "lighting three-point").startswith("ERROR")
            e = pg.evaluate(eff)
            assert (e["azimuth"], e["rtFill"], e["rtRim"]) == (tp["azimuth"], tp["rtFill"], tp["rtRim"]), e
            assert pg.evaluate("() => window.celerisStudio.spec().raytrace") == {"raytrace": "progressive"}
            # undo: the export panel follows the scene
            pg.evaluate(apply, {"version": 3, "objects": one, "export": {"width": 300, "height": 200, "dpi": 150, "samples": 8, "fit": False, "background": "white"}})
            pg.evaluate(apply, {"version": 3, "objects": one, "export": {"width": 640, "height": 480, "dpi": 600, "samples": 64, "fit": True, "background": "transparent"}})
            assert pg.input_value("#rw") == "640"
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            assert [pg.input_value(x) for x in ("#rw", "#rh", "#rdpi", "#rsamp", "#rexbg")] == ["300", "200", "150", "8", "white"]
            assert pg.is_checked("#rfit") is False
            url = pg.evaluate("async () => await window.celerisStudio.exportTab({download: false})")
            assert url and pg.evaluate("() => window.celerisStudio.spec().export") == \
                {"width": 300, "height": 200, "dpi": 150, "samples": 8, "fit": False, "background": "white"}
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_volumetric_controls_in_a_browser(tmp_path):
    """The Render tab's Volumetric group (studio-volumetric): hidden while path tracing is off, shown when it is on; a
    medium's settings shown only while that medium is on (the v3tools rule); a choice writes the scene's graphics and the
    viewer's; the command line sets them too; the scene saved carries them at version 6 and reopens to the same."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    shown = """k => { const r = document.querySelector(`#rctl .rc[data-k="${k}"]`); return !!r && !r.hidden && !r.closest('details').hidden; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=uploads/pair_map.mrc")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy", timeout=120000)
            pg.click('.tabs button[data-t="gfx"]')
            apply = "async s => { await window.celerisStudio.apply(s); }"
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.render_mode = 'crisp'; s.graphics = {}; await window.celerisStudio.apply(s); }")
            assert pg.evaluate("""() => document.querySelector('#rctl details[data-g="Volumetric"]').hidden""")    # (path tracing off)
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.graphics = {raytrace: 'progressive', rtSamples: 2}; await window.celerisStudio.apply(s); }")
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            pg.click('#rctl details[data-g="Volumetric"] > summary')
            assert pg.evaluate(shown, "rtCloud") and pg.evaluate(shown, "rtHaze")
            assert not pg.evaluate(shown, "rtCloudDensity") and not pg.evaluate(shown, "rtHazeDensity")
            pg.select_option('#rctl .rc[data-k="rtCloud"] select', "alone")
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.viewer.graphics.rtCloud === 'alone'", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.spec().graphics.rtCloud") == "alone"
            assert pg.evaluate(shown, "rtCloudDensity") and pg.evaluate(shown, "rtCloudColor") and not pg.evaluate(shown, "rtHazeG")
            row = '#rctl .rc[data-k="rtCloudDensity"]'
            pg.eval_on_selector(f"{row} input", "el => { el.value = '2.5'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.graphics.rtCloudDensity") == 2.5
            # the command line: the haze with its colour, the cloud in the map's colour
            assert "haze" in pg.evaluate("() => window.celerisStudio.command('graphics haze on density 0.6 color #ffeedd anisotropy 0.5')")
            pg.evaluate("() => window.celerisStudio.command('graphics cloud surface color map')")
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            g = pg.evaluate("() => window.celerisStudio.scene.viewer.graphics")
            assert (g["rtHaze"], g["rtHazeDensity"], g["rtHazeColor"], g["rtHazeG"], g["rtCloud"], g["rtCloudColor"]) == ("on", 0.6, "#ffeedd", 0.5, "surface", "")
            assert pg.evaluate(shown, "rtHazeDensity")
            # the specks (studio-specks): their select in the group, their settings once on (the command line's tint)
            assert pg.evaluate(shown, "rtSpecks") and not pg.evaluate(shown, "rtSpeckAmount")
            assert "specks" in pg.evaluate("() => window.celerisStudio.command('graphics specks amount 0.5 size 2 glow 0.7 color warm')")
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            g = pg.evaluate("() => window.celerisStudio.scene.viewer.graphics")
            assert (g["rtSpecks"], g["rtSpeckAmount"], g["rtSpeckSize"], g["rtSpeckGlow"], g["rtSpeckColor"]) == ("on", 0.5, 2, 0.7, "#ffc98a")
            assert all(pg.evaluate(shown, k) for k in ("rtSpeckAmount", "rtSpeckSize", "rtSpeckColor", "rtSpeckSpread", "rtSpeckSeed"))
            # path tracing off: the group goes; the scene saved keeps the media (version 6, specks 11) and reopens to the same look
            spec = pg.evaluate("() => window.celerisStudio.spec()")
            assert spec["version"] == viewspec.SPEC_VERSION == 16 and spec["graphics"]["rtSpecks"] == "on"
            n = viewspec.normalize(spec)
            assert (n["graphics"]["rtCloud"], n["graphics"]["rtCloudDensity"], n["graphics"]["rtHaze"]) == ("surface", 2.5, "on")
            before = pg.evaluate("() => window.celerisStudio.scene.effective().graphics")
            pg.evaluate(apply, n)
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            assert pg.evaluate("() => window.celerisStudio.scene.effective().graphics") == before
            pg.evaluate("async () => { const s = window.celerisStudio.spec(); s.graphics = Object.assign({}, s.graphics, {raytrace: 'off'}); await window.celerisStudio.apply(s); }")
            pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            assert pg.evaluate("""() => document.querySelector('#rctl details[data-g="Volumetric"]').hidden""")
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)
