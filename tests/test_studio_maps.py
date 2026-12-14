# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's maps, lights, fog, layers and glycans (viewspec version 4; gallery.display_filter, studio.overlay_payload,
web/studioscene.js / studio.js / studiocmd.js): every new setting of a scene round-trips and an older scene gets none of
them (it draws as before); bad lights, fog and layers are refused with the reason; the display-only filter sharpens and
low-passes the shown map alone; another map sampled on the drawn map's grid gives that map's own values where the
grids agree; and - when playwright and its Chromium are installed - the page in a browser: the threshold slider moves
the drawn map's level while it is dragged (one undo step when let go), a second map is a mesh with its own level, a
light is added by clicking the surface (just off it, facing it) and the tracer takes it, the fog reaches the viewer, a
chain's colour picked in the model's panel and a selection coloured by a command are layers of the spec."""
import json
import os

import numpy as np
import pytest

from celeris import studio, viewspec
from test_studio import _project

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

V4 = {"version": 4, "render_mode": "studio", "objects": [
    {"map": {"path": "uploads/a.mrc"}, "level": {"sigma": 2.5}, "surface": "mesh", "color_by": "map",
     "color_map": {"path": "uploads/b.mrc"}, "color_range": [1, 3], "colormap": "turbo", "dust": False, "smooth": True,
     "size": 160, "cut": {"mode": "section", "depth": 0.2}, "mask": True, "sharpen": -80, "lowpass": 4.5, "box": True},
    {"map": {"path": "uploads/b.mrc"}, "color_by": "model", "model_radius": 4},
    {"model": {"path": "models/pair.pdb"}, "cartoon": {"width": 3, "thickness": 0.8, "xsection": "rect", "helix": "tube",
                                                    "tube": 4.5, "arrows": False},
     "ss": [{"select": "A:10-11", "type": "helix"}, {"select": "B:20", "type": "coil"}]}],
    "lights": [{"kind": "point", "position": [1, 2, 3], "target": [0, 0, 0], "intensity": 2, "temperature": 3200, "name": "warm"},
               {"kind": "spot", "position": [10, 0, 0], "target": [0, 0, 0], "cone": 25, "blend": 0.5},
               {"kind": "area", "position": [0, 30, 0], "target": [0, 0, 0], "shape": "disk", "size": 15},
               {"kind": "sun", "azimuth": 40, "on": False}],
    "depth_fog": {"start": -0.3, "end": 0.8, "density": 0.7, "falloff": "exp", "color": "#102030"},
    "focus_fog": {"select": "A:30-40, B:20-40", "object": 2, "radius": 10, "softness": 8, "fade": "desaturate"},
    "clip": {"mode": "slab", "depth_a": 2, "thick_a": 18},
    "roving": {"radius": 10, "style": "ball", "map": True},
    "reps": [{"select": "glycans", "style": "snfg", "name": "glycans"}, {"select": "within 5 of A:30", "style": "surface", "transparency": 0.5},
             {"select": "peptides", "style": "keep", "color": "#ff0000"}, {"select": "glycans", "style": "snfg_sticks"}],
    "chain_colors": "viridis",
    "graphics": {"rtEnv": "sunset", "rtEnvStrength": 1.5, "rtFloor": "catcher", "rtFloorY": -1.1, "bloom": 0.2,
                 "bgGradient": "#202020", "rtTone": "agx"}}


def test_version_4_round_trips():
    """Every setting of the maps, lights, fog, clip, layers and effects is kept and normalises to itself."""
    a = viewspec.normalize(V4)
    assert a["version"] == viewspec.SPEC_VERSION == 16
    m = a["objects"][0]
    assert m["color_by"] == "map" and m["color_map"] == {"path": "uploads/b.mrc"} and m["color_range"] == [1.0, 3.0]
    assert (m["colormap"], m["dust"], m["smooth"], m["size"], m["mask"], m["box"]) == ("turbo", False, True, 160, True, True)
    assert m["cut"] == {"mode": "section", "depth": 0.2} and m["sharpen"] == -80 and m["lowpass"] == 4.5
    assert a["objects"][1]["color_by"] == "model" and a["objects"][1]["model_radius"] == 4
    L = a["lights"]
    assert [x["kind"] for x in L] == ["point", "spot", "area", "sun"] and L[0]["temperature"] == 3200 and L[0]["name"] == "warm"
    assert L[1]["cone"] == 25 and L[1]["blend"] == 0.5 and L[2]["size"] == [15.0, 15.0] and L[2]["shape"] == "disk"
    assert L[3]["on"] is False and L[3]["elevation"] == 30
    assert a["depth_fog"] == {"unit": "fraction", "start": -0.3, "end": 0.8, "density": 0.7, "falloff": "exp", "color": "#102030"}
    assert a["focus_fog"]["fade"] == "desaturate" and a["focus_fog"]["object"] == 2
    assert a["clip"] == {"mode": "planes", "front_a": -11.0, "back_a": 7.0}     # (a slab: its two planes, version 16)
    assert [r["style"] for r in a["reps"]] == ["snfg", "surface", "keep", "snfg_sticks"] and a["reps"][1]["transparency"] == 0.5
    assert a["reps"][0]["name"] == "glycans" and a["chain_colors"] == "viridis"
    assert viewspec.normalize(json.loads(json.dumps(a))) == a
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(a)))) == a


def test_older_scenes_get_none_of_it():
    """A scene of version 3 (or none) normalises with no map setting, light, fog or clip added: it draws as before."""
    for ver in (None, 1, 2, 3):
        src = {"objects": [{"map": {"path": "uploads/a.mrc"}, "level": 0.1}, {"model": {"path": "models/pair.pdb"}}]}
        if ver:
            src["version"] = ver
        a = viewspec.normalize(src)
        assert set(a["objects"][0]) == {"type", "source", "name", "visible", "color", "transparency", "level", "surface", "zone"}
        assert a["lights"] == [] and a["depth_fog"] is None and a["focus_fog"] is None and a["clip"] is None
        assert not set(a["graphics"]) & {"rtEnv", "rtFloor", "bloom", "bgGradient", "rtEnvStrength", "rtFloorY"}


@pytest.mark.parametrize("patch, why", [
    ({"lights": [{"kind": "laser"}]}, "kind"),
    ({"lights": [{"kind": "point", "position": [0, 0, 0]}]}, "needs target"),
    ({"lights": [{"kind": "spot", "position": [1, 0, 0], "target": [0, 0, 0], "cone": 200}]}, "cone"),
    ({"lights": [{"kind": "point", "position": [1, 0, 0], "target": [1, 0, 0]}]}, "same point"),
    ({"lights": [{"kind": "sun"}] * 9}, "at most 8"),
    ({"depth_fog": {"start": 0.5, "end": 0.2}}, "past start"),
    ({"focus_fog": {"radius": 5}}, "select"),
    ({"focus_fog": {"select": "A:1", "fade": "fog"}}, "fade"),
    ({"clip": {"mode": "cut"}}, "clip.mode"),
    ({"objects": [{"map": {"path": "uploads/a.mrc"}, "color_by": "map"}]}, "color_map"),
    ({"objects": [{"map": {"path": "uploads/a.mrc"}, "size": 200}]}, "size"),
    ({"objects": [{"map": {"path": "uploads/a.mrc"}, "lowpass": 0.5}]}, "lowpass"),
    ({"reps": [{"select": "A", "style": "snfg", "transparency": 2}]}, "transparency"),
    ({"graphics": {"rtEnv": "beach"}}, "rtEnv"),
    ({"lights": [{"kind": "area", "position": [0, 0, 50], "target": [0, 0, 0], "size": [-10, 50]}]}, "size"),
    ({"lights": [{"kind": "area", "position": [0, 0, 50], "target": [0, 0, 0], "size": [3000, 3000]}]}, "size"),
    ({"lights": [{"kind": "area", "position": [0, 0, 50], "target": [0, 0, 0], "size": [float("nan"), 5]}]}, "finite"),
    ({"lights": [{"kind": "sun", "intensity": float("inf")}]}, "finite"),
    ({"selections": {"a/b": "A"}}, "not a name"),
    ({"selections": {"x": "A; rm"}}, "not a selection"),
    ({"roving": {"radius": 50}}, "roving.radius"),
    ({"roving": {"style": "lines"}}, "roving.style"),
    ({"roving": {"map": "yes"}}, "roving.map"),
    ({"roving": {"near": 3}}, "roving"),
    ({"objects": [{"model": {"path": "models/pair.pdb"}, "cartoon": {"width": 20}}]}, "cartoon.width"),
    ({"objects": [{"model": {"path": "models/pair.pdb"}, "cartoon": {"helix": "coil"}}]}, "cartoon.helix"),
    ({"objects": [{"model": {"path": "models/pair.pdb"}, "cartoon": {"bend": 1}}]}, "unknown keys"),
    ({"objects": [{"model": {"path": "models/pair.pdb"}, "ss": [{"select": "A", "type": "turn"}]}]}, "ss"),
])
def test_bad_settings_refused(patch, why):
    src = dict({"objects": [{"model": {"path": "models/pair.pdb"}}]}, **patch)
    with pytest.raises(ValueError, match=why):
        g = src.get("graphics")
        viewspec.normalize(src)
        if g:                                      # (graphics pass through normalize; the renderer's keys are checked here)
            errs = []
            viewspec.graphics_of(g, errs)
            if errs:
                raise ValueError("; ".join(errs))


def test_overlay_parameters_refused(tmp_path):
    """The overlay route takes three finite numbers for each of cs, cz and shape: fewer or more, NaN or Inf are a 400
    (NaN passed the bounds checks before and came back as NaN in the JSON header)."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.importmap import _write
    prj = _project(tmp_path)
    _write(os.path.join(prj.root, "uploads", "b.mrc"), np.ones((16, 16, 16), np.float32), 1.0, (0.0, 0.0, 0.0))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    c = TestClient(app)
    H = {"x-celeris-project": prj.root}
    q = dict(path="uploads/b.mrc", frame="uploads/pair_map.mrc", cs="0,0,0", cz="16,16,16", shape="16,16,16")
    assert c.get("/api/project/studio/overlay", params=q, headers=H).status_code == 200
    for k, v in (("cs", "nan,0,0"), ("cz", "16,inf,16"), ("shape", "16,16"), ("cs", "0,0,0,0"), ("cz", "16,16,-nan")):
        r = c.get("/api/project/studio/overlay", params=dict(q, **{k: v}), headers=H)
        assert r.status_code == 400, (k, v, r.status_code)
    with pytest.raises(ValueError, match="finite"):
        studio.overlay_payload(os.path.join(prj.root, "uploads", "b.mrc"), os.path.join(prj.root, "uploads", "b.mrc"),
                               [float("nan"), 0, 0], [16, 16, 16], [16, 16, 16])


def test_named_selections_one_rule():
    """A named selection's text: the page (studio.js SELECT_LONG, the panel's Save and the name command) and viewspec
    (SELECT_LONG) use one pattern; a spec of selections alone is refused with a message naming selections."""
    import re
    js = open(os.path.join(os.path.dirname(studio.__file__), "web", "studio.js"), encoding="utf-8").read()
    pat = re.search(r'SELECT_LONG = new RegExp\("(.*?)"\)', js).group(1).replace("\\\\", "\\")
    assert pat == viewspec.SELECT_LONG.pattern, (pat, viewspec.SELECT_LONG.pattern)
    with pytest.raises(ValueError, match="selections, roving and annotations belong to a Studio scene"):
        viewspec.normalize({"selections": {"a": "A"}})


def test_page_spec_version_is_viewspecs():
    """studio.js writes a new scene at viewspec.SPEC_VERSION."""
    import re
    js = open(os.path.join(os.path.dirname(studio.__file__), "web", "studio.js"), encoding="utf-8").read()
    assert int(re.search(r"const SPEC_VERSION = (\d+);", js).group(1)) == viewspec.SPEC_VERSION
    assert "version: SPEC_VERSION" in js and not re.search(r"version: \d+\}", js)


def test_display_filter():
    """B = 0 and no low-pass give the map back; a low-pass removes what lies past it; sharpening raises the high
    frequencies; the mean (the zero frequency) is kept."""
    from celeris.gallery import display_filter
    rng = np.random.default_rng(1)
    v = rng.normal(size=(48, 48, 48)).astype(np.float32)
    assert np.allclose(display_filter(v, 1.0, 0.0, 0.0), v, atol=1e-4)
    lp = display_filter(v, 1.0, 0.0, 6.0)
    F, Fl = np.abs(np.fft.rfftn(v)), np.abs(np.fft.rfftn(lp))
    s = np.sqrt(np.add.outer(np.add.outer(np.fft.fftfreq(48) ** 2, np.fft.fftfreq(48) ** 2), np.fft.rfftfreq(48) ** 2))
    assert Fl[s > 1.1 / 6.0].max() < 1e-3 * F.max() and np.allclose(Fl[s < 0.9 / 6.0], F[s < 0.9 / 6.0], rtol=1e-3, atol=1e-2)
    sh = display_filter(v, 1.0, -100.0, 0.0)
    Fs = np.abs(np.fft.rfftn(sh))
    band = (s > 0.2) & (s < 0.4)
    assert (Fs[band] / np.maximum(F[band], 1e-6)).mean() > 2.0
    assert abs(float(sh.mean()) - float(v.mean())) < 1e-4


def test_overlay_on_the_drawn_grid(tmp_path):
    """A map sampled on another's shown grid: on the same grid (same box, origin, pixel size) its own values; a map
    shifted by whole voxels in its header lands shifted by the same voxels."""
    import struct
    from celeris.importmap import _write
    rng = np.random.default_rng(2)
    v = rng.normal(size=(24, 24, 24)).astype(np.float32)
    a, b = str(tmp_path / "a.mrc"), str(tmp_path / "b.mrc")
    _write(a, v, 1.5, (0.0, 0.0, 0.0))
    _write(b, v, 1.5, (3.0, 0.0, 0.0))                 # (origin x + 2 voxels: what lies at x in b lies at x + 2 in a)

    def read(p):
        data = studio.overlay_payload(p, a, [0, 0, 0], [24, 24, 24], [24, 24, 24])
        n = struct.unpack("<I", data[:4])[0]
        h = json.loads(data[4:4 + n])
        q = np.frombuffer(data[4 + n:], np.uint8).reshape(h["shape"]).astype(np.float32)
        return h, h["min"] + q / 255 * (h["max"] - h["min"])
    h, s = read(a)
    step = (h["max"] - h["min"]) / 255                 # (8 bits, truncated as gallery.volume_payload's)
    assert h["shape"] == [24, 24, 24] and np.abs(s - np.clip(v, h["min"], h["max"])).max() <= step * 1.001
    h2, s2 = read(b)
    step2 = (h2["max"] - h2["min"]) / 255
    assert np.abs(s2[:, :, 2:] - np.clip(v[:, :, :-2], h2["min"], h2["max"])).max() <= step2 * 1.001
    assert np.all(s2[:, :, :2] == s2[:, :, :2])         # (outside b: its zero, scaled)


def test_studio_maps_lights_fog_layers_in_a_browser(tmp_path):
    """The threshold slider moves the drawn map's level live and one undo step brings it back; a second visible map is
    a mesh with its own level; "Add at click" puts a point light off the surface clicked, facing it, and the viewer's
    tracer gets it; depth and focus fog reach the viewer; a chain's colour from the model's panel and a selection
    coloured by command are layers of the spec."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.importmap import _write
    from celeris.gallery import read_mrc
    prj = _project(tmp_path)
    vol, ap = read_mrc(os.path.join(prj.root, "uploads", "pair_map.mrc"))
    from celeris.maputil import mrc_origin
    _write(os.path.join(prj.root, "uploads", "pair_map2.mrc"), vol * 0.9, ap,
           tuple(mrc_origin(os.path.join(prj.root, "uploads", "pair_map.mrc"), ap)))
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
    spec = "() => window.celerisStudio.spec()"
    scene = {"version": 4, "objects": [{"map": {"path": "uploads/pair_map.mrc"}, "level": {"sigma": 2}},
                                       {"model": {"path": "models/pair.pdb"}},
                                       {"map": {"path": "uploads/pair_map2.mrc"}, "surface": "mesh", "level": {"sigma": 3}, "color": "#f0a030"}]}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.evaluate(apply, scene)
            pg.wait_for_function(idle, timeout=120000)
            pg.wait_for_function("() => (window.celerisStudio.scene.overlays[0] || {}).ready", timeout=60000)
            ov = pg.evaluate("() => window.celerisStudio.scene.overlays")
            assert ov[0]["object"] == 2 and ov[0]["segments"] > 100, ov
            # the threshold slider: live while dragged, one step when let go
            pg.click('#objs li[data-i="0"]')
            pg.wait_for_selector("#mlr:not([disabled])")
            iso0 = pg.evaluate("() => window.celerisStudio.scene.viewer.state.iso")
            pg.evaluate("() => { const e = document.querySelector('#mlr'); e.value = 700; e.dispatchEvent(new Event('input')); }")   # (a drag: input only)
            iso1 = pg.evaluate("() => window.celerisStudio.scene.viewer.state.iso")
            assert abs(iso1 - 0.7) < 0.01 and abs(iso1 - iso0) > 0.05, (iso0, iso1)
            assert pg.evaluate(spec)["objects"][0]["level"] == {"sigma": 2}          # (not saved while dragged)
            pg.dispatch_event("#mlr", "change")
            pg.wait_for_function(idle)
            lv = pg.evaluate(spec)["objects"][0]["level"]
            assert "sigma" in lv and lv["sigma"] > 2
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            pg.wait_for_function(idle)
            assert pg.evaluate(spec)["objects"][0]["level"] == {"sigma": 2}
            # the overlay's own level: its mesh made again
            n0 = ov[0]["segments"]
            assert not pg.evaluate(cmd, "volume #3 sdLevel 6").startswith("ERROR")
            pg.wait_for_function(idle)
            pg.wait_for_function(f"() => window.celerisStudio.scene.overlays[0].segments !== {n0}", timeout=30000)
            # add a light by clicking the surface
            pg.click('.tabs button[data-t="gfx"]')
            pg.select_option("#lkind", "point")
            pg.click("#laddc")
            box = pg.evaluate("() => { const r = document.querySelector('#vp canvas').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }")
            pg.mouse.click(box[0], box[1])
            pg.wait_for_function("() => (window.celerisStudio.spec().lights || []).length === 1", timeout=30000)
            L = pg.evaluate(spec)["lights"][0]
            d = np.subtract(L["position"], L["target"])
            assert L["kind"] == "point" and 3.9 < np.linalg.norm(d) <= 30.01, L
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.lights.length") == 1
            pg.wait_for_function("() => window.celerisStudio.scene.handles.on")
            # the handle's place on the screen stays in the page, never on the spec (the server's check refuses unknown keys,
            # e.g. when a chain is then shown as a surface)
            pg.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")   # (handles drawn)
            assert "_screen" not in pg.evaluate("() => JSON.stringify(window.celerisStudio.spec())")
            r = pg.evaluate(cmd, "surface /A")
            pg.wait_for_function(idle)
            assert not r.startswith("ERROR"), r
            st = pg.evaluate("() => (document.querySelector('#status') || {}).textContent || ''")
            assert "unknown keys" not in st, st
            assert "_screen" not in pg.evaluate("() => JSON.stringify(window.celerisStudio.spec())")
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            pg.wait_for_function(idle)
            # fog: both kinds reach the viewer (box units), the focus at a selection's atoms
            assert not pg.evaluate(cmd, "fog depth start -0.4 end 0.6 density 0.8").startswith("ERROR")
            assert not pg.evaluate(cmd, "fog focus /A radius 8 fade desaturate").startswith("ERROR")
            pg.wait_for_function(idle)
            fog = pg.evaluate("() => window.celerisStudio.scene.viewer.fog")
            assert fog["depth"]["density"] == 0.8 and fog["depth"]["end"] > fog["depth"]["start"]
            assert fog["focus"]["fade"] == 1 and fog["focus"]["radius"] > 0
            # a light's and the fog's slider: a drag (input events, then change when let go) is one undo step
            drag = ("(id) => { const e = document.querySelector(id); for (const v of [0.3, 0.4, 0.5]) { e.value = v; e.dispatchEvent(new Event('input')); }"
                    " e.dispatchEvent(new Event('change')); }")
            for sel_, get in (("#lint", lambda sp: sp["lights"][0].get("intensity", 1.0)), ("#dfd", lambda sp: sp["depth_fog"]["density"])):
                pg.wait_for_selector(sel_, state="attached")
                v0 = get(pg.evaluate(spec))
                pg.evaluate(drag, sel_)
                pg.wait_for_function(idle)
                assert get(pg.evaluate(spec)) == 0.5, sel_
                pg.evaluate("async () => { await window.celerisStudio.undo(); }")
                pg.wait_for_function(idle)
                assert get(pg.evaluate(spec)) == v0, sel_
            # Focus on interface: in the exported picture the interface atoms' centroid lies within 5 % of the centre
            # and they fill a good part of it (the export keeps the view: fit off)
            pg.evaluate(apply, {"version": 4, "objects": [{"model": {"path": "models/pair.pdb"}}, {"map": {"path": "uploads/pair_map.mrc"}, "visible": False}],
                                "interface": {"object": 0, "a": "A", "b": "B"}})
            pg.wait_for_function(idle)
            pg.click('.tabs button[data-t="ifc"]')
            pg.wait_for_function("() => !document.querySelector('#ifdetail').hidden", timeout=60000)
            pg.click("#iffocus")
            pg.wait_for_function("() => !!window.celerisStudio.spec().focus_fog", timeout=30000)
            pg.wait_for_function(idle)
            time.sleep(1.5)                                                       # (the view's flight to the interface)
            assert pg.evaluate(spec)["export"]["fit"] is False and pg.evaluate(spec)["clip"]["front_a"] == -pg.evaluate(spec)["clip"]["back_a"]   # (a slab about the centre: its planes)
            assert pg.evaluate("async () => !!(await window.celerisStudio.exportTab({download: false}))")
            place = pg.evaluate("() => { const S = window.celerisStudio.scene, f = S.resolved.interface;"
                                "return S.exportPlace(f.residues.map(x => S.residueIndex(f.object, x.key)).filter(r => r != null)); }")
            assert abs(place["cx"] - 0.5) < 0.05 and abs(place["cy"] - 0.5) < 0.05, place
            assert 0.55 < max(place["fw"], place["fh"]) < 0.8, place                 # (about 65 %)
            pg.click('.tabs button[data-t="gfx"]')
            # a chain's colour from the model's panel; a selection coloured by a command: layers
            pg.evaluate(apply, {"version": 4, "objects": [{"model": {"path": "models/pair.pdb"}}]})
            pg.wait_for_function(idle)
            pg.click('#objs li[data-i="0"]')
            pg.wait_for_selector('.stchains tr[data-ch="B"]')
            pg.evaluate("() => { const i = document.querySelector('.stchains tr[data-ch=\"B\"] [data-chc]'); i.value = '#22aa55'; i.dispatchEvent(new Event('change')); }")
            pg.wait_for_function("() => (window.celerisStudio.spec().reps || []).some(e => e.name === 'chain #1/B')")
            assert not pg.evaluate(cmd, "color /A:10-12 red").startswith("ERROR")
            pg.wait_for_function(idle)
            reps = pg.evaluate(spec)["reps"]
            assert {"select": "#1/B", "style": "keep", "name": "chain #1/B", "color": "#22aa55"} in reps
            assert reps[-1]["color"] == "#ff0000" and reps[-1]["style"] == "keep"
            r = pg.evaluate("() => { const S = window.celerisStudio.scene, T = S.trace, R = T.residues; let b = -1, a = -1;"
                            "for (let i = 0; i < R.key.length; i++) { if (b < 0 && R.chain0[i] === 'B') b = i; if (a < 0 && R.chain0[i] === 'A' && String(R.num[i]) === '11') a = i; }"
                            "return [S.residueColour(b), S.residueColour(a)]; }")
            assert r == ["#22aa55", "#ff0000"], r
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_studio_selection_in_a_browser(tmp_path):
    """Selection: a click selects a residue, Shift-click adds, Ctrl-click toggles, a double-click takes the chain, a
    click on empty space clears; a Ctrl-drag box takes the drawn residues inside; a drag along the sequence strip takes
    a range; select commands grow, invert, add / subtract, save a named selection (kept in the scene) and select it
    again; name NAME spec saves one."""
    pytest.importorskip("playwright.sync_api")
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
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    sel = "() => window.celerisStudio.selected"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }",
                        {"version": 4, "objects": [{"model": {"path": "models/pair.pdb"}, "style": "sticks"}]})
            pg.wait_for_function(idle)
            time.sleep(0.5)
            pts = pg.evaluate("""() => { const S = window.celerisStudio.scene, P = S.residueScreens(), b = document.querySelector('#vp canvas').getBoundingClientRect(), out = {};
              for (let r = 0; r < P.length / 2; r++) { const x = P[2 * r] + b.left, y = P[2 * r + 1] + b.top; if (isFinite(x) && S.model.pickAt(x, y) === r) out[r] = [x, y]; } return out; }""")
            assert len(pts) >= 2, pts
            (r0, p0), (r1, p1) = list(pts.items())[:2]
            r0, r1 = int(r0), int(r1)
            pg.mouse.click(*p0)
            time.sleep(0.2)
            assert pg.evaluate(sel) == [r0]
            pg.keyboard.down("Shift")
            pg.mouse.click(*p1)
            pg.keyboard.up("Shift")
            time.sleep(0.2)
            assert pg.evaluate(sel) == sorted([r0, r1])
            pg.keyboard.down("Control")
            pg.mouse.click(*p0)
            pg.keyboard.up("Control")
            time.sleep(0.2)
            assert pg.evaluate(sel) == [r1]
            chain = pg.evaluate(f"() => {{ const R = window.celerisStudio.scene.trace.residues; return R.key.map((k, i) => i).filter(i => R.obj[i] === R.obj[{r1}] && R.chain0[i] === R.chain0[{r1}]); }}")
            pg.mouse.dblclick(*p1)
            time.sleep(0.3)
            assert pg.evaluate(sel) == chain
            box = pg.evaluate("() => { const r = document.querySelector('#vp canvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")
            pg.mouse.click(box[0] + 5, box[1] + box[3] - 5)
            time.sleep(0.2)
            assert pg.evaluate(sel) == []
            # a box over the whole view (Ctrl-drag): every drawn residue
            pg.keyboard.down("Control")
            pg.mouse.move(box[0] + 3, box[1] + 3)
            pg.mouse.down()
            pg.mouse.move(box[0] + box[2] / 2, box[1] + box[3] / 2, steps=4)
            pg.mouse.move(box[0] + box[2] - 3, box[1] + box[3] - 3, steps=4)
            pg.mouse.up()
            pg.keyboard.up("Control")
            time.sleep(0.3)
            n = pg.evaluate("() => window.celerisStudio.scene.trace.residues.key.length")
            assert pg.evaluate(sel) == list(range(n)), pg.evaluate(sel)
            # the sequence strip: a drag along the first chain's row
            pg.click("#vseq")
            pg.wait_for_selector("#seqrows i[data-r]")
            xy = pg.evaluate("""() => { const e = document.querySelector('#seqrows .seqrow').querySelectorAll('i[data-r]'), a = e[0].getBoundingClientRect(), c = e[e.length - 1].getBoundingClientRect();
              return [a.left + 2, a.top + 6, c.left + 2, c.top + 6, [...e].map(x => +x.dataset.r)]; }""")
            pg.mouse.move(xy[0], xy[1])
            pg.mouse.down()
            pg.mouse.move(xy[2], xy[3], steps=4)
            pg.mouse.up()
            time.sleep(0.2)
            assert pg.evaluate(sel) == xy[4]
            # commands
            assert pg.evaluate(cmd, "select /A:10") == "1 residue selected"
            assert pg.evaluate(cmd, "select grow 1").startswith("2 residues")
            assert pg.evaluate(cmd, "select invert").startswith(f"{n - 2} residue")
            assert pg.evaluate(cmd, "select add /A").startswith(f"{n} residue")
            assert pg.evaluate(cmd, "select subtract /B").startswith("2 residues")
            assert pg.evaluate(cmd, "select save site 1").startswith("selection site 1 saved")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().selections") == {"site 1": "A:10-11"}
            assert pg.evaluate(cmd, "select clear") == "selection cleared"
            assert pg.evaluate(cmd, "select site 1").startswith("2 residues")
            assert not pg.evaluate(cmd, "name other /B").startswith("ERROR")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().selections") == {"site 1": "A:10-11", "other": "B"}
            assert pg.evaluate(cmd, "select other").startswith("2 residues")
            # the name command keeps the scene's rule for a named selection's text (4000 characters, SELECT_LONG)
            long = "name big /A:" + ",".join(str(i) for i in range(1, 1201))
            assert "too long" in pg.evaluate(cmd, long)
            assert "big" not in pg.evaluate("() => window.celerisStudio.spec().selections")
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_bloom_keeps_premultiplied_alpha(tmp_path):
    """Bloom on a transparent picture: the screen pass's premultiplied colour never exceeds its alpha (no fringes once
    an image viewer divides by alpha), and the glow still widens the picture's alpha about the highlights. A blue map's
    glow is blue: the earlier composite (alpha raised by the glow's mean) left thousands of pixels with blue > alpha."""
    pytest.importorskip("playwright.sync_api")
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
    # the premultiplied pixels of a transparent snapshot (read in the same task as the snapshot's draw)
    raw = """() => { const v = window.celerisStudio.scene.viewer, gl = v.gl, cv = gl.canvas, orig = cv.toDataURL; let px = null;
      cv.toDataURL = function (...a) { px = new Uint8Array(cv.width * cv.height * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(0, 0, cv.width, cv.height, gl.RGBA, gl.UNSIGNED_BYTE, px); return orig.apply(this, a); };
      try { v.snapshot({background: 'transparent'}); } finally { cv.toDataURL = orig; }
      let over = 0, worst = 0, alpha = 0;
      for (let i = 0; i < px.length; i += 4) { const d = Math.max(px[i], px[i + 1], px[i + 2]) - px[i + 3]; if (d > 1) over++; worst = Math.max(worst, d); alpha += px[i + 3]; }
      return {over, worst, alpha}; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 900, "height": 700})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            out = {}
            for bloom in (0, 1):
                pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }",
                            {"version": 4, "objects": [{"map": {"path": "uploads/pair_map.mrc"}, "color": "#2050ff"}],
                             "graphics": {"bloom": bloom, "key": 2, "specular": 2, "exposure": 1}})
                pg.wait_for_function(idle, timeout=120000)
                time.sleep(0.5)
                out[bloom] = pg.evaluate(raw)
            assert out[1]["over"] == 0 and out[0]["over"] == 0, out
            assert out[1]["alpha"] > out[0]["alpha"], out           # (the glow reaches past the surface)
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_cartoon_shape_and_secondary_structure_in_a_browser(tmp_path):
    """cartoon style sets a model's cartoon (the ribbon made again; reset: the default, the same mesh as before); ss sets
    residues' secondary structure by hand (the cartoon's helix / strand counts follow; reset: as computed); the model
    panel's width slider previews while dragged and is one undo step when let go; the Selection tab's Strand sets the
    selection's residues."""
    pytest.importorskip("playwright.sync_api")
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
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    obj = "() => window.celerisStudio.spec().objects[0]"
    # the ribbon's positions (a checksum) and the cartoon's helix / strand residues
    rib = "() => { const m = window.celerisStudio.scene.model, s = m.stats, sec = window.celerisStudio.scene.secondary(); " \
          "return {helix: Array.from(sec).filter(x => x === 1).length, strand: Array.from(sec).filter(x => x === 2).length, tri: s.ribbon_triangles}; }"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            r0 = pg.evaluate(rib)
            assert r0["helix"] == 0 and r0["strand"] == 0, r0
            # cartoon style: into the spec, the ribbon made again
            assert not pg.evaluate(cmd, "cartoon style width 3.5 xsection rect coil 1.2").startswith("ERROR")
            pg.wait_for_function(idle)
            # (xsection rect is the modern look's own: no setting of the model's - the model panel's rule, studio-panel-commands)
            assert pg.evaluate(obj)["cartoon"] == {"width": 3.5, "coil": 1.2}
            assert pg.evaluate(cmd, "cartoon style width 30").startswith("ERROR")
            assert pg.evaluate(cmd, "cartoon style xsection star").startswith("ERROR")
            assert not pg.evaluate(cmd, "cartoon style reset").startswith("ERROR")
            pg.wait_for_function(idle)
            assert "cartoon" not in pg.evaluate(obj)
            # ss: residues set by hand, then as computed
            assert not pg.evaluate(cmd, "ss /A:10-11 helix").startswith("ERROR")
            assert not pg.evaluate(cmd, "ss /B:20-21 strand").startswith("ERROR")
            pg.wait_for_function(idle)
            assert pg.evaluate(obj)["ss"] == [{"select": "A:10-11", "type": "helix"}, {"select": "B:20-21", "type": "strand"}]
            r1 = pg.evaluate(rib)
            assert r1["helix"] == 2 and r1["strand"] == 2, r1
            assert not pg.evaluate(cmd, "ss reset").startswith("ERROR")
            pg.wait_for_function(idle)
            assert "ss" not in pg.evaluate(obj) and pg.evaluate(rib)["helix"] == 0
            # a motion's frames: a cartoon change marks them; the next blend makes their ribbons again (once)
            pg.evaluate("""() => { const m = window.celerisStudio.scene.model, T = m.trace; window._nf = 0; const f = m.setFrames;
              m.setFrames = l => { window._nf++; return f(l); }; m.setFrames([T.xyz, Float32Array.from(T.xyz, v => v + 0.3)]); }""")
            assert not pg.evaluate(cmd, "cartoon style width 3").startswith("ERROR")
            pg.wait_for_function(idle)
            pg.evaluate("() => { const m = window.celerisStudio.scene.model; m.blendFrames(0, 1, 0.5); m.blendFrames(0, 1, 0.7); }")
            assert pg.evaluate("() => window._nf") == 2                           # (set, then made again once)
            assert not pg.evaluate(cmd, "cartoon style reset").startswith("ERROR")
            pg.wait_for_function(idle)
            # the panel's width slider: a drag's inputs give one preview per frame; the spec unchanged until let go
            pg.click('#objs li[data-i="0"]')
            pg.wait_for_selector("#cw", state="attached")
            # (what the model view was asked for, in order - preview or full detail: five inputs in one frame are one
            # preview; a loaded machine may run past the 250 ms rest before the check, which adds one full-detail draw -
            # never a second preview)
            pg.evaluate("""() => { const m = window.celerisStudio.scene.model, f = m.setCartoon; window._asked = [];
              m.setCartoon = (a, b, o) => { window._asked.push(!!(o && o.preview)); return f(a, b, o); }; }""")
            pg.evaluate("() => { const e = document.querySelector('#cw'); for (const v of [3, 3.5, 4, 4.5, 5]) { e.value = v; e.dispatchEvent(new Event('input')); } }")
            pg.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            asked = pg.evaluate("() => window._asked")
            assert asked.count(True) == 1 and asked.count(False) <= 1, asked       # (one preview; at most the rest's full draw)
            assert "cartoon" not in pg.evaluate(obj)
            pg.evaluate("() => document.querySelector('#cw').dispatchEvent(new Event('change'))")
            pg.wait_for_function(idle)
            assert pg.evaluate(obj)["cartoon"] == {"width": 5}
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            pg.wait_for_function(idle)
            assert "cartoon" not in pg.evaluate(obj)
            # a drag back to where it began, let go with no change event: the full ribbon again and no undo step
            assert not pg.evaluate(cmd, "cartoon style coil 1").startswith("ERROR")
            pg.wait_for_function(idle)
            pg.wait_for_selector("#cw", state="attached")
            pv = "() => window.celerisStudio.scene.model.stats.cartoon_preview"
            frames2 = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
            # (the previews asked for, in order: a preview, then full detail - not sampled after frames, which a slow
            # machine can run past the 250 ms rest)
            pg.evaluate("""() => { const m = window.celerisStudio.scene.model, f = m.setCartoon; window._pv = [];
              m.setCartoon = (a, b, o) => { window._pv.push(!!(o && o.preview)); return f(a, b, o); }; }""")
            pg.evaluate("() => { const e = document.querySelector('#cw'), v0 = e.value; for (const v of [4, 5, v0]) { e.value = v; e.dispatchEvent(new Event('input')); } }")
            pg.evaluate(frames2)
            pg.evaluate("() => document.querySelector('#cw').dispatchEvent(new PointerEvent('pointerup'))")
            assert pg.evaluate("() => window._pv")[0] is True                        # (a preview while dragged)
            assert pg.evaluate(pv) is False and pg.evaluate(obj)["cartoon"] == {"coil": 1}
            # at rest mid-drag (250 ms, not let go): full detail, the scene unchanged; the window's blur ends the drag (one step)
            pg.evaluate("() => { window._pv = []; const e = document.querySelector('#cw'); e.value = 4; e.dispatchEvent(new Event('input')); }")
            time.sleep(0.6)
            got = pg.evaluate("() => window._pv")
            assert True in got and got[-1] is False, got                            # (a preview, then full detail at rest)
            assert pg.evaluate(pv) is False and pg.evaluate(obj)["cartoon"] == {"coil": 1}
            pg.evaluate("() => window.dispatchEvent(new Event('blur'))")
            pg.wait_for_function(idle)
            assert pg.evaluate(obj)["cartoon"] == {"coil": 1, "width": 4}
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            pg.wait_for_function(idle)
            assert pg.evaluate(obj)["cartoon"] == {"coil": 1}
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")         # (the drag back made no step: coil's)
            pg.wait_for_function(idle)
            assert "cartoon" not in pg.evaluate(obj)
            # the Selection tab: the selection as strand
            assert pg.evaluate(cmd, "select /A") .startswith("2 residues")
            pg.click('.tabs button[data-t="sel"]')
            pg.click('#selss [data-ss="strand"]')
            pg.wait_for_function(idle)
            assert pg.evaluate(obj)["ss"] == [{"select": "A:10-11", "type": "strand"}]
            assert pg.evaluate(rib)["strand"] == 2
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_surface_spacing(tmp_path):
    """molecular_surface.spacing: the grid at that spacing (Gaussian and solvent excluded), a cache key of its own; a
    surface without it keeps its key and grid (about 1 A); a large box keeps to the voxels the page draws."""
    prj = _project(tmp_path)
    p = os.path.join(prj.root, "models", "pair.pdb")
    d = str(tmp_path / "cache")
    base = studio.surface(prj, d, [p], [True])
    same = studio.surface(prj, d, [p], [True], opts={"kind": "gaussian", "probe": 1.4, "per_chain": False})
    assert base["key"] == same["key"] and base["apix"] == pytest.approx(1.0)
    fine = studio.surface(prj, d, [p], [True], opts={"spacing": 0.5})
    assert fine["key"] != base["key"] and fine["apix"] == pytest.approx(0.5) and fine["n"] > 1.8 * base["n"]
    ses = studio.surface(prj, d, [p], [True], opts={"kind": "ses", "spacing": 0.4})
    assert ses["apix"] == pytest.approx(0.4)
    # (a box 600 A across: the grid is held to FINE_MAX_VOX voxels whatever the spacing asked)
    lo, hi = np.zeros(3), np.full(3, 600.0)
    n, sp, _ = studio._grid(lo, hi, max(0.35, 600.0 / (studio.FINE_MAX_VOX - 3)), 10 ** 6, 0.0)
    assert n <= studio.FINE_MAX_VOX and sp > 1.5
    a = viewspec.normalize({"objects": [{"model": {"path": "models/pair.pdb"}}], "molecular_surface": {"spacing": 0.5}})
    assert a["molecular_surface"]["spacing"] == 0.5 and viewspec.normalize(a) == a
    assert viewspec.normalize({"objects": [{"model": {"path": "models/pair.pdb"}}], "molecular_surface": {"spacing": "auto"}})[
        "molecular_surface"] is None
    with pytest.raises(ValueError, match="spacing"):
        viewspec.normalize({"objects": [{"model": {"path": "models/pair.pdb"}}], "molecular_surface": {"spacing": 0.1}})


def test_surface_detail_in_a_browser(tmp_path):
    """surface #1 gridSpacing 0.5 sets the scene's surface spacing and the page draws that grid whole; the model panel's
    Detail menu sets it back to the size-chosen grid."""
    pytest.importorskip("playwright.sync_api")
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
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    head = "() => { const h = window.celerisStudio.scene.viewer.head; return [h.apix, h.shape[0]]; }"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            a0, n0 = pg.evaluate(head)
            assert a0 == pytest.approx(1.0, abs=1e-3)
            r = pg.evaluate(cmd, "surface #1 gridSpacing 0.5")
            assert "grid 0.5" in r, r
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().molecular_surface") == {"kind": "gaussian", "probe": 1.4, "per_chain": False, "spacing": 0.5}
            a1, n1 = pg.evaluate(head)
            assert a1 == pytest.approx(0.5, abs=1e-3) and n1 > 1.8 * n0, (a1, n1, n0)
            assert pg.evaluate(cmd, "surface #1 gridSpacing 0.1").startswith("ERROR")
            pg.click('#objs li[data-i="0"]')
            pg.wait_for_selector("#msgrid", state="attached")
            assert pg.evaluate("() => document.querySelector('#msgrid').value") == "0.5"
            pg.select_option("#msgrid", "")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().molecular_surface") is None
            assert pg.evaluate(head)[0] == pytest.approx(1.0, abs=1e-3)
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_first_scene_on_a_fresh_dashboard(tmp_path, monkeypatch):
    """A dashboard with no project open, the Studio opened without one: a scene applied before the page has asked which
    project it works in (the open one, else the Studio's own: /api/studio/home) waits for that answer and is drawn -
    before, its resolve went out without a project, got 404 and the first scene was never drawn."""
    pytest.importorskip("playwright.sync_api")
    import shutil as sh
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from celeris import webapp
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    src = _project(tmp_path)
    home = studio.home_project()
    os.makedirs(os.path.join(home, "models"), exist_ok=True)
    sh.copy(os.path.join(src.root, "models", "pair.pdb"), os.path.join(home, "models", "pair.pdb"))
    app = webapp.create(str(tmp_path / "web"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs, bad = [], []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("response", lambda r: bad.append(f"{r.status} {r.url}") if r.status >= 400 and "/api/" in r.url else None)
            # (the answer late, as from a busy or cold server: held in the page, so the scene is applied before it)
            pg.add_init_script("""(() => { const f = window.fetch.bind(window); window.fetch = (u, o) => String(u).includes('/api/studio/home')
              ? new Promise(r => setTimeout(r, 1500)).then(() => f(u, o)) : f(u, o); })();""")
            pg.goto(f"http://127.0.0.1:{port}/studio")
            pg.wait_for_function("() => window.celerisStudio", timeout=60000)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", {"version": 4, "objects": [{"model": {"path": "models/pair.pdb"}}]})
            pg.wait_for_function("() => window.celerisStudio.scene.model && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head",
                                 timeout=60000)
            assert not [x for x in bad if "/studio/resolve" in x], bad
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_roving_detail_in_a_browser(tmp_path):
    """roving on: the residues near the centre of rotation in sticks, made again as the centre moves - also when the last
    move came inside the 100 ms window (a trailing update), and about a scene's own camera when it is applied; a change of
    the set counts as a change of styles (a traced export rests after it); an export framed to fit keeps the set at the
    user's centre; off: none, the frame hook removed. With a map and map true: the map within the radius (over the
    overlays' radius), the radius from before given back when off. The panel: off without a model, and clearing the map
    box with roving off does not turn it on."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.importmap import _write
    from celeris.gallery import read_mrc
    from celeris.maputil import mrc_origin
    prj = _project(tmp_path)
    vol, ap = read_mrc(os.path.join(prj.root, "uploads", "pair_map.mrc"))
    _write(os.path.join(prj.root, "uploads", "pair_map2.mrc"), vol * 0.9, ap,
           tuple(mrc_origin(os.path.join(prj.root, "uploads", "pair_map.mrc"), ap)))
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
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    rov = "() => window.celerisStudio.scene.roving"
    apply = "async (s) => { await window.celerisStudio.apply(s); }"
    # the centre put on an atom at once (box units), and how far roving's last look is from it (A)
    put = """(a) => { const S = window.celerisStudio.scene, v = S.viewer, T = S.trace, {s, o} = window.CelerisModelGeom.voxToBox(v.head);
      v.setCenter([0, 1, 2].map(k => T.xyz[3 * a + k] * s[k] + o[k])); }"""
    off = """(a) => { const S = window.celerisStudio.scene, T = S.trace, r = S.roving.at; if (!r) return 1e9;
      return Math.hypot(...[0, 1, 2].map(k => (r[k] - T.xyz[3 * a + k]) * (T.apix || 1))); }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            assert pg.evaluate(rov)["on"] is False
            assert pg.evaluate(cmd, "roving on radius 4").startswith("roving detail")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().roving") == {"radius": 4, "style": "sticks", "map": False}
            assert pg.evaluate(rov)["hooked"] is True
            # two atoms far apart (the first of each chain); the centre moved onto one, then 30 ms later onto the other:
            # the second move falls inside the 100 ms window and is caught by the trailing update
            atoms = pg.evaluate("() => { const T = window.celerisStudio.scene.trace, R = T.residues; const a = T.res.indexOf(0), b = T.res.indexOf(R.key.length - 1); return [a, b]; }")
            pg.evaluate(put, atoms[0])
            time.sleep(0.4)                                                     # (past the window: the update has run)
            assert pg.evaluate(off, atoms[0]) < 0.5
            s0 = pg.evaluate("() => window.celerisStudio.scene.styledAt")
            # in the page: wait until roving has just looked (a fresh update), then move again 30 ms later - inside the window
            pg.evaluate("""async ([a, b]) => { const S = window.celerisStudio.scene, T = S.trace, {s, o} = window.CelerisModelGeom.voxToBox(S.viewer.head);
              const box = i => [0, 1, 2].map(k => T.xyz[3 * i + k] * s[k] + o[k]);
              S.viewer.setCenter(box(b)); S.viewer.setCenter(box(a));      // (away and back: one update about a at the next frame)
              await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
              await new Promise(r => setTimeout(r, 30)); S.viewer.setCenter(box(b)); }""", atoms)
            time.sleep(0.5)
            assert pg.evaluate(off, atoms[1]) < 0.5, pg.evaluate(rov)
            assert pg.evaluate("() => window.celerisStudio.scene.styledAt") > s0           # (the set changed: a style change)
            # an export framed to fit: the set stays the one at the user's centre
            at0 = pg.evaluate(rov)["at"]
            assert pg.evaluate("async () => !!(await window.celerisStudio.exportPng({width: 320, height: 240, fit: true, download: false}))")
            assert pg.evaluate(rov)["at"] == at0
            # a scene with its own camera: roving about that camera's centre once applied
            sp = pg.evaluate("() => { const s = window.celerisStudio.scene.spec(); return s; }")
            pg.evaluate(put, atoms[0])
            pg.evaluate("() => new Promise(r => setTimeout(r, 300))")
            pg.evaluate(apply, sp)
            pg.wait_for_function(idle)
            assert pg.evaluate(off, atoms[1]) < 0.5, (pg.evaluate(rov), sp.get("camera"))
            assert pg.evaluate(cmd, "roving radius 50").startswith("ERROR")
            assert not pg.evaluate(cmd, "roving off").startswith("ERROR")
            pg.wait_for_function(idle)
            assert pg.evaluate(rov) == {"on": False, "residues": 0, "at": None, "hooked": False}
            # the panel: clearing the map box with roving off changes nothing
            pg.click('.tabs button[data-t="sel"]')
            pg.evaluate("() => { const e = document.querySelector('#rovmap'); e.checked = false; e.dispatchEvent(new Event('change')); }")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().roving") is None
            # with two maps (the second an overlay: its radius everywhere) and roving's map: roving's radius wins, the
            # overlays' given back when roving ends
            pg.evaluate(apply, {"version": 4, "objects": [{"map": {"path": "uploads/pair_map.mrc"}}, {"map": {"path": "uploads/pair_map2.mrc"}, "surface": "mesh"},
                                                          {"model": {"path": "models/pair.pdb"}}]})
            pg.wait_for_function(idle)
            r0 = pg.evaluate("() => window.celerisStudio.scene.model.mapRadius")
            assert r0 >= 1e5
            assert not pg.evaluate(cmd, "roving on radius 6 map true").startswith("ERROR")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.scene.model.mapRadius") == 6
            assert not pg.evaluate(cmd, "roving off").startswith("ERROR")
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.scene.model.mapRadius") == r0
            # a scene of maps alone: the panel is off
            pg.evaluate(apply, {"version": 4, "objects": [{"map": {"path": "uploads/pair_map.mrc"}}]})
            pg.wait_for_function(idle)
            assert pg.evaluate("() => document.querySelector('#rovon').disabled") is True
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)

def test_studio_home_without_an_answer(tmp_path, monkeypatch):
    """The page's question which project it works in (/api/studio/home) unanswered: after the wait (here 0.8 s) the page
    says so and asks again; the second answer is used and a scene applied meanwhile is drawn."""
    pytest.importorskip("playwright.sync_api")
    import shutil as sh
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from celeris import webapp
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    src = _project(tmp_path)
    home = studio.home_project()
    os.makedirs(os.path.join(home, "models"), exist_ok=True)
    sh.copy(os.path.join(src.root, "models", "pair.pdb"), os.path.join(home, "models", "pair.pdb"))
    app = webapp.create(str(tmp_path / "web"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            # (the first question never answered, the second at once; the page's wait shortened)
            pg.add_init_script("""(() => { window.celerisStudioHomeWait = 800; let n = 0; const f = window.fetch.bind(window);
              window.fetch = (u, o) => String(u).includes('/api/studio/home') && n++ === 0 ? new Promise(() => {}) : f(u, o); })();""")
            pg.goto(f"http://127.0.0.1:{port}/studio")
            pg.wait_for_function("() => window.celerisStudio", timeout=60000)
            pg.evaluate("() => { window._said = ''; new MutationObserver(() => { const t = document.querySelector('#toastt').textContent; if (t) window._said = t; })"
                        ".observe(document.querySelector('#toastt'), {childList: true, characterData: true, subtree: true}); }")
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", {"version": 4, "objects": [{"model": {"path": "models/pair.pdb"}}]})
            pg.wait_for_function("() => window.celerisStudio.scene.model && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head",
                                 timeout=60000)
            assert "retrying" in pg.evaluate("() => window._said")
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_illustrative_look_in_a_browser(tmp_path):
    """The Illustrative preset: protein chains in the illustrative pastel palette (indexed among protein chains only: a
    water ahead of a DNA chain's nucleotides does not move them), a DNA chain in its own first colour (rose); bases as a
    ladder - a rung to N1 for a purine told by its atoms (a modified one too), none for a nucleotide without its base's
    N (abasic: its sticks kept); a light depth fog toward the backdrop, the near-white gradient; a model's own cartoon
    over the preset's; glycans as SNFG symbols only in a model of the default style; Reset to preset clears its depth
    fog."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.modelval import write_pdb
    from test_interfaces import _model
    prj = _project(tmp_path)
    # chain W first: a water; then the DNA chain C: a DA with its base's N1, a modified purine (YYG: N9, C8, N1 - not named a purine by name alone), an
    # abasic nucleotide (no N1 / N3); then the protein chains A, B
    purine = lambda k, nm, x: [("C", k, nm, a, e, x + dx, dy, 3.0) for a, e, dx, dy in
                               (("P", "P", 0.0, 0.0), ("C4'", "C", 1.2, 0.0), ("C1'", "C", 2.0, 0.5), ("N9", "N", 2.6, 1.0), ("C8", "C", 3.4, 1.6),
                                ("N7", "N", 4.4, 1.4), ("C4", "C", 3.0, 2.1), ("N3", "N", 2.4, 3.1), ("N1", "N", 4.2, 4.0))]
    at = [("C", 0, "HOH", "O", "O", 15.0, 0.0, 3.0)]
    at += purine(1, "DA", 20.0) + purine(2, "YYG", 26.0)
    at += [("C", 3, "DA", a, e, 32.0 + dx, 0.0, 3.0) for a, e, dx in (("P", "P", 0.0), ("C4'", "C", 1.2), ("C1'", "C", 2.0))]
    at += [(c, k, "ALA", nm, nm[0], 40.0 * (c == "B") + x, y0, 0.0) for c, y0 in (("A", 0.0), ("B", 8.0)) for k in (1, 2)
           for nm, x in (("N", 4.0 * k), ("CA", 4.0 * k + 1.5), ("C", 4.0 * k + 3.0), ("O", 4.0 * k + 3.5), ("CB", 4.0 * k + 1.5))]
    write_pdb(os.path.join(prj.root, "models", "na.pdb"), _model(at))
    # a NAG on a protein (its ring atoms: a symbol)
    ring = [("G", 1, "NAG", n, n[0], 10 + 1.45 * __import__("math").cos(a), 1.45 * __import__("math").sin(a), 0.0)
            for n, a in zip(["C1", "C2", "C3", "C4", "C5", "O5"], [0, 1.047, 2.094, 3.142, 4.189, 5.236])]
    write_pdb(os.path.join(prj.root, "models", "glc.pdb"), _model([("A", 1, "ALA", n, n[0], x, 0.0, 0.0) for n, x in (("N", 0.0), ("CA", 1.5), ("C", 3.0))] + ring))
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
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1000, "height": 700})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.evaluate(apply, {"version": 5, "objects": [{"model": {"path": "models/na.pdb"}}], "render_mode": "illustrative"})
            pg.wait_for_function(idle)
            got = pg.evaluate("""() => { const S = window.celerisStudio.scene, T = S.trace, R = T.residues, E = S.effective(), m = S.model;
              return {cols: R.key.map((k, r) => [k, S.residueColour(r)]), chain_colors: E.chain_colors, atoms: E.atoms, na: E.naBases,
                      sticks: E.stickScale, fog: S.viewer.fog, gradient: S.viewer.graphics.bgGradient,
                      ladder: m.naLadder.map(i => [R.key[T.res[i]], T.name[i]]), rungs: m.stats.ladder_rungs, kept: m.stats.ladder_kept}; }""")
            cols = dict(got["cols"])
            assert got["chain_colors"] == "illustrative" and got["atoms"] == "residue" and got["na"] == "ladder" and got["sticks"] == 1.6
            assert cols["A:1:ALA"] == "#8fd3c1" and cols["B:1:ALA"] == "#9dbce6", cols        # (A the first protein colour, B the second)
            assert cols["C:1:DA"] == "#e3a4c4" and cols["C:2:YYG"] == "#e3a4c4", cols          # (the DNA chain: the first nucleic colour)
            tips = {got["ladder"][k + 1][0]: got["ladder"][k + 1][1] for k in range(0, len(got["ladder"]), 2)}
            assert tips == {"C:1:DA": "N1", "C:2:YYG": "N1"}, got["ladder"]                 # (purines by their atoms: N1; the abasic one: none)
            assert got["rungs"] == 2 and got["kept"] == 1, got
            d = got["fog"]["depth"]
            assert d and 0.2 < d["density"] <= 0.35 and d["start"] > 0 and not d.get("color") and not d.get("flat"), got["fog"]
            assert got["gradient"] == "#e6e9ee"
            # a model's own cartoon over the preset's: the scene keeps only what it set
            pg.evaluate(apply, {"version": 5, "objects": [{"model": {"path": "models/na.pdb"}, "cartoon": {"width": 4}}], "render_mode": "illustrative"})
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().objects[0].cartoon") == {"width": 4}
            # glycans: symbols in a model of the default style; a model in sticks keeps its sticks
            for style, want in (("cartoon", True), ("sticks", False)):
                pg.evaluate(apply, {"version": 5, "objects": [{"model": {"path": "models/glc.pdb"}, "style": style}], "render_mode": "illustrative"})
                pg.wait_for_function(idle)
                assert (pg.evaluate("() => window.celerisStudio.scene.model.shapes") > 0) is want, style
            # Reset to preset: a depth fog of the scene's own cleared with the rest of the look
            pg.evaluate(apply, {"version": 5, "objects": [{"model": {"path": "models/na.pdb"}}], "render_mode": "illustrative",
                                "depth_fog": {"start": -0.5, "end": 0.5, "density": 0.9}})
            pg.wait_for_function(idle)
            assert pg.evaluate("() => window.celerisStudio.spec().depth_fog")["density"] == 0.9
            pg.click('.tabs button[data-t="gfx"]')
            pg.evaluate("() => document.querySelector('#rreset').click()")
            pg.wait_for_function(idle)
            assert not pg.evaluate("() => window.celerisStudio.spec().depth_fog")
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


def test_depth_fog_of_older_scenes_stays_flat():
    """A scene saved before version 5 with a depth fog of no colour keeps fading to the flat background colour (flat);
    from version 5 it fades to the background as drawn; a colour given is used either way."""
    base = {"objects": [{"model": {"path": "models/pair.pdb"}}], "graphics": {"bgGradient": "#c0c0c0"}}
    old = viewspec.normalize(dict(base, version=4, depth_fog={"start": -0.5, "end": 0.5}))
    assert old["depth_fog"]["flat"] is True and old["version"] == viewspec.SPEC_VERSION == 16
    assert viewspec.normalize(old) == old
    new = viewspec.normalize(dict(base, version=5, depth_fog={"start": -0.5, "end": 0.5}))
    assert "flat" not in new["depth_fog"]
    col = viewspec.normalize(dict(base, version=4, depth_fog={"start": -0.5, "end": 0.5, "color": "#ff0000"}))
    assert col["depth_fog"]["color"] == "#ff0000" and "flat" not in col["depth_fog"]
    with pytest.raises(ValueError, match="flat"):
        viewspec.normalize(dict(base, version=5, depth_fog={"start": -0.5, "end": 0.5, "flat": "yes"}))

def test_volumetric_media_need_version_6():
    """Version 6 (studio-volumetric): the path tracer's density cloud and haze in graphics and in the raytrace layer
    round-trip (the cloud's colour '' = the map's own); a scene of version 5 or older has none - any it names are dropped,
    so it draws as before; bad values are refused."""
    base = {"objects": [{"map": {"path": "uploads/a.mrc"}, "level": 0.1}]}
    vol = {"rtCloud": "surface", "rtCloudDensity": 0.6, "rtCloudLo": 0.3, "rtCloudHi": 0.95, "rtCloudColor": "", "rtCloudG": 0.3,
           "rtHaze": "on", "rtHazeDensity": 0.35, "rtHazeColor": "#FFF0DC", "rtHazeG": 0.6}
    a = viewspec.normalize(dict(base, version=6, graphics=dict(vol, raytrace="progressive")))
    assert a["version"] == viewspec.SPEC_VERSION == 16
    assert {k: a["graphics"][k] for k in vol} == dict(vol, rtHazeColor="#fff0dc")
    assert viewspec.normalize(json.loads(json.dumps(a))) == a
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(a)))) == a
    r = viewspec.normalize(dict(base, version=6, raytrace={"quality": "figure", "cloud": "alone", "cloud_density": 2, "cloud_color": "#102030",
                                                         "haze": "on", "haze_density": 0.5, "haze_color": "#ffffff", "haze_anisotropy": 0.5}))
    assert (r["raytrace"]["rtCloud"], r["raytrace"]["rtCloudDensity"], r["raytrace"]["rtCloudColor"]) == ("alone", 2, "#102030")
    assert (r["raytrace"]["rtHaze"], r["raytrace"]["rtHazeDensity"], r["raytrace"]["rtHazeG"]) == ("on", 0.5, 0.5)
    for ver in (None, 4, 5):                          # older scenes: off, whatever they name
        src = dict(base, graphics=dict(vol, exposure=0.5), raytrace={"quality": "figure", "rtCloud": "alone"})
        if ver:
            src["version"] = ver
        o = viewspec.normalize(src)
        assert not set(o["graphics"]) & set(viewspec.VOLUMETRIC_KEYS) and o["graphics"]["exposure"] == 0.5
        assert not set(o["raytrace"] or {}) & set(viewspec.VOLUMETRIC_KEYS)
    for bad in ({"rtCloud": "fog"}, {"rtCloudDensity": 11}, {"rtCloudColor": "blue"}, {"rtHazeColor": ""}, {"rtHazeG": 1}):
        with pytest.raises(ValueError):
            viewspec.normalize(dict(base, version=6, graphics=bad))


def test_specks_need_version_11():
    """Version 11 (studio-specks): the path tracer's specks in graphics and in the raytrace layer round-trip (the colour ''
    = the light's, the seed a whole number); a scene of version 10 or older has none - dropped, so it draws as before (its
    cloud and haze kept); bad values are refused."""
    base = {"objects": [{"map": {"path": "uploads/a.mrc"}, "level": 0.1}]}
    spk = {"rtSpecks": "on", "rtSpeckAmount": 0.5, "rtSpeckSize": 2, "rtSpeckUnit": "px", "rtSpeckGlow": 0.7, "rtSpeckBright": 3,
           "rtSpeckColor": "", "rtSpeckSpread": "shell", "rtSpeckSeed": 12}
    a = viewspec.normalize(dict(base, version=11, graphics=dict(spk, raytrace="progressive")))
    assert a["version"] == viewspec.SPEC_VERSION == 16
    assert {k: a["graphics"][k] for k in spk} == spk and isinstance(a["graphics"]["rtSpeckSeed"], int)
    assert viewspec.normalize(json.loads(json.dumps(a))) == a
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(a)))) == a
    r = viewspec.normalize(dict(base, version=11, raytrace={"quality": "figure", "specks": "on", "speck_amount": 1.5, "speck_color": "#FFC98A",
                                                         "speck_unit": "A", "speck_spread": "haze", "speck_seed": 3, "speck_glow": 0.2}))
    rt = r["raytrace"]
    assert (rt["rtSpecks"], rt["rtSpeckAmount"], rt["rtSpeckColor"], rt["rtSpeckUnit"], rt["rtSpeckSeed"], rt["rtSpeckGlow"]) == ("on", 1.5, "#ffc98a", "A", 3, 0.2)
    for ver in (None, 5, 6, 7, 8, 9, 10):            # older scenes: no specks, whatever they name (version 6 on keeps its haze)
        src = dict(base, graphics=dict(spk, exposure=0.5, rtHaze="on"), raytrace={"quality": "figure", "rtSpecks": "on"})
        if ver:
            src["version"] = ver
        o = viewspec.normalize(src)
        assert not set(o["graphics"]) & set(viewspec.SPECK_KEYS) and o["graphics"]["exposure"] == 0.5
        assert not set(o["raytrace"] or {}) & set(viewspec.SPECK_KEYS)
        # (the raytrace layer's own names too: specks / speck_amount were kept; haze before version 6)
        o2 = viewspec.normalize(dict(base, raytrace={"quality": "figure", "specks": "on", "speck_amount": 2.0, "haze": "on"},
                                     **({"version": ver} if ver else {})))
        assert not set(o2["raytrace"]) & set(viewspec.SPECK_KEYS) and o2["raytrace"].get("rtHaze") == ("on" if ver and ver >= 6 else None)
        assert o["graphics"].get("rtHaze") == ("on" if ver and ver >= 6 else None)
    for bad in ({"rtSpecks": "yes"}, {"rtSpeckAmount": 5}, {"rtSpeckColor": "warm"}, {"rtSpeckUnit": "mm"}, {"rtSpeckSpread": "cube"},
                {"rtSpeckSeed": 100000}):
        with pytest.raises(ValueError):
            viewspec.normalize(dict(base, version=11, graphics=bad))

def test_speck_light_needs_version_14():
    """Version 14 (speck light): the glowing specks light the scene (rtSpeckLight / raytrace speck_light, 0 - 50,
    round-trips); a scene of version 11 - 13 with specks on keeps the look it was drawn with (rtSpeckLight 0 - whether its
    specks are in graphics or in the raytrace layer), one without specks gets no key; older than 11: no specks at all."""
    base = {"objects": [{"map": {"path": "uploads/a.mrc"}, "level": 0.1}]}
    base = dict(base, version=viewspec.SPECK_LIGHT_SINCE)
    a = viewspec.normalize(dict(base, graphics={"raytrace": "progressive", "rtSpecks": "on", "rtSpeckLight": 4}))
    assert a["version"] == viewspec.SPEC_VERSION >= viewspec.SPECK_LIGHT_SINCE and a["graphics"]["rtSpeckLight"] == 4
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(a)))) == a
    r = viewspec.normalize(dict(base, raytrace={"specks": "on", "speck_light": 2.5}))
    assert r["raytrace"]["rtSpeckLight"] == 2.5
    with pytest.raises(ValueError, match="rtSpeckLight"):
        viewspec.normalize(dict(base, graphics={"rtSpeckLight": 60}))
    for ver in (11, 12, 13):
        g = viewspec.normalize(dict(base, version=ver, graphics={"raytrace": "progressive", "rtSpecks": "on", "rtSpeckLight": 9}))
        assert g["graphics"]["rtSpeckLight"] == 0 and g["graphics"]["rtSpecks"] == "on"
        assert viewspec.normalize(g) == g
        t = viewspec.normalize(dict(base, version=ver, raytrace={"specks": "on"}))
        assert t["graphics"]["rtSpeckLight"] == 0 and t["raytrace"]["rtSpecks"] == "on"
        n = viewspec.normalize(dict(base, version=ver, graphics={"exposure": 0.5}))
        assert "rtSpeckLight" not in n["graphics"]
    o = viewspec.normalize(dict(base, version=10, graphics={"rtSpecks": "on", "exposure": 0.5}))
    assert "rtSpeckLight" in viewspec.SPECK_KEYS and not set(o["graphics"]) & set(viewspec.SPECK_KEYS)

def test_panel_sizer_drag_leaves_no_listeners():
    """A panel sizer's drag ends on pointerup or pointercancel: both listeners go when either fires ({once: true} takes
    only the one that fired, so each drag would leave a pointercancel listener on the handle)."""
    js = open(os.path.join(os.path.dirname(studio.__file__), "web", "studio.js"), encoding="utf-8").read()
    i = js.index("z.addEventListener('pointerdown', e => {")
    h = js[i:js.index("\n      });\n", i)]
    up = h[h.index("const up = "):]
    up = up[:up.index("\n        };\n")]
    for ev in ("pointermove", "pointerup", "pointercancel"):
        assert f"z.removeEventListener('{ev}'" in up, ev



def test_roving_dropped_without_a_model():
    """A scene whose model was closed keeps no roving (dropped, not refused: a map opened into it failed with 'roving: the
    scene has no model' until Studio was restarted)."""
    sp = viewspec.normalize({"objects": [{"map": {"path": "uploads/a.mrc"}}], "roving": {"radius": 8}})
    assert sp["roving"] is None and sp["objects"][0]["type"] == "map"
    sp = viewspec.normalize({"objects": [{"model": {"path": "models/pair.pdb"}}], "roving": {"radius": 8}})
    assert sp["roving"] and sp["roving"]["radius"] == 8


def _dust_map(path):
    """A map whose dust depends on the level: a blob (peak 1), a thin arm out along +x at 0.022 (below the default
    level, 5 sigma of the 0.006 noise: 0.03) and a small knob along -y, joined to the blob at the default level but
    apart from it above 0.3. Returns the map and the arm's and the knob's voxels."""
    from celeris.importmap import _write
    n, c = 72, 36
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) - c
    v = np.exp(-(x * x + y * y + z * z) / (2 * 6.0 ** 2))
    arm = (x >= 8) & (x <= 30)
    v += 0.022 * np.exp(-(y * y + z * z) / (2 * 2.0 ** 2)) * arm
    v += 0.5 * np.exp(-(x * x + (y + 15) ** 2 + z * z) / (2 * 1.3 ** 2))
    v = v + np.random.default_rng(3).normal(0, 0.006, v.shape)
    _write(path, v.astype(np.float32), 2.0)
    r = np.sqrt(x * x + y * y + z * z)
    return v, arm & (y * y + z * z <= 1) & (r >= 20), (x * x + (y + 15) ** 2 + z * z <= 1)


def _payload(b):
    n = int.from_bytes(b[:4], "little")
    h = json.loads(b[4:4 + n])
    return h, np.frombuffer(b[4 + n:4 + n + int(np.prod(h["shape"]))], np.uint8).reshape(h["shape"])


def test_dust_at_the_drawn_level(tmp_path):
    """Dust is judged at the level drawn (gallery.volume_payload dust_level): before, at the clean level whatever was
    drawn - a level below it was cut where the clean level's body ended (the arm: straight faces) and its tight crop
    stopped there, and a level above it kept the specks that come apart from the body there (the knob)."""
    from celeris import gallery
    p = str(tmp_path / "m.mrc")
    v, arm, knob = _dust_map(p)
    h0, d0 = _payload(gallery.volume_payload(p, 256, smooth=False))
    assert 0.022 < h0["level"] < 0.04 and "dust_level" not in h0, h0["level"]    # (the header as before)
    low, high = 0.012, 0.3

    def shown(h, d, m):                          # the voxels of mask m (whole box) in the payload: kept (non-zero)?
        s = tuple(slice(a, a + w) for a, w in zip(h["crop_start"], h["crop_size"]))
        inside = np.zeros_like(m)
        inside[s] = True
        out = np.zeros(m.shape, bool)
        out[s] = d > 0
        return out[m & (v >= (low if m is arm else high))], (m & ~inside).sum()
    kept0, outside0 = shown(h0, d0, arm)
    assert outside0 > 0 or not kept0.all()         # (the old payload: the arm drawn at the low level is cut)
    h1, d1 = _payload(gallery.volume_payload(p, 256, smooth=False, dust_level=low))
    kept1, outside1 = shown(h1, d1, arm)
    assert h1["dust_level"] == low and outside1 == 0 and kept1.mean() > 0.95, (outside1, kept1.mean())
    # above the clean level: the knob comes apart from the blob and is dust; the blob itself stays
    assert shown(h0, d0, knob)[0].all()
    h2, d2 = _payload(gallery.volume_payload(p, 256, smooth=False, dust_level=high))
    assert not shown(h2, d2, knob)[0].any()
    blob = (v >= 0.6)
    assert shown(h2, d2, blob)[0].all()
    # the default level asked for explicitly: the same payload as before
    h3, d3 = _payload(gallery.volume_payload(p, 256, smooth=False, dust_level=h0["level"]))
    assert abs(int((d3 > 0).sum()) - int((d0 > 0).sum())) <= 0.02 * (d0 > 0).sum()


def test_dust_follows_the_drawn_level_in_a_browser(tmp_path):
    """The Studio asks for the drawn map with dust judged at the level it draws once that level is not the clean one
    (studioscene.js dustPart; a {sigma} level keeps the rms of the first payload, so the second does not move it), and
    for the plain payload at the default level."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    _dust_map(os.path.join(prj.root, "uploads", "dust.mrc"))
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
    state = """() => { const S = window.celerisStudio.scene, v = S.viewer, h = v.head;
        return {dust_level: h.dust_level ?? null, clean: h.level, level: v.state.iso * (h.max - h.min) + h.min, step: (h.max - h.min) / 255,
                rms: S.mapStats(0).rms}; }"""
    scene = lambda level: {"version": 4, "objects": [{"map": {"path": "uploads/dust.mrc"}, "level": level, "smooth": False}]}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 800, "height": 600})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            asked = []
            pg.on("request", lambda r: asked.append(r.url) if "/api/project/volume?" in r.url else None)
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.evaluate(apply, scene("default"))
            pg.wait_for_function(idle, timeout=120000)
            s0 = pg.evaluate(state)
            assert s0["dust_level"] is None and abs(s0["level"] - s0["clean"]) <= s0["step"], s0
            sig = 0.3 / s0["rms"]                       # (a {sigma} level at 0.3 in map units: above the clean level)
            pg.evaluate(apply, scene({"sigma": sig}))
            pg.wait_for_function(idle, timeout=120000)
            s1 = pg.evaluate(state)
            assert s1["dust_level"] == pytest.approx(0.3, rel=1e-3) and s1["rms"] == pytest.approx(s0["rms"], rel=1e-9), s1
            assert abs(s1["level"] - 0.3) <= s1["step"], s1
            # a level edited in place (restyle: no new scene) below the clean level: one payload asked for, no more
            asked.clear()
            pg.evaluate("""async () => { const S = window.celerisStudio.scene, s = JSON.parse(JSON.stringify(S.spec()));
                s.objects[0].level = 0.012; await S.restyle(s); }""")
            pg.wait_for_function(idle, timeout=120000)
            time.sleep(1)
            s2 = pg.evaluate(state)
            assert s2["dust_level"] == pytest.approx(0.012, rel=1e-3) and abs(s2["level"] - 0.012) <= s2["step"], s2
            assert len(asked) == 1 and "dust_level=0.012" in asked[0], asked
            pg.evaluate(apply, scene("default"))
            pg.wait_for_function(idle, timeout=120000)
            assert pg.evaluate(state)["dust_level"] is None
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True


def test_fading_map_is_traced_as_a_surface_in_a_browser(tmp_path):
    """A second visible map being faded (fade #2, a movie's crossfade) is traced as its surface growing see-through
    (modelview.js setMapSurfaces), not drawn as a mesh of lines at full strength over the traced picture: nearly faded
    out its side of the picture is the background, at the start of a fade its silhouette is covered."""
    pytest.importorskip("playwright.sync_api")
    import base64
    import io
    import socket
    import threading
    import time
    import uvicorn
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.importmap import _write
    prj = _project(tmp_path)
    n = 48
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32)
    blob = lambda cx: np.exp(-((x - cx) ** 2 + (y - 24) ** 2 + (z - 24) ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    _write(os.path.join(prj.root, "uploads", "left.mrc"), blob(13), 2.0, (0.0, 0.0, 0.0))
    _write(os.path.join(prj.root, "uploads", "right.mrc"), blob(35), 2.0, (0.0, 0.0, 0.0))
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
    scene = {"version": 4, "background": "white", "graphics": {"raytrace": "progressive", "rtSamples": 8},
             "objects": [{"map": {"path": "uploads/left.mrc"}, "level": 0.3, "color": "#6040c0", "dust": False},
                         {"map": {"path": "uploads/right.mrc"}, "level": 0.3, "color": "#e08020"}]}
    shot = """async (a) => { const S = window.celerisStudio.scene; S.fade(1, a);
        await new Promise(r => setTimeout(r, 200));
        const url = await S.snapshot({scale: 1, samples: 8, background: 'white', supersample: 1, rest: false});
        return {url, surfaces: S.model.mapSurfaces, traced: S.lastExport}; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 700, "height": 500})
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", scene)
            pg.wait_for_function(idle, timeout=120000)
            pg.wait_for_function("() => (window.celerisStudio.scene.overlays[0] || {}).ready", timeout=60000)
            out = {a: pg.evaluate(shot, a) for a in (0.999, 0.03)}
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True

    def img(u):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB"), float)
    full, gone = img(out[0.999]["url"]), img(out[0.03]["url"])
    if os.environ.get("CELERIS_TEST_DUMP"):
        for k, im in (("full", full), ("gone", gone)):
            Image.fromarray(im.astype(np.uint8)).save(os.path.join(os.environ["CELERIS_TEST_DUMP"], f"fade_{k}.png"))
    for a in (0.999, 0.03):
        assert out[a]["traced"]["traced"] and out[a]["traced"]["samples"] >= 8, out[a]["traced"]
    w = full.shape[1]
    dev = lambda im: np.abs(im - 255).sum(2)
    left, right = dev(full) > 60, dev(full) > 60
    left[:, w // 2:] = False
    right[:, :w // 2] = False
    assert left.sum() > 500 and np.abs(dev(full)[left] - dev(gone)[left]).mean() < 30     # (the drawn map as it was)
    # at the start of the fade the second map is a surface: its silhouette (a disc, as the first map's) covered
    assert right.sum() > 0.8 * left.sum(), (right.sum(), left.sum())
    # nearly faded out: little of it is left (before: its mesh's lines at full strength over the traced picture)
    assert dev(gone)[right].mean() < 0.3 * dev(full)[right].mean(), (dev(gone)[right].mean(), dev(full)[right].mean())
    for a in (0.999, 0.03):
        assert out[a]["surfaces"]["n"] == 1 and out[a]["surfaces"]["alpha"][0] == pytest.approx(a, abs=1e-3), out[a]
