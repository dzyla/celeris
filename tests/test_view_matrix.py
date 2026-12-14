# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The view as one line of text (web/viewmatrix.js, run with node): Copy view / Set view in Exemplar and Studio. The
camera volume.js draws with (its own mat3FromQuat and lensOf, read from volume.js) -> the view string in the structure's
Å -> the camera of another page whose map payload has another crop / load size and another window shape: every point of
the structure lands on the same place of the picture (in units of its height, from its centre). ChimeraX's
"view matrix camera" (3 x 4 row-major, camera to scene, the camera looking along its -z) both ways; the parse errors."""
import json
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery

WEB = os.path.join(os.path.dirname(gallery.__file__), "web")
JS = os.path.join(WEB, "viewmatrix.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def _volume_fn(name: str) -> str:
    """A small function of volume.js's source (its first line to the next line '  }' at its indentation)."""
    src = open(os.path.join(WEB, "volume.js"), encoding="utf-8").read()
    m = re.search(r"^(  function " + name + r"\(.*?^  \})", src, re.S | re.M)
    assert m, name
    return m.group(1)


PRELUDE = "const FOV0 = 2 * Math.atan(1 / 1.8) * 180 / Math.PI;\n" + _volume_fn("mat3FromQuat") + "\n" + _volume_fn("lensOf") + "\n"


def run(body, data=None):
    """Runs JS with M = viewmatrix, G = v3geom, D = the data, volume.js's mat3FromQuat / lensOf; returns a JSON value."""
    src = (f"const M = require(process.argv[1]); const G = require(process.argv[2]);\n{PRELUDE}"
           f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, JS, os.path.join(WEB, "v3geom.js")], input=json.dumps(data),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# a camera as volume.js holds it -> what viewer.camera() returns, and a page's frame -> the points' screen places
HELPERS = """
const camOf = (st, g) => { const L = lensOf(g); return {rot: Array.from(mat3FromQuat(st.q)), dist: st.dist * L.k, focal: L.focal,
  frame: st.dist, pan: st.pan.slice(), ctr: st.ctr.slice()}; };
const pageOf = p => ({head: p.head, F: M.frameOf(p.head, p.origin, p.apix)});
// Å -> box units of a page, then where volume.js draws it: (x - w / 2) / h, (y - h / 2) / h
const screen = (cam, F, P, w, h) => P.map(a => { const b = a.map((x, k) => (x - F.c0[k]) / F.s); const r = G.project(cam, b, {x: 0, y: 0, w, h});
  return [(r.x - w / 2) / h, (r.y - h / 2) / h, r.front]; });
const viewerApply = (view, F) => { const c = M.toCamera(view, F); return {st: {q: c.q, ctr: c.ctr, pan: c.pan, dist: c.dist}, g: {projection: view.projection, fov: view.fov}, clamped: c.clamped}; };
"""

# the same structure on two pages: Exemplar's payload (a 256 crop of a 300 box) and Studio's (the whole box at 160)
ORIGIN, APIX = [-12.5, 33.0, 101.25], 1.06
PAGE_A = dict(head=dict(shape=[256, 256, 256], crop_start=[22, 22, 22], crop_size=[256, 256, 256], apix_file=APIX, box=300),
              origin=ORIGIN, apix=APIX)
PAGE_B = dict(head=dict(shape=[160, 160, 160], crop_start=[0, 0, 0], crop_size=[300, 300, 300], apix_file=APIX, box=300),
              origin=ORIGIN, apix=APIX)
CENTRE = [o + APIX * 150 for o in ORIGIN]
POINTS = (np.array(CENTRE) + np.random.default_rng(3).uniform(-60, 60, (40, 3))).tolist()
STATE = dict(q=(lambda q: (q / np.linalg.norm(q)).tolist())(np.array([0.21, -0.43, 0.12, 0.87])),
             ctr=[0.031, -0.052, 0.017], pan=[0.023, -0.011], dist=0.62)


@pytest.mark.parametrize("g", [dict(projection="perspective", fov=58.11), dict(projection="perspective", fov=22.5),
                               dict(projection="orthographic", fov=58.11)])
def test_same_picture_on_another_page_and_window(g):
    """Copy view on page A (1000 x 700 px), Set view on page B (another payload grid) in a 600 x 900 window: every point
    at the same place in units of the picture's height (the vertical extent is what is kept); the string read back
    from B is the string of A (to its last digit's rounding)."""
    out = run(HELPERS + """
const A = pageOf(D.A), B = pageOf(D.B);
const camA = camOf(D.st, D.g), view = M.fromCamera(camA, A.F, D.g, {atoms: 24611, map: {box: 300, apix: 1.06}});
const text = M.format(view), back = M.parse(text).view, b = viewerApply(back, B.F);
const camB = camOf(b.st, b.g);
const again = M.format(M.fromCamera(camB, B.F, b.g, {atoms: 24611, map: {box: 300, apix: 1.06}}));
return {text, again, sA: screen(camA, A.F, D.P, 1000, 700), sB: screen(camB, B.F, D.P, 600, 900), sB2: screen(camB, B.F, D.P, 1000, 700),
        view, back, clamped: b.clamped};
""", dict(A=PAGE_A, B=PAGE_B, st=STATE, g=g, P=POINTS))
    a, b = (re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", t) for t in (out["text"], out["again"]))
    assert len(a) == len(b) and np.abs(np.array(a, float) - np.array(b, float)).max() < 2e-4   # (the last digit's rounding)
    assert out["text"].startswith("celeris view 1 camera ")
    assert ("ortho " in out["text"]) == (g["projection"] == "orthographic")
    sA, sB, sB2 = np.array(out["sA"]), np.array(out["sB"]), np.array(out["sB2"])
    assert sA[:, 2].all() and sB[:, 2].all()
    assert np.abs(sA[:, :2] - sB2[:, :2]).max() < 1e-5          # the same window: the same pixels (1e-5 of the height)
    assert np.abs(sA[:, :2] - sB[:, :2]).max() < 1e-5          # another shape: the same places about the centre, in heights
    v, w = out["view"], out["back"]
    assert np.abs(np.array(v["eye"]) - w["eye"]).max() < 1e-3 and np.abs(np.array(v["center"]) - w["center"]).max() < 1e-3
    ang = math.degrees(math.acos(min(1.0, (np.trace(np.array(v["R"]).reshape(3, 3).T @ np.array(w["R"]).reshape(3, 3)) - 1) / 2)))
    assert ang < 0.001 and not out["clamped"]


def test_round_trip_of_text_is_stable():
    """parse -> format is the identity on a view string; its numbers keep 7 decimals of the rotation and 4 of Å."""
    out = run(HELPERS + """
const A = pageOf(D.A), s1 = M.format(M.fromCamera(camOf(D.st, {projection: 'perspective', fov: 40}), A.F, {projection: 'perspective', fov: 40},
  {clip: {mode: 'slab', depth: -2.5, thick: 8}, near: 11, atoms: 1234}));
const v = M.parse(s1).view; const s2 = M.format(v);
const s3 = M.format(M.parse('  `' + s1.replace(/ /g, '   ') + '`  ').view);
return {s1, s2, s3, v};
""", dict(A=PAGE_A, st=STATE))
    assert out["s1"] == out["s2"] == out["s3"]
    assert " slab -2.5,8 " in out["s1"] and " near 11 " in out["s1"] and out["s1"].endswith(" atoms 1234")
    assert out["v"]["clip"] == dict(mode="slab", depth=-2.5, thick=8) and out["v"]["near"] == 11


def test_quaternion_and_volume_js_rotation():
    """matOfQuat is volume.js's mat3FromQuat (column-major) as a row-major matrix; quatOfMat inverts it (any branch)."""
    rng = np.random.default_rng(0)
    qs = [list(q / np.linalg.norm(q)) for q in rng.normal(size=(60, 4))] + [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    out = run("""return D.qs.map(q => { const R = M.matOfQuat(q), c = Array.from(mat3FromQuat(q)); const q2 = M.quatOfMat(R);
  return {R, c, R2: M.matOfQuat(q2)}; });""", dict(qs=qs))
    for o in out:
        R = np.array(o["R"]).reshape(3, 3)
        assert np.allclose(R, np.array(o["c"]).reshape(3, 3).T, atol=1e-12)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) > 0
        assert np.allclose(o["R2"], o["R"], atol=1e-12)


def test_chimerax_convention():
    """ChimeraX 'view matrix camera' = camera to scene, row by row, translation 4th / 8th / 12th: a camera at (10, 20,
    100) with the scene's axes looks down -z; (10, 20, 0) is the picture's centre, +x right, +y up. Copy for ChimeraX
    writes the same 12 numbers and the horizontal field of view of this window's shape; reading that back gives the
    vertical one."""
    out = run(HELPERS + """
const p = M.parse('view matrix camera 1,0,0,10,0,1,0,20,0,0,1,100'), A = pageOf(D.A);
const now = M.fromCamera(camOf(D.st, {projection: 'perspective', fov: 30}), A.F, {projection: 'perspective', fov: 30});
const r = M.resolve(p.view, now, 1.5), b = viewerApply(r.view, A.F), cam = camOf(b.st, b.g);
const s = screen(cam, A.F, [[10, 20, 0], [11, 20, 0], [10, 21, 0]], 900, 600);
const cx = M.chimerax(r.view, 1.5), back = M.resolve(M.parse(cx).view, now, 1.5).view;
const ortho = M.chimerax(Object.assign({}, r.view, {projection: 'orthographic', height: 50}), 1.5);
return {notes: r.notes, view: r.view, s, cx, back, ortho, fovNow: now.fov};
""", dict(A=PAGE_A, st=STATE))
    s = np.array(out["s"])
    assert np.abs(s[0, :2]).max() < 1e-9
    assert s[1, 0] > 0 and abs(s[1, 1]) < 1e-9                  # +x: right
    assert s[2, 1] < 0 and abs(s[2, 0]) < 1e-9                  # +y: up (screen y grows down)
    assert out["view"]["fov"] == pytest.approx(out["fovNow"])  # no field of view in a camera line: the page's kept
    assert any("no field of view" in n for n in out["notes"])
    assert out["cx"].startswith("view matrix camera 1,0,0,10,0,1,0,20,0,0,1,100; camera mono fieldOfView ")
    h = float(out["cx"].rsplit(" ", 1)[1])
    assert h == pytest.approx(2 * math.degrees(math.atan(1.5 * math.tan(math.radians(30) / 2))), abs=1e-4)
    assert out["back"]["fov"] == pytest.approx(30, abs=1e-4)
    assert out["ortho"].endswith("; camera ortho")


def test_chimerax_centre_and_models():
    """A ChimeraX camera keeps the page's centre of rotation when it is in front of the camera, else one on the line of
    sight; models moved off their file position are reported, not applied; identity models are silent."""
    out = run(HELPERS + """
const now = {projection: 'perspective', fov: 40, eye: [0, 0, 50], center: [0, 0, 0], clip: null, near: null};
const front = M.resolve(M.parse('view matrix camera 1,0,0,5,0,1,0,0,0,0,1,80').view, now, 1).view;
const behind = M.resolve(M.parse('view matrix camera 1,0,0,0,0,1,0,0,0,0,1,-30').view, now, 1).view;
const moved = M.parse('view matrix camera 1,0,0,0,0,1,0,0,0,0,1,80 models #1,1,0,0,0,0,1,0,0,0,0,1,0,#2,1,0,0,5,0,1,0,0,0,0,1,0');
const still = M.parse('view matrix camera 1,0,0,0,0,1,0,0,0,0,1,80 models #1,1,0,0,0,0,1,0,0,0,0,1,0');
return {front: front.center, behind: behind.center, moved: moved.notes, still: still.notes};
""")
    assert out["front"] == [0, 0, 0]
    assert out["behind"] == pytest.approx([0, 0, -30 - 50])     # on the axis, as far as the page's eye was
    assert len(out["moved"]) == 1 and "#2" in out["moved"][0] and "#1" not in out["moved"][0]
    assert out["still"] == []


@pytest.mark.parametrize("text, part", [
    ("", "nothing to set"),
    ("hello", "not a view"),
    ("celeris view 2 camera 1,0,0,0,0,1,0,0,0,0,1,10 fov 30 center 0,0,0", "newer Celeris"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1 fov 30 center 0,0,0", "12 numbers"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,-1,10 fov 30 center 0,0,0", "not a rotation"),
    ("celeris view 1 camera 2,0,0,0,0,1,0,0,0,0,1,10 fov 30 center 0,0,0", "not a rotation"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,10 center 0,0,0", "neither fov nor ortho"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,10 fov 30", "no center"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,10 fov 300 center 0,0,0", "outside 5 - 100"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,-10 fov 30 center 0,0,0", "behind the camera"),
    ("celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,10 fov 30 center 0,x,0", "3 numbers"),
    ("view matrix models #1,1,0,0,0,0,1,0,0,0,0,1,0", "no \"view matrix camera\""),
    ("view matrix camera 1,0,0,0,0,1,0,0,0,0,1,10; turn y 90", "does not read"),
])
def test_malformed_views_say_why(text, part):
    out = run("try { M.parse(D.t); return ''; } catch (e) { return e.message; }", dict(t=text))
    assert part in out, out


def test_fingerprint_and_clamp():
    """A different structure: a warning naming what differs (the view still applies); a view farther out than the
    viewer zooms is clamped and says so; unknown keys of a newer format are named, not fatal."""
    out = run(HELPERS + """
const v = M.parse('celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,1e6 fov 30 center 0,0,0 atoms 100 map 256,1.06 colour red').view;
const A = pageOf(D.A);
return {same: M.compare(v, {atoms: 100, map: {box: 256, apix: 1.0601}}), other: M.compare(v, {atoms: 120, map: {box: 300, apix: 0.85}}),
        clamped: M.toCamera(v, A.F).clamped, notes: M.parse('celeris view 1 camera 1,0,0,0,0,1,0,0,0,0,1,10 fov 30 center 0,0,0 colour red').notes};
""", dict(A=PAGE_A))
    assert out["same"] == ""
    assert "100 atoms" in out["other"] and "120 here" in out["other"] and "300 px" in out["other"] and "applied" in out["other"]
    assert out["clamped"] is True
    assert out["notes"] and "colour" in out["notes"][0]


def test_payload_header_has_the_origin(tmp_path):
    """volume_payload's header carries the map's origin in Å (the structure's frame of a view on a map alone)."""
    import mrcfile
    p = str(tmp_path / "m.mrc")
    v = np.zeros((32, 32, 32), np.float32)
    v[12:20, 12:20, 12:20] = 1
    with mrcfile.new(p) as m:
        m.set_data(v)
        m.voxel_size = 1.5
        m.header.origin = (10.0, -4.5, 3.0)
    import struct
    raw = gallery.volume_payload(p, size=32)
    n = struct.unpack("<I", raw[:4])[0]
    head = json.loads(raw[4:4 + n])
    assert head["origin"] == [10.0, -4.5, 3.0]


def test_chimerax_log_lines_and_wide_field():
    """ChimeraX's log prints the camera and the models on lines of their own: both read (line breaks are command
    boundaries, as ';'). A horizontal field of view that needs more than 100 deg vertically in this window is shown at
    100 deg and said so (hfov 120 at aspect 0.5 needs 147.8)."""
    out = run(HELPERS + """
const txt = 'view matrix camera 1,0,0,0,0,1,0,0,0,0,1,80\\r\\nview matrix models #1,1,0,0,4,0,1,0,0,0,0,1,0\\ncamera mono fieldOfView 120';
const p = M.parse(txt);
const now = {projection: 'perspective', fov: 40, eye: [0, 0, 50], center: [0, 0, 0], clip: null, near: null};
const r = M.resolve(p.view, now, 0.5);
return {notes: p.notes, fovH: p.view.fovH, fov: r.view.fov, rnotes: r.notes, need: M.hfovToV(120, 0.5)};
""")
    assert out["fovH"] == 120 and len(out["notes"]) == 1 and "#1" in out["notes"][0]
    assert out["need"] == pytest.approx(147.8, abs=0.05)
    assert out["fov"] == 100 and any("147.8" in n and "100" in n for n in out["rnotes"])


def test_out_of_range_numbers_never_reach_the_viewer():
    """Finite numbers that overflow (an eye at 1e308 Å, a centre at -1e308) are refused when read, and toCamera (run
    before the page changes anything) refuses a view whose derived camera is not finite."""
    out = run(HELPERS + """
const A = pageOf(D.A);
let parsed = ''; try { M.parse('celeris view 1 camera 1,0,0,1e308,0,1,0,0,0,0,1,100 fov 30 center -1e308,0,0'); } catch (e) { parsed = e.message; }
let cam = ''; try { M.toCamera({R: [1, 0, 0, 0, 1, 0, 0, 0, 1], eye: [1e308, 0, 100], center: [-1e308, 0, 0], projection: 'perspective', fov: 30}, A.F); } catch (e) { cam = e.message; }
return {parsed, cam};
""", dict(A=PAGE_A))
    assert "beyond" in out["parsed"]
    assert "out of range" in out["cam"]


def test_studio_link_is_the_scene_shown():
    """Copy link (Studio): the scene's files as ?load=, whatever the address opened (?load=a.pdb, then b added: both);
    job / scene / old view parameters dropped, the project kept; a file that cannot go in an address: no link."""
    out = run("""const h = 'http://127.0.0.1:8765/studio?project=%2Fdata%2Fp&load=a.pdb&scene=s1&view=old#x';
const u = new URL(M.sceneLink(h, ['models/a.pdb', 'jobs/003/maps/b.mrc'], 'celeris view 1 x'));
return {load: u.searchParams.get('load'), project: u.searchParams.get('project'), scene: u.searchParams.get('scene'),
        view: u.searchParams.get('view'), hash: u.hash, none: M.sceneLink(h, ['models/a.pdb', ''], 'v'), gz: M.sceneLink(h, ['x.cif.gz'], 'v')};""")
    assert out["load"] == "models/a.pdb,jobs/003/maps/b.mrc" and out["project"] == "/data/p"
    assert out["scene"] is None and out["view"] == "celeris view 1 x" and out["hash"] == ""
    assert out["none"] == "" and out["gz"] == ""


def test_preview_payload_origin_is_the_file_frame(tmp_path, monkeypatch):
    """A preview payload (every k-th plane: its pixel size k x the file's) still gives the origin in the file's Å:
    n?start (4, 5, 6) at 1.5 Å, stride 2 -> (6, 7.5, 9), not (12, 15, 18)."""
    import mrcfile
    import struct
    p = str(tmp_path / "m.mrc")
    v = np.zeros((32, 32, 32), np.float32)
    v[10:22, 10:22, 10:22] = 1
    with mrcfile.new(p) as m:
        m.set_data(v)
        m.voxel_size = 1.5
        m.header.nxstart, m.header.nystart, m.header.nzstart = 4, 5, 6
    orig = gallery.read_preview
    monkeypatch.setattr(gallery, "read_preview", lambda path: orig(path, 16))
    heads = []
    for preview in (True, False):
        raw = gallery.volume_payload(p, size=32, preview=preview)
        n = struct.unpack("<I", raw[:4])[0]
        heads.append(json.loads(raw[4:4 + n]))
    assert heads[0].get("preview") == 2
    assert heads[0]["origin"] == heads[1]["origin"] == [6.0, 7.5, 9.0]
