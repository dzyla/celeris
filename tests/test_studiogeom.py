# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's annotations and measurements (web/studiogeom.js math, web/studioannot.js resolve / mesh / commands, viewspec
`annotations` at version 8): the principal axis, centroid and best-fit plane of synthetic coordinates against their known
direction / centre / normal, angles and dihedrals of known points, two lines' closest approach, annotations resolved on a
stand-in trace (selections, atoms, references to axes and planes, the measurements' values), their triangles, the
commands through studiocmd, the spec's round trip and the migration of older scenes (none: dropped), and - with
playwright and its Chromium - an axis and an angle drawn in the Studio page with their values in the Labels panel."""
import json
import math
import os
import subprocess

import pytest

from celeris import viewspec
from test_studiocmd import CTX, NODE, WEB

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def node(body, data=None):
    if NODE is None:                            # (callers in other files have no skip mark of their own)
        pytest.skip("needs node")
    src = ("const G = require(process.argv[1]), A = require(process.argv[2]);\n"
           f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); "
           "process.stdout.write(JSON.stringify(out)); })();")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiogeom.js"), os.path.join(WEB, "studioannot.js")],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _close(a, b, tol=1e-6):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_axis_centroid_plane_of_known_points():
    """A rod of points along a known direction (with a little sideways scatter) gives that direction, signed from its
    first half to its second; a disc of points on a known plane gives that plane's normal; the centre is the mean."""
    got = node("""
      const u = G.unit([1, 2, 2]), c0 = [10, -5, 3], [v, w] = G.basis(u), P = [];
      for (let k = 0; k < 41; k++) { const t = -20 + k, s = 0.3 * Math.sin(k * 1.7), q = 0.3 * Math.cos(k * 2.3);
        P.push(G.add(c0, G.add(G.mul(u, t), G.add(G.mul(v, s), G.mul(w, q))))); }
      const ax = G.principalAxis(P), back = G.principalAxis(P.slice().reverse());
      const n = G.unit([0, 1, 1]), [a, b] = G.basis(n), Q = [];
      for (let k = 0; k < 60; k++) { const r = 3 + (k % 7), t = k * 0.61; Q.push(G.add([1, 1, 1], G.add(G.mul(a, r * Math.cos(t)), G.mul(b, r * Math.sin(t))))); }
      const pl = G.bestPlane(Q);
      return {u, dir: ax.dir, back: back.dir, centre: ax.centre, lo: ax.lo, hi: ax.hi, n, normal: pl.normal, pc: pl.centroid || pl.centre, rms: pl.rms, radius: pl.radius,
        cen: G.centroid([[0, 0, 0], [2, 4, 6]]), eig: G.eigen3([2, 0, 0, 0, 5, 0, 0, 0, 3]).values};""")
    deg = lambda a, b: math.degrees(math.acos(max(-1, min(1, sum(x * y for x, y in zip(a, b))))))
    assert deg(got["dir"], got["u"]) < 0.2                           # (N to C: the points' order; scatter 0.3 A over 40 A)
    assert deg(got["back"], [-x for x in got["u"]]) < 0.2            # (the other order: the other way)
    assert abs(got["lo"] + 20) < 0.1 and abs(got["hi"] - 20) < 0.1
    assert abs(abs(sum(a * b for a, b in zip(got["normal"], got["n"]))) - 1) < 1e-9 and got["rms"] < 1e-9
    off = [a - 1 for a in got["pc"]]                                  # (the centre: the points' mean, on the plane)
    assert abs(sum(a * b for a, b in zip(off, got["n"]))) < 1e-9 and 8.5 < got["radius"] < 9.6
    assert got["cen"] == [1, 2, 3] and _close(got["eig"], [5, 3, 2])


def test_angles_dihedrals_and_closest_approach():
    got = node("""
      return {right: G.angle([1, 0, 0], [0, 0, 0], [0, 1, 0]), straight: G.angle([-1, 0, 0], [0, 0, 0], [3, 0, 0]),
        trans: G.dihedral([1, 1, 0], [0, 0, 0], [0, 0, 1], [-1, -1, 1]), plus90: G.dihedral([1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]),
        minus90: G.dihedral([1, 0, 0], [0, 0, 0], [0, 0, 1], [0, -1, 1]),
        lines: G.closestApproach([0, 0, 0], [1, 0, 0], [0, 5, 3], [0, 0, 1]), par: G.closestApproach([0, 0, 0], [1, 0, 0], [0, 2, 0], [-2, 0, 0]),
        la: G.lineAngle([1, 0, 0], [1, 1, 0]), lp: G.linePlaneAngle([1, 1, 0], [0, 1, 0]), pp: G.pointPlane([0, 0, 4], {centre: [0, 0, 1], normal: [0, 0, 2]}),
        seg: G.segmentClosest([0, 0, 0], [1, 0, 0], [5, 1, 0], [5, 2, 0])};""")
    assert abs(got["right"] - 90) < 1e-9 and abs(got["straight"] - 180) < 1e-6
    assert abs(abs(got["trans"]) - 180) < 1e-9
    assert abs(got["plus90"] - 90) < 1e-9 and abs(got["minus90"] + 90) < 1e-9       # (IUPAC: clockwise seen along b-c is +)
    L = got["lines"]
    assert abs(L["distance"] - 5) < 1e-9 and _close(L["pa"], [0, 0, 0]) and _close(L["pb"], [0, 5, 0]) and not L["parallel"]
    assert got["par"]["parallel"] and abs(got["par"]["distance"] - 2) < 1e-9
    assert abs(got["la"] - 45) < 1e-9 and abs(got["lp"] - 45) < 1e-9 and abs(got["pp"] - 3) < 1e-12
    assert abs(got["seg"]["distance"] - math.hypot(4, 1)) < 1e-9 and _close(got["seg"]["pa"], [1, 0, 0])


# a stand-in trace: chain A along x (10 residues, CA + one side atom 1.5 A off each), chain B along y, apix 2 and an origin, so the
# atoms' places in A are trace voxels x apix + origin
TRACE = """
const ap = 2, origin = [10, 20, 30], xyz = [], res = [], name = [], ca = [], R = {key: [], chain0: [], num: [], name: [], obj: []};
const atom = (p, r, nm) => { xyz.push(...p.map((v, k) => (v - origin[k]) / ap)); res.push(r); name.push(nm); if (nm === 'CA') ca.push(name.length - 1); };
for (let k = 0; k < 10; k++) { const r = R.key.length; R.key.push('A:' + (k + 1)); R.chain0.push('A'); R.num.push(String(k + 1)); R.name.push('ALA'); R.obj.push(0);
  atom([3.8 * k, 0, 0], r, 'CA'); atom([3.8 * k, 1.5, 0], r, 'CB'); }
for (let k = 0; k < 10; k++) { const r = R.key.length; R.key.push('B:' + (k + 1)); R.chain0.push('B'); R.num.push(String(k + 1)); R.name.push('GLY'); R.obj.push(0);
  atom([20, 10 + 3.8 * k, 5], r, 'CA'); atom([20, 10 + 3.8 * k, 6.5], r, 'C'); }
const T = {apix: ap, origin, xyz, res, name, ca, n_atoms: name.length, residues: R};
const select = text => { const out = new Uint8Array(R.key.length); for (const it of String(text).split(',').map(s => s.trim())) {
  const m = /^([AB])(?::(\\d+)(?:-(\\d+))?)?$/.exec(it); if (it === 'all') out.fill(1); if (!m) continue;
  for (let r = 0; r < R.key.length; r++) if (R.chain0[r] === m[1] && (!m[2] || (+R.num[r] >= +m[2] && +R.num[r] <= +(m[3] || m[2])))) out[r] = 1; } return out; };
const atomOf = text => { const [c, n, a] = text.split(':'); for (let i = 0; i < name.length; i++) if (R.chain0[res[i]] === c && R.num[res[i]] === n && name[i] === a) return i; return -1; };
const env = {T, select, atomOf};
"""


def test_resolve_measure_and_mesh():
    """Annotations on the stand-in trace: the two chains' axes (x and y; B's pointed toward A's centre), their angle
    (90 degrees) and closest approach (5 A in z), a centroid, distances to an atom, a plane and an axis, an angle at three
    atoms, a dihedral; missing selections and references warn; triangles in the trace's voxels."""
    got = node(TRACE + """
      const L = [
        {id: 'ax', kind: 'axis', select: 'A'}, {id: 'bx', kind: 'axis', select: 'B', toward: {ref: 'cA'}, style: 'arrow'},
        {id: 'cA', kind: 'centroid', at: {select: 'A'}}, {id: 'pl', kind: 'plane', select: 'A, B'},
        {id: 'ang', kind: 'angle', a: {ref: 'ax'}, b: {ref: 'bx'}}, {id: 'd1', kind: 'distance', a: {ref: 'cA'}, b: {atom: 'A:1:CA'}},
        {id: 'd2', kind: 'distance', a: {atom: 'A:1:CB'}, b: {ref: 'ax'}}, {id: 'd3', kind: 'distance', a: {ref: 'ax'}, b: {ref: 'bx'}},
        {id: 'a3', kind: 'angle', a: {atom: 'A:1:CB'}, b: {atom: 'A:1:CA'}, c: {atom: 'A:2:CA'}},
        {id: 'dh', kind: 'dihedral', a: {atom: 'A:1:CB'}, b: {atom: 'A:1:CA'}, c: {atom: 'A:2:CA'}, d: {atom: 'A:2:CB'}},
        {id: 'ap', kind: 'angle', a: {ref: 'ax'}, b: {ref: 'pl'}}, {id: 'm', kind: 'marker', at: {xyz: [0, 0, 0]}, radius: 2},
        {id: 'dt', kind: 'dots', select: 'B', radius: 0.5}, {id: 'ar', kind: 'arrow', from: {ref: 'cA'}, to: {select: 'B'}, text: 'here'},
        {id: 'pt', kind: 'pointer', at: {atom: 'B:3:CA'}, text: 'B3'},
        {id: 'bad', kind: 'axis', select: 'A:99'}, {id: 'bad2', kind: 'distance', a: {ref: 'nope'}, b: {atom: 'A:1:CA'}}];
      const r = A.resolve(L, env), g = id => r.byId.get(id);
      const m = A.mesh(r, env), out = {};
      for (const [k, v] of r.byId) out[k] = v ? {line: v.line || null, plane: v.plane || null, point: v.point || null, value: v.value ?? null, extra: v.extra || null, text: v.text || null} : null;
      return {out, values: r.values.map(v => [v.id, v.value, v.unit]), warnings: r.warnings, tri: m.n / 3, res: [...new Set(m.res)], maxVox: Math.max(...m.pos.map(Math.abs)),
        csv: A.csv(r.values).split('\\n')[0], marker: g('m').point};""")
    o = got["out"]
    assert _close(o["ax"]["line"]["u"], [1, 0, 0]) and _close(o["ax"]["line"]["c"], [17.1, 0, 0])   # (C-alpha atoms)
    assert _close(o["bx"]["line"]["u"], [0, -1, 0])                 # (toward chain A's centre: down y)
    assert abs(o["ang"]["value"] - 90) < 1e-9 and abs(o["ang"]["extra"]["crossing"] - 5) < 1e-9
    assert _close(o["cA"]["point"], [17.1, 0.75, 0])
    assert abs(o["d1"]["value"] - math.hypot(17.1, 0.75)) < 1e-9
    assert abs(o["d2"]["value"] - 1.5) < 1e-9 and abs(o["d3"]["value"] - 5) < 1e-9
    assert abs(o["a3"]["value"] - 90) < 1e-9 and abs(abs(o["dh"]["value"])) < 1e-9
    assert o["ap"]["value"] is not None and 0 <= o["ap"]["value"] <= 90
    assert o["bad"] is None and o["bad2"] is None
    assert any(w.startswith("bad: A:99") for w in got["warnings"]) and any("nope" in w for w in got["warnings"])
    assert [v[0] for v in got["values"]] == ["ang", "d1", "d2", "d3", "a3", "dh", "ap"]
    assert got["tri"] > 1000 and got["res"] == [-1] and got["maxVox"] < 200
    assert got["csv"] == "id,kind,of,value,unit,crossing_A" and got["marker"] == [0, 0, 0]


def test_commands_make_annotations():
    """The commands through studiocmd (the stand-in page of test_studiocmd): ids given and named, places from atoms,
    selections, annotations and points, refusals in plain words, delete with what referred to it, completion."""
    src = CTX + """
const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));
(async () => { const r = await runAll(D.lines); r.complete = C.complete('define axis /A ', ctxOf(r.sp, [])).slice(0, 3);
  r.help = C.help('measure'); process.stdout.write(JSON.stringify(r)); })();"""
    lines = ["define axis /H,L name fab toward /A", "define axis #1/A style arrow", "measure angle fab axis1", "define plane /A:30-60",
             "define centroid sel", "marker /A:161@NZ radius 2 color gold", "marker 1,2,3", "dots glycosites atoms residue",
             "arrow c1 /B text tip", "pointer /A:161 text \"K161\" length 20", "measure distance c1 /A:161@NZ",
             "measure dihedral /A:1@N /A:1@CA /A:1@C /A:2@N", "measure angle fab plane1",
             "measure angle c1 fab", "define axis", "marker", "measure angle fab", "define axis /A name fab",
             "define axis /A name 9x", "annotation fab color red hide", "annotation delete c1", "annotation nope show",
             "~annotation", "annotation list"]
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js")],
                       input=json.dumps({"lines": lines}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    out = dict(zip(lines, got["out"]))
    ok = lines[:13] + ["define axis", "annotation fab color red hide", "annotation delete c1", "~annotation", "annotation list"]
    assert all(out[x][0] == "ok" for x in ok), [(x, out[x]) for x in ok if out[x][0] != "ok"]
    assert out["define axis"][1] == "axis axis2 of A:5"                       # (no spec: the selection)
    for bad, why in [("measure angle c1 fab", "two axes / planes"), ("marker", "one place"), ("measure angle fab", "2 or 3 places"),
                     ("define axis /A name fab", "already taken"), ("define axis /A name 9x", "a letter first"), ("annotation nope show", "no nope")]:
        assert out[bad][0] == "err" and why in out[bad][1], (bad, out[bad])
    # (arrow1 and dist1 measured from c1: they go with it - a dangling reference could not be saved)
    assert "referred to it" in out["annotation delete c1"][1] and "arrow1" in out["annotation delete c1"][1]
    assert out["~annotation"][1] == "11 annotations removed" and out["annotation list"][1].startswith("no annotations")
    assert "fab" in got["complete"] or got["complete"]
    assert got["help"].startswith("measure distance A B")


def test_spec_round_trip_and_migration():
    """viewspec keeps a scene's annotations as given (normalize twice = once), refuses bad ones in plain words, and an
    older scene (version 7 and before) has none: any given are dropped, so it draws as before."""
    sc = {"objects": [{"model": {"path": "models/x.pdb"}}], "version": viewspec.SPEC_VERSION,
          "annotations": [{"id": "fab", "kind": "axis", "select": "H, L", "style": "arrow", "toward": {"select": "A"}},
                          {"id": "ag", "kind": "axis", "select": "A", "atoms": "all", "reverse": True},
                          {"id": "ang", "kind": "angle", "a": {"ref": "fab"}, "b": {"ref": "ag"}, "color": "#AABBCC"},
                          {"id": "pl", "kind": "plane", "select": "A:30-60", "radius": 0, "thickness": 1},
                          {"id": "d", "kind": "dots", "points": [[0, 0, 0], [1, 2, 3]], "radius": 0.5},
                          {"id": "p", "kind": "pointer", "at": {"atom": "#1/A:161:NZ"}, "text": "K161", "length": 15},
                          {"id": "dh", "kind": "dihedral", "a": {"xyz": [0, 0, 0]}, "b": {"select": "A", "atoms": "ca"},
                           "c": {"ref": "pl"}, "d": {"atom": "A:1:CA"}, "visible": False}]}
    n = viewspec.normalize(sc)
    assert viewspec.SPEC_VERSION == 16 and n["version"] == 16
    assert viewspec.normalize(n) == n and len(n["annotations"]) == 7
    assert n["annotations"][2]["color"] == "#aabbcc" and n["annotations"][1]["reverse"] is True and n["annotations"][6]["visible"] is False
    assert json.loads(json.dumps(n)) == n
    for v in (None, 5, 6, 7):
        old = dict(sc)
        if v is None:
            old.pop("version")
        else:
            old["version"] = v
        assert viewspec.normalize(old)["annotations"] == []
    for bad, why in [({"id": "a", "kind": "axis", "select": "A", "radius": -1}, "outside"),
                     ({"id": "a", "kind": "marker", "at": {"xyz": [0, 0]}}, "[x, y, z]"),
                     ({"id": "a", "kind": "angle", "a": {"ref": "zz"}, "b": {"ref": "a"}}, "not an annotation"),
                     ({"id": "a", "kind": "marker", "at": {"atom": "A:1"}}, "not an atom"),
                     ({"id": "a", "kind": "cube", "at": {"xyz": [0, 0, 0]}}, "kind"),
                     ({"id": "a", "kind": "marker", "at": {"xyz": [0, 0, 0]}, "head": 2}, "has no head"),
                     ({"id": "a", "kind": "pointer", "at": {"xyz": [0, 0, 0]}}, "needs its text")]:
        with pytest.raises(ValueError, match="annotations") as e:
            viewspec.normalize(dict(sc, annotations=[bad]))
        assert why in str(e.value), (bad, str(e.value))
    # (lenient: a refused annotation goes with every one that refers to it, down a chain; once is enough)
    chain = [{"id": "a1", "kind": "marker", "at": {"xyz": [0, 0, 0]}, "radius": -1}, {"id": "a2", "kind": "marker", "at": {"ref": "a1"}},
             {"id": "a3", "kind": "marker", "at": {"ref": "a2"}}, {"id": "a4", "kind": "marker", "at": {"xyz": [1, 2, 3]}}]
    n = viewspec.normalize(dict(sc, annotations=chain), strict=False)
    assert [a["id"] for a in n["annotations"]] == ["a4"] and viewspec.normalize(n)["annotations"] == n["annotations"]
    with pytest.raises(ValueError, match="belong to a Studio scene"):
        viewspec.normalize({"maps": ["1"], "version": 8, "annotations": [{"id": "m", "kind": "marker", "at": {"xyz": [0, 0, 0]}}]})


def _chromium():
    from test_studio import _chromium as c
    return c()


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_axis_and_angle_in_the_page(tmp_path):
    """The Studio page: two axes (chains A and B of the test pair) and their angle drawn - shapes given to the model view,
    dashed lines and the value over the view - the angle and a distance listed in the Labels panel with the values the
    geometry gives, the CSV of them, a hidden axis drawn no more, undo, and an export that carries the annotations."""
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from test_studio import _png, _project, _serve
    prj = _project(tmp_path)
    port, stop = _serve(prj, tmp_path)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model", timeout=120000)
            run = lambda l: pg.evaluate("async l => await window.celerisStudio.command(l)", l)
            shapes0 = pg.evaluate("() => window.celerisStudio.scene.model.shapes")
            run("define axis /A name ax style arrow")
            run("define axis /B name bx")
            msg = run("measure angle ax bx")
            run("define centroid /A name ca")
            run("measure distance ca bx")
            pg.evaluate("() => document.querySelector('.tabs button[data-t=ann]').click()")
            st = pg.evaluate("""() => { const S = window.celerisStudio.scene, r = S.annotations;
              return {shapes: S.model.shapes, values: r.values, warnings: r.warnings,
                rows: [...document.querySelectorAll('#annot .annrow')].map(x => x.dataset.id),
                shown: [...document.querySelectorAll('#annot .annval')].map(x => x.textContent),
                csv: window.CelerisStudioAnnot.csv(r.values), giz: !!document.querySelector('canvas.st-giz'),
                spec: window.celerisStudio.spec().annotations}; }""")
            assert not st["warnings"], st["warnings"]
            assert st["shapes"] > shapes0 + 500                       # (two rods, an arrow head and a sphere)
            assert st["rows"] == ["ax", "bx", "ca", "ang1", "dist1"] and st["giz"]
            ang = next(v for v in st["values"] if v["id"] == "ang1")
            assert 0 <= ang["value"] <= 180 and msg.endswith(ang["text"]) and st["shown"][0] == ang["text"]
            assert st["csv"].splitlines()[1].startswith("ang1,angle,ax – bx,")
            # the values the geometry gives for the trace's own atoms (CA of each chain, in A)
            want = pg.evaluate("""() => { const S = window.celerisStudio.scene, T = S.trace, G = window.CelerisStudioGeom, ap = T.apix, o = T.origin;
              const P = c => { const out = []; for (const a of T.ca) if (T.residues.chain0[T.res[a]] === c) out.push([0, 1, 2].map(k => T.xyz[3 * a + k] * ap + o[k])); return out; };
              return G.lineAngle(G.principalAxis(P('A')).dir, G.principalAxis(P('B')).dir); }""")
            assert abs(want - ang["value"]) < 1e-6
            # an export carries the annotations' lines and values (the picture differs from one without them)
            with_ = _png(pg.evaluate("async () => await window.celerisStudio.exportPng({width: 240, height: 160, download: false})"))
            run("annotation ax hide")
            assert pg.evaluate("() => window.celerisStudio.scene.model.shapes") < st["shapes"]
            run("annotation delete all")
            assert pg.evaluate("() => window.celerisStudio.scene.annotations") is None
            assert pg.evaluate("() => window.celerisStudio.scene.model.shapes") == shapes0
            without = _png(pg.evaluate("async () => await window.celerisStudio.exportPng({width: 240, height: 160, download: false})"))
            assert with_.shape == without.shape and abs(with_ - without).max() > 50
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            assert len(pg.evaluate("() => window.celerisStudio.spec().annotations")) == 5
            assert not errs, errs
            b.close()
    finally:
        stop()
