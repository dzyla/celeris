# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Nucleotides drawn over the backbone tube (web/modelgeom.js nucleotides / basePairs / nucleicGeometry, run with node):
the base's plane and frame, a slab's orientation and size, Watson-Crick pairs on a DNA duplex (1BNA, tests/data), the
styles' shapes and what each leaves to the atoms' sticks, a trace without names; the job trace's nucleotide names
(modelval.trace_dict); the scene spec's nucleotide keys and their migration (viewspec, version 9); the nucleotides
command (web/studiocmd.js); and the Studio drawing them in a browser (SwiftShader)."""
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery, viewspec
from celeris import modelval as mv

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

WEB = os.path.join(os.path.dirname(gallery.__file__), "web")
DATA = os.path.join(os.path.dirname(__file__), "data")
NODE = shutil.which("node")


def run(body, data=None):
    """Runs JS with G = modelgeom, D = the data; it returns a JSON value."""
    if NODE is None:
        pytest.skip("needs node")
    src = ("require(process.argv[1]); const G = require(process.argv[2]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "sugars.js"), os.path.join(WEB, "modelgeom.js")],
                       input=json.dumps(data), capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def duplex(names=True):
    """1BNA (the Dickerson dodecamer, B-DNA, chains A and B) as Studio's trace: A = voxels, atom names."""
    from celeris import studio
    m = mv.read_model(os.path.join(DATA, "frag_dna_duplex.pdb"))
    t = studio.model_trace(m, 1.0, [0.0, 0.0, 0.0], "")
    if not names:
        t.pop("name")
    return t


def test_base_frame_and_slab_orientation():
    """Each base's normal is perpendicular to its 6-ring's bonds and its atoms lie in its plane (B-DNA: within 0.1 A); u
    points from the glycosidic N to the base's centre; a slab's flat faces are parallel to the base, 1 A apart, and the box
    covers the ring atoms with 0.6 A to spare."""
    got = run("""const T = D, NT = G.nucleotides(T), X = T.xyz, out = [];
      for (let k = 0; k < NT.n; k++) {
        const F = G.baseFrame(X, NT, k), P = i => [X[3 * i], X[3 * i + 1], X[3 * i + 2]], d = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        const off = Math.max(...F.ring6.concat(F.ring5).map(i => Math.abs(d([0, 1, 2].map(j => P(i)[j] - F.c[j]), F.n))));
        const g = P(NT.glyc[k]), gc = [0, 1, 2].map(j => F.c[j] - g[j]);
        out.push({off, unit: Math.hypot(...F.n), uc: d(gc, F.u) / Math.hypot(...gc), un: Math.abs(d(F.u, F.n)), pur: NT.purine[k]});
      }
      const one = (k) => { const g = G.nucleicGeometry(T, NT, q => (q === k ? G.NA_STYLE.slab : 0), {});
        const F = G.baseFrame(X, NT, k), M = g.mesh; let hmin = 1e9, hmax = -1e9, umin = 1e9, umax = -1e9, flat = 0;
        for (let v = 0; v < M.nv; v++) { const p = [0, 1, 2].map(j => M.pos[3 * v + j] - F.c[j]), h = p[0] * F.n[0] + p[1] * F.n[1] + p[2] * F.n[2];
          hmin = Math.min(hmin, h); hmax = Math.max(hmax, h); const u = p[0] * F.u[0] + p[1] * F.u[1] + p[2] * F.u[2]; umin = Math.min(umin, u); umax = Math.max(umax, u);
          const nn = Math.abs(M.nrm[3 * v] * F.n[0] + M.nrm[3 * v + 1] * F.n[1] + M.nrm[3 * v + 2] * F.n[2]); if (nn > 0.9999) flat++; }
        let au = 1e9, bu = -1e9; for (const i of F.ring6.concat(F.ring5)) { const u = [0, 1, 2].reduce((s, j) => s + (X[3 * i + j] - F.c[j]) * F.u[j], 0); au = Math.min(au, u); bu = Math.max(bu, u); }
        return {hmin, hmax, lo: au - umin, hi: umax - bu, flat, caps: g.caps.n, hide: Array.from(g.hide), stats: g.stats}; };
      return {bases: out, purine: one(0 + NT.purine.indexOf(1)), pyr: one(NT.purine.indexOf(0))};""", duplex())
    for b in got["bases"]:
        assert b["off"] < 0.1 and abs(b["unit"] - 1) < 1e-9 and b["un"] < 1e-9 and b["uc"] > 0.999, b
    for s in (got["purine"], got["pyr"]):
        assert s["hmin"] == pytest.approx(-0.5, abs=1e-4) and s["hmax"] == pytest.approx(0.5, abs=1e-4)
        assert s["lo"] == pytest.approx(0.6, abs=1e-3) and s["hi"] == pytest.approx(0.6, abs=1e-3)
        assert s["flat"] > 10 and s["caps"] == 2 and sum(s["hide"]) == 1 and s["stats"]["slabs"] == 1


def test_slab_thickness_per_nucleotide():
    """A slab's thickness may be one per nucleotide (opts.thick(k); modelview's per residue, the Studio's layers): each
    slab's flat faces that far apart, the others' 1 A (a per-residue array was read as one number, NaN -> 1)."""
    got = run("""const T = D, NT = G.nucleotides(T), X = T.xyz;
      const span = (k, thick) => { const g = G.nucleicGeometry(T, NT, q => (q === k ? G.NA_STYLE.slab : 0), {thick}), F = G.baseFrame(X, NT, k), M = g.mesh;
        let lo = 1e9, hi = -1e9; for (let v = 0; v < M.nv; v++) { const h = [0, 1, 2].reduce((s, j) => s + (M.pos[3 * v + j] - F.c[j]) * F.n[j], 0); lo = Math.min(lo, h); hi = Math.max(hi, h); }
        return hi - lo; };
      return [span(0, q => (q === 0 ? 2.5 : 1)), span(1, q => (q === 0 ? 2.5 : 1)), span(0, 1.5), span(0, undefined)];""", duplex())
    assert got == pytest.approx([2.5, 1.0, 1.5, 1.0], abs=1e-4)


def test_pairs_on_a_known_duplex():
    """1BNA: the twelve Watson-Crick pairs of the dodecamer, A1 - B24 ... A12 - B13 (G-C with 3 H-bonds, A-T with 2), each
    base once; the bases by their atoms (CGCGAATTCGCG on both strands)."""
    got = run("""const NT = G.nucleotides(D), P = G.basePairs(D, NT), R = D.residues.key, out = [];
      for (let i = 0; i < P.pairs.length; i += 4) out.push([R[NT.res[P.pairs[i]]], R[NT.res[P.pairs[i + 1]]], P.pairs[i + 2], P.pairs[i + 3]]);
      return {pairs: out, bases: Array.from(NT.base, b => G.BASE[b]).join(''), ok: Array.from(NT.ok).reduce((a, b) => a + b)};""", duplex())
    assert got["bases"] == "CGCGAATTCGCG" * 2 and got["ok"] == 24
    pairs = {(a.split(":")[1], b.split(":")[1]): (kind, nh) for a, b, kind, nh in got["pairs"]}
    assert set(pairs) == {(str(i), str(25 - i)) for i in range(1, 13)}, pairs
    for (a, _), (kind, nh) in pairs.items():
        assert kind == 0 and nh == (2 if int(a) in (5, 6, 7, 8) else 3)


def test_styles_shapes_and_atoms():
    """Per style: slab / rings - two tube capsules (backbone to C1', C1' to the glycosidic N) and a mesh, the atoms hidden;
    ladder - one half-rung per paired base (the pair's two halves meet at its middle); stubs - one rod each; fill - plates
    (two rings for a purine, one for a pyrimidine, plus the sugar) with the atoms kept; sticks - nothing of its own. Every
    normal is unit and every index in range. A trace without atom names: no nucleotide is ok (all stay sticks)."""
    got = run("""const NT = G.nucleotides(D), out = {};
      for (const s of ['slab', 'rings', 'fill', 'ladder', 'stubs', 'sticks', 'off']) {
        const g = G.nucleicGeometry(D, NT, () => G.NA_STYLE[s], {}), M = g.mesh;
        let bad = 0, mx = 0; for (let v = 0; v < M.nv; v++) if (Math.abs(Math.hypot(M.nrm[3 * v], M.nrm[3 * v + 1], M.nrm[3 * v + 2]) - 1) > 1e-4) bad++;
        for (const i of M.idx) mx = Math.max(mx, i);
        let meet = 0;
        if (s === 'ladder') { const ends = new Map(); for (let j = 0; j < g.caps.n; j++) { const k = [3, 4, 5].map(q => g.caps.geo[9 * j + q].toFixed(3)).join(); ends.set(k, (ends.get(k) || 0) + 1); } meet = [...ends.values()].filter(v => v === 2).length; }
        out[s] = {caps: g.caps.n, tris: M.ni / 3, bad, inRange: M.nv === 0 || mx < M.nv, hidden: Array.from(g.hide).reduce((a, b) => a + b), plates: g.stats.plates, rungs: g.stats.rungs, stubs: g.stats.stubs, meet};
      }
      const T2 = Object.assign({}, D); delete T2.name; delete T2.na_atoms; delete T2.na_names;
      out.nameless = Array.from(G.nucleotides(T2).ok).reduce((a, b) => a + b);
      return out;""", duplex())
    n = 24
    for s in ("slab", "rings"):
        assert got[s]["caps"] == 2 * n and got[s]["tris"] > 0 and got[s]["hidden"] == n
    assert got["rings"]["tris"] > got["slab"]["tris"]
    assert got["ladder"]["caps"] == n and got["ladder"]["rungs"] == 12 and got["ladder"]["stubs"] == 0 and got["ladder"]["meet"] == 12
    assert got["stubs"]["caps"] == n and got["stubs"]["stubs"] == n
    assert got["fill"]["hidden"] == 0 and got["fill"]["caps"] == 0 and got["fill"]["plates"] == 12 * 3 + 12 * 2
    assert got["sticks"] == dict(got["sticks"], caps=0, tris=0, hidden=0)
    assert got["off"]["hidden"] == n and got["off"]["caps"] == 0
    assert all(got[s]["bad"] == 0 and got[s]["inRange"] for s in got if s != "nameless")
    assert got["nameless"] == 0


def test_modified_bases_read_by_their_atoms():
    """A modified base reads as its parent by its atoms: pseudouridine (C-glycosidic: C5 nearest C1') as U, 7-methyl-G as
    G, 5-methyl-C as C; the job trace (modelval.trace_dict) carries the nucleotides' atom names only."""
    m = mv.read_model(os.path.join(DATA, "frag_rna.pdb"))
    t = mv.trace_dict(m, 1.0, [0.0, 0.0, 0.0], "")
    assert "name" not in t and len(t["na_atoms"]) == len(t["na_names"]) == t["n_atoms"]
    t2 = mv.trace_dict(mv.read_model(os.path.join(DATA, "frag_protein.pdb")), 1.0, [0.0, 0.0, 0.0], "")
    assert "na_atoms" not in t2
    got = run("""const NT = G.nucleotides(D); return {bases: Array.from(NT.base, b => G.BASE[b]).join(''), ok: Array.from(NT.ok).reduce((a, b) => a + b)};""", t)
    assert got["ok"] == 8 and got["bases"] == "AACAGCCG"
    # a pseudouridine: the U ring with C5 bonded to C1' (no N1 - C1' bond)
    a = math.radians(60)
    ring = {"N1": 0, "C2": 1, "N3": 2, "C4": 3, "C5": 4, "C6": 5}
    xyz = {k: (1.4 * math.cos(a * i), 1.4 * math.sin(a * i), 0.0) for k, i in ring.items()}
    c5 = np.array(xyz["C5"])
    xyz["C1'"] = tuple(c5 * (1 + 1.5 / 1.4))
    xyz["O2"], xyz["O4"] = tuple(np.array(xyz["C2"]) * 1.9), tuple(np.array(xyz["C4"]) * 1.9)
    names = list(xyz)
    tr = dict(apix=1.0, n_atoms=len(names), xyz=[c for k in names for c in xyz[k]], element=[k[0] for k in names], res=[0] * len(names),
              ca=[], bonds=[], name=names, residues=dict(key=["A:1:PSU"], chain=["A"]))
    got = run("""const NT = G.nucleotides(D); return {base: G.BASE[NT.base[0]], glyc: D.name[NT.glyc[0]], tip: D.name[NT.tip[0]]};""", tr)
    assert got == {"base": "U", "glyc": "C5", "tip": "N3"}


def test_spec_nucleotides_and_migration():
    """Version 7: nucleotide_style, objects[i].nucleotides and nucleotides layers are checked (styles, shapes, base / model /
    #rrggbb colours, thickness 0.2 - 3); a scene of version 1 - 8 keeps its look (nucleotide_style classic) unless it
    names one; a new scene has none (slab by default); a plain view spec (no objects) is not given one."""
    m = {"model": {"path": "models/x.pdb"}}
    old = viewspec.normalize({"objects": [m], "version": 8})
    assert old["nucleotide_style"] == "classic" and old["version"] == viewspec.SPEC_VERSION == 16
    assert viewspec.normalize({"objects": [m]})["nucleotide_style"] == "classic"          # (no version: saved by an earlier version)
    for v in (1, 6, 7):                         # (7: studio-place's version, 8: studio-geometry's - both before the slabs)
        assert viewspec.normalize({"objects": [m], "version": v})["nucleotide_style"] == "classic"
    assert viewspec.normalize({"objects": [m], "version": 8, "nucleotide_style": "ladder"})["nucleotide_style"] == "ladder"
    new = viewspec.normalize({"objects": [dict(m, nucleotides={"style": "slab", "shape": "ring", "color": "BASE", "thickness": 1.5})],
                              "nucleotides": [{"select": "A:1-5", "style": "ladder", "object": 0}, {"select": "B", "color": "#FF8800"}],
                              "version": 9})
    assert new["nucleotide_style"] is None
    assert new["objects"][0]["nucleotides"] == {"style": "slab", "shape": "ring", "color": "base", "thickness": 1.5}
    assert new["nucleotides"] == [{"style": "ladder", "object": 0, "select": "A:1-5"}, {"color": "#ff8800", "select": "B"}]
    again = viewspec.normalize(new)                                       # (normalize's own output: unchanged)
    assert again["nucleotide_style"] is None and again["nucleotides"] == new["nucleotides"]
    assert "nucleotide_style" not in viewspec.normalize({"maps": ["48"], "version": 8}) or \
        viewspec.normalize({"maps": ["48"], "version": 8})["nucleotide_style"] is None
    for bad, msg in (({"nucleotides": [{"select": "A", "style": "cubes"}]}, "style"),
                     ({"nucleotides": [{"select": "A"}]}, "give a style"),
                     ({"nucleotides": [{"select": "A", "thickness": 9}]}, "thickness"),
                     ({"nucleotides": [{"select": "A", "color": "plaid"}]}, "color"),
                     ({"nucleotide_style": "cubes"}, "nucleotide_style"),
                     ({"nucleotides": [{"select": "A", "style": "fill", "object": 3}]}, "object 3")):
        with pytest.raises(ValueError, match=msg):
            viewspec.normalize(dict({"objects": [m], "version": 9}, **bad))


def test_nucleotides_command():
    """nucleotides: no specification - every model's own; #N - that model's (its layers dropped); a part - a layer; shape,
    color (base, model or a colour) and thickness alone keep the style; reset; refused words and values."""
    from test_studiocmd import node
    got = node("return await runAll(D.lines);", dict(lines=[
        "nucleotides ladder", "nucleotides /A:1-5 slab shape ring color base", "nucleotides #2 tube/slab thickness 1.5",
        "nucleotides :10-12 color red", "nucleotides /A:1-5 reset", "nucleotides #1 color base", "nucleotides cubes",
        "nucleotides shape star", "nucleotides thickness 9", "nucleotides", "nucleotides atoms"]))
    out, sp = got["out"], got["sp"]
    assert [o[0] for o in out] == ["ok"] * 6 + ["err"] * 4 + ["ok"], out
    o1, o2 = sp["objects"][0], sp["objects"][1]
    assert o1["nucleotides"] == {"style": "sticks", "color": "base"} and o2["nucleotides"] == {"style": "sticks", "thickness": 1.5}
    assert sp["nucleotides"] == [{"select": "*:10-12", "color": "#ff0000"}], sp["nucleotides"]
    assert "map" not in json.dumps(sp["objects"][2].get("nucleotides", ""))


def test_studio_draws_nucleotides_in_a_browser(tmp_path):
    """The Studio with the 1BNA duplex: a new scene draws slabs (no atoms of the nucleotides as sticks), colour by base gives
    the bases' key; ladder on one strand: six half-rungs of twelve pairs; an old scene (version 8) keeps its sticks; the path tracer's scene
    holds the slabs' triangles and tubes."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    prj = _project(tmp_path)
    shutil.copy(os.path.join(DATA, "frag_dna_duplex.pdb"), os.path.join(prj.root, "models", "dna.pdb"))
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
    state = """() => { const S = window.celerisStudio.scene, m = S.model, nu = m.nucleic;
      return {nu: {pairs: nu.pairs, codes: [...new Set(nu.codes)], stats: nu.stats}, caps: m.stats.capsules}; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1000, "height": 700})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            obj = {"model": {"path": "models/dna.pdb"}}
            pg.evaluate(apply, {"version": 9, "objects": [dict(obj, nucleotides={"color": "base"})]})
            pg.wait_for_function(idle)
            new = pg.evaluate(state)
            assert new["nu"]["codes"] == [2] and new["nu"]["stats"]["slabs"] == 24 and new["nu"]["stats"]["capsules_shown"] == 48, new
            assert new["caps"] == 0, new                                  # (no atom of the duplex in sticks)
            assert pg.evaluate("() => window.celerisStudio.spec().nucleotide_style") is None
            pg.evaluate(apply, {"version": 9, "objects": [obj], "nucleotides": [{"select": "A", "style": "ladder"}]})
            pg.wait_for_function(idle)
            lad = pg.evaluate(state)
            assert sorted(lad["nu"]["codes"]) == [2, 5] and lad["nu"]["stats"]["rungs"] == 6 and lad["nu"]["pairs"] == 12, lad
            pg.evaluate(apply, {"version": 8, "objects": [obj]})
            pg.wait_for_function(idle)
            old = pg.evaluate(state)
            assert old["nu"]["codes"] == [1] and old["caps"] > 300, old      # (classic: the sugar and base atoms as sticks)
            assert pg.evaluate("() => window.celerisStudio.spec().nucleotide_style") == "classic"
            # the path tracer's scene: the slabs' triangles and tube capsules go in with the ribbon's (off: the tube alone)
            rt = {"raytrace": "progressive", "rtSamples": 2}
            got = {}
            for style in ("slab", "off"):
                pg.evaluate(apply, {"version": 9, "objects": [obj], "nucleotide_style": style, "graphics": rt})
                pg.wait_for_function(idle)
                prev = got["slab"][0] if got else 0                       # (the tracer's scene made again for the new style)
                pg.wait_for_function(f"() => {{ const t = window.celerisStudio.scene.model.traceStats; return t.primitives > 0 && t.triangles !== {prev}; }}", timeout=120000)
                got[style] = pg.evaluate("() => { const m = window.celerisStudio.scene.model; return [m.traceStats.triangles, m.traceStats.capsules, m.stats.nucleic.triangles]; }")
            assert got["slab"][0] - got["off"][0] == got["slab"][2] > 500, got
            assert got["slab"][1] - got["off"][1] == 48, got
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)
