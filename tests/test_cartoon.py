# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The modern cartoon (web/modelgeom.js modernSegment / modernProfile, run with node): profiles (rounded rectangle,
oval, barbell, circle) outward and closed; frames continuous along the ribbon (no flip: consecutive rings' side normals
agree); one closed surface through helix - coil - strand transitions (welded by position: every edge on two triangles)
in sharp and blended colours; one arrowhead per strand end, its flat back facing along the strand; triangles per
residue by quality; strands straightened through the pleat; blended colours between neighbours only; the ribbon's
anchor at each residue (for tethers); a classic and a modern chain in one ribbon. The classic cartoon itself:
tests/test_modelgeom.py; in the Studio (a browser): tests/test_studio_maps.py."""
import math
import os

import pytest

from celeris import modelval as mv
from test_modelgeom import helix, run, strand, trace

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

DATA = os.path.join(os.path.dirname(__file__), "data")


def bpti():
    """BPTI (tests/data, 58 residues: a 3-10 and an alpha helix, a beta hairpin) as Studio's trace (A = voxels)."""
    from celeris import studio
    return studio.model_trace(mv.read_model(os.path.join(DATA, "frag_bpti.pdb")), 1.0, [0.0, 0.0, 0.0], "")


def mixed():
    """One chain (A = voxels) and its secondary structure set by hand: a helix of 12, three coil residues, a pleated strand
    of 7, three coil, a strand of 6 and two coil - a straight run after the helix, 3.6 A a residue (an O above each
    strand residue: its peptide plane). Two strand ends: two arrowheads."""
    a = helix("A", 12)
    e = a[-2][2:5]
    ss = [1] * 12 + [0] * 3 + [2] * 7 + [0] * 3 + [2] * 6 + [0] * 2
    for i, t in enumerate(ss[12:]):
        k = f"A:{13 + i}:{'VAL' if t == 2 else 'GLY'}"
        ca = (e[0] + 3.6 * (i + 1), e[1] + (0.45 if i % 2 else -0.45), e[2] + 1.0)
        a.append((k, "C", *ca, True))
        if t == 2:
            a.append((k, "O", ca[0], ca[1], ca[2] + 1.2, False))
    return dict(trace(a), ss_set=ss)


def test_profiles_outward_and_closed():
    """Every profile kind: points counter-clockwise (positive area), normals unit and outward (n . p > 0), the extent
    as asked; a barbell's middle at bar_scale x its edges' thickness; a rounded rectangle's faces flat (n = +-y)."""
    r = run("""const out = {};
      for (const [name, kind, w, h, rc, bar, q, f] of [['rect', 0, 1.2, 0.35, 0.3, 1, 4, 0], ['stadium', 0, 1.2, 0.35, 0.35, 1, 4, 0],
          ['oval', 1, 1.2, 0.35, 0, 1, 4, 0], ['circle', 1, 0.35, 0.35, 0, 1, 3, 0], ['barbell', 2, 1.2, 0.35, 0, 0.5, 4, 5], ['rect_faces', 0, 1.2, 0.35, 0.3, 1, 4, 5]]) {
        const M = 4 * q + 2 * f, P = G.modernProfile(kind, w, h, rc, bar, q, f, new Float64Array(4 * M));
        let area = 0, unit = 0, outward = 1e9, xmax = 0, ymax = 0, mid = 1e9, flat = 0;
        for (let m = 0; m < M; m++) {
          const n = (m + 1) % M, x = P[4 * m], y = P[4 * m + 1], nx = P[4 * m + 2], ny = P[4 * m + 3];
          area += x * P[4 * n + 1] - P[4 * n] * y; unit = Math.max(unit, Math.abs(Math.hypot(nx, ny) - 1));
          outward = Math.min(outward, nx * x + ny * y); xmax = Math.max(xmax, Math.abs(x)); ymax = Math.max(ymax, Math.abs(y));
          if (Math.abs(x) < 0.15) mid = Math.min(mid, Math.abs(y));
          if (Math.abs(Math.abs(ny) - 1) < 1e-9) flat++;
        }
        out[name] = {area: area / 2, unit, outward, xmax, ymax, mid, flat, M};
      }
      return out;""")
    for k, v in r.items():
        assert v["area"] > 0 and v["unit"] < 1e-9 and v["outward"] > 0, (k, v)
    assert r["rect"]["xmax"] == pytest.approx(1.2) and r["rect"]["ymax"] == pytest.approx(0.35)
    assert r["oval"]["xmax"] == pytest.approx(1.2, abs=0.03) and r["circle"]["xmax"] == pytest.approx(0.35 * math.cos(math.pi / 12))
    assert r["barbell"]["ymax"] == pytest.approx(0.35) and r["barbell"]["mid"] == pytest.approx(0.175, abs=0.01)
    assert r["rect"]["flat"] == 4 and r["rect_faces"]["flat"] == 14 and r["rect_faces"]["mid"] == pytest.approx(0.35)
    assert r["rect"]["area"] == pytest.approx(4 * 1.2 * 0.35 - (4 - 3.14159) * 0.3 ** 2, rel=0.03)


FRAMES = """const ss = D.ss_set ? Uint8Array.from(D.ss_set) : G.secondary(D), out = {};
  for (const [name, sh, L] of D.cases) {
    const m = G.ribbon(D, ss, L, sh), R = m.rings, P = m.pos, N = m.nrm;
    // (a ring's side: from its centre to its first point; its first point's normal)
    const side = (v, M) => { const c = [0, 0, 0]; for (let j = 0; j < M; j++) for (let q = 0; q < 3; q++) c[q] += P[3 * (v + j) + q] / M;
      const d = [0, 1, 2].map(q => P[3 * v + q] - c[q]), L = Math.hypot(...d); return d.map(x => x / L); };
    let minDot = 2, minN = 2, rings = 0, seg = 0, prev = -1, start = 0;
    for (let k = 0; k < R.length; k++) {
      if (R[k] < 0) { prev = -1; seg++; continue; }
      const v = R[k]; let M = 0; for (let j = k; j < R.length; j++) if (R[j] < 0) { M = -R[j]; break; }
      if (prev >= 0) {
        const a = side(v, M), b = side(prev, M); minDot = Math.min(minDot, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
        minN = Math.min(minN, N[3 * v] * N[3 * prev] + N[3 * v + 1] * N[3 * prev + 1] + N[3 * v + 2] * N[3 * prev + 2]);
      }
      prev = v; rings++;
    }
    out[name] = {minDot, minN, rings, seg, tri: m.ni / 3};
  }
  return out;"""


def test_frames_continuous():
    """Along every modern ribbon (BPTI and the mixed chain; ribbon helices, tube helices, a barbell, low quality) each
    ring's side (centre to its first point, the band's +side edge) turns less than 50 deg from one ring to the next, and
    that point's normal never turns over (dot > 0, the arrow's tip included): no flip of the band, no sudden twist."""
    cases = [["bpti", None, {"sub": 10, "ring": 16}], ["bpti_low", {"quality": "low"}, {"sub": 10, "ring": 16}],
             ["bpti_tube", {"helix": "tube"}, {"sub": 6, "ring": 12}], ["bpti_barbell", {"xsection": "barbell"}, {"sub": 6, "ring": 12}],
             ["bpti_oval", {"xsection": "oval", "colors": "blend"}, {"sub": 4, "ring": 8}], ["bpti_auto10", None, {"sub": 4, "ring": 10}]]
    r = run(FRAMES, dict(bpti(), cases=cases))
    for k, v in r.items():
        assert v["minDot"] > 0.64 and v["minN"] > 0 and v["rings"] > 50 and v["seg"] == 1, (k, v)
    r = run(FRAMES, dict(mixed(), cases=[["mixed", None, {"sub": 10, "ring": 16}], ["mixed_odd", None, {"sub": 3, "ring": 8}]]))
    for k, v in r.items():
        assert v["minDot"] > 0.64 and v["minN"] > 0 and v["seg"] == 1, (k, v)


CLOSED = """const ss = D.ss_set ? Uint8Array.from(D.ss_set) : G.secondary(D), out = {};
  for (const [name, sh, L] of D.cases) {
    const m = G.ribbon(D, ss, L, sh), P = m.pos, key = new Map(), id = v => {
      const k = [0, 1, 2].map(c => Math.round(P[3 * v + c] * 1e4)).join(','); if (!key.has(k)) key.set(k, key.size); return key.get(k); };
    const E = new Map(); let degen = 0;
    for (let t = 0; t < m.ni; t += 3) {
      const a = id(m.idx[t]), b = id(m.idx[t + 1]), c = id(m.idx[t + 2]);
      if (a === b || b === c || a === c) { degen++; continue; }
      for (const [x, y] of [[a, b], [b, c], [c, a]]) { const k = x < y ? x + ':' + y : y + ':' + x; E.set(k, (E.get(k) || 0) + 1); }
    }
    let open = 0, over = 0; for (const n of E.values()) { if (n === 1) open++; if (n > 2) over++; }
    out[name] = {open, over, degen, edges: E.size, ss: Array.from(ss).join('')};
  }
  return out;"""


def test_closed_through_transitions():
    """The mixed chain (helix - coil - strand with its arrow - coil - strand) and BPTI as one closed surface each: welded
    by position, every edge on exactly two triangles - no crack or cap inside at a change of secondary structure, the
    arrow's back face joining strand and head - with sharp colours (two rings at each residues' boundary) and blended,
    in every cross-section."""
    cases = [[f"{xs}_{col}", {"xsection": xs, "colors": col}, {"sub": 6, "ring": 12}]
             for xs in ("rect", "stadium", "oval", "barbell") for col in ("sharp", "blend")]
    cases += [["tube", {"helix": "tube"}, {"sub": 6, "ring": 12}], ["low", {"quality": "low"}, {"sub": 6, "ring": 12}],
              ["auto10", None, {"sub": 4, "ring": 10}], ["preview", None, {"sub": 1, "ring": 4, "preview": True}]]
    for data in (dict(mixed(), cases=cases), dict(bpti(), cases=cases)):
        r = run(CLOSED, data)
        for k, v in r.items():
            assert v["open"] == 0 and v["over"] == 0 and v["edges"] > 500, (k, v)
        assert "1" in r["rect_sharp"]["ss"] and "2" in r["rect_sharp"]["ss"]


def test_arrowheads():
    """One arrowhead per strand end (a ring as wide as arrow_width right after the strand's last ring, its flat back -
    two rings whose normals all point back along the strand), coloured as its strand; arrows off: none."""
    r = run("""const ss = Uint8Array.from(D.ss_set), out = {};
      for (const [name, sh] of [['on', {arrow_width: 4.2}], ['off', {arrows: false}]]) {
        const m = G.ribbon(D, ss, {sub: 6, ring: 12}, sh), M = 4 * 3, P = m.pos, N = m.nrm;
        let wide = 0, back = 0, caps = 0;
        const R = Array.from(m.rings).filter(x => x >= 0);
        for (const v of R) { let w = 0; for (let a = 0; a < M; a++) for (let b = a + 1; b < M; b++) w = Math.max(w, Math.hypot(...[0, 1, 2].map(c => P[3 * (v + a) + c] - P[3 * (v + b) + c])));
          if (Math.abs(w - 4.2) < 0.05) wide++; }
        // runs of vertices sharing one normal: an arrow's flat back is two rings (2 M), an end cap its centre and ring (M + 1)
        const eq = (x, y) => Math.abs(N[3 * x] - N[3 * y]) + Math.abs(N[3 * x + 1] - N[3 * y + 1]) + Math.abs(N[3 * x + 2] - N[3 * y + 2]) < 1e-6;
        for (let v = 0; v < m.nv;) { let e = v + 1; while (e < m.nv && eq(v, e)) e++; if (e - v === 2 * M) back++; if (e - v === M + 1) caps++; v = e; }
        let ends = 0; const S = G.segments(D);
        for (const seg of S) for (let i = 0; i + 1 < seg.length; i++) if (ss[D.res[seg[i]]] === 2 && ss[D.res[seg[i + 1]]] !== 2) ends++;
        const mx = []; for (let k = 0; k < m.mix.length; k += 3) mx.push([ss[m.mix[k + 1]], m.mix[k + 2], m.res[m.mix[k]] - m.mix[k + 1]]);
        out[name] = {wide, back, caps, ends, mix: mx.length, mixOk: mx.every(([t, w, d]) => t === 2 && w === 1 && d === 1)};
      }
      return out;""", mixed())
    assert r["on"]["ends"] == 2 and r["on"]["wide"] == 2, r
    assert r["on"]["back"] == 2 and r["on"]["caps"] == 2 and r["off"]["wide"] == 0 and r["off"]["back"] == 0, r
    # (sharp colours: each arrowhead's half past the residues' boundary in its strand's colour - mix weight 1 to it)
    assert r["on"]["mix"] > 0 and r["on"]["mixOk"] and r["off"]["mix"] == 0, r


def test_triangles_by_quality():
    """Triangles per residue: low (4 rings x 8 points) < medium (6 x 12) < high (10 x 16) < max (16 x 24), each within 8 %
    of residues x rings x points x 2; auto follows the level of detail it is given (ribbonLod)."""
    r = run("""const ss = G.secondary(D), n = D.ca.length, out = {};
      for (const q of ['low', 'medium', 'high', 'max']) out[q] = G.ribbon(D, ss, {sub: 10, ring: 16}, {quality: q}).ni / 3 / n;
      out.auto16 = G.ribbon(D, ss, {sub: 10, ring: 16}, null).ni / 3 / n; out.auto8 = G.ribbon(D, ss, {sub: 4, ring: 8}, null).ni / 3 / n;
      return out;""", bpti())
    for q, (sub, pts) in {"low": (4, 8), "medium": (6, 12), "high": (10, 16), "max": (16, 24)}.items():
        assert r[q] == pytest.approx(sub * pts * 2, rel=0.08), (q, r)
    assert r["low"] < r["medium"] < r["high"] < r["max"]
    assert r["auto16"] == pytest.approx(r["high"]) and r["auto8"] == pytest.approx(r["low"], rel=0.02)


def test_strands_straightened_and_anchors():
    """A pleated strand (C-alphas 0.45 A off its line): the modern ribbon's inner residues on the line (smooth 1), on the
    C-alphas with smooth 0; each residue's anchor - the ribbon's point there, unit tangent and side across it - on its
    C-alpha off the strands; ribbonAnchor null for a residue not on the ribbon."""
    a = strand("B", 9) + [("W:1:HOH", "O", 50.0, 0, 0, False)]
    r = run("""const ss = new Uint8Array(D.residues.key.length).fill(2), out = {};
      for (const s of [1, 0]) {
        const m = G.ribbon(D, ss, {sub: 6, ring: 12}, {smooth: s}), off = [];
        for (let r = 2; r <= 6; r++) { const A = G.ribbonAnchor(m, r); off.push(Math.abs(A.p[1])); }
        out['s' + s] = Math.max(...off);
      }
      const m = G.ribbon(D, G.secondary(D), {sub: 6, ring: 12}, null);
      const A = G.ribbonAnchor(m, 0), dt = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      out.unit = [Math.hypot(...A.t), Math.hypot(...A.side), Math.hypot(...A.n)]; out.perp = Math.abs(dt(A.t, A.side));
      out.water = G.ribbonAnchor(m, 9);
      return out;""", trace(a))
    assert r["s1"] < 0.05 and r["s0"] == pytest.approx(0.45, abs=0.01), r
    assert all(abs(u - 1) < 1e-5 for u in r["unit"]) and r["perp"] < 1e-5 and r["water"] is None
    h = run("""const m = G.ribbon(D, G.secondary(D), {sub: 6, ring: 12}, null); let d = 0;
      for (let r = 0; r < 12; r++) { const A = G.ribbonAnchor(m, r), a = D.ca[r]; d = Math.max(d, Math.hypot(A.p[0] - D.xyz[3 * a], A.p[1] - D.xyz[3 * a + 1], A.p[2] - D.xyz[3 * a + 2])); }
      return d;""", trace(helix("A", 12)))
    assert h < 1e-4


def test_blended_colours_and_mixed_styles():
    """colors blend: mix triples between neighbours along the chain, weights in (0, 0.5]; sharp: none. A classic chain
    and a modern chain in one ribbon: each its own rings (the cuts' points per ring 16 and 12), the caps' cut list
    consistent (ribbonCaps on a hidden residue of each)."""
    a = helix("A", 12) + helix("B", 12, offset=(20, 0, 0))
    r = run("""const ss = G.secondary(D), L = {sub: 6, ring: 16};
      const b = G.ribbon(D, ss, L, {colors: 'blend'}), s = G.ribbon(D, ss, L, null);
      let bad = 0, wmax = 0, wmin = 1; for (let k = 0; k < b.mix.length; k += 3) { const v = b.mix[k], r2 = b.mix[k + 1], w = b.mix[k + 2];
        if (Math.abs(r2 - b.res[v]) !== 1) bad++; wmax = Math.max(wmax, w); wmin = Math.min(wmin, w); }
      const of = new Uint8Array(24); for (let r = 12; r < 24; r++) of[r] = 1;
      const m = G.ribbon(D, ss, {sub: 6, ring: 16}, {styles: [{style: 'classic'}, {quality: 'medium'}], of});
      const M = new Set(); for (let k = 0; k < m.cuts.length; k += 6) M.add(m.cuts[k + 5]);
      const shown = new Uint8Array(24).fill(1); shown[5] = 0; shown[17] = 0;
      return {n: b.mix.length / 3, bad, wmax, wmin, sharp: s.mix.length, M: [...M].sort((x, y) => x - y), caps: G.ribbonCaps(m, shown).length / 3};""", trace(a))
    assert r["n"] > 100 and r["bad"] == 0 and r["wmax"] <= 0.5 + 1e-6 and r["wmin"] > 0 and r["sharp"] == 0, r
    assert r["M"] == [12, 16] and r["caps"] == 2 * 16 + 2 * 12, r


def test_classic_unchanged():
    """style classic: the ribbon of before to the float - vertices, triangles and weighted sums of positions, normals and
    indices as the classic code path makes them for BPTI (sub 6 x ring 12)."""
    r = run("""const out = {};
      for (const [k, sh] of [['default', {style: 'classic'}], ['oval_tube', {style: 'classic', xsection: 'oval', helix: 'tube', width: 3}]]) {
        const m = G.ribbon(D, G.secondary(D), {sub: 6, ring: 12}, sh); let a = 0, b = 0, c = 0;
        for (let i = 0; i < m.pos.length; i++) { a += m.pos[i] * ((i % 7) + 1); b += m.nrm[i] * ((i % 5) + 1); }
        for (let i = 0; i < m.idx.length; i++) c += m.idx[i] * ((i % 3) + 1);
        out[k] = [m.nv, m.ni, +a.toFixed(3), +b.toFixed(3), c];
      }
      return out;""", bpti())
    assert r == {"default": [4328, 24840, 648966.754, -92.188, 107089260], "oval_tube": [4328, 24840, 650120.294, -149.42, 107089260]}


def test_spec_cartoon_keys_and_migration():
    """viewspec: a scene of version 13 draws the modern cartoon (no cartoon_style written); one of before (1 - 12, or no
    version) keeps the classic one unless it says; a model's cartoon takes style, bevel, bar_scale, smooth, colors and
    quality and refuses what is not one; cartoon_style needs a Studio scene."""
    from celeris import viewspec
    m = {"model": {"path": "models/m.pdb"}}
    assert viewspec.normalize({"objects": [m], "version": viewspec.SPEC_VERSION})["cartoon_style"] is None
    assert viewspec.SPEC_VERSION >= viewspec.CARTOON_SINCE == 13
    for old in ({"objects": [m]}, {"objects": [m], "version": 7}, {"objects": [m], "version": 10}, {"objects": [m], "version": 11}, {"objects": [m], "version": 12}):
        assert viewspec.normalize(old)["cartoon_style"] == "flat_band"     # (the classic cartoon, named flat_band; "classic" stays an alias)
    assert viewspec.normalize({"objects": [m], "version": 7, "cartoon_style": "modern"})["cartoon_style"] == "modern"
    c = {"style": "classic", "xsection": "barbell", "bevel": 0.2, "bar_scale": 0.4, "smooth": 0.5, "colors": "blend", "quality": "max"}
    assert viewspec.normalize({"objects": [dict(m, cartoon=c)], "version": 13})["objects"][0]["cartoon"] == dict(c, style="flat_band")   # (the alias read as its name)
    assert viewspec.normalize({"objects": [dict(m, cartoon=dict(c, style="flat_band"))], "version": 13})["objects"][0]["cartoon"] == dict(c, style="flat_band")
    for bad in ({"style": "fancy"}, {"xsection": "star"}, {"bevel": 5}, {"smooth": 2}, {"colors": "rainbow"}, {"quality": "ultra"}):
        with pytest.raises(ValueError):
            viewspec.normalize({"objects": [dict(m, cartoon=bad)], "version": 13})
    with pytest.raises(ValueError):
        viewspec.normalize({"objects": [m], "version": 13, "cartoon_style": "new"})
    with pytest.raises(ValueError):
        viewspec.normalize({"model": "54", "cartoon_style": "modern"})


def test_studio_draws_the_modern_cartoon_in_a_browser(tmp_path):
    """The Studio with BPTI (SwiftShader): a new scene draws the modern cartoon; a scene of version 7 the classic one,
    pixel for pixel as a new scene that asks for classic; modern and classic differ; outlines on draw; the path tracer's
    scene holds the modern ribbon's shown triangles; the model view's ribbonAnchor gives a residue's point and frame."""
    pytest.importorskip("playwright.sync_api")
    import shutil
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    prj = _project(tmp_path)
    shutil.copy(os.path.join(DATA, "frag_bpti.pdb"), os.path.join(prj.root, "models", "bpti.pdb"))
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
    shot = "async () => await window.celerisStudio.exportPng({width: 320, height: 240, download: false, fit: true, trace: false})"
    obj = {"model": {"path": "models/bpti.pdb"}}
    cam = {"axis": "z"}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1000, "height": 700})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            got = {}
            for name, sp in (("modern", {"version": 13, "objects": [obj], "camera": cam}),
                             ("old", {"version": 7, "objects": [obj], "camera": cam}),
                             ("classic", {"version": 13, "objects": [obj], "camera": cam, "cartoon_style": "classic"}),
                             ("outlines", {"version": 13, "objects": [obj], "camera": cam, "outlines": True})):
                pg.evaluate(apply, sp)
                pg.wait_for_function(idle)
                got[name] = {"png": pg.evaluate(shot), "style": pg.evaluate("() => window.celerisStudio.spec().cartoon_style"),
                             "nv": pg.evaluate("() => window.celerisStudio.scene.model.stats.ribbon_rebuild_triangles || 0")}
            assert got["modern"]["style"] is None and got["old"]["style"] == "flat_band" and got["classic"]["style"] == "flat_band"
            assert got["old"]["png"] == got["classic"]["png"]                     # (classic: the same pixels either way)
            assert got["modern"]["png"] != got["classic"]["png"] and got["outlines"]["png"] != got["modern"]["png"]
            pg.evaluate(apply, {"version": 13, "objects": [obj], "graphics": {"raytrace": "progressive", "rtSamples": 2}})
            pg.wait_for_function(idle)
            pg.wait_for_function("() => { const t = window.celerisStudio.scene.model.traceStats; return t && t.triangles > 0; }", timeout=120000)
            tr = pg.evaluate("() => { const m = window.celerisStudio.scene.model; return [m.traceStats.triangles, m.stats.ribbon_triangles]; }")
            assert tr[0] >= tr[1] > 1000, tr
            a = pg.evaluate("() => window.celerisStudio.scene.model.ribbonAnchor(10)")
            assert a and abs(sum(x * x for x in a["t"]) - 1) < 1e-4 and abs(sum(x * y for x, y in zip(a["t"], a["side"]))) < 1e-4, a
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)
