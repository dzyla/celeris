# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model as data for the map + model view (web/modelgeom.js, run with node): residue kinds, chain segments, secondary
structure from an ideal helix and sheet, ribbon, sticks, bonds by distance, zones, residues to check; and that a model
lands on its own map (model_to_map, write_trace, gallery.volume_payload) through voxToBox: shifted origin, a cropped
cube, a downsampled one, and a chiral fragment. No GPU: the renderer's own check is scripts/modelview_check.py."""
import json
import math
import os
import shutil
import struct
import subprocess

import numpy as np
import pytest

from celeris import gallery, molmap
from celeris import modelval as mv
from celeris.maputil import write_mrc

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "modelgeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = modelgeom, D = the data; it returns a JSON value. Skips without node: this module's pytestmark
    does not reach the modules that import run (test_cartoon)."""
    if NODE is None:
        pytest.skip("needs node")
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def trace(atoms, apix=1.0):
    """atoms: (residue key, atom element, x, y, z, backbone?). A trace as write_trace makes it, in A = voxels."""
    keys, res = [], []
    for a in atoms:
        if a[0] not in keys:
            keys.append(a[0])
        res.append(keys.index(a[0]))
    return dict(apix=apix, n_atoms=len(atoms), xyz=[c / apix for a in atoms for c in a[2:5]], element=[a[1] for a in atoms], res=res,
                ca=[i for i, a in enumerate(atoms) if a[5]], bonds=[], residues=dict(key=keys, chain=[k.split(":")[0] for k in keys]))


def helix(chain="A", n=16, start=1, offset=(0, 0, 0)):
    """Ideal alpha helix: C-alpha at radius 2.3 A, 100 deg and 1.5 A per residue; an O outward."""
    out = []
    for i in range(n):
        t = math.radians(100 * i)
        ca = (2.3 * math.cos(t) + offset[0], 2.3 * math.sin(t) + offset[1], 1.5 * i + offset[2])
        o = (ca[0], ca[1], ca[2] + 1.5)
        k = f"{chain}:{start + i}:ALA"
        out += [(k, "C", *ca, True), (k, "O", *o, False)]
    return out


def strand(chain="B", n=8, start=1, x=0.0, y=0.0):
    """Extended strand: 3.3 A per residue, pleated by 0.45 A."""
    out = []
    for i in range(n):
        ca = (x + 3.3 * i, y + (0.45 if i % 2 else -0.45), 0.0)
        k = f"{chain}:{start + i}:VAL"
        out += [(k, "C", *ca, True), (k, "O", ca[0], ca[1], ca[2] + 1.2, False)]
    return out


def test_kinds():
    atoms = [("A:1:ALA", "C", 0, 0, 0, True), ("A:2:G", "P", 6, 0, 0, True), ("W:3:HOH", "O", 0, 9, 0, False),
             ("I:4:MG", "MG", 9, 9, 0, False), ("S:5:NAG", "C", 0, 0, 9, False), ("S:5:NAG", "O", 1, 0, 9, False),
             ("L:6:ATP", "P", 9, 0, 9, False), ("L:6:ATP", "O", 10, 0, 9, False)]
    assert run("return Array.from(G.kinds(D));", trace(atoms)) == [0, 1, 2, 3, 4, 5]


def test_ligands_shown_and_listed_per_chain():
    """A bound inhibitor after its chain's TER (YRE 301 in chain L, as a refined 20S proteasome has it): shown from the
    start (a few ligands), unless the user's remembered choice says otherwise; named on the chain's chip, with ions,
    never waters; a lone ion alone does not turn Ligands on."""
    prot = [(f"L:{i}:ALA", "C", 3.8 * i, 0, 0, True) for i in range(1, 6)]
    yre = [("L:301:YRE", e, 3.8 * k, 6, 0, False) for k, e in enumerate("CCNO", 1)]
    other = [("Z:1:GLY", "C", 0, 20, 0, True), ("Z:2:GLY", "C", 3.8, 20, 0, True), ("Z:301:YRE", "C", 0, 26, 0, False),
             ("Z:301:YRE", "N", 1.4, 26, 0, False), ("Z:401:MG", "MG", 5, 26, 0, False), ("Z:501:HOH", "O", 9, 26, 0, False)]
    T = trace(prot + yre + other)
    out = run("""const k = G.kinds(D), L = G.chainLigands(D, k);
      return {res: G.ligandResidues(D, k), resIons: G.ligandResidues(D, k, true), auto: G.ligandsShown(D, k), on: G.ligandsShown(D, k, '1'),
              off: G.ligandsShown(D, k, '0'), few: G.ligandsShown(D, k, null, 1), L: L.L.map(x => [x.ti, x.name, x.num]),
              Z: L.Z.map(x => x.name), text: G.ligandText(L.L), textZ: G.ligandText(L.Z, 1), none: G.ligandText([]),
              kinds: [G.isLigandKind(G.LIGAND), G.isLigandKind(G.SUGAR), G.isLigandKind(G.ION), G.isLigandKind(G.ION, false), G.isLigandKind(G.WATER), G.isLigandKind(G.PROTEIN)]};""", T)
    assert out["res"] == [5, 8] and out["resIons"] == [5, 8, 9]
    assert out["auto"] is True and out["on"] is True and out["off"] is False and out["few"] is False   # (2 ligands > max 1)
    assert out["L"] == [[5, "YRE", "301"]] and out["Z"] == ["YRE", "MG"]
    assert out["text"] == "YRE 301" and out["textZ"] == "YRE 301 + 1 more" and out["none"] == ""
    assert out["kinds"] == [True, True, True, False, False, False]
    ions = trace(prot + [("L:401:MG", "MG", 5, 6, 0, False), ("L:501:HOH", "O", 9, 6, 0, False)])
    assert run("const k = G.kinds(D); return [G.ligandsShown(D, k), G.ligandsShown(D, k, '1'), G.chainLigands(D, k).L.length];", ions) == [False, True, 1]
    assert run("return G.ligandsShown(D, G.kinds(D));", trace(prot)) is False


def test_sequence_tail_ligands_ions_waters():
    """Every residue of a chain is on the sequence line: after the polymer, its ligands and sugars (file order), then its
    ions, then its waters; more than WATERS_GROUPED waters are one cell until expanded, a few are shown one by one; a
    chain with ligands only has its own line; a residue the polymer line left out goes with the ligands."""
    prot = [(f"A:{i}:ALA", "C", 3.8 * i, 0, 0, True) for i in range(1, 5)]
    het = [("A:401:MG", "MG", 0, 6, 0, False)]                                   # (an ion before the ligand in the file)
    het += [("A:301:YRE", e, 3.8 * k, 8, 0, False) for k, e in enumerate("CCNO", 1)]
    het += [(f"A:{500 + i}:HOH", "O", 2.0 * i, 12, 0, False) for i in range(3)]
    het += [("A:302:NAG", e, 3.8 * k, 10, 0, False) for k, e in enumerate("CCOO", 1)]
    het += [(f"A:{600 + i}:HOH", "O", 2.0 * i, 14, 0, False) for i in range(22)]   # (25 waters in all)
    lig = [("X:1:ATP", e, 3.8 * k, 30, 0, False) for k, e in enumerate("CNOP", 1)] + [("X:2:MG", "MG", 0, 32, 0, False),
           ("X:3:HOH", "O", 3, 32, 0, False)]
    few = [("B:1:GLY", "C", 0, 40, 0, True), ("B:2:GLY", "C", 3.8, 40, 0, True), ("B:9:HOH", "O", 0, 44, 0, False),
           ("B:8:HOH", "O", 3, 44, 0, False), ("B:7:ZN", "ZN", 6, 44, 0, False)]
    T = trace(prot + het + lig + few)
    out = run("""const k = G.kinds(D), t = G.chainTail(D, k), A = G.tailCells(t.A), Aopen = G.tailCells(t.A, true);
      const lbl = c => c.group ? `${c.name} x${c.n}` : `${c.name} ${c.num}`;
      return {keys: Object.keys(t).sort(), A: A.map(lbl), grp: A[A.length - 1], open: Aopen.map(lbl), B: G.tailCells(t.B).map(lbl),
              X: G.tailCells(t.X).map(lbl), max: G.WATERS_GROUPED, at3: G.tailCells(t.A, false, 30).length,
              only: G.tailChains(t, ['A', 'B']), none: G.tailChains(t, ['A', 'B', 'X']),
              textA: G.tailText(t.A), textX: G.tailText(t.X, false), textB: G.tailText(t.B, false), empty: G.tailText([]),
              left: G.tailCells(G.chainTail(D, k, new Set([0, 1, 2])).A).slice(0, 2).map(lbl)};""", T)
    assert out["keys"] == ["A", "B", "X"] and out["max"] == 20
    assert out["A"] == ["YRE 301", "NAG 302", "MG 401", "HOH x25"]                # ligands and sugars, ions, waters
    assert out["grp"]["group"] is True and out["grp"]["n"] == 25 and len(out["grp"]["members"]) == 25
    assert out["grp"]["ti"] == out["grp"]["members"][0]
    assert out["open"][:3] == ["YRE 301", "NAG 302", "MG 401"] and out["open"][3:6] == ["HOH 500", "HOH 501", "HOH 502"]
    assert len(out["open"]) == 28 and out["at3"] == 28                          # (expanded, or under the threshold)
    assert out["B"] == ["ZN 7", "HOH 9", "HOH 8"]                                # a few waters one by one, in file order
    assert out["X"] == ["ATP 1", "MG 2", "HOH 3"]
    assert out["only"] == ["X"] and out["none"] == []
    assert out["textA"] == "YRE 301, NAG 302, 1 ion, 25 waters" and out["textX"] == "1 ligand, 1 ion, 1 water"
    assert out["textB"] == "1 ion, 2 waters" and out["empty"] == ""
    assert out["left"] == ["ALA 4", "YRE 301"]                                   # (not on the polymer line: in the tail)


def test_exemplar_deletes_only_the_displayed_range():
    """Run Exemplar's range and delete handlers with interleaved ligands, water and ion in file order."""
    atoms = [("A:1:ALA", "C", 0, 0, 0, True), ("A:301:ATP", "C", 1, 0, 0, False),
             ("A:301:ATP", "O", 2, 0, 0, False), ("A:501:HOH", "O", 3, 0, 0, False),
             ("A:401:MG", "MG", 4, 0, 0, False), ("A:302:YRE", "N", 5, 0, 0, False),
             ("A:302:YRE", "C", 6, 0, 0, False)]
    with open(os.path.join(os.path.dirname(JS), "exemplar.js"), encoding="utf-8") as f:
        source = f.read()
    handlers = source[source.index("  const rangeTo ="):source.index("  let rangeSel =")]
    handlers += source[source.index("  const deleteSelection ="):source.index("  const deleteChain =")]
    got = run("""
      const c = {trace: () => D}, MG = () => G, chainTail = ch => G.chainTail(D)[ch];
      const chainOfR = k => D.residues.chain[k], chainList = () => [0, 1, 2, 3, 4];
      const seqChains = () => loaded ? [{chain: 'A', residues: [{ti: 0}]}] : [];
      let loaded = true;
      let rsel, rangeSel, selTarget, selKind, loop, run;
      const msg = () => {}, mode = 'build', ed = {deleteResidues: ids => ids};
      const setScope = kind => { selTarget = rangeSel; selKind = kind; };
    """ + handlers + """
      return [[1, 4], [4, 1], [0, 4], [3, 2], [0, 4, false]].map(([a, b, ready = true]) => {
        loaded = ready; rsel = a; rangeTo(b); return deleteSelection();
      });
    """, trace(atoms))
    assert got == [[1, 4], [1, 4], [0, 1, 4], [3, 2], [0, 1, 4]]


def test_segments_break_at_chain_and_gap():
    a = strand("A", 4) + strand("A", 3, start=20, x=50.0) + strand("B", 2, y=30.0)
    assert run("return G.segments(D).map(s => s.length);", trace(a)) == [4, 3, 2]


def test_secondary_ideal():
    """A helix reads as helix; two neighbouring strands as strands; a lone extended stretch stays coil."""
    a = helix("A") + strand("B", 8, y=-20.0) + strand("C", 8, y=-15.2) + strand("D", 8, y=40.0)
    ss = run("return Array.from(G.secondary(D));", trace(a))
    assert ss[:16] == [1] * 16
    assert sum(x == 2 for x in ss[16:24]) >= 6 and sum(x == 2 for x in ss[24:32]) >= 6
    assert ss[32:40] == [0] * 8


def test_ribbon_mesh():
    """Indices in range, unit normals, every residue present; detail falls with size."""
    r = run("""const ss = G.secondary(D), L = G.ribbonLod(100), m = G.ribbon(D, ss, L);
      let mx = 0, bad = 0; for (const i of m.idx) mx = Math.max(mx, i);
      for (let i = 0; i < m.nv; i++) if (Math.abs(Math.hypot(m.nrm[3 * i], m.nrm[3 * i + 1], m.nrm[3 * i + 2]) - 1) > 1e-3) bad++;
      return {nv: m.nv, ni: m.ni, mx, bad, res: [...new Set(Array.from(m.res))].length, pos3: m.pos.length / 3,
              big: G.ribbonLod(40000).ring, small: L.ring};""", trace(helix("A", 12)))
    assert r["mx"] == r["nv"] - 1 and r["pos3"] == r["nv"] and r["bad"] == 0 and r["ni"] % 3 == 0
    assert r["res"] == 12 and r["big"] < r["small"]


def test_ribbon_nucleic_tube_is_round():
    """A nucleic acid's segment: a tube of 0.7 A about the P atoms (every point at that distance: round)."""
    a = [(f"R:{i}:G", "P", 6.0 * i, 0, 0, True) for i in range(1, 5)]
    r = run("""const m = G.ribbon(D, G.secondary(D), {sub: 2, ring: 8});
      let d = 0, lo = 1e9; for (let i = 0; i < m.nv; i++) { const q = Math.hypot(m.pos[3 * i + 1], m.pos[3 * i + 2]); if (q > 1e-6) { d = Math.max(d, q); lo = Math.min(lo, q); } }
      return [lo, d];""", trace(a))
    assert r[0] == pytest.approx(0.7, abs=0.01) and r[1] == pytest.approx(0.7, abs=0.01)


def test_ribbon_cross_section():
    """The classic cartoon: a helix's band a stadium 2.3 x 0.44 A - flat faces (two neighbouring points of a ring share a
    normal across the band, at the half thickness) and round edges; a strand's arrow head has a flat back facing along the
    strand."""
    r = run("""const m = G.ribbon(D, G.secondary(D), {sub: 4, ring: 16}, {style: 'classic'}), M = 16;
      const P = i => [m.pos[3 * i], m.pos[3 * i + 1], m.pos[3 * i + 2]], N = i => [m.nrm[3 * i], m.nrm[3 * i + 1], m.nrm[3 * i + 2]];
      // the first ring of the helix's 6th residue
      const ring = 5 * (4 * M + 2); let flat = 0, width = 0;     // (each residue: 4 rings and a cut's two centres)
      for (let j = 0; j < M; j++) {
        const a = ring + j, b = ring + (j + 1) % M, na = N(a), nb = N(b);
        const d = Math.hypot(P(a)[0] - P(b)[0], P(a)[1] - P(b)[1], P(a)[2] - P(b)[2]);
        if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] > 0.9999 && d > 1.5) flat++;
        for (let k = 0; k < M; k++) width = Math.max(width, Math.hypot(...[0, 1, 2].map(c => P(a)[c] - P(ring + k)[c])));
      }
      return {flat, width};""", trace(helix("A", 12)))
    assert r["flat"] == 2 and r["width"] == pytest.approx(2.3, abs=0.05)


def test_shadow_directions():
    """The model lighting's 64 directions: unit, all different, spread over the sphere, and their first 16 (a moving view's)
    spread too (no hemisphere left without one; the nearest-neighbour angle well above zero); each light frame orthonormal
    with the direction as its third column."""
    r = run("""const D = G.shadowDirections(64), ang = (a, b) => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) * 180 / Math.PI;
      const nn = S => Math.min(...S.map((a, i) => Math.min(...S.filter((_, j) => j !== i).map(b => ang(a, b)))));
      const far = S => { let w = 0; for (let k = 0; k < 400; k++) { const z = 1 - 2 * (k + 0.5) / 400, rr = Math.sqrt(1 - z * z), t = k * 2.39996, p = [rr * Math.cos(t), rr * Math.sin(t), z];
        w = Math.max(w, Math.min(...S.map(a => ang(a, p)))); } return w; };
      let ortho = 0; for (const d of D) { const B = G.lightBasis(d), c = j => [B[3 * j], B[3 * j + 1], B[3 * j + 2]], dt = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        ortho = Math.max(ortho, Math.abs(dt(c(0), c(1))), Math.abs(dt(c(0), c(2))), Math.abs(dt(c(1), c(2))), Math.abs(dt(c(2), d) - 1), Math.abs(dt(c(0), c(0)) - 1)); }
      return {n: D.length, unit: Math.max(...D.map(d => Math.abs(Math.hypot(...d) - 1))), nn64: nn(D), nn16: nn(D.slice(0, 16)), far16: far(D.slice(0, 16)), far64: far(D), ortho};""")
    assert r["n"] == 64 and r["unit"] < 1e-9 and r["ortho"] < 1e-9
    assert r["nn64"] > 15 and r["nn16"] > 30           # (64 even points: ~25 deg apart; 16: ~50)
    assert r["far64"] < 20 and r["far16"] < 40          # no point of the sphere farther than this from a direction


def test_cartoon_shapes():
    """The cartoon's shape (modelgeom CARTOON_MODERN, CARTOON: classic), in both styles: the default (none, {}, the
    style's defaults themselves) the same ribbon; a nucleic tube's diameter as given; a tube helix is a cylinder of the given diameter about the helix's axis (its middle within
    0.15 A); per-residue styles touch only their residues; a rect cross-section and no arrows keep unit normals."""
    for look in ("modern", "classic"):
        _cartoon_shapes(look)


def _cartoon_shapes(look):
    r = run("""const ss = G.secondary(D), L = {sub: 4, ring: 8}, S = s => Object.assign({}, s, D.look === 'classic' ? {style: 'classic'} : {});
      const a = G.ribbon(D, ss, L, D.look === 'classic' ? {style: 'classic'} : null), b = G.ribbon(D, ss, L, S({})), c = G.ribbon(D, ss, L, D.look === 'classic' ? Object.assign({style: 'classic'}, G.CARTOON) : G.CARTOON_MODERN);
      const same = (x, y) => ['pos', 'nrm', 'res', 'idx'].every(k => x[k].length === y[k].length && x[k].every((v, i) => v === y[k][i]));
      const t = G.ribbon(D, ss, L, S({helix: 'tube', tube: 4.4}));
      const ds = []; for (let i = 0; i < t.nv; i++) { const z = t.pos[3 * i + 2]; const h = Math.hypot(t.pos[3 * i], t.pos[3 * i + 1]); if (z > 6 && z < 16 && h > 0.5) ds.push(h); }   // (not the caps' centres on the axis)
      const of = new Uint8Array(16); for (let r = 10; r < 16; r++) of[r] = 1;
      const p = G.ribbon(D, ss, L, {styles: [S({}), S({width: 5})], of});
      let moved = 0, kept = 0; for (let i = 0; i < a.nv; i++) { const d = Math.abs(a.pos[3 * i] - p.pos[3 * i]) + Math.abs(a.pos[3 * i + 1] - p.pos[3 * i + 1]);
        if (a.res[i] <= 7 && d > 1e-6) moved++; if (a.res[i] >= 11 && d > 1e-6) kept++; }
      const q = G.ribbon(D, ss, L, S({xsection: 'rect', arrows: false})); let bad = 0;
      for (let i = 0; i < q.nv; i++) if (Math.abs(Math.hypot(q.nrm[3 * i], q.nrm[3 * i + 1], q.nrm[3 * i + 2]) - 1) > 1e-3) bad++;
      return {same: same(a, b) && same(a, c), helix: Array.from(ss).filter(x => x === 1).length, dmin: Math.min(...ds), dmax: Math.max(...ds), n: ds.length,
              moved, changed: kept, rectBad: bad, rectTri: q.ni / 3};""", dict(trace(helix("A", 16)), look=look))
    assert r["same"] and r["helix"] >= 12 and r["n"] > 50
    assert 2.2 - 0.15 < r["dmin"] and r["dmax"] < 2.2 + 0.15, r                 # (a cylinder of 4.4 A about the z axis)
    assert r["moved"] == 0 and r["changed"] > 0 and r["rectBad"] == 0 and r["rectTri"] > 0
    na = [(f"R:{i}:G", "P", 6.0 * i, 0, 0, True) for i in range(1, 5)]
    d = run("""const m = G.ribbon(D, G.secondary(D), {sub: 2, ring: 8}, {nucleic: 3, style: D.look});
      let d = 0; for (let i = 0; i < m.nv; i++) d = Math.max(d, Math.hypot(m.pos[3 * i + 1], m.pos[3 * i + 2])); return d;""", dict(trace(na), look=look))
    assert d == pytest.approx(1.5, abs=0.01)


def test_sticks_and_bonds():
    """Bonds of the mask as capsules, lone atoms as spheres by kind; bonds by distance as the trace's when it has none."""
    a = [("A:1:ALA", "C", 0, 0, 0, True), ("A:1:ALA", "C", 1.5, 0, 0, False), ("A:1:ALA", "O", 2.7, 0, 0, False),
         ("W:2:HOH", "O", 20, 0, 0, False), ("I:3:MG", "MG", 30, 0, 0, False)]
    r = run("""const k = G.kinds(D), s = G.sticks(D, new Uint8Array(D.n_atoms).fill(1), k);
      const half = new Uint8Array(D.n_atoms); half[0] = half[1] = 1;
      const h = G.sticks(D, half, k);
      return {n: s.n, nb: s.nb, r: Array.from(s.geo).filter((_, i) => i % 9 === 6).map(x => +x.toFixed(2)), hn: h.n, hnb: h.nb,
              bonds: G.bondsNear(D, [0, 1, 2, 3, 4])};""", trace(a))
    assert r["bonds"] == [0, 1, 1, 2]
    assert r["nb"] == 2 and r["n"] == 4 and r["r"] == [0.17, 0.17, 0.3, 0.75]
    assert r["hnb"] == 1 and r["hn"] == 1


def test_near_residues():
    a = strand("A", 10) + [("B:1:ALA", "C", 3.3 * 4, 3.0, 0, True), ("B:2:ALA", "C", 3.3 * 4, 30.0, 0, True)]
    r = run("return Array.from(G.nearResidues(D, 4, 4, 1));", trace(a))
    assert r[10] == 1 and r[11] == 0
    assert r[3] == 1 and r[5] == 1            # one along the chain, and within 4 A
    assert r[0] == 0 and r[9] == 0



def test_near_point():
    """The active area about the view's centre: the residues with an atom within the radius of the point (A, any apix)."""
    a = strand("A", 10) + [("B:1:ALA", "C", 3.3 * 4, 3.0, 0, True), ("B:2:ALA", "C", 3.3 * 4, 30.0, 0, True)]
    for apix in (1.0, 2.0):
        p = [3.3 * 4 / apix, 3.0 / apix, 0.0]
        near = run(f"return [1, 3.6].map(r => Array.from(G.nearPoint(D, {p}, r)).flatMap((v, i) => v ? [i] : []));", trace(a, apix))
        assert near == [[10], [4, 10]]

def test_zone_weights():
    """255 within the radius, 0 beyond the edge, only over the part of the grid it needs."""
    head = dict(shape=[40, 40, 40], crop_start=[10, 10, 10], crop_size=[40, 40, 40], apix_file=1.0)
    a = [("A:1:ALA", "C", 30, 30, 30, True)]             # voxel 30 of the file: shown voxel 20
    r = run("""const z = G.zoneWeights(D.t, new Uint8Array(1).fill(1), 3, D.h, 1), [nz, ny, nx] = z.size;
      const at = (k, j, i) => z.w[((k - z.start[0]) * ny + (j - z.start[1])) * nx + (i - z.start[2])];
      return {start: z.start, size: z.size, c: at(20, 20, 20), r3: at(20, 20, 23), out: at(20, 20, z.start[2] + nx - 1)};""", dict(t=trace(a), h=head))
    assert r["c"] == 255 and r["r3"] == 255 and r["out"] < 40
    assert r["size"][0] < 15 and r["start"][0] > 10


def test_bad_residues_and_find():
    """badResidues: the report's per-residue outliers by modelgeom.py residue_problems' rules, worst Q first, no waters;
    Ramachandran allowed and cis-Pro as their minor kinds."""
    R = dict(key=["A:1:ALA", "A:2:GLY", "A:3:HOH", "A:4:SER", "A:5:THR", "A:6:PRO"], name=["ALA", "GLY", "HOH", "SER", "THR", "PRO"],
             q=[0.2, 0.8, 0.1, 0.75, 0.7, 0.7], rama=[2, 0, 1, 2, 1, 2], clashes=[0, 0, 0, 2, 0, 0], bond_z=[0, 0, 0, 0, 5, 0],
             cis=[0, 0, 0, 0, 1, 0], missing=[0, 0, 0, 0, 0, 0])
    b = run("return G.badResidues(D, 0.8);", R)
    assert [x["key"] for x in b] == ["A:1:ALA", "A:5:THR", "A:4:SER", "A:2:GLY"]       # worst Q first, no waters
    k = {x["key"]: x["kinds"] for x in b}
    assert k["A:1:ALA"] == ["q"] and k["A:2:GLY"] == ["rama"] and k["A:4:SER"] == ["clash"]
    assert k["A:5:THR"] == ["ramaa", "cispro", "bond"]     # the cis before a proline: the minor kind cis-Pro
    f = run("return ['735', 'B 735', 'B:735', 'C 1', 'x'].map(t => G.findResidue(D, 'A', t));", ["A:735:HIS", "B:735:HIS"])
    assert f == [0, 1, 1, -1, -1]


def test_fixes_for_problems():
    """The Edit tab's fix to try first (key s) for each kind of problem, with its reason; fixed items do not count; an older
    list's kinds (geometry; cis for a twisted peptide) read as the new ones."""
    it = lambda kind, text="", status="open": dict(kind=kind, text=text, status=status)   # noqa: E731
    cases = {"rot": [it("rotamer")], "rama": [it("rama")], "clash": [it("clash")], "q": [it("q")], "cis": [it("cis", "cis peptide (ω 5°)")],
             "twist": [it("twisted", "twisted peptide (ω 120°)")], "oldtwist": [it("cis", "twisted peptide (ω 120°)")],
             "bond": [it("bond")], "geom": [it("geometry")], "miss": [it("missing"), it("rotamer")], "cablam": [it("cablam")],
             "cbeta": [it("cbeta", "Cβ 0.40 Å off")], "hand": [it("cbeta", "Cβ 1.20 Å off (the Cα hand inverted?)")],
             "ramaa": [it("ramaa")], "cispro": [it("cispro")], "cageom": [it("cageom")],
             "rotclash": [it("clash"), it("rotamer")], "ramaq": [it("q"), it("rama")], "fixed": [it("rotamer", status="fixed")],
             "newclash": [it("rotamer", status="fixed"), it("clash", status="new")]}
    out = run("const o = {}; for (const [k, v] of Object.entries(D)) o[k] = G.fixesFor(v).map(f => f.op); return o;", cases)
    first = {k: (v[0] if v else None) for k, v in out.items()}
    assert first == dict(rot="fit", rama="rebuild", clash="refine", q="refine", cis="cis", twist="refine", oldtwist="refine", bond="refine",
                         geom="refine", miss="fill", cablam="flipb", cbeta="refine", hand="refine", ramaa="rebuild", cispro="cis", cageom="rebuild",
                         rotclash="fit", ramaq="rebuild", fixed=None, newclash="refine")
    assert out["rama"] == ["rebuild", "flipb", "flip", "rub", "refine"]   # measured (problem_fix_eval.py): rebuild, then the flips
    assert out["cablam"][:4] == ["flipb", "flip", "rebuild", "rub"]      # measured: the peptide before first, rebuild what they leave
    assert out["ramaa"][:3] == ["rebuild", "rub", "flip"]
    assert "tug" in out["q"] and "fit" in out["clash"] and "reg" in out["geom"] and "fit" in out["cbeta"]
    assert all(len(v) == len(set(v)) and (not v or "refine" in v) for v in out.values())
    labels = run("return G.fixesFor([{kind: 'rotamer', status: 'open'}]).map(f => [f.label, f.key, !!f.reason]);")
    assert labels[0] == ["Auto-fit rotamer", "j", True]


def test_next_problem():
    """n / p: on the list the next / previous one round; off it, the first after (or before) the chosen residue."""
    order = [3, 10, 25, 40]
    calls = [(3, -1, 1), (40, -1, 1), (3, -1, -1), (-1, 12, 1), (-1, 12, -1), (-1, 50, 1), (-1, 50, -1), (-1, 1, -1), (-1, -1, 1), (10, 3, 1)]
    got = run("return D.calls.map(([a, c, d]) => G.nextProblem(D.order, a, c, d));", dict(order=order, calls=calls))
    assert got == [10, 3, 40, 25, 10, 3, 40, 40, 3, 25]
    assert run("return G.nextProblem([], 1, 1, 1);") == -1



def test_water_sites_after_an_add():
    """Find waters' list: the sliders' filter, then a site added - it and the candidate it clashes with leave the list; the
    added water is no H-bond partner: a site with no protein N / O near it (a second shell around the water) stays out,
    and Partners >= 2 passes no site that had one partner."""
    def site(x, h, dp, pd, carbon=3.5):
        return dict(point=[x, 0.0, 0.0], height=h, d_polar=dp, d_any=dp, d_carbon=carbon, partner="A 1 SER OG",
                    partners=["A 1 SER OG"] * len(pd), partner_d=pd)
    S = [site(0.0, 3.0, 2.8, [2.8]), site(1.5, 2.5, 2.9, [2.9]), site(3.0, 2.0, 3.3, [3.3]), site(10.0, 0.8, 2.8, [2.8]),
         site(6.0, 1.5, 2.6, [2.6, 3.6]), site(-3.0, 2.2, 4.6, [])]               # (-3: 3 A from the water at 0 alone)
    F = dict(sigma=1.0, dmin=2.4, dmax=3.4, hb=1, carbon=3.0, spacing=2.5)
    got = run("""const X = s => s.map(x => [x.point[0], x.hbonds, x.partner]);
        const left = D.S.filter(s => s.point[0] !== 0), P = [[0, 0, 0]], F2 = Object.assign({}, D.F, {hb: 2});
        return [X(G.waterSites(D.S, D.F)), X(G.waterSites(left, D.F, P)), X(G.waterSites(D.S, F2)), X(G.waterSites(left, F2, P))];""",
              dict(S=S, F=F))
    assert got[0] == [[0, 1, "A 1 SER OG"], [3, 1, "A 1 SER OG"], [6, 1, "A 1 SER OG"]]    # 1.5 crowded, 10 too low
    assert got[1] == [[3, 1, "A 1 SER OG"], [6, 1, "A 1 SER OG"]]                         # 1.5 clashes, -3 no second shell
    assert got[2] == [] and got[3] == []
    near = dict(S[2], d_water=2.45)                                                        # a model water 2.45 A away
    assert run("return [G.waterSites([D.s], D.F).length, G.waterSites([Object.assign({}, D.s, {d_water: 2.6})], D.F).length];",
               dict(s=near, F=F)) == [0, 1]

def test_water_breaks_names_each_rule():
    """Check placed waters: a water is listed when it breaks any slider rule, each rule with its numbers; of two waters
    nearer than the spacing only the one on less density breaks it; moving a slider changes the list (no new numbers)."""
    def w(key, h, dp, pd, carbon=3.5, near=()):
        return dict(key=key, height=h, d_polar=dp, d_any=min(dp, carbon), d_carbon=carbon, partner="A 1 SER OG",
                    partners=["A 1 SER OG"] * len(pd), partner_d=pd, near_w=[list(q) for q in near])
    W = [w("A:901:HOH", 3.0, 2.8, [2.8], near=[(1, 2.0)]), w("A:902:HOH", 2.0, 2.9, [2.9, 3.2], near=[(0, 2.0)]),
         w("A:903:HOH", 0.6, 2.1, [2.1], carbon=2.7), w("A:904:HOH", 4.0, 3.9, [3.9])]
    F = dict(sigma=1.0, dmin=2.4, dmax=3.4, hb=1, carbon=3.0, spacing=2.5)
    got = run("""const X = b => b.map(x => [x.key, x.breaks.map(r => r.rule), x.breaks.map(r => r.text)]);
        return [X(G.waterBreaks(D.W, D.F)), X(G.waterBreaks(D.W, Object.assign({}, D.F, {spacing: 2.0, hb: 2, sigma: 2.5})))];""",
              dict(W=W, F=F))
    assert [[k, r] for k, r, _ in got[0]] == [["A:902:HOH", ["spacing"]], ["A:903:HOH", ["sigma", "dmin", "carbon", "hb"]],
                                            ["A:904:HOH", ["dmax", "hb"]]]
    assert got[0][0][2] == ["2.00 Å from water A 901 HOH (more density) < 2.50 Å"]
    assert got[0][1][2][:3] == ["density 0.6 σ < 1.0 σ", "N / O 2.10 Å < 2.40 Å (A 1 SER OG)", "C 2.70 Å < 3.00 Å"]
    assert [[k, r] for k, r, _ in got[1]] == [["A:901:HOH", ["hb"]], ["A:902:HOH", ["sigma"]],
                                            ["A:903:HOH", ["sigma", "dmin", "carbon", "hb"]], ["A:904:HOH", ["dmax", "hb"]]]


def test_score_colours():
    t = trace([("A:1:ALA", "C", 0, 0, 0, True), ("A:2:ALA", "C", 3.8, 0, 0, True), ("A:3:ALA", "C", 7.6, 0, 0, True)])
    t["residues"]["q"] = [0.1, 0.8, None]
    t["residues"]["b"] = [10, 200, 20]
    r = run("""return {q: Array.from(G.residueColors(D, 'q', null, G.rangeOf(D.residues, 'q'))), c: Array.from(G.residueColors(D, 'chain')),
              b: G.rangeOf(D.residues, 'b')};""", t)
    assert r["q"][:3] == [208, 59, 59] and r["q"][3:6] == [57, 135, 229] and r["q"][6:] == [138, 143, 153]
    assert r["c"][:3] == r["c"][3:6]
    assert r["b"][0] > r["b"][1]               # high B at the red end


# ------------------------------------------------------------------------------- the model on its own map
CHIRAL = np.array([[0.0, 0.0, 0.0], [14.0, 0.0, 0.0], [0.0, 22.0, 0.0], [0.0, 0.0, 32.0]])   # distances differ: one hand only


def _model(centre):
    xyz = CHIRAL - CHIRAL.mean(0) + np.asarray(centre, float)
    n = len(xyz)
    st = lambda v: np.array(v)
    return mv.Model(xyz=xyz, element=st(["S"] * n), b=np.full(n, 20.0, np.float32), occ=np.ones(n, np.float32), name=st(["SG"] * n),
                    resname=st(["CYS"] * n), chain=st(["A"] * n), resseq=st([str(i + 1) for i in range(n)]), het=np.zeros(n, bool))


@pytest.mark.parametrize("name, box, apix, origin, size", [
    ("plain", 80, 1.0, (0.0, 0.0, 0.0), 256),
    ("origin", 80, 1.0, (-137.0, 55.5, 310.25), 256),      # a map cut out of a larger box: the model's coordinates keep it
    ("crop", 200, 1.0, (0.0, 0.0, 0.0), 256),              # particle small in the box: the shown cube is a crop
    ("pixel", 90, 0.85, (12.0, -8.0, 4.0), 256),
    ("binned", 160, 0.8, (0.0, 0.0, 0.0), 64),             # the cube downsampled to 64
])
def test_model_on_its_map(tmp_path, name, box, apix, origin, size):
    """The density's peak in the shown cube, turned into the box's units as the shaders read the texture, against the atom
    through voxToBox: within one shown voxel, and the same hand (signed volume of the fragment)."""
    c = np.asarray(origin) + box * apix / 2 + np.array([3.0, -2.0, 5.0])
    m = _model(c)
    v, ap, org = molmap.model_to_map(m, 4.0, apix=apix, box=box, origin_a=np.asarray(origin), filter="gaussian", dev="cpu")
    mrc = str(tmp_path / "m.mrc")
    write_mrc(mrc, v, ap)
    pay = gallery.volume_payload(mrc, size=size, dust=False)
    n = struct.unpack("<I", pay[:4])[0]
    head = json.loads(pay[4:4 + n])
    data = np.frombuffer(pay, np.uint8, offset=4 + n, count=int(np.prod(head["shape"]))).reshape(head["shape"])
    tr = str(tmp_path / "t.json")
    mv.write_trace(tr, m, ap, org, "m.mrc")
    t = json.load(open(tr, encoding="utf-8"))
    box_xyz = np.array(run("""const {s, o} = G.voxToBox(D.h), X = D.t.xyz;
      return Array.from({length: D.t.n_atoms}, (_, i) => [0, 1, 2].map(k => X[3 * i + k] * s[k] + o[k]));""", dict(h=head, t=t)))
    sh = np.array(head["shape"])                # z, y, x
    ext = np.array([sh[2], sh[1], sh[0]]) / sh.max()
    voxel = ext[0] / sh[2]
    peaks = []
    for p in box_xyz:                           # the highest voxel within 6 A of the atom, its weighted centre
        ijk = np.round((p / ext + 0.5) * np.array([sh[2], sh[1], sh[0]]) - 0.5).astype(int)
        r = max(2, int(round(6.0 / (head["apix"]))))
        lo, hi = np.maximum(ijk - r, 0), np.minimum(ijk + r + 1, [sh[2], sh[1], sh[0]])
        sub = data[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]].astype(float)
        sub = np.maximum(sub - 0.5 * sub.max(), 0)
        zz, yy, xx = np.indices(sub.shape)
        w = sub.sum()
        q = np.array([(xx * sub).sum() / w + lo[0], (yy * sub).sum() / w + lo[1], (zz * sub).sum() / w + lo[2]])
        peaks.append(((q + 0.5) / np.array([sh[2], sh[1], sh[0]]) - 0.5) * ext)
    peaks = np.array(peaks)
    err = np.linalg.norm(peaks - box_xyz, axis=1) / voxel
    assert err.max() < 1.0, f"{name}: {err} shown voxels"
    vol = lambda P: np.linalg.det(P[1:] - P[0])
    assert np.sign(vol(peaks)) == np.sign(vol(CHIRAL))


def test_fog_reaches_the_background():
    """The depth cue (fogRange / fogAt, the shaders' fogOf): a residue in focus keeps its colour up to from_a behind the
    centre, the fade rises smoothly and is the background colour itself (1.0) at its end and beyond, at the Fog slider's
    full strength; the whole model fades from the centre over 1.5 x its radius; Fog 0 is none."""
    out = run("""const ka = 0.01, f = G.fogRange({fog: 1, focused: true, dist: 2, ka, from_a: 3, len_a: 16, radius: 0.4});
      const at = a => G.fogAt(f, 2 + a * ka);
      const w = G.fogRange({fog: 1, focused: false, dist: 2, ka, radius: 0.4});
      return {f, front: at(-5), centre: at(0), sharp: at(3), mid: at(11), end: at(19), beyond: at(40), slope0: at(3.5) - at(3),
              w, wback: G.fogAt(w, 2.4), none: G.fogRange({fog: 0, focused: true, dist: 2, ka}), half: G.fogAt(G.fogRange({fog: 0.5, focused: true, dist: 2, ka, from_a: 3, len_a: 16}), 2 + 30 * ka)};""")
    assert out["front"] == 0 and out["centre"] == 0 and out["sharp"] == 0
    assert out["mid"] == pytest.approx(0.5, abs=1e-9)          # half way through the fade: half the background
    assert out["end"] == pytest.approx(1.0) and out["beyond"] == pytest.approx(1.0)
    assert 0 < out["slope0"] < 0.01                             # no visible edge where it starts
    assert out["w"][0] == 2 and out["w"][1] == pytest.approx(2.6) and 0.5 < out["wback"] < 1
    assert out["none"] == [0, 0, 0] and out["half"] == pytest.approx(0.5)


def backbone(n=10, chain="A"):
    """An ideal helix of n residues with N, CA, C, O and their bonds (peptide bonds C(i) - N(i + 1)), in A = voxels."""
    ca = [(2.3 * math.cos(math.radians(100 * i)), 2.3 * math.sin(math.radians(100 * i)), 1.5 * i) for i in range(n)]
    atoms, bonds = [], []
    for i in range(n):
        k, p = f"{chain}:{i + 1}:ALA", np.asarray(ca[i])
        prv = np.asarray(ca[i - 1]) if i else p - (np.asarray(ca[1]) - p)
        nxt = np.asarray(ca[i + 1]) if i + 1 < n else p + (p - np.asarray(ca[i - 1]))
        nN, cC = p + 0.38 * (prv - p), p + 0.4 * (nxt - p)
        base = len(atoms)
        atoms += [(k, "N", *nN, False), (k, "C", *p, True), (k, "C", *cC, False), (k, "O", *(cC + [0, 0, 1.2]), False)]
        bonds += [base, base + 1, base + 1, base + 2, base + 2, base + 3]
        if i:
            bonds += [base - 2, base]                # C(i - 1) - N(i)
    t = trace(atoms)
    t["bonds"] = bonds
    return t


def test_ribbon_cut_at_rings():
    """Each triangle belongs to the residue of its last vertex (WebGL's flat varying) and holds only that residue's
    vertices or the ring where the next one starts; a cut between residues r and r + 1 is one ring at the spline there,
    with a cap centre for either side at the ring's centre."""
    out = run("""const ss = G.secondary(D), res = [];
      for (const [L, sh] of [[{sub: 6, ring: 8}, null], [{sub: 3, ring: 6}, null], [{sub: 2, ring: 4}, null], [{sub: 3, ring: 8}, {colors: 'blend'}],
                             [{sub: 6, ring: 8}, {style: 'classic'}], [{sub: 3, ring: 6}, {style: 'classic'}], [{sub: 2, ring: 4}, {style: 'classic'}]]) {
        const m = G.ribbon(D, ss, L, sh), onCut = new Map();
        for (let k = 0; k < m.cuts.length; k += 6) for (let j = 0; j < m.cuts[k + 5]; j++) onCut.set(m.cuts[k] + j, m.cuts[k + 3]);
        let bad = 0, centre = 0;
        for (let t = 0; t < m.ni; t += 3) {
          const r = m.res[m.idx[t + 2]];
          for (let j = 0; j < 3; j++) { const v = m.idx[t + j]; if (m.res[v] !== r && onCut.get(v) !== r) bad++; }
        }
        for (let k = 0; k < m.cuts.length; k += 6) {
          const v = m.cuts[k], c = [0, 0, 0], M = m.cuts[k + 5];
          for (let j = 0; j < M; j++) for (let q = 0; q < 3; q++) c[q] += m.pos[3 * (v + j) + q] / M;
          for (const cc of [m.cuts[k + 1], m.cuts[k + 2]]) centre = Math.max(centre, Math.hypot(...c.map((x, q) => x - m.pos[3 * cc + q])));
          if (m.res[m.cuts[k + 1]] !== m.cuts[k + 3] || m.res[m.cuts[k + 2]] !== m.cuts[k + 4] || m.cuts[k + 4] !== m.cuts[k + 3] + 1) bad++;
        }
        res.push({bad, centre, cuts: m.cuts.length / 6, M: m.ring});
      }
      return res;""", trace(helix("A", 12)))
    for r in out:
        assert r["bad"] == 0 and r["cuts"] == 11 and r["centre"] < 1e-4, r


def test_ribbon_caps_and_bridges():
    """Residue 5 of 10 in sticks: the ribbon is capped on both sides of it (one fan of triangles each, ending on the
    shown side's centre vertex) and bridged into its sticks from N (to residue 4's side) and C (to residue 6's side)."""
    t = backbone(10)
    out = run("""const m = G.ribbon(D, G.secondary(D), {sub: 6, ring: 8}), shown = new Uint8Array(10).fill(1), stick = new Uint8Array(10);
      shown[4] = 0; stick[4] = 1;
      const caps = G.ribbonCaps(m, shown), B = G.bridges(D, m, shown, stick), X = D.xyz;
      const lasts = []; for (let t = 0; t < caps.length; t += 3) lasts.push(m.res[caps[t + 2]]);
      const br = []; for (let k = 0; k < B.length; k += 3) { const a = B[k], v = B[k + 1];
        br.push({atom: a, el: D.element[a], res: D.res[a], ribbon: B[k + 2], d: Math.hypot(X[3 * a] - m.pos[3 * v], X[3 * a + 1] - m.pos[3 * v + 1], X[3 * a + 2] - m.pos[3 * v + 2])}); }
      const none = G.ribbonCaps(m, new Uint8Array(10).fill(1)).length, nob = G.bridges(D, m, new Uint8Array(10).fill(1), new Uint8Array(10)).length;
      return {ncaps: caps.length / 3, lasts: [...new Set(lasts)].sort(), br, none, nob};""", t)
    assert out["ncaps"] == 16 and out["lasts"] == [3, 5] and out["none"] == 0 and out["nob"] == 0
    br = sorted(out["br"], key=lambda b: b["ribbon"])
    assert [(b["res"], b["ribbon"]) for b in br] == [(4, 3), (4, 5)]
    assert br[0]["atom"] == 4 * 4 + 0 and br[1]["atom"] == 4 * 4 + 2     # N of residue 5 to residue 4's cut, C to residue 6's
    assert all(b["d"] < 1.6 for b in br), br


def test_sticks_focus_and_context():
    """A bond between a focus atom and a context atom: two capsules meeting at its middle, each half at its own side's
    radius and residue; a lone context atom's sphere scaled; lone 0: no sphere."""
    a = [("A:1:ALA", "C", 0, 0, 0, True), ("A:2:ALA", "C", 1.5, 0, 0, False), ("W:3:HOH", "O", 20, 0, 0, False), ("W:4:HOH", "O", 30, 0, 0, False)]
    t = trace(a)
    t["bonds"] = [0, 1]
    out = run("""const k = G.kinds(D), all = new Uint8Array(4).fill(1), side = Uint8Array.from([0, 1, 1, 0]);
      const s = G.sticks(D, all, k, {side, sideR: [0.17, 0.1], soloK: [1, 0.5]});
      const l = G.sticks(D, all, k, {side, sideR: [0.17, 0.1], soloK: [1, 0.5], lone: Uint8Array.from([1, 1, 0, 1])});
      const g = Array.from(s.geo).map(x => +x.toFixed(3));
      return {n: s.n, nb: s.nb, part: Array.from(s.part), g: [0, 1, 2, 3].map(i => g.slice(9 * i, 9 * i + 9)), ln: l.n};""", t)
    assert out["n"] == 4 and out["nb"] == 2 and out["part"] == [1, 2, 0, 0] and out["ln"] == 3
    h0, h1, w0, w1 = out["g"]
    assert h0[:6] == [0, 0, 0, 0.75, 0, 0] and h0[6:] == [0.17, 0, 0]
    assert h1[:6] == [0.75, 0, 0, 1.5, 0, 0] and h1[6:] == [0.1, 1, 1]
    assert w0[6] == 0.15 and w1[6] == 0.3                 # the context water at half its radius, the focus one as before


def test_context_styles():
    """Faint: greyed, thinner, fading from the centre to where the focus's fog ends; off: not drawn; normal: as the focus."""
    out = run("""const o = {fog: 1, focused: true, dist: 2, ka: 0.01, from_a: 3, len_a: 16, radius: 0.4};
      return {faint: G.contextOf('faint'), off: G.contextOf('off'), normal: G.contextOf('normal'), bad: G.contextOf('x'),
              f: G.contextFog(o, G.contextOf('faint')), focus: G.fogRange(o), nofog: G.contextFog(Object.assign({}, o, {fog: 0}), G.contextOf('faint')),
              n: G.contextFog(o, G.contextOf('normal'))};""")
    assert out["off"]["show"] is False and out["normal"]["desat"] == 0 and out["normal"]["scale"] == 1
    assert out["faint"]["show"] and 0 < out["faint"]["scale"] < 1 and out["faint"]["desat"] > 0.5 and out["bad"] == out["faint"]
    assert out["f"][0] == 2 and out["f"][1] == pytest.approx(out["focus"][1]) and out["f"][2] == 1
    assert out["nofog"][0] == 2 and out["nofog"][2] == out["faint"]["depth"] and out["n"] == [0, 0, 0]


def test_trace_bvh_matches_every_primitive():
    """The ray tracer's model (traceScene: capsules, spheres and ribbon triangles in one BVH): the nearest hit along random
    rays through the BVH equals the nearest over every primitive, the tree visits few of them, every leaf is within its
    parents' boxes, and the colours / normals come back out of the packed texture data."""
    out = run(r"""
      let s = 7; const R = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
      const nc = 3000, nt = 3000, caps = new Float32Array(7 * nc), capCol = new Uint32Array(2 * nc);
      const tris = new Float32Array(9 * nt), triNrm = new Float32Array(9 * nt), triCol = new Uint32Array(3 * nt);
      for (let k = 0; k < nc; k++) {
        const a = [R() - .5, R() - .5, R() - .5], sphere = k % 5 === 0;
        caps.set([...a, ...a.map(x => sphere ? x : x + (R() - .5) * 0.03), 0.002 + 0.004 * R()], 7 * k);
        capCol[2 * k] = 0x102030 + k; capCol[2 * k + 1] = 0xa0b0c0;
      }
      for (let k = 0; k < nt; k++) {
        const a = [R() - .5, R() - .5, R() - .5];
        for (let i = 0; i < 9; i++) tris[9 * k + i] = a[i % 3] + (R() - .5) * 0.02;
        for (let v = 0; v < 3; v++) triNrm.set([0, 0.6, 0.8], 9 * k + 3 * v);
        triCol.set([0xff0000, 0x00ff00, 0x0000ff], 3 * k);
      }
      const S = G.traceScene({caps, capCol, tris, triNrm, triCol});
      let bad = 0, hits = 0, tests = 0;
      for (let r = 0; r < 400; r++) {
        const o = [(R() - .5) * 3, (R() - .5) * 3, 2], tg = [(R() - .5) * .9, (R() - .5) * .9, (R() - .5) * .9];
        let d = tg.map((x, i) => x - o[i]); const L = Math.hypot(...d); d = d.map(x => x / L);
        const h = G.traceRay(S, o, d); tests += h.tests;
        let best = 1e9;
        for (let k = 0; k < nc; k++) { const g = 7 * k, t = G.rayCapsule(o, d, [...caps.slice(g, g + 3)], [...caps.slice(g + 3, g + 6)], caps[g + 6]); if (t > 1e-7 && t < best) best = t; }
        for (let k = 0; k < nt; k++) { const g = 9 * k, t = G.rayTriangle(o, d, [...tris.slice(g, g + 3)], [...tris.slice(g + 3, g + 6)], [...tris.slice(g + 6, g + 9)]); if (t > 1e-7 && t < best) best = t; }
        const bt = best < 1e9 ? best : -1; if (bt > 0) hits++;
        if (Math.abs(bt - h.t) > 1e-6) bad++;
      }
      // every node's box holds its children's (depth-first: the first child is the next node)
      const N = S.nodes; let nest = 0;
      const inside = (i, j) => [0, 1, 2].every(c => N[8 * j + c] >= N[8 * i + c] - 1e-7 && N[8 * j + 4 + c] <= N[8 * i + 4 + c] + 1e-7);
      for (let i = 0; i < S.m; i++) if (N[8 * i + 7] === 0 && !(inside(i, i + 1) && inside(i, N[8 * i + 3]))) nest++;
      // the packed data: colours exact, normals within 12 bits
      let col = 0, nrm = 0;
      for (let j = 0; j < S.n; j++) {
        const P = S.prims, o16 = 16 * j;
        if (P[o16 + 3] > 0) { if (P[o16 + 8] !== 0xa0b0c0) col++; }
        else {
          if (-P[o16 + 3] - 1 !== 0xff0000 || P[o16 + 7] !== 0x00ff00 || P[o16 + 11] !== 0x0000ff) col++;
          const n = G.octDecode(P[o16 + 12]); nrm = Math.max(nrm, Math.hypot(n[0], n[1] - 0.6, n[2] - 0.8));
        }
      }
      const empty = G.traceScene({}), e = G.traceRay(empty, [0, 0, 2], [0, 0, -1]);
      // a finish code per primitive (the Studio's per-object roughness) in its 16th float, wherever the BVH put it
      const capMat = Float32Array.from({length: nc}, (_, k) => k % 3 ? 1 + k : 0), triMat = new Float32Array(nt).fill(77);
      const SM = G.traceScene({caps, capCol, tris, triNrm, triCol, capMat, triMat});
      let mat = 0;
      for (let j = 0; j < SM.n; j++) {
        const P = SM.prims, o16 = 16 * j;
        if (P[o16 + 3] > 0) { const k = P[o16 + 7] - 0x102030; if (P[o16 + 15] !== capMat[k]) mat++; }
        else if (P[o16 + 15] !== 77) mat++;
      }
      return {n: S.n, bad, hits, tests_per_ray: tests / 400, depth: S.depth, nest, col, nrm, rowsN: S.rowsN, nodes_len: S.nodes.length,
              empty: [empty.n, e.prim], mat, plain15: Array.from(S.prims.filter((_, i) => i % 16 === 15)).some(v => v !== 0)};
    """)
    assert out["n"] == 6000
    assert out["bad"] == 0 and out["hits"] > 40, out
    assert out["tests_per_ray"] < 200, out            # (a brute force: 6000)
    assert out["depth"] < 40 and out["nest"] == 0, out
    assert out["col"] == 0 and out["nrm"] < 2e-3, out
    assert out["nodes_len"] == 4 * 4096 * out["rowsN"]
    assert out["empty"] == [0, -1]
    assert out["mat"] == 0 and out["plain15"] is False          # (no finish given: the slot stays 0, the view's own)


def test_oct_normals_round_trip():
    out = run(r"""
      let worst = 0;
      for (let i = 0; i < 2000; i++) {
        const t = Math.acos(1 - 2 * (i + 0.5) / 2000), p = i * 2.399963;
        const v = [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)], d = G.octDecode(G.octNormal(...v));
        worst = Math.max(worst, Math.hypot(d[0] - v[0], d[1] - v[1], d[2] - v[2]));
      }
      return {worst, max: G.octNormal(0, 0, -1) < 4096 * 4096};
    """)
    assert out["worst"] < 2e-3 and out["max"], out


def test_live_frame_coordinates_decoded_and_checked():
    """frameXyz (modeledit.js's live poll): the f32 frame (base64 of little-endian float32, modelzone.Live.frame) and the
    list give the same coordinates; a wrong count or a non-finite value gives null (never drawn)."""
    import base64
    import numpy as np
    xyz = np.array([1.5, -2.25, 3.0, 10.125, 0.0, -7.5], "<f4")
    good = base64.b64encode(xyz.tobytes()).decode()
    bad = base64.b64encode(np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0], "<f4").tobytes()).decode()
    out = run("""
      const f = x => { const v = G.frameXyz(x, 2); return v ? Array.from(v) : null; };
      return {f32: f({xyz_f32: D.good}), list: f({xyz: D.list}), short: G.frameXyz({xyz_f32: D.good}, 3),
              nan: G.frameXyz({xyz_f32: D.bad}, 2), listnan: G.frameXyz({xyz: [1, 2, 3, 4, 5, null]}, 2), none: G.frameXyz({}, 2)};
    """, dict(good=good, bad=bad, list=xyz.tolist()))
    assert out["f32"] == xyz.tolist() and out["list"] == xyz.tolist()
    assert out["short"] is None and out["nan"] is None and out["listnan"] is None and out["none"] is None


def _ideal(n, radius, turn_deg, rise, chain="A"):
    out = []
    for i in range(n):
        t = math.radians(turn_deg * i)
        ca = (radius * math.cos(t), radius * math.sin(t), rise * i)
        k = f"{chain}:{i + 1}:ALA"
        out += [(k, "C", *ca, True), (k, "O", ca[0], ca[1], ca[2] + 1.5, False)]
    return out


def test_cartoon_rings_and_tube_axis():
    """Every cross-section's rings have distinct points (no zero-area triangle along a ridge, also where a stadium residue
    joins an oval or rect one); a tube about a 3-10 helix (radius 1.9 A) is a cylinder about its axis like an alpha
    helix's; a tube on extended residues set to helix by hand follows their C-alphas (no spike off them)."""
    r = run("""const L = {sub: 4, ring: 8}, all = v => new Uint8Array(D.residues.key.length).fill(v);
      const zero = m => { let z = 0; for (let t = 0; t < m.ni; t += 3) { const P = [0, 1, 2].map(k => [0, 1, 2].map(c => m.pos[3 * m.idx[t + k] + c]));
        const u = P[1].map((v, c) => v - P[0][c]), w = P[2].map((v, c) => v - P[0][c]);
        if (Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) < 1e-9) z++; } return z; };
      const of = new Uint8Array(D.residues.key.length); for (let i = 6; i < of.length; i++) of[i] = 1;
      const out = {};
      for (const [k, sh] of Object.entries({stadium: {}, oval: {xsection: 'oval'}, rect: {xsection: 'rect'}, tube: {helix: 'tube'},
          mixed: {styles: [{}, {xsection: 'oval'}], of}, mixedRect: {styles: [{xsection: 'rect'}, {}], of}}))
        for (const t of [1, 2]) out[k + t] = zero(G.ribbon(D, all(t), L, sh));
      return out;""", trace(helix("A", 16)))
    assert all(v == 0 for v in r.values()), r
    # a 3-10 helix: 1.9 A, 120 deg and 2.0 A per residue
    t310 = run("""const t = G.ribbon(D, new Uint8Array(D.residues.key.length).fill(1), {sub: 4, ring: 8}, {helix: 'tube', tube: 4.0});
      const ds = []; for (let i = 0; i < t.nv; i++) { const z = t.pos[3 * i + 2], h = Math.hypot(t.pos[3 * i], t.pos[3 * i + 1]); if (z > 8 && z < 22 && h > 0.5) ds.push(h); }
      return [Math.min(...ds), Math.max(...ds), ds.length];""", trace(_ideal(16, 1.9, 120, 2.0)))
    assert t310[2] > 50 and 2.0 - 0.15 < t310[0] and t310[1] < 2.0 + 0.15, t310
    # extended residues (3.3 A apart, pleated) set to helix: the tube along them
    ext = run("""const t = G.ribbon(D, new Uint8Array(D.residues.key.length).fill(1), {sub: 4, ring: 8}, {helix: 'tube', tube: 4.0});
      const C = D.ca.map(a => [D.xyz[3 * a], D.xyz[3 * a + 1], D.xyz[3 * a + 2]]);
      const seg = (p, a, b) => { const ab = b.map((v, k) => v - a[k]), ap = p.map((v, k) => v - a[k]), t2 = Math.max(0, Math.min(1, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2)));
        return Math.hypot(...ap.map((v, k) => v - t2 * ab[k])); };
      let worst = 0; for (let i = 0; i < t.nv; i++) { const p = [t.pos[3 * i], t.pos[3 * i + 1], t.pos[3 * i + 2]]; let d = 1e9;
        for (let j = 1; j < C.length; j++) d = Math.min(d, seg(p, C[j - 1], C[j])); worst = Math.max(worst, d); }
      return worst;""", trace(strand("B", 10)))
    assert ext < 2.0 + 0.6, ext                                                # (the tube's radius and the pleat; a spike: 2.3 A more)


def test_tube_on_a_short_terminal_helix():
    """A helix of 5 residues that is the whole chain (its end residues without a bisector) is a tube about its axis,
    not the C-alphas' path (judged by its inner residues, its ends continued)."""
    d = run("""const t = G.ribbon(D, new Uint8Array(D.residues.key.length).fill(1), {sub: 4, ring: 8}, {helix: 'tube', tube: 4.0});
      const ds = []; for (let i = 0; i < t.nv; i++) { const z = t.pos[3 * i + 2], h = Math.hypot(t.pos[3 * i], t.pos[3 * i + 1]); if (z > 2 && z < 4 && h > 0.5) ds.push(h); }
      return [Math.min(...ds), Math.max(...ds), ds.length];""", trace(helix("A", 5)))
    assert d[2] > 8 and 2.0 - 0.3 < d[0] and d[1] < 2.0 + 0.3, d                # (a 4 A tube about the axis; on the C-alphas: up to 4.3 A)


def named_chain(names, chain="A", helix_ca=True):
    """Residues with real atom names on an ideal helix's C-alphas (radius 2.3 A, 100 deg and 1.5 A per residue); each
    residue's other atoms placed outward from its C-alpha (a stand-in geometry: the names decide the rules). names:
    residue names. A trace with atom names (T.name) as the Studio's are."""
    ATOMS = {"ALA": ["N", "CA", "C", "O", "CB", "H", "HA"], "GLY": ["N", "CA", "C", "O", "HA2", "HA3"],
             "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD"], "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"]}
    keys, res, xyz, el, nm, ca = [], [], [], [], [], []
    for i, rn in enumerate(names):
        t = math.radians(100 * i)
        c = (2.3 * math.cos(t), 2.3 * math.sin(t), 1.5 * i)
        keys.append(f"{chain}:{i + 1}:{rn}")
        for j, a in enumerate(ATOMS[rn]):
            if a == "CA":
                p = c
                ca.append(len(nm))
            else:
                d = 1.0 + 0.4 * j
                p = (c[0] * (1 + d / 2.3), c[1] * (1 + d / 2.3), c[2] + (0.4 if a == "O" else 0.0))
            res.append(i); xyz += p; el.append(a[0]); nm.append(a)
    return dict(apix=1.0, n_atoms=len(nm), xyz=xyz, element=el, name=nm, res=res, ca=ca, bonds=[],
                residues=dict(key=keys, chain=[chain] * len(keys)))


def test_layered_display_backbone_left_to_the_cartoon():
    """Layered display (Studio; ChimeraX's cartoon suppressBackboneDisplay): a residue whose atoms are shown on a drawn
    cartoon keeps its side chain from CA (alanine CA + CB, arginine CA .. NH2), proline its N too (the ring), glycine
    nothing; each with a side chain tethered by its CA. Cartoon off for a residue: all its atoms; atoms not shown or no
    atom names: nothing left out."""
    t = named_chain(["ALA", "GLY", "PRO", "ARG", "ALA", "ALA"])
    out = run("""const k = G.kinds(D), n = D.residues.key.length, all = new Uint8Array(n).fill(1);
      const kept = (h) => { const o = {}; for (let i = 0; i < D.n_atoms; i++) if (!h[i]) (o[D.res[i]] = o[D.res[i]] || []).push(D.name[i]); return o; };
      const a = G.backboneLeft(D, k, all, all);
      const cart = Uint8Array.from(all); cart[3] = 0;
      const b = G.backboneLeft(D, k, all, cart);
      const show = new Uint8Array(n); show[0] = 1;
      const c = G.backboneLeft(D, k, show, all);
      const noNames = Object.assign({}, D); delete noNames.name;
      const d = G.backboneLeft(noNames, k, all, all);
      return {a: kept(a.hide), at: a.tethers, b: kept(b.hide), bt: b.tethers, c: kept(c.hide), d: Array.from(d.hide).filter(x => x).length, dt: d.tethers.length};""", t)
    a = out["a"]
    assert a["0"] == ["CA", "CB"] and "1" not in a and a["2"] == ["N", "CA", "CB", "CG", "CD"]
    assert a["3"] == ["CA", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"]
    ca = t["ca"]
    assert out["at"] == [ca[0], 0, ca[2], 2, ca[3], 3, ca[4], 4, ca[5], 5]      # (glycine: no tether)
    assert out["b"]["3"] == ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"] and ca[3] not in out["bt"][::2]
    assert out["c"]["0"] == ["CA", "CB"] and out["c"]["1"] == ["N", "CA", "C", "O", "HA2", "HA3"]   # (atoms not shown: not this rule's)
    assert out["d"] == 0 and out["dt"] == 0


def test_layered_display_keeps_a_bonded_backbone():
    """keep (an interface bond to a backbone N or O): that residue's whole backbone drawn over its cartoon - glycine's too
    - and its C-alpha tethered to the ribbon; the other residues as before."""
    t = named_chain(["ALA", "GLY", "ARG"])
    out = run("""const k = G.kinds(D), n = D.residues.key.length, all = new Uint8Array(n).fill(1), keep = new Uint8Array(n);
      keep[1] = 1; keep[2] = 1;
      const kept = (h) => { const o = {}; for (let i = 0; i < D.n_atoms; i++) if (!h[i]) (o[D.res[i]] = o[D.res[i]] || []).push(D.name[i]); return o; };
      const a = G.backboneLeft(D, k, all, all, null, keep);
      return {a: kept(a.hide), at: a.tethers};""", t)
    a, ca = out["a"], t["ca"]
    assert a["0"] == ["CA", "CB"]                                                  # (not kept: its side chain alone)
    assert {"N", "CA", "C", "O"} <= set(a["1"]) and {"N", "CA", "C", "O", "CB", "NH2"} <= set(a["2"])
    assert out["at"] == [ca[0], 0, ca[1], 1, ca[2], 2]


def test_layered_display_nucleotide_backbone_left_to_the_tube():
    """A nucleotide's phosphate backbone is left to the tube (P, OP1, OP2, O5', C5', O3'); its sugar and base kept."""
    names = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7"]
    t = dict(apix=1.0, n_atoms=len(names), xyz=[float(i) for i in range(3 * len(names))], element=[x[0] for x in names],
             name=names, res=[0] * len(names), ca=[0], bonds=[], residues=dict(key=["B:1:DA"], chain=["B"]))
    out = run("""const k = G.kinds(D), one = Uint8Array.from([1]), r = G.backboneLeft(D, k, one, one);
      return {kind: k[0], kept: D.name.filter((_, i) => !r.hide[i]), t: r.tethers};""", t)
    assert out["kind"] == 1 and out["kept"] == ["C4'", "O4'", "C3'", "C2'", "C1'", "N9", "C8", "N7"] and out["t"] == []


def test_ribbon_centre_is_on_the_ribbon():
    """ribbon().centre: each residue's point on the ribbon's centre line - its C-alpha for a flat helix (the spline
    passes through it), on the helix's axis for a tube helix (its tether then runs 2.3 A from the axis to the C-alpha, the
    tube's surface 2 A from the axis between them: the nearest vertex of its triangles); NaN for a residue off the
    ribbon (a water). The classic cartoon's (studio-cartoon: the modern one, the default, gives each residue's point and
    frame as ribbonAnchor, which the layered display's tethers use first)."""
    t = named_chain(["ALA"] * 16)
    t["residues"]["key"].append("W:99:HOH"); t["residues"]["chain"].append("W")
    t["xyz"] += [40.0, 40.0, 40.0]; t["element"].append("O"); t["name"].append("O"); t["res"].append(16); t["n_atoms"] += 1
    out = run("""const ss = new Uint8Array(17).fill(1); ss[16] = 0;
      const flat = G.ribbon(D, ss, {sub: 4, ring: 8}, {style: 'classic'}), tube = G.ribbon(D, ss, {sub: 4, ring: 8}, {style: 'classic', helix: 'tube', tube: 4.0}), X = D.xyz;
      const modern = G.ribbon(D, ss, {sub: 4, ring: 8});
      const caD = (m, r) => { const a = D.ca[r]; return Math.hypot(...[0, 1, 2].map(c => m.centre[3 * r + c] - X[3 * a + c])); };
      const nearest = (m, r) => { let b = 1e9; const used = new Set(m.idx); for (const v of used) b = Math.min(b, Math.hypot(...[0, 1, 2].map(c => m.pos[3 * v + c] - m.centre[3 * r + c]))); return b; };
      const inner = [4, 6, 8, 10];
      return {flat: inner.map(r => caD(flat, r)), tube: inner.map(r => caD(tube, r)), tubeSurf: inner.map(r => nearest(tube, r)),
              water: Number.isNaN(flat.centre[48]), n: flat.centre.length,
              anchored: inner.every(r => G.ribbonAnchor(modern, r) !== null), waterAnchor: G.ribbonAnchor(modern, 16)};""", t)
    assert out["n"] == 3 * 17 and out["water"] and out["anchored"] and out["waterAnchor"] is None
    assert max(out["flat"]) < 1e-4
    assert all(2.0 < d < 2.6 for d in out["tube"]), out["tube"]
    assert all(1.7 < d < 2.05 for d in out["tubeSurf"]), out["tubeSurf"]


def test_ribbon_frames_keep_side_signs():
    """A motion's frames (modelview setFrames / blendFrames): a side's sign is free, and without a reference it is carried
    from the chain's first residue. Turning that residue's O over turns the whole band over (the same surface), and
    vertices mixed half way between the two frames met on a line through each ring's centre: the band thinned to nothing
    while the motion played (ModelMorph page, 12-07). With the first frame's sides as ref the second keeps their signs;
    ref = the same coordinates' own sides gives the same ribbon."""
    a = strand("B", 8, y=-20.0) + strand("C", 8, y=-15.2) + helix("A", 12, offset=(0, 30, 0))
    b = [list(x) for x in a]
    b[1][4] = b[0][4] - 1.2                         # (residue B:1's O below its C-alpha instead of above)
    r = run("""const T1 = D.a, T2 = Object.assign({}, D.a, {xyz: D.b}), ss = G.secondary(T1), L = {sub: 4, ring: 16}, out = {};
      for (const look of ['modern', 'classic']) {
        const S = look === 'classic' ? {style: 'classic'} : null;
        const r1 = G.ribbon(T1, ss, L, S), plain = G.ribbon(T2, ss, L, S), kept = G.ribbon(T2, ss, L, S, r1.sides);
        const own = G.ribbon(T1, ss, L, S, r1.sides);
        let same = 0; for (let i = 0; i < r1.pos.length; i++) same = Math.max(same, Math.abs(own.pos[i] - r1.pos[i]));
        // the smallest ring half way between frame 1 and frame 2, as a share of frame 1's (rings of M points)
        const mid = q => { const M = r1.ring; let worst = 1;
          for (let v = 0; v + M <= r1.nv; v += M) {
            const size = f => { const c = [0, 1, 2].map(k => { let s = 0; for (let m = 0; m < M; m++) s += f(v + m, k); return s / M; });
              let mx = 0; for (let m = 0; m < M; m++) mx = Math.max(mx, Math.hypot(...[0, 1, 2].map(k => f(v + m, k) - c[k]))); return mx; };
            const s1 = size((u, k) => r1.pos[3 * u + k]); if (s1 < 0.5) continue;
            worst = Math.min(worst, size((u, k) => 0.5 * (r1.pos[3 * u + k] + q.pos[3 * u + k])) / s1);
          }
          return worst; };
        out[look] = {plain: mid(plain), kept: mid(kept), same, mesh: plain.nv === r1.nv && kept.nv === r1.nv && kept.ni === r1.ni};
      }
      return out;""", {"a": trace(a), "b": trace([tuple(x) for x in b])["xyz"]})
    for look in ("modern", "classic"):
        assert r[look]["mesh"] and r[look]["same"] == 0
        assert r[look]["plain"] < 0.2, r                # (the band collapsed half way: the bug)
        assert r[look]["kept"] > 0.9, r
