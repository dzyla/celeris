# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's morphs (web/studiomorph.js; docs/studio.md "Morphs"): the geometry in node on real and made conformations -
adenylate kinase chain A open (4AKE) and closed (1AKE) as C-alpha traces (tests/data), and BPTI with a backbone torsion
and a side chain turned (every bond of both conformations the same length) - endpoints exact, no NaN, bond lengths
along the path (the corkscrew method keeps them; linear shortens bonds that turn), side chains kept out of each other,
chains paired by sequence, residues in one model only faded in and out, several conformations in a row; the spec's
morph key; and the scene's hook on a stand-in model view (the target model's matched residues hidden, the fade's
colours)."""
import json
import math
import os
import subprocess

import numpy as np
import pytest

from celeris import viewspec
from test_studiocmd import NODE, WEB

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
DATA = os.path.join(os.path.dirname(__file__), "data")


def read_pdb(path, waters=False):
    atoms = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.startswith(("ATOM", "HETATM")) or ln[16] not in " A":
                continue
            rn = ln[17:20].strip()
            if rn == "HOH" and not waters:
                continue
            atoms.append(dict(name=ln[12:16].strip(), rn=rn, ch=ln[21], num=int(ln[22:26]),
                              xyz=[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], el=(ln[76:78].strip() or ln[12:14].strip())))
    return atoms


def trace(models):
    """Models (lists of atoms) -> a joined trace and ranges as studio.py join_traces makes them (bonds by distance)."""
    T = dict(n_atoms=0, xyz=[], name=[], element=[], res=[], ca=[], bonds=[],
             residues=dict(key=[], chain=[], chain0=[], num=[], name=[], obj=[]))
    ranges = []
    for k, atoms in enumerate(models):
        a0, r0, last = T["n_atoms"], len(T["residues"]["key"]), None
        for a in atoms:
            key = (a["ch"], a["num"])
            if key != last:
                R = T["residues"]
                R["key"].append(f"{a['ch']}:{a['num']}"); R["chain"].append(a["ch"] + ("" if k == 0 else str(k + 1)))
                R["chain0"].append(a["ch"]); R["num"].append(a["num"]); R["name"].append(a["rn"]); R["obj"].append(k)
                last = key
            T["xyz"] += a["xyz"]; T["name"].append(a["name"]); T["element"].append(a["el"])
            T["res"].append(len(T["residues"]["key"]) - 1)
            if a["name"] == "CA":
                T["ca"].append(T["n_atoms"])
            T["n_atoms"] += 1
        ranges.append(dict(object=k, atom0=a0, n_atoms=T["n_atoms"] - a0, res0=r0, n_res=len(T["residues"]["key"]) - r0))
        X = np.array([a["xyz"] for a in atoms])
        d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        for i, j in zip(*np.nonzero(np.triu(d < 1.9, 1))):
            T["bonds"] += [int(i) + a0, int(j) + a0]
    return T, ranges


def node(body, data):
    src = ("const M = require(process.argv[1]);\nconst D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiomorph.js")], input=json.dumps(data),
                       capture_output=True, text=True, timeout=300, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def rotate(atoms, sel, axis_a, axis_b, deg):
    """atoms (copies) with those sel picks turned by deg about the line a -> b."""
    a, b = np.array(axis_a), np.array(axis_b)
    u = (b - a) / np.linalg.norm(b - a)
    t = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    out = []
    for x in atoms:
        y = dict(x)
        if sel(x):
            y["xyz"] = list(R @ (np.array(x["xyz"]) - a) + a)
        out.append(y)
    return out


def bpti_pair():
    """BPTI and the same with psi of residue 25 turned 70 degrees (the chain after it swings as a body) and Lys 41's
    chi1 turned 120 degrees: every bond the same length in both."""
    A = read_pdb(os.path.join(DATA, "frag_bpti.pdb"))
    g = lambda num, nm: next(x["xyz"] for x in A if x["num"] == num and x["name"] == nm)
    B = rotate(A, lambda x: x["num"] > 25 or (x["num"] == 25 and x["name"] == "O"), g(25, "CA"), g(25, "C"), 70)
    gb = lambda num, nm: next(x["xyz"] for x in B if x["num"] == num and x["name"] == nm)
    B = rotate(B, lambda x: x["num"] == 41 and x["name"] not in ("N", "CA", "C", "O", "CB"), gb(41, "CA"), gb(41, "CB"), 120)
    return A, B


STATS = """
  const out = {};
  for (const method of ['corkscrew', 'linear']) {
    const p = M.plan(D.T, D.ranges, [0, 1], {method, chains: D.chains});
    const s = M.stats(p, D.T.bonds, 40), L = (X, a, b) => Math.hypot(X[3*a]-X[3*b], X[3*a+1]-X[3*b+1], X[3*a+2]-X[3*b+2]);
    // C-alphas next to each other on the chain: their distance's largest relative change along the path
    const ca = D.T.ca.filter(a => a >= p.a0 && a < p.a0 + p.nA); let caw = 0;
    for (let f = 1; f < 40; f++) { const X = M.coords(p, f / 40).xyz;
      for (let i = 0; i + 1 < ca.length; i++) { const l0 = L(p.C[0], ca[i], ca[i+1]), l1 = L(p.C[1], ca[i], ca[i+1]), l = L(X, ca[i], ca[i+1]); if (l0 > 4.3) continue;
        const lo = Math.min(l0, l1), hi = Math.max(l0, l1); caw = Math.max(caw, l < lo ? (lo - l) / lo : l > hi ? (l - hi) / hi : 0); } }
    const e0 = M.coords(p, 0).xyz, e1 = M.coords(p, 1).xyz; let d0 = 0, d1 = 0;
    for (let i = 0; i < 3 * p.nA; i++) { d0 = Math.max(d0, Math.abs(e0[3 * p.a0 + i] - p.C[0][i])); d1 = Math.max(d1, Math.abs(e1[3 * p.a0 + i] - p.C[1][i])); }
    // pairs of atoms of residues two or more apart that come closer than 2.2 A on the way although apart in both
    // conformations, on the worst frame
    const res = D.T.res, n = p.nA, X0 = p.C[0], X1 = p.C[1]; let clash = 0;
    for (let f = 1; f < 20; f++) { const X = M.coords(p, f / 20).xyz; let c = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { if (Math.abs(res[i] - res[j]) < 2) continue; if (L(X, i, j) < 2.2 && L(X0, i, j) >= 2.2 && L(X1, i, j) >= 2.2) c++; }
      clash = Math.max(clash, c); }
    out[method] = {stats: s, ca: caw, d0, d1, clash, matched: p.matched};
  }
  return out;"""


def test_adenylate_kinase_ca_traces_morph():
    """4AKE -> 1AKE chain A (C-alpha traces): matched by sequence (214 residues, the same chain), superposed on the
    core (the CORE domain: a fit near 1 A while the whole chain's RMSD is 7.1 A), endpoints exact, no NaN; neighbouring
    C-alphas keep their 3.8 A within 1 % by the corkscrew method (held along the chain), linear lets them shrink by over
    10 % where the LID and NMP domains turn."""
    A = read_pdb(os.path.join(DATA, "adk_4ake_a_ca.pdb"))
    B = read_pdb(os.path.join(DATA, "adk_1ake_a_ca.pdb"))
    T, ranges = trace([A, B])
    got = node(STATS, dict(T=T, ranges=ranges, chains=None))
    for m in ("corkscrew", "linear"):
        g = got[m]
        assert g["d0"] == 0 and g["d1"] == 0, (m, g["d0"], g["d1"])           # (the endpoints: the conformations exactly)
        assert g["stats"]["nan"] == 0
        assert g["matched"][0]["residues"] == 214 and g["matched"][0]["chains"][0][:2] == ["A", "A"]
        assert g["matched"][0]["core_rms"] < 1.5                               # (the core, not the whole chain)
    assert got["corkscrew"]["ca"] < 0.01, got["corkscrew"]["ca"]
    assert got["linear"]["ca"] > 0.1                                          # (the straight-line path shortens them)


def test_full_atom_morph_keeps_bonds_and_side_chains_apart():
    """BPTI with a hinge (psi 25 turned 70 degrees) and a rotamer change (Lys 41 chi1 120 degrees), every bond the
    same length in both: corkscrew keeps every bond within 2 % along the path (linear: worse), endpoints exact, no NaN;
    atoms coming closer than 2.2 A on the way (apart in both conformations) under half as many as by the straight
    lines (this made hinge swings its chain end through the N-terminus, so some
    backbone contact on the way cannot be avoided; the end has 78 pairs closer than 2.2 A)."""
    A, B = bpti_pair()
    T, ranges = trace([A, B])
    got = node(STATS, dict(T=T, ranges=ranges, chains=None))
    c, li = got["corkscrew"], got["linear"]
    assert c["d0"] == 0 and c["d1"] < 1e-9 and c["stats"]["nan"] == 0
    assert c["stats"]["bonds"] > 400
    assert c["stats"]["worst"] < 0.02, c["stats"]
    assert li["stats"]["worst"] > c["stats"]["worst"], (li["stats"], c["stats"])
    assert c["clash"] < 0.5 * li["clash"], (c["clash"], li["clash"])


def test_pieces_screws_sequences_and_torsions():
    """The parts: Kabsch on a known turn and shift; a screw that carries a point all the way equals the motion;
    NeRF puts back an atom from its own bond length, angle and torsion; a global alignment with a gap."""
    got = node("""
      const R = (ax, t) => { const c = Math.cos(t), s = Math.sin(t), [x, y, z] = ax, C = 1 - c;
        return [c + x*x*C, x*y*C - z*s, x*z*C + y*s, y*x*C + z*s, c + y*y*C, y*z*C - x*s, z*x*C - y*s, z*y*C + x*s, c + z*z*C]; };
      const ax = [1, 2, 2].map(v => v / 3), Rt = R(ax, 1.1), t = [3, -1, 4], P = [], Q = [];
      for (let i = 0; i < 12; i++) { const p = [Math.sin(i), Math.cos(2 * i) * 3, i * 0.7 - 2]; P.push(...p);
        Q.push(Rt[0]*p[0]+Rt[1]*p[1]+Rt[2]*p[2]+t[0], Rt[3]*p[0]+Rt[4]*p[1]+Rt[5]*p[2]+t[1], Rt[6]*p[0]+Rt[7]*p[1]+Rt[8]*p[2]+t[2]); }
      const F = M.kabsch(P, Q), sc = M.screwOf(F.R, F.t);
      const a = [0.3, -1.2, 2.5], b = [1.8, -0.9, 2.1], c = [2.4, 0.4, 1.7], d = [3.9, 0.6, 2.2];
      const l = Math.hypot(d[0]-c[0], d[1]-c[1], d[2]-c[2]), u1 = [b[0]-c[0], b[1]-c[1], b[2]-c[2]], u2 = [d[0]-c[0], d[1]-c[1], d[2]-c[2]];
      const th = Math.acos((u1[0]*u2[0]+u1[1]*u2[1]+u1[2]*u2[2]) / (Math.hypot(...u1) * Math.hypot(...u2)));
      const back = M.place(a, b, c, l, th, M.dihedral(a, b, c, d));
      return {rms: F.rms, R: F.R, Rt, t: F.t, th: sc.th, u: sc.u, back, d,
        aln: M.alignSeq(['ALA', 'GLY', 'LYS', 'LEU', 'SER'], ['ALA', 'LYS', 'LEU', 'SER'])};""", {})
    assert got["rms"] < 1e-9 and max(abs(x - y) for x, y in zip(got["R"], got["Rt"])) < 1e-9
    assert max(abs(x - y) for x, y in zip(got["t"], [3, -1, 4])) < 1e-9
    assert abs(got["th"] - 1.1) < 1e-9 and abs(abs(sum(x * y for x, y in zip(got["u"], [1 / 3, 2 / 3, 2 / 3]))) - 1) < 1e-9
    assert max(abs(x - y) for x, y in zip(got["back"], got["d"])) < 1e-9
    assert got["aln"] == [[0, 0], [2, 1], [3, 2], [4, 3]]


def test_chains_paired_by_sequence_extras_fade_and_three_conformations():
    """Chains with other ids paired by their sequences (A of the first with X of the second); a residue only in the
    second (a ligand) fades in toward it, one missing from it fades out; three conformations in a row (A -> B -> A)
    pass B at s = 0.5 and end on A exactly; restricted to chains (chains [['A'], ['X']])."""
    A, B = bpti_pair()
    B = [dict(x, ch="X") for x in B if x["num"] != 58] + [dict(name="C1", rn="LIG", ch="X", num=99, xyz=[10.0, 10.0, 10.0], el="C"),
                                                          dict(name="C2", rn="LIG", ch="X", num=99, xyz=[11.4, 10.0, 10.0], el="C")]
    T, ranges = trace([A, B, A])
    got = node("""
      const p = M.plan(D.T, D.ranges, [0, 1, 2], {method: 'corkscrew'});
      const R = D.T.residues, lig = R.name.findIndex((n, r) => n === 'LIG'), r58 = R.num.findIndex((n, r) => n === 58 && R.obj[r] === 0);
      const at = s => { const c = M.coords(p, s); return {lig: c.alpha[lig], r58: c.alpha[r58]}; };
      const mid = M.coords(p, 0.5).xyz, end = M.coords(p, 1).xyz; let dm = 0, de = 0;
      for (let i = 0; i < 3 * p.nA; i++) { dm = Math.max(dm, Math.abs(mid[3 * p.a0 + i] - p.C[1][i])); de = Math.max(de, Math.abs(end[3 * p.a0 + i] - p.C[2][i])); }
      const q = M.plan(D.T, D.ranges, [0, 1], {chains: [['A'], ['X']]});
      let bad = null; try { M.plan(D.T, D.ranges, [0, 1], {chains: [['A'], ['Z']]}); } catch (e) { bad = e.message; }
      return {chains: p.matched.map(m => m.chains), at0: at(0), at25: at(0.25), at50: at(0.5), at75: at(0.75), dm, de,
        X0same: p.C[2].every((v, i) => Math.abs(v - p.C[0][i]) < 1e-6), q: q.matched[0].residues, bad};""", dict(T=T, ranges=ranges))
    assert got["chains"][0][0][:2] == ["A", "X"]
    assert got["at0"] == {"lig": 0, "r58": 1} and got["at50"]["lig"] == 1 and got["at50"]["r58"] == 0
    assert abs(got["at25"]["lig"] - 0.5) < 1e-6 and abs(got["at25"]["r58"] - 0.5) < 1e-6
    assert got["dm"] < 1e-9 and got["de"] < 1e-9 and got["X0same"]
    assert got["q"] == 57 and "no residues" in got["bad"]


def test_scene_hook_hides_targets_and_fades_colours():
    """The scene's part (studioscene.js style()): the atoms put at the position through moveAtoms (only when it
    changes), the second model's matched residues hidden, an extra residue drawn as its anchor and its colour mixed
    toward the background by its fade; no morph: the atoms put back as resolved."""
    A, B = bpti_pair()
    B = B + [dict(name="C1", rn="LIG", ch="A", num=99, xyz=[10.0, 10.0, 10.0], el="C")]
    T, ranges = trace([A, B])
    got = node("""
      const H = M.hook(), T = D.T, R = T.residues, n = R.key.length, moves = [];
      const mv = {moveAtoms(idx, xyz) { moves.push(idx.length); for (let k = 0; k < idx.length; k++) for (let c = 0; c < 3; c++) T.xyz[3 * idx[k] + c] = xyz[3 * k + c]; }};
      const x0 = T.xyz.slice();
      const m = {models: [0, 1], position: 0.25};
      const st = H.place(mv, T, D.ranges, m), st2 = H.place(mv, T, D.ranges, m);
      const rep = H.display({atoms: new Uint8Array(n), cart: new Uint8Array(n).fill(1)}, st, T);
      const cols = new Uint8Array(3 * n).fill(200), out = H.colours(cols, st, [0, 0, 0]);
      const lig = R.name.indexOf('LIG'), b0 = R.obj.indexOf(1);
      const moved = T.xyz.some((v, i) => Math.abs(v - x0[i]) > 1e-3);
      H.place(mv, T, D.ranges, null);
      const back = T.xyz.every((v, i) => Math.abs(v - x0[i]) < 1e-4);
      return {moves, moved, back, hidden: [rep.atoms[b0], rep.cart[b0]], lig: [rep.atoms[lig], rep.cart[lig], out[3 * lig], st.alpha[lig]], info: H.info()};""", dict(T=T, ranges=ranges))
    assert got["moves"][0] > 0 and len(got["moves"]) == 2                      # (placed once for the same position, then put back)
    assert got["moved"] and got["back"]
    assert got["hidden"] == [4, 0]
    assert abs(got["lig"][3] - 0.25) < 1e-6 and got["lig"][2] == 50          # (200 x 0.25 toward black)
    assert got["info"]["matched"][0]["residues"] == 58


def test_spec_morph_round_trip_and_refusals():
    base = {"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "a.pdb"}}, {"model": {"path": "b.pdb"}}, {"map": {"path": "m.mrc"}}]}
    s = viewspec.normalize(dict(base, morph={"models": [0, 1], "chains": [["A"], None], "method": "linear", "position": 0.4, "same": True}))
    assert s["morph"] == {"models": [0, 1], "chains": [["A"], None], "method": "linear", "position": 0.4, "same": True}
    assert viewspec.normalize(s) == s
    assert viewspec.normalize(base)["morph"] is None
    for bad in ({"models": [0]}, {"models": [0, 0]}, {"models": [0, 5]}, {"models": [0, 1], "method": "spline"},
                {"models": [0, 1], "position": 2}, {"models": [0, 1], "core": 0}, {"models": [0, 1], "what": 1}):
        with pytest.raises(ValueError, match="morph"):
            viewspec.normalize(dict(base, morph=bad))


def test_another_recipe_puts_the_last_ones_atoms_back():
    """morph #1 #2 at 0.5, then morph #1 #3: model #2 - moved along by the first morph (its hidden residues follow it) -
    is back at its own coordinates (not left deformed and visible)."""
    A, B = bpti_pair()
    T, ranges = trace([A, B, A])
    got = node("""
      const H = M.hook(), T = D.T, r1 = D.ranges[1];
      const mv = {moveAtoms(idx, xyz) { for (let k = 0; k < idx.length; k++) for (let c = 0; c < 3; c++) T.xyz[3 * idx[k] + c] = xyz[3 * k + c]; }};
      const x0 = T.xyz.slice();
      H.place(mv, T, D.ranges, {models: [0, 1], position: 0.5});
      const moved = T.xyz.slice(3 * r1.atom0, 3 * (r1.atom0 + r1.n_atoms)).some((v, i) => Math.abs(v - x0[3 * r1.atom0 + i]) > 1e-3);
      H.place(mv, T, D.ranges, {models: [0, 2], position: 0});
      const back = T.xyz.slice(3 * r1.atom0, 3 * (r1.atom0 + r1.n_atoms)).every((v, i) => Math.abs(v - x0[3 * r1.atom0 + i]) < 1e-4);
      return {moved, back};""", dict(T=T, ranges=ranges))
    assert got["moved"] and got["back"]
