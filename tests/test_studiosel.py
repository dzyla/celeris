# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's selection language (web/studiosel.js, run with node): spec strings evaluated against a small made-up
scene whose atom counts are worked out by hand below, the canonical text of each read back to the same atoms, the
command line's prefix reading (where a selection ends and the command's words start), the level steps and errors."""
import json
import os
import shutil
import subprocess

import pytest

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

# The scene (apix 0.5: coordinates in voxels = A / 0.5), 551 atoms:
#   #1 (object 0), chain A protein 151-190 plus 165A (41 residues): residue n has type (n - 151) % 4 = GLY (N CA C O),
#      ALA (+CB), LYS (+CB CG CD CE NZ), SER (+CB OG); 165A a GLY. GLY 11, ALA 10, LYS 10, SER 10 -> 244 atoms.
#      Residue k of the chain (k = 0 .. 40) at x = 3.8 k A, y = z = 0; a LYS's CE at y = 1, NZ at y = 2.
#      Helix 155-164 (57 atoms), strand 170-176 (39 atoms), the rest coil. B-factor 10 + k.
#      A:401 ATP (31 atoms: 10 C, 5 N, 13 O, 3 P) at (38, 4.5, 0); A:501-510 HOH (1 O each, B 60) far away;
#      A:601 ZN (element ZN) at (38, -3, 0).
#   chain B protein 1-10 ALA (50 atoms) at z = 100, coil, a peptide; B:5 a glycosylation site; B:701 NAG (15 atoms: 8 C,
#      1 N, 6 O) a sugar.
#   chain C RNA 1-5 (A U G C A), 20 atoms each: P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' (backbone) and the base
#      N1 C2 N3 C4 C5 C6 N7 C8, at z = 200.
#   #2 (object 1): an expansion - chain A (copy 1) and A-2 (copy 2), 10 ALA each (50 + 50 atoms), peptides, at z = 300.
#   #3 (object 2): a map (no atoms).
# Saved selection site = /A:160-162 (ALA 5 + LYS 9 + SER 6 = 20); the selection = /B (65); interface = A:151-153 (18).
HARNESS = r"""
const SEL = require(process.argv[1]);
const K = SEL.K, AP = 0.5;
const T = {n_atoms: 0, apix: AP, xyz: [], element: [], name: [], res: [], residues: {key: [], obj: [], chain0: [], num: [], name: [], copy: [], b: []}};
const kinds = [], ss = [], peptide = [], site = [], sugar = [], iface = [];
function residue(obj, chain, num, name, kind, atoms, at, o = {}) {
  const r = T.residues.key.length;
  T.residues.key.push(`${chain}:${num}:${name}`); T.residues.obj.push(obj); T.residues.chain0.push(chain); T.residues.num.push(String(num));
  T.residues.name.push(name); T.residues.copy.push(o.copy == null ? null : o.copy); T.residues.b.push(o.b == null ? 20 : o.b);
  kinds.push(kind); ss.push(o.ss || 0); peptide.push(o.peptide ? 1 : 0); site.push(o.site ? 1 : 0); sugar.push(kind === K.SUGAR ? 1 : 0);
  iface.push(o.iface ? 1 : 0);
  for (const [nm, el, dy] of atoms) { T.name.push(nm); T.element.push(el); T.res.push(r); T.xyz.push(at[0] / AP, (at[1] + (dy || 0)) / AP, at[2] / AP); T.n_atoms++; }
}
const BB = [['N', 'N'], ['CA', 'C'], ['C', 'C'], ['O', 'O']];
const TYPES = {GLY: BB, ALA: BB.concat([['CB', 'C']]), LYS: BB.concat([['CB', 'C'], ['CG', 'C'], ['CD', 'C'], ['CE', 'C', 1], ['NZ', 'N', 2]]),
  SER: BB.concat([['CB', 'C'], ['OG', 'O']])};
const ORDER = ['GLY', 'ALA', 'LYS', 'SER'];
const nums = []; for (let n = 151; n <= 190; n++) { nums.push(n); if (n === 165) nums.push('165A'); }
nums.forEach((n, k) => {
  const t = n === '165A' ? 'GLY' : ORDER[(n - 151) % 4], v = n === '165A' ? 165 : n;
  residue(0, 'A', n, t, K.PROTEIN, TYPES[t], [3.8 * k, 0, 0], {ss: v >= 155 && v <= 164 ? 1 : v >= 170 && v <= 176 ? 2 : 0, b: 10 + k, iface: v >= 151 && v <= 153});
});
const ATP = []; for (let i = 0; i < 10; i++) ATP.push(['C' + i, 'C']); for (let i = 0; i < 5; i++) ATP.push(['N' + i, 'N']);
for (let i = 0; i < 13; i++) ATP.push(['O' + i, 'O']); for (let i = 0; i < 3; i++) ATP.push(['P' + i, 'P']);
residue(0, 'A', 401, 'ATP', K.LIGAND, ATP, [38, 4.5, 0]);
for (let n = 501; n <= 510; n++) residue(0, 'A', n, 'HOH', K.WATER, [['O', 'O']], [1000 + 10 * n, 0, 0], {b: 60});
residue(0, 'A', 601, 'ZN', K.ION, [['ZN', 'ZN']], [38, -3, 0]);
for (let n = 1; n <= 10; n++) residue(0, 'B', n, 'ALA', K.PROTEIN, TYPES.ALA, [3.8 * n, 0, 100], {peptide: true, site: n === 5});
const NAG = []; for (let i = 0; i < 8; i++) NAG.push(['C' + i, 'C']); NAG.push(['N2', 'N']); for (let i = 0; i < 6; i++) NAG.push(['O' + i, 'O']);
residue(0, 'B', 701, 'NAG', K.SUGAR, NAG, [19, 6, 100]);
const NBB = [['P', 'P'], ['OP1', 'O'], ['OP2', 'O'], ["O5'", 'O'], ["C5'", 'C'], ["C4'", 'C'], ["O4'", 'O'], ["C3'", 'C'], ["O3'", 'O'], ["C2'", 'C'], ["O2'", 'O'], ["C1'", 'C']];
const BASE = [['N1', 'N'], ['C2', 'C'], ['N3', 'N'], ['C4', 'C'], ['C5', 'C'], ['C6', 'C'], ['N7', 'N'], ['C8', 'C']];
['A', 'U', 'G', 'C', 'A'].forEach((nm, k) => residue(0, 'C', k + 1, nm, K.NUCLEIC, NBB.concat(BASE), [6 * k, 0, 200]));
for (const [ch, cp] of [['A', 1], ['A-2', 2]]) for (let n = 1; n <= 10; n++) residue(1, ch, n, 'ALA', K.PROTEIN, TYPES.ALA, [3.8 * n, cp * 20, 300], {peptide: true, copy: cp});
const M = SEL.fromTrace(T, {kinds: Uint8Array.from(kinds), flags: {sugar: Uint8Array.from(sugar), peptide: Uint8Array.from(peptide), site: Uint8Array.from(site)},
  ss: () => Uint8Array.from(ss), iface: () => Uint8Array.from(iface), named: n => ({site: '/A:160-162', 'my site': 'A:161'})[n] ?? null,
  current: () => '/B', objects: 3});
const cases = JSON.parse(process.argv[2]), out = {n: T.n_atoms, rows: []};
for (const [text, mode] of cases) {
  try {
    const node = SEL.parse(text, {mode}), s = SEL.evaluate(node, M), canon = SEL.format(node);
    const back = SEL.evaluate(SEL.parse(canon, {mode: 'text'}), M);
    const back2 = SEL.evaluate(SEL.parse(canon, {mode: 'command'}), M);
    const rm = SEL.residuesOf(node, M), ra = s.residues(M);
    out.rows.push({text, n: s.count(), canon, same: back.equals(s) && back2.equals(s), res: ra.reduce((a, b) => a + b, 0),
      resSame: rm.length === ra.length && rm.every((v, r) => v === ra[r])});
  } catch (e) { out.rows.push({text, err: e.message}); }
}
// the command line's reading: where the selection ends
out.prefix = JSON.parse(process.argv[3]).map(ws => { try { const p = SEL.prefix(ws); return p ? [p.start, p.end, SEL.format(p.node)] : null; } catch (e) { return ['err', e.message]; } });
// levels: /A:161@NZ -> its residue -> chain A of #1 -> #1 -> everything
let s = SEL.evaluate('/A:161@NZ', M); const steps = [[SEL.levelOf(s, M), s.count()]];
for (let k = 0; k < 4; k++) { const b = SEL.broaden(s, M); s = b.set; steps.push([b.level, s.count()]); }
out.levels = steps;
// a set as text: exact
const mix = SEL.evaluate('/A:155-158 or /A:161@NZ,CE or #2/A-2:3', M);
out.text = SEL.textOf(mix, M); out.textSame = SEL.evaluate(out.text, M).equals(mix);
const bb = SEL.evaluate('#1/A and backbone', M); out.bbText = SEL.textOf(bb, M); out.bbSame = SEL.evaluate(out.bbText, M).equals(bb);
out.textOne = SEL.textOf(SEL.evaluate('/A:161@NZ', M), M, {models: 1});
// per object
out.objects = SEL.evaluate('/A', M).objects(M).map(g => [g.object, g.count, g.atoms.n]);
// the older command shape
out.simple = ['/A:161@NZ', '#1,2/A,B:10-20', '~/A', 'protein', '/A and helix'].map(t => SEL.simple(SEL.parse(t, {mode: 'command'})));
out.atomic = ['/A:161@NZ', '/A', 'backbone', 'within 5 of :ATP', 'atoms within 5 of :ATP', 'not element N'].map(t => SEL.atomic(SEL.parse(t)));
console.log(JSON.stringify(out));
"""

# (spec, mode, atoms): mode t = text (panel fields, the spec), c = command line
CASES = [
    ("all", "t", 551), ("*", "t", 551), ("#1", "t", 451), ("#2", "t", 100), ("#3", "t", 0), ("#1-2", "c", 551),
    ("#1,2", "c", 551), ("/A", "c", 336), ("#1/A", "c", 286), ("A", "t", 336), ("A:155-164", "t", 57),
    ("/A:155-164", "c", 57), ("/A:161", "c", 9), ("#1/A:161@NZ", "c", 1), ("/A:161@NZ,CE", "c", 2), ("/A:161@C*", "c", 6),
    (":ATP", "c", 31), ("*:ATP", "t", 31), ("A:ATP", "t", 31), (":LYS", "c", 90), (":LYS@NZ", "c", 10),
    ("/A:165", "c", 13), ("/A:165A", "c", 4), ("/A:164-166", "c", 24), ("@CA", "c", 71), ("protein", "c", 394),
    ("nucleic", "c", 100), ("ligand", "c", 47), ("solvent", "c", 10), ("waters", "t", 10), ("ions", "c", 1),
    ("glycans", "c", 15), ("peptides", "c", 150), ("glycosites", "t", 5), ("helix", "c", 57), ("strand", "c", 39),
    ("coil", "c", 298), ("backbone", "c", 344), ("sidechain", "c", 150), ("element N", "c", 102), ("element ZN", "c", 1),
    ("element P,ZN", "c", 9), ("protein and helix", "c", 57), ("/A and not helix", "c", 279), ("~/A", "c", 215),
    ("~A, B", "t", 150), ("not protein", "c", 157), ("/A:151-160 or /B", "c", 122), ("/A:151-160 | /B", "c", 122),
    ("/A /B", "t", 401), ("(/A or /B) and backbone", "c", 244), ("within 4 of :ATP", "c", 40),
    ("atoms within 4 of :ATP", "c", 33), ("within 4 of :ATP and not :ATP", "c", 9), ("near 4 :ATP", "t", 40),
    ("b > 40", "c", 73), ("b>40 & protein", "c", 63), ("$site", "c", 20), ('$"my site"', "t", 9), ("sel", "c", 65),
    ("interface", "c", 18), ("copy 2", "c", 50), ("/A-2", "c", 50), ("/A-*", "c", 50), ("#2/A", "c", 50),
    ("#1/protein", "t", 294), ("#1/*:ATP", "t", 31), (":151-153,ATP", "c", 49), ("/A,B:1-3", "c", 30),
    ("A:151-152, B:1", "t", 14), ("#1/A:161@NZ or :ATP", "c", 32), ("/A:188-end", "c", 62), ("A:161@NZ,CE", "t", 2),
    ("~#1", "c", 100), ("resnum >= 501 and waters", "c", 10), ("/A:155-164 and sidechain", "c", 17),
    ("not (protein or nucleic)", "c", 57), ("#1/A:30 - 40", "t", 0), ("within 4 of #1/A:161@NZ and ions", "t", 0),
]


def _run(cases, prefixes):
    r = subprocess.run([NODE, "-e", HARNESS, os.path.join(WEB, "studiosel.js"), json.dumps([[t, "text" if m == "t" else "command"] for t, m, _ in cases]),
                        json.dumps(prefixes)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


PREFIXES = [
    (["/A:161@NZ", "red"], [0, 1, "/A:161@NZ"]),
    (["/A", "/B", "red"], [0, 1, "/A"]),                # (side by side: two arguments - interface show #1 /A /B)
    (["volume", "#1", "color", "zone", "#2/A"], [1, 2, "#1"]),
    (["/A", "and", "helix", "red"], [0, 3, "/A and helix"]),
    (["within", "5", "of", ":ATP", "red"], [0, 4, "within 5 of :ATP"]),
    (["(/A", "or", "/B)", "and", "backbone", "red"], [0, 5, "(/A or /B) and backbone"]),
    (["#1", "#ff0000"], [0, 1, "#1"]),
    (["#1", "#123"], [0, 1, "#1"]),
    (["/A:401", "within", "5"], [0, 1, "/A:401"]),
    (["element"], None),
    (["element", "N,O", "blue"], [0, 2, "element N,O"]),
    (["/A", "atoms"], [0, 1, "/A"]),
    (["red", "/A"], [1, 2, "/A"]),
    (["b", ">", "50", "red"], [0, 3, "b > 50"]),
    (["helix", "tube"], [0, 1, "helix"]),
    (["~/A,B"], [0, 1, "not /A,B"]),
    (["protein", "50"], [0, 1, "protein"]),
]


def test_sixty_specs_against_their_atom_counts():
    out = _run(CASES, [p for p, _ in PREFIXES])
    assert out["n"] == 551
    assert len(CASES) >= 60
    bad = []
    for (text, mode, want), row in zip(CASES, out["rows"]):
        if "err" in row:
            bad.append((text, row["err"]))
        elif row["n"] != want:
            bad.append((text, row["n"], want))
        elif not row["same"]:
            bad.append((text, "canonical text reads differently", row["canon"]))
        elif not row["resSame"]:
            bad.append((text, "the residue reading differs from the atoms' residues"))
    assert not bad, bad


def test_the_command_line_finds_where_a_selection_ends():
    out = _run(CASES[:1], [p for p, _ in PREFIXES])
    assert out["prefix"] == [w for _, w in PREFIXES]


def test_levels_text_objects_and_the_older_shape():
    out = _run(CASES[:1], [])
    # /A:161@NZ: an atom -> LYS 161 (9) -> chain A of #1 (286) -> #1 (451) -> everything (551)
    assert out["levels"] == [["atom", 1], ["residue", 9], ["chain", 286], ["model", 451], ["all", 551]]
    assert out["textSame"], out["text"]
    # (a chain's backbone: a few terms - runs of residues with the same atoms -, not one per residue)
    assert out["bbSame"] and len(out["bbText"].split(", ")) <= 4, out["bbText"]
    assert out["text"] == "#1/A:155-158, #2/A-2:3, #1/A:161@CE,NZ"
    assert out["textOne"] == "/A:161@NZ"
    assert out["objects"] == [[0, 286, 451], [1, 50, 100]]
    assert out["simple"][0] == {"objects": None, "chains": ["A"], "residues": ["161"], "atoms": ["NZ"], "keyword": None, "not": False}
    assert out["simple"][1] == {"objects": [0, 1], "chains": ["A", "B"], "residues": ["10-20"], "atoms": None, "keyword": None, "not": False}
    assert out["simple"][2]["not"] is True and out["simple"][2]["chains"] == ["A"]
    assert out["simple"][3]["keyword"] == "protein"
    assert out["simple"][4] is None
    assert out["atomic"] == [True, False, True, False, True, True]


ERRORS = [
    ("/A:xyz!", "command"), ("within of :ATP", "command"), ("(/A or /B", "command"), ("/A and", "command"),
    ("A", "command"), ("$nothere", "command"), ("q < 0.5", "command"), ("element", "command"), ("#0", "command"),
]


def test_plain_errors():
    r = subprocess.run([NODE, "-e", HARNESS, os.path.join(WEB, "studiosel.js"), json.dumps(ERRORS), "[]"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    rows = json.loads(r.stdout)["rows"]
    for (text, _), row in zip(ERRORS, rows):
        assert "err" in row, (text, row)
        assert len(row["err"]) < 200 and "undefined" not in row["err"], row["err"]


# ---------------------------------------------------------------------------------------------- old specs unchanged
# The scene's reader and the command line's parser as they were before the grammar (web/ssviewsel.js select and
# web/studiocmd.js parseSpec / toSelect of origin/main f1e9ba52a, kept here as the reference): every text of the older
# forms selects the same residues now, and every command specification without atoms gives the same Studio text.
OLD = r"""
const G = {PROTEIN: 0, NUCLEIC: 1, WATER: 2, ION: 3, SUGAR: 4, LIGAND: 5};
function numRange(a, ac, b, bc) {
  const up = x => String(x || '').toUpperCase(), TOP = '\uffff';
  const lo = [+a, up(ac)], hi = b != null ? [+b, up(bc) || TOP] : [+a, up(ac) || TOP];
  const le = (x, y) => x[0] < y[0] || (x[0] === y[0] && x[1] <= y[1]);
  const [A, B] = le(lo, hi) ? [lo, hi] : [[hi[0], hi[1] === TOP ? '' : hi[1]], [lo[0], lo[1] || TOP]];
  return num => { const t = /^\s*(-?\d+)\s*([A-Za-z]?)/.exec(String(num)); if (!t) return false; const k = [+t[1], up(t[2])]; return le(A, k) && le(k, B); };
}
function within(T, mask, d) {
  const R = T.residues, n = R.key.length, out = new Uint8Array(n), X = T.xyz, ap = T.apix || 1, dv = d / ap;
  const M = []; for (let i = 0; i < T.n_atoms; i++) if (mask[T.res[i]]) M.push(i);
  for (let i = 0; i < T.n_atoms; i++) { const r = T.res[i]; if (out[r]) continue;
    for (const j of M) { const dx = X[3 * i] - X[3 * j], dy = X[3 * i + 1] - X[3 * j + 1], dz = X[3 * i + 2] - X[3 * j + 2]; if (dx * dx + dy * dy + dz * dz <= dv * dv) { out[r] = 1; break; } } }
  return out;
}
function oldSelect(T, K, iface, text, object = null) {
  const R = T.residues, n = R.key.length, out = new Uint8Array(n), kinds = K.k;
  const ng = /^\s*~\s*([^]*)$/.exec(String(text || ''));
  if (ng) { const s = oldSelect(T, K, iface, ng[1], object); for (let r = 0; r < n; r++) out[r] = !s[r] && (object == null || R.obj[r] === object) ? 1 : 0; return out; }
  for (let item of String(text || '').split(',')) {
    item = item.trim(); if (!item) continue;
    let obj = object;
    const mw = /^(?:within|near)\s+([\d.]+)\s+(?:of\s+)?(.+)$/i.exec(item);
    if (mw) { const near = within(T, oldSelect(T, K, iface, mw[2], object), +mw[1]); for (let r = 0; r < n; r++) if (near[r]) out[r] = 1; continue; }
    const m0 = /^#(\d+)(?:\/(.*))?$/.exec(item);
    if (m0) { obj = +m0[1] - 1; item = (m0[2] ?? 'all').trim(); }
    const inObj = r => obj == null || R.obj[r] === obj;
    const low = item.toLowerCase();
    let test = null;
    if (low === 'all' || low === '*' || low === '') test = () => true;
    else if (low === 'protein') test = r => kinds[r] === G.PROTEIN;
    else if (low === 'nucleic') test = r => kinds[r] === G.NUCLEIC;
    else if (low === 'ligands' || low === 'ligand') test = r => kinds[r] === G.LIGAND || kinds[r] === G.ION || kinds[r] === G.SUGAR || K.sugar[r];
    else if (low === 'waters' || low === 'water') test = r => kinds[r] === G.WATER;
    else if (low === 'ions' || low === 'ion') test = r => kinds[r] === G.ION;
    else if (low === 'glycans' || low === 'glycan' || low === 'sugars' || low === 'sugar') test = r => !!K.sugar[r];
    else if (low === 'glycosites' || low === 'glycosylation') test = r => !!K.site[r];
    else if (low === 'peptides' || low === 'peptide') test = r => !!K.peptide[r];
    else if (low === 'interface') test = r => !!iface[r];
    else {
      const m = /^([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?|\*)(?::(-?\d+)([A-Za-z]?)(?:\s*-\s*(-?\d+)([A-Za-z]?))?)?$/.exec(item);
      const mn = /^([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?|\*):([A-Za-z][A-Za-z0-9]{0,3})$/.exec(item);
      if (m) { const ch = m[1], inRange = m[2] == null ? null : numRange(m[2], m[3], m[4], m[5]); test = r => (ch === '*' || R.chain0[r] === ch) && (!inRange || inRange(R.num[r])); }
      else if (mn) test = r => (mn[1] === '*' || R.chain0[r] === mn[1]) && String(R.name[r]).toUpperCase() === mn[2].toUpperCase();
    }
    if (!test) continue;
    for (let r = 0; r < n; r++) if (inObj(r) && test(r)) out[r] = 1;
  }
  return out;
}
const KEYWORDS = {all: 'all', protein: 'protein', ligand: 'ligands', ligands: 'ligands', solvent: 'waters', water: 'waters',
  waters: 'waters', nucleic: 'nucleic', sel: 'sel', ions: 'ions', ion: 'ions', glycan: 'glycans', glycans: 'glycans', sugar: 'glycans',
  sugars: 'glycans', glycosites: 'glycosites', peptide: 'peptides', peptides: 'peptides', interface: 'interface'};
function oldParseSpec(text) {
  const s = String(text || '').trim();
  if (!s) return null;
  if (s.startsWith('~')) { const inner = oldParseSpec(s.slice(1)); if (!inner || inner.not) throw new Error('~'); if (inner.keyword === 'all') throw new Error('~all'); return Object.assign(inner, {not: true}); }
  const low = s.toLowerCase();
  if (Object.hasOwn(KEYWORDS, low)) return {objects: null, chains: null, residues: null, atoms: null, keyword: KEYWORDS[low]};
  const m = /^(?:#([\d,\-]+))?(?:\/([A-Za-z0-9,\-]+))?(?::([A-Za-z0-9,\-]+))?(?:@([A-Za-z0-9'*,"]+))?$/.exec(s);
  if (!m || !(m[1] || m[2] || m[3] || m[4])) throw new Error('not a spec');
  const list = x => x.split(',').filter(Boolean);
  let objects = null;
  if (m[1]) { objects = []; for (const p of list(m[1])) { const r = /^(\d+)(?:-(\d+))?$/.exec(p); if (!r) throw new Error('model'); const a = +r[1], b = r[2] ? +r[2] : a; for (let k = Math.min(a, b); k <= Math.max(a, b); k++) objects.push(k - 1); } }
  const residues = m[3] ? list(m[3]) : null;
  for (const r of residues || []) if (!/^(-?\d+[A-Za-z]?(-\-?\d+[A-Za-z]?)?|[A-Za-z][A-Za-z0-9]{0,3})$/.test(r)) throw new Error('residues');
  return {objects, chains: m[2] ? list(m[2]) : null, residues, atoms: m[4] ? list(m[4]) : null, keyword: null};
}
function oldToSelect(sp) {
  if (!sp) return '';
  if (sp.not) return '~' + oldToSelect(Object.assign({}, sp, {not: false}));
  if (sp.keyword) return sp.keyword === 'all' ? '' : sp.keyword;
  const objs = sp.objects || [null], chains = sp.chains || (sp.residues ? ['*'] : [null]), out = [];
  for (const o of objs) { const pre = o == null ? '' : `#${o + 1}`;
    for (const c of chains) { if (!sp.residues) out.push(c == null ? pre : (pre ? pre + '/' : '') + c); else for (const r of sp.residues) out.push((pre ? pre + '/' : '') + `${c}:${r}`); } }
  return out.filter(Boolean).join(', ');
}
"""

LEGACY_TEXTS = ["all", "*", "A", "B", "C", "A, B", "A:155-164", "A:161", "A:165", "A:165A", "A:164-166", "A:166-164",
                "A:155 - 164", "*:ATP", "A:ATP", "*:lys", "#1", "#2", "#1/A", "#2/A", "#1/A:161", "#1/protein", "#1/*:ATP",
                "#2/A-2", "A-2", "A-2:3-5", "protein", "nucleic", "ligand", "ligands", "water", "waters", "ion", "ions",
                "glycan", "glycans", "sugar", "glycosites", "glycosylation", "peptide", "peptides", "interface",
                "~A", "~A, B", "~protein", "~#1", "within 4 of *:ATP", "within 5 of A:161", "near 8 A:161",
                "within 4 of A:ATP, B", "A:151-153, A:160, #2/A:1-2", "A:-5--2", "C:1-3", "B:701", "B:NAG"]
CMD_SPECS = ["#1", "#1,3", "#1-2/A", "/A,B", "#1/A:100-120,130", ":ATP", ":10-20", "protein", "all", "ligand", "solvent",
             "~/A", "~/A,B", "~protein", "~#1", "/A-2", "#2/A-2:3", "/A:165A", "/A:-5--2", "nucleic", "sel", "ions",
             "glycans", "interface", "peptides", ":LYS,SER", "/A:151,153-155"]


def test_old_specs_select_what_they_did():
    js = OLD + HARNESS.split("const cases = JSON.parse")[0].replace("const SEL = require(process.argv[1]);", "const SEL = require(process.argv[1]);") + r"""
const C = require(process.argv[2]);
const Kold = {k: Uint8Array.from(kinds), sugar: Uint8Array.from(sugar), site: Uint8Array.from(site), peptide: Uint8Array.from(peptide)};
const texts = JSON.parse(process.argv[3]), specs = JSON.parse(process.argv[4]);
const rows = texts.map(t => { const a = oldSelect(T, Kold, iface, t), b = SEL.residuesOf(t, M); return [t, a.reduce((x, y) => x + y, 0), b.reduce((x, y) => x + y, 0), a.every((v, r) => v === b[r])]; });
const cmd = specs.map(t => [t, oldToSelect(oldParseSpec(t)), C.toSelect(C.parseSpec(t))]);
console.log(JSON.stringify({rows, cmd}));
"""
    r = subprocess.run([NODE, "-e", js, os.path.join(WEB, "studiosel.js"), os.path.join(WEB, "studiocmd.js"),
                        json.dumps(LEGACY_TEXTS), json.dumps(CMD_SPECS)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert not [x for x in out["rows"] if not x[3]], [x for x in out["rows"] if not x[3]]
    assert sum(x[1] > 0 for x in out["rows"]) >= 45          # (the texts do select something: the check is not empty)
    assert not [x for x in out["cmd"] if x[1] != x[2]], [x for x in out["cmd"] if x[1] != x[2]]


def test_scene_keeps_the_selection():
    """The scene's spec holds the selection (viewspec "selection"): the grammar's texts pass, text that is no selection
    (a tag) is refused, and the spec normalises to itself with it."""
    import pytest
    from celeris import viewspec
    base = {"objects": [{"model": {"path": "models/pair.pdb"}}]}
    for t in ["/A:161@NZ", "(/A or /B) and backbone", "within 5 of :ATP and not :ATP", "b > 60 & protein", '$"active site"',
              "A:30-40, ~B", "#1-2/A-*:100A-120", "plddt<=70"]:
        sp = viewspec.normalize(dict(base, selection=t))
        assert sp["selection"] == t and viewspec.normalize(sp) == sp
    assert viewspec.normalize(base)["selection"] == ""
    with pytest.raises(ValueError, match="selection"):
        viewspec.normalize(dict(base, selection="<script>"))
    assert viewspec.normalize(dict(base, selection="<img src=x>"), strict=False)["selection"] == ""
    sp = viewspec.normalize(dict(base, reps=[{"select": "/A:161@NZ", "color": "#ff0000"}]))
    assert sp["reps"][0]["select"] == "/A:161@NZ"
    long = ", ".join(f"/A:{k}@N,CA" for k in range(1, 3000))            # (a large selection's atoms: kept whole)
    assert viewspec.normalize(dict(base, selection=long))["selection"] == long


def test_command_lines_read_as_commands_or_sentences():
    """A command whose and / or / of lie inside its selections is a command (select /A and /B intersects), as is one
    that ends inside a selection (refused with the reason); sentences stay sentences; closing a model renumbers the
    selection texts through the grammar (#2,3/A -> #1,2/A, a part of the closed model alone -> #0, gone)."""
    js = r"""
const SE = require(process.argv[1]), C = require(process.argv[2]);
const lines = JSON.parse(process.argv[3]);
const sp = {objects: [{type: 'model'}, {type: 'model'}, {type: 'model'}], reps: [{select: '#2,3/A', color: '#ff0000'}, {select: '#1-3/A'},
  {select: '#1/A:10'}, {select: 'A:10'}], labels: [], distances: [], selection: '#2/B:5 or #1/A', selections: {select: '#3/A', s2: '#1/A'}};
const ctx = {spec: () => sp, objects: () => sp.objects, change: fn => fn(sp), select: () => {}};
C.run('close #1', ctx).then(() => console.log(JSON.stringify({sentence: lines.map(l => SE.isSentence(l)), reps: sp.reps.map(e => e.select),
  selection: sp.selection, selections: sp.selections})));
"""
    lines = ["select /A and /B", "select within 5 of :ATP", "select /A and", "select protein and", "color /A or /B and helix red",
             "show residues within 5 of the ligand", "color chain A by distance from chain B", "fade /A to grey", "hide /A; show /B",
             "color the ligand red", "select chain A and chain B"]
    r = subprocess.run([NODE, "-e", js, os.path.join(WEB, "studiosentence.js"), os.path.join(WEB, "studiocmd.js"), json.dumps(lines)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["sentence"] == [False] * 5 + [True] * 6, list(zip(lines, out["sentence"]))
    assert out["reps"] == ["#1,2/A", "#1,2/A", "A:10"]
    assert out["selection"] == "#1/B:5 or #0/A" and out["selections"] == {"select": "#2/A", "s2": "#0/A"}


def test_text_of_insertion_codes_in_order():
    """Residues 10, 10A, 10B, 11 in that order make one run; out of order (10B before 10A) they do not, and every text
    selects exactly its atoms again."""
    js = r"""
const SEL = require(process.argv[1]);
function scene(nums) {
  const names = ['N', 'CA', 'C', 'O', 'CB'], at = [];
  nums.forEach((n, r) => names.forEach(a => at.push([r, a])));
  const T = {n_atoms: at.length, apix: 1, xyz: new Float32Array(3 * at.length), name: at.map(a => a[1]), element: at.map(a => a[1][0]),
    res: Int32Array.from(at.map(a => a[0])), residues: {key: nums.map(String), obj: new Uint8Array(nums.length), chain0: nums.map(() => 'A'),
    num: nums, name: nums.map(() => 'ALA')}};
  return SEL.fromTrace(T, {kinds: new Uint8Array(nums.length), ss: () => new Uint8Array(nums.length)});
}
const out = [];
for (const nums of [['9', '10', '10A', '10B', '11', '12'], ['9', '10', '10B', '10A', '11', '12']]) {
  const M = scene(nums);
  for (const t of ['@CA', ':10-11', ':10-11@CA,CB']) { const s = SEL.evaluate(t, M), x = SEL.textOf(s, M, {models: 1}); out.push([t, x, SEL.evaluate(x, M).equals(s)]); }
}
console.log(JSON.stringify(out));
"""
    r = subprocess.run([NODE, "-e", js, os.path.join(WEB, "studiosel.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert all(x[2] for x in out), out
    assert out[0][1] == "/A:9-12@CA" and len(out[3][1].split(", ")) > 1, out
