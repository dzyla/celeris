# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's colour model (studio-colours; web/studiocolour.js, celeris/studio_colour.py): the commands'
effect on a scene (node, test_studiocmd's stand-in for the page), each residue scheme and the atom colours computed on a
stand-in trace, themes and the readable stack, the sentences, the spec's round trips, refusals and older scenes left as
they were, the user's theme file and its routes, and the Colours tab in a browser (SwiftShader) on a binding-site
fragment of PDB 1ATP (kinase chain E, inhibitor peptide chain I, ATP, two Mn ions, waters): a chain's colour picked,
a palette applied and dropped on the chains, an element table, waters within d of the ligand, the residue-type scheme,
a saved theme applied again - each logged as its command."""
import json
import os
import re
import shutil
import subprocess

import pytest

import jsparts
from test_studiocmd import CTX, NODE, WEB

DATA = os.path.join(os.path.dirname(__file__), "data", "frag_atp_site.pdb")
need_node = pytest.mark.skipif(NODE is None, reason="needs node")

# a stand-in trace: chain A Lys Asp Ser Ala Phe Gly along x, chain B Leu Val beside A:2-A:4, an ATP far above, a water
# below, a zinc ion (apix 1: voxels are A)
TRACE = r"""
const G = require(process.argv[3]), SC = require(process.argv[4]);
const RES = [['A', 1, 'LYS'], ['A', 2, 'ASP'], ['A', 3, 'SER'], ['A', 4, 'ALA'], ['A', 5, 'PHE'], ['A', 6, 'GLY'], ['B', 1, 'LEU'], ['B', 2, 'VAL'],
  ['A', 101, 'ATP'], ['A', 201, 'HOH'], ['A', 301, 'ZN']];
function trace() {
  const atoms = [];
  RES.forEach(([c, n, nm], r) => {
    const x0 = c === 'A' ? 3.8 * Math.min(r, 5) : 3.8 * 2 + (r - 6) * 3.8, y0 = c === 'B' ? 3.5 : 0, z0 = nm === 'ATP' ? 30 : nm === 'HOH' ? -6 : nm === 'ZN' ? 12 : 0;
    const names = nm === 'HOH' ? [['O', 'O']] : nm === 'ZN' ? [['ZN', 'ZN']] : nm === 'ATP' ? [['PG', 'P'], ['O1G', 'O'], ["C1'", 'C'], ['N9', 'N']] : [['N', 'N'], ['CA', 'C'], ['C', 'C'], ['O', 'O'], ['CB', 'C']];
    names.forEach(([a, e], j) => atoms.push({r, a, e, x: x0 + 0.6 * j, y: y0 + (j % 2) * 0.8, z: z0 + (j % 3) * 0.5}));
  });
  return {n_atoms: atoms.length, apix: 1, xyz: atoms.flatMap(a => [a.x, a.y, a.z]), element: atoms.map(a => a.e), name: atoms.map(a => a.a),
    res: atoms.map(a => a.r), bonds: [], ca: atoms.map((a, i) => (a.a === 'CA' ? i : -1)).filter(i => i >= 0),
    residues: {key: RES.map(([c, n, nm]) => `${c}:${n}:${nm}`), chain: RES.map(x => x[0]), chain0: RES.map(x => x[0]), num: RES.map(x => String(x[1])),
      name: RES.map(x => x[2]), obj: RES.map(() => 0), entity: RES.map(x => (x[0] === 'A' ? 1 : 2))}};
}
const T = trace(), K = G.kinds(T);
const sel = t => { const m = new Uint8Array(RES.length); RES.forEach(([c, n, nm], r) => { if (t === 'ligands' ? nm === 'ATP' : t === 'B' ? c === 'B' : t === 'A' ? c === 'A' : false) m[r] = 1; }); return m; };
const CHC = {A: [60, 207, 224], B: [242, 179, 61]};
const env = o => Object.assign({kinds: K, select: sel, chainColour: r => CHC[T.residues.chain[r]], table: null, from: '', range: null, object: 0}, o || {});
const at = (by, o) => { const m = SC.scheme(by, T, env(o)); return {cols: RES.map((x, r) => { const c = m.at(r); return c ? SC.toHex(c) : null; }), legend: m.legend || null, warn: m.warn || null}; };
"""


def node(body, data=None):
    src = CTX + TRACE + f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
                        "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js"),
                        os.path.join(WEB, "modelgeom.js"), os.path.join(WEB, "studiocolour.js")],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@need_node
def test_commands_change_the_scene():
    got = node("return await runAll(D.lines);", dict(lines=[
        "color byrestype", "color #2 bydistance from ligand range 0,15", "color /A clustal", "color carbons grey",
        "color ligand carbons yellow", "color /B like /A", "color sel lighten 0.4", "color #1 palette tol_vibrant reverse",
        "palette greys shuffle 7", "color resname ARG #123456", "elements table cpk", "elements color N blue fe #e06633",
        "waters near ligand within 4 style dots", "ions size ionic color #8a8ad0", "fade /A amount 0.6 to grey",
        "theme save fig", "color #1 bychain", "theme apply fig", "color delete 1", "color /B byburial range 0.3,1"]))
    sp, out = got["sp"], got["out"]
    assert [o[0] for o in out] == ["ok"] * len(out), out
    o0, o1 = sp["objects"][0], sp["objects"][1]
    # (a model's own palette colours its chains: color #1 palette ... made #1 by chain again)
    assert o0["color_by"] == "chain" and o0["chain_colors"] == "tol_vibrant" and o0["palette_order"] == "reverse"
    assert o1["color_by"] == "distance" and o1["color_from"] == "ligands" and o1["color_range"] == [0, 15]
    col = sp["coloring"]
    assert col["elements"] == {"carbon": "#808080", "table": "cpk", "colors": {"N": "#0000ff", "FE": "#e06633"}}
    assert col["waters"] == {"show": "near", "near": "ligands", "within": 4, "style": "dots"}
    assert col["ions"] == {"size": "ionic", "color": "#8a8ad0"} and col["residue_colors"] == {"ARG": "#123456"}
    assert col["order"] == "shuffle:7" and sp["chain_colors"] == "greys"
    assert col["fade"] == {"select": "A", "amount": 0.6, "to": "grey"}
    layers = [{k: v for k, v in e.items() if k != "style"} for e in sp["reps"]]
    # (theme apply put back the theme's layers; color delete 1 then removed the first: the clustal layer)
    assert layers == [{"select": "ligands", "carbon": "#ffff00"}, {"select": "B", "color": "#3ccfe0"},
                      {"select": "A:5", "adjust": {"op": "lighten", "amount": 0.4}},
                      {"select": "B", "color_by": "burial", "color_range": [0.3, 1]}], layers
    assert sp["themes"]["fig"]["models"][0] == {"color_by": "chain", "chain_colors": "tol_vibrant", "palette_order": "reverse"}
    assert "fig" in out[-3][1] and "removed" in out[-2][1]


@need_node
def test_plain_refusals():
    got = node("return await runAll(D.lines);", dict(lines=[
        "color bydistance", "color byrestype from ligand", "color like /A", "color /A like", "color carbons", "color #1/A palette pastel",
        "color #1 palette nosuch", "elements table nosuch", "elements color X1 red", "waters within 5", "waters style blobs",
        "ions size huge", "fade /A to purple", "theme apply nosuch", "theme save ../x", "color delete 3", "palette nosuch", "color /A lighten lots"]))
    out = got["out"]
    assert [o[0] for o in out] == ["err"] * len(out), out
    msgs = [o[1] for o in out]
    assert "from what" in msgs[0] and "for color bydistance" in msgs[1] and "name what to colour" in msgs[2]
    assert "whole models" in msgs[5] and "no theme 'nosuch'" in msgs[13] and "colour layer" in msgs[15]


@need_node
def test_schemes_on_a_stand_in_trace():
    """Each residue scheme's colours on the stand-in trace (residue 0 .. 10: A1 LYS .. A6 GLY, B1 LEU, B2 VAL, ATP,
    HOH, ZN)."""
    got = node("""
      const out = {};
      for (const by of SC.OWN) out[by] = at(by, by === 'distance' ? {from: 'ligands'} : by === 'resname' ? {table: {LYS: '#010203'}} : null);
      T.residues.name[1] = 'MSE'; out.mse = [at('resname', {table: {MSE: '#0a0b0c'}}).cols[1], at('resname', {table: {MET: '#0d0e0f'}}).cols[1]]; T.residues.name[1] = 'ASP';
      out.nofrom = at('distance', {from: 'B', range: [0, 10]});
      out.bad = at('distance', {from: 'nothing'});
      const B = SC.burial(T, K, G.WATER);
      out.burial_values = Array.from(B.burial).map(v => (isNaN(v) ? null : +v.toFixed(3)));
      out.points = B.points;
      return out;""")
    rt = got["restype"]["cols"]
    assert rt[:6] == ["#3b6fd8", "#d64541", "#3fa65a", "#c9cdd3", "#9b6bc9", "#e89a3c"] and rt[8:] == [None, None, None]
    assert [e["label"].split(" (")[0] for e in got["restype"]["legend"]["entries"]] == ["Positive", "Negative", "Polar", "Hydrophobic", "Aromatic", "Special"]
    assert got["clustal"]["cols"][:6] == ["#f01505", "#c048c0", "#15c015", "#80a0f0", "#80a0f0", "#f09048"]
    assert got["resname"]["cols"][:3] == ["#010203", "#a00042", "#ff7042"]          # (the scene's table over the default)
    assert got["mse"] == ["#0a0b0c", "#0d0e0f"]                                    # (a modified residue: its own entry, else its parent's)
    # contacts: A2 - A4 touch chain B (B's colour), B1 / B2 touch A; A1, A6 none (paler A)
    ct = got["contact"]["cols"]
    assert ct[1:4] == ["#f2b33d"] * 3 and ct[6:8] == ["#3ccfe0"] * 2 and ct[0] == ct[5] != "#3ccfe0" and ct[9] is None
    assert got["contact"]["legend"]["kind"] == "swatches"
    # burial: the lone glycine at the end exposed, the packed middle buried; ligands and waters without a maximum: none
    bv = got["burial_values"]
    assert bv[5] < 0.1 and min(bv[1:5]) > 0.3 and bv[8] is None and bv[9] is None and got["points"] == 48
    # distance from the ligand: the ligand at the near end (red), the protein far (blue end), the water none
    d = got["distance"]["cols"]
    assert d[8] == "#c9362b" and d[0] == "#4a6fa8" and d[9] is None and got["distance"]["legend"]["unit"] == "Å"
    assert got["nofrom"]["cols"][6] == "#c9362b" and got["nofrom"]["cols"][2] != "#c9362b"
    assert got["bad"]["warn"] and "names no residue" in got["bad"]["warn"]
    # depth: the ATP far above lies at the top of the ramp; alternate: odd residues a shade of their chain's colour
    assert got["depth"]["cols"][8] == "#f4e626" and got["depth"]["cols"][9] is None
    alt = got["alternate"]["cols"]
    assert alt[0] == alt[2] == "#3ccfe0" and alt[1] == alt[3] != "#3ccfe0" and alt[6] == "#f2b33d" and alt[7] != "#f2b33d"


@need_node
def test_atom_colours_waters_and_ions():
    got = node("""
      const R3 = new Uint8Array(3 * RES.length).fill(100), hx = (a, i) => SC.toHex(Array.from(a.slice(4 * i, 4 * i + 3)));
      const idx = (r, nm) => T.res.findIndex((x, i) => x === r && T.name[i] === nm);
      const none = SC.atomColours(T, {res: R3, coloring: {}, carbon: null, fade: null, kinds: K});
      const cpk = SC.atomColours(T, {res: R3, coloring: {elements: {table: 'cpk', colors: {O: '#00ff00'}}}, carbon: null, fade: null, kinds: K});
      const carbon = new Int32Array(RES.length); carbon[8] = 1 + 0xffff00;
      const lay = SC.atomColours(T, {res: R3, coloring: {elements: {carbon: '#808080'}, waters: {color: '#0000ff'}, ions: {color: '#ff00ff'}}, carbon, fade: null, kinds: K});
      const solo = new Uint8Array(RES.length); solo[9] = 1;
      const so = SC.atomColours(T, {res: R3, coloring: {}, carbon: null, solo, fade: null, kinds: K});
      const keep = new Uint8Array(RES.length); keep[0] = 1;
      const fade = SC.atomColours(T, {res: R3, coloring: {}, carbon: null, fade: {keep, amount: 0.5, to: [255, 255, 255]}, kinds: K});
      const WI = SC.waterIonDisplay(T, {waters: {show: 'near', near: 'ligands', within: 5, style: 'dots', size: 2}, ions: {size: 'ionic'}}, K, sel, (TT, m, dd) => { const o = new Uint8Array(RES.length); o[9] = 1; return o; });
      const W0 = SC.waterIonDisplay(T, {waters: {show: 'none'}}, K, sel, null), W1 = SC.waterIonDisplay(T, {}, K, sel, null);
      // modelview's VDW_R (the radii the balls are drawn with) and this file's copy
      const mvsrc = D.modelview;
      const m = /const VDW_R = (\\{[^}]*\\})/.exec(mvsrc), mvR = Function('return ' + m[1])();
      return {none, N: hx(cpk, idx(0, 'N')), O: hx(cpk, idx(0, 'O')), C: hx(cpk, idx(0, 'CA')), alpha: cpk[3],
        cA: hx(lay, idx(0, 'CA')), cLig: hx(lay, idx(8, "C1'")), wat: hx(lay, idx(9, 'O')), zn: hx(lay, idx(10, 'ZN')), nLig: hx(lay, idx(8, 'N9')),
        soloW: hx(so, idx(9, 'O')), soloZn: hx(so, idx(10, 'ZN')), fKeep: hx(fade, idx(0, 'N')), fOther: hx(fade, idx(1, 'CA')),
        wi: {code: Array.from(WI.code), scale: Array.from(WI.scale).map(v => +v.toFixed(3))}, w0: Array.from(W0.code), w1: W1,
        vdw: JSON.stringify(mvR) === JSON.stringify(SC.VDW_R), zn_ionic: +(SC.IONIC.ZN / SC.VDW_R.ZN).toFixed(3)};""", {"modelview": jsparts.source("modelview.js")})
    assert got["none"] is None                                    # (nothing set: modelview's own rule, unchanged)
    assert (got["N"], got["O"], got["C"], got["alpha"]) == ("#8f8fff", "#00ff00", "#646464", 255)
    assert got["cA"] == "#808080" and got["cLig"] == "#ffff00" and got["nLig"] == "#4f7dff"   # (a carbon layer; N by the default table)
    assert got["wat"] == "#0000ff" and got["zn"] == "#ff00ff"
    assert got["soloW"] == "#646464" and got["soloZn"] != "#646464"         # (a layer of waters alone: the water's atom)
    assert got["fKeep"] == "#4f7dff" and got["fOther"] == "#b2b2b2"           # (kept; faded half toward white)
    assert got["wi"]["code"][9] == 2 and got["wi"]["code"][10] == 3 and got["wi"]["code"][0] == -1
    assert got["wi"]["scale"][9] == 0.9 and got["wi"]["scale"][10] == got["zn_ionic"] == 0.532
    assert got["w0"][9] == 4 and got["w1"] is None and got["vdw"]


@need_node
def test_palettes_order_themes_and_stack():
    got = node("""
      const L = ['a', 'b', 'c', 'd', 'e'];
      const sp = scene(); sp.objects[0].color_by = 'restype'; sp.objects[0].chain_colors = 'tol_light';
      sp.coloring = {elements: {table: 'jmol'}, fade: {select: 'A', amount: 0.5, to: 'background'}};
      sp.reps = [{select: 'ligands', style: 'keep', carbon: '#ffff00'}, {select: 'A', style: 'sticks'}, {select: 'B', style: 'keep', color: '#ff0000'}];
      const th = SC.themeOf(sp);
      const other = scene(); other.reps = [{select: 'C', style: 'keep', color: '#00ff00'}, {select: 'A', style: 'ball'}];
      SC.applyTheme(other, th);
      return {rev: SC.orderList(L, 'reverse'), sh1: SC.orderList(L, 'shuffle:7'), sh2: SC.orderList(L, 'shuffle:7'), sh3: SC.orderList(L, 'shuffle:8'),
        th, other, stack: SC.stack(sp, i => 'm' + i).map(x => [x.kind, x.text, x.del || null]),
        names: SC.NAMES, adj: ['lighten', 'darken', 'desaturate', 'saturate'].map(op => SC.toHex(SC.adjust([200, 80, 40], op, 0.5)))};""")
    assert got["rev"] == ["e", "d", "c", "b", "a"] and got["sh1"] == got["sh2"] != got["sh3"] and sorted(got["sh1"]) == ["a", "b", "c", "d", "e"]
    th = got["th"]
    assert th["coloring"] == {"elements": {"table": "jmol"}} and th["models"][0] == {"color_by": "restype", "chain_colors": "tol_light"}
    assert [x["select"] for x in th["layers"]] == ["ligands", "B"]           # (colour layers only, the display layer not)
    o = got["other"]
    assert o["objects"][0]["color_by"] == "restype" and o["coloring"] == {"elements": {"table": "jmol"}}
    assert o["reps"] == [{"select": "A", "style": "ball"}, {"select": "ligands", "style": "keep", "carbon": "#ffff00"},
                         {"select": "B", "style": "keep", "color": "#ff0000"}]
    st = got["stack"]
    assert st[0] == ["base", "#1 m0: by residue type", None] and ["scene", "Elements: Jmol", "elements reset"] in st
    assert ["layer", "1. ligands: carbons #ffff00", "color delete 1"] in st and ["layer", "2. B: #ff0000", "color delete 2"] in st
    assert st[-1][0] == "modifier" and st[-1][2] == "fade off"
    assert "tol_light" in got["names"] and "greys" in got["names"] and "magma" in got["names"]
    assert got["adj"] == ["#e4a894", "#642814", "#a06450", "#dc4614"]        # (HSL: saturation halved / halfway to 1)


@need_node
def test_sentences_translate_and_run():
    """Users' sentences for the colour model -> precise commands, which run."""
    want = {
        "colour waters blue": ["color solvent blue"],
        "colour the carbons grey": ["color carbons gray"],
        "colour chain A like chain B": ["color /A like /B"],
        "make the ligand's carbons yellow": ["color ligand carbons yellow"],
        "colour everything by residue type": ["color byrestype"],
        "colour chain B by clustal": ["color /B clustal"],
        "colour everything by distance from the ligand": ["color bydistance from ligand"],
        "colour chain A by distance from chain B": ["color /A bydistance from /B"],
        "colour everything by distance from the centre": ["color bydepth"],
        "colour everything by burial": ["color byburial"],
        "colour everything by contacts": ["color bycontact"],
        "use the cpk element colours": ["elements table cpk"],
        "show waters near the ligand": ["waters near ligand within 5"],
        "show waters within 4 Å of the ligand": ["waters near ligand within 4"],
        "fade everything except chain A": ["fade /A"],
        "fade everything but the ligand by 80%": ["fade ligand amount 0.8"],
        "save the colour theme as figure": ["theme save figure"],
    }
    S = os.path.join(WEB, "studiosentence.js")
    body = """
      const S = require(D.S), info = {objects: [{type: 'model'}, {type: 'model'}, {type: 'map'}], kinds: new Set(['protein', 'ligand', 'water', 'ion']),
        chains: ['A', 'B'], selection: true, colour: () => null};
      const out = {};
      for (const s of Object.keys(D.want)) {
        const p = S.parse(s, info);
        if (!p.commands) { out[s] = ['ERR', p.error]; continue; }
        const sp = scene(), c = ctxOf(sp, []), errs = [];
        for (const l of p.commands) { try { await C.run(l, c); } catch (e) { errs.push(l + ': ' + e.message); } }
        out[s] = [p.commands, errs];
      }
      return out;"""
    got = node(body, dict(want=want, S=S))
    for s, cmds in want.items():
        assert got[s][0] == cmds, (s, got[s])
        assert got[s][1] == [], (s, got[s])


def test_spec_round_trips_refusals_and_older_scenes():
    from celeris import studio, viewspec
    full = {"version": viewspec.SPEC_VERSION, "objects": [
        {"model": {"path": "models/x.pdb"}, "color_by": "distance", "color_from": "ligands", "chain_colors": "tol_light", "palette_order": "shuffle:5"},
        {"model": {"path": "models/y.pdb"}, "color_by": "restype"}],
        "reps": [{"select": "ligands", "style": "keep", "carbon": "#FFFF00"}, {"select": "A", "style": "keep", "adjust": {"op": "lighten", "amount": 0.3}},
                 {"select": "B", "style": "keep", "color_by": "distance", "color_from": "A:161", "color_range": [0, 12]}],
        "chain_colors": "greys",
        "coloring": {"elements": {"table": "cpk", "carbon": "#909090", "colors": {"n": "#3050F8"}},
                     "waters": {"show": "near", "near": "ligands", "within": 4, "style": "dots", "size": 0.8, "color": "#7FB2E5"},
                     "ions": {"size": "ionic", "color": "#8a8ad0"}, "residue_colors": {"arg": "#123456"}, "order": "reverse",
                     "fade": {"select": "A", "amount": 0.6, "to": "grey"}},
        "themes": {"fig 1": {"chain_colors": "okabe_ito", "coloring": {"elements": {"table": "jmol"}}, "models": [{"color_by": "restype"}],
                             "layers": [{"select": "ligands", "style": "keep", "carbon": "#ffff00"}]}}}
    sp = viewspec.normalize(full)
    assert viewspec.normalize(sp) == sp and viewspec.normalize(studio.compact(sp)) == sp
    assert sp["coloring"]["elements"] == {"table": "cpk", "carbon": "#909090", "colors": {"N": "#3050f8"}}
    assert sp["coloring"]["residue_colors"] == {"ARG": "#123456"} and sp["coloring"]["waters"]["color"] == "#7fb2e5"
    assert sp["objects"][0]["palette_order"] == "shuffle:5" and sp["reps"][0]["carbon"] == "#ffff00"
    assert sp["themes"]["fig 1"]["version"] == 1 and sp["themes"]["fig 1"]["layers"][0]["carbon"] == "#ffff00"
    # defaults dropped: nothing set -> no coloring at all
    assert viewspec.normalize({"objects": [{"model": "models/x.pdb"}], "coloring": {"elements": {"table": "studio", "carbon": "model"},
                                                                                     "ions": {"size": "default"}, "waters": {"show": "layers"}}})["coloring"] is None
    bad = [
        {"coloring": {"elements": {"table": "nosuch"}}}, {"coloring": {"waters": {"show": "near", "within": 99}}},
        {"coloring": {"waters": {"within": 4}}}, {"coloring": {"fade": {"amount": 0.5}}}, {"coloring": {"order": "sideways"}},
        {"coloring": {"elements": {"colors": {"N1": "#000000"}}}}, {"coloring": {"frob": 1}},
        {"themes": {"../x": {}}}, {"themes": {"t": {"layers": [{"select": "A", "style": "sticks"}]}}},
        {"objects": [{"model": "models/x.pdb", "color_by": "distance"}]},
        {"objects": [{"model": "models/x.pdb", "palette_order": "twice"}]},
        {"reps": [{"select": "A", "style": "keep", "adjust": {"op": "blur", "amount": 0.2}}]},
        {"reps": [{"select": "A", "style": "keep", "carbon": "yellow"}]}]
    for b in bad:
        x = dict({"objects": [{"model": "models/x.pdb"}]}, **b)
        with pytest.raises(ValueError):
            viewspec.normalize(x)
    with pytest.raises(ValueError, match="belong to a Studio scene"):
        viewspec.normalize({"model": "models/x.pdb", "coloring": {"order": "reverse"}})
    # an older scene (version 12 and 13 specs without the new keys): normalised as before, compact unchanged
    for v in (12, 13):
        old = {"version": v, "objects": [{"model": "models/x.pdb", "color_by": "rainbow"}], "reps": [{"select": "A", "style": "keep", "color": "#ff0000"}],
               "chain_colors": "okabe_ito"}
        n = viewspec.normalize(old)
        assert n["coloring"] is None and n["themes"] == {}
        c = studio.compact(n)
        assert "coloring" not in c and "themes" not in c and c["reps"] == old["reps"] and c["chain_colors"] == "okabe_ito"
        assert n["objects"][0] == {k: v for k, v in viewspec.normalize(old)["objects"][0].items()}
        assert not ({"chain_colors", "palette_order", "color_from"} & set(n["objects"][0]))


def test_theme_file_and_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import access, studio_colour, webapp
    from celeris.project import Project
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "conf"))
    th = {"chain_colors": "okabe_ito", "coloring": {"elements": {"table": "cpk"}}, "models": [{"color_by": "restype"}],
          "layers": [{"select": "ligands", "style": "keep", "carbon": "#ffff00"}]}
    assert studio_colour.load_themes() == {}
    assert studio_colour.save_theme("fig", th)["name"] == "fig"
    assert studio_colour.load_themes()["fig"]["theme"]["coloring"] == {"elements": {"table": "cpk"}}
    assert os.path.isfile(tmp_path / "conf" / "studio-themes.json")
    for name, t in (("../x", th), ("ok", {"models": [{"color_by": "nosuch"}]})):
        with pytest.raises(ValueError):
            studio_colour.save_theme(name, t)
    assert studio_colour.delete_theme("fig") and not studio_colour.delete_theme("fig")
    # a themes file that cannot be read is never replaced by a save
    p = studio_colour.themes_path()
    open(p, "w", encoding="utf-8").write("{not json")
    with pytest.raises(ValueError, match="cannot be read"):
        studio_colour.save_theme("x", th)
    assert open(p, encoding="utf-8").read() == "{not json"
    os.remove(p)
    for p in ("themes/save", "themes/delete"):
        assert access.ROUTES[("POST", "/api/project/studio/" + p)].perm == "dashboard"     # (the account's file)
    prj = Project(str(tmp_path / "p"))
    H = {"x-celeris-project": prj.root}
    for view_only in (False, True):
        app = webapp.create(str(tmp_path / f"web{view_only}"), project_dir=prj.root, view_only=view_only)
        try:
            c = TestClient(app)
            r = c.post("/api/project/studio/themes/save", json={"name": "fig 2", "theme": th}, headers=H)
            if view_only:
                assert r.status_code == 403
                assert [t["name"] for t in c.get("/api/project/studio/themes", headers=H).json()["themes"]] == ["fig 2"]
            else:
                assert r.status_code == 200 and r.json()["name"] == "fig 2"
                got = c.get("/api/project/studio/themes", headers=H).json()["themes"]
                assert got[0]["name"] == "fig 2" and got[0]["theme"]["models"] == [{"color_by": "restype"}]
                assert c.post("/api/project/studio/themes/save", json={"name": "x", "theme": {"frob": 1}}, headers=H).status_code == 400
        finally:
            app.state.stop_loops(5.0)
            if app.state.stop_loops in webapp._running:
                webapp._running.remove(app.state.stop_loops)
    assert studio_colour.delete_theme("fig 2")


def _chromium():
    from test_studio import _chromium as c
    return c()


def _server(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    shutil.copy(DATA, os.path.join(prj.root, "models", "atp_site.pdb"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    return prj, app, srv, th, sock.getsockname()[1]


# residues of interest in the page: an atom's colour as the model view draws it (caps: either end's colour), a residue's
LOOK = """(q) => { const S = window.celerisStudio.scene, m = S.model, T = m.trace, R = T.residues;
  const r = R.key.findIndex((k, i) => R.chain0[i] === q.chain && String(R.num[i]) === String(q.num));
  const a = T.res.findIndex((x, i) => x === r && (!q.atom || T.name[i] === q.atom));
  const AC = S.atomColours, hx = (A, i) => '#' + [0, 1, 2].map(k => A[4 * i + k].toString(16).padStart(2, '0')).join('');
  return {r, res: S.residueColour(r), atom: AC && a >= 0 ? hx(AC, a) : null}; }"""
# the waters shown (drawn atoms of HOH residues) and those within d of the ATP
WATERS = """(d) => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, st = m.displayState, X = T.xyz, ap = T.apix || 1;
  const drawn = new Set(); for (let j = 0; j < st.caps.n; j++) for (const a of [st.caps.a0[j], st.caps.a1[j]]) if (R.name[T.res[a]] === 'HOH') drawn.add(T.res[a]);
  const lig = []; for (let i = 0; i < T.n_atoms; i++) if (R.name[T.res[i]] === 'ATP') lig.push(i);
  const near = new Set(); for (let i = 0; i < T.n_atoms; i++) { if (R.name[T.res[i]] !== 'HOH') continue;
    for (const j of lig) if (Math.hypot(X[3 * i] - X[3 * j], X[3 * i + 1] - X[3 * j + 1], X[3 * i + 2] - X[3 * j + 2]) * ap <= d) { near.add(T.res[i]); break; } }
  const all = new Set(); R.name.forEach((n, r) => { if (n === 'HOH') all.add(r); });
  return {drawn: [...drawn].sort((a, b) => a - b), near: [...near].sort((a, b) => a - b), all: all.size}; }"""


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_colours_tab_in_a_browser(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "conf"))
    prj, app, srv, th, port = _server(tmp_path)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.model && window.celerisStudio.scene.model.residues > 50")
    settle = "() => !window.celerisStudio.busy"
    log = "() => [...document.querySelectorAll('#cmdlog .in')].map(d => d.textContent)"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1280, "height": 860})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/atp_site.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.click(".tabs button[data-t=col]")
            pg.wait_for_selector("#colours #colchains tr[data-ch=I]")
            assert pg.evaluate("() => [...document.querySelectorAll('#colchains tr[data-ch]')].map(t => t.dataset.ch)") == ["E", "I"]

            def step(fn, want):
                n0 = len(pg.evaluate(log))
                fn()
                pg.wait_for_function(f"() => [...document.querySelectorAll('#cmdlog .in')].length > {n0}", timeout=30000)
                pg.wait_for_function(settle, timeout=60000)
                pg.wait_for_timeout(150)
                got = pg.evaluate(log)[n0:]
                assert got == ["› " + w for w in want], got

            # a chain's colour picked (the swatch), then a palette for the scene and one dropped on the chains
            step(lambda: pg.evaluate("() => { const x = document.querySelector('#colchains [data-chc=I]'); x.value = '#ff00ff'; x.dispatchEvent(new Event('change')); }"),
                 ["color #1/I #ff00ff"])
            assert pg.evaluate(LOOK, {"chain": "I", "num": 18})["res"] == "#ff00ff"
            step(lambda: pg.click("#colpals [data-pal=tol_bright]"), ["palette tol_bright"])
            assert pg.evaluate("() => window.celerisStudio.spec().chain_colors") == "tol_bright"
            step(lambda: pg.evaluate("""() => { const dt = new DataTransfer(); dt.setData('text/x-celeris-palette', 'okabe_ito');
                 document.querySelector('#colchains').dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true})); }"""),
                 ["color #1 palette okabe_ito"])
            assert pg.evaluate("() => window.celerisStudio.spec().objects[0].chain_colors") == "okabe_ito"
            assert pg.evaluate(LOOK, {"chain": "E", "num": 50, "atom": "CA"})["res"] == "#0072b2"      # (Okabe-Ito's first)
            # the element table: CPK's nitrogen on the kinase's atoms
            step(lambda: pg.select_option("#eltab", "cpk"), ["elements table cpk"])
            assert pg.evaluate(LOOK, {"chain": "E", "num": 50, "atom": "N"})["atom"] == "#8f8fff"
            # waters within 4 A of the ATP: exactly those drawn
            pg.select_option("#wshow", "near")
            pg.fill("#wsel", "ligand")
            pg.fill("#wd", "4")
            step(lambda: pg.click("#wgo"), ["waters near ligand within 4"])
            w = pg.evaluate(WATERS, 4.0)
            assert w["drawn"] == w["near"] and 0 < len(w["near"]) < w["all"], w
            # the residue-type scheme on the model: a lysine positive blue, an aspartate negative red
            step(lambda: pg.click("#colschemes [data-sch=byrestype]"), ["color #1 byrestype"])
            assert pg.evaluate(LOOK, {"chain": "E", "num": 72, "atom": "CA"})["res"] == "#3b6fd8"
            assert pg.evaluate(LOOK, {"chain": "E", "num": 184, "atom": "CA"})["res"] == "#d64541"
            # the eyedropper: take the colour of the residue under the pointer, then paint another one with a colour
            pos = pg.evaluate("""() => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, c = document.querySelector('canvas[aria-label="Studio scene"]').getBoundingClientRect();
              const a = T.name.findIndex((n, i) => n === 'CA' && R.chain0[T.res[i]] === 'E' && String(R.num[T.res[i]]) === '72'); window.celerisStudio.scene.focusResidue(T.res[a], 14, false);
              return null; }""")
            pg.wait_for_timeout(500)
            pos = pg.evaluate("""() => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, c = document.querySelector('canvas[aria-label="Studio scene"]').getBoundingClientRect();
              const a = T.name.findIndex((n, i) => n === 'CA' && R.chain0[T.res[i]] === 'E' && String(R.num[T.res[i]]) === '72'), p = m.screenOf(a);
              return {x: c.left + p.x, y: c.top + p.y}; }""")
            pg.click("#eyetake")
            assert pg.evaluate("() => document.querySelector('#eyetake').getAttribute('aria-pressed')") == "true"
            pg.mouse.click(pos["x"], pos["y"])
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .ok')].some(d => /^colour of #1\\/E:\\d+: #/.test(d.textContent))", timeout=10000)
            took = pg.evaluate("() => [...document.querySelectorAll('#cmdlog .ok')].map(d => d.textContent).filter(t => t.startsWith('colour of')).pop()")
            m = re.match(r"colour of #1/E:(\d+): (#[0-9a-f]{6})$", took)
            assert m and pg.evaluate("() => window.CelerisStudioColour.current") == m.group(2)
            assert pg.evaluate(LOOK, {"chain": "E", "num": int(m.group(1))})["res"] == m.group(2)
            pg.evaluate("() => window.CelerisStudioColour.setCurrent('#12ab34')")
            pg.click("#eyepaint")
            n0 = len(pg.evaluate(log))
            pg.mouse.click(pos["x"], pos["y"])
            pg.wait_for_function(f"() => [...document.querySelectorAll('#cmdlog .in')].length > {n0}", timeout=30000)
            pg.wait_for_function(settle, timeout=60000)
            painted = pg.evaluate(log)[n0:]
            m2 = re.match(r"› color #1/E:(\d+) #12ab34$", painted[0])
            assert len(painted) == 1 and m2, painted
            assert pg.evaluate(LOOK, {"chain": "E", "num": int(m2.group(1))})["res"] == "#12ab34"
            pg.click("#eyepaint")                                                 # (the tool off again)
            pg.evaluate("async () => await window.celerisStudio.undo()")
            # a theme saved, the colours changed, the theme applied again
            pg.fill("#thname", "fig")
            step(lambda: pg.click("#thsave"), ["theme save fig"])
            assert os.path.isfile(tmp_path / "conf" / "studio-themes.json")
            step(lambda: pg.evaluate("async () => await window.celerisStudio.command('color #1 bychain')"), ["color #1 bychain"])
            assert pg.evaluate("() => window.celerisStudio.spec().objects[0].color_by") == "chain"
            pg.wait_for_function("() => [...document.querySelectorAll('#thlist option')].some(o => o.value === 'fig')", timeout=10000)
            pg.select_option("#thlist", "fig")
            step(lambda: pg.click("#thapply"), ["theme apply fig"])
            sp = pg.evaluate("() => window.celerisStudio.spec()")
            assert sp["objects"][0]["color_by"] == "restype" and sp["coloring"]["elements"]["table"] == "cpk"
            assert pg.evaluate(LOOK, {"chain": "E", "num": 72, "atom": "CA"})["res"] == "#3b6fd8"
            # a colour layer of the waters alone colours their atoms (they have no carbons)
            hoh = pg.evaluate("() => { const R = window.celerisStudio.scene.model.trace.residues, r = R.name.findIndex(n => n === 'HOH'); return [R.chain0[r], R.num[r]]; }")
            step(lambda: pg.evaluate("async () => await window.celerisStudio.command('color solvent #00ffff')"), ["color solvent #00ffff"])
            assert pg.evaluate(LOOK, {"chain": hoh[0], "num": hoh[1], "atom": "O"})["atom"] == "#00ffff"
            pg.evaluate("async () => await window.celerisStudio.undo()")
            # the stack lists the model's base and the scene's settings; undo takes the theme back
            stack = pg.evaluate("() => [...document.querySelectorAll('#colstack li span')].map(s => s.textContent)")
            assert any(s.startswith("#1 ") and "residue type" in s for s in stack) and any(s.startswith("Elements: CPK") for s in stack)
            pg.evaluate("async () => await window.celerisStudio.undo()")
            assert pg.evaluate("() => window.celerisStudio.spec().objects[0].color_by") == "chain"
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
