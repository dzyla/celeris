# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A model's copies in the Studio (celeris/studio_symmetry.py, viewspec version 15; web/studiosym.js and the tube look of
web/modelgeom.js): biological assemblies from the deposited file's operators (4HHB: one assembly of 4 chains; 2PTC: a
dimer and an octamer; 1STM: the 60-mer from 12 operators x 5 chains, chains and coordinates as RCSB's assembly file
names and places them), operator expressions, crystal symmetry mates within 6 A against gemmi's own neighbour search
(2PTC), a D2 expansion of 6CVM chain A about the map's centre onto the deposited chains B, C, D, the copies' check
(copies on top of others, closest approach), refusals (a cryo-EM entry's 1 A cell, C1, two expansions), resolve's trace
of copies (the asymmetric unit's trace copied: bonds, chains A-2, copy numbers) against a trace of the expanded model,
the commands (node) and the tube look (every ring a circle of the radius; worm and tube agree). Fixtures:
tests/data/studio_sym (C-alpha / heavy-atom subsets of the PDB entries, their assembly, operator and cell records)."""
import gzip
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import modelval as mv
from celeris import studio, studio_symmetry as ss, viewspec

DATA = os.path.join(os.path.dirname(__file__), "data", "studio_sym")
NODE = shutil.which("node")


def _file(tmp_path, name):
    """A fixture unpacked (models/<id>.cif in a project's folder)."""
    from pathlib import Path
    d = Path(tmp_path) / "models"
    d.mkdir(exist_ok=True)
    out = d / name.replace("_ca", "").replace("_heavy", "").replace(".gz", "")
    with gzip.open(os.path.join(DATA, name), "rb") as fi, open(out, "wb") as fo:
        fo.write(fi.read())
    return str(out)


def test_operator_expressions():
    assert ss.expand_expression("1") == [["1"]]
    assert ss.expand_expression("1,2,5") == [["1"], ["2"], ["5"]]
    assert ss.expand_expression("(1-3)") == [["1"], ["2"], ["3"]]
    assert ss.expand_expression("(1,6,11)") == [["1"], ["6"], ["11"]]
    assert ss.expand_expression("(X0)(1-2)") == [["X0", "1"], ["X0", "2"]]
    assert ss.expand_expression("(1-2)(3,4)") == [["1", "3"], ["1", "4"], ["2", "3"], ["2", "4"]]
    assert ss.expand_expression("P") == [["P"]]
    for bad in ("", "(1-2)x", "()"):
        with pytest.raises(ValueError):
            ss.expand_expression(bad)


def test_assemblies_of_known_oligomers(tmp_path):
    """4HHB assembly 1: the tetramer (4 chains, nothing copied); 2PTC: assembly 1 the trypsin - BPTI dimer, 2 the
    octamer of 4 copies (E, I, E-2 ... I-4); 1STM assembly 1: 60 chains from operators (1, 6, ..., 56) on its 5
    chains, named and placed as RCSB's assembly file (1stm-assembly1.cif: C-31 CA 50 at 33.247, 21.029, 59.962)."""
    p = _file(tmp_path, "4hhb_ca.cif.gz")
    m = mv.read_model(p)
    a = ss.list_assemblies(p, m)
    assert [x["id"] for x in a] == ["1"] and a[0]["chains"] == 4 and a[0]["copies"] == 1 and a[0]["oligomeric"] == "tetrameric"
    p = _file(tmp_path, "2ptc_heavy.cif.gz")
    m = mv.read_model(p)
    a = {x["id"]: x for x in ss.list_assemblies(p, m)}
    assert set(a) == {"1", "2"} and a["1"]["chains"] == 2 and a["2"]["chains"] == 8 and a["2"]["copies"] == 4
    x, own = ss.build(m, ss.plan_for(p, m, {"assembly": "2"}))
    assert sorted(set(x.chain)) == ["E", "E-2", "E-3", "E-4", "I", "I-2", "I-3", "I-4"] and len(x) == 4 * len(m)
    assert sorted(set(own.tolist())) == [1, 2, 3, 4]
    p = _file(tmp_path, "1stm_ca.cif.gz")
    m = mv.read_model(p)
    plan = ss.plan_for(p, m, {"assembly": "1"})
    assert [c["name"] for c in plan] == [str(k) for k in range(1, 60, 5)] and plan[0]["suffix"] == ""
    x, own = ss.build(m, plan)
    want = {c + ("" if k == 1 else f"-{k}") for c in "ABCDE" for k in range(1, 60, 5)}
    assert set(x.chain) == want and len(x) == 12 * len(m)
    for ch, n, xyz in (("C-31", "50", (33.247, 21.029, 59.962)), ("E-56", "100", (56.021, 9.5, -20.449)), ("A", "20", (16.781, 51.481, 23.041))):
        i = np.flatnonzero((x.chain == ch) & (x.resseq == n) & (x.name == "CA"))
        assert len(i) == 1 and np.allclose(x.xyz[i[0]], xyz, atol=2e-3), (ch, x.xyz[i])
    ck = ss.check_copies(x, own)
    assert ck["copies"] == 12 and ck["overlapping"] == [] and ck["closest"] > 3.0      # (C-alphas of neighbouring pentamers)
    with pytest.raises(ValueError, match="no assembly 9"):
        ss.plan_for(p, m, {"assembly": "9"})


def test_symmetry_mates_against_gemmi(tmp_path):
    """2PTC (I 2 2 2): the mates with a heavy atom within 6 A of the model - the same operators and cell shifts (as
    Cartesian transforms) as gemmi's neighbour search finds between the model's atoms and their images."""
    gemmi = pytest.importorskip("gemmi")
    p = _file(tmp_path, "2ptc_heavy.cif.gz")
    m = mv.read_model(p)
    plan = ss.mates_plan(p, m, 6.0)
    mine = {tuple(np.round(np.hstack([c["R"], c["t"][:, None]]), 3).ravel()) for c in plan}
    st = gemmi.read_structure(p)
    st.remove_hydrogens()
    mod = st[0]
    ns = gemmi.NeighborSearch(mod, st.cell, 6).populate()
    O, F = np.array(st.cell.orth.mat.tolist()), np.array(st.cell.frac.mat.tolist())
    imgs = [gemmi.FTransform()] + list(st.cell.images)                # (image 0: the identity)
    theirs = set()
    for ch in mod:
        for res in ch:
            for at in res:
                fa = st.cell.fractionalize(at.pos)
                for mk in ns.find_atoms(at.pos, "\0", radius=6.0):
                    a2 = mk.to_cra(mod).atom
                    if (mk.image_idx == 0) and a2.serial == at.serial:
                        continue
                    ft = imgs[mk.image_idx]
                    f2 = np.array(ft.apply(st.cell.fractionalize(a2.pos)).tolist())
                    s = np.round(np.array([fa.x, fa.y, fa.z]) - f2)
                    if mk.image_idx == 0 and not s.any():
                        continue
                    if np.linalg.norm(O @ (f2 + s) - np.array(at.pos.tolist())) > 6.0 + 1e-6:
                        continue
                    Rf, tf = np.array(ft.mat.tolist()), np.array(ft.vec.tolist())
                    R, t = O @ Rf @ F, O @ (tf + s)
                    theirs.add(tuple(np.round(np.hstack([R, t[:, None]]), 3).ravel()))
    assert len(plan) == len(theirs) == 5 and mine == theirs
    tags = [c["tag"] for c in plan]
    assert all(t["op"] and len(t["cell"]) == 3 and 0 < t["closest"] <= 6.0 for t in tags)
    assert [c["suffix"] for c in plan] == ["2", "3", "4", "5", "6"]
    # a selection: the mates near chain I alone are fewer or as many
    assert 0 < len(ss.mates_plan(p, m, 6.0, ss.select_mask(m, "I"))) <= 5
    # the unit cell's corners: the origin and a, b, c along the axes (orthorhombic)
    c = np.asarray(ss.cell_corners(p))
    assert np.allclose(c[0], 0) and np.allclose(c[7], [75.5, 84.4, 122.9], atol=1e-3)


def test_point_group_expansion_onto_the_deposited_copies(tmp_path):
    """6CVM (beta-galactosidase, D2, EMD-7770: 338^3 voxels of 0.637 A, origin 0): chain A expanded by D2 about the
    map's centre (169 x 0.637 A on each axis; RELION's axes) lands on the deposited chains B, C, D (C-alpha RMSD below
    0.05 A); the copies do not clash; the whole tetramer expanded again: copies 2 - 4 lie on it (flagged)."""
    p = _file(tmp_path, "6cvm_ca.cif.gz")
    m = mv.read_model(p)
    A = mv.subset(m, m.chain == "A")
    c = [169 * 0.637] * 3
    plan = ss.symmetry_plan(A, "D2", c)
    assert len(plan) == 4 and np.allclose(plan[0]["R"], np.eye(3)) and np.allclose(plan[0]["t"], 0)
    x, own = ss.build(A, plan)
    for k, ch in ((2, "B"), (3, "C"), (4, "D")):
        Y = x.xyz[own == k]
        rms = min(np.sqrt(((Y - m.xyz[m.chain == d]) ** 2).sum(1).mean()) for d in "BCD")
        assert rms < 0.05, (k, rms)
    ck = ss.check_copies(x, own)
    assert ck["overlapping"] == [] and ck["clashes"] == 0 and ck["closest"] > 3.0
    x2, own2 = ss.build(m, ss.symmetry_plan(m, "D2", c))
    assert ss.check_copies(x2, own2)["overlapping"] == [2, 3, 4]
    # helical: C1 with 2 copies on each side - 5 copies, the screw's rise along z
    h = ss.symmetry_plan(A, "C1", c, rise=4.75, twist=-1.2, copies=2)
    assert len(h) == 5 and np.isclose(h[1]["t"][2] - (c[2] - (h[1]["R"] @ c)[2]), 4.75)
    for bad, kw in (("C1", {}), ("X5", {}), ("C200", {})):
        with pytest.raises(ValueError):
            ss.symmetry_plan(A, bad, c, **kw)
    # a cryo-EM entry's 1 A cell is no crystal: symexp refused by name
    assert ss.crystal(p)["crystal"] is False
    with pytest.raises(ValueError, match="cryo-EM"):
        ss.mates_plan(p, m, 6.0)
    # the map's centre from its header (a 2-voxel map whose centre voxel sits at 169 x 0.637 A)
    import mrcfile
    mp = str(tmp_path / "m.mrc")
    with mrcfile.new(mp) as f:
        f.set_data(np.zeros((2, 2, 2), np.float32))
        f.voxel_size = 0.637
        f.header.origin = (168 * 0.637, 168 * 0.637, 168 * 0.637)
    assert np.allclose(ss.map_centre(mp), c, atol=1e-3)


def test_spec_keys_versioned():
    """Version 15's keys: absent unless given (an older scene unchanged), checked, at most one expansion, round trip."""
    one = {"objects": [{"model": {"pdb": "1ABC"}}]}
    n = viewspec.normalize(one)
    assert n["version"] == viewspec.SPEC_VERSION == 16
    assert not set(n["objects"][0]) & {"assembly", "symmetry", "mates", "cell"}
    sp = {"objects": [{"model": {"pdb": "1ABC"}, "assembly": "1", "cell": True, "color_by": "copy", "cartoon": {"style": "tube", "radius": 0.5}},
                      {"model": {"pdb": "1ABC"}, "symmetry": {"group": "d2", "center": [1, 2, 3]}},
                      {"model": {"pdb": "1ABC"}, "symmetry": {"group": "C1", "center": "map", "rise": 4.75, "twist": -1.2, "copies": 3}},
                      {"model": {"pdb": "1ABC"}, "mates": {"within": 6, "select": "A:10-50"}}]}
    n = viewspec.normalize(sp)
    o = n["objects"]
    assert o[0]["assembly"] == "1" and o[0]["cell"] is True and o[0]["color_by"] == "copy" and o[0]["cartoon"] == {"style": "tube", "radius": 0.5}
    assert o[1]["symmetry"] == {"group": "D2", "center": [1.0, 2.0, 3.0]}
    assert o[2]["symmetry"] == {"group": "C1", "center": "map", "rise": 4.75, "twist": -1.2, "copies": 3}
    assert o[3]["mates"] == {"within": 6.0, "select": "A:10-50"}
    assert viewspec.normalize(n) == n and viewspec.normalize(studio.compact(n)) == n
    for bad in ({"assembly": "1", "symmetry": {"group": "C2"}}, {"symmetry": {"group": "Q7"}}, {"mates": {"within": 99}},
                {"symmetry": {"group": "C2", "center": "middle"}}, {"cell": "yes"}, {"symmetry": {"group": "C1", "rise": 3}},
                {"cartoon": {"style": "tube", "radius": 9}}):
        with pytest.raises(ValueError):
            viewspec.normalize({"objects": [dict({"model": {"pdb": "1ABC"}}, **bad)]})


def test_resolve_draws_copies(tmp_path):
    """resolve: an assembly's trace = the asymmetric unit's copied per copy (chains A-2 ..., per residue its copy,
    bonds per copy) - the same atoms, places and residues as a trace of the expanded model; the copies' check and the
    file's assemblies on the object; a symmetry about the map; a cryo-EM 'cell' refused in warnings, a failed expansion
    drawn as deposited with the reason. (Mates: test_resolve_draws_symmetry_mates - they need gemmi.)"""
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    for f in ("2ptc_heavy.cif.gz", "6cvm_ca.cif.gz", "1stm_ca.cif.gz"):
        _file(prj.root, f)
    cache = os.path.join(prj.root, studio.CACHE)
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/2ptc.cif"}, "assembly": "2"}]}, cache)
    T, o = r["trace"], r["objects"][0]
    assert [a["id"] for a in o["assemblies"]] == ["1", "2"] and o["crystal"]["crystal"] is True
    assert o["copies"]["kind"] == "assembly" and len(o["copies"]["copies"]) == 4 and o["copies"]["atoms"] == 4 * 2084
    R = T["residues"]
    assert set(R["chain"]) == {"E", "I", "E-2", "I-2", "E-3", "I-3", "E-4", "I-4"} and sorted(set(R["copy"])) == [1, 2, 3, 4]
    # the same as tracing the expanded model itself (heavy atoms, file order; bonds by distance within each copy)
    m0 = mv.read_model(os.path.join(prj.root, "models", "2ptc.cif"))
    x, _ = ss.build(m0, ss.plan_for(os.path.join(prj.root, "models", "2ptc.cif"), m0, {"assembly": "2"}))
    t2 = studio.model_trace(x, r["frame"]["apix"], r["frame"]["origin"], "")
    assert T["n_atoms"] == t2["n_atoms"] and np.allclose(T["xyz"], t2["xyz"], atol=0.011)
    assert R["key"] == t2["residues"]["key"] and T["element"] == t2["element"] and T["ca"] == t2["ca"]
    assert {tuple(sorted(p)) for p in np.reshape(T["bonds"], (-1, 2)).tolist()} <= {tuple(sorted(p)) for p in np.reshape(t2["bonds"], (-1, 2)).tolist()}
    assert len(T["bonds"]) >= 0.99 * len(t2["bonds"])                   # (bonds between copies: none in a dimer's octamer but rare contacts)
    # 6CVM chain A by D2 about the map's centre: no warning; the whole tetramer: copies on it, said
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/6cvm.cif"}, "symmetry": {"group": "D2", "center": [107.653] * 3}}]}, cache)
    assert any("lie on copy 1" in w for w in r["warnings"]), r["warnings"]
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/6cvm.cif"}, "symmetry": {"group": "D2", "center": "map"}, "cell": True}]}, cache)
    assert "copies" not in r["objects"][0] and r["trace"]["n_atoms"] == 4084
    assert any("needs a map" in w for w in r["warnings"]) and any("cryo-EM" in w for w in r["warnings"]), r["warnings"]
    # an assembly the file lacks: drawn as deposited, said
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1stm.cif"}, "assembly": "7"}]}, cache)
    assert r["trace"]["n_atoms"] == 705 and any("no assembly 7" in w for w in r["warnings"])
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1stm.cif"}, "assembly": "1"}]}, cache)
    assert r["trace"]["n_atoms"] == 12 * 705 and len(set(r["trace"]["residues"]["chain"])) == 60
    # the expanded file for surfaces / interfaces: written once, read back from memory
    e = ss.by_key(r["objects"][0]["copies"]["key"])
    pth = ss.ensure_file(e)
    assert os.path.isfile(pth) and len(studio.read_model(pth)) == 12 * 705



def test_resolve_draws_symmetry_mates(tmp_path):
    """resolve: the mates of 2PTC as an object of 5 copies numbered 2 - 6, each tagged with its cell shift. The space
    group's operators come from gemmi (studio_symmetry._cell_ops; without it the object is drawn as deposited with
    'pip install gemmi' in the warnings, test_assemblies_without_gemmi), so this needs gemmi installed."""
    pytest.importorskip("gemmi")
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    _file(prj.root, "2ptc_heavy.cif.gz")
    cache = os.path.join(prj.root, studio.CACHE)
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/2ptc.cif"}},
                                         {"model": {"path": "models/2ptc.cif"}, "mates": {"within": 6}, "name": "symmetry mates of #1"}]}, cache)
    c = r["objects"][1]["copies"]
    assert c["kind"] == "mates" and [x["n"] for x in c["copies"]] == [2, 3, 4, 5, 6] and all("cell" in x for x in c["copies"])

def _node(body, data=None):
    web = os.path.join(os.path.dirname(studio.__file__), "web")
    src = ("const C = require(process.argv[1]), G = require(process.argv[2]), Y = require(process.argv[3]), A = require(process.argv[4]);\n"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    r = subprocess.run([NODE, "-e", src, os.path.join(web, "studiocmd.js"), os.path.join(web, "modelgeom.js"),
                        os.path.join(web, "studiosym.js"), os.path.join(web, "studioattr.js")],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


CTX = """
const sp = {objects: [{type: 'model', style: 'cartoon', color_by: 'chain', visible: true, source: {path: 'models/2ptc.cif'}},
  {type: 'map', visible: true, source: {path: 'm.mrc'}}], reps: []};
const INFO = {0: {name: '2PTC', assemblies: [{id: '1', details: 'author_defined_assembly', oligomeric: 'dimeric', chains: 2}, {id: '2', oligomeric: 'octameric', chains: 8}],
  crystal: {cell: [75.5, 84.4, 122.9, 90, 90, 90], group: 'I 2 2 2', crystal: true}}};
const ctx = {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map((o, i) => ({type: o.type, name: 'o' + i})),
  change: async (fn, what) => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); for (const k of Object.keys(sp)) if (!(k in n)) delete sp[k]; Object.assign(sp, n); return m || what; },
  cartoonDefaults: look => G.cartoonOf({style: look}), copiesOf: k => INFO[k] || null, warningsOf: () => [],
  open: async (x, f, e) => 'open ' + x + ' ' + JSON.stringify(e || {})};
const run = async l => { try { return [l, 'ok', await C.run(l, ctx)]; } catch (e) { return [l, 'err', e.message]; } };
"""


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_commands_set_the_spec():
    """assembly / symexp / cell / symmetry / style tube / cartoon style tube / color bycopy / open ... assembly N: the
    spec each leaves, plain refusals, specs with a copy's chain (/A-11), and the suggestions' recipes run."""
    got = _node(CTX + """
      const out = [];
      for (const l of ['assembly #1 2', 'assembly #1 list', 'assembly #1 9', 'cell #1 show', 'symexp #1 within 4 select /I', 'symmetry #1 D2 center 1,2,3',
                       'symmetry #1 helical rise 4.75 twist -1.2 copies 3', 'symmetry #1 C1', 'symmetry #1 off', 'style #1 tube', 'cartoon style #1 radius 0.5',
                       'style #1 trace', 'cartoon style #1 tube radius 1.2', 'cartoon style #1 tube 5', 'color #1 bycopy', 'color /A bycopy',
                       'open 1STM assembly 1', 'open 1STM assembly', 'style /A tube']) out.push(await run(l));
      const spec = JSON.parse(JSON.stringify(sp));
      const recipes = []; for (const r of Y.RECIPES) recipes.push((await run(r.line))[1]);
      return {out, spec, sel: C.toSelect(C.parseSpec('#1/A-11,B-2:10-20')), recipes};""")
    out = {l: (s, m) for l, s, m in got["out"]}
    assert out["assembly #1 2"][0] == "ok" and "#1 assembly 2" in out["assembly #1 2"][1]
    assert out["assembly #1 list"][1].startswith("#1: 1 – author defined assembly (dimeric, 2 chains)")
    assert out["assembly #1 9"][0] == "err" and "its assemblies: 1, 2" in out["assembly #1 9"][1]
    assert out["symmetry #1 C1"][0] == "err" and out["color /A bycopy"][0] == "err" and out["open 1STM assembly"][0] == "err"
    assert out["style /A tube"][0] == "err" and "whole models" in out["style /A tube"][1]
    assert out["open 1STM assembly 1"][1] == 'open 1STM {"assembly":"1"}'
    o, mates = got["spec"]["objects"][0], got["spec"]["objects"][2]
    assert o["cell"] is True and "symmetry" not in o and "assembly" not in o           # (symmetry replaced the assembly; then off)
    assert o["cartoon"] == {"style": "tube", "radius": 1.2, "tube": 5} and o["color_by"] == "copy"
    assert mates["mates"] == {"within": 4, "select": "I"} and mates["name"] == "symmetry mates of #1" and mates["source"] == {"path": "models/2ptc.cif"}
    assert got["sel"] == "#1/A-11:10-20, #1/B-2:10-20"
    assert all(x == "ok" for x in got["recipes"]), got["recipes"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_tube_look_is_a_uniform_tube():
    """The tube look on BPTI (a helix, a hairpin): every ring of the ribbon a circle of the radius about its centre (no
    band, no arrow), 0.8 A by default, the radius given otherwise; the modern look's rings are not; a worm on a tube-look
    model takes the tube's diameter at factor 1."""
    from test_cartoon import bpti
    got = _node("""
      const T = D.T, ss = G.secondary(T), L = {sub: 6, ring: 12};
      const radii = sh => { const m = G.ribbon(T, ss, L, sh), P = m.pos, R = m.rings, out = [];
        for (let i = 0; i < R.length; i++) { const s = R[i]; if (s < 0) continue; const M = 12;
          const c = [0, 1, 2].map(k => { let v = 0; for (let j = 0; j < M; j++) v += P[3 * (s + j) + k]; return v / M; });
          for (let j = 0; j < M; j++) out.push(Math.hypot(P[3 * (s + j)] - c[0], P[3 * (s + j) + 1] - c[1], P[3 * (s + j) + 2] - c[2])); }
        return [Math.min(...out), Math.max(...out), out.length]; };
      const sp = {objects: [{type: 'model', cartoon: {style: 'tube', radius: 0.5}, size_by: {attribute: 'b', target: 'cartoon', scale: [1, 1]}}]};
      const rs = {attributes: {values: {b: T.residues.key.map(() => 1)}, defs: {b: {min: 0, max: 2}}}};
      const W = A.cartoonSizes(sp, rs, T.residues.key.length, T.residues.key.map(() => 0));
      return {tube: radii({style: 'tube'}), thin: radii({style: 'tube', radius: 0.3}), modern: radii(null), helices: ss.filter(x => x === 1).length,
        def: G.cartoonOf({style: 'tube'}), worm: W.styles[0].coil};""", {"T": bpti()})
    assert got["helices"] > 5
    lo, hi, n = got["tube"]
    assert n > 100 and abs(lo - 0.8) < 0.02 and abs(hi - 0.8) < 0.02, got["tube"]
    assert abs(got["thin"][0] - 0.3) < 0.01 and abs(got["thin"][1] - 0.3) < 0.01
    assert got["modern"][1] > 1.0 and got["modern"][0] < 0.5                 # (bands 2.4 A wide, the coil 0.35)
    assert got["def"]["radius"] == 0.8 and got["def"]["coil"] == 1.6 and got["def"]["arrows"] is False
    assert abs(got["worm"] - 1.0) < 1e-6                                     # (worm factor 1 = the tube's 2 x 0.5 A)


LOG = "() => [...document.querySelectorAll('#cmdlog .in')].map(d => d.textContent.replace(/^› /, ''))"


def _chromium_ok():
    from test_studio import _chromium
    return _chromium()


@pytest.mark.skipif(NODE is None or not _chromium_ok(), reason="needs playwright and its Chromium")
def test_copies_in_a_browser(tmp_path):
    """The Studio page with SwiftShader: the model panel's Assembly select (1STM: assembly 1, 60 chains), Colour by copy,
    Style 'tube (trace)' and its radius slider, the unit cell box and Mates within (2PTC: a new object of 5 mates), a D2
    expansion typed (6CVM chain A about the map's centre: 4 copies, the closest approach said) - each step's log line;
    the log replayed on a second page gives the same spec."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    for f in ("2ptc_heavy.cif.gz", "1stm_ca.cif.gz", "6cvm_ca.cif.gz"):
        _file(prj.root, f)
    m = mv.read_model(os.path.join(prj.root, "models", "6cvm.cif"))
    mv.write_cif(os.path.join(prj.root, "models", "6cvm_a.cif"), mv.subset(m, m.chain == "A"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    idle = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
    spec = "() => window.celerisStudio.spec()"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    natoms = "() => window.celerisStudio.scene.model.trace.n_atoms"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 800})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))

            def settle(fn=idle):
                pg.wait_for_timeout(150)
                pg.wait_for_function(fn, timeout=120000)
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/1stm.cif")
            settle()
            start = pg.evaluate(spec)
            n0 = pg.evaluate(natoms)
            assert n0 == 705
            pg.evaluate("() => { document.querySelector('#objset details.copies').open = true; }")
            pg.select_option("#yasm", "1")
            settle("() => !window.celerisStudio.busy && window.celerisStudio.scene.model.trace.n_atoms === 8460")
            ch = pg.evaluate("() => [...new Set(window.celerisStudio.scene.model.trace.residues.chain)]")
            assert len(ch) == 60 and "A-11" in ch
            pg.select_option("#ocby", "copy")
            settle()
            pg.select_option("#ostyle", "tube")
            settle()
            assert pg.evaluate(spec)["objects"][0]["cartoon"] == {"style": "tube"}
            pg.eval_on_selector("#crad", "el => { el.value = '0.4'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
            settle()
            got = pg.evaluate(spec)
            o = got["objects"][0]
            assert o["assembly"] == "1" and o["color_by"] == "copy" and o["cartoon"] == {"style": "tube", "radius": 0.4}
            log = pg.evaluate(LOG)
            assert log[-4:] == ["assembly #1 1", "color #1 bycopy", "style #1 tube", "cartoon style #1 radius 0.4"], log
            assert pg.evaluate("() => window.celerisStudio.scene.model.residues") == 12 * 705
            # replayed on a second page from the same start: the same spec
            pg2 = b.new_page(viewport={"width": 1200, "height": 800})
            pg2.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/1stm.cif")
            pg2.wait_for_function(idle, timeout=120000)
            pg2.evaluate("async (s) => { await window.celerisStudio.apply(s); }", start)
            for line in log[-4:]:
                assert not pg2.evaluate(cmd, line).startswith("ERROR"), line
            pg2.wait_for_function(idle, timeout=120000)
            strip = lambda s: {k: v for k, v in s.items() if k not in ("camera",)}      # noqa: E731
            assert strip(pg2.evaluate(spec)) == strip(pg.evaluate(spec))
            pg2.close()
            # 2PTC: the unit cell, then the mates within 6 A (a new object)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", {"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "models/2ptc.cif"}}]})
            settle()
            pg.evaluate("() => { document.querySelector('#objset details.copies').open = true; }")
            pg.check("#ycell")
            settle()
            assert pg.evaluate(spec)["objects"][0]["cell"] is True
            assert pg.evaluate("() => window.celerisStudio.scene.resolved.objects[0].crystal.corners.length") == 8
            pg.evaluate("() => { document.querySelector('#objset details.copies').open = true; }")
            pg.fill("#ywithin", "6")
            pg.click("#ysymexp")
            settle("() => !window.celerisStudio.busy && window.celerisStudio.spec().objects.length === 2 && window.celerisStudio.scene.resolved.objects.length === 2")
            mates = pg.evaluate("() => window.celerisStudio.scene.resolved.objects[1].copies")
            assert mates["kind"] == "mates" and len(mates["copies"]) == 5
            log = pg.evaluate(LOG)
            assert log[-2:] == ["cell #1 show", "symexp #1 within 6"], log
            out = [x for x in pg.evaluate("() => [...document.querySelectorAll('#cmdlog > div')].map(d => d.textContent)") if "symmetry mates of #1" in x]
            assert out and "5 within 6" in out[-1], out
            # 6CVM chain A by D2 about the map's centre (typed), its copies checked
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", {"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "models/6cvm_a.cif"}}]})
            settle()
            r = pg.evaluate(cmd, "symmetry #1 D2 center 107.653,107.653,107.653")
            assert not r.startswith("ERROR") and "4 copies" in r and "no clash" in r, r
            assert pg.evaluate(natoms) == 4 * int((m.chain == "A").sum())
            r = pg.evaluate(cmd, "cell #1 show")
            assert r.startswith("ERROR") and "no unit cell" in r, r            # (the chain written without its cell)
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def test_assemblies_without_gemmi(monkeypatch):
    """Assemblies are read without gemmi (deposition.read_cif behind a small block adapter): the same assemblies,
    operators and per-atom chains as through gemmi on every fixture; symmetry mates and the cell say gemmi is needed
    (not 'its assemblies could not be read (No module named gemmi)')."""
    import numpy as np
    from celeris import studio_symmetry as S
    d = os.path.join(os.path.dirname(__file__), "data", "studio_sym")
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        S._meta_cache.clear() if hasattr(S, "_meta_cache") else None
        a = S._cif_meta(p)
        monkeypatch.setattr(S, "_have_gemmi", lambda: False)
        b = S._cif_meta(p)
        monkeypatch.undo()
        assert [x["id"] for x in a["assemblies"]] == [x["id"] for x in b["assemblies"]], f
        assert [[g["expr"] for g in x["gens"]] for x in a["assemblies"]] == [[g["expr"] for g in x["gens"]] for x in b["assemblies"]], f
        assert sorted(a["opers"]) == sorted(b["opers"]), f
        for k in a["opers"]:
            assert np.allclose(a["opers"][k]["R"], b["opers"][k]["R"]) and np.allclose(a["opers"][k]["t"], b["opers"][k]["t"]), (f, k)
        assert (a["asym"] is None) == (b["asym"] is None) and (a["asym"] is None or list(a["asym"]) == list(b["asym"])), f
        assert a["cell"] == b["cell"], (f, a["cell"], b["cell"])
    monkeypatch.setattr(S, "_have_gemmi", lambda: False)
    with pytest.raises(ValueError, match="pip install gemmi"):
        S._cell_ops({"cell": [50, 60, 70, 90, 90, 90], "group": "P 21 21 21"})
