# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's analysis tools (celeris/studio_analysis.py, studio_seq.py; web/studioanalysis.js, studioseq.js):
hydrogen bonds and salt bridges are interfaces.py's (the same pairs as the Interfaces job on every interface of the
fragments), buried area is PISA's interface area, SASA agrees with FreeSASA (same radii, Lee-Richards) and Biopython's
Shrake-Rupley (van der Waals radii), volumes with spheres' exact ones, contacts / clashes follow ChimeraX's overlap
definition, the sequence viewer's star alignment, the commands and sentences (node), and the page in a browser
(SwiftShader): H-bonds drawn and listed, angle / dihedral by clicks, the sequence viewer linked to the view, the roving
detail on a middle click and gone with Esc."""
import json
import math
import os
import subprocess

import numpy as np
import pytest

from celeris import interfaces as ifc
from celeris import modelval as mv
from celeris import studio_analysis as sa
from celeris import studio_seq as ss
from celeris import viewspec

DATA = os.path.join(os.path.dirname(__file__), "data")
WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def _scene(path):
    return sa.SceneAtoms([(0, mv.read_model(os.path.join(DATA, path)))])


def _mol_mask(S, B, k):
    """The Atoms of S that are interfaces.Atoms B's molecule k (by chain, number and name)."""
    A = S.A
    at = {(c.split("\x1f")[0], s, n): i for i, (c, s, n) in enumerate(zip(A.chain, A.seq, A.name))}
    m = np.zeros(A.n, bool)
    for i in np.flatnonzero(B.mol == k):
        m[at[(B.chain[i], B.seq[i], B.name[i])]] = True
    return m


@pytest.mark.parametrize("frag", ["frag_atp_site.pdb", "frag_glycan_complex.pdb"])
def test_hbonds_and_buried_area_are_the_interfaces(frag):
    """Between two molecules: the same H-bond and salt-bridge atom pairs and the same buried area as interfaces.analyze
    (one definition: interfaces.py's)."""
    m = mv.read_model(os.path.join(DATA, frag))
    r = ifc.analyze(m, ligands="separate", dev="cpu")
    B = r["_atoms"]
    S = sa.SceneAtoms([(0, m)])
    A = S.A
    lab = lambda i: (A.chain[S.inv[i]].split("\x1f")[0], A.seq[S.inv[i]], A.name[S.inv[i]])     # noqa: E731
    key = lambda b: tuple(sorted(((b["r1"].split(":")[0], b["r1"].split(":")[1], b["n1"]),       # noqa: E731
                                  (b["r2"].split(":")[0], b["r2"].split(":")[1], b["n2"]))))
    checked = 0
    for f in r["interfaces"]:
        ka, kb = f["m1"], f["m2"]
        ma, mb = _mol_mask(S, B, ka), _mol_mask(S, B, kb)
        h = sa.hbonds(S, ma, mb)
        for kind in ("hbond", "salt_bridge"):
            mine = {tuple(sorted((lab(p["a1"]), lab(p["a2"])))) for p in h["pairs"] if p["kind"] == kind}
            ref = {key(b) for b in f["bonds"] if b["kind"] == kind}
            assert mine == ref, (f["label"], kind)
        assert h["n_hbonds"] == f["n_hbonds"] and h["n_salt_bridges"] == f["n_salt_bridges"]
        if f["area"] > 1:
            bu = sa.buried(S, ma, mb)
            assert abs(bu["area"] - f["area"]) < 0.01 + 1e-4 * f["area"], f["label"]
            assert abs(bu["area"] - (bu["sasa_a"] + bu["sasa_b"] - bu["sasa_ab"]) / 2) < 0.02
        checked += 1
    assert checked >= 1


def test_hbonds_within_and_rest():
    """Within a set every pair once, no pair inside a residue; a set to the rest = to its complement; waters donate and
    accept (an interface leaves them out)."""
    S = _scene("frag_atp_site.pdb")
    A = S.A
    every = np.ones(A.n, bool)
    h = sa.hbonds(S, every, None)
    pairs = [tuple(sorted((p["a1"], p["a2"]))) for p in h["pairs"] if p["kind"] == "hbond"]
    assert len(pairs) == len(set(pairs)) > 20
    assert all(S.res[a] != S.res[b] for a, b in pairs)
    lig = A.res == "ATP"
    r1, r2 = sa.hbonds(S, lig, ~lig), sa.hbonds(S, lig, None)
    assert r1["n_hbonds"] > 0 and r2["n_hbonds"] < r1["n_hbonds"]
    wat = sa.hbonds(S, A.water, ~A.water)
    assert wat["n_hbonds"] > 0                          # (water oxygens: donor and acceptor)


def test_contacts_and_clashes_definition():
    """overlap = r1 + r2 - d - allowance (donor-acceptor pairs); clashes >= 0.6 A; contacts >= -0.4 A; pairs four bonds
    apart or fewer and pairs in one residue left out; a residue pushed into another clashes."""
    S = _scene("frag_bpti.pdb")
    A = S.A
    every = np.ones(A.n, bool)
    c = sa.contacts(S, every, None, clash=False)
    assert c["n_contacts"] > 100 and c["overlap"] == -0.4 and c["allowance"] == 0.4
    for p in c["pairs"][:500]:
        i, j = S.inv[p["a1"]], S.inv[p["a2"]]
        hb = (S.donor[i] and S.acceptor[j]) or (S.donor[j] and S.acceptor[i])
        ov = A.radius[i] + A.radius[j] - np.linalg.norm(A.xyz[i] - A.xyz[j]) - (0.4 if hb else 0.0)
        assert abs(ov - p["overlap"]) < 2e-3 and ov >= -0.4 - 1e-6
        assert A.res_of[i] != A.res_of[j]
    near = S.near_bonds()
    assert all(near[S.inv[p["a1"]], S.inv[p["a2"]]] == 0 for p in c["pairs"])
    # (backbone neighbours: N(i+1) - CA(i) are 2 bonds apart, CA(i) - CA(i+1) 3, CB(i) - CA(i+1) 4: never contacts)
    nm = np.char.strip(A.name.astype(str))
    ca = np.flatnonzero(nm == "CA")
    assert near[ca[0], ca[1]] and near[S.inv[S.A.src[ca[0]]], ca[1]]
    cl = sa.contacts(S, every, None, clash=True)
    # a residue moved 2.5 A into its neighbour's place clashes with it
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    seq = np.asarray(m.resseq).astype(str)
    r0 = seq[0]
    j = np.flatnonzero(seq == "20")[0]
    k = np.flatnonzero(seq == "45")
    from dataclasses import replace
    x = np.array(m.xyz, float)
    x[k] += (x[j] - x[k].mean(0)) * 0.8
    S2 = sa.SceneAtoms([(0, replace(m, xyz=x))])
    cl2 = sa.contacts(S2, np.ones(S2.A.n, bool), None, clash=True)
    assert cl2["n_clashes"] > cl["n_clashes"] and r0


def test_sasa_against_freesasa_and_biopython():
    """The same atoms and radii: FreeSASA's Lee-Richards (100 slices) within 0.1 %, per residue r > 0.999; Biopython's
    Shrake-Rupley with its van der Waals radii (the same radii given to ours) within 0.5 %."""
    S = _scene("frag_atp_site.pdb")
    A = S.A
    every = np.ones(A.n, bool)
    s = sa.sasa(S, every)
    sel = np.flatnonzero(~A.water)
    try:
        import freesasa
    except ImportError:
        freesasa = None
    if freesasa is not None:
        p = freesasa.Parameters({"algorithm": freesasa.LeeRichards, "n-slices": 100, "probe-radius": 1.4})
        r = freesasa.calcCoord(A.xyz[sel].reshape(-1).tolist(), A.radius[sel].tolist(), p)
        per = np.array([r.atomArea(i) for i in range(len(sel))])
        assert abs(s["area"] - per.sum()) / per.sum() < 1e-3
        mine = dict(s["per_residue"])
        theirs = np.bincount(S.res_A[sel], weights=per)
        k = sorted(set(mine) | set(np.flatnonzero(theirs > 0.005).tolist()))
        a, b = np.array([mine.get(x, 0.0) for x in k]), theirs[k]
        assert np.corrcoef(a, b)[0, 1] > 0.999
    try:
        from Bio.PDB import PDBParser
        from Bio.PDB.SASA import ShrakeRupley
    except ImportError:
        if freesasa is None:
            pytest.skip("neither FreeSASA nor Biopython")
        return
    st = PDBParser(QUIET=True).get_structure("x", os.path.join(DATA, "frag_atp_site.pdb"))
    for res in list(st.get_residues()):
        if res.get_resname() == "HOH":
            res.get_parent().detach_child(res.id)
    sr = ShrakeRupley(probe_radius=1.4, n_points=480)
    sr.compute(st[0], level="M")
    bio = float(st[0].sasa)
    from Bio.PDB.SASA import ATOMIC_RADII
    R0 = A.radius.copy()
    A.radius = np.array([ATOMIC_RADII.get(e.capitalize() if len(e) > 1 else e, ATOMIC_RADII.get(e, 2.0)) for e in A.el])
    try:
        sa._results.clear()
        ours = sa.sasa(S, every)["area"]
    finally:
        A.radius = R0
    assert abs(ours - bio) / bio < 5e-3, (ours, bio)


def test_sasa_sum_and_volume_of_spheres():
    """sum: a part of the surface measured; one atom's solvent-excluded volume = its sphere's; two overlapping spheres'
    van der Waals volume = the lens formula (grid 0.1 - 0.2 A: within 0.5 %)."""
    S = _scene("frag_bpti.pdb")
    A = S.A
    every = np.ones(A.n, bool)
    whole = sa.sasa(S, every)
    part = np.zeros(A.n, bool)
    part[: A.n // 2] = True
    s2 = sa.sasa(S, every, part)
    assert 0 < s2["area"] < whole["area"] and s2["reported_atoms"] == int((part & ~A.water).sum())
    one = np.zeros(A.n, bool)
    one[np.flatnonzero(A.el == "S")[0]] = True
    r = float(A.radius[one][0])
    v = sa.volume(S, one, spacing=0.1)
    exact = 4 / 3 * math.pi * r ** 3
    assert abs(v["vdw"] - exact) / exact < 0.015 and abs(v["ses"] - exact) / exact < 0.015
    # two bonded atoms: the union of two spheres
    i = np.flatnonzero(np.char.strip(A.name.astype(str)) == "CA")[0]
    j = np.flatnonzero(np.char.strip(A.name.astype(str)) == "C")[0]
    two = np.zeros(A.n, bool)
    two[[i, j]] = True
    d = float(np.linalg.norm(A.xyz[i] - A.xyz[j]))
    r1, r2 = float(A.radius[i]), float(A.radius[j])
    lens = math.pi * (r1 + r2 - d) ** 2 * (d * d + 2 * d * r2 - 3 * r2 * r2 + 2 * d * r1 + 6 * r1 * r2 - 3 * r1 * r1) / (12 * d)
    union = 4 / 3 * math.pi * (r1 ** 3 + r2 ** 3) - lens
    assert abs(sa.volume(S, two, spacing=0.1)["vdw"] - union) / union < 5e-3
    # a protein: the solvent-excluded volume does not depend on the grid (0.2 vs 0.3 A within 1 %)
    a, b = sa.volume(S, every, spacing=0.2)["ses"], sa.volume(S, every, spacing=0.3)["ses"]
    assert abs(a - b) / a < 0.01


def test_spec_recipes_round_trip():
    sp = viewspec.normalize({"objects": [{"model": "models/pair.pdb"}],
                             "analysis": [{"id": "hb1", "kind": "hbonds", "a": "A", "b": "rest", "lengths": True, "salt": True, "label_style": "res1", "label_atoms": True},
                                          {"id": "bsa1", "kind": "buried", "a": "A", "b": "B", "probe": 1.4},
                                          {"id": "c1", "kind": "clashes", "a": "", "waters": False, "overlap": 0.5}],
                             "sequence_view": {"objects": [0], "by": "structure"}})
    assert sp["analysis"][0] == {"id": "hb1", "kind": "hbonds", "a": "A", "b": "rest", "lengths": True, "label_style": "res1", "label_atoms": True}
    assert sp["analysis"][2] == {"id": "c1", "kind": "clashes", "a": "", "waters": False, "overlap": 0.5}
    assert sp["sequence_view"] == {"objects": [0], "by": "structure"}
    assert viewspec.normalize(sp) == sp
    for bad in ([{"id": "x", "kind": "buried", "a": "A"}], [{"id": "1x", "kind": "hbonds"}], [{"id": "a", "kind": "sasa", "salt": False}],
                [{"id": "a", "kind": "hbonds"}, {"id": "a", "kind": "clashes"}], [{"id": "a", "kind": "contacts", "overlap": 9}],
                [{"id": "a", "kind": "hbonds", "label_style": "Q1"}]):
        with pytest.raises(ValueError):
            viewspec.normalize({"objects": [{"model": "m.pdb"}], "analysis": bad})
    assert viewspec.normalize({"objects": [{"model": "m.pdb"}]})["analysis"] == []


def test_requests_and_errors(tmp_path):
    """run(): atom runs checked against the scene, the page's trace size checked, results cached."""
    from test_studio import _project
    prj = _project(tmp_path)
    spec = {"objects": [{"type": "model", "source": {"path": "models/pair.pdb"}}]}
    S, _ = sa.scene_atoms(prj, spec)
    n = S.n
    ra = [[0, S.ranges[0]["n_atoms"] // 2]]
    rb = [[S.ranges[0]["n_atoms"] // 2, n]]
    a = sa.run(prj, {"spec": spec, "n_atoms": n, "kind": "hbonds", "a": ra, "b": rb})
    assert a["n_salt_bridges"] >= 1 and a["kind"] == "hbonds"
    assert sa.run(prj, {"spec": spec, "n_atoms": n, "kind": "hbonds", "a": ra, "b": rb}) is a          # (cached)
    rest = sa.run(prj, {"spec": spec, "n_atoms": n, "kind": "hbonds", "a": ra, "rest": True})
    assert rest["n"] == a["n"]
    # (the rest within the shown atoms: a scope without the second half leaves nothing to bond with)
    with pytest.raises(ValueError, match="nothing else"):
        sa.run(prj, {"spec": spec, "n_atoms": n, "kind": "contacts", "a": ra, "rest": True, "scope": ra})
    with pytest.raises(ValueError, match="nothing else"):      # (not the cached result of the request without scope)
        sa.run(prj, {"spec": spec, "n_atoms": n, "kind": "hbonds", "a": ra, "rest": True, "scope": ra})
    for bad, msg in (({"n_atoms": n + 1}, "draw the scene again"), ({"a": [[0, n + 5]]}, "outside"), ({"a": [[2, 1]]}, "outside"),
                     ({"a": "x"}, "runs"), ({"kind": "nope"}, "kind"), ({"kind": "buried"}, "two selections"), ({"a": []}, "no atoms")):
        body = dict({"spec": spec, "n_atoms": n, "kind": "hbonds", "a": ra}, **bad)
        with pytest.raises(ValueError, match=msg):
            sa.run(prj, body)
    v = sa.run(prj, {"spec": spec, "n_atoms": n, "kind": "volume", "a": [[0, n]], "options": {"spacing": 0.4}})
    assert v["ses"] > v["vdw"] > 0


# ---------------------------------------------------------------------------------------------- sequences
def test_star_alignment_and_stats():
    pos = np.array([-1, 0, 1, -1, -1, 2, 4, -1])         # a leading residue, an insertion of two, a gap at 3, a tail
    col, cols, n = ss.merge(5, [np.arange(5), pos])
    assert n == 5 + 1 + 2 + 1
    ref = ["-"] * n
    row = ["-"] * n
    for i, c in enumerate(cols[0]):
        ref[c] = "ABCDE"[i]
    for i, c in enumerate(cols[1]):
        row[c] = "xabyzcex"[i]
    assert "".join(ref) == "-AB--CDE-" and "".join(row) == "xabyzc-ex"
    # (a row's leading residues before its first aligned one, reference residue 2: next to it, not before residue 0)
    _, c2, n2 = ss.merge(4, [np.arange(4), np.array([-1, -1, 2, 3])])
    r2 = ["-"] * n2
    for i, c in enumerate(c2[1]):
        r2[c] = "xyCD"[i]
    assert n2 == 6 and "".join(r2) == "--xyCD" and list(c2[0]) == [0, 1, 4, 5]
    assert list(ss._monotone(np.array([0, 1, 5, 2, 3, -1, 4]))) == [0, 1, -1, 2, 3, -1, 4]
    cons, ident = ss.column_stats(["MKV-L", "MKVQL", "MRV-L"], False)
    assert cons[0] == 1.0 and cons[3] is None and ident == [1.0, 0.667, 1.0, 0.333, 1.0]


def test_align_models_and_files(tmp_path):
    from test_studio import _project
    from celeris import studio
    prj = _project(tmp_path)
    import shutil
    for f in ("adk_1ake_a_ca.pdb", "adk_4ake_a_ca.pdb", "frag_bpti.pdb"):
        shutil.copy(os.path.join(DATA, f), os.path.join(prj.root, "models", f))
    spec = {"objects": [{"type": "model", "source": {"path": "models/adk_1ake_a_ca.pdb"}},
                        {"type": "model", "source": {"path": "models/adk_4ake_a_ca.pdb"}},
                        {"type": "model", "source": {"path": "models/frag_bpti.pdb"}}]}
    d = ss.view(prj, {"spec": spec, "view": {}})
    assert [len(b["rows"]) for b in d["blocks"]] == [2, 1]        # (adenylate kinase twice; BPTI an entity of its own)
    b = d["blocks"][0]
    assert all(len(r["seq"]) == b["columns"] == len(r["res"]) for r in b["rows"])
    assert b["identity"].count(1.0) > 200 and sum(x >= 0 for x in b["rows"][1]["res"]) == 214
    # an alignment file (Clustal) with a model's chain placed on its row
    one = "".join(c for c in d["blocks"][1]["rows"][0]["seq"] if c != "-")
    r1 = "--" + one
    r2 = ("MK" + one[5:30] + "---" + one[32:]).ljust(len(r1), "-")
    blocks = [(r1[k:k + 40], r2[k:k + 40]) for k in range(0, len(r1), 40)]
    text = "CLUSTAL W (1.83) multiple sequence alignment\n\n" + "\n\n".join(f"bpti      {x}\nhomolog   {y}\n          {'*' * len(x)}" for x, y in blocks) + "\n"
    saved = studio.save_alignment(prj, "pti", text)
    assert saved["format"] == "clustal" and saved["sequences"] == 2
    f = ss.view(prj, {"spec": spec, "view": {"file": "pti", "objects": [2]}})
    blk = f["blocks"][0]
    srow = [r for r in blk["rows"] if r["kind"] == "structure"]
    assert len(srow) == 1 and srow[0]["match"]["row"] == "bpti" and srow[0]["match"]["identity"] > 90
    assert "".join(c for c in srow[0]["seq"] if c != "-") == one
    with pytest.raises(ValueError, match="no alignment"):
        ss.view(prj, {"spec": spec, "view": {"file": "nothere"}})


# ---------------------------------------------------------------------------------------------- node: commands, sentences
from test_studiocmd import NODE                         # noqa: E402


def node(body):
    from test_studiocmd import CTX
    src = CTX + "const A = require(process.argv[3]), S = require(process.argv[4]);\n(async () => { const out = await (async () => { " + body + \
        " })(); process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js"),
                        os.path.join(WEB, "studioanalysis.js"), os.path.join(WEB, "studiosentence.js")],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_commands_write_recipes():
    got = node("""
      const r = await runAll(['hbonds /A to /B distance labels', 'hbonds sel to rest salt false', 'contacts /H,L to /A overlap -0.2 waters false',
        'clashes', 'measure sasa /A sum /A:10-20', 'measure buried /A /B', 'measure volume protein spacing 0.3', 'analysis hb1 hide color red',
        '~clashes', 'analysis delete hb2', 'measure buried /A', 'hbonds /A to', 'measure angle /A:1@CA /A:2@CA /A:3@CA',
        'sequence align #1 #2/A by structure', 'roving detail on radius 6 interactions hbonds,contacts fade true', 'roving detail at /A:45', 'roving detail keep', 'roving detail off',
        'hbonds name 9x', 'roving detail on interactions pi', 'hbonds /A to /B style R256 atoms true', 'roving detail label style B:R256 atoms false',
        'roving detail on style "Arg256 (B)" labels all lengths false', 'roving detail label style Q99']);
      return {analysis: r.sp.analysis, seq: r.sp.sequence_view, out: r.out, calls: r.calls.filter(c => c[0] === 'detail'), ann: r.sp.annotations};""")
    an = got["analysis"]
    assert an[0] == {"id": "hb1", "kind": "hbonds", "a": "A", "b": "B", "lengths": True, "labels": True, "visible": False, "color": "#ff0000"}
    assert {"id": "ct1", "kind": "contacts", "a": "H, L", "b": "A", "waters": False, "overlap": -0.2} in an
    assert not any(e["kind"] == "clashes" for e in an) and not any(e["a"] == "A:5" for e in an)
    assert {"id": "sasa1", "kind": "sasa", "a": "A", "sum": "A:10-20"} in an and {"id": "vol1", "kind": "volume", "a": "protein", "spacing": 0.3} in an
    assert any(e["kind"] == "hbonds" and e["a"] == "A:40-50, B:12" and e["lengths"] for e in an)          # (roving detail keep)
    errs = [o[1] for o in got["out"] if o[0] == "err"]
    assert any("two selections" in e for e in errs) and any("rest or both" in e for e in errs) and any("name 9x" in e for e in errs)
    assert any("interactions" in e for e in errs)
    assert got["seq"] == {"objects": [0, 1], "chains": ["#2/A"], "by": "structure"}      # (chain A of model 2 alone: model 1 whole)
    assert got["ann"][-1]["kind"] == "angle"
    assert got["calls"][0][1] == {"radius": 6, "interactions": ["hbonds", "contacts"], "fade": True} and got["calls"][1][2] == "A:45"
    assert {"kind": "hbonds", "a": "A", "b": "B", "label_style": "res1", "label_atoms": True, "labels": True} in [{k: v for k, v in e.items() if k != "id"} for e in an]
    lab = [c[1] for c in got["calls"] if c[1] and "style" in c[1]]
    assert lab[0]["style"] == "chain-res1" and lab[0]["atoms"] is False and lab[0]["radius"] == 8
    assert lab[1]["style"] == "res3-chain" and lab[1]["which"] == "all" and lab[1]["lengths"] is False
    assert any("label style" in e and "R256" in e for e in errs)
    # (keep: the residues' bonds with their labels as shown - lengths, the label form)
    kept = [e for e in an if e["a"] == "A:40-50, B:12"][0]
    assert kept["lengths"] and kept["labels"] and kept["label_style"] == "res3"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_sentences_and_runner():
    got = node("""
      const out = {};
      for (const s of ['show hydrogen bonds between chain A and chain B', 'show the hydrogen bonds of the ligand with the rest', 'find clashes',
        'hide the hydrogen bonds', 'measure the surface area of chain A', 'measure the buried area between chain A and chain B', 'measure the volume of the protein',
        'show the sequence alignment', 'show hydrogen bonds in chain A with distances', 'show the volume at 3 sigma']) out[s] = S.parse(s, {}).commands || null;
      // the runner: atom runs of each selection, hidden models left out, one request per recipe, dashes after the answer
      const T = {n_atoms: 6, res: [0, 0, 1, 1, 2, 2], residues: {obj: [0, 0, 1], key: ['A:1', 'A:2', 'B:1']}};
      const sp = {objects: [{type: 'model', source: {path: 'a'}, visible: true}, {type: 'model', source: {path: 'b'}, visible: false}],
        analysis: [{id: 'hb1', kind: 'hbonds', a: 'A', b: 'rest', lengths: true}]};
      const asked = [];
      let changed = 0;
      const R = A.runner({api: async (p, b) => { asked.push(b); return {kind: 'hbonds', n_hbonds: 1, n_salt_bridges: 0, n: 1, pairs: [{kind: 'hbond', a1: 0, a2: 3, d: 2.9}], seconds: 0}; },
        spec: () => sp, trace: () => T, select: t => (t === 'A' ? Uint8Array.from([1, 0, 0]) : Uint8Array.from([1, 1, 1])), changed: () => changed++});
      R.update(); R.update();
      const got = await R.wait('hb1');
      return {out, asked, state: got.state, dashes: R.dashes(), reveal: R.reveal(), changed};""")
    o = got["out"]
    assert o["show hydrogen bonds between chain A and chain B"] == ["hbonds /A to /B"]
    assert o["show the hydrogen bonds of the ligand with the rest"] == ["hbonds ligand to rest"]
    assert o["find clashes"] == ["clashes"] and o["hide the hydrogen bonds"] == ["~hbonds"]
    assert o["measure the surface area of chain A"] == ["measure sasa /A"] and o["measure the buried area between chain A and chain B"] == ["measure buried /A /B"]
    assert o["measure the volume of the protein"] == ["measure volume protein"] and o["show the sequence alignment"] == ["sequence align"]
    assert o["show hydrogen bonds in chain A with distances"] == ["hbonds /A distance"]
    assert o["show the volume at 3 sigma"] != ["measure volume"]
    assert len(got["asked"]) == 1 and got["asked"][0]["a"] == [[0, 2]] and got["asked"][0]["rest"] is True
    assert got["asked"][0]["scope"] == [[0, 4]]                  # (the rest: of model #1 alone, #2 is hidden)
    assert got["state"] == "done" and got["dashes"][0]["label"] == "2.9 Å" and got["reveal"] == [0, 3] and got["changed"] == 1


# ---------------------------------------------------------------------------------------------- the page
def _chromium():
    from test_studio import _chromium as ok
    return ok()


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_analysis_in_a_browser(tmp_path):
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
    shutil.copy(os.path.join(DATA, "frag_atp_site.pdb"), os.path.join(prj.root, "models", "site.pdb"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    m = mv.read_model(os.path.join(DATA, "frag_atp_site.pdb"))
    r = ifc.analyze(m, ligands="separate", dev="cpu")
    ei = next(f for f in r["interfaces"] if set(f["labels"]) == {"E", "I"})
    # (/E is the chain with its ATP and ions: the expected bonds of the chains as selected, waters out)
    S = sa.SceneAtoms([(0, m)])
    ch = np.array([c.split("\x1f")[0] for c in S.A.chain])
    exp = sa.hbonds(S, (ch == "E") & ~S.A.water, (ch == "I") & ~S.A.water)
    bsa = sa.buried(S, ch == "E", ch == "I")["area"]
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1300, "height": 860})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/site.pdb")
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model", timeout=180000)
            run = lambda line: pg.evaluate("l => window.celerisStudio.command(l).then(m => m, e => 'ERR ' + e.message)", line)   # noqa: E731
            log = lambda: pg.evaluate("() => [...document.querySelectorAll('#cmdlog > *')].map(x => x.textContent)")             # noqa: E731
            spec0 = pg.evaluate("() => JSON.stringify(window.celerisStudio.spec())")
            # H-bonds between the kinase and the peptide without waters: the Interfaces tab's count
            m1 = run("hbonds /E to /I waters false distance")
            assert m1.startswith(f"hb1: {exp['n_hbonds']} hydrogen bond") and exp["n_hbonds"] >= ei["n_hbonds"], m1
            # drawn: the scene's overlay holds its lines; the residues in atoms
            n_d = pg.evaluate("() => window.celerisStudio.scene.analysis.dashes().length")
            assert n_d == exp["n_hbonds"] + exp["n_salt_bridges"]
            # the Analysis tab: its table; a row's click logs view center
            pg.click('[data-t="anl"]')
            pg.wait_for_selector(".anltbl tr[data-k]")
            pg.click(".anltbl tr[data-k='0']")
            pg.wait_for_timeout(400)
            assert any(x.startswith("› view center ") for x in log())
            # areas: SASA and buried area as the server computes them
            m2 = run("measure buried /E /I")
            assert m2.startswith("bsa1: ") and abs(float(m2.split(": ")[1].split(" ")[0].replace(",", "")) - bsa) < 0.06, m2
            assert run("measure sasa /I").startswith("sasa1: ")
            # angle and dihedral by clicks: three / four atoms -> measure angle / dihedral (logged)
            pg.click('[data-t="ann"]')
            pg.click("#mangle")
            xy = pg.evaluate("""() => { const S = window.celerisStudio.scene, T = S.trace, out = [];
              const rc = document.querySelector('#vp canvas').getBoundingClientRect();
              for (let i = 0; i < T.n_atoms && out.length < 60; i += 7) { const p = S.model.screenOf(i); if (p.x > 40 && p.y > 40 && p.x < rc.width - 40 && p.y < rc.height - 40) out.push([p.x + rc.left, p.y + rc.top]); }
              return out; }""")
            for x, y in xy:
                pg.mouse.click(x, y)
                pg.wait_for_timeout(150)
                if any(l.startswith("› measure angle ") for l in log()):
                    break
            assert any(l.startswith("› measure angle ") for l in log()), log()[-4:]
            pg.keyboard.press("Escape")
            # the sequence viewer: aligned, a column's pointer marks residues in the view, a click selects them
            run("sequence on")
            assert "block" in run("sequence align")
            pg.wait_for_selector(".sqcan")
            box = pg.evaluate("() => { const r = document.querySelector('.sqcan').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")
            pg.mouse.move(box[0] + 105, box[1] + 18 + 16 + 7)
            pg.wait_for_timeout(200)
            hov = pg.evaluate("() => document.querySelector('.sqhover').textContent")
            assert "column" in hov and ":" in hov
            pg.mouse.click(box[0] + 105, box[1] + 18 + 16 + 7)
            pg.wait_for_timeout(200)
            assert len(pg.evaluate("() => window.celerisStudio.selected")) == 1
            # the roving detail: a middle click (logged), residues and bonds, Esc: the scene as it was
            run("~hbonds")
            run("analysis delete all")
            # (the scene without its selection: the selection is kept in the scene, and the clicks below select)
            NOSEL = "() => { const s = window.celerisStudio.spec(); delete s.selection; return JSON.stringify(s); }"
            spec1 = pg.evaluate(NOSEL)
            assert run("roving detail on radius 8").startswith("roving detail on")
            xy = pg.evaluate("""() => { const S = window.celerisStudio.scene, T = S.trace, r = S.residueOf('I:20'); let a = -1;
              for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r && T.name[i] === 'CA') a = i;
              const p = S.model.screenOf(a), rc = document.querySelector('#vp canvas').getBoundingClientRect(); return [p.x + rc.left, p.y + rc.top]; }""")
            pg.mouse.click(xy[0], xy[1], button="middle")
            pg.wait_for_function("() => window.celerisStudio.scene.detailState.pairs.length > 0", timeout=60000)
            assert any(l.startswith("› roving detail at ") for l in log())
            d = pg.evaluate("() => window.celerisStudio.scene.detailState")
            assert d["on"] and len(d["residues"]) > 3 and d["labelled"]
            # as an interface is shown: residue labels (Arg256), the bonded atoms' names, lengths; then the R256 form
            import re as _re
            assert any(_re.fullmatch(r"[A-Z][a-z]{2}-?\d+", t) for t in d["labelled"]), d["labelled"]
            assert any(t in ("N", "O", "OG", "OD1", "OD2", "NZ", "OE1", "OE2", "NH1", "NH2", "OH", "NE2", "ND2", "OG1", "NE", "SG", "O2B", "O1B") for t in d["labelled"]), d["labelled"]
            assert run("roving detail label style R256").startswith("roving detail")
            pg.wait_for_function("() => window.celerisStudio.scene.detailState.labelled.some(t => /^[A-Z]-?[0-9]+$/.test(t))", timeout=30000)
            # the table: one row per bond of the site, as the Interfaces tab lists an interface's; a row's click: view center
            n_rows = pg.evaluate("() => (document.querySelectorAll('#rdbonds tr[data-b]') || []).length")
            n_b = pg.evaluate("() => window.celerisStudio.scene.detailState.bonds.filter(b => b.kind !== 'contact').length")
            assert n_rows == n_b > 0
            pg.click('[data-t="sel"]')
            pg.click("#rdbonds tr[data-b='0']")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .in')].some(e => e.textContent.startsWith('› view center') || e.textContent.includes('view center'))")
            assert pg.evaluate(NOSEL) == spec1        # (not in the scene)
            pg.mouse.move(600, 300)
            pg.keyboard.press("Escape")
            pg.wait_for_function("() => !window.celerisStudio.scene.detailState.on", timeout=10000)
            assert any(l.startswith("› roving detail off") for l in log())
            assert pg.evaluate(NOSEL) == spec1
            assert spec0
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
