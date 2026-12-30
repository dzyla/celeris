# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model interfaces (celeris/interfaces.py, interfacejob.py): the surface pass against closed-form geometry, a synthetic
two-chain model with a known salt bridge / hydrogen bond, symmetry of the numbers under chain order, no interface for
separated chains, the job's files; on a real model (CELERIS_INTERFACES_MODEL: an eight-chain 6KFH placement) the
numbers fastPISA 0.5.0 gives for it. CPU only, seconds."""
import json
import math
import os

import numpy as np
import pytest

from celeris import interfaces as ifc
from celeris import modelval as mv


def _model(atoms):
    """Model from rows (chain, resseq, resname, name, element, x, y, z)."""
    return mv.Model(xyz=np.array([a[5:8] for a in atoms], float), element=np.array([a[4] for a in atoms]),
                    b=np.full(len(atoms), 30.0, np.float32), occ=np.ones(len(atoms), np.float32),
                    name=np.array([a[3] for a in atoms]), resname=np.array([a[2] for a in atoms]),
                    chain=np.array([a[0] for a in atoms]), resseq=np.array([str(a[1]) for a in atoms]),
                    het=np.zeros(len(atoms), bool))


def _pair(shift=0.0, first="A"):
    """Chain A: a Lys whose side chain points along +x, NZ at the origin; chain B: an Asp whose OD1 sits 2.9 A beyond
    it on the same line (a salt bridge that is also a hydrogen bond, every antecedent angle 180 deg), plus a Leu each
    side for some apolar surface."""
    a = [("A", 10, "LYS", n, n[0], -1.5 * k, 0.0, 0.0) for k, n in enumerate(["NZ", "CE", "CD", "CG", "CB", "CA"])]
    a += [("A", 10, "LYS", "N", "N", -8.0, 1.2, 0.0), ("A", 10, "LYS", "C", "C", -8.0, -1.4, 0.0),
          ("A", 10, "LYS", "O", "O", -8.0, -2.6, 0.3)]
    a += [("A", 11, "LEU", n, n[0], x, 3.6, 0.0) for n, x in (("CD1", -0.5), ("CG", -2.0), ("CB", -3.5), ("CA", -5.0))]
    d = 2.9 + shift
    b = [("B", 20, "ASP", "OD1", "O", d, 0.0, 0.0), ("B", 20, "ASP", "CG", "C", d + 1.25, 0.0, 0.0),
         ("B", 20, "ASP", "OD2", "O", d + 1.9, 1.05, 0.0), ("B", 20, "ASP", "CB", "C", d + 2.75, -0.1, 0.0),
         ("B", 20, "ASP", "CA", "C", d + 4.25, -0.1, 0.0), ("B", 20, "ASP", "N", "N", d + 4.9, 1.2, 0.0),
         ("B", 20, "ASP", "C", "C", d + 4.9, -1.4, 0.0), ("B", 20, "ASP", "O", "O", d + 4.9, -2.6, 0.3)]
    b += [("B", 21, "LEU", n, n[0], d + x, 3.6, 0.0) for n, x in (("CD1", 0.6), ("CG", 2.1), ("CB", 3.6), ("CA", 5.1))]
    return _model(a + b if first == "A" else b + a)


def test_surface_matches_spheres():
    """One atom: 4 pi (r + p)^2 exactly; two overlapping atoms: each loses the spherical cap the other covers."""
    m = _model([("A", 1, "ALA", "CB", "C", 0, 0, 0), ("B", 1, "ALA", "CB", "C", 3.0, 0, 0)])
    A = ifc.Atoms(m)
    s = ifc.surfaces(A, dev="cpu")
    R = 1.87 + 1.4
    full = 4 * math.pi * R ** 2
    assert np.allclose(s["asa_alone"], full)
    cap = (1 - 3.0 / (2 * R)) / 2                       # covered fraction of a sphere by an equal one at d = 3 A
    assert abs(s["asa_all"][0] / full - (1 - cap)) < 0.01
    assert len(s["pair_bsa"]) == 2 and np.allclose(s["pair_bsa"], full - s["asa_all"])


def test_salt_bridge_hbond_and_symmetry():
    r = ifc.analyze(_pair(), dev="cpu")
    assert len(r["interfaces"]) == 1
    f = r["interfaces"][0]
    assert f["labels"] == ["A", "B"] and f["area"] > 30
    assert f["n_salt_bridges"] >= 1 and f["n_hbonds"] >= 1 and f["n_disulfides"] == 0
    kinds = {(b["kind"], b["n1"], b["n2"]) for b in f["bonds"]}
    assert ("salt_bridge", "NZ", "OD1") in kinds and ("hbond", "NZ", "OD1") in kinds
    assert f["stab"] == pytest.approx(f["dg"] + ifc.E_HBOND * f["n_hbonds"] + ifc.E_SALT_BRIDGE * f["n_salt_bridges"])
    assert 0 <= f["p_value"] <= 1 and 0 < f["css"] < 1
    assert f["dg_apolar"] + f["dg_polar"] == pytest.approx(f["dg"])
    assert {x["side"] for x in f["residues"]} == {1, 2}
    # the interface area is half the buried area of both sides, and the same with the chains in the other order
    assert f["area"] == pytest.approx(sum(x["bsa"] for x in f["residues"]) / 2)
    g = ifc.analyze(_pair(first="B"), dev="cpu")["interfaces"][0]
    assert g["area"] == pytest.approx(f["area"]) and g["dg"] == pytest.approx(f["dg"])
    assert (g["n_hbonds"], g["n_salt_bridges"]) == (f["n_hbonds"], f["n_salt_bridges"])
    # the residue contact map has the pair as a salt bridge (COCOMAPS's convention: Lys NZ - Asp OD1)
    dom = {(c["r1"], c["r2"]): c["dominant"] for c in f["contact_map"]}
    assert dom.get(("A:10:LYS", "B:20:ASP")) == "salt_bridge"


def test_bent_pair_is_no_hbond():
    """The acceptor beside the donor's antecedent (angle CE-NZ-O under 90 deg): no hydrogen bond, still a salt bridge."""
    rows = [("A", 10, "LYS", n, n[0], -1.5 * k, 0.0, 0.0) for k, n in enumerate(["NZ", "CE", "CD", "CG", "CB", "CA"])]
    rows += [("B", 20, "ASP", "OD1", "O", -1.2, 2.6, 0.0), ("B", 20, "ASP", "CG", "C", -1.2, 3.85, 0.0)]
    f = ifc.analyze(_model(rows), dev="cpu")["interfaces"][0]
    assert f["n_hbonds"] == 0 and f["n_salt_bridges"] >= 1


def test_separated_chains_have_no_interface():
    r = ifc.analyze(_pair(shift=30.0), dev="cpu")
    assert r["interfaces"] == [] and r["bsa_total"] == pytest.approx(0, abs=1e-6)
    assert len(r["molecules"]) == 2


def test_ligands_and_altlocs():
    """A hetero residue is a molecule of its own (separate), part of its chain (merge) or left out (none); of two
    alternate conformers the one with the higher occupancy is kept."""
    rows = [("A", 10, "LYS", n, n[0], -1.5 * k, 0.0, 0.0) for k, n in enumerate(["NZ", "CE", "CD", "CG", "CB", "CA"])]
    rows += [("A", 401, "SO4", "S", "S", 3.4, 0.0, 0.0), ("A", 401, "SO4", "O1", "O", 2.6, 0.6, 0.0)]
    m = _model(rows)
    m.het[-2:] = True
    r = ifc.analyze(m, dev="cpu")
    assert [x["label"] for x in r["molecules"]] == ["A", "[SO4]A:401"] and len(r["interfaces"]) == 1
    assert ifc.analyze(m, ligands="merge", dev="cpu")["interfaces"] == []
    assert len(ifc.analyze(m, ligands="none", dev="cpu")["molecules"]) == 1
    m2 = _model(rows[:6] + [("A", 10, "LYS", "NZ", "N", 5.0, 5.0, 5.0)])
    m2.altloc = np.array(["A"] + [""] * 5 + ["B"])
    m2.occ[[0, 6]] = [0.3, 0.7]
    A = ifc.Atoms(m2)
    assert A.n == 6 and np.allclose(A.xyz[A.name == "NZ"][0], [5, 5, 5])


def test_job_writes_tables_and_page_files(tmp_path):
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mv.write_cif(os.path.join(p.root, "pair.cif"), _pair())
    j = jobs.new_job(p, "Interfaces", {}, dict(model="pair.cif"))
    s = jobs.registry()["Interfaces"].run(p, j, log=lambda *a: None)
    assert s["interfaces"] == 1 and s["largest"] == "A + B" and s["salt_bridges"] >= 1
    j = p.job(j.id)
    d = json.load(open(j.find("interfaces.json"), encoding="utf-8"))
    f = d["interfaces"][0]
    trace = json.load(open(j.find("model_trace.json"), encoding="utf-8"))
    assert all(0 <= b["t1"] < trace["n_atoms"] and 0 <= b["t2"] < trace["n_atoms"] for b in f["bonds"])
    nz = next(b for b in f["bonds"] if b["kind"] == "salt_bridge")
    assert trace["element"][nz["t1"]] == "N" and trace["element"][nz["t2"]] == "O"
    for n in ("interfaces.csv", "interface_residues.csv", "interface_bonds.csv", "contact_map.csv", "surface.mrc",
              "model.cif", "interfaces.png"):
        assert j.find(n), n
    import mrcfile
    with mrcfile.open(j.find("surface.mrc")) as mm:
        v = mm.data
        assert v.max() > d["surface"]["level"] > v.min()          # the surface lies inside the box
    assert "Interfaces" in jobs.registry() and "1 interface" in jobs.registry()["Interfaces"].key(s)


REF = os.environ.get("CELERIS_INTERFACES_MODEL", "")


@pytest.mark.skipif(not os.path.isfile(REF), reason="CELERIS_INTERFACES_MODEL: an eight-chain 6KFH model")
def test_real_model_matches_fastpisa():
    """fastPISA 0.5.0 (its python surface engine) on the same eight-chain connexin model: eight neighbour interfaces of
    1539-1570 A^2, dG -17.5 to -17.8 kcal/mol; A + B 1559.09 A^2, -17.71, 7 H-bonds, 4 salt bridges."""
    r = ifc.analyze(mv.read_model(REF), dev="cpu")
    f = {x["label"]: x for x in r["interfaces"]}
    assert len(f) == 8 and all(1500 < x["area"] < 1600 for x in f.values())
    ab = f["A + B"]
    assert ab["area"] == pytest.approx(1559.09, abs=0.02) and ab["dg"] == pytest.approx(-17.71, abs=0.01)
    assert (ab["n_hbonds"], ab["n_salt_bridges"], ab["n_disulfides"]) == (7, 4, 0)
    assert ab["p_value"] == pytest.approx(0.528, abs=0.001) and ab["css"] == pytest.approx(0.912, abs=0.001)


def test_joined_chains_meet_as_one_side():
    """groups: chains joined into one molecule (an antibody's H + L against an antigen): contacts within a group are no
    interface, the group meets the rest as one side ('B+C'), its area between the largest single pair's and their sum;
    a chain in two groups or one the model lacks is refused."""
    m = _pair()
    shift = np.array([0.0, 0.0, 4.2])                    # chain C: chain B again, 4.2 A along z (touching A and B)
    rows = [i for i in range(len(m.xyz)) if m.chain[i] == "B"]
    m2 = _model([(str(m.chain[i]), int(m.resseq[i]), str(m.resname[i]), str(m.name[i]), str(m.element[i]), *m.xyz[i])
                 for i in range(len(m.xyz))]
                + [("C", int(m.resseq[i]), str(m.resname[i]), str(m.name[i]), str(m.element[i]), *(m.xyz[i] + shift))
                   for i in rows])
    plain = ifc.analyze(m2, dev="cpu")["interfaces"]
    by = {tuple(sorted(f["labels"])): f["area"] for f in plain}
    assert ("A", "B") in by and ("A", "C") in by and ("B", "C") in by, by
    joined = ifc.analyze(m2, dev="cpu", groups="B+C")["interfaces"]
    assert [sorted(f["labels"]) for f in joined] == [["A", "B+C"]]
    assert max(by[("A", "B")], by[("A", "C")]) - 1 <= joined[0]["area"] <= by[("A", "B")] + by[("A", "C")] + 1
    assert ifc.analyze(m2, dev="cpu", groups=[["A", "B", "C"]])["interfaces"] == []
    with pytest.raises(ValueError, match="two groups"):
        ifc.groups_of("A+B, B+C")
    with pytest.raises(ValueError, match="no chain Z"):
        ifc.analyze(m2, dev="cpu", groups="B+Z")


def test_joined_chains_in_a_scene(tmp_path):
    """Studio: interfaces_of(path, groups) (cached per grouping) and the scene's interface.groups (viewspec): kept as
    lists, refused when a chain is in two groups."""
    from celeris import studio, viewspec
    p = str(tmp_path / "pair.cif")
    mv.write_cif(p, _pair())
    d = studio.interfaces_of(p)
    assert [f["labels"] for f in d["interfaces"]] == [["A", "B"]] and d["groups"] == []
    assert studio.interfaces_of(p, groups="A+B")["interfaces"] == []          # (one side: nothing to meet)
    assert studio.interfaces_of(p)["interfaces"]                               # (the plain result still cached apart)
    sp = viewspec.normalize({"objects": [{"model": {"pdb": "1ABC"}}], "interface": {"object": 0, "a": "H+L", "b": "A", "groups": "H+L"}})
    assert sp["interface"]["groups"] == [["H", "L"]]
    with pytest.raises(ValueError, match="two groups"):
        viewspec.normalize({"objects": [{"model": {"pdb": "1ABC"}}], "interface": {"object": 0, "a": "H+L", "b": "A", "groups": [["H", "L"], ["L", "A"]]}})


def test_a_left_out_ion_does_not_veto_a_hydrogen_bond():
    """With ligands "none" a Mg ion beside the acceptor is left out of the surfaces and contacts, but it
    still vetoed the hydrogen bond (the metal search ran over every atom): zero hydrogen bonds with it, one without, at
    the same area. Kept as its own molecule (separate) it still vetoes."""
    base = _pair()
    mg = _model([("C", 501, "MG", "MG", "MG", 2.9, 0.0, -2.2)])
    mg.het[:] = True
    both = mv.Model(**{k: np.concatenate([getattr(base, k), getattr(mg, k)]) for k in
                       ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")})
    without = ifc.analyze(base, ligands="none", dev="cpu")["interfaces"][0]
    left_out = ifc.analyze(both, ligands="none", dev="cpu")["interfaces"][0]
    assert without["n_hbonds"] >= 1 and left_out["n_hbonds"] == without["n_hbonds"], (left_out["n_hbonds"],
                                                                                      without["n_hbonds"])
    assert left_out["area"] == pytest.approx(without["area"])
    kept = [f for f in ifc.analyze(both, ligands="separate", dev="cpu")["interfaces"] if f["labels"] == ["A", "B"]][0]
    assert kept["n_hbonds"] < without["n_hbonds"]
    # a Zn of the acceptor's own chain 1.76 Å from it, at 55 deg to the donor - inside the
    # antecedent search, so a left-out ion still vetoed the bond there
    zn = _model([("B", 501, "ZN", "ZN", "ZN", 1.9, 1.45, 0.0)])
    zn.het[:] = True
    with_zn = mv.Model(**{k: np.concatenate([getattr(base, k), getattr(zn, k)]) for k in
                          ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")})
    got = ifc.analyze(with_zn, ligands="none", dev="cpu")["interfaces"][0]
    assert got["n_hbonds"] == without["n_hbonds"], (got["n_hbonds"], without["n_hbonds"])


def test_a_chain_of_waters_alone_is_refused_with_its_reason(tmp_path):
    """Chains holding only waters gave no interfaces and then crashed in the surface map (min / max of an
    empty array)."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    w = _model([("W", k, "HOH", "O", "O", 4.0 * k, 0.0, 0.0) for k in range(1, 5)])
    w.het[:] = True
    both = mv.Model(**{k: np.concatenate([getattr(_pair(), k), getattr(w, k)]) for k in
                       ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")})
    mv.write_cif(os.path.join(p.root, "pw.cif"), both)
    j = jobs.new_job(p, "Interfaces", {}, dict(model="pw.cif", chains="W"))
    with pytest.raises(ValueError, match="nothing to analyse"):
        jobs.registry()["Interfaces"].run(p, j, log=lambda *a: None)


def test_interfaces_under_min_area_are_said_not_called_absent(tmp_path):
    """With min_area_a2 above the only interface's area the page said no molecules bury surface in each
    other (beside a positive total), and the composition warning came from the filtered rows."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mv.write_cif(os.path.join(p.root, "pair.cif"), _pair())
    j = jobs.new_job(p, "Interfaces", {}, dict(model="pair.cif", min_area_a2=1e5))
    s = jobs.registry()["Interfaces"].run(p, j, log=lambda *a: None)
    d = json.load(open(p.job(j.id).find("interfaces.json"), encoding="utf-8"))
    assert d["interfaces"] == [] and d["interfaces_measured"] == 1 and d["bsa_total"] > 0
    assert any("left out of the tables" in w for w in s["warnings"]), s["warnings"]
    assert not any("no ligands" in w for w in s["warnings"]), s["warnings"]
    rows = [("A", 10, "LYS", n, n[0], -1.5 * k, 0.0, 0.0) for k, n in enumerate(["NZ", "CE", "CD", "CG", "CB", "CA"])]
    rows += [("A", 401, "SO4", "S", "S", 3.4, 0.0, 0.0), ("A", 401, "SO4", "O1", "O", 2.6, 0.6, 0.0)]
    m = _model(rows)
    m.het[-2:] = True
    mv.write_cif(os.path.join(p.root, "lig.cif"), m)
    j = jobs.new_job(p, "Interfaces", {}, dict(model="lig.cif", min_area_a2=1e5))
    s = jobs.registry()["Interfaces"].run(p, j, log=lambda *a: None)
    assert not any("no ligands" in w for w in s["warnings"]) and any("left out" in w for w in s["warnings"]), \
        s["warnings"]


def test_an_rna_with_an_unlisted_modified_base_is_nucleic():
    """A nucleic chain holding a modified nucleotide the residue table does not list (a tRNA's wybutosine, YYG) was
    called Protein in the molecule table: the linked residue joined the chain, and one name outside the table made
    the chain a protein. Its kind follows what the listed residues mostly are."""
    rows = []
    for k, rn in enumerate(["G", "YYG", "A", "C"]):
        x = 6.0 * k
        rows += [("A", k + 1, rn, "P", "P", x, 0.0, 0.0), ("A", k + 1, rn, "C4'", "C", x + 2.2, 1.0, 0.0),
                 ("A", k + 1, rn, "O3'", "O", x + 4.4, 0.0, 0.0)]            # O3' 1.6 A from the next P
    m = _model(rows)
    m.het[3:6] = True
    A = ifc.Atoms(m)
    assert [(x["label"], x["kind"]) for x in A.molecules] == [("A", "NucleicAcid")]
    assert ifc.Atoms(m, ligands="merge").molecules[0]["kind"] == "NucleicAcid"
    prot = _pair()
    assert [x["kind"] for x in ifc.Atoms(prot).molecules] == ["Protein", "Protein"]


def test_surface_counts_do_not_depend_on_the_chunks():
    """The surface pass takes the atoms in the order of their neighbour counts and pads each chunk to its own largest
    count: the areas and the burial by each partner are those of any other chunking, point for point."""
    rng = np.random.default_rng(3)
    rows = []
    for c, off in (("A", 0.0), ("B", 9.0)):
        xyz = rng.uniform(0, 12, (150, 3)) + [off, 0, 0]
        rows += [(c, i // 5 + 1, "ALA", f"C{i % 5}", "C", *p) for i, p in enumerate(xyz)]
    A = ifc.Atoms(_model(rows))
    a, b, c = ifc.surfaces(A, dev="cpu"), ifc.surfaces(A, dev="cpu", chunk=7), ifc.surfaces(A, dev="cpu", chunk=10 ** 6)
    assert a["pair_bsa"].sum() > 100
    for k in a:
        assert np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k]), k


def test_rings_are_built_for_the_residues_in_contact_only(monkeypatch):
    """The ring geometry of an interface is made from the residues its contacts name, not from every atom of both
    molecules (a ribosome's ions each rebuilt the rRNA's rings): the classes are those of rings made from all atoms."""
    hexagon = [(1.39 * math.cos(math.radians(60 * k)), 1.39 * math.sin(math.radians(60 * k))) for k in range(6)]
    ring = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
    rows = []
    for c, z in (("A", 0.0), ("B", 3.7)):
        rows += [(c, 5, "PHE", n, "C", x, y, z) for n, (x, y) in zip(ring, hexagon)]
        rows += [(c, 5, "PHE", "CB", "C", 2.9, 0.0, z), (c, 5, "PHE", "CA", "C", 3.6, 1.3, z)]
        rows += [(c, 40, "PHE", n, "C", x + 30.0, y, z + (40.0 if c == "B" else 0.0)) for n, (x, y) in zip(ring, hexagon)]
    m = _model(rows)
    seen = []
    real = ifc._Rings

    class Counted(real):
        def __init__(self, A, ids):
            seen.append(len(list(ids)))
            super().__init__(A, ids)

    class Whole(real):
        def __init__(self, A, ids):
            super().__init__(A, np.flatnonzero(A.mol >= 0))
    monkeypatch.setattr(ifc, "_Rings", Counted)
    r = ifc.analyze(m, dev="cpu")
    monkeypatch.setattr(ifc, "_Rings", Whole)
    w = ifc.analyze(m, dev="cpu")
    f, g = r["interfaces"][0], w["interfaces"][0]
    assert f["n_pi"] > 0 and f["population"] == g["population"] and f["contact_map"] == g["contact_map"]
    assert seen == [16]                               # the two stacked residues' atoms, not the far rings'
