# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The LigandRestraints job (celeris/ligandrestraints.py) on the CPU: the compound lines and charges read and refused;
a SMILES made into a dictionary with the table of what the structure leaves open (open centres, cis amides, macrocycle,
metal, protonation and tautomer alternatives listed and not chosen); the stated charge checked; a model's ligand giving the
dictionary its atom names and the open hand, a centre the SMILES fixes kept when the model has the other hand, the model's
ligand checked against the restraints (a bond pulled 0.3 A, a flipped centre named); a CCD code and a dictionary file as
sources; the files a RefineModel with `ligand_job` refines with (ligandcif.job_files) and the editor's default dictionaries;
a covalent link of a dictionary ligand restrained.

    CELERIS_DEVICE=cpu pytest -q tests/test_ligand_restraints_job.py
"""
import json
import os

import numpy as np
import pytest

from celeris import jobs
from celeris import ligandcif as lc
from celeris import ligandrestraints as lr
from celeris import modelval as mv
from celeris.project import Project

pytest.importorskip("rdkit")
HERE = os.path.dirname(__file__)
LOG = lambda *a: None          # noqa: E731


def _ccd(code):
    with open(os.path.join(HERE, "data", "ccd", f"{code}.cif"), encoding="utf-8") as f:
        return f.read()


def _ccd_model(code, shift=(0.0, 0.0, 0.0), flip=False):
    """A model holding the CCD entry's heavy atoms at its ideal coordinates (named as the CCD, optionally mirrored), with a
    few alanines about it; and the entry's SMILES."""
    t = _ccd(code)
    c = next(x for x in lc._blocks(t).values() if "_chem_comp_atom" in x)
    rows = [a for a in c["_chem_comp_atom"] if a["type_symbol"].upper() != "H"]
    X = np.array([[lc._f(a[k], 0.0) for k in ("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal")]
                  for a in rows]) + np.asarray(shift)
    if flip:
        X[:, 0] *= -1
    smi = None
    for d in c["_pdbx_chem_comp_descriptor"]:
        if d["type"].upper() == "SMILES_CANONICAL":
            smi = d["descriptor"]
            break
    rec = [("L", 901, code, a["atom_id"], a["type_symbol"].upper(), x, True) for a, x in zip(rows, X)]
    for k in range(6):
        rec.append(("A", k + 1, "ALA", "CA", "C", np.array([20.0 + 4 * k, 20.0, 20.0]), False))
    return _model(rec), smi


def _model(rec):
    from celeris.modelval import Model
    n = len(rec)
    return Model(xyz=np.array([r[5] for r in rec], float), element=np.array([r[4] for r in rec]), b=np.full(n, 20.0),
                 occ=np.ones(n), name=np.array([r[3] for r in rec]), resname=np.array([r[2] for r in rec]),
                 chain=np.array([r[0] for r in rec]), resseq=np.array([str(r[1]) for r in rec]),
                 het=np.array([r[6] for r in rec]))


def _project(tmp_path):
    return Project(str(tmp_path / "prj"))


def _run(p, comp, model_rec=None, model_name="m.cif", **kw):
    mj = None
    if model_rec is not None:
        mj = p.new_job("FitModel", dict(model=model_name), [], "fit")
        mv.write_cif(mj.out("fitted.cif"), model_rec)
        p.set_status(mj, "finished", dict(cc=0.9))
    j = jobs.new_job(p, "LigandRestraints", {"model_job": mj.id} if mj else {}, dict(dict(compounds=comp), **kw))
    s = jobs.registry()["LigandRestraints"].run(p, j, log=LOG)
    return p.job(j.id), s


def test_compound_lines_and_charges():
    assert lr.parse_compounds("# c\nlig1 CC(=O)N\nATP ccd\nX2 ccd:HEM  # note\n") == [
        ("LIG1", "CC(=O)N"), ("ATP", "ccd"), ("X2", "ccd:HEM")]
    assert lr.source_kind("ccd") == ("ccd", "") and lr.source_kind("ccd:atp") == ("ccd", "ATP")
    assert lr.source_kind("ligs/a.sdf") == ("file", "ligs/a.sdf") and lr.source_kind("CCO")[0] == "smiles"
    assert lr.parse_charges("A=-1, b=+2;C=0") == {"A": -1, "B": 2, "C": 0}
    for bad in ("TOOLONGCODE CCO", "A CCO\nA CCC"):
        with pytest.raises(ValueError):
            lr.parse_compounds(bad)
    with pytest.raises(ValueError, match="CODE=number"):
        lr.parse_charges("A:x")


def test_a_smiles_alone_is_a_compound():
    ibu = "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"
    P = lr.parse_compounds
    assert P(ibu) == [("LG1", ibu)]                                              # the chirality and the branches kept as typed
    assert P("CCO\nC") == [("LG1", "CCO"), ("LG2", "C")]                          # (valid codes that RDKit reads as molecules)
    assert P("ATP\nHEM") == [("ATP", "ccd"), ("HEM", "ccd")]                      # a code RDKit cannot read stays its CCD entry
    assert P("ccd:hem") == [("HEM", "ccd:HEM")]
    assert P("CO ccd") == [("CO", "ccd")] and P("CO") == [("LG1", "CO")]          # methanol alone, cobalt by its code
    assert P("[Na+].[Cl-]\nCC(=O)[O-].[Na+]") == [("LG1", "[Na+].[Cl-]"), ("LG2", "CC(=O)[O-].[Na+]")]    # salts: one token
    assert P("CC(=O)[O-]") == [("LG1", "CC(=O)[O-]")]                              # charged
    assert P("ligs/a.sdf") == [("LG1", "ligs/a.sdf")] and lr.source_kind("ligs/a.sdf")[0] == "file"
    # codes taken by the list are skipped, whatever the order; a coded line is not changed
    assert P("CCO\nLG1 CCN\nlg2 CCC\nCCCC") == [("LG3", "CCO"), ("LG1", "CCN"), ("LG2", "CCC"), ("LG4", "CCCC")]
    assert P("CCO", avoid=("LG1", "lg2")) == [("LG3", "CCO")]                      # the model's residue names
    assert P("# note\n\nCCO  # kept\n") == [("LG1", "CCO")]
    # a word that reads as a SMILES and is a residue name of the model is that code (succinate, not S-I-N)
    assert P("SIN") == [("LG1", "SIN")] and P("SIN\nCCO", avoid=("SIN",)) == [("SIN", "ccd"), ("LG1", "CCO")]
    for bad, why in (("C(C)(C)(C)(C)C", "neither a SMILES"), ("TOOLONGCODE CCO", "not a code"), ("ccd:TOOLONG", "1-5 letters"),
                     ("LG1 CCO\nLG1", "twice"), ("CC(=O)N CCO", "not a code")):
        with pytest.raises(ValueError, match=why) as e:
            P(bad)
        assert "one compound per line" in str(e.value) or "twice" in why


def test_a_smiles_alone_runs_and_is_named(tmp_path):
    p = _project(tmp_path)
    lines = []
    j = jobs.new_job(p, "LigandRestraints", {}, dict(compounds="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O\nOPN CC(N)C(=O)O\nCCO"))
    s = jobs.registry()["LigandRestraints"].run(p, j, log=lines.append)
    assert s["made"] == 3 and s["codes"] == ["LG1", "OPN", "LG2"] and s["assigned_codes"] == {"LG1": 1, "LG2": 3}
    assert any("line 1 is a SMILES alone: it is named LG1" in x for x in lines), lines
    j = p.job(j.id)
    E = lc.read(os.path.join(j.path, "ligand_restraints", "LG1.cif"))["LG1"]
    assert lc.validate(E)["ok"] and any(c[5] in ("positiv", "negativ") for c in E["chir"])      # [C@@H] kept: its hand restrained
    d = json.load(open(j.out("conformers.json")))["compounds"]
    c = next(x for x in d if x["code"] == "LG1")
    assert len(c["atoms"]) == 33 and len(c["bonds"]) == 33 and c["chiral"] and c["torsions"] and "<svg" in c["svg"]
    assert all(0 <= i < 33 for b in c["bonds"] for i in b[:2])


def test_a_short_word_is_warned_of_once(tmp_path):
    p = _project(tmp_path)
    j = jobs.new_job(p, "LigandRestraints", {}, dict(compounds="CO"))
    s = jobs.registry()["LigandRestraints"].run(p, j, log=LOG)
    assert s["codes"] == ["LG1"] and [w for w in s["warnings"] if "short word" in w] == [
        "LG1: a short word read as a SMILES; write `CODE ccd` for the dictionary entry of that code"]


def test_a_dictionary_without_coordinates_has_no_conformer(tmp_path):
    """conformers.json is read by a browser: no NaN in it (a dictionary file may hold no coordinates)."""
    import re
    p = _project(tmp_path)
    with open(os.path.join(HERE, "data", "restraints", "LC1_acedrg_style.cif"), encoding="utf-8") as f:
        rows = [ln for ln in f.read().splitlines() if ln.strip() not in ("_chem_comp_atom.x", "_chem_comp_atom.y", "_chem_comp_atom.z")]
    rows = [" ".join(ln.split()[:6]) if re.match(r"^LC1 \S+ \S+ \S+ \S+ -?\d+( -?[\d.]+){3}\s*$", ln) else ln for ln in rows]
    with open(os.path.join(p.root, "my.cif"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    j, s = _run(p, "LC1 my.cif\nCCO")
    assert s["made"] == 2, s["errors"]

    def strict(c):
        raise AssertionError("not JSON: " + c)
    with open(j.out("conformers.json"), encoding="utf-8") as f:
        d = json.loads(f.read(), parse_constant=strict)
    assert [c["code"] for c in d["compounds"]] == ["LG1"]


def test_smiles_job_writes_dictionary_table_and_figure(tmp_path):
    p = _project(tmp_path)
    j, s = _run(p, "PAR CC(=O)Nc1ccc(O)cc1\nALA C[C@H](N)C(=O)[O-]\nOPN CC(N)C(=O)O\nBAD C(C)(C)(C)(C)C", charges="ALA=-1")
    assert s["made"] == 3 and s["failed"] == 1 and s["failed_codes"] == ["BAD"]
    E = lc.read(os.path.join(j.path, "ligand_restraints", "PAR.cif"))["PAR"]
    assert lc.validate(E)["ok"] and E["atoms"][0] == "C1"
    rows = {r["code"]: r for r in json.load(open(j.out("compounds.json")))["compounds"]}
    assert rows["PAR"]["formula"] == "C8H9NO2" and rows["PAR"]["charge"] == 0 and rows["PAR"]["cis_amides"] == 0
    assert rows["ALA"]["charge"] == -1 and rows["ALA"]["chiral_assigned"] == 1 and rows["ALA"]["chiral_open"] == 0
    assert rows["OPN"]["chiral_open"] == 1 and rows["OPN"]["restraint_chiral"] == 1 and rows["OPN"]["chiral_both"] == 1
    assert any("leaves open" in w for w in rows["OPN"]["warnings"])
    # alternatives are listed, the state written is kept
    assert {g["group"] for g in rows["ALA"]["protonation_alternatives"]} >= {"carboxylate"}
    assert rows["PAR"]["tautomers"] and "BAD" in rows and not rows["BAD"]["ok"] and rows["BAD"]["error"]
    assert os.path.getsize(j.out("compound_PAR.png")) > 1000
    L = json.load(open(os.path.join(j.path, lc.LIST)))
    assert sorted(r["code"] for r in L) == ["ALA", "OPN", "PAR"]
    assert os.path.exists(j.out("compounds.csv")) and os.path.exists(j.out("check.csv"))


def test_charge_statement_is_checked_and_a_failure_of_all_fails_the_job(tmp_path):
    p = _project(tmp_path)
    j = jobs.new_job(p, "LigandRestraints", {}, dict(compounds="A CC(=O)[O-]", charges="A=0"))
    with pytest.raises(ValueError, match="charge"):
        jobs.registry()["LigandRestraints"].run(p, j, log=LOG)
    with pytest.raises(ValueError, match="at least one compound"):
        jobs.new_job(p, "LigandRestraints", {}, dict(compounds=""))
    with pytest.raises(ValueError, match="CODE=number"):
        jobs.new_job(p, "LigandRestraints", {}, dict(compounds="A CCO", charges="x"))


def test_cis_amide_macrocycle_and_metal_are_said(tmp_path):
    p = _project(tmp_path)
    j, s = _run(p, "CIS O=C1CCCN1C(=O)C\nMAC C1CC(=O)NCC(=O)NCC(=O)NCC(=O)N1\nFEB c1ccccc1[Fe]", conformers=3)
    rows = {r["code"]: r for r in json.load(open(j.out("compounds.json")))["compounds"]}
    assert rows["MAC"]["macrocycle"] and any("macrocycle" in w for w in rows["MAC"]["warnings"])
    assert rows["FEB"]["metals"] == ["FE"] and any("metal" in w for w in rows["FEB"]["warnings"])
    assert rows["CIS"]["ok"]


def test_model_gives_names_hand_and_the_check(tmp_path):
    p = _project(tmp_path)
    m, smi = _ccd_model("NAG")
    open_smi = "CC(=O)NC1C(O)OC(CO)C(O)C1O"                      # NAG without any stereo mark
    j, s = _run(p, f"NAG {open_smi}", m)
    E = lc.read(os.path.join(j.path, "ligand_restraints", "NAG.cif"))["NAG"]
    heavy = {a for a, e in zip(E["atoms"], E["el"]) if e != "H"}
    assert heavy == {str(n) for n in m.name[:15]}                  # the model's atom names, not C1..
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    assert row["chiral_open"] == 5 and row["atom_names"] == "from the model" and row["model_residue"] == "L:NAG:901"
    assert not any(x[5] == "both" for x in E["chir"])               # the model's hand fills the open centres
    ck = json.load(open(j.out("compounds.json")))["checks"][0]
    assert ck["found"] and ck["bond_rmsd"] < 0.05 and ck["angle_rmsd"] < 4.0 and ck["chirality_inverted"] == []
    assert ck["missing_in_model"] == [] and ck["bonds_off"] == 0


def test_a_stated_hand_wins_over_a_model_of_the_other_hand(tmp_path):
    p = _project(tmp_path)
    m, smi = _ccd_model("NAG", flip=True)                          # the mirror image: every centre of the other hand
    j, s = _run(p, f"NAG {smi}", m)
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    assert any("the model's ligand is" in w for w in row["warnings"])
    ck = json.load(open(j.out("compounds.json")))["checks"][0]
    assert len(ck["chirality_inverted"]) >= 4                      # the restraints hold the compound's hand: the model's is off


def test_a_pulled_bond_is_found_by_the_check(tmp_path):
    p = _project(tmp_path)
    m, smi = _ccd_model("NAG")
    m.xyz[3] += np.array([0.35, 0.0, 0.0])
    j, s = _run(p, f"NAG {smi}", m)
    ck = json.load(open(j.out("compounds.json")))["checks"][0]
    assert ck["bonds_off"] >= 1 and ck["bond_max"] > 0.2 and ck["worst"]


def test_ccd_and_dictionary_file_sources(tmp_path, monkeypatch):
    from celeris import ligandreport as lrep
    p = _project(tmp_path)
    d = os.path.join(p.root, "models", "ccd")
    os.makedirs(d)
    with open(os.path.join(d, "ATP.cif"), "w") as f:
        f.write(_ccd("ATP"))
    ace = os.path.join(HERE, "data", "restraints", "LC1_acedrg_style.cif")
    import shutil
    shutil.copy(ace, os.path.join(p.root, "my.cif"))
    monkeypatch.setattr(lrep, "ccd_file", lambda project, name, fetch=True, log=print:
                        os.path.join(HERE, "data", "ccd", f"{name}.cif") if os.path.exists(os.path.join(HERE, "data", "ccd", f"{name}.cif")) else None)
    j, s = _run(p, "ATP ccd\nXYZ ccd:STI\nLC1 my.cif")
    assert s["made"] == 3, s["errors"]
    assert lc.validate(lc.read(os.path.join(j.path, "ligand_restraints", "XYZ.cif"))["XYZ"])["ok"]
    rows = {r["code"]: r for r in json.load(open(j.out("compounds.json")))["compounds"]}
    assert rows["LC1"]["atom_names"] == "from the dictionary" and rows["ATP"]["source"] == "ccd"


def test_refinemodel_and_the_editor_find_the_dictionaries(tmp_path):
    p = _project(tmp_path)
    j, s = _run(p, "PAR CC(=O)Nc1ccc(O)cc1")
    files = lc.job_files(p, type("J", (), {"params": {"ligand_job": [j.id]}})(), "")
    assert [os.path.basename(f) for f in files] == ["PAR.cif"]
    r = p.new_job("RefineModel", dict(ligand_job=[j.id], model="x.cif"), [j], "refine")
    assert [os.path.basename(f) for f in lc.job_files(p, r, "")] == ["PAR.cif"]
    # the setting's file of the same code wins over the job's
    own = os.path.join(p.root, "PAR.cif")
    open(own, "w").write(open(os.path.join(j.path, "ligand_restraints", "PAR.cif")).read())
    assert lc.job_files(p, r, "PAR.cif")[0] == own
    # the editor offers the finished jobs' dictionaries, newest first
    assert [os.path.basename(f) for f in lc.project_defaults(p)] == ["PAR.cif"]
    assert [os.path.basename(f) for f in lc.session_files(p, r, "")] == ["PAR.cif"]
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    made = jobs.new_job(p, "RefineModel", {"map": rj.id, "ligand_job": [j.id]}, dict(model="x.cif"))
    assert p.job(made.id).params["ligand_job"] == [j.id]
    fit = p.new_job("FitModel", dict(model="m.cif"), [], "fit")
    with pytest.raises(ValueError, match="LigandRestraints|Ligand restraints"):
        jobs.new_job(p, "RefineModel", {"map": rj.id, "ligand_job": [fit.id]}, dict(model="x.cif"))


def test_a_dictionary_ligand_bonded_to_the_polymer_is_linked_by_distance():
    """A ligand of a dictionary made from a SMILES, its N 1.33 A from a protein residue's C (a covalent adduct): the
    link is restrained as it is for a ligand without a dictionary (restraints.build), not left free."""
    from celeris import modelgeom as mg
    from celeris import restraints as rs
    m = mv.read_model(os.path.join(HERE, "data", "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    r = mg.residues(m)
    last = len(r["start"]) - 1
    s, e = int(r["start"][last]), int(r["end"][last])
    nm = m.name.astype(str)
    c = s + int(np.flatnonzero(nm[s:e] == "C")[0])
    ca = s + int(np.flatnonzero(nm[s:e] == "CA")[0])
    u = (m.xyz[c] - m.xyz[ca]) / np.linalg.norm(m.xyz[c] - m.xyz[ca])
    v = np.cross(u, [0.0, 0.0, 1.0])
    v /= np.linalg.norm(v)
    n1 = m.xyz[c] + 1.33 * u
    c2 = n1 + 1.46 * (0.5 * u + 0.866 * v)
    c3 = c2 + 1.52 * u
    ch, num = str(m.chain[c]), str(int(str(r["num"][last]).strip()) + 1)
    lig = mv.Model(xyz=np.vstack([n1, c2, c3]), element=np.array(["N", "C", "C"]), b=np.full(3, 30.0, np.float32),
                   occ=np.ones(3, np.float32), name=np.array(["N1", "C2", "C3"]), resname=np.array(["ZQ9"] * 3),
                   chain=np.array([ch] * 3), resseq=np.array([num] * 3), het=np.ones(3, bool))
    both = mv.Model(*(np.concatenate([getattr(m, f), getattr(lig, f)]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))
    out = lr.build_compound(type("P", (), {"root": "/tmp"})(), "ZQ9", "NCC", lr.LigandRestraintsSettings(), None, {}, LOG)
    assert out["ok"]
    mon = lc.to_monomer(lc.parse(out["text"])["ZQ9"])
    with rs.using_monomers({"ZQ9": mon}):
        T = rs.build(both)
    assert T.links.get("covalent", 0) >= 1 and "ZQ9" not in T.self_restrained


def test_an_sdf_file_is_a_source(tmp_path):
    """A 3D SDF of the project: its coordinates start the optimisation; the table reads its structure."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    p = _project(tmp_path)
    m = Chem.AddHs(Chem.MolFromSmiles("C[C@H](N)C(=O)[O-]"))
    AllChem.EmbedMolecule(m, randomSeed=3)
    os.makedirs(os.path.join(p.root, "ligs"))
    w = Chem.SDWriter(os.path.join(p.root, "ligs", "ala.sdf"))
    w.write(m)
    w.close()
    j, s = _run(p, "ALA ligs/ala.sdf", charges="ALA=-1")
    assert s["made"] == 1, s["errors"]
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    assert row["formula"] == "C3H6NO2-" and row["chiral_assigned"] == 1 and row["chiral_open"] == 0 and row["source"] == "file"
    assert any(x[5] != "both" for x in lc.read(os.path.join(j.path, "ligand_restraints", "ALA.cif"))["ALA"]["chir"])


# ---- cis / trans restraints, a meso compound's hand, repeated atom names, the wording of open centres / double bonds ----

def _entry(smiles, **kw):
    s = lr.LigandRestraintsSettings(**dict(dict(conformers=3), **kw))
    out = lr.build_compound(type("P", (), {"root": "/nonexistent"})(), "ZQ9", smiles, s, None, {}, LOG)
    assert out["ok"], out["info"].get("error")
    return out["entry"], out["info"]


def _tors_of(E, esd=lc.CIS_TRANS_ESD):
    return {t[1:5]: t[5] for t in E["tors"] if t[6] == esd and t[7] == 1}


def test_stated_double_bonds_and_secondary_amides_are_restrained_from_the_molecule():
    """A double bond whose E / Z the SMILES states gets a dihedral at 0 (Z) or 180 (E) from the SMILES - whatever the
    conformer is - and each acyclic secondary amide its trans (or cis) dihedral; a tertiary amide, a lactam and a double bond
    the SMILES leaves open get none, and cis_trans off makes none."""
    E, row = _entry("C/C=C\\C(=O)NC")
    t = _tors_of(E)
    assert sorted(t.values()) == [0.0, 180.0] and row["cis_trans_restrained"] == 2
    assert {n for k in t for n in k[1:3]} >= {"C2", "C3"}
    E, row = _entry("C/C=C/C(=O)NC")
    assert sorted(_tors_of(E).values()) == [180.0, 180.0]
    assert _entry("CC(=O)N(C)C")[1]["cis_trans_restrained"] == 0                 # tertiary
    assert _entry("O=C1NCCC1")[1]["cis_trans_restrained"] == 0                   # a lactam: the ring holds it
    E, row = _entry("CC=CC")                                                     # the SMILES does not say
    assert row["cis_trans_restrained"] == 0 and row["double_bonds_open"] == 1
    assert any("does not state" in w and "planarity" in w for w in row["warnings"])
    assert not any("not restrained to either" in w for w in row["warnings"])
    E, row = _entry("C/C=C\\C(=O)NC", cis_trans="off")
    assert row["cis_trans_restrained"] == 0 and not _tors_of(E)
    # the dictionary reads back with the period-1 rows
    E2 = lc.parse(lc.write(_entry("C/C=C\\C(=O)NC")[0]))["ZQ9"]
    assert sorted(_tors_of(E2).values()) == [0.0, 180.0] and lc.validate(E2)["ok"]


def test_torsions_off_keeps_the_cis_trans_restraints_it_reports():
    """`torsions` off removes the rotatable bonds' torsions; the dihedrals of `cis_trans` on (a stated double bond, a
    secondary amide) are another setting's and stay - they were removed too, while the dictionary's notes went on saying
    "cis / trans restrained: 1 double bond(s) ..., 1 secondary amide(s)"."""
    smi = "C/C=C/C(=O)NCC"
    both = lr.build_compound(None, "LG1", smi, lr.LigandRestraintsSettings(compounds=f"LG1 {smi}"), None, {}, LOG)
    assert both["ok"] and any(not lc.is_cis_trans(t) for t in both["entry"]["tors"])       # (a rotatable bond's)
    off = lr.build_compound(None, "LG1", smi, lr.LigandRestraintsSettings(compounds=f"LG1 {smi}", torsions="off"), None, {}, LOG)
    assert off["ok"]
    tors = off["entry"]["tors"]
    assert len(tors) == 2 and all(lc.is_cis_trans(t) for t in tors) and sorted(abs(t[5]) for t in tors) == [180.0, 180.0]
    assert off["info"]["cis_trans_restrained"] == 2 and off["info"]["restraint_torsions"] == 2
    assert "cis / trans restrained: 1 double bond(s)" in off["info"]["method"]
    none = lr.build_compound(None, "LG1", smi, lr.LigandRestraintsSettings(compounds=f"LG1 {smi}", torsions="off", cis_trans="off"),
                             None, {}, LOG)
    assert none["entry"]["tors"] == [] and "cis / trans" not in none["info"]["method"]
    assert len(lc.parse(off["text"])["LG1"]["tors"]) == 2                                   # (as written and read back)


def test_the_method_note_names_the_embeddings_that_were_compared():
    """The dictionary's note (compounds.csv `method`) said "lowest MMFF94 energy of 10 ETKDGv3 embeddings" for every
    compound; one that MMFF94 has no parameters for (boron here) gets a single embedding and UFF."""
    s = lr.LigandRestraintsSettings(compounds="x", conformers=4)
    ok = lr.build_compound(None, "LG1", "CCCCO", s, None, {}, LOG)
    assert "lowest MMFF94 energy of 4 ETKDGv3 embeddings, MMFF94 optimisation" in ok["info"]["method"]
    b = lr.build_compound(None, "LG2", "OB(O)c1ccccc1CCC", s, None, {}, LOG)
    assert b["ok"] and "MMFF94" not in b["info"]["method"], b["info"]["method"]
    assert "ETKDGv3 embedding, UFF optimisation" in b["info"]["method"]


def test_a_structure_of_several_molecules_is_said():
    """A SMILES with a counter-ion or solvent of several atoms (an acetate salt: "CCN.CC(=O)O") made one residue of two
    molecules with nothing between them, without a word; a single molecule has no such warning."""
    s = lr.LigandRestraintsSettings(compounds="x", conformers=1)
    two = lr.build_compound(None, "LG1", "CCN.CC(=O)O", s, None, {}, LOG)
    assert two["ok"] and any("2 molecules that are not bonded" in w for w in two["info"]["warnings"])
    one = lr.build_compound(None, "LG1", "CCNC(C)=O", s, None, {}, LOG)
    assert one["ok"] and not any("not bonded to each other" in w for w in one["info"]["warnings"])


def test_a_cis_trans_value_that_is_neither_on_nor_off_is_refused(tmp_path):
    """Any `cis_trans` but "off" was taken as on: "no" or "false" restrained the double bonds without a word."""
    p = _project(tmp_path)
    for bad in ("no", "false", ""):
        with pytest.raises(ValueError, match="cis_trans"):
            lr.make_job(p, None, lr.LigandRestraintsSettings(compounds="LG1 CCO", cis_trans=bad))
    for ok in ("on", "off", "Off"):
        lr.make_job(p, None, lr.LigandRestraintsSettings(compounds="LG1 CCO", cis_trans=ok))


def test_a_stated_double_bond_keeps_its_atoms_when_a_far_hydrogen_is_put_back():
    """A 3D molecule with explicit hydrogens, one of them listed first and far from its parent (put back on it by
    _rehydrogenate, which renumbers the atoms after it): the stated E double bond's dihedral is still on the double
    bond's own atoms, not on the atoms one place further on."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("C/C=C/C"))
    assert AllChem.EmbedMolecule(m, randomSeed=3) == 0
    h = next(a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "H")
    m = Chem.RenumberAtoms(m, [h] + [k for k in range(m.GetNumAtoms()) if k != h])     # the hydrogen listed first
    conf = m.GetConformer()
    par = m.GetAtomWithIdx(0).GetNeighbors()[0].GetIdx()
    x, xp = np.array(conf.GetAtomPosition(0)), np.array(conf.GetAtomPosition(par))
    conf.SetAtomPosition(0, (xp + 2.5 * (x - xp) / np.linalg.norm(x - xp)).tolist())  # 2.5 A from its parent
    assert len(lc.stated_double_bonds(Chem, m)) == 1
    E = lc.from_rdkit(m, "ZQ8")
    double = {frozenset(b[:2]) for b in E["bonds"] if b[4] == "double"}
    t = _tors_of(E)
    assert len(t) == 1 and list(t.values()) == [180.0]
    (a, i, j, d), = t
    assert frozenset((i, j)) in double
    single = {frozenset(b[:2]) for b in E["bonds"]}
    assert frozenset((a, i)) in single and frozenset((j, d)) in single and a.startswith("C") and d.startswith("C")


def _embed_model(smiles, code, order=None, seed=7):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    X = mol.GetConformer().GetPositions()
    order = order or list(range(len(heavy)))
    rec = []
    for k, i in enumerate(order):
        a = mol.GetAtomWithIdx(heavy[i])
        rec.append(("L", 901, code, f"{a.GetSymbol()}{k + 1}", a.GetSymbol().upper(), X[heavy[i]], True))
    for k in range(6):
        rec.append(("A", k + 1, "ALA", "CA", "C", np.array([30.0 + 4 * k, 30.0, 30.0]), False))
    return _model(rec)


def test_a_meso_compounds_hand_is_not_reported_as_a_mismatch():
    """meso-2,3-butanediol (R,S): the model's atoms may pair with the SMILES's by either of its symmetric matches; the
    pairing with the fewest differing centres is the model's, so a model of the same compound is never flagged."""
    smi = "C[C@@H](O)[C@H](C)O"
    Chem, _ = lc._rdkit()
    tmpl = lc.rdkit_mol(smiles=smi)
    for order in ([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [4, 3, 5, 1, 0, 2]):
        m = _embed_model(smi, "MSO", order)
        ref, why = lr.model_reference(m, "MSO", tmpl)
        assert ref is not None, why
        assert ref.mismatch == [], order
    # a chiral compound of the other hand is still reported
    other = lc.rdkit_mol(smiles="C[C@H](O)[C@H](C)O")                       # (S,S)
    m = _embed_model(smi, "MSO")
    ref, why = lr.model_reference(m, "MSO", other)
    assert ref is not None and ref.mismatch


def test_repeated_atom_names_in_the_model_ligand_fall_back_to_element_names(tmp_path):
    from celeris.modelval import Model
    m = _embed_model("CCO", "ETH")
    names = np.array(m.name)
    names[1] = names[0]                                                     # two atoms named alike
    m2 = Model(xyz=m.xyz, element=m.element, b=m.b, occ=m.occ, name=names, resname=m.resname, chain=m.chain,
               resseq=m.resseq, het=m.het)
    ref, why = lr.model_reference(m2, "ETH", lc.rdkit_mol(smiles="CCO"))
    assert ref is None and "repeats atom name" in why
    p = _project(tmp_path)
    j, s = _run(p, "ETH CCO", m2)
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    assert row["ok"] and row["atom_names"] == "element + count" and any("repeats atom name" in w for w in row["warnings"])


def test_open_centres_of_a_ccd_entry_do_not_claim_the_models_hand(tmp_path, monkeypatch):
    """A centre left open is 'taken from the model' only where the dictionary is built here from a SMILES / file; a CCD
    entry or a dictionary file keeps its own restraints and the warning says so."""
    p = _project(tmp_path)
    m, smi = _ccd_model("STI")
    orig = lr.analyse

    def open_one(mol):
        info = orig(mol)
        info["chiral_open"] = 1
        return info
    monkeypatch.setattr(lr, "analyse", open_one)
    monkeypatch.setattr("celeris.ligandreport.ccd_file", lambda project, name, fetch=True, log=None:
                        os.path.join(HERE, "data", "ccd", f"{name}.cif"))
    j, s = _run(p, "STI ccd", m)
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    w = [x for x in row["warnings"] if "leaves open" in x or "leave open" in x]
    assert w and not any("taken from the model" in x for x in w) and "kept as they are" in w[0]


def test_a_stated_double_bond_wins_over_a_model_of_the_other_isomer(tmp_path):
    """With a model, the dictionary takes the model's atom names - not its cis / trans: a double bond the SMILES states
    keeps the SMILES' dihedral (and the row says the model's ligand is the other isomer), and a double bond the SMILES
    leaves open gets no cis / trans restraint from the model's coordinates."""
    for stated, model_smiles, want in (("C/C=C/CO", "C/C=C\\CO", 180.0), ("C/C=C\\CO", "C/C=C/CO", 0.0)):
        p = _project(tmp_path / f"s{int(want)}")
        j, s = _run(p, f"ZQ9 {stated}", _embed_model(model_smiles, "ZQ9"))
        E = lc.read(os.path.join(j.path, "ligand_restraints", "ZQ9.cif"))["ZQ9"]
        rec = json.load(open(j.out("compounds.json")))
        row = rec["compounds"][0]
        assert row["atom_names"] == "from the model"
        assert list(_tors_of(E).values()) == [want], _tors_of(E)
        X = dict(zip(E["atoms"], np.asarray(E["xyz"], float)))                # the conformer is that isomer too
        (a, b, c, d), = _tors_of(E)
        assert abs(abs(lc._dihedral(np.array([X[a], X[b], X[c], X[d]]), 0, 1, 2, 3)) - want) < 20.0
        assert any("other isomer" in w for w in row["warnings"]), row["warnings"]
        assert rec["checks"][0]["torsions_off"] >= 1                           # the model's ligand is off its restraint
    p = _project(tmp_path / "same")                                           # the same isomer: no word about it
    j, s = _run(p, "ZQ9 C/C=C/CO", _embed_model("C/C=C/CO", "ZQ9"))
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    assert not any("other isomer" in w for w in row["warnings"]) and row["cis_trans_restrained"] == 1
    p = _project(tmp_path / "open")                                           # not stated: planarity only, as the row says
    j, s = _run(p, "ZQ9 CC=CCO", _embed_model("C/C=C\\CO", "ZQ9"))
    E = lc.read(os.path.join(j.path, "ligand_restraints", "ZQ9.cif"))["ZQ9"]
    row = json.load(open(j.out("compounds.json")))["compounds"][0]
    assert row["atom_names"] == "from the model" and not _tors_of(E) and row["cis_trans_restrained"] == 0
    assert any("does not state" in w for w in row["warnings"])


ATP_CHARGED = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"


def test_a_phosphate_p_is_no_chiral_centre():
    """A phosphate P with two terminal oxygens (=O and O-, or OH: the same atom by resonance or protonation) is no
    stereocentre; charged ATP's alpha and beta P were counted as "chiral centres the SMILES leaves open" (6 centres,
    2 open) and given chiral restraints - with a model, the hand of the model's O1A / O2A naming. A phosphorothioate's P
    (terminal S and O) is a stereocentre and stays one."""
    s = lr.LigandRestraintsSettings(compounds=f"ATP {ATP_CHARGED}")
    model = mv.read_model(os.path.join(os.path.dirname(__file__), "data", "frag_atp_site.pdb"))
    for m in (None, model):
        r = lr.build_compound(None, "ATP", ATP_CHARGED, s, m, {}, LOG)
        assert r["ok"], r
        el = dict(zip(r["entry"]["atoms"], r["entry"]["el"]))
        assert r["info"]["chiral_centres"] == 4 and r["info"]["chiral_open"] == 0, (m is None, r["info"])
        assert [c for c in r["entry"]["chir"] if el[c[1]] == "P"] == []
        assert not any("leaves open" in w for w in r["info"]["warnings"])
    ps = "CCO[P@](=S)([O-])OCC(C)C"
    t = lr.build_compound(None, "LPS", ps, lr.LigandRestraintsSettings(compounds=f"LPS {ps}"), None, {}, LOG)
    el = dict(zip(t["entry"]["atoms"], t["entry"]["el"]))
    assert t["info"]["chiral_centres"] == 1 and [c[1] for c in t["entry"]["chir"] if el[c[1]] == "P"] != []
