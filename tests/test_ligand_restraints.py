# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Restraint dictionaries for new ligands (celeris/ligandcif.py) on the CPU: an eLBOW dictionary (geostd's LAC, as published)
and one in AceDRG's layout read and checked; the checks refuse a dictionary in nm / pm / radians, terms naming undefined
atoms, unbonded heavy atoms and a model residue with atoms the dictionary lacks; a written dictionary reads back the same;
registered, restraints.build restrains the residue by it (and the library is as before afterwards); a RefineModel job
copies its dictionaries into its folder and runs with them; the editor's ops add / remove a dictionary, rebuild the
model's restraints and reopen with them; RDKit (skipped without it): ATP, NAG and HEM from the CCD against the CCD's ideal
coordinates and geostd, a SMILES made into restraints and placed into its density, the refusal without RDKit.

    CELERIS_DEVICE=cpu pytest -q tests/test_ligand_restraints.py
"""
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import ligandcif as lc
from celeris import modelbuild as mb
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import restraints as rs

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)
HERE = os.path.dirname(__file__)
ELBOW = os.path.join(HERE, "data", "restraints", "LAC_elbow.cif")
ACEDRG = os.path.join(HERE, "data", "restraints", "LC1_acedrg_style.cif")


def _text(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def _residue(E, code=None, chain="L", num="901", shift=(0.0, 0.0, 0.0)):
    """The dictionary's heavy atoms as a model residue at its own coordinates (+ shift)."""
    mon = lc.to_monomer(E)
    names = mon["atoms"]
    X = np.array([mon["ideal"][a] for a in names]) + np.asarray(shift)
    return mb._make(names, mon["el"], X, code or E["code"], chain, num, 20.0, het=True)


@pytest.fixture(autouse=True)
def _clean_library():
    yield
    rs.unregister_monomers()


def test_elbow_and_acedrg_dictionaries_read():
    E = lc.read(ELBOW)["LAC"]
    A = lc.read(ACEDRG)["LC1"]
    for x, code in ((E, "LAC"), (A, "LC1")):
        v = lc.validate(x)
        assert v["ok"], v
        assert v["counts"] == dict(atoms=11, heavy=6, hydrogens=5, bonds=10, angles=16, torsions=9, chiral=1, planes=1)
        m = lc.to_monomer(x)
        assert m["atoms"] == ["C1", "C2", "C3", "O1", "O2", "OXT"] and len(m["bonds"]) == 5
        assert sorted(m["h"]) == ["C2", "C3", "O2"] and len(m["h"]["C3"]) == 3
        assert m["chir"] == [[1, 0, 2, 4, -1]]          # (C2 C1 C3 O2 negativ / negative)
        assert len(m["planes"]) == 1 and len(m["planes"][0][0]) == 4
        assert m["ideal"] is not None and x["title"].upper() == "(2R)-2-HYDROXYPROPANOIC ACID"
    # value_dist (the electron-cloud length) is the target, not value_dist_nucleus (C-H 0.97, not 1.09)
    assert {(b[0], b[1]): b[2] for b in A["bonds"]}[("C2", "H2")] == pytest.approx(0.97)
    # the file's chirality sign agrees with the restraints' volume (a - c) . ((b - c) x (d - c))
    ix = {a: i for i, a in enumerate(E["atoms"])}
    _i, c, a, b, d, sg = E["chir"][0]
    assert sg.startswith("neg") and lc.signed_volume(E["xyz"], ix[c], ix[a], ix[b], ix[d]) < 0


def _edit(text, fn):
    """The dictionary with every number of one loop changed by fn(category, column, value)."""
    out, cols, cat = [], [], None
    for ln in text.splitlines():
        s = ln.strip()
        if s == "loop_":
            cols, cat = [], None
        elif s.startswith("_") and "." in s:
            cat = s.split(".")[0]
            cols.append(s.split(".")[1])
        elif cat and s and not s.startswith(("#", ";", "data_")):
            parts = s.split()
            if len(parts) == len(cols):
                parts = [fn(cat, k, v) for k, v in zip(cols, parts)]
                ln = " " + "  ".join(parts)
        out.append(ln)
    return "\n".join(out) + "\n"


def test_checks_refuse_what_refinement_cannot_use():
    t = _text(ELBOW)
    nm = _edit(t, lambda c, k, v: f"{float(v) / 10:.4f}" if c == "_chem_comp_bond" and k.startswith("value_dist") else v)
    assert any("nm, not A" in e for e in lc.validate(lc.parse(nm)["LAC"])["errors"])
    pm = _edit(t, lambda c, k, v: f"{float(v) * 100:.1f}" if c == "_chem_comp_bond" and k.startswith("value_dist") else v)
    assert any("pm, not A" in e for e in lc.validate(lc.parse(pm)["LAC"])["errors"])
    rad = _edit(t, lambda c, k, v: f"{np.radians(float(v)):.5f}" if c == "_chem_comp_angle" and k == "value_angle" else v)
    assert any("radians" in e for e in lc.validate(lc.parse(rad)["LAC"])["errors"])
    und = t.replace(" LAC  C2  O2   single", " LAC  C2  O9   single")
    v = lc.validate(lc.parse(und)["LAC"])
    assert any("does not define: O9" in e for e in v["errors"]) and any("heavy atom: O2" in e for e in v["errors"])
    E = lc.parse(t)["LAC"]
    v = lc.validate(E, model_atoms=["C1", "C2", "C3", "O1", "O2", "OXT", "N9"])
    assert not v["ok"] and v["model_extra"] == ["N9"]
    v = lc.validate(E, model_atoms=["C1", "C2", "C3", "O1", "O2"])
    assert v["ok"] and v["model_missing"] == ["OXT"]
    with pytest.raises(ValueError, match="not a restraint dictionary"):
        lc.parse("data_x\n_cell.length_a 10\n")


def test_chiral_centre_naming_a_hydrogen_and_odd_signs():
    """A centre given with its hydrogen (AceDRG writes CH centres so) is held through its other heavy neighbour with the
    hand the coordinates give: the same restraint as the heavy-atom form; an unknown volume_sign is a warning (both)."""
    t = _text(ELBOW)
    X = lc.parse(t)["LAC"]
    ix = {a: i for i, a in enumerate(X["atoms"])}
    v = lc.signed_volume(X["xyz"], ix["C2"], ix["C1"], ix["C3"], ix["H2"])
    sign = "positiv" if v > 0 else "negativ"
    hform = t.replace("C2  C1  C3  O2  negativ", f"C2  C1  C3  H2  {sign}")
    assert lc.to_monomer(lc.parse(hform)["LAC"])["chir"] == [[1, 0, 2, 4, -1]]
    odd = t.replace("O2  negativ", "O2  planar")
    v = lc.validate(lc.parse(odd)["LAC"])
    assert v["ok"] and any("planar" in w for w in v["warnings"])
    assert lc.to_monomer(lc.parse(odd)["LAC"])["chir"][0][4] == 0


def test_written_dictionary_reads_back():
    E = lc.read(ELBOW)["LAC"]
    E2 = lc.parse(lc.write(E))["LAC"]
    assert lc.validate(E2)["ok"] and E2["atoms"] == E["atoms"]
    for k in ("bonds", "angles", "tors", "chir"):
        assert len(E2[k]) == len(E[k])
    assert [b[:3] for b in E2["bonds"]] == [(a, b, round(d, 3)) for a, b, d, *_ in E["bonds"]]
    assert np.allclose(E2["xyz"], E["xyz"], atol=1e-4)


def test_a_registered_dictionary_restrains_the_ligand():
    E = lc.read(ELBOW)["LAC"]
    m = _residue(E)
    assert rs.monomer_of("LAC") is None
    T0 = rs.build(m)
    assert "LAC" in T0.self_restrained
    with rs.using_monomers({"LAC": lc.to_monomer(E)}):
        T = rs.build(m)
        assert T.self_restrained == [] and T.n_h == 4 and rs.user_key()      # (the OH hydrogen rotates: not ridden)
        want = {frozenset(b[:2]): b[2] for b in E["bonds"] if "H" not in b[0] + b[1][:1]}
        got = {frozenset((str(T.names[i]), str(T.names[j]))): d for (i, j), (d, _s) in zip(T.bonds, T.bond_v)}
        assert all(got[k] == pytest.approx(v) for k, v in want.items() if k in got) and len(got) == 5
        assert len(T.chir) == 1 and T.chir_v[0] < 0 and len(T.tors) >= 1
        idl = mb.ideal("LAC")                          # the file's own coordinates, never the disk cache
        assert np.allclose(idl["C2"], lc.to_monomer(E)["ideal"]["C2"])
    assert rs.monomer_of("LAC") is None and rs.user_key() == ""


def test_a_dictionary_replaces_the_library_entry_and_gives_it_back():
    lib = rs.monomer_of("ATP")
    mine = dict(lib, bonds=[list(b) for b in lib["bonds"]], user=dict(code="ATP", source="test"))
    mine["bonds"][0][2] = 1.7
    rs.register_monomers({"ATP": mine})
    assert rs.monomer_of("ATP")["bonds"][0][2] == 1.7 and "ATP" in rs._REPLACED
    rs.unregister_monomers(["ATP"])
    assert rs.monomer_of("ATP") is lib and rs.monomer_of("ATP")["bonds"][0][2] != 1.7


class _Job:
    def __init__(self, root, name="005_RefineModel_x", params=None):
        self.path, self.name, self.params, self.id = os.path.join(root, "jobs", name), name, dict(params or {}), name[:3]
        os.makedirs(self.path, exist_ok=True)

    def out(self, n):
        return os.path.join(self.path, n)

    def find(self, n):
        p = self.out(n)
        return p if os.path.exists(p) else None


def test_refine_model_job_keeps_and_uses_its_dictionaries(tmp_path, monkeypatch):
    from celeris import modelrefine as mr
    root = str(tmp_path)
    os.makedirs(os.path.join(root, "models", "restraints"))
    src = os.path.join(root, "models", "restraints", "LAC.cif")
    with open(src, "w", encoding="utf-8") as f:
        f.write(_text(ELBOW))
    parent = _Job(root, "004_RefineModel_p")                 # a job it starts from, refined with LC1
    lc.keep_with_job(parent, [ACEDRG])
    job = _Job(root, params=dict(model_job="004", ligand_restraints="models/restraints/LAC.cif"))
    prj = SimpleNamespace(root=root, job=lambda j: parent if str(j) in ("004", parent.name) else job)
    seen = {}

    def fake(project, j, log=print, ligand_restraints=None):
        seen["inside"] = sorted(c for c in ("LAC", "LC1") if rs.monomer_of(c) is not None)
        seen["recs"] = ligand_restraints
        return {}
    monkeypatch.setattr(mr, "_run_refine_model", fake)
    monkeypatch.setattr(mr, "settings_of", lambda j, cls: cls(ligand_restraints=j.params["ligand_restraints"]))
    mr.run_refine_model.__wrapped__(prj, job)
    assert seen["inside"] == ["LAC", "LC1"] and {r["code"] for r in seen["recs"]} == {"LAC", "LC1"}
    assert rs.monomer_of("LAC") is None and rs.monomer_of("LC1") is None        # (the process' library as before)
    L = json.load(open(job.out(lc.LIST), encoding="utf-8"))
    assert sorted(r["file"] for r in L) == ["LAC.cif", "LC1_acedrg_style.cif"]
    assert all(os.path.exists(job.out(r["path"])) for r in L)
    with pytest.raises(ValueError, match="no file"):
        lc.check_setting(prj, "models/restraints/NONE.cif")
    lc.check_setting(prj, "models/restraints/LAC.cif")


@pytest.fixture(scope="module")
def withlig():
    """The protein fragment and LAC (its dictionary's coordinates) 8 A off its surface, in one synthetic map."""
    from scipy.spatial import cKDTree
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    E = lc.read(ELBOW)["LAC"]
    lig = _residue(E)
    X = np.asarray(lig.xyz, float) - np.asarray(lig.xyz, float).mean(0)
    c0, P = np.asarray(m.xyz, float).mean(0), np.asarray(m.xyz, float)
    u = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    for s in np.arange(4.0, 40.0, 0.5):
        Y = X + c0 + s * u
        if cKDTree(P).query(Y)[0].min() > 3.4:
            break
    lig = mb._make(list(lig.name), list(lig.element), Y, "LAC", "L", 901, 20.0, het=True)
    both = mz.cat_models([m, lig])
    v, o = synth(both)
    return both, v, o


def test_editor_adds_removes_and_reopens_with_a_dictionary(withlig, tmp_path):
    both, v, o = withlig
    eng = mz.ZoneEngine(both, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path / "edit")
    os.makedirs(eng.edit_path)
    prj = SimpleNamespace(root=str(tmp_path))
    j = SimpleNamespace(data_path=str(tmp_path), find=lambda n: None, params={})
    assert "LAC" in eng.T.self_restrained
    bad = _text(ELBOW).replace(" LAC  C2  O2   single", " LAC  C2  O9   single")
    out = mz._handle(prj, j, eng, "restraints_add", dict(text=bad, name="bad.cif"))
    assert out["used"] is False and out["validation"]["errors"] and rs.monomer_of("LAC") is None
    out = mz._handle(prj, j, eng, "restraints_add", dict(text=_text(ELBOW), name="LAC_elbow.cif"))
    assert out["used"] and out["retopo"] and out["code"] == "LAC"
    assert not {"ok", "state"} & set(out)            # (the worker answers dict(ok=True, **out, state=...))
    assert "LAC" not in eng.T.self_restrained and len(eng.T.chir) >= 1
    assert os.path.exists(tmp_path / "models" / "restraints" / "LAC.cif")
    lst = mz._handle(prj, j, eng, "ligand_restraints", {})
    assert [r["code"] for r in lst["restraints"]] == ["LAC"] and lst["restraints"][0]["in_model"] == 1
    assert lc.session_paths(SimpleNamespace(root=str(tmp_path))) == ["models/restraints/LAC.cif"]
    # a new worker (process) of the same session: registered again from the edit folder's list before the topology
    rs.unregister_monomers()
    recs = lc.open_session(prj, j, eng.edit_path)
    assert [r["code"] for r in recs] == ["LAC"] and rs.monomer_of("LAC") is not None
    eng.root = str(tmp_path)                         # (what Save as job hands RefineModel: still there after a reopen)
    assert lc.session_paths(eng) == ["models/restraints/LAC.cif"]
    L = json.load(open(os.path.join(eng.edit_path, lc.LIST), encoding="utf-8"))
    assert not os.path.isabs(L[0]["path"])            # (relative to the edit folder: a moved project still finds it)
    out = mz._handle(prj, j, eng, "restraints_remove", dict(code="LAC"))
    assert out["retopo"] and "LAC" in eng.T.self_restrained and rs.monomer_of("LAC") is None
    assert json.load(open(os.path.join(eng.edit_path, lc.LIST), encoding="utf-8")) == []
    with pytest.raises(ValueError, match="not a restraint dictionary"):
        mz._handle(prj, j, eng, "restraints_add", dict(text=_text(os.path.join(HERE, "data", "ccd", "ATP.cif"))))


# ------------------------------------------------------------------------------------------------- RDKit
def _ccd_reference(code):
    t = _text(os.path.join(HERE, "data", "ccd", f"{code}.cif"))
    c = next(x for x in lc._blocks(t).values() if "_chem_comp_atom" in x)
    names = [a["atom_id"] for a in c["_chem_comp_atom"]]
    el = [a["type_symbol"].upper() for a in c["_chem_comp_atom"]]
    X = [[lc._f(a[k], 0.0) for k in ("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal")]
         for a in c["_chem_comp_atom"]]
    bonds = [(b["atom_id_1"], b["atom_id_2"]) for b in c["_chem_comp_bond"]]
    return t, lc.reference_from_coordinates(names, el, X, bonds)


@pytest.mark.parametrize("code,bond_a,angle_deg", [("ATP", 0.025, 6.5), ("NAG", 0.02, 3.5), ("HEM", 0.06, 4.0)])
def test_rdkit_restraints_against_the_ccd(code, bond_a, angle_deg):
    """RDKit restraints of CCD entries (their names, charges and bond orders; MMFF94, HEM's iron by UFF on the organic
    atoms) against the CCD's ideal coordinates; ATP / NAG against geostd too. The numbers: the module's eval record."""
    pytest.importorskip("rdkit")
    t, ref = _ccd_reference(code)
    E = lc.from_rdkit(lc.rdkit_mol(ccd_text=t), code)
    v = lc.validate(E)
    assert v["ok"], v
    g = lc.geometry_vs(E, *ref)
    assert g["n_bonds"] >= 15 and g["bond_rmsd"] < bond_a and g["angle_rmsd"] < angle_deg, g
    if rs.monomer_of(code) is not None:
        g2 = lc.geometry_vs(E, *lc.reference_from_monomer(rs.monomer_of(code)))
        # (HEM: the library's own entry, measured in PDB entries, has the iron-pyrrole bonds that UFF does not: 0.039 A)
        assert g2["bond_rmsd"] < (0.045 if code == "HEM" else 0.035) and g2["angle_rmsd"] < 5.0, g2
    # the dictionary RDKit made restrains the CCD's ideal coordinates without a broken hand
    mon = lc.to_monomer(E)
    with rs.using_monomers({code: mon}):
        heavy = [a for a, e in zip(E["atoms"], E["el"]) if e != "H"]
        X = np.array([mon["ideal"][a] for a in heavy])
        T = rs.build(mb._make(heavy, [e for e in E["el"] if e != "H"], X, code, "L", 1, 20.0, het=True))
        assert T.self_restrained == []
        if len(T.chir):
            xc = X[T.chir]
            vol = np.einsum("ij,ij->i", xc[:, 1] - xc[:, 0], np.cross(xc[:, 2] - xc[:, 0], xc[:, 3] - xc[:, 0]))
            assert np.all(np.sign(vol[~T.chir_abs]) == np.sign(T.chir_v[~T.chir_abs]))


def test_rdkit_unassigned_centre_stays_both():
    """A SMILES centre without a stereo mark gets "both" (the embedding's hand is arbitrary), a marked one its hand; the
    conformer used to assign every centre before they were read, so "both" never came out."""
    pytest.importorskip("rdkit")
    sg = lambda smi: [c[-1] for c in lc.from_rdkit(lc.rdkit_mol(smiles=smi))["chir"]]
    assert sg("CC(N)C(=O)O") == ["both"]
    assert sg("C[C@H](N)C(=O)O") == ["negativ"] and sg("C[C@@H](N)C(=O)O") == ["positiv"]


def test_rdkit_smiles_restraints_placed_into_density(tmp_path):
    """A SMILES (paracetamol) made into restraints (op restraints_rdkit), then placed by its code at its density: every
    heavy atom within 1 A of where the map has it (by name), restrained by the dictionary (not self-restrained)."""
    pytest.importorskip("rdkit")
    from celeris import modelligand as ml
    from celeris.modelstretch import _rot_axis
    from scipy.spatial import cKDTree
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    E = lc.from_rdkit(lc.rdkit_mol(smiles="CC(=O)Nc1ccc(O)cc1"), "TYL", seed=3)
    rs.register_monomers({"TYL": lc.to_monomer(E)})
    T = ml.template(None, "TYL")
    assert T["source"].startswith("restraint dictionary")
    X = T["xyz"] @ _rot_axis(np.array([1.0, 2.0, 0.5]), 0.9).T
    c0, P = np.asarray(m.xyz, float).mean(0), np.asarray(m.xyz, float)
    u = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    for s in np.arange(4.0, 40.0, 0.5):
        Y = X + c0 + s * u
        if cKDTree(P).query(Y)[0].min() > 3.4:
            break
    v, o = synth(mz.cat_models([m, mb._make(T["atoms"], T["el"], Y, "TYL", "B", 900, 20.0, het=True)]))
    rs.unregister_monomers()
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path), find=lambda n: None, params={})
    prj = SimpleNamespace(root=str(tmp_path))
    out = mz._handle(prj, j, eng, "restraints_rdkit", dict(smiles="CC(=O)Nc1ccc(O)cc1", code="TYL", seed=3))
    assert out["used"] and not out["retopo"] and any("MMFF94" in n for n in out["notes"])
    assert os.path.exists(tmp_path / "models" / "restraints" / "TYL.cif")
    mz._handle(prj, j, eng, "place_ligand", dict(point=(Y.mean(0) + [1.0, -0.8, 0.5]).tolist(), vox=False, code="TYL"))
    import time as _t
    for _ in range(600):
        if eng.live is None or getattr(eng.live, "phase", "") in ("settled", "failed"):
            break
        _t.sleep(0.05)
    mz._handle(prj, j, eng, "accept", {})
    r = eng.nres - 1
    at = eng.T.res_atoms[r]
    assert str(eng.T.res_name[r]) == "TYL" and "TYL" not in eng.T.self_restrained
    d = np.array([np.linalg.norm(eng.x[at[a]] - Y[k]) for k, a in enumerate(T["atoms"])])
    assert np.median(d) < 0.6 and np.percentile(d, 90) < 1.0, np.round(np.sort(d)[-4:], 2)


def test_without_rdkit_the_refusal_names_the_install(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_rdkit(name, *a, **k):
        if name == "rdkit" or name.startswith("rdkit."):
            raise ImportError("no rdkit")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_rdkit)
    with pytest.raises(ValueError, match=re.escape("pip install rdkit")):
        lc.rdkit_mol(smiles="CCO")
