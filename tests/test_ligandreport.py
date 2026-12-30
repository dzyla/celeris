# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ligand report (celeris/ligandreport.py): a synthetic pocket - a ring ligand surrounded by residues - in half maps
made from the model with and without the ligand. The ligand that is in the map passes the omit test (density no other
atom explains, reproduced by both halves) and is not called "not supported"; the same model in a map made without
the ligand is "not supported". Also: which residues count as ligands, the selection syntax, geometry and chirality
against a chem_comp dictionary, the job's files, its job-report section, the batch table, and ImportMap cutting half
maps on a larger box to the map's box at its origin. CPU only, seconds."""
import json
import os

import numpy as np
import pytest
import torch

from celeris import ligandreport as lr
from celeris import modelval as mv

N, APIX = 64, 1.0
ORIGIN = np.array([-32.0, -32.0, -32.0])


def _ligand():
    """A benzene ring in the xy plane about the origin with a tetrahedral carbon (C7) carrying O8 and N9."""
    ang = np.radians(np.arange(6) * 60.0)
    ring = np.stack([1.39 * np.cos(ang), 1.39 * np.sin(ang), np.zeros(6)], 1)
    c7 = ring[0] * (1 + 1.51 / 1.39)
    o8 = c7 + np.array([0.5, 1.2, 0.6])
    n9 = c7 + np.array([0.5, -0.9, -1.0])
    xyz = np.vstack([ring, c7, o8, n9])
    names = [f"C{k + 1}" for k in range(7)] + ["O8", "N9"]
    els = ["C"] * 7 + ["O", "N"]
    return xyz, names, els


def _model(seed=0, with_ligand=True, extra=()):
    rng = np.random.default_rng(seed)
    rows, cas = [], []
    lig_xyz = _ligand()[0]
    while len(cas) < 60:            # residues about the ligand: CAs 4.6 A apart, no atom within 3 A of the ligand
        ca = rng.normal(size=3)
        ca *= rng.uniform(6.0, 20.0) / np.linalg.norm(ca)
        u = rng.normal(size=(4, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        n, c, cb = ca + 1.46 * u[0], ca + 1.52 * u[1], ca + 1.53 * u[2]
        o = c + 1.23 * u[3]
        at = np.stack([n, ca, c, o, cb])
        if any(np.linalg.norm(ca - q) < 4.6 for q in cas) or \
                np.linalg.norm(at[:, None] - lig_xyz[None], axis=2).min() < 3.0:
            continue
        cas.append(ca)
        k = len(cas)
        for nm, x, e in zip(("N", "CA", "C", "O", "CB"), at, ("N", "C", "C", "O", "C")):
            rows.append(("A", k, "ALA", nm, e, x, False))
    if with_ligand:
        xyz, names, els = _ligand()
        for nm, x, e in zip(names, xyz, els):
            rows.append(("A", 401, "LIG", nm, e, x, True))
    rows += list(extra)
    return mv.Model(xyz=np.array([r[5] for r in rows], float), element=np.array([r[4] for r in rows]),
                    b=np.full(len(rows), 20.0, np.float32), occ=np.ones(len(rows), np.float32),
                    name=np.array([r[3] for r in rows]), resname=np.array([r[2] for r in rows]),
                    chain=np.array([r[0] for r in rows]), resseq=np.array([str(r[1]) for r in rows]),
                    het=np.array([r[6] for r in rows], bool))


def _maps(m, seed=1, noise=0.12):
    from celeris.modelfit import lowpass
    sig = lowpass(mv.model_map(m, N, APIX, ORIGIN, dev=torch.device("cpu")), APIX, 2.6)
    sd = float(sig.std())
    g = torch.Generator().manual_seed(seed)
    hs = [sig + lowpass(torch.randn(N, N, N, generator=g), APIX, 2.2) * (noise * sd / 0.12) for _ in range(2)]
    return [h.numpy() for h in hs]


def _write(path, v):
    from celeris.importmap import _write as w
    w(path, np.asarray(v, np.float32), APIX, ORIGIN)


def _project(tmp_path, with_ligand_in_map=True):
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    full = _model()
    h1, h2 = _maps(full if with_ligand_in_map else _model(with_ligand=False))
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    mv.write_cif(os.path.join(p.root, "model.cif"), full)
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    return p, p.job(im.id)


def _run(p, im, **kw):
    from celeris import jobs
    j = jobs.new_job(p, "LigandReport", {"map": im.id}, dict(dict(model="model.cif", pose_rotations=8, fetch_ccd=False),
                                                             **kw))
    s = jobs.registry()["LigandReport"].run(p, j, log=lambda *a: None)
    return p.job(j.id), s


def test_selection_and_what_counts_as_a_ligand():
    assert lr.parse_selection("A:LIG:401, LIG; A:LIG  A:*:401 B:12") == [
        ("A", "LIG", "401"), (None, "LIG", None), ("A", "LIG", None), ("A", None, "401"), ("B", None, "12")]
    with pytest.raises(ValueError):
        lr.parse_selection("A:B:C:D")
    water = [("W", 1, "HOH", "O", "O", np.array([30.0, 0, 0]), True)]
    ion = [("A", 501, "MG", "MG", "MG", np.array([0, 30.0, 0]), True)]
    gol = [("A", 502, "GOL", n, "C", np.array([0, 0, 25.0 + k]), True) for k, n in enumerate(("C1", "C2", "C3", "O1"))]
    m = _model(extra=water + ion + gol)
    assert [x["key"] for x in lr.find_ligands(m)] == ["A:LIG:401"]
    assert [x["key"] for x in lr.find_ligands(m, include_common=True)] == ["A:LIG:401", "A:GOL:502"]
    assert [x["key"] for x in lr.find_ligands(m, "A:MG:501")] == ["A:MG:501"]          # named: even an ion
    assert [x["key"] for x in lr.find_ligands(m, "GOL")] == ["A:GOL:502"]
    lig = lr.find_ligands(m)[0]
    assert len(lig["atoms"]) == 9 and 3 <= len(lr.pocket_residues(m, lig, 5.0)) < len(lr.pocket_residues(m, lig, 8.0))


def test_geometry_and_chirality_against_a_dictionary(tmp_path):
    xyz, names, els = _ligand()
    p = tmp_path / "LIG.cif"
    lines = ["data_LIG", "loop_", "_chem_comp_atom.comp_id", "_chem_comp_atom.atom_id", "_chem_comp_atom.type_symbol",
             "_chem_comp_atom.pdbx_stereo_config", "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
             "_chem_comp_atom.pdbx_model_Cartn_y_ideal", "_chem_comp_atom.pdbx_model_Cartn_z_ideal"]
    for nm, e, x in zip(names, els, xyz):
        lines.append(f"LIG {nm} {e} {'R' if nm == 'C7' else 'N'} {x[0]:.4f} {x[1]:.4f} {x[2]:.4f}")
    bonds = [(f"C{k + 1}", f"C{(k + 1) % 6 + 1}") for k in range(6)] + [("C1", "C7"), ("C7", "O8"), ("C7", "N9")]
    lines += ["loop_", "_chem_comp_bond.comp_id", "_chem_comp_bond.atom_id_1", "_chem_comp_bond.atom_id_2",
              "_chem_comp_bond.value_order"] + [f"LIG {a} {b} SING" for a, b in bonds]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dic = lr.read_chem_comp(str(p), "LIG")
    assert len(dic["bonds"]) == 9 and len(dic["angles"]) == 11
    m = _model()
    lig = lr.find_ligands(m)[0]
    g = lr.ligand_geometry(m, lig, dic)
    assert g["dictionary"] and g["bond_rmsd"] < 1e-3 and g["angle_rmsd"] < 0.01
    assert g["chiral_centres"] == 1 and g["chirality_inverted"] == []
    mir = _model()
    mir.xyz[lig["all"], 2] *= -1                                  # the mirror image through the ring's plane
    g = lr.ligand_geometry(mir, lig, dic)
    assert g["bond_rmsd"] < 1e-3 and g["chirality_inverted"] == ["C7"]
    assert lr.ligand_geometry(m, lig, None) == dict(dictionary=False)
    # Celeris's restraint library (geostd): its signed chiral volumes - an alanine and its mirror image, one inverted
    dic, src = lr.dictionary_for(None, "ALA", lr.LigandReportSettings(fetch_ccd=False))
    assert src.startswith("Celeris restraint library") and dic["chir"]
    ala = [("N", "N", (1.458, 0, 0)), ("CA", "C", (0, 0, 0)), ("C", "C", (-0.55, 1.42, 0)), ("O", "O", (-0.2, 2.4, 0.6)),
           ("CB", "C", (-0.5, -0.75, -1.2))]
    out = []
    for sgn in (1, -1):
        rows = [("A", 1, "ALA", n, e, np.array(x, float) * np.array([1, 1, sgn]), False) for n, e, x in ala]
        a = mv.Model(xyz=np.array([r[5] for r in rows]), element=np.array([r[4] for r in rows]),
                     b=np.full(5, 20.0, np.float32), occ=np.ones(5, np.float32), name=np.array([r[3] for r in rows]),
                     resname=np.array(["ALA"] * 5), chain=np.array(["A"] * 5), resseq=np.array(["1"] * 5),
                     het=np.zeros(5, bool))
        g = lr.ligand_geometry(a, lr.find_ligands(a, "ALA")[0], dic)
        out.append(g["chirality_inverted"])
    assert sorted(map(len, out)) == [0, 1] and ["CA"] in out


def test_one_conformer_per_residue():
    m = _model()
    alt = np.full(len(m), "", dtype="U1")
    lig = lr.find_ligands(m)[0]
    alt[:5] = "A"                                       # residue 1 in conformer A only
    alt[lig["all"]] = "B"                               # the ligand in conformer B only: kept
    m.altloc = alt
    one = lr.one_conformer(m)
    assert len(one) == len(m) and [x["key"] for x in lr.find_ligands(one)] == ["A:LIG:401"]


def test_ligand_in_the_map(tmp_path):
    p, im = _project(tmp_path, True)
    j, s = _run(p, im)
    assert s["ligands"] == 1 and s["not_supported"] == 0
    d = json.load(open(j.find("ligands.json"), encoding="utf-8"))
    r = d["ligands"][0]
    assert r["ligand"] == "A:LIG:401" and r["heavy_atoms"] == 9
    assert r["omit_z"] > 5 and r["omit_ratio"] > 0.5 and r["half_r"] > 0.5 and r["omit_cc"] > 0.5
    assert r["q"] > 0.4 and r["inclusion"] > 0.8 and r["pose_share"] <= 0.25
    assert r["verdict"] in ("supported", "ambiguous")
    assert r["dictionary_source"] == "no dictionary" and r["geometry"] == dict(dictionary=False)
    for n in ("ligands.csv", "ligand_atoms.csv", "ligand_A_LIG_401.png", "ligand_A_LIG_401.light.png",
              "pocket_A_LIG_401.mrc", "pocket_A_LIG_401_trace.json"):
        assert j.find(n), n
    rows = open(j.find("ligands.csv"), encoding="utf-8").read().splitlines()
    assert rows[0].startswith("model,map,ligand,verdict") and len(rows) == 2
    # the job report's section: a pure read of ligands.json, every row with its source
    from celeris import jobreport
    data = jobreport.build(p, j.id)
    sec = next(x for x in data["sections"] if x["key"] == "ligands")
    tab = sec["blocks"][0]
    assert tab["type"] == "table" and tab["rows"][0][0] == "A:LIG:401" and tab["src"].endswith("ligands.json")
    html = jobreport.render_html(data, project=p)
    assert "Verdict thresholds" in html and "A:LIG:401" in html
    # the batch table over Ligand report jobs
    rows = lr.batch(p, [j.id, j.id])
    assert len(rows) == 2 and rows[0]["job"] == j.name
    assert lr.batch_csv(rows).splitlines()[0].startswith("job,model,map,ligand,verdict")
    assert "1 ligand: " in lr.key(s)
    # the dashboard's batch endpoint (every finished Ligand report of the project) and the page's script
    from fastapi.testclient import TestClient
    from celeris import webapp
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root}
    d = c.get("/api/project/ligands/batch", headers=H).json()
    assert [r["ligand"] for r in d["rows"]] == ["A:LIG:401"] and d["thresholds"]["omit_z_absent"] > 0
    t = c.get("/api/project/ligands/batch", params=dict(jobs=str(j.id), format="csv"), headers=H)
    assert t.status_code == 200 and t.text.splitlines()[1].startswith(f"{j.name},")
    assert c.get("/web/ligands.js").status_code == 200


def test_ligand_not_in_the_map(tmp_path):
    p, im = _project(tmp_path, False)
    j, s = _run(p, im)
    r = json.load(open(j.find("ligands.json"), encoding="utf-8"))["ligands"][0]
    assert r["verdict"] == "not supported" and s["not_supported"] == 1
    assert r["omit_z"] < 1.5 and r["reasons"]
    assert r["inclusion"] < 0.5 or r["q"] < 0.3


def test_importmap_cuts_half_maps_to_the_map_box():
    from celeris.importmap import _cut_to
    rng = np.random.default_rng(3)
    big = rng.normal(size=(40, 36, 32)).astype(np.float32)        # z, y, x
    lo = np.array([5, 7, 3])                                      # x, y, z of the map's corner in the big box
    sub = big[lo[2]:lo[2] + 20, lo[1]:lo[1] + 20, lo[0]:lo[0] + 20]
    out = _cut_to(big, (0.0, 0.0, 0.0), lo * 1.5, 1.5, 20)
    assert np.array_equal(out, sub)
    assert _cut_to(big, (0.0, 0.0, 0.0), (0.7, 0.0, 0.0), 1.5, 20) is None     # not on the same grid
    edge = _cut_to(big, (0.0, 0.0, 0.0), (-3.0, 0.0, 0.0), 1.5, 20)            # 2 voxels before x = 0: edge value
    assert np.array_equal(edge[:, :, 2:], big[:20, :20, :18])


def _mirrored_chain(tmp_path):
    """A map job, a FitModel that placed its model in the mirrored map (hand_flipped, map_fitted_into.mrc), a RefineModel
    of the fit and a RefineModel of that refinement (model_job, no model file: the coordinates stay in the fit's mirrored
    frame), and a ModelValidate of the second refinement."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = _model()
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    _write(rj.out("map.mrc"), np.zeros((N, N, N), np.float32))
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    fit = p.new_job("FitModel", dict(map=rj.id, model="start.cif"), [rj], "fit")
    mv.write_cif(fit.out("fitted.cif"), m)
    _write(fit.out("map_fitted_into.mrc"), np.zeros((N, N, N), np.float32))
    p.set_status(fit, "finished", dict(hand_flipped=True, cc=0.9))
    chain = [p.job(fit.id)]
    for k in (1, 2):
        r = p.new_job("RefineModel", dict(map=rj.id, model_job=chain[-1].id), [chain[-1]], f"refine{k}")
        mv.write_cif(r.out("model.cif"), m)
        p.set_status(r, "finished", dict(cc_mask=0.8))
        chain.append(p.job(r.id))
    v = p.new_job("ModelValidate", dict(map=rj.id, model_job=chain[-1].id), [chain[-1]], "validate")
    mv.write_cif(v.out("model.cif"), m)
    p.set_status(v, "finished", dict(model=os.path.relpath(v.out("model.cif"), p.root)))
    chain.append(p.job(v.id))
    return p, chain


def test_model_of_a_refinement_of_a_refinement_of_a_mirrored_fit_is_in_the_mirrored_map(tmp_path):
    """resolve_pairs followed one model_job link, so the model of a second RefineModel after a mirrored
    FitModel (coordinates in the mirrored frame, as RefineModel / ModelValidate measure it) was measured in the map as it
    is; the same for a ModelValidate of a refinement of the fit."""
    p, chain = _mirrored_chain(tmp_path)
    for mj in chain:
        j = p.new_job("LigandReport", dict(models=[mj.id]), [mj], f"lig{mj.id}")
        pair = lr.resolve_pairs(p, p.job(j.id), lr.LigandReportSettings(models=(mj.id,)))[0]
        assert pair["flipped"], (mj.type, mj.name)
    # an explicit model file of its own: the file's frame (not mirrored), as RefineModel / ModelValidate read it
    v = chain[-1]
    v2 = p.new_job("ModelValidate", dict(map=v.params["map"], model_job=chain[-2].id, model="other.cif"), [chain[-2]],
                   "own file")
    mv.write_cif(v2.out("model.cif"), _model())
    p.set_status(v2, "finished", dict(model=os.path.relpath(v2.out("model.cif"), p.root)))
    j = p.new_job("LigandReport", dict(models=[v2.id]), [v2], "lig own")
    assert not lr.resolve_pairs(p, p.job(j.id), lr.LigandReportSettings(models=(v2.id,)))[0]["flipped"]
    # RefineModel _setup's boundary: a refinement of the fit from an edited file (model_job the fit) is in the mirrored
    # map; a refinement of THAT refinement (with or without a file of its own) is not - _setup's mirrored_fit stops at
    # a refinement that named a file (the branch first followed it through and flipped it)
    fit, rj = chain[0], chain[0].params["map"]

    def refine(model_job, label, own):
        r = p.new_job("RefineModel", dict(map=rj, model_job=model_job, **({"model": "edited.cif"} if own else {})),
                      [p.job(model_job)], label)
        mv.write_cif(r.out("model.cif"), _model())
        p.set_status(r, "finished", dict(cc_mask=0.8))
        return p.job(r.id)

    def flipped(mj):
        j = p.new_job("LigandReport", dict(models=[mj.id]), [mj], f"lig{mj.id}")
        return lr.resolve_pairs(p, p.job(j.id), lr.LigandReportSettings(models=(mj.id,)))[0]["flipped"]

    e1 = refine(fit.id, "edited1", True)
    assert flipped(e1)
    assert not flipped(refine(e1.id, "edited2", True)) and not flipped(refine(e1.id, "plain2", False))


def test_ligands_whose_keys_read_alike_keep_their_own_files(tmp_path):
    """Ligands A.B:LIG:401 and A_B:LIG:401 made the same file name (A_B_LIG_401): the second one's figure
    and pocket map replaced the first one's, while each row kept its own scores."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    xyz, names, els = _ligand()
    two = [(c, 401, "LIG", nm, e, x + off, True) for c, off in (("A.B", 0.0), ("A_B", np.array([0.0, 0.0, 6.0])))
           for nm, x, e in zip(names, xyz, els)]
    m = _model(with_ligand=False, extra=two)
    h1, h2 = _maps(m)
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    mv.write_cif(os.path.join(p.root, "model.cif"), m)
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    j, s = _run(p, p.job(im.id))
    rows = json.load(open(j.find("ligands.json"), encoding="utf-8"))["ligands"]
    assert sorted(r["ligand"] for r in rows) == ["A.B:LIG:401", "A_B:LIG:401"], [r["ligand"] for r in rows]
    for k in ("figure", "pocket_map"):
        got = [r[k] for r in rows]
        assert all(got) and len(set(got)) == 2, (k, got)
        assert all(os.path.exists(p.abs(g)) for g in got)


def test_a_named_water_is_a_ligand():
    """The form says waters are taken when named, but every water was skipped before the selection."""
    water = [("W", 1, "HOH", "O", "O", np.array([30.0, 0, 0]), True)]
    m = _model(extra=water)
    assert [x["key"] for x in lr.find_ligands(m, "W:HOH:1")] == ["W:HOH:1"]
    assert [x["key"] for x in lr.find_ligands(m)] == ["A:LIG:401"]                 # (not unless named)
    # waters by a wildcard obey max_ligands (said through info); each one named exactly does not
    many = [("W", k, "HOH", "O", "O", np.array([30.0 + 4 * k, 0, 0]), True) for k in range(1, 6)]
    m = _model(extra=many)
    assert len(lr.find_ligands(m, "W:*", max_ligands=2)) == 2
    info = {}
    got = lr.find_ligands(m, "W:*", max_ligands=2, info=info)
    assert [x["key"] for x in got] == ["W:HOH:1", "W:HOH:2"] and info == dict(found=5, left_out=3), (got, info)
    assert len(lr.find_ligands(m, "HOH, A:LIG:401", max_ligands=2)) == 2
    exact = ", ".join(f"W:HOH:{k}" for k in range(1, 6))
    assert len(lr.find_ligands(m, exact, max_ligands=2)) == 5


def test_the_b_ratio_the_report_points_to_is_in_the_csv(tmp_path):
    """The report sends readers to ligands.csv for the B ratio, which the CSV did not hold."""
    import csv
    path = str(tmp_path / "l.csv")
    lr.write_csv(path, [dict(ligand="A:LIG:401", b=40.0, b_pocket=20.0, b_ratio=2.0)])
    row = next(csv.DictReader(open(path, encoding="utf-8")))
    assert row["b_ratio"] == "2.0"


def test_a_single_atom_ion_gets_no_pose_test(tmp_path):
    """A one-atom ion is unchanged by every turn about its centre, but its pose share was taken against
    the rounded Q and could read 0 (a pose the density defines). One heavy atom: no pose test, said."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    full = _model(extra=[("A", 501, "MG", "MG", "MG", np.array([0.0, 0.0, 3.2]), True)])
    h1, h2 = _maps(full)
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    mv.write_cif(os.path.join(p.root, "model.cif"), full)
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    j, s = _run(p, p.job(im.id), ligands="A:MG:501")
    r = json.load(open(j.find("ligands.json"), encoding="utf-8"))["ligands"][0]
    assert r["ligand"] == "A:MG:501" and r.get("pose_share") is None and "no pose test" in r["pose_note"]


def test_a_turn_that_only_permutes_a_symmetric_group_ties_the_modelled_pose(tmp_path, monkeypatch):
    """An exact 180 deg turn of a symmetric carbon triplet puts its atoms on the same positions in
    another order; float32 averaging moved the mean Q by ~1e-7, below the modelled one by more than the 1e-9 slack,
    and the pose share read 0 for an identical fit. Such turns tie (pose share 1)."""
    import scipy.spatial.transform as sst
    from celeris import jobs
    from celeris.project import Project
    tri = [("A", 501, "TRI", f"C{k + 1}", "C", np.array([1.52 * (k - 1), 0.0, 0.0]), True) for k in range(3)]
    full = _model(with_ligand=False, extra=tri)
    p = Project(str(tmp_path / "prj"))
    h1, h2 = _maps(full)
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    mv.write_cif(os.path.join(p.root, "model.cif"), full)
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    turns = [sst.Rotation.from_euler(a, 180.0, degrees=True).as_matrix() for a in ("z", "y", "x")]

    class Turns:                                     # (the 180 deg turns in place of random ones)
        @staticmethod
        def random(n, random_state=None):
            return type("R", (), {"as_matrix": lambda self: np.array([turns[k % 3] for k in range(n)])})()

    monkeypatch.setattr(sst, "Rotation", Turns)
    # each triplet atom's Q set by its place along x (float32, as q_scores gives): a turn that swaps the ends gives the
    # same values in another order, whose float32 mean is one rounding step below the modelled one
    rng = np.random.default_rng(0)
    while True:
        v = rng.uniform(0.5, 0.9, 3).astype(np.float32)
        if float(np.nanmean(v[::-1])) < float(np.nanmean(v)) - 1e-9:
            break
    real = mv.q_scores

    def q_scores(V, t, *a, **k):
        q = np.array(real(V, t, *a, **k), np.float32)
        tri = np.flatnonzero(np.asarray(t.resname).astype(str) == "TRI")
        q[tri[np.argsort(t.xyz[tri, 0])]] = v
        return q

    monkeypatch.setattr(mv, "q_scores", q_scores)
    j, s = _run(p, p.job(im.id), ligands="A:TRI:501", pose_rotations=6)
    r = json.load(open(j.find("ligands.json"), encoding="utf-8"))["ligands"][0]
    assert r["ligand"] == "A:TRI:501" and r["pose_share"] == 1.0, (r.get("pose_share"), r.get("pose_q_mean"), r["q"])


def test_a_pocket_of_8_a_still_widens_its_reference_to_12_a(tmp_path):
    """With pocket_a 8 and too few polymer atoms within 8 A the reference loop stopped at the covered
    8 A radius instead of trying 12 A (omit ratio then unavailable). Residues only at ~10 A from the ligand: the
    reference is taken at 12 A."""
    from celeris import jobs
    from celeris.project import Project
    xyz, names, els = _ligand()
    rows = [("A", 401, "LIG", n, e, x, True) for n, x, e in zip(names, xyz, els)]
    res = (("N", (1.4, 0, 0), "N"), ("CA", (0, 0, 0), "C"), ("C", (0, 1.5, 0), "C"), ("O", (0, 2.6, 0.4), "O"),
           ("CB", (0, 0, 1.5), "C"))
    for k in range(6):
        u = np.array([np.cos(k), np.sin(k), 0.3 * (k - 2.5)])
        u /= np.linalg.norm(u)
        r = 6.0
        while True:                                  # each residue's nearest atom 9.5 A from the ligand
            at = np.array([r * u + np.array(d) for _, d, _ in res])
            if np.linalg.norm(at[:, None] - xyz[None], axis=2).min() >= 9.5:
                break
            r += 0.1
        rows += [("A", k + 1, "ALA", nm, e, a, False) for (nm, _, e), a in zip(res, at)]
    m = mv.Model(xyz=np.array([r[5] for r in rows], float), element=np.array([r[4] for r in rows]),
                 b=np.full(len(rows), 20.0, np.float32), occ=np.ones(len(rows), np.float32),
                 name=np.array([r[3] for r in rows]), resname=np.array([r[2] for r in rows]),
                 chain=np.array([r[0] for r in rows]), resseq=np.array([str(r[1]) for r in rows]),
                 het=np.array([r[6] for r in rows], bool))
    p = Project(str(tmp_path / "prj"))
    h1, h2 = _maps(m)
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    mv.write_cif(os.path.join(p.root, "model.cif"), m)
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    j, s = _run(p, p.job(im.id), pocket_a=8.0)
    r = json.load(open(j.find("ligands.json"), encoding="utf-8"))["ligands"][0]
    assert r["pocket_n"] == 0 and r["reference_a"] == 12.0, (r["pocket_n"], r["reference_a"])


def test_a_modified_nucleotide_inside_a_chain_is_no_ligand():
    """A modified nucleotide whose name the monomer library does not list (a tRNA's wybutosine, a 7-methylguanosine
    of an rRNA) was reported as a ligand: only a peptide bond to a neighbour made a hetero residue part of its chain.
    One linked by a phosphodiester bond (its P 1.6 A from the residue before's O3') is part of the chain; the same
    residue alone (a free nucleotide: nothing bonded to its P or O3') stays a ligand."""
    def nucleotide(num, name, x, het):
        at = (("P", "P", 0.0), ("O5'", "O", 1.6), ("C5'", "C", 2.9), ("C4'", "C", 4.3), ("C3'", "C", 5.6), ("O3'", "O", 6.9))
        return [("R", num, name, a, e, np.array([x + dx, 40.0 + 0.4 * (k % 2), 0.0]), het) for k, (a, e, dx) in enumerate(at)]
    chain = nucleotide(1, "G", 0.0, False) + nucleotide(2, "XMN", 8.5, True) + nucleotide(3, "A", 17.0, False)
    free = [("R", 90, "XMN", a, e, x + np.array([0.0, 30.0, 0.0]), True) for _, _, _, a, e, x, _ in nucleotide(0, "XMN", 0.0, True)]
    m = _model(extra=chain + free)
    assert [x["key"] for x in lr.find_ligands(m)] == ["A:LIG:401", "R:XMN:90"]
    assert [x["key"] for x in lr.find_ligands(m, "R:XMN:2")] == ["R:XMN:2"]            # named: reported all the same
