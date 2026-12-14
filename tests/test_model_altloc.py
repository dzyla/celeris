# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Models with alternate conformers through every refinement path (CPU: CELERIS_DEVICE=cpu).

A deposited model often carries alternate conformers (altloc A / B). The restraints hold one position per atom, so
restraints.build refuses such a model as it is; the callers choose: RefineModel with `conformer` empty (the default)
or auto, modelrefine.refine_model, FitModel's morph / refine refine each residue's highest-occupancy conformer and write
the others back (modelval.park_for_refinement / unpark); ModelMorph, the validation markers and modelgeom.side_chains
read one conformer (modelval.one_conformer). The synthetic case: the protein fragment of test_modelrefine with a LYS
whose CA and side chain are split into conformers A (occupancy 0.6) and B (0.4, side chain moved 0.8 A).

    CELERIS_DEVICE=cpu pytest -q tests/test_model_altloc.py
"""
import numpy as np
import pytest

from celeris import jobs
from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import restraints as rs
from test_modelrefine import APIX, RES, SILENT, _map_job, frag, synth

SPLIT = ("CA", "CB", "CG", "CD", "CE", "NZ")


def heavy():
    m = frag("protein")
    return mv.subset(m, np.flatnonzero(~np.isin(m.element.astype(str), ("H", "D"))))


def with_alternates(m):
    """m with its first LYS split: CA and side chain as conformers A (0.6) and B (0.4) - B after A, in the residue."""
    rn, num, nm = m.resname.astype(str), np.char.strip(m.resseq.astype(str)), np.char.strip(m.name.astype(str))
    first = np.flatnonzero(rn == "LYS")[0]
    res = np.flatnonzero((num == num[first]) & (m.chain.astype(str) == m.chain.astype(str)[first]))
    split = res[np.isin(nm[res], SPLIT)]
    order, alt, occ, shift = [], [], [], []
    for i in range(len(m)):
        order.append(i)
        alt.append("A" if i in split else "")
        occ.append(0.6 if i in split else float(m.occ[i]))
        shift.append(0.0)
        if i == res[-1]:                                # B after the residue's last atom
            for k in split:
                order.append(k)
                alt.append("B")
                occ.append(0.4)
                shift.append(0.2 if nm[k] == "CA" else 0.8)
    out = mv.subset(m, np.asarray(order))
    out.altloc = np.asarray(alt, dtype="U1")
    out.occ = np.asarray(occ, np.float64)
    out.xyz = np.asarray(out.xyz, np.float64) + np.asarray(shift)[:, None] * np.array([0.0, 1.0, 0.0])
    return out, len(split)


def n_alt(m, label):
    return int((np.asarray(m.alternate_ids()).astype(str) == label).sum())


def test_helpers_and_the_strict_restraints():
    m = heavy()
    a, nb = with_alternates(m)
    assert nb == len(SPLIT) and len(a) == len(m) + nb
    assert mv.has_alternates(a) and not mv.has_alternates(m)
    with pytest.raises(ValueError, match="multiple positions for CA") as e:
        rs.build(a)
    assert "select one conformer" not in str(e.value) and "park_for_refinement" in str(e.value)
    main, parked = mv.park_for_refinement(a)
    assert len(main) == len(m) and n_alt(main, "A") == nb and len(parked["model"]) == nb
    assert rs.build(main).n == len(m)
    back = mv.unpark(main, parked)
    assert len(back) == len(a) and n_alt(back, "B") == nb
    assert mv.park_for_refinement(m) == (m, None)
    one = mv.one_conformer_keep(a)
    assert one.sum() == len(m) and mv.one_conformer_keep(m) is None
    # a single label per residue is one conformer: not refused, nothing parked
    s = mv.subset(m, np.arange(len(m)))
    s.altloc = np.where(np.arange(len(m)) < 5, "A", "").astype("U1")
    assert not mv.has_alternates(s) and rs.build(s).n == len(m)


def test_refine_model_keeps_both_conformers():
    m = heavy()
    v, o = synth(m)
    a, nb = with_alternates(m)
    logs = []
    r = mr.refine_model(a, v, APIX, RES, o, log=logs.append, iters=10, trial_iters=5, weight_grid=(10.0,),
                        rotamers=False, adp=False)
    assert r["parked"] is not None and r["topology"].n == len(m)
    assert len(r["model"]) == len(a) and n_alt(r["model"], "A") == nb and n_alt(r["model"], "B") == nb
    assert any("alternate conformers" in str(x) for x in logs)


def test_refinemodel_job_with_conformer_empty(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = heavy()
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    a, nb = with_alternates(y)
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), a)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, morph="off",
                                                            build_side_chains=False))
    assert j.params.get("conformer", "") == ""
    logs = []
    s = jobs.registry()["RefineModel"].run(p, j, log=logs.append)
    assert s["bond_rmsd"] is not None
    out = mv.read_model(p.job(j.id).find("fitted.cif"))
    assert len(out) == len(a) and n_alt(out, "A") == nb and n_alt(out, "B") == nb
    assert any("conformer empty: as auto" in str(x) for x in logs)
    # an explicit label still selects: only that conformer is written
    j2 = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, morph="off",
                                                             build_side_chains=False, conformer="B"))
    jobs.registry()["RefineModel"].run(p, j2, log=SILENT)
    out2 = mv.read_model(p.job(j2.id).find("fitted.cif"))
    assert len(out2) == len(m) and n_alt(out2, "B") == nb and n_alt(out2, "A") == 0


@pytest.mark.parametrize("mode", ["morph", "refine"])
def test_fitmodel_morph_keeps_both_conformers(mode):
    from celeris.modelfit import FitModelSettings, morph_into_map
    m = heavy()
    v, o = synth(m)
    a, nb = with_alternates(m)
    out, summ, _w = morph_into_map(a, v, APIX, o, RES, FitModelSettings(morph=mode, morph_resolution_a=8.0), log=SILENT)
    assert len(out) == len(a) and n_alt(out, "A") == nb and n_alt(out, "B") == nb
    assert summ["mode"] == mode


def test_modelmorph_follows_one_conformer():
    from celeris import modelmorph as mm
    m = heavy()
    v, o = synth(m)
    a, nb = with_alternates(m)
    r = mm.morph(a, [(v, APIX, o)], RES, 0, iters=10, rigid_levels=(), stop_a=0.5, log=SILENT)
    assert len(r["model"]) == len(m) and n_alt(r["model"], "B") == 0 and len(r["xyz"]) == 1


def test_markers_and_side_chains_read_one_conformer():
    from celeris import modelgeom as mg
    from celeris import modelmarkers
    a, nb = with_alternates(heavy())
    d = modelmarkers.markers(a)
    assert "rotamer_error" not in d and d["n_atoms"] == len(a)
    sc = mg.side_chains(a)
    assert np.isfinite(sc["rotamer"]).sum() > 0



def _probe():
    """The fragment with SER OG split (A 0.6 / B 0.4), then a water (O A / B), a Mg (A / B) and a three-atom ligand (A / B)
    after it: 12 atoms with altlocs, 6 of them conformer B."""
    from celeris.modelzone import cat_models
    m = heavy()
    nm, rn = np.char.strip(m.name.astype(str)), m.resname.astype(str)
    og = np.flatnonzero((rn == "SER") & (nm == "OG"))[0]
    order = list(range(og + 1)) + [og] + list(range(og + 1, len(m)))
    s = mv.subset(m, np.asarray(order))
    alt = np.full(len(s), "", "U1")
    alt[og], alt[og + 1] = "A", "B"
    s.altloc = alt
    s.occ = np.asarray(s.occ, np.float64).copy()
    s.occ[og], s.occ[og + 1] = 0.6, 0.4
    s.xyz = np.asarray(s.xyz, np.float64).copy()
    s.xyz[og + 1] += [0.0, 1.0, 0.0]
    c = np.asarray(m.xyz, float).mean(0)
    rows = [("O", "O", "HOH", "301", "A", c + [4, 0, 0]), ("O", "O", "HOH", "301", "B", c + [4, 1, 0]),
            ("MG", "MG", "MG", "302", "A", c + [0, 5, 0]), ("MG", "MG", "MG", "302", "B", c + [1, 5, 0])]
    for lab, d in (("A", 0.0), ("B", 0.9)):
        for k, nmk in enumerate(("C1", "C2", "C3")):
            rows.append((nmk, "C", "LIG", "303", lab, c + [0, 0, 6] + [1.5 * k, 0.3 * k * k, d]))
    n = len(rows)
    extra = mv.Model(xyz=np.array([r[5] for r in rows], float), element=np.array([r[1] for r in rows]),
                     b=np.linspace(20, 40, n), occ=np.array([0.7 if r[4] == "A" else 0.3 for r in rows]),
                     name=np.array([r[0] for r in rows]), resname=np.array([r[2] for r in rows]),
                     chain=np.full(n, str(m.chain[0])), resseq=np.array([r[3] for r in rows]), het=np.ones(n, bool),
                     altloc=np.array([r[4] for r in rows], "U1"))
    return cat_models([s, extra])


def _turned(m, R, t):
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = np.asarray(m.xyz, np.float64) @ R.T + t
    return y


def _rot(deg):
    th = np.radians(deg)
    return np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])


def test_unpark_writes_back_waters_ions_and_ligands():
    a = _probe()
    alt = np.asarray(a.altloc).astype(str)
    assert (alt != "").sum() == 12 and (alt == "B").sum() == 6
    main, parked = mv.park_for_refinement(a)
    assert len(parked["model"]) == 6 and len(main) == len(a) - 6
    R, t = _rot(20.0), np.array([3.0, -2.0, 1.0])
    rep = {}
    back = mv.unpark(_turned(main, R, t), parked, rep)
    assert len(back) == len(a) and rep["written"] == 6 and rep["dropped"] == 0 and rep["moved_by_neighbour"] == 0
    key = lambda m: list(zip(np.asarray(m.resname).astype(str), np.char.strip(np.asarray(m.name).astype(str)),   # noqa: E731
                             np.asarray(m.altloc).astype(str)))
    k0, k1 = key(a), key(back)
    for res in ("SER", "HOH", "MG", "LIG"):
        for i, k in enumerate(k0):
            if k[0] == res and k[2] == "B":
                j = k1.index(k)
                if res == "SER" and k[1] != "OG":
                    continue
                # a rigid move of the whole model: a residue with >= 3 main atoms (SER's backbone, the ligand) is
                # turned and shifted with it; a water or ion (one atom) shifted by its main atom's translation
                if res in ("HOH", "MG"):
                    ia = k0.index((k[0], k[1], "A"))
                    want = a.xyz[i] + (a.xyz[ia] @ R.T + t - a.xyz[ia])
                else:
                    want = a.xyz[i] @ R.T + t
                np.testing.assert_allclose(back.xyz[j], want, atol=1e-6)
                assert back.b[j] == pytest.approx(a.b[i]) and back.occ[j] == pytest.approx(a.occ[i])
    # a water / ion moves by its main atom's translation alone (one atom: no rotation to fit)
    m2 = mv.subset(main, np.arange(len(main)))
    m2.xyz = np.asarray(main.xyz, np.float64).copy()
    w = np.flatnonzero(np.asarray(main.resname).astype(str) == "HOH")[0]
    m2.xyz[w] += [0.5, 0.0, 0.0]
    back2 = mv.unpark(m2, parked)
    iw = [i for i, k in enumerate(key(back2)) if k == ("HOH", "O", "B")][0]
    i0 = [i for i, k in enumerate(k0) if k == ("HOH", "O", "B")][0]
    np.testing.assert_allclose(back2.xyz[iw], a.xyz[i0] + [0.5, 0.0, 0.0], atol=1e-6)
    # a residue retyped since: its other conformers dropped and counted; no frame for a residue: the nearest one's move
    m3 = mv.subset(main, np.arange(len(main)))
    m3.resname = np.asarray(main.resname).astype("U3").copy()
    m3.resname[np.asarray(main.resname).astype(str) == "MG"] = "CA"
    p3 = dict(parked, frames={k: f for k, f in parked["frames"].items() if k[2] != "HOH"})
    rep3 = {}
    back3 = mv.unpark(_turned(m3, R, t), p3, rep3)
    assert rep3["dropped"] == 1 and rep3["dropped_residues"][0]["why"] == "retyped to CA"
    assert rep3["moved_by_neighbour"] == 1 and len(back3) == len(a) - 1
    note = mv.parked_note(p3, rep3)
    assert "5 atoms of the others written back" in note and "1 dropped" in note and "retyped to CA" in note


def test_trim_parked_follows_truncation():
    from celeris import sidechains as sc
    a, nb = with_alternates(heavy())
    main, parked = mv.park_for_refinement(a)
    cut = sc.truncate(main, "cb")
    p2, n = mv.trim_parked(parked, main, cut)
    assert n == nb - 2 and sorted(np.char.strip(p2["model"].name.astype(str)).tolist()) == ["CA", "CB"]
    assert mv.trim_parked(parked, main, main) == (parked, 0)


def test_refinemodel_job_truncated_writes_truncated_conformers(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = heavy()
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    a, nb = with_alternates(y)
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), a)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, morph="off",
                                                            build_side_chains=False, truncate="cb"))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    out = mv.read_model(p.job(j.id).find("fitted.cif"))
    b = np.asarray(out.altloc).astype(str) == "B"
    assert sorted(np.char.strip(out.name.astype(str))[b].tolist()) == ["CA", "CB"]
    assert s["alternate_conformers"]["truncated"] == nb - 2 and s["alternate_conformers"]["written"] == 2


def test_one_conformer_at_a_point_of_microheterogeneity():
    """Two residue names at one chain position (PRO as conformer A, SER as B: 1EJG's residues 22 and 25) are the
    alternates of that position: validation keeps the one with the higher occupancy. Chosen residue by residue, each
    kept its only label and both stayed - two residues on one another in the geometry, clashes and Q-scores (1EJG: 46
    residues to validate, not 48)."""
    import numpy as np
    from celeris import modelval as mv
    rows = []                                              # (name, resname, number, alt, occ)
    for nm in ("N", "CA", "C", "O"):
        rows.append((nm, "ALA", "21", "", 1.0))
    for nm in ("N", "CA", "C", "O", "CB", "CG", "CD"):
        rows.append((nm, "PRO", "22", "A", 0.6))
    for nm in ("N", "CA", "C", "O", "CB", "OG"):
        rows.append((nm, "SER", "22", "B", 0.4))
    for nm in ("N", "CA", "C", "O"):
        rows.append((nm, "GLY", "23", "", 1.0))
    n = len(rows)
    m = mv.Model(xyz=np.arange(n * 3, dtype=float).reshape(n, 3), element=np.array([r[0][0] for r in rows]),
                 b=np.full(n, 20, np.float32), occ=np.array([r[4] for r in rows], np.float32),
                 name=np.array([r[0] for r in rows]), resname=np.array([r[1] for r in rows]), chain=np.array(["A"] * n),
                 resseq=np.array([r[2] for r in rows]), het=np.zeros(n, bool), altloc=np.array([r[3] for r in rows]))
    o = mv.one_conformer(m)
    assert list(dict.fromkeys(zip(o.resseq, o.resname))) == [("21", "ALA"), ("22", "PRO"), ("23", "GLY")]
    assert len(o) == 4 + 7 + 4
    m.occ[m.altloc == "A"], m.occ[m.altloc == "B"] = 0.3, 0.7          # the other one when it is the more occupied
    o = mv.one_conformer(m)
    assert list(dict.fromkeys(zip(o.resseq, o.resname))) == [("21", "ALA"), ("22", "SER"), ("23", "GLY")]


def test_microheterogeneity_is_parked_and_written_back():
    """The less occupied residue of a point of microheterogeneity is set aside for a refinement (one residue per
    position goes to the restraints: before, both went, lying on one another) and written back moved with the residue
    refined in its place - never dropped."""
    import numpy as np
    from celeris import modelval as mv
    from celeris.modelzone import parked_from_json, parked_json
    m0 = heavy()
    rn, num = m0.resname.astype(str), np.char.strip(m0.resseq.astype(str))
    first = np.flatnonzero(rn == "LYS")[0]
    res = np.flatnonzero((num == num[first]) & (m0.chain.astype(str) == m0.chain.astype(str)[first]))
    bb = res[np.isin(np.char.strip(m0.name.astype(str))[res], ("N", "CA", "C", "O", "CB"))]
    second = mv.subset(m0, bb)                             # the same backbone as an ALA, conformer B
    second.resname = np.array(["ALA"] * len(bb))
    second.altloc = np.array(["B"] * len(bb))
    second.occ = np.full(len(bb), 0.4, np.float32)
    second.xyz = second.xyz + 0.3
    from celeris.modelzone import cat_models
    m0.altloc = np.where(np.isin(np.arange(len(m0)), res), "A", "").astype("<U1")
    m0.occ = np.where(np.isin(np.arange(len(m0)), res), 0.6, m0.occ).astype(np.float32)
    m = cat_models([mv.subset(m0, np.arange(res[-1] + 1)), second, mv.subset(m0, np.arange(res[-1] + 1, len(m0)))])
    assert mv.has_alternates(m)
    main, parked = mv.park_for_refinement(m)
    assert len(main) == len(m0) and len(parked["model"]) == len(bb) and set(parked["model"].resname) == {"ALA"}
    rs.build(main)                                         # one residue per position: the restraints take it
    moved = mv.moved(main, np.eye(3), (1.0, -2.0, 0.5))    # "refined": every atom shifted
    for par in (parked, parked_from_json(__import__("json").loads(__import__("json").dumps(parked_json(parked))))):
        rep = {}
        out = mv.unpark(moved, par, rep)
        assert len(out) == len(m) and rep["dropped"] == 0 and rep["written"] == len(bb)
        back = out.xyz[(out.altloc == "B")]
        assert np.allclose(back, second.xyz + np.array([1.0, -2.0, 0.5]), atol=1e-6)
