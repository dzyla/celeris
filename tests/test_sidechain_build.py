# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Side chains built where the density supports them, and truncation (sidechains.py; RefineModel build_side_chains /
truncate), on a small real fragment in a synthetic map: the side chains whose density is in the map are built (chi1 near
the deposited one), those whose density was left out of the map are not; truncate ca / cb writes valid mmCIF / PDB that
the report, the restraints and the viewer's trace read; UNK residues take their names from a sequence.

    CELERIS_DEVICE=cpu pytest -q tests/test_sidechain_build.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import modelgeom as mg
from celeris import modelval as mv
from celeris import restraints as rs
from celeris import sidechains as sc
from celeris.modelfit import lowpass
from celeris.restraints import CHI

from test_modelrefine import APIX, RES, SILENT, frag

torch.set_num_threads(2)


def heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def chi1(m, k):
    r = mg.residues(m)
    at = {a: m.xyz[i] for a, i in zip(m.name.astype(str)[r["start"][k]:r["end"][k]], range(r["start"][k], r["end"][k]))}
    c = CHI.get(str(r["name"][k]), [None])[0]
    if c is None or not all(q in at for q in c.split()):
        return None
    return float(mg.dihedral(*[np.asarray(at[q])[None] for q in c.split()])[0])


@pytest.fixture(scope="module")
def case():
    """(model, residues without side-chain density, full map, half maps, origin): a third of the residues with a side
    chain past CB lose it from the map (their backbone and CB stay), independent noise in the two half maps."""
    m = heavy(frag("protein"))
    r = mg.residues(m)
    names = r["name"].astype(str)
    g = np.random.default_rng(0)
    idx = [k for k in range(len(names)) if names[k] not in ("GLY", "ALA", "PRO")]
    nod = set(g.choice(idx, len(idx) // 3, replace=False).tolist())
    an = m.name.astype(str)
    keep = np.ones(len(m), bool)
    for k in nod:
        rows = np.arange(r["start"][k], r["end"][k])
        keep[rows[~np.isin(an[rows], ("N", "CA", "C", "O", "CB"))]] = False
    n = int((np.ptp(m.xyz, axis=0).max() + 32) / APIX) // 2 * 2
    o = m.xyz.mean(0) - (n // 2) * APIX
    base = lowpass(mv.model_map(mv.subset(m, keep), n, APIX, o), APIX, RES).cpu().numpy()
    sd = base[base > 0.05 * base.max()].std()
    h = [lowpass(torch.as_tensor(base + g.normal(size=base.shape).astype(np.float32) * sd * 0.6), APIX, RES).cpu().numpy()
         for _ in range(2)]
    return m, nod, (h[0] + h[1]) / 2, h, o


def test_candidates_and_identities():
    m = heavy(frag("protein"))
    t = sc.truncate(m, "cb")
    c = sc.candidates(t)
    r = mg.residues(m)
    assert len(c) == int(np.sum(~np.isin(r["name"].astype(str), ("GLY", "ALA")))) and all(x["kind"] == "cb" for x in c)
    ca = sc.truncate(m, "ca")
    assert all(not x["buildable"] and "CA trace" in x["reason"] for x in sc.candidates(ca) if x["target"] != "GLY")
    # UNK residues named from a sequence by their numbers (the known residues place the chain on it)
    one = {v: k for k, v in sc.THREE.items()}
    nums = mg.resnum_int(r["num"])
    seq = ["G"] * int(nums.max())
    for nm, q in zip(r["name"].astype(str), nums):
        seq[q - 1] = one[nm]
    u = mv.subset(t, np.arange(len(t)))
    rn = u.resname.astype(str).copy()
    unk = mg.residues(u)["atom_res"] % 5 == 0
    rn[unk] = "UNK"
    u.resname = rn
    names = sc.identities(u, "> chain " + str(r["chain"][0]) + "\n" + "".join(seq))
    want = {(str(r["chain"][k]), str(r["num"][k])): str(r["name"][k]) for k in range(len(r["start"])) if k % 5 == 0}
    assert names == {k: v for k, v in want.items()}
    assert sc.identities(u, "") == {}
    assert not [x for x in sc.candidates(u) if x["name"] == "UNK" and x["buildable"]]       # no sequence: not built
    assert all(x["buildable"] or x["target"] == "GLY" for x in sc.candidates(u, names) if x["name"] == "UNK")


def test_builds_where_the_density_supports_it(case):
    m, nod, full, h, o = case
    t = sc.truncate(m, "cb")
    r = mg.residues(m)
    names = r["name"].astype(str)
    # a dozen residues of different kinds, with and without side-chain density
    pick = [k for k in range(len(names)) if names[k] in ("ARG", "LYS", "TYR", "PHE", "LEU", "ASN", "ASP", "GLN", "ILE",
                                                          "MET", "THR", "SER", "VAL")]
    out = sc.build_side_chains(t, full, APIX, o, RES, h[0], h[1], device=torch.device("cpu"), log=SILENT, residues=pick)
    s = out["summary"]
    assert s["held_out"] and s["candidates"] == len(pick) and s["built"] + s["kept_truncated"] == s["buildable"]
    built = {(x["chain"], x["num"]) for x in out["table"] if x["status"] == "built"}
    key = lambda k: (str(r["chain"][k]), str(r["num"][k]))                     # noqa: E731
    dens = [k for k in pick if k not in nod]
    gone = [k for k in pick if k in nod]
    assert len(dens) >= 8 and len(gone) >= 3
    recall = np.mean([key(k) in built for k in dens])
    # side chains of two atoms or more past CB without density are not built; a one- / two-atom side chain (Ser, Thr,
    # Val, Cys) sits in its CB's density at 3 A and may pass (docs/sidechain-build.md: short side chains)
    false = sum(key(k) in built for k in gone if names[k] not in ("SER", "THR", "VAL", "CYS"))
    assert recall >= 0.8 and false <= 1, (recall, false, out["table"])
    fin = out["model"]
    fr = mg.residues(fin)
    fk = {(str(fr["chain"][k]), str(fr["num"][k])): k for k in range(len(fr["start"]))}
    errs = []
    for k in dens:
        if key(k) in built and chi1(m, k) is not None:
            d = abs((chi1(fin, fk[key(k)]) - chi1(m, k) + 180) % 360 - 180)
            errs.append(d)
    assert np.mean(np.asarray(errs) < 40) >= 0.75, errs
    # the residues left truncated are exactly as they were
    for k in gone:
        if key(k) not in built:
            a = fin.name.astype(str)[fr["start"][fk[key(k)]]:fr["end"][fk[key(k)]]]
            assert set(a) <= {"N", "CA", "C", "O", "CB", "OXT"}
    assert s["q_after"] >= s["q_before"]
    rs.build(fin)                                     # restraints read the built model


def test_group_energies_add_up_to_the_energy(case):
    """Energy.terms(groups=): each term split over groups of atoms sums to the term (atoms in no group: the rest)."""
    from celeris import modelrefine as mr
    m = case[0]
    T = rs.build(m)
    E = mr.Energy(T, torch.device("cpu"))
    x = torch.as_tensor(T.x0) + 0.05 * torch.randn(T.n, 3, generator=torch.Generator().manual_seed(1))
    E.refresh(x)
    g = torch.as_tensor(T.atom_res % 7, dtype=torch.long)
    whole = E.terms(x)
    one = E.terms(x, groups=(torch.zeros(T.n, dtype=torch.long), 1))
    part = E.terms(x, groups=(g, 7))
    g[::5] = -1
    some = E.terms(x, groups=(g, 7))
    for k, v in whole.items():
        assert float(one[k].sum()) == pytest.approx(float(v), rel=1e-4, abs=1e-4), k
        assert float(part[k].sum()) == pytest.approx(float(v), rel=1e-4, abs=1e-4), k
        assert part[k].shape == (7,) and float(some[k].sum()) <= float(part[k].sum()) * (1 + 1e-6) + 1e-4, k   # (float32 sums)


def test_whole_model_many_residues_at_a_time(case):
    """The rotamers of a whole model decided many residues at a time (rotamer_search_batched: the GPU's path, here on the
    CPU) build the same side chains as one residue at a time: recall, no side chain where the map has none, chi1."""
    m, nod, full, h, o = case
    t = sc.truncate(m, "cb")
    r = mg.residues(m)
    names = r["name"].astype(str)
    key = lambda k: (str(r["chain"][k]), str(r["num"][k]))                     # noqa: E731
    outs = {b: sc.build_side_chains(t, full, APIX, o, RES, h[0], h[1], device=torch.device("cpu"), log=SILENT,
                                    work_device="cpu", batched=b) for b in (False, True)}
    built = {b: {(x["chain"], x["num"]) for x in out["table"] if x["status"] == "built"} for b, out in outs.items()}
    side = [k for k in range(len(names)) if names[k] not in ("GLY", "ALA", "PRO")]
    dens = [k for k in side if k not in nod]
    gone = [k for k in side if k in nod and names[k] not in ("SER", "THR", "VAL", "CYS")]
    for b in (False, True):
        recall = np.mean([key(k) in built[b] for k in dens])
        false = sum(key(k) in built[b] for k in gone)
        assert recall >= 0.8 and false <= 2, (b, recall, false)
    assert abs(len(built[True]) - len(built[False])) <= max(2, 0.05 * len(built[False]))
    assert outs[True]["summary"]["q_after"] >= outs[False]["summary"]["q_after"] - 0.01
    fin = outs[True]["model"]
    fr = mg.residues(fin)
    fk = {(str(fr["chain"][k]), str(fr["num"][k])): k for k in range(len(fr["start"]))}
    errs = [abs((chi1(fin, fk[key(k)]) - chi1(m, k) + 180) % 360 - 180) for k in dens
            if key(k) in built[True] and chi1(m, k) is not None]
    assert np.mean(np.asarray(errs) < 40) >= 0.75, errs


@pytest.mark.parametrize("level", ["ca", "cb"])
def test_truncate_writes_valid_files(case, level, tmp_path):
    m, _nod, full, h, o = case
    t = sc.truncate(m, level)
    an = t.name.astype(str)
    if level == "ca":
        assert set(an) == {"CA"}
    else:
        assert set(an) <= {"N", "CA", "C", "O", "OXT", "CB"}
    for ext in ("cif", "pdb"):
        p = str(tmp_path / f"t_{level}.{ext}")
        (mv.write_cif if ext == "cif" else mv.write_pdb)(p, t)
        back = mv.read_model(p)
        assert len(back) == len(t) and np.allclose(back.xyz, t.xyz, atol=1e-3)
        assert list(back.name.astype(str)) == list(an)
    rep = mv.report(full, t, APIX, o, h[0], h[1], RES, 0, 3.0, True, None, None, True, log=SILENT)
    g = rep["geometry"]["summary"]
    assert g["residues_missing_atoms"] == 0 and g["atoms_missing"] == 0
    n_aa = int(np.sum(np.isin(mg.residues(t)["name"].astype(str), mg.AA)))
    if level == "ca":
        assert g["ca_only"] == n_aa
    else:
        assert g["residues_truncated"] == n_aa - int(np.sum(mg.residues(t)["name"].astype(str) == "GLY")) or g["residues_truncated"] > 0
    assert np.isfinite(rep["summary"]["q_mean"]) and np.isfinite(rep["summary"]["cc_mask"])
    T = rs.build(t)
    assert not T.chi                                   # no rotamers to rate on truncated residues
    tr = mv.trace_dict(t, APIX, o, "map.mrc", rep)
    assert len(tr["ca"]) == n_aa and len(tr["bonds"]) > 0
    if level == "ca":
        assert len(tr["bonds"]) // 2 >= n_aa - 3           # CA - CA pseudo-bonds along the trace


def test_stubs_with_hydrogens_count_as_truncated():
    """A stub carrying hydrogens (a deposited model) is truncated, not missing atoms; a complete Ala without its O is
    missing an atom, not truncated."""
    from celeris.modelzone import cat_models
    m = heavy(frag("protein"))
    t = sc.truncate(m, "cb")
    r = mg.residues(t)
    k = next(i for i in range(len(r["start"])) if r["name"][i] == "LYS")
    a = int(r["start"][k] + list(t.name.astype(str)[r["start"][k]:r["end"][k]]).index("CA"))
    h = mv.subset(t, [a])
    h.name, h.element = np.array(["HA"]), np.array(["H"])
    with_h = cat_models([mv.subset(t, np.arange(r["end"][k])), h, mv.subset(t, np.arange(r["end"][k], len(t)))])
    g = mg.geometry(with_h)
    assert g["truncated"][k] and g["missing_atoms"][k] == 0
    full = mg.residues(m)
    ala = next(i for i in range(len(full["start"])) if full["name"][i] == "ALA")
    rows = np.arange(full["start"][ala], full["end"][ala])
    drop = rows[m.name.astype(str)[rows] == "O"]
    g2 = mg.geometry(mv.subset(m, np.setdiff1d(np.arange(len(m)), drop)))
    assert not g2["truncated"][ala] and g2["missing_atoms"][ala] == 1


def test_no_local_resolution_map_falls_back_to_the_map_resolution(case):
    """Without a local-resolution map the residue gate had nothing to read, so a map at 8.9 A had every truncated residue
    built and tested; the map's own resolution stands in: coarser than max_res builds nothing, 0 keeps no limit."""
    m, _nod, full, h, o = case
    t = sc.truncate(m, "cb")
    out = sc.build_side_chains(t, full, APIX, o, 8.9, h[0], h[1], device=torch.device("cpu"), log=SILENT)
    s = out["summary"]
    assert s["built"] == 0 and s["kept_truncated"] == s["buildable"] > 0 and "8.9" in s["skipped"]
    assert len(out["model"]) == len(t)
    lr = np.full(full.shape, 8.9, np.float32)              # a local-resolution map is the gate when given (per residue)
    k = [i for i, n in enumerate(mg.residues(m)["name"].astype(str)) if n in ("ARG", "LYS")][:2]
    s2 = sc.build_side_chains(t, full, APIX, o, 8.9, h[0], h[1], localres=lr, device=torch.device("cpu"), log=SILENT,
                              residues=k)["summary"]
    assert "skipped" not in s2 and s2["built"] == 0


def test_truncation_by_local_resolution(case):
    m, _nod, full, _h, o = case
    lr = np.full(full.shape, 3.0, np.float32)
    lr[:, :, : full.shape[2] // 2] = 9.0                  # half the box coarse
    out, summ = sc.apply_truncation(m, "ca", lr, APIX, o, 6.0, log=SILENT)
    sel = sc.coarse_residues(m, lr, APIX, o, 6.0)
    assert 0 < sel.sum() < len(sel) and summ["residues"] == int(sel.sum())
    r = mg.residues(out)
    for k in range(len(r["start"])):
        a = set(out.name.astype(str)[r["start"][k]:r["end"][k]])
        assert a == {"CA"} or len(a) > 1
    assert sc.apply_truncation(m, "off")[0] is m
    with pytest.raises(ValueError):
        sc.apply_truncation(m, "ca", None, APIX, o, 6.0, log=SILENT)


def test_editor_builds_side_chains_in_a_zone(case):
    """The Edit tab's Build side chains: the zone's truncated residues built (in-sample, the job's map) as one splice,
    accepted, undone exactly."""
    from celeris import modelzone as mz
    m, nod, full, _h, o = case
    r = mg.residues(m)
    sel = np.zeros(len(r["start"]), bool)
    dens = [k for k in range(len(sel)) if k not in nod and r["name"][k] in ("TYR", "PHE", "ARG", "LEU", "LYS")][:3]
    sel[dens] = True
    t = sc.truncate(m, "cb", sel)
    eng = mz.ZoneEngine(t, full, APIX, o, RES, 20.0, device=torch.device("cpu"), log=SILENT)
    n0 = eng.T.n
    with pytest.raises(ValueError):
        mz._side_chain_build(None, eng, {"scope": "zone"})                  # no residue chosen
    d = mz._side_chain_build(None, eng, {"scope": "zone", "residue": dens[1], "diameter_a": 30.0})
    assert d["side_chains"]["summary"]["candidates"] >= 1 and d["side_chains"]["summary"]["built"] >= 1
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    assert eng.T.n > n0 and len(eng.edited_model()) == eng.T.n
    eng.undo()
    assert eng.T.n == n0 and np.allclose(eng.x, np.asarray(eng.T0.x0, np.float64))


def _job(tmp_path, model, v, **kw):
    """A RefineModel job of `model` in the synthetic map v (a map job of origin 0: the model moved into its frame)."""
    from celeris import jobs
    from celeris.project import Project
    from test_modelrefine import _map_job
    p = Project(str(tmp_path / "prj"))
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), model)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, **kw))
    return p, j


def test_refine_model_job_exchanges_misnamed_like_atoms(case, tmp_path, monkeypatch):
    """A model whose Leu CD1 / CD2 carry each other's name is written with the PDB's naming, and the job says so."""
    from celeris import jobs
    from celeris import modelbuild as mb
    m, _nod, full, _h, o = case
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    y, _ = mb.pdb_pair_names(y)
    nm, leu = y.name.astype(str), y.resname.astype(str) == "LEU"
    a, b = np.flatnonzero(leu & (nm == "CD1")), np.flatnonzero(leu & (nm == "CD2"))
    assert len(a) == len(b) > 0
    y.xyz[np.r_[a, b]] = y.xyz[np.r_[b, a]]
    p, j = _job(tmp_path, y, full)
    # Rotamer ratings ignore methyl labels. Check the actual coordinates scored for the input report.
    from celeris import modelrefine as mr
    scored = []
    input_model = mr.input_model

    def record_input(model):
        original = input_model(model)
        scored.append(original)
        return original

    monkeypatch.setattr(mr, "input_model", record_input)
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    assert s["atom_names_exchanged"]["residues"] == len(a)
    assert mb.pdb_pair_names(mv.read_model(j.find("fitted.cif")))[1] == []
    np.testing.assert_allclose(scored[0].xyz[np.r_[a, b]], y.xyz[np.r_[a, b]], atol=0.001)


def test_refine_model_job_builds_and_truncates(case, tmp_path):
    from celeris import jobs
    m, _nod, full, _h, o = case
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    r = mg.residues(y)
    sel = np.zeros(len(r["start"]), bool)
    sel[[k for k in range(len(sel)) if r["name"][k] in ("TYR", "PHE", "ARG", "LEU")][:4]] = True
    p, j = _job(tmp_path, sc.truncate(y, "cb", sel), full, build_side_chains=True)
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    side = s["side_chains"]
    assert side["candidates"] == 4 and side["built"] + side["kept_truncated"] == 4 and not side["held_out"]
    assert j.find("side_chains.csv") and j.find("side_chains.json")
    assert any("in-sample" in w for w in s["warnings"])
    assert "side chains built" in jobs.registry()["RefineModel"].key(s)
    out = mv.read_model(j.find("fitted.cif"))
    assert len(out) >= len(sc.truncate(y, "cb", sel))
    # truncation: a CA trace written, reported, the whole model kept beside it
    p2, j2 = _job(tmp_path / "b", y, full, build_side_chains=False, truncate="ca")
    s2 = jobs.registry()["RefineModel"].run(p2, j2, log=SILENT)
    ca = mv.read_model(j2.find("fitted.cif"))
    assert set(ca.name.astype(str)) == {"CA"} and len(mv.read_model(j2.find("fitted.pdb"))) == len(ca)
    assert len(mv.read_model(j2.find("fitted_untruncated.cif"))) == len(y)
    assert s2["truncation"]["level"] == "ca" and s2["ca_only"] == s2["truncation"]["residues"]
    assert s2["residues_missing_atoms"] == 0 and np.isfinite(s2["q_mean"])


@pytest.mark.parametrize("bad", [dict(truncate="cg"), dict(truncate="off", truncate_res_a=6.0),
                                 dict(build_side_chains=True, truncate="cb"), dict(truncate="ca", truncate_res_a=-1.0)])
def test_truncate_settings_refused(tmp_path, bad):
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError):
        jobs.new_job(p, "RefineModel", {}, dict(model="x.pdb", map_path="x.mrc", resolution_a=3.0, **bad))
    jobs.new_job(p, "RefineModel", {}, dict(model="x.pdb", map_path="x.mrc", resolution_a=3.0, build_side_chains=True,
                                            truncate="ca", truncate_res_a=6.0))


def _scripts():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import sidechain_eval as se
    import sidechain_heldout as sh
    return se, sh


def _row(res, status="accepted", chi1=None, errs=(), good=True, weak=False):
    r = dict(stripped=True, status=status, residue=res, weak=weak, q_expected=0.5, q_side=0.9 if good else 0.1,
             q_backbone=0.5, density_ratio=1.0 if good else 0.0, density_z=5.0 if good else 0.0, chi1_err=chi1)
    if errs != ():
        r["chi_errs"] = errs
    return r


def test_heldout_denominator_keeps_unbuilt_residues():
    """Stripped residues the build failed on ("not built") stay in the endpoints' denominator; recall is correct accepted / all stripped, the denominator the recorded stripped count."""
    se, sh = _scripts()
    rows = [_row("LEU", chi1=10, errs=[10, 12]), _row("ARG", chi1=15, errs=[15, 20, 30, 10]),
            _row("PHE", status="not built", chi1=None, errs=None), _row("LYS", status="not built", chi1=None, errs=None)]
    d = sh.residues(dict(rows=rows, stripped=4))
    n = sh.case_numbers(d)
    assert n["stripped"] == 4 and n["not_built"] == 2 and n["built"] == 2
    assert n["recall"] == pytest.approx(0.5) and n["precision"] == pytest.approx(1.0)
    with pytest.raises(AssertionError):
        sh.residues(dict(rows=rows, stripped=5))                  # a stripped residue without a row


def test_chi1_and_all_chi_from_the_same_symmetric_errors():
    """A VAL whose CG1 / CG2 are named the other way round has chi1_err 120 (as named) but chi errors
    [3] once the naming swap is allowed: chi1 right and all chi right agree; a LEU likewise (chi2 by CD1 / CD2)."""
    se, _ = _scripts()
    rows = [_row("VAL", chi1=120.0, errs=[3.0]), _row("LEU", chi1=5.0, errs=[5.0, 4.0]),
            _row("ILE", chi1=8.0, errs=[8.0, 90.0])]
    f = se.features(rows)
    assert f["right"].tolist() == [True, True, True]
    assert f["all_right"].tolist() == [True, True, False]
    assert (f["all_right"] <= f["right"]).all()
    # chi errors from atoms: VAL as deposited vs CG1 / CG2 swapped
    from celeris.restraints import CHI
    dep = dict(N=[0.0, 1.4, 0.0], CA=[0.0, 0.0, 0.0], CB=[1.5, 0.0, 0.0], CG1=[2.0, 1.4, 0.2], CG2=[2.0, -0.7, 1.2])
    sw = dict(dep, CG1=dep["CG2"], CG2=dep["CG1"])
    e = se.chi_errors("VAL", sw, dep)
    assert e is not None and e[0] < 1.0 and "VAL" in CHI


def test_development_cases_are_anonymous_in_the_record(tmp_path, capsys):
    """The report does not copy development case names (data-set names) into the public record: they are D01 .. D15
    there (DEV_CASES order), the names stay in the script."""
    import json
    from types import SimpleNamespace
    se, sh = _scripts()
    rows = [_row("LEU", chi1=10, errs=[10, 12]), _row("ARG", chi1=15, errs=[15, 20, 30, 10])] * 10
    for d, case, entry in ((tmp_path / "held", "H01_native", "e1"), (tmp_path / "dev", "bgal_2.5", "e2")):
        d.mkdir()
        (d / f"{case}.json").write_text(json.dumps(dict(case=case, entry=entry, res_a=2.5, reached_a=2.8, seconds=1.0,
                                                        rows=rows, stripped=len(rows))), encoding="utf-8")
    rec = tmp_path / "r.json"
    sh.report(SimpleNamespace(held=str(tmp_path / "held"), dev_out=str(tmp_path / "dev"), record=str(rec), cmd="report",
                              list="", data="", dev=False, cases=[]))
    text = rec.read_text(encoding="utf-8") + capsys.readouterr().out
    assert "bgal" not in text and json.loads(rec.read_text(encoding="utf-8"))["development"]["cases"][0]["case"] == "D04"


def test_first_residue_rebuilt_keeps_the_models_links_and_disulfides():
    """The model's first residue truncated and rebuilt: the result keeps the model's disulfide records and the user's
    links (the editor's Bond). cat_models takes them from the first part, a built residue without them, so a RefineModel
    with build_side_chains wrote fitted.cif / fitted.pdb without the user's bonds."""
    from test_modelrefine import synth
    m = frag("protein")
    m = mv.subset(m, np.flatnonzero(m.resseq.astype(str) != "61"))          # ASP 62 the first residue
    full_map, o = synth(m)
    nm, num = m.name.astype(str), m.resseq.astype(str)
    m = mv.subset(m, np.flatnonzero(~((num == "62") & ~np.isin(nm, ("N", "CA", "C", "O", "CB")))))
    m.links = [["B:65:NZ", "B:89:OE1", "covale", 1.33]]
    m.ss = [("B:22", "B:96")]
    cands = [c for c in sc.candidates(m) if c["buildable"]]
    assert cands and cands[0]["num"] == "62"
    full, _rows = sc.complete(m, cands)
    assert full.links == m.links and [tuple(x) for x in full.ss] == m.ss
    out = sc.build_side_chains(m, full_map, APIX, o, RES, log=SILENT, work_device="cpu", device="cpu", batched=False)
    assert out["summary"]["built"] == 1
    assert out["model"].links == m.links and [tuple(x) for x in out["model"].ss] == m.ss
