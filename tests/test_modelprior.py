# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel `prior` (modelprior.py): a structure prediction as a prior (CPU: CELERIS_DEVICE=cpu).

Weights from PAE / pLDDT, pairs dropped at high PAE and for low-pLDDT residues, PAE rows and files; a synthetic
two-domain model (two copies of the protein fragment as one chain) whose second domain the "prediction" has turned
25 degrees about a hinge, in the true model's map with noise: prior mode brings the domain back and keeps each
domain's own structure closer to the truth than refinement without it; older RefineModel jobs run without the prior.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelprior.py
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from celeris import modelprior as mp
from celeris import modelrefine as mr
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")
APIX, RES, N = 1.0, 5.0, 96


def rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _two_domains():
    """Truth: two copies of the fragment side by side as one chain A (numbers 1.. and 101..); the second domain's
    hinge point = its atom nearest the first domain."""
    m = mr.input_model(mv.read_model(os.path.join(DATA, "frag_protein.pdb")))
    x = m.xyz - m.xyz.mean(0)
    ev = np.linalg.eigh(np.cov(x.T))[1]
    thin = ev[:, 0]
    w = float(np.ptp(x @ thin))
    num = np.asarray(m.resseq).astype(int)
    a, b = mv.subset(m, np.arange(len(m))), mv.subset(m, np.arange(len(m)))
    a.xyz = x - thin * (w / 2 + 1.0) + N * APIX / 2
    b.xyz = x + thin * (w / 2 + 1.0) + N * APIX / 2
    a.resseq = (num - num.min() + 1).astype(str)
    b.resseq = (num - num.min() + 101).astype(str)
    truth = mv.subset(a, np.arange(len(a)))
    for f in mv.atom_fields(truth):
        setattr(truth, f, np.concatenate([getattr(a, f), getattr(b, f)]))
    truth.chain = np.array(["A"] * len(truth))
    dom2 = np.asarray(truth.resseq).astype(int) > 100
    return truth, dom2, thin, ev


def _prediction(truth, dom2, thin, ev, deg=25.0):
    """The truth with domain 2 turned deg about an axis through its edge next to domain 1 (a hinge)."""
    pred = mv.subset(truth, np.arange(len(truth)))
    x2 = truth.xyz[dom2]
    pivot = x2[np.argmin((x2 - truth.xyz[~dom2].mean(0)) @ thin)]
    pred.xyz = truth.xyz.copy()
    pred.xyz[dom2] = (x2 - pivot) @ rotation(ev[:, 2], deg).T + pivot
    return pred


def _confidence_inputs(model, low=()):
    """pLDDT 90 (residues in low: 40), PAE 1 A within a domain, 20 A between them."""
    keys = [f"A:{n}" for n in dict.fromkeys(np.asarray(model.resseq).astype(str).tolist())]
    plddt = {k: (40.0 if int(k.split(":")[1]) in low else 90.0) for k in keys}
    nmax = max(int(k.split(":")[1]) for k in keys)
    d = np.where(np.arange(nmax) >= 100, 1, 0)
    pae = np.where(d[:, None] == d[None, :], 1.0, 20.0).astype(np.float32)
    return plddt, pae


def _topology(model):
    from celeris import restraints as rs
    return rs.build(model)


# ------------------------------------------------------------------------------------------------- weights
def test_factor_and_errors():
    f = mp.factor([30, 50, 70, 90, 99, np.nan])
    assert f[0] == 0 and f[1] == 0 and f[-1] == 0
    assert abs(f[2] - 0.5) < 1e-9 and f[3] == 1 and f[4] == 1
    e = mp.plddt_error([90, 70, 50])
    assert e[0] < e[1] < e[2] and abs(e[1] - 1.5) < 1e-9


def test_restraints_follow_pae_and_plddt():
    truth, dom2, _t, _e = _two_domains()
    T = _topology(truth)
    low = {5, 6, 7}
    plddt, pae = _confidence_inputs(truth, low)
    conf = mp.confidence(T, plddt, [(None, pae)])
    r = mp.restraints(T, T.x0, conf)
    res = conf.res
    assert r["pairs"] > 100
    key = {int(i): k for k, i in enumerate(res["idx"])}
    num = np.array([int(n) for n in res["num"]])
    a = np.array([key[int(i)] for i in r["i"]])
    b = np.array([key[int(j)] for j in r["j"]])
    # no pair across the domains (PAE 20 > PAE_MAX), none touching a low-pLDDT residue, none between neighbours
    assert not ((num[a] > 100) != (num[b] > 100)).any()
    assert r["dropped_pae"] > 0
    assert not (np.isin(num[a], list(low)) | np.isin(num[b], list(low))).any()
    assert (np.abs(num[a] - num[b]) >= mp.SEQ_MIN).all()
    assert (r["per_residue"][np.isin(num, list(low))] == 0).all()
    # sd = PAE (floored), weight min(f_i, f_j) x WEIGHT, d0 = the prediction's distance
    assert np.allclose(r["sigma"], max(1.0, mp.SIGMA_MIN))
    assert np.allclose(r["w"], mp.WEIGHT)
    assert np.allclose(r["d0"], np.linalg.norm(T.x0[r["i"]] - T.x0[r["j"]], axis=1))
    assert (r["d0"] <= mp.D_MAX + 1e-6).all()
    # a lower pLDDT lowers the weight; a larger PAE widens the sd
    plddt2 = dict(plddt, **{"A:20": 70.0})
    pae2 = pae.copy()
    pae2[:100, :100] = 3.0
    r2 = mp.restraints(T, T.x0, mp.confidence(T, plddt2, [(None, pae2)]))
    i20 = res["idx"][num == 20][0]
    touch = (r2["i"] == i20) | (r2["j"] == i20)
    assert touch.any() and np.allclose(r2["w"][touch], 0.5 * mp.WEIGHT)
    left = num[np.array([key[int(i)] for i in r2["i"]])] < 100
    assert np.allclose(r2["sigma"][left], 3.0)
    # without a PAE: pLDDT errors, within chains - and, given the domains, within a domain
    conf0 = mp.confidence(T, plddt, None)
    r3 = mp.restraints(T, T.x0, conf0)
    assert r3["pairs"] > r["pairs"]                 # (the two domains are one chain: pairs across them are kept)
    assert np.allclose(r3["sigma"], np.sqrt(2) * mp.plddt_error([90.0])[0])
    lab = (num > 100).astype(int)
    r4 = mp.restraints(T, T.x0, conf0, labels=lab)
    a4 = np.array([key[int(i)] for i in r4["i"]])
    b4 = np.array([key[int(j)] for j in r4["j"]])
    assert 0 < r4["pairs"] < r3["pairs"] and (lab[a4] == lab[b4]).all()


def test_pae_rows_and_files(tmp_path):
    truth, _d, _t, _e = _two_domains()
    res = mp.residues(_topology(truth))
    nmax = int(max(int(n) for n in res["num"]))
    rows = mp.pae_rows(res, nmax)
    assert (rows[res["protein"]] == np.array([int(n) - 1 for n in res["num"]])[res["protein"]]).all()
    with pytest.raises(ValueError):
        mp.pae_rows(res, 50)
    assert (mp.pae_rows(res, int(res["protein"].sum()))[res["protein"]] == np.arange(int(res["protein"].sum()))).all()
    # files the predictors write beside a model
    d = tmp_path
    for name in ("AF-P12345-F1-model_v4.cif", "AF-P12345-F1-predicted_aligned_error_v4.json",
                 "x_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_000.pdb", "x_scores_rank_001_alphafold2_ptm_model_1_seed_000.json",
                 "fold_y_model_0.cif", "fold_y_full_data_0.json", "af-q9xyz1-f1.cif", "af-q9xyz1-f1-pae.json"):
        (d / name).write_text("{}", encoding="utf-8")
    assert [os.path.basename(p) for p in mp.pae_candidates(str(d / "AF-P12345-F1-model_v4.cif"))] == ["AF-P12345-F1-predicted_aligned_error_v4.json"]
    assert [os.path.basename(p) for p in mp.pae_candidates(str(d / "x_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_000.pdb"))] == \
        ["x_scores_rank_001_alphafold2_ptm_model_1_seed_000.json"]
    assert [os.path.basename(p) for p in mp.pae_candidates(str(d / "fold_y_model_0.cif"))] == ["fold_y_full_data_0.json"]
    assert [os.path.basename(p) for p in mp.pae_candidates(str(d / "af-q9xyz1-f1.cif"))] == ["af-q9xyz1-f1-pae.json"]
    # the readers: AlphaFold DB's list, ColabFold's "pae", Boltz's npz
    json.dump([{"predicted_aligned_error": [[0, 1], [2, 0]]}], open(d / "a.json", "w", encoding="utf-8"))
    json.dump({"pae": [[0, 3], [4, 0]]}, open(d / "b.json", "w", encoding="utf-8"))
    np.savez(d / "c.npz", pae=np.array([[0, 5], [6, 0]], np.float32))
    assert mp.read_pae(str(d / "a.json"))[1, 0] == 2 and mp.read_pae(str(d / "b.json"))[0, 1] == 3
    assert mp.read_pae(str(d / "c.npz"))[1, 0] == 6
    assert mp.parse_pae_setting("A=a.json, B=b.json", str(d)) == [("A", str(d / "a.json")), ("B", str(d / "b.json"))]
    with pytest.raises(ValueError):
        mp.parse_pae_setting("a.json, b.json", str(d))


def test_domains_from_pae_and_structure():
    truth, dom2, _t, _e = _two_domains()
    T = _topology(truth)
    plddt, pae = _confidence_inputs(truth)
    conf = mp.confidence(T, plddt, [(None, pae)])
    lab, method = mp.domains(conf, T.x0)
    num = np.array([int(n) for n in conf.res["num"]])
    assert method == "pae" and lab.max() == 1
    assert len(set(lab[num < 100])) == 1 and len(set(lab[num > 100])) == 1 and lab[num < 100][0] != lab[num > 100][0]


# ------------------------------------------------------------------------------------------------- the hinge
def _refine(start, v, prior):
    return mr.refine_model(start, v, APIX, RES, (0.0, 0.0, 0.0), rotamers=False, adp=False, iters=60, trial_iters=15,
                           flips=False, prior=prior, log=lambda *a: None)


def _ca(model):
    sel = model.name.astype(str) == "CA"
    return np.asarray(model.resseq).astype(int)[sel], np.asarray(model.xyz, float)[sel]


def _rmsd(P, Q, superpose=False):
    from celeris.modelmorph import kabsch
    if superpose:
        R, t = kabsch(P, Q)
        P = P @ R.T + t
    return float(np.sqrt(((P - Q) ** 2).sum(1).mean()))


def test_prior_recovers_a_hinge_and_keeps_local_structure():
    from celeris.modelfit import lowpass
    truth, dom2, thin, ev = _two_domains()
    pred = _prediction(truth, dom2, thin, ev, 25.0)
    v = lowpass(mv.model_map(truth, N, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    g = np.random.default_rng(7)
    v = v + 0.5 * float(np.std(v)) * g.normal(size=v.shape).astype(np.float32)
    plddt, pae = _confidence_inputs(pred)
    nt, ct = _ca(truth)
    d2 = nt > 100

    def scores(model):
        n, c = _ca(model)
        assert (n == nt).all()
        return dict(dom2=_rmsd(c[d2], ct[d2]), local=max(_rmsd(c[d2], ct[d2], True), _rmsd(c[~d2], ct[~d2], True)))
    s0 = scores(pred)
    off = _refine(pred, v, None)
    on = _refine(pred, v, dict(plddt=plddt, pae=[(None, pae)], mode="prediction", weight=1.0))
    so, sp = scores(off["model"]), scores(on["model"])
    print("\n[prior] start", s0, "without", so, "with", sp, on["summary"]["prior"].get("rigid", {}).get("rms_a"))
    assert s0["dom2"] > 4.0
    assert sp["dom2"] < 1.5 and sp["dom2"] < so["dom2"] - 1.0, (so, sp)
    # local structure: the prior's (each domain's C-alpha rmsd after superposition) holds at 0.23 - 0.30 A on CPU and
    # GPU, noise seeds 1 - 7, restraint sigmas 1.0 and 1.5 x the measured spread, prior weight 1 and 2.25 (26 runs);
    # without the prior the misplaced domain either keeps its shape (0.27 A, GPU, sigma 1.0) or bends (0.48 - 1.06 A),
    # so the bound is absolute with a margin over the run without it, not "below it" alone
    assert sp["local"] < 0.35 and sp["local"] < so["local"] + 0.05, (so, sp)
    pr = on["summary"]["prior"]
    assert pr["mode"] == "prediction" and pr["pae"] and pr["domains"] == 2 and pr["restraints"] > 100
    assert pr["rigid"]["levels"] and not pr["rigid"].get("undone")
    rows = on["prior_rows"]
    assert len(rows["key"]) == len(nt) and all(m is not None for m in rows["moved_a"])
    assert "prior" not in off["summary"] and "prior_rows" not in off
    # rigid alone: the domain comes back, no restraints
    rg = _refine(pred, v, dict(plddt=plddt, pae=[(None, pae)], mode="rigid"))
    assert "restraints" not in rg["summary"]["prior"] and scores(rg["model"])["dom2"] < 1.5


def test_report_table():
    dev = dict(key=["A:1", "A:2", "A:3", "A:4"], moved_a=[0.2, 2.0, 3.0, 1.5], plddt=[90.0, 80.0, 40.0, 70.0],
               domain=[1, 1, 1, 2], restraints=[10, 5, 0, 3])
    given = dict(key=["A:1:ALA", "A:2:GLY", "A:3:SER", "A:4:LEU"], q=[0.5, 0.3, 0.4, 0.5], cc=[0.6, 0.5, 0.5, 0.6])
    refined = dict(key=["A:1:ALA", "A:2:GLY", "A:3:SER", "A:4:LEU"], q=[0.5, 0.4, 0.3, 0.5], cc=[0.6, 0.5, 0.4, 0.62])
    rows, counts = mp.table(dev, refined, given)
    assert [r["supported"] for r in rows] == ["", "yes", "no", "yes"]
    assert rows[2]["low_plddt"] and not rows[0]["low_plddt"]
    assert counts == dict(moved_supported=2, moved_not_supported=1, moved_unclear=0)


# ------------------------------------------------------------------------------------------------- old jobs, settings
def test_old_jobs_run_without_the_prior():
    s = mr.RefineModelSettings.migrate(dict(model="m.pdb"), 4)
    assert s["prior"] == "off"
    assert mr.RefineModelSettings().prior == "off"
    assert mp.job_prior(None, mr.RefineModelSettings(), dict(plddt={"A:1": 90.0})) is None
    # auto on a model that is no prediction: off, said in the log
    said = []
    assert mp.job_prior(None, mr.RefineModelSettings(prior="auto"), dict(plddt=None), log=said.append) is None
    assert said and "not recognised" in said[0]
    with pytest.raises(ValueError):
        mp.mode_of("sometimes")


def test_job_with_prior(tmp_path):
    """A RefineModel job with prior prediction on a model file whose B holds pLDDT and a PAE beside it: the summary's
    prior, prior_residues.csv / prior.json written; prior_weight 0 refused at make."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.modelfit import lowpass
    from celeris.project import Project
    truth, dom2, thin, ev = _two_domains()
    pred = _prediction(truth, dom2, thin, ev, 15.0)
    plddt, pae = _confidence_inputs(pred, low={3})
    pred.b = np.array([plddt[f"A:{n}"] for n in np.asarray(pred.resseq).astype(str)], np.float32)
    p = Project(str(tmp_path / "prj"))
    mv.write_pdb(p.abs("pred_model.pdb"), pred)
    json.dump({"pae": pae.tolist()}, open(p.abs("pred_model_pae.json"), "w", encoding="utf-8"))
    v = lowpass(mv.model_map(truth, N, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    ab._save_mrc(p.abs("map.mrc"), torch.as_tensor(v), APIX)
    with pytest.raises(ValueError):
        jobs.new_job(p, "RefineModel", {}, dict(model="pred_model.pdb", map_path="map.mrc", resolution_a=RES,
                                                 prior="prediction", prior_weight=0))
    j = jobs.new_job(p, "RefineModel", {}, dict(model="pred_model.pdb", map_path="map.mrc", resolution_a=RES,
                                                 prior="prediction", rotamers=False, peptide_flips=False,
                                                 build_side_chains=False, all_atom=False, morph="off"))
    s = jobs.registry()["RefineModel"].run(p, j, log=lambda *a: None)
    pr = s["prior"]
    assert pr["mode"] == "prediction" and pr["pae"] and pr["restraints"] > 0 and pr["domains"] == 2
    assert os.path.isfile(j.out("prior_residues.csv")) and os.path.isfile(j.out("prior.json"))
    rows = json.load(open(j.out("prior.json"), encoding="utf-8"))["residues"]
    assert any(r["low_plddt"] for r in rows) and all(r["q_input"] is not None for r in rows[:3])
    assert "prior:" in mr.key(s)


def _pae_res(chains):
    ch, num = [], []
    for c, nums in chains:
        ch += [c] * len(nums)
        num += [str(n) for n in nums]
    return dict(protein=np.ones(len(ch), bool), chain=np.array(ch), num=np.array(num))


def _ca_model(chains):
    return mv._model([((float(k), 0.0, 0.0), "C", 30.0, 1.0, "CA", "ALA", c, str(r), False, "")
                      for k, (c, r) in enumerate((c, r) for c, rr in chains for r in rr)])


def test_pae_rows_of_a_model_that_is_part_of_the_prediction():
    """A prediction of chain A 1-30 and B 1-20 (a 50 x 50 PAE): a model that lost chain A (RefineModel chains /
    drop_chains) or A's last residues put chain B on A's rows (B 1 on row 0 or 25, not 30), silently. With the
    prediction's own residues (prediction_rows) B is on rows 30-49; several chains that cannot be placed are refused.
    A prediction numbered 101-103, or with an insertion code, keeps one row per residue."""
    full = [("A", range(1, 31)), ("B", range(1, 21))]
    n = sum(len(x) for _, x in full)
    pred = mp.prediction_rows(_ca_model(full))
    assert len(pred["rows"]) == 50 and pred["rows"]["A:1"] == 0 and pred["rows"]["B:1"] == 30
    assert pred["offsets"] == {"A": 0, "B": 30} and pred["total"] == 50
    whole = mp.pae_rows(_pae_res(full), n)
    assert list(whole[30:]) == list(range(30, 50))
    only_b = _pae_res([("B", range(1, 21))])
    assert list(mp.pae_rows(only_b, n, pred=pred)) == list(range(30, 50))
    trimmed = _pae_res([("A", range(1, 26)), ("B", range(1, 21))])
    with pytest.raises(ValueError, match="does not match"):
        mp.pae_rows(trimmed, n)
    assert list(mp.pae_rows(trimmed, n, pred=pred)[25:]) == list(range(30, 50))
    with pytest.raises(ValueError, match="does not match"):     # a matrix with rows the protein does not have: by
        mp.pae_rows(trimmed, n + 5, pred=pred)                  # number, and two chains that do not add up refused
    odd = [("A", ["101", "102", "103"])]
    assert list(mp.pae_rows(_pae_res(odd), 3, pred=mp.prediction_rows(_ca_model(odd)))) == [0, 1, 2]
    ins = [("A", ["1", "2", "2A"])]
    assert list(mp.pae_rows(_pae_res(ins), 3, pred=mp.prediction_rows(_ca_model(ins)))) == [0, 1, 2]
    gap = mp.prediction_rows(_ca_model([("A", [1, 3]), ("B", [1, 2, 3])]))   # numbered with a gap: by number, the
    assert list(mp.pae_rows(_pae_res([("B", [1, 2, 3])]), 6, pred=gap)) == [3, 4, 5]   # prediction's chains
    six = mp.prediction_rows(_ca_model([("A", [1, 2, 3]), ("B", [1, 2, 3])]))
    with pytest.raises(ValueError, match="does not match"):     # a row more (a ligand token): which rows are whose
        mp.pae_rows(_pae_res([("B", [1, 2, 3])]), 7, pred=six)  # is not known
    built = _pae_res([("B", [1, 2, 3, 4])])                     # a residue built after the prediction: no row
    assert list(mp.pae_rows(built, 6, pred=six)) == [3, 4, 5, -1]
    grown = _pae_res([("A", [1, 2, 3, 4]), ("B", [0, 1, 2, 3])])    # by number too: A2, A4, B0 are not predicted
    assert list(mp.pae_rows(grown, 6, pred=gap)) == [0, -1, 2, -1, -1, 3, 4, 5]
    for bad in ([("A", [0, 3]), ("B", [0, 1, 3])], [("A", [1, 3]), ("B", [0, 1, 3])]):   # a predicted residue whose
        with pytest.raises(ValueError, match="does not match"):     # number puts it on another's row (B0 on A3's) or
            mp.pae_rows(_pae_res(bad), 6, pred=mp.prediction_rows(_ca_model(bad)))   # before its chain's: refused
    assert len(mp.pae_rows(_pae_res([]), 3)) == 0                 # no residues: no rows


def _with_others(parts):
    """A prediction file in this order: ("A", numbers) protein chains (C-alphas), ("L", n) a ligand of n heavy atoms
    (and one hydrogen: no row), ("M", "MG") a one-atom ion."""
    atoms = []
    for c, what in parts:
        if what == "MG":
            atoms.append(((0.0, 0.0, 0.0), "MG", 30.0, 1.0, "MG", "MG", c, "1", True, ""))
        elif isinstance(what, int):
            atoms += [((float(k), 1.0, 0.0), "C", 30.0, 1.0, f"C{k + 1}", "LIG", c, "1", True, "") for k in range(what)]
            atoms.append(((0.0, 2.0, 0.0), "H", 30.0, 1.0, "H1", "LIG", c, "1", True, ""))
        else:
            atoms += [((float(k), 0.0, 0.0), "C", 30.0, 1.0, "CA", "ALA", c, str(r), False, "") for k, r in enumerate(what)]
    return mv._model(atoms)


def test_pae_rows_of_a_prediction_with_ligands_and_ions(tmp_path, monkeypatch):
    """AlphaFold 3 / Boltz give each ligand / ion heavy atom a PAE row of its own, in the prediction file's order. One
    protein chain A 1-30 after a 5-atom ligand and before an ion: a 36-row matrix, A1 on row 5 - by residue number (as
    before, one chain passed) A1 took the ligand's row 0 and every residue its neighbour's. Two chains with a ligand and
    two ions between and after them: B1 on row 35 (was refused). The matrix's own row labels (AlphaFold 3's
    token_chain_ids / token_res_ids) win over the count. A file that lacks the ligand its matrix has rows for: refused
    (which rows are whose is not known), for one chain too."""
    one = [("L", 5), ("A", range(1, 31)), ("M", "MG")]
    pred = mp.prediction_rows(_with_others(one))
    a = _pae_res([("A", range(1, 31))])
    assert list(mp.pae_rows(a, 36, pred=pred)) == list(range(5, 35))     # (0.4.4: 0 .. 29, the ligand's rows first)
    assert pred["tokens"]["schemes"][0]["n_tokens"] == 36 and pred["tokens"]["schemes"][0]["tokens"]["A:1"] == 5
    two = [("A", range(1, 31)), ("L", 5), ("B", range(1, 21)), ("M", "MG"), ("N", "MG")]
    rows = mp.pae_rows(_pae_res([("A", range(1, 31)), ("B", range(1, 21))]), 57, pred=mp.prediction_rows(_with_others(two)))
    assert list(rows[:30]) == list(range(30)) and list(rows[30:]) == list(range(35, 55))
    assert list(mp.pae_rows(_pae_res([("B", range(1, 21))]), 57, pred=mp.prediction_rows(_with_others(two)))) == \
        list(range(35, 55))                                 # (a model of chain B alone)
    lacks = mp.prediction_rows(_with_others([("A", range(1, 31)), ("M", "MG")]))   # the ligand removed from the file
    with pytest.raises(ValueError, match="does not match"):
        mp.pae_rows(a, 36, pred=lacks)
    plain = mp.prediction_rows(_ca_model([("A", range(1, 26))]))    # protein only, a trimmed tail: still by number
    assert list(mp.pae_rows(_pae_res([("A", range(1, 26))]), 30, pred=plain)) == list(range(25))
    labels = ["A:%d" % k for k in range(1, 31)] + ["L:1"] * 5 + ["M:1"]   # the matrix's own order: protein first
    P = np.arange(36, dtype=np.float32)[:, None] + np.zeros((1, 36), np.float32)
    json.dump({"pae": P.tolist(), "token_chain_ids": [x.split(":")[0] for x in labels],
               "token_res_ids": [int(x.split(":")[1]) for x in labels]}, open(tmp_path / "conf.json", "w"))
    monkeypatch.setattr(mp, "residues", lambda T: dict(a, idx=np.arange(30)))
    conf = mp.confidence(None, None, [(None, str(tmp_path / "conf.json"))], pred=pred)
    assert list(conf.pae[0][0]) == list(range(30))


def _residue(c, num, name, atoms, het=False):
    return [((float(k), 3.0, 0.0), "SE" if a == "SE" else a[0], 30.0, 1.0, a, name, c, str(num), het, "")
            for k, a in enumerate(atoms)]


def test_pae_rows_of_modified_residues_by_predictor_and_collisions():
    """A modified residue of a protein chain: AlphaFold 3 and Boltz-1 give a phosphoserine (SEP) one row per heavy atom,
    Boltz-2 one row; AlphaFold 3's MSE is one row (read as MET), Boltz-1's one per atom. The matrix's size tells which
    (A3 on row 11 of 24 or row 2 of 15). A ligand numbered A1 before the protein's A1 does not take its row; labels of
    another numbering are not used; a protein chain with an UNK residue and a trimmed tail is still placed by number
    (no other molecule); a matrix whose labels or rows name none of the model's residues is refused."""
    from celeris import fragments as fg
    sep = ["N", "CA", "C", "O", "CB", "OG", "P", "O1P", "O2P", "O3P"]
    mse = ["N", "CA", "C", "O", "CB", "CG", "SE", "CE"]

    def chain_a(mod, atoms):
        out = _residue("A", 1, "ALA", ["CA"]) + _residue("A", 2, mod, atoms)
        for r in range(3, 11):
            out += _residue("A", r, "ALA", ["CA"])
        return out + _residue("L", 1, "LIG", ["C1", "C2", "C3", "C4", "C5"], True)
    a = _pae_res([("A", range(1, 11))])
    for mod, atoms, n_pae, a3 in (("SEP", sep, 24, 11), ("SEP", sep, 15, 2), ("MSE", mse, 15, 2), ("MSE", mse, 22, 9)):
        pred = mp.prediction_rows(mv._model(chain_a(mod, atoms)))
        assert mp.pae_rows(a, n_pae, pred=pred)[2] == a3, (mod, n_pae)
    lig_first = mv._model(_residue("A", 1, "GOL", ["C1", "O1", "C2"], True)
                          + [x for r in range(1, 11) for x in _residue("A", r, "ALA", ["CA"])])
    assert list(mp.pae_rows(a, 13, pred=mp.prediction_rows(lig_first))) == list(range(3, 13))
    other = ["X:%d" % k for k in range(1, 11)] + ["L:1"] * 5
    pred = mp.prediction_rows(mv._model(chain_a("ALA", ["CA"])))
    assert list(mp.pae_rows(a, 15, pred=pred, labels=other)) == list(range(10))   # (labels of chain X: the count)
    with pytest.raises(ValueError, match="none of the model's residues"):
        mp.pae_rows(_pae_res([("B", range(1, 11))]), 15, pred=pred)
    unk = mp.prediction_rows(mv._model([x for r, n in ((1, "ALA"), (2, "UNK"), (3, "GLY"))
                                        for x in _residue("A", r, n, ["CA"])]))
    assert list(mp.pae_rows(_pae_res([("A", [1, 3])]), 5, pred=unk)) == [0, 2]
    t = fg.token_rows(mv._model(chain_a("SEP", sep)))
    assert t["others"] == 1 and t["n_polymer"] == 10 and [s_["n_tokens"] for s_ in t["schemes"]] == [24, 24, 15]


def test_a_found_pae_with_rows_of_other_molecules_is_left_out_and_a_named_one_refused(monkeypatch):
    """A prediction of chains A and B whose PAE has a row more (a ligand token: which rows are whose is not known):
    found beside the model (not named by prior_pae), the prior goes on with the pLDDT and says so in one
    line; named by prior_pae it is refused."""
    six = [("A", [1, 2, 3]), ("B", [1, 2, 3])]
    res = dict(_pae_res(six), idx=np.arange(6))
    monkeypatch.setattr(mp, "residues", lambda T: res)
    prior = dict(plddt={f"{c}:{n}": 90.0 for c, nn in six for n in nn}, pae=[(None, np.full((7, 7), 5.0, np.float32))],
                 pae_index=mp.prediction_rows(_ca_model(six)), source="")
    said = []
    conf = mp.prior_confidence(None, dict(prior, pae_given=False), said.append)
    assert not conf.has_pae and np.all(conf.plddt == 90.0)
    assert len(said) == 1 and "PAE file found beside the model" in said[0] and not any(ch.isdigit() for ch in said[0])
    with pytest.raises(ValueError, match="does not match"):
        mp.prior_confidence(None, dict(prior, pae_given=True), said.append)
    with pytest.raises(ValueError, match="does not match"):     # (a prior dict without the mark: as named)
        mp.prior_confidence(None, prior, said.append)
    ok = mp.prior_confidence(None, dict(prior, pae=[(None, np.full((6, 6), 5.0, np.float32))], pae_given=False),
                             said.append)
    assert ok.has_pae and len(said) == 1


def test_a_pae_found_beside_the_prediction_upstream_is_indexed_by_that_prediction(tmp_path, monkeypatch):
    """RefineModel of a FitModel of chain B of a two-chain prediction (A 1-30, B 1-20): the PAE is found beside the
    prediction the job line started from, and its rows must come from that file (B 1 on row 30), not from the fitted
    model (which holds chain B alone: B 1 on row 0). The global stage reads the same rows."""
    from types import SimpleNamespace
    from celeris import globalfit
    full = [("A", range(1, 31)), ("B", range(1, 21))]
    mv.write_cif(str(tmp_path / "pred.cif"), _ca_model(full))
    json.dump({"pae": np.full((50, 50), 5.0).tolist()}, open(tmp_path / "pred-pae.json", "w"))
    (tmp_path / "fit").mkdir()
    mv.write_cif(str(tmp_path / "fit" / "fitted.cif"), _ca_model([("B", range(1, 21))]))
    jobs = {7: SimpleNamespace(params={"model": "pred.cif"})}
    project = SimpleNamespace(root=str(tmp_path), job=lambda k: jobs.get(int(k)) if k not in (None, "") else None)
    X = dict(path=str(tmp_path / "fit" / "fitted.cif"), plddt={f"B:{k}": 90.0 for k in range(1, 21)})
    prior = mp.job_prior(project, mr.RefineModelSettings(prior="prediction"), X, model_job=7, log=lambda *a: None)
    assert [os.path.basename(p) for _c, p in prior["pae"]] == ["pred-pae.json"]
    rows = mp.pae_rows(_pae_res([("B", range(1, 21))]), 50, pred=prior["pae_index"])
    assert list(rows) == list(range(30, 50))
    given = mp.job_prior(project, mr.RefineModelSettings(prior="prediction", prior_pae="pred-pae.json"), X, model_job=7,
                         log=lambda *a: None)                     # (prior_pae named: rows from the same prediction)
    assert prior["pae_given"] is False and given["pae_given"] is True
    assert list(mp.pae_rows(_pae_res([("B", range(1, 21))]), 50, pred=given["pae_index"])) == list(range(30, 50))
    gly = _ca_model([("A", range(1, 21))])                      # a FitModel copy of chain B renamed A: chain A's rows
    gly.resname = np.full(len(gly), "GLY")                      # (another sequence) are not its own - no PAE
    mv.write_cif(str(tmp_path / "fit" / "copy.cif"), gly)
    said = []
    renamed = mp.job_prior(project, mr.RefineModelSettings(prior="prediction"), dict(X, path=str(tmp_path / "fit" / "copy.cif")),
                           model_job=7, log=said.append)
    assert renamed["pae"] == [] and renamed["pae_index"] is None and any("not the model's" in x for x in said)
    only_b = mp.job_prior(project, mr.RefineModelSettings(prior="prediction"),     # the renamed chain not refined
                          dict(X, path=str(tmp_path / "fit" / "copy.cif"), model=_ca_model([("B", range(1, 21))])),
                          model_job=7, log=lambda *a: None)                     # (chains = B): its PAE kept
    assert only_b["pae"] and only_b["pae_index"] is not None
    json.dump({"copies": [{"copy": 1}, {"copy": 2}]}, open(tmp_path / "fit" / "transform.json", "w"))
    jobs[8] = SimpleNamespace(type="FitModel", params={"model": "pred.cif"}, out=lambda n: str(tmp_path / "fit" / n))
    copies = mp.job_prior(project, mr.RefineModelSettings(prior="prediction"), X, model_job=8, log=lambda *a: None)
    assert copies["pae"] == [] and copies["pae_index"] is None   # several copies placed: identical sequences too
    json.dump({"pae": np.full((20, 20), 5.0).tolist()}, open(tmp_path / "fit" / "own-pae.json", "w"))
    own = mp.job_prior(project, mr.RefineModelSettings(prior="prediction", model="fit/fitted.cif",
                                                       prior_pae="fit/own-pae.json"), X, model_job=7, log=lambda *a: None)
    assert list(mp.pae_rows(_pae_res([("B", range(1, 21))]), 20, pred=own["pae_index"])) == list(range(20))
    seen = {}
    monkeypatch.setattr(mp, "confidence", lambda *a, **k: seen.setdefault("args", a) and None)
    monkeypatch.setattr(mp, "domains", lambda conf, x: (np.zeros(1, int), "test"))
    globalfit.domain_labels(None, np.zeros((1, 3)), prior)
    assert seen["args"][4] is prior["pae_index"]


def test_pae_files_per_chain_that_name_no_chain_of_the_model_are_refused_and_a_bare_chain_is_said(monkeypatch):
    """prior_pae with one file per chain: a chain id that is not in the model (Z=a.json) gave every residue pair an
    unknown error, so the prior made no restraint at all and said nothing - refused now; a chain of the model without a
    file has no restraints either (with no PAE at all it has the pLDDT ones), which the log says."""
    two = [("A", list(range(1, 31))), ("B", list(range(1, 31)))]
    res = dict(_pae_res(two), idx=np.arange(60))
    monkeypatch.setattr(mp, "residues", lambda T: res)
    plddt = {f"{c}:{n}": 90.0 for c, nn in two for n in nn}
    P = np.full((30, 30), 2.0, np.float32)
    said = []
    with pytest.raises(ValueError, match="no chain Z"):
        mp.prior_confidence(None, dict(plddt=plddt, pae=[("Z", P)], pae_given=True), said.append)
    assert not said
    conf = mp.prior_confidence(None, dict(plddt=plddt, pae=[("A", P)], pae_given=True), said.append)
    assert conf.has_pae and len(said) == 1 and "chain B has no PAE file" in said[0]
    i, j = np.array([0, 30, 0]), np.array([5, 35, 35])                # within A, within B, between them
    assert np.isfinite(conf.pair_pae(i, j)).tolist() == [True, False, False]
    said.clear()
    both = mp.prior_confidence(None, dict(plddt=plddt, pae=[("A", P), ("B", P)], pae_given=True), said.append)
    assert not said and np.isfinite(both.pair_pae(i, j)).tolist() == [True, True, False]
    one = mp.prior_confidence(None, dict(plddt=plddt, pae=[("A", P), ("B", P), ("C", P)], pae_given=True), said.append)
    assert one.has_pae and len(said) == 1 and "names chain C" in said[0]        # (the model refined holds A and B only)


def test_pairs_without_a_pae_are_not_counted_as_over_the_cutoff(monkeypatch):
    """With one PAE file per chain, a pair that no matrix holds (within a chain without a file, between chains) has no
    restraint; the log line counted those pairs as "over the PAE cutoff dropped". They are counted apart now."""
    two = [("A", list(range(1, 31))), ("B", list(range(1, 31)))]
    res = dict(_pae_res(two), idx=np.arange(60))
    monkeypatch.setattr(mp, "residues", lambda T: res)
    plddt = {f"{c}:{n}": 90.0 for c, nn in two for n in nn}
    conf = mp.prior_confidence(None, dict(plddt=plddt, pae=[("A", np.full((30, 30), 2.0, np.float32))], pae_given=True),
                               lambda *a: None)
    x = np.zeros((60, 3))
    x[:30, 0] = x[30:, 0] = np.arange(30) * 3.8      # two parallel strands 6 A apart
    x[30:, 1] = 6.0
    r = mp.restraints(None, x, conf)
    assert r["pairs"] > 0 and r["dropped_pae"] == 0 and r["no_pae"] > 0
