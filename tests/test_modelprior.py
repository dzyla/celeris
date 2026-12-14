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
