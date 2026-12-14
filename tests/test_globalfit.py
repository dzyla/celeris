# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel `global_fit` (globalfit.py): domains pulled into the map by entropic optimal transport (CPU:
CELERIS_DEVICE=cpu).

Sinkhorn on point clouds (a shifted cloud's barycentres follow the shift; balanced marginals hold; unbalanced ones let
an outlier go), rigid steps with links (one body recovers a known turn; a link makes two bodies move together), the
synthetic two-domain model of tests/test_modelprior.py with the second domain turned 30 degrees about the hinge: the
stage brings it back from every start, a model already in its density is left as it was, the stage's refined model is
compared with the one refined from the model as given (the better fit kept), and RefineModel jobs made before the setting run
without it.

    CELERIS_DEVICE=cpu pytest -q tests/test_globalfit.py
"""
import numpy as np
import pytest
import torch

from celeris import globalfit as gf
from celeris import modelrefine as mr
from celeris import modelval as mv

from test_modelprior import APIX, N, RES, _ca, _confidence_inputs, _prediction, _rmsd, _two_domains, rotation


def test_sinkhorn_follows_a_shift():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, 3, generator=g) * 6
    y = x + torch.tensor([2.0, -1.0, 0.5])
    a = torch.full((300,), 1 / 300)
    ot = gf.sinkhorn(x, a, y, a, blur_a=1.0, reach_a=None, iters=200)
    d = ot["target"] - gf.self_barycentre(x, a, 1.0, iters=100)
    assert torch.allclose(d.mean(0), torch.tensor([2.0, -1.0, 0.5]), atol=0.15)
    assert float((ot["mass"] - 1).abs().max()) < 0.05          # balanced: each point sends all its mass
    # unbalanced: a point 40 A from all of the other cloud keeps most of its mass
    x2 = torch.cat([x, torch.tensor([[60.0, 0, 0]])])
    a2 = torch.full((301,), 1 / 301)
    ot2 = gf.sinkhorn(x2, a2, y, torch.full((300,), 1 / 300), blur_a=1.0, reach_a=5.0, iters=200)
    assert float(ot2["mass"][-1]) < 0.2 and float(ot2["mass"][:-1].mean()) > 0.5


def test_rigid_step_recovers_a_turn_and_links_hold():
    g = np.random.default_rng(1)
    P = torch.as_tensor(g.normal(size=(200, 3)) * 8, dtype=torch.float32)
    R0 = torch.as_tensor(rotation([0, 0, 1], 20), dtype=torch.float32)
    D = P @ R0.T + torch.tensor([1.0, 2.0, 3.0])
    lab = torch.zeros(200, dtype=torch.long)
    R, T = gf.rigid_step(P, D, torch.ones(200), lab, 1, torch.zeros((0, 2), dtype=torch.long))
    assert torch.allclose(P @ R[0].T + T[0], D, atol=1e-2)
    # two bodies, only the second has a target away from where it is; a strong link drags the first along
    lab2 = torch.as_tensor(np.r_[np.zeros(100, int), np.ones(100, int)])
    D2 = P.clone()
    D2[100:] += torch.tensor([5.0, 0, 0])
    links = torch.tensor([[99, 100]])
    _R, T0 = gf.rigid_step(P, D2, torch.ones(200), lab2, 2, torch.zeros((0, 2), dtype=torch.long))
    _R, T1 = gf.rigid_step(P, D2, torch.ones(200), lab2, 2, links, link_w=500.0)
    assert float(T0[0].norm()) < 0.05 and float(T1[0].norm()) > 0.5


def _stage(model, v, starts=3):
    from celeris import restraints as rs
    T = rs.build(model, log=lambda *a: None)
    e = mr.Energy(T, torch.device("cpu"))
    x = torch.as_tensor(T.x0)
    plddt, pae = _confidence_inputs(model)
    lab, _m = gf.domain_labels(T, T.x0, dict(plddt=plddt, pae=[(None, pae)]))
    said = []
    x2, rec = gf.global_stage(e, x, v, APIX, (0, 0, 0), RES, lab, starts=starts, log=said.append)
    out = mv.subset(T.model, np.arange(T.n))
    out.xyz = x2.detach().numpy().astype(np.float64)
    return out, rec, said


def _map(truth):
    from celeris.modelfit import lowpass
    v = lowpass(mv.model_map(truth, N, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    g = np.random.default_rng(7)
    return v + 0.5 * float(np.std(v)) * g.normal(size=v.shape).astype(np.float32)


def test_domain_comes_back_and_fitted_model_stays():
    truth, dom2, thin, ev = _two_domains()
    start = _prediction(truth, dom2, thin, ev, 30.0)
    v = _map(truth)
    nt, ct = _ca(truth)
    d2 = nt > 100
    n0, c0 = _ca(start)
    before = _rmsd(c0[d2], ct[d2])
    moved, rec, said = _stage(start, v)
    n1, c1 = _ca(moved)
    after = _rmsd(c1[d2], ct[d2])
    print("\n[global] domain 2 C-alpha rmsd", round(before, 2), "->", round(after, 2), rec["runs"])
    assert before > 5.0
    assert rec["kept"] and rec["domains"] == 2
    assert after < 2.0, (before, after)
    assert _rmsd(c1[~d2], ct[~d2]) < 1.5
    assert any("[global]" in s for s in said)
    # the truth itself: nothing to gain, left as it was
    same, rec2, _ = _stage(truth, v, starts=2)
    assert not rec2["kept"] and np.allclose(same.xyz, mr.input_model(truth).xyz[: len(same.xyz)], atol=1e-3) or \
        _rmsd(_ca(same)[1], ct) < 0.3


def test_refine_model_global_fit_and_settings():
    truth, dom2, thin, ev = _two_domains()
    start = _prediction(truth, dom2, thin, ev, 30.0)
    v = _map(truth)
    from celeris import modelprior as mp
    from celeris import restraints as rs
    T = rs.build(mr.input_model(start), log=lambda *a: None)
    labels = (mp.residues(T)["num"].astype(int) > 100).astype(int)
    r = mr.refine_model(start, v, APIX, RES, levels=[RES], rotamers=False, adp=False, iters=20, trial_iters=10,
                        weight_grid=(10.0,), global_fit=dict(mode="on", starts=2, labels=labels), device=torch.device("cpu"),
                        log=lambda *a: None)
    g = r["summary"]["global_fit"]
    assert g["kept"] and len(g["runs"]) == 2 and g["domain_method"] == "given"
    nt, ct = _ca(truth)
    n1, c1 = _ca(r["model"])
    assert _rmsd(c1[nt > 100], ct[nt > 100]) < 2.0
    assert g["chosen"] == "global_fit" and g["used"] and g["paths"]["global_fit"] > g["paths"]["as_given"]
    # with the morph too: both paths refined, the better fit kept
    r2 = mr.refine_model(start, v, APIX, RES, levels=[RES], rotamers=False, adp=False, iters=20, trial_iters=10,
                         weight_grid=(10.0,), morph="on", global_fit=dict(mode="on", starts=2, labels=labels),
                         device=torch.device("cpu"), log=lambda *a: None)
    g2 = r2["summary"]["global_fit"]
    assert set(g2["paths"]) == {"global_fit", "as_given"} and g2["chosen"] in ("global_fit", "as_given")
    assert _rmsd(_ca(r2["model"])[1][nt > 100], ct[nt > 100]) < 2.0
    # settings: off by default, older jobs off, unknown values refused
    assert mr.RefineModelSettings().global_fit == "off"
    assert mr.RefineModelSettings.migrate(dict(model="m.pdb"), 5)["global_fit"] == "off"
    assert gf.mode_of("on") == "on" and gf.mode_of(mr.RefineModelSettings()) == "off"
    with pytest.raises(ValueError):
        gf.mode_of("sometimes")
