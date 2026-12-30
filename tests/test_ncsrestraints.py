# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""NCS restraints and strict symmetry in model refinement (ncsrestraints.py, refine_model's `ncs`), on copies of a real
fragment, on the CPU in seconds:

    - the settings' parsing and refusals;
    - NCSTerm: zero for rigid copies wherever they sit (the operators are refitted), growing and bounded for a copy that
      differs, a gradient that pulls the odd atom to the mean;
    - the helical symmetry: copies made by a screw about an axis that is off the map's centre and tilted are tied by the
      stated rise and twist (the axis placed by the copies), a twist of the other sign ties none, strictly identical after
      SymmetryTie.expand with a gradient to the reference copy;
    - refine_model: off is the refinement as before (no "ncs" term, no summary key), NCS on pulls a displaced copy to the
      others, strict symmetry writes copies identical by construction.

    pytest -q tests/test_ncsrestraints.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import modelncs as mn
from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import ncsrestraints as nr

DATA = os.path.join(os.path.dirname(__file__), "data")
CPU = torch.device("cpu")
RISE, TWIST = 4.8, -1.2
PACKED_RISE = 30.0      # a rise at which copies of the folded fragment touch without overlapping (refinement tests)
SAY = lambda *a, **k: None    # noqa: E731


def frag():
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    return mv.subset(m, np.flatnonzero(~np.isin(m.element.astype(str), ("H", "D"))))


def cat(parts):
    return mv.Model(*[np.concatenate([getattr(p, f) for p in parts]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het", "altloc")])


def turned(m, name, R, t):
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = np.asarray(m.xyz, float) @ R.T + t
    y.chain = np.full(len(y), name).astype(str)
    return y


def fibril(n=4, point=(10.0, -7.0, 0.0), axis=(0.0, 0.1, 1.0), rise=RISE, twist=TWIST):
    """n copies of the fragment, copy k the screw k about the line through `point` along `axis`."""
    m = frag()
    c = np.asarray(m.xyz, float).mean(0)
    m.xyz = np.asarray(m.xyz, float) - c + np.array([25.0, 0.0, 0.0])     # 25 A from the axis
    p, ax = np.asarray(point, float), np.asarray(axis, float)
    ax = ax / np.linalg.norm(ax)
    ops = nr.screw_operators_about(p, ax, 1, rise, twist, n)
    keep = [ops[0]] + [o for o in ops[1:] if np.dot(o[1] - p + (o[0] @ p), ax) >= -1e-9 or True][: n - 1]
    parts = [turned(m, "ABCDEFGH"[k], R, t) for k, (R, t) in enumerate(keep[:n])]
    return cat(parts), ax


def test_parse_and_refusals():
    assert nr.parse_groups("A,B; C:10-20,D:10-20") == [[("A", None, None), ("B", None, None)], [("C", 10, 20), ("D", 10, 20)]]
    assert nr.parse_groups("") == []
    for bad in ("A", "A,A", "A:x-3,B", "A:9-3,B"):
        with pytest.raises(ValueError):
            nr.parse_groups(bad)
    with pytest.raises(ValueError, match="two groups"):
        nr.parse_groups("A,B;B,C")
    ok = dict(ncs="off", groups="", sigma=0.2, cutoff=1.0, symmetry="off", rise=0.0, twist=0.0, tol=3.0)
    nr.check_settings(**ok)
    for kw in (dict(ncs="maybe"), dict(ncs="stated"), dict(sigma=0), dict(symmetry="C0"), dict(symmetry="C3", rise=4.8),
               dict(symmetry="off", rise=4.8, twist=1.0), dict(symmetry="C1"), dict(symmetry="map", rise=4.8)):
        with pytest.raises(ValueError):
            nr.check_settings(**dict(ok, **kw))
    nr.check_settings(**dict(ok, symmetry="C1", rise=4.8, twist=-1.2))
    nr.check_settings(**dict(ok, symmetry="D2"))
    nr.check_settings(**dict(ok, symmetry="map"))
    nr.check_settings(**dict(ok, ncs="stated", groups="A,B"))


def test_groups_found_and_stated():
    model, _ax = fibril(3)
    x = np.asarray(model.xyz, float)
    g = nr.find_groups(model, x, "auto", "")["groups"]
    assert len(g) == 1 and sorted(g[0]["chains"]) == ["A", "B", "C"] and g[0]["idx"].shape[0] == 3
    assert (g[0]["idx"] >= 0).all()
    s = nr.find_groups(model, x, "stated", "A,B")["groups"]
    assert len(s) == 1 and s[0]["chains"] == ["A", "B"] and s[0]["stated"]
    r = nr.find_groups(model, x, "stated", "A:70-90,C:70-90")["groups"][0]
    assert r["idx"].shape[0] == 2 and 0 < r["idx"].shape[1] < g[0]["idx"].shape[1]
    with pytest.raises(ValueError, match="not in the model"):
        nr.find_groups(model, x, "stated", "A,Z")


def test_copies_of_a_nucleic_acid_chain_are_found():
    """Two rigid copies of an RNA chain are one group (their P atoms stand for the C-alphas): consecutive P atoms are
    5.5 - 7.5 A apart, and the C-alphas' 4.5 A rule for "consecutive" left no run of residues to compare, so identical
    copies were reported as "same sequence, other structure" and never restrained or tied."""
    d = mv.read_model(os.path.join(DATA, "frag_rna.pdb"))
    d = mv.subset(d, np.flatnonzero(~np.isin(d.element.astype(str), ("H", "D"))))
    R = nr._rodrigues(np.array([0.0, 0.0, 1.0]), 120.0)
    model = cat([turned(d, "A", np.eye(3), np.zeros(3)), turned(d, "B", R, np.array([30.0, 0.0, 0.0]))])
    x = np.asarray(model.xyz, float)
    found = nr.find_groups(model, x, "auto", "")
    assert len(found["groups"]) == 1 and found["groups"][0]["chains"] == ["A", "B"], found["notes"]
    g = found["groups"][0]
    assert (g["ca"] >= 0).sum() >= 6 and g["idx"].shape[1] > 100
    term = nr.NCSTerm([g], CPU)
    assert float(term.energy(torch.as_tensor(x, dtype=torch.float32))) < 1e-3
    # (a protein chain keeps its rule: a chain break is not a run)
    assert mn._step(dict(name=["ALA", "GLY", "SER"])) == mn.NEXT_CA and mn._step(dict(name=["A", "U", "G"])) == mn.NEXT_P


def test_ncs_term_refits_operators_and_is_bounded():
    model, _ax = fibril(3)
    x = torch.as_tensor(np.asarray(model.xyz, np.float32))
    groups = nr.find_groups(model, np.asarray(model.xyz, float), "auto", "")["groups"]
    term = nr.NCSTerm(groups, CPU, sigma=0.2, cutoff=1.0)
    assert float(term.energy(x)) < 1e-3                           # rigid copies, wherever they sit
    ch = model.chain.astype(str)
    y = x.clone()
    R = torch.as_tensor(nr._rodrigues(np.array([0.3, 0.2, 0.9]) / np.linalg.norm([0.3, 0.2, 0.9]), 25.0), dtype=torch.float32)
    y[ch == "C"] = y[ch == "C"] @ R.T + torch.tensor([3.0, -2.0, 5.0])
    assert float(term.energy(y)) < 1e-2                           # (a copy moved rigidly: the operator is refitted)
    z = x.clone()
    k = int(np.flatnonzero(ch == "B")[40])
    energies = []
    for d in (0.1, 0.3, 1.0, 3.0, 9.0):
        z[k, 0] = x[k, 0] + d
        energies.append(float(term.energy(z)))
    assert energies[0] < energies[1] < energies[2] and energies[-1] >= energies[-2]        # grows, then bounded
    assert energies[-1] <= 3 * (term.alpha ** 2) * 1.1
    w = x.clone()
    w[k, 0] += 0.4
    w.requires_grad_(True)
    term.energy(w).backward()
    g = w.grad[k]
    assert float(g[0]) > 0 and float(w.grad.abs().sum()) > 0       # pulls the displaced atom back toward the others
    sp = term.spread(z)
    assert sp[0]["atoms"] > 100 and sp[0]["rms_a"] < 5.0


def test_helical_ties_axis_off_centre_and_sign():
    model, ax = fibril(4)
    x = np.asarray(model.xyz, float)
    centre = np.array([40.0, 40.0, 40.0])
    st = nr.setup(model, x, dict(mode="off", symmetry="C1", rise_a=RISE, twist_deg=TWIST, tol_a=3.0), centre, CPU, log=SAY)
    rec = st["record"]["symmetry"]
    assert len(rec["tied_chains"]) == 3 and rec["axis"] is not None, rec           # the axis is not the map's: placed by the copies
    assert rec["axis"]["tilt_deg"] == pytest.approx(np.degrees(np.arctan(0.1)), abs=0.2)
    assert max(c["rms_a"] for g in rec["groups"] for c in g["copies"]) < 0.05
    # the other twist sign: nothing tied, named
    bad = nr.setup(model, x, dict(mode="off", symmetry="C1", rise_a=RISE, twist_deg=-TWIST * 20, tol_a=3.0), centre, CPU, log=SAY)
    assert not bad["record"]["symmetry"]["tied_chains"] and bad["tie"].ties == [] and bad["record"]["notes"]
    # identical by construction; the gradient reaches the reference copy only
    tie = st["tie"]
    X = torch.as_tensor(x.astype(np.float32))
    ref = st["groups"][0]["chains"][0]
    free = ~torch.as_tensor(np.isin(model.chain.astype(str), list(rec["tied_chains"])))
    Y = tie.expand(X.clone().requires_grad_(True))
    assert torch.allclose(Y.detach(), X, atol=2e-3)                 # (already symmetric: expand reproduces it)
    X2 = X.clone()
    X2[~free] += torch.randn(int((~free).sum()), 3)
    X2.requires_grad_(True)
    Y2 = tie.expand(X2)
    Y2.sum().backward()
    assert float(X2.grad[~free].abs().sum()) == 0.0 and float(X2.grad[free].abs().sum()) > 0
    g = st["groups"][0]
    for k in range(1, len(g["chains"])):
        m = (g["idx"][0] >= 0) & (g["idx"][k] >= 0)
        a, b = Y2.detach().numpy()[g["idx"][0][m]], Y2.detach().numpy()[g["idx"][k][m]]
        assert np.linalg.svd(np.cov((a - a.mean(0)).T, (b - b.mean(0)).T))[1][0] > 0   # (exists)
        R, t, rms = mn.kabsch(a, b)
        assert rms < 1e-3, (g["chains"][k], rms)                    # a rigid image of the reference, exactly
    assert ref == g["chains"][0] and ref not in rec["tied_chains"]


def test_point_group_ties_about_the_map_centre():
    m = frag()
    c = np.asarray(m.xyz, float).mean(0)
    m.xyz = np.asarray(m.xyz, float) - c + np.array([20.0, 0.0, 0.0])
    centre = np.array([0.0, 0.0, 0.0])
    from celeris.modelstretch import symmetry_operators
    parts = [turned(m, "ABC"[k], S, centre - S @ centre + t) for k, (S, t) in enumerate(symmetry_operators("C3"))]
    model = cat(parts)
    st = nr.setup(model, np.asarray(model.xyz, float), dict(mode="off", symmetry="C3", tol_a=3.0), centre, CPU, log=SAY)
    assert len(st["record"]["symmetry"]["tied_chains"]) == 2


def test_off_changes_nothing_and_on_reports():
    # copies stacked as packed subunits: at the 4.8 A rise the folded fragment's copies interpenetrate (708 heavy-atom
    # pairs < 2.5 A, the closest 0.2 A), which the contact term pushes apart; at 30 A the closest heavy atoms of two
    # copies are 3.2 A apart (in contact, no overlap)
    truth, _ = fibril(3, rise=PACKED_RISE)
    from celeris.modelfit import lowpass
    n, apix, res = 128, 1.0, 3.0
    truth.xyz = np.asarray(truth.xyz, float) - np.asarray(truth.xyz, float).mean(0) + 64.0
    v = lowpass(mv.model_map(truth, n, apix, (0, 0, 0)), apix, res).cpu().numpy()
    start = mv.subset(truth, np.arange(len(truth)))
    rng = np.random.default_rng(3)
    ch = truth.chain.astype(str)
    xs = np.asarray(truth.xyz, float).copy()
    xs[ch == "B"] += np.array([0.9, -0.7, 0.5]) + 0.25 * rng.normal(size=(int((ch == "B").sum()), 3))
    start.xyz = xs
    kw = dict(levels=[res], rotamers=False, adp=False, iters=25, trial_iters=10, weight_grid=(10.0,), device=CPU, log=SAY)
    a = mr.refine_model(start, v, apix, res, **kw)
    b = mr.refine_model(start, v, apix, res, ncs=dict(mode="off", symmetry="off"), **kw)
    assert np.array_equal(a["model"].xyz, b["model"].xyz) and "ncs" not in a["summary"] and "ncs" not in b["summary"]
    c = mr.refine_model(start, v, apix, res, ncs=dict(mode="auto", sigma_a=0.2, cutoff_a=1.0), **kw)
    rec = c["summary"]["ncs"]
    assert rec["groups"] and rec["ladder_final"] is not None
    # the copies end closer to each other with the restraints than without (the same start, the same map)
    spread = lambda r_: nr.NCSTerm(nr.find_groups(truth, np.asarray(truth.xyz, float), "auto", "")["groups"], CPU).spread(   # noqa: E731
        torch.as_tensor(np.asarray(r_["model"].xyz, np.float32)))[0]["rms_a"]
    assert spread(c) < spread(a)
    e = mr.Energy(c["topology"], CPU)
    assert "ncs" not in e.terms(torch.as_tensor(c["topology"].x0))


def test_job_settings_default_off():
    s = mr.RefineModelSettings()
    assert (s.ncs, s.ncs_groups, s.symmetry, s.helical_rise_a, s.helical_twist_deg) == ("off", "", "off", 0.0, 0.0)
    assert mr.ncs_options(s, {}) is None
    s2 = mr.RefineModelSettings(symmetry="map")
    with pytest.raises(ValueError, match="map's job"):
        mr.ncs_options(s2, dict(sym=None, helical=None))
    o = mr.ncs_options(s2, dict(sym="C2", helical=(4.8, 0.8)), mirrored=True)
    assert o["symmetry"] == "C2" and o["rise_a"] == 4.8 and o["twist_deg"] == -0.8


def test_reference_copy_is_the_one_in_density():
    truth, _ = fibril(3)
    from celeris.modelfit import lowpass
    truth.xyz = np.asarray(truth.xyz, float) - np.asarray(truth.xyz, float).mean(0) + 64.0
    v = lowpass(mv.model_map(truth, 128, 1.0, (0, 0, 0)), 1.0, 3.0).cpu().numpy()
    start = mv.subset(truth, np.arange(len(truth)))
    ch = truth.chain.astype(str)
    xs = np.asarray(truth.xyz, float).copy()
    xs[ch == "B"] += np.array([0.0, 0.0, 4.8])                         # one chain a layer off
    start.xyz = xs
    g = nr.find_groups(start, xs, "auto", "")["groups"][0]
    assert g["chains"][nr.reference_copy(g, xs, (v, 1.0, np.zeros(3)))] != "B"


def test_job_with_copies_and_symmetry_and_refusals(tmp_path):
    from test_modelrefine import SILENT as quiet
    from test_modelrefine import _map_job, perturbed, synth
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m, _ax = fibril(3, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = np.asarray(m.xyz, float) - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.4))
    # copies about the box's own centre are not the fibril's axis (the box is cut around the model): the symmetry's axis is
    # placed by the copies, and the result still has the copies identical
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, ncs="auto", symmetry="C1",
                                                          helical_rise_a=RISE, helical_twist_deg=TWIST))
    s = jobs.registry()["RefineModel"].run(p, j, log=quiet)
    rec = s["ncs"]
    assert rec["groups"] and rec["symmetry"]["tied_chains"] and rec["spread_final"][0]["rms_a"] < 0.01
    out = mv.read_model(j.find("fitted.pdb"))
    ch = out.chain.astype(str)
    a, b = np.asarray(out.xyz)[ch == "A"], np.asarray(out.xyz)[ch == "B"]
    assert mn.kabsch(a, b)[2] < 0.01                                     # copies identical up to a rigid motion
    for bad in (dict(ncs="stated"), dict(ncs="sometimes"), dict(symmetry="C7x"), dict(symmetry="C3", helical_rise_a=4.8),
                dict(ncs_sigma_a=0.0), dict(helical_rise_a=4.8)):
        with pytest.raises(ValueError):
            jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", **bad))


def test_symmetry_fit_finds_the_models_own_screw_and_refuses_a_broken_one():
    model, ax = fibril(5, rise=RISE + 0.12, twist=TWIST + 0.3)         # the model's copies follow a screw that is not the stated one
    x = np.asarray(model.xyz, float)
    centre = np.array([40.0, 40.0, 40.0])
    ncs = dict(mode="off", symmetry="C1", rise_a=RISE, twist_deg=TWIST, tol_a=3.0)
    st = nr.setup(model, x, dict(ncs, fit=True), centre, CPU, log=SAY)
    fit = st["record"]["symmetry"]["fit"]
    assert fit["rise_a"] == pytest.approx(RISE + 0.12, abs=0.01) and fit["twist_deg"] == pytest.approx(TWIST + 0.3, abs=0.02), fit
    assert fit["delta_rise_a"] == pytest.approx(0.12, abs=0.01) and fit["differs"]
    assert fit["rms_fitted_a"] < 0.05 < fit["rms_stated_a"] and len(st["record"]["symmetry"]["tied_chains"]) == 4
    assert any("stated values do not match" in n for n in st["record"]["notes"])
    assert st["record"]["symmetry"]["rise_a"] == RISE                    # (the stated values are never replaced in the record)
    # off: the stated values tie as before and no fit is run
    off = nr.setup(model, x, ncs, centre, CPU, log=SAY)
    assert off["record"]["symmetry"]["fit"] is None
    # copies that follow no one screw: refused, no tie
    rng = np.random.default_rng(3)
    mess = model
    xm = x + rng.normal(0, 4.0, x.shape)
    mess.xyz = xm
    with pytest.raises(ValueError, match="symmetry_fit"):
        nr.setup(mess, xm, dict(ncs, fit=True), centre, CPU, log=SAY)
    # a stated value too far from what the copies say: refused with both numbers
    with pytest.raises(ValueError, match="too far from the stated"):
        nr.setup(model, x, dict(ncs, rise_a=RISE * 1.3, tol_a=6.0, fit=True), centre, CPU, log=SAY)


def test_symmetry_fit_point_group_and_settings():
    m = frag()
    c = np.asarray(m.xyz, float).mean(0)
    m.xyz = np.asarray(m.xyz, float) - c + np.array([20.0, 0.0, 0.0])
    centre = np.array([0.0, 0.0, 0.0])
    from celeris.modelstretch import symmetry_operators
    ops = symmetry_operators("C3")
    parts = [turned(m, "ABC"[k], S, centre - S @ centre + t) for k, (S, t) in enumerate(ops)]
    model = cat(parts)
    # the copies sit in a frame turned 2 deg and shifted 1.5 A from the stated one
    from scipy.spatial.transform import Rotation
    Rf = Rotation.from_rotvec([0.02, -0.015, 0.0]).as_matrix()
    x = np.asarray(model.xyz, float) @ Rf.T + np.array([1.5, 0.0, 0.5])
    off = nr.setup(model, x, dict(mode="off", symmetry="C3", tol_a=6.0), centre, CPU, log=SAY)
    assert off["record"]["symmetry"]["fit"] is None
    st = nr.setup(model, x, dict(mode="off", symmetry="C3", tol_a=6.0, fit=True), centre, CPU, log=SAY)
    fit = st["record"]["symmetry"]["fit"]
    assert fit["rms_fitted_a"] < 0.05 and len(st["record"]["symmetry"]["tied_chains"]) == 2
    assert fit["rms_fitted_a"] < fit["rms_stated_a"], fit
    with pytest.raises(ValueError, match="symmetry_fit needs symmetry"):
        nr.check_settings("off", "", 0.2, 1.0, "off", 0, 0, 6.0, "RefineModel", True)
    assert mr.RefineModelSettings().symmetry_fit is False
    assert mr.ncs_options(mr.RefineModelSettings(symmetry="C3", symmetry_fit=True), None, False)["fit"] is True


def test_symmetry_fit_keeps_the_stated_values_when_the_difference_is_noise():
    model, ax = fibril(5, rise=RISE + 0.04, twist=TWIST + 0.1)
    x = np.asarray(model.xyz, float)
    centre = np.array([40.0, 40.0, 40.0])
    st = nr.setup(model, x, dict(mode="off", symmetry="C1", rise_a=RISE, twist_deg=TWIST, tol_a=3.0, fit=True), centre, CPU, log=SAY)
    fit = st["record"]["symmetry"]["fit"]
    assert not fit["screw_adopted"] and fit["rise_a"] == RISE and fit["twist_deg"] == TWIST and not fit["differs"]


def test_tied_copies_share_one_b_and_the_job_passes_ncs_and_adp_atom(tmp_path, monkeypatch):
    # share: a reference atom and its tied copies take their mean B
    model, ax = fibril(3, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    x = np.asarray(model.xyz, float)
    st = nr.setup(model, x, dict(mode="off", symmetry="C1", rise_a=RISE, twist_deg=TWIST, tol_a=3.0), np.zeros(3), CPU, log=SAY)
    B = np.random.default_rng(1).uniform(20, 60, len(model))
    S = st["tie"].share(B)
    g = st["groups"][0]
    for k in range(1, len(g["chains"])):
        m = (g["idx"][0] >= 0) & (g["idx"][k] >= 0)
        assert np.allclose(S[g["idx"][k][m]], S[g["idx"][0][m]])
    assert nr.b_spread(st["groups"], S)[0]["mean_abs_diff_a2"] == 0.0 < nr.b_spread(st["groups"], B)[0]["mean_abs_diff_a2"]
    # the job hands refine_model both
    from test_modelrefine import SILENT as quiet
    from test_modelrefine import _map_job, perturbed, synth
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    v, o = synth(model)
    y = mv.subset(model, np.arange(len(model)))
    y.xyz = x - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.4))
    seen = {}
    real = mr.refine_model

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)
    monkeypatch.setattr(mr, "refine_model", spy)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=True, build_side_chains=False, ncs="auto", symmetry="C1",
                                                          helical_rise_a=RISE, helical_twist_deg=TWIST))
    s = jobs.registry()["RefineModel"].run(p, j, log=quiet)
    assert seen["adp_atom"] == 30.0 and seen["ncs"]["symmetry"] == "C1" and seen["ncs"]["mode"] == "auto"
    bc = s["ncs"].get("b_copies")
    assert bc and bc["shared"][0]["mean_abs_diff_a2"] == 0.0, s["ncs"]


def test_tied_copies_share_one_b_at_the_jobs_defaults_when_no_side_chain_is_built(tmp_path):
    """build_side_chains is on by default and gives the B after its stage: with a complete model (nothing to build) the
    tied copies are still the reference's images, so they share one B and the summary says so."""
    from test_modelrefine import SILENT as quiet
    from test_modelrefine import _map_job, perturbed, synth
    from celeris import jobs
    from celeris.project import Project
    model, _ax = fibril(3, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    p = Project(str(tmp_path / "prj"))
    v, o = synth(model)
    y = mv.subset(model, np.arange(len(model)))
    y.xyz = np.asarray(model.xyz, float) - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.4))
    lines = []
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=True, symmetry="C1",
                                                          helical_rise_a=RISE, helical_twist_deg=TWIST))
    assert mr.RefineModelSettings().build_side_chains is True
    s = jobs.registry()["RefineModel"].run(p, j, log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    assert s.get("side_chains", {}).get("built", 0) == 0
    bc = s["ncs"].get("b_copies")
    assert bc and bc["shared"][0]["mean_abs_diff_a2"] == 0.0 and bc["fitted"][0]["mean_abs_diff_a2"] > 0.0, s["ncs"]
    out = mv.read_model(j.find("fitted.cif"))
    ch = out.chain.astype(str)
    tied = s["ncs"]["symmetry"]["tied_chains"]
    ref = s["ncs"]["symmetry"]["groups"][0]["reference"]
    assert tied and all(np.allclose(np.asarray(out.b)[ch == c], np.asarray(out.b)[ch == ref], atol=0.02) for c in tied)
    assert not any("side chains were built after" in ln for ln in lines)
    bs = s["b_spread"]              # the summary's B numbers are of the B written (shared), not of the fit before sharing
    assert abs(bs["b_min"] - float(np.min(out.b))) < 0.06 and abs(bs["b_max_used"] - float(np.max(out.b))) < 0.06, bs


def test_symmetrize_start_takes_the_models_float64_coordinates():
    model, _ax = fibril(3, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    x = np.asarray(model.xyz, np.float64)
    st = nr.setup(model, x, dict(mode="off", symmetry="C1", rise_a=RISE, twist_deg=TWIST, tol_a=3.0), np.zeros(3), CPU, log=SAY)
    y = nr.symmetrize_start(x + np.random.default_rng(0).normal(0, 0.3, x.shape), st["tie"])
    assert y.shape == x.shape and y.dtype == np.float64
    assert nr.NCSTerm(st["groups"], CPU).spread(torch.as_tensor(y, dtype=torch.float32))[0]["rms_a"] < 0.01


def test_symmetry_map_is_a_value_the_job_takes_and_reads_the_map_jobs_screw(tmp_path):
    """`symmetry` map (the map job's symmetry and helical screw) passes the settings' check in any letter case - the
    point-group check of the shared symmetry settings refused it - and the job ties the copies with the map job's rise
    and twist."""
    from test_modelrefine import APIX, RES
    from test_modelrefine import SILENT as quiet
    from test_modelrefine import perturbed, synth
    from celeris import abinitio as ab
    from celeris import jobs, jobspec
    from celeris.project import Project
    assert jobspec.coerce(mr.RefineModelSettings, dict(symmetry="Map"))["symmetry"] == "map"
    assert jobspec.coerce(mr.RefineModelSettings, dict(symmetry="c3"))["symmetry"] == "C3"
    with pytest.raises(ValueError):
        jobspec.coerce(mr.RefineModelSettings, dict(symmetry="maps"))
    model, _ax = fibril(3, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    p = Project(str(tmp_path / "prj"))
    v, o = synth(model)
    y = mv.subset(model, np.arange(len(model)))
    y.xyz = np.asarray(model.xyz, float) - o
    rj = p.new_job("Refine3D", dict(sym="C1", helical_rise_a=RISE, helical_twist_deg=TWIST), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.4))
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, symmetry="map"))
    s = jobs.registry()["RefineModel"].run(p, j, log=quiet)
    sym = s["ncs"]["symmetry"]
    assert sym["symmetry"] == "C1" and sym["rise_a"] == RISE and sym["twist_deg"] == TWIST and len(sym["tied_chains"]) == 2


def test_symmetry_map_takes_a_helical_maps_point_group_about_its_axis(tmp_path):
    """A helical refinement keeps `sym` C1 and states the point group about its axis as helical_sym (the summary's
    helical.sym). `symmetry` map read C1 with the screw, so the C2 / C3 mates of a fibril's protofilaments had no operator
    and stayed untied ("no stated operator reproduces it")."""
    from test_modelrefine import APIX, RES
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project
    s = mr.RefineModelSettings(symmetry="map")
    o = mr.ncs_options(s, dict(sym="C1", helical=(RISE, TWIST), helical_sym="C2"))
    assert (o["symmetry"], o["rise_a"], o["twist_deg"]) == ("C2", RISE, TWIST)
    assert mr.ncs_options(s, dict(sym="C1", helical=(RISE, TWIST), helical_sym=None))["symmetry"] == "C1"
    assert mr.ncs_options(s, dict(sym="D3", helical=None, helical_sym=None))["symmetry"] == "D3"
    # the map job's record reaches it: two protofilaments related by C2, three layers each
    model, _ax = fibril(3, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    C2 = nr._rodrigues(np.array([0.0, 0.0, 1.0]), 180.0)
    both = cat([model] + [turned(mv.subset(model, np.flatnonzero(model.chain.astype(str) == c)), d, C2, np.zeros(3))
                          for c, d in zip("ABC", "DEF")])
    p = Project(str(tmp_path / "prj"))
    n = 64
    rj = p.new_job("Refine3D", dict(sym="C1", helical_rise_a=RISE, helical_twist_deg=TWIST, helical_sym="C2"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.zeros(n, n, n), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=n, apix=APIX,
                                      helical=dict(sym="C2", rise_a=RISE, twist_deg=TWIST)))
    mv.write_cif(p.abs("start.cif"), both)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", symmetry="map"))
    X = mr._maps_only(p, j, jobs.settings_of(j, mr.RefineModelSettings))
    assert X["tg"]["helical"] == (RISE, TWIST) and X["tg"]["helical_sym"] == "C2"
    opts = mr.ncs_options(s, X["tg"])
    assert opts["symmetry"] == "C2"
    x = np.asarray(both.xyz, float)
    st = nr.setup(both, x, dict(opts, tol_a=3.0), np.zeros(3), CPU, log=SAY)
    assert len(st["record"]["symmetry"]["tied_chains"]) == 5                      # every copy but the reference
    c1 = nr.setup(both, x, dict(opts, symmetry="C1", tol_a=3.0), np.zeros(3), CPU, log=SAY)
    assert len(c1["record"]["symmetry"]["tied_chains"]) == 2                      # (the screw alone: one protofilament)


def test_fitmodel_sym_auto_takes_a_helical_maps_point_group_about_its_axis(tmp_path, monkeypatch):
    """FitModel `sym` auto read the map job's `sym`, which a helical refinement keeps at C1, so the point group about
    its axis (helical_sym C2) was dropped and the docked model's C2 mates were never labelled."""
    from test_modelrefine import APIX, RES
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris import modelfit as mf
    from celeris.project import Project
    model, _ax = fibril(2, point=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    p = Project(str(tmp_path / "prj"))
    n = 64
    rj = p.new_job("Refine3D", dict(sym="C1", helical_rise_a=RISE, helical_twist_deg=TWIST, helical_sym="C2"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.zeros(n, n, n), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=n, apix=APIX,
                                      helical=dict(sym="C2", rise_a=RISE, twist_deg=TWIST)))
    mv.write_cif(p.abs("start.cif"), model)
    seen = {}

    class Docked(Exception):
        pass

    def fake_fit(mdl, vol, apix, res, origin, *a, **k):
        seen["sym"], seen["helical"] = a[4], k.get("helical")
        raise Docked()
    monkeypatch.setattr(mf, "fit_model", fake_fit)
    for given, want in (("auto", "C2"), ("C1", "C1")):
        j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="start.cif", sym=given))
        with pytest.raises(Docked):
            mf.run_fit_model(p, j, log=lambda *a, **k: None)
        assert seen["sym"].upper() == want, (given, seen)
    assert seen["helical"] is None


def test_strict_symmetry_says_which_atoms_of_the_tied_chains_refine_free():
    """Strict symmetry ties the polymer atoms paired with the reference copy; a ligand or water of a tied chain refines
    free and can differ between copies. The record said nothing of it."""
    m = frag()
    c = np.asarray(m.xyz, float).mean(0)
    m.xyz = np.asarray(m.xyz, float) - c + np.array([20.0, 0.0, 0.0])
    centre = np.array([0.0, 0.0, 0.0])
    from celeris.modelstretch import symmetry_operators
    parts = [turned(m, "ABC"[k], S, centre - S @ centre + t) for k, (S, t) in enumerate(symmetry_operators("C3"))]
    water = mv.subset(parts[1], np.arange(2))           # two waters in chain B, a ligand-like residue of it
    water.name = np.array(["O", "O"]).astype(m.name.dtype)
    water.element = np.array(["O", "O"]).astype(m.element.dtype)
    water.resname = np.array(["HOH", "HOH"]).astype(m.resname.dtype)
    water.resseq = np.array(["901", "902"]).astype(np.asarray(m.resseq).dtype)
    water.het = np.array([True, True])
    water.xyz = np.asarray(water.xyz, float) + np.array([[0.0, 0.0, 6.0], [0.0, 0.0, -6.0]])
    model = cat(parts + [water])
    st = nr.setup(model, np.asarray(model.xyz, float), dict(mode="off", symmetry="C3", tol_a=3.0), centre, CPU, log=SAY)
    sym = st["record"]["symmetry"]
    assert len(sym["tied_chains"]) == 2
    assert sym["untied_atoms_in_tied_chains"] == 2
    assert any("refine free" in n for n in st["record"]["notes"])
    plain = nr.setup(cat(parts), np.asarray(cat(parts).xyz, float), dict(mode="off", symmetry="C3", tol_a=3.0), centre,
                     CPU, log=SAY)
    assert plain["record"]["symmetry"]["untied_atoms_in_tied_chains"] == 0
    assert not any("refine free" in n for n in plain["record"]["notes"])
