# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelMorph ("Model along a motion", modelmorph.py) on small synthetic cases with a known answer (CPU: CELERIS_DEVICE=cpu).

- screw / relative motion: a known rotation about a known axis comes back (angle, axis, a point on it);
- domains: two bodies of points, one turned 10 degrees about a hinge axis, are found as two bodies with that angle;
- the job end to end: a two-chain model (the protein fragment of test_modelrefine twice) whose second chain turns 10
  degrees about an axis at the contact; a Modes3D job whose one mode blends the two end states, a ModeMaps path through
  it, and ModelMorph from the start model: the last frame is the turned model (C-alpha rmsd), the chain's rotation and
  axis are recovered, and every file is written.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelmorph.py
"""
import json
import math
import os

import numpy as np
import pytest

from celeris import modelmorph as mm
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")


def rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def test_screw_roundtrip():
    rng = np.random.default_rng(0)
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    p = np.array([3.0, -2.0, 5.0])
    p = p - (p @ u) * u                       # the axis point nearest the origin
    R = rotation(u, 17.0)
    t = p - R @ p + 1.5 * u                   # turn about the axis through p, then 1.5 A along it
    s = mm.screw(R, t)
    assert abs(s["angle_deg"] - 17.0) < 1e-6
    assert mm.axis_angle_deg(s["axis"], u) < 1e-4
    assert abs(abs(s["translation_a"]) - 1.5) < 1e-6
    assert np.allclose(s["point"], p, atol=1e-6)
    P = rng.normal(size=(30, 3)) * 10
    R2, t2 = mm.kabsch(P, P @ R.T + t)
    assert np.allclose(R2, R, atol=1e-8) and np.allclose(t2, t, atol=1e-6)


def test_domains_of_a_hinge():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(80, 3)) * 4 + [-12, 0, 0]
    b = rng.normal(size=(60, 3)) * 4 + [12, 0, 0]
    P = np.vstack([a, b])
    piv, u = np.array([0.0, 0, 0]), np.array([0.0, 0.3, 1.0])
    Q = P.copy()
    Q[80:] = (b - piv) @ rotation(u, 10.0).T + piv
    d = mm.find_domains(P, Q, max_domains=3)
    lab = d["labels"]
    assert len(set(lab.tolist())) == 2
    assert (lab[:80] == lab[0]).mean() > 0.95 and (lab[80:] == lab[80]).mean() > 0.95 and lab[0] != lab[80]
    m = mm.relative_motion(P[:80], Q[:80], P[80:], Q[80:])
    assert abs(m["angle_deg"] - 10.0) < 0.01 and mm.axis_angle_deg(m["axis"], u) < 0.1
    res = dict(chain=np.array(["A"] * 140), num=np.array([str(i + 1) for i in range(140)]))
    ana = mm.motion_analysis(np.stack([P, (P + Q) / 2, Q]), res)
    assert len(ana["bodies"]) == 2 and abs(ana["bodies"][1]["angle_deg"] - 10.0) < 1.0
    assert ana["disp0"].shape == (3, 140) and np.allclose(ana["disp0"][0], 0)
    # the first frame in the middle of the motion (a path that starts between its ends): the summary's motion is the
    # one between the two frames `compared` names - 10 deg - not frame 1 -> the last of them (5 deg)
    ana = mm.motion_analysis(np.stack([(P + Q) / 2, P, Q]), res)
    assert ana["compared"] == (1, 2) and len(ana["bodies"]) == 2
    assert abs(ana["bodies"][1]["angle_deg"] - 10.0) < 1.0, ana["bodies"][1]["angle_deg"]
    assert mm.axis_angle_deg(ana["bodies"][1]["span"]["axis"], u) < 5.0
    assert abs(ana["bodies"][1]["frames"][2]["angle_deg"] - 5.0) < 1.0      # (per frame: from frame 1, as before)


def _two_chains():
    from celeris.modelrefine import input_model
    m = input_model(mv.read_model(os.path.join(DATA, "frag_protein.pdb")))
    c = m.xyz.mean(0)
    x = m.xyz - c
    ev = np.linalg.eigh(np.cov(x.T))[1]
    thin = ev[:, 0]                          # the fragment's thinnest direction: put the copy beside it there
    w = float(np.ptp(x @ thin))
    m2 = mv.subset(m, np.arange(len(m)))
    m2.xyz = x + thin * (w + 3.0)
    m2.chain = np.array(["C"] * len(m2))
    m1 = mv.subset(m, np.arange(len(m)))
    m1.xyz = x
    both = mv.subset(m1, np.arange(len(m1)))
    from dataclasses import fields
    for f in fields(both):                 # every per-atom field (altloc too; not ss / links, which are lists or None)
        a1, a2 = getattr(m1, f.name), getattr(m2, f.name)
        if isinstance(a1, np.ndarray) and a1.ndim and len(a1) == len(m1):
            setattr(both, f.name, np.concatenate([a1, a2]))
    move = both.chain.astype(str) == "C"
    piv = np.zeros(3) + thin * (w / 2 + 1.5) + ev[:, 2] * float(np.ptp(x @ ev[:, 2])) / 2
    axis = ev[:, 1]
    return both, move, piv, axis


def _at(m, move, piv, axis, deg):
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz.copy()
    y.xyz[move] = (m.xyz[move] - piv) @ rotation(axis, deg).T + piv
    return y


def test_model_along_a_path(tmp_path):
    from celeris import jobs
    from celeris import modes as md
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 96
    o = -(n // 2) * APIX * np.ones(3)                 # the model centred on voxel n // 2 (map origin 0 after the shift)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o

    def mp(deg):
        return lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    M0, M1 = mp(0.0), mp(10.0)
    mean = (M0 + M1) / 2
    d = M1 - M0
    sd = float(np.linalg.norm(d)) / 2
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "consensus")
    prj.write_mrc(ref.out("map.mrc"), mean, APIX)
    prj.set_status(ref, "finished", dict(resolution_a=RES, sym="C1"))
    v = prj.new_job("Modes3D", dict(n_modes=1, filter_res_a=RES, sym="C1", particles=ex.id, poses=ref.id, mask=None),
                    [ex, ref], "K1")
    prj.write_mrc(v.out("mean.mrc"), mean, APIX)
    prj.write_mrc(v.out("mode_01.mrc"), (d / np.linalg.norm(d)).astype(np.float32), APIX)
    prj.set_status(v, "finished", dict(n_modes=1, filter_res_a=RES, modes=[dict(mode=1, sd=sd, sd_rel_mean=0.1,
                                                                                half_cc=0.9, display_res_a=RES)]))
    pj = md.mode_maps_job(prj, v.id, md.ModeMapsSettings(kind="path", path="-1; 1", n_frames=5))
    md.run_mode_maps(prj, pj, log=lambda *a: None)
    mpath = str(tmp_path / "start.pdb")
    mv.write_pdb(mpath, m0)
    j = jobs.new_job(prj, "ModelMorph", {"frames": pj.id}, {"model": mpath, "elastic_weight": 1.0})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert s["cross_validation"]["tested"] is False and "not cross-validated" in s["cross_validation"]["note"]
    j = prj.job(j.id)
    assert s["frames"] == 5 and s["anchor_frame"] == 3               # the middle frame (z = 0) first
    fitted = mv.read_model(os.path.join(j.path, "frames", "frame_04.pdb"))
    truth = _at(m0, move, piv0, axis, 10.0)
    ca = np.flatnonzero(truth.name.astype(str) == "CA")
    fca = np.flatnonzero(fitted.name.astype(str) == "CA")
    rms = float(np.sqrt(((fitted.xyz[fca] - truth.xyz[ca]) ** 2).sum(1).mean()))
    rms0 = float(np.sqrt(((m0.xyz[ca] - truth.xyz[ca]) ** 2).sum(1).mean()))
    assert rms < 0.6 * rms0, (rms, rms0)
    ch = {c["chain"]: c for c in s["chains"]}
    assert "C" in ch and abs(ch["C"]["angle_deg"] - 10.0) < 3.0, s["chains"]
    full = json.load(open(j.find("morph.json"), encoding="utf-8"))
    cc_ = next(c for c in full["chains"] if c["chain"] == "C")
    assert mm.axis_angle_deg(cc_["frames"][-1]["axis"], axis) < 15.0
    for f in ("morph.cif", "morph.pdb", "morph.cxc", "displacement.csv", "morph_trace.json", "morph.png",
              "contacts.json", "contacts_f01_f05.json", "contacts_f01_f05.csv", "contacts_f01_f03.json",
              "contacts_f03_f05.json"):
        assert j.find(f), f
    # what changes (morphcontacts.py): per-frame interfaces of the two chains, the turned chain C moves most; a path is
    # not cross-validated: no noise floor, only backbone changes are findings
    assert s["frames_label"] == "path (not cross-validated)" and "path (not cross-validated)" in mm.key(s)
    ov = json.load(open(j.find("contacts.json"), encoding="utf-8"))
    assert ov["floor"] is None and ov["anchor"] == 3 and [c["frames"] for c in ov["comparisons"]] == [[1, 5], [1, 3], [3, 5]]
    cv = ov["curves"]["chains"]                       # every chain pair's buried area per frame; chain C turns away
    assert cv and all(len(c["area"]) == 5 for c in cv) and any("C" in c["pair"].split("|") and c["range_area"] > 5 for c in cv), cv
    cont = json.load(open(j.find("contacts_f01_f05.json"), encoding="utf-8"))
    assert cont["frames"] == [1, 5] and s["contacts"]["frames"] == [1, 5] and s["contacts"]["floor"] is False
    assert cont["movers"]["top"][0]["chain"] == "C" and cont["movers"]["per_chain"][0]["chain"] == "C"
    assert cont["side_chains_resolved"] is True and any("no noise floor" in c for c in cont["caveats"])
    assert all(r["finding"] == (r["status"] == "change" and r["support"] == "backbone") for r in cont["changes"])
    assert not any(r["model_only"] for r in cont["changes"])               # 4 A frames: side chains are placed
    txt = open(j.find("morph.pdb"), encoding="utf-8").read()
    assert txt.count("ENDMDL") == 5
    assert "pdbx_PDB_model_num" in open(j.find("morph.cif"), encoding="utf-8").read()
    assert len(s["frames_table"]) == 5 and s["frames_table"][0]["cc_mask"] is not None
    # a linear mode cross-fades the turned chain between its two places: the model jumps at the middle, and says so
    assert any("jumps between frames" in w for w in s["warnings"]), s["warnings"]
    cxc = open(j.find("morph.cxc"), encoding="utf-8").read()
    assert "coordsets true" in cxc
    for w in cxc.split():                             # every file it opens, relative to the .cxc
        if w.endswith((".pdb", ".mrc")):
            assert os.path.isfile(os.path.join(os.path.dirname(j.find("morph.cxc")), w)), w
    # the B-factor column of the last frame = displacement from frame 1
    last = mv.read_model(os.path.join(j.path, "frames", "frame_04.pdb"))
    assert float(last.b[move[: len(last)]].mean()) > float(last.b[~move[: len(last)]].mean())
    # the volume explorer's card: this job listed on the Modes3D job and on its path job; a fit along a new path queued
    for host in (v.id, pj.id):
        lst = mm.explorer_list(prj, host)
        assert [r["job"] for r in lst["morphs"]] == [j.name]
    q = mm.queue_from_explorer(prj, v.id, [[-0.5], [0.5]], 4, None, mpath)
    assert prj.job(q["job"]).type == "ModelMorph" and prj.job(q["frames"]).type == "ModeMaps"
    assert len(mm.explorer_list(prj, v.id)["morphs"]) == 2
    with pytest.raises(ValueError):
        mm.queue_from_explorer(prj, v.id, None, 4, None, mpath)          # no path drawn, a Modes3D has no frames


# --------------------------------------------------------------------------------- the model must be in the frames
def _motion_project(tmp_path, mirrored=False, n_frames=5):
    """A Modes3D job whose one mode turns chain C 10 degrees, a ModeMaps path through it (n_frames), the consensus
    Refine3D; mirrored: every map is the mirror image (the hand a model fits only after mirroring). Returns the project,
    the path job, the consensus job and the model as it sits in the (unmirrored) maps."""
    from celeris import modes as md
    from celeris.modelfit import lowpass
    from celeris.project import Project
    from celeris.voltools import flip_hand
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 96
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o

    def mp(deg):
        a = lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
        return np.asarray(flip_hand(a)) if mirrored else a
    M0, M1 = mp(0.0), mp(10.0)
    mean, d = (M0 + M1) / 2, M1 - M0
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "consensus")
    prj.write_mrc(ref.out("map.mrc"), mean, APIX)
    prj.set_status(ref, "finished", dict(resolution_a=RES, sym="C1"))
    v = prj.new_job("Modes3D", dict(n_modes=1, filter_res_a=RES, sym="C1", particles=ex.id, poses=ref.id, mask=None),
                    [ex, ref], "K1")
    prj.write_mrc(v.out("mean.mrc"), mean, APIX)
    prj.write_mrc(v.out("mode_01.mrc"), (d / np.linalg.norm(d)).astype(np.float32), APIX)
    prj.set_status(v, "finished", dict(n_modes=1, filter_res_a=RES, modes=[dict(
        mode=1, sd=float(np.linalg.norm(d)) / 2, sd_rel_mean=0.1, half_cc=0.9, display_res_a=RES)]))
    pj = md.mode_maps_job(prj, v.id, md.ModeMapsSettings(kind="path", path="-1; 1", n_frames=n_frames))
    md.run_mode_maps(prj, pj, log=lambda *a: None)
    return prj, pj, ref, m0


def _ca_rms(a, b):
    ca = np.flatnonzero(a.name.astype(str) == "CA")
    return float(np.sqrt(((a.xyz[ca] - b.xyz[ca]) ** 2).sum(1).mean()))


def _away(m0):
    """The model turned 70 degrees about its centre and moved 12 A: not in the map (as a PDB entry's own frame)."""
    c = m0.xyz.mean(0)
    R = rotation([0.3, 1.0, 0.2], 70.0)
    return mv.moved(m0, R, c - R @ c + np.array([12.0, -5.0, 3.0]))


def test_undocked_model_is_refused_or_docked(tmp_path):
    """A model not in the frames. dock off: refused at once, nothing fitted; dock auto: docked into
    the frame nearest the mean (global search) and back where it belongs."""
    import time
    from celeris import jobs
    prj, pj, ref, m0 = _motion_project(tmp_path)
    away = _away(m0)
    path = str(tmp_path / "away.pdb")
    mv.write_pdb(path, away)
    j = jobs.new_job(prj, "ModelMorph", {"frames": pj.id}, {"model": path, "dock": "off"})
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="not in these frames"):
        mm.run_model_morph(prj, j, log=lambda *a: None)
    assert time.perf_counter() - t0 < 60
    assert not os.path.isdir(os.path.join(prj.job(j.id).path, "frames"))       # nothing fitted, nothing written
    fr = mm.frames_of(prj, pj.id, mm.ModelMorphSettings())
    pl = mm.place_model(away, fr["maps"], fr["anchor"], 4.0, False, "auto", log=lambda *a: None)
    assert pl["before"]["cc_mask"] < mm.PLACED_CC and pl["docking"]["kept"] and not pl["mirrored"]
    assert pl["after"]["cc_mask"] > 0.6, pl
    assert _ca_rms(pl["model"], m0) < 1.5, _ca_rms(pl["model"], m0)
    # placed already: measured, not docked
    pl2 = mm.place_model(m0, fr["maps"], fr["anchor"], 4.0, False, "auto", log=lambda *a: None)
    assert pl2["docking"] is None and pl2["after"]["cc_mask"] > 0.6


def test_mirrored_frames(tmp_path):
    """Frames of the other hand: docking finds the model in the mirrored frames, and the job mirrors every frame so that
    model and maps agree (never fitting a model into the wrong hand)."""
    prj, pj, ref, m0 = _motion_project(tmp_path, mirrored=True)
    fr = mm.frames_of(prj, pj.id, mm.ModelMorphSettings())
    pl = mm.place_model(m0, fr["maps"], fr["anchor"], 4.0, False, "auto", log=lambda *a: None)
    assert pl["before"]["cc_mask"] < mm.PLACED_CC
    assert pl["mirrored"] and pl["docking"]["hand_flipped"] and pl["after"]["cc_mask"] > 0.6, pl
    assert _ca_rms(pl["model"], m0) < 1.5                  # where it sits in the frames mirrored back


def test_fitmodel_input_used_as_placed(tmp_path):
    """A FitModel job that placed the model in the mirrored consensus map: the morph takes its placement as it is (no
    docking), mirrors the frames, fits every frame and says so."""
    from celeris import jobs
    from celeris.maputil import read_mrc
    from celeris.voltools import flip_hand
    prj, pj, ref, m0 = _motion_project(tmp_path, mirrored=True, n_frames=3)
    fit = prj.new_job("FitModel", dict(map=ref.id, model="x.cif"), [ref], "fit")
    mv.write_cif(fit.out("fitted.cif"), m0)
    prj.set_status(fit, "finished", dict(cc=0.9, hand_flipped=True))
    j = jobs.new_job(prj, "ModelMorph", {"frames": pj.id, "model_job": fit.id}, {})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert s["docking"] is None and s["frames_mirrored"], s
    assert s["placement_cc_mask"] > 0.6 and s["anchor_cc_mask"] > 0.6 and s["cc_mask_min"] > 0.5, s
    assert any("MIRRORED frames" in w for w in s["warnings"])
    f1 = read_mrc(os.path.join(prj.job(j.id).path, "frames", "frame_01.mrc"))[0]   # the middle frame, written mirrored
    mean = read_mrc(ref.find("map.mrc"))[0]
    assert np.corrcoef(f1.ravel(), np.asarray(flip_hand(mean)).ravel())[0, 1] > 0.9


def test_contact_pairs_match_all_pairs():
    """modelrefine.contact_pairs (a cell list) gives the pairs of an exact all-pairs search: within the cutoff, i < j,
    restraint exclusions out, sorted - what restraints.neighbours gives, without its O(n^2) search."""
    import torch
    from celeris import modelrefine as mr
    from celeris import restraints as rs
    m, *_ = _two_chains()
    T = rs.build(m)
    tt = rs.Tensors(T, torch.device("cpu"))
    xh = rs.ride(tt, torch.as_tensor(T.x0)).double()
    n = len(xh)
    for cut in (3.5, 4.4, 7.0):
        d = torch.cdist(xh, xh, compute_mode="donot_use_mm_for_euclid_dist")
        a, b = torch.nonzero((d < cut) & torch.triu(torch.ones(n, n, dtype=torch.bool), 1), as_tuple=True)
        key = a * n + b
        pos = torch.searchsorted(tt.excl, key).clamp_max(len(tt.excl) - 1)
        want = torch.stack([a, b], 1)[tt.excl[pos] != key]
        got = mr.contact_pairs(tt, xh, cut)
        assert torch.equal(got, want), (cut, len(got), len(want))


@pytest.mark.parametrize("MODE", ["morph", "refine"])
def test_fitmodel_morph_after_docking(tmp_path, MODE):
    """Fit model into map with morph: the model docked as a rigid body, then morphed into a map in which one chain is
    turned 10 degrees about a hinge - the turned chain ends nearer its true place than the rigid fit leaves it, CC_mask
    rises, the docked model is kept beside the morphed one."""
    from celeris import jobs
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 96
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o
    truth = _at(m0, move, piv0, axis, 10.0)
    vol = lowpass(mv.model_map(truth, n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "map")
    prj.write_mrc(ref.out("map.mrc"), vol, APIX)
    prj.set_status(ref, "finished", dict(resolution_a=RES, sym="C1"))
    mpath = str(tmp_path / "start.pdb")
    mv.write_pdb(mpath, m0)
    j = jobs.new_job(prj, "FitModel", {"map": ref.id}, dict(model=mpath, search="local", check_hand=False,
                                                              validate=False, morph=MODE))
    s = jobs.registry()["FitModel"].run(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    mo = s["morph"]
    assert mo and mo["cc_mask_morphed"] > mo["cc_mask_rigid"] + 0.02, mo
    rigid = mv.read_model(j.find("fitted_rigid.pdb"))
    morphed = mv.read_model(j.find("fitted.pdb"))
    ca = np.flatnonzero(truth.name.astype(str) == "CA")
    tm = move[ca]

    def err(x):
        cx = np.flatnonzero(x.name.astype(str) == "CA")
        return float(np.sqrt(((x.xyz[cx][tm] - truth.xyz[ca][tm]) ** 2).sum(1).mean()))
    e0, e1 = err(rigid), err(morphed)
    print(f"\n[fit + {MODE}] turned chain C-alpha rmsd {e0:.2f} -> {e1:.2f} A, CC_mask {mo['cc_mask_rigid']} -> "
          f"{mo['cc_mask_morphed']}, Q {mo['q_rigid']} -> {mo['q_morphed']}, {mo['seconds']} s")
    assert e1 < 0.6 * e0, (e0, e1)
    assert mo["mode"] == MODE and mo["ran"] and mo["bond_rmsd"] < 0.03
    assert ("refined" if MODE == "refine" else "morphed") in jobs.registry()["FitModel"].key(s)


def test_morph_restraints_and_speed_options():
    """The morph's options: the input's helix / strand H-bonds and reference pairs as Energy.extra (counted, the share
    of H-bonds kept per frame recorded), the flexible fit stopped early (iterations below the full count) and the 2x
    level left out after the first frame - the turned chain still followed."""
    from celeris.modelfit import lowpass
    from celeris import restraints as rs
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 80
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    frames = [(lowpass(mv.model_map(_at(m0, move, piv - o, axis, d), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy(),
               APIX, np.zeros(3)) for d in (0.0, 4.0, 8.0)]
    T = rs.build(m0)
    extra, cnt = mm.restraint_terms(T, T.x0, mv._dev(), 1.0, 1.0)
    assert extra is not None and cnt["reference_pairs"] > 0 and len(extra[0]) == cnt["ss_hbonds"] + cnt["reference_pairs"]
    r = mm.morph(m0, frames, RES, 0, iters=150, ss_weight=1.0, reference_weight=0.5, stop_a=0.05, skip_coarse=True,
                 rigid_levels=(), log=lambda *a: None)
    h = sorted(r["history"], key=lambda x: x["frame"])
    assert all(x.get("hbonds_kept") is None or x["hbonds_kept"] >= 0.8 for x in h)
    assert len(h[1]["iterations"]) == 2 and len(h[0]["iterations"]) == 3      # no 2x level after the first frame
    assert sum(sum(x["iterations"]) for x in h) < 8 * 150
    # scripts/modelmorph_eval.py reads these per-frame keys (it asked for "clash_score", renamed: every tier stopped)
    import os
    import re
    src = open(os.path.join(os.path.dirname(__file__), "..", "scripts", "modelmorph_eval.py"), encoding="utf-8").read()
    asked = set(re.findall(r'\bh_?\["([a-z_]+)"\] for h', src)) | {"frame"}
    assert {"bond_rmsd", "rama_outliers_pct"} <= asked and all(k in x for k in asked for x in h), asked
    last = mv.subset(r["model"], np.arange(len(r["model"])))
    last.xyz = r["xyz"][2]
    truth = _at(m0, move, piv - o, axis, 8.0)
    assert _ca_rms(last, truth) < _ca_rms(m0, truth)


def test_bins_with_half_maps_are_cross_validated(tmp_path):
    """ModeMaps bins whose reconstructions have half maps (independent noise each): ModelMorph fits half map 1 of every
    frame, half map 2 is free (cc_mask_free per frame; the chain's turn is signal, so the free half's CC follows the
    work half's); fit_half full fits the full bins and says "not cross-validated"."""
    from celeris import jobs
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 80
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o
    g = np.random.default_rng(5)

    def mp(deg):
        return lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    maps = [mp(d) for d in (0.0, 5.0, 10.0)]
    sd = float(np.std(maps[0]))
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    v = prj.new_job("Modes3D", dict(n_modes=1, filter_res_a=RES, sym="C1", particles=ex.id, mask=None), [ex], "K1")
    prj.write_mrc(v.out("mean.mrc"), maps[1], APIX)
    prj.write_mrc(v.out("mode_01.mrc"), ((maps[2] - maps[0]) / np.linalg.norm(maps[2] - maps[0])).astype(np.float32), APIX)
    prj.set_status(v, "finished", dict(n_modes=1, filter_res_a=RES, modes=[dict(mode=1, sd=1.0, sd_rel_mean=0.1,
                                                                                half_cc=0.9, display_res_a=RES)]))
    b = prj.new_job("ModeMaps", dict(modes3d=v.id, kind="bins"), [v], "bins")
    tab = []
    for k, a in enumerate(maps):
        h = [a + 0.5 * sd * g.normal(size=a.shape).astype(np.float32) for _ in (1, 2)]
        prj.write_mrc(b.out(f"class{k + 1:02d}_map.mrc"), (h[0] + h[1]) / 2, APIX)
        for i in (1, 2):
            prj.write_mrc(b.out(f"class{k + 1:02d}_half{i}_unfil.mrc"), h[i - 1], APIX)
        tab.append(dict(cls=k + 1, coordinates_mean=[k - 1.0], resolution_a=RES))
    prj.set_status(b, "finished", dict(kind="bins", class_table=tab))
    mpath = str(tmp_path / "start.pdb")
    mv.write_pdb(mpath, _at(m0, move, piv0, axis, 5.0))
    j = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": ""})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    cv = s["cross_validation"]
    assert cv["tested"] and s["fitted_against"].startswith("half map 1")
    assert all(r["cc_mask_free"] is not None for r in s["frames_table"])
    assert abs(cv["work_minus_free_median"]) < 0.05
    # the noise floor: the anchor (bin 2) fitted to its other half too; the half fits differ by the noise alone
    assert s["frames_label"] == "bins (reconstructed, cross-validated)" and s["contacts"]["floor"] is True
    ov = json.load(open(prj.job(j.id).find("contacts.json"), encoding="utf-8"))
    fl = ov["floor"]
    assert fl["frame"] == 2 and fl["half_fitted"] == 1 and 0 < fl["ca_a"] < 1.5 and s["noise_fit_seconds"] > 0
    assert fl["delta_a"]["side_chain"] is not None and len(fl["ca_per_residue"]) == s["residues"]
    cont = json.load(open(prj.job(j.id).find("contacts_f01_f03.json"), encoding="utf-8"))
    assert cont["floor"]["frame"] == 2 and any("Noise floor" in c for c in cont["caveats"])
    assert all((r["status"] == "change") == (r["vs_floor"] is None or r["vs_floor"] > 1) for r in cont["changes"])
    # the turned chain's C-alphas move by more than the floor, the static chain's mostly not
    top = cont["movers"]["top"][0]
    assert top["chain"] == "C" and top["within_noise"] is False
    j2 = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": "", "fit_half": "full"})
    s2 = mm.run_model_morph(prj, j2, log=lambda *a: None)
    assert not s2["cross_validation"]["tested"] and "fit_half full" in s2["cross_validation"]["note"]
    assert s2["frames_label"] == "bins (reconstructed, not cross-validated)" and s2["contacts"]["floor"] is False
    # docked in the anchor frame's full map before the halves were split: the other half is not free (it was reported
    # as free, tested True)
    j3 = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": "", "dock": "always"})
    lines = []
    s3 = mm.run_model_morph(prj, j3, log=lambda *a: lines.append(" ".join(map(str, a))))
    cv3 = s3["cross_validation"]
    assert s3["docking"] is not None and cv3["tested"] is False and cv3["free_not_independent"], cv3
    assert any("not independent" in w for w in s3["warnings"])
    assert s3["frames_label"] == "bins (reconstructed, not cross-validated)"
    assert "placement" in cv["scope"]
    # ... and the log and the records say so too: the log announced "cross-validated ... is free" and the records
    # named the other half's scores free (cross_validation.free, cc_mask_free per frame)
    log3 = "\n".join(lines)
    assert "not cross-validated" in log3 and "is free" not in log3 and "free half" not in log3, log3
    assert "free" not in cv3 and cv3["other"] == "half map 2" and "cc_mask_free_median" not in cv3, cv3
    assert all("cc_mask_free" not in r and r["cc_mask_other"] is not None for r in s3["frames_table"])
    # drop_chains auto decided on the full map, also when it kept every chain: not free either
    j4 = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": "", "drop_chains": "auto"})
    s4 = mm.run_model_morph(prj, j4, log=lambda *a: None)
    assert s4["chain_support"]["dropped"] == [], s4["chain_support"]
    assert s4["cross_validation"]["tested"] is False and "every chain kept" in s4["cross_validation"]["free_not_independent"][0]
    assert s4["frames_label"] == "bins (reconstructed, not cross-validated)"
    # validate off: no scores on either half - the label said "cross-validated" beside tested False
    j5 = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": "", "validate": False})
    lines = []
    s5 = mm.run_model_morph(prj, j5, log=lambda *a: lines.append(" ".join(map(str, a))))
    assert s5["cross_validation"]["tested"] is False and "validate off" in s5["cross_validation"]["note"]
    assert s5["frames_label"] == "bins (reconstructed, not cross-validated)"
    assert not any("is free" in x for x in lines), lines


def test_bins_are_fitted_at_their_own_resolution(tmp_path):
    """ModeMaps bins reconstructed to 4 A from a Modes3D job filtered at 8 A: the frames are fitted at the bins' own FSC
    resolution (the coarsest bin's: one blur for every frame), not floored at the modes' filter - before, bins of ~3 A
    from a 6 A filter were fitted at 6 A. The rule is stated in the summary (frames_res_source) and each bin's own
    resolution in the frames table; a bin without an FSC resolution keeps the filter as the floor."""
    from celeris import jobs
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, FILT, n = 1.0, 8.0, 80
    RES = (4.0, 3.8, 3.9)
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o

    def mp(deg):
        return lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, max(RES)).cpu().numpy()
    maps = [mp(d) for d in (0.0, 5.0, 10.0)]
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    v = prj.new_job("Modes3D", dict(n_modes=1, filter_res_a=FILT, sym="C1", particles=ex.id, mask=None), [ex], "K1")
    prj.write_mrc(v.out("mean.mrc"), maps[1], APIX)
    prj.set_status(v, "finished", dict(n_modes=1, filter_res_a=FILT, modes=[dict(mode=1, sd=1.0, sd_rel_mean=0.1,
                                                                                 half_cc=0.9, display_res_a=FILT)]))

    def bins_job(res):
        b = prj.new_job("ModeMaps", dict(modes3d=v.id, kind="bins"), [v], "bins")
        tab = []
        for k, a in enumerate(maps):
            prj.write_mrc(b.out(f"class{k + 1:02d}_map.mrc"), a, APIX)
            tab.append(dict(cls=k + 1, coordinates_mean=[k - 1.0], resolution_a=res[k]))
        prj.set_status(b, "finished", dict(kind="bins", class_table=tab))
        return prj.job(b.id)
    b = bins_job(RES)
    fr = mm.frames_of(prj, b.id, mm.ModelMorphSettings())
    assert fr["res_a"] == max(RES) and "coarsest bin" in fr["res_source"] and fr["frames_res_a"] == list(RES)
    fr2 = mm.frames_of(prj, bins_job((4.0, None, 3.9)).id, mm.ModelMorphSettings())
    assert fr2["res_a"] == FILT and fr2["frames_res_a"] is None and "filter" in fr2["res_source"]
    mpath = str(tmp_path / "start.pdb")
    mv.write_pdb(mpath, _at(m0, move, piv0, axis, 5.0))
    j = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": ""})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert s["frames_res_a"] == max(RES) and "coarsest bin" in s["frames_res_source"], s["frames_res_a"]
    assert [r["resolution_a"] for r in s["frames_table"]] == list(RES)
    # the same frames fitted at the modes' filter (the alternative rule) for the record: C-alpha error of the last frame
    j8 = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": "", "resolution_a": FILT})
    s8 = mm.run_model_morph(prj, j8, log=lambda *a: None)
    assert s8["frames_res_a"] == FILT and s8["frames_res_source"].startswith("given")
    truth = _at(m0, move, piv0, axis, 10.0)
    err = {}
    for name, jj in (("own", j), ("filter", j8)):
        last = mv.read_model(os.path.join(prj.job(jj.id).path, "frames", "frame_02.pdb"))
        a, t = (x.xyz[x.name.astype(str) == "CA"] for x in (last, truth))
        assert len(a) == len(t)
        err[name] = float(np.sqrt(((a - t) ** 2).sum(1).mean()))
    print(f"[bins resolution] last-frame C-alpha rms to the truth: at {max(RES):g} A {err['own']:.3f} A, at {FILT:g} A "
          f"{err['filter']:.3f} A; CC_mask median {s['cc_mask_median']} vs {s8['cc_mask_median']}")


def _modes3d_project(tmp_path):
    """A project with a finished Modes3D job (2 modes, no files) and a model file: (project, Modes3D job, model path)."""
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "consensus")
    prj.set_status(ref, "finished", dict(resolution_a=4.0, sym="C1"))
    v = prj.new_job("Modes3D", dict(n_modes=2, filter_res_a=8.0, sym="C1", particles=ex.id, poses=ref.id, mask=None),
                    [ex, ref], "K2")
    prj.set_status(v, "finished", dict(n_modes=2, filter_res_a=8.0, modes=[]))
    mpath = str(tmp_path / "m.pdb")
    mv.write_pdb(mpath, _two_chains()[0])
    return prj, v, mpath


def test_frame_kind_bins_reconstructions_run_on_the_morphs_lane(tmp_path, monkeypatch):
    """A bins ModelMorph queued on a lane: the ModeMaps bins job its make queues first (the GPU-heavy part) runs on that
    lane too, not on the dashboard's machine; queued without a lane, both run here."""
    from celeris import cluster, jobs, scheduler
    monkeypatch.setattr(cluster, "check_queueable", lambda prj, t, lane, st=None:
                        None if not lane else dict(lane) if isinstance(lane, dict) else dict(name=str(lane)))
    prj, v, mpath = _modes3d_project(tmp_path)
    bins = {"model": mpath, "mode": 2, "frame_kind": "bins", "n_bins": 3}
    jb = scheduler.queue_job(prj, "ModelMorph", {"frames": v.id}, bins, lane="gpu-lane")
    fb = prj.job(jb.params["frames"])
    assert fb.type == "ModeMaps" and fb.status == "queued"
    assert jb.params["lane"] == {"name": "gpu-lane"} and fb.params.get("lane") == {"name": "gpu-lane"}
    assert scheduler.queueing_lane() is None                          # (reset after the queue_job)
    jl = scheduler.queue_job(prj, "ModelMorph", {"frames": v.id}, bins)
    assert not jl.params.get("lane") and not prj.job(jl.params["frames"]).params.get("lane")
    jn = jobs.new_job(prj, "ModelMorph", {"frames": v.id}, bins)      # (made without queue_job: this machine)
    assert not prj.job(jn.params["frames"]).params.get("lane")


def test_frame_kind_bins_queues_reconstructions(tmp_path):
    """frame_kind bins on a Modes3D input: a ModeMaps bins job along the mode is queued first and the ModelMorph's
    frames are that job; "Remake with reconstructed frames" on a series job does the same with its model and settings;
    the default (series) makes nothing else. (The bins' reconstructions need particles: the fit to bins with half maps is
    test_bins_with_half_maps_are_cross_validated.)"""
    from celeris import jobs
    prj, v, mpath = _modes3d_project(tmp_path)
    n0 = len(prj.jobs())
    js = jobs.new_job(prj, "ModelMorph", {"frames": v.id}, {"model": mpath, "mode": 2})
    assert len(prj.jobs()) == n0 + 1 and js.params["frames"] == v.id and js.params["frame_kind"] == "series"
    jb = jobs.new_job(prj, "ModelMorph", {"frames": v.id}, {"model": mpath, "mode": 2, "frame_kind": "bins", "n_bins": 3})
    fb = prj.job(jb.params["frames"])
    assert fb.type == "ModeMaps" and fb.status == "queued" and fb.params["kind"] == "bins"
    assert list(fb.params["modes"]) == [2] and fb.params["n_bins"] == 3 and fb.params["modes3d"] == v.id
    with pytest.raises(ValueError, match="modes 1..2"):
        jobs.new_job(prj, "ModelMorph", {"frames": v.id}, {"model": mpath, "mode": 3, "frame_kind": "bins"})
    with pytest.raises(ValueError, match="frame_kind"):
        jobs.new_job(prj, "ModelMorph", {"frames": v.id}, {"model": mpath, "frame_kind": "reconstructed"})
    # Remake with reconstructed frames: from the series job, same model and mode, n_bins 4 by default
    prj.set_status(js, "finished", dict(frames=10, kind="series"))
    r = mm.remake_with_bins(prj, js)
    nj, nf = prj.job(r["job"]), prj.job(r["frames"])
    assert nj.status == "queued" and nj.params["frame_kind"] == "bins" and nj.params["model"] == mpath and nj.params["mode"] == 2
    assert nf.type == "ModeMaps" and nf.params["kind"] == "bins" and nf.params["n_bins"] == 4 and nj.params["frames"] == nf.id
    with pytest.raises(ValueError, match="reconstructed frames already"):
        prj.set_status(nj, "finished", dict(frames=4, kind="bins"))
        mm.remake_with_bins(prj, nj)


def test_refined_mirrored_fit_used_as_placed(tmp_path):
    """A RefineModel of a FitModel that placed the model in the mirrored consensus map (its coordinates stay in that
    frame): the morph mirrors the frames as for the fit itself (not only for a FitModel input)."""
    import torch
    from celeris import jobs
    from celeris import abinitio as ab
    from celeris.maputil import read_mrc
    from celeris.voltools import flip_hand
    prj, pj, ref, m0 = _motion_project(tmp_path, mirrored=True, n_frames=3)
    fit = prj.new_job("FitModel", dict(map=ref.id, model="x.cif"), [ref], "fit")
    mv.write_cif(fit.out("fitted.cif"), m0)
    v, ap = read_mrc(ref.find("map.mrc"))
    ab._save_mrc(fit.out("map_fitted_into.mrc"), flip_hand(torch.as_tensor(v)), ap)
    prj.set_status(fit, "finished", dict(cc=0.9, hand_flipped=True))
    rm = prj.new_job("RefineModel", dict(map=ref.id, model_job=fit.id, model=""), [ref, fit], "refined")
    mv.write_cif(rm.out("model.cif"), m0)
    prj.set_status(rm, "finished", dict(cc_mask=0.9))
    j = jobs.new_job(prj, "ModelMorph", {"frames": pj.id, "model_job": rm.id}, {})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert s["docking"] is None and s["frames_mirrored"], s
    assert s["anchor_cc_mask"] > 0.6, s


def test_restraint_terms_arrays_and_stop_without_polymer():
    """restraint_terms builds its pairs as arrays (a list per pair costs GBs on a ribosome) with the
    same terms as the per-pair rule; the early stop of the flexible fit works on a model without polymer residues (the
    C-alpha rms of no atoms is NaN, which must not keep it from stopping)."""
    import torch
    from scipy.spatial import cKDTree
    from celeris import modelrestr as mr_
    from celeris import restraints as rs
    m, _move, _piv, _axis = _two_chains()
    T = rs.build(m)
    (I, J, D, S, W, A), cnt = mm.restraint_terms(T, T.x0, "cpu", 1.0, 0.5)
    xx = np.asarray(T.x0, np.float64)
    hb = mr_.ss_hbonds(xx, mv.subset(T.model, np.arange(T.n)))
    pr = cKDTree(xx).query_pairs(mr_.REF_D, output_type="ndarray")
    ch = T.model.chain.astype(str)[:T.n]
    d0 = np.linalg.norm(xx[pr[:, 0]] - xx[pr[:, 1]], axis=1)
    keep = (ch[pr[:, 0]] == ch[pr[:, 1]]) & (d0 >= mr_.REF_MIN)
    want_i = [o for o, _n, _d in hb] + pr[keep, 0].tolist()
    want_d = [mr_.SS_D0] * len(hb) + d0[keep].tolist()
    want_w = [1.0] * len(hb) + [0.5] * int(keep.sum())
    assert cnt == dict(ss_hbonds=len(hb), reference_pairs=int(keep.sum())) and len(hb) > 0
    assert I.dtype == torch.long and I.tolist() == want_i
    assert np.allclose(D.numpy(), want_d) and np.allclose(W.numpy(), want_w)
    assert np.allclose(S.numpy()[:len(hb)], mr_.SS_SIGMA) and np.allclose(A.numpy()[len(hb):], mr_.REF_ALPHA)

    class Stub:                                       # lbfgs that moves every atom 0.01 A per call
        calls = 0

        def lbfgs(self, energy, x, level, w, n):
            Stub.calls += 1
            return x + 0.01
    x = torch.zeros(10, 3)
    y, done = mm._flexible(Stub(), None, x, None, 1.0, 10 * mm.STOP_CHUNK, torch.zeros(0, dtype=torch.long), 0.05)
    assert done == mm.STOP_CHUNK and Stub.calls == 1


def test_placement_thresholds_keep_their_calibration():
    """PLACED_CC / MIN_CC were set on the atom-radius CC_mask (ModelValidate's in earlier versions). As the report's
    CC_mask is phenix.map_model_cc's (molecular mask, sharp model map) placement() compares the atom-radius CC, so a
    model 2.5 A off in a 4 A map still counts as placed (atom radius 0.36, molecular 0.16, earlier versions 0.38) and one
    10 A off in a 12 A map is still not in the map (0.05; molecular 0.24, before 0.05)."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_modelrefine import APIX, frag, synth
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    for res, sh, placed, inside in ((4.0, 2.5, True, True), (12.0, 10.0, False, False)):
        v, o = synth(m, res=res, pad=20)
        x = mv.subset(m, np.arange(len(m)))
        x.xyz = m.xyz + np.array([sh, 0, 0])
        q = mm.placement(x, v, APIX, o, res)
        assert (q["cc_mask"] >= mm.PLACED_CC) == placed and (q["cc_mask"] >= mm.MIN_CC) == inside, (res, sh, q)
        assert q["cc_mask_molecular"] is not None and abs(q["cc_mask"] - q["cc_mask_molecular"]) > 0.05, q
    assert mv.cc_calibrated(dict(cc_mask=0.16, cc_mask_atom_radius=0.36)) == 0.36
    assert mv.cc_calibrated(dict(cc_mask=0.38)) == 0.38                 # (a report of an earlier version)
    assert not any("may not be placed" in w for w in mv.warnings_for(dict(cc_mask=0.16, cc_mask_atom_radius=0.36)))
    assert any("may not be placed" in w for w in mv.warnings_for(dict(cc_mask=0.24, cc_mask_atom_radius=0.05)))


def test_one_state_pathway_frames_follow_its_mode(tmp_path):
    """A StatePathway that found one state has no states to order, but the motion within its basin is still there: as
    frames it gives its latent job's frames along its mode - a ModeMaps bins job as it is, a Modes3D job as bins along
    the pathway's mode (an existing bins job along that mode reused, else one queued); the ModelMorph records the
    pathway (frames_from). A pathway still running is taken as it is; a one-state landscape over two modes is refused."""
    from celeris import jobs
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    v = prj.new_job("Modes3D", dict(n_modes=3, particles=ex.id, poses=ex.id), [ex], "K3")
    prj.set_status(v, "finished", dict(n_modes=3, modes=[dict(mode=k, sd=1.0, half_cc=0.9) for k in (1, 2, 3)]))
    one = dict(class_table=[dict(cls=1, particles=100, population=1.0)], route=[1])
    mode2 = dict(one, axes=[dict(key="mode_2", label="mode 2", mode=2)])

    # a pathway still running: taken as it is (its route is not known yet)
    sp = prj.new_job("StatePathway", dict(latent=v.id, model=""), [v], "one")
    running = jobs.new_job(prj, "ModelMorph", {"frames": sp.id}, {"model": "6cvm"})
    assert running.params["frames"] == sp.id and "frames_from" not in running.params

    # on a Modes3D, no bins job yet: bins along the pathway's mode queued
    prj.set_status(sp, "finished", mode2)
    j = jobs.new_job(prj, "ModelMorph", {"frames": sp.id}, {"model": "6cvm", "n_bins": 4})
    fj = prj.job(j.params["frames"])
    assert fj.type == "ModeMaps" and fj.params["kind"] == "bins" and fj.params["modes"] == [2]
    assert j.params["frames_from"] == sp.id and j.params["mode"] == 2

    # a bins job along that mode exists: reused, nothing new queued
    n = len(prj.jobs("ModeMaps"))
    j2 = jobs.new_job(prj, "ModelMorph", {"frames": sp.id}, {"model": "6cvm"})
    assert j2.params["frames"] == fj.id and len(prj.jobs("ModeMaps")) == n

    # on a ModeMaps bins job (the pathway's latent): its frames as they are
    mm_ = prj.new_job("ModeMaps", dict(modes3d=v.id, kind="bins", modes=[2], n_bins=4), [v], "bins4")
    prj.set_status(mm_, "finished", dict(kind="bins"))
    sp2 = prj.new_job("StatePathway", dict(latent=mm_.id, model=""), [mm_], "on_bins")
    prj.set_status(sp2, "finished", mode2)
    j3 = jobs.new_job(prj, "ModelMorph", {"frames": sp2.id}, {"model": "6cvm"})
    assert j3.params["frames"] == mm_.id and j3.params["frames_from"] == sp2.id

    # one state over two modes: which one to follow is the user's choice
    sp3 = prj.new_job("StatePathway", dict(latent=v.id, model=""), [v], "two_modes")
    prj.set_status(sp3, "finished", dict(one, axes=[dict(mode=1), dict(mode=2)]))
    with pytest.raises(ValueError, match="one state over modes 1, 2"):
        jobs.new_job(prj, "ModelMorph", {"frames": sp3.id}, {"model": "6cvm"})


def test_states_of_a_pathway_as_frames(tmp_path):
    """A StatePathway job's states as the frames: its states' reconstructions (with half maps) in the order of its route,
    each labelled with its population; the anchor is the reference state; the fit is cross-validated with a noise floor;
    the changes between frames carry "state i (p %) -> state j (p %), dG ± err" and the landscape with the frames on it
    is written for the page; "Models of the states" queues such a job with the pathway's own model."""
    from celeris import jobs
    from celeris import morphcontacts as mc
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 80
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o
    g = np.random.default_rng(7)

    def mp(deg):
        return lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    v = prj.new_job("Modes3D", dict(n_modes=2, filter_res_a=RES, sym="C1", particles=ex.id, mask=None), [ex], "K2")
    prj.write_mrc(v.out("mean.mrc"), mp(5.0), APIX)
    prj.set_status(v, "finished", dict(n_modes=2, filter_res_a=RES, modes=[
        dict(mode=1, sd=1.0, half_cc=0.2), dict(mode=2, sd=1.0, half_cc=0.9)]))
    mpath = str(tmp_path / "start.pdb")
    mv.write_pdb(mpath, _at(m0, move, piv0, axis, 5.0))
    sp = prj.new_job("StatePathway", dict(latent=v.id, model=""), [v], "mode2")
    degs = {1: 5.0, 2: 10.0, 3: 0.0}                  # route 3 -> 1 -> 2: 0, 5, 10 degrees
    pops = {1: 0.5, 2: 0.2, 3: 0.3}
    tab = []
    for k, deg in degs.items():
        a = mp(deg)
        sd = float(np.std(a))
        h = [a + 0.5 * sd * g.normal(size=a.shape).astype(np.float32) for _ in (1, 2)]
        prj.write_mrc(sp.out(f"class{k:02d}_map.mrc"), (h[0] + h[1]) / 2, APIX)
        for i in (1, 2):
            prj.write_mrc(sp.out(f"class{k:02d}_half{i}_unfil.mrc"), h[i - 1], APIX)
        dg = -np.log(pops[k] / pops[1])
        tab.append(dict(cls=k, particles=1000, population=pops[k], population_err=0.02, dG_kT=round(float(dg), 3),
                        dG_err_kT=0.1, centre=[(deg - 5.0) / 5.0], resolution_a=RES))
    with open(sp.out("landscape.json"), "w", encoding="utf-8") as f:
        json.dump(dict(grid=dict(lo=[-2.0], step=[0.1], n=[41]), G=[float(x) for x in (np.linspace(-2, 2, 41) ** 2)],
                       axes=[dict(key="mode_2", label="mode 2")]), f)
    prj.set_status(sp, "finished", dict(
        class_table=tab, route=[3, 1, 2], directed=False, reference_state=1,
        axes=[dict(key="mode_2", label="mode 2", mode=2)], state_maps=[dict(resolution_a=RES)] * 3,
        saddles=[dict(a=3, b=1, barrier_from_a_kT=1.5, barrier_from_b_kT=1.9, barrier_from_a_err_kT=0.2,
                      barrier_from_b_err_kT=0.2),
                 dict(a=1, b=2, barrier_from_a_kT=2.1, barrier_from_b_kT=1.2, barrier_from_a_err_kT=0.3,
                      barrier_from_b_err_kT=0.3)]))
    with pytest.raises(ValueError, match="choose the model"):
        mm.queue_from_states(prj, sp.id)
    j = jobs.new_job(prj, "ModelMorph", {"frames": sp.id}, {"model": mpath, "rigid_bodies": ""})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    prj.set_status(j, "finished", s)
    j = prj.job(j.id)
    assert s["kind"] == "states" and s["frames"] == 3 and s["anchor_frame"] == 2          # state 1, the reference
    assert s["frames_label"] == "states (reconstructed, cross-validated)" and s["contacts"]["floor"] is True
    assert [r["label"].split(" (")[0] for r in s["frames_table"]] == ["state 3", "state 1", "state 2"]
    assert [x["state"] for x in s["states"]] == [3, 1, 2] and s["states"][0]["to_next"]["state"] == 1
    assert s["states"][0]["to_next"]["barrier_kT"] == 1.5 and s["states"][1]["to_next"]["barrier_kT"] == 2.1
    assert not any("mode 1" in w for w in s["warnings"])        # (mode 1 does not reproduce, but the states lie on mode 2)
    ch = {c["chain"]: c for c in s["chains"]}
    assert abs(ch["C"]["angle_deg"] - 10.0) < 4.0, s["chains"]
    cont = json.load(open(j.find("contacts_f01_f03.json"), encoding="utf-8"))
    assert cont["transition"].startswith("state 3 (30 % ± 2) → state 2 (20 % ± 2), ΔG")
    one = mc.cached(prj, j, 1, 2)
    assert one["transition"].endswith("barrier 1.50 ± 0.20 kT")
    land = json.load(open(j.find("states_landscape.json"), encoding="utf-8"))
    assert [f["state"] for f in land["frames"]] == [3, 1, 2] and land["frames"][0]["point"] == [-1.0]
    st_ = mc.steps(prj, j)
    assert [r["transition"].split(",")[0] for r in st_["steps"]] == ["state 3 (30 % ± 2) → state 1 (50 % ± 2)",
                                                                  "state 1 (50 % ± 2) → state 2 (20 % ± 2)"]
    with pytest.raises(ValueError, match="reconstructed frames already"):
        mm.remake_with_bins(prj, j)
    # "Models of the states": the pathway's own model, and its fit settings as the job it queues itself has them
    prj.update_params(sp, model=mpath, elastic_weight=0.25, iters=60, rigid_bodies="3")
    q = mm.queue_from_states(prj, sp.id)
    qj = prj.job(q["job"])
    assert qj.type == "ModelMorph" and qj.params["frames"] == sp.id and qj.params["model"] == mpath
    assert (qj.params["elastic_weight"], qj.params["iters"], qj.params["rigid_bodies"]) == (0.25, 60, "3"), qj.params


def test_bin_frames_keep_their_origin(tmp_path):
    """ModeMaps bins of a region (a re-centring Subtract's particles) carry a header origin that puts them on the
    consensus map. ModelMorph fitted the model in that frame but wrote frames/frame_NN.mrc at origin 0, so in ChimeraX
    the written frames and the fitted models were apart by the origin. The frames keep their maps' origin."""
    from celeris import jobs
    from celeris.maputil import mrc_origin
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 80
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o
    O = np.array([12.0, -8.0, 30.0])                 # the region maps' header origin

    def mp(deg):
        return lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    maps = [mp(d) for d in (0.0, 5.0, 10.0)]
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    v = prj.new_job("Modes3D", dict(n_modes=1, filter_res_a=RES, sym="C1", particles=ex.id, mask=None), [ex], "K1")
    prj.write_mrc(v.out("mean.mrc"), maps[1], APIX, origin_a=O)
    prj.write_mrc(v.out("mode_01.mrc"), ((maps[2] - maps[0]) / np.linalg.norm(maps[2] - maps[0])).astype(np.float32),
                  APIX, origin_a=O)
    prj.set_status(v, "finished", dict(n_modes=1, filter_res_a=RES, modes=[dict(mode=1, sd=1.0, sd_rel_mean=0.1,
                                                                                half_cc=0.9, display_res_a=RES)]))
    b = prj.new_job("ModeMaps", dict(modes3d=v.id, kind="bins"), [v], "bins")
    for k, a in enumerate(maps):
        prj.write_mrc(b.out(f"class{k + 1:02d}_map.mrc"), a, APIX, origin_a=O)
    prj.set_status(b, "finished", dict(kind="bins", class_table=[dict(cls=k + 1, coordinates_mean=[k - 1.0],
                                                                      resolution_a=RES) for k in range(3)]))
    mpath = str(tmp_path / "start.pdb")
    mv.write_pdb(mpath, mv.moved(_at(m0, move, piv0, axis, 5.0), np.eye(3), O))    # in the maps' (header) frame
    j = jobs.new_job(prj, "ModelMorph", {"frames": b.id}, {"model": mpath, "rigid_bodies": "", "dock": "off"})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert s["anchor_cc_mask"] > 0.6, s
    for f in range(3):
        assert np.allclose(mrc_origin(os.path.join(prj.job(j.id).path, "frames", f"frame_{f:02d}.mrc"), APIX), O)


def test_series_input_keeps_its_own_mode(tmp_path):
    """A ModeMaps series made for mode 2 only, given to ModelMorph with the default settings (mode 1): the frames were
    made again along mode 1 from the Modes3D job - another motion than the input's. The default (mode 0) now takes the
    series' own mode; a mode given that the series does not hold is refused, for one mode or several."""
    from celeris import modes as md
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    v = prj.new_job("Modes3D", dict(n_modes=3, filter_res_a=8.0, sym="C1", particles=ex.id, poses=ex.id, mask=None),
                    [ex], "K3")
    g = np.random.default_rng(0)
    prj.write_mrc(v.out("mean.mrc"), g.normal(size=(16,) * 3).astype(np.float32), 2.0)
    for k in (1, 2, 3):
        u = g.normal(size=(16,) * 3).astype(np.float32)
        prj.write_mrc(v.out(f"mode_{k:02d}.mrc"), u / np.linalg.norm(u), 2.0)
    prj.set_status(v, "finished", dict(n_modes=3, filter_res_a=8.0, modes=[dict(
        mode=k, sd=1.0, sd_rel_mean=0.1, half_cc=0.9, display_res_a=8.0) for k in (1, 2, 3)]))
    j2 = md.mode_maps_job(prj, v.id, md.ModeMapsSettings(kind="series", modes=(2,), n_frames=4))
    md.run_mode_maps(prj, j2, log=lambda *a: None)
    fr = mm.frames_of(prj, j2.id, mm.ModelMorphSettings())
    assert np.ptp(fr["z"][:, 1]) > 0 and not np.any(fr["z"][:, [0, 2]]), fr["z"]
    for m_ in (1, 3):                                 # a mode given that the series does not hold: refused
        with pytest.raises(ValueError, match="series along mode 2"):
            mm.frames_of(prj, j2.id, mm.ModelMorphSettings(mode=m_))
    j23 = md.mode_maps_job(prj, v.id, md.ModeMapsSettings(kind="series", modes=(2, 3), n_frames=4))
    md.run_mode_maps(prj, j23, log=lambda *a: None)
    with pytest.raises(ValueError, match="choose one of them"):
        mm.frames_of(prj, j23.id, mm.ModelMorphSettings())
    assert np.ptp(mm.frames_of(prj, j23.id, mm.ModelMorphSettings(mode=3))["z"][:, 2]) > 0
    # the default (0) on a series of modes 2 and 3: the help promises mode 1, so the job is refused when it is made -
    # not queued and refused at run - and the refusal says no mode was given (it said "mode 1", stored 0)
    from celeris import jobs
    mpath = str(tmp_path / "m.pdb")
    mv.write_pdb(mpath, _two_chains()[0])
    n0 = len(prj.jobs())
    with pytest.raises(ValueError, match=r"^no mode given \(0: mode 1 here\): .* modes 2, 3 - choose one of them"):
        jobs.new_job(prj, "ModelMorph", {"frames": j23.id}, {"model": mpath})
    with pytest.raises(ValueError, match="^mode 1: "):
        jobs.new_job(prj, "ModelMorph", {"frames": j23.id}, {"model": mpath, "mode": 1})
    assert len(prj.jobs()) == n0
    # "Remake with reconstructed frames" of a default-mode job on the mode-2 series: bins along mode 2, not mode 1
    js = jobs.new_job(prj, "ModelMorph", {"frames": j2.id}, {"model": mpath})
    assert js.params["mode"] == 0
    prj.set_status(js, "finished", dict(frames=4, kind="series"))
    r = mm.remake_with_bins(prj, js)
    nj, nf = prj.job(r["job"]), prj.job(r["frames"])
    assert r["mode"] == 2 and nj.params["mode"] == 2 and list(nf.params["modes"]) == [2], (r, nf.params)


def test_model_file_with_a_fit_job_takes_neither_its_frame_nor_its_hand(tmp_path):
    """model = a placed file and model_job = a fit that placed ITS model in the mirrored map, dock off: the atoms came
    from the file but the frame shift and the hand from the fit job, so the correctly placed file was fitted into
    mirrored frames. The file's coordinates go with no other job's placement (as StatePathway), and the job says so."""
    from celeris import jobs
    prj, pj, ref, m0 = _motion_project(tmp_path, mirrored=False, n_frames=3)
    fit = prj.new_job("FitModel", dict(map=ref.id, model="x.cif"), [ref], "fit")
    mv.write_cif(fit.out("fitted.cif"), _away(m0))
    prj.set_status(fit, "finished", dict(cc=0.9, hand_flipped=True))
    mpath = str(tmp_path / "placed.pdb")
    mv.write_pdb(mpath, m0)
    j = jobs.new_job(prj, "ModelMorph", {"frames": pj.id, "model_job": fit.id}, {"model": mpath, "dock": "off"})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert not s["frames_mirrored"] and s["anchor_cc_mask"] > 0.6, s
    assert any("not applied" in w for w in s["warnings"])


def test_model_file_placed_on_a_region_bin_is_not_moved(tmp_path):
    """Region bins (header origin O on the consensus map), a model file already fitted to bin 2 and its FitModel job on
    that bin, dock off: with the fit job's frame dropped (the hand rule above) the file was taken as in the consensus
    map's frame and moved by O (12, -8, 30 A) - then refused as "not in these frames". The file's frame is the one it
    fits in: here the fit's map, no shift."""
    from celeris import jobs
    from celeris.modelfit import lowpass
    from celeris.project import Project
    m, move, piv, axis = _two_chains()
    APIX, RES, n = 1.0, 4.0, 80
    o = -(n // 2) * APIX * np.ones(3)
    m0 = mv.moved(m, np.eye(3), -o)
    piv0 = piv - o
    O = np.array([12.0, -8.0, 30.0])

    def mp(deg):
        return lowpass(mv.model_map(_at(m0, move, piv0, axis, deg), n, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    maps = [mp(d) for d in (0.0, 5.0, 10.0)]
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "consensus")
    prj.write_mrc(ref.out("map.mrc"), maps[1], APIX)                   # the consensus map: origin 0, same box
    prj.set_status(ref, "finished", dict(resolution_a=RES, sym="C1"))
    v = prj.new_job("Modes3D", dict(n_modes=1, filter_res_a=RES, sym="C1", particles=ex.id, poses=ref.id, mask=None),
                    [ex, ref], "K1")
    prj.write_mrc(v.out("mean.mrc"), maps[1], APIX, origin_a=O)
    prj.write_mrc(v.out("mode_01.mrc"), ((maps[2] - maps[0]) / np.linalg.norm(maps[2] - maps[0])).astype(np.float32),
                  APIX, origin_a=O)
    prj.set_status(v, "finished", dict(n_modes=1, filter_res_a=RES, modes=[dict(mode=1, sd=1.0, sd_rel_mean=0.1,
                                                                                half_cc=0.9, display_res_a=RES)]))
    b = prj.new_job("ModeMaps", dict(modes3d=v.id, kind="bins"), [v], "bins")
    for k, a in enumerate(maps):
        prj.write_mrc(b.out(f"class{k + 1:02d}_map.mrc"), a, APIX, origin_a=O)
    prj.set_status(b, "finished", dict(kind="bins", class_table=[dict(cls=k + 1, particles=100, coordinates_mean=[k - 1.0],
                                                                      resolution_a=RES) for k in range(3)]))
    placed = mv.moved(_at(m0, move, piv0, axis, 5.0), np.eye(3), O)             # fitted to bin 2, in its header frame
    fit = prj.new_job("FitModel", dict(map=f"{b.id}:2", model="x.cif"), [b], "fit")
    mv.write_cif(fit.out("fitted.cif"), placed)
    prj.set_status(fit, "finished", dict(cc=0.9))
    mpath = str(tmp_path / "placed.pdb")
    mv.write_pdb(mpath, placed)
    j = jobs.new_job(prj, "ModelMorph", {"frames": b.id, "model_job": fit.id},
                     {"model": mpath, "rigid_bodies": "", "dock": "off"})
    s = mm.run_model_morph(prj, j, log=lambda *a: None)
    assert np.abs(s["shift_a"]).max() < 1e-3 and s["anchor_cc_mask"] > 0.6, (s["shift_a"], s["model_frame"])
    assert "fits there" in s["model_frame"] and not s["frames_mirrored"]


def test_explorer_offers_no_morph_on_a_manifold_path(tmp_path):
    """The volume explorer of a Manifold3D job offered "Fit the model along this path"; its provider writes the path's
    frames as files and returns job None, and the queue then failed resolving None. The card is not offered there
    (explorer_list supported False) and the request is refused with the reason."""
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    mf = prj.new_job("Manifold3D", dict(particles=ex.id, poses=ex.id), [ex], "z2")
    prj.set_status(mf, "finished", dict(latent_dim=2))
    assert mm.explorer_list(prj, mf.id)["supported"] is False
    with pytest.raises(ValueError, match="Modes3D or ModeMaps"):
        mm.queue_from_explorer(prj, mf.id, points=[[0, 0], [1, 1]], model="1abc")
    from pathlib import Path
    src = (Path(mm.__file__).parent / "web" / "latent.js").read_text(encoding="utf-8")
    assert "m.supported === false" in src
