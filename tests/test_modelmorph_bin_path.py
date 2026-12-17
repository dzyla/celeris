# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelMorph along a path through bins' mean coordinates (modelmorph.py), on tiny synthetic frames (CPU, seconds).

A path through the particles' mean coordinates in bins along a mode also wanders along the other modes. The frames'
resolution came from every mode the path touched at all, so a noisy third mode (shown at 19.2 A) set it; the rigid
stage at twice that piled the bodies into the density and broke the model, and the job said nothing. Checked here:
- the frames' resolution comes from the modes the frames move along (span and share of the density change);
- the rigid stage's guard (rigid_break) undoes a move that stretches a link apart or pushes bodies into each other,
  and keeps a turn about the hinge;
- chain_breaks counts neighbouring residues pulled apart;
- fit_failures / failure_warning name the frames whose fit failed (chain, angles, CC_mask, a fit worse than the start).

    CELERIS_DEVICE=cpu pytest -q tests/test_modelmorph_bin_path.py
"""
import math

import numpy as np

from celeris import modelmorph as mm

DISPLAY = (8.0, 10.0, 19.2)                 # the modes' shown resolutions (the third one does not reproduce)
SD = (1.0, 0.8, 0.3)


def _modes_project(tmp_path, n=16):
    """A Modes3D job with three modes on 16^3 maps (summary as modes.py writes it) and its consensus."""
    from celeris.project import Project
    rng = np.random.default_rng(0)
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(note="synthetic"), [], "demo")
    prj.set_status(ex, "finished", dict(particles=0))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "consensus")
    mean = rng.normal(size=(n, n, n)).astype(np.float32)
    prj.write_mrc(ref.out("map.mrc"), mean, 2.0)
    prj.set_status(ref, "finished", dict(resolution_a=8.0, sym="C1"))
    v = prj.new_job("Modes3D", dict(method="covariance", n_modes=3, filter_res_a=8.0, sym="C1", particles=ex.id,
                                    poses=ref.id, mask=None), [ex, ref], "K3")
    prj.write_mrc(v.out("mean.mrc"), mean, 2.0)
    for k in range(3):
        u = rng.normal(size=(n, n, n))
        prj.write_mrc(v.out(f"mode_{k + 1:02d}.mrc"), (u / np.linalg.norm(u)).astype(np.float32), 2.0)
    prj.set_status(v, "finished", dict(n_modes=3, filter_res_a=8.0, modes=[
        dict(mode=k + 1, sd=SD[k], sd_rel_mean=0.05, half_cc=(0.98, 0.89, 0.54)[k], display_res_a=DISPLAY[k])
        for k in range(3)]))
    return prj, v


def test_path_frames_take_the_resolution_of_the_modes_they_move_along(tmp_path):
    from celeris import modes as md
    prj, v = _modes_project(tmp_path)
    # a path through five bins' means: along mode 1, bending on mode 2, a little wander on mode 3 (span 0.6 sd, but
    # 0.6 x 0.3 of density change against mode 1's 3.0 x 1.0)
    pj = md.mode_maps_job(prj, v.id, md.ModeMapsSettings(kind="path", path="-1.5 0.6 0.3; 0 -0.6 -0.3; 1.5 0.6 0.3",
                                                         n_frames=11))
    md.run_mode_maps(prj, pj, log=lambda *a: None)
    fr = mm.frames_of(prj, pj.id, mm.ModelMorphSettings())
    assert np.ptp(fr["z"][:, 2]) > mm.PATH_MOVE_SD                   # mode 3 is touched ...
    assert mm.moved_modes(prj.summary_of(v), fr["z"]) == [0, 1]       # ... but the frames move along modes 1 and 2
    assert fr["res_a"] == DISPLAY[1], fr["res_a"]                     # 10 A, not mode 3's 19.2 A
    assert "(1, 2)" in fr["res_source"]
    # a path along mode 3 alone is fitted at its resolution; a straight path along mode 1 at mode 1's
    vs = prj.summary_of(v)
    z3 = np.zeros((5, 3))
    z3[:, 2] = np.linspace(-2, 2, 5)
    assert mm.moved_modes(vs, z3) == [2] and mm._moved_res(vs, z3, 8.0) == DISPLAY[2]
    z1 = np.zeros((5, 3))
    z1[:, 0] = np.linspace(-2, 2, 5)
    z1[:, 2] = 1e-3                                                    # (a constant offset moves nothing)
    assert mm.moved_modes(vs, z1) == [0] and mm._moved_res(vs, z1, 8.0) == DISPLAY[0]
    # a short path (no mode spans PATH_MOVE_SD): the mode that moves it most
    zs = np.zeros((3, 3))
    zs[:, 1] = [0.0, 0.05, 0.1]
    assert mm.moved_modes(vs, zs) == [1]


def _chain(n=60, step=3.8):
    """One atom per residue on a gentle zigzag along x, bodies 0 (first half) and 1."""
    i = np.arange(n)
    P = np.stack([i * step * 0.95, np.where(i % 2, 1.2, -1.2), np.zeros(n)], 1)
    lab = (i >= n // 2).astype(int)
    return P, lab


def _turn(P, sel, piv, deg, axis=(0.0, 0.0, 1.0)):
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    Q = P.copy()
    Q[sel] = (P[sel] - piv) @ R.T + piv
    return Q


def test_rigid_stage_guard_undoes_moves_that_break_the_model():
    P, lab = _chain()
    h = len(P) // 2
    # a turn of the second body about the hinge (the last residue of the first): kept
    Q = _turn(P, lab == 1, P[h - 1], 12.0)
    stretch = abs(np.linalg.norm(Q[h] - Q[h - 1]) - np.linalg.norm(P[h] - P[h - 1]))
    assert stretch < 1e-6 and mm.rigid_break(stretch, P, Q, lab) is None
    # the second body pushed onto the first (bodies piled into the densest part): undone however the fit rose
    Q = P.copy()
    Q[lab == 1] = P[lab == 0] + [0.5, 0.3, 0.0]
    why = mm.rigid_break(0.5, P, Q, lab)
    assert why is not None and "pushed into another body" in why
    # the bodies pulled apart: a link stretched past LINK_BREAK_A
    why = mm.rigid_break(mm.LINK_BREAK_A + 4.0, P, P + 0.0, lab)
    assert why is not None and "stretched" in why
    # a few residues brushing another body's (an interface turned against its neighbour) are not a broken model
    Q = P.copy()
    Q[h:h + 2] = P[h - 3:h - 1] + [0.4, 0.0, 0.0]
    assert mm.rigid_break(1.0, P, Q, lab) is None


def test_chain_breaks_count_neighbours_pulled_apart():
    n = 20
    P, _ = _chain(n)
    res = dict(idx=np.arange(n), poly=np.ones(n, bool), chain=np.array(["A"] * 10 + ["B"] * 10))
    adj = mm.adjacent_pairs(res, P)
    assert len(adj[0]) == n - 2                                       # (no pair across the chains)
    assert mm.chain_breaks(P, res, adj) == 0
    Q = P.copy()
    Q[5] += [3.0, 0.0, 0.0]                                           # pulled 3 A from residue 4 (towards residue 6)
    assert mm.chain_breaks(Q, res, adj) == 1
    Q = P.copy()
    Q[10:] += [0.0, 30.0, 0.0]                                        # a whole chain moved: no break
    assert mm.chain_breaks(Q, res, adj) == 0


def test_a_frame_whose_fit_failed_is_named_in_a_warning():
    good = dict(chain_breaks=0, angle_rmsd=1.3)
    hist = [dict(good, frame=1, start=0),
            dict(good, frame=0, start=1),
            dict(frame=2, start=-1, chain_breaks=0, angle_rmsd=1.1, cc_mask=0.45, cc_mask_input=0.81),   # the anchor
            dict(frame=3, start=2, chain_breaks=3, angle_rmsd=5.8),
            dict(good, frame=4, start=3)]
    quality = [dict(cc_mask=0.8, cc_mask_atom_radius=0.7)] * 4 + [dict(cc_mask=0.2, cc_mask_atom_radius=0.12)]
    failed = mm.fit_failures(hist, quality)
    assert [x["frame"] for x in failed] == [3, 4, 5], failed
    assert any("unfitted model" in r for r in failed[0]["reasons"])
    assert any("chain broken at 3 places" in r for r in failed[1]["reasons"])
    assert any("bond angles 5.8" in r for r in failed[1]["reasons"])
    assert any("CC_mask 0.12" in r for r in failed[2]["reasons"])
    w = mm.failure_warning(failed)
    assert w.startswith("the fit failed in frames 3 (") and "5 (" in w
    # a good morph: nothing to say
    ok = [dict(good, frame=f, start=f - 1) for f in range(3)]
    ok[0].update(start=-1, cc_mask=0.8, cc_mask_input=0.6)
    assert mm.fit_failures(ok, [dict(cc_mask=0.8, cc_mask_atom_radius=0.7)] * 3) == []
    assert mm.failure_warning([]) is None
