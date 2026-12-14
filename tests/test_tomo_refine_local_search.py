# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D's local search controls (CPU, ~1.5 min): step_rule heldout, the pose priors about the start
(sigma_angle_deg / sigma_origin_a), subpixel_rotation and align_lo_a, on the simulated tilt series of
test_tomo_refine.py.

On a real tube set, every local refinement from a good start (another program's poses, map at 8.94 A) moved the
particles a median 4.4 deg / 8-10 A and lost 0.45 A: the grid step was one per-particle standard error, so every
particle took a noise maximum of the 27 x 27 grid in every iteration and the step-halving rule (< 30 % moved) never
fired. The same happens here with noisy particles started at their true poses; held-out confirmation of each move, or
priors about the start, keep them there, and neither stops particles started 5 deg off from coming back.

    pytest -q tests/test_tomo_refine_local_search.py
"""
import mrcfile
import numpy as np
import pytest
import torch

import test_tomo_refine as T
from celeris import tomo_pick as tk
from celeris import tomo_refine as tf
from celeris import tomojobs
from celeris.tomo_extract import TomoParticles


def _runs(tmp, noise, start, arms, n_iter, frame=True):
    """TomoRefine3D per arm (extra settings) on simulated particles started at start(Mp_true, rng); median angle
    error to the truth per arm, in each half set's own frame (frame: each half map may turn a little as a whole - the
    gold standard ties nothing to the start once a half is rebuilt from its particles) or as is, and the histories."""
    rng = np.random.default_rng(3)
    star, X, sub, part, vmap = T.simulate(tmp, seed=1, noise=noise)
    n = len(X)
    Mp_true = tk.matrices(part)
    Mp_start = start(Mp_true, rng)
    P, reg, j3 = T.project_with_stacks(tmp, X, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    ref = str(tmp / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(T._lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = T.APIX
    tp = TomoParticles.load(P, j3.id)
    k = {int(u): i for i, u in enumerate(tp.particles["uid"])}
    err, hist = {}, {}
    _runs.jobs = (P, {})
    for name, extra in arms.items():
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
            sym="C1", n_iter=n_iter, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False,
            mask="none", **extra))
        s = reg["TomoRefine3D"].run(P, j)
        _runs.jobs[1][name] = j.id
        q = tf.read_poses(P, j.id)
        truth = (np.asarray(tp.particles["number"]) - 1)[np.array([k[int(u)] for u in q["uid"]])]
        Mp = tk.matrices(np.c_[q["rot"], q["tilt"], q["psi"]])
        e = np.zeros(len(truth))
        half = np.asarray(q["half"])
        for h in (0, 1):
            sel = half == h
            G = np.eye(3)
            if frame:
                u, _, vt = np.linalg.svd(np.einsum("nji,njk->nik", Mp_true[truth][sel], Mp[sel]).mean(0))
                G = u @ vt
            e[sel] = T.angle_deg(Mp[sel], Mp_true[truth][sel] @ G)
        err[name] = float(np.median(e))
        hist[name] = s["history"]
    return err, hist


def test_heldout_split_alternates_dose_ranks():
    """Each particle's images split by dose rank (even / odd), whatever their order in the stack."""
    class S:
        pass
    S.dose = torch.tensor([9.0, 3.0, 6.0, 0.0, 5.0, 1.0, 2.0])     # particle 0: 4 images, particle 1: 3
    S.pid = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    S.start = np.array([0, 4, 7])
    got = tf.heldout_split(S).tolist()
    # particle 0: doses 9 3 6 0 -> ranks 3 1 2 0; particle 1: 5 1 2 -> ranks 2 0 1
    assert got == [False, False, True, True, True, True, False]


def test_heldout_gain_confirms_shared_peaks_only():
    """A peak both image sets see is confirmed (gain > 0); a peak one set alone holds, the other set rates below the
    centre (gain < 0)."""
    c = 4
    shared = torch.zeros(1, 9)
    shared[0, 7] = 2.0
    g = tf.heldout_gain(shared, shared, shared, shared, c)
    assert float(g[0]) == pytest.approx(4.0)
    a = torch.zeros(1, 9)
    a[0, 7] = 2.0                                  # set A's noise peak
    b = torch.zeros(1, 9)
    b[0, 7] = -1.0                                 # set B: worse there than at the centre
    b[0, 1] = 0.5                                  # ... and its own noise peak, which A rates below the centre
    a[0, 1] = -0.5
    g = tf.heldout_gain(a, b, a, b, c)
    assert float(g[0]) == pytest.approx(-1.0 - 0.5)


def test_pose_angle_and_start_prior_units():
    R = torch.as_tensor(T.small_rotations(5, 2.0, np.random.default_rng(0)), dtype=torch.float32)
    I = torch.eye(3).expand(5, 3, 3)
    assert torch.allclose(tf.pose_angle_deg(I, R), torch.full((5,), 2.0), atol=1e-3)
    # the score is half the log-likelihood: the prior's log density enters halved, as the tilt prior
    assert float(tf.start_log_prior(torch.tensor(2.0), 1.0)) == pytest.approx(float(tf.tilt_log_prior(2.0, 1.0)))


def test_noisy_true_start_kept_by_heldout_rule_and_by_priors(tmp_path):
    """Noisy particles started at their true poses: every particle takes its best grid point (step_rule moved) and
    they walk ~9 deg away; with held-out confirmation (step_rule heldout) or priors about the start (1 deg / 2 A)
    they stay within ~1 deg (in each half's frame). The held-out gain is in the history."""
    err, hist = _runs(tmp_path, T.NOISY, lambda M, rng: M, {
        "moved": {}, "heldout": dict(step_rule="heldout"), "prior": dict(sigma_angle_deg=1.0, sigma_origin_a=2.0)}, 6)
    assert err["moved"] > 4.0, err
    assert err["heldout"] < 1.5 and err["prior"] < 1.5, err
    assert all("heldout_gain" in h for h in hist["heldout"]) and not any("heldout_gain" in h for h in hist["moved"])
    assert hist["heldout"][0]["moved"] < 0.5 * hist["moved"][0]["moved"] or hist["moved"][0]["moved"] == 0


def test_heldout_rule_still_brings_an_offset_start_back(tmp_path):
    """Clean particles started 5 deg off: the held-out images confirm the moves, and the poses come back as with
    step_rule moved (to ~0.5 deg); so does a high-passed band (align_lo_a 40 A)."""
    err, _ = _runs(tmp_path, 1.0, lambda M, rng: T.small_rotations(len(M), 5.0, rng) @ M, {
        "moved": {}, "heldout": dict(step_rule="heldout"), "hp": dict(align_lo_a=40.0)}, 8)
    assert err["moved"] < 1.0 and err["heldout"] < 1.0 and err["hp"] < 1.0, err


def test_subpixel_rotation_between_grid_points(tmp_path):
    """Particles 0.5 deg off (random axes) on a 1 deg grid that never halves: the grid alone can only stay or
    overshoot (error 0.5 deg); the parabola along each of its rotation axes takes them closer."""
    err, _ = _runs(tmp_path, 0.05, lambda M, rng: T.small_rotations(len(M), 0.5, rng) @ M, {
        "grid": dict(step_start_deg=1.0, min_step_deg=1.0),
        "sub": dict(step_start_deg=1.0, min_step_deg=1.0, subpixel_rotation=True)}, 2, frame=False)
    assert err["grid"] > 0.45 and err["sub"] < 0.4, err


def test_settings_refused_or_checked():
    """heldout_from_a only with step_rule heldout; an unknown step_rule refused."""
    s = tf.TomoRefine3DSettings(heldout_from_a=10.0)
    with pytest.raises(ValueError):
        tf.check_combinations(s)
    with pytest.raises(ValueError):
        tf.check_combinations(tf.TomoRefine3DSettings(step_rule="best"))
    tf.check_combinations(tf.TomoRefine3DSettings(step_rule="heldout", heldout_from_a=10.0))


def test_band_coarser_than_align_lo_keeps_poses(tmp_path):
    """An alignment band that ends coarser than align_lo_a (here 5 A against a 25 A start) leaves nothing to search:
    the poses are kept in those iterations (a run on a tube set stopped there with an error in its first
    iteration), and the step does not halve meanwhile."""
    err, hist = _runs(tmp_path, 1.0, lambda M, rng: T.small_rotations(len(M), 3.0, rng) @ M,
                      {"x": dict(align_lo_a=5.0)}, 2, frame=False)
    assert err["x"] == pytest.approx(3.0, abs=0.05), err
    assert all(h["moved"] == 0 for h in hist["x"]) and hist["x"][1]["step"] == hist["x"][0]["step"]


def test_noise_update_keeps_the_coarse_shells():
    """A high-passed band (align_lo_a) measures no shell below it: those keep their earlier noise power instead of
    the band edge's; unmeasured shells past the band take the edge's value, as before."""
    old = torch.arange(10, dtype=torch.float32) + 100.0
    rc = torch.zeros(10)
    rp = torch.zeros(10)
    rc[3:7] = 1.0
    rp[3:7] = torch.tensor([5.0, 4.0, 3.0, 2.0])
    new = tf.noise_update(old, rp, rc)
    assert new[:3].tolist() == old[:3].tolist()
    assert new[3:7].tolist() == [5.0, 4.0, 3.0, 2.0]
    assert new[7:].tolist() == [2.0, 2.0, 2.0]


def test_heldout_gain_needs_both_image_sets():
    """A particle with one tilt image has an empty held-out set: its own set's best point is not confirmed by
    anything, so it keeps its pose (gain -inf), whatever its one image prefers."""
    c = 4
    a = torch.zeros(2, 9)
    a[:, 0] = 2.0                                  # the one image's best: the grid's first point
    b = torch.zeros(2, 9)                          # the empty set: all zeros, argmax the first point
    g = tf.heldout_gain(a, b, a, b, c)
    assert float(g[0]) > 0                         # (without the check the move would pass)
    g = tf.heldout_gain(a, b, a, b, c, torch.tensor([False, True]))
    assert g[0] == -float("inf") and float(g[1]) > 0


def test_priors_and_subpixel_rotation_refused_where_unused():
    for kw in (dict(sigma_angle_deg=1.0, global_iters=2), dict(sigma_origin_a=2.0, global_iters=2),
               dict(sigma_angle_deg=1.0, helical_rise_a=4.7, helical_twist_deg=-1.0),
               dict(subpixel_rotation=True, n_local=0)):
        with pytest.raises(ValueError):
            tf.check_combinations(tf.TomoRefine3DSettings(**kw))
    tf.check_combinations(tf.TomoRefine3DSettings(sigma_angle_deg=1.0, sigma_origin_a=2.0, subpixel_rotation=True))


def test_held_band_runs_no_local_motion(tmp_path):
    """While the alignment band ends coarser than align_lo_a the poses are kept, and local motion waits too: no
    per-image shifts and no origin moves (local motion's cross-correlations would be on the coarse band)."""
    err, hist = _runs(tmp_path, 1.0, lambda M, rng: M, {"x": dict(align_lo_a=5.0, local_radius_a=2000.0)}, 2,
                      frame=False)
    P, ids = _runs.jobs
    S = tf.TomoSet.load(P, ids["x"], dev="cpu")
    assert float(S.ishift.abs().max()) == 0.0
    assert float(S.off.abs().max()) < 1e-4
    assert all(h["moved"] == 0 for h in hist["x"])


def test_heldout_band_and_origin_prior_on_noisy_true_starts(tmp_path):
    """Noisy particles started at their true poses and origins: the held-out rule scored on the finer shells only
    (heldout_from_a 20 A) still holds most of them (3.0 deg against 8.8 with every best point taken; the whole band
    0.8 deg: fewer shells, a noisier confirmation); the origin prior alone (sigma_origin_a 1 A) keeps the origins
    near their start (median 0.9 A against 4.5 A)."""
    err, hist = _runs(tmp_path, T.NOISY, lambda M, rng: M, {
        "moved": {}, "ho": dict(step_rule="heldout"), "ho_fine": dict(step_rule="heldout", heldout_from_a=20.0),
        "origin": dict(sigma_origin_a=1.0)}, 6)
    P, ids = _runs.jobs
    off = {k: float(np.median(np.linalg.norm(np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]], axis=1)))
           for k, q in ((k, tf.read_poses(P, ids[k])) for k in ids)}
    assert err["ho_fine"] < 0.5 * err["moved"], err
    assert [h["heldout_gain"] for h in hist["ho_fine"]] != [h["heldout_gain"] for h in hist["ho"]]
    assert off["origin"] < 0.3 * off["moved"], off
