# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D pose marginalisation (marginalize, marginal_pose; CPU, ~2 min) on the simulated tilt series of
test_tomo_refine.py.

On a real tube set every local refinement from a good start lost (another program's poses, map 8.94 A in the
reference's mask; the plain local search 9.38 A): the local grid's step was about one per-particle standard error, so
the best of the 27 x 27 grid points was mostly the particle's own noise, every particle moved in every iteration and
the poses walked away from the start. Here noisy particles started at their true poses walk the same way with hard
assignment; with each particle's images inserted at its pose posterior and the posterior mean carried on they stay.
The phantom runs follow tests/test_tomo_refine_local_search.py.

    pytest -q tests/test_tomo_refine_marginal.py
"""
import mrcfile
import numpy as np
import pytest
import torch

import test_tomo_refine as T
from celeris import abinitio as ab
from celeris import tomo_pick as tk
from celeris import tomo_refine as tf
from celeris import tomo_refine_run
from celeris import tomojobs
from celeris.tomo_extract import TomoParticles


def _runs(tmp, noise, start, arms, n_iter, frame=True, seed=1, step=0.0):
    """TomoRefine3D per arm (extra settings) on simulated particles started at start(Mp_true, rng): median angle
    error to the truth per arm (in each half set's own frame when frame: a half map may turn a little as a whole),
    the histories and the poses tables."""
    rng = np.random.default_rng(3)
    star, X, sub, part, vmap = T.simulate(tmp, seed=seed, noise=noise)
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
    err, hist, tabs = {}, {}, {}
    for name, extra in arms.items():
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
            sym="C1", n_iter=n_iter, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False,
            mask="none", step_start_deg=step, **extra))
        s = reg["TomoRefine3D"].run(P, j)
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
        hist[name] = s
        tabs[name] = q
    return err, hist, tabs


def test_rotvec_round_trip():
    R = torch.as_tensor(T.small_rotations(20, 7.0, np.random.default_rng(1)), dtype=torch.float32)
    v = tf.rotvec_deg(R)
    assert torch.allclose(v.norm(dim=1), torch.full((20,), 7.0), atol=1e-3)
    assert torch.allclose(tf.exp_rotvec_deg(v), R, atol=1e-5)
    assert torch.allclose(tf.rotvec_deg(torch.eye(3)[None]), torch.zeros(1, 3), atol=1e-6)


def test_local_posterior_peaked_flat_and_masked():
    """One grid point far above the others: mean there, width 0, one effective point; a flat score: mean at the
    centre, the support's mass K / J; points outside the origin limit (-inf) carry nothing."""
    J, Sn = 27, 27
    rv = tf.rotvec_deg((ab.rotz(torch.tensor([-1.0, 0.0, 1.0]))[:, None] @ ab.local_rotations(1.0, 1)[None])
                       .reshape(-1, 3, 3))
    g1 = torch.tensor([-1.0, 0.0, 1.0]) * 1.5
    sg = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
    ll = torch.zeros(2, J, Sn)
    ll[0, 5, 7] = 100.0
    ll[1, :, 0] = -float("inf")
    q = tf.local_posterior(ll, rv, sg, 4)
    assert torch.allclose(q["mean_rot"][0], rv[5], atol=1e-4) and torch.allclose(q["mean_off"][0], sg[7], atol=1e-4)
    assert float(q["sd_rot"][0]) < 1e-3 and float(q["sd_off"][0]) < 1e-3 and float(q["ess"][0]) == pytest.approx(1.0)
    assert int(q["j"][0, 0]) == 5 and float(q["w"][0, 0, 7]) == pytest.approx(1.0)
    assert torch.allclose(q["mean_rot"][1], torch.zeros(3), atol=1e-4)
    assert float(q["mass"][1]) == pytest.approx(4 / 27, rel=1e-4)
    assert float(q["w"][1, :, 0].abs().max()) == 0.0 and float(q["w"][1].sum()) == pytest.approx(1.0, rel=1e-5)
    # the score is half the log-likelihood: the default temperature (tf 1) is T = 2 against the full one
    two = torch.zeros(1, J, Sn)
    two[0, 13, 13], two[0, 14, 13] = 1.0, 0.0
    w = tf.local_posterior(two, rv, sg, 27)["p"][0]
    assert float(w[13, 13] / w[14, 13]) == pytest.approx(np.e, rel=1e-4)


def test_backproject_support_is_insertion_at_those_poses(tmp_path):
    """A support of one rotation and one origin offset (weight 1) inserts exactly what backproject inserts at that
    pose; split 0.3 / 0.7 over two offsets it is the weighted sum of the two insertions (num and den)."""
    star, X, sub, part, vmap = T.simulate(tmp_path, seed=2, noise=1.0)
    n = len(X)
    P, reg, j3 = T.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    S = tf.TomoSet.load(P, j3.id, dev="cpu")
    b, dev = S.c, torch.device("cpu")
    rng = np.random.default_rng(0)
    Dr = torch.as_tensor(T.small_rotations(S.n, 2.0, rng), dtype=torch.float32)
    d1 = torch.as_tensor(rng.normal(0, 3, (S.n, 3)), dtype=torch.float32)
    d2 = torch.as_tensor(rng.normal(0, 3, (S.n, 3)), dtype=torch.float32)

    def acc(**kw):
        vols = [ab.Volume(b, dev, pad=2, spectrum=False) for _ in (0, 1)]
        tf.backproject(S, vols, b, b / 2 - 1, dev, **kw)
        return [v.acc.clone() for v in vols]
    Mp_k = Dr @ S.Mp
    ref1 = acc(Mp=Mp_k, off=S.off + d1)
    ref2 = acc(Mp=Mp_k, off=S.off + d2)
    dO = torch.zeros(S.n, 2, 3)
    dO[:, 0], dO[:, 1] = d1, d2
    one = acc(support=dict(D=Dr[:, None], dO=dO, w=torch.tensor([1.0, 0.0]).expand(S.n, 1, 2).clone()))
    mix = acc(support=dict(D=Dr[:, None], dO=dO, w=torch.tensor([0.3, 0.7]).expand(S.n, 1, 2).clone()))
    for h in (0, 1):
        sc = float(ref1[h].abs().max())
        assert float((one[h] - ref1[h]).abs().max()) < 1e-4 * sc
        assert float((mix[h] - (0.3 * ref1[h] + 0.7 * ref2[h])).abs().max()) < 1e-4 * sc


def test_noisy_true_start_kept_by_marginalisation(tmp_path):
    """Noisy particles started at their true poses, a 2 deg step about the posterior's own width (its sd on the grid
    ~1.5 deg): hard assignment walks them away (median 6.7 deg in each half's frame), as on the tube set; with the
    posterior over the whole local grid inserted and its mean carried on they stay (1.3 deg). With the best grid
    point carried on (marginal_pose map: 5.3 deg) or a support of 4 rotations (4.0 deg) they walk. The poses table
    holds the posterior's width."""
    err, out, tabs = _runs(tmp_path, T.NOISY, lambda M, rng: M, {
        "hard": {}, "mean": dict(marginalize=27), "map": dict(marginalize=27, marginal_pose="map"),
        "m4": dict(marginalize=4)}, 6, step=2.0)
    assert err["hard"] > 4.0, err
    assert err["mean"] < 2.0, err
    assert err["map"] > 2.0 * err["mean"] and err["m4"] > 2.0 * err["mean"], err
    h = out["mean"]["history"]
    assert all("marginal" in r for r in h) and not any("marginal" in r for r in out["hard"]["history"])
    assert 1.0 < h[0]["marginal"]["rot_sd_deg"] < 2.0
    assert out["mean"]["marginal"]["rotations"] == 27 and out["mean"]["marginal"]["pose"] == "mean"
    q = tabs["mean"]
    assert {"pose_sd_deg", "origin_sd_a", "marginal_mass"} <= set(q)
    assert float(np.median(q["pose_sd_deg"])) > 0.1 and np.allclose(q["marginal_mass"], 1.0, atol=1e-4)
    assert "pose_sd_deg" not in tabs["hard"]


def test_marginal_poses_recovered_from_an_offset_start(tmp_path):
    """Clean particles started 3 deg off come back with marginalisation as with hard assignment, whether the
    support is the whole grid or its 4 best rotations."""
    err, _, _ = _runs(tmp_path, 1.0, lambda M, rng: T.small_rotations(len(M), 3.0, rng) @ M, {
        "hard": {}, "m27": dict(marginalize=27), "m4": dict(marginalize=4)}, 8)
    assert err["hard"] < 1.0 and err["m27"] < 1.0 and err["m4"] < 1.0, err


def test_settings_refused():
    with pytest.raises(ValueError):
        tf.check_combinations(tf.TomoRefine3DSettings(marginalize=-1))
    with pytest.raises(ValueError):
        tf.check_combinations(tf.TomoRefine3DSettings(marginalize=4, marginal_pose="best"))
    with pytest.raises(ValueError):
        tf.check_combinations(tf.TomoRefine3DSettings(marginal_pose="map"))
    with pytest.raises(ValueError):
        tf.check_combinations(tf.TomoRefine3DSettings(marginalize=4, helical_rise_a=4.7, helical_twist_deg=-1.0))
    tf.check_combinations(tf.TomoRefine3DSettings(marginalize=27, marginal_pose="map"))


def test_local_shifts_measured_at_the_origin_carried_on(tmp_path, monkeypatch):
    """With marginal_pose mean and local motion the shifts are measured against the model at the origin carried on
    (the posterior mean), not at the best grid point: a mean put 1.2 A per axis off the best point every iteration
    (the particles' true origins at the best point) is pulled back to the truth by the absorbed shifts. Measured at
    the best grid point instead, the shifts would keep that offset (the origins end 2.2 A off, here 0.4 A)."""
    real = tf.local_posterior
    d = torch.tensor([1.2, 1.2, 1.2])

    def off_mean(ll, rv, sg, keep, tf_=1.0):
        q = real(ll, rv, sg, keep, tf_)
        q["mean_off"] = sg[ll.reshape(len(ll), -1).argmax(1) % len(sg)] + d.to(sg.device)
        return q
    monkeypatch.setattr(tf, "local_posterior", off_mean)
    monkeypatch.setattr(tomo_refine_run, "local_posterior", off_mean)    # (refine reads its module's binding)
    star, X, sub, part, vmap = T.simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    P, reg, j3 = T.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(T._lp(vmap, 20.0).astype(np.float32))
        m.voxel_size = T.APIX
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
        sym="C1", n_iter=2, res_start_a=20.0, reference_map=ref, diameter_a=150.0, sharpen=False, mask="none",
        step_start_deg=1.0, marginalize=27, local_radius_a=10.0, hold_centre=False))
    reg["TomoRefine3D"].run(P, j)
    S = tf.TomoSet.load(P, j.id, dev="cpu")
    o = S.off.norm(dim=1)
    assert float(o.median()) < 0.7, o


def test_combinations_with_the_local_search_controls():
    """The held-out rule confirms one move, the posterior replaces it: refused together; so is subpixel_rotation
    with the posterior mean carried on (already between grid points). With the best grid point carried on,
    subpixel_rotation refines that rotation; the start priors and align_lo_a combine."""
    for kw in (dict(marginalize=27, step_rule="heldout"),
               dict(marginalize=27, step_rule="heldout", heldout_from_a=10.0),
               dict(marginalize=27, subpixel_rotation=True)):
        with pytest.raises(ValueError):
            tf.check_combinations(tf.TomoRefine3DSettings(**kw))
    for kw in (dict(marginalize=27, marginal_pose="map", subpixel_rotation=True),
               dict(marginalize=4, sigma_angle_deg=0.5, sigma_origin_a=1.0), dict(marginalize=27, align_lo_a=20.0)):
        tf.check_combinations(tf.TomoRefine3DSettings(**kw))


def test_held_iterations_have_no_posterior_and_map_takes_subpixel_rotation(tmp_path):
    """Iterations align_lo_a holds (band coarser than 5 A) keep the poses exactly, as without marginalisation, and
    record no posterior; with the best grid point carried on and subpixel_rotation, clean particles 3 deg off come
    back."""
    err, out, _ = _runs(tmp_path, 1.0, lambda M, rng: T.small_rotations(len(M), 3.0, rng) @ M, {
        "hold": dict(marginalize=27, align_lo_a=5.0)}, 2, frame=False)
    assert err["hold"] == pytest.approx(3.0, abs=0.05), err
    assert all(h["moved"] == 0 and "marginal" not in h for h in out["hold"]["history"])
    err, _, _ = _runs(tmp_path / "b", 1.0, lambda M, rng: T.small_rotations(len(M), 3.0, rng) @ M, {
        "map_sub": dict(marginalize=27, marginal_pose="map", subpixel_rotation=True)}, 8)
    assert err["map_sub"] < 1.0, err


def test_refine_refuses_the_combinations_itself(tmp_path):
    """refine() called directly (not through a job) refuses what check_combinations refuses."""
    star, X, sub, part, vmap = T.simulate(tmp_path, seed=2, noise=1.0)
    P, reg, j3 = T.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    S = tf.TomoSet.load(P, j3.id, dev="cpu")
    start = torch.zeros((S.c,) * 3)
    for kw, msg in ((dict(marginalize=27, step_rule="heldout"), "heldout"),
                    (dict(marginalize=27, subpixel_rotation=True), "subpixel_rotation"),
                    (dict(marginalize=-1), "marginalize -1")):
        with pytest.raises(ValueError, match=msg):
            tf.refine(S, start, n_iter=2, diameter_a=150.0, dev=torch.device("cpu"), log=lambda *a: None, **kw)


def test_summary_keeps_the_posterior_when_the_last_search_is_held(tmp_path, monkeypatch):
    """A searched, marginalised iteration then one align_lo_a holds (its alignment band made coarser here): the
    summary's posterior medians are the searched iteration's, beside its per-particle widths."""
    real = tf.ab.resolution_from_fsc
    calls = []

    def coarse_second(fsc, box_a, rule=None, **kw):
        r = real(fsc, box_a, rule=rule, **kw) if rule is not None else real(fsc, box_a, **kw)
        if rule == "first_below":
            calls.append(r)             # (the first: the second search's band)
            return 60.0
        return r
    monkeypatch.setattr(tf.ab, "resolution_from_fsc", coarse_second)
    _, out, tabs = _runs(tmp_path, 1.0, lambda M, rng: M, {"x": dict(marginalize=27, align_lo_a=20.0)}, 2,
                         frame=False)
    h = out["x"]["history"]
    assert "marginal" in h[0] and "marginal" not in h[1] and h[1]["moved"] == 0, h
    m = out["x"]["marginal"]
    assert {k: m[k] for k in h[0]["marginal"]} == h[0]["marginal"], m
    assert "pose_sd_deg" in tabs["x"]


def test_start_prior_enters_the_posterior(tmp_path):
    """sigma_angle_deg with marginalize: the prior is in the score the posterior is taken from, so a tight one
    narrows the posterior's rotation width."""
    _, out, _ = _runs(tmp_path, T.NOISY, lambda M, rng: M, {
        "free": dict(marginalize=27), "prior": dict(marginalize=27, sigma_angle_deg=0.5)}, 2, step=2.0)
    a, b = out["free"]["marginal"]["rot_sd_deg"], out["prior"]["marginal"]["rot_sd_deg"]
    assert b < 0.7 * a, (a, b)
