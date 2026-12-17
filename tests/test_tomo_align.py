# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series alignment on a simulated tilt series of known tilt axis and shifts: the coarse stretch correlation, the
fiducial tracker and the patch tracker must recover them (shifts compared up to the gauge: a 3D move of the volume)."""
from typing import Any
from dataclasses import replace

import numpy as np
import pytest
import torch

from celeris import tomo_align as ta
from celeris.tomo_io import tilt_matrices

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
TRUE_PSI = 85.7


@pytest.fixture(scope="module")
def series():
    vol, beads = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    rng = np.random.default_rng(3)
    sh = rng.normal(0, 40, (len(TILTS), 2))
    sh[np.argmin(np.abs(TILTS))] = 0
    ims, A = tilt_series(vol, APIX, TILTS, TRUE_PSI, sh, (240, 240), noise=0.5)
    return ims, A, sh


def _shift_rms(A, s, truth):
    _, diff = ta.gauge_difference(A, s, truth)
    return float(np.sqrt((diff ** 2).sum(1).mean()))


@pytest.mark.parametrize("sparse", [False, True])
def test_bundle_adjustment_exact(monkeypatch, sparse):
    monkeypatch.setenv("CELERIS_TOMO_AXIS_CURVE", "0")
    rng = np.random.default_rng(0)
    T = len(TILTS)
    P = rng.uniform(-500, 500, (20, 3)) * [1, 1, 0.3]
    sh = rng.normal(0, 40, (T, 2))
    A = tilt_matrices(np.zeros(T), TILTS, np.full(T, TRUE_PSI))
    u = np.einsum("tij,mj->tmi", A[:, :2], P) + sh[:, None] + rng.normal(0, 1.0, (T, 20, 2))
    obs = np.array([[m, t, *u[t, m]] for t in range(T) for m in range(20)])
    if sparse:
        obs = obs[rng.random(len(obs)) < 0.7]
    obs[::37, 2] += 300.0                                   # outliers: dropped
    sol = ta.bundle_adjust(obs, TILTS, 85.0, 20, int(np.argmin(np.abs(TILTS))))
    assert abs(sol.psi - TRUE_PSI) < 0.15
    assert _shift_rms(A, sol.shifts, sh) < 1.0
    assert (~sol.used[::37]).all()
    assert abs(sol.points[:, 2].mean()) < 1e-6 and np.allclose(sol.shifts[np.argmin(np.abs(TILTS))], 0, atol=1e-6)

    monkeypatch.delenv("CELERIS_TOMO_AXIS_CURVE", raising=False)
    fast = ta.bundle_adjust(obs, TILTS, 85.0, 20, int(np.argmin(np.abs(TILTS))))
    assert fast.history == sol.history and fast.psi == sol.psi
    for key in ("points", "shifts", "resid", "used"):
        np.testing.assert_array_equal(getattr(fast, key), getattr(sol, key))


def test_axis_search_reuses_fit_and_preserves_flat_ties() -> None:
    calls = []

    def objective(psi: float) -> Any:
        calls.append(psi)
        return 5 + np.sin(np.deg2rad(psi - 47.)) ** 2

    expected = ta._search_axis(objective, 45., 5., False)
    calls.clear()
    assert ta._search_axis(objective, 45., 5., True) == expected
    assert len(calls) < 30
    flat = lambda psi: 1.
    assert ta._search_axis(flat, 45., 5., True) == ta._search_axis(flat, 45., 5., False)


def test_align_fiducials(series):
    ims, A, sh = series
    r = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0, ta.TomoAlignSettings(apix=APIX, fiducial_nm=10.0),
                             angle_sigma_deg=0.0)
    assert _shift_rms(A, r.coarse, sh) < 15.0               # coarse stretch correlation
    assert abs(r.psi - TRUE_PSI) < 0.3
    assert _shift_rms(A, r.shifts, sh) < 2.0
    assert r.info["landmarks"] >= 12
    assert np.mean(r.resid[r.used]) < 3.0


def test_align_patches(series):
    ims, A, sh = series
    r = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0,
                             ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_method="landmarks", patch_a=400.0, n_landmarks=40))
    assert abs(r.psi - TRUE_PSI) < 0.5
    assert _shift_rms(A, r.shifts, sh) < 4.0


def test_bundle_per_tilt_angles():
    """Per-tilt tilt-axis / tilt-angle errors (0.3 deg rms) recovered by refine_tilt_angles; without them nothing
    changes (the prior keeps the angles at the global solution)."""
    T = len(TILTS)
    ref = int(np.argmin(np.abs(TILTS)))
    for sd in (0.0, 0.3):
        rng = np.random.default_rng(1)
        P = rng.uniform(-2000, 2000, (30, 3)) * [1, 1, 0.15]
        sh = rng.normal(0, 40, (T, 2))
        dpsi, dth = rng.normal(0, sd, T), rng.normal(0, sd, T)
        dth -= dth.mean()
        A = tilt_matrices(np.zeros(T), TILTS + dth, TRUE_PSI + dpsi)
        u = np.einsum("tij,mj->tmi", A[:, :2], P) + sh[:, None] + rng.normal(0, 1.0, (T, 30, 2))
        obs = np.array([[m, t, *u[t, m]] for t in range(T) for m in range(30)])
        glob = ta.bundle_adjust(obs, TILTS, 85.0, 30, ref)
        sol = ta.bundle_adjust(obs, TILTS, 85.0, 30, ref, angle_sigma_deg=0.25)
        e = sol.psi + sol.dpsi - (TRUE_PSI + dpsi)
        assert np.sqrt(np.mean((e - e.mean()) ** 2)) < 0.03 and abs(e.mean()) < 0.05
        assert np.sqrt(np.mean((sol.dtheta - dth) ** 2)) < 0.06
        assert abs(sol.dtheta.mean()) < 1e-9 and abs(sol.points[:, 2].mean()) < 1e-6
        assert _shift_rms(A, sol.shifts, sh) < 0.5
        if sd == 0:
            assert np.sqrt(np.mean(sol.dpsi ** 2)) < 0.02 and abs(sol.psi - glob.psi) < 0.01
        else:
            assert np.mean(sol.resid[sol.used]) < 0.5 * np.mean(glob.resid[glob.used])


def test_align_fiducials_per_tilt_angles(series):
    """Per-tilt angles on a series without angle errors: the recovery is no worse."""
    ims, A, sh = series
    r = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0, ta.TomoAlignSettings(apix=APIX, fiducial_nm=10.0),
                             angle_sigma_deg=0.25)
    assert abs(r.psi - TRUE_PSI) < 0.3 and np.sqrt(np.mean((r.z_rot - TRUE_PSI) ** 2)) < 0.3
    assert np.sqrt(np.mean((r.y_tilt - TILTS) ** 2)) < 0.3
    assert _shift_rms(tilt_matrices(np.zeros(len(TILTS)), r.y_tilt, r.z_rot), r.shifts, sh) < 2.0
    assert np.mean(r.resid[r.used]) < 3.0


def test_coarse_far_jump(series):
    """Tilts displaced by a stage move (first tilts of a PACEtomo series): found by the masked correlation."""
    ims, A, sh = series
    from tomo_sim import tilt_series as ts
    vol, _ = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    s2 = sh.copy()
    s2[TILTS < -20] += np.array([450.0, -300.0])
    ims2, A2 = ts(vol, APIX, TILTS, TRUE_PSI, s2, (240, 240), noise=0.5)
    c = ta.coarse_shifts([ta.bandpass(ta.prepare(i, APIX, APIX, "cpu"), APIX, 500.0, 1.5 * APIX) for i in ims2], TILTS, TRUE_PSI,
                         APIX)
    _, diff = ta.gauge_difference(A2, c, s2)
    assert np.sqrt((diff ** 2).sum(1).mean()) < 60


def test_align_patches_seeded_tracker(series):
    ims, A, sh = series
    r = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0,
                             ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_method="landmarks", patch_a=400.0,
                                                  n_landmarks=40, tracker="seeded"))
    assert abs(r.psi - TRUE_PSI) < 0.5
    assert _shift_rms(A, r.shifts, sh) < 4.0


def test_corner_score_prefers_corners_to_edges():
    img = torch.zeros(64, 64)
    img[:, 32:] = 1.0                                          # a straight edge: a match slides along it
    img[8:16, 8:16] = 1.0                                      # a square: texture in two directions
    sc = ta.corner_score(img, 8)
    assert float(sc[4:20, 4:20].max()) > 10 * float(sc[40:56, 28:36].max())


def test_seed_cells_one_per_free_cell():
    rng = np.random.default_rng(0)
    sc = torch.as_tensor(rng.random((100, 100)), dtype=torch.float32)
    xy = ta.seed_cells(sc, 2.0, 20, 10, None)
    assert len(xy) == 16                                       # 4 x 4 cells inside the margin
    taken = xy[:3]
    xy2 = ta.seed_cells(sc, 2.0, 20, 10, taken)
    assert len(xy2) == 13 and not any(np.allclose(t, x) for t in taken for x in xy2)


def test_contour_pieces_and_alignment(series):
    """Patches followed from tilt to tilt, cut into pieces of contour_len tilts with staggered cuts; the alignment from
    them recovers the shifts."""
    ims, A, sh = series
    s = ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_a=400.0, n_landmarks=30, contour_len=10, contour_overlap=3)
    bp = [ta.bandpass(ta.prepare(i, APIX, APIX, "cpu"), APIX, 100.0, 0.6 * APIX) for i in ims]
    obs, shifts, M, info = ta.track_contours(bp, TILTS, 85.0, np.zeros((len(TILTS), 2)) + sh, APIX, s)
    m = obs[:, 0].astype(int)
    n = np.bincount(m, minlength=M)
    assert M > 20 and n.max() <= 10 and n.min() >= ta.MIN_CONTOUR
    first = np.array([TILTS[obs[m == k, 1].astype(int)].min() for k in range(M)])
    assert len(np.unique(first)) > 4                           # the cuts are not all at the same tilts
    assert np.bincount(obs[:, 1].astype(int), minlength=len(TILTS)).min() >= 3
    r = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0, s, "cpu", angle_sigma_deg=0.0)
    assert r.info["method"] == "patches" and abs(r.psi - TRUE_PSI) < 0.5
    assert _shift_rms(A, r.shifts, sh) < 4.0


def test_contours_follow_gold_as_whole_landmarks(series):
    """Patches asked for on a grid with gold: the beads are followed too, each kept whole (longer than contour_len)."""
    ims, A, sh = series
    s = ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_a=400.0, n_landmarks=30, contour_len=10)
    r = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0, s, "cpu", angle_sigma_deg=0.0)
    n = np.bincount(r.obs[:, 0].astype(int))
    assert n.max() > 10                                        # a bead's whole track: one landmark
    assert _shift_rms(A, r.shifts, sh) < 3.0
    r0 = ta.align_tilt_series(list(ims), APIX, TILTS, 85.0, replace(s, bead_seeds_nm=0.0), "cpu", angle_sigma_deg=0.0)
    assert np.bincount(r0.obs[:, 0].astype(int)).max() <= 10


def test_patch_references_restart_at_zero_tilt(series, monkeypatch):
    """Each side tracks from the zero-degree tilt: a landmark's reference is a neighbouring tilt, never the far end of
    the other side (real data: 0 matches on the second side)."""
    ims, A, sh = series
    gaps = []
    orig = ta.stretch_matrix

    def spy(psi, a, b):
        gaps.append(abs(float(a) - float(b)))
        return orig(psi, a, b)
    monkeypatch.setattr(ta, "stretch_matrix", spy)
    bp = [ta.bandpass(ta.prepare(i, APIX, APIX, "cpu"), APIX, 100.0, 0.6 * APIX) for i in ims]
    ta.track(bp, TILTS, 85.0, np.zeros((len(TILTS), 2)) + sh, APIX,
             ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_method="landmarks", patch_a=400.0, n_landmarks=20))
    assert max(gaps) <= 30.0


def test_failed_tracking_is_a_clear_error():
    rng = np.random.default_rng(0)
    ims = [rng.normal(size=(200, 200)).astype(np.float32) for _ in TILTS]
    with pytest.raises(ValueError, match="alignment failed"):
        ta.align_tilt_series(ims, APIX, TILTS, 85.0, ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_method="landmarks", min_ncc=0.9))


def test_single_observation_tilts_do_not_collapse_the_bundle():
    """Tilts with one landmark fit it exactly; their zeros must not make the real residuals read as outliers."""
    rng = np.random.default_rng(0)
    T, M = 41, 6
    tilt = np.linspace(-40, 40, T)
    A2 = ta.tilt_matrices(np.zeros(T), tilt, np.full(T, 85.0))[:, :2]
    P = rng.uniform(-2000, 2000, (M, 3)) * [1, 1, 0.1]
    rows = []
    well = np.arange(0, T, 8)                                     # most tilts: a single observation
    for t in range(T):
        for m in (range(M) if t in well else [int(rng.integers(M))]):
            rows.append([m, t, *(A2[t] @ P[m] + rng.normal(0, 5.0, 2))])
    obs = np.array(rows)
    sol = ta.bundle_adjust(obs, tilt, 85.0, M, T // 2, fit_psi=False)
    assert sol.used.mean() > 0.8
    assert np.median(sol.resid[sol.used & np.isin(obs[:, 1], well)]) > 1.0
    q = ta.adjustment_quality(obs, sol.used, T)
    assert q["tilts_thin"] + q["tilts_missing"] > T / 4


def test_tilt_without_observations_keeps_its_coarse_shift():
    T = 9
    tilt = np.linspace(-20, 20, T)
    coarse = np.c_[np.arange(T) * 100.0, np.zeros(T)]
    s = coarse + 7.0
    s[4] = 0.0                                                    # what the solver's ridge leaves
    obs = np.array([[0, t, 0.0, 0.0] for t in range(T) if t != 4])
    out = ta.fill_missing_tilts(s, coarse, obs, np.ones(len(obs), bool), tilt)
    assert np.allclose(out[4], coarse[4] + 7.0)
    assert np.allclose(np.delete(out, 4, 0), np.delete(s, 4, 0))


def test_reproject_matches_project_volume():
    """The plane-by-plane projector agrees with the ray sum tomo_reconstruct simulates with."""
    import torch
    from celeris.tomo_reconstruct import project_volume
    rng = np.random.default_rng(1)
    v = torch.zeros(32, 96, 96)
    for _ in range(25):
        z, y, x = rng.integers(8, 24), rng.integers(12, 84), rng.integers(12, 84)
        v[z - 2:z + 3, y - 2:y + 3, x - 2:x + 3] += 1.0
    A = tilt_matrices(np.zeros(1), np.array([30.0]), np.array([85.0]))
    sh = np.array([[40.0, -20.0]])
    a = ta.reproject(v, 10.0, A[0], sh[0], (96, 96)).numpy() * 10.0
    b = project_volume(v.numpy(), 10.0, A, sh, (96, 96), device="cpu")[0]
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.98
    assert abs(a.sum() / b.sum() - 1) < 0.1


def test_backproject_one_matches_backproject():
    import torch
    from celeris.tomo_reconstruct import backproject
    rng = np.random.default_rng(2)
    im = torch.as_tensor(rng.normal(size=(64, 80)).astype(np.float32))
    A = tilt_matrices(np.zeros(1), np.array([-42.0]), np.array([84.0]))
    sh = np.array([[33.0, -18.0]])
    a = ta.backproject_one(im, 10.0, A[0], sh[0], (20, 64, 80)).numpy()
    b = backproject([im], [(10.0, 10.0)], A, sh, (20, 64, 80), 10.0, "cpu")
    assert np.abs(a - b).max() < 1e-4


def test_align_by_projection(series):
    ims, _, sh = series
    # the tilt axis from landmarks tracked from the projection-matched shifts (this small field needs smaller patches)
    r = ta.align_tilt_series(ims, APIX, TILTS, 85.0, ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_method="projection",
                                                                           psi_range_deg=2.0, patch_a=400.0, n_landmarks=40))
    assert abs(r.psi - TRUE_PSI) < 0.5
    assert len(r.obs) == 0 and r.info["landmarks"] == 0 and r.info["psi_from"].endswith("landmarks")
    assert _shift_rms(tilt_matrices(np.zeros(len(TILTS)), r.y_tilt, r.z_rot), r.shifts, sh) < 6.0
    # landmark_angles: per-tilt angles from the same landmarks; on exact nominal angles they stay put
    r2 = ta.align_tilt_series(ims, APIX, TILTS, 85.0, ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_method="projection",
                                                                            psi_range_deg=2.0, patch_a=400.0, n_landmarks=40,
                                                                            landmark_angles=True))
    assert np.abs(r2.y_tilt - TILTS).max() < 0.5 and np.abs(r2.z_rot - TRUE_PSI).max() < 0.7
    assert _shift_rms(tilt_matrices(np.zeros(len(TILTS)), r2.y_tilt, r2.z_rot), r2.shifts, sh) < 6.0


def test_tilt_jumps(series):
    """At the true alignment consecutive aligned tilts agree; one tilt moved by 60 Å shows as a jump of 60 Å at it and
    half that at its two neighbours, and nowhere else; a smooth slide with the tilt angle (content at other heights,
    tilt angles a little off) shows in the steps between neighbours but is no jump."""
    ims, A, sh = series
    T = len(TILTS)
    good = ta.tilt_jumps(list(ims), APIX, A, sh, TILTS, device="cpu")
    assert good["p90_a"] < 6.0 and good["step_p90_a"] < 6.0, good["jump_a"]
    bad = sh.copy()
    k = int(np.flatnonzero(TILTS == 30.0)[0])
    bad[k] += [60.0, 0.0]
    jm = ta.tilt_jumps(list(ims), APIX, A, bad, TILTS, device="cpu")
    j = jm["jump_a"]
    assert 50 < j[k] < 70 and 20 < j[k - 1] < 40 and 20 < j[k + 1] < 40, (j[k - 1], j[k], j[k + 1])
    assert 45 < jm["step_a"][k] < 75 and 45 < jm["step_a"][k + 1] < 75
    rest = np.delete(j, [k - 1, k, k + 1])
    assert np.nanmax(rest) < 10.0, rest
    slide = sh + np.c_[3.0 * TILTS, np.zeros(T)]                     # 9 Å between neighbours, 180 Å at the ends
    sm = ta.tilt_jumps(list(ims), APIX, A, slide, TILTS, device="cpu")
    assert sm["step_median_a"] > 6.0 and sm["p90_a"] < 6.0, (sm["step_median_a"], sm["jump_a"])
    # without A: rotated by the tilt axis and shifted only (an aligned stack)
    im = torch.as_tensor(np.asarray(ims[0], np.float32))
    a0 = tilt_matrices(np.zeros(1), np.zeros(1), np.array([TRUE_PSI]))[0]
    assert torch.allclose(ta.aligned_view(im, APIX, TRUE_PSI, sh[0]), ta.aligned_view(im, APIX, 0.0, sh[0], A=a0), atol=1e-4)


def test_projection_keeps_nominal_axis_without_landmarks(series, monkeypatch):
    """No usable landmarks: the nominal tilt axis, said so (the held-out score alone put RELION's TS_01 / TS_03 2.5 / 3
    deg off)."""
    ims, _, sh = series

    def fail(*a, **k):
        raise ValueError("tilt-series alignment failed: 0 landmarks left after tracking (0 observations on 41 tilts). Try")
    monkeypatch.setattr(ta, "_enough", fail)
    r = ta.align_tilt_series(ims, APIX, TILTS, 85.0, ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, psi_range_deg=2.0))
    assert r.psi == 85.0 and r.info["psi_from"].startswith("nominal; landmarks: failed: 0 landmarks")
    assert _shift_rms(tilt_matrices(np.zeros(len(TILTS)), r.y_tilt, r.z_rot), r.shifts, sh) < 8.0


def _synthetic_obs(rng, T=41, M=60, noise=1.0, warp=None, shape=(400, 400), apix_img=10.0):
    """Landmark observations of known geometry: u = [A P]_xy + s + d(u) (+ noise), d a per-tilt field (n, V)."""
    from celeris.tomo_warp import evaluate
    tilt = np.linspace(-60, 60, T)
    A2 = tilt_matrices(np.zeros(T), tilt, np.full(T, 85.0))[:, :2]
    P = rng.uniform(-1500, 1500, (M, 3)) * [1, 1, 0.2]
    s = rng.normal(0, 30, (T, 2))
    rows = []
    for t in range(T):
        u = np.einsum("ij,mj->mi", A2[t], P) + s[t]
        if warp is not None:
            u = u + evaluate(warp[t], u / apix_img + np.array([shape[1] // 2, shape[0] // 2]), shape)
        u = u + rng.normal(0, noise, u.shape)
        rows += [[m, t, *u[m]] for m in range(M)]
    return np.array(rows), tilt, A2, s


def test_halves_check_agrees_on_a_determined_bundle():
    rng = np.random.default_rng(0)
    obs, tilt, A2, s = _synthetic_obs(rng)
    hv = ta.halves_check(obs, np.arange(60), tilt, 85.0, 60, int(np.argmin(np.abs(tilt))), False, 0.0)
    assert hv["rms_a"] is not None and hv["rms_a"] < 1.5
    hv = ta.halves_check(obs[obs[:, 0] < 4], np.arange(60), tilt, 85.0, 60, 20, False, 0.0)
    assert hv["rms_a"] is None                                 # 2 landmarks a half: refused, not a small number


def test_solve_warp_recovers_a_field():
    rng = np.random.default_rng(1)
    T, shape = 41, (400, 400)
    V = rng.normal(0, 12.0, (T, 4, 2))
    V -= V.mean(1, keepdims=True)                              # no constant (that is the shift) ...
    V -= V.mean(0, keepdims=True)                              # ... and no field common to all tilts (gauge)
    warp = [(2, V[t]) for t in range(T)]
    obs, tilt, A2, s = _synthetic_obs(rng, warp=warp, shape=shape)
    Wf = ta._warp_weights(obs, 10.0, shape, 2)
    P, s_hat, c, r = ta.solve_warp(A2, obs, np.ones(len(obs)), 60, T, Wf, 1e-4)
    c = c - c.mean(1, keepdims=True)
    truth = np.stack([w[1] for w in warp])
    assert np.sqrt(np.mean((c - truth) ** 2)) < 3.0
    assert np.median(r) < 2.0
    # the local alignment takes a grid when the held-out landmarks say so, and none without a warp
    lw = ta.local_warp(obs, np.arange(60), A2, T, 10.0, shape, -1)
    assert lw["n"] in (2, 3) and lw["held_out"][str(lw["n"])] < lw["held_out"]["0"]
    obs0, tilt, A2, s = _synthetic_obs(np.random.default_rng(2), shape=shape)
    assert ta.local_warp(obs0, np.arange(60), A2, T, 10.0, shape, -1)["n"] == 0


def test_axis_consensus_picks_the_series_to_align_again():
    """The session's axis = the median of the fitted ones; nominal ones and outliers (> 1.5 deg, or 4 robust sd) are
    aligned again; too few fitted series: nothing."""
    per = [dict(name=f"s{k}", psi=85.0 + 0.1 * (k % 3), psi_nominal=84.4) for k in range(8)]
    per += [dict(name="nom", psi=84.4, psi_nominal=84.4, psi_from="nominal; landmarks: failed"),
            dict(name="off", psi=92.5, psi_nominal=84.4), dict(name="near", psi=86.0, psi_nominal=84.4)]
    c, redo = ta.axis_consensus(per)
    assert abs(c - 85.1) < 1e-6 and set(redo) == {"nom", "off"}
    assert ta.axis_consensus(per[:3] + per[8:9])[1] == {} and ta.axis_consensus(per, fit_psi=False)[1] == {}


def test_progressive_engine_recovers_shifts(series):
    """Engine progressive (AreTomo's projection matching against local slab reprojections) from the coarse stretch
    correlation alone, with the settle pass control (the default before settings version 4): the phantom's shifts
    back within a few Å (gauge removed)."""
    from celeris.tomo_engines import align_by_progressive
    ims, A, sh = series
    o = np.random.default_rng(3).permutation(len(TILTS))   # acquisition order: given in any order, returned in it
    r = align_by_progressive([ims[k] for k in o], APIX, TILTS[o], TRUE_PSI,
                             ta.TomoAlignSettings(fiducial_nm=0.0, prog_control="settle", prog_reslab=False))
    assert r.info["method"] == "progressive" and r.info["control"] == "settle" and r.psi == TRUE_PSI
    assert np.array_equal(r.y_tilt, TILTS[o])
    back = np.empty_like(r.shifts)
    back[o] = r.shifts
    assert _shift_rms(A, back, sh) < 4.0


@pytest.mark.parametrize("opts", [dict(prog_control="aretomo", prog_reslab=False), {}])
def test_progressive_options_recover_shifts(series, opts):
    """The aretomo pass control alone and with the slab measured again after pass 1 (both the default since settings
    version 4): the phantom's shifts back as with settle, nominal tilts returned."""
    from celeris.tomo_engines import align_by_progressive
    ims, A, sh = series
    r = align_by_progressive(list(ims), APIX, TILTS, TRUE_PSI, ta.TomoAlignSettings(fiducial_nm=0.0, **opts))
    assert r.info["control"] == "aretomo" and np.array_equal(r.y_tilt, TILTS)
    assert _shift_rms(A, r.shifts, sh) < 4.0


def test_specimen_slab_finds_the_slab():
    from celeris.tomo_engines import specimen_slab
    vol = torch.randn(80, 32, 32) * 0.1
    vol[30:50] += torch.randn(20, 32, 32)                 # 200 Å of specimen, centred 0 Å - 0 at plane 40
    zc, th = specimen_slab(vol, 10.0)
    assert 200.0 <= th <= 350.0 and abs(zc) <= 30.0     # the 100 Å smoothing widens it by up to ~100 Å
