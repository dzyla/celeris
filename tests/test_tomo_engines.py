# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoAlign's engines and their referee on simulated tilt series of known geometry: the quality measures rank the
true geometry above perturbed ones (and ignore a move of the volume), the features and bundle engines recover a known
geometry (shifts; per-tilt magnification), and the choice between engines keeps the better one."""
from dataclasses import replace

import numpy as np
import pytest

from celeris import tomo_align as ta
from celeris import tomo_engines as te
from celeris import tomo_quality as tq
from celeris.tomo_io import tilt_matrices

from tomo_sim import phantom, sphere, tilt_series

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
T = len(TILTS)
PSI = 85.7


@pytest.fixture(scope="module")
def series():
    vol, _ = phantom((50, 220, 220), n_beads=0, n_blobs=450, seed=0)
    rng = np.random.default_rng(3)
    sh = rng.normal(0, 40, (T, 2))
    sh[np.argmin(np.abs(TILTS))] = 0
    ims, A = tilt_series(vol, APIX, TILTS, PSI, sh, (260, 260), noise=1.0)
    return list(ims), A, sh


def _err(A, s, truth):
    _, d = ta.gauge_difference(A, s, truth)
    return float(np.sqrt((d ** 2).sum(1).mean()))


def _drift(A, sh, rms):
    th = TILTS / 60.0
    pat = np.c_[th ** 2 - np.mean(th ** 2), th ** 3]
    _, pat = ta.gauge_difference(A, sh + pat, sh)                   # what is not a move of the volume
    return sh + pat * rms / np.sqrt((pat ** 2).sum(1).mean())


def _result(A, sh, psi=PSI, method="input"):
    z = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
    info = dict(method=method, landmarks=0, seconds=0.0, quality={})
    return ta.AlignResult(psi, sh.copy(), np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(T), np.ones(T, bool), np.zeros(T),
                          sh.copy(), info, z, TILTS.copy())


def test_feature_holdout_ranks_the_true_geometry_first(series):
    ims, A, sh = series
    pre = tq.prepared(ims, APIX, APIX, "cpu")
    score = lambda s: tq.feature_holdout(None, APIX, A, s, TILTS, ims=pre, thickness_a=1000.0, device="cpu")
    good = score(sh)
    jit = score(sh + np.random.default_rng(1).normal(0, 6.0, sh.shape))
    drift = score(_drift(A, sh, 15.0))
    assert good["score"] > jit["score"] + 0.02 and good["score"] > drift["score"] + 0.02, (good["score"], jit["score"],
                                                                                         drift["score"])
    assert good["offset_rms_a"] < 0.5 * jit["offset_rms_a"]
    # a 3D move of the volume is no error
    moved = score(sh - np.einsum("tij,j->ti", A[:, :2], np.array([200.0, -150.0, 80.0])))
    assert abs(moved["score"] - good["score"]) < 0.01


def test_feature_holdout_offsets_point_at_a_moved_tilt(series):
    ims, A, sh = series
    k = int(np.flatnonzero(TILTS == 27.0)[0])
    bad = sh.copy()
    bad[k] += [12.0, -8.0]
    r = tq.feature_holdout(ims, APIX, A, bad, TILTS, thickness_a=1000.0, device="cpu")
    off = np.asarray(r["per_tilt_offset_a"][k])
    assert np.linalg.norm(off - [-12.0, 8.0]) < 4.0, off           # the image's content against the misplaced tilt
    others = np.delete(np.asarray(r["per_tilt_offset_a"], float), [k], 0)
    assert np.median(np.hypot(others[:, 0], others[:, 1])) < 3.0


def test_axial_consistency_sees_shifts_along_the_axis(series):
    ims, A, sh = series
    pre = tq.prepared(ims, APIX, APIX, "cpu")
    good = tq.axial_consistency(None, APIX, A, sh, TILTS, ims=pre, device="cpu")
    a = np.radians(PSI)
    axis = np.array([-np.sin(a), np.cos(a)])                        # image direction of the tilt axis: Rz(psi) y
    bad = sh + np.random.default_rng(2).normal(0, 15.0, (T, 1)) * axis[None]
    worse = tq.axial_consistency(None, APIX, A, bad, TILTS, ims=pre, device="cpu")
    assert good["score"] > worse["score"] and good["offset_rms_a"] < 0.5 * worse["offset_rms_a"]


def test_features_engine_recovers_the_shifts(series):
    ims, A, sh = series
    start = _result(A, sh + np.random.default_rng(4).normal(0, 8.0, sh.shape))
    s = ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, thickness_a=1000.0, fit_psi=False)
    r = te.align_by_features(ims, APIX, TILTS, start, s, "cpu", thickness_a=1000.0)
    Ar = tilt_matrices(np.zeros(T), r.y_tilt, r.z_rot)
    e0, e1 = _err(A, start.shifts, sh), _err(Ar, r.shifts, sh)
    assert e1 < 0.5 * e0, (e0, e1)
    assert r.info["method"] == "features" and r.info["landmarks"] >= 6
    assert len(r.info["held_features"]) > 0                         # the referee's features, not aligned by


def _landmarks(mag, seed=0, M=80):
    rng = np.random.default_rng(seed)
    tilt = np.linspace(-60, 60, len(mag))
    A = tilt_matrices(np.zeros(len(mag)), tilt, np.full(len(mag), 85.0))
    P = rng.uniform(-3000, 3000, (M, 3)) * [1, 1, 0.2]
    s = rng.normal(0, 30, (len(mag), 2))
    D = np.asarray(mag)[:, None, None] * np.eye(2)[None]
    u = np.einsum("tab,tbc,mc->tma", np.eye(2)[None] + D, A[:, :2], P) + s[:, None] + rng.normal(0, 1.0, (len(mag), M, 2))
    obs = np.array([[m, t, *u[t, m], 1.0] for t in range(len(mag)) for m in range(M)])
    T2 = len(mag)
    info = dict(method="contours", landmarks=M, seconds=0.0, quality={})
    start = ta.AlignResult(85.0, s, P, obs, np.zeros(len(obs)), np.ones(len(obs), bool), np.zeros(T2), s, info,
                           np.full(T2, 85.0), tilt)
    return start, tilt, A, s


def test_bundle_engine_recovers_per_tilt_magnification():
    T2 = 41
    mag = 0.002 * np.sin(np.linspace(0, 3, T2))
    mag -= mag.mean()
    start, tilt, A, s = _landmarks(mag)
    dose = np.argsort(np.argsort(np.abs(tilt))) * 3.0
    r = te.align_by_bundle(start, tilt, dose, 10.0, (800, 800), ta.TomoAlignSettings())
    assert r.info["model"] != dict(lin_sd=0.0, field_sd_a=0.0) and r.warp is not None, r.info["heldout"]
    from celeris.tomo_warp import evaluate
    # the warp reproduces the magnification (up to a common one: the volume's scale) - x displacement 100 px from the
    # centre, relative to the tilt at 0 deg

    def dx(t):
        u = np.array([[500.0, 400.0]])
        return (evaluate(r.warp[t], u, (800, 800))[0] - evaluate(r.warp[t], np.array([[400.0, 400.0]]), (800, 800))[0])[0]
    for t in (0, 10, 30, 40):
        assert abs((dx(t) - dx(20)) - (mag[t] - mag[20]) * 1000.0) < 0.5, (t, dx(t) - dx(20), (mag[t] - mag[20]) * 1000)
    # no magnification: the rigid model is kept
    r0 = te.align_by_bundle(_landmarks(np.zeros(T2), seed=1)[0], tilt, dose, 10.0, (800, 800), ta.TomoAlignSettings())
    assert r0.info["model"] == dict(lin_sd=0.0, field_sd_a=0.0) and r0.warp is None


def test_choice_keeps_the_better_engine(series):
    ims, A, sh = series
    s = ta.TomoAlignSettings(apix=APIX, fiducial_nm=0.0, patch_a=400.0, n_landmarks=30, thickness_a=1000.0,
                             auto_engines=("contours", "input"), auto_progressive=False)
    bad = _result(A, sh + np.random.default_rng(5).normal(0, 15.0, sh.shape))
    best, table = te.run_engines(ims, APIX, TILTS, 85.0, s, "cpu", image_shape=(260, 260), input_alignment=bad)
    assert set(table) == {"contours", "input"} and best.info["engine"] == "contours"
    assert table["contours"]["holdout"] > table["input"]["holdout"]
    # forced: that engine, still refereed
    best, table = te.run_engines(ims, APIX, TILTS, 85.0, replace(s, engine="input"), "cpu", image_shape=(260, 260),
                                 input_alignment=bad)
    assert best.info["engine"] == "input" and set(table) == {"input"}


def test_settings_of_old_jobs_keep_the_single_route():
    from celeris.jobspec import settings_of

    class J:
        params = dict(fiducial_nm=10.0, tilts=2, settings_version=1)
    assert settings_of(J(), ta.TomoAlignSettings).engine == "classic"
    J.params = dict(fiducial_nm=10.0, tilts=2, settings_version=2)
    assert settings_of(J(), ta.TomoAlignSettings).engine == "auto"
    assert ta.TomoAlignSettings.migrate(dict(fiducial_nm=10.0), 1).get("engine") is None     # a preset's values


def _grouped_obs(mag, dpsi, dth, seed=0, M=80):
    rng = np.random.default_rng(seed)
    T2 = len(mag)
    tilt = np.linspace(-60, 60, T2)
    P = rng.uniform(-3000, 3000, (M, 3)) * [1, 1, 0.2]
    s = rng.normal(0, 30, (T2, 2))
    A = tilt_matrices(np.zeros(T2), tilt + dth, 85.0 + dpsi)
    u = np.einsum("t,tbc,mc->tmb", 1 + mag, A[:, :2], P) + s[:, None] + rng.normal(0, 1.0, (T2, M, 2))
    return np.array([[m, t, *u[t, m]] for t in range(T2) for m in range(M)]), tilt, P


def test_grouped_bundle_recovers_smooth_per_tilt_terms_and_drops_outliers():
    """Robust bundle with grouped tilts (tomo_grouped): smooth per-tilt magnification solved at group nodes; with rotation and
    tilt-angle errors too it fits as well as the noise allows; gross outliers get zero weight; the two-surface analysis
    reads the slab."""
    from celeris import tomo_grouped as tg
    T2, M = 41, 80
    mag = 0.002 * np.sin(np.linspace(0, 3, T2))
    mag -= mag.mean()
    obs, tilt, P = _grouped_obs(mag, np.zeros(T2), np.zeros(T2))
    sol = tg.solve(obs, tilt, 85.0, M, 20, 8)
    m = 0.5 * (sol["L"][:, 0, 0] + sol["L"][:, 1, 1])
    assert np.sqrt(np.mean((m - mag) ** 2)) < 0.3 * np.sqrt(np.mean(mag ** 2))
    dth = 0.2 * np.sin(np.linspace(0, 2, T2))
    obs, tilt, P = _grouped_obs(mag, 0.3 * np.cos(np.linspace(0, 2, T2)), dth - dth.mean())
    obs[::50, 2] += 200.0
    rigid = tg.solve(obs, tilt, 85.0, M, 20, 0, families=())
    sol = tg.solve(obs, tilt, 85.0, M, 20, 8)
    assert (sol["weights"][::50] == 0).all()
    assert np.median(sol["resid"][sol["weights"] > 0]) < 1.3 < np.median(rigid["resid"][rigid["weights"] > 0])
    surf = tg.two_surfaces(P)
    assert 800 < surf["thickness_a"] < 1300 and abs(surf["tilt_about_y_deg"]) < 1.0


def test_an_alignment_does_not_win_for_being_the_only_one_scored():
    """The referee's feature hold-out leaves out the features an engine aligned by, so an engine can have none left
    (score None); an input alignment sets none aside and always has one. choose() took the highest hold-out among the
    scored: on a bead series imported with a star's alignment (no shifts) the input was kept at hold-out -0.03 while
    gold, contours, features - common line 0.82 against the input's 0.20 - had no score, the tomogram was made with
    tilts 40 A off and four tilts were left out for "jumps". When not every engine has a hold-out, the common line,
    which all have, decides."""
    from celeris import tomo_engines as te
    row = lambda h, a: dict(holdout=h, holdout_se=0.01 if h is not None else None, axial=a)
    table = dict(gold=row(None, 0.819), contours=row(None, 0.809), input=row(-0.030, 0.195), xcorr=row(None, 0.813),
                 features=row(None, 0.815), bundle=row(None, 0.815))
    assert te.choose(table) == "gold"
    # a better common line beyond the tie wins, whatever the order
    assert te.choose(dict(table, features=row(None, 0.86))) == "features"
    # an input that is the best alignment by the common line is still chosen
    assert te.choose(dict(gold=row(None, 0.5), input=row(0.2, 0.8))) == "input"
    # every engine scored: the hold-out decides, as before
    full = dict(gold=row(0.50, 0.7), contours=row(0.58, 0.6), input=row(0.1, 0.9))
    assert te.choose(full) == "contours"
    # none scored: the first, as before; no common line for the unscored: the scored, as before
    assert te.choose(dict(gold=row(None, 0.1), contours=row(None, 0.9))) == "gold"
    assert te.choose(dict(gold=row(None, None), input=row(-0.03, 0.2))) == "input"


def _tilted_peak(y0, x0, n=41, sy=10.0, sx=6.0, deg=15.0):
    """A Gaussian correlation peak (1, n, n) at (y0, x0) px from the centre, its axes turned by deg from the pixels'
    (the progressive engine's matches: sigma ~6 across / ~10 px along the tilt axis, |H_xy / H_xx| ~0.1)."""
    import torch
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    yy, xx = np.mgrid[:n, :n] - n // 2
    u = c * (xx - x0) + s * (yy - y0)
    v = -s * (xx - x0) + c * (yy - y0)
    return torch.as_tensor(np.exp(-0.5 * (u / sx) ** 2 - 0.5 * (v / sy) ** 2)[None].astype(np.float32))


def test_progressive_peak_has_no_jump_where_the_integer_maximum_changes_row():
    """te._match_whitened's sub-pixel peak (ta.peak2d_quad, the 2D quadratic over the 3 x 3) on a broad tilted peak:
    within 0.02 px of the truth wherever it lies, and continuous as the true peak crosses a half pixel in y (the
    integer maximum changes row). The parabola per axis (ta._peak2d) fits x along the integer row: off by up to
    ~0.1 px, with a jump of ~0.1 px in x at the crossing, which the progressive passes carried down each branch."""
    assert te.PROG_PEAK_2D
    err_q, err_p, est_q, est_p = [], [], [], []
    for y0 in np.linspace(-0.7, 0.7, 57):
        x0 = 0.3
        cc = _tilted_peak(y0, x0)
        qy, qx, _ = ta.peak2d_quad(cc)
        py, px, _ = ta._peak2d(cc)
        err_q.append(np.hypot(float(qy[0]) - y0, float(qx[0]) - x0))
        err_p.append(np.hypot(float(py[0]) - y0, float(px[0]) - x0))
        est_q.append(float(qx[0]))
        est_p.append(float(px[0]))
    assert max(err_q) < 0.02 and max(err_p) > 0.05
    assert np.abs(np.diff(est_q)).max() < 0.01 < np.abs(np.diff(est_p)).max()
    # a batch, and a flat map (no maximum to fit): the per-axis value, no NaN
    import torch
    cc = torch.cat([_tilted_peak(0.2, -0.4), _tilted_peak(-0.35, 0.45), torch.ones(1, 41, 41)])
    qy, qx, _ = ta.peak2d_quad(cc)
    assert abs(float(qy[0]) - 0.2) < 0.02 and abs(float(qx[1]) - 0.45) < 0.02
    assert torch.isfinite(qy).all() and torch.isfinite(qx).all()


def test_gold_with_beads_on_every_tilt_is_kept():
    """GOLD_FIRST: a gold alignment with >= GOLD_MIN_BEADS beads seen on every tilt (>= MIN_TILT_OBS each) is the
    one kept by engine auto; one bead short on one tilt, or another method's landmarks, is not covered."""
    from types import SimpleNamespace
    T_ = 5
    obs = np.array([[m, t, 0.0, 0.0, 1.0] for t in range(T_) for m in range(4)])
    r = SimpleNamespace(obs=obs, used=np.ones(len(obs), bool), info=dict(method="fiducials"))
    assert te.gold_covers(r, T_)
    used = r.used.copy()
    used[(obs[:, 1] == 2) & (obs[:, 0] < 2)] = False            # tilt 2 keeps 2 beads
    assert not te.gold_covers(SimpleNamespace(obs=obs, used=used, info=dict(method="fiducials")), T_)
    assert not te.gold_covers(SimpleNamespace(obs=obs, used=r.used, info=dict(method="patches")), T_)
    three = obs[obs[:, 0] < 3]
    assert not te.gold_covers(SimpleNamespace(obs=three, used=np.ones(len(three), bool),
                                              info=dict(method="fiducials")), T_)


def test_deform_normal_equations_equal_the_dense_design():
    """solve_deform builds J^T W J and J^T W y from their block structure: the same matrix and vector as the dense
    (2 n, Np) design gives (tomo_grouped._normal), with and without the per-tilt linear terms and the field, and
    solve_deform's result with them is the dense design's (shifts, linear terms, field, points: 1e-6 A)."""
    from celeris.tomo_grouped import _normal
    rng = np.random.default_rng(3)
    T, M = 9, 30
    t = np.repeat(np.arange(T), M)[rng.random(T * M) < 0.7]
    t[:2] = (0, T - 1)
    n = len(t)
    q, y, w = rng.normal(0, 800, (n, 2)), rng.normal(0, 5, (n, 2)), rng.uniform(0.2, 1, n)
    for use_lin, nf in ((False, 0), (True, 0), (False, 6), (True, 6)):
        B = rng.random((n, nf))
        npt = 6 if use_lin else 2
        Np = T * npt + 2 * nf
        Jx, Jy = np.zeros((n, Np)), np.zeros((n, Np))
        r_, base = np.arange(n), t * npt
        Jx[r_, base], Jy[r_, base + 1] = 1.0, 1.0
        if use_lin:
            Jx[r_, base + 2], Jx[r_, base + 3] = q[:, 0], q[:, 1]
            Jy[r_, base + 4], Jy[r_, base + 5] = q[:, 0], q[:, 1]
        if nf:
            Jx[:, T * npt:T * npt + nf], Jy[:, T * npt + nf:] = B, B
        H0, g0 = _normal(np.stack([Jx, Jy], 1), w, y)
        H, g = te._deform_normal(t, q, y, w, B, te._field_normal(B, w) if nf else None, T, use_lin)
        assert H.shape == H0.shape and np.abs(H - H0).max() <= 1e-12 * np.abs(H0).max()
        assert np.abs(g - g0).max() <= 1e-12 * np.abs(g0).max()
    # the whole solve against a dense-design copy of its normal equations
    tilt = np.linspace(-50, 50, T)
    A2 = tilt_matrices(np.zeros(T), tilt, np.full(T, 85.0))[:, :2]
    P = rng.uniform(-900, 900, (M, 3)) * [1, 1, 0.3]
    m = np.tile(np.arange(M), T)
    tt = np.repeat(np.arange(T), M)
    u = np.einsum("nij,nj->ni", A2[tt] * (1 + 0.004 * (tt[:, None, None] - T / 2) / T), P[m]) + rng.normal(0, 2, (T * M, 2))
    obs = np.c_[m, tt, u]
    dose, extent = np.arange(T, dtype=float), np.array([1200.0, 1200.0])
    new = te.solve_deform(A2, obs, M, T, dose, extent, 0.003, 10.0, iters=6)
    orig = te._deform_normal

    def dense(t, q, y, w, B, BB, T, use_lin):
        n, nf, npt = len(t), B.shape[1], 6
        Jx, Jy = np.zeros((n, T * npt + 2 * nf)), np.zeros((n, T * npt + 2 * nf))
        r_, base = np.arange(n), t * npt
        Jx[r_, base], Jy[r_, base + 1] = 1.0, 1.0
        Jx[r_, base + 2], Jx[r_, base + 3], Jy[r_, base + 4], Jy[r_, base + 5] = q[:, 0], q[:, 1], q[:, 0], q[:, 1]
        Jx[:, T * npt:T * npt + nf], Jy[:, T * npt + nf:] = B, B
        return _normal(np.stack([Jx, Jy], 1), w, y)
    te._deform_normal = dense
    try:
        old = te.solve_deform(A2, obs, M, T, dose, extent, 0.003, 10.0, iters=6)
    finally:
        te._deform_normal = orig
    assert np.abs(new[2]).max() > 1e-4               # (the linear terms are fitted: the case is not the rigid one)
    for a, b in zip(new, old):
        assert np.abs(a - b).max() < 1e-6


def test_warp_solve_equals_the_landmark_by_landmark_elimination():
    """solve_warp eliminates the landmarks with one product for all of them: points, shifts, control values and
    residuals are those of the elimination landmark by landmark (a (n_k, n_k, K, K) block each), to 1e-5 A."""
    import torch
    from celeris.tomo_align_solve import WARP_MEAN_LAM
    rng = np.random.default_rng(5)
    T, M, G = 11, 40, 4
    tilt = np.linspace(-50, 50, T)
    A2 = tilt_matrices(np.zeros(T), tilt, np.full(T, 85.0))[:, :2]
    P = rng.uniform(-900, 900, (M, 3)) * [1, 1, 0.3]
    sel = rng.random(T * M) < 0.8
    m, t = np.tile(np.arange(M), T)[sel], np.repeat(np.arange(T), M)[sel]
    m, t = np.r_[m, m[:5]], np.r_[t, t[:5]]                 # (a landmark seen twice on a tilt: both count)
    u = np.einsum("nij,nj->ni", A2[t], P[m]) + rng.normal(0, 20, (T, 2))[t] + rng.normal(0, 2, (len(m), 2))
    obs, w, Wf, lam, ridge = np.c_[m, t, u], rng.uniform(0.3, 1, len(m)), rng.random((len(m), G)), 0.05, 1e-6
    Wf /= Wf.sum(1, keepdims=True)
    new = ta.solve_warp(A2, obs, w, M, T, Wf, lam)

    n, K = len(m), 2 + 2 * G                                # the elimination as it was written, landmark by landmark
    J, B = A2[t], np.zeros((n, 2, K))
    B[:, 0, 0] = B[:, 1, 1] = 1.0
    B[:, 0, 2:2 + G], B[:, 1, 2 + G:] = Wf, Wf
    wJ, wB = w[:, None, None] * J, w[:, None, None] * B
    Hpp, gp, Hqq, gq = np.zeros((M, 3, 3)), np.zeros((M, 3)), np.zeros((T, K, K)), np.zeros((T, K))
    np.add.at(Hpp, m, np.einsum("nai,naj->nij", wJ, J))
    Hpp += ridge * np.eye(3)
    np.add.at(gp, m, np.einsum("nai,na->ni", wJ, u))
    np.add.at(Hqq, t, np.einsum("nai,naj->nij", wB, B))
    Hqq[:, np.arange(K), np.arange(K)] += np.r_[ridge, ridge, np.full(2 * G, lam)]
    np.add.at(gq, t, np.einsum("nai,na->ni", wB, u))
    Hpq, Hinv = np.einsum("nai,naj->nij", wJ, B), np.linalg.inv(Hpp)
    S = np.zeros((T, K, T, K))
    S[np.arange(T), :, np.arange(T), :] = Hqq
    rhs = gq.copy()
    for k in range(M):
        s_ = np.flatnonzero(m == k)
        L = np.einsum("ij,njk->nik", Hinv[k], Hpq[s_])
        np.add.at(S, (t[s_][:, None], slice(None), t[s_][None, :], slice(None)), -np.einsum("pia,qib->pqab", Hpq[s_], L))
        np.add.at(rhs, t[s_], -np.einsum("pia,i->pa", Hpq[s_], Hinv[k] @ gp[k]))
    for a in range(2, K):
        S[:, a, :, a] += WARP_MEAN_LAM
    q = torch.linalg.solve(torch.as_tensor(S.reshape(T * K, T * K)), torch.as_tensor(rhs.reshape(-1))).numpy().reshape(T, K)
    gr = gp.copy()
    np.add.at(gr, m, -np.einsum("nik,nk->ni", Hpq, q[t]))
    P0 = np.einsum("mij,mj->mi", Hinv, gr)
    r0 = np.linalg.norm(np.einsum("nij,nj->ni", J, P0[m]) + np.einsum("nak,nk->na", B, q[t]) - u, axis=1)
    old = (P0, q[:, :2], np.stack([q[:, 2:2 + G], q[:, 2 + G:]], -1), r0)
    for a, b in zip(new, old):
        assert a.shape == b.shape and np.abs(a - b).max() < 1e-5


# ---- the tilt axis from the common line (tomo_quality.axis_by_common_line; run_engines adopts it)
@pytest.fixture(scope="module")
def thin_series():
    """A thin specimen (blobs within +-20 A of the middle plane) over the whole field: its common line is exact."""
    rng = np.random.default_rng(5)
    vol = np.zeros((20, 220, 220), np.float32)
    for _ in range(600):
        sphere(vol, (rng.uniform(10, 210), rng.uniform(10, 210), rng.uniform(8, 12)), rng.uniform(2, 4), 0.15)
    sh = np.random.default_rng(3).normal(0, 40, (T, 2))
    sh[np.argmin(np.abs(TILTS))] = 0
    ims, A = tilt_series(vol, APIX, TILTS, PSI, sh, (260, 260), noise=1.0)
    return list(ims), A, sh


def test_common_line_finds_a_turned_tilt_axis(thin_series):
    """With the true shifts and every tilt's axis turned by a degree or two, the common line of the aligned images
    peaks at the true axis (landmarks on few short patch tracks put the axis 0.8 - 3 deg off on crowded series), both
    halves of the field along the axis agree; at the true axis it stays within AXIS_CL_ADOPT_DEG."""
    ims, A, sh = thin_series
    pre = tq.prepared(ims, APIX, tq.HOLDOUT_APIX, "cpu")
    for off in (1.5, -2.0):
        r = tq.axis_by_common_line(pre, tq.HOLDOUT_APIX, np.full(T, PSI + off), TILTS, sh, TILTS)
        assert r["interior"] and r["agree"] and abs(r["psi"] - PSI) < 0.25, (off, r)
        assert r["score"] > r["score_start"], (off, r)
    r = tq.axis_by_common_line(pre, tq.HOLDOUT_APIX, np.full(T, PSI), TILTS, sh, TILTS)
    assert abs(r["turn_deg"]) < tq.AXIS_CL_ADOPT_DEG, r


def test_angle_refinement_keeps_the_axis_when_it_is_not_fitted():
    """refine_tilt_angles moves the mean of the per-tilt axis angles into psi; with keep_psi (fit_psi off, e.g. after
    the common line set the axis) psi stays as given and the per-tilt angles keep zero mean."""
    rng = np.random.default_rng(0)
    M = 40
    P = np.c_[rng.uniform(-900, 900, (M, 2)), rng.uniform(-150, 150, M)]
    A2 = tilt_matrices(np.zeros(T), TILTS, np.full(T, PSI))[:, :2]
    obs = np.array([[m, t, *(A2[t] @ P[m] + rng.normal(0, 1.0, 2))] for t in range(T) for m in range(M)])
    w = np.ones(len(obs))
    psi_kept, dpsi, _, _, _ = ta.refine_tilt_angles(obs, w, TILTS, PSI + 0.6, M, 0.25, keep_psi=True)
    assert psi_kept == PSI + 0.6 and abs(float(np.mean(dpsi))) < 1e-9
    psi_free, _, _, _, _ = ta.refine_tilt_angles(obs, w, TILTS, PSI + 0.6, M, 0.25)
    assert abs(psi_free - PSI) < abs(PSI + 0.6 - PSI) - 0.1, psi_free     # (fitted: moved towards the truth)


def test_engines_align_at_the_common_line_axis(thin_series, monkeypatch):
    """run_engines without gold: the patches' (stubbed) axis 1.5 deg off; the common line's axis is adopted, the
    patches align again there with the axis held (fit_psi off) and progressive aligns at it; switched off
    (axis_common_line False) the landmarks' axis stands."""
    ims, A, sh = thin_series
    calls = dict(align=[], prog=[])

    def res(psi, method):
        return ta.AlignResult(psi, sh.copy(), np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(0), np.zeros(0, bool),
                              np.zeros(T), sh.copy(), dict(method=method, landmarks=0, seconds=0.0, quality={}),
                              np.full(T, psi), TILTS.copy())

    def fake_align(images, apix, tilt, psi0, s, device=None, log=None, slopes=None, hand=-1.0,
                   *, _landmark_cache: dict | None = None) -> ta.AlignResult:
        calls["align"].append((round(psi0, 2), s.fit_psi))
        return res(PSI + 1.5 if s.fit_psi else psi0, "patches")

    def fake_prog(images, apix, tilt, psi0, s, dev=None, log=None, base=None):
        calls["prog"].append((round(psi0, 2), s.fit_psi, round(base.psi, 2)))
        return res(base.psi if s.fit_psi else psi0, "progressive")

    monkeypatch.setattr(ta, "bead_evidence", lambda *a, **k: dict(n_strong=1, ncc=0.6, z=2.0, blobs=3))
    monkeypatch.setattr(ta, "align_tilt_series", fake_align)
    monkeypatch.setattr(te, "align_by_progressive", fake_prog)
    s = ta.TomoAlignSettings(apix=10.0, thickness_a=1000.0, auto_engines=("contours",))
    best, table = te.run_engines(ims, APIX, TILTS, PSI + 0.3, s, "cpu", image_shape=(260, 260))
    ax = best.info["axis_common_line"]
    assert ax["adopted"] and abs(PSI + 1.5 + ax["turn_deg"] - PSI) < 0.25, ax
    assert abs(ax["confirm_turn_deg"]) <= tq.AXIS_CL_AGREE_DEG, ax
    assert len(calls["align"]) == 2 and calls["align"][1][1] is False and abs(calls["align"][1][0] - PSI) < 0.25
    assert calls["prog"][0][1] is False and abs(calls["prog"][0][0] - PSI) < 0.25
    assert abs(best.psi - PSI) < 0.25 and best.info["psi_from"] == "common line"
    calls["align"].clear()
    calls["prog"].clear()
    best, _ = te.run_engines(ims, APIX, TILTS, PSI + 0.3, replace(s, axis_common_line=False), "cpu",
                             image_shape=(260, 260))
    assert len(calls["align"]) == 1 and "axis_common_line" not in best.info and abs(best.psi - PSI - 1.5) < 1e-6
    # the two halves of the field along the axis disagree: the estimate is not precise enough, the landmarks' axis kept
    real = tq.axis_by_common_line
    monkeypatch.setattr(tq, "axis_by_common_line", lambda *a, **k: dict(real(*a, **k), agree=False))
    calls["align"].clear()
    best, _ = te.run_engines(ims, APIX, TILTS, PSI + 0.3, s, "cpu", image_shape=(260, 260))
    assert len(calls["align"]) == 1 and not best.info["axis_common_line"]["adopted"], best.info["axis_common_line"]
    assert abs(best.psi - PSI - 1.5) < 1e-6 and "psi_from" not in best.info
    # adopted, but the common line of the alignment at the new axis peaks elsewhere: not confirmed, landmarks' kept
    turns = iter([-1.5, 1.2])
    monkeypatch.setattr(tq, "axis_by_common_line", lambda *a, **k: dict(real(*a, **k), turn_deg=next(turns), agree=True,
                                                                          interior=True))
    calls["align"].clear()
    best, _ = te.run_engines(ims, APIX, TILTS, PSI + 0.3, s, "cpu", image_shape=(260, 260))
    ax = best.info["axis_common_line"]
    assert len(calls["align"]) == 2 and not ax["adopted"] and ax["confirm_turn_deg"] == 1.2, ax
    assert abs(best.psi - PSI - 1.5) < 1e-6 and "psi_from" not in best.info
    assert calls["prog"][-1][:2] == (round(PSI + 0.3, 2), True), calls["prog"]   # progressive: settings restored
    # the scan fails (e.g. out of memory): the landmarks' alignment stands
    monkeypatch.setattr(tq, "axis_by_common_line", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of memory")))
    calls["align"].clear()
    best, _ = te.run_engines(ims, APIX, TILTS, PSI + 0.3, s, "cpu", image_shape=(260, 260))
    assert len(calls["align"]) == 1 and "axis_common_line" not in best.info and abs(best.psi - PSI - 1.5) < 1e-6
