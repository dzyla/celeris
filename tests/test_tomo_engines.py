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

from tomo_sim import phantom, tilt_series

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
