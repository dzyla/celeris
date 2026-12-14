# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series alignment without gold fiducials, on a simulated textured specimen (blobs, no beads) of known shifts, tilt
axis and tilt-angle offsets: the tilt axis found in the images when the nominal one is far off (EMPIAR-10988's TIFF
movies are the mdoc's frame transposed and turned: axis ~5 deg in them vs the mdoc's 84.7), its orientation from the
defocus gradient, the bead check, and the landmark / projection alignments from such a start."""
import numpy as np
import pytest

from celeris import tomo_align as ta
from celeris.tomo_io import tilt_matrices

from celeris.tomo_reconstruct import project_volume
from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-50, 51, 2.0)
NOMINAL = 84.7


_VOLS = {}


def _settings(**kw):
    return ta.TomoAlignSettings(**dict(dict(apix=APIX, fiducial_nm=0.0, patch_method="landmarks", patch_a=400.0,
                                            n_landmarks=40, thickness_a=1000.0), **kw))


def _series(psi, offsets=None, beads=0, seed=3):
    if beads not in _VOLS:
        _VOLS[beads] = phantom((40, 220, 220), n_beads=beads, n_blobs=500, seed=0)[0]
    vol = _VOLS[beads]
    rng = np.random.default_rng(seed)
    sh = rng.normal(0, 40, (len(TILTS), 2))
    sh[np.argmin(np.abs(TILTS))] = 0
    tilts = TILTS + (0 if offsets is None else offsets)
    ims, A = tilt_series(vol, APIX, tilts, psi, sh, (240, 240), noise=1.0)
    return list(ims), A, sh


@pytest.fixture(scope="module")
def turned():
    return _series(5.3)


def _shift_rms(A, s, truth):
    _, diff = ta.gauge_difference(A, s, truth)
    return float(np.sqrt((diff ** 2).sum(1).mean()))


def _angle_diff(a, b):
    return abs((a - b + 90) % 180 - 90)


def test_find_tilt_axis_far_from_nominal(turned):
    ims, _, _ = turned
    r = ta.find_tilt_axis(ims, APIX, TILTS, NOMINAL, "cpu")
    assert _angle_diff(r["psi"], 5.3) < 2.0
    assert r["nominal_worse"] and r["off_nominal_deg"] > 70


def test_right_nominal_axis_kept():
    ims, A, sh = _series(85.7)
    r = ta.find_tilt_axis(ims, APIX, TILTS, NOMINAL, "cpu")
    assert _angle_diff(r["psi"], 85.7) < 2.0 and r["off_nominal_deg"] < 5
    al = ta.align_tilt_series(ims, APIX, TILTS, NOMINAL, _settings(), "cpu", angle_sigma_deg=0.0)
    assert not al.info["axis"].get("used")
    assert abs(al.psi - 85.7) < 0.5


def test_orient_axis_from_defocus_gradient():
    # RELION: defocus = central + hand x depth; the slope across the axis (along Rz(psi) x) rises with tan(tilt) for hand -1
    for truth in (5.3, 185.3):
        a = np.radians(truth)
        k = 0.02 * np.tan(np.radians(TILTS))
        slopes = np.c_[k * np.cos(a), k * np.sin(a)] + np.random.default_rng(0).normal(0, 1e-3, (len(TILTS), 2))
        psi, how = ta.orient_axis(5.3, TILTS, NOMINAL, slopes, hand=-1.0)
        assert _angle_diff(psi, truth) < 1e-6 and abs(((psi - truth) + 180) % 360 - 180) < 1e-6, how
        psi, _ = ta.orient_axis(5.3, TILTS, NOMINAL, slopes, hand=1.0)       # the other hand: the other orientation
        assert abs(((psi - truth) + 180) % 360 - 180) > 179
    psi, how = ta.orient_axis(185.3, TILTS, NOMINAL)                          # no gradients: nearer the nominal
    assert abs(psi - 5.3) < 1e-6 and "nominal" in how


@pytest.mark.parametrize("method", ["landmarks", "projection"])
def test_align_turned_series(turned, method):
    ims, A, sh = turned
    r = ta.align_tilt_series(ims, APIX, TILTS, NOMINAL, _settings(patch_method=method), "cpu", angle_sigma_deg=0.0)
    assert r.info["axis"]["used"]
    assert _angle_diff(r.psi, 5.3) < 0.6
    assert _shift_rms(A, r.shifts, sh) < 6.0
    # (a landmark residual only from landmarks: projection matching has none to report)
    assert (len(r.obs) > 0 and ta.no_landmark_stats(r) == {}) if method == "landmarks" else \
        (len(r.obs) == 0 and set(ta.no_landmark_stats(r)) == {"held_out_cc", "last_move_a"})


def test_align_without_axis_search_fails_on_turned_series(turned):
    ims, A, sh = turned
    try:
        r = ta.align_tilt_series(ims, APIX, TILTS, NOMINAL, _settings(axis_search=False), "cpu", angle_sigma_deg=0.0)
    except ValueError:
        return                                                               # refused: also right
    # wrong either way: the shifts (the seeded tracker: > 20 Å rms), or the tilt axis (contours follow the patches from
    # tilt to tilt well enough for shifts near the truth, but solve the axis within psi_range_deg of the wrong nominal)
    assert _shift_rms(A, r.shifts, sh) > 20.0 or _angle_diff(r.psi, 5.3) > 20.0


def test_tilt_angle_offsets_recovered():
    """Per-tilt tilt-angle errors (1 deg rms, zero mean) partly recovered from the patches (refine_tilt_angles): on this
    2200 Å field 0.86 -> 0.63 deg rms (a patch moves by x sin(tilt) dtheta: ~1.5 Å at 10 deg, 1000 Å from the axis)."""
    off = np.random.default_rng(5).normal(0, 1.0, len(TILTS))
    off -= off.mean()
    off[np.argmin(np.abs(TILTS))] = 0.0
    ims, A, sh = _series(85.7, offsets=off)
    r = ta.align_tilt_series(ims, APIX, TILTS, NOMINAL, _settings(patch_a=300.0, n_landmarks=60), "cpu",
                             angle_sigma_deg=ta.ANGLE_SIGMA_DEG)
    err = np.asarray(r.y_tilt) - (TILTS + off)
    err -= err.mean()
    assert np.sqrt(np.mean(err ** 2)) < 0.8 * np.sqrt(np.mean(off ** 2))
    _, d = ta.gauge_difference(tilt_matrices(np.zeros(len(TILTS)), TILTS + off, np.full(len(TILTS), 85.7)), r.shifts, sh)
    assert np.sqrt((d ** 2).sum(1).mean()) < 5.0


def test_bead_evidence():
    """Gold beads stand far out of the image's spread; dense texture blobs do not (the phantom's blobs are as dark per
    voxel as protein, its beads 7x)."""
    g, p = ({k: v for k, v in ta.bead_evidence(-project_volume(phantom((30, 160, 160), n_beads=nb, n_blobs=250, seed=1)[0],
                                                                  APIX, tilt_matrices(np.zeros(1), np.zeros(1), np.zeros(1)),
                                                                  np.zeros((1, 2)), (180, 180))[0],
                                               APIX, 10.0, APIX, "cpu").items()} for nb in (20, 0))
    assert g["n_strong"] >= 10 and p["n_strong"] <= 2, (g, p)


def test_a_series_without_landmarks_reports_no_landmark_residual(tmp_path):
    """Projection matching returns its last pass's shift update per tilt where the landmark routes return residuals.
    The job wrote it as resid_a / resid_mean_a and the page, the figure and the job list showed "landmark residual" -
    a number below a quarter pixel by the passes' stopping rule, whatever the fit. Such a series now has no residual:
    held_out_cc and last_move_a instead; the job's mean residual is over the series with landmarks only."""
    import types

    from celeris import tomoview
    T = 9
    info = dict(landmarks=0, held_out_cc=np.linspace(0.2, 0.4, T), seconds=1.0)
    proj = ta.AlignResult(85.0, np.zeros((T, 2)), np.zeros((0, 3)), np.zeros((0, 5)), np.full(T, 1.5), np.ones(T, bool),
                          np.full(T, 1.5), np.zeros((T, 2)), info)
    assert ta.no_landmark_stats(proj) == dict(held_out_cc=0.3, last_move_a=1.5)
    obs = np.zeros((12, 5))
    lm = ta.AlignResult(85.0, np.zeros((T, 2)), np.zeros((4, 3)), obs, np.full(12, 2.5), np.ones(12, bool),
                        np.full(T, 2.5), np.zeros((T, 2)), dict(landmarks=4, seconds=1.0))
    assert ta.no_landmark_stats(lm) == {}
    # the job's numbers: the residual of the series that have one; the others' held-out correlation beside it
    per = [dict(landmarks=4, resid_mean_a=2.5), dict(landmarks=0, resid_mean_a=None, held_out_cc=0.3)]
    assert ta.summary_fit(per) == dict(resid_mean_a=2.5, held_out_cc=0.3, series_without_landmarks=1)
    assert ta.summary_fit(per[1:]) == dict(resid_mean_a=None, held_out_cc=0.3, series_without_landmarks=1)
    assert ta.summary_fit(per[:1]) == dict(resid_mean_a=2.5)
    assert "landmark resid 2.50" in ta.job_key(dict(tilt_series=2, landmarks=4, resid_mean_a=2.5))
    k = ta.job_key(dict(tilt_series=1, landmarks=0, resid_mean_a=None, held_out_cc=0.3))
    assert "resid" not in k and "held-out cc 0.300" in k
    # a job run before (its last shift updates in resid_mean_a, landmarks 0): not shown as a residual either
    assert "resid" not in ta.job_key(dict(tilt_series=1, landmarks=0, resid_mean_a=1.5))
    # the page's per-tilt column of such an older series is named for what it holds
    tilts = dict(ts=np.zeros(T, np.int32), resid_a=np.full(T, 1.5, np.float32), tilt_deg=np.arange(T, dtype=np.float32))
    old = types.SimpleNamespace(tilts=tilts, series=[dict(name="a", alignment=dict(landmarks=0))],
                                rows=lambda i: np.arange(T))
    c = tomoview._series_columns(old, 0)
    assert "resid_a" not in c and np.allclose(c["last_move_a"], 1.5)
    old.series[0]["alignment"]["landmarks"] = 4
    assert "resid_a" in tomoview._series_columns(old, 0)
    # the figure's title and panel
    from celeris.plots_tomo import align_figure
    p = str(tmp_path / "a.png")
    align_figure(p, np.linspace(-60, 60, T), np.zeros((T, 2)), np.zeros((T, 2)), np.full(T, 1.5), np.zeros((0, 3)),
                 85.0, None, last_move_a=1.5, held_out_cc=0.3)
    import json
    import os
    text = open(p.replace(".png", ".plot.json"), encoding="utf-8").read() if os.path.exists(p.replace(".png", ".plot.json")) else ""
    assert os.path.exists(p)
    if text:
        assert "landmark residual" not in text and "Last shift update per tilt" in text and "held-out correlation 0.300" in text
        json.loads(text)



def test_contours_find_a_tilt_whose_coarse_shift_is_beyond_the_search():
    """WIDE_SEARCH: patches followed onto a tilt whose starting shift is off by more than search_a (coarse shifts of a
    thick truth series were 160 - 240 Å off at its highest tilts, the search 160 Å) are matched again in wider
    windows: the tilt keeps observations and its shift is found."""
    import torch
    psi = NOMINAL
    ims, A, sh = _series(psi)
    s = _settings(search_a=60.0, retrack=True)
    x = [ta.bandpass(torch.as_tensor(im, dtype=torch.float32), APIX, s.patch_a / 4, 0.6 * APIX) for im in ims]
    k = int(np.argmax(TILTS))                     # the last tilt on its side: its error is not carried further
    start = sh.copy()
    start[k] += [150.0, -100.0]                   # 180 Å off, three times the search
    obs, shifts, M, info = ta.track_contours(x, TILTS, psi, start, APIX, s)
    assert (obs[:, 1] == k).sum() >= 3
    ok = np.isfinite(shifts).all(1)
    d = shifts - sh
    d = d - np.median(d[ok], axis=0)              # (the gauge: one common move)
    assert np.hypot(*d[k]) < 2 * APIX
