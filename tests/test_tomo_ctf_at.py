# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where a tilt's defocus is measured (tomo_io.CTF_AT_MODEL). A TomoMotionCtf strip fit gives the defocus of the
specimen at the image centre; TomoExtract, TomoCtfRefine and the RELION export go by depth from the tomogram origin
(defocus = U + hand x [A X]_z), and the origin projects to the tilt's shift s, not to the centre. Read as the origin's,
a strip fit was off by hand x tan(tilt) x the shift across the axis for every particle of the tilt. CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_ctf_at.py
"""
import os
import types

import numpy as np
import pytest

from celeris import tomo_extract as te
from celeris import tomo_io as tio
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, tilt_matrices

TILTS = np.array([-45.0, 0.0, 30.0, 60.0])
PSI = 85.0
SH = np.array([[300.0, -200.0], [40.0, 25.0], [-800.0, 100.0], [300.0, -200.0]])
U0 = 30000.0


def _set(hand=-1.0, at=tio.CTF_AT_IMAGE, **ser):
    n = len(TILTS)
    rec = dict(name="TS_1", ctf=True, hand=hand, aligned=True, kv=300.0, cs_mm=2.7, amp_contrast=0.1, apix=10.0,
               mic_apix=10.0, **ser)
    if at:
        rec["ctf_at"] = at
    cols = dict(ts=np.zeros(n, np.int32), tilt_deg=TILTS.astype(np.float32), enabled=np.ones(n, bool),
                x_tilt=np.zeros(n, np.float32), y_tilt=TILTS.astype(np.float32), z_rot=np.full(n, PSI, np.float32),
                x_shift_a=SH[:, 0].astype(np.float32), y_shift_a=SH[:, 1].astype(np.float32),
                pre_exposure=np.arange(n, dtype=np.float32), defocus_u=np.full(n, U0 + 150, np.float32),
                defocus_v=np.full(n, U0 - 150, np.float32), defocus_angle=np.full(n, 30.0, np.float32),
                ctf_fit_res_a=np.full(n, 8.0, np.float32), frames=np.ones(n, np.int32),
                axis_deg=np.full(n, PSI, np.float32), defocus_nominal_um=np.full(n, -3.0, np.float32),
                z_value=np.arange(n, dtype=np.int32), order=np.arange(n, dtype=np.int32),
                tilt_uid=np.arange(1, n + 1, dtype=np.int64), has_movie=np.zeros(n, bool))
    return TiltSeriesSet([rec], cols)


def _physical(X, hand):
    """Defocus (T, P) of points X on the specimen plane z = 0 when the tilt's defocus U0 is the image centre's:
    tests/tomo_sim.ctf_gradient_series's model (the camera height of the plane at image position p, less that at the
    centre), written out independently of the code under test."""
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    out = np.zeros((len(TILTS), len(X)))
    for t, a in enumerate(A):
        p = X @ a[:2].T + SH[t]

        def zc(q):
            return -(a[0, 2] * (q[..., 0] - SH[t, 0]) + a[1, 2] * (q[..., 1] - SH[t, 1])) / a[2, 2]
        out[t] = U0 + hand * (zc(p) - zc(np.zeros(2)))
    return out


def _plan(ts, hand=None):
    X = np.array([[0.0, 0.0, 0.0], [700.0, 0.0, 0.0], [-500.0, 400.0, 0.0]])
    g = te.ExtractGeometry(bin=1.0, box=16, crop=16)
    p = te.plan_series(ts, 0, X, 10.0, (400, 400), g, 1e9, 1, hand=hand)
    return X, 0.5 * (p.ctf[..., 0] + p.ctf[..., 1])


@pytest.mark.parametrize("hand", [-1.0, 1.0])
def test_extraction_reads_a_strip_fit_as_the_image_centres(hand):
    """Per particle and tilt: with the record the extraction's defocus is the physical model's to 0.01 A; without it
    (a series of a job made before, a RELION star) it is what it was, off by up to 300 A at 60 deg for a 173 A shift
    across the axis."""
    X, got = _plan(_set(hand))
    want = _physical(X, hand)
    assert np.abs(got - want).max() < 0.05, np.abs(got - want).max()
    _, old = _plan(_set(hand, at=None))
    d = (old - want)[:, 0]
    assert np.allclose(old - want, d[:, None], atol=0.05)                 # one offset per tilt, every particle
    assert abs(abs(d[3]) - 299.8) < 0.5 and abs(abs(d[0]) - 173.1) < 0.5 and abs(d[1]) < 1e-3, d
    assert np.sign(d[3]) == -hand                                         # (tilt +60, hand -1: read 300 A too high)
    A = tilt_matrices(np.zeros(4), TILTS, np.full(4, PSI))
    assert np.allclose(tio.ctf_origin_offset(_set(hand).series[0], A, SH), -d, atol=0.05)
    # the reader's own hand (TomoExtract's override) turns the offset with the gradient
    _, flipped = _plan(_set(hand), hand=str(int(-hand)) if hand > 0 else "+1")
    assert np.abs(flipped - _physical(X, -hand)).max() < 0.05


def test_no_record_no_change_and_bad_rows():
    A = tilt_matrices(np.zeros(4), TILTS, np.full(4, PSI))
    assert not tio.ctf_origin_offset(dict(hand=-1), A, SH).any()
    assert not tio.ctf_origin_offset(dict(hand=-1, ctf_at="tomogram"), A, SH).any()
    sh = SH.copy()
    sh[2] = np.nan                                                        # (a tilt without an alignment)
    o = tio.ctf_origin_offset(dict(hand=-1, ctf_at=tio.CTF_AT_IMAGE), A, sh)
    assert o[2] == 0 and np.isfinite(o).all() and o[3] != 0


def test_tomomotionctf_records_where_it_fits():
    """A job made with the model records the image centre for the series it fits; a job made before, or ctf none,
    records nothing; ctf keep leaves the input's record."""
    from celeris import tomo_preprocess as tp
    new = types.SimpleNamespace(params=dict(ctf_at_model=tio.CTF_AT_MODEL))
    old = types.SimpleNamespace(params={})
    fit, keep, none = (types.SimpleNamespace(ctf=m) for m in ("fit", "keep", "none"))
    ser = {}
    tp._at_record(ser, fit, new)
    assert ser == dict(ctf_at=tio.CTF_AT_IMAGE)
    tp._at_record(ser, keep, new)
    assert ser == dict(ctf_at=tio.CTF_AT_IMAGE)
    tp._at_record(ser, none, new)
    assert ser == {}
    ser = dict(ctf_at=tio.CTF_AT_IMAGE)
    tp._at_record(ser, fit, old)                                          # (an older job run again: as it ran)
    assert ser == {}
    s = tp.TomoMotionCtfSettings()
    assert "ctf_at_model" not in tio.params_of(s)                         # (a job parameter, not a setting)


def test_relion_star_carries_the_origins_defocus(tmp_path):
    """RELION reads a tilt's defocus as the tomogram centre's. The exported star holds the strip fit carried there,
    so the star read again (no record: RELION's meaning) gives every particle the defocus the extraction used."""
    P = Project(str(tmp_path / "prj"))
    ts = _set()
    star = tio.write_relion_tilt_series(P, ts, str(tmp_path / "relion"))
    (ser, cols), = tio.read_relion_tilt_series(star)
    assert "ctf_at" not in ser
    back = TiltSeriesSet([dict(ser, ctf=True)], dict(cols, ts=np.zeros(len(cols["tilt_deg"]), np.int32)))
    X, a = _plan(ts)
    order = np.argsort(np.asarray(back.tilts["tilt_deg"]))               # (the star's rows: acquisition order)
    _, b = _plan(back)
    assert np.abs(a[np.argsort(TILTS)] - b[order]).max() < 0.1
    _, plain = _plan(_set(at=None))
    assert np.abs(a - plain).max() > 250


@pytest.mark.parametrize("hand", [-1.0, 1.0])
def test_subtomogram_3d_ctf_reads_a_strip_fit_as_the_image_centres(hand):
    """SubtomoRefine's 3D CTF (sta3d.ctf3d: defocus of X = U_t + hand x [A X]_z, the tilt's value read as the
    origin's) takes the same record as TomoExtract: its tilts' defocus (sta3d_job.series_tilt_ctf) plus the depth
    term is the physical model's; without the record the columns are read as they are."""
    from celeris import sta3d_job
    X = np.array([[0.0, 0.0, 0.0], [700.0, 0.0, 0.0], [-500.0, 400.0, 0.0]])
    tc = sta3d_job.series_tilt_ctf(_set(hand), 0)
    assert tc.hand == hand
    got = 0.5 * (tc.defocus[:, 0] + tc.defocus[:, 1])[:, None] + tc.hand * np.einsum("tj,pj->tp", tc.A[:, 2, :], X)
    assert np.abs(got - _physical(X, hand)).max() < 0.05
    old = sta3d_job.series_tilt_ctf(_set(hand, at=None), 0)
    assert np.allclose(old.defocus[:, 0], U0 + 150) and np.allclose(old.defocus[:, 1], U0 - 150)
    assert np.abs(old.defocus[:, 0] - tc.defocus[:, 0]).max() > 100          # (the offset the record adds)


def test_subtomogram_3d_ctf_refuses_a_tilt_without_ctf_values():
    """SubtomoRefine's 3D CTF of a series where one enabled tilt has no defocus: sta3d.ctf3d sums every tilt's CTF
    into every Fourier voxel (weight 0 outside the tilt's slice, and 0 x NaN = NaN), so the whole CTF of every
    particle of that tomogram was NaN. series_tilt_ctf refuses it, naming the tilt; a disabled tilt does not matter."""
    import torch
    from celeris import sta3d, sta3d_job
    ts = _set()
    ts.tilts["defocus_u"][2] = np.nan
    with pytest.raises(ValueError, match="no CTF values.*30"):
        sta3d_job.series_tilt_ctf(ts, 0)
    ts.tilts["enabled"][2] = False
    tc = sta3d_job.series_tilt_ctf(ts, 0)
    assert len(tc.A) == 3
    C, _ = sta3d.ctf3d(tc, np.zeros((1, 3)), 8, 10.0, "cpu")
    assert bool(torch.isfinite(C).all())


def test_a_tilt_without_ctf_values_is_refused_not_cut_into_nan_images():
    """A series with CTF columns where one used tilt has no defocus (a RELION star with an empty value): the series-level
    `ctf` check passed and the extraction's CTF (premultiplied into the images) became NaN. The plan refuses it, naming
    the tilt; tilts past max_dose are not used and do not matter."""
    ts = _set()
    ts.tilts["defocus_u"][2] = np.nan
    with pytest.raises(ValueError, match="no CTF"):
        _plan(ts)
    X = np.array([[0.0, 0.0, 0.0]])
    g = te.ExtractGeometry(bin=1.0, box=16, crop=16)
    p = te.plan_series(ts, 0, X, 10.0, (400, 400), g, 1.5, 1)              # pre-exposure 2: past max_dose
    assert np.isfinite(p.ctf[..., :2][p.vis]).all()
    with pytest.raises(ValueError, match="no CTF"):                          # max_dose 0: every tilt is used
        te.plan_series(ts, 0, X, 10.0, (400, 400), g, 0.0, 1)
    g0 = te.ExtractGeometry(bin=1.0, box=16, crop=16, ctf="none")           # ctf none: w = 1 whatever the defocus
    te.plan_series(ts, 0, X, 10.0, (400, 400), g0, 1e9, 1)
    gp = te.ExtractGeometry(bin=1.0, box=16, crop=16, premultiply=False)    # not premultiplied: the images do not
    p = te.plan_series(ts, 0, X, 10.0, (400, 400), gp, 0.0, 1)              # use the CTF, cut as before
    assert p.vis[2].any()


@pytest.mark.parametrize("z0", [0.0, 300.0])
def test_warp_export_defocus_is_the_extractions_at_the_volume_centre(z0):
    """The Warp export's per-tilt defocus (Warp: of the volume's centre, here X = (0, 0, z0)) is what TomoExtract
    cuts a particle at that point with. It took the strip fit's offset at the shift moved to the centre instead of
    the series' own: off by hand x z0 x sin^2 / cos of the tilt (300 Å offset: 450 Å at 60 deg)."""
    from celeris import warp_export as wx
    ts = _set()
    ts.series[0]["tomogram"] = dict(z_offset_a=z0)
    tab = ts.table(0)
    df = wx.centre_defocus(ts.series[0], tab, wx.series_geometry(ts.series[0], tab, 10.0, 0.0))
    g = te.ExtractGeometry(bin=1.0, box=32, crop=32)
    plan = te.plan_series(ts, 0, np.array([[0.0, 0.0, z0]]), 10.0, (2000, 2000), g, 0.0, 1)
    assert np.abs(df[:, 0] - plan.ctf[:, 0, 0]).max() < 0.05
    assert np.abs(df[:, 1] - plan.ctf[:, 0, 1]).max() < 0.05
