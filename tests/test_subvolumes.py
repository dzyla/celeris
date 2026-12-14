# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Missing-wedge masks and 3D subvolume crops (subvolumes.py), the wedge sign pinned against Dynamo itself.

    CELERIS_DEVICE=cpu pytest -q tests/test_subvolumes.py
    DYNAMO_ROOT=/path/to/dynamo pytest -q -s tests/test_subvolumes.py      # + the comparisons with Dynamo
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_ref import needs_dynamo, run  # noqa: E402

from celeris import dewedge  # noqa: E402
from celeris import dynamo_io as dio  # noqa: E402
from celeris import subvolumes as sv  # noqa: E402
from celeris.tomo_io import tilt_matrices  # noqa: E402


def _y_normals(tilts_deg):
    """Beam directions of a single-axis series about y, as a Celeris series has them (tilt matrices' third rows)."""
    t = np.asarray(tilts_deg, np.float64)
    return tilt_matrices(np.zeros_like(t), t, np.full_like(t, 85.0))[:, 2, :]


def _agree(a, b, nyquist=True, radius=None):
    """Share of the rfftn grid where two masks agree; nyquist=False leaves the Nyquist planes of an even box out
    (+ and - Nyquist are one sample there, so the side a mask puts them on is a convention); radius (Fourier voxels)
    keeps only |k| below it."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = a.shape[0]
    k, kx = np.fft.fftfreq(n), np.fft.rfftfreq(n)
    keep = np.ones(a.shape, bool)
    if not nyquist:
        keep &= (np.abs(k)[:, None, None] < 0.5) & (np.abs(k)[None, :, None] < 0.5) & (kx[None, None, :] < 0.5)
    if radius is not None:
        keep &= np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2) * n < radius
    return float((a[keep] == b[keep]).mean())


def _half(full_centred):
    """A Dynamo Fourier mask (z, y, x as read from .em; zero frequency at voxel n // 2) on the rfftn half grid."""
    return np.fft.ifftshift(np.asarray(full_centred) > 0.5)[..., : full_centred.shape[-1] // 2 + 1]


# ------------------------------------------------------------------------------------------------ wedge masks
def test_ftype1_matches_measured_planes():
    w = sv.Wedge(1, -60.0, 60.0, 0.0, 0.0, None)
    for box in (32, 33):
        m = sv.wedge_mask(w, box, None, "cpu")
        assert m.shape == (box, box, box // 2 + 1) and m.dtype == torch.bool
        planes = _y_normals(np.arange(-60, 61, 3))
        ref = dewedge.measured_mask((box,) * 3, planes, "cpu", tol=0.0)
        thick = dewedge.measured_mask((box,) * 3, planes, "cpu")       # planes half a Fourier voxel thick
        a, b = _agree(m.numpy(), ref.numpy()), _agree(m.numpy(), thick.numpy())
        print("box %d: ftype 1 vs the planes of -60..60 step 3: %.4f (planes of zero thickness), %.4f (dewedge's "
              "default thickness)" % (box, a, b))
        assert a > 0.99
        assert not (m & ~thick).any() and b > 0.95                     # the thick planes only widen the two edges


def test_ftype1_orientation_and_sign():
    """Celeris's tilt geometry: the plane of tilt t holds k_z = tan(t) k_x (beam (-sin t, 0, cos t), tilt_matrices'
    third row). With -54 / +66, (k_x, k_z) at +62 deg from the k_x axis is measured, at -62 deg it is not."""
    box = 64
    m = sv.wedge_mask(sv.Wedge(1, -54.0, 66.0, 0.0, 0.0, None), box, None, "cpu").numpy()
    r = 20
    for ang, want in ((62.0, True), (-62.0, False), (-50.0, True), (50.0, True), (80.0, False), (0.0, True)):
        kx = int(round(r * np.cos(np.radians(ang))))
        kz = int(round(r * np.sin(np.radians(ang))))
        assert bool(m[kz % box, 3, kx]) is want, (ang, kx, kz)
    assert m[5, 0, 0] == 0 and m[0, 7, 0] == 1                  # k_z axis missing, k_y (the tilt axis) measured
    # the same wedge from a Celeris series' own beam directions (exact sampling, 2 deg steps)
    m2 = sv.wedge_mask(sv.Wedge(1, -54.0, 66.0, 0.0, 0.0, _y_normals(np.arange(-54, 67, 2))), box, None,
                       "cpu").numpy()
    assert not (m & ~m2).any() and _agree(m, m2) > 0.97                  # edges half a voxel wider (measured_mask)


def test_full_and_unsupported():
    assert bool(sv.wedge_mask(sv.Wedge(0, 0, 0, 0, 0, None), 16, None, "cpu").all())
    assert bool(sv.wedge_mask(sv.Wedge(1, -90, 90, 0, 0, None), 16, None, "cpu").all())
    with pytest.raises(ValueError):
        sv.wedge_mask(sv.Wedge(3, -60, 60, 0, 0, None), 16, None, "cpu")
    with pytest.raises(ValueError):
        sv.wedge_mask(sv.Wedge(1, 60, -60, 0, 0, None), 16, None, "cpu")


@pytest.mark.parametrize("box", [32, 33])
def test_axis_aligned_poses_float32_vs_exact(box):
    """dynamo_matrix comes from float32 matrices (~1e-7 off at axis-aligned poses); the strict edge rule must not
    flip voxels on a plane by that: the same masks as the exact matrices (before EDGE_EPS, 465 of 17,408 voxels at
    box 32, +-45, pose (90, 0, -90))."""
    poses = [(90.0, 0.0, -90.0), (0.0, 90.0, 0.0), (180.0, 0.0, 0.0), (90.0, 90.0, 90.0), (-90.0, 180.0, 45.0),
             (0.0, 90.0, 90.0)]
    for lo, hi in ((-45.0, 45.0), (-54.0, 66.0), (-60.0, 60.0)):
        for ft in (1, 2, 4):
            w = sv.Wedge(ft, lo, hi, lo, hi, None)
            for p in poses:
                M = dio.dynamo_matrix(*p)[0]
                exact = np.round(M) if np.allclose(M, np.round(M), atol=1e-5) else M.copy()
                if p[2] == 45.0:                                       # a 45 deg turn: exact sin / cos
                    exact = np.where(np.abs(np.abs(M) - np.sqrt(0.5)) < 1e-5, np.sign(M) * np.sqrt(0.5),
                                     np.round(M))
                a = sv.wedge_mask(w, box, torch.as_tensor(M), "cpu").numpy()
                b = sv.wedge_mask(w, box, exact, "cpu").numpy()
                assert (a != b).sum() == 0, (lo, hi, ft, p, int((a != b).sum()))


def test_ftype2_and_dual():
    box = 32
    my = sv.wedge_mask(sv.Wedge(1, -50, 60, -40, 45, None), box, None, "cpu").numpy()
    mx = sv.wedge_mask(sv.Wedge(2, -50, 60, -40, 45, None), box, None, "cpu").numpy()
    md = sv.wedge_mask(sv.Wedge(4, -50, 60, -40, 45, None), box, None, "cpu").numpy()
    np.testing.assert_array_equal(md, my | mx)
    assert mx[0, 5, 0] and not mx[5, 0, 0] and mx[0, 0, 5]     # tilt about x: k_x (the axis) and k_y measured
    assert my[0, 5, 0] and my[0, 0, 5] and not my[5, 0, 0]


def test_wedge_frame_is_turned_masks():
    """wedge_mask(w, box, M) is the tomogram's wedge seen from the reference frame: dewedge.turned_masks with
    R = M^T (the reference-frame subvolume is rotate(subvolume, M^T))."""
    box = 24
    M = dio.dynamo_matrix(30.0, 50.0, 110.0)[0]
    R = torch.as_tensor(M.T[None], dtype=torch.float32)
    kv = dewedge._kvec((box,) * 3, "cpu")
    w = sv.Wedge(1, -54.0, 66.0, 0.0, 0.0, None)                      # a range: zero-thickness planes
    ref = dewedge.turned_masks(kv, torch.as_tensor(sv.wedge_normals(w)[0], dtype=torch.float32), R, 0.0)[0]
    assert _agree(sv.wedge_mask(w, box, torch.as_tensor(M), "cpu").numpy(), ref.numpy()) > 0.9995
    planes = _y_normals(np.arange(-54, 67, 3))                         # a series: dewedge's thickness
    ws = sv.Wedge(1, 0, 0, 0, 0, planes)
    ref = dewedge.turned_masks(kv, torch.as_tensor(planes, dtype=torch.float32), R, 0.5 / box)[0]
    assert _agree(sv.wedge_mask(ws, box, torch.as_tensor(M), "cpu").numpy(), ref.numpy()) > 0.9995


def test_rotated_phantom_coverage():
    """A subvolume with the tomogram's wedge (white noise filtered by it, in the tomogram frame) turned into the
    reference frame (x = X + M r: ref(r) = sub(M r) = rotate(sub, M^T)) has its power where wedge_mask(w, box, M)
    says, not where the transposed pose or the mirrored tilt range put it."""
    from celeris.tomo_pick import rotate
    box = 48
    w = sv.Wedge(1, -54.0, 66.0, 0.0, 0.0, None)
    rng = np.random.default_rng(0)
    noise = torch.as_tensor(rng.normal(size=(8,) + (box,) * 3).astype(np.float32))   # 8 draws: power averaged
    W = sv.wedge_mask(w, box, None, "cpu")
    subs = torch.fft.irfftn(torch.fft.rfftn(noise, dim=(1, 2, 3)) * W, s=(box,) * 3, dim=(1, 2, 3))
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(np.fft.fftfreq(box), np.fft.fftfreq(box), np.fft.rfftfreq(box),
                                                  indexing="ij")))
    shell = (k > 0.06) & (k < 0.3)                                  # trilinear turning damps higher shells
    for i, (td, ti, na) in enumerate([(30.0, 50.0, 110.0), (-120.0, 75.0, 20.0), (60.0, 120.0, -80.0)]):
        M = dio.dynamo_matrix(td, ti, na)[0]
        p = sum((torch.fft.rfftn(rotate(s, torch.as_tensor(M.T[None]))[0]).abs() ** 2).numpy() for s in subs)
        thr = np.median(p[shell & sv.wedge_mask(w, box, torch.as_tensor(M), "cpu").numpy()]) * 0.25
        seen = p > thr
        scores = {}
        for name, mask in (("M", sv.wedge_mask(w, box, torch.as_tensor(M), "cpu")),
                           ("M^T", sv.wedge_mask(w, box, torch.as_tensor(M.T), "cpu")),
                           ("mirrored range", sv.wedge_mask(sv.Wedge(1, -66.0, 54.0, 0, 0, None), box,
                                                            torch.as_tensor(M), "cpu"))):
            mask = mask.numpy()
            scores[name] = (float(p[shell & mask].sum() / p[shell].sum()), float((seen == mask)[shell].mean()))
        print("pose %d: power inside / voxel agreement %s" % (i, {k_: "%.3f / %.3f" % v for k_, v in scores.items()}))
        # measured on 3 poses: M 0.948-0.950 / 0.964-0.966, M^T 0.597-0.710 / 0.476-0.632, mirrored range
        # 0.876-0.884 / 0.862-0.872 (the trilinear turn leaks ~5 % of the power across the wedge's edges)
        assert scores["M"][0] > 0.94 and scores["M"][1] > 0.95
        assert scores["M^T"][0] < 0.8 and scores["M^T"][1] < 0.75
        assert scores["mirrored range"][0] < scores["M"][0] - 0.04
        assert scores["mirrored range"][1] < scores["M"][1] - 0.06


# ------------------------------------------------------------------------------------------------ crops
def test_crop_many_skips_edges():
    nz, ny, nx = 40, 50, 60
    rng = np.random.default_rng(1)
    tomo = rng.normal(size=(nz, ny, nx)).astype(np.float32)
    box = 16
    c = np.array([[30, 25, 20], [7.4, 25, 20], [8, 25, 20], [30, 7, 20], [30, 25, 32.4], [30, 25, 32.6],
                  [52, 42, 32], [52.6, 25, 20]], np.float64)
    out, kept = sv.crop_many(tomo, c, box)
    want = [i for i in range(len(c)) if dio.crop_cube(tomo, c[i], box) is not None]
    assert want == [0, 2, 4, 6]
    np.testing.assert_array_equal(kept, want)
    assert out.shape == (len(want), box, box, box) and out.dtype == np.float16
    for j, i in enumerate(kept):
        ref = dio.crop_cube(tomo, c[i], box)
        np.testing.assert_allclose(out[j].astype(np.float32), ref - ref.mean(dtype=np.float64), rtol=1e-3, atol=1e-3)
    out[0] = 0                                                       # a copy, not a view of the tomogram
    assert np.abs(dio.crop_cube(tomo, c[0], box)).max() > 0
    # binned: the cut is box * bin wide, so centres within box * bin / 2 of an edge go
    out2, kept2 = sv.crop_many(tomo, c, 8, bin=2)
    np.testing.assert_array_equal(kept2, want)
    assert out2.shape == (len(want), 8, 8, 8)
    out3, kept3 = sv.crop_many(tomo, np.array([[np.nan, 25, 20], [30, 25, 20]]), box)       # NaN: skipped
    np.testing.assert_array_equal(kept3, [1])
    e, k = sv.crop_many(tomo, np.zeros((0, 3)), box)
    assert e.shape == (0, box, box, box) and len(k) == 0


@pytest.mark.parametrize("box,bin_", [(16, 2), (15, 2), (12, 3), (13, 3)])
def test_crop_many_binned_centre(box, bin_):
    """Fourier cropping keeps the particle's voxel at box // 2 (even and odd boxes) and the values (a smooth blob)."""
    n = 80
    r = np.arange(n)
    Z, Y, X = np.meshgrid(r, r, r, indexing="ij")
    c = np.array([41.0, 37.0, 44.0])                                  # x, y, z voxel
    tomo = np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    out, kept = sv.crop_many(tomo, c[None], box, bin=bin_)
    assert list(kept) == [0]
    v = out[0].astype(np.float32)
    assert np.unravel_index(np.argmax(v), v.shape) == (box // 2,) * 3
    # sampled at bin-voxel steps about the centre: the blob's own values (exact Fourier crop of a band-limited blob)
    s = (np.arange(box) - box // 2) * bin_
    ZZ, YY, XX = np.meshgrid(s, s, s, indexing="ij")
    want = np.exp(-(XX ** 2 + YY ** 2 + ZZ ** 2) / (2 * 4.0 ** 2))
    want -= dio.crop_cube(tomo, c, box * bin_).mean(dtype=np.float64)    # the cut cube's mean is removed (kept by binning)
    assert np.abs(v - want).max() < 0.02


@pytest.mark.parametrize("bin_", [1, 2])
def test_crop_many_offset_tomogram(bin_):
    """A tomogram far from zero (mean 1e4, sd 10) keeps its detail: each cube's mean goes before float16 (stored raw,
    float16 kept 10 distinct values, cc 0.974); a 1e5-scale cube cannot be held and raises, naming the centre."""
    rng = np.random.default_rng(2)
    tomo = (1e4 + 10 * rng.normal(size=(40, 40, 40))).astype(np.float32)
    c = np.array([[20.0, 20.0, 20.0], [21.0, 19.0, 20.0]])
    out, kept = sv.crop_many(tomo, c, 16 // bin_, bin=bin_)
    assert list(kept) == [0, 1]
    for j in range(2):
        cube = dio.crop_cube(tomo, c[j], 16).astype(np.float64)
        ref = cube - cube.mean()
        if bin_ > 1:
            from celeris.voltools import fourier_resize
            ref = fourier_resize(torch.as_tensor(ref, dtype=torch.float32), 16 // bin_).numpy()
        cc = np.corrcoef(out[j].astype(np.float64).ravel(), ref.ravel())[0, 1]
        assert cc > 0.999, cc
        assert abs(float(out[j].astype(np.float64).mean())) < 0.05
    loud = (1e5 * rng.normal(size=(40, 40, 40))).astype(np.float32)
    with pytest.raises(ValueError, match="centre 1"):
        sv.crop_many(loud, np.array([[np.nan, 0, 0], [20.0, 20, 20]]), 16 // bin_, bin=bin_)
    bad = tomo.copy()
    bad[20, 20, 20] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        sv.crop_many(bad, c[:1], 16 // bin_, bin=bin_)


# ------------------------------------------------------------------------------------------- against Dynamo
@needs_dynamo
def test_asymmetric_wedge_sign(tmp_path):
    """dynamo_wedge_mask(box, 'type', 1, 'range', [-54 66]), crop off - against wedge_mask at M = I; the mirrored
    range must not fit. -45 / +45 checks the edge rule: whole diagonals lie on its extreme planes."""
    cases = [(32, -54.0, 66.0), (33, -54.0, 66.0), (32, -45.0, 45.0)]
    run(["dwrite(single(dynamo_wedge_mask(%d,'type',1,'range',[%g,%g],'crop',0)),'w%d.em')" % (b, lo, hi, i)
         for i, (b, lo, hi) in enumerate(cases)], tmp_path)
    for i, (box, lo, hi) in enumerate(cases):
        d = _half(dio.read_em(tmp_path / ("w%d.em" % i))[0])
        ours = sv.wedge_mask(sv.Wedge(1, lo, hi, 0.0, 0.0, None), box, None, "cpu").numpy()
        mirror = sv.wedge_mask(sv.Wedge(1, -hi, -lo, 0.0, 0.0, None), box, None, "cpu").numpy()
        a, b = _agree(d, ours, nyquist=False), _agree(d, mirror, nyquist=False)
        print("box %d, %g / %g: agreement %.4f, mirrored range %.4f (with the Nyquist planes: %.4f)"
              % (box, lo, hi, a, b, _agree(d, ours)))
        assert a > 0.98
        if lo != -hi:
            assert b < 0.90


@needs_dynamo
def test_rotated_wedge_matches_dynamo(tmp_path):
    """A particle's reference-frame wedge - dynamo_rot of its tomogram-frame wedge mask by the inverse angles
    -[narot tilt tdrot], and dynamo_wedge_mask's 'eulers' with those inverse angles - against wedge_mask(w, box,
    dynamo_matrix(tdrot, tilt, narot)); also ftypes 2 and 4 at M = I.

    Type 4 is asked with 'yrange' and 'xrange': given one 4-value 'range' [ymin ymax xmin xmax], dynamo_wedge_mask
    uses ymin..ymax for both axes (agreement 1.0000 with that union, 0.9044 with the table's x range at -50 / 60,
    -40 / 45). Celeris uses each axis's own columns."""
    box = 32
    eul = np.array([[30.0, 50.0, 110.0], [-120.0, 75.0, 20.0], [60.0, 120.0, -80.0]])
    np.savetxt(tmp_path / "e.txt", eul, fmt="%.6f")
    run(["E=load('e.txt')", f"W=dynamo_wedge_mask({box},'type',1,'range',[-54,66],'crop',0)",
         "for i=1:size(E,1), inv=-E(i,[3,2,1]); "
         "dwrite(single(dynamo_rot(W,inv)),sprintf('rot%d.em',i)); "
         f"dwrite(single(dynamo_wedge_mask({box},'type',1,'range',[-54,66],'eulers',inv,'crop',0)),"
         "sprintf('eul%d.em',i)); end",
         f"dwrite(single(dynamo_wedge_mask({box},'type',2,'range',[-40,45],'crop',0)),'t2.em')",
         f"dwrite(single(dynamo_wedge_mask({box},'type',4,'yrange',[-50,60],'xrange',[-40,45],'crop',0)),'t4.em')"],
        tmp_path)
    w = sv.Wedge(1, -54.0, 66.0, 0.0, 0.0, None)
    for i, e in enumerate(eul):
        M = dio.dynamo_matrix(*e)[0]
        ours = sv.wedge_mask(w, box, torch.as_tensor(M), "cpu").numpy()
        wrong = sv.wedge_mask(w, box, torch.as_tensor(M.T), "cpu").numpy()
        for kind in ("rot", "eul"):
            d = _half(dio.read_em(tmp_path / ("%s%d.em" % (kind, i + 1)))[0])
            r = box / 2 - 1.5 if kind == "rot" else None           # dynamo_rot zeroes outside a sphere
            a, b = _agree(d, ours, False, r), _agree(d, wrong, False, r)
            print("angles %s, %s: agreement %.4f with M, %.4f with M^T" % (e, kind, a, b))
            assert a > (0.97 if kind == "rot" else 0.98)           # dynamo_rot interpolates the 0/1 mask
            assert b < a - 0.1
    for name, wd in (("t2", sv.Wedge(2, 0, 0, -40.0, 45.0, None)), ("t4", sv.Wedge(4, -50.0, 60.0, -40.0, 45.0, None))):
        d = _half(dio.read_em(tmp_path / (name + ".em"))[0])
        ours = sv.wedge_mask(wd, box, None, "cpu").numpy()
        mirror = sv.wedge_mask(sv.Wedge(wd.ftype, -wd.ymax, -wd.ymin, -wd.xmax, -wd.xmin, None), box, None,
                               "cpu").numpy()
        a, b = _agree(d, ours, nyquist=False), _agree(d, mirror, nyquist=False)
        print("ftype %d: agreement %.4f, mirrored %.4f" % (wd.ftype, a, b))
        assert a > 0.98 and b < a - 0.03
