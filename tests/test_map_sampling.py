# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model pages' finer map sampling (modelmaps.fourier_upsample / subbox(sampling=), the map menu's "<map> ·
sampling x2"), on the CPU: zero-padding the spectrum reproduces a band-limited map exactly on the finer grid (the
Nyquist plane split between +-k, values and rmsd kept); a fine sub-box made from a wider, tapered cut equals the whole
map's interpolation in its interior to a fraction of a percent of the map's rmsd and the map's own voxels exactly (also
smoothed as the 3D view, and clipped at the box's edge); the fine grid keeps the job map's voxel frame (a peak at an atom
stays at the atom to < 0.05 A, with an origin in the header); and the menu offers the samplings it accepts.

    CELERIS_DEVICE=cpu pytest -q tests/test_map_sampling.py
"""
import numpy as np
import pytest
import torch

from celeris import modelmaps
from celeris.maputil import write_mrc

torch.set_num_threads(2)


def exact_at(v, pts):
    """The whole map's periodic Fourier interpolation (its spectrum zero-padded, Nyquist split) at the points pts = (z,
    y, x) arrays of voxel coordinates, axis by axis: what a whole fine map would hold there."""
    t = torch.as_tensor(np.asarray(v, np.float64))
    for d in range(3):
        n = t.shape[d]
        X = torch.fft.rfft(t, dim=d)
        k = torch.arange(n // 2 + 1, dtype=torch.float64)
        w = torch.full_like(k, 2.0)
        w[0] = 1.0
        if n % 2 == 0:
            w[-1] = 1.0
        x = torch.as_tensor(np.asarray(pts[d], np.float64))
        E = torch.exp(2j * np.pi * x[:, None] * k[None, :] / n) * (w / n)[None, :]
        t = torch.tensordot(X.movedim(d, -1), E.T.to(X.dtype), dims=1).real.movedim(-1, d)
    return t.numpy()


def band_limited(shape, frac=0.9, seed=0):
    """Noise with its spectrum cut at frac x Nyquist: a map with detail to near its pixel size, as a 2 A map at 0.9 A/px."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftn(rng.normal(size=shape))
    kz = np.fft.fftfreq(shape[0])[:, None, None]
    ky = np.fft.fftfreq(shape[1])[None, :, None]
    kx = np.fft.rfftfreq(shape[2])[None, None, :]
    f[np.sqrt(kz ** 2 + ky ** 2 + kx ** 2) > 0.5 * frac] = 0
    return np.fft.irfftn(f, s=shape, axes=(0, 1, 2)).astype(np.float32)


@pytest.mark.parametrize("f", [1.5, 2.0, 2.5, 3.0])
def test_fourier_upsample_is_exact_on_a_band_limited_map(f):
    n = (24, 20, 18)
    z, y, x = np.meshgrid(*[np.arange(k, dtype=np.float64) for k in n], indexing="ij")
    comps = [(0.7, (3, 0, 0), 0.4), (1.1, (0, 5, 2), 1.3), (0.5, (2, 3, 4), -0.6), (0.9, (0, 0, 7), 0.2)]

    def fn(z, y, x, nyq=True):
        out = 0.3 + sum(a * np.cos(2 * np.pi * (k[0] * z / n[0] + k[1] * y / n[1] + k[2] * x / n[2]) + ph) for a, k, ph in comps)
        return out + (0.8 * np.cos(np.pi * x) if nyq else 0)         # the Nyquist plane of x (n even): cos, not sin
    up = modelmaps.fourier_upsample(fn(z, y, x).astype(np.float32), f)
    assert up.shape == tuple(int(round(k * f)) for k in n)
    zf, yf, xf = np.meshgrid(*[np.arange(int(round(k * f))) / f for k in n], indexing="ij")
    assert np.abs(up - fn(zf, yf, xf)).max() < 2e-5 * 4
    # values on the same scale: without the Nyquist term (sampled at whole voxels only) the rmsd is the same on both grids
    v0 = fn(z, y, x, nyq=False).astype(np.float32)
    u0 = modelmaps.fourier_upsample(v0, f)
    assert abs(u0.std() - v0.std()) < 1e-5 and abs(u0.mean() - v0.mean()) < 1e-5
    with pytest.raises(ValueError):
        modelmaps.fourier_upsample(np.zeros((7, 8, 8), np.float32), 1.5)    # 7 x 1.5 points: not a grid


@pytest.mark.parametrize("f", [1.5, 2.0, 2.5, 3.0])
def test_fine_subbox_equals_the_whole_map_inside(tmp_path, f):
    v = band_limited((80, 76, 72))
    rms = float(v.std())
    p = str(tmp_path / "m.mrc")
    write_mrc(p, v, 0.9)
    for centre in ((36.3, 40.1, 41.7), (3.0, 70.0, 40.0)):              # (x, y, z voxels) inside; at the box's edges
        head, sub = modelmaps.subbox(p, centre, 6.0, sampling=f)
        assert head["sampling"] == f and abs(head["step"] - 1 / f) < 1e-9 and head["size"] == list(sub.shape)
        pts = [head["start"][d] + head["step"] * np.arange(sub.shape[d]) for d in range(3)]
        e = sub - exact_at(v, pts)
        inside = centre[0] > 20
        if inside:                                                        # (at the box's edge the cut has no margin there)
            assert e.std() < 0.01 * rms and np.abs(e).max() < 0.1 * rms, (e.std() / rms, np.abs(e).max() / rms)
        # the map's own voxels come through unchanged (every fine point at a whole voxel)
        whole = [np.flatnonzero(np.abs(q - np.round(q)) < 1e-6) for q in pts]
        a = sub[np.ix_(*whole)]
        b = v[np.ix_(*[np.round(pts[d][whole[d]]).astype(int) for d in range(3)])]
        assert a.size > 100 and np.abs(a - b).max() < 1e-4 * rms
        # the same cube as at sampling 1, its points on the map's one fine lattice (fine_period): from within one fine
        # step after its first voxel to within one fine step of its last
        h1, s1 = modelmaps.subbox(p, centre, 6.0)
        for d in range(3):
            assert h1["start"][d] - 1e-6 <= head["start"][d] < h1["start"][d] + head["step"] - 1e-9
            assert abs(head["start"][d] * f - round(head["start"][d] * f)) < 1e-6      # on the lattice of voxel 0
        for d in range(3):
            end = h1["start"][d] + s1.shape[d] - 1
            assert end - head["step"] < pts[d][-1] <= end + 1e-6


@pytest.mark.parametrize("f", [1.5, 2.0, 2.5, 3.0])
def test_moved_centre_keeps_the_fine_lattice(tmp_path, f):
    """A sub-box fetched again about a moved centre (Exemplar while moving) puts its fine points on the same lattice as
    the last one, with the same values there - at 2.5 an odd shift of the cut put them half a fine step off and the mesh
    changed shape at every fetch; the sampling does not change with the centre either."""
    v = band_limited((80, 76, 72), seed=5)
    rms = float(v.std())
    p = str(tmp_path / "m.mrc")
    write_mrc(p, v, 0.9)
    boxes = [modelmaps.subbox(p, (30.2 + k, 38.6 + 0.6 * k, 40.3 - 0.4 * k), 8.0, sampling=f) for k in range(4)]
    assert {h["sampling"] for h, _ in boxes} == {f}
    h0, s0 = boxes[0]
    for h, s in boxes[1:]:
        off = (np.array(h["start"]) - np.array(h0["start"])) * f           # the second box's first point in the first's steps
        assert np.allclose(off, np.round(off), atol=1e-6), off
        o = np.round(off).astype(int)
        a = [slice(max(0, o[d]), min(s0.shape[d], o[d] + s.shape[d])) for d in range(3)]
        b = [slice(a[d].start - o[d], a[d].stop - o[d]) for d in range(3)]
        e = s0[tuple(a)] - s[tuple(b)]
        assert e.size > 1000 and e.std() < 0.01 * rms and np.abs(e).max() < 0.1 * rms, (e.std() / rms, np.abs(e).max() / rms)
    # near the map's edge (a clipped cube) the sampling stays the one asked for
    he, _ = modelmaps.subbox(p, (2.0, 2.0, 2.0), 8.0, sampling=f)
    assert he["sampling"] == f


def test_fine_subbox_smoothed_as_the_view_and_its_size_bound(tmp_path):
    from scipy import ndimage
    v = band_limited((64, 64, 64), seed=3)
    p = str(tmp_path / "m.mrc")
    write_mrc(p, v, 1.2)
    head, sub = modelmaps.subbox(p, (30.0, 31.0, 32.0), 5.0, smooth_a=1.8, sampling=2.0)   # sigma 1.5 voxels
    sm = ndimage.gaussian_filter(v, 1.5)
    z0, y0, x0 = (int(round(x)) for x in head["start"])
    assert head["smooth_a"] == 1.8 and all(float(x).is_integer() for x in head["start"])
    assert np.allclose(sub[::2, ::2, ::2], sm[z0:z0 + (sub.shape[0] + 1) // 2, y0:y0 + (sub.shape[1] + 1) // 2,
                                               x0:x0 + (sub.shape[2] + 1) // 2], atol=1e-5)
    # a large radius: a lower sampling keeps the cube at most FINE_MAX points an axis (head sampling says which)
    hb, sb = modelmaps.subbox(p, (32.0, 32.0, 32.0), 60.0, sampling=3.0)
    assert hb["sampling"] < 3.0 and max(sb.shape) <= modelmaps.FINE_MAX


def test_fine_grid_keeps_the_job_maps_frame(tmp_path):
    """Atoms (A) in a map with an origin in its header: on the fine grid the interpolated peak of each atom's density,
    taken back through start + step x index and the origin as the page does, is at the atom to < 0.05 A."""
    from celeris.modelval import _origin
    apix, n = 0.9136, 64
    origin = np.array([-12.3, 5.1, 7.7])                                 # x, y, z (A)
    rng = np.random.default_rng(4)
    atoms = origin + apix * (np.array([[20.0, 22.0, 24.0], [40.0, 24.0, 30.0], [26.0, 42.0, 38.0]]) + rng.uniform(0, 1, (3, 3)))
    zz, yy, xx = np.meshgrid(*[origin[::-1][d] + apix * np.arange(n) for d in range(3)], indexing="ij")
    v = np.zeros((n, n, n), np.float32)
    for a in atoms:                                                      # sigma 1 A: band-limited at this pixel size
        v += np.exp(-((xx - a[0]) ** 2 + (yy - a[1]) ** 2 + (zz - a[2]) ** 2) / 2.0).astype(np.float32)
    p = str(tmp_path / "m.mrc")
    write_mrc(p, v, apix, origin_a=origin)
    o = np.asarray(_origin(p, apix), float)
    assert np.allclose(o, origin, atol=1e-4)
    for f in (1.5, 2.0, 3.0):
        for a in atoms:
            vox = (a - o) / apix                                         # the page's frame: x, y, z voxels of the map
            head, sub = modelmaps.subbox(p, vox, 3.0, sampling=f)
            near = np.round((vox[::-1] - np.array(head["start"])) / head["step"]).astype(int)
            w = sub[near[0] - 3:near[0] + 4, near[1] - 3:near[1] + 4, near[2] - 3:near[2] + 4]
            i = np.array(np.unravel_index(np.argmax(w), w.shape)) + near - 3
            peak = []
            for d in range(3):                                           # a parabola through the peak and its neighbours
                e = np.eye(3, dtype=int)[d]
                fm, f0, fp = sub[tuple(i - e)], sub[tuple(i)], sub[tuple(i + e)]
                peak.append(i[d] + 0.5 * (fm - fp) / (fm - 2 * f0 + fp))
            pos = o + apix * (np.array(head["start"]) + head["step"] * np.array(peak))[::-1]
            assert np.linalg.norm(pos - a) < 0.05, (f, pos - a)


def test_menu_samplings():
    opts = modelmaps.sampling_options(0.9136)
    assert [x["s"] for x in opts] == list(modelmaps.SAMPLINGS) and max(modelmaps.SAMPLINGS) == 3.0
    assert opts[1]["label"] == "sampling ×2" and abs(opts[1]["grid_a"] - 0.457) < 1e-3
    assert modelmaps.sampling_of(1) == 1.0 and modelmaps.sampling_of("2") == 2.0 and modelmaps.sampling_of(None) == 1.0
    for bad in (1.7, 4, 0.5, "x"):
        with pytest.raises(ValueError):
            modelmaps.sampling_of(bad)
