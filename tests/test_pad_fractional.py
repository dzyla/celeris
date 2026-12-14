# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fractional padding of abinitio.Volume (pad 1.5: refine_particles' step between pad 2 and pad 1). The grid G is the
smallest even 2-3-5-7 size >= pad x b (abinitio.grid_size), every grid operation works in pad = G / b; pad 1 and 2
are unchanged. Checked against tests/projection_oracle.py (a direct DFT about b // 2) for odd and even boxes: the
projection error falls between pad 1's and pad 2's, a reconstruction from oracle projections is as close to the
truth, the symmetry resampling agrees with per-operator insertion, and the solve / FSC-weighting helpers run on a grid
that is not a multiple of the box."""

import pytest
import torch

from celeris import abinitio as ab, gpu
from projection_oracle import forward


def _frequencies(b):
    ky = torch.fft.fftfreq(b, dtype=torch.float64) * b
    kx = torch.fft.rfftfreq(b, dtype=torch.float64) * b
    y, x = torch.meshgrid(ky, kx, indexing="ij")
    return torch.stack([x.flatten(), y.flatten()], 1)


def _blobs(b, seed=1, atoms=12):
    g = torch.Generator().manual_seed(seed)
    z, y, x = torch.meshgrid(*(torch.arange(b, dtype=torch.float64) - b // 2,) * 3, indexing="ij")
    v = torch.zeros(b, b, b, dtype=torch.float64)
    for i in range(3 + atoms):
        c = (torch.rand(3, generator=g, dtype=torch.float64) - 0.5) * 0.5 * b
        s = 1.6 if i < 3 else 0.8
        v += torch.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / s ** 2)
    return v


def _rotations(n, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.T
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def test_grid_size():
    for b in (16, 17, 64, 360, 384, 450):
        assert ab.grid_size(b, 1) == b and ab.grid_size(b, 2) == 2 * b and ab.grid_size(b, 2.0) == 2 * b
    assert [ab.grid_size(b, 1.5) for b in (384, 448, 512)] == [576, 672, 768]
    for b in (16, 17, 33, 97, 101, 250, 333, 450, 511):
        for p in (1.25, 1.5, 1.75):
            G = ab.grid_size(b, p)
            assert G % 2 == 0 and G >= p * b - 1e-9 and ab._smooth(G)
            assert ab.grid_size(b, G / b) == G                      # idempotent: Volume.on, copies at v.pad
            V = ab.Volume(b, "cpu", pad=p, spectrum=False)
            assert V.G == G and V.pad == G / b
    V = ab.Volume(32, "cpu", pad=2, spectrum=False)
    assert V.G == 64 and V.pad == 2 and isinstance(V.pad, int)  # integer pads stay ints (pad 1 / 2 as before)


@pytest.mark.parametrize("b", [16, 17])
def test_projection_error_between_pad_1_and_2(b):
    """Relative L2 error of the projections (gridding-corrected) below 0.9 Nyquist against the direct DFT: pad 1.5
    between pad 1 and pad 2 (box 32, scripts/projection_accuracy.py: 13.2 / 5.2 / 2.8 %). An odd box has no pad 1
    (Volume makes it at pad 2)."""
    dev = gpu.default()
    v = _blobs(b)
    A = _rotations(6, 3)
    k = _frequencies(b)
    keep = k.norm(dim=1) < 0.9 * b / 2
    exact = forward(v, A, k[keep])
    err = {}
    for p in (1, 1.5, 2):
        V = ab.Volume(b, dev, pad=p, grid_correct=True)
        V.set_real(v.float())
        got = V.project(A.float().to(dev)).reshape(len(A), -1)[:, keep.to(dev)].cpu().to(torch.complex128)
        err[p] = float((got - exact).norm() / exact.norm())
    assert err[2] < err[1.5] < 2 * err[2], err
    if b % 2 == 0:
        assert err[1.5] < 0.6 * err[1], err


@pytest.mark.parametrize("b", [32, 33])
def test_identity_projection_is_centred(b):
    """A Gaussian off centre, projected at the identity: centroid and values within the central half of the image as
    the truth's (0.003 px, 1.3 % at box 32; pad 2: 0.011 px, 1.4 %). The trilinear interpolation's aliasing of a grid
    of 1.5 b folds the map's periodic copies half a box away - at the image's edges, where pad 1 and 2 fold them onto
    the particle - so the whole image's centroid is not the measure."""
    dev = gpu.default()
    z, y, x = torch.meshgrid(*(torch.arange(b, dtype=torch.float64) - b // 2,) * 3, indexing="ij")
    g = torch.exp(-0.5 * ((x - 1.3) ** 2 + (y + 0.7) ** 2 + (z - 0.4) ** 2) / 2.5 ** 2).float()
    V = ab.Volume(b, dev, pad=1.5, grid_correct=True)
    V.set_real(g)
    im = torch.fft.irfft2(V.project(torch.eye(3, device=dev)[None]), s=(b, b), norm="forward")[0].cpu()
    truth = g.sum(0)
    yy, xx = torch.meshgrid(torch.arange(b, dtype=torch.float32), torch.arange(b, dtype=torch.float32), indexing="ij")
    m = ((xx - b // 2).abs() < b / 4) & ((yy - b // 2).abs() < b / 4)
    for w in (xx, yy):
        assert abs(float((im * w * m).sum() / (im * m).sum() - (truth * w * m).sum() / (truth * m).sum())) < 0.01
    assert float(torch.linalg.norm((im - truth) * m) / torch.linalg.norm(truth * m)) < 0.02


@pytest.mark.parametrize("b", [16, 17])
def test_reconstruction_from_oracle_projections(b):
    """Direct-DFT images at 600 random orientations, back-projected and solved at pad 1 / 1.5 / 2 (gridding-
    corrected): the map's relative L2 error to the truth at pad 1.5 close to pad 2's (box 16: 32 / 11.9 / 10.5 %;
    17: - / 9.9 / 10.1 %)."""
    dev = gpu.default()
    v = _blobs(b, atoms=4)
    A = _rotations(600, 7)
    k = _frequencies(b)
    x = torch.cat([forward(v, A[i:i + 25], k) for i in range(0, len(A), 25)]).reshape(len(A), b, b // 2 + 1)
    err = {}
    for p in (1, 1.5, 2):
        V = ab.Volume(b, dev, pad=p, grid_correct=True)
        V.insert(x.to(torch.complex64).to(dev), torch.ones(x.shape, device=dev), A.float().to(dev), kmax=b / 2)
        V.solve(1e-3)
        rec = V.real().cpu().double()
        err[p] = float((rec - v).norm() / v.norm())
    assert err[1.5] < 1.25 * err[2], err
    if b % 2 == 0:
        assert err[1.5] < 0.5 * err[1], err


def test_symmetry_resampling_matches_per_operator_insertion():
    """C4: the accumulators resampled once (Volume.symmetrize) vs every image inserted at A @ S, at pad 1.5 - the
    grid operations agree on the fractional grid (same check as pad 2's within a few %)."""
    dev = gpu.default()
    b = 16
    v = _blobs(b, atoms=4)
    ops = ab.symmetry_ops("C4").to(dev)
    A = _rotations(150, 11)
    k = _frequencies(b)
    x = torch.cat([forward(v, A[i:i + 25], k) for i in range(0, len(A), 25)]).reshape(len(A), b, b // 2 + 1)
    x, w = x.to(torch.complex64).to(dev), torch.ones(x.shape, device=dev)
    maps = []
    for resample in (False, True):
        V = ab.Volume(b, dev, pad=1.5, grid_correct=True)
        V.insert(x, w, A.float().to(dev), kmax=b / 2, ops=None if resample else ops)
        if resample:
            V.symmetrize(ops)
        V.solve(1e-3)
        maps.append(V.real().cpu().double())
    assert float((maps[0] - maps[1]).norm() / maps[0].norm()) < 0.05


def test_helpers_on_a_fractional_grid():
    """sampling_wiener (with the calibration on the cut maps), _regularise_solve, filter_shells, lowpass, rotate, on()
    and acc_shells at pad 1.5 on an odd box whose grid (28) is not 1.5 x 17: the maps as close to the truth as pad 2's."""
    dev = gpu.default()
    b = 17
    v = _blobs(b, atoms=4)
    A = _rotations(200, 5)
    k = _frequencies(b)
    x = torch.cat([forward(v, A[i:i + 25], k) for i in range(0, len(A), 25)]).reshape(len(A), b, b // 2 + 1)
    x, w = x.to(torch.complex64).to(dev), torch.ones(x.shape, device=dev)
    err = {}
    for p in (2, 1.5):
        halves = []
        for h in (0, 1):
            V = ab.Volume(b, dev, pad=p, grid_correct=True, spectrum=False)
            V.insert(x[h::2], w[h::2], A[h::2].float().to(dev), kmax=b / 2)
            halves.append(V)
        G = halves[0].G
        assert halves[0].acc_shells().shape == (G, G, G // 2)
        ab.sampling_wiener(halves[0], halves[1], calibrate=True)
        err[p, "wiener"] = max(float((V.real().cpu().double() - v).norm() / v.norm()) for V in halves)
        U = ab.Volume(b, dev, pad=p, grid_correct=True, spectrum=False)
        U.insert(x, w, A.float().to(dev), kmax=b / 2)
        ab._regularise_solve(U, fsc=torch.linspace(1, 0.5, 12))
        err[p, "reg"] = float((U.real().cpu().double() - v).norm() / v.norm())
        U.filter_shells(torch.ones(20, device=dev))
        U.rotate(torch.eye(3))
        err[p, "rotate"] = float((U.real().cpu().double() - v).norm() / v.norm())
        W = U.on(dev)
        assert W.G == U.G and W.pad == U.pad
        ab.lowpass(U, 4.0, b)
    assert halves[0].G == 28
    for kind in ("wiener", "reg", "rotate"):
        assert err[1.5, kind] < 1.3 * err[2, kind] + 0.01, err


def test_refine_pad_order(monkeypatch):
    """refine_pad takes the first of REFINE_PADS whose estimate fits (pad 2's estimate: REFINE_FIXED + REFINE_BYTES
    per (2b)^3); with 1.5 in the list (it is not by default: measured no better than pad 1 where pad 2 does not fit) a
    memory between the two estimates gives 1.5."""
    b = 100
    assert ab.REFINE_PADS[0] == 2 and ab.REFINE_PADS[-1] == 1
    assert ab.refine_peak(b, 1, 2) == ab.REFINE_FIXED + 8 * ab.REFINE_BYTES * b ** 3
    assert ab.refine_peak(b, 1, 1) < ab.refine_peak(b, 1, 1.5) < ab.refine_peak(b, 1, 2)
    monkeypatch.setattr(ab, "REFINE_PADS", (2, 1.5, 1))
    p2, p15 = ab.refine_peak(b, 1, 2), ab.refine_peak(b, 1, 1.5)
    for free, want in ((p2 * 1.2, 2), ((p2 + p15) / 2, 1.5), (p15 * 0.9, 1)):
        monkeypatch.setattr(ab, "_free", lambda dev, f=free: f / 0.9)
        assert ab.refine_pad(b, 1, "cpu") == want



def test_fixed_pose_jobs_take_refine3d_pad(monkeypatch):
    """Reconstruct, ParticleCurve and Best micrographs take refine_pad (the same particles: the same pad as Refine3D);
    the Sieve's four accumulators and scorer take SIEVE_SHARE of it. A 24 GB budget at the boundaries (with
    auto_pad's 448 b^3 Reconstruct would get pad 1 from box ~364 while Refine3D keeps pad 2 to ~438)."""
    import inspect
    from celeris import bestmics, particlecurve, reconstruct, sieve
    for mod in (reconstruct, particlecurve, bestmics, sieve):
        assert "refine_pad(" in inspect.getsource(mod) and "auto_pad(" not in inspect.getsource(mod)
    monkeypatch.setattr(ab, "_free", lambda dev: 24e9)
    assert ab.refine_pad(420, 1, "cpu") == 2 and ab.refine_pad(440, 1, "cpu") == 1
    assert ab.refine_pad(370, 1, "cpu", share=ab.SIEVE_SHARE) == 2 and ab.refine_pad(390, 1, "cpu", share=ab.SIEVE_SHARE) == 1
