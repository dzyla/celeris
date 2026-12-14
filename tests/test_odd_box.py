# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Odd boxes in the 3D projector: centred with the even box's checkerboard (-1)^(kx + ky) - a centre at b / 2 -
while maps and images are centred at b // 2, every projection of an odd box comes out half a pixel off in x and y
(a 17^3 Gaussian's identity projection 31 % off in relative L2, centroid +0.5 px) and its back-projection likewise;
at pad 1 (an odd padded grid) the fftshift index also scrambles the spectrum (55 % off). Checked against
tests/projection_oracle.py (a direct DFT about b // 2) and by a reconstruction from oracle projections, for odd and even boxes."""

import pytest
import torch

from celeris import abinitio as ab, gpu
from projection_oracle import forward


def _frequencies(b):
    ky = torch.fft.fftfreq(b, dtype=torch.float64) * b
    kx = torch.fft.rfftfreq(b, dtype=torch.float64) * b
    y, x = torch.meshgrid(ky, kx, indexing="ij")
    return torch.stack([x.flatten(), y.flatten()], 1)


def _blob(b, sigma=1.6, c=(1.3, -0.7, 0.4)):
    z, y, x = torch.meshgrid(*(torch.arange(b, dtype=torch.float64) - b // 2,) * 3, indexing="ij")
    return torch.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / sigma ** 2)


def _rotations(n, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.T
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


@pytest.mark.parametrize("b", [16, 17])
@pytest.mark.parametrize("pad", [2, 1])
def test_identity_projection_is_centred(b, pad):
    dev = gpu.default()
    g = _blob(b).float()
    V = ab.Volume(b, dev, pad=pad)
    V.set_real(g)
    im = torch.fft.irfft2(V.project(torch.eye(3, device=dev)[None]), s=(b, b), norm="forward")[0].cpu()
    truth = g.sum(0)
    yy, xx = torch.meshgrid(torch.arange(b, dtype=torch.float32), torch.arange(b, dtype=torch.float32), indexing="ij")
    for w in (xx, yy):
        assert abs(float((im * w).sum() / im.sum() - (truth * w).sum() / truth.sum())) < 1e-3
    assert float(torch.linalg.norm(im - truth) / torch.linalg.norm(truth)) < 1e-4


@pytest.mark.parametrize("b", [8, 9])
def test_projection_matches_oracle(b):
    dev = gpu.default()
    v = torch.randn(b, b, b, generator=torch.Generator().manual_seed(29))
    A = torch.stack([torch.eye(3), torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]),
                     torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])])
    k = _frequencies(b)
    keep = k.square().sum(1) < (b / 2 - 1) ** 2
    exact = forward(v, A, k[keep])
    V = ab.Volume(b, dev, pad=2)
    V.set_real(v)
    got = V.project(A.to(dev)).reshape(len(A), -1)[:, keep.to(dev)].cpu().to(torch.complex128)
    assert torch.allclose(got, exact, atol=2e-6, rtol=2e-5)
    # the masked path and the per-particle scores take the same phase
    kp = torch.as_tensor(keep.reshape(b, b // 2 + 1))
    got_k = V.project(A.to(dev), kp.to(dev)).cpu().to(torch.complex128)
    assert torch.allclose(got_k, exact, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("b", [16, 17])
def test_reconstruction_from_oracle_projections(b):
    """Images made by the direct DFT (centre b // 2) at 600 random orientations, back-projected and solved: the map
    within the trilinear interpolation's error of the truth (relative L2: 3.5 % at 16, 2.9 % at 17; the odd box was
    12.4 %, blurred by half-pixel offsets in every view's plane)."""
    dev = gpu.default()
    v = _blob(b, sigma=1.4)
    A = _rotations(600, 7)
    k = _frequencies(b)
    x = torch.cat([forward(v, A[i:i + 25], k) for i in range(0, len(A), 25)]).reshape(len(A), b, b // 2 + 1)
    V = ab.Volume(b, dev, pad=2)
    V.insert(x.to(torch.complex64).to(dev), torch.ones(x.shape, device=dev), A.float().to(dev), kmax=b / 2)
    V.solve(1e-3)
    rec = V.real().cpu().double()
    err = float((rec - v).norm() / v.norm())
    assert err < 0.05, err


@pytest.mark.parametrize("b1,b", [(32, 31), (32, 33), (31, 32), (33, 32), (32, 23), (23, 32), (31, 24), (24, 31),
                                  (32, 24), (24, 32)])
def test_to_box_keeps_the_centre_for_any_parity(b1, b):
    """abinitio._to_box (and class3d.rebox, which calls it) Fourier-crops / pads about the centre voxel n // 2: a
    Gaussian at the centre of b1 is the same Gaussian, its width scaled b / b1, at the centre of b. It offset the
    spectra by (b - b1) // 2, one index off for an even box cropped to an odd one or an odd box padded to an even one
    (relative error 0.57 / 1.39 for 32 -> 31 / 23 -> 32)."""
    s = 3.0

    def g(n, sig):
        r = torch.arange(n, dtype=torch.float32) - n // 2
        e = torch.exp(-r ** 2 / (2 * sig * sig))
        return e[:, None, None] * e[None, :, None] * e[None, None, :]

    out = ab._to_box(g(b1, s), b, "cpu")
    ref = g(b, s * b / b1)
    out, ref = out / out.sum(), ref / ref.sum()
    assert float((out - ref).norm() / ref.norm()) < 2e-3
