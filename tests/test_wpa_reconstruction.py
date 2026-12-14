# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Back-projection into the half-grid accumulators (abinitio.Volume.insert / _finish) against the obvious method and
against the truth (CPU, ~20 s).

Volume keeps only the x >= 0 half of the 3D grid: a point with q_x < 0 goes in as its Friedel mate and _finish adds
the mates of the x = 0 plane's points. That must equal inserting every image's FULL 2D spectrum (each frequency
once) into a full grid; the kx = 0 column of the half spectrum holds each frequency and its mate, so it needs half
weight (it counted twice before). And the reconstruction's x = 0 plane must be as right as any other plane.

    pytest -q tests/test_wpa_reconstruction.py
"""
import sys
import os

import torch

from celeris import abinitio as ab

sys.path.insert(0, os.path.dirname(__file__))
from test_abinitio import BLOBS, _volume  # noqa: E402

DEV = "cpu"


def _poses(n, seed):
    g = torch.Generator().manual_seed(seed)
    return ab.euler_to_matrix(torch.rand(n, generator=g) * 360,
                              torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                              torch.rand(n, generator=g) * 360)


def _full_grid_insert(img, A, b, pad, kmax):
    """Every frequency of every image's full 2D spectrum, trilinear into a full G^3 grid (no Friedel trick)."""
    G = b * pad
    Xf = torch.fft.fft2(img, norm="forward")
    k = torch.fft.fftfreq(b) * b
    KY, KX = torch.meshgrid(k, k, indexing="ij")
    chk = (1 - 2 * ((KY.long() + KX.long()) % 2)).float()
    keep = torch.sqrt(KX ** 2 + KY ** 2) <= kmax
    num, den = torch.zeros((G, G, G, 2)), torch.zeros((G, G, G))
    At = A.transpose(1, 2)
    kx, ky = KX[keep], KY[keep]
    for i in range(len(A)):
        p = (kx[:, None] * At[i, :, 0] + ky[:, None] * At[i, :, 1]) * pad + G // 2
        v = torch.view_as_real((Xf[i] * chk)[keep])
        p0 = torch.floor(p)
        f = p - p0
        p0 = p0.long()
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    ix, iy, iz = p0[:, 0] + dx, p0[:, 1] + dy, p0[:, 2] + dz
                    wt = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G) & (iz >= 0) & (iz < G)
                    num.index_put_((iz[ok], iy[ok], ix[ok]), v[ok] * wt[ok, None], accumulate=True)
                    den.index_put_((iz[ok], iy[ok], ix[ok]), wt[ok], accumulate=True)
    return num, den


def test_half_grid_equals_full_spectrum_insertion():
    b, pad, n = 32, 2, 40
    G, H = b * pad, b
    A = _poses(n, 0)
    img = torch.randn((n, b, b), generator=torch.Generator().manual_seed(1))
    V = ab.Volume(b, DEV, pad=pad)
    V.insert(torch.fft.rfft2(img, norm="forward"), torch.ones((n, b, b // 2 + 1)), A, kmax=b / 2 - 1)
    V._finish()
    num_f, den_f = _full_grid_insert(img, A, b, pad, b / 2 - 1)
    den, num = V.den.view(G, G, H), V.num.view(G, G, H, 2)
    for x in (0, 1, 2, H // 2):          # the x = 0 plane included: no double counting there
        assert torch.allclose(den[:, :, x], den_f[:, :, H + x], atol=1e-4), x
        assert torch.allclose(num[:, :, x], num_f[:, :, H + x], atol=1e-4), x


def test_x0_plane_reconstructed_like_the_others():
    """Noisy projections of the blob volume, reconstructed: the spectrum's error on the x = 0 plane vs the truth is that
    of the planes next to it (the error differs from plane to plane with what each holds: 0.034 on x = 3)."""
    b, n = 48, 3000
    truth = ab.Volume(b, DEV)
    truth.set_real(_volume(BLOBS, b))
    A = _poses(n, 2)
    P = truth.project(A)
    img = torch.fft.irfft2(P, s=(b, b), norm="forward")
    img = img + 0.5 * float(img.std()) * torch.randn(img.shape, generator=torch.Generator().manual_seed(3))
    V = ab.Volume(b, DEV)
    V.insert(torch.fft.rfft2(img, norm="forward"), torch.ones(P.shape), A, kmax=b / 2 - 1)
    ab._regularise_solve(V, 0.002)
    G = V.G
    sh = V.shell_index()
    inside = (sh >= 2) & (sh <= b // 2 - 4)
    err = []
    for x in range(4):
        i = G // 2 + x
        m = inside[:, :, i]
        d = torch.complex(V.ft[0][:, :, i] - truth.ft[0][:, :, i], V.ft[1][:, :, i] - truth.ft[1][:, :, i])[m]
        t = torch.complex(truth.ft[0][:, :, i], truth.ft[1][:, :, i])[m]
        err.append(float(d.abs().pow(2).sum() / t.abs().pow(2).sum()))
    assert 0.8 * min(err[1:3]) < err[0] < 1.25 * max(err[1:3]), err      # measured 0.045 vs 0.048 / 0.039 (x = 1 / 2)


def test_solve_of_an_empty_volume_is_zero():
    """A Class3D class whose half set got no particles (seeded with 2 particles): its volume never received an insert,
    and _regularise_solve failed on den None ("unsupported operand type(s) for *: 'NoneType' and 'Tensor'")."""
    v = ab.Volume(32, torch.device("cpu"), pad=2)
    ab._regularise_solve(v, 0.02)
    assert float(v.ft.abs().max()) == 0.0
