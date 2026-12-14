# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick's template transfer (TiltTransfer.weight) has the sign of a tomogram reconstructed by TomoReconstruct
from tilt images with the physical contrast (-CTF x projection: dense matter dark) at a high defocus (6 um, CTF
zeros near 34 / 24 / 20 A): the template model -V x weight correlates positively with the tomogram in every band out
to 21 A, for ctf none and flip; a template made at a defocus 3 um too low anti-correlates in 32-21 A (the size of
the error that makes that band negative)."""
import numpy as np
import pytest
import torch

from celeris import tomo_io as tio
from celeris import tomo_pick as tp
from celeris import tomo_reconstruct as tr
from celeris.engine import Optics

N, APIX, DF = 64, 8.0, 60000.0
BANDS = ((200, 60), (60, 40), (40, 32), (32, 21))


def _tomogram(mode):
    rng = np.random.default_rng(0)
    g = np.mgrid[:N, :N, :N].astype(np.float32) - N // 2
    V = np.zeros((N, N, N), np.float32)
    for _ in range(60):
        c = rng.uniform(-22, 22, 3) * np.array([0.4, 1, 1])
        r = rng.uniform(1.0, 2.5)
        V += np.exp(-((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) / (2 * r * r))
    tilts = np.arange(-60, 61, 3.0)
    A = tio.tilt_matrices(np.zeros_like(tilts), tilts, np.full(len(tilts), -95.0))
    opt = Optics(300.0, 2.7, 0.07)
    proj = tr.project_volume(V, APIX, A, np.zeros((len(tilts), 2)), (N, N), device="cpu")
    ky, kx = tr.freq_grid(N, N, APIX, APIX, "cpu")
    c = tr.ctf_image(ky, kx, DF, DF, 0.0, opt)
    ims = [torch.fft.irfft2(-c * torch.fft.rfft2(torch.as_tensor(p)), s=(N, N)).numpy() for p in proj]
    filt = tr.TiltFilter(thickness_a=N * APIX, ctf=mode, weighting="ramp", local_defocus=False)
    tomo = tr.reconstruct(ims, APIX, A, np.zeros((len(tilts), 2)), (N, N, N), APIX, filt=filt,
                          ctfs=np.tile([DF, DF, 0.0], (len(tilts), 1)), optics=opt, device="cpu")
    return V, A, opt, tomo


def _band_cc(tomo, V, A, opt, mode, df_model):
    Ft = torch.fft.rfftn(torch.as_tensor(tomo))
    k = torch.sqrt(sum(x ** 2 for x in tp.freq3((N,) * 3, APIX, "cpu")))
    T = tp.TiltTransfer(np.asarray(A[:, 2, :]), np.tile([df_model, df_model, 0.0, 1.0], (len(A), 1)),
                        np.zeros(len(A)), opt, mode, 3.0)
    Fm = torch.fft.rfftn(torch.as_tensor(-V)) * T.weight(N, APIX, "cpu")
    out = []
    for lo, hi in BANDS:
        m = (k > 1 / lo) & (k <= 1 / hi)
        out.append(float((Ft[m] * Fm[m].conj()).real.sum()
                         / torch.sqrt((Ft[m].abs() ** 2).sum() * (Fm[m].abs() ** 2).sum())))
    return out


@pytest.mark.parametrize("mode", ["none", "flip"])
def test_transfer_sign_at_high_defocus(mode):
    V, A, opt, tomo = _tomogram(mode)
    cc = _band_cc(tomo, V, A, opt, mode, DF)
    assert min(cc) > 0.8, cc
    if mode == "none":
        assert _band_cc(tomo, V, A, opt, mode, DF - 30000.0)[3] < -0.5
