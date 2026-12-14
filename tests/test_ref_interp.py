# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The class references' in-plane rotation (Params.ref_interp, engine._make_refs): a rotation keeps the radial power
spectrum; bilinear sampling of the 2x-upsampled reference damps the shells near the working box's Nyquist, bicubic
less (CPU)."""
import numpy as np
import torch
import torch.nn.functional as F

from celeris.engine import freqs, rot_grid, upsample2


def test_bicubic_keeps_the_outer_shells():
    b = 64
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, b, b, generator=g)
    fy, fx = freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    ft = torch.fft.rfft2(x, norm="forward") * (kr <= b / 2 - 1)                  # band-limited inside the box
    up = upsample2(ft, b)                                                         # (1, 2b, 2b)
    ang = torch.tensor([17.0, 45.0, 73.0])
    grid = rot_grid(ang, b, 2 * b)
    shell = (kr >= 0.75 * b / 2) & (kr <= b / 2 - 1)
    p0 = float((ft.abs() ** 2)[:, shell].sum())
    keep = {}
    for mode in ("bilinear", "bicubic"):
        r = F.grid_sample(up[None].expand(len(ang), -1, -1, -1), grid, mode=mode, padding_mode="zeros",
                          align_corners=False)[:, 0]
        fr = torch.fft.rfft2(r, norm="forward")
        keep[mode] = float((fr.abs() ** 2)[:, shell].sum(1).mean()) / p0
    assert keep["bilinear"] < 0.9 and keep["bicubic"] > keep["bilinear"] + 0.05, keep
    assert keep["bicubic"] > 0.8, keep                   # (measured: bilinear 0.60, bicubic 0.85 of the power)
