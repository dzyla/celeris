# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""preprocess._local_sums with the tiles of a row batched into one FFT = the tile-by-tile sums it replaced (CPU)."""
import math

import torch

from celeris import preprocess as pp


def _tile_by_tile(R, sh_g, model, w, apix, tile=512, pre_dose=0.0, kv=300.0):
    """The loop over single tiles (the implementation before the batching), as the reference."""
    n, ny, nx = R.shape
    dev = R.device
    st = tile // 2
    pad_y, pad_x = st + (-ny) % st, st + (-nx) % st
    iy, ix = pp._reflect_index(ny, st, pad_y, dev), pp._reflect_index(nx, st, pad_x, dev)
    Ny, Nx = len(iy), len(ix)
    out = torch.zeros(4, Ny, Nx, device=dev)
    r = torch.arange(tile, device=dev, dtype=torch.float32)
    win1 = torch.sin(math.pi * (r + 0.5) / tile) ** 2
    win = win1[:, None] * win1[None, :]
    ky, kx = pp._grid(tile, tile, apix, dev)
    wt = pp.dose_weights(n, w, torch.sqrt(ky ** 2 + kx ** 2), pre_dose, kv)
    t = torch.linspace(0, 1, n, device=dev)
    for y0 in range(0, Ny - tile + 1, st):
        for x0 in range(0, Nx - tile + 1, st):
            cx = ((x0 - st + tile / 2) / nx) * 2 - 1
            cy = ((y0 - st + tile / 2) / ny) * 2 - 1
            shf = sh_g + model(torch.tensor([[cx, cy]], device=dev), t)[0]
            Rt = R[:, iy[y0:y0 + tile]][:, :, ix[x0:x0 + tile]]
            Ft = torch.fft.rfft2(Rt) * pp._shift_phase(ky, kx, shf[:, 1], shf[:, 0])
            Fw = Ft * wt
            acc = torch.stack([Ft.sum(0), Fw.sum(0), Fw[0::2].sum(0), Fw[1::2].sum(0)])
            out[:, y0:y0 + tile, x0:x0 + tile] += torch.fft.irfft2(acc, s=(tile, tile)) * win
    return out[:, st:st + ny, st:st + nx]


def test_batched_tiles_equal_tile_by_tile(monkeypatch):
    g = torch.Generator().manual_seed(0)
    n, ny, nx = 7, 300, 420
    R = torch.randn(n, ny, nx, generator=g)
    sh_g = torch.randn(n, 2, generator=g) * 3.0
    model = lambda xy, t: xy[:, None, :] * 2.5 + (t[None, :, None] - 0.5) * torch.tensor([1.5, -2.0])   # (P, n, 2)
    ref = _tile_by_tile(R, sh_g, model, 1.2, 1.0, tile=128, pre_dose=2.0)
    for elems in (pp.TILE_BATCH_ELEMS, n * 128 * 128 * 2):               # whole rows, and 2 tiles per batch
        monkeypatch.setattr(pp, "TILE_BATCH_ELEMS", elems)
        out = pp._local_sums(R, sh_g, model, 1.2, 1.0, tile=128, pre_dose=2.0)
        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-4 * float(ref.abs().max())), float((out - ref).abs().max())
