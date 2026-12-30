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


def test_out_of_memory_in_the_fused_sums_is_raised_and_the_kernel_stays_on(monkeypatch):
    """The kernel launch failing to allocate (Triton: a RuntimeError "Triton Error [CUDA]: out of memory") goes to the
    caller's memory plan like any out-of-memory error: no torch sums on the same full device, the kernel not turned
    off for the process. Another launch error still falls back to the torch sums, once."""
    import pytest
    from celeris import gpu, splat
    g = torch.Generator().manual_seed(1)
    n, ny, nx = 5, 200, 260
    R = torch.randn(n, ny, nx, generator=g)
    sh_g = torch.randn(n, 2, generator=g)
    model = lambda xy, t: xy[:, None, :] * 1.5 + (t[None, :, None] - 0.5) * torch.tensor([1.0, -1.0])
    ref = _tile_by_tile(R, sh_g, model, 1.2, 1.0, tile=128)
    monkeypatch.setattr(splat, "enabled", lambda *a, **k: True)
    monkeypatch.setitem(pp._TILE_FUSED, "ok", True)
    monkeypatch.delenv("CELERIS_MOTION_FUSED", raising=False)
    notes = []
    monkeypatch.setattr(gpu, "kernel_fallback", lambda what, e=None: notes.append(what))

    def oom(*a, **k):
        raise RuntimeError("Triton Error [CUDA]: out of memory")
    monkeypatch.setattr(splat, "tile_sums", oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        pp._local_sums(R, sh_g, model, 1.2, 1.0, tile=128)
    assert pp._TILE_FUSED["ok"] and notes == []

    def broken(*a, **k):
        raise RuntimeError("Triton Error [CUDA]: no kernel image is available for execution on the device")
    monkeypatch.setattr(splat, "tile_sums", broken)
    out = pp._local_sums(R, sh_g, model, 1.2, 1.0, tile=128)
    assert not pp._TILE_FUSED["ok"] and len(notes) == 1
    assert torch.allclose(out, ref, atol=1e-4 * float(ref.abs().max()))
