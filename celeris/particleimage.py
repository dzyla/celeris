# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The stored particle image, one code path: what Extract (picking.extract), Polish and SubParticles do to pixels
between a window of a micrograph (or of summed movie frames) and the image written to a stack.

    cut_windows      window at the rounded centre (micrograph reflected at its edges), sub-pixel shift, Fourier crop,
                     contrast sign                                      Extract, SubParticles
    background_ring  the pixels the normalisation reads                  Extract, Polish, SubParticles
    normalise        zero mean, unit sd over the ring (optionally its ice pixels only)   Extract, Polish
    refocus_rows / refocus_cut   x the plain CTF in the window, the compact box kept
                                                                         Extract, Polish

Polish cuts its windows from movie frames with its own kernel (polish._cut: frames x particles, indices clamped at
the edge) and joins this path after the frame sum. The engine loader normalises every image again on its own ring
when it reads a stack (engine.Classifier2D._load_worker), so the ring here matters for exported stacks only."""
from __future__ import annotations

import numpy as np
import torch

from . import gpu

CHUNK = 256             # windows per GPU step
ICE_BG_MIN = 0.3        # normalise(ice=): ice-only background statistics when at least this share of the ring is ice
RING_DIAMETER = 0.55    # background_ring: the ring starts at this x the diameter from the centre ...
RING_BOX = 0.8          # ... or, without a diameter, at this share of the box radius ...
RING_MAX = 0.9          # ... and never beyond this share of the box radius


def host_stack(n: int, box: int, dev: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Pageable output for one micrograph, filled by successive particle batches."""
    return gpu.host_buffer((n, box, box), dtype, torch.device(dev))


def background_ring(box: int, out_apix: float, diameter_a: float | None, dev=None) -> torch.Tensor:
    """(box, box) bool: the background pixels of a particle image - outside RING_DIAMETER x diameter_a from the centre
    (RING_BOX of the box radius without a diameter), at most RING_MAX of the box radius."""
    yy = (torch.arange(box, device=dev) - box // 2).float()
    rr = torch.sqrt(yy[:, None] ** 2 + yy[None, :] ** 2)
    rb = (RING_DIAMETER * diameter_a / out_apix) if diameter_a else RING_BOX * box / 2
    return rr > min(rb, RING_MAX * box / 2)


def ice_at(ice, xy_a: np.ndarray, box: int, out_apix: float) -> torch.Tensor:
    """P(ice) at every pixel of boxes centred at xy_a (n, 2) A: (n, box, box); ice = (map (h, w), extent (height_a,
    width_a)) covering the micrograph."""
    m, (ha, wa) = ice
    dev = m.device
    c = torch.as_tensor(np.array(xy_a, np.float32), device=dev)
    d = (torch.arange(box, device=dev) - box // 2).float() * out_apix
    gx = (c[:, 0, None, None] + d[None, None, :]) / wa * 2 - 1
    gy = (c[:, 1, None, None] + d[None, :, None]) / ha * 2 - 1
    gx, gy = gx.expand(-1, len(d), -1), gy.expand(-1, -1, len(d))
    v = torch.nn.functional.grid_sample(m.float()[None, None], torch.stack([gx, gy], -1).reshape(1, -1, len(d), 2),
                                        mode="bilinear", padding_mode="border", align_corners=False)
    return v.reshape(len(c), len(d), len(d))


def normalise(p: torch.Tensor, bg: torch.Tensor, ice: torch.Tensor | None = None) -> torch.Tensor:
    """Images (n, b, b) at zero mean and unit standard deviation over the ring bg (b, b). ice (n, b, b) P(ice) per
    pixel: the statistics from the ring's ice pixels only (P >= 0.5) where they are at least ICE_BG_MIN of the ring."""
    if ice is None:
        b = p[:, bg]
        return (p - b.mean(1)[:, None, None]) / b.std(1).clamp_min(1e-6)[:, None, None]
    w = (bg[None] & (ice >= 0.5)).float()
    nb = w.sum((1, 2))
    w = torch.where((nb >= ICE_BG_MIN * bg.sum())[:, None, None], w, bg[None].float())
    nb = w.sum((1, 2)).clamp_min(1)[:, None, None]
    mu = (p * w).sum((1, 2), keepdim=True) / nb
    sd = (((p - mu) ** 2 * w).sum((1, 2), keepdim=True) / (nb - 1).clamp_min(1)).sqrt()
    return (p - mu) / sd.clamp_min(1e-6)


def refocus_rows(rows, dev) -> torch.Tensor:
    """CTF rows (n, 6) for the refocusing product: the plain CTF (no B-factor, scale 1)."""
    r = torch.as_tensor(np.asarray(rows) if not torch.is_tensor(rows) else rows, dtype=torch.float32).to(dev).clone()
    r[:, 4], r[:, 5] = 0.0, 1.0
    return r


def refocus_cut(p: torch.Tensor, rows: torch.Tensor, optics, out_apix: float, box_keep: int) -> torch.Tensor:
    """Normalised window images (n, box, box) x their plain CTF (rows from refocus_rows; the optics' voltage, Cs and
    amplitude contrast only), the centre box_keep kept: not windowed, not whitened - the loader does both."""
    from .engine import Optics, ctf_2d, freqs
    box = p.shape[-1]
    fy, fx = freqs(box, p.device)
    c = ctf_2d(rows, Optics(optics.voltage_kv, optics.cs_mm, optics.q0), fy, fx, box * out_apix, bfactor=False)
    p = torch.fft.irfft2(torch.fft.rfft2(p, norm="forward") * c, s=(box, box), norm="forward")
    lo = box // 2 - box_keep // 2
    return p[:, lo:lo + box_keep, lo:lo + box_keep]


def cut_windows(mic: torch.Tensor, apix: float, xy_a: np.ndarray, bi: int, box: int, dark: bool, chunk: int = CHUNK):
    """Yields (slice, images (m, box, box)) for chunks of the positions xy_a (n, 2) A: a bi x bi window of the
    micrograph (apix A/px; reflected beyond its edges) at each rounded centre, moved by the sub-pixel rest, Fourier-
    cropped to box, contrast flipped for dark protein. Not normalised. A centre more than 2 px off the micrograph has no
    window here (refused, counted: the gather would read outside the padded micrograph - a CUDA device-side assert,
    or another row's pixels); callers leave such centres out first (pipeline.on_micrograph)."""
    from .preprocess import _grid, _reflect_index, _shift_phase, crop_half
    dev = mic.device
    h = bi // 2
    x, y = np.asarray(xy_a)[:, 0] / apix, np.asarray(xy_a)[:, 1] / apix
    x0, y0 = np.round(x).astype(int), np.round(y).astype(int)
    ny, nx = mic.shape[-2:]
    hi_x, hi_y = nx + 2 * h + 2 - bi, ny + 2 * h + 2 - bi            # the window's last padded column / row in the
    off = (x0 < -2) | (y0 < -2) | (x0 > hi_x) | (y0 > hi_y)           # padded micrograph (margin h + 2 px)
    if off.any():
        raise ValueError(f"{int(off.sum()):,} of {len(x0):,} particle centres lie off the micrograph ({nx} x {ny} px at "
                         f"{apix:.4g} A/px): no window can be cut there - leave them out first")
    if h + 2 < min(ny, nx):
        m = torch.nn.functional.pad(mic.float()[None, None], (h + 2,) * 4, mode="reflect")[0, 0]
    else:                                   # (torch refuses a reflect pad >= the size: folded as often as needed)
        iy, ix = _reflect_index(ny, h + 2, h + 2, dev), _reflect_index(nx, h + 2, h + 2, dev)
        m = mic.float()[iy][:, ix]
    ky, kx = _grid(bi, bi, 1.0, dev)
    if box != bi:
        # Keep source frequencies, including the negative Nyquist row.
        ky = crop_half(ky, box, box)
        kx = kx[:, :box // 2 + 1]
    # A view of every legal window. Index just the two origins per particle
    # instead of allocating a batch of bi x bi int64 pixel addresses.
    windows = m.unfold(0, bi, 1).unfold(1, bi, 1)
    origins = torch.as_tensor(np.stack((y0 + 2, x0 + 2)), device=dev)
    for i in range(0, len(x), chunk):
        sl = slice(i, min(i + chunk, len(x)))
        p = windows[origins[0, sl], origins[1, sl]]
        dx = torch.as_tensor(x[sl] - x0[sl], device=dev, dtype=torch.float32)
        dy = torch.as_tensor(y[sl] - y0[sl], device=dev, dtype=torch.float32)
        F = torch.fft.rfft2(p, norm="forward")
        del p
        if bi != box:
            F = crop_half(F, box, box)
        # Bound temporary complex phase ramps independently of the FFT batch.
        rows = max(1, (4 << 20) // F[0].numel())
        for start in range(0, len(F), rows):
            part = slice(start, start + rows)
            F[part].mul_(_shift_phase(ky, kx, -dy[part], -dx[part]))
        images = torch.fft.irfft2(F, s=(box, box), norm="forward")
        del F
        yield sl, images.neg_() if dark else images
        del images


def is_dark(value, default: bool = True) -> bool:
    """An extraction's stored `dark` as the bool every reader uses (a job made before it was stored as a bool: the
    default)."""
    return value if isinstance(value, bool) else default
