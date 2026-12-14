# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the Denoise job (denoise.py)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle as ps
from .plotstyle import T, themed


def _view(a: np.ndarray, dim: int, side: int) -> np.ndarray:
    """A central crop of at most side x side pixels (3D: the mean of the 5 central z planes)."""
    if dim == 3:
        z = a.shape[0] // 2
        a = a[max(0, z - 2):z + 3].mean(0)
    h, w = a.shape
    y0, x0 = max(0, (h - side) // 2), max(0, (w - side) // 2)
    return a[y0:y0 + side, x0:x0 + side]


def _lowpass(a: np.ndarray, apix: float, res_a: float) -> np.ndarray:
    f = np.fft.rfft2(a)
    ky = np.fft.fftfreq(a.shape[0], apix)[:, None]
    kx = np.fft.rfftfreq(a.shape[1], apix)[None, :]
    return np.fft.irfft2(f * np.exp(-0.5 * (ky ** 2 + kx ** 2) * (res_a / 2.0) ** 2), a.shape)


@themed
def heldout_figure(path: str, net, val_pairs: list, dev, apix: float, hist: dict, held: dict, dim: int, title: str = ""):
    """The first held-out item: its even half raw, low-passed and denoised, and the odd half the network never saw;
    the shell correlation of the denoised even half with the raw odd half against the raw halves'; the training and
    held-out loss."""
    from .denoise import apply_net
    fig = plt.figure(figsize=(15, 7.6))
    sub = (f"held out: error against the truth {held['error_ratio']:.3f} x the raw half's noise "
           f"({held['gain_db']:+.1f} dB)" if held else "no held-out item")
    ps.title(fig, title or "Denoise", sub)
    gs = fig.add_gridspec(2, 4, top=ps.top(fig, 0.75), bottom=0.07, left=0.04, right=0.99, hspace=0.28, wspace=0.18)
    if val_pairs:
        e, o = val_pairs[0]
        de = apply_net(net, e, dev).numpy()
        e, o = e.float().cpu().numpy(), o.float().cpu().numpy()
        side = 512 if dim == 2 else 384
        lp = 15.0 if dim == 2 else 40.0
        ims = [(_view(e, dim, side), "even half, raw"),
               (_lowpass(_view(e, dim, side), apix, lp), f"even half, low-passed to {lp:g} Å"),
               (_view(de, dim, side), "even half, denoised"),
               (_view(o, dim, side), "odd half, raw (not seen)")]
        for i, (a, lab) in enumerate(ims):
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(ps.norm_img(a, 0.5, 99.5), cmap="gray", vmin=0, vmax=1)
            ps.image_axes(ax)
            ax.set_title(lab, fontsize=9.5)
    ax = fig.add_subplot(gs[1, :2])
    if held:
        k = np.asarray(held["frc_k"])
        ax.plot(k, held["frc_raw"], color=T.series[1], label="raw even with raw odd")
        ax.plot(k, held["frc_denoised"], color=T.series[0], label="denoised even with raw odd")
        ax.axhline(0, color=T.axis, lw=0.8)
        ps.res_axis(ax, nyquist=0.5 / apix)
        ax.set_ylabel("correlation")
        ax.set_title("Fourier " + ("ring" if dim == 2 else "shell") + " correlation, held out")
        ax.legend(loc="upper right")
        ps.grid_y(ax)
    ax = fig.add_subplot(gs[1, 2:])
    if hist and hist.get("step"):
        ax.plot(hist["step"], hist["train"], color=T.series[1], label="training patches")
        if any(v is not None for v in hist["val"]):
            ax.plot(hist["step"], [np.nan if v is None else v for v in hist["val"]], color=T.series[0],
                    label="held-out patches")
        if hist.get("val_raw"):
            ax.axhline(0.5 * hist["val_raw"], color=T.ink3, lw=1, ls="--", label="noise of one half (floor)")
        ax.set_xlabel("step")
        ax.set_ylabel("loss (half-noise units²)")
        ax.set_title("Noise2Noise loss: prediction from one half vs the other")
        ax.legend(loc="upper right")
        ps.grid_y(ax)
    fig.savefig(path)
    plt.close(fig)
