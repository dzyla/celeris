# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the TomoDewedge job (dewedge.py): central sections and Fourier power of the raw and the filled tomogram,
the training curve and the held-out shell correlations."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle as ps
from .plotstyle import T, themed


def busiest_z(vol: np.ndarray, slab: int = 5) -> int:
    """The z plane with the most variance (over slab planes): where a lamella or a layer of particles is, which a
    thick slab's central plane can miss."""
    v = np.asarray(vol, np.float32)
    s = v.reshape(v.shape[0], -1).var(1)
    s = np.convolve(s, np.ones(slab) / slab, mode="same")
    m = max(slab, v.shape[0] // 10)                  # not the slab's edges
    return int(m + np.argmax(s[m:len(s) - m])) if len(s) > 2 * m else v.shape[0] // 2


def sections(vol: np.ndarray, slab: int = 5, side: int = 0, z: int | None = None):
    """XY (at plane z, default the centre) and central XZ sections (slab averages; XY cropped to at most side x
    side)."""
    from .plots_tomo import slices
    xy, xz, _ = slices(vol, slab)
    if z is not None:
        h = slab // 2
        xy = np.asarray(vol[max(0, z - h):z + h + 1], np.float32).mean(0)
    if side:
        h, w = xy.shape
        y0, x0 = max(0, (h - side) // 2), max(0, (w - side) // 2)
        xy = xy[y0:y0 + side, x0:x0 + side]
        xz = xz[:, x0:x0 + side]
    return xy, xz


def power_xz(vol: np.ndarray, side: int = 256) -> np.ndarray:
    """log10 Fourier power of a central crop (<= side^3) in the ky = 0 plane, (kz, kx) centred: the plane that holds
    the missing wedge when the tilt axis is y. The axes have the crop's sizes (z often fewer samples than x); draw it
    on equal frequency extents (tomogram_figure)."""
    sl = tuple(slice(max(0, (n - side) // 2), max(0, (n - side) // 2) + min(n, side)) for n in vol.shape)
    v = np.asarray(vol[sl], np.float32)
    v = v - v.mean()
    P = np.abs(np.fft.fftshift(np.fft.fftn(v), axes=(0, 2))[:, 0]) ** 2       # ky = 0 (before the shift: index 0)
    return np.log10(P + 1e-6 * P.mean())


@themed
def tomogram_figure(path: str, raw: np.ndarray, den: np.ndarray, apix: float, normals=None, title: str = "",
                    sub: str = "", extra: list | None = None):
    """Rows: XY (5-plane average at the plane with the most variance), central XZ and the Fourier power in the
    ky = 0 plane; columns: the raw tomogram (half average), optional others (extra = [(volume, label)]: e.g.
    Noise2Noise), the filled one."""
    cols = [(raw, "raw (half average)")] + list(extra or []) + [(den, "missing wedge filled")]
    n = len(cols)
    nz, ny, nx = raw.shape
    zc = busiest_z(raw)
    side = min(nx, ny, 480)
    fig = plt.figure(figsize=(4.4 * n, 4.4 + 4.4 * nz / side + 3.6))
    ps.title(fig, title or "Fill the missing wedge", sub)
    gs = fig.add_gridspec(3, n, height_ratios=[side, max(nz, 1), 0.8 * side], top=ps.top(fig, 0.8), bottom=0.02,
                          left=0.01, right=0.99, hspace=0.08, wspace=0.03)
    for i, (v, lab) in enumerate(cols):
        xy, xz = sections(np.asarray(v, np.float32), 5, side, zc)
        lo, hi = np.percentile(xy, [0.5, 99.5])
        for r, (a, nm) in enumerate(((xy, f"XY, z {zc}"), (xz, "XZ"))):
            ax = fig.add_subplot(gs[r, i])
            ax.imshow(a, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", interpolation="antialiased", aspect="equal")
            ax.text(4, a.shape[0] - 4, nm, color=T.ink, va="top", fontsize=9)
            ps.image_axes(ax)
            if r == 0:
                ax.set_title(lab, fontsize=10)
        ax = fig.add_subplot(gs[2, i])
        P = power_xz(np.asarray(v, np.float32))
        lo, hi = np.percentile(P, [5, 99.8])
        # both axes span -Nyquist .. Nyquist whatever the crop's sizes: drawn on that square, the wedge keeps its angle
        ax.imshow(P, cmap="magma", vmin=lo, vmax=hi, origin="lower", aspect="equal", extent=(-0.5, 0.5, -0.5, 0.5),
                  interpolation="nearest")
        ax.text(-0.48, 0.48, "power, ky = 0 (kx right, kz up)", color="w", va="top", fontsize=8)
        ps.image_axes(ax)
    fig.savefig(path)
    plt.close(fig)


@themed
def training_figure(path: str, hist: dict, held: dict, apix: float, title: str = ""):
    """The loss on training and held-out cubes; the held-out shell correlations with the other half: in the wedge
    removed from the input (the raw input has nothing there) and in the measured region (raw input for comparison)."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    h = held or {}
    seen = bool(h.get("in_sample"))                  # no cubes could be held out: scored on cubes the network trained on
    shared = bool(h.get("report_is_selection")) and not seen         # held out, but they also chose the saved network
    ps.title(fig, title or "Fill the missing wedge",
             ("in-sample: no cubes were held out, the network was trained on the cubes scored here; "
              if seen else "held out from training, but the same cubes chose the saved network (no room for two sets); "
              if shared else "held out: cubes the network never saw, at fixed rotations, ")
             + "against the other half (independent noise)")
    fig.subplots_adjust(top=ps.top(fig, 0.8), bottom=0.13, left=0.06, right=0.99, wspace=0.22)
    a = ax[0]
    if hist and hist.get("step"):
        a.plot(hist["step"], [np.nan if v is None else v for v in hist["train"]], color=T.series[1],
               label="training cubes")
        a.plot(hist["step"], [np.nan if v is None else v for v in hist["val"]], color=T.series[0],
               label="training cubes at fixed rotations" if seen else "held-out cubes")
        if hist.get("val_identity"):
            a.axhline(hist["val_identity"], color=T.ink3, lw=1, ls="--", label="the input as the output")
        for u in hist.get("updates") or []:
            a.axvline(u["step"], color=T.axis, lw=0.6, ls=":")
        a.set_xlabel("step (dotted: missing-wedge updates)")
        a.set_ylabel("masked Fourier loss (half-noise units²)")
        a.legend(loc="upper right")
        ps.grid_y(a)
    a = ax[1]
    if held:
        k = np.asarray(held["k"])
        f = lambda c: [np.nan if v is None else v for v in c]      # (shells with nothing in the region: not drawn)
        a.plot(k, f(held["wedge_cc"]), color=T.series[0], label="in the removed wedge (raw: 0)")
        a.plot(k, f(held["measured_cc"]), color=T.series[2], label="measured region, filled")
        a.plot(k, f(held["measured_cc_raw"]), color=T.series[1], ls="--", label="measured region, raw input")
        a.axhline(0, color=T.axis, lw=0.8)
        ps.res_axis(a, nyquist=0.5 / apix)
        a.set_ylabel("correlation with the other half")
        a.legend(loc="upper right")
        ps.grid_y(a)
    fig.savefig(path)
    plt.close(fig)
