# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the subtomogram-averaging jobs (plotstyle.themed): 3D picks on tomogram slices, extracted tilt stacks."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from . import plotstyle as ps
from .plotstyle import T, themed


def _slab(vol, axis: int, centre: int, half: int) -> np.ndarray:
    n = vol.shape[axis]
    a, b = max(0, centre - half), min(n, centre + half + 1)
    sl = [slice(None)] * 3
    sl[axis] = slice(a, b)
    v = vol[tuple(sl)]
    v = v.float().mean(axis).cpu().numpy() if hasattr(v, "cpu") else np.asarray(v, np.float32).mean(axis)
    return v


@themed
def picks_figure(path: str, tomo, cols: dict, title: str = "", spheres: dict | None = None, scores=None,
                 threshold: float | None = None, slab_a: float = 60.0):
    """Kept picks on an XY slab of the tomogram through their median height and on the XZ slab through its middle
    (picks within the slab drawn), sphere sections if spheres; the candidates' score histogram with the threshold."""
    nz, ny, nx = tomo.shape
    a = float(np.mean(tomo.apix))
    keep = np.asarray(cols["keep"], bool)
    X = np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][keep]
    v = tomo.to_voxel(X) if len(X) else np.zeros((0, 3))
    zc = int(np.clip(np.median(v[:, 0]), 0, nz - 1)) if len(v) else nz // 2
    yc = ny // 2
    h = max(1, int(round(0.5 * slab_a / a)))
    xy = _slab(tomo.data, 0, zc, h)
    xz = _slab(tomo.data, 1, yc, max(h, 4))
    lo, hi = np.percentile(xy, [0.5, 99.5])
    hist = scores is not None and len(scores) > 1
    W = 10.5 if hist else 7.5
    img_w = 7.5
    sc = img_w / nx
    fig = plt.figure(figsize=(W, (ny + nz) * sc + 1.0))
    sub = f"{int(keep.sum())} of {len(keep)} candidates kept" + (f" (threshold {threshold:.3f})" if threshold is not None
                                                                   else "")
    if spheres is not None and len(spheres.get("score", [])):
        sub += f" · {int(np.sum(spheres.get('keep', np.ones(len(spheres['score']), bool))))} spheres"
    ps.title(fig, title, sub + f" · XY slab z = {zc} ({2 * h + 1} slices), XZ through y = {yc}")
    top = ps.top(fig, 0.85)
    fw = img_w / W
    fh = ny * sc / fig.get_figheight()
    zh = nz * sc / fig.get_figheight()
    ax = fig.add_axes([0.0, top - fh, fw, fh])
    ax.imshow(xy, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", interpolation="antialiased")
    ps.image_axes(ax)
    r_mark = max(2.0, 0.012 * nx)
    near = np.abs(v[:, 0] - zc) <= 3 * h if len(v) else np.zeros(0, bool)
    if spheres is not None:                          # surface particles: dots (the spheres are drawn below)
        ax.plot(v[near, 2], v[near, 1], "o", ms=2.5, color=T.series[0], mew=0)
    else:
        for p in v[near]:
            ax.add_patch(Circle((p[2], p[1]), r_mark, fill=False, color=T.series[0], lw=0.9))
    if spheres is not None and len(spheres.get("score", [])):
        k = np.asarray(spheres.get("keep", np.ones(len(spheres["score"]), bool)), bool)
        C = tomo.to_voxel(np.c_[spheres["x_a"], spheres["y_a"], spheres["z_a"]][k])
        R = np.asarray(spheres["radius_a"])[k] / a
        for c, r in zip(C, R):
            d = r * r - (c[0] - zc) ** 2
            if d > 0:
                ax.add_patch(Circle((c[2], c[1]), np.sqrt(d), fill=False, color=T.series[1], lw=1.2))
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.text(4, ny - 4, "XY", color=T.ink, va="top", fontsize=9)
    ax = fig.add_axes([0.0, top - fh - zh, fw, zh])
    lo2, hi2 = np.percentile(xz, [0.5, 99.5])
    ax.imshow(xz, cmap=ps.GRAY, vmin=lo2, vmax=hi2, origin="lower", interpolation="antialiased", aspect="auto")
    ps.image_axes(ax)
    near = np.abs(v[:, 1] - yc) <= max(3 * h, 12) if len(v) else np.zeros(0, bool)
    if near.any():
        ax.plot(v[near, 2], v[near, 0], "o", ms=3, mfc="none", color=T.series[0], mew=0.8)
    ax.set_xlim(0, nx)
    ax.set_ylim(0, nz)
    ax.text(4, nz - 2, "XZ", color=T.ink, va="top", fontsize=9)
    if hist:
        ax = fig.add_axes([fw + 0.07, top - fh + 0.05, 1 - fw - 0.1, fh - 0.12])
        s = np.asarray(scores, np.float64)
        ax.hist(s, bins=60, color=T.series[0], alpha=0.85)
        if threshold is not None and np.isfinite(threshold):
            ax.axvline(threshold, color=T.series[1], lw=1.5)
        ax.set_xlabel("score")
        ax.set_ylabel("spheres" if spheres is not None and len(s) == len(spheres.get("score", [])) else "candidates")
        ax.set_yscale("log")
        ax.set_title("Candidate scores")
        ps.grid_y(ax)
    fig.savefig(path)
    plt.close(fig)


@themed
def stacks_figure(path: str, tp, n_particles: int = 4, n_tilts: int = 9, title: str = ""):
    """A few particles' tilt stacks (rows: particles, columns: their tilts by angle, low-passed for display) and the
    defocus of every extracted tilt image against the particle's depth (the defocus gradient)."""
    n = min(n_particles, tp.n)
    pick = np.linspace(0, tp.n - 1, n).round().astype(int) if n else []
    tilt_deg = np.asarray(tp.ts_set.tilts["tilt_deg"])
    fig = plt.figure(figsize=(1.25 * n_tilts + 4.2, 1.3 * max(n, 1) + 1.1))
    ps.title(fig, title, f"{tp.n} particles · {tp.crop} px at {tp.apix:.2f} Å" +
             (" · CTF-premultiplied" if tp.premultiplied else "") + (f" (ctf {tp.ctf_mode})" if getattr(tp, "ctf_mode", "fitted") != "fitted" else ""))
    top = ps.top(fig, 0.8)
    gw = 1.25 * n_tilts / fig.get_figwidth()
    for r, i in enumerate(pick):
        imgs = tp.images(int(i))
        rows = tp.frames(int(i))
        ts = int(tp.particles["ts"][i])
        allrows = tp.ts_set.geometry(ts)[0]
        ang = tilt_deg[allrows[tp.tilts["row"][rows].astype(int)]]
        o = np.argsort(np.abs(ang))[:n_tilts]
        o = o[np.argsort(ang[o])]
        for c, j in enumerate(o):
            im = imgs[j]
            f = np.fft.rfft2(im)
            ky = np.fft.fftfreq(im.shape[0])[:, None]
            kx = np.fft.rfftfreq(im.shape[1])[None]
            im = np.fft.irfft2(f * np.exp(-0.5 * (np.sqrt(ky ** 2 + kx ** 2) / 0.12) ** 2), im.shape)
            ax = fig.add_axes([c * gw / n_tilts, top - (r + 1) * (top - 0.02) / n, gw / n_tilts * 0.97,
                               (top - 0.02) / n * 0.97])
            ax.imshow(im, cmap=ps.GRAY, origin="lower")
            ps.image_axes(ax)
            if r == 0:
                ax.set_title(f"{ang[j]:.0f}°", fontsize=8)
    ax = fig.add_axes([gw + 0.06, 0.14, 1 - gw - 0.08, top - 0.22])
    d = np.asarray(tp.tilts["depth_a"])
    du = np.asarray(tp.tilts["defocus_u"])
    if len(d):
        k = np.random.default_rng(0).choice(len(d), min(len(d), 4000), replace=False)
        ax.plot(d[k] / 10, du[k] / 1e4, ".", ms=2, color=T.series[0], alpha=0.6)
    ax.set_xlabel("depth along the beam (nm)")
    ax.set_ylabel("defocus U (µm)")
    ax.set_title("Per-tilt defocus")
    ps.grid_y(ax)
    fig.savefig(path)
    plt.close(fig)
