# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the tomography jobs (plotstyle.themed): per-tilt CTF, tilt-series alignment, tomogram slices."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle as ps
from .plotstyle import T, themed


def _order(ts_set, ts):
    r = ts_set.rows(ts)
    t = ts_set.tilts["tilt_deg"][r]
    o = np.argsort(t)
    return r[o], t[o]


@themed
def ctf_figure(path: str, ts_set, ts: int, title: str = ""):
    """Defocus, CTF fit resolution and drift against tilt angle; the defocus slope across each tilt against
    tan(tilt) (the geometry check)."""
    r, t = _order(ts_set, ts)
    en = np.asarray(ts_set.tilts["enabled"], bool)[r]
    du, dv = ts_set.column("defocus_u")[r], ts_set.column("defocus_v")[r]
    fr = ts_set.column("ctf_fit_res_a")[r]
    dr = ts_set.column("drift_a")[r]
    sl = ts_set.column("slope_perp")[r]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    ps.title(fig, title or ts_set.series[ts]["name"], "per-tilt CTF on a strip along the tilt axis")
    fig.subplots_adjust(top=ps.top(fig, 0.85), bottom=0.16, left=0.05, right=0.99, wspace=0.3)
    a = ax[0]
    a.plot(t[en], 0.5 * (du + dv)[en] / 1e4, "o-", ms=3.5, color=T.series[0], label="mean")
    a.fill_between(t[en], dv[en] / 1e4, du[en] / 1e4, color=T.series[0], alpha=0.25, lw=0, label="U - V")
    a.set_xlabel("tilt (°)")
    a.set_ylabel("defocus (µm)")
    a.set_title("Defocus")
    a.legend(loc="best")
    ps.grid_y(a)
    a = ax[1]
    a.plot(t[en], fr[en], "o-", ms=3.5, color=T.series[1])
    a.set_xlabel("tilt (°)")
    a.set_ylabel("Å")
    a.set_title("CTF fit resolution")
    ps.grid_y(a)
    a = ax[2]
    if np.isfinite(dr[en]).any():
        a.plot(t[en], dr[en], "o-", ms=3.5, color=T.series[2])
    else:
        ps.note(a, "imported micrographs:\nno motion measured", "upper left")
    a.set_xlabel("tilt (°)")
    a.set_ylabel("Å")
    a.set_title("Drift (frame path)")
    ps.grid_y(a)
    a = ax[3]
    ok = en & np.isfinite(sl)
    tt = np.tan(np.radians(t))
    if ok.any():
        a.plot(tt[ok], sl[ok], "o", ms=4, color=T.series[0])
        k = float(np.sum(tt[ok] * sl[ok]) / np.sum(tt[ok] ** 2))
        x = np.linspace(tt[ok].min(), tt[ok].max(), 10)
        a.plot(x, k * x, "-", color=T.ink3, lw=1.2)
        ps.note(a, f"slope {k:+.2f}", "upper left")
    a.axhline(0, color=T.axis, lw=0.8)
    a.set_xlabel("tan(tilt)")
    a.set_ylabel("defocus slope across the axis")
    a.set_title("Defocus gradient")
    ps.grid_y(a)
    fig.savefig(path)
    plt.close(fig)


@themed
def align_figure(path: str, tilts: np.ndarray, shifts: np.ndarray, coarse: np.ndarray, resid_tilt: np.ndarray,
                 points: np.ndarray, psi: float, mean_resid: float | None, title: str = "", ref: dict | None = None,
                 last_move_a: float | None = None, held_out_cc: float | None = None):
    """Per-tilt shifts (final and coarse), residual per tilt, and the landmarks seen from the side and from above.
    ref: another alignment of the same tilts to draw for comparison (shifts (T, 2), label). mean_resid None: a series
    aligned without landmarks - resid_tilt is then the last pass's shift update per tilt (last_move_a its median) and
    the title gives the held-out correlation, not a residual."""
    o = np.argsort(tilts)
    t = tilts[o]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1, 1.3, 1]))
    if mean_resid is not None:
        sub = f"landmark residual {mean_resid:.2f} Å (mean)"
    else:
        sub = "no landmarks" + (f" · held-out correlation {held_out_cc:.3f}" if held_out_cc is not None else "") + \
            (f" · last shift update {last_move_a:.2f} Å (median)" if last_move_a is not None else "")
    ps.title(fig, title, f"tilt axis {psi:.2f}° · {sub}")
    fig.subplots_adjust(top=ps.top(fig, 0.85), bottom=0.15, left=0.05, right=0.99, wspace=0.32)
    a = ax[0]
    for k, lab in enumerate(("x", "y")):
        a.plot(t, shifts[o, k], "o-", ms=3, color=T.series[k], label=f"{lab}")
        a.plot(t, coarse[o, k], "--", color=T.series[k], lw=1, alpha=0.7)
        if ref is not None:
            a.plot(t, ref["shifts"][o, k], "x", ms=4, color=T.ink3, label=ref["label"] if k == 0 else None)
    a.set_xlabel("tilt (°)")
    a.set_ylabel("shift (Å)")
    a.set_title("Shifts (dashed: coarse)")
    a.legend(loc="best")
    ps.grid_y(a)
    a = ax[1]
    a.bar(t, resid_tilt[o], width=2.2, color=T.series[1])
    a.set_xlabel("tilt (°)")
    a.set_ylabel("Å")
    a.set_title("Residual per tilt" if mean_resid is not None else "Last shift update per tilt")
    ps.grid_y(a)
    a = ax[2]
    a.plot(points[:, 0] / 10, points[:, 2] / 10, "o", ms=4, color=T.series[0])
    a.set_xlabel("x (nm)")
    a.set_ylabel("z (nm)")
    a.set_title("Landmarks, side view")
    a.set_aspect("equal", adjustable="datalim")
    ps.grid_y(a)
    a = ax[3]
    a.plot(points[:, 0] / 10, points[:, 1] / 10, "o", ms=4, color=T.series[2])
    a.set_xlabel("x (nm)")
    a.set_ylabel("y (nm)")
    a.set_title("Landmarks, top view")
    a.set_aspect("equal", adjustable="datalim")
    fig.savefig(path)
    plt.close(fig)


def slices(vol: np.ndarray, slab: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Central XY, XZ and YZ sections of a (nz, ny, nx) volume, each averaged over `slab` slices."""
    nz, ny, nx = vol.shape
    h = slab // 2
    xy = vol[max(0, nz // 2 - h):nz // 2 + h + 1].mean(0)
    xz = vol[:, max(0, ny // 2 - h):ny // 2 + h + 1].mean(1)
    yz = vol[:, :, max(0, nx // 2 - h):nx // 2 + h + 1].mean(2)
    return xy, xz, yz


@themed
def tomo_figure(path: str, vol: np.ndarray, apix: float, title: str = "", sub: str = "", slab: int = 5):
    """Central slices of a tomogram: XY (top), XZ (below it) and YZ (right), each a `slab`-slice average."""
    xy, xz, yz = slices(vol, slab)
    nz, ny, nx = vol.shape
    lo, hi = np.percentile(xy, [0.5, 99.5])
    W = 7.0
    sc = W / (nx + nz)
    fig = plt.figure(figsize=(W, (ny + nz) * sc + 0.9))
    ps.title(fig, title, sub or f"central slices ({slab}-slice averages), {apix:g} Å/voxel, {nx} x {ny} x {nz}")
    top = ps.top(fig, 0.8)
    H = top
    fw, fh = nx / (nx + nz), ny * sc / fig.get_figheight()
    zh = nz * sc / fig.get_figheight()
    a = fig.add_axes([0.0, H - fh, fw, fh])
    a.imshow(xy, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", interpolation="antialiased")
    a.text(4, ny - 4, "XY", color=T.ink, va="top", fontsize=9)
    ps.image_axes(a)
    a = fig.add_axes([0.0, H - fh - zh, fw, zh])
    a.imshow(xz, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", interpolation="antialiased")
    a.text(4, nz - 4, "XZ", color=T.ink, va="top", fontsize=9)
    ps.image_axes(a)
    a = fig.add_axes([fw, H - fh, nz / (nx + nz), fh])
    a.imshow(yz.T, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", interpolation="antialiased")
    a.text(2, ny - 4, "YZ", color=T.ink, va="top", fontsize=9)
    ps.image_axes(a)
    fig.savefig(path)
    plt.close(fig)


@themed
def compare_figure(path: str, vols: list, names: list, apix: float, title: str = "", sub: str = "", slab: int = 5):
    """Central XY and XZ slices of several tomograms side by side (e.g. ours and RELION's)."""
    n = len(vols)
    nz, ny, nx = vols[0].shape
    fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 4.2 * (ny + nz) / nx + 0.9),
                           gridspec_kw=dict(height_ratios=[ny, nz]))
    ax = np.array(ax).reshape(2, n)
    ps.title(fig, title, sub)
    fig.subplots_adjust(top=ps.top(fig, 0.8), bottom=0.01, left=0.01, right=0.99, hspace=0.02, wspace=0.02)
    for i, (v, nm) in enumerate(zip(vols, names)):
        xy, xz, _ = slices(v, slab)
        lo, hi = np.percentile(xy, [0.5, 99.5])
        ax[0, i].imshow(xy, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower")
        ax[0, i].set_title(nm, fontsize=10)
        ax[1, i].imshow(xz, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", aspect="auto")
        ps.image_axes(ax[0, i])
        ps.image_axes(ax[1, i])
    fig.savefig(path)
    plt.close(fig)


@themed
def membrane_figure(path: str, vol: np.ndarray, lab: np.ndarray, apix: float, title: str = "", sub: str = "",
                    slab: int = 5):
    """Central XY and XZ slices of a tomogram (left) and the same with its membranes coloured (right): each
    membrane in a series colour of the theme."""
    from matplotlib.colors import ListedColormap
    nz, ny, nx = vol.shape
    h = slab // 2
    xy = vol[max(0, nz // 2 - h):nz // 2 + h + 1].mean(0)
    xz = vol[:, max(0, ny // 2 - h):ny // 2 + h + 1].mean(1)
    lxy = lab[max(0, nz // 2 - h):nz // 2 + h + 1].max(0)
    lxz = lab[:, max(0, ny // 2 - h):ny // 2 + h + 1].max(1)
    lo, hi = np.percentile(xy, [0.5, 99.5])
    cmap = ListedColormap(T.series)
    W = 10.0
    sc = W / (2 * nx)
    fig = plt.figure(figsize=(W, (ny + nz) * sc + 0.9))
    ps.title(fig, title, sub or f"{apix:g} Å/voxel")
    H = ps.top(fig, 0.8)
    fh, zh = ny * sc / fig.get_figheight(), nz * sc / fig.get_figheight()
    for col in range(2):
        for img, lb, y0, hh, name in ((xy, lxy, H - fh, fh, "XY"), (xz, lxz, H - fh - zh, zh, "XZ")):
            a = fig.add_axes([0.5 * col, y0, 0.5, hh])
            a.imshow(img, cmap=ps.GRAY, vmin=lo, vmax=hi, origin="lower", interpolation="antialiased")
            if col:
                m = np.ma.masked_where(lb == 0, (lb - 1) % len(T.series))
                a.imshow(m, cmap=cmap, vmin=-0.5, vmax=len(T.series) - 0.5, origin="lower", alpha=0.6,
                         interpolation="nearest")
            a.text(4, img.shape[0] - 4, name, color=T.ink, va="top", fontsize=9)
            ps.image_axes(a)
    fig.savefig(path)
    plt.close(fig)
