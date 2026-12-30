# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Control figures of movie preprocessing (PNG, common style of plotstyle.py: dark and light variants).

movie_figure: one micrograph - frame drift, local motion model vs patch measurements, the micrograph, the power
spectrum (data | fitted model), the equal-phase CTF profile, the ring-by-ring fit significance, the even/odd-frame
FRC and the local defocus (patch CTF: regional offsets and the fitted plane). summary_figure: all micrographs against a reference (cryoSPARC) - defocus, astigmatism,
CTF fit resolution, motion. fsc_figure: half-map FSC of reconstructions from different micrograph sets.
"""
from __future__ import annotations

import math

import numpy as np

import torch

from .engine import release_cache

from .plotstyle import GRAY, STATUS, T, plt, split_colours, themed
from .preprocess import MAX_TILT_DEG



def display_blur(img: np.ndarray, apix: float, res_a: float) -> np.ndarray:
    """A micrograph for display: Gaussian low-pass with half amplitude at res_a (A) - particles stand out of the
    shot noise (cryoSPARC / RELION pickers show micrographs low-passed to ~20 A). res_a <= 2 apix: unchanged."""
    if not res_a or res_a <= 2 * apix:
        return img
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.rfftfreq(img.shape[1])[None, :]
    k2 = (kx * kx + ky * ky) / apix ** 2                                     # (1/A)^2
    g = np.exp(-math.log(2) * k2 * res_a ** 2)                               # 0.5 at |k| = 1 / res_a
    return np.fft.irfft2(np.fft.rfft2(img.astype(np.float32)) * g, s=img.shape).astype(np.float32)


def _blur_a(diameter_a: float, blur_a: float | None) -> float:
    """Display low-pass for picking figures: given, else a quarter of the particle diameter, at least 20 A."""
    return max(20.0, diameter_a / 4) if blur_a is None else blur_a

def _res_axis(ax, k):
    """Label a frequency axis (1/A) in Angstrom."""
    ticks, gap = [], 0.07 * (k[-1] - k[0])                         # keep labels apart on the linear k axis
    for r in (50, 30, 20, 15, 10, 8, 6, 5, 4, 3.5, 3, 2.5):
        if k[0] <= 1 / r <= k[-1] and (not ticks or 1 / r - 1 / ticks[-1] >= gap):
            ticks.append(r)
    ax.set_xticks([1 / r for r in ticks])
    ax.set_xticklabels([f"{r:g}" for r in ticks])
    ax.set_xlabel("resolution (Å)")


def _note(ax, text, top=True):
    ax.text(0.98, 0.96 if top else 0.04, text, transform=ax.transAxes, ha="right", va="top" if top else "bottom",
            color=T.ink2, fontsize=8.5)


def _ctf_panels(a_ps, a_1d, a_cc, fit):
    """movie_figure's CTF panels: power spectrum data | fit, the equal-phase 1D fit, the ring correlation."""
    # power spectrum: left half data (background removed), right half fitted model; fit resolution circle
    pr = fit.profile
    d2, m2 = np.fft.fftshift(pr["data2d"], 0), np.fft.fftshift(pr["model2d"], 0)
    ns = d2.shape[0]                                                 # (not T: that is the theme)
    full = np.concatenate([d2[::-1, :0:-1], m2[:, :-1]], 1)          # Hermitian mirror for the left half
    full = np.concatenate([np.full((ns, 1), np.nan), full], 1)[:, :ns]
    v = np.nanpercentile(np.abs(d2), 98)
    a_ps.imshow(full, cmap=GRAY, vmin=-v, vmax=v, extent=[-0.5 / pr["apix"], 0.5 / pr["apix"]] * 2)
    th = np.linspace(0, 2 * math.pi, 200)
    r = 1 / fit.fit_res_a
    a_ps.plot(r * np.cos(th), r * np.sin(th), color=T.series[1], lw=1, ls="--")
    a_ps.set_xticks([])
    a_ps.set_yticks([])
    a_ps.set_title("Power spectrum: data | fit")
    a_ps.set_xlabel(f"background removed; circle: fit resolution {fit.fit_res_a:.2f} Å")

    # equal-phase 1D profile
    k1, dd, mm = pr["k1d"], pr["data1d"], pr["model1d"]
    a_1d.plot(k1, dd, color=T.series[0], lw=1.2, label="spectrum − background")
    a_1d.plot(k1, mm, color=T.series[1], lw=1.6, label="envelope × CTF²")
    a_1d.axvline(1 / fit.fit_res_a, color=T.ink3, lw=1, ls="--")
    _res_axis(a_1d, k1)
    a_1d.set_ylabel("normalised amplitude")
    a_1d.set_title("CTF fit (equal-phase average)")
    a_1d.legend(loc="center right", fontsize=8, frameon=False)
    ph = getattr(fit, "phase_shift", None)           # a phase plate's fitted shift (phase_plate fit)
    _note(a_1d, f"defocus U {fit.defocus_u:,.0f} Å\nV {fit.defocus_v:,.0f} Å, angle {fit.angle:.1f}°\n"
                + ("" if ph is None else f"phase shift {ph:.1f}°\n") + f"explained variance {fit.score:.3f}")

    # ring-by-ring correlation with the significance threshold
    kc, cc, nn = pr["k"], pr["cc"], pr["n"]
    a_cc.plot(kc, cc, color=T.series[0], lw=1.6, marker="o", ms=3, label="correlation per ring pair")
    a_cc.plot(kc, pr["z"] / np.sqrt(nn), color=T.ink3, lw=1, ls=":", label=f"significance ({pr['z']:g}/√pixels)")
    a_cc.axvline(1 / fit.fit_res_a, color=T.ink3, lw=1, ls="--")
    a_cc.axhline(0, color=T.line, lw=1)
    _res_axis(a_cc, kc)
    a_cc.set_ylabel("correlation")
    a_cc.set_title("Thon-ring fit significance")
    a_cc.legend(loc="upper right", fontsize=8, frameon=False)
    a_cc.text(0.02, 0.04, f"fit resolution {fit.fit_res_a:.2f} Å", transform=a_cc.transAxes, color=T.ink, fontsize=8.5)



def _no_ctf_panels(a_ps, a_1d, a_cc, mic):
    """movie_figure without a CTF (MotionCtf ctf none): the plain power spectrum and its rotational average."""
    from .preprocess import power_spectrum
    tile = min(512, 2 * (min(mic.sum.shape) // 4))
    ps = power_spectrum(mic.sum.float(), mic.apix, tile).sqrt().cpu().numpy()
    d2 = np.fft.fftshift(ps, 0)
    full = np.concatenate([d2[::-1, :0:-1], d2[:, :-1]], 1)          # Hermitian mirror for the left half
    lo, hi = np.percentile(full, [2, 99])
    a_ps.imshow(full, cmap=GRAY, vmin=lo, vmax=hi, extent=[-0.5 / mic.apix, 0.5 / mic.apix] * 2)
    a_ps.set_xticks([])
    a_ps.set_yticks([])
    a_ps.set_title("Power spectrum (no CTF fitted)")
    a_ps.set_xlabel("CTF mode none: every particle job uses CTF = 1")
    fy = np.fft.fftfreq(tile)[:, None]
    fx = np.arange(tile // 2 + 1)[None, :] / tile
    k = np.sqrt(fy ** 2 + fx ** 2) / mic.apix
    nb = tile // 2
    ib = np.clip((k * mic.apix * tile).astype(int), 0, nb - 1)
    prof = np.bincount(ib.ravel(), ps.ravel(), nb) / np.maximum(np.bincount(ib.ravel(), minlength=nb), 1)
    kc = (np.arange(nb) + 0.5) / (tile * mic.apix)
    sel = kc >= 1 / 100
    a_1d.plot(kc[sel], prof[sel], color=T.series[0], lw=1.2)
    _res_axis(a_1d, kc[sel])
    a_1d.set_ylabel("rotational average (√power)")
    a_1d.set_title("Power spectrum, rotational average")
    a_cc.axis("off")
    a_cc.text(0.5, 0.5, "no CTF fit (CTF mode none)", ha="center", va="center", color=T.ink3,
              transform=a_cc.transAxes)


def _drift_panel(fig, a_tr, sh):
    """movie_figure's whole-frame motion panel."""
    n = len(sh)
    a_tr.plot(sh[:, 0], sh[:, 1], color=T.line, lw=1.5, zorder=1)
    sc = a_tr.scatter(sh[:, 0], sh[:, 1], c=np.arange(1, n + 1), cmap=T.density, vmin=-0.4 * n, vmax=n, s=22,
                      zorder=2, edgecolors="none")                 # ramp starts above the surface: frame 1 visible
    a_tr.annotate("frame 1", sh[0], xytext=(6, 4), textcoords="offset points", color=T.ink2, fontsize=8)
    a_tr.annotate(f"frame {n}", sh[-1], xytext=(6, -10), textcoords="offset points", color=T.ink2, fontsize=8)
    a_tr.set_aspect("equal", "datalim")
    a_tr.set_xlabel("x shift (Å)")
    a_tr.set_ylabel("y shift (Å)")
    path_a = float(np.linalg.norm(np.diff(sh, axis=0), axis=1).sum())
    a_tr.set_title("Whole-frame motion")
    _note(a_tr, f"path {path_a:.1f} Å\nfirst→last {np.linalg.norm(sh[-1] - sh[0]):.1f} Å")
    cb = fig.colorbar(sc, ax=a_tr, fraction=0.04, pad=0.02)
    cb.set_label("frame", color=T.ink2)
    cb.ax.set_ylim(1, n)



def shown_image(sum_dw, apix: float):
    """(the dose-weighted sum binned to ~10 A pixels as movie_figure shows it, the bin, the sum's shape): made on the
    CPU from the sum off the GPU, here for a figure drawn now and by the MotionCtf run for one drawn at its end
    (pipeline_movie._fig_inputs) - the same values either way."""
    b = max(1, int(round(10 / apix)))
    t = torch.nn.functional.avg_pool2d(sum_dw[None, None].float(), b)[0, 0].cpu().numpy()
    return t, b, tuple(sum_dw.shape)


@themed
def movie_figure(path: str, mic, fit, title: str = "", frc_eo=None):
    """mic: preprocess.Micrograph, fit: preprocess.CTFFit (of the plain sum), frc_eo: (k, frc) of the even/odd
    sums or None. A mic with `shown` (shown_image's result) needs no sums: what a run keeps of a micrograph whose
    figure may be drawn at its end."""
    fig, axs = plt.subplots(2, 4, figsize=(19, 9.2))
    (a_tr, a_loc, a_img, a_ps), (a_1d, a_cc, a_eo, a_dw) = axs
    sh = mic.shifts
    n = len(sh)

    # global drift: the shift applied to each frame, frame order as colour
    if n == 1:                                                       # a single image: no frames to align
        a_tr.axis("off")
        a_tr.text(0.5, 0.5, "single image: no motion correction\n(gain and defects only)", ha="center", va="center",
                  color=T.ink3, transform=a_tr.transAxes)
    else:
        _drift_panel(fig, a_tr, sh)

    # local motion: residual trajectories at the patch centres (measured dots, model lines), magnified
    loc = getattr(mic, "local", None)
    if loc:
        cen, meas = loc["centres"], loc["measured"]
        mag = 0.15 / max(float(np.abs(meas).max()), 1e-3)                  # longest excursion ~0.15 of the field
        mod = loc.get("model")
        for p in range(len(cen)):
            cx, cy = cen[p]
            a_loc.scatter(cx + meas[p, :, 0] * mag, cy + meas[p, :, 1] * mag, s=4, color=T.series[0], alpha=0.55,
                          edgecolors="none", label="measured (patch)" if p == 0 else None)
            if mod is not None:
                a_loc.plot(cx + mod[p, :, 0] * mag, cy + mod[p, :, 1] * mag, color=T.series[1], lw=1.6,
                           label="model" if p == 0 else None)
            a_loc.plot([cx], [cy], marker="+", color=T.ink3, ms=6)
        a_loc.set_xlim(-1.15, 1.15)
        a_loc.set_ylim(1.15, -1.15)
        a_loc.set_aspect("equal")
        a_loc.set_xticks([])
        a_loc.set_yticks([])
        a_loc.legend(loc="lower left", bbox_to_anchor=(0, -0.02), fontsize=8, frameon=False, ncol=2)
        bar = 2.0 if np.abs(meas).max() > 2 else 1.0                  # scale bar in A of shift
        a_loc.plot([0.55, 0.55 + bar * mag], [1.09, 1.09], color=T.ink, lw=2)
        a_loc.text(0.55 + bar * mag + 0.03, 1.09, f"{bar:g} Å shift", color=T.ink2, fontsize=8, va="center")
        a_loc.set_title(f"Local motion (after whole-frame); model rms {loc['rms_a']:.2f} Å")
    else:
        a_loc.axis("off")
        a_loc.text(0.5, 0.5, "whole-frame motion only", ha="center", va="center", color=T.ink3,
                   transform=a_loc.transAxes)

    # micrograph, binned to ~10 A pixels for display
    t, b, shape = getattr(mic, "shown", None) or shown_image(mic.sum_dw, mic.apix)
    lo, hi = np.percentile(t, [1, 99])
    a_img.imshow(t, cmap=GRAY, vmin=lo, vmax=hi)
    a_img.set_xticks([])
    a_img.set_yticks([])
    a_img.set_title("Dose-weighted sum")
    a_img.set_xlabel(f"{shape[1]}×{shape[0]} px at {mic.apix:.3f} Å/px, shown binned ×{b}")

    if fit.score is None:                                            # MotionCtf ctf none: nothing fitted
        _no_ctf_panels(a_ps, a_1d, a_cc, mic)
    else:
        _ctf_panels(a_ps, a_1d, a_cc, fit)
    # even / odd frame sums
    if frc_eo is not None:
        k, f = frc_eo
        sel = k >= 1 / 60
        a_eo.plot(k[sel], f[sel], color=T.series[0], lw=1.6)
        a_eo.axhline(0, color=T.line, lw=1)
        _res_axis(a_eo, k[sel])
        a_eo.set_ylabel("FRC")
        a_eo.set_title("Even vs odd frames (alignment check)")
        _note(a_eo, "independent noise:\nhigher = better aligned")
    else:
        a_eo.axis("off")

    # local defocus (patch CTF): each region's offset from the micrograph's defocus, the fitted plane as contours
    pz = getattr(fit, "patch", None)
    if pz and pz.get("offsets_a"):
        g = int(pz.get("grid") or round(math.sqrt(len(pz["offsets_a"]))))
        cx, cy = pz["centre_a"]
        off = np.asarray(pz["offsets_a"], float)
        if len(off) == g * g:
            lim = max(50.0, float(np.abs(off).max()))
            xe, ye = np.linspace(-cx, cx, g + 1) / 1e4, np.linspace(-cy, cy, g + 1) / 1e4      # um
            m = a_dw.pcolormesh(xe, ye, off.reshape(g, g), cmap=T.diverging_cmap, vmin=-lim, vmax=lim)
            for (x, y), o in zip(np.asarray(pz["regions_a"]), off):
                a_dw.text(x / 1e4, y / 1e4, f"{o:+.0f}", ha="center", va="center", fontsize=8, color=T.ink)
            a, bx, by = pz["plane"]
            X, Y = np.meshgrid(np.linspace(-cx, cx, 50), np.linspace(-cy, cy, 50))
            cs = a_dw.contour(X / 1e4, Y / 1e4, a + bx * X + by * Y, levels=7, colors=[T.ink2], linewidths=0.8)
            a_dw.clabel(cs, fontsize=7, fmt="%.0f")
            a_dw.set_aspect("equal")
            a_dw.invert_yaxis()                               # as the micrograph is shown: first row at the top
            a_dw.set_ylabel("y (µm)")
            cb = a_dw.figure.colorbar(m, ax=a_dw, fraction=0.046, pad=0.02)
            cb.set_label("defocus offset (Å)", color=T.ink2)
        steep = pz.get("tilt_deg", 0) > MAX_TILT_DEG
        state = ("applied (a tilted collection)" if steep else "applied") if pz.get("applied") else (
            "significant, not applied" if pz.get("significant") else
            "steep: used if the collection is tilted (Extract summary)" if steep else "not significant")
        a_dw.set_title(f"Local defocus: tilt {pz['tilt_deg']:.2f}°, {state}")
        a_dw.set_xlabel(f"x (µm) · regions ±{pz.get('residual_a', float('nan')):.0f} Å about the plane")
    else:
        a_dw.axis("off")

    if title:
        fig.suptitle(title, x=0.01, ha="left", color=T.ink, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@themed
def summary_figure(path: str, rows: list[dict], ref_name: str = "cryoSPARC"):
    """rows: preprocess_eval.py JSON lines. Ours vs the reference per micrograph."""
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))
    a_df, a_as, a_fr, a_mo = axs
    rp = [r for r in rows if "cryosparc_particles" in r]

    def scatter(ax, x, y, xl, yl, title, fmt):
        x, y = np.asarray(x, float), np.asarray(y, float)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        pad = 0.05 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=T.line, lw=1)
        ax.scatter(x, y, s=30, color=T.series[0], edgecolors=T.series[0], linewidths=0)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        d = y - x
        _note(ax, f"n = {len(x)}\nmedian |Δ| {fmt(np.median(np.abs(d)))}\nmean Δ {fmt(d.mean())}, max |Δ| "
                  f"{fmt(np.abs(d).max())}")

    mo = [(r["ours"]["du"] + r["ours"]["dv"]) / 2 for r in rp]
    mr = [(r["cryosparc_particles"]["du"] + r["cryosparc_particles"]["dv"]) / 2 for r in rp]
    scatter(a_df, np.array(mr) / 1e4, np.array(mo) / 1e4, f"{ref_name}: median of particles (µm)", "ours (µm)",
            "Mean defocus", lambda v: f"{v * 1e4:.0f} Å")
    ao = [r["ours"]["du"] - r["ours"]["dv"] for r in rp]
    ar = [r["cryosparc_particles"]["du"] - r["cryosparc_particles"]["dv"] for r in rp]
    scatter(a_as, ar, ao, f"{ref_name} (Å)", "ours (Å)", "Astigmatism (U − V)", lambda v: f"{v:.0f} Å")
    rc = [r for r in rows if "cryosparc_mic" in r]
    key = "ours_dw" if "ours_dw" in rc[0] else "ours"
    scatter(a_fr, [r["cryosparc_mic"]["fit_res"] for r in rc], [r[key]["fit_res"] for r in rc],
            f"{ref_name} micrograph (Å)", "ours (Å)", "CTF fit resolution (same fitter)", lambda v: f"{v:.2f} Å")
    pl = np.array([r["path_len_a"] for r in rows])
    order = np.argsort(pl)
    a_mo.barh(np.arange(len(pl)), pl[order], color=T.series[0], height=0.75)
    a_mo.set_yticks(np.arange(len(pl)))
    a_mo.set_yticklabels([rows[i]["movie"][-15:] for i in order], fontsize=7)
    a_mo.set_xlabel("whole-frame motion path (Å)")
    a_mo.set_title("Motion per movie")
    t = np.median([[r["read_s"], r["motion_s"], r["ctf_s"]] for r in rows], 0)
    _note(a_mo, f"median per movie:\nread {t[0]:.1f} s, motion {t[1]:.1f} s\nCTF {t[2]:.1f} s", top=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@themed
def picks_figure(path: str, cand, keep: np.ndarray, diameter_a: float, threshold: float, title: str = "",
                 ref_xy_a: np.ndarray | None = None, blur_a: float | None = None):
    """Picks of one micrograph, readable: left, a zoom on a typical region (~12 particle diameters across, the window
    whose number of picks is the median) of the binned, phase-flipped micrograph, kept picks as circles of the particle
    diameter, rejected candidates dashed; right, the whole micrograph with the kept picks as dots and the zoom outlined,
    and the candidate scores (kept / rejected) with the threshold. Optional reference positions as crosses.
    blur_a: display low-pass of the micrograph (A; None: _blur_a, 0: none)."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle, Rectangle
    from . import picking as pk
    w = cand.work
    wa = w["apix"]
    bl = _blur_a(diameter_a, blur_a)
    img = display_blur(w["image"], wa, bl)
    ny, nx = img.shape
    kmask = np.zeros(len(cand.score), bool)
    kmask[np.asarray(keep, int)] = True
    xy = pk.xy_to_px(cand.xy_a, wa)
    r = diameter_a / 2 / wa
    # the zoom: of 5 x 5 windows inside the micrograph, the one with the median number of kept picks
    W = int(min(12 * diameter_a / wa, 0.6 * min(nx, ny)))
    wins = []
    for cy in np.linspace(W / 2, ny - W / 2, 5):
        for cx in np.linspace(W / 2, nx - W / 2, 5):
            inside = (np.abs(xy[:, 0] - cx) < W / 2) & (np.abs(xy[:, 1] - cy) < W / 2) & kmask
            wins.append((int(inside.sum()), cx, cy))
    med = np.median([c for c, _, _ in wins])
    _, cx, cy = min(wins, key=lambda v: abs(v[0] - med))
    x0, y0 = int(round(cx - W / 2)), int(round(cy - W / 2))
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1.25, 0.75], wspace=0.06, hspace=0.22)
    a_z, a_f, a_h = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    crop = img[y0:y0 + W, x0:x0 + W]
    lo, hi = np.percentile(crop, [0.5, 99.5])
    a_z.imshow(crop, cmap=GRAY, vmin=lo, vmax=hi, extent=(x0 - 0.5, x0 + W - 0.5, y0 + W - 0.5, y0 - 0.5))
    inz = (xy[:, 0] > x0 - r) & (xy[:, 0] < x0 + W + r) & (xy[:, 1] > y0 - r) & (xy[:, 1] < y0 + W + r)
    rej = [Circle((x, y), r) for x, y in xy[inz & ~kmask]]
    kep = [Circle((x, y), r) for x, y in xy[inz & kmask]]
    a_z.add_collection(PatchCollection(rej, facecolor="none", edgecolor=T.ink3, lw=0.9, linestyle=(0, (3, 3))))
    a_z.add_collection(PatchCollection(kep, facecolor="none", edgecolor=T.series[0], lw=1.8))
    if ref_xy_a is not None:
        rr = pk.xy_to_px(ref_xy_a, wa)
        a_z.scatter(rr[:, 0], rr[:, 1], s=40, marker="+", color=T.series[1], lw=1.4, label="reference particles")
        a_z.legend(loc="lower left", bbox_to_anchor=(0, -0.07), fontsize=8.5, frameon=False)
    a_z.set_xlim(x0 - 0.5, x0 + W - 0.5)
    a_z.set_ylim(y0 + W - 0.5, y0 - 0.5)
    a_z.set_xticks([])
    a_z.set_yticks([])
    a_z.set_title(f"Zoom ({W * wa / 10:.0f} nm across): {int((inz & kmask).sum())} kept (solid), "
                  f"{int((inz & ~kmask).sum())} rejected candidates (dashed)")
    a_z.set_xlabel(f"binned to {wa:.1f} Å/px, phase-flipped" + (f", low-passed to {bl:.0f} Å" if bl > 2 * wa else "")
                   + f"; circles: {diameter_a:g} Å")
    lo, hi = np.percentile(img, [0.5, 99.5])
    a_f.imshow(img, cmap=GRAY, vmin=lo, vmax=hi)
    a_f.scatter(xy[kmask, 0], xy[kmask, 1], s=4, color=T.series[0], edgecolors="none")
    a_f.add_patch(Rectangle((x0, y0), W, W, fill=False, edgecolor=T.ink, lw=1.4))
    a_f.set_xticks([])
    a_f.set_yticks([])
    a_f.set_title(f"Whole micrograph: {int(kmask.sum())} picks of {len(cand.score)} candidates (box: zoom)")
    sc = np.asarray(cand.score)
    e = np.linspace(sc.min(), sc.max(), 41) if len(sc) else np.linspace(0, 1, 41)
    a_h.hist([sc[kmask], sc[~kmask]], bins=e, stacked=True, color=list(split_colours()), label=["kept", "rejected"])
    a_h.axvline(threshold, color=T.series[1], lw=1.6)
    a_h.text(threshold, a_h.get_ylim()[1] * 0.97, f"  threshold {threshold:.3f}", color=T.ink, fontsize=8.5, va="top")
    a_h.legend(loc="upper right", fontsize=8.5, frameon=False)
    a_h.set_xlabel("score (normalised cross-correlation)")
    a_h.set_ylabel("candidates")
    a_h.set_title("Candidate scores")
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=T.ink, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.06)
    fig.savefig(path, dpi=100)
    plt.close(fig)


@themed
def size_survey(path: str, project, mic_job, movie_ids, diameters_a=(80, 120, 160, 220, 300), n_gallery: int = 24,
                title: str = ""):
    """Particle size from the first micrographs, for an unknown sample, as one figure an agent or a person can read:
    top, each micrograph phase-flipped and low-passed (~15 A) with a 500 A scale bar and circles of the candidate
    diameters; then per candidate diameter, the best blob picks of all these micrographs (box 2 diameters) and their
    rotational average with its radial profile (where the profile meets the background is the particle's edge).
    A diameter that is right shows whole, separated particles in the gallery and an average whose edge sits near
    the drawn circle. Returns a dict per diameter: picks per micrograph, median score, edge of the average (A)."""
    from . import picking as pk
    from .pipeline import _load_mic, optics_of
    optics = optics_of(project, mic_job)
    movie_ids = list(movie_ids)
    mics = [_load_mic(project, mic_job, int(m)) for m in movie_ids]
    nd = len(diameters_a)
    fig = plt.figure(figsize=(16, 3.4 + 2.3 * nd), dpi=100)
    gs = fig.add_gridspec(1 + nd, max(len(mics), 1) * 2, height_ratios=[1.5] + [1] * nd, hspace=0.35, wspace=0.08)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, nd))
    for i, (img, apix, ctf) in enumerate(mics):
        v, wa = pk.prepare(img, apix, 120.0, ctf, optics, dark=True, work_apix=max(apix, 5.0))
        v = v.cpu().numpy()
        h, w = v.shape
        s = int(min(h, w, 2000 / wa))                                   # central ~2000 A
        y0, x0 = (h - s) // 2, (w - s) // 2
        crop = v[y0:y0 + s, x0:x0 + s]
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        lo, hi = np.percentile(crop, [1, 99.5])
        ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi)
        ax.plot([s * 0.05, s * 0.05 + 500 / wa], [s * 0.95] * 2, color="w", lw=3)
        ax.text(s * 0.05, s * 0.92, "500 A", color="w", fontsize=8)
        x = s * 0.03
        for d, c in zip(diameters_a, colors):                          # the candidate sizes side by side, top left
            r = d / 2 / wa
            ax.add_patch(plt.Circle((x + r, s * 0.03 + r), r, fill=False, color=c, lw=1.5))
            x += 2 * r + s * 0.015
        ax.set_title(f"micrograph {movie_ids[i]} (defocus {(ctf.defocus_u + ctf.defocus_v) / 2 / 1e4:.2f} um)",
                     fontsize=8)
        ax.axis("off")
    out = {}
    for j, d in enumerate(diameters_a):
        box = int(np.ceil(2 * d / 4.0 / 2)) * 2                          # gallery at ~4 A/px
        ims, scores, per_mic = [], [], []
        for img, apix, ctf in mics:
            c = pk.blob_candidates(img, apix, d, ctf, optics, True)
            k = pk.select(c)                                              # indices, best first
            per_mic.append(len(k))
            top = k[: max(1, 4 * n_gallery // len(mics))]
            if len(top):
                ims.append(pk.extract(img, apix, c.xy_a[top], box, out_apix=max(apix, 2 * d / box), dark=True,
                                      diameter_a=d))
                scores.append(c.score[top])
        ims = np.concatenate(ims) if ims else np.zeros((0, box, box))
        sc = np.concatenate(scores) if scores else np.zeros(0)
        o = np.argsort(-sc)
        ims = ims[o]
        # gallery
        ng = min(n_gallery, len(ims))
        sub = gs[1 + j, :-2].subgridspec(2, max(1, (n_gallery + 1) // 2), wspace=0.03, hspace=0.03)
        for g in range(ng):
            ax = fig.add_subplot(sub[g % 2, g // 2])
            im = display_blur(ims[g], max(mics[0][1], 2 * d / box), 20.0)
            lo, hi = np.percentile(im, [1, 99])
            ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
            ax.add_patch(plt.Circle((box / 2, box / 2), box / 4, fill=False, color=colors[j], lw=0.8))
            ax.axis("off")
        # rotational average and radial profile
        avg = ims[: max(1, len(ims))].mean(0) if len(ims) else np.zeros((box, box))
        yy, xx = np.indices(avg.shape) - box / 2
        rr = np.hypot(yy, xx) * (2 * d / box)                           # A
        rb = np.arange(0, d, 2 * d / box)
        prof = np.array([avg[(rr >= a) & (rr < a + 2 * d / box)].mean() for a in rb])
        bgv = prof[-max(2, len(prof) // 6):].mean()
        pk_ = prof.max() - bgv
        edge = float(rb[np.flatnonzero(prof - bgv > 0.15 * pk_)[-1]] * 2) if pk_ > 0 else float("nan")
        ax = fig.add_subplot(gs[1 + j, -2])
        ax.imshow(avg, cmap="gray")
        ax.add_patch(plt.Circle((box / 2, box / 2), box / 4, fill=False, color=colors[j], lw=1))
        ax.axis("off")
        ax.set_title(f"average of {len(ims)}", fontsize=8)
        ax = fig.add_subplot(gs[1 + j, -1])
        ax.plot(rb, prof, color=colors[j])
        ax.axhline(bgv, color=T.ink3, lw=0.8)
        ax.axvline(d / 2, color=colors[j], ls="--", lw=0.8)
        if edge == edge:
            ax.axvline(edge / 2, color=STATUS["critical"], lw=0.8)
        ax.set_xlabel("radius (A)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"d={d:.0f} A: {np.mean(per_mic):.0f} picks/mic, edge ~{edge:.0f} A", fontsize=8)
        fig.text(0.005, 1 - (1.5 + j + 0.5) / (1.5 + nd) * 0.93 - 0.04, f"{d:.0f} A", fontsize=10, color=colors[j],
                 rotation=90, va="center")
        out[float(d)] = dict(picks_per_micrograph=float(np.mean(per_mic)),
                             median_score=round(float(np.median(sc)), 3) if len(sc) else None,
                             average_edge_a=round(edge, 1) if edge == edge else None)
    fig.suptitle(title or "particle size survey", fontsize=11)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    release_cache()
    return out


@themed
def overview_figure(path: str, panels: list[tuple[str, str, np.ndarray]], title: str, sub: str = ""):
    """Job-wide overview: one panel per quantity (title, unit, value per micrograph in processing order), each a dot
    per micrograph with its median line and the 5-95% range in a note."""
    from .plotstyle import grid_y, note, title as title_block, top
    n = len(panels)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    W, H = max(5.6, 4.4 * cols), 2.9 * rows + 0.8
    fig, axs = plt.subplots(rows, cols, figsize=(W, H), squeeze=False)
    # margins in inches (as fractions they left no room for tick and axis labels in a one-panel figure)
    fig.subplots_adjust(left=0.8 / W, right=1 - 0.2 / W, top=top(fig, 0.75), bottom=0.55 / H, wspace=0.3,
                        hspace=0.55)
    for a in axs.ravel()[n:]:
        a.axis("off")
    for a, (name, unit, v) in zip(axs.ravel(), panels):
        v = np.asarray(v, float)
        x = np.arange(len(v))
        ok = np.isfinite(v)
        a.plot(x[ok], v[ok], "o", ms=3 if len(v) < 500 else 1.5, color=T.series[0], alpha=0.8, mew=0)
        if ok.any():
            med = float(np.median(v[ok]))
            a.axhline(med, color=T.ink2, lw=1, ls="--")
            lo, hi = np.percentile(v[ok], [5, 95])
            fmt = (lambda q: f"{q:,.0f}") if max(abs(lo), abs(hi)) >= 1000 else (lambda q: f"{q:.3g}")
            note(a, f"median {fmt(med)} {unit}\n5–95% {fmt(lo)}–{fmt(hi)}", "upper right")
        a.set(title=name, xlabel="micrograph (processing order)", ylabel=unit)
        grid_y(a)
    title_block(fig, title, sub)
    fig.savefig(path)
    plt.close(fig)


@themed
def shifts_figure(path: str, d: np.ndarray, per_mic: np.ndarray, title: str, diameter_a: float | None = None):
    """Re-centring shifts (n, 2) in A (aligned centre - pick): magnitude histogram, 2D density (with the pick
    diameter's quarter as a reference circle) and the median per micrograph."""
    from .plotstyle import grid_y, note, title as title_block, top
    r = np.linalg.norm(d, axis=1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1.1]))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.75), bottom=0.14, wspace=0.45)
    a = ax[0]
    a.hist(r, bins=60, color=T.series[0])
    for q, ls in ((50, "--"), (95, ":")):
        v = np.percentile(r, q)
        a.axvline(v, color=T.ink2, lw=1, ls=ls)
        a.text(v, a.get_ylim()[1] * 0.95, f" {q}%: {v:.1f} Å", color=T.ink2, fontsize=8, va="top")
    a.set(xlabel="shift from the pick (Å)", ylabel="particles", title="Shift magnitude")
    grid_y(a)
    a = ax[1]
    lim = float(np.percentile(r, 99.5)) * 1.1 + 1
    h = a.hexbin(d[:, 0], d[:, 1], gridsize=40, extent=(-lim, lim, -lim, lim), cmap=T.density, mincnt=1)
    a.axhline(0, color=T.line, lw=0.8)
    a.axvline(0, color=T.line, lw=0.8)
    if diameter_a:
        th = np.linspace(0, 2 * math.pi, 200)
        a.plot(diameter_a / 4 * np.cos(th), diameter_a / 4 * np.sin(th), color=T.ink3, lw=1, ls="--")
    m = d.mean(0)
    a.plot([0, m[0]], [0, m[1]], color=T.series[1], lw=2)
    a.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="dx (Å)", ylabel="dy (Å)", aspect="equal",
          title="2D distribution")
    note(a, f"mean ({m[0]:.1f}, {m[1]:.1f}) Å" + (f"\ncircle: ¼ pick diameter" if diameter_a else ""), "upper left")
    fig.colorbar(h, ax=a, fraction=0.046, pad=0.02).set_label("particles")
    a = ax[2]
    a.plot(np.arange(len(per_mic)), per_mic, "o", color=T.series[0], ms=4)
    a.axhline(np.median(per_mic), color=T.ink2, lw=1, ls="--")
    a.set(xlabel="micrograph (processing order)", ylabel="median shift (Å)", title="Per micrograph")
    grid_y(a)
    title_block(fig, "Re-centring shifts", title)
    fig.savefig(path)
    plt.close(fig)


@themed
def regions_figure(path: str, img: np.ndarray, apix_img: float, cls: np.ndarray, area: dict, xy_kept: np.ndarray,
                   xy_removed: np.ndarray, diameter_a: float, title: str = "", ref_xy_a: np.ndarray | None = None,
                   ref_removed: np.ndarray | None = None, p_ice: np.ndarray | None = None, blur_a: float | None = None):
    """Regions of a micrograph (regions.py): the binned micrograph with the class map overlaid (ice unpainted), and
    the picks kept (circles) vs removed by the region filter (crosses); reference particles (refined / ground truth)
    as dots, those removed in a warning colour. blur_a: display low-pass as in picks_figure."""
    from .regions import CLASSES
    img = display_blur(img, apix_img, _blur_a(diameter_a, blur_a))
    fig, (a_map, a_pk) = plt.subplots(1, 2, figsize=(15, 6.6))
    lo, hi = np.percentile(img, [0.5, 99.5])
    for a in (a_map, a_pk):
        a.imshow(img, cmap=GRAY, vmin=lo, vmax=hi, extent=(0, img.shape[1] * apix_img, img.shape[0] * apix_img, 0))
        a.set_xticks([])
        a.set_yticks([])
    cols = [T.series[2], T.series[3], T.series[0], T.series[1], T.series[4]]              # ice film thick edge cont
    rgba = np.zeros(cls.shape + (4,), np.float32)
    for i, c in enumerate(cols):
        rgba[cls == i, :3] = np.array(plt.matplotlib.colors.to_rgb(c))
        rgba[cls == i, 3] = 0.0 if i == 0 else 0.45
    a_map.imshow(rgba, extent=(0, img.shape[1] * apix_img, img.shape[0] * apix_img, 0), interpolation="nearest")
    if p_ice is not None:
        a_map.contour(np.linspace(0, img.shape[1] * apix_img, p_ice.shape[1]),
                      np.linspace(0, img.shape[0] * apix_img, p_ice.shape[0]), p_ice, levels=[0.2],
                      colors=[T.series[2]], linewidths=0.8)
    hs = [plt.Line2D([], [], color=c, lw=6, alpha=1 if i == 0 else 0.6, label=f"{k} {100 * area.get(k, 0):.0f}%")
          for i, (k, c) in enumerate(zip(CLASSES, cols))]
    a_map.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, -0.12), ncol=5, fontsize=8, frameon=False,
                 handlelength=1.2, columnspacing=1.0)
    a_map.set_title("Regions (ice unpainted; line: P(ice) = 0.2)")
    th = np.linspace(0, 2 * math.pi, 40)
    r = diameter_a / 2
    for x, y in np.asarray(xy_kept).reshape(-1, 2):
        a_pk.plot(x + r * np.cos(th), y + r * np.sin(th), color=T.series[0], lw=0.7)
    rm = np.asarray(xy_removed).reshape(-1, 2)
    if len(rm):
        a_pk.scatter(rm[:, 0], rm[:, 1], s=18, marker="x", color=T.series[1], lw=0.8, label=f"removed {len(rm)}")
    if ref_xy_a is not None and len(ref_xy_a):
        ref = np.asarray(ref_xy_a).reshape(-1, 2)
        bad = np.zeros(len(ref), bool) if ref_removed is None else np.asarray(ref_removed, bool)
        a_pk.scatter(ref[~bad, 0], ref[~bad, 1], s=7, color=T.series[2], edgecolors="none", label=f"reference {len(ref)}")
        if bad.any():
            a_pk.scatter(ref[bad, 0], ref[bad, 1], s=40, marker="s", facecolors="none", edgecolors=STATUS["critical"],
                         lw=1.2, label=f"reference removed {int(bad.sum())}")
    a_pk.legend(loc="lower left", bbox_to_anchor=(0, -0.12), ncol=3, fontsize=8, frameon=False)
    a_pk.set_title(f"Picks: {len(np.asarray(xy_kept).reshape(-1, 2))} kept, {len(rm)} removed by the region filter")
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=T.ink, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


@themed
def gain_defects_figure(path: str, gain: np.ndarray, mask: np.ndarray, info: dict, title: str = ""):
    """The gain reference's defects (preprocess.gain_defects): the gain (binned for display, contrast from the good
    pixels) with every defect pixel marked, and the histogram of each pixel's ratio to its neighbourhood with the
    threshold - what motion correction replaces in every frame."""
    from .plotstyle import grid_y, note, title as title_block, top
    ny, nx = gain.shape
    b = max(1, int(math.ceil(max(ny, nx) / 1024)))
    gy, gx = ny // b * b, nx // b * b
    good = ~mask[:gy, :gx]
    g = np.where(good, np.nan_to_num(gain[:gy, :gx], nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    num = g.reshape(gy // b, b, gx // b, b).sum((1, 3))
    den = good.reshape(gy // b, b, gx // b, b).sum((1, 3))
    img = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    fin = np.isfinite(img)
    lo, hi = np.percentile(img[fin], [0.5, 99.5]) if fin.any() else (0.0, 1.0)
    W, H = 13.0, 5.6
    fig, ax = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.subplots_adjust(left=0.03, right=0.97, top=top(fig, 0.75), bottom=0.11, wspace=0.18)
    a = ax[0]
    a.imshow(np.where(fin, img, lo), cmap=GRAY, vmin=lo, vmax=hi, extent=(0, nx, ny, 0), interpolation="nearest")
    yy, xx = np.nonzero(mask)
    if len(yy) > 50_000:
        k = np.random.default_rng(0).choice(len(yy), 50_000, replace=False)
        yy, xx = yy[k], xx[k]
    a.plot(xx, yy, "s", ms=2.2, mew=0, color=STATUS["critical"], alpha=0.85)
    for r in info.get("bad_rows") or []:
        a.axhline(r, color=STATUS["critical"], lw=0.8)
    for c in info.get("bad_columns") or []:
        a.axvline(c, color=STATUS["critical"], lw=0.8)
    a.set(xlim=(0, nx), ylim=(ny, 0), title=f"Gain {nx} × {ny} px, defects marked")
    from .plotstyle import image_axes
    image_axes(a)
    a = ax[1]
    r = np.asarray(info.get("ratio_sample", []), float)
    thr = float(info.get("threshold") or math.log(1.5))
    if r.size:
        lim = max(float(np.percentile(np.abs(r), 99.99)), 1.3 * thr)
        a.hist(np.clip(r, -lim, lim), bins=200, range=(-lim, lim), color=T.series[0], log=True)
    for v in (-thr, thr):
        a.axvline(v, color=STATUS["serious"], lw=1, ls="--")
    a.set(xlabel=f"ln(gain / mean of its {_win()} × {_win()} neighbourhood)", ylabel="pixels (sample)",
          title="Pixel ratio to its neighbourhood")
    grid_y(a)
    n = int(info.get("defects", 0))
    lines = [f"defects {n:,} ({100 * float(info.get('share', 0)):.3g} %)",
             f"zero {info.get('zero', 0):,} · not finite {info.get('not_finite', 0):,} · absurd {info.get('absurd', 0):,}",
             f"high {info.get('high', 0):,} · low {info.get('low', 0):,}",
             f"robust sd {float(info.get('sd', 0)):.3g} · threshold ±{thr:.3g} (×{math.exp(thr):.2g})"]
    if info.get("bad_rows") or info.get("bad_columns"):
        lines.append(f"lines: {len(info.get('bad_rows') or [])} rows, {len(info.get('bad_columns') or [])} columns")
    note(a, "\n".join(lines), "upper right")
    title_block(fig, "Gain reference defects", title)
    fig.savefig(path)
    plt.close(fig)


def _win() -> int:
    from .preprocess import GAIN_WIN
    return GAIN_WIN


@themed
def gain_estimate_figure(path: str, rec: dict, imgs: dict, title: str = ""):
    """A gain estimated from the movies (gainest.estimate): per frame shape its gain (each segment's, binned for
    display), the histogram of the gain values, and the time-ordered chunks' correlation of their fixed patterns
    (one block per segment: a re-gain or detector change splits it)."""
    from .plotstyle import grid_y, image_axes, note, title as title_block, top
    groups = rec.get("groups") or []
    fig, ax = plt.subplots(len(groups), 3, figsize=(4.6 * 3, 4.4 * len(groups)), squeeze=False)
    fig.subplots_adjust(left=0.04, right=0.98, top=top(fig, 0.8), bottom=0.1, wspace=0.28, hspace=0.45)
    for gi, g in enumerate(groups):
        im = imgs.get(g["key"]) or []
        a = ax[gi, 0]
        if im:
            x = np.asarray(im[0], np.float32)
            ny, nx = x.shape
            b = max(1, int(math.ceil(max(ny, nx) / 1024)))
            gy, gx = ny // b * b, nx // b * b
            ok = x[:gy, :gx] > 0
            num = np.where(ok, x[:gy, :gx], 0).reshape(gy // b, b, gx // b, b).sum((1, 3))
            den = ok.reshape(gy // b, b, gx // b, b).sum((1, 3))
            d = np.where(den > 0, num / np.maximum(den, 1), np.nan)
            fin = np.isfinite(d)
            lo, hi = np.percentile(d[fin], [1, 99]) if fin.any() else (0.0, 2.0)
            a.imshow(np.where(fin, d, lo), cmap=GRAY, vmin=lo, vmax=hi, extent=(0, nx, ny, 0), interpolation="nearest")
            image_axes(a)
        a.set_title(f"{g['key']} px: gain" + (" (segment 1)" if len(g["segments"]) > 1 else ""))
        a = ax[gi, 1]
        for si, x in enumerate(im):
            v = np.asarray(x, np.float32).ravel()
            v = v[v > 0]
            if v.size > 500_000:
                v = np.random.default_rng(0).choice(v, 500_000, replace=False)
            if v.size:
                lim = np.percentile(v, [0.05, 99.95])
                a.hist(np.clip(v, *lim), bins=150, range=tuple(lim), histtype="step", color=T.series[si % len(T.series)],
                       log=True, label=f"segment {si + 1}" if len(im) > 1 else None)
        if len(im) > 1:
            a.legend(fontsize=8, frameon=False)
        a.set(xlabel="gain (multiplies the frames)", ylabel="pixels (sample)", title="Gain values")
        grid_y(a)
        lines = []
        for s in g["segments"]:
            i = s.get("info") or {}
            lines.append(f"{'segment ' + str(s['index'] + 1) + ': ' if len(g['segments']) > 1 else ''}{s['movies']} movies, "
                         f"pattern {i.get('pattern_pct')} %, residual ~{i.get('residual_pct')} %")
        note(a, "\n".join(lines), "upper right")
        a = ax[gi, 2]
        C = g.get("chunk_corr")
        if C:
            C = np.asarray(C, float)
            a.imshow(C, cmap="viridis", vmin=min(0.0, float(np.nanmin(C))), vmax=1.0, interpolation="nearest")
            a.set(xlabel="chunk (time order)", ylabel="chunk", title="Chunks' fixed patterns: correlation")
            for c in g.get("changes") or []:
                k = c["after_chunk"] + 0.5
                a.axvline(k, color=STATUS["critical"], lw=1.2)
                a.axhline(k, color=STATUS["critical"], lw=1.2)
        else:
            a.axis("off")
            a.set_title("Too few movies for change points")
    title_block(fig, "Gain estimated from the movies", title)
    fig.savefig(path)
    plt.close(fig)
