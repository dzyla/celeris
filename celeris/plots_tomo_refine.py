# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the subtomogram refinement's per-tilt fits (plotstyle.themed): TomoCtfRefine, TomoPolish."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import plotstyle as ps
from .plotstyle import T, themed


PANELS_PER_ROW = 4      # tilt_fit_figure: panels wrap into rows of at most this many


@themed
def tilt_fit_figure(path: str, ts_set, fitted: np.ndarray, panels: list, title: str = ""):
    """Per-tilt values against the tilt angle, one panel per quantity (label, values (T,)), every series a line
    (at most three coloured, the rest grey), unfitted tilts left out; rows of at most PANELS_PER_ROW panels."""
    ts = np.asarray(ts_set.tilts["ts"])
    ang = np.asarray(ts_set.tilts["tilt_deg"], np.float64) if "tilt_deg" in ts_set.tilts else np.arange(len(ts), dtype=float)
    nc = min(len(panels), PANELS_PER_ROW)
    nr = -(-len(panels) // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.4 * nr), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=ps.top(fig, 0.75), bottom=0.16 / nr, wspace=0.3, hspace=0.45)
    for a in axs.flat[len(panels):]:
        a.set_visible(False)
    for a, (label, v) in zip(axs.flat, panels):
        for i, k in enumerate(np.unique(ts)):
            sel = (ts == k) & fitted
            if not sel.any():
                continue
            o = np.argsort(ang[sel])
            a.plot(ang[sel][o], np.asarray(v)[sel][o], "o-", ms=3, lw=1.2,
                   color=T.series[i] if i < 3 else T.ink3, label=ts_set.series[int(k)]["name"] if i < 3 else None)
        a.axhline(0 if "scale" not in label else 1, color=T.axis, lw=0.8)
        a.set(xlabel="tilt angle (°)", ylabel=label, title=label)
        ps.grid_y(a)
    axs[0][0].legend(loc="best")
    ps.title(fig, title, f"{int(fitted.sum())} of {len(fitted)} tilts fitted")
    fig.savefig(path)
    plt.close(fig)


@themed
def tomo_classes_figure(path: str, maps: list, table: list, apix: float, title: str = ""):
    """TomoClass3D: per class three central projections (z, y, x sums over the middle third) of its map, with its
    particles, share and resolution; an empty class a blank column."""
    K = len(maps)
    fig, axs = plt.subplots(3, K, figsize=(2.2 * K + 0.4, 7.2), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=ps.top(fig, 0.8), bottom=0.02, wspace=0.06, hspace=0.12)
    for k, (m, row) in enumerate(zip(maps, table)):
        for r in range(3):
            a = axs[r][k]
            ps.image_axes(a)
            if m is None:
                continue
            n = m.shape[0]
            sl = slice(n // 3, n - n // 3)
            im = (m[sl].sum(0), m[:, sl].sum(1), m[:, :, sl].sum(2))[r]
            a.imshow(ps.norm_img(im), cmap="gray", origin="lower")
        res = row.get("resolution_a")
        axs[0][k].set_title(f"class {row['cls']}\n{row['particles']:,} ({row['share']:.0%})"
                            + (f" · {res:.1f} Å" if res else ""), fontsize=9)
    for r, lab in enumerate(("along z", "along y", "along x")):
        axs[r][0].set_ylabel(lab)
    ps.title(fig, title, f"{K} classes at fixed poses; projections of each class's map ({apix:.2f} Å pixels)")
    fig.savefig(path)
    plt.close(fig)


@themed
def helical_hypotheses_figure(path: str, rows: list, title: str = ""):
    """TomoReconstructParticle's helical hypotheses at fixed poses, against |twist| (one row of panels per hand, one
    line per rise): each half map's symmetry score (from that half's unsymmetrised map; solid half 1, dashed half 2)
    and the cross-validated FSC (each half with the screw imposed against the other half unsymmetrised; mean over the
    band, helical mask). Rises with one hypothesis only (a groove control at twist 0, a single guess) and C1 are
    horizontal reference lines in the FSC panels."""
    hy = [r for r in rows if r.get("rise_a")]
    c1 = next((r for r in rows if not r.get("rise_a")), None)
    rises = sorted({round(r["rise_a"], 5) for r in hy})
    multi = [rr for rr in rises if sum(round(r["rise_a"], 5) == rr for r in hy) > 1]
    single = [r for r in hy if round(r["rise_a"], 5) not in multi]
    hands = [h for h in (1, -1) if any(round(r["rise_a"], 5) in multi and (r["twist_deg"] >= 0) == (h > 0)
                                       for r in hy)] or [1]
    fig, axs = plt.subplots(len(hands), 2, figsize=(10.4, 3.4 * len(hands) + 0.4), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=ps.top(fig, 0.75), bottom=0.15 / len(hands), wspace=0.25,
                        hspace=0.45)
    for j, hand in enumerate(hands):
        a0, a1 = axs[j]
        for i, rr in enumerate(multi):
            sel = [r for r in hy if round(r["rise_a"], 5) == rr and (r["twist_deg"] >= 0) == (hand > 0)]
            if not sel:
                continue
            x = np.abs(np.array([r["twist_deg"] for r in sel], np.float64))
            o = np.argsort(x)
            c = T.series[i % len(T.series)]
            lab = f"rise {rr:g} Å" if len(multi) > 1 else None
            a0.plot(x[o], np.array([r["score_half1"] for r in sel])[o], "o-", ms=3, lw=1.2, color=c, label=lab)
            a0.plot(x[o], np.array([r["score_half2"] for r in sel])[o], "o--", ms=3, lw=1.0, color=c, alpha=0.7)
            a1.plot(x[o], np.array([r["fsc_cv_band"] for r in sel])[o], "o-", ms=3, lw=1.2, color=c, label=lab)
        for k, r in enumerate(single):
            a1.axhline(r["fsc_cv_band"], color=T.series[(len(multi) + k) % len(T.series)], lw=1.0, ls="--",
                       label=f"rise {r['rise_a']:g} Å, twist {r['twist_deg']:g}°")
        if c1 is not None:
            a1.axhline(c1["fsc_cv_band"], color=T.ink3, lw=1.0, ls=":", label="C1 (no helical symmetry)")
        hn = "twist > 0 (right-handed)" if hand > 0 else "twist < 0 (left-handed)"
        a0.set(xlabel="|twist| (°)", ylabel="symmetry score", title=f"score per half · {hn}")
        a1.set(xlabel="|twist| (°)", ylabel="mean FSC", title=f"cross-validated FSC · {hn}")
        for a in (a0, a1):
            ps.grid_y(a)
        if j == 0 and (len(multi) > 1 or c1 is not None or single):
            a1.legend(loc="best", fontsize=7)
    ps.title(fig, title, "at fixed poses: a flat score or FSC over the range means the data do not choose")
    fig.savefig(path)
    plt.close(fig)


@themed
def particle_scale_figure(path: str, scale: np.ndarray, fit: np.ndarray, defocus_a: np.ndarray,
                          weight: np.ndarray | None = None, title: str = ""):
    """TomoRefine3D particle_scale: the per-particle amplitude scales - their histogram, scale against the fit
    (normalised correlation at the best pose) and against the particle's mean defocus over its tilts; with
    particle_weight, the weights coloured in the fit panel (light = low weight)."""
    a = np.asarray(scale, np.float64)
    f = np.asarray(fit, np.float64)
    d = np.asarray(defocus_a, np.float64) / 1e4
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=ps.top(fig, 0.75), bottom=0.16, wspace=0.3)
    a0, a1, a2 = axs
    a0.hist(a, bins=min(60, max(10, len(a) // 20)), color=T.series[0])
    a0.axvline(1.0, color=T.axis, lw=0.8)
    a0.set(xlabel="particle scale", ylabel="particles", title="Scales")
    ps.grid_y(a0)
    if weight is None:
        a1.scatter(f, a, s=4, color=T.series[0], alpha=0.5, lw=0)
    else:
        w = np.asarray(weight, np.float64)
        lo = w < 0.5
        a1.scatter(f[~lo], a[~lo], s=4, color=T.series[0], alpha=0.5, lw=0, label="weight ≥ 0.5")
        a1.scatter(f[lo], a[lo], s=4, color=T.series[1], alpha=0.5, lw=0, label="weight < 0.5")
        a1.legend(loc="best")
    a1.axhline(1.0, color=T.axis, lw=0.8)
    a1.set(xlabel="fit (normalised correlation)", ylabel="particle scale", title="Scale against fit")
    ps.grid_y(a1)
    a2.scatter(d, a, s=4, color=T.series[0], alpha=0.5, lw=0)
    a2.axhline(1.0, color=T.axis, lw=0.8)
    a2.set(xlabel="mean defocus (µm)", ylabel="particle scale", title="Scale against defocus")
    ps.grid_y(a2)
    q = np.percentile(a, [5, 50, 95]) if len(a) else np.ones(3)
    ps.title(fig, title, f"{len(a):,} particles; median {q[1]:.2f}, 5 - 95 % {q[0]:.2f} - {q[2]:.2f}")
    fig.savefig(path)
    plt.close(fig)
