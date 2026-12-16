# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the 3D jobs (ab initio, Refine3D, HeteroRefine, Sharpen, local resolution), in the common style of
plotstyle.py (dark and light variants of every figure). Numbers behind each figure are written next to it by
diagnostics.py (FSC as JSON / STAR / EMDB XML, angular distribution as JSON).
"""
from __future__ import annotations

from collections.abc import Iterable
import math
import os
import textwrap

import numpy as np

from .plotstyle import GRAY, STATUS, T, cat, label_on, grid_y, split_colours, image_axes, norm_img, note, plt, res_axis, themed, title, top, \
    warnings_text
from . import angdist
from .maputil import fsc_crossing, resolution_from_fsc


def _fsc_axes(ax, curves, box_a, nyq, styles=None, thr=0.143):
    """FSC curves on one axes: x in 1/A labelled in A, the reference lines, ticks and axis names of web/charts.json
    (the page's live FSC card draws the same), crossing markers, legend with the crossings. styles: (colour, line style
    [, resolution in the legend[, width]]) per curve."""
    from .plotstyle import DASHES, chart, chart_colour
    spec = chart("fsc")
    for ln in spec["lines"]:
        ax.axhline(thr if ln["y"] == 0.143 else ln["y"], color=chart_colour(ln["colour"]), lw=1 if ln["dash"] != "solid" else 0.8,
                   ls=(0, (4, 3)) if ln["dash"] == "dash" else DASHES[ln["dash"]], zorder=1)
    ax.axhline(0, color=T.axis, lw=1, zorder=1)
    for i, (lab, f) in enumerate(curves):
        f = np.asarray(f, float)
        x = np.arange(len(f)) / box_a
        st = styles[i] if styles else (T.series[i % len(T.series)], "-")
        c, ls = st[:2]
        if c in ("ink", "ink2", "ink3", "grid") or c[:1] == "s" and c[1:].isdigit():
            c = chart_colour(c)        # a web/charts.json token: resolved in the theme being drawn (light and dark)
        shown = st[2] if len(st) > 2 else ls == "-"     # (colour, line style[, resolution in the legend])
        k = fsc_crossing(f, thr)
        xr = k / box_a
        inside = 0 < xr < nyq
        crosses = next((i for i in range(1, len(f)) if f[i] < thr), None)
        # as reported (maputil.resolution_from_fsc, its FSC_RULE)
        lab_r = "" if not shown else (f"   {resolution_from_fsc(f, box_a, thr):.2f} Å" if inside and crosses
                                      else "   ≤ Nyquist")
        ax.plot(x[1:], f[1:], color=c, lw=st[3] if len(st) > 3 else 2 if ls == "-" else 1.6, ls=ls, zorder=3, label=lab + lab_r)
        if inside and shown:
            ax.plot([xr], [thr], "o", ms=7, color=c, mec=T.surface, mew=2, zorder=4)
    res_axis(ax, nyquist=nyq)
    ax.set_ylim(-0.08, 1.04)
    ax.set_yticks(spec["yticks"], spec["yticklabels"])
    ax.set_ylabel(spec["ylabel"])
    leg = ax.legend(loc="lower left", title=f"FSC {thr:g} at", title_fontsize=8.5, alignment="left",
                    facecolor=T.surface, framealpha=0.9, frameon=True, edgecolor="none")
    leg.get_title().set_color(T.ink3)


@themed
def fsc_figure(path: str, curves: list[tuple[str, np.ndarray]], box_a: float, apix: float, title_: str,
               heading: str = "Half-map FSC", styles=None, warnings=()):
    """curves: (label, FSC per shell of a box_a box) - 3 solid series are drawn (+ dotted helpers via styles); further
    solid curves (e.g. 3D classes 4.., largest first) are listed with their resolution in a note, not dropped."""
    extra = []
    if styles is None and len(curves) > 3:
        curves, extra = list(curves[:3]), list(curves[3:])
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    fig.subplots_adjust(left=0.12, right=0.97, top=top(fig, 0.75), bottom=0.14 + 0.05 * len(warnings))
    _fsc_axes(ax, curves, box_a, 1 / (2 * apix), styles)
    if extra:
        def res(f):
            first = next((i for i in range(1, len(f)) if f[i] < 0.143), None)
            return f"{resolution_from_fsc(f, box_a):.2f} Å" if first and first < len(f) - 1 else "≤ Nyquist"
        note(ax, "not drawn:\n" + "\n".join(f"{lab}   {res(np.asarray(f, float))}" for lab, f in extra))
    title(fig, heading, title_)
    warnings_text(fig, list(warnings))
    fig.savefig(path)
    plt.close(fig)


def _sky(rot_deg, tilt_deg, nlon=72, nlat=36):
    """Counts per equal-solid-angle bin (angdist.histogram) with the edges as the Mollweide axes take them: longitude
    (rad) and sin(latitude) = cos(tilt)."""
    H, le, ze = angdist.histogram(rot_deg, tilt_deg, nlon, nlat)
    return H, np.deg2rad(le), ze


REL_STOPS = angdist.REL_STOPS    # colour range of the relative maps: 2^-3 .. 2^3 = 1/8x .. 8x the uniform count


def _relative(H):
    """log2(particles per bin / the count a uniform distribution puts in every bin), clipped to +-REL_STOPS; empty
    bins NaN (drawn hatched by angdist.sky_axes: no views is not the same as few)."""
    return angdist.values(H, "log", "uniform")


def _sky_axes(fig, rect, H, le=None, se=None, label=None, ticks=True):
    """Equal-area sky map of viewing directions coloured by the count relative to uniform sampling (angdist.sky_axes:
    the one drawing of every job's angular distribution; T.views_cmap: ice cyan below uniform, grey at it, amber
    above, lighter for more in the dark theme and darker in the light one; bins without a view hatched). Not a blue /
    red diverging map with empty bins at its blue end: there a symmetric particle's empty asymmetric-unit copies paint
    half the sky the loudest colour of the figure. label: the counts are kept for the figure's plot.json, from which
    the page draws the map again in the colour map, scale and bin size the user chooses."""
    return angdist.sky_axes(fig, rect, H, label=label, ticks=ticks)


def _rel_colorbar(fig, m, rect, label="particles per bin, × uniform"):
    """The colour bar of the relative maps (1/8x .. 8x) with a hatched "none" swatch below it."""
    return angdist.colorbar(fig, m, rect, angdist.scale_of([], "log", "uniform"), label=label)


def _busiest(H, le=None, se=None):
    """(rot, tilt, x uniform) of the busiest bin."""
    return angdist.busiest(H)


def _keep_views(fig, sym="", whole=True):
    """The figure's maps as data for its plot.json (figjson "angdist"): the symmetry they were made with and whether
    the figure is nothing but angular distributions (the page then draws its own in place of the figure)."""
    fig._celeris_angdist_meta = dict(sym=str(sym or ""), whole=bool(whole))


@themed
def views_figure(path: str, rot_deg: np.ndarray, tilt_deg: np.ndarray, title_: str, stats: dict | None = None,
                 counts: dict | None = None, limit_tilt=0.0, sym: str = ""):
    """Angular distribution: viewing directions on an equal-area (Mollweide) map, longitude = rot, latitude =
    90 - tilt, each equal-area bin coloured by its count relative to a uniform distribution (cyan = fewer views,
    grey = uniform, amber = more; empty bins hatched; angdist.py: the bins, the density and the drawing shared by every
    job), with the particles per latitude band beside it (top /
    side view preference at a glance). stats (diagnostics.angular_stats) go in the subtitle. counts: a views.json's
    histogram (counts, rot_edges_deg, cos_tilt_edges: diagnostics.angular_histogram, the same bins) instead of the
    angles - an older job's figure drawn again (refreshdiag.py); rot_deg / tilt_deg are then ignored. limit_tilt: the
    refinement searched only that band of views - Refine3D limit_tilt_deg as a number, or refine_particles'
    last_search_limits record (its own edges tilt_min_deg / tilt_max_deg, the poses it moved): its edges dashed on the
    map and the latitude bars and named in the subtitle - outside them only a symmetry copy of an allowed view can
    lie. sym: the point group of the poses - the figure says that each particle is drawn at the one equivalent view it
    has."""
    lim = _limit_edges(limit_tilt)
    if counts is not None:
        H = np.asarray(counts["counts"], float)
        le = np.deg2rad(np.asarray(counts["rot_edges_deg"], float))
        se = np.asarray(counts["cos_tilt_edges"], float)                 # cos(tilt) = sin(latitude)
    else:
        H, le, se = _sky(rot_deg, tilt_deg)
    n_part = int(H.sum())
    fig = plt.figure(figsize=(7.4, 4.3))
    ax, m = _sky_axes(fig, [0.06, 0.07, 0.68, 0.72], H, le, se, label=title_)
    _keep_views(fig, sym)
    band = H.sum(0) / max(H.sum() / H.shape[1], 1e-9)          # per latitude band, x uniform (bands are equal area)
    lat = np.rad2deg(np.arcsin(0.5 * (se[1:] + se[:-1])))
    bx = fig.add_axes([0.765, 0.17, 0.09, 0.52])
    bx.barh(lat, band, height=np.diff(np.rad2deg(np.arcsin(se))) * 0.9, color=T.series[0], lw=0)
    bx.plot([1, 1], [-90, 90], color=T.ink3, lw=0.8, ls="--")       # (plot, not axvline: figjson keeps data coordinates)
    if lim:                                                         # the band searched: latitude 90 - tilt
        lon_ = np.linspace(-np.pi, np.pi, 181)
        for t_ in (lim[1], lim[2]):
            if 0 < t_ < 180:
                bx.plot([0, max(2.0, float(band.max()) * 1.1)], [90 - t_, 90 - t_], color=T.ink2, lw=0.9, ls="--")
                ax.plot(lon_, np.full_like(lon_, np.deg2rad(90 - t_)), color=T.ink, lw=1.1, ls="--")
    bx.set_ylim(-90, 90)
    bx.set_yticks([-90, -45, 0, 45, 90])
    bx.set_yticklabels(["top", "", "side", "", "top"], fontsize=7.5, color=T.ink3)
    bx.set_xlim(0, max(2.0, float(band.max()) * 1.1))
    bx.tick_params(axis="x", labelsize=7, colors=T.ink3)
    bx.set_xlabel("× uniform", fontsize=7.5, color=T.ink2)
    for sp in bx.spines.values():
        sp.set_color(T.axis)
    bx.set_facecolor(T.surface)
    _rel_colorbar(fig, m, [0.905, 0.2, 0.016, 0.48], label="per equal-area bin, × uniform (whole sphere)")
    s = stats or {}
    sub = [title_, f"{n_part:,} particles"]
    if "scf" in s:
        sub.append(f"SCF {s['scf']:.2f}")
    if "occupied" in s:
        sub.append(f"{s['occupied'] * 100:.0f}% occupied")
    if "top10_share" in s:
        sub.append(f"busiest 10% hold {s['top10_share'] * 100:.0f}%")
    if lim:
        sub.insert(1, f"searched tilt {lim[1]:g}-{lim[2]:g}°" if lim[0] == "side" else
                   f"searched tilt <{lim[1]:g}° / >{lim[2]:g}°")
    sym_txt = angdist.sym_note(sym, short=True) if not (lim and isinstance(limit_tilt, dict)) else ""
    if sym_txt and s.get("warnings"):                 # (the bottom line is the warnings')
        sub.append(f"{sym}: poses as given")
    title(fig, "Angular distribution", " · ".join(sub))
    r0, t0, x0 = _busiest(H, le, se)
    fig.text(0.06, 0.035, f"cyan: fewer views than uniform, amber: more, hatched: none · busiest direction rot {r0:.0f}°, "
             f"tilt {t0:.0f}° ({x0:.1f}× uniform)", fontsize=8, color=T.ink3)
    if sym_txt and not s.get("warnings"):
        fig.text(0.06, 0.008, sym_txt, fontsize=8, color=T.ink3)
    if lim and isinstance(limit_tilt, dict):
        mv, sym = limit_tilt.get("snapped"), limit_tilt.get("sym", "C1")
        fig.text(0.06, 0.008, "view limit (dashed)" + (f" · {mv:,} starting poses outside moved in" if mv is not None
                                                        else "") + (f"; {limit_tilt.get('searched_again_took', 0):,} of "
                                                                    f"{limit_tilt['searched_again']:,} took a pose a "
                                                                    "search inside it found"
                                                                    if limit_tilt.get("searched_again") else "")
                 + (f" · {sym}: any symmetry copy inside counts" if sym != "C1" else ""), fontsize=8, color=T.ink2)
    warnings_text(fig, s.get("warnings", []))
    fig.savefig(path)
    plt.close(fig)


def _limit_edges(limit):
    """(mode, lo, hi) of a view limit given as limit_tilt_deg or as a last_search_limits record; None: none."""
    if isinstance(limit, dict):
        if "tilt_min_deg" in limit:
            return limit.get("mode", "side"), float(limit["tilt_min_deg"]), float(limit["tilt_max_deg"])
        limit = limit.get("limit_tilt_deg") or 0.0
    x = float(limit or 0.0)
    if not x:
        return None
    a = abs(x)
    return ("side" if x > 0 else "top"), a, 180.0 - a


@themed
def views_grid_figure(path: str, groups: list[tuple[str, np.ndarray, np.ndarray, dict]], title_: str,
                      heading: str = "Angular distribution per class", sym: str = ""):
    """Angular distribution per class: (label, rot, tilt, stats[, weights]) per panel, each relative to its own uniform
    count (angdist.py's bins and drawing; the counts go to the figure's plot.json). weights: each particle's
    probability of the panel's class - it counts that much, not 1 (a 51 % particle is not a 99 % one)."""
    n = len(groups)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    pw, ph = 4.0, 2.45
    W = cols * pw + 1.5                                       # (+1 in: the colour bar at the right)
    groups = [tuple(g) + (None,) * (5 - len(g)) for g in groups]
    weighted = any(g[4] is not None for g in groups)
    foot = " · ".join(x for x in ("" if angdist.sym_note(sym) else "uniform = the same number in every bin of the whole sphere",
                                  "each particle counted by its probability of the class" if weighted else "",
                                  angdist.sym_note(sym, short=True)) if x)
    foot = textwrap.wrap(foot, max(40, int(W * 72 / (8 * 0.56)) - 8))
    fig = plt.figure(figsize=(W, rows * ph + 0.85 + 0.17 * len(foot) + 0.06))
    hs = [(lambda h: (h[0], np.deg2rad(h[1]), h[2]))(angdist.histogram(r, t, weights=w)) for _, r, t, _, w in groups]
    H0 = fig.get_figheight()
    m = None
    for i, ((lab, r, t, st, _w), (H, le, se)) in enumerate(zip(groups, hs)):
        rr, c = divmod(i, cols)
        x0 = (0.35 + c * pw) / W
        y0 = 1 - (0.8 + (rr + 1) * ph) / H0
        _, m = _sky_axes(fig, [x0, y0 + 0.28 / H0, (pw - 0.35) / W, (ph - 0.5) / H0], H, le, se, label=lab, ticks=False)
        txt = f"{lab} · {angdist.count_text(H.sum())}" + (f" · SCF {st['scf']:.2f}" if st and "scf" in st else "")
        fig.text(x0, y0 + 0.08 / H0, txt, fontsize=8.5, color=T.ink2)
    if m is not None:
        hb = min(0.5, 1.6 / H0)
        _rel_colorbar(fig, m, [1 - 0.95 / W, 1 - (0.8 + 0.25) / H0 - hb, 0.13 / W, hb], label="× uniform")
    for k, line in enumerate(foot):
        fig.text(0.35 / W, (0.06 + 0.17 * (len(foot) - 1 - k)) / H0, line, fontsize=8, color=T.ink3, va="bottom")
    _keep_views(fig, sym)
    title(fig, heading, f"{title_} · particles per equal-area bin vs uniform: cyan fewer, amber more, hatched none")
    fig.savefig(path)
    plt.close(fig)


@themed
def bins_figure(path: str, before: np.ndarray, after: np.ndarray, cap: int, title_: str, n_before: int, n_after: int,
                copies: int = 2):
    """Particles per viewing-direction bin before and after a rebalancing (rebalance.py), bins sorted by the count
    before (the busiest on the left), the cap as a line. A particle counts in the bin of each of its `copies` equivalent
    directions (opposite and symmetry-related), so the bins add up to copies x particles: the legend gives the
    particles, n_before and n_after."""
    o = np.argsort(-np.asarray(before), kind="stable")
    occ = np.asarray(before)[o] > 0
    b, a = np.asarray(before)[o][occ], np.asarray(after)[o][occ]
    fig = plt.figure(figsize=(7.4, 3.6))
    ax = fig.add_axes([0.1, 0.15, 0.86, top(fig, 0.8) - 0.17])
    x = np.arange(len(b))
    ax.fill_between(x, b, step="mid", color=T.series[0], alpha=0.35, lw=0, label=f"before ({n_before:,} particles)")
    ax.step(x, a, where="mid", color=T.series[1], lw=1.4, label=f"after ({n_after:,} particles)")
    ax.axhline(cap, color=T.ink3, lw=1, ls="--")
    ax.text(len(b) - 1, cap, f" cap {cap}", color=T.ink2, fontsize=8, va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_xlim(-0.5, max(len(b) - 0.5, 0.5))
    ax.set_xlabel(f"view bins with particles, busiest first (each particle counts in its {copies} equivalent directions)", color=T.ink2)
    ax.set_ylabel("particles per bin", color=T.ink2)
    grid_y(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(fig, "Particles per view bin", title_)
    fig.savefig(path)
    plt.close(fig)


@themed
def reprojections_figure(path: str, classes: np.ndarray, reproj: np.ndarray, pops: np.ndarray, labels: list,
                         title_: str, particle_views: bool = False):
    """Each class average next to the map's projection at the orientation assigned to it, sorted by size."""
    b = classes.shape[-1]
    r = np.arange(b) - b // 2
    circ = (r[:, None] ** 2 + r[None, :] ** 2) < (0.45 * b) ** 2
    cc = []
    for c, p in zip(classes, reproj):
        x, y = c[circ] - c[circ].mean(), p[circ] - p[circ].mean()
        cc.append(float((x * y).sum() / max(np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()), 1e-12)))
    order = np.argsort(-pops)
    n = len(order)
    cols = min(6, n)
    rows = int(math.ceil(n / cols))
    cw, ch = 2.15, 1.32
    W, H = cols * cw + 0.2, rows * ch + 0.75
    fig = plt.figure(figsize=(W, H))
    y_top = 1 - 0.65 / H
    for j, k in enumerate(order):
        rr, c = divmod(j, cols)
        x0 = (0.1 + c * cw) / W
        y0 = y_top - (rr + 1) * ch / H
        w, h = (cw * 0.47) / W, (ch * 0.8) / H
        for q, im in enumerate((classes[k], reproj[k])):
            ax = fig.add_axes([x0 + q * (w + 0.004), y0 + 0.17 * ch / H, w, h])
            ax.imshow(norm_img(im), cmap=GRAY)
            ax.set_axis_off()
        ccol = T.ink if cc[k] >= 0.7 else (T.ink2 if cc[k] >= 0.4 else STATUS["serious"])
        fig.text(x0, y0 + 0.02 * ch / H, f"{labels[k]} · {int(pops[k]):,}", fontsize=7.5, color=T.ink2)
        fig.text(x0 + 2 * w, y0 + 0.02 * ch / H, f"cc {cc[k]:.2f}" + (" ⚠" if cc[k] < 0.4 else ""), fontsize=7.5,
                 color=ccol, ha="right", fontweight="bold")
    title(fig, "Particle averages by view vs map reprojections" if particle_views else
          "Class averages vs map reprojections",
          f"{title_} · left: " + ("rough average of the particles in one viewing direction" if particle_views else
                                  "2D class average") + " · right: projection of the 3D map at "
          + ("that direction" if particle_views else "the class's orientation") + f" · median cc {np.median(cc):.2f}")
    fig.savefig(path)
    plt.close(fig)
    return cc


# Map views of a refinement come in two files (map_views_pair / class_summary_pair): map_views.png = the map before
# the solvent mask (map_nomask: in a refinement the map x the particle sphere, a helix's x its cylinder) with the
# mask's outline - the 0.5 contour of the mask's section on a section, of its maximum projection (the mask's projected
# extent) on a projection - and, dashed and fainter, the edge of the window the map was cut to (where it is exactly
# 0: the particle sphere / cylinder); map_views_masked.png = the map x the mask, same panels and mask outline. Without
# a mask only map_views.png is written, with the window (else the sphere of sphere_px) outlined and a title that says
# so; a soft sphere given as the mask counts as a mask (both files: the second is the sphere-masked map) and the
# title names it a sphere. When the caller has no map before masking (known=False; also a map_nomask.mrc read from
# disk that lies exactly in the mask - masked_already, an older refinement's - jobs._unmasked_views and
# refreshdiag test that, never a map the caller passed), only the first figure is written: the map as written, with the mask's outline and a title that says so (no figure masked twice).
# Projections and outlines are summed slab by slab (_project), so a float16 mask or map is never copied whole to
# float32. The dashboard switches between the two files (dash.js mvSwitch,
# localStorage celeris-mapviews-masked).
MASKED_SUFFIX = "_masked"
_PANELS6 = (("p", 0), ("p", 1), ("p", 2), ("s", 0), ("s", 1), ("s", 2))
_PANELS4 = (("p", 0), ("p", 1), ("s", 0), ("s", 1))
_PANEL_NAMES = {"p": "projection", "s": "section"}
_AXIS = "zyx"
_SLAB = 16
WINDOW_SHARE = 0.98       # a map non-zero on less of its box than this was cut to a window (sphere / cylinder)


def masked_path(path: str) -> str:
    """map_views.png -> map_views_masked.png (job.out names keep their jNNN_ prefix)."""
    root, ext = os.path.splitext(path)
    return root + MASKED_SUFFIX + ext


def _projections(v: np.ndarray, axes: Iterable[int], mk: np.ndarray | None = None, op: str = 'sum') -> dict:
    """Reduce every requested axis while the same converted and masked slab is hot.
    Keep the original slab boundaries and FP32 sum order along each axis.
    """
    axes = tuple(dict.fromkeys(axes))
    if not axes:
        return {}
    out = {ax: np.empty(v.shape[:ax] + v.shape[ax + 1:], np.float32) for ax in axes if ax != 0}

    def reduce_slab(z0: int) -> np.ndarray | None:
        partial = None
        slab = slice(z0, z0 + _SLAB)
        c = np.asarray(v[slab])
        c = c != 0 if op == "any" else c.astype(np.float32, copy=False)
        if mk is not None:
            c = c * np.asarray(mk[slab], np.float32)
        for ax in axes:
            r = c.sum(ax) if op == "sum" else c.max(ax)
            if ax:
                out[ax][slab] = r
            else:
                partial = r.astype(np.float32, copy=False)
        return partial

    # The other two axes write disjoint rows. Combine axis zero in the
    # same slab order as the serial reduction, even if workers finish early.
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    workers = 1
    if isinstance(v, np.ndarray) and v.size >= 128**3 and (mk is None or isinstance(mk, np.ndarray)):
        import torch
        # Limit extra per-worker slabs for large masks and float16 conversion.
        buffers = 1 + int(v.dtype != np.float32) + int(mk is not None and mk.dtype != np.float32)
        slab_bytes = buffers * _SLAB * v.shape[1] * v.shape[2] * 4
        workers = min(4, torch.get_num_threads(), max(1, (64 << 20) // slab_bytes))
    starts = range(0, v.shape[0], _SLAB)
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for i in range(0, len(starts), workers):
            batch = starts[i:i + workers]
            for r in (pool.map if pool else map)(reduce_slab, batch):
                if r is None:
                    continue
                if 0 not in out:
                    out[0] = r
                elif op == "sum":
                    out[0] += r
                else:
                    np.maximum(out[0], r, out=out[0])
    return out


def _project(v, ax: int, mk=None, op: str = "sum") -> np.ndarray:
    if ax < 0:
        ax += v.ndim
    return _projections(v, (ax,), mk, op)[ax]


def _section(v, ax: int) -> np.ndarray:
    return np.asarray(np.take(v, v.shape[ax] // 2, axis=ax), np.float32)


def _disc(n: int, radius_px: float) -> np.ndarray:
    """A sphere's projection / central section about the centre (n // 2): a disc, float32 (an outline's array)."""
    r = np.arange(n, dtype=np.float32) - n // 2
    return ((r[:, None] ** 2 + r[None, :] ** 2) <= float(radius_px) ** 2).astype(np.float32)


def sphere_volume(b: int, radius_px: float) -> np.ndarray:
    """A hard sphere of radius_px voxels about the box centre (b // 2), float32."""
    r = np.arange(b, dtype=np.float32) - b // 2
    return ((r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
            <= float(radius_px) ** 2).astype(np.float32)


def _sub(a, n: int = 64):
    """a binned by striding to <= n voxels across (a view), and the step."""
    s = max(1, a.shape[0] // n)
    return a[::s, ::s, ::s], s


def _radial(m: np.ndarray, s: int, full: tuple, tol: float) -> bool:
    """Whether m (a strided copy, step s, of a volume of shape full) depends on the radius about full // 2 alone:
    98 % of its voxels within tol (of its maximum) of the mean at their radius (bins of 1/8 voxel of the full box; a
    hard edge mixes 0 and 1 in its bin)."""
    if not np.isfinite(m).all() or m.max() <= 0:
        return False
    c = [n // 2 for n in full]
    zz, yy, xx = (s * a for a in np.indices(m.shape, dtype=np.float32))
    ri = np.rint(8 * np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)).astype(np.int64).ravel()
    prof = np.bincount(ri, m.ravel()) / np.maximum(np.bincount(ri), 1)
    return float(np.quantile(np.abs(m.ravel() - prof[ri]), 0.98)) <= tol * float(m.max())


def is_sphere(mask, tol: float = 0.05) -> bool:
    """Whether a mask is a (soft) sphere about the box centre (on a strided copy <= 64 voxels across: a 512 box costs
    no more than a 64 one, a float16 mask is not copied whole)."""
    if np.ndim(mask) != 3:
        return False
    sub, s = _sub(mask)
    return _radial(np.asarray(sub, np.float32), s, np.shape(mask), tol)


def _support(a) -> np.ndarray:
    """Where a (a strided copy or a section) is non-zero, holes filled: a few exact zeros inside the density change
    neither the window's kind nor its outline."""
    from scipy import ndimage
    return ndimage.binary_fill_holes(np.asarray(a) != 0)


def masked_already(v, mask, tol: float = 0.01) -> bool:
    """Whether a "map before masking" is in fact the map x this mask: its non-zero region (holes filled) and the
    mask's (mask != 0) agree within tol of their union, on strided copies. Older Refine3D / HeteroRefine / InitialModel
    jobs wrote map_nomask.mrc so; a map in a window of its own (the particle sphere)
    differs from its solvent mask's region."""
    if mask is None or np.ndim(v) != 3 or np.shape(v) != np.shape(mask):
        return False
    sv, _ = _sub(v)
    sm, _ = _sub(mask)
    on, mk = _support(sv), np.asarray(sm) != 0
    if not on.any() or on.mean() >= WINDOW_SHARE:
        return False
    return float((on ^ mk).sum()) <= tol * float((on | mk).sum())


def window_kind(v) -> str | None:
    """The window a map was cut to (where it is exactly 0 outside): "sphere" (the particle sphere), "cylinder" (a
    helix's, along z), "window" (another shape), or None (non-zero over >= WINDOW_SHARE of the box: not cut)."""
    if np.ndim(v) != 3:
        return None
    sub, s = _sub(v)
    on = _support(sub)
    if not on.any() or on.mean() >= WINDOW_SHARE:
        return None
    if _radial(on.astype(np.float32), s, np.shape(v), 0.05):
        return "sphere"
    if (on == on[on.shape[0] // 2][None]).mean() > 0.995:
        return "cylinder"
    return "window"


def view_images(v, mask=None, masked: bool = False, panels=_PANELS6, sphere_px: float | None = None) -> list:
    """The panels of a map-views figure: per panel (image, outline) - image = the projection (sum along the axis) or
    central section of v (v x mask when masked); outline = the mask's maximum projection along that axis or its
    central section (contoured at 0.5), the sphere of sphere_px voxels without a mask, else None."""
    b = v.shape[0]
    mk = mask
    panels = tuple(panels)
    axes = [ax for kind, ax in panels if kind == "p"]
    images = _projections(v, axes, mk if masked else None)
    outlines = _projections(mk, axes, op="max") if mk is not None else {}
    out = []
    for kind, ax in panels:
        if kind == "p":
            im = images[ax]
            o = outlines.get(ax)
        else:
            im = _section(v, ax)
            o = _section(mk, ax) if mk is not None else None
            if masked and o is not None:
                im = im * o
        if o is None and sphere_px:
            o = _disc(b, sphere_px)
        out.append((im, o))
    return out


def window_images(v, panels=_PANELS6) -> list | None:
    """The window outline of each panel (where v is non-zero: its projected extent / its section), None when v was
    not cut to a window (window_kind)."""
    if window_kind(v) is None:
        return None
    panels = tuple(panels)
    extents = _projections(v, (ax for kind, ax in panels if kind == "p"), op="any")
    return [_support(extents[ax]).astype(np.float32) if kind == "p" else
            _support(_section(v, ax)).astype(np.float32) for kind, ax in panels]


def _outline(ax, o, faint: bool = False):
    if o is not None and float(o.max()) > 0.5 > float(o.min()):        # (no level inside: nothing to draw)
        if faint:
            ax.contour(o, levels=[0.5], colors=T.ink3, linewidths=0.7, linestyles="dashed")
        else:
            ax.contour(o, levels=[0.5], colors=T.series[2], linewidths=0.8)


_WINDOW_WORDS = {"sphere": "inside the particle sphere", "cylinder": "inside the helical cylinder",
                 "window": "inside the window it was cut to"}


def _mask_note(masks, sphere_px, win: str | None = None) -> str:
    """The subtitle's words for the outlines: the mask, a sphere given as the mask, or the particle sphere (no mask);
    win (window_kind of the maps): the dashed edge of their window."""
    given = [m for m in (masks or []) if m is not None]
    w = {"sphere": "dashed: the particle sphere", "cylinder": "dashed: the helical cylinder",
         "window": "dashed: the map's window"}.get(win)
    if not given:
        if w:
            return "no solvent mask; " + w
        return "no mask: the circle is the particle sphere" if sphere_px else "no mask"
    t = ("outline: the mask, a soft sphere (no solvent mask)" if all(is_sphere(m) for m in given) else
         "outline: the mask (on projections its projected extent)")
    return t + (f"; {w}" if w else "")


def _plain_heading(base: str, win: str | None, known: bool, has_mask: bool) -> str:
    if not known:
        return f"{base} as written ({'masked; ' if has_mask else ''}the map before masking was not kept)"
    return f"{base} before the solvent mask" + (f" ({_WINDOW_WORDS[win]})" if win else "") if has_mask else \
        f"{base}, no solvent mask" + (f" ({_WINDOW_WORDS[win]})" if win else "")


@themed
def map_views_figure(path: str, maps: list, labels: list, title_: str, masks: list | None = None,
                     masked: bool = False, sphere_px: float | None = None, heading: str = "Map",
                     windows: bool = False):
    """Per map: projections along z, y, x and central sections, with the mask's outline when given (its maximum
    projection's 0.5 contour on the projections, its section's on the sections; the sphere of sphere_px voxels
    without one); masked: each map x its mask; windows: also the dashed edge of the window each map was cut to."""
    n = len(maps)
    H = 1.95 * n + 0.85
    fig, axs = plt.subplots(n, 6, figsize=(10.5, H), squeeze=False)
    fig.subplots_adjust(left=0.03 if n > 1 else 0.01, right=0.99, top=1 - 0.85 / H, bottom=0.02, wspace=0.04,
                        hspace=0.18)
    for i, (v, lab) in enumerate(zip(maps, labels)):
        mk = masks[i] if masks is not None else None
        wins = window_images(v, _PANELS6) if windows else None
        for j, (im, o) in enumerate(view_images(v, mk, masked, _PANELS6, None if wins else sphere_px)):
            ax = axs[i, j]
            ax.imshow(norm_img(im), cmap=GRAY)
            _outline(ax, o, faint=mk is None)
            if wins is not None:
                _outline(ax, wins[j], faint=True)
            image_axes(ax)
            kind, a_ = _PANELS6[j]
            ax.set_title(f"{_PANEL_NAMES[kind]} {_AXIS[a_]}" if i == 0 else "", fontsize=8, color=T.ink3,
                         fontweight="normal", loc="center")
            if j == 0 and n > 1:
                ax.set_ylabel(lab, color=T.ink2, fontsize=9)
    title(fig, heading, title_)
    fig.savefig(path)
    plt.close(fig)


def map_views_pair(path: str, maps: list, labels: list, title_: str, masks: list | None = None,
                   sphere_px: float | None = None, known: bool = True) -> list:
    """map_views.png (path): the maps before the solvent mask with their masks' outline and the dashed edge of the
    window they were cut to (the particle sphere); map_views_masked.png: the maps x their masks (only with a mask and
    a map before masking: else the masked file is removed, so an older one cannot stand for this run). maps: the maps
    before masking (known=False: none was kept, the maps as written - the heading says so; callers that read a
    map_nomask.mrc from disk test it with masked_already first). Returns the files written."""
    has = masks is not None and any(m is not None for m in masks)
    win = window_kind(maps[0]) if known else None
    note_ = _mask_note(masks, sphere_px, win)
    map_views_figure(path, maps, labels, f"{title_} · {note_}", masks, False, sphere_px,
                     heading=_plain_heading("Map", win, known, has), windows=known)
    mp = masked_path(path)
    if not has or not known:             # (the map as written is the masked one: no second, masked-twice figure)
        _remove_figure(mp)
        return [path]
    map_views_figure(mp, maps, labels, f"{title_} · {note_.split('; dashed')[0]}", masks, True, None,
                     heading="Map in the mask")
    return [path, mp]


def _remove_figure(png: str):
    """A figure's files (x.png, its other themes' x.light.png / x.dark.png, x.plot.json) removed when they exist."""
    from .figjson import json_path
    root, ext = os.path.splitext(png)
    for f in (png, f"{root}.light{ext}", f"{root}.dark{ext}", json_path(png)):
        try:
            os.remove(f)
        except OSError:
            pass


@themed
def refine_history_figure(path: str, history: list[dict], title_: str, classes: bool = False):
    """Per iteration of a refinement: resolution (FSC 0.143) and the alignment limit, angular step, share of
    particles whose pose changed; with classes, the class sizes per iteration (stacked)."""
    from .plotstyle import DASHES, chart, chart_colour
    rh, cz = chart("resolution_history"), chart("class_sizes")   # (web/charts.json: the running job's live charts too)
    it = np.array([h["it"] for h in history])
    ncol = 4 if classes else 3
    fig, axs = plt.subplots(1, ncol, figsize=(4.0 * ncol, 3.5))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.8), bottom=0.16, wspace=0.32)
    a = axs[0]
    if classes:
        R = np.array([[np.nan if r is None else r for r in h.get("res", [np.nan] * len(h["pops"]))]
                      for h in history], float)
        mx = rh["max_classes"]
        for m in range(min(mx, R.shape[1])):
            a.plot(it, R[:, m], "o-", ms=rh["marker_size"], color=cat(m), label=f"class {m + 1}")
        best = np.nanmin(R[-1]) if np.isfinite(R[-1]).any() else np.nan
        final = f"last {best:.2f} Å (best class)" + (f" · first {mx} classes shown" if R.shape[1] > mx else "")
    else:
        R = np.array([(h["res"][0] if isinstance(h.get("res"), list) else h.get("res", np.nan)) or np.nan
                      for h in history], float)
        a.plot(it, R, "o-", ms=rh["marker_size"], color=cat(0), label="FSC 0.143")
        final = f"last iteration {R[-1]:.2f} Å" if np.isfinite(R[-1]) else "last iteration not measured"
    al = rh["align_limit"]
    a.plot(it, [h["align_res"] for h in history], marker="o", ls=DASHES[al["dash"]], ms=3, lw=al["width"],
           color=chart_colour(al["colour"]), label=al["label"])
    a.set(title=f"{rh['title']} · {final}", xlabel="iteration", ylabel=rh["ylabel"])
    a.legend(loc="upper right")
    grid_y(a)
    a = axs[1]
    a.plot(it, [h["step"] for h in history], "o--", ms=3, lw=1.4, color=T.ink3, label="search step")
    if all("change_deg" in h for h in history):     # how far the poses moved (older jobs: step only)
        a.plot(it, [h["change_deg"] for h in history], "o-", ms=3.5, color=T.series[0], label="pose change, median")
        a.plot(it, [h["change_p90_deg"] for h in history], "o-", ms=3.5, color=T.series[1], label="90th percentile")
        a.legend(loc="upper right")
    a.set(title="Angular step and pose change", xlabel="iteration", ylabel="degrees")
    a.set_ylim(bottom=0)
    grid_y(a)
    a = axs[2]
    if classes:
        a.plot(it, [h.get("switched", 0) * 100 for h in history], "o-", ms=3.5, color=T.series[0])
        a.set(title="Particles that changed class", xlabel="iteration", ylabel="% of particles")
    elif all("shift_change_a" in h for h in history):
        a.plot(it, [h["shift_change_a"] for h in history], "o-", ms=3.5, color=T.series[0], label="median")
        a.plot(it, [h["shift_change_p90_a"] for h in history], "o-", ms=3.5, color=T.series[1], label="90th percentile")
        a.legend(loc="upper right")
        a.set(title="Shift change per iteration", xlabel="iteration", ylabel="Å")
    else:
        a.plot(it, [h["moved"] * 100 for h in history], "o-", ms=3.5, color=T.series[0])
        a.set(title="Poses off the search grid's centre", xlabel="iteration", ylabel="% of particles")
    a.set_ylim(bottom=0)
    grid_y(a)
    if classes:
        a = axs[3]
        P = np.array([h["pops"] for h in history], float)
        P = P / P.sum(1, keepdims=True) * 100
        bottom = np.zeros(len(it))
        K = P.shape[1]
        for m in range(K):
            a.bar(it, P[:, m], bottom=bottom, width=cz["bar_width"], color=cat(m), edgecolor=T.surface, linewidth=1)
            if P[-1, m] >= cz["label_min_pct"]:      # direct label on the last bar
                a.text(it[-1], bottom[-1] + P[-1, m] / 2, f"{m + 1}", ha="center", va="center", fontsize=8,
                       color=label_on(cat(m)), fontweight="bold")
            bottom += P[:, m]
        a.set(title=f"{cz['title']} ({cz['subtitle']})", xlabel="iteration", ylabel=cz["ylabel"], ylim=(0, 100))
    from matplotlib.ticker import MaxNLocator
    for a in axs:
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    tot = sum(h.get("seconds", 0) for h in history[-1:])
    title(fig, "Refinement progress", title_ + (f" · {tot:.0f} s" if tot else ""))
    fig.savefig(path)
    plt.close(fig)


@themed
def class3d_progress_figure(path: str, history: list[dict], post: np.ndarray, title_: str):
    """3D classification without alignment: class sizes per iteration (share of the particles, stacked; class
    number at the right of each band), convergence (particles that changed class, mean of the largest posterior)
    and the final posterior distribution (each particle's largest posterior; near 1 = a clear assignment)."""
    from matplotlib.ticker import MaxNLocator
    it = np.array([h["it"] for h in history])
    P = np.array([h["pops"] for h in history], float)
    P = P / np.maximum(P.sum(1, keepdims=True), 1) * 100
    K = P.shape[1]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.6))
    fig.subplots_adjust(left=0.06, right=0.97, top=top(fig, 0.8), bottom=0.16, wspace=0.3)
    a = axs[0]
    bottom = np.zeros(len(it))
    for m in range(K):
        a.bar(it, P[:, m], bottom=bottom, width=0.8, color=cat(m), edgecolor=T.surface, linewidth=1)
        if P[-1, m] >= 5:
            a.text(it[-1] + 0.55, bottom[-1] + P[-1, m] / 2, f"{m + 1}", ha="left", va="center", fontsize=8,
                   color=T.ink2)
        bottom += P[:, m]
    a.set(title="Class sizes (class number at the right)", xlabel="iteration", ylabel="% of particles", ylim=(0, 100))
    a.set_xlim(it[0] - 0.6, it[-1] + 1.4)
    a = axs[1]
    a.plot(it, [h["changed"] * 100 for h in history], "o-", ms=3.5, color=T.series[0], label="changed class (%)")
    a.set(title="Convergence", xlabel="iteration", ylabel="% of particles")
    a.set_ylim(bottom=0)
    grid_y(a)
    a2 = a.twinx()
    a2.plot(it, [h["max_posterior"] for h in history], "o--", ms=3, lw=1.4, color=T.series[1],
            label="mean max posterior")
    a2.set_ylim(0, 1.02)
    a2.set_ylabel("mean max posterior", color=T.ink2)
    a2.spines["right"].set_visible(True)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper right")
    a = axs[2]
    mp = np.asarray(post).max(1)
    a.hist(mp, bins=np.linspace(1.0 / max(K, 1), 1, 41), color=T.series[0])
    a.set(title="Largest posterior per particle", xlabel="posterior of the best class", ylabel="particles")
    note(a, f"median {np.median(mp):.2f}\n> 0.9: {(mp > 0.9).mean() * 100:.0f}%\n< 0.6: {(mp < 0.6).mean() * 100:.0f}%",
         "upper left")
    grid_y(a)
    for a in axs[:2]:
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    tot = history[-1].get("seconds", 0) if history else 0
    title(fig, "3D classification", title_ + (f" · {len(history)} iterations · {tot:.0f} s" if tot else ""))
    fig.savefig(path)
    plt.close(fig)


@themed
def class_history_figure(path: str, history: list[dict], title_: str, final_res: list | None = None,
                         heading: str = "3D classes per iteration"):
    """Every multi-class 3D job (Class3D, HeteroRefine, InitialModel with several classes): the class distribution per
    iteration (share of the particles, stacked; class number and final size at the right) and each class's resolution
    per iteration on a plain axis (finer = lower = down), with the final maps' values (final_res, A per class) after
    the last iteration. history: per iteration it, pops (K), res (K, None = unknown / merged), optionally res_limit_a
    (the iteration box's Nyquist: a 3D classification's per-iteration FSC cannot go finer)."""
    from matplotlib.ticker import MaxNLocator
    it = np.array([h["it"] for h in history], float)
    P = np.array([h["pops"] for h in history], float)
    K = P.shape[1]
    S = P / np.maximum(P.sum(1, keepdims=True), 1) * 100
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 3.9))
    fig.subplots_adjust(left=0.06, right=0.86, top=top(fig, 0.8), bottom=0.15, wspace=0.42)
    a = axs[0]
    lo = np.zeros(len(it))
    for m in range(K):
        a.fill_between(it, lo, lo + S[:, m], color=cat(m), lw=0, label=f"class {m + 1}")
        if S[-1, m] >= 4:
            a.text(it[-1] + 0.25, lo[-1] + S[-1, m] / 2, f"{m + 1} · {int(P[-1, m]):,}", ha="left", va="center",
                   fontsize=8, color=T.ink2)
        lo += S[:, m]
    a.set(title="Class distribution", xlabel="iteration", ylabel="% of particles", ylim=(0, 100))
    a.set_xlim(it[0], it[-1] if it[-1] > it[0] else it[0] + 1)
    a = axs[1]
    R = np.array([[np.nan if r is None else r for r in (h.get("res") or [None] * K)] for h in history], float)
    x_fin = it[-1] + max(1.5, 0.12 * (it[-1] - it[0]))
    for m in range(K):
        a.plot(it, R[:, m], "o-", ms=3.5, lw=1.6, color=cat(m), label=f"class {m + 1}")
        f = final_res[m] if final_res is not None and m < len(final_res) else None
        if f is not None and np.isfinite(f):
            a.plot([x_fin], [f], "D", ms=6, color=cat(m), mec=T.surface, mew=1.2)
    lim = [h.get("res_limit_a") for h in history if h.get("res_limit_a")]
    if lim:
        a.axhline(min(lim), color=T.ink3, lw=1, ls=(0, (4, 3)), zorder=1,
                  label=f"iterations' limit\n{min(lim):.1f} Å (Nyquist\nof their box)")
    ticks = list(MaxNLocator(integer=True, nbins=6).tick_values(it[0], it[-1]))
    ticks = [t for t in ticks if it[0] <= t <= it[-1]]
    if final_res is not None:
        a.set_xticks(ticks + [x_fin], [f"{t:g}" for t in ticks] + ["final"])
        a.set_xlim(it[0] - 0.5, x_fin + 0.6)
    a.set(title="Resolution per class (finer = lower)", xlabel="iteration", ylabel="Å (FSC 0.143)")
    grid_y(a)
    a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    title(fig, heading, title_ + f" · {len(history)} iterations")
    fig.savefig(path)
    plt.close(fig)


def _nothing(ax, why: str):
    """A panel with nothing to draw says why."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, why, transform=ax.transAxes, ha="center", va="center", color=T.ink2, fontsize=9)


@themed
def particle_stats_figure(path: str, fit: np.ndarray, used: np.ndarray, shift_a: np.ndarray, moved_deg: np.ndarray,
                          title_: str, cls: np.ndarray | None = None, carried: bool = False):
    """Per-particle diagnostics: fit to the map (normalised correlation) of particles used and left out, distance of
    the aligned centre from the box centre, angle between the starting and the final orientation."""
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.5))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.8), bottom=0.16, wspace=0.28)
    a = axs[0]
    # carried: the score the poses came with (a template match's z, a probability ...), not a fit to this job's map
    a.set(title="Score of the poses used" if carried else "Fit to the map", ylabel="particles",
          xlabel="score from the job the poses come from" if carried else "normalised correlation with the projection")
    ok = np.isfinite(fit) if fit is not None else np.zeros(0, bool)
    if ok.any() and np.ptp(fit[ok]) > 0:
        bins = np.linspace(np.percentile(fit[ok], 0.5), np.percentile(fit[ok], 99.5), 60)
        kc, dc = split_colours()                      # (web/charts.json "score_split")
        a.hist(fit[used & ok], bins=bins, color=kc, label=f"used ({int(used.sum()):,})")
        if (~used).any():
            a.hist(fit[~used & ok], bins=bins, color=dc, label=f"left out ({int((~used).sum()):,})")
        a.legend(loc="upper right")
    else:                                            # (a job that measures no fit holds one value for every particle)
        _nothing(a, "The poses came without a score per particle." if carried else "This job measures no fit per particle.")
    a = axs[1]
    d = np.hypot(shift_a[:, 0], shift_a[:, 1])
    lo_, hi_ = (float(d.min()), float(d.max())) if len(d) else (0.0, 1.0)
    if hi_ - lo_ < 1e-3 * max(1.0, abs(hi_)):       # (all shifts alike - e.g. one move of every pose: numpy cannot
        lo_, hi_ = lo_ - 0.5, hi_ + 0.5             # cut float noise into 60 bins)
    a.hist(d, bins=np.linspace(lo_, hi_, 61), color=T.series[0])
    note(a, f"median {np.median(d):.1f} Å\n95% below {np.percentile(d, 95):.1f} Å", "upper right")
    a.set(title="Aligned centre from box centre", xlabel="Å", ylabel="particles")
    a = axs[2]
    if moved_deg is not None and len(moved_deg):
        a.hist(np.clip(moved_deg, 0, 30), bins=np.linspace(0, 30, 61), color=T.series[0])
        note(a, f"median {np.median(moved_deg):.1f}°\n> 10°: {(moved_deg > 10).mean() * 100:.1f}%", "upper right")
    else:
        _nothing(a, "The orientations were not refined\nin this job.")
    a.set(title="Orientation change from the start", xlabel="degrees (clipped at 30)", ylabel="particles")
    for a in axs:
        grid_y(a)
    title(fig, "Particles", title_)
    fig.savefig(path)
    plt.close(fig)


@themed
def class_summary_figure(path: str, maps: list, labels: list, pops: list, res: list, title_: str,
                         masks: list | None = None, masked: bool = False, heading: str = "3D classes",
                         sphere_px: float | None = None, windows: bool = False):
    """Heterogeneous refinement / 3D classes: one row of projections / central sections per class, with size and
    resolution; masks (per class, None: the window's edge, else the sphere of sphere_px): the outline on every panel
    as map_views_figure's; masked: each class map x its mask; windows: also the dashed edge of each map's window."""
    n = len(maps)
    H = 1.75 * n + 0.85
    fig, axs = plt.subplots(n, 4, figsize=(8.4, H), squeeze=False)
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 0.85 / H, bottom=0.02, wspace=0.04, hspace=0.12)
    tot = max(1, sum(pops))
    for i, (v, lab) in enumerate(zip(maps, labels)):
        mk = masks[i] if masks is not None else None
        wins = window_images(v, _PANELS4) if windows else None
        for j, (im, o) in enumerate(view_images(v, mk, masked, _PANELS4, None if wins else sphere_px)):
            ax = axs[i, j]
            ax.imshow(norm_img(im), cmap=GRAY)
            _outline(ax, o, faint=mk is None)
            if wins is not None:
                _outline(ax, wins[j], faint=True)
            image_axes(ax)
            if i == 0:
                kind, a_ = _PANELS4[j]
                ax.set_title(f"{_PANEL_NAMES[kind]} {_AXIS[a_]}", fontsize=8, color=T.ink3, fontweight="normal",
                             loc="center")
        r = res[i]
        fig.text(0.012, 1 - (0.85 + 1.75 * i + 0.75) / H, f"{lab}\n{pops[i]:,} ({pops[i] / tot * 100:.0f}%)\n"
                 + (f"{r:.2f} Å" if r == r and r is not None else "merged"), fontsize=9, color=T.ink, va="center")
    title(fig, heading, title_)
    fig.savefig(path)
    plt.close(fig)


def class_summary_pair(path: str, maps: list, labels: list, pops: list, res: list, title_: str,
                       masks: list | None = None, sphere_px: float | None = None, known: bool = True) -> list:
    """The class summary as map_views_pair: map_views.png = the class maps before their solvent masks with each
    class's mask outline and the dashed edge of its window (without masks: the window, else the sphere of
    sphere_px), map_views_masked.png = each class map x its mask (only when some class has a mask). maps: before
    masking (known=False: as written)."""
    has = masks is not None and any(m is not None for m in masks)
    win = next((w for w in (window_kind(v) for v in maps) if w), None) if known else None
    note_ = _mask_note(masks, sphere_px, win)
    class_summary_figure(path, maps, labels, pops, res, f"{title_} · {note_}", masks, False,
                         heading=_plain_heading("3D classes", win, known, has), sphere_px=sphere_px, windows=known)
    mp = masked_path(path)
    if not has or not known:
        _remove_figure(mp)
        return [path]
    class_summary_figure(mp, maps, labels, pops, res, f"{title_} · {note_.split('; dashed')[0]}", masks, True,
                         heading="3D classes in their masks")
    return [path, mp]


def write_all(outdir: str, *, class_imgs, reproj, pops, class_labels, maps, map_labels, fsc_curves, box_a, apix,
              rot, tilt, title, view_stats=None, particle_views=False):
    fsc_figure(os.path.join(outdir, "fsc.png"), fsc_curves, box_a, apix, title)
    views_figure(os.path.join(outdir, "views.png"), rot, tilt, title, view_stats)
    cc = reprojections_figure(os.path.join(outdir, "reprojections.png"), class_imgs, reproj, pops, class_labels, title,
                              particle_views)
    map_views_figure(os.path.join(outdir, "map_views.png"), maps, map_labels, title)
    return cc



def _central_sections(vol: np.ndarray, limits: tuple | np.ndarray | None = None) -> np.ndarray:
    """Scale only the three displayed planes, using the whole map's contrast."""
    c = vol.shape[0] // 2
    planes = np.stack((vol[c], vol[:, c], vol[:, :, c]))
    lo, hi = np.percentile(vol, [1, 99.9]) if limits is None else limits
    return np.clip((planes - lo) / max(hi - lo, 1e-12), 0, 1)


@themed
def localres_figure(path: str, vol: np.ndarray, lres: np.ndarray, mask: np.ndarray, res_global: float, stats: dict,
                    title_: str, limits=None):
    """Central sections of the map coloured by local resolution inside the mask (blue finer than the global
    resolution, red coarser, gray at it) and the distribution of local resolution in the mask."""
    from matplotlib.colors import TwoSlopeNorm
    b = vol.shape[0]
    c = b // 2
    lo, hi = stats["p05_a"], stats["p95_a"]
    lo, hi = min(lo, res_global * 0.98), max(hi, res_global * 1.02)
    norm = TwoSlopeNorm(vcenter=res_global, vmin=lo, vmax=hi)
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 4, left=0.02, right=0.98, top=top(fig, 0.8), bottom=0.22, wspace=0.22,
                          width_ratios=[1, 1, 1, 1.25])
    g = _central_sections(vol, limits)
    for i, (sl, lr, mk, nm) in enumerate([(g[0], lres[c], mask[c], "z"), (g[1], lres[:, c], mask[:, c], "y"),
                                          (g[2], lres[:, :, c], mask[:, :, c], "x")]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(sl, cmap=GRAY, origin="lower")
        over = np.ma.masked_where(mk < 0.5, lr)
        im = ax.imshow(over, cmap=T.diverging_cmap, norm=norm, alpha=0.55, origin="lower")
        image_axes(ax)
        ax.set_title(f"central {nm} section", fontsize=9, fontweight="normal", loc="center", color=T.ink3)
    ax = fig.add_subplot(gs[0, 3])
    e = np.asarray(stats["hist_edges_a"])
    h = np.asarray(stats["hist_counts"], float)
    ctr = 0.5 * (e[1:] + e[:-1])
    ax.bar(ctr, h / max(h.sum(), 1) * 100, width=np.diff(e) * 0.92, color=T.diverging_cmap(norm(ctr)))
    ax.axvline(res_global, color=T.ink, lw=1, ls="--")
    ax.text(res_global, ax.get_ylim()[1] * 0.97, f" global {res_global:.2f} Å", color=T.ink, fontsize=8.5, va="top")
    bound = stats.get("nyquist_bound_a")
    if bound and (stats.get("at_bound") or 0) > 0.005 and len(e):      # values there are bounds (at or near Nyquist)
        ax.axvspan(e[0], bound, color=T.well, zorder=0)
        ax.text(e[0], ax.get_ylim()[1] * 0.84, f" ≤ {bound:.2f} Å: Nyquist bound\n {stats['at_bound'] * 100:.0f}% of "
                f"the mask", color=T.ink3, fontsize=8, va="top")
    ax.set(title="Local resolution in the mask", xlabel="Å", ylabel="% of mask voxels")
    grid_y(ax)
    cax = fig.add_axes([0.08, 0.13, 0.5, 0.03])
    # This strip and its labels sit entirely below the three images.
    # Export its raster without resampling all six image layers again.
    cax._celeris_isolated = True
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=T.ink3, labelsize=8)
    cb.set_label("local resolution (Å) · blue finer than the global value, red coarser", color=T.ink2, fontsize=8.5)
    title(fig, "Local resolution", f"{title_} · median {stats['median_a']:.2f} Å · 5–95% {stats['p05_a']:.2f}–"
                                   f"{stats['p95_a']:.2f} Å · window {stats['window_a']:.0f} Å · FSC {stats['threshold']}")
    fig.savefig(path)
    plt.close(fig)
