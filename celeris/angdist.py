# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The angular distribution of every job: one binning, one drawing.

Viewing directions are the RELION (rot, tilt) of a pose (direction (cos rot sin tilt, sin rot sin tilt, cos tilt): the
third row of A, image = A @ map). They are counted in bins of EQUAL SOLID ANGLE: nlon equal steps of rot x nlat equal
steps of cos(tilt) (Lambert's cylindrical equal-area grid: every bin holds 4 pi / (nlon nlat) steradians, so a pole is
not inflated by small bins). The counts are shown as a density:

    uniform   particles per bin / the count a uniform distribution puts in every bin (1 = uniform)
    sr        particles per steradian

on a Mollweide (equal-area) map, longitude = rot (-180 .. 180 deg), latitude = 90 deg - tilt (tilt 0 at the top).
Poses are drawn as stored: with a point group each particle is at the one of its equivalent views the refinement
left it at (searches cover one asymmetric unit), not copied to the others.

    histogram / record   the counts of (rot, tilt); record: what a figure keeps in its x.plot.json ("angdist")
    rebin                coarser bins from saved counts (sums of f x f bins stay equal-area)
    sky_axes / colorbar  the map and its colour bar on a matplotlib figure (plots3d's figures, tm2d's summary)
    render               the figure for a paper from saved counts: PNG at a chosen width / dpi, SVG, PDF, any colour
                         map of COLORMAPS, log / linear scale, light / dark (web/angdist.js draws the same in the page;
                         route /api/project/angdist/image; `python -m celeris.angdist x.plot.json -o views.pdf`)
"""
from __future__ import annotations

import io
import json
import math
import textwrap

import numpy as np

NLON, NLAT = 72, 36                      # saved counts: 5 deg of rot x 36 equal steps of cos(tilt) = 2,592 equal bins
REL_STOPS = 3                            # log scale of "x uniform": 2^-3 .. 2^3 = 1/8x .. 8x
MAX_STOPS = 16                           # ... of the full range: one particle in one of 360 x 180 bins is 2^16 x
POLE_DEG = 0.05                          # tilt this close to 0 or 180: rot names no direction there (the polar cap)
MISSING, NORTH, SOUTH = -1, -2, -3       # bin_index: no angle; the cap at tilt 0; the cap at tilt 180
MAX_TOTAL_PIXELS = 64e6                  # an export's whole raster (width x height x dpi^2), any format
# colour maps of the page and the export: "celeris" = the theme's own (cyan / grey / amber about uniform on the log
# scale, the theme's sequential ramp otherwise); the rest are matplotlib's, perceptually uniform ones first
COLORMAPS = ("celeris", "viridis", "cividis", "magma", "inferno", "plasma", "turbo", "greys")
SCALES = ("log", "linear")
QUANTITIES = ("uniform", "sr")
FORMATS = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}
THEMES = ("light", "dark")
MAX_PANELS, MAX_BINS, MAX_PIXELS = 24, 360 * 180, 14000
QUANTITY_LABEL = {"uniform": "particles per equal-area bin, relative to uniform over the whole sphere (1 = uniform)",
                  "sr": "particles per steradian"}
BAR_LABEL = {"uniform": "particles per equal-area bin,\nrelative to uniform over the\nwhole sphere (1 = uniform)",
             "sr": "particles per steradian"}
CONVENTION = ("viewing directions on an equal-area (Mollweide) map: rot across (−180° to 180°), tilt down (0° at the "
              "top, 180° at the bottom); RELION Euler angles")


def directions(rot_deg, tilt_deg) -> np.ndarray:
    """Unit viewing directions (n, 3) of RELION (rot, tilt) in degrees: the third row of A."""
    r, t = np.deg2rad(np.asarray(rot_deg, float)), np.deg2rad(np.asarray(tilt_deg, float))
    return np.stack([np.cos(r) * np.sin(t), np.sin(r) * np.sin(t), np.cos(t)], -1)


def bin_index(rot_deg, tilt_deg, nlon: int = NLON, nlat: int = NLAT) -> np.ndarray:
    """The bin of each viewing direction - THE rule, for every job and for the page (which is sent these indices, never
    angles to bin again): i * nlat + j with i = floor((rot + 180) / 360 * nlon) (rot wrapped to -180 .. 180) and
    j = floor((cos tilt + 1) / 2 * nlat). MISSING (-1): an angle that is not a number. NORTH (-2) / SOUTH (-3): tilt
    within POLE_DEG of 0 / 180, where rot names no direction - counts() spreads such a particle evenly over the bins
    that meet at the pole, so four poses at tilt 0 with four rots are one direction, not four bins."""
    rot, tilt = np.asarray(rot_deg, float).ravel(), np.asarray(tilt_deg, float).ravel()
    ok = np.isfinite(rot) & np.isfinite(tilt)
    lon = ((np.where(ok, rot, 0.0) + 180) % 360) - 180
    z = np.cos(np.deg2rad(np.where(ok, tilt, 90.0)))
    i = np.clip(np.floor((lon + 180) / 360 * nlon).astype(np.int64), 0, nlon - 1)
    j = np.clip(np.floor((z + 1) / 2 * nlat).astype(np.int64), 0, nlat - 1)
    idx = i * nlat + j
    cap = math.cos(math.radians(POLE_DEG))
    idx = np.where(z >= cap, NORTH, np.where(z <= -cap, SOUTH, idx))
    return np.where(ok, idx, MISSING)


def counts(idx, weights=None, nlon: int = NLON, nlat: int = NLAT) -> np.ndarray:
    """(nlon, nlat) particles per bin from bin_index's indices; weights: per particle (a class probability), else 1.
    A polar particle counts 1 / nlon in each bin of the pole's row; a missing one nowhere."""
    idx = np.asarray(idx, np.int64).ravel()
    w = np.ones(len(idx)) if weights is None else np.asarray(weights, float).ravel()
    H = np.zeros(nlon * nlat)
    ok = idx >= 0
    np.add.at(H, idx[ok], w[ok])
    H = H.reshape(nlon, nlat)
    H[:, nlat - 1] += w[idx == NORTH].sum() / nlon
    H[:, 0] += w[idx == SOUTH].sum() / nlon
    return H


def histogram(rot_deg, tilt_deg, nlon: int = NLON, nlat: int = NLAT, weights=None):
    """(counts (nlon, nlat), rot edges (deg), cos(tilt) edges): particles per equal-solid-angle bin (bin_index, counts);
    weights: each particle's weight (the class probability of a soft assignment) in place of 1."""
    H = counts(bin_index(rot_deg, tilt_deg, nlon, nlat), weights, nlon, nlat)
    return (H,) + tuple(edges(H.shape))


def edges(shape):
    """(rot edges (deg), cos(tilt) edges) of a counts array of this shape."""
    return np.linspace(-180, 180, shape[0] + 1), np.linspace(-1, 1, shape[1] + 1)


def counts_list(H) -> list:
    """Counts as JSON: whole numbers as int, weighted or polar shares as floats (never truncated)."""
    H = np.asarray(H, float)
    return H.astype(np.int64).tolist() if np.all(H == np.round(H)) else np.round(H, 4).tolist()


def record(rot_deg, tilt_deg, label: str = "", weights=None) -> dict:
    """One map's saved numbers: label, particles (the sum of the weights), counts per bin (nlon x nlat)."""
    return counts_record(histogram(rot_deg, tilt_deg, weights=weights)[0], label)


def counts_record(H, label: str = "") -> dict:
    H = np.asarray(H, float)
    n = float(H.sum())
    return dict(label=str(label), n=int(round(n)) if abs(n - round(n)) < 1e-6 else round(n, 2), counts=counts_list(H))


def sym_order(sym: str | None) -> int:
    """The number of rotations of a point group (C1 1, Cn n, Dn 2n, T 12, O 24, I 60); 1 for a name it does not read."""
    s = (sym or "C1").strip().upper()
    try:
        if s[:1] == "C":
            return max(1, int(s[1:]))
        if s[:1] == "D":
            return max(1, 2 * int(s[1:]))
    except ValueError:
        return 1
    return {"T": 12, "O": 24, "I": 60}.get(s[:1], 1)


def bin_factor(shape, bin_deg: float) -> int:
    """How many saved bins a bin of bin_deg (its width in rot) joins along each axis; ValueError when the saved grid
    cannot give it."""
    f = int(round(float(bin_deg) / (360.0 / shape[0])))
    if f < 1 or shape[0] % f or shape[1] % f or abs(f * 360.0 / shape[0] - float(bin_deg)) > 1e-6:
        ok = [360.0 / shape[0] * k for k in range(1, shape[1] + 1) if shape[0] % k == 0 and shape[1] % k == 0]
        raise ValueError(f"bin size {bin_deg:g} deg: these counts give " + ", ".join(f"{x:g}" for x in ok if x <= 45))
    return f


def rebin(H, f: int) -> np.ndarray:
    """Counts in bins f x f saved bins wide (equal steps of rot and of cos(tilt): still equal in solid angle)."""
    H = np.asarray(H, float)
    if f == 1:
        return H
    a, b = H.shape
    return H.reshape(a // f, f, b // f, f).sum((1, 3))


def density(H, quantity: str = "uniform") -> np.ndarray:
    """The counts as a density: x uniform (the count / the mean count per bin) or particles per steradian."""
    H = np.asarray(H, float)
    if quantity == "sr":
        return H / (4 * math.pi / H.size)
    return H / max(H.sum() / H.size, 1e-30)


def busiest(H):
    """(rot, tilt, x uniform) of the busiest bin's centre."""
    H = np.asarray(H, float)
    le, ze = edges(H.shape)
    i, j = np.unravel_index(int(np.argmax(H)), H.shape)
    return (float(0.5 * (le[i] + le[i + 1])) % 360, float(np.rad2deg(np.arccos(0.5 * (ze[j] + ze[j + 1])))),
            float(H[i, j] / max(H.sum() / H.size, 1e-9)))


def scale_of(Hs, scale: str = "log", quantity: str = "uniform", full: bool = False) -> dict:
    """The colour scale shared by the maps Hs: dict(vmin, vmax, ticks, ticklabels, label, log). Values on it are
    values(H, ..., sc): log2(x uniform) clipped to the scale's stops, log10(particles / sr), or the density itself
    (linear). The log scale of "x uniform" is 1/8x .. 8x (REL_STOPS: the same in every job's figure, so two jobs
    compare by eye; a busier bin takes the top colour); full: as many stops either side of uniform as the busiest bin
    needs, so a strongly preferred view is not one flat patch."""
    lab = QUANTITY_LABEL[quantity]
    d = [density(H, quantity) for H in Hs]
    top = max([float(x.max()) for x in d if x.size] + [0.0])
    if scale == "log" and quantity == "uniform":
        n = REL_STOPS
        if full and top > 0:                       # (to the true maximum: one particle alone in a bin is nbins x)
            n = int(min(MAX_STOPS, max(REL_STOPS, math.ceil(math.log2(top) - 1e-9))))
        t = list(range(-n, n + 1, 1 if n <= 4 else 2))
        return dict(vmin=-n, vmax=n, ticks=t, log=True, label=lab,
                    ticklabels=[("1/%d" % 2 ** -k if k < 0 else "%d" % 2 ** k) + "×" for k in t])
    if scale == "log":
        pos = [float(x[x > 0].min()) for x in d if (x > 0).any()]
        lo = math.floor(math.log10(min(pos))) if pos else 0
        hi = max(math.ceil(math.log10(top)) if top > 0 else 1, lo + 1)
        t = list(range(lo, hi + 1))
        return dict(vmin=lo, vmax=hi, ticks=t, log=True, label=lab, ticklabels=[_pow10(k) for k in t])
    top = top or 1.0
    step = _nice(top / 4)
    t = [round(k * step, 10) for k in range(int(top / step + 1e-9) + 1)]
    return dict(vmin=0.0, vmax=top, ticks=t, log=False, label=lab,
                ticklabels=[f"{x:g}" + ("×" if quantity == "uniform" else "") for x in t])


def _pow10(k: int) -> str:
    return f"{10.0 ** k:g}" if -3 <= k <= 4 else f"1e{k}"


def _nice(x: float) -> float:
    e = 10.0 ** math.floor(math.log10(x)) if x > 0 else 1.0
    return next(m * e for m in (1, 2, 5, 10) if m * e >= x - 1e-12)


def values(H, scale: str = "log", quantity: str = "uniform", sc: dict | None = None) -> np.ndarray:
    """A map's values on scale_of's scale sc; on a log scale a bin with no view is NaN (drawn hatched: none is not
    few)."""
    d = density(H, quantity)
    if scale != "log":
        return d
    n = sc["vmax"] if sc else REL_STOPS
    with np.errstate(divide="ignore", invalid="ignore"):
        if quantity == "uniform":
            return np.where(d > 0, np.clip(np.log2(np.maximum(d, 1e-300)), -n, n), np.nan)
        return np.where(d > 0, np.log10(np.maximum(d, 1e-300)), np.nan)


def colormap(name: str = "celeris", scale: str = "log", quantity: str = "uniform"):
    """The matplotlib colour map of a name in COLORMAPS, in the current theme (plotstyle.T)."""
    import matplotlib
    from .plotstyle import T
    if name not in COLORMAPS:
        raise ValueError(f"colour map {name!r}: one of {', '.join(COLORMAPS)}")
    if name == "celeris":
        return T.views_cmap if scale == "log" and quantity == "uniform" else T.density
    if name == "greys":                               # more = darker on a light page, lighter on a dark one
        return matplotlib.colormaps["Greys" if T.name == "light" else "Greys_r"]
    return matplotlib.colormaps[name]


def stops(name: str, theme: str = "dark", n: int = 33) -> list[str]:
    """n colours along a matplotlib map of COLORMAPS (web/angdist.js keeps them: tests/test_angdist_plot.py)."""
    import matplotlib
    from matplotlib.colors import to_hex
    cm = matplotlib.colormaps[("Greys" if theme == "light" else "Greys_r") if name == "greys" else name]
    return [to_hex(cm(i / (n - 1))) for i in range(n)]


def _drawn(V, step_deg: float = 2.0):
    """V with every row of bins cut into strips at most step_deg of latitude high, and the cell edges (lon rad, lat
    rad): on the map a parallel is a straight line and a meridian a curve, which a strip's straight sides follow (one
    cell from 71 deg to the pole was a triangle short of the map's outline)."""
    le, ze = edges(V.shape)
    lat = np.arcsin(ze)
    rows, cuts = [], [lat[0]]
    for j in range(V.shape[1]):
        k = max(1, int(math.ceil(np.rad2deg(lat[j + 1] - lat[j]) / step_deg)))
        cuts += list(np.linspace(lat[j], lat[j + 1], k + 1)[1:])
        rows += [j] * k
    return V[:, rows], np.deg2rad(le), np.asarray(cuts)


def sky_axes(fig, rect, H, cmap: str = "celeris", scale: str = "log", quantity: str = "uniform", sc: dict | None = None,
             label: str | None = None, ticks: bool = True, fontsize: float = 7.5):
    """The equal-area map of the counts H (nlon, nlat) on fig at rect -> (axes, mappable). sc: the colour scale
    (scale_of, shared by a figure's maps). label: not None -> the counts are kept on the figure for its x.plot.json
    (figjson "angdist"), from which the page draws them again with another colour map. ticks: tilt on the left edge
    and rot along the equator. The cells are one raster at the saved file's dpi (in an SVG or PDF too: cells as paths
    show hairlines between them in most viewers); axes, labels and the hatching are vector."""
    from matplotlib.colors import Normalize
    from .plotstyle import T
    H = np.asarray(H, float)
    sc = sc or scale_of([H], scale, quantity)
    ax = fig.add_axes(rect, projection="mollweide")
    ax.set_facecolor(T.surface)
    V, lon, lat = _drawn(values(H, scale, quantity, sc))
    m = ax.pcolormesh(lon, lat, np.ma.masked_invalid(V).T, cmap=colormap(cmap, scale, quantity),
                      norm=Normalize(sc["vmin"], sc["vmax"]), shading="flat", rasterized=True)
    if np.isnan(V).any():                            # no views: the map's own background hatched, outside the scale
        ax.patch.set_hatch("////")                    # (one path under the cells, not one per empty bin: a micrograph's
        ax.patch.set_edgecolor(T.ink3)                # few picks leave 2,000 bins empty)
        ax.patch.set_linewidth(0)
    ax.grid(True, color=T.ink3, lw=0.5, alpha=0.5)
    ax.set_xticks(np.deg2rad([-120, -60, 0, 60, 120]))
    ax.set_yticks(np.deg2rad([60, 30, 0, -30, -60]))
    ax.set_xticklabels([])
    if ticks:                                         # tilt = 90 - latitude; rot along the equator, legible on any colour
        ax.set_yticklabels(["30°", "60°", "tilt 90°", "120°", "150°"])
        ax.tick_params(axis="y", labelsize=fontsize, colors=T.ink2)
        wide = rect[2] * fig.get_figwidth() >= 3.2     # (a narrow map: three labels, five ran into each other)
        for x, lab in zip((-120, -60, 0, 60, 120), ("−120°", "−60°", "rot 0°", "60°", "120°")):
            if wide or x in (-120, 0, 120):
                ax.text(np.deg2rad(x), 0.0, lab, ha="center", va="center", fontsize=fontsize * (1 if wide else 0.8),
                        color=T.ink, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc=T.surface, ec="none", alpha=0.8))
    else:
        ax.set_yticklabels([])
    for sp in ax.spines.values():
        sp.set_color(T.axis)
        sp.set_linewidth(0.6)
    if label is not None:
        keep = getattr(fig, "_celeris_angdist", None)
        if keep is None:
            keep = fig._celeris_angdist = []
        keep.append(counts_record(H, label))
    return ax, m


def colorbar(fig, m, rect, sc: dict, label: str | None = None, fontsize: float = 8.0, none: bool | None = None):
    """The colour bar of scale sc at rect, with a hatched "none" swatch below it on a log scale (bins without a view)."""
    from matplotlib.patches import Rectangle
    from .plotstyle import T
    cax = fig.add_axes(rect)
    cb = fig.colorbar(m, cax=cax, ticks=sc["ticks"])
    cb.ax.set_yticklabels(sc["ticklabels"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=T.ink2, labelsize=fontsize)
    lab = sc["label"] if label is None else label
    cb.set_label(BAR_LABEL["uniform"] if lab == QUANTITY_LABEL["uniform"] else lab, color=T.ink2, fontsize=fontsize + 0.5)
    if sc["log"] if none is None else none:
        x, y, w, h = rect
        fh = fig.get_figheight()
        sw = fig.add_axes([x, y - 0.3 / fh, w, 0.16 / fh], label="<colorbar>")       # (figjson: a picture, as the bar)
        sw.add_patch(Rectangle((0, 0), 1, 1, transform=sw.transAxes, facecolor="none", edgecolor=T.ink3, lw=0.6,
                               hatch="////"))
        sw.set_axis_off()
        sw.text(1.6, 0.5, "none", transform=sw.transAxes, va="center", ha="left", fontsize=fontsize, color=T.ink2)
    return cb


def sym_note(sym: str | None, short: bool = False) -> str:
    """What a map of a symmetric particle shows, and what its "uniform" is: the whole sphere, always - so views spread
    evenly over one asymmetric unit read the group's order x uniform (web/angdist.js symNote: the same words). short:
    one line of a job's own figure."""
    s = (sym or "C1").strip().upper()
    n = sym_order(s)
    if n <= 1:
        return ""
    if short:
        return (f"{s}: poses as given, one of {n} equivalent views; uniform = the whole sphere "
                f"(one asymmetric unit filled evenly reads {n}×)")
    return (f"symmetry {s}: each particle at the pose it was given, one of its {n} symmetry-equivalent views (not "
            f"copied to the others); uniform is over the whole sphere, so views spread evenly over one asymmetric unit "
            f"read {n}× uniform")


# ---------------------------------------------------------------------------------------------- the export
def clean(body: dict) -> dict:
    """A request for render() checked: panels [{label, counts}] (or counts alone), cmap, scale, quantity, bin_deg,
    format, dpi, width_mm, theme, title, caption, sym. ValueError names what is wrong."""
    if not isinstance(body, dict):
        raise ValueError("a JSON object is needed")
    panels = body.get("panels")
    if panels is None and body.get("counts") is not None:
        panels = [dict(label=body.get("label", ""), counts=body["counts"])]
    if not isinstance(panels, list) or not 1 <= len(panels) <= MAX_PANELS:
        raise ValueError(f"panels: 1 to {MAX_PANELS} maps of counts")
    out, shape = [], None
    for p in panels:
        if not isinstance(p, dict):
            raise ValueError("a panel is {label, counts}")
        try:
            H = np.asarray(p.get("counts"), float)
        except (TypeError, ValueError):
            raise ValueError("counts: a rectangular table of numbers") from None
        if H.ndim != 2 or H.size > MAX_BINS or min(H.shape) < 1 or H.shape[0] != 2 * H.shape[1]:
            raise ValueError("counts: rot bins x cos(tilt) bins, twice as many of rot")
        if not np.isfinite(H).all() or (H < 0).any():
            raise ValueError("counts: finite and not negative")
        if shape not in (None, H.shape):
            raise ValueError("counts: every panel on the same bins")
        shape = H.shape
        out.append(dict(label=str(p.get("label") or "")[:120], counts=H))

    def one(key, choices, default):
        v = str(body.get(key) or default).lower()
        if v not in choices:
            raise ValueError(f"{key} {v!r}: one of {', '.join(choices)}")
        return v

    def num(key, default, lo, hi):
        try:
            v = float(body.get(key) if body.get(key) is not None else default)
        except (TypeError, ValueError):
            raise ValueError(f"{key}: a number") from None
        if not lo <= v <= hi:                          # (NaN fails both comparisons)
            raise ValueError(f"{key}: {lo:g} to {hi:g}")
        return v
    r = dict(panels=out, cmap=one("cmap", COLORMAPS, "celeris"), scale=one("scale", SCALES, "log"),
             quantity=one("quantity", QUANTITIES, "uniform"), fmt=one("format", tuple(FORMATS), "png"),
             theme=one("theme", THEMES, "light"), dpi=num("dpi", 300, 50, 1200), width_mm=num("width_mm", 180, 40, 500),
             bin_deg=num("bin_deg", 360.0 / shape[0], 0.5, 90), title=str(body.get("title") or "")[:200],
             sym=str(body.get("sym") or "")[:12], caption=bool(body.get("caption", True)),
             full=bool(body.get("full", False)))
    bin_factor(shape, r["bin_deg"])
    if r["fmt"] == "png" and r["width_mm"] / 25.4 * r["dpi"] > MAX_PIXELS:
        raise ValueError(f"width x dpi: at most {MAX_PIXELS} pixels across")
    return r


def count_text(n) -> str:
    """A number of particles: whole as it is, a sum of class probabilities to one decimal."""
    n = float(n)
    return f"{int(round(n)):,}" if abs(n - round(n)) < 0.05 else f"{n:,.1f}"


def raster_dpi(fmt: str, dpi: float, size_in, n_maps: int = 1, width_mm: float | None = None) -> float:
    """The resolution a figure of size_in (inches) is rasterised at, checked against MAX_TOTAL_PIXELS: the whole figure
    of a PNG; in SVG / PDF the coloured bins are one picture per figure too (drawn at 600 dpi or the dpi asked for,
    whichever is more - lowered to what the bound allows, never below the dpi asked for). ValueError past the bound:
    a figure's height grows with its maps, so the width alone does not bound it."""
    w, h = float(size_in[0]), float(size_in[1])
    top = math.sqrt(MAX_TOTAL_PIXELS / (w * h))        # the highest resolution the bound allows this figure
    if dpi > top:
        raise ValueError(f"the figure would be {int(w * dpi):,} x {int(h * dpi):,} pixels ({n_maps} map"
                         f"{'' if n_maps == 1 else 's'}" + (f", {width_mm:g} mm wide" if width_mm else "")
                         + f", {dpi:g} dpi): more than the {MAX_TOTAL_PIXELS / 1e6:g} million a figure may have; "
                         f"at this size at most {int(top)} dpi - a lower resolution, a narrower figure or fewer maps")
    return dpi if fmt == "png" else min(max(dpi, 600.0), top)


def figure(panels, cmap="celeris", scale="log", quantity="uniform", bin_deg=None, width_mm=180.0, title="", sym="",
           caption=True, full=False):
    """The matplotlib figure of render() in the current theme: one map per panel (three in a row), one colour bar,
    tilt and rot on the map, title above, the convention and bins below (caption)."""
    from .plotstyle import T, plt
    Hs = [np.asarray(p["counts"], float) for p in panels]
    f = bin_factor(Hs[0].shape, bin_deg) if bin_deg else 1
    Hs = [rebin(H, f) for H in Hs]
    sc = scale_of(Hs, scale, quantity, full)
    n = len(Hs)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    W = width_mm / 25.4
    small = W < 5.0
    fs = 6.5 if small else 8.0
    left, right, gap = 0.55, (1.05 if small else 1.15), 0.5
    pw = (W - left - right - gap * (cols - 1)) / cols
    ph = pw / 2                                        # a Mollweide map is 2 : 1
    if n == 1 and not title:                           # one map: its label is the title
        title = panels[0].get("label") or ""
    lab_h = 0.2 if n > 1 else 0.0
    head = 0.36 if title else 0.08
    cap = ""
    if caption:
        nb = Hs[0].size
        cap = (CONVENTION[0].upper() + CONVENTION[1:] + f". {nb:,} bins of equal solid angle "
               f"({360.0 / Hs[0].shape[0]:g}° of rot × {2.0 / Hs[0].shape[1]:.3g} of cos tilt, "
               f"{4 * math.pi / nb:.3g} sr each)")
        if sc["log"]:
            cap += "; hatched: no particle"
        cap += "." + (" " + sym_note(sym)[0].upper() + sym_note(sym)[1:] + "." if sym_note(sym) else "")
    body = head + rows * (ph + lab_h + 0.2)
    bar_label = None                                   # the bar's label: its full wording, or - on a figure too low
    if len("relative to uniform over the") * (fs + 0.5) * 0.52 / 72 > 0.8 * body:     # for it - short, and said below
        bar_label = "× uniform" if quantity == "uniform" else "particles / sr"
        if caption and quantity == "uniform":
            cap += " Colour: particles per bin relative to a uniform distribution over the whole sphere (1 = uniform)."
    if caption:
        cap = textwrap.wrap(cap, max(30, int((W - left - 0.1) * 72 / (fs * 0.6))))
    foot = 0.16 + (len(cap) * (fs + 2.0) / 72 + 0.06 if cap else 0)
    Hh = body + foot
    fig = plt.figure(figsize=(W, Hh))
    m = None
    for i, (p, H) in enumerate(zip(panels, Hs)):
        r, c = divmod(i, cols)
        x0 = left + c * (pw + gap)
        y_top = head + r * (ph + lab_h + 0.2)
        _, m = sky_axes(fig, [x0 / W, 1 - (y_top + lab_h + ph) / Hh, pw / W, ph / Hh], H, cmap, scale, quantity, sc,
                        fontsize=fs - 0.5)
        if lab_h:
            lab = (p.get("label") or f"{i + 1}") + f" · {count_text(H.sum())} particles"
            fig.text(x0 / W, 1 - (y_top + 0.13) / Hh, lab, fontsize=fs + 0.5, color=T.ink, va="center")
    bar_h = max(min(rows * (ph + lab_h + 0.2) - 0.55, 2.4), 0.6)
    y_mid = head + rows * (ph + lab_h + 0.2) / 2 - 0.08
    colorbar(fig, m, [(W - right + 0.2) / W, 1 - (y_mid + bar_h / 2) / Hh, 0.1 / W, bar_h / Hh], sc, bar_label, fontsize=fs)
    if title:
        fig.text(left / W, 1 - 0.07 / Hh, title, fontsize=fs + 2, fontweight="bold", color=T.ink, va="top")
        if not lab_h:
            fig.text(1 - right / W, 1 - 0.09 / Hh, f"{count_text(Hs[0].sum())} particles", fontsize=fs + 0.5, color=T.ink2,
                     va="top", ha="right")
    for k, line in enumerate(cap):
        fig.text(left / W, (foot - 0.1 - (k + 0.8) * (fs + 2.0) / 72) / Hh, line, fontsize=fs, color=T.ink2,
                 va="baseline")
    return fig


def render(panels, fmt="png", dpi=300.0, width_mm=180.0, cmap="celeris", scale="log", quantity="uniform", bin_deg=None,
           theme="light", title="", sym="", caption=True, full=False) -> bytes:
    """The angular distribution as a file's bytes: PNG (width_mm at dpi), SVG or PDF (axes, labels and text vector -
    text as text in the PDF -, the coloured bins one picture at 600 dpi or the dpi asked for, whichever is more), in the
    light (white page) or dark theme. panels: [{label, counts}] as a figure's plot.json keeps
    them (record), all on the same bins."""
    import matplotlib
    from . import plotstyle
    if fmt not in FORMATS:
        raise ValueError(f"format {fmt!r}: one of {', '.join(FORMATS)}")
    buf = io.BytesIO()
    with plotstyle.in_theme(theme):                   # (the theme is the process's: one figure at a time, as themed)
        fig = None
        try:
            with matplotlib.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "hatch.linewidth": 0.5}):
                fig = figure(panels, cmap, scale, quantity, bin_deg, width_mm, title, sym, caption, full)
                at = raster_dpi(fmt, float(dpi), fig.get_size_inches(), len(panels), width_mm)    # (before any pixel)
                fig.savefig(buf, format=fmt, dpi=at, facecolor=plotstyle.page(),
                            metadata={"Creator": "Celeris"} if fmt != "png" else None)
        finally:
            if fig is not None:
                plotstyle.plt.close(fig)
    return buf.getvalue()


def job_panels(project, job, per_class: bool = True) -> dict | None:
    """{sym, whole, panels} of a job from its stored poses, as a figure's plot.json "angdist" holds them - for a figure
    drawn before its counts were kept, and for a TemplateMatch job's kept picks as they are now. TemplateMatch: the
    kept picks' template orientations; a job with classes: one map per class (each particle in its class, by its
    probability of that class where the table has prob_N; per_class False: every particle in one map); else the
    particles' poses. None: no poses."""
    from .pickjobs import PICK_JOB_TYPES
    from .project import has_classes
    sym = str((job.params or {}).get("sym") or "")

    def cols(name):
        try:
            return set(project.table(job, name).columns)
        except Exception:                             # noqa: BLE001  (no such table)
            return set()
    if job.type == "TemplateMatch" or job.type in PICK_JOB_TYPES:
        if not {"rot", "tilt", "keep"} <= cols("picks"):
            return None
        z = project.table(job, "picks").read(["rot", "tilt", "keep"])
        k = np.asarray(z["keep"], bool)
        return dict(sym=sym, whole=False, panels=[record(np.asarray(z["rot"])[k], np.asarray(z["tilt"])[k], "kept picks")])
    c = cols("particles")
    if not {"rot", "tilt"} <= c:
        return None
    want = ["rot", "tilt"] + (["cls"] if "cls" in c else [])
    z = project.table(job, "particles").read(want)
    rot, tilt = np.asarray(z["rot"], float), np.asarray(z["tilt"], float)
    if "cls" not in z or not has_classes(job) or not per_class:
        return dict(sym=sym, whole=True, panels=[record(rot, tilt, job.name)])
    cls = np.asarray(z["cls"], np.int64)
    panels = []
    for k in sorted(int(v) for v in np.unique(cls) if v >= 0):
        sel = cls == k
        w = None
        if f"prob_{k + 1}" in c:
            w = np.asarray(project.table(job, "particles").read([f"prob_{k + 1}"])[f"prob_{k + 1}"], float)[sel]
        panels.append(record(rot[sel], tilt[sel], f"class {k + 1}", w))
        if len(panels) == MAX_PANELS:
            break
    return dict(sym=sym, whole=True, panels=panels) if panels else None


def keep_in_plot_json(path: str, panels: list, sym: str = "", whole: bool = False) -> bool:
    """Replace the "angdist" counts of a figure's plot.json (written whole: temp + replace). False: no such file."""
    import os
    from . import pathmap
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    spec["angdist"] = dict(sym=str(sym or ""), whole=bool(whole), panels=list(panels))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(spec, f, separators=(",", ":"))
    pathmap.replace(tmp, path)
    return True


def from_plot_json(path: str) -> dict:
    """The "angdist" entry of a figure's x.plot.json (or of a views.json: one panel of its counts)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d.get("angdist"), dict):
        return d["angdist"]
    if "counts" in d:
        return dict(panels=[dict(label="", counts=d["counts"])])
    raise ValueError(f"{path}: no angular distribution in it")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="An angular distribution figure from a job's saved counts "
                                 "(views.plot.json, views_classes.plot.json, tm.plot.json or views.json).")
    ap.add_argument("data")
    ap.add_argument("-o", "--out", required=True, help="x.png, x.svg or x.pdf")
    ap.add_argument("--cmap", default="celeris", choices=COLORMAPS)
    ap.add_argument("--scale", default="log", choices=SCALES)
    ap.add_argument("--quantity", default="uniform", choices=QUANTITIES)
    ap.add_argument("--bin-deg", type=float, default=None)
    ap.add_argument("--dpi", type=float, default=600)
    ap.add_argument("--width-mm", type=float, default=180)
    ap.add_argument("--theme", default="light", choices=THEMES)
    ap.add_argument("--title", default="")
    ap.add_argument("--no-caption", action="store_true")
    ap.add_argument("--full-range", action="store_true", help="log scale to the busiest bin, not 1/8x .. 8x")
    a = ap.parse_args(argv)
    d = from_plot_json(a.data)
    r = clean(dict(panels=d["panels"], cmap=a.cmap, scale=a.scale, quantity=a.quantity, bin_deg=a.bin_deg, dpi=a.dpi,
                   width_mm=a.width_mm, theme=a.theme, title=a.title, sym=d.get("sym", ""), caption=not a.no_caption, full=a.full_range,
                   format=a.out.rsplit(".", 1)[-1].lower()))
    data = render(**r)
    with open(a.out + ".tmp", "wb") as f:
        f.write(data)
    from .pathmap import replace
    replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
