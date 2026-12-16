# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every saved figure as data: `x.png` gets `x.plot.json`, from which the dashboard draws the same figure as an
interactive plot (zoom, hover, pan). Written by plotstyle.themed for the default theme, read from the matplotlib
figure itself after the figure function has drawn it, so no figure function needs its own export.

Format (version 2): {"version", "width", "height" (inches), "texts": figure-level texts, "panels": [...]} with per
panel (one matplotlib Axes) its position in figure fractions [x0, y0, x1, y1], title, axis labels, limits, scales,
explicit ticks (positions and labels: resolution axes label 1/A positions in A), and its marks:
    lines     x, y, color, width, dash, marker, size, label, alpha[, step: pre / mid / post; open, edge, ew: hollow markers
              with that outline]; a limit across the panel
              (axvline / axhline) has yfrac / xfrac: that side is a fraction of the panel, not data (version 1 did not say
              so). Step histograms and outlines of areas (stairs, histtype="step") are lines too
    scatter   x, y, colors (one or per point), sizes (one or per point), marker, label[, open: drawn as an outline;
              edge, ew: the colour and width of the line round the marker]
    bars      x, y (bottom), w, h, color, horiz: true for horizontal bars (barh: the value is the width); hatch / edge of
              a bar drawn as an outline with hatching (alpha 0)
    fills     polygons (fill_between, filled shapes) x, y, color, alpha
    segments  line collections (tracks) and outlines of shapes (circles round picks), one entry per colour, as x / y
              lists with None between the pieces
    images    a downsampled PNG (data URI) with its extent, plus the values (z) of small images for hover
    texts     notes in axes fractions or data coordinates; dx, dy: points beside that place (annotate)
A panel with a mark none of these describes is kept as a picture (raster), so that no mark is missing.
A twin axes (twinx) has "twin": the index of the panel whose x axis it shares, and "yside": "right".
A figure with angular distributions has "angdist": {sym, whole (nothing but these maps), panels: [{label, n, counts}]},
the particles per equal-solid-angle bin (rot x cos tilt, angdist.py) of each map.
Large series are thinned (lines to 4,000 points, scatters to 20,000).
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
import base64
import io
import json
import math
import os

import numpy as np
from . import pathmap

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

MAX_LINE, MAX_SCATTER, MAX_IMAGE, MAX_Z = 4000, 20000, 640, 160


def _hex(c) -> str | None:
    from matplotlib.colors import to_hex
    try:
        return to_hex(c, keep_alpha=False)
    except (ValueError, TypeError):
        return None


def _num(a, n_max: int):
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        a = a[None]
    step = max(1, int(math.ceil(len(a) / n_max)))
    a = a[::step]
    # seven figures, not six decimals: values of 1e-6 on a logarithmic axis kept one figure
    return [(round(v, 6) if abs(v) >= 1 or v == 0 else float(f"{v:.7g}")) if math.isfinite(v) else None for v in a.tolist()]


def _thin(n: int, n_max: int) -> slice:
    return slice(None, None, max(1, int(math.ceil(n / n_max))))


def _png(rgba: np.ndarray) -> str:
    from PIL import Image
    a = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    # Opaque grayscale panels need one sample per pixel. Check the actual
    # display bytes so even a single coloured or translucent pixel survives.
    if (a.ndim == 3 and a.shape[-1] == 4 and (a[..., 3] == 255).all()
            and np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
        a = np.ascontiguousarray(a[..., 0])
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _hover_values(z: np.ndarray) -> list:
    """Match Python round(v, 5) for the dashboard heatmap."""
    # Below 2**52 every half integer is representable. Scaling can
    # round onto a tie but cannot cross one. Resolve ties and large
    # values with the original scalar operation.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scaled = z * 100000.
        nearest = np.rint(scaled)
        special = ~(np.abs(scaled) < 2**52) | (np.abs(scaled - nearest) == .5)
        rows = (nearest / 100000.).tolist()
    for i, j in zip(*special.nonzero()):
        v = float(z[i, j])
        rows[i][j] = round(v, 5) if math.isfinite(v) else None
    return rows


def _image(im) -> dict | None:
    arr = im.get_array()
    if arr is None:
        return None
    arr = np.ma.asarray(arr)
    h, w = arr.shape[:2]
    f = max(1, int(math.ceil(max(h, w) / MAX_IMAGE)))
    sub = arr[::f, ::f]
    lower = getattr(im, "origin", "upper") == "lower"   # rows drawn bottom-up: the PNG holds them as seen
    if sub.ndim == 2:
        rgba = np.asarray(im.to_rgba(sub), float)    # its own colormap and limits
        out = dict(src=_png(rgba[::-1] if lower else rgba), shape=[h, w])
        if max(h, w) <= MAX_Z:                       # small (heatmaps): the values too, for hover
            z = np.asarray(arr.filled(np.nan), float)
            out["z"] = _hover_values(z)
            clim = im.get_clim()
            out["clim"] = [float(clim[0]), float(clim[1])]
    else:
        rgba = np.asarray(sub, float)
        if rgba.max() > 1.5:
            rgba = rgba / 255.0
        if rgba.shape[-1] == 3:
            rgba = np.concatenate([rgba, np.ones(rgba.shape[:2] + (1,))], -1)
        out = dict(src=_png(rgba[::-1] if lower else rgba), shape=[h, w])
    ext = im.get_extent()                              # left, right, bottom, top in data coordinates
    out.update(extent=[float(e) for e in ext], origin=getattr(im, "origin", "upper"))
    return out


def _quiver_segments(q, max_arrows: int = 3000):
    """A quiver's arrows as line segments in data coordinates (shaft and a two-stroke head; None-separated), for
    arrows given in data units (angles="xy", scale_units="xy", as the frame-warp fields are drawn): a Quiver is a
    PolyCollection whose paths are in arrow units, so as a plain fill it drew nothing. Other quivers: None (left out,
    as before)."""
    if getattr(q, "scale_units", None) != "xy" or getattr(q, "angles", None) != "xy" or not q.scale:
        return None
    X, Y = np.ravel(np.asarray(q.X, float)), np.ravel(np.asarray(q.Y, float))
    U, V = np.ravel(np.ma.filled(q.U, np.nan)), np.ravel(np.ma.filled(q.V, np.nan))
    dx, dy = U / float(q.scale), V / float(q.scale)
    xs, ys = [], []
    for i in _thin_idx(len(X), max_arrows):
        x0, y0, ex, ey = X[i], Y[i], dx[i], dy[i]
        if not np.all(np.isfinite([x0, y0, ex, ey])):
            continue
        x1, y1 = x0 + ex, y0 + ey
        L = float(np.hypot(ex, ey))
        xs += [round(x0, 3), round(x1, 3), None]
        ys += [round(y0, 3), round(y1, 3), None]
        if L > 0:
            h, ang = 0.3 * L, np.arctan2(ey, ex)
            for t in (ang + np.pi - 0.45, ang + np.pi + 0.45):
                xs += [round(x1, 3), round(x1 + h * np.cos(t), 3), None]
                ys += [round(y1, 3), round(y1 + h * np.sin(t), 3), None]
    return (xs, ys) if xs else None


def _thin_idx(n: int, cap: int):
    return range(n) if n <= cap else np.linspace(0, n - 1, cap).astype(int)


class _Undescribed(Exception):
    """A mark the format has no entry for: the panel is kept as a picture."""


def _sides(artist, ax) -> tuple[bool, bool]:
    """Whether an artist's x and y are data coordinates (axvline: x is, y is a fraction of the panel)."""
    try:
        in_x, in_y = artist.get_transform().contains_branch_seperately(ax.transData)
        return bool(in_x), bool(in_y)
    except (ValueError, AttributeError):
        return True, True


def _dash(ls) -> str:
    """A patch's or a collection's line style as a line's: "-" or "--"."""
    if isinstance(ls, (list, tuple)):
        return "--" if len(ls) > 1 and ls[1] is not None and len(np.atleast_1d(ls[1])) else "-"
    return {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}.get(str(ls), str(ls))


def _marker(path) -> str:
    """The marker whose outline a scatter was drawn with ("o" when it is none of the usual ones)."""
    from matplotlib.markers import MarkerStyle
    for m in "osDd^v<>x+X*P":
        ms = MarkerStyle(m)
        v = ms.get_path().transformed(ms.get_transform()).vertices
        if v.shape == path.vertices.shape and np.allclose(v, path.vertices, atol=1e-6):
            return m
    return "o"


def _seen(c) -> bool:
    """A colour that is drawn at all ("none" has alpha 0)."""
    return c is not None and len(c) > 3 and float(c[3]) > 0


class _Outlines:
    """Outlines (circles round picks) gathered into one segments entry per colour, width, dash and alpha."""

    def __init__(self):
        self.by = {}

    def add(self, polys, color, width, dash, alpha, label=""):
        e = self.by.setdefault((_hex(color), round(float(width), 2), dash, alpha, label), ([], []))
        for v in polys:
            v = np.asarray(v, float)[_thin(len(v), MAX_LINE)]
            e[0].extend([round(q, 4) for q in v[:, 0].tolist()] + [None])
            e[1].extend([round(q, 4) for q in v[:, 1].tolist()] + [None])

    def entries(self):
        return [dict(x=x, y=y, color=c, width=w, alpha=a, **({"dash": d} if d != "-" else {}), **({"label": lb} if lb else {}))
                for (c, w, d, a, lb), (x, y) in self.by.items() if x]


# a curve (circle) is flattened at this many units across its own size, whatever its size in data units
_FLAT = 200.0


def _polygons(path):
    """A path in data coordinates as polygons, its curves flattened finely for its own size."""
    from matplotlib.transforms import Affine2D
    v = path.vertices[np.isfinite(path.vertices).all(1)]
    if not len(v):
        return []
    k = _FLAT / max(float(np.ptp(v, 0).max()), 1e-12)
    t = Affine2D().scale(k)
    return [np.asarray(q, float) / k for q in path.to_polygons(t, closed_only=False) if len(q)]


def _patch(r, ax, p, outlines):
    """A patch that is not a rectangle: circles, polygons, step histograms."""
    from matplotlib.patches import Polygon, StepPatch
    if _sides(r, ax) != (True, True):
        raise _Undescribed(type(r).__name__)
    lab = r.get_label() or ""
    lab = "" if lab.startswith("_") else lab
    polys = _polygons(r.get_path().transformed(r.get_patch_transform()))
    fc, ec = r.get_facecolor(), r.get_edgecolor()
    filled = r.get_fill() and _seen(fc)
    if filled:
        for v in polys:
            p["fills"].append(dict(x=_num(v[:, 0], MAX_LINE), y=_num(v[:, 1], MAX_LINE), color=_hex(fc),
                                   alpha=round(float(fc[3]), 3), label=lab))
    if not _seen(ec) or not r.get_linewidth() or (filled and _hex(ec) == _hex(fc)):
        return
    a = round(float(ec[3]), 3)
    if isinstance(r, (Polygon, StepPatch)) and not filled and not ax.images:      # a curve with values to point at
        for v in polys:
            p["lines"].append(dict(x=_num(v[:, 0], MAX_LINE), y=_num(v[:, 1], MAX_LINE), color=_hex(ec),
                                   width=float(r.get_linewidth()), dash=_dash(r.get_linestyle()), marker="None", size=0.0,
                                   alpha=a if a < 1 else None, label=lab))
    else:
        outlines.add(polys, ec, r.get_linewidth(), _dash(r.get_linestyle()), a if a < 1 else None, lab)


def _paths(col, ax, p, outlines, lab):
    """A collection of shapes in data coordinates (fill_between, PatchCollection): each path with its own colours."""
    from matplotlib.transforms import IdentityTransform
    off = np.asarray(col.get_offsets(), float).reshape(-1, 2)
    if _sides(col, ax) != (True, True) or np.any(off) or (len(col.get_transforms()) and
            not isinstance(col.get_transforms(), IdentityTransform)):
        raise _Undescribed(type(col).__name__)
    fc, ec = col.get_facecolor(), col.get_edgecolor()
    lw, ls = np.atleast_1d(col.get_linewidths()), col.get_linestyles()
    for k, path in enumerate(col.get_paths()[:5000]):
        f = fc[k % len(fc)] if len(fc) else None
        e = ec[k % len(ec)] if len(ec) else None
        polys = _polygons(path)
        if _seen(f):
            for v in polys:
                p["fills"].append(dict(x=_num(v[:, 0], MAX_LINE), y=_num(v[:, 1], MAX_LINE), color=_hex(f),
                                       alpha=float(f[3]), label=lab))
        w = float(lw[k % len(lw)]) if len(lw) else 0.0
        if _seen(e) and w > 0 and not (_seen(f) and _hex(e) == _hex(f)):
            a = round(float(e[3]), 3)
            outlines.add(polys, e, w, _dash(ls[k % len(ls)]) if len(ls) else "-", a if a < 1 else None, lab)


def _axes(ax, fig) -> dict:
    from matplotlib.collections import LineCollection, PatchCollection, PathCollection, PolyCollection
    from matplotlib.container import BarContainer
    from matplotlib.quiver import Quiver
    from matplotlib.contour import ContourSet
    from matplotlib.image import AxesImage
    from matplotlib.patches import Rectangle
    from matplotlib.text import Annotation, Text
    bb = ax.get_position()
    p = dict(pos=[round(bb.x0, 4), round(bb.y0, 4), round(bb.x1, 4), round(bb.y1, 4)],
             title=ax.get_title("left") or ax.get_title("center") or ax.get_title("right"),
             xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel(), xscale=ax.get_xscale(), yscale=ax.get_yscale(),
             xlim=[float(v) for v in ax.get_xlim()], ylim=[float(v) for v in ax.get_ylim()],
             axis_on=bool(ax.axison), lines=[], scatter=[], bars=[], fills=[], segments=[], images=[], texts=[],
             aspect="auto" if ax.get_aspect() == "auto" else "equal")   # auto: a heatmap stretched to its panel
    if ax.yaxis.get_label_position() == "right" or ax.yaxis.get_ticks_position() == "right":
        p["yside"] = "right"
    if not ax.xaxis.get_visible():
        p["xaxis_off"] = True
    for k, get_t, get_l in (("x", ax.get_xticks, ax.get_xticklabels), ("y", ax.get_yticks, ax.get_yticklabels)):
        try:
            t = [float(v) for v in get_t()]
            lab = [x.get_text() for x in get_l()]
            if lab and any(lab) and len(lab) == len(t):
                p[k + "ticks"] = dict(v=t, text=lab)
            elif not t or not any(lab):                # no ticks on purpose (a picture): none are made up
                p[k + "ticks"] = dict(v=[], text=[])
        except Exception:                          # noqa: BLE001 - ticks are cosmetic
            pass
    if ax.axison and not any(sp.get_visible() for sp in ax.spines.values()):
        p["frame_off"] = True
    p["grid_y"] = any(l.get_visible() for l in ax.yaxis.get_gridlines())
    from matplotlib.colors import to_rgba
    # Successive curves often share the frequency axis. Compare bytes to
    # preserve signed zero and limit the cache to one displayed axis.
    last_grid = None
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if x.size == 0:
            continue
        lab = ln.get_label()
        in_x, in_y = _sides(ln, ax)
        if type(ln).__name__ == "AxLine" or not (in_x or in_y):
            raise _Undescribed(type(ln).__name__)
        step = str(ln.get_drawstyle())
        mk = {}
        if str(ln.get_marker()) not in ("None", "", " ", "none", "x", "+") and not _seen(to_rgba(ln.get_markerfacecolor())):
            mk = dict(open=True, edge=_hex(ln.get_markeredgecolor()), ew=float(ln.get_markeredgewidth()))
        g = ln.get_gid()                             # ("hover:a|b|...": what each point says on hover, in its own words)
        says = str(g)[6:].split("|") if isinstance(g, str) and g.startswith("hover:") else None
        grid = x[_thin(len(x), MAX_LINE)].tobytes()
        if grid != last_grid:
            last_grid, labels = grid, _num(x, MAX_LINE)
        p["lines"].append(dict(x=labels, y=_num(y, MAX_LINE), color=_hex(ln.get_color()),
                               **({"says": says} if says and len(says) == x.size <= MAX_LINE else {}),
                               width=float(ln.get_linewidth()), dash=str(ln.get_linestyle()),
                               marker=str(ln.get_marker()), size=float(ln.get_markersize()),
                               alpha=ln.get_alpha(), label="" if lab.startswith("_") else lab, **mk,
                               **({"yfrac": True} if not in_y else {}), **({"xfrac": True} if not in_x else {}),
                               **({"step": step[6:] or "pre"} if step.startswith("steps") else {})))
    outlines = _Outlines()
    for col in ax.collections:
        if not col.get_visible():
            continue
        lab = col.get_label() or ""
        lab = "" if lab.startswith("_") else lab
        if isinstance(col, PathCollection):
            off = np.asarray(col.get_offsets(), float)
            if not len(off):
                continue
            sl = _thin(len(off), MAX_SCATTER)
            fc = col.get_facecolors()
            hollow = not len(fc) or not any(_seen(c) for c in fc)      # facecolors="none", and x / + (strokes only)
            if hollow:
                fc = col.get_edgecolors()
            colors = [_hex(c) for c in fc[sl]] if len(fc) > 1 else [_hex(fc[0])] if len(fc) else [None]
            sizes = np.atleast_1d(col.get_sizes())
            sizes = sizes[sl] if len(sizes) == len(off) and len(set(sizes.tolist())) > 1 else sizes[:1]
            arr = col.get_array()
            entry = dict(x=_num(off[sl, 0], MAX_SCATTER), y=_num(off[sl, 1], MAX_SCATTER), colors=colors,
                         sizes=[round(float(s), 3) for s in sizes], label=lab, alpha=col.get_alpha(),
                         marker=_marker(col.get_paths()[0]) if len(col.get_paths()) else "o",
                         **({"open": True} if hollow else {}))
            ec, lw = col.get_edgecolors(), np.atleast_1d(col.get_linewidths())
            if len(ec) and _seen(ec[0]) and len(lw) and lw[0] > 0 and (hollow or _hex(ec[0]) != _hex(fc[0])):
                entry.update(edge=_hex(ec[0]), ew=round(float(lw[0]), 2))      # (a ring round the marker, a stroke's width)
            if arr is not None and len(arr) == len(off):
                entry["values"] = _num(np.asarray(arr)[sl], MAX_SCATTER)
            p["scatter"].append(entry)
        elif isinstance(col, ContourSet) and not col.filled:
            # contour lines (a mask outline on a section): one segment list per level (left
            # out, Sharpen's "mask outline" sections come without the outline)
            ec = col.get_edgecolor()
            for k, path in enumerate(col.get_paths()):
                xs, ys = [], []
                for poly in path.to_polygons(closed_only=False):
                    poly = np.asarray(poly, float)[_thin(len(poly), MAX_LINE)]
                    xs += [round(v, 3) for v in poly[:, 0].tolist()] + [None]
                    ys += [round(v, 3) for v in poly[:, 1].tolist()] + [None]
                if xs:
                    c = ec[k] if len(ec) > k else (ec[0] if len(ec) else None)
                    p["segments"].append(dict(x=xs, y=ys, color=_hex(c) if c is not None else None,
                                              width=float(np.atleast_1d(col.get_linewidths())[0]), alpha=col.get_alpha()))
        elif isinstance(col, LineCollection):
            segs, cs = col.get_segments(), col.get_colors()
            lw, ls = np.atleast_1d(col.get_linewidths()), col.get_linestyles()
            if _sides(col, ax) != (True, True):
                raise _Undescribed(type(col).__name__)
            own = _Outlines()
            for k in _thin_idx(len(segs), 3000):
                v = np.asarray(segs[k], float).reshape(-1, 2)      # (an error bar of a NaN value: no points)
                if len(v):
                    own.add([v], cs[k % len(cs)] if len(cs) else None, lw[k % len(lw)], _dash(ls[k % len(ls)]),
                            col.get_alpha(), lab)
            p["segments"] += own.entries()
        elif isinstance(col, Quiver):
            seg = _quiver_segments(col)
            if seg is not None:
                fc = col.get_facecolors()
                p["segments"].append(dict(x=seg[0], y=seg[1], color=_hex(fc[0]) if len(fc) else None,
                                          width=1.4, alpha=col.get_alpha()))
        elif isinstance(col, (PolyCollection, PatchCollection)):
            _paths(col, ax, p, outlines, lab)
        else:
            raise _Undescribed(type(col).__name__)
    for r in ax.patches:
        if r.get_visible() and not isinstance(r, Rectangle):
            _patch(r, ax, p, outlines)
    p["segments"] += outlines.entries()
    rects = [r for r in ax.patches if isinstance(r, Rectangle) and r.get_visible()]
    if rects:
        horiz = {id(r) for c in ax.containers if isinstance(c, BarContainer) and c.orientation == "horizontal"
                 for r in c.patches}
        # an unfilled rectangle (a frame round a picture, a box on a micrograph) keeps its edge colour and outline=True;
        # a filled one its face colour and alpha (a shaded band: drawn opaque without it)
        def _bar(r):
            d = dict(x=round(float(r.get_x()), 6), y=round(float(r.get_y()), 6), w=round(float(r.get_width()), 6),
                     h=round(float(r.get_height()), 6))
            if not r.get_fill():
                return dict(d, color=_hex(r.get_edgecolor()), outline=True, lw=round(float(r.get_linewidth()), 2))
            fc = r.get_facecolor()
            a = fc[3] if len(fc) > 3 else 1.0          # (the bar's own alpha is in it; "none" is 0)
            ec = r.get_edgecolor()
            edge = dict(edge=_hex(ec), elw=round(float(r.get_linewidth()), 2)) if a == 0 and _seen(ec) else {}
            if r.get_hatch():
                edge = dict(edge=_hex(ec), elw=round(float(r.get_linewidth()), 2), hatch=True)
            # axvspan / axhspan: one side in axes fractions (yfrac: y 0-1 is the panel's height, not data)
            in_x, in_y = _sides(r, ax)
            return dict(d, color=_hex(fc), **({"alpha": round(float(a), 3)} if a < 1 else {}), **edge,
                        **({"yfrac": True} if in_x and not in_y else {}), **({"xfrac": True} if in_y and not in_x else {}),
                        **({"horiz": True} if id(r) in horiz else {}))
        p["bars"] = [_bar(r) for r in rects[:5000]]
    for im in ax.get_images():
        if isinstance(im, AxesImage) and im.get_visible():
            d = _image(im)
            if d:
                p["images"].append(d)
    for t in ax.texts:
        if not isinstance(t, Text) or not t.get_visible() or not t.get_text().strip():
            continue
        x, y = t.get_position()
        beside = {}
        if isinstance(t, Annotation):                  # its position is beside a point: the point and the distance
            frac = t.xycoords == "axes fraction"
            if t.xycoords not in ("data", "axes fraction") or t.arrow_patch is not None:
                raise _Undescribed("annotation")
            if t.anncoords == "offset points":
                beside, (x, y) = dict(dx=float(x), dy=float(y)), t.xy
            elif t.anncoords != t.xycoords:
                raise _Undescribed("annotation")
        else:
            frac = t.get_transform() == ax.transAxes
            if not frac and _sides(t, ax) != (True, True):
                raise _Undescribed("text")
        p["texts"].append(dict(text=t.get_text(), x=float(x), y=float(y), ref="axes" if frac else "data", **beside,
                               color=_hex(t.get_color()), size=float(t.get_fontsize()), ha=t.get_ha(), va=t.get_va(),
                               **({"rotation": float(t.get_rotation())} if t.get_rotation() else {})))
    leg = ax.get_legend()
    p["legend"] = _legend(leg, fig) if leg is not None and leg.get_visible() else None
    return p


def _legend(leg, fig) -> dict | None:
    """A legend as its title, entries (label, colour, line or patch) and its box in figure fractions."""
    try:
        renderer = fig.canvas.get_renderer()
        bb = leg.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        items = []
        handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
        for h, t in zip(handles, leg.get_texts()):
            c = None
            for get in ("get_color", "get_facecolor", "get_edgecolor"):
                if hasattr(h, get):
                    v = getattr(h, get)()
                    c = _hex(v[0] if isinstance(v, np.ndarray) and v.ndim == 2 and len(v) else v)
                    if c:
                        break
            line = hasattr(h, "get_linestyle") and hasattr(h, "get_marker")
            mk = str(h.get_marker()) if line else ""
            bare = line and str(h.get_linestyle()) in ("None", "none", "", " ")
            kind = "marker" if bare or (not line and hasattr(h, "get_offsets")) else "line" if line or hasattr(h, "get_segments") else "area"
            dash = _dash(h.get_linestyle()) if line and not bare else "-"
            items.append(dict(label=t.get_text(), color=c, kind=kind, **({"dash": dash} if dash != "-" else {}),
                              **({"marker": mk} if bare and mk not in ("None", "none", "", " ") else {})))
        title = leg.get_title().get_text() if leg.get_title() else ""
        return dict(title=title, items=items, box=[round(bb.x0, 4), round(bb.y0, 4), round(bb.x1, 4), round(bb.y1, 4)])
    except Exception:                                # noqa: BLE001 - a legend that cannot be read is left out
        return None


def figure_spec(fig) -> dict:
    _RENDER.clear()
    out = dict(version=2, width=float(fig.get_figwidth()), height=float(fig.get_figheight()),
               background=_hex(fig.get_facecolor()), texts=[], panels=[])
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            x, y = t.get_position()
            out["texts"].append(dict(text=t.get_text(), x=float(x), y=float(y), color=_hex(t.get_color()),
                                     size=float(t.get_fontsize()), weight=str(t.get_fontweight())))
    shown = []                                       # the axes behind out["panels"], in order
    for k, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        shown.append(ax)
        try:
            if _needs_raster(ax):                    # map projections, meshes, colour bars: a picture of the panel
                r = _raster(ax, fig)
                if r:
                    out["panels"].append(r)
                    continue
            try:
                p = _axes(ax, fig)
            except _Undescribed:
                p = _raster(ax, fig)
                if not p:
                    raise
                out["panels"].append(p)
                continue
            for o in fig.axes[:k]:                   # a twin (twinx): drawn on the x axis of the one it overlays
                if o.get_visible() and ax.get_shared_x_axes().joined(ax, o) and \
                        np.allclose(o.get_position().bounds, ax.get_position().bounds):
                    p["twin"] = shown.index(o) if o in shown else None
                    break
            out["panels"].append(p)
        except Exception as e:                       # noqa: BLE001 - one odd panel must not lose the others
            out["panels"].append(dict(error=f"{type(e).__name__}: {e}"))
    maps = getattr(fig, "_celeris_angdist", None)    # angular distributions (angdist.sky_axes): the counts per
    if maps:                                         # equal-area bin, drawn again by web/angdist.js and angdist.render
        out["angdist"] = dict(getattr(fig, "_celeris_angdist_meta", None) or dict(sym="", whole=False), panels=list(maps))
    return out


def _clean(o):
    """NaN / inf -> None (JSON has neither), numpy scalars -> Python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _needs_raster(ax) -> bool:
    from matplotlib.collections import QuadMesh
    from matplotlib.contour import ContourSet
    if ax.name != "rectilinear":                     # aitoff / hammer / polar
        return True
    if any(isinstance(c, QuadMesh) for c in ax.collections):
        return True
    if any(isinstance(c, ContourSet) for c in getattr(ax, "containers", [])):
        return True
    return hasattr(ax, "_colorbar") or ax.get_label() == "<colorbar>"


_RENDER = {}


def _rendered(fig):
    """(RGBA buffer, renderer) of fig drawn once at its own dpi (the canvas savefig leaves may be at another dpi)."""
    key = id(fig)
    if key not in _RENDER:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        c = FigureCanvasAgg(fig)
        c.draw()
        _RENDER.clear()
        _RENDER[key] = (np.asarray(c.buffer_rgba()).copy(), c.get_renderer())
    return _RENDER[key]


def _panel_buffer(ax: Axes, fig: Figure) -> tuple[np.ndarray, np.ndarray]:
    # Only opt in for a fixed layout where the entire crop (including
    # labels) is on the figure background, clear of all other artists.
    if id(fig) not in _RENDER and getattr(ax, "_celeris_isolated", False):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        try:
            renderer = FigureCanvasAgg(fig).get_renderer()
            fig.patch.draw(renderer)
            ax.draw(renderer)
            return np.asarray(renderer.buffer_rgba()), renderer
        except Exception:  # Retain the full draw for other Matplotlib versions.
            pass
    return _rendered(fig)


def _raster(ax, fig) -> dict | None:
    """The panel (with its tick labels and title) cut out of the rendered figure, placed where it was."""
    try:
        buf, renderer = _panel_buffer(ax, fig)
        bb = ax.get_tightbbox(renderer)
        H, W = buf.shape[:2]
        x0, x1 = max(0, int(bb.x0)), min(W, int(np.ceil(bb.x1)))
        y0, y1 = max(0, int(H - bb.y1)), min(H, int(np.ceil(H - bb.y0)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        crop = buf[y0:y1, x0:x1].astype(np.float32) / 255.0
        return dict(raster=_png(crop), pos=[round(x0 / W, 4), round(1 - y1 / H, 4), round(x1 / W, 4), round(1 - y0 / H, 4)])
    except Exception:                                # noqa: BLE001
        return None


def json_path(png_path: str) -> str:
    return os.path.splitext(png_path)[0] + ".plot.json"


def _encode(spec: dict) -> str:
    """Use the C encoder directly for finite figures, including large lists of hover values."""
    def scalar(o: Any) -> object:
        if isinstance(o, (np.integer, np.bool_, np.floating)):
            return _clean(o)
        return None

    try:
        return json.dumps(spec, separators=(",", ":"), allow_nan=False, default=scalar)
    except ValueError:
        # Native NaN and infinities bypass the default hook.
        return json.dumps(_clean(spec), separators=(",", ":"), allow_nan=False, default=lambda o: None)


def write(fig, png_path: str):
    """fig's data next to its PNG (a failure is silent: the PNG is the figure; the JSON only makes it interactive)."""
    try:
        text = _encode(figure_spec(fig))
        tmp = json_path(png_path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        pathmap.replace(tmp, json_path(png_path))
    except Exception:                                # noqa: BLE001
        pass
