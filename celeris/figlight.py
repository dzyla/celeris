# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A job's figure in the light theme for printed and shared reports (jobreport.py), from what the job wrote.

Jobs write their figures in the dark theme only (plotstyle.THEMES; x.light.png exists only for jobs run with
CELERIS_THEMES=dark,light), and the data behind each figure as x.plot.json (figjson). `light_png(png)` returns, in
this order:

    1. x.light.png when the job wrote one (the figure function's own light drawing);
    2. the figure drawn again from x.plot.json by `redraw` in the light theme: the same panels at the same places with
       the same titles, ticks, lines, bars, scatters, fills, images, texts and legends, every colour of the dark
       theme's palette swapped for the light theme's (plotstyle._TOKENS: series i -> series i, ink -> ink, density and
       diverging ramps position by position). Pictures inside panels: grey images (projections, micrographs, class
       averages) are kept as they are; coloured ones (colour maps) and the panels figjson keeps only as a picture of
       the dark rendering (map projections such as the angular distribution, meshes, colour bars) get `recolour`:
       lightness inverted with hue and saturation kept, white-balanced so the dark background becomes the paper -
       light text becomes dark text, the dark density ramp the light one, the diverging ramp keeps blue / red ends
       about a light middle. (Matching pixels to the palette's segments was tried first: colour bars drawn with
       transparency over the background fell between segments and came out patchy);
    3. None: no light version (a PNG without plot data: the caller shows the dark PNG and says so).

Nothing here changes a job's files: the result is PNG bytes.
"""
from __future__ import annotations

import base64
import io
import json
import os

import numpy as np

# light page background of reports (pure white prints cleaner than the theme's off-white surface)
PAPER = "#ffffff"


def _rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def _hex(c) -> str:
    c = np.clip(np.asarray(c, np.float32), 0, 255).round().astype(int)
    return "#%02x%02x%02x" % tuple(c)


def _pairs() -> dict:
    """{dark hex: light hex} of every named colour of the two themes."""
    from .plotstyle import _TOKENS
    d, l = _TOKENS["dark"], _TOKENS["light"]
    out = {}
    for k in ("surface", "plane", "well", "ink", "ink2", "ink3", "line", "grid", "axis", "accent"):
        out[d[k]] = l[k]
    for k in ("series", "ramp", "diverging"):
        for a, b in zip(d[k], l[k]):
            out.setdefault(a, b)
    for k, v in d["kind"].items():
        out.setdefault(v, l["kind"][k])
    for k in ("surface", "plane"):
        out[d[k]] = PAPER
    return {a.lower(): b.lower() for a, b in out.items()}


_PAIRS = None


def colour(c) -> str | None:
    """A colour of the dark figure in the light theme: its token's light colour; a light grey (text drawn for a dark
    background) -> the light theme's ink of the same weight; any other colour as it is."""
    global _PAIRS
    if c is None:
        return None
    if _PAIRS is None:
        _PAIRS = _pairs()
    c = str(c).lower()
    if c in _PAIRS:
        return _PAIRS[c]
    try:
        v = _rgb(c)
    except (ValueError, IndexError):
        return c
    from .plotstyle import _TOKENS
    lum, chroma = float(v.mean()), float(v.max() - v.min())
    if chroma < 24 and lum > 150:                 # white / light grey ink on dark: dark ink on light
        return _TOKENS["light"]["ink"] if lum > 215 else _TOKENS["light"]["ink2"]
    if chroma < 16 and lum < 70:                  # near-black fills (panels, wells): the light well
        return _TOKENS["light"]["well"]
    return c


# ------------------------------------------------------------------------------------------- pixel recolouring
def recolour(rgb: np.ndarray) -> np.ndarray:
    """rgb (h, w, 3) uint8 drawn on the dark theme -> the light theme: lightness inverted with hue and saturation kept
    (HSL: L -> 1 - L, which is rgb + (1 - 2 L) per pixel), then white-balanced so that the dark background becomes the
    paper. Light text on dark becomes dark text on light, the dark density ramp (dark = few) a light one, the diverging
    ramp keeps blue below / red above with a light middle - the light theme's own conventions."""
    x = rgb.astype(np.float32) / 255.0
    L = (x.max(-1, keepdims=True) + x.min(-1, keepdims=True)) / 2
    y = x + (1 - 2 * L)
    from .plotstyle import _TOKENS
    bg = _rgb(_TOKENS["dark"]["surface"]) / 255.0
    lb = (bg.max() + bg.min()) / 2
    white = np.clip(bg + (1 - 2 * lb), 1e-3, 1)                 # where the background went
    y = y * (_rgb(PAPER) / 255.0) / white
    return (np.clip(y, 0, 1) * 255).round().astype(np.uint8)


def _decode(uri: str) -> np.ndarray:
    from PIL import Image
    raw = base64.b64decode(uri.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))


def _image_light(rgba: np.ndarray) -> np.ndarray:
    """An image drawn inside a panel: grey (data: projections, sections, micrographs) kept as it is, a coloured one
    (a colour map) recoloured as the raster panels."""
    rgb = rgba[..., :3].astype(np.int16)
    vis = rgba[..., 3] > 0
    chroma = rgb.max(-1) - rgb.min(-1)
    if not vis.any() or float((chroma[vis] > 20).mean()) < 0.05:
        return rgba
    out = rgba.copy()
    out[..., :3] = recolour(rgba[..., :3])
    return out


# ------------------------------------------------------------------------------------------- the figure again
def _dash(d: str) -> str:
    d = str(d or "-")
    return {"None": "None", "solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}.get(d, d if d in ("-", "--", ":", "-.") else "-")


def _marker(m: str):
    m = str(m or "None")
    return None if m in ("None", "none", "", " ") else m


def _xy(v):
    return np.array([np.nan if x is None else x for x in v], float)


def limit_of(ln: dict, version: int = 2) -> str | None:
    """The axis a line across the whole panel stands on ("x": axvline, "y": axhline), None for a curve; web/plots.js
    limitOf is the same rule. Version 1 did not mark them: there a two-point line from 0 to 1 on the other side."""
    if ln.get("yfrac"):
        return "x"
    if ln.get("xfrac"):
        return "y"
    x, y = list(ln.get("x") or ()), list(ln.get("y") or ())
    if version >= 2 or len(x) != 2 or len(y) != 2:
        return None
    if y == [0, 1] and x[0] == x[1] and x[0] is not None:
        return "x"
    if x == [0, 1] and y[0] == y[1] and y[0] is not None:
        return "y"
    return None


def _bar(b: dict, ax, colour, T):
    """A bar, a shaded band (one side in panel fractions) or a frame, in the light theme."""
    from matplotlib.patches import Rectangle
    if b.get("outline") or b.get("edge"):
        kw = dict(fill=False, ec=colour(b.get("edge") or b.get("color")) or T.ink3, lw=b.get("elw") or b.get("lw") or 1.0,
                  hatch="////" if b.get("hatch") else None)
    else:
        kw = dict(fc=colour(b.get("color")) or T.series[0], ec="none", lw=0, alpha=b.get("alpha"))
    if b.get("yfrac") or b.get("xfrac"):
        kw["transform"] = ax.get_xaxis_transform() if b.get("yfrac") else ax.get_yaxis_transform()
    return Rectangle((b["x"], b["y"]), b["w"], b["h"], **kw)


def redraw(spec: dict, dpi: int = 150) -> bytes:
    """A figjson spec drawn again in the light theme on white: PNG bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from . import plotstyle as ps
    with ps._lock:
        try:
            ps.apply("light")
            T = ps.T
            W, H = float(spec.get("width") or 8), float(spec.get("height") or 4)
            fig = plt.figure(figsize=(W, H), facecolor=PAPER)
            axes = []
            for p in spec.get("panels") or []:
                if "error" in p or "pos" not in p:
                    axes.append(None)
                    continue
                x0, y0, x1, y1 = p["pos"]
                if "raster" in p:                       # a picture of the dark panel: recoloured
                    ax = fig.add_axes([x0, y0, max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)])
                    rgba = _decode(p["raster"])
                    ax.imshow(recolour(rgba[..., :3]), aspect="auto", interpolation="lanczos")
                    ax.set_axis_off()
                    axes.append(ax)
                    continue
                twin = p.get("twin")
                ax = fig.add_axes([x0, y0, max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)],
                                  sharex=axes[twin] if isinstance(twin, int) and 0 <= twin < len(axes) and axes[twin] is not None else None)
                axes.append(ax)
                if twin is not None:
                    ax.patch.set_alpha(0)
                ax.set_facecolor("none")
                try:
                    ax.set_xscale(p.get("xscale") or "linear")
                    ax.set_yscale(p.get("yscale") or "linear")
                except ValueError:
                    pass
                for im in p.get("images") or []:
                    try:
                        a = _image_light(_decode(im["src"]))
                        ax.imshow(a, extent=im.get("extent"), origin="upper", aspect=p.get("aspect") or "auto",
                                  interpolation="lanczos" if max(a.shape[:2]) > 64 else "nearest")
                    except Exception:                   # noqa: BLE001 - one picture must not lose the figure
                        pass
                for f in p.get("fills") or []:
                    ax.fill(_xy(f["x"]), _xy(f["y"]), color=colour(f.get("color")) or T.series[0],
                            alpha=f.get("alpha") if f.get("alpha") is not None else 0.3, lw=0)
                for b in p.get("bars") or []:
                    ax.add_patch(_bar(b, ax, colour, T))
                for s in p.get("segments") or []:
                    ax.plot(_xy(s["x"]), _xy(s["y"]), color=colour(s.get("color")) or T.series[0],
                            lw=s.get("width") or 1.0, ls=_dash(s.get("dash")) if s.get("dash") else "-", alpha=s.get("alpha"))
                for ln in p.get("lines") or []:
                    on = limit_of(ln, spec.get("version") or 1)
                    if on:
                        (ax.axvline if on == "x" else ax.axhline)(ln[on][0], *ln["y" if on == "x" else "x"],
                            color=colour(ln.get("color")) or T.series[0], lw=ln.get("width") or 1.0,
                            ls=_dash(ln.get("dash")), alpha=ln.get("alpha"))
                        continue
                    ax.plot(_xy(ln["x"]), _xy(ln["y"]), color=colour(ln.get("color")) or T.series[0],
                            lw=ln.get("width") or 1.5, ls=_dash(ln.get("dash")), marker=_marker(ln.get("marker")),
                            ms=ln.get("size") or 4, alpha=ln.get("alpha"),
                            **(dict(mfc="none", mec=colour(ln.get("edge") or ln.get("color")), mew=ln.get("ew") or 1) if ln.get("open") else {}),
                            drawstyle="steps-" + ln["step"] if ln.get("step") else "default")
                for sc in p.get("scatter") or []:
                    cs = [colour(c) or T.series[0] for c in (sc.get("colors") or [None])]
                    x, y = _xy(sc["x"]), _xy(sc["y"])
                    cs, size = cs if len(cs) == len(x) else cs[0], sc.get("sizes") or [12]
                    kw = dict(s=size if len(size) == len(x) else size[0], alpha=sc.get("alpha"), marker=sc.get("marker") or "o")
                    if sc.get("open") and sc.get("marker") not in ("x", "+"):
                        ax.scatter(x, y, facecolors="none", edgecolors=cs, lw=1.0, **kw)
                    else:
                        ring = {} if sc.get("open") or not sc.get("edge") else dict(edgecolors=colour(sc["edge"]) or T.ink)
                        ax.scatter(x, y, c=cs, lw=(sc.get("ew") or 1.0) if sc.get("open") or ring else 0, **ring, **kw)
                for t in p.get("texts") or []:
                    kw = dict(color=colour(t.get("color")) or T.ink2, fontsize=t.get("size") or 8.5,
                              ha=t.get("ha") or "left", va=t.get("va") or "baseline", rotation=t.get("rotation") or 0)
                    if t.get("dx") or t.get("dy"):
                        ax.annotate(t["text"], (t["x"], t["y"]), xytext=(t.get("dx") or 0, t.get("dy") or 0),
                                    xycoords="axes fraction" if t.get("ref") == "axes" else "data",
                                    textcoords="offset points", **kw)
                    elif t.get("ref") == "axes":
                        ax.text(t["x"], t["y"], t["text"], transform=ax.transAxes, **kw)
                    else:
                        ax.text(t["x"], t["y"], t["text"], **kw)
                if p.get("xlim"):
                    ax.set_xlim(*p["xlim"])
                if p.get("ylim"):
                    ax.set_ylim(*p["ylim"])
                ticks = False
                for k, setter in (("xticks", ax.set_xticks), ("yticks", ax.set_yticks)):
                    tk = p.get(k)
                    if tk and tk.get("v"):
                        try:
                            setter(tk["v"], tk.get("text") or None)
                            ticks = True
                        except (ValueError, TypeError):
                            pass
                    elif k == "xticks":
                        ax.set_xticks([])
                    else:
                        ax.set_yticks([])
                if p.get("xlim"):                       # set_ticks may widen the limits
                    ax.set_xlim(*p["xlim"])
                if p.get("ylim"):
                    ax.set_ylim(*p["ylim"])
                if p.get("images") and not ticks:          # picture panels: a small caption above, as drawn
                    ax.set_title(p.get("title") or "", loc="center", fontsize=8.5, fontweight="normal", color=T.ink2)
                else:
                    ax.set_title(p.get("title") or "", loc="left")
                ax.set_xlabel(p.get("xlabel") or "")
                ax.set_ylabel(p.get("ylabel") or "")
                if p.get("yside") == "right":
                    ax.yaxis.tick_right()
                    ax.yaxis.set_label_position("right")
                    ax.spines["right"].set_visible(True)
                    ax.spines["left"].set_visible(False)
                if p.get("xaxis_off"):
                    ax.xaxis.set_visible(False)
                if p.get("grid_y"):
                    ax.yaxis.grid(True, color=T.grid, lw=0.8)
                    ax.set_axisbelow(True)
                if not p.get("axis_on", True) or (not ticks and (p.get("images") and not p.get("xlabel"))):
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                if not p.get("axis_on", True):
                    ax.set_axis_off()
                lg = p.get("legend")
                if lg and lg.get("items"):
                    hs = []
                    for it in lg["items"]:
                        c = colour(it.get("color")) or T.ink3
                        hs.append(Line2D([], [], color=c, lw=2) if any(
                            colour(ln.get("color")) == c for ln in p.get("lines") or []) else Patch(fc=c, ec="none"))
                    bx = lg.get("box") or [x0, y0, x0, y1]
                    ax.legend(hs, [it.get("label", "") for it in lg["items"]], title=lg.get("title") or None,
                              loc="upper left", bbox_to_anchor=(bx[0], bx[3]), bbox_transform=fig.transFigure,
                              frameon=False, borderaxespad=0, fontsize=8, title_fontsize=8.5, alignment="left")
            for t in spec.get("texts") or []:
                y = float(t.get("y", 0))
                fig.text(t.get("x", 0), y, t.get("text", ""), color=colour(t.get("color")) or T.ink,
                         fontsize=t.get("size") or 9, fontweight=t.get("weight") or "normal",
                         va="top" if y > 0.5 else "bottom")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, facecolor=PAPER)
            plt.close(fig)
            return buf.getvalue()
        finally:
            ps.apply(ps.DEFAULT)


def light_png(png: str, dpi: int = 150, opened=None) -> tuple[bytes | None, str]:
    """(PNG bytes of the figure in the light theme, how: "light" | "redrawn") or (None, "dark") when neither x.light.png
    nor a readable x.plot.json exists. opened(path): the path to open, OSError for a file not to read (a report's
    check: filesend.project_file); such a file counts as missing."""
    root, ext = os.path.splitext(png)
    see = opened or (lambda p: p)
    lp = f"{root}.light{ext}"
    if os.path.exists(lp):
        try:
            with open(see(lp), "rb") as f:
                return f.read(), "light"
        except OSError:
            if opened is None:
                raise
    js = root + ".plot.json"
    if os.path.exists(js) and os.path.getsize(js) < 40e6:
        try:
            with open(see(js), encoding="utf-8") as f:
                spec = json.load(f)
            if spec.get("panels"):
                return redraw(spec, dpi=dpi), "redrawn"
        except Exception:                               # noqa: BLE001 - the dark PNG is still the figure
            pass
    return None, "dark"
