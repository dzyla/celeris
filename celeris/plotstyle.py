# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One look for every figure the program writes, in a dark (default) and a light theme.

Every figure function takes the output path first and is decorated with @themed: it is drawn once per theme in
THEMES (dark only by default; CELERIS_THEMES=dark,light adds <name>.light.png) and saved as <name>.png (dark);
the dashboards show the light variant where one exists. Inside a figure, colours come from the current theme T (T.ink, T.series[0], T.density, ...), never literals.

Palette: the validated reference palette (categorical slots 1-8, light and dark steps; the first three validate
all-pairs, so a figure uses at most three series per axis), sequential blue ramp, blue/red diverging pair with a
gray midpoint, fixed status colours. The dark surface is the dashboard's panel colour.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
import contextlib
import functools
import os
import threading
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import pathmap
from . import mplfonts  # noqa: E402

mplfonts.localize()      # fonts on BeeGFS / NFS: a local copy (FreeType reads them in many small pieces)

DEFAULT = "dark"
# themes written for every figure: dark only by default; CELERIS_THEMES=dark,light also writes x.light.png
_themes_env = os.environ.get("CELERIS_THEMES") or "dark"
THEMES = tuple(t for t in _themes_env.split(",") if t in ("dark", "light")) \
    or (DEFAULT,)
STATUS = dict(good="#0ca30c", warning="#fab219", serious="#ec835a", critical="#d03b3b")
GRAY = LinearSegmentedColormap.from_list("em", ["#000000", "#ffffff"])

_TOKENS = {
    "dark": dict(surface="#16181f", plane="#0e0f13", well="#1d2029", ink="#f0efec", ink2="#a0a3ad", ink3="#767a86",
                 line="#2a2e3a", grid="#2a2e3a", axis="#383c48",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
                 ramp=["#1d2029", "#104281", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"],
                 diverging=["#3987e5", "#2a4f7f", "#383835", "#7f3434", "#e66767"],
                 # views relative to uniform (plots3d angular distribution, the live Orientations card - project.html
                 # --views-*): 1/8x .. 8x in seven log2 stops, the dashboard's ice cyan (--data) below uniform, a grey
                 # at uniform, its amber (--you) above; lightness rises with the count (OKLCH L 0.40 -> 0.93), so the
                 # order reads in grey scale and for colour-blind viewers too (adjacent OKLab dE >= 5.7 under
                 # simulated protan / deutan / tritan); empty bins are hatched, not a colour of the scale
                 views=["#04525a", "#07707b", "#10919e", "#929c9d", "#dfa75a", "#febf59", "#fee5ac"],
                 # job-type categories, as the dashboard's --k-* (report.py's flowchart), and its --you accent
                 kind=dict(mic="#2fb8a8", ptc="#a2c548", d2="#4d8ff0", d3="#9d7ff2", map="#de6fb6", x="#8a8f9c"),
                 accent="#f2b33d"),
    "light": dict(surface="#fcfcfb", plane="#f9f9f7", well="#f0efec", ink="#0b0b0b", ink2="#52514e", ink3="#898781",
                  line="#c3c2b7", grid="#e1e0d9", axis="#c3c2b7",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
                  ramp=["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
                  diverging=["#2a78d6", "#9ec5f4", "#f0efec", "#f2a9a8", "#e34948"],
                  views=["#aee8f0", "#78d3e3", "#52b7d0", "#928d86", "#a06602", "#844d01", "#683601"],   # (L 0.89 -> 0.39)
                  kind=dict(mic="#12867a", ptc="#5f8a0e", d2="#2563d0", d3="#6d4bd4", map="#b83f8b", x="#6b707c"),
                  accent="#b86e00"),
}


def _theme(name: str) -> SimpleNamespace:
    t = SimpleNamespace(name=name, **_TOKENS[name])
    t.density = LinearSegmentedColormap.from_list(f"density_{name}", t.ramp)        # sequential: count, magnitude
    t.diverging_cmap = LinearSegmentedColormap.from_list(f"div_{name}", t.diverging)  # blue below, red above a centre
    t.views_cmap = LinearSegmentedColormap.from_list(f"views_{name}", t.views)       # views vs uniform: cyan / grey / amber
    return t


T = _theme(DEFAULT)            # current theme: read at draw time
_lock = threading.RLock()


def apply(name: str = DEFAULT):
    """Make `name` the current theme (T) and set matplotlib's defaults to it."""
    global T
    T.__dict__.update(_theme(name).__dict__)
    plt.rcParams.update({
        "figure.facecolor": T.surface, "axes.facecolor": T.surface, "savefig.facecolor": T.surface,
        "axes.edgecolor": T.axis, "axes.labelcolor": T.ink2, "axes.titlecolor": T.ink, "text.color": T.ink,
        "xtick.color": T.ink3, "ytick.color": T.ink3, "xtick.labelcolor": T.ink2, "ytick.labelcolor": T.ink2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": T.grid,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.prop_cycle": matplotlib.cycler(color=T.series[:3]),
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "patch.linewidth": 0,
        "image.interpolation": "lanczos", "savefig.dpi": 110,
    })


PAPER = "#ffffff"              # the page of a figure saved for print in the light theme (a journal's white)


def page() -> str:
    """The page colour of a figure exported in the current theme: the surface (dark), a white sheet (light)."""
    return T.surface if T.name == "dark" else PAPER


@contextlib.contextmanager
def in_theme(name: str):
    """One figure drawn in one theme and not saved under a path (an export's bytes): the lock themed holds, the theme
    set, and the default theme back afterwards."""
    with _lock:
        try:
            apply(name)
            yield T
        finally:
            apply(DEFAULT)


def variant(path: str, name: str) -> str:
    """File of a figure in a theme: x.png (the default theme), x.light.png / x.dark.png (the others)."""
    if name == DEFAULT:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.{name}{ext}"


@contextlib.contextmanager
def _export_json():
    """While a figure function draws the default theme: every PNG it saves also gets x.plot.json (figjson)."""
    from matplotlib.figure import Figure
    from . import figjson
    orig = Figure.savefig

    def savefig(self, fname, *a, **k):
        out = orig(self, fname, *a, **k)
        if isinstance(fname, (str, os.PathLike)) and str(fname).endswith(".png"):
            figjson.write(self, str(fname))
        return out
    Figure.savefig = savefig
    try:
        yield
    finally:
        Figure.savefig = orig


_PNG_LEVEL = 1


@contextlib.contextmanager
def _atomic_savefig():
    """While a figure function draws: every figure saved to a file name is written to a temporary file beside it and
    moved into place (os.replace), so the dashboard - which serves a running job's figures while the job saves them
    again - never reads one truncated or half-written (matplotlib opens the file "wb" and writes in pieces). The
    temporary name does not end in the image's extension, so figure listings never see it."""
    from matplotlib.figure import Figure
    orig = Figure.savefig

    def savefig(self, fname, *a, **k):
        if not isinstance(fname, (str, os.PathLike)):
            return orig(self, fname, *a, **k)
        fname = os.fspath(fname)
        ext = os.path.splitext(fname)[1][1:].lower()
        if "format" not in k and not ext:
            return orig(self, fname, *a, **k)
        k.setdefault("format", ext)
        # Lossless fast compression for report images. Respect explicit
        # Pillow options and leave other formats and backends alone.
        if k["format"] == "png" and "backend" not in k:
            k.setdefault("pil_kwargs", {"compress_level": _PNG_LEVEL})
        tmp = f"{fname}.tmp{os.getpid()}_{threading.get_ident()}"
        try:
            out = orig(self, tmp, *a, **k)
            pathmap.replace(tmp, fname)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return out
    Figure.savefig = savefig
    try:
        yield
    finally:
        Figure.savefig = orig


_reports = threading.local()


@contextlib.contextmanager
def background_reports() -> Iterator[None]:
    """Overlap final CPU plots with computation in an exclusive offline job chain.

    Only the calling thread opts in. Select renders its galleries synchronously. Other jobs may finish before their plots appear.
    Wait for the scope to exit before reading, moving or removing job directories.
    Run from a script with a guarded main entry point.
    A rendering error propagates to the chain. Keep interactive jobs synchronous.
    """
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if hasattr(_reports, "pool"):
        raise RuntimeError("background_reports is already active")
    # A fresh interpreter keeps matplotlib off the compute thread and never
    # forks an initialized CUDA context. Start imports before the first figure.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        pending = deque([("plot initialization", pool.submit(apply))])
        _reports.pool, _reports.pending, _reports.errors = pool, pending, []
        try:
            yield
        except BaseException as chain:
            _finish_reports(chain)
        else:
            _finish_reports()
        finally:
            del _reports.pool, _reports.pending, _reports.errors


def _collect_report() -> None:
    path, future = _reports.pending.popleft()
    try:
        future.result()
    except Exception as exc:
        exc.add_note(f"Background report for {path}")
        _reports.errors.append(exc)


def _finish_reports(chain_error: BaseException | None = None) -> None:
    """Only the scope owner receives errors from unrelated jobs."""
    while _reports.pending:
        _collect_report()
    errors = _reports.errors
    if chain_error is not None:
        errors.insert(0, chain_error)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("background report scope failed", errors)


def report_figure(draw: Callable, path: str | Path | int, *args: Any, **kwargs: Any) -> Any:
    """A write-only plot with a final path and host inputs. Bound the queue to four snapshots."""
    if not hasattr(_reports, "pool"):
        return draw(path, *args, **kwargs)
    from copy import deepcopy

    pending = _reports.pending
    while pending and (len(pending) >= 4 or pending[0][1].done()):
        _collect_report()
    args, kwargs = deepcopy((args, kwargs))
    pending.append((path, _reports.pool.submit(draw, path, *args, **kwargs)))


def _render_themed(path: str | Path, draw: Callable, *args: Any, **kwargs: Any) -> None:
    themed(draw)(path, *args, **kwargs)


def themed_report(draw: Callable, path: str | Path, *args: Any, **kwargs: Any) -> None:
    """Construct the theme wrapper in the worker so only a module-level function crosses processes."""
    report_figure(_render_themed, path, draw, *args, **kwargs)


def themed(fn):
    """Draw fn(path, ...) once per theme in THEMES (current theme set first); returns the default theme's result.
    Figures are saved whole (_atomic_savefig)."""
    @functools.wraps(fn)
    def wrap(path, *a, **k):
        out = None
        with _lock, _atomic_savefig():
            try:
                for name in sorted(THEMES, key=lambda n: n != DEFAULT):
                    apply(name)
                    if name == DEFAULT:                  # its data too, for the dashboard's interactive plot
                        with _export_json():
                            r = fn(variant(path, name), *a, **k)
                    else:
                        r = fn(variant(path, name), *a, **k)
                    if name == DEFAULT or out is None:
                        out = r
            finally:
                apply(DEFAULT)
                plt.close("all")
        return out
    return wrap


MORE = ("#9c755f", "#bab0ac")                # classes 9 and 10 (dashboard CAT / CHAIN), after the eight series


def cat(i: int) -> str:
    """Colour of class / chain i (0-based): the theme's eight series, two more, then again."""
    c = list(T.series) + list(MORE)
    return c[i % len(c)]


def label_on(colour: str) -> str:
    """Text on a mark of this colour (a bar's direct label): of web/charts.json class_sizes "label_colours" (black,
    white: the theme's own ink and surface left class 6 at 4.3:1 in the dark theme), the one that contrasts
    more - the same in both themes, as the bar's colour is."""
    def lum(c):
        r, g, b = (int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
        f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
        return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
    L = lum(colour)
    ratio = lambda c: (max(L, lum(c)) + 0.05) / (min(L, lum(c)) + 0.05)
    return max(chart("class_sizes")["label_colours"], key=ratio)


def title(fig, text: str, sub: str = ""):
    """Figure title and subtitle at fixed distances (inches) from the top, whatever the figure height."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.1 / h, text, fontsize=12, fontweight="bold", color=T.ink, va="top")
    if sub:
        fig.text(0.012, 1 - 0.36 / h, sub, fontsize=9, color=T.ink2, va="top")


def top(fig, inches: float = 0.75) -> float:
    """Figure fraction below a title block of this height."""
    return 1 - inches / fig.get_figheight()


def warnings_text(fig, warnings: list[str], y: float = 0.006):
    """Warnings along the bottom of a figure, in the status 'serious' colour with a marker; notes (notes.NOTE: a check
    that could not decide) as "Note: ..." without the marker."""
    if warnings:
        from .notes import is_note
        lines = ["Note: " + w[6:] if is_note(w) else "⚠ " + w for w in warnings]
        fig.text(0.012, y, "\n".join(lines), fontsize=8.5, color=STATUS["serious"], va="bottom")


def note(ax, text: str, loc: str = "upper right"):
    """A small text box in an axes corner (numbers that go with the plot)."""
    x = 0.98 if "right" in loc else 0.02
    y = 0.96 if "upper" in loc else 0.04
    ax.text(x, y, text, transform=ax.transAxes, ha="right" if "right" in loc else "left",
            va="top" if "upper" in loc else "bottom", fontsize=8.5, color=T.ink2,
            bbox=dict(boxstyle="round,pad=0.35", fc=T.well, ec="none"))


def grid_y(ax):
    ax.yaxis.grid(True, color=T.grid, lw=0.8)
    ax.set_axisbelow(True)


def res_axis(ax, box_a: float | None = None, nyquist: float | None = None, label: str = "resolution (Å)"):
    """x axis in spatial frequency (1/Å) labelled in Å; nyquist in 1/Å."""
    ticks = [r for r in (50, 30, 20, 15, 10, 8, 6, 5, 4, 3.5, 3, 2.5, 2.2, 2) if nyquist is None or 1 / r <= nyquist * 1.001]
    ax.set_xticks([1 / r for r in ticks], [f"{r:g}" for r in ticks])
    if nyquist:
        ax.set_xlim(0, nyquist)
    ax.set_xlabel(label)


def norm_img(im: np.ndarray, lo: float = 1, hi: float = 99.5) -> np.ndarray:
    a, b = np.percentile(im, [lo, hi])
    return np.clip((im - a) / max(b - a, 1e-12), 0, 1)


def image_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


apply(DEFAULT)


def chart(name: str) -> dict:
    """A chart's description shared with the page's live card (web/charts.json): curves, names, colours, line styles."""
    import json
    with open(os.path.join(os.path.dirname(__file__), "web", "charts.json"), encoding="utf-8") as f:
        return json.load(f)[name]


DASHES = dict(solid="-", dash="--", dot=":", dashdot="-.")


def split_colours() -> tuple:
    """(kept, dropped) colours of web/charts.json "score_split": every histogram of scores split by a cut. Each at its
    opacity over the theme's surface, as the page's live histograms show it (opaque: stacked bars do not mix)."""
    s = chart("score_split")

    def over(token, a):
        c, b = chart_colour(token).lstrip("#"), T.surface.lstrip("#")
        return "#" + "".join(f"{round(a * int(c[i:i + 2], 16) + (1 - a) * int(b[i:i + 2], 16)):02x}" for i in (0, 2, 4))
    return over(s["kept"]["colour"], s["kept"]["opacity"]), over(s["dropped"]["colour"], s["dropped"]["opacity"])


def chart_colour(token: str) -> str:
    """s1..s8 / ink2 / ink3 / grid of web/charts.json in the current theme."""
    if token.startswith("s") and token[1:].isdigit():
        return T.series[(int(token[1:]) - 1) % len(T.series)]
    return getattr(T, token)
