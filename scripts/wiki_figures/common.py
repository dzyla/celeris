# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Shared helpers of the wiki figures (scripts/wiki_figures): the registry, saving, and synthetic data.

A figure is a function decorated, in this order, with

    @figure("ctf-curve", pages=("ctf",))
    @plotstyle.themed
    def ctf_curve(path): ...

It draws one matplotlib figure from synthetic data, or from public data that ships with the repository, at a fixed
seed, with colours from plotstyle.T only, and saves it with save(fig, path). make.py calls it once with
docs/wiki/figures/<name>.svg; plotstyle.themed draws it in both themes (<name>.svg dark, <name>.light.svg light).
The page shows it with {{figure <name> "caption"}}.

Rules (docs/wiki/STYLE.md, "Figures"): nothing private (no internal data sets, no machine paths, no job numbers);
axes with units; text at least 8 pt at the saved size (7.2 in wide by default, shown at up to 828 px); at most three
coloured series per axes (plotstyle's validated categorical slots), neutral ink for helper curves; at most
wiki.FIG_MAX_BYTES per file. Numbers in a figure come from the code the page describes, called here on the CPU.
"""
from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("CELERIS_DEVICE", "cpu")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from celeris import plotstyle, wiki  # noqa: E402

FIG_DIR = wiki.FIG_DIR
WIDTH = 7.2                    # inches: the wiki's text column (828 px) at plotstyle's 110 dpi
DATA = os.path.join(ROOT, "tests", "data")


@dataclasses.dataclass
class Figure:
    name: str
    fn: object
    pages: tuple
    ext: str
    group: str


FIGURES: dict[str, Figure] = {}


def figure(name: str, pages: tuple = (), ext: str = "svg"):
    """Register a figure function under its file name (lowercase, hyphens: wiki.FIG_FILE)."""
    if not wiki.FIG_FILE.fullmatch(f"{name}.{ext}") or name.endswith(".light"):
        raise ValueError(f"figure name {name!r}: lowercase letters, digits and hyphens")

    def deco(fn):
        if name in FIGURES:
            raise ValueError(f"figure {name} registered twice")
        FIGURES[name] = Figure(name, fn, tuple(pages), ext, fn.__module__.rsplit(".", 1)[-1])
        return fn
    return deco


def setup():
    """Both themes and reproducible files: fixed SVG ids, no dates in the metadata."""
    plotstyle.THEMES = ("dark", "light")
    matplotlib.rcParams["svg.hashsalt"] = "celeris-wiki"
    matplotlib.rcParams["svg.fonttype"] = "path"          # glyphs as paths: the same look without the fonts


def save(fig, path: str):
    """Save a figure where make.py asked for it (plotstyle.themed passes the theme's file name), without metadata that
    changes from run to run."""
    ext = os.path.splitext(path)[1][1:].lower()
    meta = {"svg": {"Date": None, "Creator": None}, "png": {"Software": None}}.get(ext, {})
    fig.savefig(path, format=ext, metadata=meta, facecolor=plotstyle.T.surface)
    plt.close(fig)
    if ext == "png":                     # a palette of PNG_COLORS: a third of the size, no visible change at 100 %
        from PIL import Image
        with Image.open(path) as im:
            q = im.convert("RGB").quantize(colors=PNG_COLORS, method=Image.Quantize.MEDIANCUT,
                                           dither=Image.Dither.NONE)
        q.save(path, optimize=True)


PNG_COLORS = 64


def new(h: float, w: float = WIDTH, **k):
    """A figure of the wiki's width; k goes to plt.subplots (nrows, ncols, gridspec_kw, ...)."""
    return plt.subplots(figsize=(w, h), **k)


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------------------------ data
def read_atoms(name: str = "frag_bpti.pdb") -> tuple[np.ndarray, np.ndarray]:
    """(xyz (n, 3) in Å, element symbols (n,)) of a public model in tests/data (default: bovine pancreatic trypsin
    inhibitor, 58 residues, 454 atoms)."""
    xyz, el = [], []
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(("ATOM", "HETATM")):
                xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                el.append((ln[76:78].strip() or ln[12:14].strip()[0]).upper())
    return np.asarray(xyz), np.asarray(el)


ELECTRONS = dict(H=1, C=6, N=7, O=8, S=16, P=15)


def model_map(box: int, apix: float, b_factor: float = 20.0, name: str = "frag_bpti.pdb") -> np.ndarray:
    """A density map (box^3, apix Å / voxel) of a public model: one Gaussian per atom, weight its electron count,
    width from the B-factor (sigma^2 = B / (8 pi^2) + 0.5 Å^2 for the atom itself), centred in the box. A simple
    stand-in for a reconstruction, used where a figure needs a map with protein-like features."""
    xyz, el = read_atoms(name)
    xyz = xyz - xyz.mean(0)
    w = np.array([ELECTRONS.get(e, 6) for e in el], float)
    s2 = b_factor / (8 * np.pi ** 2) + 0.5
    g = (np.arange(box) - box // 2) * apix
    out = np.zeros((box, box, box))
    r = int(np.ceil(4 * np.sqrt(s2) / apix))
    for (x, y, z), wt in zip(xyz, w):
        ix, iy, iz = (int(round(v / apix)) + box // 2 for v in (x, y, z))
        sl = [slice(max(i - r, 0), min(i + r + 1, box)) for i in (iz, iy, ix)]
        zz, yy, xx = np.meshgrid(g[sl[0]], g[sl[1]], g[sl[2]], indexing="ij")
        out[sl[0], sl[1], sl[2]] += wt * np.exp(-((xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2) / (2 * s2))
    return out


def shells3(n: int) -> np.ndarray:
    """Rounded |k| (cycles per box) on the rfftn grid of an n^3 map (as celeris.maputil.kgrid3)."""
    k = np.fft.fftfreq(n) * n
    kz = np.arange(n // 2 + 1)
    return np.round(np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)).astype(int)


def filter_shells(vol: np.ndarray, f) -> np.ndarray:
    """vol with its spectrum multiplied per shell by f(shell index) (an array over shells 0 .. n // 2 and beyond)."""
    n = vol.shape[0]
    sh = shells3(n)
    f = np.asarray(f, float)
    return np.fft.irfftn(np.fft.rfftn(vol) * f[np.minimum(sh, len(f) - 1)], s=vol.shape)


def shell_noise(n: int, power, g: np.random.Generator) -> np.ndarray:
    """Gaussian noise (n^3) whose rfftn has the given mean |F|^2 per shell (array over shells; shell_power's units)."""
    w = g.standard_normal((n, n, n))
    return filter_shells(w, np.sqrt(np.asarray(power, float) / n ** 3))


def shell_power(vol: np.ndarray) -> np.ndarray:
    """Mean |F|^2 per shell of a real map (shells 0 .. n // 2)."""
    n = vol.shape[0]
    sh = shells3(n).ravel()
    p = np.abs(np.fft.rfftn(vol)).ravel() ** 2
    m = sh <= n // 2
    return np.bincount(sh[m], p[m], n // 2 + 1) / np.maximum(np.bincount(sh[m], minlength=n // 2 + 1), 1)


def legend(ax, **k):
    """A legend on a background of the figure's surface, so lines behind it do not run through its text."""
    k.setdefault("fontsize", 8)
    return ax.legend(frameon=True, facecolor=plotstyle.T.surface, edgecolor="none", framealpha=0.92, **k)
