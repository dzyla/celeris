# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TMV figures from the viewer's path-traced renders (viewshot.py on the workstation; only the PNGs come here):
    python compose_tmv.py map SIDE.png END.png OUT.png
    python compose_tmv.py detail TRP.png RNA.png OUT.png
Map surface ice cyan (#3CCFE0), RNA in the map kind colour (#de6fb6), model carbons amber (#F2B33D): the dashboard's
palette (web/project.html :root); text in Atkinson Hyperlegible Next."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import numpy as np
from PIL import Image
from matplotlib import font_manager
from celeris import plotstyle
plotstyle.apply("light")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
T = plotstyle.T
FONT = os.path.join(os.path.dirname(__file__), "..", "fonts", "AtkinsonHyperlegibleNext.ttf")
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = ["Atkinson Hyperlegible Next", "DejaVu Sans"]
ICE, PINK, AMBER = "#3CCFE0", "#de6fb6", "#F2B33D"


def trim_box(im, pad=20):
    a = np.asarray(im.convert("RGB")).astype(int)
    ys, xs = np.where((a < 245).any(2))
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad))


def trim(im, pad=20):
    return im.convert("RGB").crop(trim_box(im, pad))


def panel(fig, rect, im, letter):
    ax = fig.add_axes(rect); ax.imshow(im); ax.axis("off")
    fig.text(rect[0], rect[1] + rect[3], letter, fontsize=11, fontweight="bold", color=T.ink, va="top", ha="left")
    return ax


def swatch(fig, x, y, col, text):
    fig.patches.append(Rectangle((x, y), 0.018, 0.03, transform=fig.transFigure, facecolor=col, edgecolor="none"))
    fig.text(x + 0.026, y + 0.015, text, fontsize=8, color=T.ink2, va="center")


kind, a_path, b_path, out = sys.argv[1:5]
if kind == "map":
    A, B = trim(Image.open(a_path)), trim(Image.open(b_path))
    fig = plt.figure(figsize=(7.2, 3.6), dpi=300, facecolor="white")
    panel(fig, [0.02, 0.1, 0.46, 0.86], A, "a")
    panel(fig, [0.52, 0.1, 0.46, 0.86], B, "b")
    swatch(fig, 0.30, 0.025, ICE, "coat protein")
    swatch(fig, 0.50, 0.025, PINK, "RNA")
else:
    # labels in the renders' own pixels (1800 px; residue positions from colour-coded locator renders, see NOTES_tmv.md)
    import matplotlib.patheffects as pe
    LAB = {"a": [(1310, 860, "Trp17", "left")],
           "b": [(1315, 300, "A6", "left"), (790, 850, "A5", "right"), (1290, 1600, "G4", "left"),
                 (1150, 575, "Val119", "left")]}
    fig = plt.figure(figsize=(7.2, 3.5), dpi=300, facecolor="white")
    for path, rect, letter in ((a_path, [0.02, 0.02, 0.44, 0.92], "a"), (b_path, [0.52, 0.02, 0.46, 0.92], "b")):
        im = Image.open(path).convert("RGB")
        x0, y0, x1, y1 = trim_box(im, 40)
        ax = panel(fig, rect, im.crop((x0, y0, x1, y1)), letter)
        for x, y, t, ha in LAB[letter]:
            ax.text(x - x0, y - y0, t, fontsize=9, color=T.ink, ha=ha, va="center",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
fig.savefig(out, dpi=300, facecolor="white")
print(out)
