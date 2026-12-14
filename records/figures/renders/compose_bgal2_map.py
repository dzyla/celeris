# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figure: the beta-galactosidase map, two path-traced renders (bgal2_shot.py) side by side with a chain key and the
local-resolution colour bar, Celeris colours and typeface (NOTES_bgal2.md).
    python compose_bgal2_map.py CHAINS.png LOCALRES.png OUT.png [--range 2.6,3.5]
        [--ramp '#0b6f7a,#3ccfe0,#f2b33d,#ee6267'] [--chains '#2fb8a8,#a2c548,#4d8ff0,#9d7ff2'] [--names A,B,C,D]"""
import argparse, os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts", "CelerisFigureSans.ttf")
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": ["Celeris Figure Sans", "DejaVu Sans"], "font.size": 8})
INK, INK2 = "#0b0b0b", "#52514e"          # plotstyle light ink / ink2

ap = argparse.ArgumentParser()
ap.add_argument("chains"); ap.add_argument("localres"); ap.add_argument("out")
ap.add_argument("--range", default="2.6,3.5"); ap.add_argument("--ramp", default="#0b6f7a,#3ccfe0,#f2b33d,#ee6267")
ap.add_argument("--chains-colors", dest="cc", default="#2fb8a8,#a2c548,#4d8ff0,#9d7ff2")
ap.add_argument("--names", default="A,B,C,D")
a = ap.parse_args()


def trim(path, pad=40):
    im = Image.open(path).convert("RGB")
    m = (np.asarray(im).astype(int) < 245).any(2)
    ys, xs = np.where(m)
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))


A, B = trim(a.chains), trim(a.localres)
h = max(A.height, B.height)
W = A.width + B.width
dpi = 600
fig = plt.figure(figsize=(W / dpi, (h + 300) / dpi), dpi=dpi, facecolor="white")
fy = 300 / (h + 300)
ax = fig.add_axes([0, fy, A.width / W, 1 - fy]); ax.imshow(A); ax.axis("off")
bx = fig.add_axes([A.width / W, fy, B.width / W, 1 - fy]); bx.imshow(B); bx.axis("off")
for x, t in ((0.005, "a"), (A.width / W + 0.005, "b")):
    fig.text(x, 0.985, t, fontsize=10, color=INK, va="top")
# chain key under panel a
cols, names = a.cc.split(","), a.names.split(",")
x0 = 0.5 * A.width / W - 0.15
for i, (c, n) in enumerate(zip(cols, names)):
    x = x0 + i * 0.075
    fig.patches.append(plt.Rectangle((x, 0.38 * fy), 0.012, 0.012 * W / (h + 300) * 1.0, transform=fig.transFigure,
                                     facecolor=c, edgecolor="none"))
    fig.text(x + 0.016, 0.38 * fy + 0.006 * W / (h + 300), f"chain {n}", fontsize=7, color=INK2, va="center")
# local-resolution colour bar under panel b
lo, hi = map(float, a.range.split(","))
cmap = LinearSegmentedColormap.from_list("lr", a.ramp.split(","))
cx = A.width / W + 0.5 * B.width / W - 0.12
cax = fig.add_axes([cx, 0.36 * fy, 0.24, 0.14 * fy])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cmap), cax=cax, orientation="horizontal")
cb.ax.set_title("local resolution (Å)", fontsize=7, color=INK2, pad=3)
cb.ax.tick_params(labelsize=6.5, colors=INK2, length=2, width=0.5)
cb.outline.set_visible(False)
fig.savefig(a.out, dpi=dpi, facecolor="white")
print(a.out, Image.open(a.out).size)
