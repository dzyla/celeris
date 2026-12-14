# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figure: beta-galactosidase map and fitted model (two view renders from viewshot.py) laid out with the Q colour bar.
    python compose_bgal.py OVERVIEW.png CLOSEUP.png OUT.png"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import numpy as np
from PIL import Image
from celeris import plotstyle
plotstyle.apply("light")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
T = plotstyle.T
# web/modelgeom.js ramp: low red, middle amber, high blue over Q 0.1 .. 0.8 (RANGE.q)
QRAMP = LinearSegmentedColormap.from_list("q", [np.array(c) / 255 for c in ([208, 59, 59], [250, 178, 25], [57, 135, 229])])


def trim(im, pad=30):
    a = np.asarray(im.convert("RGB")).astype(int)
    m = (a < 245).any(2)
    ys, xs = np.where(m)
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))


ov, cl, out = sys.argv[1:4]
A = trim(Image.open(ov)); B = trim(Image.open(cl), 60)
B = B.crop((int(0.22 * B.width), 0, B.width, B.height))      # the view framed on the three residues (a stray mesh piece left of it cut off)
fig = plt.figure(figsize=(7.2, 3.3), dpi=300, facecolor="white")
wa = 0.66
ax = fig.add_axes([0.0, 0.17, wa, 0.78]); ax.imshow(A); ax.axis("off")
bx = fig.add_axes([wa + 0.01, 0.02, 1 - wa - 0.02, 0.92]); bx.imshow(B); bx.axis("off")
for x, t in ((0.01, "a"), (wa + 0.01, "b")):
    fig.text(x, 0.95, t, fontsize=11, fontweight="bold", color=T.ink, va="top")
cax = fig.add_axes([0.16, 0.12, 0.34, 0.028])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0.1, 0.8), cmap=QRAMP), cax=cax, orientation="horizontal")
cb.set_label("per-residue Q-score", fontsize=7, color=T.ink2); cb.ax.tick_params(labelsize=6, colors=T.ink2)
cb.outline.set_edgecolor(T.axis)
# residue labels on the close-up (positions in the trimmed close-up image, set by eye)
H, W = B.height, B.width
for (fx, fy, s) in ((0.02, 0.06, "Trp63"), (0.0, 0.40, "Phe61"), (0.80, 0.50, "Ala62")):
    bx.text(fx * W, fy * H, s, fontsize=7, color=T.ink, ha="left", va="center")
fig.savefig(out, dpi=300, facecolor="white")
print(out, A.size, B.size)
