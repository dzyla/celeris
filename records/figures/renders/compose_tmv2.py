# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TMV close-ups, second version (2026-11-17, NOTES_tmv.md "tmv_detail.png, second version"): two single-pass
path-traced renders of tmv_site.py (transparent surface + sticks in one render), labelled in Celeris Figure Sans.
    python compose_tmv2.py HELIX.png RNA.png OUT.png
Label anchors are in the renders' own pixels (2,000 px), from locator renders of the same views (tmv_site.py --locate:
each listed residue in its own flat colour); a thin leader line where the label sits away from its residue."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
import numpy as np
from PIL import Image
from matplotlib import font_manager
from celeris import plotstyle
plotstyle.apply("light")
import matplotlib.pyplot as plt
T = plotstyle.T
FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts")
for f in ("CelerisFigureSans.ttf", "CelerisFigureSans-Bold.ttf"):
    if os.path.exists(os.path.join(FONTS, f)):
        font_manager.fontManager.addfont(os.path.join(FONTS, f))
plt.rcParams["font.family"] = ["Celeris Figure Sans", "DejaVu Sans"]

# (label x, y, anchor x, y or None, ha) in render pixels
LAB = {"a": [(150, 1250, None, "center", "Leu76"), (1900, 640, (1820, 800), "center", "Thr89"),
             (1250, 560, (1370, 830), "center", "Phe87"), (560, 1480, (457, 1130), "center", "Pro78")],
       "b": [(420, 1330, (560, 1340), "right", "G4"), (1060, 820, (1057, 1000), "center", "A5"),
             (1720, 1200, (1580, 1200), "left", "A6"), (760, 1780, (914, 1360), "center", "Val119"),
             (1330, 1780, (1200, 1300), "center", "Asp116")]}


def flat(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    return np.asarray(bg.convert("RGB"))


a_path, b_path, out = sys.argv[1:4]
fig = plt.figure(figsize=(7.2, 3.6), dpi=300, facecolor="white")
for path, rect, letter in ((a_path, [0.0, 0.0, 0.5, 0.95], "a"), (b_path, [0.5, 0.0, 0.5, 0.95], "b")):
    im = flat(path)
    ax = fig.add_axes(rect); ax.imshow(im); ax.axis("off")
    ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0] * 0.92, im.shape[0] * 0.12)
    fig.text(rect[0] + 0.01, 0.98, letter, fontsize=11, color=T.ink, va="top", ha="left")
    for x, y, anc, ha, s in LAB[letter]:
        if anc:
            ax.annotate(s, xy=anc, xytext=(x, y), ha=ha, va="center", fontsize=7.5, color=T.ink,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=T.ink2, shrinkA=2, shrinkB=0))
        else:
            ax.text(x, y, s, ha=ha, va="center", fontsize=7.5, color=T.ink)
fig.savefig(out, dpi=300, facecolor="white")
print(out, Image.open(out).size)
