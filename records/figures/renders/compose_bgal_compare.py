# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""bgal_detail_final.png (2026-11-17, fourth version): the same three stretches in the sharpened refinement map (left) and
the density-modified map (right), one path-traced render each (bgal2_site.py), stacked in rows with a column header and
a row label, Celeris Figure Sans. No pixel edits: each render is flattened on white and cropped to a common box per row.
    python compose_bgal_compare.py OUT.png "left header" "right header" A_left.png A_right.png "row a" B_left.png ..."""
import os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts", "CelerisFigureSans.ttf")
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": ["Celeris Figure Sans", "DejaVu Sans"]})
INK = "#0b0b0b"


def flat(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    return bg.convert("RGB")


def bbox(im, pad=30):
    a = np.asarray(im).astype(int); ys, xs = np.where((a < 245).any(2))
    return [xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad]


out, hl, hr, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
rows = []
for i in range(0, len(rest), 3):
    L, R = flat(rest[i]), flat(rest[i + 1])
    b1, b2 = bbox(L), bbox(R)
    b = [max(0, min(b1[0], b2[0])), max(0, min(b1[1], b2[1])), min(L.width, max(b1[2], b2[2])), min(L.height, max(b1[3], b2[3]))]
    rows.append((L.crop(b), R.crop(b), rest[i + 2]))          # the same box in both: the same camera, the same scale
gap, head, lab = 40, 140, 130
W = max(l.width + r.width for l, r, _ in rows) + gap
H = head + sum(l.height + lab for l, _, _ in rows)
dpi = 600
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
cw = max(l.width for l, _, _ in rows)
fig.text(cw / 2 / W, 1 - head * 0.5 / H, hl, fontsize=8, color=INK, ha="center", va="center")
fig.text((cw + gap + cw / 2) / W, 1 - head * 0.5 / H, hr, fontsize=8, color=INK, ha="center", va="center")
y = H - head
for k, (l, r, text) in enumerate(rows):
    y -= lab
    if len(rows) > 1:                                         # a single row carries no panel letter
        fig.text(10 / W, (y + lab * 0.45) / H, "abcdefg"[k], fontsize=10, color=INK, va="center", ha="left")
    fig.text((110 if len(rows) > 1 else 10) / W, (y + lab * 0.45) / H, text, fontsize=7.5, color=INK, va="center", ha="left")
    y -= l.height
    for x0, im in ((0, l), (cw + gap, r)):
        ax = fig.add_axes([(x0 + (cw - im.width) / 2) / W, y / H, im.width / W, im.height / H]); ax.imshow(im); ax.axis("off")
fig.savefig(out, dpi=dpi, facecolor="white")
print(out, Image.open(out).size)
