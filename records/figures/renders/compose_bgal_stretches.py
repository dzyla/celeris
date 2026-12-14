# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""bgal_detail_final.png (2026-11-17 rework): three path-traced close-ups of longer stretches (bgal2_site.py, one traced
render per panel: transparent surface + sticks), stacked in one column, each with its letter and a one-line label,
Celeris Figure Sans (Atkinson Hyperlegible Next with a plain zero, make_font.py). No pixel edits: each render is flattened on white and trimmed to its content.
    python compose_bgal_stretches.py OUT.png A.png "label a" B.png "label b" C.png "label c" """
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


def flat(path, pad=30):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    a = np.asarray(bg.convert("RGB")).astype(int)
    ys, xs = np.where((a < 245).any(2))
    return bg.convert("RGB").crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))


out, rest = sys.argv[1], sys.argv[2:]
panels = [(flat(rest[i]), rest[i + 1]) for i in range(0, len(rest), 2)]
W = max(p.width for p, _ in panels)
lab = 150                                  # px band above each panel for its letter and label
H = sum(p.height + lab for p, _ in panels)
dpi = 600
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
y = H
for k, (p, text) in enumerate(panels):
    y -= lab
    fig.text(10 / W, (y + lab * 0.45) / H, "abcdefg"[k], fontsize=10, color=INK, va="center", ha="left")
    fig.text(110 / W, (y + lab * 0.45) / H, text, fontsize=7.5, color=INK, va="center", ha="left")
    y -= p.height
    ax = fig.add_axes([(W - p.width) / 2 / W, y / H, p.width / W, p.height / H]); ax.imshow(p); ax.axis("off")
fig.savefig(out, dpi=dpi, facecolor="white")
print(out, Image.open(out).size)
