# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""dashboard_figure.png (2026-11-18): the interface figure that replaces Figs. 3 and 4 - three light-theme dashboard
captures (light_page.py, mrpage_shot.py; NOTES_dash3b.md "Interface figure"), cropped and laid out for one 183 mm
column: (a) the project page and (b) the Refine3D page side by side, (c) the Fit model page below at the full width.
Layout only: the captures are cropped (CSS px x the capture's scale) and placed; no pixel is changed. A letter per
panel in Celeris Figure Sans.
    python compose_dashboard.py A.png B.png C.png OUT.png [--scale 2] [--a 0,0,560,774] [--b 0,0,560,866]
        [--c 262,44,1380,792] [--width-mm 183] [--dpi 600]"""
import argparse, os
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts", "CelerisFigureSans.ttf")
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": ["Celeris Figure Sans", "DejaVu Sans"]})

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("c"); ap.add_argument("out")
ap.add_argument("--scale", type=float, default=2)
ap.add_argument("--a-box", dest="abox", default="0,0,560,774"); ap.add_argument("--b-box", dest="bbox", default="0,0,560,866")
ap.add_argument("--c-box", dest="cbox", default="262,44,1380,777")
ap.add_argument("--width-mm", type=float, default=183); ap.add_argument("--gap", type=int, default=12, help="CSS px between panels")
a = ap.parse_args()


def crop(path, box):
    x0, y0, x1, y1 = [float(v) * a.scale for v in box.split(",")]
    return Image.open(path).convert("RGB").crop((round(x0), round(y0), round(x1), round(y1)))


A, B, C = crop(a.a, a.abox), crop(a.b, a.bbox), crop(a.c, a.cbox)
g = round(a.gap * a.scale)
L = round(24 * a.scale)                              # a band above each row for its panel letters (outside the captures)
top_w = A.width + g + B.width
W = max(top_w, C.width)
H1 = max(A.height, B.height)
Hc = round(C.height * W / C.width)
H = L + H1 + g + L + Hc
canvas = Image.new("RGB", (W, H), "white")
canvas.paste(A, (0, L)); canvas.paste(B, (A.width + g, L))
Cr = C.resize((W, Hc), Image.LANCZOS) if C.width != W else C
canvas.paste(Cr, (0, L + H1 + g + L))
w_in = a.width_mm / 25.4
dpi = W / w_in
fig = plt.figure(figsize=(w_in, H / dpi), dpi=dpi)
ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(canvas); ax.axis("off")
for x, y, t in ((0, 0, "a"), (A.width + g, 0, "b"), (0, L + H1 + g, "c")):
    fig.text((x + 2 * a.scale) / W, 1 - (y + L * 0.5) / H, t, fontsize=10, va="center", ha="left", color="#0b0b0b")
fig.savefig(a.out, dpi=dpi)
px_mm = W / a.width_mm
print(a.out, Image.open(a.out).size, f"{dpi:.0f} dpi; 13 CSS px text = {13 * a.scale / px_mm * 72 / 25.4:.1f} pt in print"
      f" (panel c at {C.width / W:.3f} of its capture width)")
