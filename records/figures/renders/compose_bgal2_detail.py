# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figure: close-ups of the beta-galactosidase map and model laid out in a grid with plain labels, Celeris typeface
(NOTES_bgal2.md). Each panel is one render (bgal2_closeup.py, --single), framed on its content; or (the first version,
kept) two passes of bgal2_shot.py combined by multiplication (sticks path traced, mesh from the regular renderer).
    python compose_bgal2_detail.py OUT.png --single IMG1.png "label 1" [IMG2.png "label 2" ...] [--cols 2] [--pad 60]
    python compose_bgal2_detail.py OUT.png STICKS1.png MAP1.png "label 1" [...] [--thicken 3]
    python compose_bgal2_detail.py OUT.png --tmv STEM1 "Trp58,Arg59,..." [STEM2 "..." ...]     (the tmv_detail.png style)
--tmv: per panel STEM_surf.png (the transparent surface with the sticks, regular renderer), STEM_sticks.png (the sticks
alone, path traced, transparent background) and STEM_loc.png (each residue in its own flat colour, bgal2_site.py
--locate, in the order of --res): the sticks laid over the surface by alpha compositing (no pixel edits), each residue's
label set at the free spot nearest the end of its own pixels (away from the panel's centre), with a thin white halo;
"Name@x:y" places a label by hand (panel pixels of the 1600 px panel)."""
import argparse, os
import numpy as np
from PIL import Image, ImageChops, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts", "AtkinsonHyperlegibleNext.ttf")
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": ["Atkinson Hyperlegible Next", "DejaVu Sans"], "font.size": 8})
INK, INK2 = "#0b0b0b", "#52514e"

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("items", nargs="+")
ap.add_argument("--cols", type=int, default=2); ap.add_argument("--pad", type=int, default=60)
ap.add_argument("--single", action="store_true", help="one image per panel (IMG label pairs)")
ap.add_argument("--tmv", action="store_true", help="per panel: STEM and its residue labels (comma separated, --res order)")
ap.add_argument("--thicken", type=int, default=3, help="minimum-filter size widening the mesh lines (1: as rendered)")
a = ap.parse_args()
trip = ([[a.items[i], None, a.items[i + 1]] for i in range(0, len(a.items), 2)] if a.single or a.tmv else
        [a.items[i:i + 3] for i in range(0, len(a.items), 3)])
LOCATE = ["#ff0000", "#00c000", "#0000ff", "#ff00ff", "#00c0c0", "#c0c000"]      # bgal2_site.py LOCATE


def tmv_panel(stem, names, pad=150, size=1600):
    """surface + sticks (alpha composite) framed on their content; label anchors from the locator render."""
    import colorsys
    surf = Image.open(stem + "_surf.png").convert("RGBA")
    white = Image.new("RGBA", surf.size, (255, 255, 255, 255))
    c = Image.alpha_composite(Image.alpha_composite(white, surf), Image.open(stem + "_sticks.png").convert("RGBA")).convert("RGB")
    loc = np.asarray(Image.open(stem + "_loc.png").convert("RGB")).astype(float) / 255
    mx, mn = loc.max(2), loc.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    hue = np.array([[0.0]])
    r, g, b = loc[..., 0], loc[..., 1], loc[..., 2]
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    want = [colorsys.rgb_to_hsv(*[int(h[k:k + 2], 16) / 255 for k in (1, 3, 5)])[0] * 360 for h in LOCATE]
    ys, xs = np.where((np.asarray(c).astype(int) < 240).any(2))
    gx, gy = xs.mean(), ys.mean()
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) + 2 * pad
    cx, cy = (xs.max() + xs.min()) // 2, (ys.max() + ys.min()) // 2
    box = (cx - side // 2, cy - side // 2)
    out = Image.new("RGB", (side, side), "white")
    out.paste(c.crop((max(0, box[0]), max(0, box[1]), min(c.width, box[0] + side), min(c.height, box[1] + side))),
              (max(0, -box[0]), max(0, -box[1])))
    # label places: every residue's pixels from the locator render; each label at the free spot nearest its residue
    # (boxes around it scored on the ink they cover, other labels, and being nearer another residue's pixels)
    f = size / side
    ink = np.asarray(out.resize((size, size)).convert("L")) < 235
    cents, pts = [], []
    for k, name in enumerate(names):
        d = np.minimum(np.abs(hue - want[k]), 360 - np.abs(hue - want[k]))
        m = (sat > 0.55) & (mx > 0.25) & (d < 18)
        yy, xx = np.where(m)
        P = np.stack([(xx - box[0]) * f, (yy - box[1]) * f], 1) if m.sum() >= 30 else np.zeros((0, 2))
        pts.append(P)
        if len(P):          # the anchor: the residue's outer pixels (its side chain end), away from the panel's centre
            g = np.array([(gx - box[0]) * f, (gy - box[1]) * f]); dd = np.hypot(*(P - g).T)
            cents.append(P[dd >= np.quantile(dd, 0.6)].mean(0))
        else:
            cents.append(None)
    labels, taken = [], np.zeros_like(ink)
    for k, name in enumerate(names):
        if "@" in name:     # a label placed by hand: Name@x:y in the panel's 1600 px
            name, xy = name.split("@"); x, y = map(float, xy.split(":"))
            labels.append((x, y, name, "center")); continue
        if cents[k] is None:
            continue
        w, h = 34 * len(name) + 16, 74
        best = None
        for r in range(70, 460, 30):
            for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                cx, cy = cents[k][0] + r * np.cos(t), cents[k][1] + r * np.sin(t)
                x0, y0 = int(cx - w / 2), int(cy - h / 2)
                if x0 < 10 or y0 < 10 or x0 + w > size - 10 or y0 + h > size - 10:
                    continue
                cover = ink[y0:y0 + h, x0:x0 + w].mean() + 3 * taken[y0:y0 + h, x0:x0 + w].mean()
                dk = np.min(np.hypot(pts[k][:, 0] - cx, pts[k][:, 1] - cy))
                other = min([np.min(np.hypot(P[:, 0] - cx, P[:, 1] - cy)) for j, P in enumerate(pts) if j != k and len(P)] or [1e9])
                cost = 4 * cover + 0.004 * dk + (1.0 if other < dk else 0.0)
                if best is None or cost < best[0]:
                    best = (cost, cx, cy, x0, y0)
        if best:
            _, cx, cy, x0, y0 = best
            taken[y0:y0 + h, x0:x0 + w] = True
            labels.append((cx, cy, name, "center"))
    return out.resize((size, size), Image.LANCZOS), labels


def panel(sticks, mesh):
    s = Image.open(sticks).convert("RGB")
    if mesh is None:
        c = s
    else:
        m = Image.open(mesh).convert("RGB").resize(s.size, Image.LANCZOS)
        if a.thicken > 1:          # the mesh lines (1 px in the regular renderer) widened for print: a minimum filter
            m = m.filter(ImageFilter.MinFilter(a.thicken))
        c = ImageChops.multiply(s, m)
    ys, xs = np.where((np.asarray(c).astype(int) < 240).any(2))
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) + 2 * a.pad
    cx, cy = (xs.max() + xs.min()) // 2, (ys.max() + ys.min()) // 2
    box = (cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)
    out = Image.new("RGB", (side, side), "white")
    out.paste(c.crop((max(0, box[0]), max(0, box[1]), min(c.width, box[2]), min(c.height, box[3]))),
              (max(0, -box[0]), max(0, -box[1])))
    return out.resize((1600, 1600), Image.LANCZOS)


P = [tmv_panel(s, lab.split(",")) + (None,) if a.tmv else (panel(s, m), lab) for s, m, lab in trip]
rows = (len(P) + a.cols - 1) // a.cols
dpi = 600
fig = plt.figure(figsize=(a.cols * 1600 / dpi, rows * 1760 / dpi), dpi=dpi, facecolor="white")
import matplotlib.patheffects as pe
for k, item in enumerate(P):
    r, c = divmod(k, a.cols)
    ax = fig.add_axes([c / a.cols, 1 - (r + 1) / rows, 1 / a.cols, 1600 / 1760 / rows])
    y = 1 - r / rows - 0.012
    fig.text(c / a.cols + 0.012, y, "abcdefgh"[k], fontsize=9, color=INK, va="top")
    if a.tmv:
        im, labels, _ = item
        ax.imshow(im); ax.axis("off")
        for x, yy, t, ha in labels:
            ax.text(x, yy, t, fontsize=7.5, color=INK, ha=ha, va="center",
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    else:
        im, lab = item
        ax.imshow(im); ax.axis("off")
        fig.text(c / a.cols + 0.05, y, lab, fontsize=7, color=INK2, va="top")
fig.savefig(a.out, dpi=dpi, facecolor="white")
print(a.out, Image.open(a.out).size)
