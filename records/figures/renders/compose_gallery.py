# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fig. 1 panels with a close-up (2026-11-17, fourth version): the path-traced overview (trimmed to the object) above a
path-traced close-up of the same map from the same direction (viewshot.py, camera zoom x3 - x3.5), the close-up at the
overview's width inside a thin grey frame. Layout only: no pixel of either render is changed.
    python compose_gallery.py OVERVIEW.png CLOSEUP.png OUT.png [--crop 0.0]   (crop: fraction cut from each side of the close-up)"""
import argparse
import numpy as np
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser()
ap.add_argument("overview"); ap.add_argument("closeup"); ap.add_argument("out")
ap.add_argument("--crop", type=float, default=0.0); ap.add_argument("--margin", type=float, default=0.03)
a = ap.parse_args()


def flat(p):
    im = Image.open(p).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    return bg.convert("RGB")


ov = flat(a.overview)
m = (np.asarray(ov).astype(int) < 250).any(2); ys, xs = np.where(m)
pad = int(a.margin * max(xs.max() - xs.min(), ys.max() - ys.min()))
ov = ov.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(ov.width, xs.max() + pad), min(ov.height, ys.max() + pad)))
cu = flat(a.closeup)
c = int(a.crop * cu.width)
cu = cu.crop((c, c, cu.width - c, cu.height - c))
w = ov.width
cu = cu.resize((w, round(cu.height * w / cu.width)), Image.LANCZOS)
gap = max(12, w // 30)
out = Image.new("RGB", (w, ov.height + gap + cu.height), "white")
out.paste(ov, (0, 0)); out.paste(cu, (0, ov.height + gap))
ImageDraw.Draw(out).rectangle([0, ov.height + gap, w - 1, out.height - 1], outline=(195, 199, 206), width=max(3, w // 300))
out.save(a.out); print(a.out, out.size)
