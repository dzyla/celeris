# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""post.py SRC_DIR OUT_DIR: trim each final render to its content (alpha bbox + margin), write
web/<name>.webp + .png (long side 1400, transparent) and print/<name>.png (full resolution on white, 600 dpi tag)."""
import sys, os
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/web", exist_ok=True); os.makedirs(f"{out}/print", exist_ok=True)
for f in sorted(os.listdir(src)):
    if not f.endswith(".png"):
        continue
    im = Image.open(f"{src}/{f}").convert("RGBA")
    a = im.getchannel("A")
    bb = a.point(lambda v: 255 if v > 8 else 0).getbbox()
    if bb is None:
        print("EMPTY", f); continue
    w, h = bb[2] - bb[0], bb[3] - bb[1]; m = int(0.03 * max(w, h))
    touch = [bb[0] <= 1, bb[1] <= 1, bb[2] >= im.size[0] - 1, bb[3] >= im.size[1] - 1]
    box = (max(0, bb[0] - m), max(0, bb[1] - m), min(im.size[0], bb[2] + m), min(im.size[1], bb[3] + m))
    c = im.crop(box)
    n = f[:-4]
    wb = c.copy(); s = 1400 / max(wb.size)
    if s < 1: wb = wb.resize((round(wb.size[0] * s), round(wb.size[1] * s)), Image.LANCZOS)
    wb.save(f"{out}/web/{n}.webp", quality=90, method=6); wb.save(f"{out}/web/{n}.png", optimize=True)
    pr = Image.new("RGBA", c.size, (255, 255, 255, 255)); pr.alpha_composite(c)
    pr.convert("RGB").save(f"{out}/print/{n}.png", dpi=(600, 600), optimize=True)
    print(f, im.size, "->", c.size, "web", wb.size, "edge-touch", touch)
