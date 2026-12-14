# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""gallery.py OUT W H BG f1 .. f6: a 3 x 2 grid of trimmed panels, each scaled to fit its cell (gap 3 %), centred;
BG 'none' keeps transparency, else a hex colour."""
import sys
from PIL import Image
out, W, H, bg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
fs = sys.argv[5:11]
G = Image.new("RGBA", (W, H), (0, 0, 0, 0) if bg == "none" else Image.new("RGB", (1, 1), bg).getpixel((0, 0)) + (255,))
cw, ch = W / 3, H / 2; pad = 0.04
for k, f in enumerate(fs):
    im = Image.open(f).convert("RGBA")
    s = min(cw * (1 - 2 * pad) / im.size[0], ch * (1 - 2 * pad) / im.size[1])
    im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
    x = int((k % 3) * cw + (cw - im.size[0]) / 2); y = int((k // 3) * ch + (ch - im.size[1]) / 2)
    G.alpha_composite(im, (x, y))
if out.endswith(".webp"):
    G.save(out, quality=90, method=6)
else:
    (G if bg == "none" else G.convert("RGB")).save(out, dpi=(600, 600), optimize=True)
print(out, G.size)
