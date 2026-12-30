# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Builds fonts/CelerisFigureSans.ttf: the default (wght 400) instance of Atkinson Hyperlegible Next (SIL OFL 1.1,
fonts/OFL.txt) with a plain zero instead of the slashed one, renamed (the licence declares no Reserved Font Name; the
rename keeps the modified font apart from the original), its original copyright notice kept. It stays under the OFL. A
journal figure prints "0.7"; the slashed zero reads as an empty-set sign at figure sizes.

    python records/figures/make_font.py
"""
import os

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "fonts", "AtkinsonHyperlegibleNext.ttf")
DST = os.path.join(HERE, "fonts", "CelerisFigureSans.ttf")
DST_BOLD = os.path.join(HERE, "fonts", "CelerisFigureSans-Bold.ttf")
SRC_ITALIC = os.path.join(HERE, "fonts", "AtkinsonHyperlegibleNext-Italic.ttf")    # the family's italic (Google Fonts)
DST_ITALIC = os.path.join(HERE, "fonts", "CelerisFigureSans-Italic.ttf")
STEMS = {400: (91, 74), 700: None}   # side and top / bottom stroke widths of the zero; None: measured from the slashed one


def plain_zero(font):
    glyf = font["glyf"]
    coords, ends, flags = glyf["zero"].getCoordinates(glyf)
    n0 = ends[0] + 1                                           # contour 0: the outline; 1 and 2: the counter split by the slash
    outer = [tuple(map(float, c)) for c in coords[:n0]]
    counter = [tuple(map(float, c)) for c in coords[n0:]]
    STEM_X = min(c[0] for c in counter) - min(c[0] for c in outer)
    STEM_Y = min(c[1] for c in counter) - min(c[1] for c in outer)
    on = [bool(f & 1) for f in flags[:n0]]
    xs, ys = [p[0] for p in outer], [p[1] for p in outer]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    sx = (max(xs) - min(xs) - 2 * STEM_X) / (max(xs) - min(xs))
    sy = (max(ys) - min(ys) - 2 * STEM_Y) / (max(ys) - min(ys))
    inner = [(cx + (x - cx) * sx, cy + (y - cy) * sy) for x, y in outer]
    pen = TTGlyphPen(None)
    for pts, onc in ((outer, on), (inner[::-1], on[::-1])):
        # TrueType contour of on / off points -> qCurveTo segments
        k0 = onc.index(True)
        pts, onc = pts[k0:] + pts[:k0], onc[k0:] + onc[:k0]
        pen.moveTo(pts[0])
        buf = []
        for p, o in zip(pts[1:] + pts[:1], onc[1:] + onc[:1]):
            if o:
                (pen.qCurveTo(*buf, p) if buf else pen.lineTo(p))
                buf = []
            else:
                buf.append(p)
        if buf:
            pen.qCurveTo(*buf, pts[0])
        pen.closePath()
    g = pen.glyph()
    g.recalcBounds(glyf)
    glyf["zero"] = g
    # zero.tf (tabular) is a composite of zero: it follows; drop hinting tables that refer to the old outline
    for t in ("fpgm", "prep", "cvt "):
        if t in font:
            del font[t]


COPYRIGHT_NOTE = (". Modified Version (wght instance, plain zero; renamed Celeris Figure Sans) by the Celeris "
                  "authors, 2026.")


def rename(font, bold=False):
    """The family renamed; the copyright notice (name ID 0) kept as the original's (OFL 1.1 condition 2) with the
    modification added."""
    for rec in font["name"].names:
        try:
            t = rec.toUnicode()
        except UnicodeDecodeError:
            continue
        if rec.nameID == 0:
            if COPYRIGHT_NOTE not in t:
                rec.string = t.rstrip(". ") + COPYRIGHT_NOTE
            continue
        t2 = t.replace("Atkinson Hyperlegible Next", "Celeris Figure Sans").replace(
            "AtkinsonHyperlegibleNext", "CelerisFigureSans")
        if t2 != t:
            rec.string = t2


def build(weight, dst, src=SRC):
    f = TTFont(src)
    s = instancer.instantiateVariableFont(f, {"wght": weight}, updateFontNames=True)
    if src == SRC:
        plain_zero(s)
    rename(s)
    s["OS/2"].usWeightClass = weight
    s.save(dst)
    print("wrote", dst)


if __name__ == "__main__":
    build(400, DST)
    build(700, DST_BOLD)
    build(400, DST_ITALIC, SRC_ITALIC)    # species names; its zero keeps the slash (no digits are set in italics)
