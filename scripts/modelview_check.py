#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The map + model view on scenes with known answers, in a real browser (web/volume.js, modelgeom.js, modelview.js; no dashboard).

    python scripts/modelview_check.py [--soft] [--shots DIR] [--stress 200000]

1. Depth: a ball of density with an atom in front of it, one inside and one behind, on one line of sight region. Solid: only the
   front one is seen. Transparent: the inside one and the behind one through the surface, the front one untouched, the behind one
   fainter than the inside one. Mesh: the front one whole, the others partly behind lines. Section / Slab: only the atom on the plane.
   Kept pixels: after the inside atom moved over 12 frames, each surface's picture equals a redraw without them, to the bit.
2. Overlay: a chiral fragment's own map (molmap.model_to_map), turned to a general view, with origin 0 and with a shifted origin: each
   atom's projected place against the density blob's centre in the picture, and the residue the pick target finds there.
   The editing hooks (web/modeledit.js) on the same scenes: atomNear at each atom's place, unproject(screenOf) = the atom's
   voxel, moveAtoms moves the drawn atom.
3. Focus and context: an ideal helix (N, CA, C, O, bonds) with residue 8 in focus (the zone 7-9), seen from outside at the zone's
   last peptide. In sticks, ribbon and trace: the drawing from the zone to the next residue is continuous on the screen (the
   pick target finds the model at every point of the bond C9 - N10, of C9 -> the ribbon's cut -> CA10, of CA9 - CA10); its
   focus half is coloured and the context half greyed (faint: saturation) and thinner (width across the bond); the ribbon is
   capped and bridged at both ends of the zone; the trace leaves out the pairs inside the zone; a context residue stays
   pickable; Off draws the context not at all, Normal as the focus.
4. --stress N: a synthetic trace of N atoms without bonds (as write_trace leaves one over 120k atoms): time to attach, frames, a focus.

Exit 1 on a failed check. Default: the machine's GPU (headless Chromium through ANGLE on EGL); --soft: SwiftShader. Needs python playwright.
"""
import argparse
import base64
import http.server
import io
import json
import math
import os
import shutil
import sys
import tempfile
import threading

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import gallery, molmap, webfiles              # noqa: E402
from celeris import modelval as mv                         # noqa: E402
from celeris.maputil import write_mrc                      # noqa: E402

WEB = os.path.join(os.path.dirname(os.path.abspath(gallery.__file__)), "web")
VOLUME_JS = webfiles.VOLUME_JS                             # the 3D viewer's script: its files, in loading order
VOLUME_TAGS = "".join(f'<script src="{n}"></script>' for n in VOLUME_JS)
MODELVIEW_JS = webfiles.MODELVIEW_JS                       # the map + model view's script: its files, in loading order
MODELVIEW_TAGS = "".join(f'<script src="{n}"></script>' for n in MODELVIEW_JS)
PAGE = """<!doctype html><meta charset="utf-8"><style>html,body{margin:0;background:#000}#w{position:relative;width:800px;height:800px}
#w canvas{position:absolute;inset:0;width:100%;height:100%;display:block}</style><div id="w"><canvas id="c"></canvas></div>
""" + VOLUME_TAGS + """<script src="sugars.js"></script><script src="modelgeom.js"></script>""" + MODELVIEW_TAGS
SETUP = """async ([url, trace]) => {
  const c = document.getElementById('c');
  window.V = window.CelerisVolume.create(c);
  await V.load(url);
  const t0 = performance.now();
  window.O = window.CelerisModelView.attach(V, c, trace, {});
  window.attachMs = performance.now() - t0;
  O.set({mode: 'sticks', colorBy: 'element', ligands: true, waters: true, fog: 0});
  V.setLighting('simple');
  V.state.q = [0, 0, 0, 1];
  V.setCenter([0, 0, 0], 0.03); V.setPan(0, 0); V.setDist(1.1);
  return V.head;
}"""


def trace_of(xyz_vox, elements, keys, apix, ca=()):
    res = list(range(len(keys)))
    return dict(map="m.mrc", apix=apix, origin=[0, 0, 0], n_atoms=len(xyz_vox), xyz=[float(c) for p in xyz_vox for c in p],
                element=list(elements), res=res, ca=list(ca), bonds=[], residues=dict(key=list(keys), chain=[k.split(":")[0] for k in keys]))


def payload(path, v, apix):
    write_mrc(path, v, apix)
    with open(path + ".pay", "wb") as f:
        f.write(gallery.volume_payload(path, dust=False))


class Result:
    def __init__(self):
        self.bad = []

    def check(self, name, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {name}  {detail}")
        if not ok:
            self.bad.append(name)


def picture(pg, shots=None, name=None):
    """The canvas, after the frame has been drawn (only the canvas: a CSS pixel per image pixel)."""
    pg.evaluate("() => new Promise(r => { V.redraw(); requestAnimationFrame(() => requestAnimationFrame(r)); })")
    pg.wait_for_function("() => !V.state.oTimer && V.state.oIso === V.state.iso", timeout=120000)     # the occupancy of a new level
    pg.wait_for_timeout(500)                # the sharp frame after a change
    png = pg.locator("#c").screenshot()
    if shots:
        with open(os.path.join(shots, name + ".png"), "wb") as f:
            f.write(png)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), float)


def disc(img, p, r=3):
    x, y = int(round(p["x"])), int(round(p["y"]))
    return img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)


def veil(c, ref, grey):
    """How much of the red atom is seen at c: 0 = the grey surface alone, 1 = the atom alone (by redness: shading of the
    surface does not read as atom)."""
    red = lambda x: x[0] - 0.5 * (x[1] + x[2])
    return float((red(c) - red(grey)) / max(red(ref) - red(grey), 1e-6))


def depth_scene(pg, base, tmp, res, shots):
    print("depth order")
    n, ap = 96, 1.0
    z, y, x = np.indices((n, n, n), dtype=np.float32) - n // 2
    v = np.clip(13.0 - np.sqrt(x * x + y * y + z * z), 0, 1.5) / 1.5
    v += 0.002 * np.random.default_rng(1).standard_normal(v.shape).astype(np.float32)
    payload(os.path.join(tmp, "ball.mrc"), v.astype(np.float32), ap)
    c = n // 2
    # one atom each, big enough to read pixels: front (+z towards the eye), inside, behind
    atoms = [(c + 5.5, c, c + 25), (c - 5.5, c, c), (c, c + 6, c - 25)]
    t = trace_of(atoms, ["O", "O", "O"], ["A:1:ION", "A:2:ION", "A:3:ION"], ap)   # lone atoms, red
    head = pg.evaluate(SETUP, [f"{base}/d/ball.mrc.pay", t])
    pg.evaluate("() => { O.set({width: 3}); V.setDist(1.15); }")
    P = pg.evaluate("() => [0, 1, 2].map(i => O.screenOf(i))")
    # 0..1 scale of the level: half of the ball's plateau
    pg.evaluate("(l) => V.setLevel(l)", 0.5)
    pg.evaluate("() => O.setSurface('solid')")
    pg.evaluate("(h) => V.setLevel(h)", head["max"] * 10)
    ref = [disc(picture(pg, shots, "depth_atoms"), p).mean(0) for p in P]
    res.check("atoms alone", all(np.abs(r).sum() > 60 for r in ref), f"{[np.round(r).tolist() for r in ref]}")
    pg.evaluate("(l) => V.setLevel(l)", 0.5)
    img = picture(pg, shots, "depth_solid")
    grey = img[int(P[1]["y"]) + 60, int(P[1]["x"]) + 25]        # the surface beside them
    res.check("the surface is drawn", grey.sum() > 100, f"{np.round(grey).tolist()}")
    f = [veil(disc(img, p).mean(0), r, grey) for p, r in zip(P, ref)]
    res.check("solid: front seen, inside and behind hidden", f[0] > 0.85 and abs(f[1]) < 0.1 and abs(f[2]) < 0.1, f"seen {np.round(f, 2).tolist()}")
    pg.evaluate("() => { O.setSurface('transparent'); O.set({transparency: 0.7}); }")
    img = picture(pg, shots, "depth_transparent")
    grey = img[int(P[1]["y"]) + 60, int(P[1]["x"]) + 25]
    f = [veil(disc(img, p).mean(0), r, grey) for p, r in zip(P, ref)]
    res.check("transparent: front untouched, inside through one surface, behind through two",
              f[0] > 0.9 and 0.25 < f[1] < 0.95 and 0.05 < f[2] < f[1], f"seen {np.round(f, 2).tolist()}")
    pg.evaluate("() => O.set({transparency: 0.0})")
    img = picture(pg, shots, "depth_transparent0")
    grey0 = img[int(P[1]["y"]) + 60, int(P[1]["x"]) + 25]
    f0 = [veil(disc(img, p).mean(0), r, grey0) for p, r in zip(P, ref)]
    res.check("transparency 0 reads as solid", f0[0] > 0.85 and abs(f0[1]) < 0.1 and abs(f0[2]) < 0.1, f"seen {np.round(f0, 2).tolist()}")
    pg.evaluate("() => { O.setSurface('mesh'); O.set({transparency: 0.7}); }")
    img = picture(pg, shots, "depth_mesh")
    near = [np.linalg.norm(disc(img, p, 5) - r, axis=1) for p, r in zip(P, ref)]
    frac = [float((d < 40).mean()) for d in near]
    res.check("mesh: front whole, inside and behind between the lines", frac[0] > 0.45 and frac[1] > 0.1 and frac[2] > 0.05, f"share of pixels with the atom's colour {np.round(frac, 2).tolist()}")
    # the same disc in the atoms-alone picture, for the front atom: no mesh line may cross it
    alone = pg.evaluate("(h) => { V.setLevel(h); }", head["max"] * 10)
    a0 = picture(pg)
    pg.evaluate("(l) => V.setLevel(l)", 0.5)
    img = picture(pg)
    d = np.abs(disc(img, P[0], 4) - disc(a0, P[0], 4)).sum(1)
    res.check("mesh: no line over the front atom", float(np.percentile(d, 90)) < 45, f"90 % of pixels differ by {np.percentile(d, 90):.0f}")
    # a new size (saved image, a resized window): the frame that makes its targets is drawn too
    snap = pg.evaluate("() => V.snapshot({background: 'shown', scale: 2})")
    big = np.asarray(Image.open(io.BytesIO(base64.b64decode(snap.split(",")[1]))).convert("RGB"), float)
    res.check("saved image at twice the pixels has the scene", big.shape[0] == 1600 and big.sum(2).max() > 200, f"{big.shape[1]} x {big.shape[0]}, brightest {big.sum(2).max():.0f}")
    pg.set_viewport_size({"width": 700, "height": 700})
    pg.evaluate("() => { document.getElementById('w').style.width = document.getElementById('w').style.height = '600px'; V.redraw(); }")
    small = picture(pg)
    res.check("a resized view has the scene", small.shape[0] == 600 and small.sum(2).max() > 200, f"{small.shape[1]} x {small.shape[0]}, brightest {small.sum(2).max():.0f}")
    pg.set_viewport_size({"width": 900, "height": 900})
    pg.evaluate("() => { document.getElementById('w').style.width = document.getElementById('w').style.height = '800px'; V.redraw(); }")
    # kept pixels (modelview FS_COMP keep): after an atom moved over several frames (as a refinement streams them), the
    # picture is the one a redraw without kept pixels makes - to the bit
    for surf in ("solid", "transparent", "mesh"):
        pg.evaluate(f"() => O.setSurface('{surf}')")
        picture(pg)
        pg.evaluate("""async (a) => { for (let k = 1; k <= 12; k++) { O.moveAtoms([1], [a[0] + 0.4 * k, a[1] - 0.3 * k, a[2]]);
          await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); } }""", list(atoms[1]))
        # a stream drawn at a reduced motion level (a software renderer's ladder) settles at level 0 in picture()'s sharp
        # frame, which is then drawn whole (another level, other composite keys): kept and full pictures are compared at
        # the stream's level, held by forceCoarse (level 3)
        pin = pg.evaluate("() => { const r = V.state.motionLevel > 0; if (r) V.state.forceCoarse = true; return r; }")
        kept_img = picture(pg)
        kept = pg.evaluate("() => O.stats.kept_tiles")
        pg.evaluate("() => { O.keepPixels = false; }")
        full = picture(pg)
        pg.evaluate("() => { O.keepPixels = true; V.state.forceCoarse = false; }")
        dmax = float(np.abs(kept_img - full).max())
        res.check(f"{surf}: kept pixels after atoms moved = a full redraw", kept > 0 and dmax == 0, f"kept tiles {kept}, largest difference {dmax:.0f}" + (" (at the stream's motion level)" if pin else ""))
        pg.evaluate("(a) => O.moveAtoms([1], a)", list(atoms[1]))
    # clipping: the plane through the centre
    pg.evaluate("() => { O.setSurface('transparent'); O.set({clip: 'slab', clip_depth_a: 0, clip_thick_a: 4}); }")
    img = picture(pg, shots, "depth_slab")
    grey = img[int(P[1]["y"]) + 60, int(P[1]["x"]) + 25]
    f = [veil(disc(img, p).mean(0), r, grey) for p, r in zip(P, ref)]
    res.check("slab: only the atom in the slab", f[1] > 0.4 and abs(f[0]) < 0.15 and abs(f[2]) < 0.15, f"seen {np.round(f, 2).tolist()}")
    pg.evaluate("() => O.set({clip: 'section', clip_thick_a: 2})")
    img = picture(pg, shots, "depth_section")
    res.check("section: the ball's slice on the plane, its atom cut on it", img[int(P[1]["y"]) + 60, int(P[1]["x"]) + 25].sum() > 150 and img[20, 20].sum() < 60,
              f"inside {np.round(img[int(P[1]['y']) + 60, int(P[1]['x']) + 25]).tolist()}, outside {np.round(img[20, 20]).tolist()}")
    f1 = np.linalg.norm(disc(img, P[1]).mean(0) - img[int(P[1]["y"]) + 60, int(P[1]["x"]) + 25])
    res.check("section: atom on the plane differs from the map", f1 > 40, f"{f1:.0f}")
    pg.evaluate("() => O.set({clip: 'off'})")
    pg.evaluate("() => O.dispose()")


def overlay_scene(pg, base, tmp, res, shots):
    print("model on its map, general view")
    # distances differ: one hand only
    frag = np.array([[0.0, 0.0, 0.0], [22.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 38.0], [20.0, 24.0, 14.0]])
    frag -= frag.mean(0)
    q = [0.21, -0.38, 0.11, 0.893]          # a general turn
    for name, box, apix, origin in (("origin0", 128, 1.0, (0.0, 0.0, 0.0)), ("shifted", 128, 1.0, (-211.0, 73.5, 402.25)), ("pixel", 150, 0.85, (31.0, -17.0, 9.0))):
        centre = np.asarray(origin) + box * apix / 2 + [2.0, -3.0, 1.5]
        xyz = frag + centre
        k = len(xyz)
        m = mv.Model(xyz=xyz, element=np.array(["S"] * k), b=np.full(k, 20.0, np.float32), occ=np.ones(k, np.float32), name=np.array(["SG"] * k),
                     resname=np.array(["CYS"] * k), chain=np.array(["A"] * k), resseq=np.array([str(i + 1) for i in range(k)]), het=np.zeros(k, bool))
        v, ap, org = molmap.model_to_map(m, 5.0, apix=apix, box=box, origin_a=np.asarray(origin), filter="gaussian", dev="cpu")
        payload(os.path.join(tmp, name + ".mrc"), v, ap)
        tr = os.path.join(tmp, name + ".json")
        mv.write_trace(tr, m, ap, org, name + ".mrc")
        with open(tr) as f:
            t = json.load(f)
        head = pg.evaluate(SETUP, [f"{base}/d/{name}.mrc.pay", t])
        pg.evaluate("(q) => { V.state.q = q; O.set({mode: 'off'}); O.setSurface('solid'); V.setDist(1.5); }", q)
        pg.evaluate("(l) => V.setLevel(l)", head["min"] + 0.35 * (head["max"] - head["min"]))
        img = picture(pg, shots, f"overlay_{name}_map")
        P = pg.evaluate(f"() => Array.from({{length: {k}}}, (_, i) => O.screenOf(i))")
        err = []
        lum = np.maximum(img.sum(2) - 60, 0)
        for p in P:
            x0, y0 = int(p["x"]), int(p["y"])
            yy, xx = np.mgrid[max(0, y0 - 35):min(img.shape[0], y0 + 36), max(0, x0 - 35):min(img.shape[1], x0 + 36)]
            w = (lum[yy, xx] > 0) * (np.hypot(xx - p["x"], yy - p["y"]) < 35)
            err.append(math.hypot((xx * w).sum() / max(w.sum(), 1) - p["x"], (yy * w).sum() / max(w.sum(), 1) - p["y"]) if w.sum() else 999)
        a_px = 800 * 1.8 / (2 * 1.5 * box)  # about, for the message
        res.check(f"{name}: each blob on its atom", max(err) < 6, f"centre to atom {np.round(err, 1).tolist()} px (~{a_px:.1f} px/A at the centre)")
        pg.evaluate("() => { O.set({mode: 'sticks', width: 3}); }")
        pg.evaluate("(h) => V.setLevel(h)", head["max"] * 10)
        picture(pg, shots, f"overlay_{name}_atoms")
        hit = pg.evaluate("(P) => P.map(p => { const r = document.getElementById('c').getBoundingClientRect(); return O.pickAt(r.left + p.x, r.top + p.y); })", P)
        ids = [h if isinstance(h, int) else (h.get("res") if isinstance(h, dict) else h) for h in hit]
        res.check(f"{name}: the pick target finds each residue at its place", ids == list(range(k)), f"{ids}")
        # the editing hooks (modeledit.js): a pointer at an atom's place finds it, unproject at its depth gives its voxel back,
        # a moved atom is drawn where it was moved
        ed = pg.evaluate("""(P) => { const r = document.getElementById('c').getBoundingClientRect(), X = O.screenOf(0);
          const near = P.map(p => { const h = O.atomNear(r.left + p.x, r.top + p.y); return h ? h.atom : -1; });
          const back = P.map((p, i) => { const s = O.screenOf(i); return O.unproject(r.left + s.x, r.top + s.y, s.depth); });
          O.moveAtoms([0], [back[0][0] + 3, back[0][1], back[0][2]]); const Y = O.screenOf(0); O.moveAtoms([0], back[0]);
          return {near, back, moved: Math.hypot(Y.x - X.x, Y.y - X.y)}; }""", P)
        vox = np.asarray(t["xyz"]).reshape(-1, 3)
        err = np.abs(np.asarray(ed["back"]) - vox).max()
        res.check(f"{name}: atomNear finds each atom under its place", ed["near"] == list(range(k)), f"{ed['near']}")
        res.check(f"{name}: unproject(screenOf(atom)) is the atom's voxel", err < 0.1, f"max error {err:.3g} voxel")
        res.check(f"{name}: moveAtoms moves the drawn atom", ed["moved"] > 1.0, f"{ed['moved']:.1f} px for 3 voxels")
        pg.evaluate("() => O.dispose()")


def helix_trace(n=16, apix=1.0, centre=32.0):
    """An ideal helix of n residues with N, CA, C, O and bonds (peptide bonds C(i) - N(i + 1)) about the z axis through
    (centre, centre), in voxels of a box of apix."""
    xyz, el, res, ca, bonds = [], [], [], [], []
    cas = [(2.3 * math.cos(math.radians(100 * i)), 2.3 * math.sin(math.radians(100 * i)), 1.5 * (i - n / 2)) for i in range(n)]
    for i in range(n):
        p = np.asarray(cas[i])
        prv = np.asarray(cas[i - 1]) if i else 2 * p - np.asarray(cas[1])
        nxt = np.asarray(cas[i + 1]) if i + 1 < n else 2 * p - np.asarray(cas[i - 1])
        out = np.array([p[0], p[1], 0.0]); out /= np.linalg.norm(out)
        b = len(xyz)
        for e, q in (("N", p + 0.38 * (prv - p)), ("C", p), ("C", p + 0.4 * (nxt - p)), ("O", p + 0.4 * (nxt - p) + 1.2 * out)):
            xyz.append(((q + [centre, centre, centre]) / apix).tolist()); el.append(e); res.append(i)
        ca.append(b + 1)
        bonds += [b, b + 1, b + 1, b + 2, b + 2, b + 3] + ([b - 2, b] if i else [])
    keys = [f"A:{i + 1}:ALA" for i in range(n)]
    return dict(map="h.mrc", apix=apix, origin=[0, 0, 0], n_atoms=len(xyz), xyz=[c for p in xyz for c in p], element=el, res=res, ca=ca,
                bonds=bonds, residues=dict(key=keys, chain=["A"] * n))


QUAT = """(R) => {       // columns right, up, back (box axes) -> the viewer's quaternion
  const m = (c, r) => R[c][r], t = m(0, 0) + m(1, 1) + m(2, 2);
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; return [(m(1, 2) - m(2, 1)) / s, (m(2, 0) - m(0, 2)) / s, (m(0, 1) - m(1, 0)) / s, 0.25 * s]; }
  if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2)) { const s = Math.sqrt(1 + m(0, 0) - m(1, 1) - m(2, 2)) * 2; return [0.25 * s, (m(1, 0) + m(0, 1)) / s, (m(2, 0) + m(0, 2)) / s, (m(1, 2) - m(2, 1)) / s]; }
  if (m(1, 1) > m(2, 2)) { const s = Math.sqrt(1 + m(1, 1) - m(0, 0) - m(2, 2)) * 2; return [(m(1, 0) + m(0, 1)) / s, 0.25 * s, (m(2, 1) + m(1, 2)) / s, (m(2, 0) - m(0, 2)) / s]; }
  const s = Math.sqrt(1 + m(2, 2) - m(0, 0) - m(1, 1)) * 2; return [(m(2, 0) + m(0, 2)) / s, (m(2, 1) + m(1, 2)) / s, 0.25 * s, (m(0, 1) - m(1, 0)) / s];
}"""


def context_scene(pg, base, tmp, res, shots):
    print("focus and context: the zone's bonds to the rest")
    n, ap = 64, 1.0
    payload(os.path.join(tmp, "h.mrc"), (0.001 * np.random.default_rng(2).standard_normal((n, n, n))).astype(np.float32), ap)
    t = helix_trace()
    head = pg.evaluate(SETUP, [f"{base}/d/h.mrc.pay", t])
    pg.evaluate("(h) => { V.setLevel(h); O.set({colorBy: 'chain', fog: 0, nbr_a: 0, context: 'faint'}); }", head["max"] * 10)
    # the view: the helix axis (z) across the screen, the eye outside the zone's last peptide C9 - N10 (atoms 34, 36)
    c9, n10, ca9, ca10 = 4 * 8 + 2, 4 * 9, 4 * 8 + 1, 4 * 9 + 1
    X = np.asarray(t["xyz"]).reshape(-1, 3)
    mid = 0.5 * (X[c9] + X[n10])
    back = np.array([mid[0] - 32, mid[1] - 32, 0.0]); back /= np.linalg.norm(back)
    right = np.array([0.0, 0.0, 1.0]); up = np.cross(back, right)
    q = pg.evaluate(QUAT, [right.tolist(), up.tolist(), back.tolist()])

    def pick_at_atom(i):         # the residue the pick target has at an atom's place
        return pg.evaluate("(i) => { const s = O.screenOf(i), rc = document.getElementById('c').getBoundingClientRect(); return O.pickAt(rc.left + s.x, rc.top + s.y); }", i)

    def view(mode, ctx="faint"):
        # centred first with nothing chosen, then residue 8 chosen with the camera staying: centreAt moves the active area
        # to the view's centre when a residue is chosen (modelview.js areaNow), which is not the zone 7-9 checked here
        pg.evaluate("([m, c, q, mid]) => { O.set({mode: m, context: c}); O.unfocus(); V.state.q = q; O.centreAt(mid, {span_a: 11, animate: false}); O.focus(7, {animate: false, fly: false}); }",
                    [mode, ctx, q, mid.tolist()])

    def ids_along(pts, k=81):
        return pg.evaluate("""([P, k]) => { const r = document.getElementById('c').getBoundingClientRect(), L = [];
          for (let q = 1; q < P.length; q++) L.push(Math.hypot(P[q].x - P[q - 1].x, P[q].y - P[q - 1].y));
          const tot = L.reduce((a, b) => a + b, 0), out = [];
          for (let m = 0; m < k; m++) { let d = tot * m / (k - 1), q = 0; while (q < L.length - 1 && d > L[q]) { d -= L[q]; q++; }
            const u = L[q] > 0 ? d / L[q] : 0; out.push(O.pickAt(r.left + P[q].x + u * (P[q + 1].x - P[q].x), r.top + P[q].y + u * (P[q + 1].y - P[q].y))); }
          return out; }""", [pts, k])

    def scr(i):
        return pg.evaluate("(i) => O.screenOf(i)", i)

    def proj(P):                 # a voxel -> CSS px of the canvas (modelview's project)
        return pg.evaluate("""(P) => { const hd = V.head, cam = V.camera(), G = CelerisModelGeom, {s, o} = G.voxToBox(hd), r = cam.rot, c = cam.ctr;
          const px = P[0] * s[0] + o[0] - c[0], py = P[1] * s[1] + o[1] - c[1], pz = P[2] * s[2] + o[2] - c[2];
          const c0 = r[0] * px + r[1] * py + r[2] * pz, c1 = r[3] * px + r[4] * py + r[5] * pz, c2 = r[6] * px + r[7] * py + r[8] * pz;
          const dz = cam.dist - c2, cv = document.getElementById('c'), W = cv.clientWidth, H = cv.clientHeight;
          return {x: ((c0 + cam.pan[0]) * 1.8 / (dz * W / H) + 1) / 2 * W, y: (1 - (c1 + cam.pan[1]) * 1.8 / dz) / 2 * H}; }""", P)

    def along(pts, f):           # the point at fraction f of a polyline's length
        L = [math.hypot(pts[q]["x"] - pts[q - 1]["x"], pts[q]["y"] - pts[q - 1]["y"]) for q in range(1, len(pts))]
        d, q = f * sum(L), 0
        while q < len(L) - 1 and d > L[q]:
            d -= L[q]; q += 1
        u = d / L[q] if L[q] else 0
        return {"x": pts[q]["x"] + u * (pts[q + 1]["x"] - pts[q]["x"]), "y": pts[q]["y"] + u * (pts[q + 1]["y"] - pts[q]["y"])}

    def sat(img, p):
        c = disc(img, p, 1).mean(0)
        return float(c.max() - c.min()), float(c.mean())

    def width(a, b, f, resi):
        """Pixels of residue resi across the bond a-b at fraction f of it (screen)."""
        return pg.evaluate("""([a, b, f, r_]) => { const A = O.screenOf(a), B = O.screenOf(b), rc = document.getElementById('c').getBoundingClientRect();
          const x = A.x + f * (B.x - A.x), y = A.y + f * (B.y - A.y), L = Math.hypot(B.x - A.x, B.y - A.y), nx = -(B.y - A.y) / L, ny = (B.x - A.x) / L;
          let w = 0; for (let s = -30; s <= 30; s += 0.5) if (O.pickAt(rc.left + x + s * nx, rc.top + y + s * ny) === r_) w += 0.5; return w; }""", [a, b, f, resi])

    for mode in ("sticks", "ribbon", "trace"):
        view(mode)
        img = picture(pg, shots, f"context_{mode}")
        if mode == "sticks":
            path, a, b = [scr(c9), scr(n10)], c9, n10
        elif mode == "trace":
            path, a, b = [scr(ca9), scr(ca10)], ca9, ca10
        else:
            cas = [X[4 * i + 1] for i in (7, 8, 9, 10)]
            P = [(-cas[0][k] + 9 * cas[1][k] + 9 * cas[2][k] - cas[3][k]) / 16 for k in range(3)]     # the ribbon's cut: the spline at u = 0.5
            path = [scr(c9), proj(P), scr(ca10)]
            a, b = c9, ca10
        ids = ids_along(path)
        gap = sum(1 for x in ids if x < 0)
        res.check(f"{mode}: the zone's bond to the next residue continuous on the screen", gap == 0 and set(ids) >= {8, 9},
                  f"{gap} of {len(ids)} points on nothing, residues met {sorted(set(ids))}")
        near, far = along(path, 0.15), along(path, 0.85)
        if mode == "ribbon":     # (the bridge is short and goes into the ribbon at once: the zone's C-alpha - C bond)
            near = along([scr(ca9), scr(c9)], 0.5)
        (sf, lf), (sc, lc) = sat(img, near), sat(img, far)
        res.check(f"{mode}: focus half coloured, context half greyed", sf > 60 and sc < 0.5 * sf, f"saturation focus {sf:.0f} / context {sc:.0f}")
        if mode == "sticks":
            wf, wc = width(a, b, 0.25, 8), width(a, b, 0.75, 9)
            res.check("sticks: the context half thinner", wf > 1.25 * wc > 0, f"across the bond {wf:.1f} / {wc:.1f} px")
            hit = pick_at_atom(4 * 12 + 1)
            res.check("a context residue is picked at its atom", hit == 12, f"{hit}")
            near_a = pg.evaluate("(i) => { const s = O.screenOf(i), rc = document.getElementById('c').getBoundingClientRect(); const h = O.atomNear(rc.left + s.x, rc.top + s.y); return h ? h.atom : -1; }", 4 * 12 + 1)
            res.check("atomNear finds a context atom (tug, R)", near_a == 4 * 12 + 1, f"{near_a}")
        st = pg.evaluate("() => O.stats")
        if mode == "ribbon":
            res.check("ribbon: capped and bridged at both ends of the zone", st.get("bridges") == 2 and st.get("ribbon_caps", 0) > 0, f"bridges {st.get('bridges')}, cap triangles {st.get('ribbon_caps')}")
        if mode == "trace":
            res.check("trace: no C-alpha pair inside the zone (its backbone joins it)", st.get("trace_pairs") == 15 - 2, f"{st.get('trace_pairs')} pairs of 15")
    for ctx in ("off", "normal"):
        view("sticks", ctx)
        img = picture(pg, shots, f"context_sticks_{ctx}")
        hit = pick_at_atom(4 * 12 + 1)
        far = along([scr(c9), scr(n10)], 0.85)
        sc, _ = sat(img, far)
        if ctx == "off":
            res.check("context off: not drawn", hit == -1, f"pick at a context atom {hit}")
        else:
            res.check("context normal: as the focus", hit == 12 and sc > 60, f"pick {hit}, saturation of the context half {sc:.0f}")
    pg.evaluate("() => O.dispose()")


def stress(pg, base, tmp, res, N):
    print(f"stress: {N} atoms, no bonds")
    rng = np.random.default_rng(0)
    box = 256
    payload(os.path.join(tmp, "big.mrc"), (rng.standard_normal((box, box, box)).astype(np.float32) * 0.01 + np.clip(90 - np.sqrt(((np.indices((box, box, box), dtype=np.float32) - box // 2) ** 2).sum(0)), 0, 1)).astype(np.float32), 1.0)
    # chains of 3.8 A steps, 5 atoms a residue, inside a ball of 85 A
    xyz, el, keys, res_i, ca, r = [], [], [], [], [], 0
    per_chain = 400
    chain = 0
    while len(xyz) < N:
        p = rng.normal(size=3); p = box / 2 + p / np.linalg.norm(p) * rng.uniform(0, 80)
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        for i in range(per_chain):
            d = d + 0.35 * rng.normal(size=3); d /= np.linalg.norm(d)
            p = p + 3.8 * d
            if np.linalg.norm(p - box / 2) > 85:
                d = (box / 2 - p); d /= np.linalg.norm(d)
            ca.append(len(xyz))
            xyz.append(p.tolist()); el.append("C")
            for k, e in enumerate("NCOC"):
                xyz.append((p + rng.normal(size=3) * 0.8).tolist()); el.append(e)
            res_i += [r] * 5
            keys.append(f"{chain % 26 + 10:x}{chain // 26}:{i + 1}:ALA")
            r += 1
        chain += 1
    t = dict(map="big.mrc", apix=1.0, origin=[0, 0, 0], n_atoms=len(xyz), xyz=[round(c, 2) for p in xyz for c in p], element=el, res=res_i, ca=ca, bonds=[],
             residues=dict(key=keys, chain=[k.split(":")[0] for k in keys]))
    with open(os.path.join(tmp, "big.trace.json"), "w") as f:
        json.dump(t, f)
    out = pg.evaluate("""async ([u, tu]) => {
      const t = await (await fetch(tu)).json();
      const c = document.getElementById('c'); window.V = window.CelerisVolume.create(c); await V.load(u);
      const t0 = performance.now(); window.O = window.CelerisModelView.attach(V, c, t, {}); const attach = performance.now() - t0;
      O.set({mode: 'ribbon', colorBy: 'chain'}); O.setSurface('transparent'); V.setLevel(V.head.min + 0.5 * (V.head.max - V.head.min)); V.setDist(1.5);
      const a = V.timing(3);
      const t1 = performance.now(); O.focus(Math.floor(t.residues.key.length / 2), {animate: false}); const focus = performance.now() - t1;
      const b = V.timing(3);
      O.unfocus(); const t2 = performance.now(); O.set({mode: 'sticks'}); const sticks = performance.now() - t2;
      const c3 = V.timing(2);
      return {atoms: t.n_atoms, stats: O.stats, attach_ms: Math.round(attach), focus_ms: Math.round(focus), all_sticks_ms: Math.round(sticks),
              ribbon_frame_ms: [a.sharp, a.moving].map(x => +x.toFixed(1)), zone_frame_ms: [b.sharp, b.moving].map(x => +x.toFixed(1)), all_sticks_frame_ms: [c3.sharp, c3.moving].map(x => +x.toFixed(1))};
    }""", [f"{base}/d/big.mrc.pay", f"{base}/d/big.trace.json"])
    print("  ", json.dumps(out))
    res.check("attach under 5 s (ribbon, secondary structure)", out["attach_ms"] < 5000, f"{out['attach_ms']} ms")
    res.check("a focus under 1 s", out["focus_ms"] < 1000, f"{out['focus_ms']} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--shots", default="")
    ap.add_argument("--stress", type=int, default=0)
    ap.add_argument("--chrome", default="", help="browser binary (default: playwright's headless shell)")
    ap.add_argument("--angle", default="gl-egl", help="ANGLE back end for the GPU run: gl-egl, or vulkan (on some Linux machines "
                    "gl-egl is Mesa's llvmpipe in a headless browser; the renderer line says which)")
    a = ap.parse_args()
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
    from playwright.sync_api import sync_playwright
    tmp = tempfile.mkdtemp(prefix="modelview_check_")
    with open(os.path.join(tmp, "index.html"), "w") as f:
        f.write(PAGE)
    for fn in (*VOLUME_JS, "sugars.js", "modelgeom.js", *MODELVIEW_JS):
        shutil.copy(os.path.join(WEB, fn), tmp)
    os.symlink(tmp, os.path.join(tmp, "d"))

    class Q(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *x, **k):
            super().__init__(*x, directory=tmp, **k)

        def log_message(self, *x):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Q)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    res, errs = Result(), []
    flags = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] if a.soft else (
        ["--use-angle=vulkan", "--enable-features=Vulkan"] if a.angle == "vulkan" else ["--use-gl=angle", f"--use-angle={a.angle}"]) + ["--ignore-gpu-blocklist", "--enable-gpu"]
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=flags, executable_path=a.chrome or None)
            pg = b.new_page(viewport={"width": 900, "height": 900})
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: errs.append(m.text) if m.type in ("error",) else None)
            pg.goto(base + "/index.html")
            print("renderer:", pg.evaluate("() => { const g = document.createElement('canvas').getContext('webgl2'), e = g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); }"))
            depth_scene(pg, base, tmp, res, a.shots)
            pg.reload()
            overlay_scene(pg, base, tmp, res, a.shots)
            pg.reload()
            context_scene(pg, base, tmp, res, a.shots)
            if a.stress:
                pg.reload()
                stress(pg, base, tmp, res, a.stress)
            b.close()
    finally:
        srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    res.check("no JavaScript errors", not errs, "; ".join(errs[:3]))
    print("FAILED: " + ", ".join(res.bad) if res.bad else "all passed")
    return 1 if res.bad else 0


if __name__ == "__main__":
    sys.exit(main())
