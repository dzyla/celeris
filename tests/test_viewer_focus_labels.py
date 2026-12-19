# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model viewer's depth of field and labels (volume.js focusLens / focusAt / setLabels, modelview.js pointAt and its
labels), in headless Chromium on SwiftShader through the standalone view page (a Studio scene):

- the focus point follows the centred residue (the centre of rotation) and a re-centring; Ctrl + click on an atom puts it
  there (and does not pick); the focus offset and sharp depth are in A; an older look's sharp depth in box units is kept;
  the picture is sharpest about the focus point;
- Shift + V / setLabels hides every label: the residue labels on the view, the measurement labels, the overlays' text,
  and the exported picture is the one without labels.
Skipped without playwright and its Chromium."""
import base64
import io
import math
import os

import numpy as np
import pytest

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def _helices_pdb(path, n=14):
    """Two ideal alpha helices along y (chains A, B): A at x -6, z +6 (toward a viewer looking down -z), B at x +6, z -6
    - side by side on the screen, 12 A apart in depth. N, CA, C, O per residue."""
    lines, k = [], 1
    for ch, x0, z0 in (("A", -6.0, 6.0), ("B", 6.0, -6.0)):
        for i in range(n):
            a = math.radians(100.0 * i)
            for name, r, da, dz, el in (("N", 1.55, -28, -0.9, "N"), ("CA", 2.3, 0, 0.0, "C"), ("C", 1.65, 28, 0.9, "C"),
                                         ("O", 2.6, 40, 2.0, "O")):
                aa = a + math.radians(da)
                x, y, z = x0 + r * math.cos(aa), 1.5 * i + dz, z0 + r * math.sin(aa)
                lines.append(f"ATOM  {k:5d}  {name:<3s} ALA {ch}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {el}")
                k += 1
    open(path, "w", encoding="utf-8").write("\n".join(lines + ["END"]) + "\n")


def _png(url):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)


def _lap(img):
    """Squared Laplacian of the picture's grey (its high-frequency energy per pixel)."""
    g = img.mean(2)
    out = np.zeros_like(g)
    out[1:-1, 1:-1] = (g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]) ** 2
    return out


def _chain_mask(img, chain):
    """The pixels of a chain by its colour (the dashboard's scheme: A cyan, B amber)."""
    r, b = img[..., 0], img[..., 2]
    return (b - r > 50) if chain == "A" else (r - b > 50)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_focus_and_labels_in_a_browser(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    _helices_pdb(os.path.join(prj.root, "models", "helices.pdb"))
    base = rd.serve(prj.root)
    W, H = 480, 360
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": W, "height": H})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(rd._page_url(base, prj.root, bare=True))
            sp = {"version": 2, "objects": [{"model": {"path": "models/helices.pdb"}, "style": "sticks"}], "render_mode": "high",
                  "graphics": {"raytrace": "off", "dof": 1, "focusA": 0, "focusRangeA": 3}, "background": "white",
                  "labels": [{"select": "A:7"}, {"select": "B:7", "text": "chain B"}]}
            pg.evaluate("async s => await window.celerisView.apply(s)", sp)
            # looking down -z: the helices upright side by side, A 12 A nearer the eye than B
            pg.evaluate("""async () => { const v = window.celerisView.viewer, mv = window.celerisView.model;
                v.orientation = [0, 0, 0, 1]; mv.home(); await new Promise(r => setTimeout(r, 300)); }""")
            # 1. the focus point: the centre of rotation by default, the lens's plane there (offset 0); focusA in A
            st = pg.evaluate("""() => { const v = window.celerisView.viewer; return {pt: v.focusPoint, y: v.focusLens.y, z: v.focusLens.z, ka: v.focusLens.ka}; }""")
            assert st["pt"] is None and abs(st["y"]) < 1e-9 and abs(st["z"] - 3 * st["ka"]) < 1e-9, st
            y5 = pg.evaluate("() => { const v = window.celerisView.viewer; v.setGraphics({focusA: 5}); const y = v.focusLens.y; v.setGraphics({focusA: 0}); return y; }")
            assert abs(y5 - 5 * st["ka"]) < 1e-9, (y5, st)
            # an older look (sharp depth in box units, no focusRangeA): kept
            old = pg.evaluate("() => { const V = window.CelerisVolume; return V.graphicsSettings({dof: 0.3, focus: 0.1, focusRange: 0.4}).focusRangeA; }")
            assert old == 0
            # an older look's focus offset (box units) moves into the A slider once the box is known; the plane stays
            mig = pg.evaluate("""async () => { const v = window.celerisView.viewer, ka = v.focusLens.ka; v.setGraphics({focus: 0.1, focusA: 0});
                for (let i = 0; i < 100 && v.graphics.focus !== 0; i++) await new Promise(r => setTimeout(r, 100)); const g = v.graphics; const out = {focus: g.focus, focusA: g.focusA, y: v.focusLens.y, ka};
                v.setGraphics({focusA: 0}); return out; }""")
            assert mig["focus"] == 0 and abs(mig["focusA"] - 0.1 / mig["ka"]) < 1e-6 and abs(mig["y"] - 0.1) < 1e-6, mig
            # 2. Ctrl + click on an atom: the focus there (not a pick); the picture sharpest about it
            def atom_px(chain):
                return pg.evaluate("""(ch) => { const mv = window.celerisView.model, T = mv.trace, R = T.residues;
                    let best = null; for (let i = 0; i < T.n_atoms; i++) { if (R.chain[T.res[i]] !== ch || !/^CA/.test(T.name ? T.name[i] : 'CA')) continue;
                      if (String(R.key[T.res[i]]).split(':')[1] !== '7') continue; const p = mv.screenOf(i); if (p && isFinite(p.x)) { best = p; break; } }
                    const r = window.celerisView.viewer.gl.canvas.getBoundingClientRect(); return best ? [best.x + r.left, best.y + r.top, best.depth] : null; }""", chain)
            pa, pb = atom_px("A"), atom_px("B")
            assert pa and pb and abs(pa[2] - pb[2]) > 1e-3, (pa, pb)
            near, far = (pa, pb) if pa[2] < pb[2] else (pb, pa)
            near_ch, far_ch = ("A", "B") if pa[2] < pb[2] else ("B", "A")
            shots = {}
            for name, at in (("near", near), ("far", far)):
                pg.keyboard.down("Control"); pg.mouse.click(at[0], at[1]); pg.keyboard.up("Control")
                pg.wait_for_timeout(300)
                got = pg.evaluate("() => { const v = window.celerisView.viewer; return {pt: v.focusPoint, y: v.focusLens.y, sel: window.celerisView.model.state.hi}; }")
                assert got["pt"] is not None and got["sel"] < 0, got     # (the click set the focus, chose no residue)
                shots[name] = (got, _png(pg.evaluate("() => window.celerisView.viewer.snapshot({background: 'white', scale: 1, supersample: 1})")))
            assert shots["near"][0]["y"] < shots["far"][0]["y"] - 1e-3, (shots["near"][0], shots["far"][0])   # nearer: the plane toward the eye
            # the picked point (off the view's axis) sits on the lens's plane in the screen pass's own terms: its pixel's depth
            # code (a distance along the ray) taken to axial depth as FS_POST does is the plane's (within 1.5 A)
            ax = pg.evaluate("""([x, y]) => { const v = window.celerisView.viewer, gl = v.gl, r = gl.canvas.getBoundingClientRect();
                const D = v.readDepth(), d = D.data, Wd = D.w, Hd = D.h, px = Math.round((x - r.left) * Wd / r.width), py = Math.round((y - r.top) * Hd / r.height);
                const a = d[4 * ((Hd - 1 - py) * Wd + px) + 3] / 255, L = v.lens, f = L.focal, E = L.eye;
                const ux = (px + 0.5) / Wd * 2 - 1, uy = ((Hd - 1 - py) + 0.5) / Hd * 2 - 1, zk = f / Math.hypot(ux * Wd / Hd, uy, f);
                return {axial: (2 * a - 1 + E) * zk - E, ray: 2 * a - 1, y: v.focusLens.y, ka: v.focusLens.ka}; }""", [far[0], far[1]])
            assert abs(ax["axial"] - ax["y"]) < 1.5 * ax["ka"] + 2 / 255, ax
            a_near, a_far = shots["near"][1], shots["far"][1]
            if os.environ.get("MQ_SAVE"):
                from PIL import Image
                for k, im in (("near", a_near), ("far", a_far)): Image.fromarray(im.astype(np.uint8)).save(os.environ["MQ_SAVE"] + f"_{k}.png")
            # each chain sharper in the picture focused on it (the energy over its own pixels, either picture's)
            for ch, sharp_in, soft_in in ((near_ch, a_near, a_far), (far_ch, a_far, a_near)):
                m = _chain_mask(a_near, ch) | _chain_mask(a_far, ch)
                e_sharp, e_soft = _lap(sharp_in)[m].mean(), _lap(soft_in)[m].mean()
                assert m.sum() > 300 and e_sharp > 1.3 * e_soft, (ch, int(m.sum()), e_sharp, e_soft)
            # re-centring (a residue centred: setCenter) drops the picked point - the focus follows the centre
            back = pg.evaluate("""() => { const v = window.celerisView.viewer; v.setCenter([0.01, 0, 0]); return {pt: v.focusPoint, y: v.focusLens.y}; }""")
            assert back["pt"] is None and abs(back["y"]) < 1e-9, back
            # the Focus here tool: armed, the next plain click sets the focus
            pg.evaluate("() => window.celerisView.viewer.pickFocus(true)")
            pg.mouse.click(far[0], far[1])
            pg.wait_for_timeout(300)
            assert pg.evaluate("() => [!!window.celerisView.viewer.focusPoint, window.celerisView.viewer.focusPicking]") == [True, False]
            # 3. labels: shown, then hidden by Shift + V - none on the view's label layer, none in the export
            pg.evaluate("() => window.celerisView.viewer.setGraphics({dof: 0})")
            ink = """() => { const c = document.querySelector('canvas.mv-labels'); const g = c.getContext('2d'), d = g.getImageData(0, 0, c.width, c.height).data;
                let k = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) k++; return k; }"""
            pg.evaluate("() => { window.celerisView.viewer.setLabels(true); window.celerisView.model.redraw(); }")
            pg.wait_for_timeout(300)
            shown_ink = pg.evaluate(ink)
            with_labels = _png(pg.evaluate("async () => (await window.celerisView.snapshotAsync({scale: 1, background: 'white', samples: 0, fit: false})).url"))
            pg.mouse.move(5, 5)
            pg.keyboard.press("Shift+V")
            pg.wait_for_timeout(300)
            state = pg.evaluate("() => [window.celerisView.viewer.labelsShown, window.celerisView.viewer.gl.canvas.parentElement.classList.contains('v3-nolabels'), localStorage.getItem('celeris-v3-labels')]")
            assert state == [False, True, "off"], state
            pg.evaluate("() => window.celerisView.model.redraw()")
            pg.wait_for_timeout(300)
            hidden_ink = pg.evaluate(ink)
            without = _png(pg.evaluate("async () => (await window.celerisView.snapshotAsync({scale: 1, background: 'white', samples: 0, fit: false})).url"))
            assert shown_ink > 200 and hidden_ink == 0, (shown_ink, hidden_ink)
            assert np.abs(with_labels - without).sum(2).max() > 100          # the labels were in the export, and are gone
            # the export without labels is the picture of the scene with no labels at all
            sp2 = dict(sp, labels=[]); sp2["graphics"] = dict(sp["graphics"], dof=0)
            cam = pg.evaluate("() => window.celerisView.camera()")
            pg.evaluate("async ([s, c]) => { await window.celerisView.apply(s); }", [dict(sp2, camera=cam), None])
            none = _png(pg.evaluate("async () => (await window.celerisView.snapshotAsync({scale: 1, background: 'white', samples: 0, fit: false})).url"))
            assert np.abs(none - without).mean() < 1.0, np.abs(none - without).mean()
            pg.keyboard.press("Shift+V")                     # (back on: the browser's preference)
            assert pg.evaluate("() => window.celerisView.viewer.labelsShown") is True
            b.close()
    finally:
        rd.close()
    assert not errs, errs
