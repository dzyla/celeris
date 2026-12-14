# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""rt-clip: the path tracer honours the clip of the
regular picture. Headless Chromium on SwiftShader; skipped without playwright and its Chromium.

A Studio scene of two ideal helices (chains A, B) seen side on, one behind the other: a slab about either one traces
(no fallback to the regular renderer), shows that chain only - nothing in front of the near plane, nothing beyond the far
plane - and covers the pixels the regular picture's slab covers. A map cut open (volume.js setCut 'cut') traces too, with
the regular picture's coverage. The traced pictures with no clip are unchanged (programs with the clip uniforms off: RTX 5080
and SwiftShader exports compared with those of a build without the clip, max |diff| 0)."""
import base64
import io
import os

import numpy as np
import pytest

from test_model_lighting import _chromium, _helices_pdb

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"


def _png(url):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)


def _mask(im):
    return np.abs(im - 255).sum(2) > 40


def _iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_slab_traces_with_the_regular_pictures_coverage(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    from celeris.viewspec import SPEC_VERSION
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    _helices_pdb(os.path.join(prj.root, "models", "helices.pdb"))
    base = rd.serve(prj.root)
    out = {}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 200, "height": 150})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(rd._page_url(base, prj.root, bare=True))
            for name, clip in (("off", None), ("near", 4.5), ("far", -4.5)):
                sp = {"version": SPEC_VERSION, "objects": [{"model": {"path": "models/helices.pdb"}, "style": "cartoon"}],
                      "graphics": {"raytrace": "progressive", "rtSamples": 4}, "background": "white"}
                if clip is not None:
                    sp["clip"] = {"mode": "slab", "depth_a": clip, "thick_a": 7}
                pg.evaluate("async s => await window.celerisView.apply(s)", sp)
                # looking along x (the helices 9 A apart along x: one in front of the other, both along z)
                out[name] = pg.evaluate("""async () => { const v = window.celerisView, vw = v.viewer, mv = v.model;
                  vw.orientation = [0, Math.SQRT1_2, 0, Math.SQRT1_2]; await new Promise(r => setTimeout(r, 300));
                  const raster = vw.snapshot({background: 'white', scale: 1, supersample: 1});
                  const t = await v.snapshotAsync({scale: 1, background: 'white', samples: 4});
                  return {raster, traced: t.url, reason: t.reason, done: t.traced, clip: mv.state.clip}; }""")
            b.close()
    finally:
        rd.close()
    assert not errs, errs
    for k in ("off", "near", "far"):
        assert out[k]["done"] and not out[k]["reason"], (k, out[k]["reason"])       # traced (before: the regular renderer)
    assert out["near"]["clip"] == "planes" and out["off"]["clip"] == "off"     # (a slab: its two planes since version 16)
    m = {k: (_mask(_png(v["raster"])), _mask(_png(v["traced"]))) for k, v in out.items()}
    c = {k: (_png(v["raster"])[m[k][0]].mean(0), _png(v["traced"])[m[k][1]].mean(0)) for k, v in out.items()}
    for k, (r, t) in m.items():
        assert r.sum() > 400 and t.sum() > 400, (k, r.sum(), t.sum())
        assert _iou(r, t) > 0.8, (k, _iou(r, t))                 # the traced slab covers what the regular one covers
    # each slab holds one helix: the two slabs' colours differ, and the traced picture's colour is its own slab's in the
    # regular picture (the chain in front of the near plane, or beyond the far one, is not drawn)
    for i in (0, 1):
        assert np.abs(c["near"][i] - c["far"][i]).sum() > 60, (c["near"][i], c["far"][i])
    for k, o in (("near", "far"), ("far", "near")):
        assert np.abs(c[k][1] - c[k][0]).sum() < np.abs(c[k][1] - c[o][0]).sum(), (k, c)
    # the whole scene's front chain is the near slab's
    assert np.abs(c["off"][1] - c["near"][0]).sum() < np.abs(c["off"][1] - c["far"][0]).sum(), c
