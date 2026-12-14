# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph display (web/micdisplay.js, run with node, and its Python twin celeris/micdisplay.py): the box-pass
low-pass against a Gaussian, the robust levels ignore an outlier region that the 0.5 - 99.5 % stretch spends its range
on, flattening takes out a gradient and leaves no bright rim beside a dark blob, and JS and Python give the same
statistics and the same picture. No browser: the pages are checked by scripts/dashboard_layout.py / review_layout.py."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
from scipy import ndimage as ndi

from celeris import micdisplay as md

JS = os.path.join(os.path.dirname(md.__file__), "web", "micdisplay.js")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with M = micdisplay, D = the data (a JSON value); body returns a JSON value."""
    src = ("const M = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _mic(seed=0, shape=(300, 420), junk=True, gradient=0.0):
    """Ice: unit noise + dark 'particles' of 1.5 sd; a band of dark contamination (-12 sd) on one side; a gradient."""
    rng = np.random.default_rng(seed)
    h, w = shape
    f = rng.normal(0, 1, shape)
    yy, xx = np.mgrid[:h, :w]
    centres = [(rng.uniform(30, h - 30), rng.uniform(30, w * 0.6)) for _ in range(25)]
    for cy, cx in centres:
        f -= 1.5 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 5.0 ** 2))
    if junk:
        f[:, int(w * 0.75):] -= 12.0
    f += gradient * xx / w
    return f.astype(np.float32), centres


def test_box_blur_is_a_gaussian():
    rng = np.random.default_rng(1)
    f = rng.normal(0, 1, (120, 140)).astype(np.float32)
    for sigma in (1.5, 3.0, 7.0):
        a = md.gauss_blur(f, sigma)[20:-20, 20:-20]
        g = ndi.gaussian_filter(f.astype(np.float64), sigma, mode="nearest")[20:-20, 20:-20]
        assert np.corrcoef(a.ravel(), g.ravel())[0, 1] > 0.99, sigma
        assert abs(a.std() / g.std() - 1) < 0.08, sigma


def test_robust_levels_ignore_contamination():
    f, _ = _mic()
    s = md.sample(f)
    c, sd = md.robust(s)
    assert abs(c) < 0.15 and 0.9 < sd < 1.25          # the ice's own centre and spread
    lo, hi = md.pct(s, 0.5), md.pct(s, 99.5)            # the old stretch: the contamination sets the bottom
    assert hi - lo > 10
    r = md.process(f, flat=False)
    ice = f[:, :int(f.shape[1] * 0.7)]
    u8 = md.to_u8(ice, r["lo"], r["hi"])
    assert len(np.unique(u8)) > 200 and ((u8 == 0) | (u8 == 255)).mean() < 0.02
    junk = md.to_u8(f[:, int(f.shape[1] * 0.8):], r["lo"], r["hi"])
    assert (junk == 0).mean() > 0.95                     # it goes black instead


def test_flatten_takes_out_a_gradient_without_a_rim():
    f, _ = _mic(junk=False, gradient=8.0)
    f[100:200, 150:250] -= 10.0                          # a dark block (contamination) in the ice
    flat = md.process(f, flat=True, flat_px=40)
    plain = md.process(f, flat=False)
    left, right = flat["out"][:, 20:60], flat["out"][:, -60:-20]
    assert abs(left.mean() - right.mean()) < 0.5         # the 8 sd gradient is gone
    assert abs(plain["out"][:, 20:60].mean() - plain["out"][:, -60:-20].mean()) > 5
    rim = flat["out"][100:200, 255:270].mean() - flat["out"][20:80, 300:380].mean()
    assert abs(rim) < 0.6                                # ice beside the block keeps its level (clipped background)


@needs_node
def test_js_and_python_agree():
    f, _ = _mic(seed=3, gradient=3.0)
    data = dict(f=f.ravel().tolist(), w=f.shape[1], h=f.shape[0])
    for o in (dict(sigma=0, flat=False), dict(sigma=2.2, flat=False), dict(sigma=2.2, flat=True, flatPx=40),
              dict(sigma=1.4, flat=True, flatPx=40, mode="range", black=0.1, white=0.8, contrast=1.5)):
        js = run("const f = Float32Array.from(D.f); const r = M.process(f, D.w, D.h, D.o);"
                 "const px = M.toRGBA(r.out, r.lo, r.hi, false, new Uint8ClampedArray(D.w * D.h * 4));"
                 "const g = []; for (let i = 0; i < px.length; i += 4) g.push(px[i]);"
                 "return {lo: r.lo, hi: r.hi, c: r.c, s: r.s, g, hist: r.hist.counts};", dict(data, o=o))
        py = md.process(f, o.get("sigma", 0), o.get("flatPx", 0), mode=o.get("mode", "auto"), flat=o.get("flat", True),
                        black=o.get("black", 0), white=o.get("white", 1), contrast=o.get("contrast", 1))
        sd = py["s"]
        for k in ("lo", "hi", "c", "s"):
            assert abs(js[k] - py[k]) < 2e-3 * sd, (o, k, js[k], py[k])
        g = np.array(js["g"]).reshape(f.shape)
        u8 = md.to_u8(py["out"], py["lo"], py["hi"]).astype(int)
        assert np.abs(g - u8).max() <= 1 and (g != u8).mean() < 0.01, o
        b0, b1 = py["base"]; span = b1 - b0; smp = md.sample(py["out"])
        inside = ((smp >= b0 - 0.5 * span) & (smp < b1 + 0.5 * span)).sum()
        assert abs(sum(js["hist"]) - inside) <= 0.002 * len(smp) + 2


@needs_node
def test_js_settings_and_flat_sigma():
    out = run("return {d: M.DEF, f0: M.flatSigma(2.0, 0), f1: M.flatSigma(2.0, 300), b: M.boxes(5)};")
    assert out["d"]["mode"] == "auto" and out["d"]["flat"] is True
    assert out["f0"] == pytest.approx(200) and out["f1"] == pytest.approx(375)
    assert out["b"] == md.boxes(5)
