# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The volume explorer's arithmetic (web/latentgeom.js, run with node): the linear model's field for the shader
(weights) against map(z) = mean + sum z_k sd_k u_k formed directly, the same-volume level, paths (along, resample, the
same points as latent.resample_path), lasso / box choices against a direct test, binning and decoding. No browser: the
page itself is checked by scripts/dashboard_layout.py."""
import base64
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery
from celeris import latent as lt

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "latentgeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = latentgeom, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _payload(seed=0, n=3, shape=(6, 7, 8)):
    """A small basis payload: quantised channels as basis_payload makes them, and their header."""
    rng = np.random.default_rng(seed)
    mean = rng.normal(1.0, 0.5, shape)
    modes = rng.normal(0, 1, (n,) + shape)
    lo = [float(mean.min())] + [-float(np.abs(m).max()) for m in modes]
    hi = [float(mean.max())] + [float(np.abs(m).max()) for m in modes]
    chans = [mean] + list(modes)
    q = [np.round((c - a) / (b - a) * 255).astype(np.uint8) for c, a, b in zip(chans, lo, hi)]
    blocks = []
    for g in range((len(q) + 3) // 4):
        rgba = np.zeros(shape + (4,), np.uint8)
        for c in range(4):
            if 4 * g + c < len(q):
                rgba[..., c] = q[4 * g + c]
        blocks.append(rgba.ravel().tolist())
    head = dict(n=len(q), lo=lo, hi=hi, sd=[2.0, 1.5, 0.7][:n], modes=n, level=1.2)
    deq = [a + qq / 255 * (b - a) for qq, a, b in zip(q, lo, hi)]
    return head, blocks, deq


def test_weights_form_the_map():
    """The shader's field 0.5 + w . bytes / 255 + c is 0.5 + (map(z) - level) / R, R = the mean's range; the change
    alone (dw, dc) is map(z) - mean scaled."""
    head, blocks, deq = _payload()
    z = [1.3, -0.7, 2.0]
    got = run("""
      const w = G.weights(D.head, D.z, D.head.level);
      const n = D.blocks[0].length / 4, f = [], d = [];
      for (let i = 0; i < n; i++) {
        let s = 0.5 + w.c, t = w.dc;
        for (let c = 0; c < D.head.n; c++) { const q = D.blocks[c >> 2][4 * i + (c & 3)] / 255; s += w.w[c] * q; t += w.dw[c] * q; }
        f.push(s); d.push(t);
      }
      return {f, d, w};""", dict(head=head, blocks=blocks, z=z))
    R = head["hi"][0] - head["lo"][0]
    m = deq[0] + sum(zk * sd * u for zk, sd, u in zip(z, head["sd"], deq[1:]))
    assert np.allclose(np.array(got["f"]), (0.5 + (m - head["level"]) / R).ravel(), atol=1e-6)
    change = (m - deq[0]).ravel()
    assert np.corrcoef(np.array(got["d"]), change)[0, 1] > 0.999999
    assert np.allclose(got["w"]["w"][head["n"]:], 0)                  # unused channels weigh nothing


def test_map_values_and_same_volume_level():
    """mapValues reads the channels as the shader does; levelFor gives the level keeping the mean's enclosed count."""
    head, blocks, deq = _payload(seed=3)
    z = [-1.0, 0.5, 0.0]
    got = run("""
      const ch = D.blocks.map(b => Uint8Array.from(b)), n = D.blocks[0].length / 4;
      const idx = G.sampleIndex(n, n);
      const v0 = G.mapValues(ch, idx, D.head, []), v = G.mapValues(ch, idx, D.head, D.z);
      const cnt = G.countAbove(v0, D.head.level);
      const L = G.levelFor(v, cnt);
      return {idx: Array.from(idx), v0: Array.from(v0), v: Array.from(v), cnt, L, after: G.countAbove(v, L)};""",
               dict(head=head, blocks=blocks, z=z))
    idx = np.array(got["idx"])
    m = deq[0] + sum(zk * sd * u for zk, sd, u in zip(z, head["sd"], deq[1:]))
    assert np.allclose(got["v0"], deq[0].ravel()[idx], atol=1e-5)
    assert np.allclose(got["v"], m.ravel()[idx], atol=1e-5)
    assert got["cnt"] == int((deq[0] >= head["level"]).sum())
    assert abs(got["after"] - got["cnt"]) <= 1


def test_paths_match_the_server():
    """along / resamplePath place points evenly by length in every dimension, as latent.resample_path (the series)."""
    P = [[0, 0, 0.5], [1, 0, 0.5], [1, 2, -0.5], [3, 2, 0.0]]
    got = run("return {r: G.resamplePath(D.P, 9), a0: G.along(D.P, 0), a1: G.along(D.P, 1), L: G.pathLength(D.P)};", dict(P=P))
    want = lt.resample_path(np.array(P, float), 9)
    assert np.allclose(got["r"], want, atol=1e-9)
    assert got["a0"] == P[0] and np.allclose(got["a1"], P[-1])
    assert got["L"] == pytest.approx(sum(np.linalg.norm(np.subtract(P[i + 1], P[i])) for i in range(3)))
    assert np.allclose(lt.parse_path(lt.path_text(P), 3), P)        # the setting's text form round trips


def test_lasso_box_and_bins():
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(-2, 2, 4000), rng.uniform(-2, 2, 4000)
    tri = [[-1, -1], [1.5, -1], [0, 1.5]]
    got = run("""
      const xs = Float32Array.from(D.xs), ys = Float32Array.from(D.ys);
      const p = G.selectPolygon(xs, ys, D.tri), b = G.selectBox(xs, ys, {x0: 1, x1: -0.5, y0: 0.2, y1: -1});
      const bins = G.bin(xs, ys, {x0: -2, x1: 2, y0: -2, y1: 2}, 8, 8, xs);
      return {p: Array.from(p), b: Array.from(b), n: G.count(p), rows: Array.from(G.rowsOf(b)), cnt: Array.from(bins.cnt), sum: Array.from(bins.sum)};""",
               dict(xs=xs.tolist(), ys=ys.tolist(), tri=tri))
    from matplotlib.path import Path
    inside = Path(tri).contains_points(np.c_[xs.astype(np.float32), ys.astype(np.float32)])
    assert (np.array(got["p"]) > 0).sum() == got["n"]
    assert np.mean((np.array(got["p"]) > 0) == inside) > 0.999             # edge points may go either way
    box = (xs >= -0.5) & (xs <= 1) & (ys >= -1) & (ys <= 0.2)
    assert np.array_equal(np.array(got["b"]) > 0, box)
    assert got["rows"] == np.flatnonzero(box).tolist()
    cnt, _, _ = np.histogram2d(ys, xs, bins=8, range=[[-2, 2], [-2, 2]])
    assert np.array_equal(np.array(got["cnt"]).reshape(8, 8), cnt)
    assert sum(got["sum"]) == pytest.approx(float(xs.astype(np.float32).sum()), rel=1e-4)


def test_decode_and_ticks():
    v = np.array([1.5, -2.25, 1e-7, 3e4], np.float32)
    got = run("return {d: Array.from(G.decode(D.b)), t: G.ticks(-1.7, 2.3, 5), r: G.robustRange(Float32Array.from(D.v), 0)};",
              dict(b=base64.b64encode(v.tobytes()).decode(), v=v.tolist()))
    assert np.array_equal(np.array(got["d"], np.float32), v)
    assert got["t"] == [-1, 0, 1, 2]
    assert got["r"][0] <= -2.25 and got["r"][1] >= 3e4 * 0.99


@pytest.mark.parametrize("kind", ["deform", "linear_decoder"])
def test_nonlinear_decoder_matches_torch(kind):
    """latentgeom.nlDecode (Manifold3D's decoder run in the browser) gives the coefficients R c and control-point
    displacements of the torch decoder in manifold.browser_payload's file, for both model kinds."""
    import json as _json
    import struct

    import torch

    from celeris import manifold as mf
    from celeris.flex import FlexDecoder
    torch.manual_seed(0)
    b, d, K, n = 10, 3, 5, 4
    if kind == "deform":
        dec = FlexDecoder(d, K, n_ctrl=n, hidden=16, layers=2, u_scale=1.5)
        for h in (dec.head_c, dec.head_u):                     # zero at start: give them values
            torch.nn.init.normal_(h.weight, std=0.3); torch.nn.init.normal_(h.bias, std=0.3)
    else:
        dec = mf.Decoder(d, K, hidden=16, layers=2)
        torch.nn.init.normal_(dec.mlp[-1].weight, std=0.3)
    dec.eval()
    maps = torch.randn(K + 1, b, b, b)
    model = dict(kind="deform" if kind == "deform" else "linear", maps=maps, decoder=dec, decoder_config=dec.config(),
                 box_a=30.0, L=b, b=b, deform=True)
    ab = mf.browser_payload(model, 160)
    hl = struct.unpack("<I", ab[:4])[0]
    head = _json.loads(ab[4:4 + hl])
    S = head["shape"][0]
    off = 4 + hl + (head["n"] + 3) // 4 * S ** 3 * 4
    f32 = np.frombuffer(ab, "<f4", offset=off)
    z = [0.7, -1.2, 0.4]
    got = run("const T = G.nlTensors(D.head, Float32Array.from(D.f32)); const r = G.nlDecode(D.head, T, D.z);"
              "return {coef: r.coef, u: r.u ? Array.from(r.u) : null, w: G.nlWeights(D.head, r.coef)};",
              dict(head=head, f32=f32.tolist(), z=z))
    with torch.no_grad():
        out = dec(torch.tensor([z], dtype=torch.float32))
    c, u = (out[0][0].numpy(), out[1][0].numpy()) if kind == "deform" else (out[0].numpy(), None)
    want = np.concatenate([[1.0], np.array(head["R"]) @ c])
    assert np.allclose(got["coef"], want, atol=1e-4 * np.abs(want).max())
    # the coefficients over the orthonormal channels rebuild the maps' combination sum_m c_m maps_m
    W = maps[1:].reshape(K, -1).numpy().astype(np.float64)
    _, _, Vt = np.linalg.svd(W, full_matrices=False)
    assert np.allclose(np.array(got["coef"][1:]) @ Vt[:len(got["coef"]) - 1], c @ W, atol=1e-3 * np.abs(c @ W).max())
    if kind == "deform":
        gu = np.array(got["u"]).reshape(n, n, n, 4)
        assert np.allclose(np.moveaxis(gu[..., :3], -1, 0), u, atol=1e-5)
    else:
        assert got["u"] is None
    lo, hi = np.array(head["lo"]), np.array(head["hi"])
    assert got["w"]["c0"] == pytest.approx(float(np.array(got["coef"]) @ lo), rel=1e-6)
    assert np.allclose(got["w"]["w"], np.array(got["coef"]) * (hi - lo))
