# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sharpen (RELION PostProcess) on synthetic half maps with a known B-factor and noise (CPU, ~1 s): the Guinier fit
recovers B, the corrected masked FSC is not raised by a tight mask, and a mask that cuts the particle is flagged.

    pytest -q tests/test_sharpen.py
"""
import numpy as np

from celeris.sharpen import SharpenSettings, postprocess

N, APIX, B = 96, 1.0, 100.0


def _maps(seed=0, noise=0.6):
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(N)[:, None, None] ** 2 + np.fft.fftfreq(N)[None, :, None] ** 2 + \
        np.fft.rfftfreq(N)[None, None, :] ** 2
    s2 = k / APIX ** 2
    # random-phase "protein" with a flat amplitude spectrum, B-factor decay, inside a 30 A sphere
    blob = np.fft.irfftn(np.exp(2j * np.pi * rng.random(s2.shape)) * np.exp(-B * s2 / 4), s=(N,) * 3, axes=(0, 1, 2))
    z, y, x = np.mgrid[:N, :N, :N] - N // 2
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    sphere = np.clip((30 - r) / 4 + 0.5, 0, 1)
    v = blob * sphere
    v /= v.std()
    hs = [v + noise * rng.standard_normal(v.shape) * v.std() for _ in range(2)]
    mask = np.clip((34 - r) / 6 + 0.5, 0, 1).astype(np.float32)
    return [h.astype(np.float32) for h in hs], mask, r


def test_b_factor_recovered_and_mask_checks():
    (h1, h2), mask, r = _maps()
    out = postprocess(h1, h2, mask, APIX, SharpenSettings(fit_from_a=8.0, resolution_a=3.0), dev="cpu")
    assert abs(-out["b_factor"] - B) < 0.25 * B, out["b_factor"]
    assert not out["warnings"], out["warnings"]
    # the same half maps with pure, independent noise in each: the corrected FSC must not be raised by the mask
    rng = np.random.default_rng(5)
    n1, n2 = (rng.standard_normal(h1.shape).astype(np.float32) for _ in range(2))
    tight = np.clip((20 - r) / 2 + 0.5, 0, 1).astype(np.float32)
    o2 = postprocess(n1, n2, tight, APIX, SharpenSettings(resolution_a=4.0), dev="cpu")
    assert abs(o2["fsc"]["corrected"][5:].mean()) < 0.05
    # a mask smaller than the particle is reported
    o3 = postprocess(h1, h2, tight, APIX, SharpenSettings(resolution_a=3.0), dev="cpu")
    assert any("outside the mask" in w for w in o3["warnings"]), o3["warnings"]


def test_mtf_file_and_correction(tmp_path):
    """A RELION MTF .star is read and interpolated at the detector pixel; beyond its last frequency its last value."""
    import numpy as np
    from celeris import sharpen as sh
    f = np.linspace(0, 0.5, 51)
    mtf = np.exp(-(f / 0.35) ** 2)
    p = tmp_path / "mtf.star"
    p.write_text("data_mtf\nloop_\n_rlnResolutionInversePixel\n_rlnMtfValue\n"
                 + "".join(f"{a:.4f} {b:.6f}\n" for a, b in zip(f, mtf)), encoding="utf-8")
    fr, v = sh.read_mtf(str(p))
    assert len(fr) == 51 and abs(v[0] - 1) < 1e-6
    c = sh.mtf_curve(str(p), 1.0, np.array([0.0, 0.25, 10.0]))
    assert abs(c[0] - 1) < 1e-6 and abs(c[1] - np.exp(-(0.25 / 0.35) ** 2)) < 1e-3
    assert abs(c[2] - max(mtf[-1], 0.05)) < 1e-6                         # beyond the file: its last value


def test_anisotropic_filter_finite_with_strong_negative_b():
    """The experimental directional filter (anisotropic): a strong negative B on a fine pixel overflows exp(-B s^2 / 4)
    to inf in the box corners, where its low-pass is 0; 0 x inf was NaN and made the whole map NaN (as 6796fd8 fixed
    for the plain filter). B -2000 at 0.5 A/px: exponent 1500 in the corners."""
    import torch
    from celeris.sharpen import anisotropic_filter
    n, apix, nsh = 32, 0.5, 17
    g = np.random.default_rng(0)
    u = g.normal(size=(50, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    curves = np.clip(1 - np.arange(nsh) / 8.0, 0, 1)[None].repeat(50, 0)       # FSC 0 from shell 8 on
    dfsc = dict(directions=u, fsc=curves, shells=nsh, res_a={0.143: np.full(50, 4.0)})
    f = anisotropic_filter(dfsc, n, apix, b_factor=-2000.0, edge_shells=2, dev=torch.device("cpu"))
    assert bool(torch.isfinite(f).all())
    assert float(f[0, 0, 1]) > 0                                               # low frequencies pass
