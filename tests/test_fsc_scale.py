# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FSC-family numbers do not depend on the maps' intensity scale (CPU). With the shell sums' product
sqrt(p1 p2) taken in float32, maps of large values (x 1e6 on a 48^3 box) overflow it in the low shells, which then
read 0 - the corrected FSC falls at once and the resolution reads the box's coarsest shells."""

import numpy as np
import pytest
import torch

from celeris import abinitio as ab

N, APIX = 48, 2.0
SCALES = (1e-6, 1e6)


@pytest.fixture(scope="module")
def halves():
    """Two half maps: a smooth particle (a few Gaussian blobs, power falling with frequency) + independent noise, and a
    soft spherical mask."""
    g = torch.Generator().manual_seed(0)
    z, y, x = torch.meshgrid(*(torch.arange(N, dtype=torch.float32) - N // 2,) * 3, indexing="ij")
    sig = torch.zeros(N, N, N)
    for c in torch.rand(14, 3, generator=g) * 18 - 9:
        sig += torch.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * 2.2 ** 2))
    h1 = sig + 0.08 * torch.randn(N, N, N, generator=g)
    h2 = sig + 0.08 * torch.randn(N, N, N, generator=g)
    r = torch.sqrt(z * z + y * y + x * x)
    mask = (0.5 + 0.5 * torch.cos(torch.pi * ((r - 14) / 5).clamp(0, 1))).float()
    return h1, h2, mask


def _same(a, b, atol=2e-4, what=""):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, what
    ok = np.isfinite(a) == np.isfinite(b)
    assert ok.all(), what
    np.testing.assert_allclose(a[np.isfinite(a)], b[np.isfinite(b)], atol=atol, rtol=0, err_msg=what)


def test_fsc_curves(halves):
    from celeris import fscset
    h1, h2, m = halves
    ref = dict(unmasked=ab.fsc_maps(h1, h2), corrected=ab.corrected_masked_fsc(h1, h2, m),
               set=fscset.fsc_set(h1, h2, m, APIX, diameter_a=40.0))
    assert 0.2 < float(ref["unmasked"][8]) < 0.99          # (a curve that falls through the band)
    for s in SCALES:
        _same(ab.fsc_maps(h1 * s, h2 * s), ref["unmasked"], what=f"fsc_maps x{s:g}")
        _same(ab.corrected_masked_fsc(h1 * s, h2 * s, m), ref["corrected"], what=f"corrected x{s:g}")
        fs = fscset.fsc_set(h1 * s, h2 * s, m, APIX, diameter_a=40.0)
        for k, v in ref["set"].items():
            if isinstance(v, np.ndarray):
                _same(fs[k], v, what=f"fsc_set {k} x{s:g}")


def test_resolution_and_helpers(halves):
    from celeris import api, voltools
    from celeris.maputil import resolution_from_fsc
    h1, h2, m = halves
    r1 = resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, m).numpy(), N * APIX)
    v1 = voltools.map_fsc(h1.numpy(), h2.numpy(), APIX, mask=m.numpy())
    a1 = api.fsc(h1.numpy(), h2.numpy(), APIX, mask=m.numpy())
    for s in SCALES:
        assert resolution_from_fsc(ab.corrected_masked_fsc(h1 * s, h2 * s, m).numpy(), N * APIX) == r1
        v = voltools.map_fsc(h1.numpy() * s, h2.numpy() * s, APIX, mask=m.numpy())
        assert {k: x for k, x in v.items() if k.endswith("_a")} == {k: x for k, x in v1.items() if k.endswith("_a")}
        a = api.fsc(h1.numpy() * s, h2.numpy() * s, APIX, mask=m.numpy())
        assert a.resolution_a == a1.resolution_a
        for c in a1.curves.columns:
            _same(a.curves[c], a1.curves[c], what=f"api.fsc {c} x{s:g}")


def test_directional_fsc(halves):
    from celeris.diagnostics import directional_fsc_3d
    h1, h2, m = halves
    ref = directional_fsc_3d(h1.numpy(), h2.numpy(), APIX, mask=m.numpy(), n_cones=30, device="cpu")
    for s in SCALES:
        d = directional_fsc_3d(h1.numpy() * s, h2.numpy() * s, APIX, mask=m.numpy(), n_cones=30, device="cpu")
        _same(d["fsc"], ref["fsc"], atol=1e-3, what=f"directional x{s:g}")
        _same(d["fsc_global"], ref["fsc_global"], atol=1e-3, what=f"directional global x{s:g}")


def test_local_resolution(halves):
    from celeris.localres import localres
    h1, h2, m = halves
    ref = localres(h1, h2, m, APIX, 8.0, stride=4, dev="cpu")
    for s in SCALES:
        L = localres(h1 * s, h2 * s, m, APIX, 8.0, stride=4, dev="cpu")
        a, b = (np.asarray(x["map"].cpu() if torch.is_tensor(x["map"]) else x["map"]) for x in (L, ref))
        np.testing.assert_allclose(a, b, atol=1e-3, err_msg=f"localres x{s:g}")


def test_sharpening_b_factor(halves):
    from celeris import sharpen
    h1, h2, m = halves
    ref = sharpen.postprocess(h1.numpy(), h2.numpy(), m.numpy(), APIX, sharpen.SharpenSettings(), dev="cpu")
    for s in SCALES:
        r = sharpen.postprocess(h1.numpy() * s, h2.numpy() * s, m.numpy(), APIX, sharpen.SharpenSettings(), dev="cpu")
        assert r["b_factor"] == pytest.approx(ref["b_factor"], abs=0.05), s
        assert r["resolution_a"] == pytest.approx(ref["resolution_a"], abs=1e-6), s
        np.testing.assert_allclose(r["sharp"] / s, ref["sharp"], rtol=0, atol=1e-4 * float(np.abs(ref["sharp"]).max()))


def test_frc_and_shell_correlation():
    from celeris.denoise import shell_correlation
    from celeris.preprocess import frc
    g = torch.Generator().manual_seed(1)
    sig = torch.nn.functional.avg_pool2d(torch.randn(1, 1, 256, 256, generator=g), 5, 1, 2)[0, 0]
    a = sig + 0.2 * torch.randn(256, 256, generator=g)
    b = sig + 0.2 * torch.randn(256, 256, generator=g)
    k0, f0 = frc(a, b, 1.0)
    c0 = shell_correlation(a, b)[1]
    for s in SCALES:
        _same(frc(a * s, b * s, 1.0)[1], f0, what=f"frc x{s:g}")
        _same(shell_correlation(a * s, b * s)[1], c0, what=f"shell_correlation x{s:g}")


def test_weighted_correlation_scale():
    """tmomit._wcc (the omit map's weighted correlation, float32 maps): the product of the two weighted sums of squares
    overflowed float32 for maps of large values and the correlation read 0."""
    from celeris.tmomit import _wcc
    g = torch.Generator().manual_seed(2)
    a = torch.randn(32, 32, 32, generator=g)
    c = a + 0.5 * torch.randn(32, 32, 32, generator=g)
    w = torch.rand(32, 32, 32, generator=g)
    r = _wcc(a, c, w)
    assert 0.8 < r < 0.95
    for s in (1e-12, 1e12):
        assert _wcc(a * s, c * s, w) == pytest.approx(r, abs=1e-5), s


def test_no_root_of_a_product_of_sums():
    """A correlation's denominator is sqrt(p1) sqrt(p2): no module takes the root of the product of two sums."""
    import pathlib
    import re
    bad = re.compile(r"sqrt\([^#]*\.sum\([^()]*\) \* \([^#]*\.sum\(|sqrt\(\s*\w+\([^#*]*\.(sum|abs)\([^#]*\)\s*\*\s*\w+\(")
    root = pathlib.Path(ab.__file__).parent
    hits = [f"{p.name}:{i}" for p in sorted(root.glob("*.py")) for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if bad.search(ln)]
    assert not hits, hits
