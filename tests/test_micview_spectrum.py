# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The whole-spectrum view's grey window (micview.full_window): screening micrographs whose Nyquist is near or coarser
than 30 A have no 30 A - Nyquist band; the window then uses every radius past the centre instead of raising
(np.percentile of an empty band, an HTTP 500 for ps.png?full=1 at apix >= 15 A).

    pytest -q tests/test_micview_spectrum.py
"""
import numpy as np
import pytest

from celeris.micview import full_window


@pytest.mark.parametrize("apix", [1.0, 4.0, 14.9, 15.0, 16.0, 40.0])
def test_window_at_any_pixel_size(apix):
    tile = 512
    yy, xx = np.indices((tile, tile)) - tile // 2
    r = np.hypot(yy, xx)
    flat = np.random.default_rng(0).normal(size=(tile, tile))
    lo, hi = full_window(flat, r, tile, apix)
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi
    if apix < 10:                                     # the 30 A - Nyquist band as before
        band = (r > tile * apix / 30) & (r < tile // 2)
        assert np.allclose([lo, hi], np.percentile(flat[band], [1, 99.5]))


def _ringed(n=1536, apix=1.0, res=8.0, seed=0):
    """Noise whose power has one ring at 1 / res (A^-1): a Thon ring at a known radius."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.normal(size=(n, n)))
    ky = np.fft.fftfreq(n)[:, None] / apix
    kx = np.fft.rfftfreq(n)[None, :] / apix
    k = np.hypot(ky, kx)
    f *= 1 + 8 * np.exp(-0.5 * ((k - 1 / res) / 0.004) ** 2)
    return np.fft.irfft2(f, s=(n, n)).astype(np.float32)


@pytest.mark.parametrize("box", [None, (200.0, 300.0, 900.0, 1100.0), (500.0, 500.0, 520.0, 530.0)])
def test_view_spectrum_ring_at_its_resolution(box):
    """The micrograph tools' FFT inset (micview.spectrum_of_region): a ring at 8 A sits at 8 A on the picture, edge =
    Nyquist, for the whole micrograph, a region, and a tiny region widened to VIEW_PS_MIN about its centre."""
    import io
    from PIL import Image
    from celeris.micview import VIEW_PS_MIN, spectrum_of_region
    apix, size = 1.0, 256
    png, info = spectrum_of_region(_ringed(apix=apix), apix, box, size)
    a = np.asarray(Image.open(io.BytesIO(png)), np.float64)
    assert a.shape == (size, size) and info["nyquist_a"] == pytest.approx(2 * apix)
    x0, y0, x1, y1 = info["region_px"]
    assert x1 - x0 >= VIEW_PS_MIN and y1 - y0 >= VIEW_PS_MIN
    if box is not None and box[2] - box[0] > VIEW_PS_MIN:
        assert (x0, y0, x1, y1) == (200, 300, 900, 1100)
    yy, xx = np.indices(a.shape) - size / 2
    r = np.round(np.hypot(yy, xx)).astype(int)
    prof = np.bincount(r.ravel(), a.ravel()) / np.bincount(r.ravel())
    peak = int(np.argmax(prof[10:size // 2 - 2])) + 10
    # radius r (picture px) <-> resolution 2 apix (size / 2) / r
    assert 2 * apix * (size / 2) / peak == pytest.approx(8.0, rel=0.06)


def test_view_spectrum_edge_zoom():
    """edge_a zooms the inset: the 8 A ring moves outwards in proportion (radius = (size / 2) edge / 8 A); finer than
    Nyquist means Nyquist."""
    import io
    from PIL import Image
    from celeris.micview import spectrum_of_region
    apix, size, img = 1.0, 256, _ringed(apix=1.0)
    for edge in (0.0, 1.0, 4.0, 6.0):
        png, info = spectrum_of_region(img, apix, None, size, edge)
        assert info["edge_a"] == pytest.approx(max(edge, 2 * apix), rel=0.03)
        a = np.asarray(Image.open(io.BytesIO(png)), np.float64)
        yy, xx = np.indices(a.shape) - size / 2
        r = np.round(np.hypot(yy, xx)).astype(int)
        prof = np.bincount(r.ravel(), a.ravel()) / np.bincount(r.ravel())
        peak = int(np.argmax(prof[6:size // 2 - 2])) + 6
        assert info["edge_a"] * (size / 2) / peak == pytest.approx(8.0, rel=0.06)
