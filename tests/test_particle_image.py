# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One stored-particle-image path (celeris/particleimage.py): Extract, SubParticles and Polish make the same image
of the same particle from the same pixels."""
import numpy as np
import torch

from celeris import particleimage as pim
from celeris import picking as pk
from celeris import polish as po
from celeris import preprocess as pp
from celeris import subparticles as sp


def _mic(seed=0, ny=300, nx=340):
    torch.manual_seed(seed)
    return torch.randn(ny, nx)


def _xy(n=7, lo=90.0, hi=200.0, seed=1):
    return np.random.default_rng(seed).uniform(lo, hi, (n, 2)).astype(np.float64)


def test_subparticles_cut_is_extracts_cut():
    mic, xy = _mic(), _xy()
    for apix, out_apix, box in ((1.0, 1.0, 48), (1.0, 2.0, 32)):
        raw = sp._cut_raw(mic, apix, xy, box, out_apix, True)
        bg = pim.background_ring(box, pk.source_box(box, apix, out_apix) * apix / box, 30.0)
        ex = pk.extract(mic, apix, xy, box, out_apix=out_apix if out_apix > apix else None, dark=True, diameter_a=30.0)
        assert np.abs(pim.normalise(raw, bg).numpy() - ex).max() < 1e-5


def test_polish_frame_cut_and_finish_is_extracts_image():
    """Away from the micrograph's edge (Polish clamps there, Extract reflects) one frame cut by Polish's kernel,
    cropped and normalised is the extracted particle."""
    mic, xy = _mic(2), _xy(seed=3)
    for box, out_apix in ((48, None), (32, 2.0)):
        bi = pk.source_box(box, 1.0, out_apix)
        X = po._cut(mic[None], torch.as_tensor(xy, dtype=torch.float32)[:, None], bi, -1.0)[:, 0]
        if bi != box:
            X = pp.crop_half(X, box, box)
        im = torch.fft.irfft2(X, s=(box, box), norm="forward")
        im = pim.normalise(im, pim.background_ring(box, bi / box, 30.0))
        ex = pk.extract(mic, 1.0, xy, box, out_apix=out_apix, dark=True, diameter_a=30.0)
        assert np.abs(im.numpy() - ex).max() < 2e-4


def test_ring_rule():
    bg = pim.background_ring(64, 2.0, 60.0)                 # 0.55 x 60 A / 2 A = 16.5 px
    yy = torch.arange(64) - 32
    rr = torch.sqrt(yy[:, None].float() ** 2 + yy[None].float() ** 2)
    assert bool((bg == (rr > 16.5)).all())
    assert bool((pim.background_ring(64, 2.0, None) == (rr > 0.8 * 32)).all())
    assert bool((pim.background_ring(64, 2.0, 1000.0) == (rr > 0.9 * 32)).all())


def test_normalise_ice_falls_back_to_the_ring():
    torch.manual_seed(4)
    p = torch.randn(3, 32, 32) * 3 + 5
    bg = pim.background_ring(32, 1.0, 12.0)
    a = pim.normalise(p, bg)
    b = pim.normalise(p, bg, torch.zeros(3, 32, 32))        # no ice anywhere: the whole ring
    assert float((a - b).abs().max()) < 1e-4
    assert abs(float(a[:, bg].mean())) < 1e-5 and abs(float(a[:, bg].std()) - 1) < 1e-2


def test_cut_windows_refuses_centres_off_the_micrograph():
    """A centre off the micrograph has no window (the gather would leave the padded micrograph: a CUDA device-side
    assert, or on the CPU another row's pixels) - refused with a count; a centre on it whose window crosses the edge
    is cut by reflection, and so is one up to 2 px beyond the last pixel (the reflected margin)."""
    import pytest
    mic = _mic(4, ny=120, nx=150)
    with pytest.raises(ValueError, match="1 of 2 particle centres lie off the micrograph"):
        list(pim.cut_windows(mic, 1.0, np.array([[60.0, 60.0], [150.0 + 40, 30.0]]), 32, 32, False))
    edge = np.array([[1.0, 60.0], [149.0, 119.0], [152.0, 122.0], [-2.0, -2.0]])
    (_, p), = list(pim.cut_windows(mic, 1.0, edge, 32, 32, False))
    m = torch.nn.functional.pad(mic[None, None], (18,) * 4, mode="reflect")[0, 0]
    for i, (x, y) in enumerate(np.round(edge).astype(int)):
        assert torch.allclose(p[i], m[y + 2:y + 34, x + 2:x + 34], atol=1e-4)
    for c in ([152.6, 60.0], [60.0, -2.6]):
        with pytest.raises(ValueError):
            list(pim.cut_windows(mic, 1.0, np.array([c]), 32, 32, False))


def test_windows_larger_than_the_micrograph():
    """cut_windows reflect-padded the micrograph by half the window with torch's reflect padding, which refuses a pad
    of the micrograph's size or more (a box tripled for refocus on a small or binned micrograph): RuntimeError. Such a
    pad is folded as numpy's reflect does; the windows equal numpy's reflect-padded micrograph's."""
    import torch
    from celeris import particleimage as pim
    g = np.random.default_rng(0)
    mic = g.normal(size=(40, 50)).astype(np.float32)
    bi = 128
    xy = np.array([[20.0, 15.0], [3.0, 37.0]])
    (sl, got), = list(pim.cut_windows(torch.as_tensor(mic), 1.0, xy, bi, bi, dark=False))
    pad = np.pad(mic, bi // 2 + 2, mode="reflect")
    for k, (x, y) in enumerate(xy.astype(int)):
        want = pad[y + 2:y + 2 + bi, x + 2:x + 2 + bi]
        np.testing.assert_allclose(got[k].numpy(), want, atol=1e-4)
