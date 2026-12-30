# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tm2d_search.refine_sites (the end of the exhaustive, sieve and membrane searches) keeps its sites' patches inside
the working budget: cut per chunk of sites when all of them would not fit, with the same result."""
import numpy as np
import torch

from celeris import gpu, tm2d, tm2d_search
from celeris.engine import Optics


def _blob_map(b=40, apix=1.5, n=120, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3)) * np.array([9.0, 7.0, 5.0])
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for q in p:
        v += torch.exp(-((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) / (2 * 1.4 ** 2))
    return v.numpy()


def test_refine_sites_patches_stay_within_the_work_budget(monkeypatch):
    apix, H, W = 1.5, 200, 200
    optics = Optics(300.0, 2.7, 0.07)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=30.0, psi_step=30.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, mode="exhaustive", diameter_a=45.0, template_box_a=60.0)
    S = tm2d.Search(_blob_map(), apix, s, (H, W), apix, optics, 45.0, gpu.default())
    mic = torch.randn(H, W, generator=torch.Generator().manual_seed(0))
    wh = tm2d_search.whiten(mic, apix, S.wa, True)
    tm = tm2d_search.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    n = 120
    rng = np.random.default_rng(0)
    h, w = wh.image.shape
    yx = np.stack([rng.integers(30, h - 30, n), rng.integers(30, w - 30, n)], 1)
    A0 = S.A[torch.as_tensor(rng.integers(0, len(S.A), n))]
    ctf = S._ctf(12000.0, 12000.0, 0.0, S.dz)
    cut = []
    orig = tm2d_search._patches

    def counted(img, yx_, b, r, dtype):
        out = orig(img, yx_, b, r, dtype)
        cut.append(out.numel() * out.element_size())
        return out
    monkeypatch.setattr(tm2d_search, "_patches", counted)
    whole = n * 9 * tm.b * tm.b * 4
    # (the same chunk of sites in both runs: batches of another size differ in the last bits on a GPU, and the
    # defocus parabola of a noise site turns that into an A or more)
    big = tm2d_search.refine_sites(wh, tm, A0, ctf, S.dz, yx, 30.0, 30.0, chunk=16, work=int(4e9))
    assert max(cut) == whole                         # they fit: cut once, kept
    cut.clear()
    work = int(whole)                                # every site's patches = the whole budget: not held at once
    small = tm2d_search.refine_sites(wh, tm, A0, ctf, S.dz, yx, 30.0, 30.0, chunk=16, work=work)
    assert max(cut) <= 0.25 * work, (max(cut), work)
    for k in ("cc", "A", "dz", "dy", "dx"):          # the same refinement (per-chunk patches are the same values)
        assert torch.equal(big[k], small[k]), k


def test_whitened_noise_is_unit_variance_inside_a_padded_border():
    """The searched area of a whitened micrograph has unit variance (so a unit-norm template's correlation on noise is
    N(0, 1) and the snr column is the correlation): with a flat padded border the scale came from the whole image and
    the noise inside read 1.24 at a border of 10 % per side. A micrograph without a border is scaled as before."""
    g = torch.Generator().manual_seed(0)
    H = W = 512
    full = 100 + 5 * torch.randn(H, W, generator=g)
    wh = tm2d_search.whiten(full, 1.0, 2.0, True)
    assert wh.inside == (0, 256, 0, 256)
    assert abs(float(wh.image.std()) - 1.0) < 1e-6
    pad = 50
    m = torch.full((H, W), 100.0)
    m[pad:H - pad, pad:W - pad] = full[pad:H - pad, pad:W - pad]
    wh = tm2d_search.whiten(m, 1.0, 2.0, True)
    x0, x1, y0, y1 = wh.inside
    assert x0 > 0 and y0 > 0 and x1 < 256 and y1 < 256
    assert abs(float(wh.image[y0:y1, x0:x1].std()) - 1.0) < 1e-5, float(wh.image[y0:y1, x0:x1].std())
