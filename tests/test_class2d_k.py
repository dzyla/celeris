# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D on a small set uses fewer classes (min_per_class): CryoCloud's apoferritin tutorial set (EMPIAR-10146,
2,658 picks) in K 50 or K 20 gave ring classes sorted by neighbours and a wrong ab initio map; K 10 gave a right one
(3.08 A) (CPU, instant)."""
from celeris.jobs import Class2DSettings, class2d_k


def test_small_sets_get_fewer_classes():
    s = Class2DSettings()
    assert class2d_k(s, 2658) == 10                     # 2,658 // 250
    assert class2d_k(s, 12500) == 50 and class2d_k(s, 200000) == 50
    assert class2d_k(s, 300) == 2                       # never fewer than 2
    assert class2d_k(Class2DSettings(n_classes=80), 174281) == 80
    assert class2d_k(Class2DSettings(min_per_class=0), 2658) == 50


def test_loader_step_fits_memory():
    """The loader's images per GPU step follow the box and the free memory (a fixed 2048 at box 800 asked 4.9 GB for
    one rfft2 beside a 24 GB store on a 32 GB card: AAV2, EMPIAR-10202)."""
    from celeris.engine import LOAD_TEMP, load_step
    assert load_step(256, 20e9) == 2048                       # small boxes: unchanged
    n = load_step(800, 4e9)
    assert 32 <= n < 2048 and n * 800 * 800 * 4 * LOAD_TEMP <= 4e9, n
    assert load_step(800, 0) == 32                            # never below the floor
    for b in (1024, 1200, 2000):                              # ... which fits gpu_free's 1.5 GB headroom at any box
        n = load_step(b, 0)
        assert 1 <= n < 32 and n * b * b * 4 * LOAD_TEMP <= 1.5e9, (b, n)


def test_sphere_mask_in_place_matches_the_formula():
    """abinitio.sphere_mask is built in place (one b^3 array; at box 800 the expression form held ~10 GB) and gives
    the same raised-cosine sphere as the formula."""
    import math
    import torch
    from celeris.abinitio import sphere_mask
    for b, rad, e in ((64, 20.0, 3.0), (65, 30.5, 0.0), (32, 40.0, 5.0)):
        r = torch.arange(b, dtype=torch.float32) - b // 2
        rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
        ref = 0.5 - 0.5 * torch.cos(math.pi * torch.clamp((rad + e - rr) / max(e, 1e-3), 0, 1))
        assert torch.equal(sphere_mask(b, rad, e, "cpu"), ref)
