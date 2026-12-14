# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The local scale of a map (celeris/localscale.py; VolumeTools local_scale / amplify / attenuate) on synthetic maps with
known answers (CPU, seconds):

    - tau_n solves x^n + x - 1 = 0; the ball maximum equals a brute-force one;
    - two clusters of the same atoms, one at full and one at 40 % occupancy: the estimate reads ~0.4 on the weak one
      and 1 on the full one, and amplification brings the two to within 15 % of each other;
    - the solvent guard: in solvent (pure noise far from the density) most voxels keep a factor of exactly 1 and the
      mean factor stays near 1; without the guard every solvent voxel gets the cap. The guard works per value (a
      Gaussian fitted to the histogram), so solvent voxels whose value is also common at the faint edges of the density
      can still be changed: here a quarter of them, mean factor 1.19 against the cap's 5;
    - settings: a kernel given in A changes the ball; a non-positive low-pass is refused.

    pytest -q tests/test_localscale.py
"""
import numpy as np
import pytest
import torch

from celeris import localscale as ls


def _phantom(n=80, occ=0.4, noise=0.03, seed=1):
    """Two clusters of the same lumpy density, the second at `occ`, in white noise (apix 1 A)."""
    rng = np.random.default_rng(seed)
    g = torch.arange(n, dtype=torch.float32) - n // 2
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    v = torch.zeros(n, n, n)
    offs = rng.normal(0, 4.5, (250, 3))
    for c0, a in (((-14.0, 0.0, 0.0), 1.0), ((14.0, 0.0, 0.0), occ)):
        for d in offs:                              # the same atoms in both clusters: only the occupancy differs
            c = np.array(c0) + d
            v += a * torch.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * 1.2 ** 2))
    v += noise * float(v.max()) * torch.randn(v.shape, generator=torch.Generator().manual_seed(seed))
    return v, n // 2 - 14, n // 2 + 14


def test_tau_and_ball_maximum():
    for n in (7, 27, 123):
        t = ls.tau_n(n)
        assert abs(t ** n + t - 1) < 1e-9
    assert ls.tau_n(27) > 0.9                       # the paper's tau_n >= 0.9 for n >= 27
    x = torch.randn(17, 18, 19, generator=torch.Generator().manual_seed(0))
    for k in (3, 5, 7):
        R = (k - 1) // 2
        xp = torch.nn.functional.pad(x[None, None], (R,) * 6, value=float("-inf"))[0, 0]
        ref = torch.full_like(x, float("-inf"))
        for dz, dy, dx in ls.ball_offsets(k):
            ref = torch.maximum(ref, xp[R + dz:R + dz + 17, R + dy:R + dy + 18, R + dx:R + dx + 19])
        assert torch.equal(ls.max_filter_ball(x, k), ref)


def test_partial_occupancy_is_recovered_and_equalised():
    v, zf, zw = _phantom()
    est = ls.estimate(v, 1.0)
    s = est["scale"]
    c = v.shape[0] // 2
    full, weak = float(s[zf, c, c]), float(s[zw, c, c])
    assert full == pytest.approx(1.0, abs=0.02)
    assert weak == pytest.approx(0.4, abs=0.08), weak
    amp, _ = ls.modify(v, 1.0, "amplify", gamma=float("inf"), est=est)
    lp = ls._lowpass(amp, 1.0, 8.0)
    pf, pw = float(lp[:c].max()), float(lp[c:].max())
    assert abs(pw / pf - 1) < 0.15, (pf, pw)
    att, _ = ls.modify(v, 1.0, "attenuate", gamma=2.0, est=est)
    lp = ls._lowpass(att, 1.0, 8.0)
    assert float(lp[c:].max()) / float(lp[:c].max()) < 0.3       # attenuated: the weak cluster further down


def test_solvent_guard():
    v, _, _ = _phantom()
    est = ls.estimate(v, 1.0)
    corner = (slice(0, 8),) * 3                     # noise, > 40 A from either cluster
    for f in (ls.amplify_factor(est, 2.0, 5.0), ls.attenuate_factor(est, 2.0)):
        f = f[corner]
        assert float((f == 1.0).float().mean()) > 0.7
        assert abs(float(f.mean()) - 1.0) < 0.3
    bare = ls.estimate(v, 1.0, solvent_guard=False)
    assert float(bare["confidence"].min()) == 1.0
    assert torch.all(ls.amplify_factor(bare, 2.0, 5.0)[corner] == 5.0)     # without it the noise gets the cap


def test_settings():
    v, _, _ = _phantom(n=48)
    a = ls.estimate(v, 1.0)
    b = ls.estimate(v, 1.0, kernel_a=24.0)
    assert b["k"] > a["k"]
    with pytest.raises(ValueError):
        ls.estimate(v, 1.0, lp_a=0.0)
