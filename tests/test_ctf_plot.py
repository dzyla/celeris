# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph panel's CTF pictures (micview): the 1D fit averages the spectrum at astigmatism-corrected radii, so
an astigmatic spectrum's rings stay sharp and follow the mean-defocus CTF, and the fit-resolution ring lies on one
phase of the astigmatic CTF. CPU, a second.

    pytest -q tests/test_ctf_plot.py
"""
import types

import numpy as np
import torch
from scipy import ndimage

from celeris import micview as mv
from celeris.engine import Optics, ctf_2d

TILE, APIX = 512, 1.6
S = dict(defocus_u=17334.0, defocus_v=15532.0, angle=158.0)
MC = types.SimpleNamespace(params=dict(kv=200.0, cs_mm=2.7, amp_contrast=0.1))


def _ctf2():
    p = torch.zeros(1, 6)
    p[0, 0], p[0, 1], p[0, 2], p[0, 5] = S["defocus_u"], S["defocus_v"], S["angle"], 1.0
    g = torch.as_tensor(np.arange(TILE) - TILE // 2, dtype=torch.float32)
    return ctf_2d(p, Optics(200.0, 2.7, 0.1), g, g, TILE * APIX)[0].pow(2).numpy()


def test_equiphase_average_follows_the_mean_defocus_ctf():
    c2 = _ctf2()
    idx = np.arange(1, TILE // 2)
    k = idx / (TILE * APIX)
    ref = mv._ctf2_1d(S, MC, k)
    yy, xx = np.indices((TILE, TILE)) - TILE // 2
    plain = ndimage.mean(c2, labels=np.round(np.hypot(yy, xx)).astype(int), index=idx)
    eq = ndimage.mean(c2, labels=np.round(mv._equiphase_radius(S, MC, TILE, APIX)).astype(int), index=idx)
    band = (k > 1 / 9) & (k < 1 / 6)
    r_eq, r_plain = (np.corrcoef(x[band], ref[band])[0, 1] for x in (eq, plain))
    assert r_eq > 0.95 and r_plain < 0.6, (r_eq, r_plain)


def test_fit_ring_is_one_phase_and_round_without_astigmatism():
    th, kk = mv._equiphase_ring(S, MC, 1 / 7.6)
    c = np.cos(th) * kk * TILE * APIX + TILE // 2, np.sin(th) * kk * TILE * APIX + TILE // 2
    eq = ndimage.map_coordinates(mv._equiphase_radius(S, MC, TILE, APIX), [c[1], c[0]], order=1)
    assert np.abs(eq - TILE * APIX / 7.6).max() < 0.5                  # on the corrected radius of 7.6 A everywhere
    assert kk.max() / kk.min() > 1.02                                     # an ellipse at 1.8 kA astigmatism
    assert mv._equiphase_ring({**S, "defocus_v": S["defocus_u"]}, MC, 1 / 7.6) is None
