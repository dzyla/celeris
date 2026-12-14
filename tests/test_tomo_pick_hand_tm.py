# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick hand_check on a planted volume: the reference's search and its mirror's (template_mode, as
_template_series runs them) called by hand_compare - the right hand, and the z-mirrored volume (GPU or CPU; slow on
the CPU)."""
import numpy as np
import torch

from celeris import gpu
from celeris import tomo_pick as tk
from celeris import tomo_tm as tt

APIX = 10.0


def particle(b=20):
    """A chiral particle (b^3): a bar, a knob and an arm (tests/test_tomo_tm.py's)."""
    r = torch.zeros(b, b, b)
    r[6:14, 7:12, 5:15] = 1.0
    r[8:11, 12:17, 8:11] = 1.0
    r[11:16, 7:10, 12:16] = 1.0
    return r


def transfer():
    th = np.radians(np.arange(-60, 61, 3.0))
    return tk.TiltTransfer(np.c_[np.sin(th), np.zeros_like(th), np.cos(th)], step_deg=3.0)


def planted(n=49, shape=(48, 192, 192), noise=0.6, seed=0, ref=None):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    ref = particle() if ref is None else ref
    b = ref.shape[0]
    v = torch.randn(shape, generator=g) * noise
    M = tt.rotvec_matrix(torch.as_tensor(rng.normal(size=(n, 3)))).float()
    turned = tk.rotate(ref, M)
    gy, gx = np.meshgrid(np.arange(16, shape[1] - 16, 24), np.arange(16, shape[2] - 16, 24), indexing="ij")
    cen = np.c_[np.full(gy.size, shape[0] // 2), gy.ravel(), gx.ravel()][:n]
    for c, t in zip(cen, turned):
        v[tuple(slice(ci - b // 2, ci - b // 2 + b) for ci in c)] += t
    return v, ref.numpy()


def _hand(v, ref, dev):
    tomo = tk.Tomogram(v.to(dev), (APIX,) * 3)
    out = []
    for r in (ref, tk.mirror_reference(ref)):
        idx, sc, _, _ = tk.template_mode(tomo, transfer(), r, 160.0, 20.0, "C1", (300.0, 25.0), 140.0, 500,
                                         search="cascade", sieve_step=30.0, site_z=2.0)
        out.append((tomo.to_angstrom(idx), sc))
    return tk.hand_compare(out[0][0], out[0][1], out[1][0], out[1][1], 80.0)


def test_hand_check_on_planted_particles():
    dev = gpu.default()
    v, ref = planted()
    right = _hand(v, ref, dev)
    assert right["verdict"] == "reference", right
    mirrored = _hand(torch.flip(v, (0,)), ref, dev)
    assert mirrored["verdict"] == "mirror", mirrored


def test_hand_check_achiral_reference_is_unclear():
    """A reference with a mirror plane (x, through the centre b // 2): its z mirror is the reference turned 180 deg
    about y, so the two searches differ only by their angular sampling - no hand may be called, in either hand of the
    volume. (With the mirror a plain array flip, a voxel off the centre, this read t -3.2: a false call.)"""
    dev = gpu.default()
    p = particle()
    sym = torch.maximum(p, torch.as_tensor(tk.mirror_reference(p.numpy(), 2)))
    v, ref = planted(ref=sym)
    for vol in (v, torch.flip(v, (0,))):
        r = _hand(vol, ref, dev)
        assert r["verdict"] == "unclear", r
