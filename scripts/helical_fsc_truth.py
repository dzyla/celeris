# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A helical refinement's reported resolution against the FSC to the truth, on simulated filament segments.

    python scripts/helical_fsc_truth.py [--box 128] [--apix 1.2] [--filaments 200] [--per 30] [--noise 6]
                                        [--iters 6] [--out DIR]

A helix of Gaussian blobs (rise 4.8 A, twist -101.2 deg; blobs of 1.0 - 1.6 A sd at 8 - 38 A from the axis, B 40 A^2)
is projected as side-view segments (filaments in random directions, one polarity each, rot random, tilt 90 +- 3 deg,
shifts +- 2 A) with white noise of `--noise` x the projections' sd. refine_particles(helical=...) refines them from
the true poses perturbed (2 deg, 1 A) and the truth low-passed to 15 A, halves by filament, in two arms:

    old   the earlier symmetrisation (2 px slab edge, no in-plane oversampling) and the last
          reconstruction inside the iterations' band (abinitio.HELICAL_FINAL_TO_NYQUIST False);
    new   the defaults.

Per arm: the reported resolution (corrected FSC 0.143 in the helical FSC mask, RELION's rule), the resolution where
the half maps' average meets the truth at FSC 0.5 (the same mask), the half maps' FSC with the truth at 0.143 (each
half alone), the corrected curve's 5-shell mean at Nyquist and its rise past the crossing, and the time."""
import argparse
import math
import os
import sys
import tempfile
import time

import mrcfile
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import abinitio as ab  # noqa: E402
from celeris import fscset  # noqa: E402
from celeris import gpu  # noqa: E402
from celeris import helical as hx  # noqa: E402
from celeris.engine import TWO_PI, freqs  # noqa: E402

RISE, TWIST = 4.8, -101.2
UNIT = np.array([[12.0, 0, 0], [18, 5, 1.5], [24, -4, -1], [30, 3, 2], [36, -6, 0.5], [8, 6, -1.5], [20, 9, -2],
                 [27, -10, 1], [33, 8, -1], [15, -8, 2]], float)
SIG = np.array([1.0, 1.2, 1.4, 1.0, 1.6, 1.2, 1.0, 1.4, 1.2, 1.3])


def truth_map(b, apix, dev):
    pts = []
    v = torch.zeros(b, b, b, device=dev)
    for u, s in zip(UNIT, SIG):
        p = hx.helix_points(RISE, TWIST, u[None], (-0.75 * b * apix, 0.75 * b * apix))
        v += hx.points_to_map(p, b, apix, s, dev=dev)
        pts.append(p)
    k = torch.fft.fftfreq(b, d=apix, device=dev)
    kz = torch.fft.rfftfreq(b, d=apix, device=dev)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    return torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-40.0 * k2 / 4), s=v.shape)


def project(V, A, t, b, apix):
    dev = V.dev
    fy, fx = freqs(b, dev)
    ph = TWO_PI / (b * apix)
    out = []
    for i in range(0, len(A), 512):
        P = V.project(A[i:i + 512].to(dev).float())
        tt = t[i:i + 512].to(dev).float()
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        out.append(torch.fft.irfft2(P * e, s=(b, b), norm="forward").cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--box", type=int, default=128)
    ap.add_argument("--apix", type=float, default=1.2)
    ap.add_argument("--filaments", type=int, default=200)
    ap.add_argument("--per", type=int, default=30)
    ap.add_argument("--noise", type=float, default=6.0)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from celeris.filament import half_sets
    from celeris.session import Session
    b, apix = a.box, a.apix
    box_a = b * apix
    dev = gpu.default()
    vol = truth_map(b, apix, dev)
    V = ab.Volume(b, dev)
    V.set_real(vol)
    g = torch.Generator().manual_seed(3)
    n = a.filaments * a.per
    fil = torch.arange(a.filaments).repeat_interleave(a.per)
    prior = (torch.rand(a.filaments, generator=g) * 360)[fil]
    polar = torch.where(torch.rand(a.filaments, generator=g) < 0.5, 0.0, 180.0)[fil]
    psi = prior + polar + torch.randn(n, generator=g) * 2.0
    rot = torch.rand(n, generator=g) * 360
    tilt = 90 + torch.randn(n, generator=g) * 3.0
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = torch.randn(n, 2, generator=g) * 2.0
    img = project(V, A, t, b, apix)
    img = img / img.std() + a.noise * torch.randn(img.shape, generator=g)
    out = a.out or tempfile.mkdtemp(prefix="helical_fsc_truth_")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "segments.mrcs")
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(img.numpy().astype(np.float32))
        f.voxel_size = apix
    s = Session(os.path.join(out, "work"), log=lambda *x: None)
    s.load(path, diameter=0.8 * box_a, max_res=0.0, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    idx = torch.arange(clf.N)
    E = hx._rz(torch.randn(n, generator=g) * 2.0) @ ab.euler_to_matrix(torch.zeros(n), torch.randn(n, generator=g),
                                                                         torch.zeros(n))
    A0, t0 = A @ E, t + torch.randn(n, 2, generator=g) * 1.0
    half = torch.as_tensor(half_sets(fil.numpy()))
    init = ab.Volume(b, dev)
    init.set_real(vol)
    ab.lowpass(init, 15.0, box_a)
    start = init.real()
    outer = 45.0
    _, fm = hx.helical_masks(b, apix, outer, 0.0, 0.3, dev)
    defaults = (hx.SLAB_EDGE_PX, hx.SLAB_UP, hx.SLAB_UP_FINAL, ab.HELICAL_FINAL_TO_NYQUIST)
    print(f"{n} segments, box {b} at {apix} A/px (Nyquist {2 * apix:.2f} A), noise {a.noise} x the projections' sd")
    for arm in ("old", "new"):
        hx.SLAB_EDGE_PX, hx.SLAB_UP, hx.SLAB_UP_FINAL, ab.HELICAL_FINAL_TO_NYQUIST = \
            (2.0, 1, 1, False) if arm == "old" else defaults
        hel = hx.HelicalRefine(RISE, TWIST, outer_a=outer, z_percentage=0.3, tilt_range_deg=12.0, psi_range_deg=10.0,
                               perp_range_a=5.0, psi_prior=prior.numpy(), filament=fil.numpy())
        t1 = time.time()
        maps, *_, vols = ab.refine_particles(clf, idx, A0, t0, [start], helical=hel, n_iter=a.iters, res_start=8.0,
                                             half=half, box=b, log=lambda *x: None)
        dt = time.time() - t1
        h1, h2 = vols[0][0].real(), vols[0][1].real()
        cur = fscset.fsc_set(h1, h2, fm, apix, diameter_a=2 * outer, device=dev, helical=True)
        fc = cur["corrected"]
        rep = fscset._res(fc, box_a)
        pk, at = fscset.rise_after_crossing(fc)
        tr = vol * fm
        f_avg = ab.fsc_maps(0.5 * (h1 + h2) * fm, tr).cpu().numpy()
        f_h1 = ab.fsc_maps(h1 * fm, tr).cpu().numpy()
        r_avg = fscset._res(f_avg, box_a, 0.5)
        r_h1 = fscset._res(f_h1, box_a, 0.143)
        print(f"{arm}: reported {rep:.2f} A, average vs truth FSC 0.5 at {r_avg:.2f} A, half 1 vs truth 0.143 at "
              f"{r_h1:.2f} A; corrected 5-shell mean at Nyquist {np.nanmean(fc[-6:-1]):.3f}, rise "
              f"{'-' if pk is None else f'{pk:.3f} at {box_a / max(at, 1):.2f} A'}; {dt:.0f} s", flush=True)
    hx.SLAB_EDGE_PX, hx.SLAB_UP, hx.SLAB_UP_FINAL, ab.HELICAL_FINAL_TO_NYQUIST = defaults


if __name__ == "__main__":
    main()
