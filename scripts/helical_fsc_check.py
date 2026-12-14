# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where a helical refinement's high-frequency half-map correlation comes from, and whether the symmetrisation makes it.

    python scripts/helical_fsc_check.py JOB_DIR RISE_A TWIST_DEG [--zp 0.3] [--outer 45] [--res 3.6]

JOB_DIR holds maps/jNNN_half1_unfil.mrc and _half2_unfil.mrc (a helical Refine3D). Prints, per shell group:

1. the unmasked FSC, the FSC in the helical FSC mask (helical.helical_masks: cylinder x central-z taper) and its
   phase-randomisation-corrected version, and the unmasked FSC with the box's z faces tapered (fscset.face_taper);
2. the correlation of the shells 0.42 - 0.5 cycles / px split by direction: |kz| > 0.4 (along the axis), k_xy > 0.4
   (across it), the rest - for the whole box and inside the FSC mask;
3. an emulation: the halves' mean low-passed to --res (common signal) + independent noise with the spectrum of the
   halves' difference (random phases), symmetrised by symmetrize_helical with a 2 px slab edge and no in-plane
   oversampling and with the defaults (iterations / final), against no symmetrisation (control). The 5-shell mean
   of the corrected FSC at Nyquist says how much correlation the symmetriser itself makes.

EMPIAR-10031 MAVS (Refine3D, box 288 at 1.05 A/px, 3.32 A): unmasked 5-shell mean at Nyquist 0.74
(z faces tapered 0.06), FSC mask 0.42 / corrected 0.41; inside the mask the correlation at the last shells came from
the common signal (|kz| ~ Nyquist: the slab edge; k_xy ~ Nyquist: bicubic moire); emulation at 3.6 A: control -0.009,
old 0.21, defaults 0.031 (iterations) / 0.003 (final). Needs a GPU for boxes above ~200."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import abinitio as ab  # noqa: E402
from celeris import fscset  # noqa: E402
from celeris import gpu  # noqa: E402
from celeris import helical as hx  # noqa: E402
from celeris.maputil import read_mrc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job_dir")
    ap.add_argument("rise", type=float)
    ap.add_argument("twist", type=float)
    ap.add_argument("--zp", type=float, default=0.3, help="helical_z_percentage")
    ap.add_argument("--outer", type=float, default=0.0, help="outer radius (A; 0: 0.45 of the box)")
    ap.add_argument("--res", type=float, default=3.6, help="the emulation's common signal: low-passed to this (A)")
    a = ap.parse_args()
    maps = os.path.join(a.job_dir, "maps")
    h1n = next(f for f in sorted(os.listdir(maps)) if f.endswith("half1_unfil.mrc"))
    dev = gpu.default()
    h1, apix = read_mrc(os.path.join(maps, h1n))
    h2, _ = read_mrc(os.path.join(maps, h1n.replace("half1", "half2")))
    h1, h2 = (torch.as_tensor(np.asarray(x, np.float32), device=dev) for x in (h1, h2))
    n = h1.shape[0]
    box_a = n * apix
    _, fm = hx.helical_masks(n, apix, a.outer, 0.0, a.zp, dev)

    def row(name, f):
        f = np.asarray(f.cpu() if torch.is_tensor(f) else f, float)
        print(f"{name:34s} res {fscset._res(f, box_a):5.2f}  5-shell mean at Nyquist {np.nanmean(f[-6:-1]):6.3f} | "
              + " ".join(f"{x:5.2f}" for x in f[::max(1, n // 32)]))
    print(f"box {n}, {apix:.4f} A/px, Nyquist {2 * apix:.2f} A; shells every {max(1, n // 32)}")
    row("unmasked", ab.fsc_maps(h1, h2))
    ft = fscset.face_taper(n, apix, dev)
    row("unmasked, z faces tapered", ab.fsc_maps(h1 * ft, h2 * ft))
    row("FSC mask", ab.fsc_maps(h1 * fm, h2 * fm))
    row("FSC mask, corrected", ab.corrected_masked_fsc(h1, h2, fm))

    kf = torch.fft.fftfreq(n, device=dev)
    kz3, ky3, kx3 = torch.meshgrid(kf, kf, kf, indexing="ij")
    kr3 = torch.sqrt(kx3 ** 2 + ky3 ** 2)
    kk3 = torch.sqrt(kr3 ** 2 + kz3 ** 2)
    band = (kk3 > 0.42) & (kk3 <= 0.5)
    for where, m in (("whole box", None), ("FSC mask", fm)):
        F1, F2 = (torch.fft.fftn(x if m is None else x * m) for x in (h1, h2))
        parts = []
        for nm, sel in (("|kz|>0.4", band & (kz3.abs() > 0.4)), ("k_xy>0.4", band & (kr3 > 0.4)),
                        ("rest", band & (kz3.abs() <= 0.4) & (kr3 <= 0.4))):
            cc = (F1[sel] * F2[sel].conj()).real.sum() / (torch.sqrt((F1[sel].abs() ** 2).sum())
                                                                      * torch.sqrt((F2[sel].abs() ** 2).sum()))
            parts.append(f"{nm} {float(cc):6.3f}")
        print(f"correlation at 0.42 - 0.5 cycles/px, {where}: " + ", ".join(parts))
        del F1, F2

    w = hx._cosine_edge(kk3 / apix, 1 / a.res - 0.01, 1 / a.res)
    L = torch.fft.ifftn(torch.fft.fftn(0.5 * (h1 + h2)) * w).real
    D = torch.fft.fftn((h1 - h2) / 2 ** 0.5)
    g = torch.Generator(device="cpu").manual_seed(5)

    def noise():
        ph = torch.fft.fftn(torch.randn((n, n, n), generator=g).to(dev))
        return torch.fft.ifftn(D.abs() * ph / ph.abs().clamp_min(1e-30)).real * 2 ** 0.5
    N1, N2 = noise(), noise()
    print(f"emulation: the halves' mean to {a.res:g} A + independent noise with their difference's spectrum")
    arms = (("control (no symmetrisation)", None), ("old (edge 2, no oversampling)", dict(edge_px=2.0, oversample=1)),
            ("defaults, iterations", dict()), ("defaults, final", dict(oversample=hx.SLAB_UP_FINAL)))
    for nm, kw in arms:
        S = L if kw is None else hx.symmetrize_helical(L, apix, a.rise, a.twist, "C1", a.zp, **kw)
        cur = fscset.fsc_set(S + N1, S + N2, fm, apix, diameter_a=2 * (a.outer or 0.45 * box_a), device=dev,
                             k_end=n // 2, helical=True)
        f = cur["corrected"]
        pk, _ = fscset.rise_after_crossing(f)
        print(f"  {nm:30s} corrected res {fscset._res(f, box_a):5.2f}, 5-shell mean at Nyquist "
              f"{np.nanmean(f[-6:-1]):6.3f}, rise {'-' if pk is None else f'{pk:.3f}'}")


if __name__ == "__main__":
    main()
