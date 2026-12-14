# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Preprint figure tm_ribosomes3d: the ribosome maps split into their two subunits for drawing (60S / 40S colours).

    python tm3d_segment.py TEMPLATE_60S.mrc MAP_80S.mrc REC.mrc OUTDIR [--lp-80s 12] [--lp-rec 6] [--mask-lp 15]
        [--vol-60s 2.6e6] [--grow 8] [--vol-80s 4.3e6] [--rec-mask MASK.mrc]

All three maps share one frame: TEMPLATE_60S is the TemplateMatch template (the cisTEM 60S simulated from PDB 6Q8Y),
REC the Reconstruct at the TemplateMatch poses (the template's frame by construction), MAP_80S an 80S map aligned onto
REC (VolumeTools align). Centres at voxel n // 2 in every map.

1. The 60S region: the template resampled onto REC's grid, low-passed to --mask-lp A, the voxels above the level that
   encloses --vol-60s A^3, grown by --grow A (a ball): that is where the 60S subunit is.
2. Each map low-passed (MAP_80S to --lp-80s, REC to --lp-rec A; a cosine edge one shell wide), then split: the 40S
   part = the largest connected piece of the surface (at the level of 3) outside the 60S region, grown by 2 voxels;
   the 60S part = everything else (pieces outside the region that are not the 40S - expansion segments, stalks -
   belong to the 60S). A hard split: each surface is closed where the subunits meet.
3. A surface level per map: the level at which the whole low-passed map encloses --vol-80s A^3 (80S, ~3.3 MDa at
   1.21 A^3 / Da plus the low-pass's spread); both parts of a map are drawn at that level.
Writes OUTDIR/{map80s,rec}_{60S,40S}.mrc and levels.json; prints levels.json. CPU (numpy / scipy).
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import binary_dilation, label, map_coordinates

from celeris.maputil import read_mrc, write_mrc


def lowpass(v, apix, res):
    n = v.shape[0]
    f = np.fft.fftfreq(n, d=apix)
    k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2)
    k0, w = 1.0 / res, 1.0 / (n * apix)
    filt = np.clip(0.5 + 0.5 * np.cos(np.pi * np.clip((k - k0) / w + 0.5, 0, 1)), 0, 1)
    filt[k < k0 - w / 2] = 1.0
    return np.real(np.fft.ifftn(np.fft.fftn(v) * filt)).astype(np.float32)


def level_for(v, apix, vol):
    s = np.sort(v.ravel())[::-1]
    return float(s[min(int(vol / apix ** 3), s.size - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("template"); ap.add_argument("map80"); ap.add_argument("rec"); ap.add_argument("out")
    ap.add_argument("--lp-80s", type=float, default=12.0)
    ap.add_argument("--lp-rec", type=float, default=6.0)
    ap.add_argument("--mask-lp", type=float, default=15.0)
    ap.add_argument("--vol-60s", type=float, default=2.6e6)
    ap.add_argument("--grow", type=float, default=8.0)
    ap.add_argument("--vol-80s", type=float, default=4.3e6)
    ap.add_argument("--rec-mask", default="", help="REC multiplied by this mask first (the Reconstruct's own mask)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rec, ar = read_mrc(a.rec)
    rec = np.asarray(rec, np.float32)
    if a.rec_mask:
        rec = rec * np.asarray(read_mrc(a.rec_mask)[0], np.float32)
    n = rec.shape[0]
    m80, a80 = read_mrc(a.map80)
    m80 = np.asarray(m80, np.float32)
    assert m80.shape == rec.shape and abs(a80 - ar) < 1e-3, "MAP_80S must be on REC's grid (VolumeTools align output)"
    t, at = read_mrc(a.template)
    t = np.asarray(t, np.float32)
    nt = t.shape[0]
    g = (np.arange(n) - n // 2) * ar / at + nt // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    tr = map_coordinates(t, [Z, Y, X], order=1, cval=0.0).astype(np.float32)
    tr = lowpass(tr, ar, a.mask_lp)
    region = tr > level_for(tr, ar, a.vol_60s)
    r = int(round(a.grow / ar))
    zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    region = binary_dilation(region, structure=(zz ** 2 + yy ** 2 + xx ** 2) <= r * r)

    out = dict(apix=round(float(ar), 5), box=n, region_60s_a3=round(float(region.sum() * ar ** 3)), maps={})
    for name, v, lp in (("map80s", m80, a.lp_80s), ("rec", rec, a.lp_rec)):
        vl = lowpass(v, ar, lp)
        lvl = level_for(vl, ar, a.vol_80s)
        inside = vl > lvl
        # the 40S: the largest piece of the surface outside the 60S region (grown by 2 voxels, still outside it); every
        # other piece outside the region (60S expansion segments and stalks the template lacks) stays with the 60S
        lab, nl = label(inside & ~region)
        sizes = np.bincount(lab.ravel())[1:]
        core = lab == (1 + int(np.argmax(sizes)))
        zone40 = binary_dilation(core, iterations=2) & ~region
        p60, p40 = np.where(zone40, vl.min(), vl), np.where(zone40, vl, vl.min())
        write_mrc(os.path.join(a.out, f"{name}_60S.mrc"), p60, ar)
        write_mrc(os.path.join(a.out, f"{name}_40S.mrc"), p40, ar)
        out["maps"][name] = dict(lowpass_a=lp, level=lvl, enclosed_a3=round(float(inside.sum() * ar ** 3)),
                                 share_60s=round(float((inside & ~zone40).sum() / max(inside.sum(), 1)), 3),
                                 pieces_outside=int(nl), largest_outside_a3=round(float(sizes.max() * ar ** 3)))
    with open(os.path.join(a.out, "levels.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
