# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FSC weighting: "half" (RELION's count of the rfftn half spectrum) vs "full" (each coefficient with its Friedel mate,
kx = 0 / Nyquist planes once; abinitio.fsc_weight_mode). Real half maps (corrected masked FSC in the job's mask, and
unmasked) and an anisotropic synthetic with its axes permuted. Resolution at 0.143 (and 0.5): interpolated crossing and
RELION's shell rule. Numbers: docs/fsc-weighting.md.

    python scripts/fsc_weight_eval.py [NAME=PREFIX ...] [--out result.json]

PREFIX: a refinement's maps/jNNN_ (PREFIX + half1_unfil.mrc, half2_unfil.mrc, mask.mrc); default: the 2026-11 sets."""
import sys, json
import os

import numpy as np, torch
from celeris import abinitio as ab, gpu
from celeris.maputil import read_mrc, resolution_from_fsc, fsc_crossing

R = os.environ.get("CELERIS_RUNS", "runs").rstrip("/") + "/"   # the folder holding the projects named below
SETS = [
    ("beta-gal Refine3D 008 (D2, 3,965 ptcl, box 450)", R + "review_web/bgal/jobs/008_refine3d_D2_on004/maps/j008_"),
    ("HCN1 Refine3D 049 (C4, NU, box 256)", R + "review6_proj/maps/hcn1/j049_"),
    ("CB1 Refine3D 042 (C1, 90,959 ptcl, box 240)", R + "science3b/shadow_cb1/jobs/042_refine3d_hires_pol027/maps/j042_"),
    ("TMV helical Refine3D 033 (box 180)", R + "helindex/tmv/jobs/033_refine3d_helical_ctf3/maps/j033_"),
    ("HIV CA TomoRefine3D 031 (C6, box 128)", R + "tomo2d/hiv/proj/jobs/031_tomorefine3d_ref_all/maps/j031_"),
]
args = [a for a in sys.argv[1:] if "=" in a]
if args:
    SETS = [tuple(a.split("=", 1)) for a in args]
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "fsc_weight.json"
dev = gpu.default()


def res(f, box_a, thr):
    f = f.cpu().numpy()
    k = fsc_crossing(f, thr)
    return box_a / k if k > 0 else float("inf"), resolution_from_fsc(f, box_a, thr, rule="relion")


rows = []
for name, pre in SETS:
    try:
        h1, apix = read_mrc(pre + "half1_unfil.mrc")
        h2, _ = read_mrc(pre + "half2_unfil.mrc")
        m, _ = read_mrc(pre + "mask.mrc")
    except Exception as e:
        print(name, "missing:", e); continue
    n = h1.shape[0]; box_a = n * apix
    t = [torch.as_tensor(x, device=dev) for x in (h1, h2, m)]
    out = dict(name=name, box=n, apix=round(apix, 4))
    for w in ("half", "full"):
        fc = ab.corrected_masked_fsc(*t, weight=w)
        fu = ab.fsc_maps(t[0], t[1], weight=w)
        for lab, f in (("corrected", fc), ("unmasked", fu)):
            for thr in (0.143, 0.5):
                ri, rs = res(f, box_a, thr)
                out[f"{lab}_{thr}_{w}"] = (round(ri, 3), round(rs, 3))
        out[f"fsc_{w}"] = fc.cpu().numpy()
    d = out["fsc_full"] - out["fsc_half"]
    k0 = int(round(box_a / out["corrected_0.143_half"][0]))
    out["max_abs_diff"] = round(float(np.nanmax(np.abs(d[1:]))), 4)
    out["diff_near_crossing"] = round(float(np.nanmean(d[max(1, k0 - 3):k0 + 4])), 4)
    print(name, {k: v for k, v in out.items() if not k.startswith("fsc_")}, flush=True)
    rows.append({k: v for k, v in out.items() if not k.startswith("fsc_")})
    del t; gpu.empty_cache() if hasattr(gpu, "empty_cache") else None

# anisotropic synthetic: signal concentrated near the kx = 0 plane (a slab of width ~2 voxels), isotropic noise
n = 64
g = torch.Generator().manual_seed(0)
s = torch.randn(n, n, n, generator=g)
kz = torch.fft.fftfreq(n) * n
kx = torch.fft.rfftfreq(n) * n
S = torch.fft.rfftn(s) * torch.exp(-0.5 * (kx[None, None, :] / 2.0) ** 2) * 6
sig = torch.fft.irfftn(S, s=(n, n, n))
a = sig + torch.randn(n, n, n, generator=g)
b = sig + torch.randn(n, n, n, generator=g)
syn = {}
for w in ("half", "full"):
    f0 = ab.fsc_maps(a, b, weight=w)
    f1 = ab.fsc_maps(a.permute(2, 1, 0).contiguous(), b.permute(2, 1, 0).contiguous(), weight=w)
    syn[w] = (round(float(f0[10]), 3), round(float(f1[10]), 3))
print("anisotropic synthetic (signal in a slab about the kx = 0 plane, n 64), shell-10 FSC as is / x<->z permuted:", syn)
json.dump(dict(rows=rows, synthetic=syn), open(OUT, "w"), indent=1)
