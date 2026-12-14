# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Real example of local regularisation for the main-text figure (Section "Local regularisation of refinement
references"): Celeris's local_regularise run on the two half maps of a CB1-Gi refinement made without it (EMPIAR-10288,
Refine3D at defaults before local regularisation existed; 90,992 particles, 4.2 A), with the half maps' own FSC and
solvent mask. Saves central slices (three axes) of half map 1, the reference with one weight per shell, the locally
regularised reference, the finest resolution kept per voxel and the solvent mask, as an .npz for the figure.

    python localreg_example.py HALF1.mrc HALF2.mrc MASK.mrc OUT.npz [OUTDIR]   # on the machine that holds the maps;
                                                                                # OUTDIR: also write the full maps
"""
from __future__ import annotations

import os
import sys

import numpy as np

os.environ.setdefault("CELERIS_DEVICE", "cpu")
import torch  # noqa: E402

from celeris import localreg as lr  # noqa: E402


def read(path):
    try:
        import mrcfile
        with mrcfile.open(path, permissive=True) as m:
            return np.asarray(m.data, np.float32).copy(), float(m.voxel_size.x)
    except ImportError:
        from celeris import mrc
        v, apix = mrc.read(path)
        return np.asarray(v, np.float32), float(apix)


def fsc_curve(a, b):
    Fa, Fb = np.fft.rfftn(a), np.fft.rfftn(b)
    n = a.shape[0]
    kz = np.fft.fftfreq(n) * n
    kx = np.fft.rfftfreq(n) * n
    k = np.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    sh = np.round(k).astype(int)
    num = np.bincount(sh.ravel(), (Fa * np.conj(Fb)).real.ravel())
    pa = np.bincount(sh.ravel(), (np.abs(Fa) ** 2).ravel())
    pb = np.bincount(sh.ravel(), (np.abs(Fb) ** 2).ravel())
    return np.clip(np.nan_to_num(num / np.sqrt(pa * pb + 1e-30)), 0, 1)[: n // 2 + 1]


def main(h1p, h2p, mp, out):
    h1, apix = read(h1p)
    h2, _ = read(h2p)
    mask, _ = read(mp)
    n = h1.shape[0]
    # FSC in the solvent mask (the masked FSC the refinement's local regularisation receives)
    f = fsc_curve(h1 * mask, h2 * mask)
    k143 = next((i for i in range(2, len(f)) if f[i] < 0.143), len(f) - 1)
    res_a = n * apix / k143
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    H1, M = t(h1), t(mask)
    info: dict = {}
    reg = lr.local_regularise(H1, apix, res_a, mask=M, fsc=f, info=info)
    kk = lr._kk(n, "cpu")
    uni = torch.fft.irfftn(torch.fft.rfftn(H1) * lr._shell_weight(kk, f), s=H1.shape)
    res_map = info["res_map_a"]
    c = n // 2
    data = dict(apix=apix, n=n, res_a=res_a, fsc=f, bands=np.array([b["res_a"] for b in info["bands"]]),
                res_median=info["res_median_a"], res_p05=info["res_p05_a"], res_p95=info["res_p95_a"])
    for name, v in [("half1", H1), ("uniform", uni), ("local", reg), ("resmap", res_map), ("mask", M)]:
        v = v.numpy() if torch.is_tensor(v) else v
        data[name + "_z"] = v[c].copy()
        data[name + "_y"] = v[:, c].copy()
        data[name + "_x"] = v[:, :, c].copy()
    np.savez_compressed(out, **data)
    if len(sys.argv) > 5:                      # also the full maps, for a rendered figure: OUTDIR
        from celeris.api import write_mrc
        od = sys.argv[5]
        os.makedirs(od, exist_ok=True)
        for name, v in [("uniform", uni), ("local", reg), ("resmap", res_map)]:
            write_mrc(os.path.join(od, f"lrex_{name}.mrc"), v.numpy() if torch.is_tensor(v) else v, apix)
    print(f"box {n} apix {apix:.3f}; masked FSC 0.143 {res_a:.2f} A; resolution kept: median {info['res_median_a']:.2f}, "
          f"5-95 % {info['res_p05_a']:.2f}-{info['res_p95_a']:.2f} A; wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
