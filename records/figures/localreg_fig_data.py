# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data for the local-regularisation figure (main text, Section "Local regularisation of refinement references"),
computed with celeris.localreg on a real half map: the global part (one FFT of the whole map, its band filters, the
FSC and one noise level per band) and the local part (for two bands: the band component, its local power, the gain and
the weighted band) on one plane through the map, plus the reference with one weight per shell and the locally
regularised reference on the same plane.

    python localreg_fig_data.py HALF1 HALF2 MASK OUT.npz --plane z,y,x z,y,x z,y,x [--bands 8,4]

--plane: three voxel positions (array order of the map as read, data[z, y, x]) spanning the plane; the first is the
plane's centre. Without --plane the positions, bands and size are read from --plane-file (default localreg_fig_plane.json
beside this script); with --plane they are written there, so the drawn figure can be regenerated from its record. The
run is on the CPU (CELERIS_DEVICE=cpu) unless set otherwise.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np

os.environ.setdefault("CELERIS_DEVICE", "cpu")
import torch  # noqa: E402

from celeris import localreg as lr  # noqa: E402


def read(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return np.asarray(m.data, np.float32).copy(), float(m.voxel_size.x)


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


def plane_sampler(p0, p1, p2, size):
    """Coordinates of a size x size plane centred on p0, spanned by p1 - p0 and the part of p2 - p0 orthogonal to it."""
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    v = p2 - p0
    v -= u * (v @ u)
    v /= np.linalg.norm(v)
    t = np.arange(size) - (size - 1) / 2
    a, b = np.meshgrid(t, t, indexing="ij")          # a along v (rows), b along u (columns)
    pts = p0[:, None, None] + v[:, None, None] * a + u[:, None, None] * b
    return pts, u, v


def sample(vol, pts):
    from scipy.ndimage import map_coordinates
    return map_coordinates(np.asarray(vol, np.float32), pts, order=1, mode="constant")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("half1"); ap.add_argument("half2"); ap.add_argument("mask"); ap.add_argument("out")
    ap.add_argument("--plane", nargs=3, help="z,y,x z,y,x z,y,x (default: from --plane-file)")
    ap.add_argument("--bands", default=None, help="band centres to show, A (default 8,4 or the plane file's)")
    ap.add_argument("--size", type=int, default=None, help="plane size in voxels (0: the box)")
    ap.add_argument("--plane-file", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "localreg_fig_plane.json"),
                    help="record of the plane, bands and size of the drawn figure (read without --plane, written with it)")
    a = ap.parse_args()
    import json
    if a.plane is None:
        if not os.path.exists(a.plane_file):
            raise SystemExit(f"no --plane and no plane record {a.plane_file}")
        rec = json.load(open(a.plane_file))
        a.plane = rec["plane"]
        a.bands = a.bands or rec.get("bands", "8,4")
        a.size = rec.get("size", 0) if a.size is None else a.size
    else:
        a.bands = a.bands or "8,4"
        a.size = a.size or 0
        with open(a.plane_file, "w") as fh:
            json.dump(dict(plane=list(a.plane), bands=a.bands, size=a.size,
                           maps="half maps, mask: " + ", ".join(os.path.basename(x) for x in (a.half1, a.half2, a.mask))), fh, indent=1)
    h1, apix = read(a.half1)
    h2, _ = read(a.half2)
    mask, _ = read(a.mask)
    n = h1.shape[0]
    box_a = n * apix
    f = fsc_curve(h1 * mask, h2 * mask)
    k143 = next((i for i in range(2, len(f)) if f[i] < 0.143), len(f) - 1)
    res_a = box_a / k143
    H1, M = torch.from_numpy(h1), torch.from_numpy(mask)
    kk = lr._kk(n, "cpu")
    ks = lr.band_centres(n, apix, n / 2, lr.LO_A, lr.BAND_RATIO)
    # global: the half map's central Fourier section (kz = 0) and the band filters as functions of |k|
    F3 = np.fft.fftshift(np.fft.fftn(h1))
    section = np.log10(np.abs(F3[n // 2]) + 1e-12).astype(np.float32)
    kline = torch.linspace(0, n / 2, 400)
    phis = np.stack([lr.band_filter(kline, ks, j).numpy() for j in range(len(ks))])
    # one noise level per band inside the mask, from the FSC (as local_regularise does)
    Fh = torch.fft.rfftn(H1)
    Fm = torch.fft.rfftn(H1 * M)
    fT = torch.as_tensor(f).float()
    i0 = kk.round().long().clamp(max=len(fT) - 1)
    nshare = torch.where(kk < len(fT) - 1, torch.sqrt(1 - fT[i0]), torch.ones_like(kk))
    m2 = M * M
    Ns = [float("nan")]
    for j in range(1, len(ks)):
        yn = torch.fft.irfftn(Fm * lr.band_filter(kk, ks, j) * nshare, s=H1.shape)
        Ns.append(float((yn * yn * m2).sum() / m2.sum()))
    # the plane
    pts = [np.array([float(v) for v in p.split(",")]) for p in a.plane]
    size = a.size or n
    P, u, v = plane_sampler(*pts, size)
    out = dict(apix=apix, n=n, res_a=res_a, fsc=f, ks=np.array(ks), band_a=box_a / np.array(ks), kline=kline.numpy(),
               phis=phis, noise=np.array(Ns), section=section, plane_u=u, plane_v=v, plane_p0=pts[0],
               half1=sample(h1, P), mask=sample(mask, P))
    want = [float(x) for x in a.bands.split(",")]
    for wa in want:
        j = int(np.argmin([abs(box_a / kv - wa) for kv in ks[1:]])) + 1
        phi = lr.band_filter(kk, ks, j)
        sig_px = lr.WINDOW * n / ks[j]
        yh = torch.fft.irfftn(Fh * phi, s=H1.shape)
        K = lr.effective_samples(phi, n, sig_px, kk)
        Pw = torch.fft.irfftn(torch.fft.rfftn(yh * yh) * lr._gauss_spec(kk, n, sig_px), s=H1.shape)
        s = (Pw / Ns[j] - 1.0 - lr.KAPPA * math.sqrt(2.0 / K)).clamp_min(0)
        g = (2 * s / (1 + 2 * s)) ** lr.POWER
        tag = f"b{int(round(wa))}"
        out.update({f"{tag}_res_a": box_a / ks[j], f"{tag}_sigma_px": sig_px, f"{tag}_noise": Ns[j], f"{tag}_K": K,
                    f"{tag}_h": sample(yh.numpy(), P), f"{tag}_P": sample(Pw.numpy(), P),
                    f"{tag}_g": sample(g.numpy(), P), f"{tag}_gh": sample((g * yh).numpy(), P)})
    info: dict = {}
    reg = lr.local_regularise(H1, apix, res_a, mask=M, fsc=f, info=info)
    uni = torch.fft.irfftn(Fh * lr._shell_weight(kk, f), s=H1.shape)
    out.update(local=sample(reg.numpy(), P), uniform=sample(uni.numpy(), P), resmap=sample(info["res_map_a"].numpy(), P))
    np.savez_compressed(a.out, **out)
    print(f"box {n}, {apix:.3f} A/px; FSC 0.143 {res_a:.2f} A; {len(ks)} bands; shown "
          f"{[round(out[f'b{int(round(w))}_res_a'], 2) for w in want]} A; wrote {a.out}")


if __name__ == "__main__":
    main()
