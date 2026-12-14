# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Are the RELION optics columns export.py writes right? Images simulated with Celeris's own optics model
(optics.py: m(k) = sin(chi(k) + even(k)) exp(i odd(k)) V(A^T M k)), one term at a time and all together, written as a
star file through export.relion_odd_values / relion_even_values / transform_defocus, reconstructed by relion_reconstruct
(needs RELION on PATH); FSC of each map against the map the images were made from, mean over a high-resolution band.
Each term: right (as exported), wrong sign (or M^-1, M^T), absent. The right one must win clearly.

    python scripts/export_optics_check.py WORKDIR [--n 3000]
"""
import argparse
import dataclasses
import math
import os
import subprocess
import sys

import mrcfile
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(int(os.environ.get("LSB_DJOB_NUMPROC", 0)) or torch.get_num_threads())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celeris import abinitio as ab                                                      # noqa: E402
from celeris import export as ex                                                        # noqa: E402
from celeris import optics as op                                                        # noqa: E402
from celeris.engine import TWO_PI, Optics                                               # noqa: E402
from celeris.star import write_star                                                     # noqa: E402

B, APIX = 128, 1.2
O = Optics(300.0, 2.7, 0.1)
S_MAX = 1 / 3.0
M_TRUE = [[1.012, 0.005], [-0.002, 0.994]]
M_STRONG = [[1.05, 0.03], [-0.02, 0.97]]     # makes M, its inverse and its transpose easy to tell apart at this box


def atoms():
    g = np.random.default_rng(3)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4000, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:500] * 30 * np.array([1.0, 0.7, 0.5])     # no symmetry in the envelope
    for cx, cy, cz in pts:                                                      # a window around each atom
        i, j, k = int(cz) + B // 2, int(cy) + B // 2, int(cx) + B // 2
        w = (slice(i - 5, i + 6), slice(j - 5, j + 6), slice(k - 5, k + 6))
        v[w] += torch.exp(-((x[w] - cx) ** 2 + (y[w] - cy) ** 2 + (z[w] - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def simulate(vol, fit, A, t, ctfp):
    dev = vol.device
    V = ab.Volume(B, dev)
    V.set_real(vol)
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    s = torch.sqrt(kx ** 2 + ky ** 2) / box_a
    u, th = s / fit.s_max, torch.atan2(ky, kx)
    odd = torch.exp(1j * fit.odd_phase(u, th, 0, applied=True))
    even = fit.even_phase(u, th, physical=True)
    out = []
    for i in range(0, len(A), 128):
        j = min(i + 128, len(A))
        V.mag = torch.tensor(fit.mag, device=dev, dtype=torch.float32)
        P = V.project(A[i:j].to(dev)).reshape(j - i, -1)
        V.mag = None
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), O, kx, ky, box_a)
        tt = t[i:j].to(dev)
        e = torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        X = (P * env * torch.sin(chi + even) * odd * e).reshape(j - i, B, -1)
        out.append(torch.fft.irfft2(X, s=(B, B), norm="forward").cpu())
    return torch.cat(out).numpy()


def star(path, stack, rot, tilt, psi, t, ctfp, fit, odd_sign=(1, 1), even_sign=1, mag="M", defocus=True):
    """As apply_relion_optics does: odd / even / mag from fit; the wrong-sign variants by arguments."""
    M = np.asarray(fit.mag, np.float64)
    du, dv, an = ctfp[:, 0].numpy().astype(float), ctfp[:, 1].numpy().astype(float), ctfp[:, 2].numpy().astype(float)
    Mw = {"M": M, "inv": np.linalg.inv(M), "T": M.T, "I": np.eye(2)}[mag]
    if defocus and mag != "I":
        du, dv, an = op.transform_defocus(du, dv, an, Mw)
    row = dict(rlnOpticsGroupName="g1", rlnOpticsGroup=1, rlnMicrographOriginalPixelSize=APIX, rlnVoltage=O.voltage_kv,
               rlnSphericalAberration=O.cs_mm, rlnAmplitudeContrast=O.q0, rlnImagePixelSize=APIX, rlnImageSize=B,
               rlnImageDimensionality=2, rlnCtfDataAreCtfPremultiplied=0)
    if mag != "I":
        row.update(rlnMagMat00=Mw[0, 0], rlnMagMat01=Mw[0, 1], rlnMagMat10=Mw[1, 0], rlnMagMat11=Mw[1, 1])
    use = dataclasses.replace(fit, mag=Mw.tolist())
    if odd_sign != (0, 0):
        tx, ty, tc, ts = ex.relion_odd_values(use, 0, O)
        row.update(rlnBeamTiltX=odd_sign[0] * tx, rlnBeamTiltY=odd_sign[0] * ty,
                   rlnOddZernike=ex._vector([0, 0, odd_sign[1] * ts, 0, 0, odd_sign[1] * tc]))
    e = None
    even5 = fit.even[3:]
    if even_sign:
        ctf_mag = tuple(np.linalg.inv(Mw).ravel()) if mag != "I" else None
        e = ex.relion_even_values((tuple(even_sign * x for x in even5), fit.s_max), ctf_mag, O)
    elif mag != "I":
        e = ex.relion_even_values(None, tuple(np.linalg.inv(Mw).ravel()), O)
    if e is not None:
        row["rlnEvenZernike"] = ex._vector(e)
    part = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@{stack}" for i in range(len(rot))], rlnOpticsGroup=1,
                             rlnMicrographName="m.mrc", rlnDefocusU=du, rlnDefocusV=dv, rlnDefocusAngle=an,
                             rlnAngleRot=rot, rlnAngleTilt=tilt, rlnAnglePsi=psi,
                             rlnOriginXAngst=-t[:, 0].numpy(), rlnOriginYAngst=-t[:, 1].numpy(),
                             rlnRandomSubset=(np.arange(len(rot)) % 2) + 1))
    write_star(path, dict(optics=pd.DataFrame([row]), particles=part))


def band_fsc(a, b, lo=6.0, hi=2.6):
    fa, fb = np.fft.rfftn(a), np.fft.rfftn(b)
    k = [np.fft.fftfreq(B) for _ in range(2)] + [np.fft.rfftfreq(B)]
    r = np.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2) / APIX
    m = (r >= 1 / lo) & (r <= 1 / hi)
    return float((fa[m] * fb[m].conj()).real.sum() / np.sqrt((abs(fa[m]) ** 2).sum() * (abs(fb[m]) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--make", action="store_true", help="only simulate the stacks and write the star files")
    ap.add_argument("--score", action="store_true", help="only relion_reconstruct and score what --make wrote")
    ap.add_argument("--cases", nargs="*", default=[], help="only these (tilt trefoil spherical astig4 tetrafoil mag all)")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    os.chdir(a.work)
    g = torch.Generator().manual_seed(4)
    N = a.n
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360).float()
    rot, tilt, psi = (v.numpy().astype(float) for v in ab.matrix_to_euler(A))
    t = (torch.rand(N, 2, generator=g) - 0.5) * 8
    ctfp = torch.zeros(N, 6)
    df = 4000.0 + torch.rand(N, generator=g) * 8000.0
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2], ctfp[:, 5] = df + 200, df - 200, 30.0, 1.0
    if a.score:
        with mrcfile.open("truth.mrc", permissive=True) as f:
            vol = torch.from_numpy(np.array(f.data, np.float32))
    else:
        vol = atoms()
        if torch.cuda.is_available() and os.environ.get("CELERIS_DEVICE") != "cpu":
            vol = vol.cuda()
        mrcfile.new("truth.mrc", vol.cpu().numpy(), overwrite=True).close()
    lam, cs = O.wavelength, O.cs_mm * 1e7
    coma = 2 * math.pi * cs * lam ** 2 * S_MAX ** 3
    tilt_mrad = (1.5, -1.0)
    z8 = [0.0] * 8
    I = np.eye(2).tolist()
    cases = dict(
        plain=op.OpticsFit(mag=I, odd=[[0.0] * 6], even=z8, s_max=S_MAX),       # no optics: the control
        tilt=op.OpticsFit(mag=I, odd=[[0, 0, coma * tilt_mrad[0] * 1e-3, coma * tilt_mrad[1] * 1e-3, 0, 0]], even=z8, s_max=S_MAX),
        trefoil=op.OpticsFit(mag=I, odd=[[0, 0, 0, 0, 2.5, -1.5]], even=z8, s_max=S_MAX),
        spherical=op.OpticsFit(mag=I, odd=[[0.0] * 6], even=[0, 0, 0, 3.0, 0, 0, 0, 0], s_max=S_MAX),
        astig4=op.OpticsFit(mag=I, odd=[[0.0] * 6], even=[0, 0, 0, 0, 2.5, -1.5, 0, 0], s_max=S_MAX),
        tetrafoil=op.OpticsFit(mag=I, odd=[[0.0] * 6], even=[0, 0, 0, 0, 0, 0, 2.5, -1.5], s_max=S_MAX),
        mag=op.OpticsFit(mag=M_STRONG, odd=[[0.0] * 6], even=z8, s_max=S_MAX),
        all=op.OpticsFit(mag=M_TRUE, odd=[[0, 0, coma * tilt_mrad[0] * 1e-3, coma * tilt_mrad[1] * 1e-3, 2.0, -1.0]],
                         even=[0, 0, 0, 2.0, 1.5, -1.0, 1.5, 1.0], s_max=S_MAX))
    variants = dict(
        plain=dict(right=dict(odd_sign=(0, 0), even_sign=0, mag="I")),
        tilt=dict(right=dict(), flipped=dict(odd_sign=(-1, -1)), absent=dict(odd_sign=(0, 0))),
        trefoil=dict(right=dict(), flipped=dict(odd_sign=(-1, -1)), absent=dict(odd_sign=(0, 0))),
        spherical=dict(right=dict(), flipped=dict(even_sign=-1), absent=dict(even_sign=0)),
        astig4=dict(right=dict(), flipped=dict(even_sign=-1), absent=dict(even_sign=0)),
        tetrafoil=dict(right=dict(), flipped=dict(even_sign=-1), absent=dict(even_sign=0)),
        mag=dict(right=dict(), inverse=dict(mag="inv"), transpose=dict(mag="T"), absent=dict(mag="I")),
        all=dict(right=dict(), odd_flipped=dict(odd_sign=(-1, -1)), even_flipped=dict(even_sign=-1), mag_inverse=dict(mag="inv"),
                 absent=dict(odd_sign=(0, 0), even_sign=0, mag="I")))
    if a.cases:
        cases = {k: v for k, v in cases.items() if k in a.cases}
    res = []
    for name, fit in cases.items():
        fit.beam_tilt_mrad = []
        stack = f"{name}.mrcs"
        if not a.score:
            x = simulate(vol, fit, A, t, ctfp)
            with mrcfile.new(stack, overwrite=True) as f:
                f.set_data(x.astype(np.float32))
                f.voxel_size = APIX
            print("simulated", name, flush=True)
        for vn, kw in variants[name].items():
            s_ = f"{name}_{vn}.star"
            if not a.score:
                star(s_, stack, rot, tilt, psi, t, ctfp, fit, **kw)
            if a.make:
                continue
            out = f"{name}_{vn}.mrc"
            subprocess.run(["relion_reconstruct", "--i", s_, "--o", out, "--ctf", "--maxres", "2.5"], check=True,
                           stdout=subprocess.DEVNULL)
            with mrcfile.open(out, permissive=True) as f:
                m = np.asarray(f.data, np.float32)
            v = band_fsc(m, vol.cpu().numpy())
            res.append((name, vn, v))
            print(f"{name:10s} {vn:14s} FSC 6-2.6 A vs truth {v:.4f}", flush=True)
    if a.make:
        return
    bad = 0
    for name in cases:
        rr = [r for r in res if r[0] == name]
        right = next(r[2] for r in rr if r[1] == "right")
        if len(rr) == 1:                  # the control: nothing to tell apart
            print(f"    {name}: {right:.4f}")
            continue
        others = max(r[2] for r in rr if r[1] != "right")
        ok = right > 0.99 and right > others + 0.005
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {name}: right {right:.4f}, best other {others:.4f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
