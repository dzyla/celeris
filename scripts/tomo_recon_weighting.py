# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomogram weighting on a TomoAlign bench case (scripts/tomo_align_bench.py layout): the deposited tomogram against
this package's reconstruction of the same tilt images under the deposited alignment and under TomoAlign's, with
several tilt weightings, so a low-frequency difference is split into reconstruction and alignment.

Per volume (all at the bench's common voxel, the deposited tomogram's specimen slab, score.json registration):
  band_shares   share of the 600-25 Å power in 600-200 / 200-100 / 100-60 / 60-40 / 40-30 / 30-25 Å (whole volume;
                the tomogram simulator's go / no-go measure)
  spectrum      radial power per shell (log-spaced, 1000-20 Å), as a share of the 600-25 Å power
  cnr           ribosome contrast-to-noise at the annotated picks (600-25 Å band-pass, dense bright: mean within
                0.3 diameters minus the mean of the 0.6-0.9 diameter shell, over the shell's sd; median over picks)
  particles     the bench's plain-average half-set correlation 100-30 Å at the picks (moved <= 3 voxels)
  half_fsc_200_80  the same halves' FSC 200-80 Å (no moves)
The deposited tomogram is measured at its own picks (points_vox); every arm at the picks carried into its frame by
triangulation (tomo_align_bench._map).

usage: python scripts/tomo_recon_weighting.py --dir CASE [--project P] [--arms deposited,auto]
       [--variants ramp,ramp_flip,sirt10,...] --out OUT.json
Variants: ramp (thickness floor = the slab), ramp_fN (floor at 1 / N Å), sirtK (sirt_like, K iterations), none
(plain back-projection), any of them + "_flip" (CTF phase flip at the tilts' defocus) or + "_nodose".
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BANDS = ((600, 200), (200, 100), (100, 60), (60, 40), (40, 30), (30, 25))
SHELLS_A = np.geomspace(1000.0, 20.0, 24)
D_RIBO = 280.0


def spectra(v, apix):
    import torch
    x = torch.as_tensor(np.asarray(v, np.float32))
    x = x - x.mean()
    P = torch.fft.rfftn(x).abs().pow(2)
    kz = torch.fft.fftfreq(x.shape[0], apix)[:, None, None]
    ky = torch.fft.fftfreq(x.shape[1], apix)[None, :, None]
    kx = torch.fft.rfftfreq(x.shape[2], apix)[None, None, :]
    k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    w = torch.ones_like(kx).expand_as(k).clone()
    w[..., 1:] = 2.0                                        # (rfft: the other half)
    P = P * w
    tot = float(P[(k >= 1 / 600) & (k <= 1 / 25)].sum())
    shares = [float(P[(k >= 1 / lo) & (k < 1 / hi)].sum()) / tot for lo, hi in BANDS]
    spec = []
    for lo, hi in zip(SHELLS_A[:-1], SHELLS_A[1:]):
        m = (k >= 1 / lo) & (k < 1 / hi)
        spec.append(float(P[m].sum()) / tot / max(1, int(m.sum())) * 1e6)
    return [round(s, 5) for s in shares], [round(s, 6) for s in spec]


def picks_stats(v, pts_vox, apix, rng):
    """CNR (tomosim definition) and halves' FSC 200-80 Å at picks pts_vox (n, 3) x, y, z voxels."""
    import torch
    from celeris.tomo_pick import bandpass
    d = torch.as_tensor(np.asarray(v, np.float32))
    d = -torch.fft.irfftn(bandpass(torch.fft.rfftn(d), d.shape, (apix,) * 3, 600.0, 25.0), s=d.shape)
    d = ((d - d.median()) / (1.4826 * (d - d.median()).abs().median() + 1e-9)).numpy()
    R = int(np.ceil(0.9 * D_RIBO / apix))
    subs = []
    for x, y, z in np.round(pts_vox).astype(int):
        c = np.array([z, y, x])
        if (c - R < 0).any() or (c + R + 1 > np.array(d.shape)).any():
            continue
        subs.append(d[c[0] - R:c[0] + R + 1, c[1] - R:c[1] + R + 1, c[2] - R:c[2] + R + 1])
    if len(subs) < 4:
        return dict(n=len(subs))
    S = np.stack(subs)
    g = np.indices(S.shape[1:]) - R
    rr = np.sqrt((g ** 2).sum(0)) * apix
    inner, shell = rr <= 0.3 * D_RIBO, (rr >= 0.6 * D_RIBO) & (rr <= 0.9 * D_RIBO)
    cnr = (S[:, inner].mean(1) - S[:, shell].mean(1)) / (S[:, shell].std(1) + 1e-6)
    h = rng.permutation(len(S))
    a1, a2 = S[h[: len(S) // 2]].mean(0), S[h[len(S) // 2:]].mean(0)
    F1, F2 = np.fft.fftn(a1), np.fft.fftn(a2)
    kz, ky, kx = np.meshgrid(*[np.fft.fftfreq(n, apix) for n in S.shape[1:]], indexing="ij")
    k = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    band = (k >= 1 / 200) & (k <= 1 / 80)
    num = float((F1[band] * np.conj(F2[band])).real.sum())
    den = float(np.sqrt((np.abs(F1[band]) ** 2).sum()) * np.sqrt((np.abs(F2[band]) ** 2).sum()))
    return dict(n=len(S), cnr=round(float(np.median(cnr)), 3), half_fsc_200_80=round(num / den if den else 0.0, 4))


def parse_variant(name, slab_a):
    from celeris import tomo_reconstruct as tr
    parts = name.split("_")
    base, flags = parts[0], set(parts[1:])
    f = tr.TiltFilter(thickness_a=slab_a)
    for fl in list(flags):
        if fl.startswith("f") and fl[1:].isdigit():
            f.thickness_a = float(fl[1:])
            flags.discard(fl)
    if base == "ramp":
        f.weighting = "ramp"
    elif base == "none":
        f.weighting = "none"
    elif base.startswith("sirt"):
        f.weighting = "sirt_like"
        f.sirt_iterations = int(base[4:] or 10)
    else:
        raise SystemExit(f"variant {name}?")
    if "flip" in flags:
        f.ctf = "flip"
    return f, "nodose" not in flags


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--project", default="")
    ap.add_argument("--arms", default="deposited,auto")
    ap.add_argument("--variants", default="ramp,ramp_flip,ramp_f1000,ramp_f500,sirt5,sirt10,sirt20,none")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import tomo_align_bench as tab
    import tomo_align_eval as tae
    from celeris import gpu
    from celeris import tomo_reconstruct as tr
    from celeris.engine import Optics
    from celeris.project import Project
    from celeris.tomo_align import _mic_loader
    from tomo_external_eval import load, rebin
    dev = gpu.default()
    tae.DEV = dev
    info = tab._load(os.path.join(a.dir, "case.json"))
    runrec = tab._load(os.path.join(a.dir, "run.json"))
    sc = tab._load(os.path.join(a.dir, "score.json"))
    reg = sc["registration"]
    P = Project(a.project or os.path.join(a.dir, "project"))
    geos = {}
    for key, r in runrec.items():
        t, label = key.split(":", 1)
        if label in a.arms.split(",") and t in ("TomoAlign", "TomoImport") and str(r["status"]) == "finished":
            g = tab._geometry(P, P.job(r["id"]))
            if g is not None:
                geos[label] = g
    gr = geos["deposited"]
    src = gr["src"]
    n_all = len(src.tilts["ts"])
    images = {r: _mic_loader(src.file(P, 0, "micrograph", r)) for r in range(n_all)}
    v = float(reg["voxel_a"])
    shape = tuple(reg["shape"])
    z0, keep = reg["slab"]
    cen = np.array([shape[2] // 2, shape[1] // 2, shape[0] // 2])
    dep, dva = load(os.path.join(a.dir, "ref", "tomo.mrc"))
    dep = rebin(dep, dva, v)
    dep = np.clip(dep, *np.percentile(dep[::4, ::4, ::4], [0.1, 99.9]))
    dep = np.ascontiguousarray(dep[z0:z0 + keep])
    have = os.path.isfile(os.path.join(a.dir, "ref", "points_vox.txt"))     # (a case without annotated particles:
    if have:                                                                # spectra only)
        p0 = np.loadtxt(os.path.join(a.dir, "ref", "points_vox.txt"), ndmin=2)[:, :3]
        pv = p0 * dva / v
        pv[:, 2] -= z0
        pts = np.load(os.path.join(a.dir, "points_ref_frame.npy"))
        box = int(round(1.4 * info["points"]["diameter_a"] / v / 2)) * 2
    else:
        pv = pts = np.zeros((0, 3))
        box = 0
    picks = lambda vol, pk: (dict(**picks_stats(vol, pk, v, np.random.default_rng(0)),               # noqa: E731
                                  particles=tae.particles_refined3(vol, pk, v, box)) if have else {})
    res = tab._load(a.out, {}) or {}
    res.update(case=info["case"], voxel_a=v, shape=list(shape), bands_a=[list(b) for b in BANDS],
               shells_a=[round(float(x), 1) for x in SHELLS_A])
    if "deposited_tomogram" not in res:
        sh, spec = spectra(dep, v)
        res["deposited_tomogram"] = dict(band_shares=sh, spectrum=spec, **picks(dep, pv))
        tab._save(a.out, res)
        print("deposited tomogram", res["deposited_tomogram"]["band_shares"], res["deposited_tomogram"].get("cnr"),
              flush=True)
    ser = src.series[0]
    optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
    ctf_all = np.c_[src.column("defocus_u"), src.column("defocus_v"), src.column("defocus_angle")]
    expo_all = src.column("pre_exposure")
    grid = np.stack(np.meshgrid(*[np.linspace(-0.4, 0.4, 5) * n for n in (shape[2], shape[1], shape[0])],
                                indexing="ij"), -1).reshape(-1, 3) * v
    res.setdefault("arms", {})
    for name, g in geos.items():
        if name == "deposited":
            off, Xa = np.zeros(3), pts
        else:
            Ga = tab._map(grid, gr, g)
            aff = np.linalg.lstsq(np.c_[grid, np.ones(len(grid))], Ga, rcond=None)[0]
            off, Xa = aff[3], (tab._map(pts, gr, g) if len(pts) else pts)
        pick_vox = (Xa - off) / v + cen
        rows = g["rows"]
        for var in a.variants.split(","):
            if var in res["arms"].get(name, {}):
                continue
            filt, dose = parse_variant(var, shape[0] * v)
            dose = dose and bool(np.isfinite(expo_all[rows]).all() and np.ptp(expo_all[rows]) > 0)
            filt.dose_weight = dose
            t0 = time.time()
            vol = tr.reconstruct([images[r] for r in rows], g["apix_img"], g["A"], g["s"], shape, v, filt=filt,
                                 ctfs=ctf_all[rows] if filt.ctf != "none" else None, optics=optics, device=dev,
                                 warps=g["warps"], warp_shape=g["shape"] if g["warps"] is not None else None,
                                 offset_a=tuple(float(x) for x in off), hand=float(ser.get("hand", -1)),
                                 exposure=expo_all[rows] if dose else None)
            vol = tab._as_np(vol)
            sh, spec = spectra(vol, v)
            out = dict(band_shares=sh, spectrum=spec, **picks(vol, pick_vox), seconds=round(time.time() - t0, 1))
            res["arms"].setdefault(name, {})[var] = out
            tab._save(a.out, res)
            print(name, var, sh[0], out.get("cnr"), out.get("half_fsc_200_80"), (out.get("particles") or {}).get("half_cc_30_100"),
                  flush=True)
            del vol
            gpu.empty_cache()
    tab._save(a.out, res)


if __name__ == "__main__":
    main()
