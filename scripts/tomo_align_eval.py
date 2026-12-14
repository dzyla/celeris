# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series alignments compared on the same tilt images, scored by measures neither alignment optimises directly.

Alignments: a reference (IMOD .xf + .tlt/.rawtlt of the stack, or a RELION 5 AlignTiltSeries star) and TomoAlign runs
with any settings (`--modes name=key:value,...`; plain `projection` / `landmarks` / `auto` are shortcuts). Scores:
  shifts_vs_ref   per-tilt shift difference to the reference after the gauge (a 3D move of the volume), Å
  heldout_cc      each tilt against the reprojection of a tomogram made without it (20 Å images, 40-400 Å band)
  points          specimen points (the particles, else a grid in the slab) placed in each alignment's frame by
                  triangulating their image positions under the reference: how far the two alignments put the same
                  point apart in the tilts (Å; generalises the shift comparison to angle differences)
  deposited       (--rec) the deposited tomogram registered to the reference's reconstruction (flips x rotation
                  about y x translation, 27 Å, 60 Å low-pass): its NCC with each alignment's reconstruction, brought
                  into the reference's frame by the affine fit of the point mapping
  particles       (--csv, positions in the deposited tomogram's voxels) particles cut from each reconstruction at
                  their triangulated positions: the half-set reproducibility of their plain average (30-100 Å) and
                  its contrast against averages at random positions
  particles_refined  the same with each particle moved (whole voxels, <= 3) onto its half set's own average: the
                  positions come through the reference's frame, so the plain average favours the reference
(Tomograms from the even / odd tilts do not measure alignment: at 30-80 Å their central sections do not overlap.)

IMOD .xf (x_aligned = M (x - c) + d, pixels of the stack): RELION z_rot = angle of M^-1, shift = -M^-1 d x pixel size.
usage: python scripts/tomo_align_eval.py OUT.json --stack TS.st --tlt TS.rawtlt --xf TS.xf --apix 3.3702 --psi 84.7
       [--rec dep.rec --csv ribosomes.csv --binning 4] [--modes projection,landmarks] [--thickness 6000]
       python scripts/tomo_align_eval.py OUT.json --relion AlignTiltSeries/tilt_series.star --name TS_01 [...]
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celeris import gpu                                                    # noqa: E402
from celeris import tomo_align as ta                                       # noqa: E402
from celeris import tomo_reconstruct as tr                                 # noqa: E402
from celeris.tomo_io import tilt_matrices                                  # noqa: E402


def imod_alignment(xf_path, tilt_deg, apix):
    xf = np.loadtxt(xf_path).reshape(-1, 6)[: len(tilt_deg)]
    M = xf[:, :4].reshape(-1, 2, 2)
    Mi = np.linalg.inv(M)
    z_rot = np.degrees(np.arctan2(Mi[:, 1, 0], Mi[:, 0, 0]))
    s = -np.einsum("tij,tj->ti", Mi, xf[:, 4:]) * apix
    return dict(y_tilt=np.asarray(tilt_deg, float), z_rot=z_rot, shifts=s)


def load_stack(args):
    """Images (callables), pixel size, nominal tilts, nominal axis, reference alignment (or None)."""
    import mrcfile
    if args.relion:
        from celeris.tomo_io import read_relion_tilt_series
        ser, c = read_relion_tilt_series(args.relion, (args.name,))[0]
        paths = ser["files"]["micrograph"]
        with mrcfile.open(paths[0], header_only=True, permissive=True) as m:
            apix = float(m.voxel_size.x)
        loaders = [ta._mic_loader(p) for p in paths]
        ref = dict(y_tilt=np.asarray(c["y_tilt"], float), z_rot=np.asarray(c["z_rot"], float),
                   shifts=np.c_[c["x_shift_a"], c["y_shift_a"]], x_tilt=np.asarray(c["x_tilt"], float))
        return loaders, apix, np.asarray(c["tilt_deg"], float), float(ser["axis_deg"]), ref
    if args.project:                                  # tilts of a TomoMotionCtf job (our motion correction of the movies)
        from celeris.project import Project
        from celeris.tomo_io import TiltSeriesSet
        P = Project(args.project)
        src = TiltSeriesSet.load(P, P.latest("TomoMotionCtf", "finished").id)
        i = [s["name"] for s in src.series].index(args.name)
        ser = src.series[i]
        rows = src.rows(i)
        en = rows[np.asarray(src.tilts["enabled"])[rows]]
        loaders = [ta._mic_loader(src.file(P, i, "micrograph", r)) for r in en]
        tilt = src.tilts["tilt_deg"][en].astype(np.float64)
        psi0 = args.psi or float(ser.get("mdoc_axis_deg", ser["axis_deg"]))
        EXTRA.update(slopes=np.c_[src.column("slope_x")[en], src.column("slope_y")[en]] if "slope_x" in src.tilts else None,
                     hand=float(ser.get("hand", -1)), axis_motionctf=ser.get("axis_check"))
        ref = None
        if args.xf:                                   # IMOD's alignment of its stack, tilts matched by angle
            raw = np.loadtxt(args.tlt).ravel()
            imod = imod_alignment(args.xf, raw, args.apix)
            k = np.array([int(np.argmin(np.abs(raw - t))) for t in tilt])
            match = np.abs(raw[k] - tilt) < 1.0
            ref = {key: v[k] for key, v in imod.items()}
            if args.ref_map == "antitranspose":       # the stack = the movies' transpose turned 180 deg: (x, y) -> (-y, -x)
                ref = dict(y_tilt=ref["y_tilt"], z_rot=-90.0 - ref["z_rot"], shifts=-ref["shifts"][:, ::-1])
            EXTRA["match"] = np.flatnonzero(match)
        apix = float(ser.get("mic_apix") or ta.mic_apix(P, src, i))
        return loaders, apix, tilt, psi0, ref
    m = mrcfile.mmap(args.stack, permissive=True, mode="r")
    tilt = np.loadtxt(args.tlt).ravel()
    T = len(tilt)
    loaders = [(lambda t: (lambda: np.asarray(m.data[t], np.float32)))(t) for t in range(T)]
    ref = imod_alignment(args.xf, tilt, args.apix) if args.xf else None
    return loaders, args.apix, tilt, args.psi, ref


def geometry(al):
    T = len(al["y_tilt"])
    return tilt_matrices(al.get("x_tilt", np.zeros(T)), al["y_tilt"], al["z_rot"]), al["shifts"]


def recon(images, apix_img, A, s, apix, shape, rows=None, dev=None, al=None):
    rows = np.arange(len(A)) if rows is None else rows
    filt = tr.TiltFilter(thickness_a=shape[0] * apix)
    warps = (al or {}).get("warp")
    return tr.reconstruct([images[t] for t in rows], apix_img, A[rows], s[rows], shape, apix, filt=filt, device=dev,
                          warps=None if warps is None else [warps[t] for t in rows], warp_shape=(al or {}).get("warp_shape"))


def band_cc(a, b, apix, lo, hi, mask=None):
    def bp(v):
        v = torch.as_tensor(v, device=DEV).float()
        f = torch.fft.rfftn(v)
        k = torch.sqrt(torch.fft.fftfreq(v.shape[0], apix, device=DEV)[:, None, None] ** 2
                       + torch.fft.fftfreq(v.shape[1], apix, device=DEV)[None, :, None] ** 2
                       + torch.fft.rfftfreq(v.shape[2], apix, device=DEV)[None, None, :] ** 2)
        f *= ((k >= 1 / lo) & (k <= 1 / hi)).float()
        return torch.fft.irfftn(f, v.shape)
    x, y = bp(a), bp(b)
    if mask is not None:
        x, y = x * mask, y * mask
    return float((x * y).sum() / torch.sqrt((x * x).sum() * (y * y).sum()).clamp_min(1e-20))


def scores(name, al, images, apix_img, tilt, args, ref):
    out = {}
    A, s = geometry(al)
    T = len(A)
    if ref is not None:
        Ar, sr = geometry(ref)
        _, diff = ta.gauge_difference(Ar, s, sr)
        e = np.hypot(diff[:, 0], diff[:, 1])
        out["shifts_vs_ref"] = dict(rms_a=round(float(np.sqrt((e ** 2).mean())), 1), median_a=round(float(np.median(e)), 1),
                                    p90_a=round(float(np.percentile(e, 90)), 1), max_a=round(float(e.max()), 1),
                                    z_rot_diff_deg=round(float(np.median(al["z_rot"]) - np.median(ref["z_rot"])), 2))
    # held-out reprojection, 20 Å
    ims20 = [ta.prepare(images[t](), apix_img, 20.0, DEV) for t in range(T)]
    _, h = ta.projection_match(ims20, 20.0, A, s, tilt, args.thickness, 1, update=False)
    cc = h["cc"]
    out["heldout_cc"] = dict(mean=round(float(np.mean(cc)), 4), low_tilts_mean=round(float(np.mean(cc[np.abs(tilt) <= 20])), 4),
                             high_tilts_mean=round(float(np.mean(cc[np.abs(tilt) > 30])), 4) if (np.abs(tilt) > 30).any() else None,
                             min=round(float(cc.min()), 4))
    del ims20
    out["heldout_cc_per_tilt"] = [round(float(x), 3) for x in cc]
    if args.quality:                                  # the referee's measures (tomo_quality)
        from celeris import tomo_quality as tq
        q = tq.score_alignment(images, apix_img, A, s, tilt, al.get("warp"), al.get("warp_shape"),
                               thickness_a=args.quality_thickness or args.thickness, device=DEV, apix=args.quality_apix,
                               log=lambda m: print(m, flush=True))
        out["quality"] = tq.brief(q)
        out["quality_per_tilt"] = dict(holdout_offset_a=q["holdout"].get("per_tilt_offset_a"),
                                       holdout_cc=q["holdout"].get("per_tilt_cc"),
                                       axial_offset_a=q["axial"].get("per_tilt_offset_a"))
    return out


def perturbed(spec, ref, alignments):
    """Alignments made from the reference to rank: 'drift10' (a smooth non-gauge pattern of 10 Å rms over the tilts),
    'jitter5' (independent 5 Å per tilt), 'mix:NAME:0.5' (half way from the reference to alignment NAME)."""
    A, s = geometry(ref)
    T = len(s)
    th = np.asarray(ref["y_tilt"], float) / 60.0
    out = {}
    for item in [x for x in spec.split(",") if x]:
        if item.startswith("drift"):
            pat = np.c_[th ** 2 - np.mean(th ** 2), th ** 3 - th * np.mean(th ** 4) / max(np.mean(th ** 2), 1e-9)]
            _, pat = ta.gauge_difference(A, s + pat, s)                  # what of it is not a move of the volume
            pat *= float(item[5:]) / np.sqrt((pat ** 2).sum(1).mean())
            sh = s + pat
        elif item.startswith("jitter"):
            sh = s + np.random.default_rng(7).normal(0, float(item[6:]) / np.sqrt(2), (T, 2))
        elif item.startswith("mix:"):
            _, name, f = item.split(":")
            if name not in alignments:
                continue
            _, diff = ta.gauge_difference(A, alignments[name]["shifts"], s)
            sh = s + float(f) * diff
            item = f"mix_{name}_{f}"
        else:
            continue
        out[item] = dict(y_tilt=ref["y_tilt"], z_rot=ref["z_rot"], shifts=sh, **({"x_tilt": ref["x_tilt"]} if "x_tilt" in ref else {}))
    return out


# ------------------------------------------------------------------------------------------------ deposited tomogram
def read_vol(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        v = np.asarray(m.data, np.float32)
    v = np.clip(v, *np.percentile(v[::4, ::4, ::4], [0.1, 99.9]))
    return v


def downsample(v, f):
    t = torch.as_tensor(v, device=DEV).float()[None, None]
    return Fn.avg_pool3d(t, f)[0, 0] if f > 1 else t[0, 0]


def lowpass(v, apix, res):
    f = torch.fft.rfftn(v - v.mean())
    k2 = (torch.fft.fftfreq(v.shape[0], apix, device=DEV)[:, None, None] ** 2
          + torch.fft.fftfreq(v.shape[1], apix, device=DEV)[None, :, None] ** 2
          + torch.fft.rfftfreq(v.shape[2], apix, device=DEV)[None, None, :] ** 2)
    f *= torch.exp(-k2 * (res / 2.0) ** 2 * 2) * (1 - torch.exp(-k2 * 600.0 ** 2 * 2))
    out = torch.fft.irfftn(f, v.shape)
    return (out - out.mean()) / out.std()


def resample(dep, F, a_deg, shape, apix):
    """dep (z, y, x) at apix sampled on a grid of `shape` at q = F R_y(a) p (centred Å): V(p) = D(F R p)."""
    R = F @ np.array([[math.cos(math.radians(a_deg)), 0, math.sin(math.radians(a_deg))], [0, 1, 0],
                      [-math.sin(math.radians(a_deg)), 0, math.cos(math.radians(a_deg))]])
    nz, ny, nx = shape
    dz, dy, dx = dep.shape
    zs = (torch.arange(nz, device=DEV) - nz // 2).float()
    ys = (torch.arange(ny, device=DEV) - ny // 2).float()
    xs = (torch.arange(nx, device=DEV) - nx // 2).float()
    Z, Y, X = torch.meshgrid(zs, ys, xs, indexing="ij")
    Rt = torch.as_tensor(R, device=DEV, dtype=torch.float32)
    q = torch.stack([X, Y, Z], -1) @ Rt.T                       # (x, y, z) voxels
    g = torch.stack([(q[..., 0] + dx // 2) / ((dx - 1) / 2) - 1, (q[..., 1] + dy // 2) / ((dy - 1) / 2) - 1,
                     (q[..., 2] + dz // 2) / ((dz - 1) / 2) - 1], -1)
    return Fn.grid_sample(dep[None, None], g[None], align_corners=True, padding_mode="zeros")[0, 0], R


def xcorr(a, b, lim):
    """Best normalised cross-correlation of a with b moved by tau (|tau| <= lim voxels): value, tau (z, y, x)."""
    fa, fb = torch.fft.rfftn(a), torch.fft.rfftn(b)
    c = torch.fft.irfftn(fa.conj() * fb, a.shape)
    c = torch.fft.fftshift(c)
    cz, cy, cx = (n // 2 for n in a.shape)
    part = c[cz - lim[0]:cz + lim[0] + 1, cy - lim[1]:cy + lim[1] + 1, cx - lim[2]:cx + lim[2] + 1]
    i = int(part.argmax())
    pz, py, px = np.unravel_index(i, part.shape)
    v = float(part.reshape(-1)[i]) / math.sqrt(float((a * a).sum() * (b * b).sum()))
    return v, np.array([pz - lim[0], py - lim[1], px - lim[2]])


def register(ours, dep, apix, angles):
    """Search flips x rotation about y: the transform taking the deposited tomogram onto ours."""
    best = None
    lim = (min(ours.shape[0] // 2 - 2, 40), 30, 30)
    for fz in (1, -1):
        for fx in (1, -1):
            for fy in (1, -1):
                F = np.diag([fx, fy, fz]).astype(float)
                for a in angles:
                    v, R = resample(dep, F, a, ours.shape, apix)
                    v = lowpass(v, apix, 60.0)
                    c, tau = xcorr(ours, v, lim)
                    if best is None or c > best["ncc"]:
                        best = dict(ncc=c, F=F, angle=a, tau=tau, R=R)
    return best


def particles_score(vol, pts, apix, box, rng):
    """Half-set reproducibility (30-100 Å band, in a sphere) and contrast of plain averages of subvolumes at pts
    (n, 3) voxels (x, y, z) of vol; contrast against averages at random positions inside the same z range."""
    v = torch.as_tensor(vol, device=DEV).float()
    v = (v - v.mean()) / v.std()
    nz, ny, nx = v.shape
    h = box // 2
    ok = [(p[0] >= h and p[1] >= h and p[2] >= h and p[0] < nx - h and p[1] < ny - h and p[2] < nz - h) for p in pts]
    P = np.round(pts[np.array(ok, bool)]).astype(int)

    def avg(Q):
        return torch.stack([v[q[2] - h:q[2] + h, q[1] - h:q[1] + h, q[0] - h:q[0] + h] for q in Q]).mean(0)
    if len(P) < 20:
        return dict(n=int(len(P)))
    idx = rng.permutation(len(P))
    a, b = avg(P[idx[::2]]), avg(P[idx[1::2]])
    r = torch.arange(box, device=DEV).float() - h
    sph = ((r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2) <= (0.4 * box) ** 2).float()
    rep = band_cc(a, b, apix, 100.0, 30.0, sph)
    full = (a + b) / 2
    con = float(((full * sph) ** 2).sum().sqrt())
    zlo, zhi = P[:, 2].min(), P[:, 2].max()
    rnd = []
    for _ in range(4):
        Q = np.c_[rng.integers(h, nx - h, len(P)), rng.integers(h, ny - h, len(P)), rng.integers(zlo, zhi + 1, len(P))]
        rnd.append(float(((avg(Q) * sph) ** 2).sum().sqrt()))
    return dict(n=int(len(P)), half_cc_30_100=round(rep, 4), contrast_vs_random=round(con / float(np.mean(rnd)), 3))


def particles_refined(vol, pts, apix, box, rng, n_iter=4, max_shift=3, band_a=(100.0, 30.0)):
    """particles_score without the reference's positions deciding: each particle's subvolume moved (whole voxels,
    within max_shift) onto its own half set's average, the halves aligned independently from the common plain average
    low-passed to 60 Å, then the halves' reproducibility (30-100 Å, in a sphere). The particle positions come from the
    reference alignment's frame, and an alignment the reference disagrees with gets them up to that disagreement off:
    the plain average then favours the reference."""
    v = torch.as_tensor(vol, device=DEV).float()
    v = (v - v.mean()) / v.std()
    nz, ny, nx = v.shape
    h = box // 2 + max_shift
    ok = [(p[0] >= h and p[1] >= h and p[2] >= h and p[0] < nx - h and p[1] < ny - h and p[2] < nz - h) for p in pts]
    P = np.round(pts[np.array(ok, bool)]).astype(int)
    if len(P) < 20:
        return dict(n=int(len(P)))
    big = torch.stack([v[q[2] - h:q[2] + h, q[1] - h:q[1] + h, q[0] - h:q[0] + h] for q in P])      # (n, B, B, B)
    B = big.shape[-1]
    k = torch.sqrt(torch.fft.fftfreq(B, apix, device=DEV)[:, None, None] ** 2
                   + torch.fft.fftfreq(B, apix, device=DEV)[None, :, None] ** 2
                   + torch.fft.rfftfreq(B, apix, device=DEV)[None, None, :] ** 2)
    band = ((k >= 1 / band_a[0]) & (k <= 1 / band_a[1])).float()
    r = torch.arange(B, device=DEV).float() - B // 2
    sph = ((r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2) <= (0.4 * box) ** 2).float()
    shifts = np.zeros((len(P), 3), int)
    idx = rng.permutation(len(P))
    halves = [idx[::2], idx[1::2]]

    def moved(i):
        return torch.roll(big[i], tuple(int(-x) for x in shifts[i]), (0, 1, 2))

    def avg(ii):
        return torch.stack([moved(i) for i in ii]).mean(0)
    start = avg(idx)
    f = torch.fft.rfftn(start)
    start = torch.fft.irfftn(f * torch.exp(-(k * 60.0) ** 2), start.shape)
    refs = [start, start]
    lim = max_shift
    for it in range(n_iter):
        for hh, ii in enumerate(halves):
            fr = torch.fft.rfftn(refs[hh] * sph) * band
            for i in ii:
                x = moved(i) * sph
                c = torch.fft.fftshift(torch.fft.irfftn(torch.fft.rfftn(x) * fr.conj(), x.shape))
                cz = B // 2
                part = c[cz - lim:cz + lim + 1, cz - lim:cz + lim + 1, cz - lim:cz + lim + 1]
                j = int(part.argmax())
                shifts[i] += np.array(np.unravel_index(j, part.shape)) - lim
                shifts[i] = np.clip(shifts[i], -max_shift, max_shift)
        refs = [avg(ii) for ii in halves]
    a, b = (x[B // 2 - box // 2:B // 2 + box // 2, B // 2 - box // 2:B // 2 + box // 2,
              B // 2 - box // 2:B // 2 + box // 2] for x in refs)
    rr = torch.arange(box, device=DEV).float() - box // 2
    sph2 = ((rr[:, None, None] ** 2 + rr[None, :, None] ** 2 + rr[None, None, :] ** 2) <= (0.4 * box) ** 2).float()
    mv = np.linalg.norm(shifts, axis=1)
    return dict(n=int(len(P)), half_cc_30_100=round(band_cc(a, b, apix, band_a[0], band_a[1], sph2), 4),
                moved_vox_median=round(float(np.median(mv)), 2), at_limit=round(float(np.mean(
                    (np.abs(shifts) == max_shift).any(1))), 3))


def particles_refined3(vol, pts, apix, box, band_a=(100.0, 30.0), max_shift=3, seeds=(1, 2, 3)):
    """particles_refined over several random half-set splits: the mean, its spread (sd) and the first split's details."""
    rs = [particles_refined(vol, pts, apix, box, np.random.default_rng(k), max_shift=max_shift, band_a=band_a) for k in seeds]
    v = [r.get("half_cc_30_100") for r in rs if r.get("half_cc_30_100") is not None]
    out = dict(rs[0])
    if v:
        out.update(half_cc_30_100=round(float(np.mean(v)), 4), half_cc_sd=round(float(np.std(v)), 4), splits=len(v))
    return out


def map_points(X, ref, alt):
    """Points X (n, 3) Å of the reference's frame seen in every tilt under the reference, placed in alt's frame by
    least squares: X_alt (n, 3) and the rms image distance (n,) Å left (how far apart the alignments put them)."""
    Ar, sr = geometry(ref)
    Aa, sa = geometry(alt)
    u = np.einsum("tij,nj->nti", Ar[:, :2], X) + sr[None]                     # (n, T, 2)
    J = Aa[:, :2]                                                            # (T, 2, 3)
    H = np.einsum("tai,taj->ij", J, J)
    g = np.einsum("tai,nta->ni", J, u - sa[None])
    Xa = np.linalg.solve(H, g.T).T
    r = np.einsum("tij,nj->nti", J, Xa) + sa[None] - u
    return Xa, np.sqrt((r ** 2).sum(-1).mean(-1)), np.sqrt((r ** 2).sum(-1).mean(0))


def deposited(args, images, apix_img, tilt, alignments, res):
    """Reconstructions at the deposited voxel size; the deposited tomogram registered on the reference's; every
    alignment's tomogram brought into the reference's frame through the point mapping."""
    apix = args.apix * args.binning
    dep_full = read_vol(args.rec)
    dz, dy, dx = dep_full.shape
    shape = (dz, dy, dx)
    cen = np.array([dx // 2, dy // 2, dz // 2])
    f = 2
    dep = downsample(dep_full, f)
    pts = np.loadtxt(args.csv, delimiter=",", ndmin=2)[:, :3] if args.csv else None
    rng = np.random.default_rng(0)
    out = {}
    if pts is not None:
        out["deposited_particles"] = particles_score(dep_full, pts, apix, args.box, rng)
    ref = alignments["reference"]
    vol = recon(images, apix_img, *geometry(ref), apix, shape, None, DEV, ref)
    o_ref = lowpass(downsample(vol, f), apix * f, 60.0)
    dl = lowpass(dep, apix * f, 60.0)
    reg = register(o_ref, dl, apix * f, np.arange(-20, 21, 2.0))
    fine = register(o_ref, dl, apix * f, reg["angle"] + np.arange(-1.5, 1.6, 0.5))
    reg = fine if fine["ncc"] > reg["ncc"] else reg
    out["registration"] = dict(ncc=round(reg["ncc"], 4), flips=np.diag(reg["F"]).tolist(), angle_y=reg["angle"],
                               tau_vox=(reg["tau"] * f).tolist())
    v, _ = resample(dl, reg["F"], reg["angle"], o_ref.shape, apix * f)
    v = torch.roll(v, tuple(int(-x) for x in reg["tau"]), (0, 1, 2))       # the deposited one in the reference's frame
    # specimen points in the reference's frame (Å, centred): the particles, else a grid in the slab
    if pts is not None:
        P = (np.einsum("ij,nj->ni", np.linalg.inv(reg["R"]), pts - cen) - (reg["tau"] * f)[::-1]) * apix
    else:
        g = np.stack(np.meshgrid(np.linspace(-0.35, 0.35, 8) * dx, np.linspace(-0.35, 0.35, 8) * dy, [0.0]), -1)
        P = g.reshape(-1, 3) * apix
    grid = np.stack(np.meshgrid(*[np.linspace(-0.4, 0.4, 5) * n for n in (dx, dy, dz)], indexing="ij"), -1).reshape(-1, 3) * apix
    for name in ["reference"] + [k for k in alignments if k != "reference"]:
        t0 = time.time()
        al = alignments[name]
        if name != "reference":
            vol = recon(images, apix_img, *geometry(al), apix, shape, None, DEV, al)
        Xa, dist, per_tilt = map_points(P, ref, al)
        # affine reference -> alt frame from a grid, the alt tomogram resampled onto the reference's (27 Å) grid
        Ga, _, _ = map_points(grid, ref, al)
        aff = np.linalg.lstsq(np.c_[grid, np.ones(len(grid))], Ga, rcond=None)[0]       # (4, 3)
        oa = lowpass(downsample(vol, f), apix * f, 60.0)
        nz, ny, nx = oa.shape
        zs, ys, xs = [(torch.arange(n, device=DEV) - n // 2).float() * apix * f for n in (nz, ny, nx)]
        Z, Y, X = torch.meshgrid(zs, ys, xs, indexing="ij")
        q = torch.stack([X, Y, Z, torch.ones_like(X)], -1) @ torch.as_tensor(aff, device=DEV, dtype=torch.float32)
        gq = torch.stack([(q[..., 0] / (apix * f) + nx // 2) / ((nx - 1) / 2) - 1, (q[..., 1] / (apix * f) + ny // 2) / ((ny - 1) / 2) - 1,
                          (q[..., 2] / (apix * f) + nz // 2) / ((nz - 1) / 2) - 1], -1)
        oa = Fn.grid_sample(oa[None, None], gq[None], align_corners=True, padding_mode="zeros")[0, 0]
        del q, gq, Z, Y, X
        ncc = lambda a, b: float((a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum()))
        r = dict(ncc_with_deposited=round(ncc(oa, v), 4), ncc_with_reference=round(ncc(oa, o_ref), 4),
                 points_vs_reference=dict(median_a=round(float(np.median(dist)), 1), p90_a=round(float(np.percentile(dist, 90)), 1),
                                          max_a=round(float(dist.max()), 1)),
                 points_per_tilt_a=[round(float(x), 1) for x in per_tilt], seconds=round(time.time() - t0, 1))
        if pts is not None:
            r["particles"] = particles_score(vol, Xa / apix + cen, apix, args.box, rng)
            r["particles_refined"] = particles_refined3(vol, Xa / apix + cen, apix, args.box, max_shift=args.refine_shift)
        res.setdefault(name, {}).update(r)
        print(name, json.dumps({k: v_ for k, v_ in r.items() if k != "points_per_tilt_a"}), flush=True)
        del vol, oa
    return out


def relion_particles(args, images, apix_img, tilt, alignments):
    """--particles-star (RELION mode): the star's particles of this series (centred coordinates less the subtomogram-
    rotated origins: positions in the reference alignment's frame), placed in every alignment's frame by map_points,
    cut from its tomogram (--particle-apix voxels) and scored by particles_refined in --particle-band."""
    from celeris.star import read_star
    from celeris.tomo_pick import matrices
    d = read_star(args.particles_star)
    p = d.get("particles", next(iter(d.values())))
    p = p[p["rlnTomoName"].astype(str) == args.name]
    g = lambda c: p[c].to_numpy(np.float64) if c in p else np.zeros(len(p))
    X = np.c_[g("rlnCenteredCoordinateXAngst"), g("rlnCenteredCoordinateYAngst"), g("rlnCenteredCoordinateZAngst")]
    sub = np.c_[g("rlnTomoSubtomogramRot"), g("rlnTomoSubtomogramTilt"), g("rlnTomoSubtomogramPsi")]
    X = X - np.einsum("nij,nj->ni", matrices(sub), np.c_[g("rlnOriginXAngst"), g("rlnOriginYAngst"), g("rlnOriginZAngst")])
    rng = np.random.default_rng(0)
    if len(X) > args.max_particles:
        X = X[rng.choice(len(X), args.max_particles, replace=False)]
    apix = args.particle_apix
    h, w = images[0]().shape
    shape = (int(args.thickness / apix / 2) * 2, int(h * apix_img / apix / 2) * 2, int(w * apix_img / apix / 2) * 2)
    cen = np.array([shape[2] // 2, shape[1] // 2, shape[0] // 2])
    ref = alignments["reference"]
    out = {}
    lo, hi = (float(x) for x in args.particle_band.split(","))
    for name, al in alignments.items():
        t0 = time.time()
        Xa, dist, _ = map_points(X, ref, al)
        vol = recon(images, apix_img, *geometry(al), apix, shape, None, DEV, al)
        r = particles_refined3(vol, Xa / apix + cen, apix, args.box, band_a=(lo, hi))
        r.update(points_vs_reference_median_a=round(float(np.median(dist)), 1), seconds=round(time.time() - t0, 1))
        out[name] = r
        print(name, "particles", json.dumps(r), flush=True)
        del vol
    return out


def parse_modes(text):
    """'projection,landmarks,lm2=patch_method:landmarks;patch_a:800' -> {name: settings overrides}."""
    out = {}
    for item in [x for x in text.split(",") if x]:
        name, _, rest = item.partition("=")
        kv = {}
        if not rest:
            kv = dict(projection=dict(fiducial_nm=0.0, patch_method="projection"),
                      landmarks=dict(fiducial_nm=0.0, patch_method="landmarks")).get(name, {})
        for p in [x for x in rest.split(";") if x]:
            k, v = p.split(":")
            if k.startswith("ta."):                   # a module constant of tomo_align, set for this mode only
                kv[k] = float(v)
                continue
            kv[k] = type(getattr(ta.TomoAlignSettings(), k))(v) if not isinstance(getattr(ta.TomoAlignSettings(), k), bool) \
                else v.lower() in ("1", "true", "yes")
        out[name] = kv
    return out


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--stack")
    ap.add_argument("--tlt")
    ap.add_argument("--xf")
    ap.add_argument("--apix", type=float, default=0.0)
    ap.add_argument("--psi", type=float, default=0.0)
    ap.add_argument("--relion")
    ap.add_argument("--name")
    ap.add_argument("--rec")
    ap.add_argument("--csv")
    ap.add_argument("--binning", type=float, default=4.0)
    ap.add_argument("--box", type=int, default=32)
    ap.add_argument("--modes", default="projection")
    ap.add_argument("--thickness", type=float, default=6000.0)
    ap.add_argument("--align-apix", type=float, default=8.0)
    ap.add_argument("--skip-deposited", action="store_true")
    ap.add_argument("--refine-shift", type=int, default=3, help="particles_refined: largest move (voxels)")
    ap.add_argument("--particles-star", default="", help="RELION mode: particles.star of refined positions to average")
    ap.add_argument("--particle-apix", type=float, default=6.75)
    ap.add_argument("--particle-band", default="60,15", help="low,high resolution (Å) of the half-set agreement")
    ap.add_argument("--max-particles", type=int, default=3000)
    ap.add_argument("--project", help="tilt images of the project's TomoMotionCtf job (series --name)")
    ap.add_argument("--ref-map", default="none", help="none | antitranspose: how the --xf stack's frame maps on the movies'")
    ap.add_argument("--quality", action="store_true", help="also the tomo_quality measures of every alignment")
    ap.add_argument("--quality-apix", type=float, default=10.0)
    ap.add_argument("--quality-thickness", type=float, default=0.0, help="slab for the quality measures (0: --thickness)")
    ap.add_argument("--perturb", default="", help="alignments made from the reference: drift10,jitter5,mix:contours:0.5")
    ap.add_argument("--load", default="", help="alignments from earlier runs: name=path.npz,...")
    args = ap.parse_args()
    DEV = gpu.default()
    images, apix_img, tilt, psi0, ref = load_stack(args)
    res = dict(input=dict(tilts=len(tilt), apix=apix_img, psi_nominal=psi0, tilt_range=[float(tilt.min()), float(tilt.max())],
                          axis_motionctf=EXTRA.get("axis_motionctf"),
                          beads=ta.bead_evidence(images[int(np.argmin(np.abs(tilt)))], apix_img, 10.0, 8.0, DEV)))
    print("input", json.dumps(res["input"], default=str), flush=True)
    alignments = {}
    if ref is not None:
        alignments["reference"] = ref
    for name, kv in parse_modes(args.modes).items():
        consts = {k[3:]: v for k, v in kv.items() if k.startswith("ta.")}
        saved = {k: getattr(ta, k) for k in consts}
        s = replace(ta.TomoAlignSettings(apix=args.align_apix), **{k: v for k, v in kv.items() if not k.startswith("ta.")})
        t0 = time.time()
        try:
            for k, v in consts.items():
                setattr(ta, k, type(saved[k])(v))
            r = ta.align_tilt_series(images, apix_img, tilt, psi0, s, DEV, log=lambda m: print(m, flush=True),
                                     slopes=EXTRA.get("slopes"), hand=EXTRA.get("hand", -1.0))
        except ValueError as e:
            res[name] = dict(error=str(e))
            print(name, "failed:", e, flush=True)
            continue
        finally:
            for k, v in saved.items():
                setattr(ta, k, v)
        alignments[name] = dict(y_tilt=r.y_tilt, z_rot=r.z_rot, shifts=r.shifts)
        if r.warp is not None:
            alignments[name].update(warp=r.warp, warp_shape=r.warp_shape)
        res[name] = dict(seconds=round(time.time() - t0, 1), psi=round(float(r.psi), 2),
                         landmarks=r.info.get("landmarks"), info={k: v for k, v in r.info.items()
                                                                  if k in ("psi_from", "method", "geometry", "quality", "axis", "halves", "warp")})
        np.savez(args.out.replace(".json", f"_{name}.npz"), **{k: v for k, v in alignments[name].items()
                                                                 if k in ("y_tilt", "z_rot", "shifts")})
    for item in [x for x in args.load.split(",") if x]:
        name, path = item.split("=")
        z = np.load(path)
        alignments[name] = {k: np.asarray(z[k]) for k in ("y_tilt", "z_rot", "shifts")}
        res[name] = dict(loaded=path)
    if args.perturb and "reference" in alignments:
        for name, al in perturbed(args.perturb, alignments["reference"], alignments).items():
            alignments[name] = al
            res[name] = dict(perturbed=name)
    if "match" in EXTRA:                              # every tilt held out, then the tilts the reference has
        for name, al in alignments.items():
            if name == "reference":
                continue
            ims20 = [ta.prepare(images[t](), apix_img, 20.0, DEV) for t in range(len(tilt))]
            _, h = ta.projection_match(ims20, 20.0, *geometry(al), tilt, args.thickness, 1, update=False)
            res[name]["heldout_cc_all_tilts"] = dict(mean=round(float(np.mean(h["cc"])), 4),
                                                     per_tilt=[round(float(x), 3) for x in h["cc"]])
            del ims20
        k = EXTRA["match"]
        res["input"]["tilts_scored"] = int(len(k))
        images, tilt = [images[t] for t in k], tilt[k]
        alignments = {n: {key: (np.asarray(v)[k] if key in ("y_tilt", "z_rot", "shifts", "x_tilt") else
                                ([v[j] for j in k] if key == "warp" else v)) for key, v in al.items()}
                      for n, al in alignments.items()}
    for name, al in alignments.items():
        res.setdefault(name, {}).update(scores(name, al, images, apix_img, tilt, args, alignments.get("reference")))
        print(name, json.dumps(res[name], default=str), flush=True)
        json.dump(res, open(args.out, "w"), indent=1, default=str)
    if args.rec and not args.skip_deposited:
        res.update(deposited(args, images, apix_img, tilt, alignments, res))
    if args.particles_star and args.relion and "reference" in alignments:
        for name, r in relion_particles(args, images, apix_img, tilt, alignments).items():
            res.setdefault(name, {})["particles_refined"] = r
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


DEV = None
EXTRA = {}
if __name__ == "__main__":
    main()
