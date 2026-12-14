# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram half sets: do particles of different halves share pixels of the same tilt images, and does that make the
half maps' noise correlated?

    python scripts/tomo_split_overlap.py overlap ROOT --job J [--diameter 230] [--case ID] --out PART.json
    python scripts/tomo_split_overlap.py randomise SRC_DIR DST_DIR --beyond 8 --seed 0
    python scripts/tomo_split_overlap.py extract ROOT --like J [--label L] --gpus 1
    python scripts/tomo_split_overlap.py fsc ROOT --job J --like-recon J2 --splits OVERLAP_splits.npz --cut 8 \
           [--mask MASK] [--splits-list used,median_x,series,components,random:10,components:10] --out PART.json
    python scripts/tomo_split_overlap.py refine ROOT --stacks J --like J2 [--split components --splits NPZ] [--mask M]
    python scripts/tomo_split_overlap.py fscmaps ROOT --job J [--mask M] --cuts 8 7 --out PART.json
    python scripts/tomo_split_overlap.py collect PART.json ... --out RECORD.json

overlap: the particles of a TomoExtract job (or a 3D job: its poses' halves) as TomoSet.load keeps them (duplicates
removed by the job's rule), each split below, and for every tilt image the projected footprints of its particles
(x_px, y_px of the ptilts table: the positions the stacks were cut at). Footprints: the stored crop circle (diameter
crop x bin tilt pixels; circle_crop) and the square cut before the CTF multiplication (box x bin), whose pixels reach
the crop through the CTF. Reported per split and footprint: particle pairs of different halves whose footprints
intersect in at least one tilt image both are seen in (and the particles with such a partner), the mean number of
shared tilts per pair, and the fraction of all particle-image pixels (crop circle; raster at 2 px) that lie inside a
footprint of the other half in that tilt image.
Splits: "used" = the halves the job has (TomoSet.half); "median_x" = tomo_extract._subsets' fallback (x below the series'
median: half 1); "series" = whole tilt series per half (largest first to the smaller half); "components" = connected
components of the overlap graph (an edge = box squares intersect in a shared tilt image), largest first to the smaller
half - no pixel of a tilt image is in footprints of both halves.

randomise: every tilt image (*.mrc below SRC_DIR) -> DST_DIR (same relative names, dtype, header) with the phases of
its spectrum past --beyond A replaced by those of white noise (Chen et al. 2013 noise substitution at the image level:
pixels shared by overlapping footprints stay shared; amplitudes kept).

extract: a TomoExtract in a project copy (whose data/ points at the randomised tilt images) with --like's inputs and
settings, run inline.

fsc: the job's particles (TomoSet.load, images), halves reconstructed at their fixed poses (tomo_refine.backproject +
the solve of reconstruct_halves, symmetry and max_res_a of --like-recon, a TomoReconstructParticle) for each split;
FSC unmasked, in the sphere of that job (diameter or 0.8 x box) and in --like-recon's solvent mask (plain masked FSC, no
correction); band statistics past --cut (shells finer than the cut, and past cut + 3 shells). Replicates:
random:N = N random per-particle splits, components:N = N shuffles of the components, each to the smaller half.

refine: a TomoRefine3D with --like's settings and reference on --stacks, inline; --split other than used replaces the
extraction's subset column in this process (TomoParticles.load patched), so the job's own half-set code runs on it.
fscmaps: a 3D job's reported curve and its unfiltered half maps' FSC up to its insertion limit.
collect: the parts in one record, with per-band tables (`band_table`) and replicate summaries; tilt-series names are
replaced by s1, s2, ...
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402

SPLITS = ("used", "median_x", "series", "components")
RASTER = 2            # px of the raster for pixel fractions


# ---------------------------------------------------------------------------------------------------- geometry
def particle_set(root, job, diameter_a=0.0):
    """(project, S without images, its TomoParticles): the particles a 3D job on `job` keeps (duplicate rule of
    TomoSet.load at diameter_a, as the job would pass it)"""
    from celeris.project import Project
    from celeris.tomo_refine import TomoSet
    P = Project(root)
    S = TomoSet.load(P, job, dev="cpu", images=False, log=lambda *_: None, diameter_a=diameter_a)
    tp = S.tp
    return P, S, tp


def image_table(S, tp):
    """Per particle-image: particle (0..S.n-1), series, tilt row, x, y (tilt px)."""
    rows = [tp.frames(int(i)) for i in S.index]
    pid = np.repeat(np.arange(S.n), [len(r) for r in rows])
    rows = np.concatenate(rows)
    T = tp.tilts
    return dict(pid=pid, ts=np.asarray(T["ts"])[rows].astype(np.int64), row=np.asarray(T["row"])[rows].astype(np.int64),
                x=np.asarray(T["x_px"], np.float64)[rows], y=np.asarray(T["y_px"], np.float64)[rows])


def groups(img):
    key = img["ts"] * 10000 + img["row"]
    order = np.argsort(key, kind="stable")
    k = key[order]
    cut = np.flatnonzero(np.diff(k)) + 1
    return np.split(order, cut)


def pairs_by_tilt(img, r, p):
    """Unique particle pairs (i < j) whose footprints intersect in some tilt image both are seen in, with the number
    of such tilt images: circles of diameter r (p=2: centre distance < r) or squares of side r (p=inf)."""
    from scipy.spatial import cKDTree
    keys = []
    for g in groups(img):
        if len(g) < 2:
            continue
        xy = np.c_[img["x"][g], img["y"][g]]
        pr = cKDTree(xy).query_pairs(r * (1 - 1e-9), p=p, output_type="ndarray")
        if not len(pr):
            continue
        a, b = img["pid"][g[pr[:, 0]]], img["pid"][g[pr[:, 1]]]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keys.append(lo.astype(np.int64) * (1 << 32) + hi)
    if not keys:
        return np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
    u, c = np.unique(np.concatenate(keys), return_counts=True)
    return np.c_[u >> 32, u & ((1 << 32) - 1)], c


def components(n, pr):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(pr):
        return np.arange(n)
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def balance(labels):
    """Half 0 / 1 per particle: groups (labels) largest first to the half with fewer particles so far."""
    g, cnt = np.unique(labels, return_counts=True)
    out = np.zeros(len(labels), np.int64)
    size = [0, 0]
    for k in np.lexsort((g, -cnt)):
        h = int(size[1] < size[0])
        out[labels == g[k]] = h
        size[h] += int(cnt[k])
    return out


def make_splits(S, tp, box_pairs):
    P = tp.particles
    x = np.asarray(P["x_a"], np.float64)[S.index]
    med = np.zeros(S.n, np.int64)
    for t in np.unique(S.ts):
        k = S.ts == t
        med[k] = (x[k] >= np.median(x[k])).astype(np.int64)      # _subsets: x < median -> subset 1 (half 0)
    comp = components(S.n, box_pairs)
    return dict(used=S.half.numpy().astype(np.int64), median_x=med, series=balance(np.asarray(S.ts)),
                components=balance(comp)), comp


def pixel_share(img, half, d_px, step=RASTER):
    """Fraction of the particle-image pixels (crop circle, diameter d_px) inside a circle of the other half in that
    tilt image; and per half-pair of tilt images the share of the union covered by both."""
    rad = d_px / 2 / step
    m = int(np.ceil(rad))
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    disc = (xx ** 2 + yy ** 2) <= rad ** 2
    shared = total = 0.0
    both = union = 0.0
    for g in groups(img):
        xs = np.round(img["x"][g] / step).astype(np.int64)
        ys = np.round(img["y"][g] / step).astype(np.int64)
        h = half[img["pid"][g]]
        x0, y0 = xs.min() - m, ys.min() - m
        W, H = xs.max() - x0 + m + 1, ys.max() - y0 + m + 1
        cov = np.zeros((2, H, W), np.int32)
        for xi, yi, hi in zip(xs - x0, ys - y0, h):
            cov[hi, yi - m:yi + m + 1, xi - m:xi + m + 1] += disc
        for xi, yi, hi in zip(xs - x0, ys - y0, h):
            o = cov[1 - hi, yi - m:yi + m + 1, xi - m:xi + m + 1]
            shared += float(((o > 0) & disc).sum())
            total += float(disc.sum())
        a, b = cov[0] > 0, cov[1] > 0
        both += float((a & b).sum())
        union += float((a | b).sum())
    return dict(pixels_shared_with_other_half=round(shared / max(total, 1), 4),
                union_in_both_halves=round(both / max(union, 1), 4))


def overlap(a):
    t0 = time.time()
    _, S, tp = particle_set(a.root, a.job, a.diameter)
    img = image_table(S, tp)
    d_crop = tp.crop * tp.bin                                  # tilt-image pixels
    d_box = tp.box * tp.bin
    circ, circ_n = pairs_by_tilt(img, d_crop, 2)
    box, box_n = pairs_by_tilt(img, d_box, np.inf)
    splits, comp = make_splits(S, tp, box)
    comp_c = components(S.n, circ)
    out = dict(arguments=public_arguments(a, a.case), particles=int(S.n), images=int(len(img["pid"])),
               tilt_series=int(len(np.unique(S.ts))), crop_px=int(tp.crop), box_px=int(tp.box), bin=float(tp.bin),
               apix_a=round(float(tp.apix), 4), footprint_crop_a=round(float(tp.crop * tp.apix), 1),
               footprint_box_a=round(float(tp.box * tp.apix), 1),
               pairs_any_half=dict(crop_circle=int(len(circ)), box_square=int(len(box))),
               components=dict(box_square=dict(n=int(len(np.unique(comp))), largest=int(np.bincount(comp).max())),
                               crop_circle=dict(n=int(len(np.unique(comp_c))), largest=int(np.bincount(comp_c).max()))),
               per_series={f"s{i + 1}": int((S.ts == t).sum()) for i, t in enumerate(np.unique(S.ts))},  # no names
               splits={})
    for name in SPLITS:
        h = splits[name]
        row = dict(half_sizes=[int((h == 0).sum()), int((h == 1).sum())])
        for fp, pr, cnt in (("crop_circle", circ, circ_n), ("box_square", box, box_n)):
            opp = h[pr[:, 0]] != h[pr[:, 1]] if len(pr) else np.zeros(0, bool)
            part = np.zeros(S.n, bool)
            if opp.any():
                part[pr[opp].ravel()] = True
            row[fp] = dict(opposite_pairs=int(opp.sum()), particles_with_opposite_partner=int(part.sum()),
                           share_particles=round(float(part.mean()), 4),
                           mean_shared_tilts_per_pair=round(float(cnt[opp].mean()), 2) if opp.any() else 0.0)
        row["crop_circle"].update(pixel_share(img, h, d_crop))
        out["splits"][name] = row
        print(name, json.dumps(row), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(os.path.splitext(a.out)[0] + "_splits.npz", uid=S.uid, ts=S.ts, comp_box=comp,
                        **{k: v for k, v in splits.items()})
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------------------------------------------- randomise
def randomise(a):
    import mrcfile
    files = sorted(glob.glob(os.path.join(a.src, "**", "*.mrc"), recursive=True))
    t0 = time.time()
    for n, fn in enumerate(files):
        rel = os.path.relpath(fn, a.src)
        out = os.path.join(a.dst, rel)
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with mrcfile.open(fn, permissive=True) as m:
            data = np.array(m.data)
            vs = m.voxel_size
            apix = float(vs.x) if float(vs.x) > 0 else a.apix
        x = data.astype(np.float64)
        ny, nx = x.shape[-2:]
        ky = np.fft.fftfreq(ny, d=apix)
        kx = np.fft.rfftfreq(nx, d=apix)
        sel = (ky[:, None] ** 2 + kx[None, :] ** 2) > (1.0 / a.beyond) ** 2
        rng = np.random.default_rng([a.seed, n])
        F = np.fft.rfft2(x)
        R = np.fft.rfft2(rng.standard_normal((ny, nx)))             # white noise: Hermitian-consistent phases
        F = np.where(sel, np.abs(F) * R / np.maximum(np.abs(R), 1e-30), F)
        y = np.fft.irfft2(F, s=(ny, nx)).astype(data.dtype)
        with mrcfile.new(out + ".tmp", overwrite=True) as m:
            m.set_data(y)
            m.voxel_size = vs
        os.replace(out + ".tmp", out)
    print(f"{len(files)} tilt images: phases past {a.beyond:g} A randomised (seed {a.seed}), {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------- extract
def _hold(a):
    from celeris import cli
    held = cli._hold_gpus([0], 1)
    print("gpu hold:", held, flush=True)


def extract(a):
    from celeris import tomojobs
    from celeris.project import Project
    _hold(a)
    P = Project(a.root)
    like = P.job(a.like)
    s = {k: v for k, v in like.params.items() if k in ("bin", "box", "crop", "max_dose", "min_frames", "premultiply_ctf",
                                                        "invert", "circle_crop", "local_shifts", "layout", "dtype",
                                                        "erase_gold")}
    j = tomojobs.new_job(P, "TomoExtract", dict(picks=like.params["picks"], tilts=like.params.get("tilts")), s,
                         label=a.label)
    print("job", j.name, flush=True)
    tomojobs.tomo_registry()["TomoExtract"].run(P, j)
    print("finished", P.job(j.id).name, P.job(j.id).status, flush=True)


# ---------------------------------------------------------------------------------------------------- fsc
def band_stats(f, box_a, cut_a, skip=0):
    f = np.asarray(f, float)
    k = np.arange(len(f))
    sel = (k > box_a / cut_a + skip) & np.isfinite(f) & (k >= 1)
    if not sel.any():
        return dict(shells=0)
    v = f[sel]
    i = int(np.argmax(v))
    return dict(shells=int(sel.sum()), mean=round(float(v.mean()), 4), max=round(float(v.max()), 4),
                max_at_a=round(float(box_a / k[sel][i]), 2), above_0143=int((v > 0.143).sum()),
                sd=round(float(v.std()), 4))


def fsc(a):
    import torch
    from celeris import abinitio as ab
    from celeris import gpu
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc, resolution_from_fsc
    from celeris.project import Project
    from celeris.tomo_refine import TomoSet, backproject, sphere_for
    _hold(a)
    dev = gpu.default()
    P = Project(a.root)
    rj = P.job(a.like_recon)
    sym = rj.params.get("sym", "C1")
    max_res = float(rj.params.get("max_res_a") or 0.0)
    diameter = float(rj.params.get("diameter_a") or 0.0)
    t0 = time.time()
    S = TomoSet.load(P, a.job, dev, diameter_a=diameter)
    b = S.box_for(max_res)
    splits = np.load(a.splits)
    key = {(int(t), int(u)): i for i, (t, u) in enumerate(zip(splits["ts"], splits["uid"]))}
    idx = np.array([key[(int(t), int(u))] for t, u in zip(S.ts, S.uid)])
    sphere = sphere_for(S, b, diameter or 0.8 * S.box_a, dev)
    masks = {}
    mp = glob.glob(os.path.join(rj.path, "maps", "*_mask.mrc"))
    for name, path in (("mask_auto", mp[0] if mp else None), ("mask_given", a.mask or None)):
        if path:
            m, ap = read_mrc(path)
            masks[name] = map_to_box(m, ap, b, S.box_a / b).to(dev).clamp(0, 1)
    used0 = S.half.clone()
    S.half = torch.zeros_like(used0)                               # one range: each split chooses by `use`
    ops = ab.symmetry_ops(sym).to(dev)
    kmax = b / 2 - 1 if max_res <= 0 else min(b / 2 - 1, S.box_a / max_res + 2)
    out = dict(arguments=public_arguments(a, a.case), condition=a.condition, particles=int(S.n), box=int(b),
               apix_a=round(S.box_a / b, 4), sym=sym, cut_a=a.cut, splits={})
    names = []
    for name in a.splits_list.split(","):
        if ":" in name:                                  # replicates: random:N (per particle, as RELION's random
            kind, n = name.split(":")                    # subsets), components:N (components shuffled, then to the
            names += [f"{kind}_s{i}" for i in range(int(n))]   # smaller half)
        else:
            names.append(name)
    for name in names:
        if name == "used":
            h = used0.numpy()
        elif name.startswith("random_s"):
            h = np.random.default_rng([7, int(name[8:])]).integers(0, 2, S.n)
        elif name.startswith("components_s"):
            comp = np.asarray(splits["comp_box"])[idx]
            rng = np.random.default_rng([11, int(name[12:])])
            g = rng.permutation(np.unique(comp))
            h, size = np.zeros(S.n, np.int64), [0, 0]
            for c in g:
                k = comp == c
                side = int(size[1] < size[0])
                h[k] = side
                size[side] += int(k.sum())
        else:
            h = np.asarray(splits[name])[idx]
        halves = []
        for side in (0, 1):
            vols = [ab.Volume(b, dev, pad=2, grid_correct=True, spectrum=False) for _ in (0, 1)]
            backproject(S, vols, b, kmax, dev, use=(h == side))
            v = vols[0]
            v.symmetrize(ops) if len(ops) > 1 else None
            ab._regularise_solve(v, 0.02)
            v.free_acc()
            halves.append(v.real())
            del vols, v
        h1, h2 = halves
        f_unm = ab.fsc_maps(h1, h2).cpu().numpy()                   # no mask: no leak of the low band past the cut
        f_sph = ab.fsc_maps(h1 * sphere, h2 * sphere).cpu().numpy()
        row = dict(half_sizes=[int((h == 0).sum()), int((h == 1).sum())],
                   sphere=dict(curve=[round(float(x), 4) for x in f_sph], res_0143_a=round(float(
                       resolution_from_fsc(torch.as_tensor(f_sph), S.box_a)), 3),
                       past_cut=band_stats(f_sph, S.box_a, a.cut), past_cut_3=band_stats(f_sph, S.box_a, a.cut, 3)),
                   unmasked=dict(curve=[round(float(x), 4) for x in f_unm], res_0143_a=round(float(
                       resolution_from_fsc(torch.as_tensor(f_unm), S.box_a)), 3),
                       past_cut=band_stats(f_unm, S.box_a, a.cut), past_cut_3=band_stats(f_unm, S.box_a, a.cut, 3)))
        for mname, mask in masks.items():
            f_m = ab.fsc_maps(h1 * mask, h2 * mask).cpu().numpy()
            row[mname] = dict(curve=[round(float(x), 4) for x in f_m], res_0143_a=round(float(
                resolution_from_fsc(torch.as_tensor(f_m), S.box_a)), 3),
                past_cut=band_stats(f_m, S.box_a, a.cut), past_cut_3=band_stats(f_m, S.box_a, a.cut, 3))
        out["splits"][name] = row
        print(name, json.dumps({k: (v if k == "half_sizes" else {kk: vv for kk, vv in v.items() if kk != "curve"})
                                for k, v in row.items()}), flush=True)
        del h1, h2, halves
        torch.cuda.empty_cache() if gpu.is_gpu(dev) else None
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------------------------------------------- refine
def refine(a):
    """A TomoRefine3D in a project copy with --like's settings and reference on --stacks, run inline; --split other
    than "used": the extraction's subset column replaced by that split (TomoParticles.load patched in this process),
    so the job's own half-set machinery runs on it."""
    import dataclasses
    from celeris import tomo_extract, tomojobs
    from celeris.project import Project
    from celeris.tomo_refine import TomoRefine3DSettings
    _hold(a)
    P = Project(a.root)
    if a.split != "used":
        z = np.load(a.splits)
        key = {(int(t), int(u)): int(h) for t, u, h in zip(z["ts"], z["uid"], z[a.split])}
        orig = tomo_extract.TomoParticles.load.__func__

        def patched(cls, project, job):
            tp = orig(cls, project, job)
            p = tp.particles
            new = np.array([key.get((int(t), int(u)), -1) for t, u in zip(p["ts"], p["uid"])])
            sub = np.asarray(p["subset"]).astype(np.int8).copy()
            sub[new >= 0] = new[new >= 0] + 1
            p["subset"] = sub
            print(f"[split] {a.split}: {int((new >= 0).sum())} of {len(new)} particles re-assigned; halves "
                  f"{int((sub == 1).sum())} / {int((sub == 2).sum())}", flush=True)
            return tp
        tomo_extract.TomoParticles.load = classmethod(patched)
    like = P.job(a.like)
    names = {f.name for f in dataclasses.fields(TomoRefine3DSettings)}
    s = {k: v for k, v in like.params.items() if k in names and k != "settings_version"}
    if a.mask:
        s["mask"] = a.mask
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=a.stacks, reference=like.params.get("reference")), s,
                         label=a.label)
    print("job", j.name, flush=True)
    tomojobs.tomo_registry()["TomoRefine3D"].run(P, j)
    print("finished", P.job(j.id).name, P.job(j.id).status, flush=True)


def fscmaps(a):
    """A 3D job's reported FSC (summary fsc_solvent: corrected, in its solvent mask) and resolutions, and the FSC of its
    unfiltered half maps in the sphere (--diameter), the job's mask and --mask - band statistics only up to the job's
    insertion limit (the last shell its reported curve keeps; past it the half maps hold no data)."""
    import torch
    from celeris import abinitio as ab
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc, resolution_from_fsc
    from celeris.project import Project
    P = Project(a.root)
    j = P.job(a.job)
    h1, ap = read_mrc(glob.glob(os.path.join(j.path, "maps", "*_half1_unfil.mrc"))[0])
    h2, _ = read_mrc(glob.glob(os.path.join(j.path, "maps", "*_half2_unfil.mrc"))[0])
    b = h1.shape[0]
    box_a = b * ap
    with open(os.path.join(j.path, "summary.json")) as f:
        sm = json.load(f)
    rep = np.asarray(sm["fsc_solvent"], float)
    lim = int(np.flatnonzero(rep != 0).max())                 # insertion limit (shell)
    out = dict(arguments=public_arguments(a, a.case), condition=a.condition, split=a.split, job_type=j.type,
               box=int(b), apix_a=round(float(ap), 4), insertion_limit_shell=lim,
               insertion_limit_a=round(box_a / max(lim, 1), 2),
               summary={k: sm.get(k) for k in ("particles", "resolution_solvent_mask_a", "resolution_unmasked_a",
                                                "resolution_tight_a", "resolution_loose_a", "resolution_spherical_a",
                                                "seconds")})
    out["reported_corrected"] = dict(curve=[round(float(x), 4) for x in rep],
                                     **{f"past_{c:g}A": band_stats(rep[:lim + 1], box_a, c) for c in a.cuts})
    h1, h2 = torch.as_tensor(np.asarray(h1, np.float32)), torch.as_tensor(np.asarray(h2, np.float32))
    masks = dict(sphere=ab.sphere_mask(b, min(a.diameter / 2 / ap, b / 2 - 3), 3.0, "cpu"))
    mp = glob.glob(os.path.join(j.path, "maps", "*_mask.mrc"))
    for name, path in (("mask_auto", mp[0] if mp else None), ("mask_given", a.mask or None)):
        if path:
            m, mapix = read_mrc(path)
            masks[name] = map_to_box(m, mapix, b, ap).cpu().clamp(0, 1)
    for name, m in masks.items():
        f = ab.fsc_maps(h1 * m, h2 * m).numpy()
        out[name] = dict(curve=[round(float(x), 4) for x in f],
                         res_0143_a=round(float(resolution_from_fsc(torch.as_tensor(f), box_a)), 3),
                         **{f"past_{c:g}A": band_stats(f[:lim + 1], box_a, c) for c in a.cuts})
    for name in ("reported_corrected",) + tuple(masks):
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "curve"}), flush=True)
    print("insertion limit", out["insertion_limit_a"], "A", json.dumps(out["summary"]))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------------------------------------------- collect
def replicate_summary(part):
    """random_s* vs components_s* of an fsc part: per mask and band, mean / sd over the replicates, the difference and
    Welch's t."""
    out = {}
    sp = part.get("splits", {})
    for m in ("unmasked", "sphere", "mask_auto", "mask_given"):
        for band in ("past_cut", "past_cut_3"):
            v = {k: [r[m][band]["mean"] for n, r in sp.items() if n.startswith(k + "_s") and m in r]
                 for k in ("random", "components")}
            if len(v["random"]) < 2 or len(v["components"]) < 2:
                continue
            r, c = np.asarray(v["random"]), np.asarray(v["components"])
            se = np.sqrt(r.var(ddof=1) / len(r) + c.var(ddof=1) / len(c))
            out[f"{m}.{band}"] = dict(random_mean=round(float(r.mean()), 4), random_sd=round(float(r.std(ddof=1)), 4),
                                      components_mean=round(float(c.mean()), 4),
                                      components_sd=round(float(c.std(ddof=1)), 4), n=[len(r), len(c)],
                                      difference=round(float(r.mean() - c.mean()), 4),
                                      welch_t=round(float((r.mean() - c.mean()) / se), 2) if se > 0 else None)
    return out


BANDS = {8.0: (8, 7.2, 6, 5, 4, 3.5, 3, 2.7), 20.0: (20, 15, 12, 10, 8, 6, 4, 2.7)}


def band_table(part):
    """Mean FSC per resolution band past the cut: the single splits (used, median_x, series, components) and the
    replicates' mean / sd (random_s*, components_s*), per mask. Replicate component splits share their 10 components,
    so their sd understates the spread of independent splits."""
    sp = part.get("splits", {})
    edges = BANDS.get(float(part.get("cut_a") or 0))
    if not sp or edges is None:
        return {}
    box_a = part["box"] * part["apix_a"]
    out = {}
    for m in ("unmasked", "sphere", "mask_auto", "mask_given"):
        if m not in sp.get("used", {}):
            continue
        k = np.arange(len(sp["used"][m]["curve"]))
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (k > box_a / lo) & (k <= box_a / hi)
            row = dict(band_a=[lo, hi], shells=int(s.sum()))
            for n in ("used", "median_x", "series", "components"):
                row[n] = round(float(np.mean(np.asarray(sp[n][m]["curve"])[s])), 4)
            for kind in ("random", "components"):
                v = np.array([np.mean(np.asarray(r[m]["curve"])[s]) for n, r in sp.items() if n.startswith(kind + "_s")])
                if len(v) > 1:
                    row[f"{kind}_reps"] = [round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)]
            rows.append(row)
        out[m] = rows
    return out


def collect(a):
    rec = dict(arguments=public_arguments(a), parts=[])
    for fn in a.parts:
        with open(fn) as f:
            part = json.load(f)
        if "per_series" in part:                           # tilt-series names identify the data set
            part["per_series"] = {f"s{i + 1}": v for i, v in enumerate(part["per_series"].values())}
        rs = replicate_summary(part)
        if rs:
            part["replicate_summary"] = rs
        bt = band_table(part)
        if bt:
            part["band_table"] = bt
            for m, rows in bt.items():
                print(part.get("condition"), m)
                for r in rows:
                    print("  ", json.dumps(r))
        rec["parts"].append(part)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("overlap")
    p.add_argument("root")
    p.add_argument("--job", required=True)
    p.add_argument("--diameter", type=float, default=0.0, help="diameter_a of the 3D job (its duplicate rule)")
    p.add_argument("--case", default="case_01")
    p.add_argument("--out", required=True)
    p = sub.add_parser("randomise")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--beyond", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--apix", type=float, default=0.0)
    p = sub.add_parser("extract")
    p.add_argument("root")
    p.add_argument("--like", required=True)
    p.add_argument("--label", default="split_overlap")
    p.add_argument("--gpus", default="")
    p = sub.add_parser("fsc")
    p.add_argument("root")
    p.add_argument("--job", required=True)
    p.add_argument("--like-recon", required=True)
    p.add_argument("--splits", required=True, help="the _splits.npz of an overlap run on the same particles")
    p.add_argument("--splits-list", default=",".join(SPLITS))
    p.add_argument("--mask", default="", help="a solvent mask to score in besides the job's own")
    p.add_argument("--cut", type=float, default=8.0)
    p.add_argument("--condition", default="randomised")
    p.add_argument("--case", default="case_01")
    p.add_argument("--gpus", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("refine")
    p.add_argument("root")
    p.add_argument("--stacks", required=True)
    p.add_argument("--like", required=True)
    p.add_argument("--split", default="used", choices=SPLITS)
    p.add_argument("--splits", default="", help="the _splits.npz of an overlap run (split other than used)")
    p.add_argument("--mask", default="")
    p.add_argument("--label", default="split_overlap")
    p.add_argument("--gpus", default="")
    p = sub.add_parser("fscmaps")
    p.add_argument("root")
    p.add_argument("--job", required=True)
    p.add_argument("--diameter", type=float, default=230.0)
    p.add_argument("--mask", default="")
    p.add_argument("--cuts", type=float, nargs="+", default=[8.0, 6.0])
    p.add_argument("--split", default="")
    p.add_argument("--condition", default="randomised")
    p.add_argument("--case", default="case_01")
    p.add_argument("--out", required=True)
    p = sub.add_parser("collect")
    p.add_argument("parts", nargs="+")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(overlap=overlap, randomise=randomise, extract=extract, fsc=fsc, refine=refine, fscmaps=fscmaps,
         collect=collect)[a.cmd](a)


if __name__ == "__main__":
    main()
