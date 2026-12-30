# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Find unexplained density (job UnexplainedDensity): density of a cryo-EM map that an atomic model does not explain,
found as blobs of a difference map and tested on the two half maps.

    model map      the model's density on the map's grid (modelval.model_map: 5-Gaussian electron scattering factors,
                   the atoms' B), band-limited to the map's resolution (raised cosine, modelfit.lowpass's edge)
    scale          the model map split into `bands` resolution bands (a partition of unity in |k| up to 1 / resolution);
                   in the model mask (3 A about the atoms, 3 A cosine edge) each band scaled so that its power is the
                   map's band power less the noise's (`scale` amplitude; lsq = least squares, a_k >= 0), plus an offset:
                   one scale per band absorbs the map's B-factor / sharpening and the model's B scale. Least squares
                   shrinks an imperfect model (regression dilution) and left a share of every explained atom in D
    difference     D = map - scaled model map, low-passed per voxel to the local resolution (localres.local_filter,
                   floor at the global resolution) when the map job has a local-resolution map; minus its median in the
                   solvent (outside the particle envelope and > 8 A from the model); with `halo` minus the median of D
                   in the particle at each distance from the nearest atom (halo_profile): on a 3.9 A map of a 0.7 MDa
                   complex D's median was +0.47 x the reference level 3 - 4 A from the atoms (hydrogens the file does
                   not hold, truncated side chains, solvent contrast) and joined the whole model into one blob
    reference      half the scaled model map's median at the model's heavy atoms: the density a modelled protein has
                   in the map's units, measured from the model's own zero (the map's offset does not enter; the level
                   enclosing the model's volume read -0.02 on an EMDB map with a negative background)
    noise          the half maps' difference (h1 - h2) / 2, filtered the same way, its local sd in a Gaussian window of
                   `noise_window_a` (the noise of the half maps' mean, where the particle is); without half maps the sd
                   of D in the solvent. z = D / noise
    blobs          connected components (6-connected) of the voxels with z > `z_threshold` and D >= `level` x the
                   reference (z alone joins all misfit of a high-SNR map), whose peak reaches `z_peak` and `peak_level`
                   x the reference and whose volume is at least `min_volume_a3`: volume, peak / mean z, integrated z (sum of z x voxel volume, the
                   ranking score), centroid, principal axes (lengths 2 sqrt(5 lambda): elongated / planar / globular),
                   distance to the model (gap = nearest blob voxel to an atom; centroid to atom), the nearest residues
                   (chain:resname:resseq with atoms within 4.5 A of the blob), burial (share of 32 directions from the
                   centroid with an atom within 14 A in a 30 deg cone), density ratio (median D in the blob over twice
                   the reference: the scaled model's median at its atoms) and a mass estimate (the blob's voxels with D
                   at or above the reference, at protein density 1.23 A^3 / Da; and the integrated difference over the
                   integrated scaled model map per Da)
    half-map test  each half map fitted and differenced alone (its own scales), z_i in that half's noise (sqrt 2 x the
                   mean's). Each half's blobs are found alone (z_i > `half_threshold`, peak >= `half_peak`); a blob of
                   half 1 is confirmed by half 2's mean z over its voxels over
                   the sd of that mean for the same voxel shape placed at random inside the particle in the halves'
                   pure-noise field (z1 - z2) / sqrt 2 (cv z). A blob of the full map is reproducible when a half-1 blob
                   overlapping it is confirmed by half 2 AND a half-2 blob overlapping it is confirmed by half 1 (both
                   cv z >= `cv_z`): both halves show it. Each half's blobs and their cv z are decided before the full
                   map is looked at (they share the smooth estimates made from both halves: the noise sd, the scale
                   fit's noise weights, the reference level that sets their cutoffs and the solvent baseline), so the false reproducible blobs are at most the noise blobs of one half that pass
                   the other half's test; the full map's blobs only report them (its own selection on z1 + z2 does not
                   enter a cv z). Measured with the data's own noise (scripts/unexplained_eval.py --null). Also
                   reported: the halves' mean z and their correlation in the blob (dilated by 1 voxel), which selection
                   on the sum biases (not used by the rule)
    classes        flagged, not counted: "solvent" (mostly outside the envelope), "edge" (> 30 % of its voxels where the
                   envelope is < 0.9, or touching the box); counted: "large" (>= `large_kda` and its median voxel >= `away_a`
                   from the nearest atom: a missing domain or subunit), "along the model" (as large, closer: unbuilt
                   loops, termini or side chains, or misfit), "elongated" (length >= 15 A and >= 2 x its width; helix-like 6-14 A wide, duplex
                   width 16-26 A, denser than protein), "ligand" (`ligand_min_a3` - `ligand_max_a3` volume, buried >= 0.5, centroid >=
                   2.5 A from atoms: a pocket), "side chain / misfit" (< 600 A^3 and within 2 A of the model: an
                   unmodelled side chain, a shifted backbone or side chain; backbone / side chain by the nearest atom),
                   "other"

Files: difference.mrc (D, map units), difference_z.mrc (z), blob_labels.mrc (int16: each blob's number in blobs.csv),
blob_mask.mrc (int8: the reproducible counted blobs - none without half maps: nothing is confirmed; blob_labels.mrc
holds every blob), blobs.csv, blobs.json (the page), blobs.cmm (markers at the
centroids coloured by class) and unexplained.cxc (ChimeraX: map, model, z map coloured near the markers).
`python -m celeris.unexplained` runs it on files (no project).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu, pathmap
from .jobrules import MODEL_JOBS
from .jobspec import params_of, settings_of
from .project import Job, Project, logged

CPU = torch.device("cpu")
DA_PER_A3 = 1.0 / 1.23          # protein: 1.23 A^3 per Da (partial specific volume 0.74 cm^3 / g)
CLASS_COLOURS = {"large": "#d62728", "along the model": "#e377c2", "elongated": "#9467bd", "ligand": "#ff7f0e", "side chain / misfit": "#2ca02c",
                 "other": "#17becf", "edge": "#7f7f7f", "solvent": "#bcbcbc"}
FLAGGED = ("solvent", "edge")
FAR_A = 6.0                     # "far" from the model (A): a blob's share of voxels farther than this from any atom
BACKBONE = ("N", "CA", "C", "O", "OXT", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'")


@dataclass
class UnexplainedSettings:
    model: str = ""                 # the atomic model with the map input: a PDB id (downloaded), an AlphaFold DB id or a
                                    # .pdb / .cif file; empty: the model job input (fit, refinement, validation)
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    resolution_a: float = 0.0       # the map's resolution; 0: the map job's (or the model job's)
    use_halves: bool = True         # difference of the half maps' mean (unmasked, unsharpened) when the map job has
                                    # half maps; off: of the map itself
    local_filter: bool = True       # low-pass the difference to the local resolution where the map job has a local-
                                    # resolution map
    bands: int = 6                  # resolution bands of the model map, each scaled to the map (`scale`)
    mask_radius_a: float = 3.0      # the model mask for the scale fit: atoms + this, a cosine edge as wide again
    noise_window_a: float = 10.0    # the local noise: sd of the half maps' difference in a Gaussian window (A, sd)
    scale: str = "amplitude"        # per band: amplitude (the model's power in the model mask made the map's, less the
                                    # noise's) / lsq (least squares: an imperfect model is scaled down and a share of
                                    # all explained density stays in the difference)
    halo: bool = True               # subtract the difference's median at each distance from the model inside the
                                    # particle (the halo every model leaves: hydrogens, truncated side chains, solvent
                                    # contrast); without it a 4 A map's halo joined the whole model into one blob
    z_threshold: float = 3.0        # blobs: voxels at least this many noise sd above zero
    level: float = 0.5              # and at least this fraction of the reference level (half the scaled model map's
                                    # median at the model's atoms), connected: at a high signal-to-noise ratio z alone
                                    # joins the whole particle's misfit into one piece
    z_peak: float = 4.5             # and a voxel of the blob at least this high
    peak_level: float = 0.75        # and a voxel at least this fraction of the reference level
    min_volume_a3: float = 30.0     # and at least this volume (A^3)
    half_threshold: float = 2.5     # each half map's own blobs (in that half's noise sd), for the half-map test
    half_peak: float = 3.0          # and their peak
    cv_z: float = 3.0               # a half's blob is confirmed when the other half's mean over it is this many sd of
                                    # such means (random placements in the halves' noise) above zero
    large_kda: float = 10.0         # a blob of at least this mass is "large" (a missing domain or subunit) when its
    away_a: float = 3.5             # median voxel is at least this far from the nearest atom, else "along the model"
                                    # (deleted domains: 4.4 - 4.5 A in a packed tetramer, 14.7 A for a bound nanobody;
                                    # the share > 6 A away read 0.18 - 0.21 for the packed domain, no better than misfit)
    ligand_min_a3: float = 40.0     # the volume range of "ligand" blobs (A^3, at the blob threshold: a 9-atom ring
                                    # reads ~90 at 3 A, a 20-atom ligand 270 at 1.9 A)
    ligand_max_a3: float = 2000.0   # and the upper end of that range
    max_blobs: int = 2000           # at most this many blobs listed (highest integrated z first; a 0.7 MDa complex at
                                    # 3.9 A had 680)
    write_halves: bool = False      # also write the two half maps' difference z maps


# ------------------------------------------------------------------------------------------------- arithmetic
def _dev():
    from .modelval import _dev as d
    return d()


def kgrid(n: int, apix: float, dev) -> torch.Tensor:
    """|k| (1/A) of an rfftn grid of an n cube."""
    from .maputil import kgrid3
    return kgrid3(n, dev) / (n * apix)


def lowpass_window(k: torch.Tensor, res: float) -> torch.Tensor:
    """modelfit.lowpass's raised cosine: 1 below 0.85 / res, 0 above 1.15 / res."""
    f0, f1 = 0.85 / res, 1.15 / res
    return 0.5 + 0.5 * torch.cos(math.pi * ((k - f0) / (f1 - f0)).clamp(0, 1))


def band_weights(k: torch.Tensor, res: float, bands: int) -> list:
    """`bands` hat functions in |k| centred on 0 .. 1 / res (the last flat beyond its centre), a partition of unity."""
    K = max(1, int(bands))
    if K == 1:
        return [torch.ones_like(k)]
    c = np.linspace(0.0, 1.0 / res, K)
    d = float(c[1] - c[0])
    out = []
    for i, ci in enumerate(c):
        w = (1 - (k - float(ci)).abs() / d).clamp_min(0)
        if i == K - 1:
            w = torch.where(k >= float(ci), torch.ones_like(w), w)
        if i == 0:
            w = torch.where(k <= float(ci), torch.ones_like(w), w)
        out.append(w)
    return out


def _nnls_normal(G: np.ndarray, b: np.ndarray, free: np.ndarray) -> np.ndarray:
    """min x^T G x - 2 b^T x with x >= 0 where free is False (an active set on the normal equations)."""
    n = len(b)
    act = np.ones(n, bool)
    x = np.zeros(n)
    for _ in range(4 * n):
        idx = np.flatnonzero(act)
        sol = np.linalg.solve(G[np.ix_(idx, idx)] + 1e-9 * np.eye(len(idx)) * max(1e-30, np.trace(G) / n), b[idx])
        x = np.zeros(n)
        x[idx] = sol
        neg = act & ~free & (x < 0)
        if not neg.any():
            return x
        act[np.flatnonzero(neg)[np.argmin(x[neg])]] = False
    return np.clip(x, 0, None) * ~free + x * free


def fit_scales(Fy: torch.Tensor, Fmm: torch.Tensor, bandw: list, win: torch.Tensor, W: torch.Tensor, shape,
               mode: str = "amplitude", FN: torch.Tensor | None = None, noise_mult: float = 1.0) -> dict:
    """Scales of the model map's bands to y (rfftn spectra; y and the model windowed by win) in the weights W (the
    model mask), y ~ sum_k a_k band_k(model) + c. mode "amplitude": a_k makes the band's power in the mask the map's,
    less the noise's (FN: the spectrum of (h1 - h2) / 2, whose power is the noise power of the halves' mean;
    noise_mult: that power's factor, 1 for the mean, 2 for one half), a_k = sqrt((var_k(y) - var_k(noise)) /
    var_k(model)): misfit of the model does not lower it.
    "lsq": least squares, a_k >= 0 (regression dilution: an imperfect model is scaled down and leaves a fraction of
    every explained density in the difference). Returns a, c, R^2 of the fit in the mask and the scaled model map's
    spectrum."""
    sel = torch.nonzero(W.reshape(-1) > 1e-3).reshape(-1)
    w = gpu.exact(W.reshape(-1)[sel])
    yv = gpu.exact(torch.fft.irfftn(Fy * win, s=shape).reshape(-1)[sel])
    X = []
    for bw in bandw:
        X.append(gpu.exact(torch.fft.irfftn(Fmm * (bw * win), s=shape).reshape(-1)[sel]))
    X.append(torch.ones_like(yv))
    X = torch.stack(X, 1)                                   # (m, K + 1)
    if mode == "lsq":
        G = (X * w[:, None]).T @ X
        b = (X * w[:, None]).T @ yv
        G, b = G.cpu().numpy(), b.cpu().numpy()
        free = np.zeros(len(b), bool)
        free[-1] = True
        x = _nnls_normal(G, b, free)
    else:
        ws = w.sum()

        def var(v):
            m_ = (w * v).sum() / ws
            return float((w * (v - m_) ** 2).sum() / ws)
        x = np.zeros(X.shape[1])
        for i, bw in enumerate(bandw):
            yk = gpu.exact(torch.fft.irfftn(Fy * (bw * win), s=shape).reshape(-1)[sel])
            nk = 0.0 if FN is None else noise_mult * var(gpu.exact(torch.fft.irfftn(FN * (bw * win), s=shape).reshape(-1)[sel]))
            vm = var(X[:, i])
            x[i] = math.sqrt(max(0.0, var(yk) - nk) / vm) if vm > 0 else 0.0
        x[-1] = float((w * (yv - X[:, :-1] @ torch.as_tensor(x[:-1], dtype=torch.float64, device=X.device))).sum() / ws)
    a, c = x[:-1], float(x[-1])
    resid = yv - X @ torch.as_tensor(x, dtype=torch.float64, device=X.device)
    r2 = 1.0 - float((w * resid * resid).sum() / max(1e-30, float((w * (yv - (w * yv).sum() / w.sum()) ** 2).sum())))
    tot = torch.zeros_like(win)
    for ak, bw in zip(a, bandw):
        tot = tot + float(ak) * bw
    return dict(a=[float(v) for v in a], c=c, r2=r2, Fs=Fmm * (tot * win))


def _gauss_smooth(v: torch.Tensor, k: torch.Tensor, sd_a: float) -> torch.Tensor:
    return torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-2 * math.pi ** 2 * (k * sd_a) ** 2), s=v.shape)


def difference(y_half_spec: torch.Tensor, Fmm: torch.Tensor, bandw, win, W, shape, lres=None, res=0.0, apix=1.0,
               mode="amplitude", FN=None, noise_mult=1.0, keep_model=False):
    """D = y - scaled model (y given as rfftn): the scale fit, then the local filter when lres is given."""
    f = fit_scales(y_half_spec, Fmm, bandw, win, W, shape, mode, FN, noise_mult)
    Fs = f.pop("Fs")
    D = torch.fft.irfftn(y_half_spec * win - Fs, s=shape) - f["c"]
    if keep_model:
        f["model"] = torch.fft.irfftn(Fs, s=shape)
    del Fs
    if lres is not None:
        from .localres import local_filter
        D = local_filter(D, lres, apix, smooth_a=res, floor_a=res)
    return D, f


HALO_STEP_A = 0.5                   # the halo profile's bins (A) out to HALO_MAX_A from the nearest atom
HALO_MAX_A = 30.0
HALO_TAPER_A = 10.0                 # the halo profile is tapered to 0 from here (cosine over 5 A)


def atom_distance(model, n: int, apix: float, origin, dev) -> torch.Tensor:
    """Distance (A) from every voxel to the nearest model atom's voxel (heavy atoms; exact Euclidean transform)."""
    from scipy import ndimage
    v = np.round((model.xyz[~np.isin(model.element.astype(str), ("H", "D"))] - np.asarray(origin)[None]) / apix).astype(int)
    v = v[((v >= 0) & (v < n)).all(1)]
    free = np.ones((n, n, n), bool)
    free[v[:, 2], v[:, 1], v[:, 0]] = False
    d = ndimage.distance_transform_edt(free).astype(np.float32) * apix
    return torch.as_tensor(d, device=dev)


def halo_profile(D: torch.Tensor, dist: torch.Tensor, inside: torch.Tensor):
    """The difference's median in the particle at each distance from the model (bins of HALO_STEP_A, smoothed over three
    bins): the density every model leaves around itself - riding hydrogens, truncated side chains, the solvent's
    contrast, a slightly narrow model map. Measured on the real maps it peaks 3 - 4 A from the atoms (module docstring).
    Returns (distances, values)."""
    edges = np.arange(0.0, HALO_MAX_A + HALO_STEP_A, HALO_STEP_A)
    d, x = dist[inside], D[inside]
    if d.numel() > 4_000_000:
        g = torch.Generator(device="cpu").manual_seed(0)
        pick = torch.randint(0, d.numel(), (4_000_000,), generator=g).to(d.device)
        d, x = d[pick], x[pick]
    b = torch.bucketize(d, torch.as_tensor(edges, dtype=d.dtype, device=d.device), right=True) - 1   # (d = 0: bin 0)
    vals = np.full(len(edges), np.nan)
    for i in range(len(edges)):
        sel = x[b == i]
        if sel.numel() >= 200:
            vals[i] = float(sel.median())
    ok = np.flatnonzero(np.isfinite(vals))
    if not len(ok):
        return edges + HALO_STEP_A / 2, np.zeros(len(edges))
    vals = np.interp(np.arange(len(vals)), ok, vals[ok])          # (empty bins: their neighbours'; ends held)
    sm = np.convolve(np.pad(vals, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    c = edges + HALO_STEP_A / 2
    # beyond HALO_TAPER_A the profile goes to 0 by a cosine over 5 A: far from the model the particle's voxels may be
    # mostly a missing domain, whose own density the median would otherwise take away
    sm = sm * np.where(c <= HALO_TAPER_A, 1.0, 0.5 + 0.5 * np.cos(np.pi * np.clip((c - HALO_TAPER_A) / 5.0, 0, 1)))
    return c, sm


def apply_profile(prof, dist: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    """The profile at every voxel's distance (linear between bin centres, held beyond the last), times the envelope."""
    c = torch.as_tensor(prof[0], dtype=dist.dtype, device=dist.device)
    v = torch.as_tensor(prof[1], dtype=dist.dtype, device=dist.device)
    i = torch.bucketize(dist, c).clamp(1, len(c) - 1)
    t = ((dist - c[i - 1]) / (c[i] - c[i - 1])).clamp(0, 1)
    return (v[i - 1] + t * (v[i] - v[i - 1])) * env


# ------------------------------------------------------------------------------------------------- the analysis
def analyse(full=None, half1=None, half2=None, model=None, apix: float = 1.0, origin=(0.0, 0.0, 0.0), res: float = 4.0,
            localres=None, envelope=None, s: UnexplainedSettings | None = None, dev=None, log=print) -> dict:
    """Blobs of density the model does not explain (module docstring). full / half1 / half2: (n, n, n) arrays (z, y,
    x); full may be None when both halves are given (their mean is used; with s.use_halves their mean is used even when
    full is given). model: modelval.Model in the map's frame (voxel = (x - origin) / apix). localres: a local-resolution
    map (A) on the same grid or None. envelope: the particle mask (0..1) or None (an automatic mask of the map).
    Returns dict(D, z (CPU float32 arrays), z1 / z2 (or None), labels (int32, blob number per voxel), blobs (list of
    dicts, numbered from 1 in the order listed), stats)."""
    from . import modelval as mv
    s = s or UnexplainedSettings()
    dev = dev or _dev()
    t0 = time.perf_counter()
    halves = half1 is not None and half2 is not None
    if full is None and not halves:
        raise ValueError("unexplained density: give the map or both half maps")
    ref = half1 if full is None else full
    n = int(np.asarray(ref).shape[0])
    shape = (n, n, n)
    res = max(float(res), 2.0 * apix)
    k = kgrid(n, apix, dev)
    win = lowpass_window(k, res)
    bandw = band_weights(k, res, s.bands)
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)    # noqa: E731
    # the model map and its mask
    mm = mv.model_map(model, n, apix, origin, dev=dev)
    Fmm = torch.fft.rfftn(mm)
    del mm
    W = mv.model_mask(model, n, apix, origin, s.mask_radius_a, s.mask_radius_a, dev=dev)
    lres = None
    if localres is not None and s.local_filter:
        lr = np.asarray(localres, np.float32)
        if lr.shape == shape and np.isfinite(lr).all() and (lr > 0).all():
            lres = T(lr)
        elif lr.shape == shape:
            lr = np.where(np.isfinite(lr) & (lr > 0), lr, res).astype(np.float32)
            lres = T(lr)
    use_halves = halves and (full is None or s.use_halves)
    FN = (torch.fft.rfftn(T(half1)) - torch.fft.rfftn(T(half2))) * 0.5 if halves else None
    if use_halves:
        Fy = (torch.fft.rfftn(T(half1)) + torch.fft.rfftn(T(half2))) * 0.5
    else:
        Fy = torch.fft.rfftn(T(full))
    D, fit = difference(Fy, Fmm, bandw, win, W, shape, lres, res, apix, s.scale, FN, 1.0, keep_model=True)
    y = torch.fft.irfftn(Fy * win, s=shape)
    del Fy
    xyz_vox = torch.as_tensor((model.xyz - np.asarray(origin)[None]) / apix, dtype=torch.float32, device=dev)
    heavy = ~np.isin(model.element.astype(str), ("H", "D"))
    # the reference level: half the scaled model map's median at the model's heavy atoms - the density a modelled
    # protein has in this map's units, from the model's own zero (the map's offset and solvent level do not enter;
    # the level enclosing the model's volume read -0.02 on an EMDB map with a negative background)
    smm = mv.sample_at(fit.pop("model"), xyz_vox)
    contour = 0.5 * float(np.median(smm[heavy])) if heavy.any() else 0.0
    map_contour = mv.volume_contour(y, model, apix, xyz_vox)
    if not contour > 0:
        raise ValueError("unexplained density: the scaled model map is not positive at the model's atoms - is the "
                         "model in the map's frame?")
    log(f"[unexplained] scale fit in the model mask: bands {', '.join(f'{a:.3g}' for a in fit['a'])}, offset "
        f"{fit['c']:.3g}, R^2 {fit['r2']:.3f}; reference level {contour:.4g} (the map's model-volume contour "
        f"{map_contour:.4g}) ({time.perf_counter() - t0:.1f} s)")
    # the envelope (particle) and the model's neighbourhood
    if envelope is not None:
        env = T(envelope).clamp(0, 1)
    else:
        from .masking import auto_mask
        env = auto_mask(y, apix, res, halves=(T(half1), T(half2)) if halves else None).clamp(0, 1)
    near8 = mv.model_mask(model, n, apix, origin, 8.0, 0.0, dev=dev) > 0.5          # within 8 A of an atom
    solvent = (env < 0.01) & ~near8
    nsolv = int(solvent.sum())
    base = float(D[solvent].median()) if nsolv >= 10000 else 0.0
    D = D - base
    sig_solvent = float(D[solvent].std()) if nsolv >= 10000 else None
    inside = env >= 0.5
    dist = atom_distance(model, n, apix, origin, dev)
    prof = None
    if s.halo:
        prof = halo_profile(D, dist, inside)
        D = D - apply_profile(prof, dist, env)
    stats = dict(scale_bands=[round(a, 5) for a in fit["a"]], scale_offset=round(fit["c"], 6), scale_r2=round(fit["r2"], 4),
                 baseline=round(base, 6), solvent_voxels=nsolv, resolution_a=round(res, 2), apix=round(apix, 4), box=n,
                 local_filter=lres is not None, difference_of="half maps' mean" if use_halves else "map",
                 half_test=bool(halves),        # (the halves tested, whatever the difference was made of)
                 halo=None if prof is None else dict(distance_a=prof[0].tolist(),
                                                     over_contour=[round(float(v) / contour, 4) for v in prof[1]]))
    if prof is not None:
        log("[unexplained] the halo (median difference by distance from the model, x reference): "
            + ", ".join(f"{d:.0f} A {v / contour:+.2f}" for d, v in zip(prof[0], prof[1]) if round(4 * d) % 4 == 3 and d <= 12))
    # the noise: the half maps' difference, filtered as D, its local sd
    if halves:
        N = torch.fft.irfftn(FN * win, s=shape)
        if lres is not None:
            from .localres import local_filter
            N = local_filter(N, lres, apix, smooth_a=res, floor_a=res)
        sig = _gauss_smooth(N * N, k, s.noise_window_a).clamp_min(0).sqrt_()
        med = float(sig[inside].median()) if bool(inside.any()) else float(sig.median())
        sig = sig.clamp_min(0.25 * med)
        stats.update(noise="half maps' difference, local sd", noise_sd_median=round(med, 6),
                     noise_sd_solvent=None if sig_solvent is None else round(sig_solvent, 6))
        del N
    else:
        far = ~near8
        if sig_solvent is None or not sig_solvent > 1e-3 * contour:
            # a map masked to zero outside the particle has no solvent noise: the difference far from the model
            # inside the particle, a high (conservative) estimate
            sel = far & inside
            sig_solvent = float(D[sel].std()) if int(sel.sum()) >= 1000 else float(D[far].std())
        if not sig_solvent > 1e-3 * contour:
            raise ValueError("unexplained density: no noise estimate (the map is masked and the job has no half maps); "
                             "give a map job with half maps")
        sig = torch.full_like(D, sig_solvent)
        stats.update(noise="sd of the difference in the solvent (no half maps)", noise_sd_median=round(sig_solvent, 6),
                     noise_sd_solvent=round(sig_solvent, 6))
    z = D / sig
    lev = s.level * contour
    log(f"[unexplained] noise sd {stats['noise_sd_median']:.4g} (solvent "
        f"{None if sig_solvent is None else round(sig_solvent, 6)}), contour {contour:.4g}; z > {s.z_threshold} and "
        f">= {s.level:g} x reference: {int(((z > s.z_threshold) & (D >= lev)).sum()):,} voxels "
        f"({time.perf_counter() - t0:.1f} s)")
    # the half maps alone
    halfs = None
    if halves:
        halfs = []
        for h in (half1, half2):
            Dh, fh = difference(torch.fft.rfftn(T(h)), Fmm, bandw, win, W, shape, lres, res, apix, s.scale, FN, 2.0)
            Dh = Dh - (float(Dh[solvent].median()) if nsolv >= 10000 else 0.0)
            if s.halo:
                Dh = Dh - apply_profile(halo_profile(Dh, dist, inside), dist, env)
            halfs.append(((Dh / (sig * math.sqrt(2.0))).cpu().numpy(), Dh.cpu().numpy()))
            stats.setdefault("half_scale_bands", []).append([round(a, 5) for a in fh["a"]])
            del Dh
    del FN
    # density per Da of the scaled model map (the integrated-mass estimate: band 0 holds |k| = 0 with weight 1)
    mass = {"C": 12.0, "N": 14.0, "O": 16.0, "S": 32.1, "P": 31.0, "SE": 79.0}
    model_da = float(sum(mass.get(e, 12.0) for e in model.element.astype(str)[heavy]) + 1.0 * heavy.sum())
    rho_da = fit["a"][0] * float(Fmm.reshape(-1)[0].real) / max(model_da, 1.0)   # (rfftn's DC term = the sum)
    del Fmm
    at_atoms = mv.sample_at(y, xyz_vox)
    map_at_atoms = float(np.median(at_atoms[heavy])) if heavy.any() else 1.0
    protein_level = 2.0 * contour                     # (the scaled model map at the atoms: the density ratio's unit)
    stats.update(reference_level=round(contour, 6), contour=round(map_contour, 6), model_da=round(model_da), density_per_da=rho_da,
                 map_median_at_atoms=round(map_at_atoms, 6))
    Dn, zn, envn, yn = (t.cpu().numpy() for t in (D, z, env, y))
    del D, z, y, sig, W, near8, solvent, dist
    blobs, labels = find_blobs(zn, Dn, yn, envn, halfs, model, apix, origin, s, contour, rho_da, protein_level, log=log,
                               info=stats)
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    z1, z2 = (halfs[0][0], halfs[1][0]) if halfs else (None, None)
    return dict(D=Dn, z=zn, z1=z1, z2=z2, labels=labels, blobs=blobs, stats=stats, envelope=envn)


# ------------------------------------------------------------------------------------------------- blobs
def _fib(nd: int = 32) -> np.ndarray:
    i = np.arange(nd) + 0.5
    phi = np.arccos(1 - 2 * i / nd)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def _components(z: np.ndarray, D: np.ndarray, low: float, peak: float, lev: float, peak_lev: float, min_vox: int):
    """Labels of the voxels with z > low and D >= lev (6-connected) and the ids whose peak z reaches peak and peak D
    peak_lev, with at least min_vox voxels."""
    from scipy import ndimage
    lab, nl = ndimage.label((z > low) & (D >= lev))
    if nl == 0:
        return lab, np.zeros(0, int)
    # the peaks over the labelled voxels only: scipy's maximum sorts every voxel it is given, and the labelled ones
    # are a small share of the box
    at = np.flatnonzero(lab)
    la = lab.reshape(-1)[at]
    cnt = np.bincount(la, minlength=nl + 1)
    idx = np.arange(1, nl + 1)
    pk = np.asarray(ndimage.maximum(z.reshape(-1)[at], la, index=idx))
    pd = np.asarray(ndimage.maximum(D.reshape(-1)[at], la, index=idx))
    ok = np.flatnonzero((pk >= peak) & (pd >= peak_lev) & (cnt[1:] >= min_vox)) + 1
    return lab, ok


def _null_sd(noise: np.ndarray, vox: np.ndarray, targets: np.ndarray, rng, draws: int = 64) -> float:
    """sd of the mean of noise over the voxel set vox ((m, 3) z, y, x) moved to random targets (wrapped)."""
    n = noise.shape[0]
    c = np.round(vox.mean(0)).astype(int)
    rel = vox - c
    if len(rel) > 20000:
        rel = rel[rng.choice(len(rel), 20000, replace=False)]
    t = targets[rng.integers(0, len(targets), draws)]
    vals = []
    for tt in t:
        p = (rel + tt) % n
        vals.append(float(noise[p[:, 0], p[:, 1], p[:, 2]].mean()))
    return float(np.std(vals)) if len(vals) > 2 else float("nan")


def half_test(halfs, s: UnexplainedSettings, env: np.ndarray, min_vox: int, contour: float, log=print):
    """Each half's own blobs, confirmed by the other half (cv z, see the module docstring). halfs: ((z1, D1), (z2,
    D2)). Returns (labels1, ok1, cv1, labels2, ok2, cv2): cv per label id of the half's blobs (dict)."""
    (z1, D1), (z2, D2) = halfs
    rng = np.random.default_rng(0)
    noise = (z1 - z2) / math.sqrt(2.0)
    inside = np.argwhere(env >= 0.5)
    if len(inside) > 200000:
        inside = inside[rng.choice(len(inside), 200000, replace=False)]
    if not len(inside):
        inside = np.argwhere(np.ones_like(env, bool))[::97]
    out = []
    from scipy import ndimage
    for za, Da, zb in ((z1, D1, z2), (z2, D2, z1)):
        lab, ok = _components(za, Da, s.half_threshold, s.half_peak, s.level * contour, s.peak_level * contour,
                              max(1, min_vox // 2))
        cv = {}
        sl = ndimage.find_objects(lab)
        for i in ok:
            sub = sl[i - 1]
            local = lab[sub] == i
            vox = np.argwhere(local) + np.array([x.start for x in sub])
            m = float(zb[sub][local].mean())
            sd = _null_sd(noise, vox, inside, rng)
            cv[int(i)] = m / sd if sd and math.isfinite(sd) and sd > 0 else 0.0
        out += [lab, ok, cv]
    log(f"[unexplained] half-map blobs: {len(out[1])} in half 1 ({sum(v >= s.cv_z for v in out[2].values())} confirmed "
        f"by half 2), {len(out[4])} in half 2 ({sum(v >= s.cv_z for v in out[5].values())} confirmed by half 1)")
    return out


def _pearson(a: np.ndarray, b: np.ndarray):
    if len(a) < 4:
        return None
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum())) * math.sqrt(float((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else None


def find_blobs(z, D, y, env, halfs, model, apix, origin, s: UnexplainedSettings, contour: float, rho_da: float,
               protein_level: float, log=print, info: dict | None = None):
    """The blobs of z (CPU arrays, z y x) with their measures and classes, and the label map (blob number per voxel).
    halfs: ((z1, D1), (z2, D2)) of the half maps or None."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from . import modelgeom as mg
    n = z.shape[0]
    v3 = apix ** 3
    min_vox = max(1, int(math.ceil(s.min_volume_a3 / v3)))
    lab, ok = _components(z, D, s.z_threshold, s.z_peak, s.level * contour, s.peak_level * contour, min_vox)
    if info is not None:                             # (the cap, said: it is applied before the half-map test and the
        info["blob_candidates"] = int(len(ok))       # classes, so the counts cover the listed blobs only)
    if len(ok):
        score = ndimage.sum(z, lab, index=ok)
        ok = ok[np.argsort(-np.asarray(score))][: int(s.max_blobs)]
    halves = halfs is not None
    if halves:
        (z1, _), (z2, _) = halfs
        lab1, ok1, cv1, lab2, ok2, cv2 = half_test(halfs, s, env, min_vox, contour, log=log)
        ok1s, ok2s = set(int(i) for i in ok1), set(int(i) for i in ok2)
    heavy = ~np.isin(model.element.astype(str), ("H", "D"))
    xyz = model.xyz[heavy]
    tree = cKDTree(xyz) if len(xyz) else None
    rr = mg.residues(model)
    res_of = rr["atom_res"][heavy]
    names = model.name.astype(str)[heavy]
    rkey = np.array([f"{c}:{nm}:{num}" for c, nm, num in zip(rr["chain"], rr["name"], rr["num"])])
    dirs = _fib(32)
    o = np.asarray(origin, float)
    sl = ndimage.find_objects(lab)
    blobs = []
    out_lab = np.zeros(z.shape, np.int32)
    for i in ok:
        sub = sl[i - 1]
        local = lab[sub] == i
        lo = np.array([x.start for x in sub])
        vz = np.argwhere(local) + lo                                        # (m, 3) z y x
        zz, dd, yy, ee = z[sub][local], D[sub][local], y[sub][local], env[sub][local]
        xa = o[None] + vz[:, ::-1] * apix                                  # x y z A
        w = np.clip(dd, 0, None).astype(np.float64)
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
        cen = (xa * w[:, None]).sum(0)
        # where to look (Go to blob): the centroid when it lies in the blob, else the blob's voxel nearest it - a curved
        # or hollow blob's centroid falls beside it (a missing two-domain piece's in the gap between its domains)
        cv = np.round((cen - o) / apix).astype(int)[::-1]
        in_blob = bool(((cv >= 0) & (cv < n)).all()) and lab[tuple(cv)] == i
        site = cen if in_blob else xa[int(np.argmin(((xa - cen) ** 2).sum(1)))]
        cov = ((xa - cen).T * w) @ (xa - cen)
        lam = np.sort(np.clip(np.linalg.eigvalsh(cov), 0, None))[::-1]
        L = 2 * np.sqrt(5 * lam) + apix                                    # A (a voxel's width added)
        L1, L2, L3 = (float(x) for x in L)
        shape = "elongated" if L1 >= 2.0 * L2 else ("planar" if L2 >= 2.0 * L3 else "globular")
        vol = float(len(vz) * v3)
        peak = float(zz.max())
        pk = xa[int(np.argmax(zz))]
        rec = dict(volume_a3=round(vol, 1), peak_z=round(peak, 2), mean_z=round(float(zz.mean()), 2),
                   integrated_z=round(float(zz.sum() * v3), 1), centroid=[round(float(c), 2) for c in cen], centroid_vox=[round(float(c), 2) for c in (cen - o) / apix],
                   site_vox=[round(float(c), 2) for c in (site - o) / apix],
                   peak_xyz=[round(float(c), 2) for c in pk], axes_a=[round(L1, 1), round(L2, 1), round(L3, 1)],
                   shape=shape, envelope_mean=round(float(ee.mean()), 3),
                   edge_share=round(float((ee < 0.9).mean()), 3),
                   at_box_edge=bool((vz.min() <= 2) or (vz.max() >= n - 3)))
        # mass: the integrated difference over the scaled model map's integrated density per Da (calibration, deleted
        # pieces of deposited models: 0.9 - 1.8 x their mass at 1.9 - 4 A); and the volume at the reference level at
        # protein density, which undercounts (0.35 - 0.6 x for a deleted domain: the blob's edge lies below it)
        vc = float((dd >= contour).sum() * v3)
        rec["volume_reference_a3"] = round(vc, 1)
        rec["mass_volume_kda"] = round(vc * DA_PER_A3 / 1000, 2)
        integ = float(np.clip(dd, 0, None).sum())
        rec["mass_kda"] = round(integ / rho_da / 1000, 2) if rho_da > 0 else rec["mass_volume_kda"]
        rec["density_ratio"] = round(float(np.median(dd)) / protein_level, 3) if protein_level else None
        if tree is not None:
            dmin, idx = tree.query(xa, k=1)
            j = int(np.argmin(dmin))
            rec["gap_a"] = round(float(dmin[j]), 2)
            far = dmin > FAR_A
            rec["far_share"] = round(float(far.mean()), 3)
            rec["far_mass_kda"] = round(float(np.clip(dd[far], 0, None).sum()) / rho_da / 1000, 2) if rho_da > 0 else None
            rec["median_distance_a"] = round(float(np.median(dmin)), 2)
            dc, ic = tree.query(cen, k=1)
            rec["centroid_atom_a"] = round(float(dc), 2)
            rec["nearest_atom"] = f"{rkey[res_of[idx[j]]]}:{names[idx[j]]}"
            rec["nearest_backbone"] = bool(names[idx[j]] in BACKBONE)
            hits = tree.query_ball_point(xa[:: max(1, len(xa) // 5000)], r=4.5)
            cnt = {}
            for hh in hits:
                for a in hh:
                    cnt[res_of[a]] = cnt.get(res_of[a], 0) + 1
            top = sorted(cnt.items(), key=lambda kv: -kv[1])
            rec["residues"] = [rkey[r] for r, _ in top[:8]] or [rkey[res_of[ic]]]
            rec["chains"] = sorted({str(rr["chain"][r]) for r, _ in top} or {str(rr["chain"][res_of[ic]])})
            near = tree.query_ball_point(cen, r=14.0)
            if near:
                u = xyz[near] - cen
                u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
                rec["burial"] = round(float(((dirs @ u.T) >= math.cos(math.radians(30))).any(1).mean()), 3)
            else:
                rec["burial"] = 0.0
        else:
            rec.update(gap_a=None, centroid_atom_a=None, nearest_atom=None, nearest_backbone=False, residues=[],
                       chains=[], burial=0.0, far_share=1.0, far_mass_kda=rec["mass_kda"], median_distance_a=None)
        # the half maps
        if halves:
            vzd = _dilate_vox(vz, n)
            a1, a2 = z1[vzd[:, 0], vzd[:, 1], vzd[:, 2]], z2[vzd[:, 0], vzd[:, 1], vzd[:, 2]]
            rec["half1_z"] = round(float(z1[vz[:, 0], vz[:, 1], vz[:, 2]].mean()), 2)
            rec["half2_z"] = round(float(z2[vz[:, 0], vz[:, 1], vz[:, 2]].mean()), 2)
            r = _pearson(a1.astype(np.float64), a2.astype(np.float64))
            rec["half_r"] = None if r is None else round(r, 3)
            l1 = set(int(v) for v in np.unique(lab1[vz[:, 0], vz[:, 1], vz[:, 2]])) & ok1s
            l2 = set(int(v) for v in np.unique(lab2[vz[:, 0], vz[:, 1], vz[:, 2]])) & ok2s
            c1 = max((cv1[v] for v in l1), default=0.0)
            c2 = max((cv2[v] for v in l2), default=0.0)
            rec["cv_z1"], rec["cv_z2"] = round(float(c1), 2), round(float(c2), 2)
            # each half must have found a blob here (an empty side read cv 0, which cv_z 0 passed)
            rec["reproducible"] = bool(l1 and l2 and c1 >= s.cv_z and c2 >= s.cv_z)
        else:
            rec.update(half1_z=None, half2_z=None, half_r=None, cv_z1=None, cv_z2=None, reproducible=None)
        rec.update(classify(rec, s))
        rec["_vox"] = vz
        blobs.append(rec)
    # order: reproducible counted blobs by integrated z, then the rest
    def order(b):
        counted = b["class"] not in FLAGGED
        rep = b["reproducible"] is not False
        return (0 if (counted and rep) else 1 if counted else 2, -b["integrated_z"])
    blobs.sort(key=order)
    rank = 0
    for k, b in enumerate(blobs, 1):
        b["id"] = k
        vz = b.pop("_vox")
        out_lab[vz[:, 0], vz[:, 1], vz[:, 2]] = k
        b["counted"] = b["class"] not in FLAGGED
        if b["counted"] and b["reproducible"] is not False:
            rank += 1
            b["rank"] = rank
        else:
            b["rank"] = None
    log(f"[unexplained] {len(blobs)} blobs (z > {s.z_threshold} and >= {s.level:g} x reference, peak z >= {s.z_peak} and "
        f">= {s.peak_level:g} x reference, >= {s.min_volume_a3:g} A^3): "
        f"{rank} counted, " + ("reproducible" if halves else "untested: no half maps"))
    return blobs, out_lab


def _dilate_vox(vz: np.ndarray, n: int) -> np.ndarray:
    off = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    p = (vz[:, None] + off[None]).reshape(-1, 3)
    p = p[((p >= 0) & (p < n)).all(1)]
    return np.unique(p, axis=0)


def classify(b: dict, s: UnexplainedSettings) -> dict:
    """The class of a blob (module docstring) and a short reason."""
    L1, L2, _ = b["axes_a"]
    vol = b["volume_a3"]
    if b["envelope_mean"] < 0.5:
        return dict(**{"class": "solvent"}, why="mostly outside the particle envelope")
    if b["edge_share"] > 0.3 or b["at_box_edge"]:
        return dict(**{"class": "edge"}, why="at the envelope's edge" if not b["at_box_edge"] else "touches the box")
    if b["mass_kda"] >= s.large_kda:
        md = b.get("median_distance_a")
        if md is None or md >= s.away_a:
            return dict(**{"class": "large"}, why=f"{b['mass_kda']:.0f} kDa, its median voxel "
                                                   f"{'far' if md is None else f'{md:.1f} A'} from the model: a missing "
                                                   f"domain or subunit")
        return dict(**{"class": "along the model"}, why=f"{b['mass_kda']:.0f} kDa on and beside the model (median voxel "
                                                         f"{md:.1f} A from an atom): unmodelled loops, termini or side "
                                                         f"chains, or misfit")
    if L1 >= 15.0 and L1 >= 2.0 * L2:
        dr = b.get("density_ratio") or 0
        like = ("helix-like" if 6.0 <= L2 <= 14.0 else "duplex width" if 16.0 <= L2 <= 26.0 and dr >= 1.2
                else "thin" if L2 < 6.0 else "")
        return dict(**{"class": "elongated"}, like=like,
                    why=f"{L1:.0f} x {L2:.0f} A" + (f", {like}" if like else ""))
    gap = b.get("gap_a")
    if s.ligand_min_a3 <= vol <= s.ligand_max_a3 and b.get("burial", 0) >= 0.5 and (b.get("centroid_atom_a") or 0) >= 2.5:
        return dict(**{"class": "ligand"}, why=f"{vol:.0f} A^3 in a pocket (burial {b['burial']:.2f})")
    if vol < 600.0 and gap is not None and gap <= 2.0:
        part = "backbone" if b.get("nearest_backbone") else "side chain"
        return dict(**{"class": "side chain / misfit"}, near=part, why=f"beside {b.get('nearest_atom')} ({part})")
    return dict(**{"class": "other"}, why="")


# ------------------------------------------------------------------------------------------------- files
CSV_COLS = ("id", "rank", "class", "reproducible", "counted", "volume_a3", "mass_kda", "mass_volume_kda", "median_distance_a", "far_share", "far_mass_kda", "peak_z",
            "mean_z", "integrated_z", "half1_z", "half2_z", "half_r", "cv_z1", "cv_z2", "shape", "axes_a", "centroid",
            "gap_a", "centroid_atom_a", "nearest_atom", "residues", "chains", "burial", "density_ratio",
            "envelope_mean", "edge_share", "why")


def write_csv(path: str, blobs: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for b in blobs:
            row = []
            for c in CSV_COLS:
                v = b.get(c)
                row.append(" ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else ("" if v is None else v))
            w.writerow(row)


def write_cmm(path: str, blobs: list, only_counted: bool = False):
    """Markers at the blobs' centroids (ChimeraX .cmm), coloured by class, radius ~ half the blob's width."""
    lines = ['<marker_set name="unexplained density">']
    for b in blobs:
        if only_counted and not b["counted"]:
            continue
        c = CLASS_COLOURS.get(b["class"], "#ffffff")
        r, g, bl = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        x, y, zz = b["centroid"]
        rad = max(1.5, min(12.0, b["axes_a"][1] / 2))
        lines.append(f'<marker id="{b["id"]}" x="{x}" y="{y}" z="{zz}" r="{r:.3f}" g="{g:.3f}" b="{bl:.3f}" '
                     f'radius="{rad:.2f}" note="{b["id"]} {b["class"]}"/>')
    lines.append("</marker_set>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_cxc(path: str, map_file: str, model_file: str, z_file: str, cmm_file: str, labels_file: str, level: float):
    """A ChimeraX script (paths relative to its own folder where they lie under it): the map, the model, the z map at
    `level` coloured near the blob markers by class, and the label map hidden."""
    d = os.path.dirname(os.path.abspath(path))

    def rel(p):
        p = os.path.abspath(p)
        return os.path.relpath(p, d) if p.startswith(d + os.sep) else p
    cmds = ["close", f"open {rel(map_file)}", f"open {rel(model_file)}", f"open {rel(z_file)}",
            f"open {rel(cmm_file)}", f"open {rel(labels_file)}",
            "volume #1 style mesh transparency 0.7 color #9a9a9a", "cartoon #2", "hide #2 atoms", "color #2 #c8c8c8",
            f"volume #3 level {level:.2f} style surface", "color zone #3 near #4 distance 8",
            "volume #5 hide", "view #4", "# blob numbers: hover the markers (#4); blobs.csv lists them"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(cmds) + "\n")


def _write_map(path: str, v: np.ndarray, apix: float, origin, mode=np.float32):
    import mrcfile
    tmp = path + f".tmp{os.getpid()}"
    with mrcfile.new(tmp, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(v.astype(mode)))
        m.voxel_size = apix
        m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in origin)
    pathmap.replace(tmp, path)


def write_outputs(out, r: dict, apix: float, origin, model, map_file: str, model_file: str, s: UnexplainedSettings,
                  extra: dict | None = None) -> dict:
    """The files (module docstring) into folder out (a str) or through a Job's out(). Returns the file paths."""
    from . import modelval as mv
    P = out.out if hasattr(out, "out") else (lambda name: os.path.join(out, name))
    files = dict(difference=P("difference.mrc"), z=P("difference_z.mrc"), labels=P("blob_labels.mrc"),
                 mask=P("blob_mask.mrc"), csv=P("blobs.csv"), json=P("blobs.json"), cmm=P("blobs.cmm"),
                 cxc=P("unexplained.cxc"))
    _write_map(files["difference"], r["D"], apix, origin)
    _write_map(files["z"], r["z"], apix, origin)
    lab = r["labels"]
    _write_map(files["labels"], lab, apix, origin, np.int16)
    keep = np.zeros(len(r["blobs"]) + 1, bool)
    for b in r["blobs"]:
        keep[b["id"]] = b["rank"] is not None and b.get("reproducible") is True    # (untested blobs: not)
    _write_map(files["mask"], keep[lab], apix, origin, np.int8)
    if s.write_halves and r["z1"] is not None:
        files["z_half1"], files["z_half2"] = P("difference_z_half1.mrc"), P("difference_z_half2.mrc")
        _write_map(files["z_half1"], r["z1"], apix, origin)
        _write_map(files["z_half2"], r["z2"], apix, origin)
    write_csv(files["csv"], r["blobs"])
    write_cmm(files["cmm"], r["blobs"])
    if model_file is None or not os.path.exists(model_file):
        model_file = P("model.cif")
        mv.write_cif(model_file, model)
    write_cxc(files["cxc"], map_file or files["difference"], model_file, files["z"], files["cmm"], files["labels"],
              s.z_threshold)
    d = dict(blobs=r["blobs"], stats=r["stats"], settings=params_of(s), classes=CLASS_COLOURS, definitions=DEFINITIONS,
             **(extra or {}))
    with open(files["json"], "w", encoding="utf-8") as f:
        json.dump(_jsonable(d), f)
    return files


DEFINITIONS = dict(
    z="difference (map - scaled model map) over the local noise sd of the half maps' mean",
    integrated_z="sum of z over the blob's voxels x the voxel volume (A^3): the ranking score",
    # (deleted pieces of deposited models read 0.9 - 1.8 x their mass at 1.9 - 4 A; mass_volume_kda 0.35 - 0.6 x for
    # a deleted domain)
    mass_kda="the blob's integrated difference over the scaled model map's integrated density per Da: an estimate of "
             "the missing mass",
    mass_volume_kda="the blob's voxels at or above the reference level at protein density (1.23 A^3 / Da): a lower "
                    "bound of the missing mass",
    far_share="share of the blob's voxels more than 6 A from any model atom",
    cv_z="a half map's own blob, the other half's mean z over its voxels over the sd of such means at random places "
         "in the particle (the halves' pure noise); the halves share smooth noise and scale estimates, so the test is "
         "not independent",
    half_r="correlation of the two halves' difference maps in the blob dilated by one voxel (biased by the blob's "
           "selection on their sum; not used by the rule)",
    reproducible="both halves find the blob and the other half confirms each (cv_z1 and cv_z2 >= cv_z)",
    burial="share of 32 directions from the centroid with a model atom within 14 A in a 30 degree cone",
    density_ratio="median difference in the blob over the scaled model map's median at the model's atoms",
    median_distance_a="median distance of the blob's voxels from the nearest model atom",
    gap_a="distance from the blob's nearest voxel to the nearest model atom",
)


def _jsonable(o):
    from .modelval import _jsonable as j
    return j(o)


# ------------------------------------------------------------------------------------------------- the job
BOTH_MODELS = ("Find unexplained density: give the model job or the model (a PDB id or a .pdb / .cif file), not both - "
               "one model is analysed, and the file was left unused beside the job's model")
MODEL_INPUTS = MODEL_JOBS          # (jobrules; ligandreport.MODEL_INPUTS)


def unexplained_job(project: Project, model_job=None, map_job=None, s: UnexplainedSettings | None = None,
                    label: str = "") -> Job:
    from .modelval import is_alphafold_id, is_pdb_id
    s = s or UnexplainedSettings()
    if model_job in (None, "", 0) and not s.model:
        raise ValueError("Find unexplained density: give a model job (Fit model, Refine model, Validate model) or the "
                         "model (a PDB id or a .pdb / .cif file) with the map input")
    if s.model and map_job in (None, "", 0):
        raise ValueError("Find unexplained density: a model given by its id or file needs the map input")
    if s.model and model_job not in (None, "", 0):
        raise ValueError(BOTH_MODELS)
    if not 1.5 <= float(s.z_threshold) <= float(s.z_peak) <= 20:
        raise ValueError("z_threshold / z_peak: 1.5 <= z_threshold <= z_peak <= 20")
    if not 1 <= int(s.bands) <= 16:
        raise ValueError("bands: 1 - 16")
    if s.scale not in ("amplitude", "lsq"):
        raise ValueError(f"scale {s.scale!r}: amplitude or lsq")
    params, ins = params_of(s), []
    if model_job not in (None, "", 0):
        mj = project.job(model_job)
        if mj.type not in MODEL_INPUTS:
            raise ValueError(f"Find unexplained density: {mj.name} is a {mj.type}; models are "
                             f"{', '.join(MODEL_INPUTS)} jobs")
        params["model_job"] = mj.id                  # (the input: rerun / copy rebuild make()'s arguments from it)
        params["models"] = [mj.id]                   # (ligandreport.resolve_pairs reads this)
        ins.append(mj)
    if map_job not in (None, "", 0):
        from .jobinputs import need, parse_ref
        j = need(project, map_job, who="UnexplainedDensity")
        k = parse_ref(map_job)[1]
        params["map"] = f"{j.id}:{k}" if k else j.id
        ins.append(j)
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) or is_alphafold_id(m) else os.path.splitext(os.path.basename(m))[0]) if m \
        else f"model{params['models'][0]:03d}"
    return project.new_job("UnexplainedDensity", params, ins, label or tag)


class _PairSettings:
    """What ligandreport.load_pair reads of its settings."""
    def __init__(self, s: UnexplainedSettings):
        self.use_sharpened = False
        self.resolution_a = s.resolution_a
        self.contour = 0.0
        self.cls = s.cls
        self.models = ()
        self.model = s.model


def _map_mask(project: Project, pair: dict, shape) -> tuple:
    """The envelope: the map job's mask (path, array) when it has one on the map's grid, else (None, None)."""
    if pair.get("map_path") or pair.get("map") in (None, "", 0):
        return None, None
    from .jobinputs import map_paths, parse_ref
    from .voltools import _read
    jr, k = parse_ref(pair["map"])
    p = map_paths(project.job(jr), int(k or pair.get("cls") or 0), project).get("mask")
    if not p:
        return None, None
    v, _ = _read(p)
    if v.shape != tuple(shape):
        return None, None
    if pair.get("flipped"):                          # (load_pair mirrored the map and half maps)
        from .voltools import flip_hand
        v = np.asarray(flip_hand(v))
    return p, v


@logged
def run_unexplained(project: Project, job, log=print) -> dict:
    from .ligandreport import load_pair, resolve_pairs
    job = project.job(job)
    s = settings_of(job, UnexplainedSettings)
    t0 = time.time()
    ps = _PairSettings(s)
    mids = job.params.get("models") or ([job.params["model_job"]] if job.params.get("model_job") else [])
    if mids and str(s.model or "").strip():       # (a queued job edited to name both, or one made before the refusal)
        raise ValueError(BOTH_MODELS)
    if mids:
        ps.models = tuple(mids)
        job.params["models"] = list(mids)
    pairs = resolve_pairs(project, job, ps)
    if not pairs:
        raise ValueError("Find unexplained density: no model")
    pair = pairs[0]
    over = []
    if job.params.get("map") not in (None, "", 0) and pair.get("model_job") is not None and \
            str(pair.get("map")) != str(job.params["map"]):
        # the map input chosen with a model job: that map (its half maps, mask, local resolution) in place of the one
        # the model job names - the model must sit in its frame
        over.append(f"the map input ({job.params['map']}) is used instead of the model job's map ({pair.get('map') or pair.get('map_path')}); "
                    f"the model must sit in its frame")
        pair = dict(pair, map=job.params["map"], map_path="", cls=int(s.cls or 0), flipped=False, origin_a=None,
                    resolution_a=0.0)
    log(f"[unexplained] {pair['label']}: {os.path.basename(pair['model_path'])}")
    ctx = load_pair(project, pair, ps, log=log)
    warnings = over + list(ctx["notes"])
    if ctx["half1"] is None:
        warnings.append("the map job has no half maps: no half-map test - every blob is unconfirmed")
    mpath, env = _map_mask(project, pair, ctx["map"].shape)
    if env is None:
        warnings.append("the map job has no mask: the particle envelope is an automatic mask of the map")
    r = analyse(ctx["map"], ctx["half1"], ctx["half2"], ctx["model"], ctx["apix"], ctx["origin"], ctx["resolution"],
                ctx["localres"], env, s, log=log)
    if int(r["stats"].get("blob_candidates") or 0) > int(s.max_blobs):
        warnings.append(f"{r['stats']['blob_candidates']} candidate blobs, the {int(s.max_blobs)} of highest integrated "
                        f"z kept (max_blobs) before the half-map test and the classes: the counts cover those only")
    if s.local_filter and ctx["localres"] is None:
        warnings.append("no local-resolution map on the map's grid: the difference is low-passed to the global "
                        "resolution")
    extra = dict(model=project.rel(pair["model_path"]) if str(pair["model_path"]).startswith(str(project.root))
                 else pair["model_path"], map=project.rel(ctx["map_source"]), map_name=ctx["map_name"],
                 mask=project.rel(mpath) if mpath else None, localres=ctx["localres_src"], label=pair["label"],
                 warnings=warnings)
    map_file = ctx["map_source"]
    if pair.get("flipped"):                          # (the ChimeraX script opens the map the model sits in: mirrored)
        map_file = job.out("map_mirrored.mrc")
        _write_map(map_file, ctx["map"], ctx["apix"], ctx["origin"])
    files = write_outputs(job, r, ctx["apix"], ctx["origin"], ctx["model"], map_file, pair["model_path"], s, extra)
    from .modelval import write_trace
    write_trace(job.out("model_trace.json"), ctx["model"], ctx["apix"], ctx["origin"],
                pathmap.rel(files["z"], project.root))
    summ = summary(r, warnings, time.time() - t0)
    project.set_status(job, "finished", _jsonable(summ))
    return summ


def summary(r: dict, warnings: list, seconds: float) -> dict:
    B = r["blobs"]
    counted = [b for b in B if b["rank"] is not None]
    by = {}
    for b in counted:
        by[b["class"]] = by.get(b["class"], 0) + 1
    # reproducible: confirmed by both half maps (True). Without half maps every counted blob is ranked but untested
    # (reproducible None): counted apart, never as reproducible
    return dict(blobs=len(B), reproducible=sum(b["reproducible"] is True for b in counted),
                untested=sum(b["reproducible"] is None for b in counted), flagged=sum(not b["counted"] for b in B),
                not_reproducible=sum(b["counted"] and b["reproducible"] is False for b in B),
                by_class=by, large_kda=[b["mass_kda"] for b in counted if b["class"] == "large"],
                table=[{k: b.get(k) for k in ("rank", "id", "class", "volume_a3", "mass_kda", "peak_z", "integrated_z",
                                               "cv_z1", "cv_z2", "residues", "why")} | {"residues": (b.get("residues") or [])[:3]}
                       for b in counted[:30]],
                resolution_a=r["stats"]["resolution_a"], stats=r["stats"], warnings=warnings, seconds=round(seconds, 1))


def key(s: dict) -> str:
    if "reproducible" not in s:
        return ""
    by = s.get("by_class") or {}
    st = s.get("stats") or {}
    if "untested" in s:
        untested = bool(s["untested"]) and not s["reproducible"]
    else:                                            # (a summary written before: its stats say whether halves were tested)
        untested = not st.get("half_test", bool(st.get("half_scale_bands")))
    n = s.get("untested") if "untested" in s else s["reproducible"]
    what = f"{n} blobs, untested (no half maps)" if untested else f"{s['reproducible']} reproducible blobs"
    return what + (" (" + ", ".join(f"{v} {k}" for k, v in by.items()) + ")" if by else "")


# ------------------------------------------------------------------------------------------------- job report section
def report_section(project: Project, j: Job, s: dict) -> dict | None:
    """The jobreport section of a Find unexplained density job (a pure read of its blobs.json)."""
    from .jobreport import NA, _kv, _rel, _sec, _table, fmt
    if j.type != "UnexplainedDensity":
        return None
    p = j.find("blobs.json")
    if not p:
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    src = _rel(project, p)

    def v(x):
        return NA if x is None else fmt(x)
    B = [b for b in d.get("blobs") or [] if b.get("rank") is not None]
    untested = any(b.get("reproducible") is None for b in B)        # (no half maps: ranked, not confirmed)
    rows = [[str(b["rank"]), b["class"], v(b["volume_a3"]), v(b.get("mass_kda")), v(b["peak_z"]), v(b["integrated_z"]),
             v(b.get("cv_z1")), v(b.get("cv_z2")), ", ".join((b.get("residues") or [])[:3]) or NA] for b in B[:40]]
    st = d.get("stats") or {}
    blocks = [_table(["Rank", "Class", "Volume (Å³)", "Mass (kDa)", "Peak z", "Integrated z", "cv z 1", "cv z 2",
                      "Nearest residues"], rows, src=src,
                     title="Unexplained density, not tested on half maps" if untested
                     else "Reproducible unexplained density",
                     num_cols=(2, 3, 4, 5, 6, 7),
                     note=("Blobs of the map minus the scaled model map; the map job has no half maps, so none was "
                           "tested for reproducibility." if untested else
                           "Blobs of the map minus the scaled model map found in each half map and confirmed by the "
                           "other half (cv z; the halves share smooth noise and scale estimates, so the test is not "
                           "independent).") + " Mass: the blob's integrated difference over the "
                          "scaled model map's density per Da. Every blob, with the flagged (solvent, mask edge) and unconfirmed ones, is in "
                          "blobs.csv.")]
    blocks.append(_kv([(k.replace("_", " "), fmt(x) if not isinstance(x, list) else ", ".join(fmt(y) for y in x))
                       for k, x in st.items() if k in ("resolution_a", "difference_of", "noise", "noise_sd_median",
                                                       "scale_bands", "scale_r2", "reference_level", "local_filter")],
                      src=src, title="Difference map"))
    return _sec("unexplained", "Unexplained density", *blocks)


def spec():
    """The UnexplainedDensity entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("UnexplainedDensity", "density of the map that the atomic model does not explain: the map minus the "
                   "model map scaled per resolution band in the model mask, low-passed to the local resolution, in "
                   "units of the half maps' noise; its blobs with volume, z, shape, nearest residues, a mass estimate "
                   "and a class (side chain / misfit, ligand, elongated, large, edge, solvent), each tested on the two "
                   "half maps",
                   UnexplainedSettings,
                   (Input("model_job", MODEL_INPUTS, optional=True,
                          doc="the model job (a fit, refinement or validation) with the map it sits in"),
                    Input("map", (), optional=True, kind="map",
                          doc="the map (with half maps, mask and local resolution) when not the model job's own")),
                   unexplained_job, run_unexplained, key=key, holds=())


# ------------------------------------------------------------------------------------------------- files, no project
def main(argv=None):
    """python -m celeris.unexplained --half1 H1 --half2 H2 [--map M] --model X.cif --resolution R [--mask M]
    [--localres L] --out DIR [settings as key=value]"""
    import argparse
    from . import modelval as mv
    from .ligandreport import cube_origin, one_conformer
    from .voltools import _read
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--map")
    ap.add_argument("--half1")
    ap.add_argument("--half2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--resolution", type=float, required=True)
    ap.add_argument("--mask")
    ap.add_argument("--localres")
    ap.add_argument("--out", required=True)
    ap.add_argument("--origin", help="x,y,z A (default: the map file's header)")
    ap.add_argument("set", nargs="*", help="settings: key=value")
    a = ap.parse_args(argv)
    from .jobspec import coerce
    vals = dict(x.split("=", 1) for x in a.set)
    s = UnexplainedSettings(**coerce(UnexplainedSettings, vals)) if vals else UnexplainedSettings()
    os.makedirs(a.out, exist_ok=True)
    ref = a.map or a.half1
    full = _read(a.map)[0] if a.map else None
    h1 = _read(a.half1)[0] if a.half1 else None
    h2 = _read(a.half2)[0] if a.half2 else None
    v, apix = _read(ref)
    n = v.shape[0]
    origin = np.array([float(x) for x in a.origin.split(",")]) if a.origin else cube_origin(ref, apix, n)
    env = _read(a.mask)[0] if a.mask else None
    lr = _read(a.localres)[0] if a.localres else None
    m = one_conformer(mv.read_model(a.model))
    r = analyse(full, h1, h2, m, apix, origin, a.resolution, lr, env, s)
    files = write_outputs(a.out, r, apix, origin, m, ref, a.model, s,
                          dict(model=a.model, map=ref, mask=a.mask, localres=a.localres))
    for b in [b for b in r["blobs"] if b["rank"] is not None][:25]:
        print(f"{b['rank']:3d} {b['class']:20s} {b['volume_a3']:9.0f} A^3 {b['mass_kda']:7.1f} kDa peak {b['peak_z']:5.1f} "
              f"int {b['integrated_z']:9.0f} cv {b['cv_z1']},{b['cv_z2']} {', '.join(b['residues'][:3])}")
    print(json.dumps(r["stats"]))
    print(json.dumps(files))


if __name__ == "__main__":
    main()
