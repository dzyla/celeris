# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Numbers behind the 3D figures, written next to them so a result can be checked without the figure.

    angular_stats     how viewing directions cover the sphere and Fourier space: occupied directions, share of the
                      busiest 10%, and the sampling compensation factor SCF (Baldwin & Lyumkis 2020): each view fills
                      the central plane perpendicular to it, S(k) = how many planes pass through Fourier direction k,
                      SCF = 1 / (<S> <1/S>) over the sphere - 1 for uniform sampling, towards 0 when some directions
                      of Fourier space are barely sampled (smeared map). Symmetry copies of each view count.
    write_fsc         FSC curves as <stem>.json (all curves), <stem>.star (RELION data_fsc labels) and <stem>.xml
                      (EMDB deposition format, the curve the resolution is read from).
    orientation_change  angle between two sets of orientations (smallest over symmetry-equivalent poses).
    write_angdist_bild  angular distribution as a BILD file (RELION's run_angdist.bild): one cylinder per direction
                      bin, out from the particle's surface, length and colour (blue -> red) by its particle count; it
                      opens in ChimeraX / Chimera on top of the job's map (same box, centred).
    directional_fsc_3d  conical FSC of two half maps (3DFSC, Tan et al. 2017): per-cone resolution over ~300
                      directions (20 deg cones), sphericity of the resolution surface and cryoSPARC's cFAR;
                      write_directional_fsc adds the 3DFSC volume, a JSON file and the figure. Half maps of a
                      symmetric refinement are symmetrised, so this is the anisotropy of the map, not of the views.
                      Synthetic 30 deg missing cone: sphericity 0.96 -> 0.89, cFAR 0.89 -> 0.49. INX-6 Refine3D (C8,
                      "narrow range of views" warning): 3.62-3.87 A, sphericity 0.993, cFAR 0.95 - isotropic;
                      beta-gal (D2): 2.76-3.36 A, sphericity 0.973, cFAR 0.87 (worst along x). (These cFAR values are
                      the earlier unweighted area to Nyquist, not cfar_of's definition.)
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import textwrap
import threading
from xml.sax.saxutils import escape

import numpy as np
import torch

from . import gpu
from .maputil import conditioned, fsc_crossing, write_mrc
from .plotstyle import T, grid_y, note, report_figure, res_axis, themed, title, warnings_text

try:
    from ._cpu import nearest_cones as _nearest_cones
except ImportError:
    _nearest_cones = None


def _fibonacci(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    ph = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


def scf(directions: torch.Tensor, ops: torch.Tensor | None = None, n_k: int = 2000, width_deg: float = 2.0,
        n_max: int = 20000, seed: int = 0) -> tuple[float, float]:
    """(SCF, fraction of Fourier directions with almost no sampling). directions: (n, 3) unit viewing directions in the
    map frame; ops: symmetry operators (S, 3, 3), applied as d @ S."""
    d = torch.as_tensor(directions, dtype=torch.float32)
    if len(d) > n_max:
        d = d[torch.randperm(len(d), generator=torch.Generator().manual_seed(seed))[:n_max]]
    if ops is not None and len(ops) > 1:
        d = (d[:, None, None, :] @ torch.as_tensor(ops, dtype=torch.float32)[None]).reshape(-1, 3)
    dev = gpu.default()
    d = d.to(dev)
    k = torch.as_tensor(_fibonacci(n_k), dtype=torch.float32, device=dev)
    eps = math.sin(math.radians(width_deg))
    S = torch.zeros(n_k, device=dev)
    for i in range(0, len(d), 8192):
        S += ((k @ d[i:i + 8192].T).abs() < eps).float().sum(1)
    S = S / (len(d) * eps)                      # 1 everywhere for a uniform distribution
    floor = 0.02
    empty = float((S < floor).float().mean())
    Sc = S.clamp_min(floor)
    return float(1.0 / (Sc.mean() * (1.0 / Sc).mean())), empty


# angular_stats' wrong-map clause: fewer than this share of directions occupied AND the busiest 10 % of them holding more
# than VIEWS_WRONG_TOP of the particles. EMPIAR panel re-run (records/benchmarks/panel-rerun.md,
# every scored Refine3D map, right / wrong by the docked deposited model): 9 of 233 wrong maps below it (EMPIAR-10345 from
# three 2D classes of one view family: 8.5 % occupied, 99.4 % in the busiest 10 %; reported 9.2 A, 31 A against the
# model), 0 of 188 right maps (lowest 0.32 occupied, highest 0.85 in the busiest 10 %; CB1-Gi in a micelle 0.28 / 0.74).
VIEWS_WRONG_OCC = 0.15
VIEWS_WRONG_TOP = 0.9


def angular_stats(A: torch.Tensor, sym: str = "C1") -> dict:
    """Coverage numbers of orientations A (n, 3, 3) (viewing direction = third row) with symmetry sym."""
    from .abinitio import symmetry_ops, view_coverage
    A = torch.as_tensor(A).float().cpu()
    ops = symmetry_ops(sym)
    out = view_coverage(A, sym)
    s, empty = scf(A[:, 2, :], ops)
    out.update(scf=round(s, 3), fourier_unsampled=round(empty, 4))
    w = []
    if out["occupied"] < VIEWS_WRONG_OCC and out["top10_share"] > VIEWS_WRONG_TOP:     # (one warning, the stronger)
        w.append(f"narrow range of views: the map may be wrong - {out['top10_share'] * 100:.0f}% of the particles are "
                 f"in the busiest 10% of directions and {out['occupied'] * 100:.0f}% are occupied at all, so the map is "
                 "fixed only across those views and "
                 "its shape along the others is not measured; its half maps agree regardless. Check it against the "
                 "2D class averages or a known structure; choose 2D classes of more views (or tilt the grid)")
    elif out["occupied"] < 0.3 or out["top10_share"] > 0.6:
        w.append(f"narrow range of views: {out['occupied'] * 100:.0f}% of directions occupied, busiest 10% hold "
                 f"{out['top10_share'] * 100:.0f}% of the particles")
    if s < 0.5 or empty > 0.01:
        w.append(f"uneven Fourier sampling (SCF {s:.2f}, {empty * 100:.1f}% of directions almost empty): the map is "
                 "smeared along the missing directions whatever its FSC says")
    out["warnings"] = w
    return out


def orientation_change(A0: torch.Tensor, A1: torch.Tensor, sym: str = "C1") -> np.ndarray:
    """Angle (degrees) between orientations A0 and A1 (n, 3, 3), smallest over the symmetry-equivalent poses of A1."""
    from .abinitio import symmetry_ops
    A0, A1 = torch.as_tensor(A0).float().cpu(), torch.as_tensor(A1).float().cpu()
    ops = symmetry_ops(sym).float()
    best = torch.full((len(A0),), 180.0)
    for i in range(0, len(A0), 50000):
        a0, a1 = A0[i:i + 50000], A1[i:i + 50000]
        Q = a0.transpose(1, 2)[:, None] @ (a1[:, None] @ ops[None])
        tr = Q.diagonal(dim1=-2, dim2=-1).sum(-1)
        best[i:i + 50000] = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))).min(1).values
    return best.numpy()


def angular_histogram(rot: np.ndarray, tilt: np.ndarray, nlon: int = 72, nlat: int = 36) -> dict:
    """Particles per equal-area bin (rot x cos(tilt): angdist.histogram), as written to views.json."""
    from .angdist import counts_list, histogram
    H, le, ze = histogram(rot, tilt, nlon, nlat)       # (a particle at a pole: equal shares of its row - fractions)
    return dict(rot_edges_deg=le.round(2).tolist(), cos_tilt_edges=ze.round(4).tolist(), counts=counts_list(H))


def write_angdist_bild(path: str, rot, tilt, box_a: float, radius_a: float, n_bins: int = 3000,
                       max_len_frac: float = 0.3, width_frac: float = 0.02) -> int:
    """Angular distribution as RELION writes it (BILD) for ChimeraX / Chimera: the viewing directions (RELION rot / tilt,
    direction (cos rot sin tilt, sin rot sin tilt, cos tilt)) counted in n_bins near-equal-area bins (Fibonacci
    sphere, ~3.7 deg apart for 3000); per occupied bin a cylinder from radius_a to radius_a (1 + max_len_frac x
    count / max count), coloured blue (few) -> red (most), centred on a box of box_a A (the map's, origin at its
    corner, as ChimeraX places the .mrc). Returns the number of occupied bins."""
    rt, tt = np.deg2rad(np.asarray(rot, float)), np.deg2rad(np.asarray(tilt, float))
    d = np.stack([np.cos(rt) * np.sin(tt), np.sin(rt) * np.sin(tt), np.cos(tt)], 1).astype(np.float32)
    bins = _fibonacci(n_bins).astype(np.float32)
    idx = np.concatenate([np.argmax(d[i:i + 20000] @ bins.T, 1) for i in range(0, len(d), 20000)]) if len(d) else \
        np.zeros(0, int)
    cnt = np.bincount(idx, minlength=n_bins)
    occ = np.flatnonzero(cnt)
    c = box_a / 2
    top = max(int(cnt.max()) if len(occ) else 1, 1)
    width = max(width_frac * radius_a, 0.5)
    with open(path, "w", encoding="utf-8") as f:
        for b in occ:
            w = cnt[b] / top
            r0, r1 = radius_a, radius_a * (1 + max_len_frac * w)
            x0, y0, z0 = c + r0 * bins[b]
            x1, y1, z1 = c + r1 * bins[b]
            f.write(f".color {w:.3f} 0 {1 - w:.3f}\n"
                    f".cylinder {x0:.2f} {y0:.2f} {z0:.2f} {x1:.2f} {y1:.2f} {z1:.2f} {width:.2f}\n")
    return len(occ)


def particle_radius(mask, apix: float, box_a: float) -> float:
    """Radius (A) for the angular-distribution cylinders: the farthest voxel of a (solvent) mask > 0.5 from the box
    centre, else 0.35 x the box."""
    if mask is None:
        return 0.35 * box_a
    if torch.is_tensor(mask):
        m = mask.detach().cpu()
    else:
        a = np.asarray(mask, dtype=np.float32)
        m = torch.from_numpy(a.copy() if not a.flags.writeable or min(a.strides) < 0 else a)
    if not m.numel():
        return 0.35 * box_a

    # Within a row, only the farthest occupied x can set the radius.
    # Reduce bounded slabs instead of listing all occupied coordinates.
    nz, ny, nx = m.shape
    d2 = (torch.arange(max(m.shape), device="cpu") - (nz - 1) / 2).square()
    best = d2.new_tensor(-1.)
    depth = max(1, (4 << 20) // (ny * nx))
    for z in range(0, nz, depth):
        inside = m[z:z + depth].float() > 0.5
        x2 = torch.where(inside, d2[:nx], -1.).amax(dim=2)
        r2 = x2 + d2[:ny] + d2[z:min(nz, z + depth), None]
        best = torch.maximum(best, torch.where(x2 >= 0, r2, -1.).max())
    return float(best.sqrt()) * apix if best >= 0 else 0.35 * box_a


def write_views(path: str, rot, tilt, stats: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(stats, **angular_histogram(rot, tilt)), f)


_STAR = {"corrected": "rlnFourierShellCorrelationCorrected", "unmasked": "rlnFourierShellCorrelationUnmaskedMaps",
         "masked": "rlnFourierShellCorrelationMaskedMaps", "tight": "rlnFourierShellCorrelationMaskedMaps",
         "randomised": "rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps",
         "particle": "rlnFourierShellCorrelationParticleMaskFraction"}


def write_fsc(stem: str, curves: dict, box_a: float, resolution_a: float | None = None, main: str | None = None,
              title: str = "", extra: dict | None = None):
    """curves: name -> FSC per shell (shell i = i / box_a 1/A). Names in _STAR get RELION labels in the .star file
    ('corrected', 'unmasked', 'masked', 'randomised'); every curve goes to the .json; main (default: the first) goes
    to the EMDB .xml."""
    names = list(curves)
    n = min(len(np.asarray(c)) for c in curves.values())
    shell = np.arange(n)
    k = shell / box_a
    ang = np.where(shell > 0, box_a / np.maximum(shell, 1), np.inf)
    cur = {nm: np.asarray(curves[nm], float)[:n] for nm in names}
    main = main or names[0]
    from .maputil import FSC_RULE
    meta = dict(title=title, box_a=round(box_a, 4), shells=int(n), resolution_a=resolution_a, main_curve=main,
                fsc_rule=FSC_RULE, **(extra or {}))
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(meta, spatial_frequency_inv_a=k.round(6).tolist(),
                       resolution_a_per_shell=[None if not np.isfinite(a) else round(float(a), 3) for a in ang],
                       curves={nm: [None if np.isnan(x) else x for x in cur[nm].round(5).tolist()] for nm in names}),
                  f, indent=None)
    cur = {nm: np.nan_to_num(c, nan=0.0) for nm, c in cur.items()}   # no content in a shell: FSC 0 (star / xml)
    lab, seen = [], set()
    for nm in names:                         # one column per RELION label ('tight' = 'masked')
        if nm in _STAR and _STAR[nm] not in seen:
            lab.append(nm)
            seen.add(_STAR[nm])
    with open(stem + ".star", "w", encoding="utf-8") as f:
        f.write("# written by celeris\n\ndata_general\n\n")
        if resolution_a:
            f.write(f"_rlnFinalResolution {resolution_a:.4f}\n")
        f.write("\ndata_fsc\n\nloop_\n_rlnSpectralIndex #1\n_rlnResolution #2\n_rlnAngstromResolution #3\n")
        for i, nm in enumerate(lab):
            f.write(f"_{_STAR[nm]} #{i + 4}\n")
        for i in range(n):
            a = 999.0 if not np.isfinite(ang[i]) else ang[i]
            f.write(f"{i:6d} {k[i]:.6f} {a:10.4f} " + " ".join(f"{cur[nm][i]:9.5f}" for nm in lab) + "\n")
    with open(stem + ".xml", "w", encoding="utf-8") as f:
        f.write(f'<fsc title="{escape(title or main)}" xaxis="Resolution (A-1)" yaxis="Correlation Coefficient">\n')
        for i in range(n):
            f.write(f"  <coordinate>\n    <x>{k[i]:.6f}</x>\n    <y>{cur[main][i]:.5f}</y>\n  </coordinate>\n")
        f.write("</fsc>\n")
    return [os.path.basename(stem) + e for e in (".json", ".star", ".xml")]


# ---------------------------------------------------------------------------------------------- directional FSC
def _hemisphere(n: int) -> np.ndarray:
    """About n near-uniform unit directions with z >= 0 (a Fourier cone and its opposite are the same cone)."""
    d = _fibonacci(2 * n)
    return d[d[:, 2] >= 0]


def _star_sphericity(u: np.ndarray, r: np.ndarray) -> float:
    """Sphericity pi^(1/3) (6V)^(2/3) / A of the star-shaped surface at radius r(u) over the whole sphere (u and -u
    have the same radius), from its triangulation (the convex hull of the directions): 1 for a sphere."""
    from scipy.spatial import ConvexHull
    uu = np.concatenate([u, -u])
    rr = np.concatenate([r, r])
    tri = ConvexHull(uu).simplices
    p = uu * rr[:, None]
    a = 0.5 * np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1).sum()
    v = np.abs(np.einsum("ij,ij->i", p[tri[:, 0]], np.cross(p[tri[:, 1]], p[tri[:, 2]]))).sum() / 6
    return float(np.pi ** (1 / 3) * (6 * v) ** (2 / 3) / max(a, 1e-12))


def directional_fsc_3d(half1, half2, apix: float, mask=None, n_cones: int = 300, half_angle_deg: float = 20.0,
                       thresholds=(0.143, 0.5), device=None, correct: bool | None = None, seed: int = 0) -> dict:
    """Directional (conical) FSC of two half maps (3DFSC, Tan et al. 2017; cryoSPARC's cFAR). The half maps (times
    the mask, if any) are Fourier transformed once; for each of ~n_cones directions u over the hemisphere the FSC per
    shell counts only the Fourier voxels within half_angle_deg of +-u. Returns
        directions (n, 3) unit (x, y, z) in the map frame, fsc (n, shells) per cone, fsc_global (shells),
        res_a {thr: per-cone resolution (A)}, global_res_a {thr: A}, min / median / max_res_a and anisotropy (worst /
        best) at the first threshold, sphericity {thr: of the surface at radius 1 / res(u); Tan et al.: 1 isotropic,
        below ~0.9 a clear missing cone}, cfar (smallest / largest area under the cone curves: cryoSPARC's conical
        FSC area ratio, < 0.5 its warning level).
    correct (default: when a mask is given): every cone's FSC corrected for the correlation the mask makes by itself,
    as abinitio.corrected_masked_fsc corrects the global one - the half maps' phases randomised from the shell k_r
    where their unmasked FSC drops below 0.8, masked again, and FSC_true = (FSC_masked - FSC_random) / (1 -
    FSC_random) per cone from shell k_r + 1 on. Uncorrected, a tight mask carried every cone to Nyquist on a map whose
    corrected resolution was 11.3 A (our set B Refine3D: 300 cones at 7.51 A, "isotropic, cFAR 0.85")."""
    dev = torch.device(device or gpu.default())
    def _on(a):                     # NumPy arrays or tensors on any device (np.asarray of a GPU tensor raises)
        if torch.is_tensor(a):
            return a.detach().to(dev, torch.float32)
        return torch.as_tensor(np.asarray(a, np.float32), device=dev)
    h1, h2 = _on(half1), _on(half2)
    m = _on(mask) if mask is not None else None
    correct = (m is not None) if correct is None else (bool(correct) and m is not None)
    n = h1.shape[0]
    kz = torch.fft.fftfreq(n, device=dev) * n
    kx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)
    rr = torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    nsh = n // 2 + 1
    # A boolean gather rebuilds the full three-coordinate index on every read.
    # Keep one flat list in the same row-major order for all half spectra.
    flat = torch.nonzero(((rr > 0.5) & (rr < nsh - 0.5)).flatten()).flatten()

    if dev.type == "cuda" and rr.numel() < 2 ** 31:
        flat = flat.int()

    def selected(a: torch.Tensor) -> torch.Tensor:
        return a.flatten().index_select(0, flat)

    r = selected(rr)
    sh = torch.round(r).long()
    w = torch.full((n // 2 + 1,), 2.0, device=dev)       # half space: the inner columns stand for two voxels each
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    w = w[flat % nsh]
    k_r = None
    if correct:                                          # the unmasked FSC sets where the randomisation starts
        U1, U2 = torch.fft.rfftn(h1), torch.fft.rfftn(h2)
        cu = torch.zeros(nsh, device=dev).index_add_(0, sh, selected((U1 * U2.conj()).real) * w)
        pu1 = torch.zeros(nsh, device=dev).index_add_(0, sh, selected(U1.abs() ** 2) * w)
        pu2 = torch.zeros(nsh, device=dev).index_add_(0, sh, selected(U2.abs() ** 2) * w)
        f_un = (cu / (torch.sqrt(pu1) * torch.sqrt(pu2)).clamp_min(1e-30)).cpu().numpy()
        f_un[0] = 1.0
        below = np.flatnonzero(f_un < 0.8)
        k_r = int(below[0]) if len(below) else nsh - 1
        from .abinitio import _noise_on, _fsc_noise, _randomised_spectrum
        noise = _fsc_noise(tuple(h1.shape), seed, 2, dev)
        rand = rr.round_() >= k_r
        del rr
        # Reuse the private phase FFT and replace each unmasked spectrum
        # with its randomized, masked counterpart before drawing the next.
        rnd = [U1, U2]
        del U1, U2
        # Release a replayed draw as soon as its forward transform is queued.
        # enumerate would retain the draw through the inverse FFT.
        for i in range(len(noise)):
            ph = torch.fft.rfftn(_noise_on(noise[i], dev))
            ph = _randomised_spectrum(rnd[i], ph, rand)
            rnd[i] = None
            half = torch.fft.irfftn(ph, s=h1.shape)
            del ph
            rnd[i] = torch.fft.rfftn(half.mul_(m))
            del half
        del noise, rand
        cross_r = selected((rnd[0] * rnd[1].conj()).real) * w
        p1_r, p2_r = selected(rnd[0].abs() ** 2) * w, selected(rnd[1].abs() ** 2) * w
        del rnd
    else:
        del rr
    # the share of the box the mask keeps, as independent Fourier samples go: a mask of volume share f convolves the
    # spectrum with its own transform, so ~1 / f neighbouring Fourier voxels carry one independent sample
    # ((sum m)^2 / (n^3 sum m^2): the volume share for a binary mask, less for a soft edge)
    mask_share = 1.0 if m is None else float((m.sum() ** 2 / (m.numel() * (m * m).sum()).clamp_min(1e-30)).item())
    # Only one masked volume needs to coexist with the FFT workspace.
    F1 = torch.fft.rfftn(h1 if m is None else h1 * m)
    F2 = torch.fft.rfftn(h2 if m is None else h2 * m)
    del h1, h2, m
    cross = selected((F1 * F2.conj()).real) * w
    p1, p2 = selected(F1.abs() ** 2) * w, selected(F2.abs() ** 2) * w
    del F1, F2, w
    yz = flat // nsh
    k = torch.stack([(flat % nsh).float(), kz[yz % n], kz[yz // n]], 1) / r[:, None]
    yz = flat = r = None

    def per_shell(terms):
        out = [torch.zeros(nsh, device=dev).index_add_(0, sh, a) for a in terms]
        return (out[0] / (torch.sqrt(out[1]) * torch.sqrt(out[2])).clamp_min(1e-30)).cpu().numpy()

    hi = np.arange(nsh) > (k_r if k_r is not None else nsh)

    def corrected(f_m, f_r):
        f = f_m.copy()
        f[hi] = (f_m[hi] - f_r[hi]) / np.maximum(1 - f_r[hi], 1e-6)
        return f

    glob = per_shell((cross, p1, p2))
    glob_r = None
    if correct:
        glob_r = per_shell((cross_r, p1_r, p2_r))
        glob = corrected(glob, glob_r)
    glob[0] = 1.0
    u = _hemisphere(n_cones)
    ut = torch.as_tensor(u, dtype=torch.float32, device=dev)
    cos0 = math.cos(math.radians(half_angle_deg))
    # every cone's per-shell sums at once: voxels sorted by shell, per block of one shell's voxels the cone
    # membership D (voxels, cones) times the terms (voxels, sums), blocks added in float64 - not a boolean mask per cone and
    # shell sums by index_add_ (~10 host waits and gathers of all ~8 n^3 / 2 voxels per cone: 300 cones of a 240^3
    # map took 2-7 min on a busy machine's CPU)
    terms = [cross, p1, p2] + ([cross_r, p1_r, p2_r] if correct else [])
    bounds = np.concatenate([[0], np.cumsum(torch.bincount(sh, minlength=nsh).cpu().numpy())])
    order = torch.argsort(sh)
    sh = None
    kv = k[order]
    del k
    # Gather directly into the sorted matrix without a second voxel-by-term array.
    tv = cross.new_empty((len(order), len(terms) + 1))
    for col, term in enumerate(terms):
        torch.index_select(term, 0, order, out=tv[:, col])
    tv[:, -1] = 1
    del order, terms, term, cross, p1, p2
    if correct:
        del cross_r, p1_r, p2_r
    step = 32768
    if dev.type == "cpu":      # numpy: its elementwise steps are serial; torch's threaded ones were 4-5x slower on a
        kv, tv, ut = kv.numpy(), tv.numpy(), ut.numpy()          # busy machine (the pool waits for its threads)
        S = np.zeros((nsh, len(u), tv.shape[1]))
        # D made in sub-blocks of 512 voxels that stay in cache (one buffer, no temporaries), then the same GEMM per
        # block as before: the same sums
        D, P, sub = np.empty((step, len(u)), np.float32), np.empty((512, len(u)), np.float32), 512
        for q in range(nsh):
            for a in range(int(bounds[q]), int(bounds[q + 1]), step):
                b = min(a + step, int(bounds[q + 1]))
                for c in range(a, b, sub):
                    e = min(c + sub, b)
                    p = np.matmul(kv[c:e], ut.T, out=P[:e - c])
                    np.greater_equal(np.abs(p, out=p), cos0, out=D[c - a:e - a])      # (voxels, cones)
                S[q] += D[:b - a].T @ tv[a:b]
    else:
        S = torch.zeros(nsh, len(u), tv.shape[1], dtype=gpu.wide(dev), device=dev)
        for q in range(nsh):
            for a in range(int(bounds[q]), int(bounds[q + 1]), step):
                b = min(a + step, int(bounds[q + 1]))
                D = ((kv[a:b] @ ut.T).abs() >= cos0).float()                         # (voxels, cones)
                S[q] += (D.T @ tv[a:b]).to(S.dtype)
        S = S.cpu().numpy()                                                          # (shells, cones, sums)
    del kv, tv
    fsc = lambda x: (x[..., 0] / (np.sqrt(x[..., 1]) * np.sqrt(x[..., 2])).clip(1e-30)).astype(np.float32)
    curves = np.zeros((len(u), nsh), np.float32)
    counts = np.ascontiguousarray(S[:, :, -1].T).astype(np.float32)                  # (cones, shells) voxels
    f_rand = np.zeros((len(u), nsh), np.float32) if correct else None
    for i in range(len(u)):
        f, cnt = fsc(S[:, i, :3]), S[:, i, -1]
        if correct:
            f_rand[i] = fsc(S[:, i, 3:6])
            f = corrected(f, f_rand[i])
        curves[i] = np.where(cnt >= 20, f, glob)          # the innermost shells hold a few voxels per cone: global
    curves[:, 0] = 1.0
    return directional_numbers(dict(directions=u, fsc=curves, fsc_global=glob, shells=nsh, box_a=n * apix, apix=apix,
                                    half_angle_deg=half_angle_deg, corrected=bool(correct), k_r=k_r,
                                    n_cones=n_cones, seed=seed, counts=counts, fsc_random=f_rand,
                                    fsc_random_global=glob_r, mask_share=mask_share), thresholds)


# Which cones (and which of their shells) a directional FSC measures. A cone of 20 deg holds ~6 % of
# a shell's Fourier voxels, and under a mask that keeps a share f of the box ((sum m)^2 / (n^3 sum m^2)) neighbouring
# voxels share their noise: within a one-voxel shell about f^(-2/3) of them carry one independent sample (the mask's
# transform is ~n / D voxels wide in each direction, a shell is one voxel thick). Past k_r the mask's own correlation
# is taken out, (f_m - f_r) / (1 - f_r), which multiplies the noise where the cone's f_r is near 1. Fitted on
# isotropic surrogate pairs (`_isotropic_pair` with each map's global FSC, its mask, 2 draws) of real maps, shells
# past k_r: the spread of the cones' FSC per shell is
#     sd = CONE_NOISE_K (1 - rho^2) / sqrt(voxels f^(2/3)) / (1 - f_r)^CONE_NOISE_Q
# (rho the global FSC). Taking each cone's first crossing
# wherever it fell fails: one shell past k_r with the cone's f_r at 0.95 read 0.1 between 0.98 and 0.8 and set the cone's
# resolution there (a CB1 LocalRefine, mask 0.46 % of the box: cones at -6 to -11, worst 21.7 A of 3.8 A, cFAR 0.005).
CONE_NOISE_K = 0.75
CONE_NOISE_Q = 1.5
SHELL_SD_MAX = 0.15      # a cone's shell past k_r whose mask correction at least doubles its noise (f_r >= 0.37) and
SHELL_AMP_MIN = 5.0      # leaves a predicted sd above SHELL_SD_MAX sets no crossing (its neighbours' line stands in);
#                          plain sampling noise is left to the cone's band test (on box-64 phantoms the crossing shells
#                          read sd 0.14-0.2 with f_r < 0.1: replacing those moved the crossings and the warnings)
CONE_SD_MAX = 0.055      # a cone is measured where its median sd over the band (half the crossing to it) is at most this:
#                          above it the extreme cones' crossings of isotropic surrogates (2 draws, each map's FSC and
#                          mask), which cFAR and sphericity read, are noise
MEASURED_MIN = 0.5       # the directional FSC is "not measured" when fewer than this share of the cones are


def cone_noise(out: dict, amplification: bool = False):
    """The predicted noise sd of every cone's FSC per shell (cones, shells), or None without the counts (directional
    FSCs written by older versions, combined ones without them); amplification: also the factor the mask correction
    puts on it (1 up to k_r)."""
    cnt = out.get("counts")
    if cnt is None:
        return (None, None) if amplification else None
    share = float(out.get("mask_share") or 1.0)
    rho = np.clip(np.nan_to_num(np.asarray(out["fsc_global"], np.float64)), 0, 0.98)[None]
    sd = CONE_NOISE_K * (1 - rho ** 2) / np.sqrt(np.maximum(np.asarray(cnt, np.float64) * share ** (2 / 3), 1e-3))
    fr, k_r = out.get("fsc_random"), out.get("k_r")
    if fr is not None and k_r is not None:
        hi = np.arange(sd.shape[1]) > k_r
        amp = np.where(hi[None], 1 / np.maximum(1 - np.clip(np.asarray(fr, np.float64), -0.5, 0.999), 1e-3)
                       ** CONE_NOISE_Q, 1.0)
    else:
        amp = np.ones_like(sd)
    sd = sd * amp
    return (sd, amp) if amplification else sd


def global_curve(out: dict) -> np.ndarray:
    """The global curve of a directional FSC without the shells its mask correction cannot measure
    (maputil.conditioned: past k_r where the global randomised-phase FSC is >= F_R_SKIP; files written by
    older versions hold no global one: the cones' median stands in). It sets the band and the global crossings: on a 3.25 A
    map whose custom mask dipped the corrected FSC to 0.18 at 22.5 A (one shell past k_r) the dip was taken for the
    crossing, the band became shells 7 - 15 (where the correction amplifies the cones' noise 10-20 x) and 115 of 300
    cones were measured: "not measured". Its band is now half the 3.25 A crossing to it."""
    glob = np.asarray(out["fsc_global"], float)
    fr = out.get("fsc_random_global")
    if fr is None and out.get("fsc_random") is not None:
        fr = np.median(np.asarray(out["fsc_random"], float), 0)
    return conditioned(glob, fr, out.get("k_r"))


def _measured(out: dict, t0: float):
    """(shell_ok (cones, shells), cone_ok (cones), band median sd per cone or None, band (k0, k1)) from cone_noise;
    out["cone_limit"] (optional, last measured shell per cone: DensityModify's cross-validated cones) leaves every
    shell past it unmeasured."""
    sd, amp = cone_noise(out, amplification=True)
    n_c, nsh = np.asarray(out["fsc"]).shape
    kc = fsc_crossing(global_curve(out), t0)
    k0, k1 = max(1, int(round(kc / 2))), min(nsh - 1, max(2, int(round(kc))))
    lim = out.get("cone_limit")
    inside = (np.ones((n_c, nsh), bool) if lim is None else
              np.arange(nsh)[None, :] <= np.asarray(lim, int)[:, None])
    if sd is None:
        return inside, np.ones(n_c, bool), None, (k0, k1)
    ok = (sd <= SHELL_SD_MAX) | (amp < SHELL_AMP_MIN) | (np.asarray(out["counts"]) < 20)   # (< 20: global, inner)
    ok[:, 0] = True
    band_sd = np.median(sd[:, k0:k1 + 1], 1)
    # (the band's coverage from the noise rules alone: a cone limit before the band's middle is a worse cone's own
    # crossing more often than not - directional_numbers' crossed test decides those)
    cone_ok = (band_sd <= CONE_SD_MAX) & (ok[:, k0:k1 + 1].mean(1) >= 0.5)
    return ok & inside, cone_ok, band_sd, (k0, k1)


def _fill_unmeasured(curves: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Each cone's curve with its unmeasured shells replaced by the line between its own measured neighbours; past its
    last measured shell 0 (the cone's crossing is then at most there - never the global curve or a held value: held,
    a hard mask inside the density carried every cone to Nyquist)."""
    out = np.array(curves, np.float32, copy=True)
    x = np.arange(out.shape[1])
    for i in np.flatnonzero(~ok.all(1)):
        g = ok[i]
        last = int(np.flatnonzero(g)[-1])
        out[i, :last + 1] = np.interp(x[:last + 1], x[g], out[i][g])
        out[i, last + 1:] = 0.0
    return out


def directional_numbers(out: dict, thresholds=(0.143, 0.5)) -> dict:
    """The numbers of a directional FSC from its curves (out: directions, fsc (cones, shells), fsc_global, shells,
    box_a, apix, half_angle_deg; optional counts, mask_share, fsc_random, k_r for the noise model): per-cone
    resolution, sphericity, anisotropy, cFAR (in place; returned). Also for curves combined from several directional
    FSCs (DensityModify's cross-validated one).
    A cone's shell whose predicted noise (cone_noise) exceeds SHELL_SD_MAX does not set its crossing (the line between
    its measured neighbours stands in; `fsc` keeps the raw curves, `fsc_used` these); a cone whose band is noisier
    than CONE_SD_MAX is not measured, and the cFAR, sphericity, anisotropy and the worst / best cone come from the
    measured cones only. With fewer than MEASURED_MIN of them measured, `status` is "not measured" and cFAR,
    sphericity and anisotropy are None (no anisotropy call either way).
    With out["cone_limit"] (the last shell each cone holds a value at) a cone whose curve has not fallen below the first
    threshold by its limit has no crossing of its own: censored there, it is not measured (`cone_crossed` False) and
    counts against MEASURED_MIN like a noisy one."""
    u, glob, box_a = out["directions"], global_curve(out), out["box_a"]
    shell_ok, cone_ok, band_sd, band = _measured(out, min(thresholds))
    curves = _fill_unmeasured(out["fsc"], shell_ok)
    if out.get("cone_limit") is not None:
        lim = np.asarray(out["cone_limit"], int)
        x = np.arange(curves.shape[1])[None, :]
        crossed = ((curves < min(thresholds)) & (x >= 1) & (x <= lim[:, None])).any(1)
        out["cone_crossed"] = crossed
        cone_ok = cone_ok & crossed
    valid = np.isfinite(_cone_areas(curves, min(thresholds)))    # (a non-finite shell before a cone's crossing: that
    cone_ok = cone_ok & valid                                    # cone is not measured - coverage, sphericity, cFAR)
    measured = float(cone_ok.mean())
    status = "measured" if measured >= MEASURED_MIN else "not measured"
    out.update(fsc_used=curves, cone_measured=cone_ok, cone_valid=valid,     # (an invalid cone's shells: not measured)
               shell_measured_share=round(float((shell_ok[:, 1:] & valid[:, None]).mean()), 4),
               measured_share=round(measured, 3), status=status, band_shells=list(band),
               band_sd=None if band_sd is None else round(float(np.median(band_sd)), 4))
    use = cone_ok if status == "measured" else (valid if valid.any() else np.ones(len(u), bool))
    out.update(res_a={}, global_res_a={}, sphericity={})
    for t in thresholds:
        s = np.array([fsc_crossing(c, t) for c in curves])
        out["res_a"][t] = box_a / np.maximum(s, 1e-3)
        out["global_res_a"][t] = box_a / max(fsc_crossing(glob, t), 1e-3)
        out["sphericity"][t] = _star_sphericity(u[use], s[use]) if status == "measured" else None
    r0 = out["res_a"][thresholds[0]][use]
    out.update(min_res_a=float(r0.min()), median_res_a=float(np.median(r0)), max_res_a=float(r0.max()),
               anisotropy=float(r0.max() / r0.min()) if status == "measured" else None)
    if out.get("cone_limit") is not None and status != "measured":
        # (censored cones' "crossings" are their limits: no per-direction resolution to report)
        out.update(min_res_a=None, median_res_a=None, max_res_a=None)
    out["cfar"] = cfar_of(curves[use]) if status == "measured" else None
    return out


def cfar_of(curves: np.ndarray, threshold: float = 0.143) -> float:
    """cryoSPARC's cFAR: min / max over cones of wAuC = sum_r 4 pi r^2 C_r, from DC to the radius where that cone's FSC
    first falls below 0.143 (guide.cryosparc.com, Orientation Diagnostics). With the plain sum
    of the clipped curve to Nyquist instead, noise past each cone's crossing pulled every cone towards the same area, so
    anisotropic maps read too high (a 30 deg cone at 12 A of a 96^3 synthetic: 0.455 against 0.081)."""
    area = _cone_areas(curves, threshold)
    area = area[np.isfinite(area)]          # (a non-finite value before a cone's crossing: that cone left out, as in
    if not len(area):                       # cfar_about_axis - it made the whole cFAR NaN, which no < 0.5 test flags)
        return float("nan")
    return float(area.min() / max(area.max(), 1e-9))


def _cone_areas(curves: np.ndarray, threshold: float = 0.143) -> np.ndarray:
    """cfar_of's wAuC per cone: sum_r 4 pi r^2 C_r (the constant left out) up to the cone's first shell below threshold."""
    c = np.asarray(curves, float)[:, 1:]                       # shell 0 is DC (r^2 = 0)
    r = np.arange(1, c.shape[1] + 1, dtype=float)
    fin = np.isfinite(c)
    below = (c < threshold) & fin                               # (-inf is no crossing: it is no value)
    k = np.where(below.any(1), below.argmax(1), c.shape[1])     # shells before each cone's first crossing
    keep = np.arange(c.shape[1])[None, :] < k[:, None]
    area = (np.where(keep & fin, c, 0.0) * r ** 2).sum(1)
    return np.where((keep & ~fin).any(1), np.nan, area)         # a non-finite shell before the crossing: no area


# cfar_about_axis: a cone is compared with the cones at its angle to the axis or farther from it, this many degrees
# nearer counted as the same angle
AXIS_CFAR_TOL_DEG = 5.0
AXIS_CFAR_MIN_CONES = 10        # fewer measured cones than this: no cFAR about the axis (300 cones by default)


def cfar_about_axis(d: dict, axis=(0.0, 0.0, 1.0), tol_deg: float = AXIS_CFAR_TOL_DEG,
                    threshold: float = 0.143) -> float | None:
    """cFAR for a map with a symmetry axis whose particles are side views (helical segments): each measured cone's wAuC
    over the largest of the cones at the same angle to the axis (within tol_deg) or farther from it; the smallest
    ratio. Side views sample a Fourier direction at angle theta to the axis in proportion to 1 / sin(theta), and a
    screw average makes cones at one angle to the axis equivalent, so a right helical map loses FSC area only from the
    axis towards the equator, which the plain cFAR (min / max over all cones) reads as anisotropy. Never below the
    plain cFAR. None when the directional FSC is not measured, the axis has no direction, or fewer than
    AXIS_CFAR_MIN_CONES measured cones have a finite direction and area (a non-finite FSC value before a cone's crossing
    leaves that cone out, never the result NaN)."""
    if d.get("status", "measured") != "measured" or d.get("cfar") is None:
        return None
    ax = np.asarray(axis, float)
    n = float(np.linalg.norm(ax)) if ax.shape == (3,) else 0.0
    if not np.isfinite(n) or n <= 0:
        return None
    u = np.asarray(d["directions"], float).reshape(-1, 3)
    ok = np.asarray(d.get("cone_measured", np.ones(len(u), bool)), bool)
    if not ok.any():
        ok = np.ones(len(u), bool)
    th = np.degrees(np.arccos(np.clip(np.abs(u[ok] @ (ax / n)), 0.0, 1.0)))
    a = _cone_areas(np.asarray(d["fsc_used"] if "fsc_used" in d else d["fsc"], float)[ok], threshold)
    keep = np.isfinite(th) & np.isfinite(a)
    if int(keep.sum()) < AXIS_CFAR_MIN_CONES:
        return None
    th, a = th[keep], a[keep]
    ref = np.array([a[th >= t - tol_deg].max() for t in th])
    return float((a / np.maximum(ref, 1e-9)).min())


# The anisotropy warning against noise: a cone holds ~6 % of a shell's Fourier voxels (fewer independent ones under a
# mask), so near a low crossing its FSC is a noisy number and sphericity / cFAR of perfectly isotropic half maps fall
# under 0.9 / 0.5 at 15-20 A (box-64 phantoms crossing at shell 15: sphericity 0.84-0.86, cFAR 0.29-0.49) - every such map was called "preferred orientation".
# isotropic_null makes half maps with the same FSC per shell and no direction dependence and measures them as the data
# (same mask, same correction): the spread over cones of the band-mean FSC (band: half the crossing shell to the
# crossing) of the data over that of the surrogates. Measured: isotropic maps that the thresholds flagged read
# 1.03-1.35 (4 box-64 phantoms at 12-17 A) and 0.83 (a uniform-pose Reconstruct at 9.9 A); a 30 deg missing cone 2.64,
# 97 % / 100 % top views 2.75 / 6.61 - all still warned. 80 % of the views within 12 deg of one axis (preferred_orientation_eval's
# set) reads 1.14 and is no longer warned: its cones near the axis have 0.881 of FSC to the truth vs 0.886 for the
# others, as close as the uniform control's 0.865 / 0.871. Real maps beyond the null: CB1 Refine3D 9.5-16.5, HCN1 4.4,
# beta-gal D2 5.7 / 6.6 (cFAR 0.70 / 0.75: under the thresholds, not warned) - the ratio alone is not a test of
# preferred orientation (real signal is not isotropic at 3 A), so it only removes the warnings noise explains.
ANISO_NOISE_RATIO = 1.75
NULL_DRAWS = 4
# directional_summary's wrong-map clause: measured cones whose 0.143 resolutions differ by more than this factor
# (anisotropy = worst / best cone). EMPIAR panel re-run (records/benchmarks/panel-rerun.md: every
# scored Refine3D map of the panel runs, the right / wrong call from the docked deposited model): right maps 1.03-2.35
# (2.35 = the deposited 10444 particles at their own poses, 2.05 = a tilted-grid 10097 map: preferred views), wrong
# maps from wrong ab initio starts 1.1-8.0; above 2.5 no right map and most wrong ones. Half maps of a wrong start
# agree along the directions its views constrain and not across them, so a clean split still reports a fine global
# resolution there (10444 with the default chain: 3.54 A reported, 21 A against the model, anisotropy 4.2).
ANISO_WRONG = 2.5
# The same clause when the cones could not be sized (too few independent samples per cone: "directional FSC not
# measured") but their FSC is this many times as spread as noise alone makes it (noise_null ratio). Prospective panel
# E2 and the panel re-run, every scored map with an unsized anisotropy: right maps 1.8 - 8.9
# (8.9 = the tilted-grid 10097 refinement; InitialModels of right maps up to 6.5), wrong ones 2.1 - 20.5, at or above
# 10 only wrong ones (10.4 a C2 complex whose map read 7.7 A and was 23 A against the model; 13.2 and 20.5 two wrong
# starts of the panel re-run). Development data: its false-alarm rate needs a held-out check.
ANISO_UNSIZED_WRONG = 10.0
# On a tilted collection (pipeline.collection_tilt: the micrographs' local-defocus planes agree on a steep tilt) the
# clause cannot decide: grids are tilted for samples with preferred views, and the views the tilt did not fill raise
# the anisotropy as a wrong start does (the right Live map of EMPIAR-10097, influenza HA on 40 deg tilted grids,
# map-model FSC 0.5 4.15 A, read 2.955; the panel's right 10097 maps 1.71 - 2.26). No tilted wrong map with a measured
# anisotropy exists to set another threshold from, so above ANISO_WRONG a tilted collection gets a note (NOTE: lower
# severity, not a wrong-map verdict) saying the anisotropy cannot tell the two apart and how to check the map instead.

from .notes import NOTE, is_note    # noqa: E402,F401 - a summary warning starting with NOTE is a note (lower severity)


_COLLECTION = contextvars.ContextVar("celeris_collection", default=None)   # the job whose diagnostics are written
_ACTIVE: list = []                                                         # every collection open in this process
_ACTIVE_LOCK = threading.Lock()


@contextlib.contextmanager
def collection(project, job):
    """with collection(project, job): the directional FSC summaries written inside it know whether the job's
    micrographs were collected tilted (looked up once, only when the wrong-map clause would fire). Per context
    (contextvars: two jobs run inline on two threads each see their own); a thread the job starts without its context
    (a worker thread) sees the one collection open in the process, and none when several are (the clause then applies
    as without a collection). scheduler.run_job wraps every job in it."""
    st = [project, job, False]
    token = _COLLECTION.set(st)
    with _ACTIVE_LOCK:
        _ACTIVE.append(st)
    try:
        yield
    finally:
        _COLLECTION.reset(token)
        with _ACTIVE_LOCK:
            _ACTIVE.remove(st)


def collection_tilted() -> dict | None:
    """The tilted-collection verdict (pipeline.collection_tilt) of the job inside `collection`, else None."""
    c = _COLLECTION.get()
    if c is None:
        with _ACTIVE_LOCK:
            c = _ACTIVE[0] if len(_ACTIVE) == 1 else None
    if c is None:
        return None
    if c[2] is False:
        try:
            from .pipeline import collection_tilt
            c[2] = collection_tilt(c[0], c[1])
        except Exception:                            # noqa: BLE001 - a diagnostic: not known = not tilted
            c[2] = None
    return c[2]


def _isotropic_pair(n: int, fsc: np.ndarray, seed: int, dev) -> tuple:
    """Two half maps (n^3) whose FSC per shell is fsc and that have no direction dependence: shared and independent
    white Gaussian fields, each shell weighted sqrt(fsc) / sqrt(1 - fsc)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    kz = torch.fft.fftfreq(n, device=dev) * n
    kx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)
    rr = torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    f = torch.as_tensor(np.clip(np.nan_to_num(np.asarray(fsc, np.float64)), 0.0, 0.999), dtype=torch.float32,
                        device=dev)[torch.round(rr).long().clamp_max(len(fsc) - 1)]
    del rr
    S = torch.fft.rfftn(torch.randn((n,) * 3, generator=g).to(dev)) * f.sqrt()
    out = []
    for _ in range(2):
        N = torch.fft.rfftn(torch.randn((n,) * 3, generator=g).to(dev)) * (1 - f).sqrt()
        out.append(torch.fft.irfftn(S + N, s=(n,) * 3).cpu().numpy())
        del N
    return tuple(out)


def _band_spread(curves: np.ndarray, kc: float, valid=None) -> float:
    """Spread over cones of the band-mean FSC; valid: the cones with a usable curve (cone_valid; non-finite band
    means are left out too)."""
    k1 = max(2, int(round(kc)))
    k0 = max(1, int(round(kc / 2)))
    m = np.asarray(curves)[:, k0:k1 + 1].mean(1)
    ok = np.isfinite(m) & (np.ones(len(m), bool) if valid is None else np.asarray(valid, bool))
    return float(m[ok].std()) if ok.any() else float("nan")


def isotropic_null(d: dict, mask=None, draws: int = NULL_DRAWS, device=None) -> dict:
    """How much the cones of directional_fsc_3d's result d differ beyond what noise alone gives at these shells:
    `draws` isotropic surrogate pairs (_isotropic_pair, d's global FSC per shell) measured with the same mask, cones and
    correction. Returns ratio (the data's spread over cones of the band-mean FSC / the surrogates' mean spread), the
    band (A), and the surrogates' sphericity and cFAR (what isotropic half maps read at these shells)."""
    from .maputil import fsc_crossing
    dev = torch.device(device or gpu.default())
    n = int(round(d["box_a"] / d["apix"]))
    t0 = min(d["res_a"])
    glob = global_curve(d)
    kc = float(fsc_crossing(glob, t0))
    spread = _band_spread(d.get("fsc_used", d["fsc"]), kc, d.get("cone_valid"))
    sp, sph, cf = [], [], []
    for i in range(max(1, int(draws))):
        a, b = _isotropic_pair(n, glob, 7919 + i, dev)
        e = directional_fsc_3d(a, b, d["apix"], mask, n_cones=d.get("n_cones", 300), half_angle_deg=d["half_angle_deg"],
                               thresholds=(t0,), device=device, correct=d.get("corrected"), seed=d.get("seed", 0))
        del a, b
        sp.append(_band_spread(e.get("fsc_used", e["fsc"]), kc, e.get("cone_valid")))
        if e["cfar"] is not None:
            sph.append(e["sphericity"][t0])
            cf.append(e["cfar"])
    k1, k0 = max(2, int(round(kc))), max(1, int(round(kc / 2)))
    sp = [v for v in sp if np.isfinite(v)]          # (a draw without a valid cone measures nothing)
    msp = float(np.mean(sp)) if sp else float("nan")
    return dict(ratio=round(spread / max(msp, 1e-9), 3) if sp and np.isfinite(spread) else None,
                spread=round(spread, 4) if np.isfinite(spread) else None,
                null_spread=round(msp, 4) if sp else None, draws=len(sp),
                band_a=[round(d["box_a"] / k0, 2), round(d["box_a"] / k1, 2)],
                null_sphericity=round(float(np.mean(sph)), 3) if sph else None,
                null_cfar=round(float(np.mean(cf)), 3) if cf else None)


def anisotropy_candidate(d: dict) -> bool:
    """The thresholds of the warning (Tan et al.'s sphericity 0.9, cryoSPARC's cFAR 0.5)."""
    if "sphericity" not in d or d.get("cfar") is None or d.get("status") == "not measured":
        return False
    return d["sphericity"][min(d["sphericity"])] < 0.9 or d["cfar"] < 0.5


# One display grid shared across reports. Publish only a complete tuple so
# concurrent renders can safely use their own snapshot. No map data is kept.
_cone_grid = (None, ())


def directional_fsc_volume(d: dict, size: int = 128) -> np.ndarray:
    """The 3DFSC volume: every Fourier voxel (a centred grid of `size`, Nyquist at its edge) gets the FSC of its
    nearest cone direction at its shell (linear between shells), 0 beyond Nyquist. Map frame, (z, y, x)."""
    u, curves, nsh = d["directions"], d.get("fsc_used", d["fsc"]), d["shells"]
    c = size // 2
    g = np.arange(size) - c
    out = np.zeros((size, size, size), np.float32)
    r2 = g[:, None] ** 2 + g[None, :] ** 2
    # Opposite points have identical radii and absolute cone products. Keep
    # only one plane of coordinates and skip points outside the Nyquist ball.
    threads = min(4, torch.get_num_threads())
    use_simd = (threads > 1 and _nearest_cones is not None and isinstance(u, np.ndarray) and u.dtype == np.float64
                and u.shape == (len(u), 3) and len(u) and u.flags.c_contiguous and u.flags.aligned
                and np.all(np.abs(u) <= 1.01))
    global _cone_grid
    key = None
    if (size <= 128 and 0 < len(u) <= 4096 and isinstance(u, np.ndarray)
            and u.dtype == np.float64 and u.flags.c_contiguous and u.shape == (len(u), 3)):
        key = (size, nsh, u.tobytes(), threads, use_simd)
    previous, grid = _cone_grid
    reuse = key is not None and key == previous
    indices = []
    planes = g[:c + 1] if nsh > 1 else g
    for plane, z in enumerate(planes):
        radius = np.sqrt(r2 + z * z)
        s = radius * (nsh - 1) / c
        y, x = np.nonzero(s <= nsh - 1)
        if reuse:
            near = grid[plane]
        else:
            v = np.column_stack((g[x], g[y], np.full_like(x, z)))
            r = radius[y, x]
            v = v / np.maximum(r[:, None], 1e-9)
            if use_simd:
                near = np.frombuffer(_nearest_cones(v, u, threads), np.int32).copy()
                # Preserve BLAS rounding and first-index tie breaking on ambiguous rows.
                blocks = np.unique(np.flatnonzero(near < 0) // 1024) * 1024
            else:
                near = np.empty(len(v), np.int64)
                blocks = range(0, len(v), 1024)
            for i in blocks:
                p = v[i:i + 1024] @ u.T
                near[i:i + 1024] = np.argmax(np.abs(p, out=p), 1)
            if key is not None:
                indices.append(near.astype(np.uint16))
        shell = s[y, x]
        i0 = shell.astype(int)
        i1 = np.minimum(i0 + 1, nsh - 1)
        f = shell - i0
        out[plane, y, x] = (1 - f) * curves[near, i0] + f * curves[near, i1]

    if key is not None and not reuse:
        _cone_grid = key, tuple(indices)
    # Even grids have an unpaired negative Nyquist coordinate on each
    # axis. Its off-axis values are already zero outside the sphere.
    first = 2 * c + 1 - size
    out[c + 1:, first:, first:] = out[first:c, first:, first:][::-1, ::-1, ::-1]
    return out


def directional_summary(d: dict) -> dict:
    """The numbers of directional_fsc_3d for a JSON file / summary.json (with the per-cone resolution). The wrong-map
    clause (ANISO_WRONG; ANISO_UNSIZED_WRONG on the noise-null ratio when the cones are not sized) asks whether the
    collection was tilted: d["tilted"] when given (a pipeline.collection_tilt verdict or None), else the job inside
    `collection`; summary keys wrong_map_clause ("applied" / "note: tilted collection", when either threshold is
    passed: the wrong-map warning, or a NOTE on a tilted collection) and tilted_collection."""
    t0 = min(d["res_a"])
    u, r = d["directions"], d["res_a"][t0]
    ok = np.asarray(d.get("cone_measured", np.ones(len(u), bool)), bool)
    status = d.get("status", "measured")
    valid = np.asarray(d.get("cone_valid", np.ones(len(u), bool)), bool)   # (a cone with a non-finite curve: none)
    use = ok if status == "measured" and ok.any() else valid if valid.any() else np.ones(len(u), bool)
    ru = np.where(use, r, np.nan)
    w = []
    nyq = 2.0 * d.get("apix", 0) if d.get("apix") else 0.0
    nn = d.get("noise_null")
    tilted, wrong_clause = None, None
    if status == "not measured" and d.get("unmeasured_why"):       # (DensityModify's cross-validated cones)
        w.append(d["unmeasured_why"])
    elif status == "not measured":
        share = float(d.get("mask_share") or 1)
        box = int(round(d["box_a"] / d["apix"]))
        why = (f"mask too small (it keeps {share * 100:.2f}% of the box)" if share < 0.01 else
               f"too few independent Fourier samples per cone (box {box}, the mask keeps {share * 100:.1f}% of it)")
        w.append(f"directional FSC not measured: {why} - {d.get('measured_share', 0) * 100:.0f}% of the {len(u)} "
                 f"cones hold enough independent samples near {d['global_res_a'][t0]:.1f} A, each cone's FSC there is "
                 f"noise of +-{float(d.get('band_sd') or 0):.2f}: no cFAR, sphericity or per-cone resolution")
        if nn is not None and (nn.get("ratio") or 0.0) >= ANISO_NOISE_RATIO:
            v = np.asarray(d.get("fsc_used", d["fsc"]))[:, d["band_shells"][0]:d["band_shells"][1] + 1].mean(1)
            v = np.where(valid & np.isfinite(v), v, np.inf)       # (the weakest of the valid cones)
            w.append(f"anisotropic resolution (its size not measured): the cones' FSC in {nn['band_a'][0]:.1f} - "
                     f"{nn['band_a'][1]:.1f} A is {nn['ratio']:.1f} x as spread as noise alone makes it, weakest "
                     f"along ({', '.join(f'{a:.2f}' for a in u[int(np.argmin(v))])}) - preferred orientation likely")
            if (nn.get("ratio") or 0.0) >= ANISO_UNSIZED_WRONG and d.get("cfar_axis") is None:
                tilted = d["tilted"] if "tilted" in d else collection_tilted()
                if tilted:
                    wrong_clause = "note: tilted collection"
                    w.append(f"{NOTE}the micrographs were collected tilted ({float(tilted['tilt_deg']):.0f} deg): a "
                             f"directional FSC {nn['ratio']:.1f} x as spread as noise cannot tell the views the tilt "
                             "did not fill from a wrong map - check the map against a known structure")
                else:
                    wrong_clause = "applied"
                    w.append(f"the map may be wrong - its directions disagree: the cones' FSC is {nn['ratio']:.1f} x "
                             "as spread as noise alone makes it, more than preferred views alone give, although the "
                             "cones are too sparse to size the anisotropy. Check the map against the 2D class averages "
                             "or a known structure before reporting its resolution")
    elif nyq and float(np.median(r[use])) <= nyq * 1.02:     # most cones reach Nyquist: the box sets the number
        w.append(f"directional FSC: {np.mean(r[use] <= nyq * 1.02) * 100:.0f}% of the cones reach Nyquist ({nyq:.2f} A): "
                 "anisotropy is not measured at this pixel size (cFAR / sphericity read as isotropic regardless)")
    # a map measured about a symmetry axis (helical: cfar_axis) is anisotropic by its segments' side views alone; its
    # unevenness is judged against the axis (cfar_about_axis; jobs.wrong_screw_warning), not as preferred orientation
    about_axis = d.get("cfar_axis") is not None
    if anisotropy_candidate(d) and not about_axis:
        if nn is None:                  # (no halves to make the null from: DensityModify's cross-validated cones)
            w.append(f"anisotropic resolution (sphericity {d['sphericity'][t0]:.2f}, cFAR {d['cfar']:.2f}): "
                     f"{np.nanmax(ru):.1f} A along the worst direction vs {np.nanmin(ru):.1f} A along the best - "
                     "preferred orientation")
        elif (nn.get("ratio") or 0.0) >= ANISO_NOISE_RATIO:
            null = (f"; isotropic half maps at these shells read {nn['null_sphericity']:.2f} / {nn['null_cfar']:.2f}"
                    if nn.get("null_cfar") is not None else "")
            w.append(f"anisotropic resolution (sphericity {d['sphericity'][t0]:.2f}, cFAR {d['cfar']:.2f}{null}): "
                     f"{np.nanmax(ru):.1f} A along the worst direction vs {np.nanmin(ru):.1f} A along the best, the "
                     f"cones' FSC {nn['ratio']:.1f} x as spread as noise alone makes it - preferred orientation")
    a = d.get("anisotropy")
    if status == "measured" and a is not None and np.isfinite(float(a)) and float(a) > ANISO_WRONG and not about_axis:
        tilted = d["tilted"] if "tilted" in d else collection_tilted()
        k = next((i for i, x in enumerate(w) if x.startswith("anisotropic resolution (")), None)
        if tilted:
            # a tilted collection: the anisotropy cannot tell missing views from a wrong map (ANISO_WRONG above) - a note
            wrong_clause = "note: tilted collection"
            w.append(f"{NOTE}the micrographs were collected tilted ({float(tilted['tilt_deg']):.0f} deg, from their "
                     f"local-defocus planes). On tilted data the {float(a):.1f} x difference in resolution between "
                     f"directions ({np.nanmax(ru):.1f} A along the worst vs {np.nanmin(ru):.1f} A along the best) cannot "
                     "tell the views the tilt did not fill from a wrong map: check the map against a model of a known "
                     "structure or a refinement from an independent start")
        else:
            wrong_clause = "applied"
            # one warning: the preferred-orientation one above (with its sphericity / cFAR), or this clause alone
            clause = (f"the map may be wrong - its resolution differs {float(a):.1f} x between directions. Preferred "
                      "views do this, and so does a wrong start whose half maps agree only along the directions its "
                      "views constrain, where a clean half-set split still reports a fine resolution. Check the map "
                      "against the 2D class averages or a known structure before reporting its resolution")
            if k is not None:
                w[k] = w[k] + "; " + clause
            else:
                w.append(f"anisotropic resolution: {clause} ({np.nanmax(ru):.1f} A along the worst vs "
                         f"{np.nanmin(ru):.1f} A along the best)")
    rnd = lambda v, k=3: None if v is None else round(float(v), k)
    crossed = d.get("cone_crossed")    # (cross-validated cones: a censored cone has no resolution of its own)
    return dict(half_angle_deg=d["half_angle_deg"], cones=len(u), status=status,
                cones_measured=int(ok.sum()), measured_share=rnd(d.get("measured_share", 1.0)),
                mask_share=rnd(d.get("mask_share"), 5), band_sd=rnd(d.get("band_sd"), 4),
                global_res_a={str(k): round(float(v), 3) for k, v in d["global_res_a"].items()},
                min_res_a=rnd(d["min_res_a"]), median_res_a=rnd(d["median_res_a"]),
                max_res_a=rnd(d["max_res_a"]), anisotropy=rnd(d["anisotropy"]),
                sphericity={str(k): rnd(v) for k, v in d["sphericity"].items()}, cfar=rnd(d["cfar"]),
                **(dict(cfar_axis=rnd(d["cfar_axis"])) if "cfar_axis" in d else {}),
                worst_direction=[round(float(a), 3) for a in u[int(np.nanargmax(ru))]],
                best_direction=[round(float(a), 3) for a in u[int(np.nanargmin(ru))]],
                directions=np.round(u, 4).tolist(),
                res_a_per_cone={str(k): [None if (crossed is not None and not crossed[i]) or not valid[i] else x
                                         for i, x in enumerate(np.round(v, 3).tolist())] for k, v in d["res_a"].items()},
                cone_measured=ok.astype(int).tolist(),
                corrected=bool(d.get("corrected", False)),
                nyquist_cones=round(float(np.mean(r[use] <= nyq * 1.02)), 3) if nyq else None,
                **(dict(noise_null=nn) if nn is not None else {}),
                **(dict(wrong_map_clause=wrong_clause) if wrong_clause else {}),
                **(dict(tilted_collection=tilted) if tilted else {}), warnings=w)


def write_directional_fsc(out, half1, half2, apix: float, mask=None, title_: str = "", name: str = "fsc_directional",
                          n_cones: int = 300, half_angle_deg: float = 20.0, volume_size: int = 128, device=None,
                          null_draws: int = NULL_DRAWS, axis=None, log=print) -> dict:
    """directional_fsc_3d of two half maps -> <name>.json (numbers, per-cone resolution and curves), <name>.mrc (the
    3DFSC volume, volume_size^3, Fourier space centred, 1/A per voxel; volume_size 0: none) and <name>.png. out: a
    job's out() or a folder. Returns the numbers for a summary (no per-cone lists). ~10 s for a 256^3 pair on the
    CPU (device "cpu": leaves the GPU to a job that still holds its volumes; ~8 b^3 x 12 bytes on a GPU). When the
    numbers cross the warning's thresholds (or the cones are not measured), isotropic_null measures `null_draws` surrogate pairs too (the warning stands
    only beyond them): HCN1 box 256 +12.7 s on the CPU, +1.2 s on an RTX 5090; beta-gal box 450 +5.6 s (4 draws).
    axis (a helical map's: z): cfar_axis = cfar_about_axis about it, in the json and the summary."""
    d = directional_fsc_3d(half1, half2, apix, mask, n_cones, half_angle_deg, device=device)
    if axis is not None and (ca := cfar_about_axis(d, axis)) is not None:
        d["cfar_axis"] = ca
    if (anisotropy_candidate(d) or d.get("status") == "not measured") and null_draws:       # (2 draws from box 320: the surrogates' spread varies by < 5 % there)
        nd = null_draws if np.shape(half1)[0] < 320 else min(null_draws, 2)     # (np.asarray of a GPU tensor raises)
        d["noise_null"] = isotropic_null(d, mask, nd, device=device)
    return write_directional(out, d, title_, name, volume_size, log)


def write_directional(out, d: dict, title_: str = "", name: str = "fsc_directional", volume_size: int = 128,
                      log=print, extra: dict | None = None) -> dict:
    """write_directional_fsc's files for a directional FSC already computed (directional_fsc_3d /
    directional_numbers). extra: more keys for the json and the returned summary. With d["cone_limit"] a cone's shells
    past its limit are null in fsc_per_cone (no value there)."""
    path = out if callable(out) else (lambda n: os.path.join(out, n))
    apix, half_angle_deg = d["apix"], d["half_angle_deg"]
    s = dict(directional_summary(d), **(extra or {}))
    per_cone = np.round(d.get("fsc_used", d["fsc"]), 3).tolist()
    if d.get("cone_limit") is not None:
        for row, lim in zip(per_cone, np.asarray(d["cone_limit"], int)):
            row[int(lim) + 1:] = [None] * len(row[int(lim) + 1:])
    with open(path(name + ".json"), "w", encoding="utf-8") as f:
        data = dict(s, fsc_global=np.round(d["fsc_global"], 4).tolist(), fsc_per_cone=per_cone, box_a=d["box_a"])
        f.write(json.dumps(data))
    if volume_size:
        v = directional_fsc_volume(d, volume_size)
        write_mrc(path(name + ".mrc"), v, 1.0 / (2 * apix) / (volume_size // 2))
    report_figure(directional_fsc_figure, path(name + ".png"), d, title_)
    t0 = str(min(d["res_a"]))
    if s["status"] == "not measured" and d.get("unmeasured_why"):
        log(f"[3dfsc] {d['unmeasured_why']}")
    elif s["status"] == "not measured":
        log(f"[3dfsc] not measured: {s['cones_measured']} of {len(d['directions'])} cones hold enough independent "
            f"samples (mask share {s['mask_share']}, band noise +-{s['band_sd']})")
    else:
        log(f"[3dfsc] {s['min_res_a']:.2f} - {s['max_res_a']:.2f} A over {s['cones_measured']} of "
            f"{len(d['directions'])} cones of {half_angle_deg:g} deg (median {s['median_res_a']:.2f}), sphericity "
            f"{s['sphericity'][t0]:.3f}, cFAR {s['cfar']:.2f}")
    return {k: v for k, v in s.items() if k not in ("directions", "res_a_per_cone", "cone_measured")}


def directional_of(j: dict) -> tuple:
    """(d, summary) for directional_fsc_figure from the json write_directional wrote: the figure drawn again from the
    job's own numbers (redraw.py), its warnings as they were."""
    num = lambda v: np.array([np.nan if x is None else x for x in v], float)      # noqa: E731
    f = np.array([num(row) for row in j["fsc_per_cone"]])
    d = dict(res_a={float(k): num(v) for k, v in j["res_a_per_cone"].items()}, directions=np.array(j["directions"], float),
             fsc=f, fsc_global=num(j["fsc_global"]), shells=f.shape[1], box_a=j["box_a"], half_angle_deg=j["half_angle_deg"],
             global_res_a={float(k): v for k, v in j["global_res_a"].items()}, cfar=j.get("cfar"), anisotropy=j.get("anisotropy"),
             sphericity={float(k): v for k, v in (j.get("sphericity") or {}).items()})
    if "cone_measured" in j:
        d["cone_measured"] = np.array(j["cone_measured"], bool)
    for k in ("worst", "best"):                         # (the cones the job named: rounded values may tie)
        if j.get(f"{k}_direction"):
            d[f"{k}_cone"] = int(np.argmax(np.abs(d["directions"] @ np.asarray(j[f"{k}_direction"], float))))
    cut = np.isnan(f).any(1) & ~np.isnan(f).all(1)
    if cut.any():                                       # (cross-validated cones: null past each cone's limit)
        d["cone_limit"] = np.where(np.isnan(f).all(1), -1, f.shape[1] - 1 - np.argmax(~np.isnan(f[:, ::-1]), 1))
    return d, dict(j, status=j.get("status", "measured"), warnings=list(j.get("warnings") or []))


@themed
def directional_fsc_figure(path: str, d: dict, title_: str = "", saved: dict | None = None):
    """Directional FSC: every cone's curve (worst and best direction in colour, the global FSC on top), the per-cone
    resolution as a histogram, and the per-cone resolution on an equal-area map of directions (longitude = azimuth,
    latitude = elevation of the cone axis; both ends of each cone)."""
    import matplotlib.pyplot as plt
    t0 = min(d["res_a"])
    r = d["res_a"][t0]
    u, curves, glob = d["directions"], d.get("fsc_used", d["fsc"]), d["fsc_global"]
    if d.get("cone_limit") is not None:          # each cone over the shells it holds a value at
        curves = np.where(np.arange(curves.shape[1])[None, :] <= np.asarray(d["cone_limit"], int)[:, None],
                          curves, np.nan)
    k = np.arange(d["shells"]) / d["box_a"]
    s = saved or directional_summary(d)
    ok = np.asarray(d.get("cone_measured", np.ones(len(u), bool)), bool)
    limited = d.get("cone_limit") is not None       # (cross-validated: an unmeasured cone has no crossing of its own)
    measured = s["status"] != "not measured" and bool((ok & np.isfinite(r)).any())   # else no best, worst or colours
    ru = np.where(ok, r, np.nan)
    warns = [textwrap.fill(w, 160, subsequent_indent="   ") for w in s["warnings"]]
    # (the panels keep their size in inches; each warning line makes the figure taller instead of pushing the panels
    # up into the title)
    H = 4.2 + 0.21 * sum(w.count("\n") + 1 for w in warns)
    fig = plt.figure(figsize=(12.0, H))
    y0, h = (H - 4.2 + 0.67) / H, 2.52 / H
    ax = fig.add_axes([0.05, y0, 0.3, h])
    for c in curves:
        ax.plot(k, c, color=T.ink3, lw=0.4, alpha=0.25)
    if measured:
        iw, ib = d.get("worst_cone", int(np.nanargmax(ru))), d.get("best_cone", int(np.nanargmin(ru)))
        ax.plot(k, curves[iw], color=T.series[1], lw=1.6, label=f"worst cone {np.nanmax(ru):.2f} Å")
        ax.plot(k, curves[ib], color=T.series[2], lw=1.6, label=f"best cone {np.nanmin(ru):.2f} Å")
    ax.plot(k, glob, color=T.series[0], lw=2.0, label=f"global {d['global_res_a'][t0]:.2f} Å")
    ax.axhline(t0, color=T.ink3, lw=0.8, ls=":")
    res_axis(ax, nyquist=k[-1])
    ax.set_ylim(-0.1, 1.02)
    ax.set_ylabel("FSC")
    ax.legend(loc="lower left")
    grid_y(ax)
    ax2 = fig.add_axes([0.41, y0, 0.2, h])
    from .plotstyle import DASHES, chart, chart_colour
    cs = chart("cones")                          # (web/charts.json: the page's cFAR card draws the same histogram)
    if measured:
        ax2.hist(ru[np.isfinite(ru)], bins=cs["bins"], color=chart_colour(cs["colour"]), edgecolor=T.surface, linewidth=0.5)
        md = cs["median"]
        ax2.axvline(float(np.nanmedian(ru)), color=chart_colour(md["colour"]), lw=md["width"], ls=DASHES[md["dash"]])
    else:
        ax2.set_xticks([])
        ax2.set_yticks([])
    ax2.set_xlabel(cs["xlabel"].format(t=f"{t0:g}"))
    ax2.set_ylabel(cs["ylabel"])
    grid_y(ax2)
    why = "not measured" + (":\nmask too small" if any("mask too small" in w for w in s["warnings"]) else "")
    note(ax2, d.get("unmeasured_label", why) if not measured else
         f"sphericity {d['sphericity'][t0]:.3f}\ncFAR {d['cfar']:.2f}\nworst / best {d['anisotropy']:.2f}"
         + (f"\n{int(ok.sum())} of {len(u)} cones measured" if not ok.all() else ""))
    ax3 = fig.add_axes([0.65, y0, 0.3, h], projection="mollweide")
    uu, rr = np.concatenate([u, -u]), np.concatenate([r, r])
    oo = np.concatenate([ok, ok]) & measured
    lon, lat = np.arctan2(uu[:, 1], uu[:, 0]), np.arcsin(np.clip(uu[:, 2], -1, 1))
    if not oo.all():                                  # cones without a measured crossing: grey
        ax3.scatter(lon[~oo], lat[~oo], s=6, color=T.ink3, linewidths=0)
    m = ax3.scatter(lon[oo], lat[oo], c=rr[oo], s=14, cmap=T.density.reversed(), linewidths=0) if oo.any() else None
    ax3.set_xticklabels([])
    ax3.tick_params(labelsize=7, colors=T.ink3)
    ax3.grid(True, color=T.grid, lw=0.5)
    if m is not None:
        cb = fig.colorbar(m, ax=ax3, fraction=0.035, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=T.ink3, labelsize=8)
        cb.set_label("Å per cone (lower = better)", color=T.ink2, fontsize=8.5)
    title(fig, "Directional FSC (3DFSC)", " · ".join(x for x in (
        title_, f"{len(u)} cones of {d['half_angle_deg']:g}°",
        f"{np.nanmin(ru):.2f} - {np.nanmax(ru):.2f} Å, median {np.nanmedian(ru):.2f} Å" if measured else
        "resolution per direction not measured") if x))
    warnings_text(fig, warns)
    fig.savefig(path)
    plt.close(fig)
