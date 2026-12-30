# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RebalanceViews ("Balance viewing directions"): fewer particles from over-full viewing directions, each view bin
capped at a percentile of the occupied bins' counts or at a fixed count.

The viewing directions of a poses job (the third row of each pose A: image = A @ map) are binned on the sphere
(Fibonacci bins about `bin_deg` apart, equal area). A direction and its opposite give the same central section, and
symmetry-related directions are the same view, so every particle counts in the bins of all its 2 |G| equivalent
directions (the user's `sym`; never applied unless the user states it; rebalance_views). The cap (`cap`: a percentile of the occupied bins'
counts, or a number) thins each particle's own bin to cap / (the mean count over its copies' bins), then drops a bin's
worst kept particles until no bin is over it; a bin keeps its best particles by fit / maxprob (`keep` best) or a random
set (`keep` random, `seed`), each half set in proportion to its share of the bin, so the gold-standard halves stay as
they were (each particle keeps its half and pose: nothing is refined).

The job holds no particles itself: it makes a Select job of the kept ones (summary `select`; source = the input,
so poses, shifts and halves are the input's), the particle input to give a Reconstruct or Refine3D. Figures: viewing directions before / after and the bin counts. What it can and cannot do: with every
view still present (a strong preferred view on top of a spread) dropping the excess evens the directional FSC
against the truth at the cost of particles (the good directions fall to the thin ones; on a small noisy map the half
maps' cFAR need not rise: tests/test_rebalance.py); a direction with no particles stays missing - only new data
(tilted collection) fills it. Measured on a synthetic set in tests/test_rebalance.py.

    j = jobs.new_job(project, "RebalanceViews", {"particles": 25}, dict(cap="percentile", cap_percentile=50))
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged

CAPS = ("percentile", "count")
KEEP = ("best", "random")


@dataclass
class RebalanceSettings:
    bin_deg: float = 10.0           # bin spacing on the sphere (deg): ~10 deg = ~400 bins over the whole sphere
    cap: str = "percentile"         # percentile: each bin keeps at most the cap_percentile-th percentile of the occupied
                                    # bins' counts; count: at most cap_count particles per bin
    cap_percentile: float = 70.0    # ... the percentile (lower: flatter, fewer particles kept)
    cap_count: int = 0              # ... the number per bin (cap count)
    keep: str = "best"              # a bin over its cap keeps its best particles by fit / maxprob (random when the poses
                                    # have neither), or a random set
    sym: str = "C1"                 # point group of the map: symmetry-related directions are one view (your choice,
                                    # never applied unless the user states it)
    classes: tuple = ()             # poses from a job with classes: only the particles of these 1-based classes
    seed: int = 0                   # random choice in a full bin (keep random, or ties)


def directions(rot, tilt) -> np.ndarray:
    """RELION (rot, tilt) in degrees -> unit viewing directions (n, 3) in the map frame (A[2, :] of the pose)."""
    th, ph = np.deg2rad(np.asarray(tilt, np.float64)), np.deg2rad(np.asarray(rot, np.float64))
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)


def view_bins(d: np.ndarray, bin_deg: float = 10.0, sym: str = "C1") -> tuple[np.ndarray, int]:
    """(bin per direction, bins on the sphere): the lowest Fibonacci bin index over the direction's symmetry-related
    and opposite copies (the same central section), so equivalent views share a bin."""
    from .abinitio import sphere_directions, symmetry_ops
    r, t = sphere_directions(bin_deg)
    B = torch.as_tensor(directions(r.numpy(), t.numpy()), dtype=torch.float32)
    ops = symmetry_ops(sym).float()
    D = torch.as_tensor(np.asarray(d), dtype=torch.float32)
    best = torch.full((len(D),), len(B), dtype=torch.long)
    for i in range(0, len(D), 65536):
        x = D[i:i + 65536]
        for S in ops:                                   # the direction of A @ S is d @ S
            for sg in (1.0, -1.0):
                k = ((sg * x @ S) @ B.T).argmax(1)
                best[i:i + 65536] = torch.minimum(best[i:i + 65536], k)
    return best.numpy(), len(B)


def rebalance(bins: np.ndarray, half: np.ndarray | None, score: np.ndarray | None, cap, seed: int = 0,
              keep: str = "best") -> np.ndarray:
    """Indices of the particles kept: each bin at most cap (an int, or an array: the most each bin keeps), split over
    the half sets in proportion to their counts in the bin (largest remainders), the best by score first (keep best
    with a score), else a seeded random choice."""
    cap_of = (lambda k: int(cap[k])) if isinstance(cap, np.ndarray) else (lambda k: int(cap))
    n = len(bins)
    rng = np.random.default_rng(seed)
    h = np.zeros(n, np.int64) if half is None else np.asarray(half).astype(np.int64)
    # order inside a bin: best score first, a random key for ties (and for keep random)
    rk = rng.random(n)
    key = -np.asarray(score, np.float64) if keep == "best" and score is not None else np.zeros(n)
    order = np.lexsort((rk, key, h, bins))
    b, hh = bins[order], h[order]
    keepm = np.zeros(n, bool)
    starts = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    ends = np.r_[starts[1:], n]
    for s0, e0 in zip(starts, ends):
        m = e0 - s0
        c = cap_of(b[s0])
        if m <= c:
            keepm[order[s0:e0]] = True
            continue
        hs = hh[s0:e0]
        groups = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        gends = np.r_[groups[1:], m]
        sizes = gends - groups
        want = c * sizes / m
        q = np.floor(want).astype(np.int64)
        for j in np.argsort(-(want - q))[:c - int(q.sum())]:
            q[j] += 1
        for g0, qq in zip(groups, q):
            keepm[order[s0 + g0:s0 + g0 + qq]] = True
    return np.flatnonzero(keepm)


# Warnings of the experimental preferred-orientation settings (summary warnings of the jobs that ran with them): each
# was measured against the truth on synthetic sets and none beat the plain map (docs/preferred-orientation.md).
# rebalance: cFAR rose while cc to the truth fell 0.889 -> 0.871; reweight at true poses: cc 0.958 -> 0.951 / 0.947 at
# gamma 0.5 / 1, cFAR fell too; anti_trap: poses > 10 deg off the truth 0.22 % -> 6-10 %; RebalanceViews (80 % of 6,000
# particles within 12 deg of one view, fixed poses): cc 0.958 full set vs 0.938 rebalanced (a random subset of its size
# 0.872); anisotropic: NMSE 0.0110 -> 0.0119 at B -100.
EXPERIMENTAL_WARNINGS = {
    "rebalance": "experimental view reweighting (rebalance) was on: it can make the map worse while the directional "
                 "FSC (cFAR) rises, so a higher cFAR is no evidence that it helped; compare the map with one made "
                 "without the option",
    "reweight": "experimental view reweighting (reweight) was on: it can make the map worse; compare the map with one "
                "made without the option",
    "anti_trap": "experimental crowded-view pose penalty (anti_trap) was on: it can bias poses away from a real "
                 "preferred view and make the map worse; compare the map with one made without the option",
    "RebalanceViews": "experimental job: the rebalanced map can be further from the structure than the full set's; "
                      "compare the two before using it",
    "anisotropic": "experimental directional sharpening was on: it can make the map worse; compare the map with the "
                   "isotropically sharpened one",
}


def _view_density(rot, tilt, sym: str = "C1", bin_deg: float = 10.0, smooth_deg: float = 10.0):
    """Smoothed density of viewing directions over the whole sphere: (bin directions B (nb, 3), smoothed density per
    bin, raw count per bin, each particle's own bin (n,)). Every particle is counted at all 2 |G| of its equivalent
    directions (the opposite one and the symmetry copies), so the density is symmetric and a bin at the edge of an
    asymmetric unit sees its neighbours across that edge. Counting the lowest-index copy only, with smoothing over the
    empty copies, read simulated uniform poses as 0.86 - 3.04 x the median density (D2 0.60 - 3.65); counting every
    copy: 0.92 - 1.07. A bin's count is on the scale of one canonical bin's (each copy adds 1)."""
    from .abinitio import sphere_directions, symmetry_ops
    r, t = sphere_directions(bin_deg)
    B = directions(r.numpy(), t.numpy())
    Bt = torch.as_tensor(B, dtype=torch.float32)
    D = torch.as_tensor(directions(np.asarray(rot), np.asarray(tilt)), dtype=torch.float32)
    ops = symmetry_ops(sym).float()
    counts = torch.zeros(len(B), dtype=torch.float64)
    own = torch.empty(len(D), dtype=torch.long)
    for i in range(0, len(D), 65536):
        x = D[i:i + 65536]
        own[i:i + 65536] = (x @ Bt.T).argmax(1)
        for S in ops:                                   # the direction of A @ S is d @ S
            for sg in (1.0, -1.0):
                counts += torch.bincount(((sg * x @ S) @ Bt.T).argmax(1), minlength=len(B)).double()
    counts = counts.numpy()
    if smooth_deg > 0:
        kernel = np.exp(-np.maximum(0.0, 1.0 - B @ B.T) / max(1e-6, 1.0 - np.cos(np.deg2rad(smooth_deg))))
        smoothed = (kernel / kernel.sum(axis=1, keepdims=True)) @ counts
    else:
        smoothed = counts
    return B, smoothed, counts, own.numpy()


def orientation_weights(rot, tilt, sym: str = "C1", bin_deg: float = 10.0,
                        gamma: float = 0.5, smooth_deg: float = 10.0) -> np.ndarray:
    """EXPERIMENTAL (Reconstruct reweight, Refine3D rebalance): a weight per particle against the density of its
    viewing direction, w = (median density / density) ** gamma, clipped to 0.05 - 20 and scaled to mean 1 (0: all 1,
    0.5: square root, 1: full equalisation). Density: `_view_density` (smoothed over smooth_deg, every symmetry copy
    counted). Measured worse than no weights: at true poses on 6,000 particles with 80 % in one view (box 64, 3 A),
    cc to the truth 0.958 unweighted -> 0.951 (gamma 0.5) / 0.947 (gamma 1), cFAR 0.588 -> 0.513 / 0.529 (with an
    earlier box-edge window: 0.968 -> 0.963 / 0.960). Unweighted back-projection is the least-squares estimate at fixed poses: weights only lose SNR
    (scripts/preferred_orientation_eval.py, docs/preferred-orientation.md)."""
    rot_arr = np.asarray(rot)
    if float(gamma) <= 0.0 or len(rot_arr) == 0:
        return np.ones(len(rot_arr), dtype=np.float32)
    _, smoothed, counts, own = _view_density(rot_arr, tilt, sym, bin_deg, smooth_deg)
    occ = smoothed[counts > 0]
    med = np.median(occ) if len(occ) else 1.0
    weights = (med / np.maximum(smoothed[own], 0.5)) ** float(gamma)
    weights = np.clip(weights, 0.05, 20.0)
    weights /= weights.mean()
    return weights.astype(np.float32)


class OrientationPrior:
    """EXPERIMENTAL (Refine3D anti_trap): a log prior alpha x log(median density / density) of a pose's viewing direction
    (clipped to +-3 before alpha), added to every pose score of the search, so crowded views are penalised. Density:
    `_view_density` of the current poses. It biases poses against the true distribution when the preferred view is
    real: 12k particles with 80 % in one view, noise 5, poses > 10 deg off 0.22 % -> 6.0 % (alpha 0.5) / 9.7 % (alpha 1),
    mean FSC to the truth 20 - 8 A 0.441 -> 0.384 (docs/preferred-orientation.md)."""

    def __init__(self, rot, tilt, sym: str = "C1", bin_deg: float = 10.0,
                 smooth_deg: float = 10.0, alpha: float = 1.0, dev=None):
        self.alpha = float(alpha)
        self.dev = dev
        B_np, smoothed, counts, _ = _view_density(rot, tilt, sym, bin_deg, smooth_deg)
        occ = smoothed[counts > 0]
        med = np.median(occ) if len(occ) else 1.0
        log_w = np.clip(np.log(med / np.maximum(smoothed, 0.5)), -3.0, 3.0) * self.alpha
        B = torch.as_tensor(B_np, dtype=torch.float32)
        lw = torch.as_tensor(log_w, dtype=torch.float32)       # symmetric: any copy's bin has the same density
        self.B = B.to(dev) if dev else B
        self.log_w = lw.to(dev) if dev else lw

    def to(self, dev):
        self.dev = dev
        self.B = self.B.to(dev)
        self.log_w = self.log_w.to(dev)
        return self

    def __call__(self, A_c: torch.Tensor) -> torch.Tensor:
        """Evaluates orientation prior on rotation matrices A_c of shape (..., 3, 3)."""
        u = A_c[..., 2, :].to(self.B.device)
        best_bin = (u.reshape(-1, 3) @ self.B.T).argmax(dim=-1)
        return self.log_w[best_bin].reshape(u.shape[:-1])


POCS_MAX_CONE_DEG = 45.0     # the worse directions of a missing cone lie within this of their axis (90 % of them)
# (synthetic 30 deg missing cone, found right: the half-map FSC read 7.7 A instead of 10.7 A while the map against the
# truth got worse, FSC 0.5 10.48 -> 10.66 A)
POCS_WARNING = ("POCS filled the half maps under the same mask, positivity and symmetry constraints, so they "
                "correlate by construction: this half-map FSC is not a validated resolution. Judge the map against a "
                "model.")


def missing_cone(dfsc: dict, cone_angle_deg: float = 0.0) -> tuple[np.ndarray, float, dict]:
    """(axis, half-angle in deg, note) of a missing cone from a directional FSC (diagnostics.directional_fsc_3d): each
    cone scored by its mean FSC over the band k143 / 2 - k143 of the global curve; the worse half of the scores' range
    are the cone's directions, its axis their principal direction, the half-angle cone_angle_deg or the 90th percentile
    of their angles to the axis. Refuses (ValueError) when no direction is clearly worse (scores within 0.05) or the
    worse directions are not one cone (90 % not within POCS_MAX_CONE_DEG). On the synthetic 30 deg cone (views within 60
    deg of z, box 64 at 3 A): axis (0, 0, 1.00), 22 deg; on 80 % of the views near z with the rest uniform (no cone):
    refused. An earlier version took every cone worse than 1.3 x the best per-cone resolution (shell-quantised, r 0.3 with the true
    cone vs 0.7 for the band mean) and the smallest |cos| of any: axis 44 deg off z, threshold 0.003 - nearly the whole
    sphere replaced."""
    if dfsc.get("status") == "not measured":
        raise ValueError("POCS: the directional FSC is not measured (mask too small for the cones' FSC to be more than "
                         "noise): there is no missing cone to find")
    u = np.asarray(dfsc["directions"], np.float64)
    F = np.asarray(dfsc.get("fsc_used", dfsc["fsc"]), np.float64)
    g = np.asarray(dfsc["fsc_global"], np.float64)
    below = np.flatnonzero(g[1:] < 0.143)
    k143 = int(below[0]) + 1 if len(below) else len(g)
    lo, hi = max(1, k143 // 2), max(k143, 2)
    sc = np.nanmean(F[:, lo:hi], axis=1)
    best, worst = float(np.nanmax(sc)), float(np.nanmin(sc))
    if not np.isfinite(worst) or best - worst < 0.05:
        raise ValueError(f"POCS: no viewing direction is clearly worse than the others (per-cone mean FSC {worst:.3f} - "
                         f"{best:.3f} in shells {lo}-{hi}): there is no missing cone to fill")
    bad = sc <= worst + 0.5 * (best - worst)
    ub = u[bad] / np.linalg.norm(u[bad], axis=1, keepdims=True)
    axis = np.linalg.eigh(ub.T @ ub)[1][:, -1]
    ang = np.degrees(np.arccos(np.clip(np.abs(ub @ axis), 0, 1)))
    spread = float(np.percentile(ang, 90))
    if spread > POCS_MAX_CONE_DEG:
        raise ValueError(f"POCS: the worse directions of the directional FSC are not one cone (90 % of them within "
                         f"{spread:.0f} deg of their axis, a cone is at most {POCS_MAX_CONE_DEG:.0f}): refusing to guess "
                         f"which frequencies are missing")
    half = float(cone_angle_deg) if cone_angle_deg and cone_angle_deg > 0 else spread
    return axis, half, dict(axis=[round(float(v), 4) for v in axis], half_angle_deg=round(half, 1),
                            spread_deg=round(spread, 1), worse_cones=int(bad.sum()), cones=int(len(sc)),
                            band_shells=[lo, hi])


def rot180_z(x: torch.Tensor) -> torch.Tensor:
    """x (z, y, x) turned 180 deg about the z axis through voxel n // 2 (the map's centre): a flip of y and x maps
    i -> n - 1 - i, about (n - 1) / 2, one voxel off for even boxes; the roll puts it back (the plain flip as a C2
    step: max error 0.49 on a unit blob)."""
    f = torch.flip(x, dims=[1, 2])
    return torch.roll(f, shifts=(1 - x.shape[1] % 2, 1 - x.shape[2] % 2), dims=(1, 2))


def pocs_inpaint_halves(h1: np.ndarray, h2: np.ndarray, mask: np.ndarray, apix: float,
                        sym: str = "C1", iters: int = 50, cone_angle_deg: float = 0.0,
                        dev=None) -> tuple[np.ndarray, np.ndarray, dict]:
    """EXPERIMENTAL (Sharpen pocs): fill a missing cone of each half map by alternating projections (POCS) - mask
    support, positivity inside the mask, the user's point group, and the measured Fourier coefficients outside the cone
    kept. The cone: `missing_cone` of the halves' directional FSC (refuses when there is none or it is not one cone).
    Each half is filled alone, but both under the same constraints, so their FSC rises by construction (POCS_WARNING);
    positivity does not hold for cryo-EM half maps (a T20S Refine3D: 56 % of the voxels in its mask negative). On a
    synthetic 30 deg missing cone (box 64 at 3 A; cone found at (0, 0, 1.00), 22 deg, 3.9 % of the grid) the map
    against the truth got worse - FSC 0.5 10.48 -> 10.66 A (50 iterations) / 11.05 A (200) / 11.56 A (35 deg cone) -
    while Sharpen's resolution went 10.67 -> 7.68 / 6.40 / 8.00 A (docs/preferred-orientation.md)."""
    from . import gpu
    from .diagnostics import directional_fsc_3d, directional_summary
    dev = torch.device(dev or gpu.default())
    t1 = torch.as_tensor(np.asarray(h1, np.float32), device=dev)
    t2 = torch.as_tensor(np.asarray(h2, np.float32), device=dev)
    tm = torch.as_tensor(np.asarray(mask, np.float32), device=dev)
    box = t1.shape[0]

    dfsc0 = directional_fsc_3d(t1.cpu(), t2.cpu(), apix, mask=tm.cpu(), device=dev)
    s0 = directional_summary(dfsc0)
    worst_res = s0["max_res_a"]
    axis_np, half_deg, cone = missing_cone(dfsc0, cone_angle_deg)
    axis_t = torch.as_tensor(axis_np, device=dev, dtype=torch.float32)
    cos_thresh = float(np.cos(np.deg2rad(half_deg)))
    sym_str = str(sym or "C1").strip().upper()

    kz = torch.fft.fftfreq(box, device=dev) * box
    ky = torch.fft.fftfreq(box, device=dev) * box
    kx = torch.arange(box // 2 + 1, device=dev, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(kz, ky, kx, indexing="ij")
    knorm = torch.sqrt(gz**2 + gy**2 + gx**2).clamp_min(1e-6)
    res_a = (box * apix) / knorm

    # directions are (x, y, z) as diagnostics' cones
    cos_k = torch.abs(gx * axis_t[0] + gy * axis_t[1] + gz * axis_t[2]) / knorm
    missing = (cos_k >= cos_thresh) & (res_a < (worst_res * 1.05))
    sampled = ~missing

    soft_m = tm.clamp(0.0, 1.0)

    def restore_half(h: torch.Tensor) -> torch.Tensor:
        f_orig = torch.fft.rfftn(h)
        x = h.clone()
        for _ in range(max(1, int(iters))):
            if sym_str == "C2":
                x = 0.5 * (x + rot180_z(x))
            elif sym_str != "C1":
                from .voltools import symmetrize_map
                x, _ = symmetrize_map(x, sym_str)
            x = x * soft_m
            x = torch.where(tm > 0.25, x.clamp_min(0.0), x * 0.0)
            F = torch.fft.rfftn(x)
            F = torch.where(sampled, f_orig, F)
            x = torch.fft.irfftn(F, s=x.shape)
        return x

    r1 = restore_half(t1)
    r2 = restore_half(t2)
    dfsc1 = directional_fsc_3d(r1.cpu(), r2.cpu(), apix, mask=tm.cpu(), device=dev)
    s1 = directional_summary(dfsc1)
    info = dict(before=s0, after=s1, iters=iters, axis=cone["axis"], cone=cone,
                cos_thresh=round(float(cos_thresh), 4), replaced=round(float(missing.float().mean()), 4),
                dfsc=dfsc1, warning=POCS_WARNING)
    return r1.cpu().numpy(), r2.cpu().numpy(), info


def rebalance_views(rot, tilt, half, score, s: RebalanceSettings, sym: str = "C1") -> dict:
    """The particles RebalanceViews keeps. Every particle counts at all 2 |G| of its equivalent directions
    (_view_density, as the continuous weights), so a view's count is the same whichever symmetry copy its pose was
    stored in; a bin over the cap keeps cap / count of the particles whose own direction falls in it (half sets in
    proportion, best first). The lowest-index copy alone (view_bins) gave bins of unequal area: uniform poses read up
    to 2.4 / 3.1 / 2.9 x the median bin in D2 / D7 / O, and the 70th-percentile cap removed 7 - 9 % of uniform data
    unevenly by view (simulated uniform poses). Returns keep (indices), cap, counts / kept_counts per bin (symmetric
    scale, one canonical bin's), own bins, number of bins."""
    from .abinitio import sphere_directions, symmetry_ops
    r, t = sphere_directions(s.bin_deg)
    Bt = torch.as_tensor(directions(r.numpy(), t.numpy()), dtype=torch.float32)
    D = torch.as_tensor(directions(np.asarray(rot), np.asarray(tilt)), dtype=torch.float32)
    ops = symmetry_ops(sym).float()
    nb = len(Bt)
    cb = torch.empty((len(D), 2 * len(ops)), dtype=torch.long)       # the bin of every equivalent direction
    for i in range(0, len(D), 65536):
        x = D[i:i + 65536]
        cb[i:i + 65536] = torch.stack([((sg * x @ S) @ Bt.T).argmax(1) for S in ops for sg in (1.0, -1.0)], 1)
    cb = cb.numpy()
    counts = np.bincount(cb.ravel(), minlength=nb).astype(np.float64)
    own = cb[:, 0]
    cap = cap_for(counts, s)
    # each particle thinned by the mean count over its copies' bins (the Fibonacci bins are not aligned with the
    # opposite / symmetry copies, so a bin also holds copies of particles whose own bin is emptier or fuller; the
    # densest copy instead biased the Poisson noise upward and thinned uniform views too: 73 % of a uniform background
    # kept vs 77 %); the pass below makes the cap exact
    f = np.minimum(1.0, cap / np.maximum(counts[cb].mean(1), 1e-9))
    quota = np.floor(np.bincount(own, weights=f, minlength=nb) + 1e-9).astype(np.int64)
    keep = rebalance(own, half, score, quota, s.seed, s.keep if score is not None else "random")
    # the rounding inside each own bin can leave a bin a few copies over the cap: drop its worst kept particles (by
    # score, else at random) until none is over
    kept = np.zeros(len(own), bool)
    kept[keep] = True
    rank = (np.asarray(score, np.float64) if score is not None and s.keep == "best"
            else np.random.default_rng(s.seed + 1).random(len(own)))
    for _ in range(50):
        kc_ = np.bincount(cb[kept].ravel(), minlength=nb)
        over = np.flatnonzero(kc_ > cap)
        if not len(over):
            break
        for k in over:
            mem = np.flatnonzero(kept & (cb == k).any(1))
            n_in = (cb[mem] == k).sum(1)                 # a particle can have several copies in one bin
            excess = int(n_in.sum()) - cap
            if excess > 0:                               # the worst first, until their copies cover the excess
                o = np.argsort(rank[mem])
                n_drop = int(np.searchsorted(np.cumsum(n_in[o]), excess)) + 1
                kept[mem[o[:n_drop]]] = False
    else:
        raise RuntimeError("rebalance: bins still over the cap after 50 passes")
    keep = np.flatnonzero(kept)
    _, _, kc, _ = _view_density(np.asarray(rot)[keep], np.asarray(tilt)[keep], sym, s.bin_deg, smooth_deg=0.0)
    return dict(keep=keep, cap=cap, counts=counts, kept_counts=kc, own=own, bins=nb)


def cap_for(counts: np.ndarray, s: RebalanceSettings) -> int:
    occ = counts[counts > 0]
    if s.cap == "count":
        return int(s.cap_count)
    return max(1, int(math.ceil(np.percentile(occ, s.cap_percentile)))) if len(occ) else 1


def _poses_input(project: Project, ref):
    """(the input job, its class, the job holding the poses)."""
    from .jobinputs import parse_ref, poses_of
    jr, k = parse_ref(ref)
    j = project.job(jr)
    q = poses_of(project, j)
    if q is None:
        raise ValueError(f"{j.name} holds no 3D poses: give a refinement, a 3D classification (\"job:class\") or a "
                         f"selection of one")
    return j, int(k or 0), q


def rebalance_job(project: Project, particles, s: RebalanceSettings, label: str = "") -> Job:
    """particles: a job holding 3D poses (a refinement, "job:class" of a classification, a Select of one ...)."""
    from .abinitio import symmetry_ops
    if s.cap not in CAPS:
        raise ValueError(f"cap={s.cap!r}: one of {', '.join(CAPS)}")
    if s.keep not in KEEP:
        raise ValueError(f"keep={s.keep!r}: one of {', '.join(KEEP)}")
    if s.cap == "count" and s.cap_count < 1:
        raise ValueError("cap count: set cap_count, the most particles a bin keeps")
    if s.cap == "percentile" and not 0 < s.cap_percentile <= 100:
        raise ValueError("cap_percentile: between 0 and 100")
    if not 1.0 <= s.bin_deg <= 45.0:
        raise ValueError("bin_deg: 1 - 45 degrees")
    sym = str(s.sym or "C1").strip().upper()
    symmetry_ops(sym)                               # (an unknown group raises here)
    j, k, q = _poses_input(project, particles)
    ins = [j] + ([q] if q.id != j.id else [])
    cls = list(s.classes) or ([k] if k else [])
    tag = f"{'p%g' % s.cap_percentile if s.cap == 'percentile' else 'n%d' % s.cap_count}"
    return project.new_job("RebalanceViews", dict(params_of(s), sym=sym, classes=cls, particles=j.id, poses=q.id),
                           ins, label or f"{tag}_on{j.id:03d}")


def pose_rows(project: Project, j: Job, q: Job, cls, log) -> dict:
    """The particles of j with the 3D poses of q: uid, rot, tilt, psi, shift_x_a / shift_y_a, half, score (or None),
    movie; one row per particle (symmetry-expanded rows: the best copy), only the given 1-based classes of a job with
    classes; a Select / ParticleSets j: only its uids. (RebalanceViews, ClassAverages from 3D poses.)"""
    from .jobs import refinement_poses
    from .project import has_classes
    cls = [int(c) for c in cls or ()]
    if has_classes(q) and not cls and j.id != q.id:     # a selection of a classification: its particles, any class
        cls = [int(c) + 1 for c in np.unique(np.asarray(project.table(q, "particles").read(["cls"])["cls"]))
               if int(c) >= 0]
    if has_classes(q):
        if not cls:
            raise ValueError(f"{q.name} has classes: choose them (classes, or \"job:class\")")
        parts = [refinement_poses(project, q, c, log) for c in cls]
        p = {key: np.concatenate([x[key] for x in parts]) for key in parts[0]}
    else:
        p = refinement_poses(project, q, 0, log)
    if j.id != q.id and "uid" in project.table(j, "particles").columns:
        mine = np.asarray(project.table(j, "particles").read(["uid"])["uid"], np.int64)
        sel = np.isin(np.asarray(p["uid"], np.int64), mine)
        p = {key: np.asarray(v)[sel] for key, v in p.items()}
    score = p.get("fit", p.get("maxprob"))
    n = len(p["uid"])
    sh = [np.asarray(p[c], np.float64) if c in p else np.zeros(n) for c in ("shift_x_a", "shift_y_a")]
    return dict(uid=np.asarray(p["uid"], np.int64), rot=np.asarray(p["rot"], np.float64),
                tilt=np.asarray(p["tilt"], np.float64), psi=np.asarray(p["psi"], np.float64),
                shift_x_a=sh[0], shift_y_a=sh[1],
                half=None if "half" not in p else np.asarray(p["half"]),
                score=None if score is None else np.asarray(score, np.float64), movie=np.asarray(p["movie"]),
                copy=np.asarray(p["copy"], np.int64) if "copy" in p else None)   # (the copy whose pose this is)


def _read(project: Project, job: Job, s: RebalanceSettings, log) -> dict:
    """The input's particles with their poses (pose_rows)."""
    return pose_rows(project, project.job(job.params["particles"]), project.job(job.params["poses"]),
                     job.params.get("classes"), log)


@logged
def run_rebalance(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from . import diagnostics as dg
    from .plots3d import bins_figure, views_grid_figure
    job = project.job(job)
    s = settings_of(job, RebalanceSettings)
    t0 = time.perf_counter()
    p = _read(project, job, s, log)
    n = len(p["uid"])
    if n == 0:
        raise ValueError("no particles with poses")
    rv = rebalance_views(p["rot"], p["tilt"], p["half"], p["score"], s, job.params["sym"])
    keep, cap, counts, kc, nb = rv["keep"], rv["cap"], rv["counts"], rv["kept_counts"], rv["bins"]
    if not len(keep):               # (a Select of nothing: refused before it is written)
        raise ValueError(f"RebalanceViews keeps no particle of {n:,}: with a cap of {cap} per bin every bin's share "
                         f"rounds down to 0 (each particle counts at its {job.params['sym']} and opposite copies, so a "
                         f"view on a symmetry axis puts several copies in one bin): a higher cap")
    log(f"[rebalance] {n:,} particles in {int((counts > 0).sum())} of {nb} view bins ({s.bin_deg:g} deg, "
        f"{job.params['sym']}); cap {cap} per bin: {len(keep):,} kept ({100 * len(keep) / n:.1f} %)")
    A = ab.euler_to_matrix(torch.as_tensor(p["rot"]), torch.as_tensor(p["tilt"]), torch.as_tensor(p["psi"])).float()
    st0, st1 = dg.angular_stats(A, job.params["sym"]), dg.angular_stats(A[torch.as_tensor(keep)], job.params["sym"])
    views_grid_figure(job.out("rebalance.png"),
                      [("all", p["rot"], p["tilt"], st0), (f"rebalanced (cap {cap} per bin)", p["rot"][keep],
                                                           p["tilt"][keep], st1)],
                      f"{job.name} · poses of {project.job(job.params['poses']).name} · {job.params['sym']}",
                      heading="Rebalanced orientations: viewing directions", sym=job.params["sym"])
    bins_figure(job.out("rebalance_bins.png"), counts, kc, cap,
                f"{job.name} · {nb} bins of ~{s.bin_deg:g} deg, opposite and {job.params['sym']}-related "
                f"directions together", n, len(keep), 2 * len(ab.symmetry_ops(job.params["sym"])))
    src = project.job(job.params["particles"])
    # the Select is made from the poses job, so it keeps the poses and half sets: one made from a Select or a
    # ParticleSets input (a selection of a selection) held images only (jobinputs.poses_of follows one level)
    qj = project.job(job.params["poses"])
    cls = job.params.get("classes") or []
    rej = np.setdiff1d(p["uid"], p["uid"][keep])
    sel = project.select(qj, p["uid"][keep], label=f"rebalanced_of{job.id:03d}",
                         note=f"{len(keep):,} of {n:,} particles of {src.name}"
                              + (f" (classes {cls})" if cls else "")
                              + f", at most {cap} per view bin ({job.name})", inputs=(job,), rejected=rej)
    project.update_params(sel, rebalance=job.id, classes=cls)
    project.update_params(job, select=sel.id)              # (jobrules.FOLLOW: the next steps take the Select)
    hk = None if p["half"] is None else [int((p["half"][keep] == h).sum()) for h in (0, 1)]
    h0 = None if p["half"] is None else [int((p["half"] == h).sum()) for h in (0, 1)]
    summ = dict(particles=n, kept=int(len(keep)), kept_share=round(len(keep) / n, 4), cap=int(cap),
                bins=int(nb), bins_occupied=int((counts > 0).sum()), bin_max_before=int(counts.max()),
                bin_max_after=int(kc.max()), bin_median_before=float(np.median(counts[counts > 0])),
                halves_before=h0, halves_after=hk, sym=job.params["sym"], keep=s.keep if p["score"] is not None else "random",
                scf_before=st0.get("scf"), scf_after=st1.get("scf"), occupied_before=st0.get("occupied"),
                occupied_after=st1.get("occupied"), top10_before=st0.get("top10_share"),
                top10_after=st1.get("top10_share"), select=sel.name, select_id=sel.id,
                next=f"Reconstruct from poses (or Refine3D) with particles {sel.name}; compare its directional FSC "
                     f"(cFAR, sphericity) and resolution with the full set's - and with a random subset of the same "
                     f"size, which shows what the smaller number alone costs",
                seconds=round(time.perf_counter() - t0, 1), warnings=[EXPERIMENTAL_WARNINGS["RebalanceViews"]])
    if len(keep) == n:
        summ["warnings"].append(f"no bin holds more than the cap ({cap}): nothing was removed")
    if summ["kept_share"] < 0.2:
        summ["warnings"].append(f"only {100 * summ['kept_share']:.0f} % of the particles kept: the map may lose more "
                                f"in signal than it gains in isotropy (a higher cap_percentile keeps more)")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if not s.get("kept"):
        return ""
    return (f"{s['kept']:,} of {s['particles']:,} kept · SCF {s.get('scf_before')} → {s.get('scf_after')}"
            + warn_mark(s).replace(" · ", " "))


def spec():
    """The RebalanceViews entry of jobs.registry()."""
    from .jobs import _IMPORTED, _POSES_CLS
    from .jobspec import Input, JobSpec
    return JobSpec("RebalanceViews", "fewer particles from over-full viewing directions: each view bin capped, the "
                   "halves kept, a Select job of the rest", RebalanceSettings,
                   (Input("particles", _POSES_CLS + _IMPORTED + ("Select", "ParticleSets"), kind="poses",
                          doc="particles with 3D poses: a refinement, one class of a classification (\"job:class\"), "
                              "or a selection of one"),),
                   rebalance_job, run_rebalance, key=key, figures=("rebalance.png", "rebalance_bins.png"))
