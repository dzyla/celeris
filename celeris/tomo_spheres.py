# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Spheres of TomoPick (mode spheres) refined against the tomogram and judged one by one.

The shell search (tomo_pick.shells_mode: FLCF of spherical shells on a binned tomogram, radii in steps of a quarter
shell width) gives candidate centres and radii. Each candidate is then fitted on the tomogram at its own voxel size:

- rays: RAYS directions over the sphere; a ray is used only where the tomogram can show a membrane whose normal is
  that direction (some tilt's central plane passes within asin(VISIBLE) of it: the missing wedge hides the caps whose
  normal is near the beam) and where its whole profile lies inside the tomogram (spheres cut by an edge keep their
  inside half);
- along each ray, the shell is where a dark band of the shell's width is darkest against its two flanks (band
  response, in standard deviations of the band-passed tomogram);
- centre and radius = a robust least-squares sphere through those points (soft L1, scale FIT_SCALE_A: rays that meet
  a neighbouring sphere or nothing do not pull it); repeated with a narrower window (ITERATIONS).

A sphere's completeness = the share of its used rays whose band response at the fitted radius exceeds BAND_MIN: a
closed shell (vesicle, virus-like particle) is near 1, the arcs of neighbouring spheres, beads and edges that the
shell search also scores are low. Spheres are ranked by completeness, a sphere within OVERLAP x the larger radius of a
better one is the same object (dropped), and the threshold is applied to completeness.

Limits: the band is scored from 2 x (width / 2 + flank) outside the centre (smaller spheres are not fitted: radius >=
~2 shell widths); for an even number of samples across the band the position read is half a sample (2.5 Å) outward.

Measured: HIV-1 Gag VLPs of the RELION 5 tutorial.
"""
from __future__ import annotations

import math

import numpy as np
import torch

RAYS = 1500                 # ray directions per sphere (Fibonacci lattice)
VISIBLE = 0.17              # completeness: a direction is seen when a tilt's plane passes within asin(0.17) of it
VISIBLE_FIT = 0.3           # fit: wider (rays nearer the beam, blurred by the wedge, still place the shell)
# (HIV tutorial dev series TS_01/03/43, 28 lattice VLPs: fit / completeness limits 0.17 / 0.17
#  found 27, 5 extra, centre error median 26.3 A, |dz| 15.5; 0.3 / 0.3 26, 2, 21.8, 11.2; 0.3 / 0.17 (with
#  SPHERE_CANDIDATE_K 1) 28, 4, 23.8, 11.2; 0.4 / 0.17 28, 4, 23.4, 8.8)
BAND_MIN = 0.5              # band response (sd of the band-passed tomogram) of a ray that holds the shell
FIT_SCALE_A = 15.0          # soft-L1 scale of the sphere fit (Å)
ITERATIONS = 5              # fits, the ray window narrowing from WINDOW_A by 0.7 each time (not below 60 Å)
WINDOW_A = 200.0
FLANK_FRACTION = 0.5        # each flank = half the shell width
OVERLAP = 0.6               # two spheres closer than this x the larger radius are one object
STEP_A = 5.0                # sampling along a ray (Å)
MIN_RAYS = 30               # fewer rays than this (seen and inside): no fit, and completeness 0


def directions(n: int = RAYS) -> np.ndarray:
    from .tomo_pick import fibonacci_sphere
    return fibonacci_sphere(n)


def visible(dirs: np.ndarray, beam_normals: np.ndarray | None, limit: float = VISIBLE) -> np.ndarray:
    """Directions (n, 3) whose membranes the tilts show: some tilt's beam is within asin(limit) of perpendicular to
    it (beam_normals (T, 3): tomo_pick.TiltTransfer.normals). None: every direction."""
    if beam_normals is None or len(beam_normals) == 0:
        return np.ones(len(dirs), bool)
    return np.abs(dirs @ np.asarray(beam_normals, np.float64).T).min(1) < limit


def prepared(tomo, width_a: float) -> torch.Tensor:
    """The tomogram band-passed for the rays (difference of Gaussians: sigma width / 8 Å minus 200 Å), in units of
    its standard deviation, dense = positive when invert (the caller flips the sign)."""
    v = tomo.data.float()
    shape = tuple(v.shape)
    dev = v.device
    a = [float(x) for x in tomo.apix]
    ks = [torch.fft.fftfreq(n, d=ap, device=dev) for n, ap in zip(shape[:2], a[:2])]
    kx = torch.fft.rfftfreq(shape[2], d=a[2], device=dev)
    k2 = ks[0][:, None, None] ** 2 + ks[1][None, :, None] ** 2 + kx[None, None, :] ** 2
    s_lo, s_hi = max(width_a / 8.0, 1e-3), 200.0
    g = torch.exp(-2 * math.pi ** 2 * s_lo ** 2 * k2) - torch.exp(-2 * math.pi ** 2 * s_hi ** 2 * k2)
    out = torch.fft.irfftn(torch.fft.rfftn(v) * g, s=shape)
    return out / out.std().clamp_min(1e-12)


class Rays:
    """Profiles of a prepared tomogram along the rays of spheres."""

    def __init__(self, vol: torch.Tensor, tomo, dirs: np.ndarray, seen: np.ndarray, seen_fit: np.ndarray | None = None):
        self.vol = vol[None, None]
        self.tomo = tomo
        self.dirs = np.asarray(dirs, np.float64)
        self.seen = np.asarray(seen, bool)
        self.seen_fit = self.seen if seen_fit is None else np.asarray(seen_fit, bool)
        self.shape = np.array(vol.shape, np.float64)

    def sample(self, c, r: float, t: np.ndarray, for_fit: bool = False):
        """(profiles (n_used, len(t)) numpy, used direction indices): rays seen (for_fit: by the fit's wider limit)
        and wholly inside the tomogram."""
        X = np.asarray(c, np.float64)[None, None] + self.dirs[:, None] * (r + t)[None, :, None]
        vx = self.tomo.to_voxel(X.reshape(-1, 3))                    # (z, y, x) voxels
        inside = ((vx >= 0) & (vx <= self.shape - 1)).all(1).reshape(len(self.dirs), len(t)).all(1)
        use = np.flatnonzero(inside & (self.seen_fit if for_fit else self.seen))
        if len(use) == 0:
            return np.zeros((0, len(t))), use
        v = vx.reshape(len(self.dirs), len(t), 3)[use]
        g = torch.as_tensor(2 * v[..., ::-1] / np.maximum(self.shape[::-1] - 1, 1) - 1, dtype=torch.float32,
                            device=self.vol.device)
        p = torch.nn.functional.grid_sample(self.vol, g[None, :, :, None, :].contiguous(), mode="bilinear",
                                            align_corners=True)
        return p[0, 0, :, :, 0].cpu().numpy().astype(np.float64), use


def band_response(g: np.ndarray, width_a: float, step: float = STEP_A) -> np.ndarray:
    """(n, T) profiles -> (n, T) response of a dark band of width_a centred at each sample against its two flanks
    (FLANK_FRACTION x width each): mean of the flanks minus mean of the band; -inf where the windows do not fit."""
    w = max(1, int(round(width_a / step)))
    f = max(1, int(round(FLANK_FRACTION * width_a / step)))
    cs = np.concatenate([np.zeros((g.shape[0], 1)), np.cumsum(g, 1)], 1)
    T = g.shape[1]
    t = np.arange(T)
    a, b = t - w // 2, t + w - w // 2
    ok = (a - f >= 0) & (b + f <= T)
    R = np.full(g.shape, -np.inf)
    a, b = a[ok], b[ok]
    R[:, ok] = (cs[:, a] - cs[:, a - f] + cs[:, b + f] - cs[:, b]) / (2 * f) - (cs[:, b] - cs[:, a]) / w
    return R


def _reach(width_a: float) -> float:
    return width_a / 2 + FLANK_FRACTION * width_a


def fit(rays: Rays, c, r: float, width_a: float, min_rays: int = 0):
    """A candidate sphere (centre (3,) Å, radius Å) refined: (centre, radius) or None (too few rays seen / inside)."""
    from scipy.optimize import least_squares
    min_rays = min_rays or MIN_RAYS
    c = np.asarray(c, np.float64)
    r = float(r)
    for it in range(ITERATIONS):
        W = max(60.0, WINDOW_A * 0.7 ** it) + _reach(width_a)
        t = np.arange(-W, W + 1e-6, STEP_A)
        t = t[r + t > _reach(width_a)]                               # (never through the centre)
        if len(t) < 3:
            return None
        g, use = rays.sample(c, r, t, for_fit=True)
        if len(use) < min_rays:
            return None
        R = band_response(g, width_a)
        k = R.argmax(1)
        s = R[np.arange(len(k)), k]
        good = np.isfinite(s) & (s > 0)
        if good.sum() < min_rays:
            return None
        pts = c + rays.dirs[use[good]] * (r + t[k[good]])[:, None]

        def res(p):
            return np.linalg.norm(pts - p[:3], axis=1) - p[3]
        sol = least_squares(res, np.r_[c, r], loss="soft_l1", f_scale=FIT_SCALE_A)
        c, r = sol.x[:3], float(sol.x[3])
        if not np.all(np.isfinite(sol.x)) or r <= _reach(width_a):
            return None
    return c, r


def completeness(rays: Rays, c, r: float, width_a: float) -> tuple[float, int]:
    """(share of the used rays whose band response at radius r exceeds BAND_MIN, number of rays used); 0 with fewer
    than MIN_RAYS rays (a sphere mostly outside the tomogram or in the missing wedge)."""
    n = int(math.ceil(_reach(width_a) / STEP_A))
    t = STEP_A * np.arange(-n, n + 1)                            # (centred: t = 0 at index n)
    g, use = rays.sample(c, r, t)
    if len(use) < MIN_RAYS:
        return 0.0, int(len(use))
    R = band_response(g, width_a)[:, n]
    return float(np.mean(R > BAND_MIN)), int(len(use))


def refine(tomo, beam_normals, centres: np.ndarray, radii: np.ndarray, width_a: float, invert: bool,
           r_min_a: float, r_max_a: float, log=None) -> dict:
    """Candidates (n, 3) Å / (n,) Å refined and judged: dict of arrays x_a, y_a, z_a, radius_a, score (completeness),
    shell (candidate index), rays (used), best first by completeness, duplicates and radii outside
    [r_min - width / 2, r_max + width / 2] dropped."""
    vol = prepared(tomo, width_a)
    if not invert:
        vol = -vol                                                   # (the band is dense: dark in the default)
    dirs = directions()
    rays = Rays(vol, tomo, dirs, visible(dirs, beam_normals, VISIBLE), visible(dirs, beam_normals, VISIBLE_FIT))
    lo, hi = r_min_a - width_a / 2, r_max_a + width_a / 2
    got = []
    for i, (c, r) in enumerate(zip(np.asarray(centres, np.float64), np.asarray(radii, np.float64))):
        f = fit(rays, c, r, width_a)
        if f is None or not lo <= f[1] <= hi:
            continue
        comp, n = completeness(rays, f[0], f[1], width_a)
        if n < MIN_RAYS:                                         # (not judged: never kept, whatever the threshold)
            continue
        got.append((comp, f[0], f[1], i, n))
    got.sort(key=lambda g: -g[0])
    kept = []
    for g in got:
        if any(np.linalg.norm(g[1] - k[1]) < OVERLAP * max(g[2], k[2]) for k in kept):
            continue
        kept.append(g)
    del vol, rays
    C = np.array([k[1] for k in kept]).reshape(-1, 3)
    return dict(x_a=C[:, 0], y_a=C[:, 1], z_a=C[:, 2], radius_a=np.array([k[2] for k in kept], np.float64),
                score=np.array([k[0] for k in kept], np.float32), shell=np.array([k[3] for k in kept], np.int32),
                rays=np.array([k[4] for k in kept], np.int32))
