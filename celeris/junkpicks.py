# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picks on ice crystals and other contamination, on edges (hole rims, cracks, crystal rims) and on the carbon film.

The region filter of the pickers (regions.MIN_ICE) asks for a little ice within half a diameter: it keeps nearly every
true particle and nearly every pick on junk. junk_reason asks what lies under the pick itself:

    contamination / edge   P(junk) of the junk network (junknet.py, learned from hand-drawn masks) above JUNK; the
                    region map names which of the two
    carbon          beyond a hole edge (manualpick.carbon_cells), when the hole has picks too: an empty bright side is
                    a tear in the ice or the vacuum, and the dense side is then the ice (CARBON_HOLE);
                    and unless the region map calls the bright side film rather than ice and the dense side the
                    better ice: a thin support film beside good ice looks like a hole beside carbon

    speck           (also "contamination") a small dark speck: P(junk) above SPECK_P, below JUNK, and the pick's
                    centre darker than its ring by more than SPECK_Z robust spreads of that value over the
                    micrograph's picks (speck_z) - darkness alone takes particles of high contrast, a lower
                    P(junk) alone takes clean ice; together they keep both

Particles of very high contrast can look like small crystals to a network. When more than half of the best-scoring
quarter of a micrograph's picks would be contamination or edge, it has taken the particles for junk, and these two are
not used on that micrograph (particles_as_junk).

JUNK was chosen on five hand-masked data sets and checked on seven others (docs/training.md, junk network).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .junknet import JunkMap, junk_prob
from .regions import CLASSES, JUNK_TRUST, ZERO_MEAN, RegionMap

REASONS = ("", "contamination", "edge", "carbon")      # the codes of junk_reason: 0 = not junk
JUNK = 0.4                   # P(junk) above which a pick is left out
CARBON_HOLE = 0.5            # picks per area in the hole, at least this x those on the dense side, for it to be carbon
BEST, BEST_MIN = 0.25, 10    # the best-scoring share of the picks that particles_as_junk looks at; fewest picks for it
SPECK_Z, SPECK_P = 2.0, 0.3  # speck: darker than its ring by this many spreads of the picks, and P(junk) above this
SPECK_A, SPECK_MIN = 8.5, 10 # the sampling (A/px) speck_z measures at; fewest picks on a micrograph for its spread


def junk_codes(jm: JunkMap, rm: RegionMap, xy_a: np.ndarray) -> np.ndarray:
    """uint8 codes of REASONS at positions (A), without carbon. Nothing is junk when the map calls more than
    regions.JUNK_TRUST of the micrograph junk."""
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    on = (jm.prob > JUNK).cpu().numpy()
    if not len(xy) or on.mean() > JUNK_TRUST:
        return np.zeros(len(xy), np.uint8)
    g = rm.gated()
    e, c = (g[CLASSES.index(k)].cpu().numpy() for k in ("edge", "contamination"))
    iy = np.clip((xy[:, 1] / rm.apix_y).astype(int), 0, e.shape[0] - 1)
    ix = np.clip((xy[:, 0] / rm.apix_x).astype(int), 0, e.shape[1] - 1)
    return np.where(on[jm.index(xy)], np.where(e[iy, ix] > c[iy, ix], 2, 1), 0).astype(np.uint8)


def carbon_at(rm: RegionMap, mic, apix: float, xy_a: np.ndarray, picked: np.ndarray, diameter_a: float,
              dark: bool = True) -> np.ndarray:
    """Which positions lie on carbon. picked: the positions that count as picks (the hole must have some)."""
    import torch
    from . import manualpick as mp
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    zm = mp.zone_maps(mic, apix, SimpleNamespace(diameter_a=diameter_a, dark=dark))
    carbon, c = np.asarray(zm["carbon"], bool), zm["cell_a"]
    if not len(xy) or not carbon.any() or carbon.all():
        return np.zeros(len(xy), bool)
    x = mic.float()
    if float(x.mean()) < ZERO_MEAN * float(x.std()):           # mean-subtracted: no level that tells carbon from ice
        return np.zeros(len(xy), bool)
    ice, film = (rm.gated()[CLASSES.index(k)].cpu() for k in ("ice", "film"))
    dense = torch.nn.functional.interpolate(torch.as_tensor(carbon).float()[None, None], size=film.shape)[0, 0] > 0.5
    if dense.any() and not dense.all():
        hole_ice = float(ice[~dense].mean())
        if float(film[~dense].mean()) > hole_ice and float(ice[dense].mean()) > hole_ice:
            return np.zeros(len(xy), bool)
    on = carbon[np.clip((xy[:, 1] / c).astype(int), 0, carbon.shape[0] - 1),
                np.clip((xy[:, 0] / c).astype(int), 0, carbon.shape[1] - 1)]
    picked = np.asarray(picked, bool)
    n_hole, n_on = int((~on & picked).sum()), int((on & picked).sum())
    if n_hole / (~carbon).sum() < CARBON_HOLE * n_on / carbon.sum():
        return np.zeros(len(xy), bool)
    return on


def speck_z(mic, apix: float, xy_a: np.ndarray, picked: np.ndarray, diameter_a: float, dark: bool = True) -> np.ndarray:
    """How much darker each position's centre (within 0.35 diameter) is than its ring (0.6 - 0.9 diameter), on the
    micrograph binned to about SPECK_A A/px, in robust spreads (1.4826 x median absolute deviation) of that value over
    the picks, from their median; zeros with fewer than SPECK_MIN picks. Light particles (dark=False): lighter."""
    import torch
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    picked = np.asarray(picked, bool)
    if picked.sum() < SPECK_MIN:
        return np.zeros(len(xy))
    g = torch.as_tensor(mic).float()
    f = max(1, int(round(SPECK_A / apix)))
    if f > 1:
        g = torch.nn.functional.avg_pool2d(g[None, None], f)[0, 0]
    a = apix * f
    r = 0.5 * diameter_a / a
    n = int(np.ceil(0.9 * diameter_a / a))
    dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(dy, dx)
    disc, ring = rr <= 0.7 * r, (rr >= 1.2 * r) & (rr <= 1.8 * r)
    h, w = g.shape
    iy = np.clip((xy[:, 1] / a).astype(int), 0, h - 1)
    ix = np.clip((xy[:, 0] / a).astype(int), 0, w - 1)

    def mean(m):                                            # mean of the micrograph over the offsets m at each position
        y = torch.as_tensor(np.clip(iy[:, None] + dy[m][None], 0, h - 1), device=g.device)
        x = torch.as_tensor(np.clip(ix[:, None] + dx[m][None], 0, w - 1), device=g.device)
        return torch.cat([g[y[i:i + 4096], x[i:i + 4096]].mean(1) for i in range(0, len(y), 4096)]).cpu().numpy()
    v = (mean(ring) - mean(disc)) * (1 if dark else -1)
    ref = v[picked]
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    return (v - med) / mad if mad > 0 else np.zeros(len(xy))


def particles_as_junk(junk: np.ndarray, score: np.ndarray, picked: np.ndarray) -> bool:
    """Whether the region map takes the particles themselves for junk: more than half of the best-scoring quarter of
    the picks lie on it."""
    j, s = np.asarray(junk, bool)[picked], np.asarray(score, np.float64)[picked]
    if len(j) < BEST_MIN:
        return False
    best = np.argsort(-s, kind="stable")[:max(5, int(np.ceil(BEST * len(j))))]
    return bool(j[best].mean() > 0.5)


def junk_reason(rm: RegionMap, mic, apix: float, xy_a: np.ndarray, score: np.ndarray, picked: np.ndarray,
                diameter_a: float, dark: bool = True, jm: JunkMap | None = None, on_carbon: bool = False) -> np.ndarray:
    """uint8 per position: 0 or the index in REASONS. jm: the micrograph's junk map (None: made here). on_carbon: the
    sample sticks to the film (the jobs' pick_on_carbon) - no carbon rule, and P(junk), which covers the film, counts
    only where the region map sees a crystal or an edge too."""
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, np.uint8)
    jm = jm or junk_prob(mic, apix, dark)
    out = junk_codes(jm, rm, xy)
    p = jm.prob.cpu().numpy()
    if (p > JUNK).mean() <= JUNK_TRUST:
        maybe = (out == 0) & (p[jm.index(xy)] > SPECK_P)
        if maybe.any():
            out[maybe & (speck_z(mic, apix, xy, picked, diameter_a, dark) > SPECK_Z)] = 1
    if particles_as_junk(out > 0, score, np.asarray(picked, bool)):
        out = np.zeros(len(xy), np.uint8)
    if on_carbon:
        g = rm.at(xy)
        seen = g[:, CLASSES.index("edge")] + g[:, CLASSES.index("contamination")] > 0.5
        out[~seen] = 0
        return out
    out[(out == 0) & carbon_at(rm, mic, apix, xy, picked, diameter_a, dark)] = 3
    return out


def region_column(rm: RegionMap, mic, apix: float, xy_a: np.ndarray, score: np.ndarray, picked: np.ndarray,
                  diameter_a: float, dark: bool = True, jm: JunkMap | None = None, on_carbon: bool = False) -> np.ndarray:
    """The pick column "region": P(ice) within half a diameter (RegionMap.ice_margin), 0 where the pick
    lies on junk - so the job's limit, the page's slider and every later re-threshold leave it out, and a limit of 0
    keeps it."""
    region = rm.ice_margin(xy_a, 0.5 * diameter_a)
    why = junk_reason(rm, mic, apix, xy_a, score, picked, diameter_a, dark, jm, on_carbon)
    if on_carbon and len(region):                # (a sample on the film: the film's own probability counts as ice)
        region = np.maximum(region, rm.at(np.asarray(xy_a, np.float32).reshape(-1, 2))[:, CLASSES.index("film")])
    return np.where(why > 0, 0.0, region).astype(np.float32)

