# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), the landscape of one set of coordinates: populations, free energies, errors over
replicas, sensitivity to the settings, the particles' states and the direction along the route."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

import math
import time

import numpy as np

from .statepath_grid import (
    Grid, SMOOTH_CANDIDATES, _blur, choose_smoothing, deconvolve, free_energy, histograms, make_grid, noise_groups)
from .statepath_basins import (
    _minima, ambiguous_region, basin_saddles, basin_stats, connect, persistence_basins, reproducible_smoothing,
    seeded_basins, significant_basins)


# ================================================================================================ the landscape
def landscape(zhat: np.ndarray, var: np.ndarray | None, half: np.ndarray | None, mic: np.ndarray | None,
              n_grid: int = 0, deconvolve_noise: bool = True, min_barrier: float = 0.5, min_population: float = 0.02,
              n_boot: int = 50, seed: int = 0, iters: int = 300, smooth: float | None = None, zh=None, zh_var=None,
              log=print, sensitivity_check: bool = True, route_order: list | None = None) -> dict:
    """The whole landscape from measured coordinates zhat (n, d) with noise variances var (n, d) (None: no
    deconvolution, the density of the measurements), half sets and micrographs (bootstrap units). zh / zh_var: each
    particle's coordinates in its own half set's model (Modes3D's half check), for the half-set estimates (else the
    halves' particles at the full model's coordinates). route_order: the states' order the user gives (state numbers;
    empty: the states connected by their distances, `describe`). Returns grid, w
    (deconvolved density), G, G_obs (measurements' density), labels, basins (table), saddles, tree, order, the
    bootstrap and half-set estimates."""
    t0 = time.time()
    zhat = np.atleast_2d(np.asarray(zhat, np.float64))
    if zhat.shape[0] == 1 and zhat.shape[1] > 1 and (var is None or np.ndim(var) == 1):
        zhat = zhat.T
    n, d = zhat.shape
    rng = np.random.default_rng(seed)
    if var is None or not deconvolve_noise:
        var_ = np.zeros((n, d))
    else:
        var_ = np.atleast_2d(np.asarray(var, np.float64)).reshape(n, d)
    half = np.asarray(half) if half is not None else rng.permutation(n) % 2
    if mic is None:
        mic = np.arange(n)
    mic = np.asarray(mic)
    grid = make_grid(zhat, n_grid)
    groups = noise_groups(var_, grid)
    hist = histograms(grid, zhat, groups)
    if smooth is None:
        cv = choose_smoothing(grid, zhat, groups, half, iters=min(iters, 200))
        rep = reproducible_smoothing(grid, zhat, groups, half, cv["smooth"], min(iters, 200), min_barrier,
                                     min_population)
        cv.update(cross_validated=cv["smooth"], smooth=rep["smooth"], structure=rep["trials"])
        smooth = cv["smooth"]
        merge_note = smoothing_merge_note(rep["trials"], smooth)
    else:
        cv = dict(smooth=float(smooth), trials=[])
        merge_note = None
    w = deconvolve(hist, groups, smooth, iters)
    G = free_energy(w)
    # the measurements' own density (no deconvolution), the same smoothing: what one reads without the noise model
    obs = _blur(hist.sum(0), max(smooth, 0.5))
    obs = obs / max(obs.sum(), 1e-300)
    G_obs = free_energy(obs)
    pb = persistence_basins(G, min_barrier)
    labels = pb["labels"]
    # bootstrap over micrographs (warm starts) and the two halves fitted separately
    um, inv = np.unique(mic, return_inverse=True)
    G_boot, w_boot = [], []
    for b in range(int(n_boot)):
        cnt = np.bincount(rng.integers(0, len(um), len(um)), minlength=len(um)).astype(np.float64)
        # each replica from the flat start, as the full fit: a warm start from w would hand it w's own artefacts
        wb = deconvolve(histograms(grid, zhat, groups, cnt[inv]), groups, smooth, iters)
        w_boot.append(wb)
        G_boot.append(free_energy(wb))
    G_boot = np.asarray(G_boot) if G_boot else None
    w_boot = np.asarray(w_boot) if w_boot else None
    if zh is not None:
        zh = np.asarray(zh, np.float64).reshape(n, d)
        vh = np.zeros((n, d)) if zh_var is None or not deconvolve_noise else np.asarray(zh_var, np.float64).reshape(n, d)
        gh = noise_groups(vh, grid)
        w_half = [deconvolve(histograms(grid, zh, gh, (half == h).astype(np.float64)), gh, smooth, iters)
                  for h in (0, 1)]
    else:
        w_half = [deconvolve(histograms(grid, zhat, groups, (half == h).astype(np.float64)), groups, smooth, iters)
                  for h in (0, 1)]
    labels = significant_basins(w, G, labels, G_boot, w_boot, min_barrier, min_population, log=log,
                                G_half=[free_energy(wh) for wh in w_half])
    nb = int(labels.max()) + 1 if (labels >= 0).any() else 0
    if nb:
        # the states' final boundaries by the same flooding every replica's are found with (a saddle point itself
        # belongs to one side; persistence and flooding could put it on different sides)
        labels = seeded_basins(G, basin_stats(w, G, labels, nb)["argmin"])
    out = dict(grid=grid, w=w, G=G, G_obs=G_obs, labels=labels, smooth=cv, groups=groups, n=int(n), d=int(d),
               G_boot=G_boot, w_boot=w_boot, w_half=w_half, deconvolved=bool(var is not None and deconvolve_noise),
               min_barrier=float(min_barrier), min_population=float(min_population))
    out.update(describe(grid, w, G, labels, G_boot, w_boot, w_half, G_obs, min_barrier, min_population, route_order))
    if sensitivity_check:
        out["sensitivity"] = sensitivity(grid, hist, groups, iters, w, G, labels, out["saddles"], out["basins"], smooth,
                                         min_barrier, min_population)
    if merge_note:
        out["smoothing_note"] = merge_note
        log(f"[pathway] {merge_note}")
    out["seconds"] = round(time.time() - t0, 1)
    log(f"[pathway] landscape: {d}D grid {'x'.join(map(str, grid.n))}, smoothing {smooth:g} grid points, {nb} "
        f"basin{'s' if nb != 1 else ''} ({out['seconds']:.0f} s)")
    return out


def smoothing_merge_note(trials: list, smooth: float) -> str | None:
    """A warning when reproducible_smoothing raised the smoothing above its first candidate (the halves' minima did
    not agree there) and all the particles then show fewer basins than at that first candidate: real states may
    have been merged into one (or the first candidate's extra minima were noise - the two cannot be told apart
    here). None otherwise. trials: reproducible_smoothing's rows; smooth: the smoothing chosen."""
    if not trials:
        return None
    first = trials[0]
    chosen = next((t for t in trials if abs(t["smooth"] - smooth) < 1e-9), trials[-1])
    n0, n1 = int(first["basins"][0]), int(chosen["basins"][0])
    if smooth <= first["smooth"] + 1e-9 or n1 >= n0:
        return None
    s0 = f"{first['smooth']:g}"
    if first.get("distance") is not None:
        why = (f"At smoothing {s0} the two half sets placed the minima of the {n0} states up to {first['distance']:.1f} "
               f"grid points from the full set's (allowed {first['tol']:.1f})")
    else:
        h1, h2 = int(first["basins"][1]), int(first["basins"][2])
        why = f"At smoothing {s0} all the particles showed {n0} states and the two half sets {h1} and {h2}"
    return (f"{why}, so the smoothing was raised to {smooth:g}, where {n1} state{'s' if n1 != 1 else ''} "
            f"remain{'s' if n1 == 1 else ''}; states may have been merged - compare the states at smoothing {s0} in "
            f"the sensitivity table.")


def _err(boot, h1, h2) -> float | None:
    """The larger of the bootstrap sd and half the difference between the halves (NaN entries left out)."""
    b = np.asarray([] if boot is None else boot, float)
    b = b[np.isfinite(b)]
    sd = float(np.std(b)) if len(b) > 1 else 0.0
    hv = [x for x in (h1, h2) if x is not None and np.isfinite(x)]
    return max(sd, 0.5 * abs(hv[0] - hv[1])) if len(hv) == 2 else (sd if len(b) > 1 else None)


def _replica(w_r: np.ndarray, seeds, nb: int) -> dict:
    """A bootstrap replica's or half set's own basins: flooded from the full fit's minima on its own G, so its
    boundaries (saddles) are where ITS landscape puts them. pop / gmin per basin, saddles {(a, b): (G, flat)}."""
    G_r = free_energy(w_r)
    lab = seeded_basins(G_r, seeds)
    st = basin_stats(w_r, G_r, lab, nb)
    return dict(G=G_r, labels=lab, pop=st["pop"], gmin=st["gmin"], saddles=basin_saddles(G_r, lab))


def _found(w_r, pts, seeds_pts, min_barrier, min_population, tol) -> bool:
    """Whether a replica's own basin analysis (persistence and the barrier / population floor, no error test) finds as
    many basins as the full fit, each within tol grid points of one of the full fit's minima."""
    mins = _minima(w_r, min_barrier, min_population)
    if len(mins) != len(seeds_pts):
        return False
    if not mins:
        return True
    d = np.sqrt(((seeds_pts[:, None, :] - pts[mins][None, :, :]) ** 2).sum(2))
    return bool((d.min(1) <= tol).all() and (d.min(0) <= tol).all())


def describe(grid: Grid, w, G, labels, G_boot, w_boot, w_half, G_obs=None, min_barrier: float = 0.5,
             min_population: float = 0.02, route_order: list | None = None) -> dict:
    """Basins (population, Delta G with errors, minimum and centre), saddles, the connections between the states, the
    order along them and the route through them.

    Connections and route: `connect` on the states' centres (their distances, or route_order: state numbers, 1-based);
    G is only read along the route.

    Errors: every bootstrap replica and each half set gets its OWN basins (`_replica`: flooded from the full fit's
    minima on its own landscape), so where a replica puts the boundary between two states counts in the populations'
    and barriers' errors. Reading the replicas with the full fit's labels holds the boundary fixed
    and leaves that out, which understates the error where two states meet on a flat ridge. An error is the larger of
    the bootstrap sd and half the difference between the halves."""
    nb = int(labels.max()) + 1 if (labels >= 0).any() else 0
    st = basin_stats(w, G, labels, nb)
    lab = labels.ravel()
    pts = grid.points()
    seeds = [int(x) for x in st["argmin"]] if nb else []
    reps_b = [_replica(wb, seeds, nb) for wb in (w_boot if w_boot is not None else [])] if nb else []
    reps_h = [_replica(wh, seeds, nb) for wh in w_half] if nb else []
    ref = int(np.argmax(st["pop"])) if nb else 0
    basins = []
    for k in range(nb):
        m = lab == k
        ww = w.ravel()[m]
        core = m & (G.ravel() <= st["gmin"][k] + 1.0)
        centre = (pts[core] * w.ravel()[core, None]).sum(0) / max(w.ravel()[core].sum(), 1e-300)
        dg = -math.log(max(st["pop"][k], 1e-300) / max(st["pop"][ref], 1e-300))

        def dg_of(r):
            return -math.log(max(r["pop"][k], 1e-300) / max(r["pop"][ref], 1e-300))
        dg_h = [dg_of(r) for r in reps_h]
        dg_b = np.array([dg_of(r) for r in reps_b]) if reps_b else None
        pop_b = np.array([r["pop"][k] for r in reps_b]) if reps_b else None
        ph = [float(r["pop"][k]) for r in reps_h]
        basins.append(dict(
            index=k, population=float(st["pop"][k]),
            population_err=_err(pop_b, *ph) if len(ph) == 2 else _err(pop_b, None, None),
            population_halves=ph, population_boot_range=None if pop_b is None else
            [float(pop_b.min()), float(pop_b.max())],
            dG_kT=float(dg), dG_err_kT=_err(dg_b, *dg_h) if len(dg_h) == 2 else _err(dg_b, None, None),
            dG_halves_kT=dg_h,
            G_min_kT=float(st["gmin"][k]), minimum=[float(x) for x in pts[st["argmin"][k]]],
            centre=[float(x) for x in centre], grid_points=int(m.sum()), mass_sum=float(ww.sum())))
    sad = basin_saddles(G, labels)
    saddles = []
    for (a, b), (g, p) in sorted(sad.items()):
        def rd(r):
            v = r["saddles"].get((a, b))
            if v is None:
                return np.nan, np.nan, np.nan, np.full(grid.d, np.nan)
            return v[0], v[0] - r["gmin"][a], v[0] - r["gmin"][b], pts[v[1]]
        rb = [rd(r) for r in reps_b]
        rh = [rd(r) for r in reps_h]
        col = lambda rows, i: np.array([x[i] for x in rows], float) if rows else None     # noqa: E731
        hv = lambda i: [float(x[i]) for x in rh] if len(rh) == 2 else [None, None]          # noqa: E731
        pb = np.array([x[3] for x in rb], float) if rb else None
        ph_ = [np.asarray(x[3], float) for x in rh]
        pt_sd = None
        if pb is not None and np.isfinite(pb).all(1).sum() > 1:
            pt_sd = [float(v) for v in np.nanstd(pb, 0)]
        if len(ph_) == 2 and all(np.isfinite(x).all() for x in ph_):
            dh = 0.5 * np.abs(ph_[0] - ph_[1])
            pt_sd = [float(max(u, v)) for u, v in zip(pt_sd or [0.0] * grid.d, dh)]
        saddles.append(dict(a=a, b=b, G_kT=float(g), G_err_kT=_err(col(rb, 0), *hv(0)),
                            point=[float(x) for x in pts[p]], point_err=pt_sd, flat=int(p),
                            point_halves=[[float(v) for v in x] for x in ph_],
                            barrier_from_a_kT=float(g - st["gmin"][a]), barrier_from_a_err_kT=_err(col(rb, 1), *hv(1)),
                            barrier_from_b_kT=float(g - st["gmin"][b]), barrier_from_b_err_kT=_err(col(rb, 2), *hv(2)),
                            barrier_from_a_halves_kT=hv(1), barrier_from_b_halves_kT=hv(2)))
    R = connect(grid, G, [b_["centre"] for b_ in basins], st["gmin"], route_order)
    path_pts = R["path"] if nb != 1 else [basins[0]["centre"]]
    obs_bar = None
    if G_obs is not None and nb >= 2:
        # the same states on the measurements' own density (no deconvolution), its own saddles: how much the noise
        # flattened them
        obs_bar = []
        lo = seeded_basins(G_obs, seeds)
        so = basin_stats(np.exp(-G_obs), G_obs, lo, nb)
        for (a, b), (g, _p) in sorted(basin_saddles(G_obs, lo).items()):
            obs_bar.append(dict(a=a, b=b, barrier_from_a_kT=float(g - so["gmin"][a]),
                                barrier_from_b_kT=float(g - so["gmin"][b])))
    tol = max(2.0, 0.06 * max(grid.n))
    gi = np.array(np.unravel_index(np.arange(int(np.prod(grid.n))), tuple(grid.n))).T
    sp_ = gi[seeds] if nb else np.zeros((0, grid.d))
    found_b = [_found(wb, gi, sp_, min_barrier, min_population, tol) for wb in (w_boot if w_boot is not None else [])]
    found_h = [_found(wh, gi, sp_, min_barrier, min_population, tol) for wh in w_half]
    unc = dict(method="replica_basins", bootstrap=len(reps_b), bootstrap_found=int(sum(found_b)),
               halves_found=[bool(x) for x in found_h],
               note="Each bootstrap replica (micrographs resampled) and each half set fitted alone gets its own basins: "
                    "the boundary between two states is re-found in each, so its uncertainty is in the errors. "
                    "bootstrap_found: replicas whose own analysis finds the same states (as many, minima in place).")
    return dict(basins=basins, saddles=saddles, tree=R["tree"], order=R["order"], main_route=R["main_route"],
                frames=R["frames"], path=path_pts, route_source=R["route_source"], route_note=R["route_note"],
                reference_state=ref, observed_barriers=obs_bar, uncertainty=unc)


def sensitivity(grid: Grid, hist, groups, iters: int, w, G, labels, saddles: list, basins: list, smooth: float,
                min_barrier: float, min_population: float) -> dict:
    """How the states depend on the job's own choices, measured on the full fit: the number of states at other
    barrier floors (min_barrier, no error test); the states and their populations at other smoothing widths (the
    boundaries flooded from the job's minima); and, per saddle, the populations if the boundary lay anywhere within
    0.25 / 0.5 kT of the saddle's free energy (the region `ambiguous_region`: on a flat ridge it is wide)."""
    nb = len(basins)
    seeds = [int(grid.index(np.asarray(b["minimum"])[None])[0]) for b in basins]
    mb = [dict(min_barrier_kt=float(x), states=len(_minima(w, x, min_population)))
          for x in sorted({0.25, 0.5, 0.75, 1.0, float(min_barrier)})]
    sm = []
    for x in sorted(set(SMOOTH_CANDIDATES) | {float(smooth)}):
        ws = w if abs(x - smooth) < 1e-9 else deconvolve(hist, groups, x, iters)
        gs = free_energy(ws)
        row = dict(smooth=float(x), states=len(_minima(ws, min_barrier, min_population)))
        if nb:
            pops = basin_stats(ws, gs, seeded_basins(gs, seeds), nb)["pop"]
            row["populations"] = [round(float(v), 4) for v in pops]
        sm.append(row)
    bd = []
    pop = [b["population"] for b in basins]
    wf, lf = w.ravel(), labels.ravel()
    for sd in saddles:
        a, b = sd["a"], sd["b"]
        for within in (0.25, 0.5):
            reg = ambiguous_region(G, labels, a, b, sd["flat"], within)
            ma = float(wf[reg][lf[reg] == a].sum())
            mbb = float(wf[reg][lf[reg] == b].sum())
            pts = grid.coord(reg)
            bd.append(dict(a=a, b=b, within_kT=within, points=int(len(reg)),
                           population_a=[round(pop[a] - ma, 4), round(pop[a] + mbb, 4)],
                           population_b=[round(pop[b] - mbb, 4), round(pop[b] + ma, 4)],
                           span=[[round(float(v), 3) for v in pts.min(0)], [round(float(v), 3) for v in pts.max(0)]]))
    return dict(min_barrier=mb, smoothing=sm, boundary=bd)


def direction(main: list, basins: list, anchor_state: int = 0, chain_presence: dict | None = None,
              anchor_chain: str = "", anchor_chain_end: str = "first") -> dict:
    """The order of the states along the main route and, only from the user's anchors, its direction. main: basin
    indices along the route; anchor_state: a state number (1-based, as the states table) the user says comes first;
    chain_presence: {chain: [present in state k (bool) per basin index]}; anchor_chain + anchor_chain_end: the end state
    holding that chain's density is the first / last. Returns {route (state numbers, either way round), directed,
    first, reason}."""
    nums = [b["number"] if "number" in b else b["index"] + 1 for b in basins]
    route = [nums[k] for k in main]
    out = dict(route=route, directed=False, first=None, reason="no anchor: the order of the states along the route is "
               "known, its direction is not (an equilibrium ensemble has no arrow of time)")
    if len(route) < 2:
        out["reason"] = "one state: no order"
        return out
    if anchor_state:
        if anchor_state not in route:
            out["reason"] = f"state {anchor_state} is not on the route"
            return out
        if anchor_state not in (route[0], route[-1]):
            out["reason"] = (f"state {anchor_state} lies inside the route, not at an end: it cannot be first, so the "
                             f"anchor does not fix a direction")
            return out
        r = route if route[0] == anchor_state else route[::-1]
        return dict(route=r, directed=True, first=anchor_state,
                    reason=f"direction from the user's anchor: state {anchor_state} comes first")
    if anchor_chain and chain_presence:
        pres = chain_presence.get(anchor_chain)
        if pres is None:
            out["reason"] = f"chain {anchor_chain} was not measured in the states' maps"
            return out
        ends = [main[0], main[-1]]
        raw = [pres[k] if k < len(pres) else None for k in ends]
        if any(v is None for v in raw):         # a state whose density could not be measured marks no end
            out["reason"] = (f"chain {anchor_chain}'s density was not measured in "
                             f"{'both end states' if all(v is None for v in raw) else 'one end state'}: "
                             f"it does not mark one end")
            return out
        has = [bool(v) for v in raw]
        if has[0] == has[1]:
            out["reason"] = (f"chain {anchor_chain}'s density is {'present' if has[0] else 'absent'} in both end states: "
                             f"it does not mark one end")
            return out
        with_ = route[0] if has[0] else route[-1]
        first = with_ if anchor_chain_end == "first" else (route[-1] if with_ == route[0] else route[0])
        r = route if route[0] == first else route[::-1]
        return dict(route=r, directed=True, first=first,
                    reason=f"direction from the user's anchor: the end state with chain {anchor_chain}'s density "
                           f"(state {with_}) comes {anchor_chain_end}")
    return out
