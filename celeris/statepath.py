# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Free-energy landscape and pathway of the states a heterogeneity model found: the StatePathway job ("Landscape and
pathway").

Input: a latent job (Modes3D or its ModeMaps) - each particle's coordinates in a latent space where the
map changes - optionally an atomic model and the user's anchors. Output: the population free energy over the
reproducible latent coordinates, its basins (states), the saddles between them, the route joining the states, maps of
the states along that route, which chains' density each state holds (the input model docked once, one placement in
every state's map), and an order of the states (a direction only from the user's anchors). The models of the states
and what changes between them are a Model along a motion job on the states, queued by this job when it has a model
(one model-fitting path; jobs made by older versions fitted their own models along the route and keep them).

Physics and its assumption (docs/wiki/statepathway.md has the derivation). If the particles were in equilibrium at the
temperature T before vitrification and the cooling froze that ensemble without letting it relax (the
"equilibrium-quench" assumption; Fischer et al. 2010, Dashti et al. 2014; Bock & Grubmuller 2022 for how far cooling
may shift it), the share of particles at a latent point is the Boltzmann weight of the free energy there:

    G(z) = -kT ln p(z) + const

p(z) is the density of the TRUE coordinates. What the latent job gives is a noisy measurement of each particle's
coordinate, and a density of noisy measurements is the true density blurred by the noise: barriers come out lower and
minima shallower. Here:

  * Each coordinate's measurement noise. Modes3D's coordinates are the posterior of z_i under the prior N(0, I):
    Sigma_i = (I + M_i)^-1, E[z_i] = Sigma_i b_i, with M_i = Re(B_i^H D B_i) the precision the image carries about z_i.
    The maximum-likelihood coordinate and its noise follow from these alone: z_hat_i = M_i^-1 (I + M_i) E[z_i] =
    E[z_i] / (1 - s_i^2) and Var = M_i^-1 = s_i^2 / (1 - s_i^2) per dimension (s_i^2 the posterior variance; diagonal:
    `unshrink`). Modes3D jobs store s_i (columns mode_k_sd); for older ones the job computes the posterior
    once more with the Modes3D job's own maps (`modes.posterior_pass`) and checks that it gives back the stored
    coordinates.
  * The density of the true coordinates on a grid by expectation-maximisation deconvolution with heteroscedastic
    Gaussian noise (the particles grouped by noise level; Richardson-Lucy steps per group, each followed by a small
    smoothing - EMS, Silverman et al. 1990; the noisy-measurement model of Bovy et al. 2011). The smoothing width is
    chosen by cross-validation between the gold-standard halves (fitted on one, scored on the other's measurements).
  * Errors: micrograph bootstrap (micrographs resampled with replacement - particles of one micrograph share ice,
    defocus and drift, so resampling particles would understate them) and the two halves fitted separately; an error
    is the larger of the bootstrap sd and half the difference between the halves.

States are the basins of G (persistence on the grid: a minimum is a state only if the barrier to its neighbour is at
least `min_barrier_kt` and twice its error, and it holds at least `min_population`); saddles are the lowest points
between neighbouring basins. The states are connected by their positions alone: the minimum spanning tree of the
Euclidean distances between the states' centres in the latent space, or the order the user gives (`route_order`).
When the tree is a chain it gives the states' order (e.g. B - A - C). Between two connected states the route is the
straight line from one centre to the other; G is read along that line (its highest value and the rise from each
state's minimum are reported), and nothing about G moves the line or changes which states are connected. The order
has no direction: an equilibrium ensemble has no arrow of time, and the same populations arise whichever way the
reaction runs. A direction comes only from the user (`anchor_state`, or a chain
whose density is in one end state only, `anchor_chain`).

Energies from models (older jobs' and their extras) are structural measures and are labelled so: the elastic-network
(ANM, Atilgan et al. 2001) strain energy of each state's model relative to the docked consensus, buried interface area
per chain pair (Shrake & Rupley 1973 dot surface) and clashes. None of them is a free energy.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from . import pathmap
from .jobspec import warn_mark
from .project import logged
from . import modparts

modparts.include(__name__, (                    # the parts' code runs here, in this module's namespace
    "statepath_grid", "statepath_basins", "statepath_landscape", "statepath_structure", "statepath_figures",
    "statepath_coords", "statepath_extras"))
# (the parts' names, in this namespace already: stated for readers and linters)
from .statepath_grid import (
    KB_KCAL, G_CAP, MAX_POST_VAR, SE_RULE, N_GROUPS, SMOOTH_CANDIDATES, EQUILIBRIUM_NOTE, kt_kcal, unshrink, Grid,
    default_points, make_grid, bin_linear, Groups, noise_groups, _blur, histograms, deconvolve, heldout_loglik,
    _heldout_terms, choose_smoothing, free_energy)
from .statepath_basins import (
    _minima, reproducible_smoothing, _neighbour_offsets, _neighbours, _neighbour_table, _NBR_CACHE, _OFF_CACHE,
    _offset_table, seeded_basins,
    ambiguous_region, persistence_basins, basin_saddles, basin_stats, relabel, _replica_barriers,
    significant_basins, distance_tree, straight_path, parse_route_order, connect, chain_order, longest_chain)
from .statepath_landscape import landscape, _err, _replica, _found, describe, sensitivity, direction, smoothing_merge_note
from .statepath_structure import (
    RADII, PROBE_A, DOTS, CONTACT_A, ANM_CUTOFF_A, _sphere_points, heavy, _res_ids, chain_contacts, buried_area,
    network_nodes, anm_strain, clashes, chain_zones, chain_density, chain_names, frame_centre, PRESENT_LEVEL,
    core_occupancy, density_coefficients, density_curves, compare_structures, named_bodies, chain_motions_in_bodies,
    route_motion, route_profile, route_data, _runs, presence_of, CLASS_TABLE_NOTE, ASSUMPTIONS, _sensitivity_1based,
    _basins_1based, _along, _pct, verdict, profile_density)
EXPERIMENTAL_NOTE = ("populations, free energies and barriers are not yet calibrated: on two or three coordinates "
                     "the noise is deconvolved axis by axis, and the rate of false states and the coverage of the error "
                     "bars have not been measured. Read the states as leads and check them with a 3D classification at "
                     "fixed poses.")    # (until the calibration is measured)

from .statepath_figures import (
    landscape_figure, _draw_landscape, states_figure, _draw_states, changes_figure, changes_panels, _chain_label,
    _draw_changes, route_figure, _draw_route)
from .statepath_coords import (
    LATENT_TYPES, FOCUS_OVERLAP, COPIES_NOTE, mask_symmetry_overlap, copies_check, _uid_halves, _modes_job,
    parse_modes, coordinates, latent_volume, _match, run_posterior_pass, _ckpt, _posed_for, _session)
from .statepath_extras import (
    EXTRAS_VERSION, extras_dir, _path_coordinates, _model_extras, NO_ARROW_NOTE, compare_classes, dock_model,
    DOCKED_FRAME, write_latent_state, STATE_MODEL_KEYS, queue_state_models, varying_chains, linear_density,
    model_frame_files, is_mirrored, model_view_frames, _mrc_shape_apix, state_scene, read_map, _r)


ASSIGN_CELLS = 2 ** 25      # assign: particles x grid points of one chunk (two float64 arrays of it: 0.5 GB at the peak)


def assign(zhat: np.ndarray, var: np.ndarray, grid: Grid, w: np.ndarray, labels: np.ndarray, nb: int,
           chunk: int | None = None) -> np.ndarray:
    """Each particle's probability of each basin, (n, nb): the posterior over grid points given its measurement and
    noise (prior = the deconvolved density), summed per basin. Unassigned grid points (above the cap) count to none.
    chunk: particles at a time (None: from the number of grid points, ASSIGN_CELLS)."""
    zhat = np.atleast_2d(zhat)
    n, d = zhat.shape
    var = np.maximum(np.atleast_2d(var).reshape(n, d), 1e-8)
    pts = grid.points()
    lw = np.log(np.maximum(w.ravel(), 1e-300))
    lab = labels.ravel()
    on = lw > -690
    pts, lw, lab = pts[on], lw[on], lab[on]
    onehot = np.zeros((len(lab), nb + 1))
    onehot[np.arange(len(lab)), np.where(lab >= 0, lab, nb)] = 1.0
    out = np.zeros((n, nb))
    # a measurement's noise below the grid's spacing is widened to it (the grid cannot place it more finely)
    var = np.maximum(var, (np.asarray(grid.step) ** 2)[None] / 4)
    dt = np.result_type(zhat, var, pts, lw, np.float64)      # (wider inputs keep their precision)
    if chunk is None and dt == np.float64 and d > 1:
        # The Gaussian of a product grid is a product of one table per dimension, so the sum over grid points is a
        # chain of matrix products (particles x points of ONE axis at a time) in place of an exponential per particle
        # and grid point: the same numbers to rounding (1e-14; tests/test_statepath.py), 20 x less time on a 64^2 grid
        # and 19 x on 32^3 (100,000 and 20,000 particles, one CPU thread pool). One dimension is one product already.
        done = _assign_separable(zhat, var, grid, w, labels, nb, out)
    else:
        done = np.zeros(n, bool)
    if done.all():
        return out
    rest = np.flatnonzero(~done)                    # (rows whose product underflowed, or all of them: in logarithms)
    zhat, var = zhat[rest], var[rest]
    if chunk is None:
        chunk = max(1, ASSIGN_CELLS // max(1, len(pts)))   # (no floor: a 128^3 grid takes 16 particles at a time)
    for i in range(0, len(rest), chunk):
        z, v = zhat[i:i + chunk], var[i:i + chunk]
        # the quadratic one dimension at a time into one (particles, points) array: never (particles, points, d)
        q = np.zeros((len(z), len(pts)), dt)
        t = np.empty_like(q)
        for k in range(d):
            np.subtract(z[:, k, None], pts[None, :, k], out=t)
            t *= t
            t /= v[:, k, None]
            q += t
        del t
        q *= -0.5
        q += lw[None]
        q -= q.max(1, keepdims=True)
        np.exp(q, out=q)
        q /= q.sum(1, keepdims=True)
        out[rest[i:i + chunk]] = (q @ onehot)[:, :nb]
    return out


ASSIGN_TINY = 1e-200        # _assign_separable: a particle whose summed weight is below this is left to the logarithms


def _assign_separable(zhat: np.ndarray, var: np.ndarray, grid: Grid, w: np.ndarray, labels: np.ndarray, nb: int,
                      out: np.ndarray) -> np.ndarray:
    """assign's sums by one Gaussian table per grid axis: out[p, b] = sum over grid points of basin b of
    w e_1[p, i_1] .. e_d[p, i_d] / the same sum over every point, written into out. Each table is scaled by its row's
    largest value (the nearest grid line), so only the density's own smallness can underflow: such rows (and any
    that are not finite) are returned False and left to the caller's sum in logarithms. var: already floored."""
    n, d = zhat.shape
    shape = tuple(int(x) for x in grid.n)
    lw = np.log(np.maximum(np.asarray(w, np.float64).reshape(shape), 1e-300))
    wt = np.where(lw > -690, np.exp(lw), 0.0)           # (the points assign drops weigh nothing)
    lab = np.asarray(labels).reshape(shape)
    W = np.zeros(shape + (nb + 1,))                     # (the last column: points of no basin)
    np.put_along_axis(W, np.where(lab >= 0, lab, nb)[..., None], wt[..., None], axis=-1)
    axes = grid.axes()
    done = np.zeros(n, bool)
    rows = max(1, ASSIGN_CELLS // max(1, (int(np.prod(shape[:-1])) + shape[-1]) * (nb + 1)))
    for i in range(0, n, rows):
        z, v = zhat[i:i + rows], var[i:i + rows]
        e = []
        for k in range(d):
            q = -0.5 * (z[:, k, None] - axes[k][None]) ** 2 / v[:, k, None]
            q -= q.max(1, keepdims=True)
            e.append(np.exp(q))
        acc = e[d - 1] @ W.reshape(-1, shape[-1], nb + 1).transpose(1, 0, 2).reshape(shape[-1], -1)
        acc = acc.reshape((len(z),) + shape[:-1] + (nb + 1,))       # (the last axis summed: (rows, n_1 .. n_d-1, nb + 1))
        for k in range(d - 2, -1, -1):
            acc = np.einsum("p...jb,pj->p...b", acc, e[k])
        tot = acc.sum(1)
        ok = np.isfinite(tot) & (tot > ASSIGN_TINY)
        out[i:i + rows][ok] = acc[ok][:, :nb] / tot[ok, None]
        done[i:i + rows] = ok
    return done


# ================================================================================================ the job
@dataclass
class StatePathwaySettings:
    modes: str = ""                     # Modes3D: the modes whose coordinates span the landscape ("1" or "1, 2"); empty:
                                        # every mode that reproduces between the half sets (at most 3)
    allow_unreproducible: bool = False  # also use modes that do not reproduce between the half sets (noise: off)
    deconvolve: bool = True             # remove each particle's measurement noise from the density (off: the density
                                        # of the measured coordinates, whose barriers are lower and minima shallower)
    noise: str = "auto"                 # the measurement noise: "auto" (the posterior sd the latent job stored; a Modes3D
                                        # job without it: its posterior computed again on the particles), "posterior"
                                        # (always compute it again), "stored" (the stored sd only: none, no deconvolution). Not
                                        # "halves" (no noise: no deconvolution)
    grid: int = 0                       # grid points per dimension (0: 160 in 1D, 64 in 2D, 32 in 3D)
    temperature_k: float = 277.0        # the sample's temperature before plunging (K), for kcal / mol (277 K: on ice)
    min_barrier_kt: float = 0.5         # a basin is a state when the barrier to its neighbour is at least this (kT) and
                                        # twice its bootstrap error
    min_population: float = 0.02        # ... and it holds at least this share of the particles
    bootstrap: int = 50                 # bootstrap rounds over micrographs (errors of populations, free energies, barriers)
    core_probability: float = 0.8       # a particle belongs to a state's core (reconstruction, table class) when its
                                        # probability of that basin is at least this
    reconstruct: bool = True            # gold-standard reconstruction of each state's core particles at their poses
    state_res_a: float = 0.0            # resolution limit of the reconstructions (A; 0: 2x the particles' pixel size)
    sym: str = "C1"                     # symmetry of the reconstructions
    model: str = ""                     # an atomic model for the states: a PDB id or a .pdb / .cif file; empty: the model
                                        # input's (a Fit model / Refine model job), or none
    chains: str = ""                    # only these chains of the model (e.g. "A, B"); empty: all
    compare_models: str = ""            # other models docked into the mean map the same way and scored (PDB ids or files,
                                        # comma-separated): which model the map supports
    elastic_weight: float = 1.0         # the models of the states (a Model along a motion job on this job's states, queued
                                        # when a model is given): weight of its elastic network
    iters: int = 200                    # ... its L-BFGS iterations per blur level and frame
    rigid_bodies: str = "2,4"           # ... its structural domains moved as rigid bodies first in each frame; "": off.
                                        # (Older jobs fitted the model themselves along the route - refine_res_a,
                                        # fit_steps, rigid_every_frame, contact_a, anm_cutoff_a: those jobs keep their
                                        # models; one fitting path now, Model along a motion's)
    occupancy_threshold: float = 0.5    # a chain's density is present in a state when its level there (its zone's mean
                                        # density over the median chain's) is at least this share of its highest level
                                        # over the states, and at least PRESENT_LEVEL (core_occupancy)
    route_order: str = ""               # the states' order along the route, state numbers (e.g. "2, 1, 3"): consecutive
                                        # states are connected; empty: the states are connected by the minimum spanning
                                        # tree of their distances in the latent space
    anchor_state: int = 0               # the state (number in the states table) that comes first: gives the direction
                                        # (0: none - the order is known, the direction is not)
    anchor_chain: str = ""              # or: the chain whose density marks one end of the route (a ligand, a factor)
    anchor_chain_end: str = "first"     # the end state holding anchor_chain's density comes "first" or "last"
    seed: int = 0                       # bootstrap and random half sets
    gpus: str = "auto"                  # GPUs: "auto" (one free) or a list like "0"


def state_pathway(project, job, s: StatePathwaySettings, log=print, session=None, posed=None) -> dict:
    """The work of a StatePathway job (files through job.out; summary returned). session: a function (project, job,
    posed, s, max_res, log) -> (ses, clf, info) replacing jobs.session_3d (tests, evaluation)."""
    import torch
    from . import progress
    from .jobs import _write_results, write_model_maps
    from .modelval import _jsonable
    t0 = time.time()
    progress.stages([("coords", "Coordinates"), ("landscape", "Landscape"), ("maps", "State maps"),
                     ("models", "Models"), ("outputs", "Figures and report")])
    progress.stage("coords")
    lj = project.job(job.params["latent"])
    C = coordinates(project, lj, s, log)
    warnings = list(C["warnings"])
    d = C["z"].shape[1]
    log(f"[pathway] {len(C['uid']):,} particles of {C['latent'].name}: {d}D landscape over "
        + ", ".join(a["label"] for a in C["axes"])
        + (f"; left out: {', '.join(x['key'] + ' (' + x['why'] + ')' for x in C['left_out'])}" if C["left_out"] else ""))
    need_session = s.reconstruct or C["need_pass"]
    P = ses = clf = None
    if need_session:
        P = (posed or _posed_for)(project, job, C, s, log)
        rows = P["row"]
    else:
        rows = np.arange(len(C["uid"]))
    z = C["z"][rows]
    var = None if C["var"] is None else C["var"][rows]
    zh = None if C["zh"] is None else C["zh"][rows]
    zh_var = None if C.get("zh_var") is None else C["zh_var"][rows]
    if zh is not None and zh_var is not None:
        zh, zh_var, _ = unshrink(zh, zh_var)
    half = C["half"][rows] if C["half"] is not None else None
    movie = C["movie"][rows] if C["movie"] is not None else None
    n = len(z)
    uid_r = C["uid"][rows]
    copy = None if C.get("copy") is None else np.asarray(C["copy"])[rows]
    cinfo = None
    boot_unit = movie               # what the bootstrap resamples: micrographs
    if copy is not None:            # symmetry copies: one point per copy, a particle's copies kept together
        cinfo = copies_check(project, C["latent"])
        n_part = int(len(np.unique(uid_r)))
        cinfo.update(rows=int(n), particles=n_part, per_particle=round(n / max(n_part, 1), 3), note=COPIES_NOTE)
        log(f"[pathway] {n:,} symmetry copies ({cinfo['group']}) of {n_part:,} particles: one point per copy; a "
            f"particle's copies share its half set and are resampled together (bootstrap over micrographs)")
        if movie is None:           # (bootstrap units: the particle, never the single copy; the table keeps none)
            boot_unit = np.unique(uid_r, return_inverse=True)[1].reshape(-1).astype(np.int64)
        if cinfo["focused"] is False:
            warnings.append(f"{C['latent'].name}'s mask is not focused on one subunit: it overlaps its own "
                            f"{cinfo['group']}-rotated copies by {cinfo['mask_overlap']:.2f} (mean over the operators; "
                            f"a mask on one subunit about 0). On symmetry copies of whole particles each particle is "
                            f"then counted once per operator in rotated frames, so the landscape repeats the particles "
                            f"rather than measuring each subunit: solve the modes with a mask on one subunit")
        elif cinfo["focused"] is None:
            log(f"[pathway] the mask's focus on one subunit was not measured: {cinfo['why_not_measured']}")
    state_res = s.state_res_a or 0.0
    A = tt = None
    if need_session:
        from .modes import _poses_tensors
        src = P["src"]
        max_res = state_res or 2.0 * src.apix
        if C["need_pass"]:              # the posterior pass reads the model's band: loaded at least that fine (a coarser
            pass_res = max(0.9 * C["filter_res_a"], 2.0 * src.apix)     # state_res_a left its spectra zero past it, and
            max_res = min(max_res, pass_res) if s.reconstruct else pass_res   # the recomputed coordinates moved the
            if state_res and state_res > max_res:                       # landscape); the maps still stop at state_res_a
                log(f"[pathway] particles loaded to {max_res:.1f} A for the posterior pass; the states' maps stop at "
                    f"state_res_a {state_res:g} A")
        ses, clf, info = (session or _session)(project, job, P, s, max_res, log)
        A, tt = _poses_tensors(P["poses"], P["t_start"])
        Q = P.get("posed")
        if Q is not None:               # the latent job's frame and images (a LocalRefine's region, its subtraction)
            A, tt = Q.tensors(clf.box_a / clf.bmax, clf.bmax)
            Q.subtract(clf, log)
            if Q.describe():
                log(f"[pathway] {Q.describe()}")
        if half is None and P["half"] is not None:
            half = np.asarray(P["half"]) + 1
    # the loaded image of each row: symmetry copies share their particle's image (loaded once)
    idx = torch.arange(n)
    if copy is not None and P is not None:
        if P.get("img") is None:
            raise ValueError("symmetry copies need each row's image index (img) from the posed particles")
        idx = torch.as_tensor(np.asarray(P["img"]))
    if C["need_pass"]:
        r = run_posterior_pass(project, C, clf, idx, A, tt, log)
        zp = np.asarray(r["z"])[:, np.asarray(C["modes"]) - 1].astype(np.float64)
        vp = np.asarray(r["z_var"])[:, np.asarray(C["modes"]) - 1].astype(np.float64)
        cc = [float(np.corrcoef(zp[:, i], z[:, i])[0, 1]) for i in range(d)]
        slope = [float(np.polyfit(z[:, i], zp[:, i], 1)[0]) for i in range(d)]
        log(f"[pathway] recomputed coordinates vs {C['latent'].name}'s: r " + ", ".join(f"{c:.4f}" for c in cc)
            + ", slope " + ", ".join(f"{x:.3f}" for x in slope))
        C["pass_check"] = dict(r=[round(c, 4) for c in cc], slope=[round(x, 4) for x in slope])
        if min(cc) < 0.95:
            warnings.append(f"the posterior computed again gave coordinates that differ from {C['latent'].name}'s (r "
                            f"{min(cc):.3f} < 0.95): the measurement noise may be off")
        z, var = zp, vp
        C["noise_source"] = "posterior (computed again under the Modes3D model on the particles)"
        _ckpt(job, "posterior_pass.npz", z=zp, var=vp, uid=C["uid"][rows],
              **({} if copy is None else dict(copy=copy)))
    keep = None
    if C.get("already_unshrunk"):
        zhat, nvar = z, var
        keep = None if C.get("keep") is None else np.asarray(C["keep"])[rows]
    elif var is not None:
        zhat, nvar, keep = unshrink(z, var)
        nvar = np.where(keep[:, None], nvar, np.inf)
        if (~keep).any():                    # (with or without deconvolution: `finite &= keep` below)
            warnings.append(f"{int((~keep).sum()):,} {'particles' if copy is None else 'symmetry copies'} carry "
                            f"almost no information about the coordinates "
                            f"(posterior variance > {MAX_POST_VAR} of the prior): left out of the landscape and the "
                            f"state assignments (no state), as their unshrunk coordinates would stretch the grid")
    else:
        zhat, nvar = z, None
    if not s.deconvolve:
        nvar = None
        warnings.append("no deconvolution: the density of the measured coordinates (barriers lower, minima shallower "
                        "than the true ones)")
    elif nvar is None:
        warnings.append("no measurement noise known for these coordinates: the landscape is the measurements' density")
    finite = np.isfinite(zhat).all(1) & (np.isfinite(nvar).all(1) if nvar is not None else True)
    if keep is not None:                            # (also without deconvolution: their unshrunk coordinates are up to
        finite &= keep                              # 1000 x E[z] and stretch the grid)
    if nvar is not None:
        finite &= (nvar < 1e6).all(1)
        nvar = np.where(np.isfinite(nvar), nvar, 1e6)
    use = np.flatnonzero(finite)
    progress.stage("landscape")
    hh = (np.asarray(half) - 1) if half is not None and np.isfinite(half).all() else None
    if hh is None and copy is not None:     # (no half sets known: a random one per particle, its copies together)
        hh = _uid_halves(uid_r, s.seed)
    L = landscape(zhat[use], None if nvar is None else nvar[use], None if hh is None else hh[use],
                  None if boot_unit is None else boot_unit[use], n_grid=s.grid, deconvolve_noise=nvar is not None,
                  min_barrier=s.min_barrier_kt, min_population=s.min_population, n_boot=s.bootstrap, seed=s.seed,
                  zh=None if zh is None else zh[use], zh_var=None if zh_var is None else zh_var[use], log=log,
                  route_order=parse_route_order(s.route_order))
    if L.get("route_note"):
        warnings.append(L["route_note"])
    if L.get("smoothing_note"):          # (states perhaps merged by the raised smoothing: a warning, the result kept)
        warnings.append(L["smoothing_note"])
    nb = len(L["basins"])
    kt = kt_kcal(s.temperature_k)
    prob = np.zeros((n, nb), np.float32)
    if nb:
        prob[use] = assign(zhat[use], nvar[use] if nvar is not None else np.zeros((len(use), d)), L["grid"], L["w"],
                           L["labels"], nb)
    core = np.where(prob.max(1) >= s.core_probability, prob.argmax(1), -1) if nb else np.full(n, -1)
    for k, b in enumerate(L["basins"]):
        b["number"] = k + 1
        b["core_particles"] = int((core == k).sum())
        b["dG_kcal"] = round(b["dG_kT"] * kt, 3)
        b["dG_err_kcal"] = None if b["dG_err_kT"] is None else round(b["dG_err_kT"] * kt, 3)
    log("[pathway] states: " + "; ".join(
        f"{b['number']}: {b['population'] * 100:.1f} ± {(b['population_err'] or 0) * 100:.1f} %, dG {b['dG_kT']:.2f} ± "
        f"{(b['dG_err_kT'] or 0):.2f} kT, core {b['core_particles']:,}" for b in L["basins"]))
    for sd_ in L["saddles"]:
        log(f"[pathway] saddle {sd_['a'] + 1}-{sd_['b'] + 1}: barrier {sd_['barrier_from_a_kT']:.2f} kT from "
            f"{sd_['a'] + 1}, {sd_['barrier_from_b_kT']:.2f} kT from {sd_['b'] + 1}")
    for e_ in L["tree"]:
        how = "the order given" if L["route_source"] == "order" else "by distance"
        log(f"[pathway] connection {e_['a'] + 1}-{e_['b'] + 1} ({how}): length {e_['distance']:.3g}, G along it "
            f"rises {e_['barrier_from_a_kT']:.2f} kT above state {e_['a'] + 1} and {e_['barrier_from_b_kT']:.2f} kT "
            f"above state {e_['b'] + 1}")
    if nb < 2:
        warnings.append("one state: the landscape has a single basin at this precision (no path, no order)")
    # ---- maps: the latent model at each frame of the main route (states and saddles), differences from the mean
    progress.stage("maps")
    from .modes import surface_level, write_cxc
    fd = os.path.join(job.path, "frames")
    os.makedirs(fd, exist_ok=True)
    mean_map, mapix = latent_volume(project, C, np.zeros(d))
    morigin = np.zeros(3)
    frame_maps, frame_files = [], []
    route_frames = L["frames"] if L["frames"] else [dict(kind="state", state=k, point=b["centre"])
                                                    for k, b in enumerate(L["basins"])]
    for f, fr in enumerate(route_frames):
        vmap, _ = latent_volume(project, C, fr["point"])
        p = os.path.join(fd, f"frame_{f:02d}.mrc")
        project.write_mrc(p, vmap, mapix, "float16")
        frame_maps.append(vmap)
        frame_files.append(p)
        fr["file"] = project.rel(p)
        fr["label"] = (f"state {fr['state'] + 1}" if fr["kind"] == "state"
                       else f"between {fr['between'][0] + 1} and {fr['between'][1] + 1}")
    state_maps = []
    for k, b in enumerate(L["basins"]):
        vmap, _ = latent_volume(project, C, b["centre"])
        state_maps.append(vmap)
        project.write_mrc(os.path.join(fd, f"state{k + 1:02d}_latent.mrc"), vmap, mapix, "float16")
        project.write_mrc(os.path.join(fd, f"diff_state{k + 1:02d}.mrc"), vmap - mean_map, mapix, "float16")
    if frame_files:
        write_cxc(job.out("path.cxc"), frame_files, surface_level(mean_map))
    # reconstructions of the cores
    rec_rows = [None] * nb
    hh_r = None
    grid = None                     # the reconstructions' (box, pixel size, header origin)
    if s.reconstruct and nb:
        from .modes import reconstruct_groups
        from . import abinitio as ab
        b_ = ab.working_box(clf, n_acc=2, n_ft=2, log=log)
        apix_r = clf.box_a / b_
        grid = (b_, apix_r, None if P.get("posed") is None else P["posed"].origin_a(b_, apix_r))
        hh_r = hh if hh is not None else (np.random.default_rng(s.seed).permutation(n) % 2)
        rec = reconstruct_groups(clf, idx, A, tt, core, nb, hh_r, sym=s.sym, box=b_, log=log,
                                 res_cap_a=state_res if state_res and state_res > max_res else 0.0)
        from . import diagnostics as dg
        from .maputil import fsc_crossing, resolution_from_fsc
        for k, r in enumerate(rec):
            if r is None:
                continue
            write_model_maps(job, r["map"], r["mask"], r["h1"], r["h2"], apix_r, pre=f"class{k + 1:02d}_",
                             origin_a=grid[2])
            f_c = r["fsc"].cpu().numpy()
            f_u = r["fsc_unmasked"].cpu().numpy()
            # the FSC curves on file (classNN_fsc.json / .star / .xml), as every class job writes them
            dg.write_fsc(job.out(f"class{k + 1:02d}_fsc.json")[:-5],
                         dict(corrected=f_c, unmasked=f_u, sphere=r["fsc_sphere"].cpu().numpy()), clf.box_a,
                         resolution_a=round(float(r["resolution_a"]), 3), title=f"{job.name} state {k + 1}")
            sh = fsc_crossing(f_c)
            rec_rows[k] = dict(resolution_a=round(float(r["resolution_a"]), 2), apix=round(apix_r, 4), box=b_,
                               resolution_unmasked_a=round(float(resolution_from_fsc(f_u, clf.box_a)), 2),
                               resolution_interp_a=round(float(clf.box_a / sh), 2) if sh > 0 else None,
                               resolution_fsc05_a=round(float(resolution_from_fsc(f_c, clf.box_a, 0.5)), 2),
                               particles=int(r.get("particles", int((core == k).sum()))),
                               mask_share=round(float(r["mask"].float().mean()), 4),
                               fsc_file=project.rel(job.out(f"class{k + 1:02d}_fsc.json")),
                               fsc=[round(float(x), 4) for x in f_c])
            log(f"[pathway] state {k + 1}: {int((core == k).sum()):,} core particles, {r['resolution_a']:.2f} A "
                f"(unmasked {rec_rows[k]['resolution_unmasked_a']:.2f} A)")
        del rec
    for k in range(nb):
        if rec_rows[k] is None:
            from .modes import group_halves, group_skip
            why = group_skip(group_halves(core, hh_r, k)) if hh_r is not None else None
            write_latent_state(project, job, k, state_maps[k], mapix, grid, warnings, log, why=why)
    # ---- models
    progress.stage("models")
    PR = None                       # the input model docked once: which chains' density each state holds (no fit per
    with_model = bool(s.model.strip() or job.params.get("model_job") not in (None, "", 0))     # state: ModelMorph's)
    if with_model:
        PR = state_presence(project, job, s, C, L, mapix, morigin, mean_map, state_maps, rec_rows, log)
        warnings += PR.pop("warnings", [])
    # ---- direction
    dr = direction(L["main_route"], L["basins"], s.anchor_state, presence_of(PR), s.anchor_chain.strip(),
                   s.anchor_chain_end)
    log(f"[pathway] order: {' - '.join(map(str, dr['route'])) or '-'}; {dr['reason']}")
    # ---- Class3D comparison
    cmp_ = None
    if job.params.get("class3d") not in (None, "", 0):
        cmp_ = compare_classes(project, project.job(job.params["class3d"]), uid_r, prob, core, log, copy=copy)
    # ---- table: poses (if loaded), state probabilities, core state as cls (0-based; -1 none)
    progress.stage("outputs")
    cols = dict(cls=core.astype(np.int16), **{f"prob_{k + 1}": prob[:, k] for k in range(nb)},
                **{a["key"]: zhat[:, i].astype(np.float32) for i, a in enumerate(C["axes"])})
    if nvar is not None:
        cols.update({a["key"] + "_noise_sd": np.sqrt(np.maximum(nvar[:, i], 0)).astype(np.float32)
                     for i, a in enumerate(C["axes"])})
    if P is not None:
        ts = np.asarray(P["t_start"]) if tt is None else tt.numpy()     # (in the latent job's frame, with the maps)
        po = P["poses"]
        fit = po["fit"] if "fit" in po else (po["maxprob"] if "maxprob" in po else np.ones(n, np.float32))
        cols.update(rot=po["rot"].astype(np.float32), tilt=po["tilt"].astype(np.float32),
                    psi=po["psi"].astype(np.float32), shift_x_a=ts[:, 0].astype(np.float32),
                    shift_y_a=ts[:, 1].astype(np.float32), fit=np.asarray(fit).astype(np.float32))
        if hh is not None:
            cols["half"] = hh.astype(np.uint8)
        if copy is not None:        # one row per (uid, copy) at its image, as SymExpand / Class3D copies
            if "celCopy" not in P["src"].parts:
                cols["copy"] = copy.astype(np.int16)
            _write_results(project, job, P["src"], np.asarray(P["img"]), cols)
        else:
            _write_results(project, job, P["src"], np.arange(n), cols)
    else:
        if copy is not None:
            cols.update(copy=copy.astype(np.int16), **({} if hh is None else {"half": hh.astype(np.uint8)}))
        project.table(job, "particles").write(dict(uid=C["uid"][rows], **cols),
                                              movie if movie is not None else np.zeros(n, np.int64))
    # ---- the route: G along it, the motion of the models' bodies and (a linear model) the chains' density
    prof = route_profile(L, zhat[use])
    if PR is not None and prof:
        PR["route"] = route_data(PR, prof, route_frames)
    tag = f"{job.name} · {C['latent'].name} · {n:,} particles · {d}D · {s.temperature_k:g} K"
    if cinfo is not None:
        tag = (f"{job.name} · {C['latent'].name} · {n:,} symmetry copies of {cinfo['particles']:,} particles · {d}D · "
               f"{s.temperature_k:g} K")
    landscape_figure(job.out("landscape.png"), L, C["axes"], tag)
    states_figure(job.out("states.png"), L, rec_rows, kt, tag)       # (two states or more: one has nothing to compare)
    if prof and nb >= 2:                    # one state: the route is the landscape itself (the page draws it)
        route_figure(job.out("route.png"), prof, None if PR is None else PR.get("route"), C["axes"], tag)
    # ---- summary and report
    table = []
    for k, b in enumerate(L["basins"]):
        row = dict(cls=k + 1, particles=b["core_particles"], share=round(b["core_particles"] / max(n, 1), 4),
                   population=round(b["population"], 4),
                   population_err=None if b["population_err"] is None else round(b["population_err"], 4),
                   population_halves=[round(x, 4) for x in b.get("population_halves") or []],
                   population_boot_range=None if b.get("population_boot_range") is None else
                   [round(x, 4) for x in b["population_boot_range"]],
                   dG_kT=round(b["dG_kT"], 3), dG_err_kT=None if b["dG_err_kT"] is None else round(b["dG_err_kT"], 3),
                   dG_kcal=b["dG_kcal"], dG_err_kcal=b["dG_err_kcal"],
                   centre=[round(x, 3) for x in b["centre"]], resolution_a=None)
        if rec_rows[k] is not None:
            rr = rec_rows[k]
            row.update(resolution_a=rr["resolution_a"], resolution_solvent_mask_a=rr["resolution_a"],
                       resolution_unmasked_a=rr.get("resolution_unmasked_a"),
                       resolution_interp_a=rr.get("resolution_interp_a"), fsc_file=rr.get("fsc_file"))
        table.append(row)
    sad = [dict(a=x["a"] + 1, b=x["b"] + 1, G_kT=round(x["G_kT"], 3),
                G_err_kT=None if x.get("G_err_kT") is None else round(x["G_err_kT"], 3),
                barrier_from_a_kT=round(x["barrier_from_a_kT"], 3), barrier_from_b_kT=round(x["barrier_from_b_kT"], 3),
                barrier_from_a_err_kT=None if x["barrier_from_a_err_kT"] is None else round(x["barrier_from_a_err_kT"], 3),
                barrier_from_b_err_kT=None if x["barrier_from_b_err_kT"] is None else round(x["barrier_from_b_err_kT"], 3),
                point=[round(v, 3) for v in x["point"]],
                point_err=None if x.get("point_err") is None else [round(v, 3) for v in x["point_err"]])
           for x in L["saddles"]]
    obs = [dict(a=x["a"] + 1, b=x["b"] + 1, barrier_from_a_kT=round(x["barrier_from_a_kT"], 3),
                barrier_from_b_kT=round(x["barrier_from_b_kT"], 3)) for x in (L["observed_barriers"] or [])] or None
    summ = dict(latent=C["latent"].name, latent_kind=C["kind"], particles=int(n), used=int(len(use)), dims=d,
                axes=C["axes"], left_out=C["left_out"], noise_source=C["noise_source"],
                pass_check=C.get("pass_check"), deconvolved=L["deconvolved"], smoothing=L["smooth"]["smooth"],
                grid=L["grid"].to_dict(), temperature_k=s.temperature_k, kt_kcal=round(kt, 5),
                classes=nb, class_table=table, states=nb, saddles=sad,
                class_table_note=CLASS_TABLE_NOTE, experimental=EXPERIMENTAL_NOTE,
                core_probability=s.core_probability,
                tree=[dict(a=x["a"] + 1, b=x["b"] + 1, distance=round(x["distance"], 4), G_kT=round(x["G_kT"], 3),
                           barrier_from_a_kT=round(x["barrier_from_a_kT"], 3),
                           barrier_from_b_kT=round(x["barrier_from_b_kT"], 3),
                           point=[round(v, 3) for v in x["point"]]) for x in L["tree"]],
                route_source=L["route_source"],
                route=dr["route"], directed=dr["directed"], first=dr["first"], direction_reason=dr["reason"],
                linear_order=L["order"] is not None,
                frames=[dict(kind=f["kind"], label=f["label"], point=[round(v, 3) for v in f["point"]],
                             file=f["file"]) for f in route_frames],
                observed_barriers=obs, reference_state=L["reference_state"] + 1 if nb else None,
                uncertainty=L.get("uncertainty"), sensitivity=_sensitivity_1based(L.get("sensitivity")),
                state_maps=[None if r is None else {k_: v for k_, v in r.items() if k_ != "fsc"} for r in rec_rows],
                verdict=verdict(L, rec_rows, None, axis_label=_along(C["axes"]),
                                **({} if cinfo is None else dict(unit="symmetry copies"))),
                assumptions=ASSUMPTIONS, equilibrium_note=EQUILIBRIUM_NOTE, no_arrow_note=NO_ARROW_NOTE,
                class3d=cmp_, seconds=0.0, warnings=warnings, version=2)
    if cinfo is not None:
        summ["copies"] = cinfo
    if PR is not None:
        summ["presence"] = PR
    if clf is not None and any(r is not None for r in rec_rows):   # state maps below the loaded box (GPU memory)
        from .refinecore import reduced_box_note, reduced_box_summary
        reduced_box_summary(summ, reduced_box_note(clf))
    # the half-set record of the states' reconstructions (none: the maps are the latent model's, nothing to assess)
    if any(r is not None for r in rec_rows) and P is not None:
        from . import validation as vl
        best_ = [r_["resolution_a"] for r_ in rec_rows if r_ is not None and r_.get("resolution_a")]
        vl.attach(project, job, summ, log=log, resolution_a=min(best_) if best_ else None, box_a=clf.box_a,
                  qj=P["qj"], pj=P["pj"], src=P["src"], half=hh_r, history=P.get("history"), fixed=True,
                  **({} if copy is None else dict(img=np.asarray(P["img"]))),
                  start=vl.start_info(project, kind="no reference"),
                  selection="FSC is selection-dependent: the states' cores come from coordinates of a latent model "
                            f"solved on both half sets together; {vl.CLASS_ADVICE}.")
    else:
        from .validation import not_assessed
        not_assessed(summ, "No reconstruction of the states' particles was made: the state maps are the latent model's "
                           "maps at the basins' centres, which have no half-set FSC of their own.")
    with open(job.out("landscape.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(dict(grid=L["grid"].to_dict(), G=np.round(L["G"], 4).tolist(),
                                 G_obs=np.round(L["G_obs"], 4).tolist(),
                                 G_sd=None if L["G_boot"] is None else np.round(L["G_boot"].std(0), 4).tolist(),
                                 labels=L["labels"].tolist(), path=L["path"], axes=C["axes"], route_profile=prof,
                                 points=np.round(zhat[use][:: max(1, len(use) // 20000)], 3).tolist())), f)
    with open(job.out("report.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(dict(summary=summ, basins=_basins_1based(L["basins"]), saddles=sad,
                                 smoothing=L["smooth"])), f)
    # the models of the states: one model-fitting path, Model along a motion on this job's states (queued, it starts
    # when this job has finished)
    if with_model and len(dr["route"]) >= 2:
        summ["models_job"], note = queue_state_models(project, job, s, log)
        if note:
            summ["models_note"] = note
    elif with_model:
        log("[pathway] one state: no motion to fit models along (the presence of the chains is measured)")
    summ["seconds"] = round(time.time() - t0, 1)
    if ses is not None:
        ses.clf = None
    return _jsonable(summ)


def set_anchor(project, job, anchor_state: int = 0, anchor_chain: str = "", anchor_chain_end: str = "first") -> dict:
    """The direction of a finished StatePathway job's route from the user's anchor, recomputed from its summary (no
    GPU, nothing else changes): anchor_state = a state the user says comes first (an end of the route; 0 clears),
    or anchor_chain + anchor_chain_end = the end state with that chain's density comes first / last. The anchor is
    kept in the job's parameters, so a rerun keeps it. Returns {route, directed, first, reason}."""
    job = project.job(job)
    if job.type != "StatePathway" or job.status != "finished":
        raise ValueError(f"{job.name}: a finished StatePathway job")
    if anchor_chain_end not in ("first", "last"):
        raise ValueError(f"anchor_chain_end {anchor_chain_end!r}: first or last")
    summ = dict(project.summary_of(job) or {})
    route = [int(x) for x in summ.get("route") or []]
    anchor_state = int(anchor_state or 0)
    if anchor_state and anchor_state not in [r["cls"] for r in summ.get("class_table") or []]:
        raise ValueError(f"state {anchor_state}: no such state")
    thr = float(job.params.get("occupancy_threshold", StatePathwaySettings.occupancy_threshold))
    nb = int(summ.get("states") or 0)
    presence = presence_of(summ.get("presence") or summ.get("models"), thr)
    basins = [dict(number=k + 1) for k in range(nb)]
    dr = direction([x - 1 for x in route], basins, anchor_state, presence, (anchor_chain or "").strip(),
                   anchor_chain_end)
    project.set_params(job, anchor_state=anchor_state, anchor_chain=(anchor_chain or "").strip(),
                       anchor_chain_end=anchor_chain_end)
    summ.update(route=dr["route"], directed=dr["directed"], first=dr["first"], direction_reason=dr["reason"])
    project.write_summary(job, summ)
    return dr


def extras(project, job, log=print) -> dict:
    """What a StatePathway job of an older version lacks, computed from its own files (CPU, no GPU, nothing of the job
    changed): the landscape again with every replica's and half's own boundaries (honest population and dip errors),
    the sensitivity to the job's choices, the verdict, the route profile; with models: chain names (from the model's
    source entry), presence on the states' reconstructions in zones of each state's own model, state-to-state changes
    against the fit's own, named bodies, chains within their bodies, the bodies' motion and (linear model) the chains'
    density along the route; the route and changes figures. Written to data/NNN/statepath/ (extras.json, route.png,
    changes.png and their plot.json)."""
    from .jobspec import settings_of
    from .modelval import _jsonable
    job = project.job(job)
    summ = dict(project.summary_of(job) or {})
    s = settings_of(job, StatePathwaySettings)
    out_dir = extras_dir(project, job)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    lj = project.job(job.params["latent"])
    C = coordinates(project, lj, s, log)
    axes = summ.get("axes") or C["axes"]
    t = project.table(job, "particles").read()
    uid = np.asarray(t["uid"], np.int64)
    n = len(uid)
    zhat = np.stack([np.asarray(t[a["key"]], np.float64) for a in axes], 1)
    nvar = None
    if all(a["key"] + "_noise_sd" in t for a in axes):
        nvar = np.stack([np.asarray(t[a["key"] + "_noise_sd"], np.float64) ** 2 for a in axes], 1)
    if C.get("copy") is None:
        row, ok = _match(uid, C["uid"])
    else:                                       # symmetry copies: rows by (uid, copy)
        from .jobs import match_rows
        if "copy" not in t:
            raise ValueError(f"{C['latent'].name} holds symmetry copies but {job.name}'s table has no copy column")
        row = match_rows(C["uid"], C["copy"], uid, np.asarray(t["copy"], np.int64))
        ok = row >= 0
        row = np.where(ok, row, 0)
    if "half" in t:
        half = np.asarray(t["half"], np.int64)
    elif C["half"] is not None:
        half = np.where(ok, np.asarray(C["half"])[row] - 1, 0)
    else:
        half = None if C.get("copy") is None else _uid_halves(uid, s.seed)
    movie = np.asarray(t["movie"], np.int64)
    zh = zh_var = None
    if C["zh"] is not None and ok.all():
        zh = np.asarray(C["zh"])[row]
        zh_var = None if C.get("zh_var") is None else np.asarray(C["zh_var"])[row]
        if zh_var is not None:
            zh, zh_var, _ = unshrink(zh, zh_var)
    finite = np.isfinite(zhat).all(1)
    if nvar is not None:
        finite &= np.isfinite(nvar).all(1) & (nvar < 1e6 - 1).all(1)
    use = np.flatnonzero(finite)
    log(f"[pathway] {job.name}: the landscape again from its {n:,} particles ({len(use):,} used)")
    L = landscape(zhat[use], None if nvar is None else nvar[use], None if half is None else half[use], movie[use],
                  n_grid=s.grid, deconvolve_noise=nvar is not None and bool(summ.get("deconvolved", True)),
                  min_barrier=s.min_barrier_kt, min_population=s.min_population, n_boot=s.bootstrap, seed=s.seed,
                  zh=None if zh is None else zh[use], zh_var=None if zh_var is None else zh_var[use], log=log,
                  route_order=parse_route_order(s.route_order))
    if abs(float(L["smooth"]["smooth"]) - float(summ.get("smoothing") or 0)) > 1e-9:
        log(f"[pathway] note: smoothing {L['smooth']['smooth']:g} here, {summ.get('smoothing')} in the job")
    nb = len(L["basins"])
    kt = kt_kcal(s.temperature_k)
    old = {r["cls"]: r for r in summ.get("class_table") or []}
    table = []
    for k, b in enumerate(L["basins"]):
        o = old.get(k + 1, {})
        table.append(dict(cls=k + 1, particles=o.get("particles"),
                          share=None if o.get("particles") is None else round(o["particles"] / max(n, 1), 4),
                          population=round(b["population"], 4),
                          population_err=None if b["population_err"] is None else round(b["population_err"], 4),
                          population_halves=[round(x, 4) for x in b.get("population_halves") or []],
                          population_boot_range=None if b.get("population_boot_range") is None else
                          [round(x, 4) for x in b["population_boot_range"]],
                          population_in_job=o.get("population"), population_err_in_job=o.get("population_err"),
                          dG_kT=round(b["dG_kT"], 3), dG_err_kT=None if b["dG_err_kT"] is None else round(b["dG_err_kT"], 3),
                          dG_kcal=round(b["dG_kT"] * kt, 3), resolution_a=o.get("resolution_a"),
                          centre=[round(x, 3) for x in b["centre"]]))
    sad = [dict(a=x["a"] + 1, b=x["b"] + 1, G_kT=round(x["G_kT"], 3),
                barrier_from_a_kT=round(x["barrier_from_a_kT"], 3), barrier_from_b_kT=round(x["barrier_from_b_kT"], 3),
                barrier_from_a_err_kT=None if x["barrier_from_a_err_kT"] is None else round(x["barrier_from_a_err_kT"], 3),
                barrier_from_b_err_kT=None if x["barrier_from_b_err_kT"] is None else round(x["barrier_from_b_err_kT"], 3),
                point=[round(v, 3) for v in x["point"]],
                point_err=None if x.get("point_err") is None else [round(v, 3) for v in x["point_err"]])
           for x in L["saddles"]]
    obs = [dict(a=x["a"] + 1, b=x["b"] + 1, barrier_from_a_kT=round(x["barrier_from_a_kT"], 3),
                barrier_from_b_kT=round(x["barrier_from_b_kT"], 3)) for x in (L["observed_barriers"] or [])] or None
    same = nb == int(summ.get("states") or 0)
    prof = route_profile(L, zhat[use])
    rec_rows = [None if not (old.get(k + 1) or {}).get("resolution_a") else dict(resolution_a=old[k + 1]["resolution_a"])
                for k in range(nb)]
    ex = dict(version=EXTRAS_VERSION, job=job.name, made=time.strftime("%Y-%m-%d %H:%M:%S"),
              states=nb, same_states=same, class_table=table, saddles=sad, observed_barriers=obs,
              uncertainty=L.get("uncertainty"), sensitivity=_sensitivity_1based(L.get("sensitivity")),
              smoothing=L["smooth"]["smooth"], route_profile=prof, assumptions=ASSUMPTIONS,
              class_table_note=CLASS_TABLE_NOTE, experimental=EXPERIMENTAL_NOTE)
    M = None
    mo = summ.get("models") or {}
    if mo and same:
        try:
            M = _model_extras(project, job, s, summ, C, L, log)
        except Exception as e:                              # noqa: BLE001 - the landscape part stands alone
            import traceback
            log(f"[pathway] the models' part failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            ex["models_error"] = f"{type(e).__name__}: {e}"
    ex["verdict"] = verdict(L, rec_rows, M, axis_label=_along(axes),
                            **({} if C.get("copy") is None else dict(unit="symmetry copies")))
    route_frames = [dict(label=f.get("label"), kind=f.get("kind")) for f in summ.get("frames") or []]
    if M is not None:
        if prof:
            M["route"] = route_data(M, prof, route_frames)
        ex["models"] = {k: v for k, v in M.items() if k != "motion"}
    tag = f"{job.name} · {C['latent'].name} · {n:,} particles · {len(axes)}D · {s.temperature_k:g} K (recomputed)"
    if prof and nb >= 2:
        route_figure(os.path.join(out_dir, "route.png"), prof, None if M is None else M.get("route"), axes, tag)
        ex["route_figure"] = project.rel(os.path.join(out_dir, "route.png"))
    if M is not None and changes_figure(os.path.join(out_dir, "changes.png"), M, L, tag):
        ex["changes_figure"] = project.rel(os.path.join(out_dir, "changes.png"))
    if job.params.get("class3d") not in (None, "", 0) and nb:
        try:
            prob = np.stack([np.asarray(t[f"prob_{k + 1}"], np.float32) for k in range(nb)], 1)
            ex["class3d"] = compare_classes(project, project.job(job.params["class3d"]), uid, prob,
                                            np.asarray(t["cls"], np.int64), log,
                                            copy=np.asarray(t["copy"], np.int64) if C.get("copy") is not None else None)
        except (KeyError, ValueError) as e:
            log(f"[pathway] Class3D comparison not made: {e}")
    ex["seconds"] = round(time.time() - t0, 1)
    tmp = os.path.join(out_dir, f"extras.json.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_jsonable(ex), f)
    pathmap.replace(tmp, os.path.join(out_dir, "extras.json"))
    log(f"[pathway] {job.name}: extras written ({ex['seconds']:.0f} s)")
    return ex


def state_presence(project, job, s, C, L, mapix, morigin, mean_map, state_maps, rec_rows, log=print) -> dict:
    """Which chains' density each state's map holds, measured with ONE placement: the input model docked into the mean
    map (dock_model) and put unchanged into every state's map (its own reconstruction, else the latent model's map at
    the state's centre), each low-passed to the latent maps' resolution so a chain that moves a few A keeps its zone.
    Per state and chain (core_occupancy, the same model for every state): the mean density in the chain's zone over the
    median chain's (level), relative to the chain's highest level, present / absent (the occupancy_threshold rule, which
    anchor_chain reads); and chainsupport.measure's atom inclusion at the state map's contour, CC and verdict. No model
    is fitted per state: the models of the states are a Model along a motion job on this pathway (queued by the job).
    The summary's `presence`."""
    from dataclasses import replace
    import torch
    from .covmodes import lowpass        # (a stack (C, b, b, b): one map as [None])
    D = dock_model(project, job, s, C, mapix, morigin, mean_map, log)
    out, placed, flipped = D["out"], D["placed"], D["flipped"]
    if project is not None and getattr(job, "path", None):     # the page shows it in each state's map (state_scene)
        try:
            from . import modelval as mv
            md = os.path.join(job.path, "models")
            os.makedirs(md, exist_ok=True)
            mv.write_cif(os.path.join(md, "docked.cif"), placed, "docked", names=D["names"])
            out["file"] = project.rel(os.path.join(md, "docked.cif"))
            out["file_frame"] = DOCKED_FRAME
        except (OSError, ValueError) as e:
            log(f"[pathway] the docked model was not written: {e}")
    res_f = float(out["frames_res_a"])
    nb = len(L["basins"])
    core = []
    for k in range(nb):
        p_ = job.find(f"class{k + 1:02d}_map_nomask.mrc") or job.find(f"class{k + 1:02d}_map.mrc")
        core.append(p_ if rec_rows[k] is not None and p_ else None)
    support = [None] * nb

    def loader(p_, k):
        def f():
            if p_ is None:
                v, ap = np.asarray(state_maps[k], np.float32), mapix
            else:
                v, ap = read_map(p_)
            if flipped:
                from .voltools import flip_hand
                v = np.asarray(flip_hand(v))
            v = lowpass(torch.as_tensor(np.asarray(v, np.float32))[None], float(ap), max(res_f, 2.0 * float(ap)))[0].numpy()
            try:                                    # (the same box-centre shift core_occupancy applies)
                from . import chainsupport as cs
                sh = frame_centre(v.shape, ap) - frame_centre(D["mean_t"].shape, mapix)
                mk = replace(placed, xyz=np.asarray(placed.xyz, np.float64) + sh[None])
                support[k] = cs.measure(v, mk, float(ap), (0.0, 0.0, 0.0), res_f, q=False, log=lambda *a, **k_: None)
            except Exception as e:                  # noqa: BLE001 - inclusion is shown beside the level, not the rule
                log(f"[pathway] state {k + 1}: atom inclusion not measured: {type(e).__name__}: {e}")
            return v, ap
        return f
    occ = core_occupancy([placed] * nb, [loader(core[k], k) for k in range(nb)], D["mean_t"].shape, mapix, D["names"],
                         s.occupancy_threshold)
    for c, v in occ.items():
        rows = [None if S_ is None else next((x for x in S_["chains"] if x["chain"] == c), None) for S_ in support]
        v["inclusion"] = [None if x is None else x.get("inclusion") for x in rows]
        v["cc"] = [None if x is None else x.get("cc") for x in rows]
        v["support"] = [None if x is None else x.get("verdict") for x in rows]
    out["occupancy"] = occ
    out["occupancy_source"] = (("the states' reconstructions" if any(core) else
                                "the latent model's maps at the states' centres")
                               + f", low-passed to {res_f:.1f} A, in zones of the docked input model (one placement)")
    out["occupancy_varying"] = varying_chains(occ)
    out["contours"] = [None if S_ is None else S_.get("contour") for S_ in support]
    for k in range(nb):
        gone = [c for c, v in occ.items() if v["present"][k] is False and any(v["present"])]
        log(f"[pathway] state {k + 1}: " + (f"absent {', '.join(gone[:12])}" if gone else "every chain's density there"))
    if C["kind"] == "linear":                      # the chains' density along the route, exactly
        try:
            out["density_route"] = linear_density(project, C, [placed], D["mean_t"].shape, mapix, morigin, flipped)
        except Exception as e:                      # noqa: BLE001 - a figure's data, not the job
            log(f"[pathway] density along the route not measured: {e}")
    out["warnings"] = D["warnings"]
    return out


# ================================================================================================ registry
def state_pathway_job(project, latent, model_job=None, class3d=None, s: StatePathwaySettings = None, label: str = ""):
    """latent: a Modes3D / ModeMaps job; model_job: optional Fit model / Refine model job holding the model
    in the consensus map; class3d: optional class job of the same particles to compare the states with."""
    from .jobspec import params_of
    from .modelval import is_pdb_id
    s = s or StatePathwaySettings()
    lj = project.job(latent)
    if lj.type not in LATENT_TYPES:
        raise ValueError(f"{lj.name}: the landscape needs a Modes3D or ModeMaps job")
    vj = project.job(lj.params["modes3d"]) if lj.type == "ModeMaps" else lj
    # (a Modes3D over symmetry copies - a SymExpand's poses - gives a landscape over the copies: state_pathway)
    from .tomo_class2d import is_tomo
    if is_tomo(project, vj) and (s.reconstruct or s.noise == "posterior"):
        raise ValueError(f"{vj.name} is over subtomogram particles (tilt stacks): the landscape runs on its stored "
                         f"coordinates and their posterior sd (noise auto), with the states' maps from its model (mean "
                         f"+ modes) - set reconstruct off; a state's map from its tilt stacks: a Select of its class, "
                         f"then TomoReconstructParticle")
    if s.noise not in ("auto", "posterior", "stored"):
        raise ValueError(f"noise {s.noise!r}: auto, posterior or stored")
    if s.anchor_chain_end not in ("first", "last"):
        raise ValueError(f"anchor_chain_end {s.anchor_chain_end!r}: first or last")
    parse_modes(s.modes)
    parse_route_order(s.route_order)
    params, ins = dict(params_of(s), latent=lj.id), [lj]
    if model_job not in (None, "", 0):
        mj = project.job(model_job)
        params["model_job"] = mj.id
        ins.append(mj)
    if class3d not in (None, "", 0):
        cj = project.job(class3d)
        params["class3d"] = cj.id
        ins.append(cj)
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) else os.path.splitext(os.path.basename(m))[0]) if m else ""
    return project.new_job("StatePathway", params, ins, label or f"on{lj.id:03d}" + (f"_{tag}" if tag else ""))


@logged
def run_state_pathway(project, job, log=print) -> dict:
    from .jobspec import settings_of
    from .modelval import _jsonable
    job = project.job(job)
    s = settings_of(job, StatePathwaySettings)
    summ = state_pathway(project, job, s, log=log)
    try:
        from .engine import release_cache
        release_cache()
    except Exception:                                   # noqa: BLE001
        pass
    project.set_status(job, "finished", _jsonable(summ))
    return summ


def key(s: dict) -> str:
    if not s.get("states"):
        return ""
    t = s.get("class_table") or []
    out = f"{s['states']} state{'s' if s['states'] != 1 else ''} · " + " / ".join(
        f"{r['population'] * 100:.0f} %" for r in t[:4])
    if s.get("route") and len(s["route"]) > 1:
        out += " · " + " – ".join(map(str, s["route"])) + (" →" if s.get("directed") else "")
    return out + warn_mark(s)


def spec():
    """The StatePathway entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("StatePathway", "the free-energy landscape of a latent model's reproducible coordinates (measurement "
                   "noise deconvolved, errors from micrograph bootstrap and the half sets), its basins as states with "
                   "populations and free energies, the saddles between them, the route joining the states by their "
                   "distances in the latent space with the free energy along it, maps and models of the states along "
                   "the route and what changes between them; an order of the states, and a "
                   "direction only from the user's anchors",
                   StatePathwaySettings,
                   (Input("latent", LATENT_TYPES, doc="the latent model: a Modes3D job or one of its ModeMaps"),
                    Input("model_job", MODEL_JOBS, optional=True, require=("model",), doc="a job holding the model fitted to the consensus "
                                                                     "map; or the model setting"),
                    Input("class3d", ("Class3D", "HeteroRefine"), optional=True,
                          doc="a 3D classification of the same particles: its classes compared with the states")),
                   state_pathway_job, run_state_pathway, key=key,
                   figures=("route.png", "landscape.png", "states.png", "changes.png"),
                   holds=("poses", "map", "halves", "classes"),   # poses: only those it wrote (jobinputs.pathway_poses)
                   particles_from="latent")    # (its states split the latent job's particles: their images)


def _main(argv=None):
    """python -m celeris.statepath extras ROOT JOB: extras() of an older job, in a process of its own (the page's
    request); its log beside its output in data/NNN/statepath/extras.log, a failure in extras.err."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3 or argv[0] != "extras":
        print("usage: python -m celeris.statepath extras ROOT JOB")
        return 2
    from .project import Project
    prj = Project(argv[1])
    job = prj.job(argv[2])
    d = extras_dir(prj, job)
    os.makedirs(d, exist_ok=True)
    err = os.path.join(d, "extras.err")
    if os.path.exists(err):
        os.remove(err)
    try:
        extras(prj, job, log=lambda *a, **k: print(*a, flush=True))
    except Exception as e:                                  # noqa: BLE001 - recorded for the page
        import traceback
        with open(err, "w", encoding="utf-8") as f:
            f.write(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
        traceback.print_exc()
        return 1
    return 0


def start_extras(project, job) -> dict:
    """Start extras() for a job in a process of its own (once: a running one is reported). {status, ...}"""
    import subprocess
    import sys
    job = project.job(job)
    st = extras_status(project, job, data=False)
    if st["status"] in ("running", "not_needed"):
        return st
    d = extras_dir(project, job)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ)
    env["CELERIS_DEVICE"] = "cpu"
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = pkg + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with open(os.path.join(d, "extras.log"), "w", encoding="utf-8") as log_:
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        p = subprocess.Popen([sys.executable, "-m", "celeris.statepath", "extras", project.root, str(job.id)],
                             stdout=log_, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=child_env(env),
                             start_new_session=True)
    with open(os.path.join(d, "extras.pid"), "w", encoding="utf-8") as f:
        f.write(str(p.pid))
    return dict(status="running", pid=p.pid)


def extras_status(project, job, data: bool = True) -> dict:
    """A job's extras as the page reads them (never computed here): not_needed (a job made with them), ready (+ data),
    running (+ the log's last lines), failed (+ error) or none."""
    job = project.job(job)
    summ = project.summary_of(job) or {}
    if int(summ.get("version") or 1) >= 2:
        return dict(status="not_needed")
    d = extras_dir(project, job)
    pid = None
    try:
        with open(os.path.join(d, "extras.pid"), encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        pass
    alive = False
    if pid:
        from .project import is_process_alive          # (not os.kill(pid, 0): on Windows that TerminateProcess-es it)
        alive = is_process_alive(pid)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:     # a zombie (ended, not reaped) is not running
                alive = alive and f.read().split()[2] != "Z"
        except (OSError, IndexError):
            pass
    tail = []
    try:
        with open(os.path.join(d, "extras.log"), encoding="utf-8", errors="replace") as f:
            tail = f.read().splitlines()[-6:]
    except OSError:
        pass
    if alive:
        return dict(status="running", log=tail)
    if os.path.exists(os.path.join(d, "extras.err")):
        with open(os.path.join(d, "extras.err"), encoding="utf-8", errors="replace") as f:
            return dict(status="failed", error=f.read()[:4000], log=tail)
    p = os.path.join(d, "extras.json")
    if os.path.exists(p):
        if not data:
            return dict(status="ready")
        with open(p, encoding="utf-8") as f:
            return dict(status="ready", data=json.load(f))
    return dict(status="none")


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    raise SystemExit(_main())
