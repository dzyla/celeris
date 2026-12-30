# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging (celeris.tomo_refine): refine(), the gold-standard local refinement of the poses that
TomoRefine3D and TomoReconstructParticle run. Moved from celeris/tomo_refine.py (pure move); celeris.tomo_refine re-exports every name.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import abinitio as ab
from . import gpu
from .clock import since
from .engine import TWO_PI, freqs, gpu_free
from .tomo_gauge import CentreHold
from .tomo_refine_set import (_n_shells, _regrid_mask, backproject, fsc_sphere, half_fsc, reconstruct_halves,
    sphere_for, TomoSet)
from .tomo_refine_terms import (_global_best, _grid_bytes, _noise_start, _note_axis, _psi_deg, _rx_ry, _tilt_deg,
    absorb_local_shifts, apply_axis, exp_rotvec_deg, FINAL_TO_NYQUIST, GLOBAL_BATCH_ROTATIONS, global_limit_a,
    global_rotations, GLOBAL_WINDOW, heldout_gain, heldout_split, helical_impose, helical_polarity, helical_wrap,
    limit_origins, local_posterior, local_shifts, noise_update, particle_scales, particle_weights, place_axis, record_symmetry,
    pose_angle_deg, psi_log_prior, rot_change, rot_log_prior, rotvec_deg, scale_to_data, spin_range, start_log_prior,
    start_scale, tilt_log_prior, tilt_motion)


def _moved_share(moved: int, n: int) -> float:
    """The share of the particles whose pose moved in a pass: pooled over both half sets, it only sets the common step
    schedule (a permitted pooled statistic); one function, so the half-isolation test can replay it."""
    return moved / max(n, 1)


def refine(S: TomoSet, start, sym: str = "C1", n_iter: int = 10, res_start: float = 20.0, step_start: float = 0.0,
           step_min: float = 0.5, n_local: int = 1, diameter_a: float = 0.0, b: int | None = None,
           solvent_mask="auto", solvent_from_a: float = 15.0, sigma_tilt: float = 0.0, max_offset_a: float = 0.0,
           pad: int = 2, grid_correct: bool = True, subpixel: bool = True, drop_frac: float = 0.0,
           local_radius_a: float = 0.0, local_window: int = 3, global_iters: int = 0, global_step: float = 7.5,
           global_cone: float = 30.0, global_offset_a: float = 0.0, join_halves_a: float = 0.0, ref_prior=None,
           local_reg: dict | None = None, wiener: float = 0.0, sigma_psi: float = 0.0, psi_flip: bool = True,
           local_motion: str = "neighbours", local_hyper=None, reference_sign: int = 1, helical=None, dev=None,
           log=print, sigma_rot: float = 0.0, absorb_within_limit: bool = True, box_auto: bool = False,
           hold_centre: bool = False, hold_from_start: bool | None = None, particle_scale: bool = False,
           particle_weight: str = "off", marginalize: int = 0, marginal_pose: str = "mean",
           step_rule: str = "moved", heldout_from_a: float = 0.0, sigma_angle: float = 0.0, sigma_origin_a: float = 0.0,
           align_lo_a: float = 0.0, subpixel_rotation: bool = False, start_in_data_units: bool = False) -> dict:
    """Gold-standard local refinement of the particles' poses (S.Mp, S.off, updated in place).

    start: "reconstruct" (the half maps at the current poses), a real map (b^3 tensor, scaled to the data and
    low-passed to res_start for both halves; reference_sign -1: inverted - start_scale) or a pair of half maps. Each iteration: references from the half maps
    (FSC-weighted, low-passed to 1.15 x the current resolution + 3 shells, masked), every particle's pose searched on
    a local grid (in-plane and out-of-plane rotations of the step about the current one in the subtomogram frame, x
    a 3 x 3 x 3 grid of origins) with all its tilts' log-likelihoods summed; then the halves are reconstructed at the
    new poses and the FSC sets the next resolution. The step halves once < 30 % of the particles move and every
    iteration after that, down to step_min; at step_min a pass with < 15 % moved ends it.
    sigma_tilt (deg, > 0): Gaussian prior on the particle tilt about its tilt prior (RELION --sigma_tilt; surface
    normals). sigma_psi (deg, > 0): the same on psi about its psi prior (RELION --sigma_psi; filament picks: with tilt
    90 the map's z axis kept along the traced filament), psi_flip: about psi + 180 too (polarity not known).
    sigma_rot (deg, > 0): the same on the turn about the map's z axis since each particle's pose at the start of the
    run (rot_change: measured on the move, so also at tilt 0 / 180 where Euler rot is undefined; modulo the symmetry's
    in-plane copies; an axis turned over counts as the farthest turn, 180): helical sub-particles keep their element.
    Not with a helical refinement (its axial moves change rot by the twist; turned off there).
    max_offset_a (> 0): origins at most this far from their start (Å), in the search, after its sub-pixel step and
    when local motion's rigid part moves into the origins (absorb_local_shifts). drop_frac: the worst-fitting share of each tilt
    series' particles (normalised correlation at the best pose) is left out of the next reconstructions
    (re-scored every iteration, so particles can come back); refine.last_used holds the final choice.
    local_radius_a > 0 (local motion, RELION's per-particle frame alignment in its simplest form): in the second half of
    the iterations every tilt image also gets a 2D shift of its own (S.ishift): the peak (within +- local_window px)
    of the cross-correlations with their models of the images of the same tilt, same half set, whose particles lie
    within local_radius_a in that tilt (Gaussian weights, sigma radius / 2) - a shift field that is smooth over each
    tilt, from many particles, where one particle's tilt image alone is too noisy.
    local_motion "bayesian" (local_radius_a > 0 turns it on): instead, Bayesian polishing's prior
    (bayesmotion.solve_tilts, local_hyper a bayesmotion.Hyper): one 3D trajectory per particle over its series' tilts in
    dose order, neighbours' velocities alike (GP over the 3D positions, per series and half set), an acceleration prior;
    fitted to the images' shift log-likelihoods (the window of +- local_window px about their current shift; the score
    doubled to the full log-likelihood, as tilt_log_prior's units), each iteration's shifts a correction on the last.
    global_iters > 0 (a start without poses: sphere or blob picks, RELION's Refine3D from Reconstruct particle at
    healpix order 2): the first global_iters iterations search exhaustively (_global_best) - every in-plane angle about
    the map's z axis (360 / n for Cn / Dn), axis directions within global_cone of the current one, every global_step
    degrees, and origins on a ball of radius global_offset_a (0: two steps of a quarter of the alignment band) about
    the current origin, kept within that radius of the starting one (a ball about the current origin alone let the
    five searches of the HIV de novo walk particles across the surface by 116 Å at the 90th percentile, RELION's 74 Å;
    the final map then read 3.76 instead of 3.65 Å in RELION's mask) - then the local
    search goes on from step_start. join_halves_a > 0: both halves' references share the average of the two half maps
    at resolutions coarser than this (RELION --low_resol_join_halves): from a featureless start the
    halves otherwise settle on different in-plane phases or origins of the same lattice and never agree.
    ref_prior: refine_particles' hook on the alignment references only (denmod.reference_prior: "RefineX", TomoRefine3D
    ref_denmod) - called with each half's solved map, the current mask (solvent, else the sphere), the FSC and the
    resolution; its maps (and per-shell weights) replace that half's reference. The reconstructions, their FSC and the
    reported resolution are the images' as always. local_reg (localreg.local_regularise's keyword arguments, below
    solvent_from_a): each half's reference regularised region by region from that half's own map (refine_particles'
    local_reg; with ref_prior, the modified map regularised with the raw half's statistics). wiener > 0: the half maps
    solved with the previous iteration's FSC as the Wiener / MAP regulariser (abinitio._regularise_solve(fsc=), RELION's
    tau2 with this fudge factor) instead of a fixed 2 %, the references and the final map then not FSC-weighted again.
    helical (a helical.HelicalRefine; sym stays C1, the point group about the axis is helical.sym): the screw imposed on
    each half map after every solve and on the start (helical_impose: before the FSC and the references; rise / twist
    refined per half with helical.search), references masked by a cylinder over the whole box and the FSC (and the
    final map) by that cylinder times a taper beyond the central z_percentage (helical.helical_masks: the solvent mask
    of this run), origins wrapped along the axis into +-rise / 2 with the equivalent rotation after every search
    (helical_wrap), the global search's in-plane range 360 / n of helical.sym; with helical.vote the global search
    scores both polarities of every segment and each filament's segments take the polarity their summed scores favour
    (helical_polarity); helical.lock_iters > 0: the first iterations both halves are joined after the reconstruction
    and aligned at helical.lock_res_a (a featureless start). No local regularisation.
    box_auto (TomoRefine3D max_res_a 0): the working box follows the resolution - b (default auto_box(res_start)) is
    the first one, and before each reconstruction it grows to auto_box of the current alignment resolution (never
    shrinks, at most the stacks' box), so every iteration's band lies well inside its Nyquist and the search and
    reconstructions are the full box's within it; the last reconstruction (the FSC reported, the maps returned) is
    made on the stacks' box, so the measurement is the one a run on the stacks' box makes at those poses. The origin
    grid, the alignment limit's floor (2.2 pixels) and the local-shift window keep the stacks' pixel size.
    history[i]["box"]: the box of that iteration's search, "rec_box": of the reconstruction after it.
    hold_centre: each half set's mean particle centre in the map frame (tomo_gauge.CentreHold, along the axes the
    symmetry leaves free) moved back to its start after every search, so the map stays in place; hold_from_start:
    from the start (None: for a reconstruction or own half maps), else once the poses settle (a map from elsewhere,
    which the particles register to first). The mean is over the next reconstruction's particles (drop_frac) and,
    when S.hold_anchor is set (a Live round: the particles with the best round's poses, _with_poses), over those
    only - new particles register without moving the map; every particle and the origin limit's centres move with
    it. Without the hold the drift is measured (history "centre", out "centre_hold"); not in helical refinements.
    particle_scale: an amplitude a_p per particle, shared by its tilts (the model of its tilt image a_p w^2 P): every
    search scores a_p cross - a_p^2 w^2 |P|^2 / 2 (the global one too), the models of the noise and local-motion
    terms are a_p w^2 P, each reconstruction inserts a_p x with weight a_p^2 w^2; after every search a_p is fitted at
    the best poses by least squares over the particle's tilts in the alignment band against its own half's reference
    (particle_scales: per half set, median 1, shrunk toward 1 by its variance, clipped to SCALE_RANGE; with
    join_halves_a only in the shells finer than it), used from the next reconstruction on. The first search and
    reconstruction use the poses job's scales (S.pscale: TomoSet.load) when it has them, else 1. Helical segments the
    polarity vote turns keep their scale and weight (their fit was at the other pose). particle_weight "fit": every
    reconstruction after a search weights each particle by particle_weights of that search's fit (a soft drop_frac;
    with drop_frac too, on the used ones), the first by the poses job's weights when it has them. Off (False /
    "off"): the arithmetic as before these settings, the poses job's scales / weights not used (logged). history[i]["scale"] / ["weight"]: their
    statistics; out particle_scale / particle_weight ((n,) host or None) and particle_scale_info / _weight_info.
    marginalize K > 0 (local iterations; not helical): pose marginalisation. The posterior over each particle's
    local grid (local_posterior: softmax of its score summed over all its tilt images, priors included, at the
    score's own temperature - T = 2 against the full likelihood, abinitio.posterior_scale, as Refine3D's marginalize)
    is kept on the K rotations of most mass, each with all 27 origins, renormalised; the next reconstruction inserts
    every particle's images at that support (backproject support), the FSC and half sets as before. The pose carried
    on and written (marginal_pose): "mean" - the posterior mean (rotation vector and origin averaged over the whole
    grid; no sub-pixel parabola), "map" - the best grid point as without marginalisation; with "mean" a particle
    counts as moved for the step rule when its mean moves more than half a step (rotation) or half the origin step.
    The support is stored relative to the pose carried on (rotations D_k with D_k Mp, origin offsets from the origin),
    so the centre hold and local motion's absorption move it with the pose. Noise spectrum, fit and particle scales
    stay at the best grid point; local shifts are measured against the model at the origin carried on (the
    absorption then moves the shifts' common part into that origin). history[i]["marginal"]: medians of the posterior width (rotation deg,
    origin Å), the support's mass and effective number of grid points; out pose_sd_deg / origin_sd_a /
    marginal_mass ((n,) of the last local search) and out marginal (the settings and those medians). With the local
    search controls: an iteration align_lo_a holds (poses kept) has no posterior - its reconstruction inserts at the
    kept poses; the start priors enter the posterior as the other priors; refused with step_rule heldout (a
    confirmed single move against a posterior) and, with marginal_pose mean, with subpixel_rotation (the mean is
    already between grid points); with marginal_pose map, subpixel_rotation refines the carried rotation.
    Local search controls (all off by default: the search as before them):
    step_rule "heldout": each particle's tilt images are split in two by dose rank (heldout_split: even / odd ranks),
    the best grid point is found on each set alone and scored on the other, and a particle moves (grid step and
    sub-pixel step) only when the summed held-out gain (heldout_gain) is positive - otherwise it keeps its pose; the
    step halves when < 30 % of the particles move so, and at step_min a pass with < 15 % ends it ("moved": the share
    of particles whose best point is off the grid centre decides, every best point taken). heldout_from_a > 0: the
    held-out gain is scored only on the alignment band's shells finer than this (Å); the search itself uses the whole
    band (while that band ends coarser than heldout_from_a, the gain is scored on the whole band, logged); a particle
    with images in one set only keeps its pose. sigma_angle (deg) / sigma_origin_a (Å) > 0: Gaussian priors on each
    particle's rotation (the angle of the turn) and origin (the distance) away from its pose at the start of the run,
    in refine()'s score units (-(d / sigma)^2 / 4, as tilt_log_prior); local iterations only, not in helical
    refinements, refused with global_iters. align_lo_a > 0: the local search's band starts at this resolution (Å; a
    high-pass of the alignment band - the search, the fit, the particle scales' fit and local motion's
    cross-correlations use that band; the noise model is updated on its shells and the coarser ones keep their
    values, noise_update; the references and FSC as before); while the band ends coarser than it, the poses are kept,
    the step stays and local motion waits. subpixel_rotation: the best rotation refined between grid points by a parabola through
    the three scores along each of the grid's axes (in-plane, and the two out-of-plane tilts), where the best point
    is inside the grid along that axis, as subpixel does for origins.
    start_in_data_units: a map start made from these stacks (tomo_denovo's chosen start) is used at scale 1, not
    scaled by scale_to_data at the current poses (picks' poses say nothing about its scale).
    Returns dict(maps (b^3 FSC-weighted average, unmasked), halves (h1, h2) real, fsc, res, mask, history, fit,
    fit_shells ((2, 3, shells) of the last search: per half set and shell k = box_a / k Å the sums over its images of
    Re(x* m), |x|^2, |m|^2 at the best poses, each against its own half's reference; tomo_denovo's choice),
    A_start (n, 3, 3), b (the last working box), helical (the run's symmetry per half, polarity and wrap counts per
    iteration), centre_hold (CentreHold.record))."""
    dev = dev or gpu.default()
    box_a = S.box_a
    b = int(b or (S.auto_box(res_start) if box_auto else S.c))
    apix = box_a / b
    apix_s = box_a / S.c if box_auto else apix    # the search's pixel (origin step, 2.2-pixel floor, shift window)
    mask_src = None                               # a given mask as given (box_auto: resampled to each working box)
    diam = diameter_a or 0.8 * box_a
    ops = ab.symmetry_ops(sym).to(dev)
    sym_after = len(ops) > 1 and pad >= 2
    sphere = sphere_for(S, b, diam, dev, edge_apix=apix_s)
    hel = helical
    hel_ref_mask = None
    hel_rec = None
    if hel is not None:
        from . import helical as hx
        if len(ops) > 1:
            raise ValueError("helical refinement: sym stays C1 - the point group about the helical axis is the "
                             f"helical symmetry's ({hel.sym})")
        hel_ref_mask, solvent_mask = hx.helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage, dev)
        if local_reg is not None:
            log("[tomo helical] no local regularisation in a helical refinement")
            local_reg = None
        if ref_prior is not None:      # (its prior is fitted in the solvent mask: here the z-tapered FSC mask, not
            log("[tomo helical] no density-modified references in a helical refinement")    # measured on helices)
            ref_prior = None
        if sigma_rot > 0:              # (its axial moves change rot by the twist: a rot prior would fight them)
            log("[tomo helical] no rot prior in a helical refinement")
            sigma_rot = 0.0
        if sigma_angle > 0 or sigma_origin_a > 0:     # (the axial wrap moves poses by whole subunits: as sigma_rot)
            log("[tomo helical] no pose priors about the start in a helical refinement")
            sigma_angle = sigma_origin_a = 0.0
        if hel.lock_iters and hel.lock_iters > max(0, n_iter - 2):
            # a run ending while the halves are joined has one map twice: no FSC
            lk = max(0, n_iter - 2)
            w = (f"helical_lock_iters {hel.lock_iters} with n_iter {n_iter}: the halves are joined for {lk} "
                 f"iteration{'' if lk == 1 else 's'} only, so that at least two run apart before the end")
            hel.warnings = list(getattr(hel, "warnings", []) or []) + [w]
            log(f"[tomo helical] warning: {w}")
            hel.lock_iters = lk
        hel_rec = dict(iterations=[])
        log(f"[tomo helical] rise {hel.rise_a:.4f} Å, twist {hel.twist_deg:.4f}°, {hel.sym} about the axis, outer "
            f"diameter {2 * (hel.outer_a or 0.45 * box_a):.0f} Å, z {hel.z_percentage:g} of the box"
            + (f", rise / twist refined per half within {hel.bounds()[0][0]:.3f} - {hel.bounds()[0][1]:.3f} Å, "
               f"{hel.bounds()[1][0]:.2f} - {hel.bounds()[1][1]:.2f}°" if hel.search else "")
            + (f"; the halves joined for the first {hel.lock_iters} iterations at {hel.lock_res_a:g} Å"
               if hel.lock_iters else ""))
    if box_auto and n_iter < 1 and b != S.c:
        raise ValueError("an automatic working box needs an iteration: with n_iter 0 the only reconstruction is the "
                         "last one, made on the stacks' box (working_box gives it)")
    if box_auto and hel is None and isinstance(solvent_mask, torch.Tensor):
        if solvent_mask.shape[-1] != S.c:
            raise ValueError(f"a given mask with the automatic working box: on the stacks' box ({S.c}), not "
                             f"{solvent_mask.shape[-1]}")
        mask_src = solvent_mask
        solvent_mask = _regrid_mask(mask_src.to(dev).float(), b)
    Mp_ref = S.Mp.clone()
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    ph = TWO_PI / box_a
    n = S.n
    off0 = S.off.clone()
    rot0 = S.Mp.clone() if sigma_rot > 0 else None        # the rot prior's centres: the start poses (rot_change)
    if step_rule not in ("moved", "heldout"):
        raise ValueError(f"step_rule {step_rule!r}: moved or heldout")
    if heldout_from_a > 0 and step_rule != "heldout":
        raise ValueError("heldout_from_a: the held-out gain's band, used with step_rule heldout only")
    if (sigma_angle > 0 or sigma_origin_a > 0) and global_iters > 0:
        raise ValueError("sigma_angle_deg / sigma_origin_a: priors about the start pose, which a global search replaces")
    if subpixel_rotation and n_local < 1:
        raise ValueError("subpixel_rotation: needs a rotation grid (n_local >= 1)")
    pose0 = S.Mp.clone() if sigma_angle > 0 else None     # the angle prior's centres: the start poses
    iset = heldout_split(S) if step_rule == "heldout" else None     # (m,) bool: each particle's even dose ranks
    A_start = S.Ms @ S.Mp     # the whole pose, as the report's A: template picks hold their rotation in Ms (Mp = I),
    #                           so Mp alone read every TM pose as a move from the identity (EMPIAR-11983: median 130 deg)
    t0 = time.time()
    vols = [ab.Volume(b, dev, pad=pad, grid_correct=grid_correct) for _ in (0, 1)]
    res = float(res_start)
    fsc = None
    cur_mask = None
    sigma2 = _noise_start(S, b, dev)
    contrast = {}
    if particle_weight not in ("off", "fit", "", None, False):
        raise ValueError(f"particle_weight {particle_weight!r}: off or fit")
    use_w = particle_weight == "fit"
    # the poses job's scales / weights (TomoSet.load) start these when on (else 1: the first search and
    # reconstruction); off, they are not used, and the log says so
    s0_, w0_ = getattr(S, "pscale", None), getattr(S, "pweight", None)
    pscale = (s0_.clone().float() if s0_ is not None else torch.ones(n)) if particle_scale else None
    pweight = w0_.clone().float() if use_w and w0_ is not None else None
    if s0_ is not None:
        log(f"[tomo 3d] per-particle scales of {S.scales_of}: " + (
            f"the start (median {float(s0_.median()):.3f}, 5 - 95 % {float(s0_.quantile(0.05)):.2f} - "
            f"{float(s0_.quantile(0.95)):.2f})" if particle_scale else "not used (particle_scale off): every particle 1"))
    if w0_ is not None:
        log(f"[tomo 3d] per-particle weights of {S.scales_of}: " + (
            f"the start (mean {float(w0_.mean()):.3f})" if use_w else "not used (particle_weight off)"))
    rsw = {k_: v_ for k_, v_ in (("scale", pscale), ("weight", pweight)) if v_ is not None}
    scale_info = weight_info = None
    marg = int(marginalize or 0)
    if marg < 0:
        raise ValueError(f"marginalize {marg}: 0 (off) or the number of rotations kept")
    if marginal_pose not in ("mean", "map"):
        raise ValueError(f"marginal_pose {marginal_pose!r}: mean or map")
    if marg and hel is not None:
        log("[tomo helical] no pose marginalisation in a helical refinement (its axial wrap moves the poses)")
        marg = 0
    if marg and step_rule == "heldout":
        raise ValueError("marginalize with step_rule heldout: the held-out rule confirms one move, the posterior "
                         "replaces the move - use one of them")
    if marg and marginal_pose == "mean" and subpixel_rotation:
        raise ValueError("subpixel_rotation with marginalize and marginal_pose mean: the posterior mean is already "
                         "between grid points")
    tf_m = ab.posterior_scale()
    support = None                        # (marginalize: the last local search's pose support, backproject's)
    marg_out = marg_rec = None            # (the last posterior's per-particle widths and their medians)
    if isinstance(start, str):
        if start != "reconstruct":
            raise ValueError("start: 'reconstruct', a map or two half maps")
        vols = reconstruct_halves(S, b, sym, res_start, pad, dev=dev, grid_correct=grid_correct, **rsw)
        if hel is not None and getattr(hel, "axis_fit", False):
            # the axis of the map at these poses (a C1 refinement's map need not have it on z), per half - on the
            # joined map while the halves are joined - then the poses moved and the halves made again at them
            ms = [0.5 * (vols[0].real() + vols[1].real())] if hel.lock_iters else [v.real() for v in vols]
            com, rec, ws = place_axis(ms, hel, apix, max(res_start, 3 * apix), log=log)
            del ms
            _note_axis(hel, rec, ws, log)
            if com is not None:                         # one move for both halves, then both made again
                apply_axis(S, com)
                vols = reconstruct_halves(S, b, sym, res_start, pad, dev=dev, grid_correct=grid_correct, **rsw)
        if hel is not None:
            helical_impose(vols, hel, apix, search=False, log=log)
            if hel.lock_iters:                                   # one start for both halves
                mft = 0.5 * (vols[0].ft + vols[1].ft)
                vols[0].ft, vols[1].ft = mft, mft.clone()
    else:
        pair = isinstance(start, (list, tuple))
        maps0 = list(start) if pair else [start, start]
        st = {}
        a_half = None                   # (two half maps: each half's own scale)
        if start_in_data_units:         # (reconstructions from these stacks: already the data's scale)
            a = 1.0
            contrast.update(scale=a, z=None, sign=1)
        elif pair:
            # each half map scaled against its own half set's particles only: one scale fitted from half 1's map on
            # both half sets' images put half 2's images into half 1's start (tests/test_tomo_half_isolation.py)
            hh = np.asarray(S.half.cpu())
            a_half, zs, ws_ = [], [], []
            for h in (0, 1):
                st_h = {}
                a_h, w_h = start_scale(scale_to_data(S, maps0[h], b, max(res_start, 2.5 * apix), dev, sigma2,
                                                     stats=st_h, parts=np.nonzero(hh == h)[0]),
                                       st_h.get("z", 0.0), reference_sign, log)
                a_half.append(a_h)
                zs.append(round(float(st_h.get("z", 0.0)), 2))
                if w_h:
                    ws_.append(f"half set {h + 1}: {w_h}")
            a = 0.5 * (a_half[0] + a_half[1])
            contrast["warning"] = "; ".join(ws_) or None
            contrast.update(scale=a, z=min(zs, key=abs), sign=-1 if reference_sign < 0 else 1,
                            half_scales=[float(f"{x:.4g}") for x in a_half], half_z=zs)
            log(f"[tomo 3d] half maps scaled by {a_half[0]:.3g} / {a_half[1]:.3g} to their own half sets' data")
        else:
            a, contrast["warning"] = start_scale(scale_to_data(S, maps0[0], b, max(res_start, 2.5 * apix), dev,
                                                               sigma2, stats=st), st.get("z", 0.0), reference_sign, log)
            contrast.update(scale=a, z=round(float(st.get("z", 0.0)), 2), sign=-1 if reference_sign < 0 else 1)
            log(f"[tomo 3d] reference scaled by {a:.3g} to the data")
        if hel is not None and getattr(hel, "axis_fit", False):
            # the start map's axis (each half map's, a pair; one map: both halves), the map and the poses moved with it
            one = maps0[0] is maps0[1]
            ms = [maps0[0].to(dev).float()] if one else [m_.to(dev).float() for m_ in maps0]
            com, rec, ws = place_axis(ms, hel, apix, max(res_start, 3 * apix), log=log)
            _note_axis(hel, rec, ws, log)
            if com is not None:                         # one move for both halves (maps and poses)
                apply_axis(S, com)
                maps0 = [hx.moved_map(m_.to(dev).float(), com["R"].to(dev), (com["c_a"] / apix).to(dev))
                         for m_ in maps0]
            del ms
        for h in (0, 1):
            m_ = maps0[h].to(dev).float() * (a if a_half is None else a_half[h])
            if hel is not None:                                  # the start is screw-symmetric too
                m_ = hx.symmetrize_helical(m_, apix, *hel.halves_sym[h], hel.sym, hel.z_percentage,
                                           dihedral_axis="find" if hel.sym.upper().startswith("D") else None)
            vols[h].set_real(m_)
            del m_
            ab.lowpass(vols[h], res_start, box_a)
    if hel is not None and (getattr(hel, "axis_record", None) or {}).get("applied"):
        # the moved poses: local limits, the axial wrap and the report's pose changes about them (the frame move itself
        # is in the summary's helical.axis)
        Mp_ref, off0 = S.Mp.clone(), S.off.clone()
        A_start = S.Ms @ S.Mp
    step = step_start or (global_step / 2 if global_iters > 0 else max(1.0, math.degrees(res_start / diam)))
    # the translation gauge (tomo_gauge): each half's mean centre held where it starts - a start made from these
    # poses (a reconstruction, own half maps) at once, a map from elsewhere once the poses have settled at their
    # step (its registration: from the first, coarse searches of a few particles each half registered by a different
    # part of a 9 Å offset, and holding there froze the halves 4 Å apart, band FSC 0.77 vs 0.86 unheld); measured only
    # without hold_centre; helical refinements: the screw and the axial wrap hold it
    hold = None if hel is not None else CentreHold(S, ops.cpu(), on=hold_centre,
                                                   anchor=getattr(S, "hold_anchor", None))
    hold_when_settled = not isinstance(start, (str, list, tuple)) if hold_from_start is None else not hold_from_start
    if hold is not None:
        hold.since = "settled" if hold_when_settled else "start"
    history = []
    fit = torch.zeros(n)
    fit_shells = None
    settled = converged = False
    kmax_used = b / 2 - 1
    k_band = b / 2 - 1                  # the iterations' band (the returned map's weights stop there)
    full_final = FINAL_TO_NYQUIST and not wiener
    res_fsc = res
    used = None
    noise_pre = support_last = kmax_last = used_last = None

    def noise_groups(support_, kmax_, b_, into=None):
        """(ref_denmod) each half's particles in two fixed groups (refdenmod.group_of of their uids), back-projected by
        the half maps' operator (support, weights, band) with unit particle scales (the scales are fitted per image
        against the half's own reference: on noise they weight up what resembles it, noise a split weighted by them
        cannot see - as refine_particles' groups); into (only without particle scales): the two half Volumes, which then
        hold the sum of their groups (the same insertions; each group's rows read in a traversal of its own, not one
        pass over the particles). Returns per half its combined groups (refdenmod.combine_groups) or the Bypass that
        raised."""
        from . import refdenmod as rdm_
        grp_ = rdm_.group_of(torch.as_tensor(np.asarray(S.uid, dtype=np.int64))).numpy()
        use_ = used_last                    # (this reconstruction's particle set: set before the in-pass call too)
        base_ = np.ones(n, bool) if use_ is None else np.asarray(use_, bool)
        sw_ = {"weight": pweight} if pweight is not None else {}
        q_ = [[ab.Volume(b_, dev, pad=pad, grid_correct=grid_correct, spectrum=False) for _ in (0, 1)] for _ in (0, 1)]
        for qq_ in q_:
            for v_ in qq_:
                v_.nch = 4          # (+ the numerator's noise variance: refdenmod.combine_groups)
        for g_ in (0, 1):                   # q_[group][half]
            backproject(S, q_[g_], b_, kmax_, dev, sym_ops=None if sym_after or len(ops) < 2 else ops,
                        use=base_ & (grp_ == g_), support=support_, **sw_)
        if into is not None:
            for h_ in (0, 1):
                into[h_].add_acc(q_[0][h_])
                into[h_].add_acc(q_[1][h_])
        out = []
        for h_ in (0, 1):
            if sym_after:
                q_[0][h_].symmetrize(ops)
                q_[1][h_].symmetrize(ops)
            try:
                out.append(rdm_.combine_groups(q_[0][h_], q_[1][h_], seed=rdm_.stream_seed("noise", int(it), h_)))
            except rdm_.Bypass as e:
                q_[0][h_].free_acc()
                q_[1][h_].free_acc()
                e.__traceback__ = None              # (a kept traceback keeps the groups' accumulators alive)
                out.append(e)
        return out
    lr_first = True
    for it in range(n_iter + 1):
        if it > 0:
            # ---- reconstruct the halves at the poses found, FSC, resolution
            b_need = (S.c if it == n_iter or converged else S.auto_box(res)) if box_auto else b
            if b_need > b:                          # a larger working box: every per-box array made again
                b_old = b
                b = b_need
                apix = box_a / b
                fy, fx = freqs(b, dev)
                kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
                sphere = sphere_for(S, b, diam, dev, edge_apix=apix_s)
                if hel is not None:
                    hel_ref_mask, solvent_mask = hx.helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage,
                                                                  dev)
                elif mask_src is not None:
                    solvent_mask = _regrid_mask(mask_src.to(dev).float(), b)
                # the noise per shell: the old box's shells as they are, the new ones the band edge's value - what a
                # run on the stacks' box holds there after its noise update (sigma2[~ok] = the last measured shell)
                keep = min(len(sigma2), b_old // 2 + 1)
                s2n = torch.full((max(_n_shells(b, dev), keep),), float(sigma2[keep - 1]), device=sigma2.device,
                                 dtype=sigma2.dtype)
                s2n[:keep] = sigma2[:keep]
                sigma2 = s2n
                log(f"[tomo 3d] it {it}: working box {b_old} -> {b} px ({apix:.3f} Å/px, Nyquist {2 * apix:.2f} Å)"
                    + (" - the last reconstruction, on the stacks' box" if b == S.c and (it == n_iter or converged)
                       else ""))
            k_band = min(b / 2 - 1, 1.3 * box_a / res + 6)
            last = full_final and (it == n_iter or converged)        # the last reconstruction: every shell (data, noise)
            kmax_used = b / 2 - 1 if last else k_band
            vols = [ab.Volume(b, dev, pad=pad, grid_correct=grid_correct, spectrum=False) for _ in (0, 1)]
            sw_ = {"scale": pscale, "weight": pweight} if pscale is not None or pweight is not None else {}
            noise_pre = None                    # (ref_denmod) each half's combined noise groups, made in this pass
            support_last, kmax_last, used_last = support, kmax_used, used   # (before the groups: their particle set)
            grp_want = (ref_prior is not None and getattr(ref_prior, "single_half", False) and not last
                        and getattr(ref_prior, "from_a", None) is not None
                        and res <= float(ref_prior.from_a) * ab.NOISE_GROUPS_PREDICT and ab._noise_groups_in_pass())
            if grp_want:
                try:
                    noise_pre = noise_groups(support, kmax_used, b, into=vols if pscale is None else None)
                except Exception as e:      # noqa: BLE001 - out of GPU memory only (gpu.device_oom)
                    if not gpu.device_oom(e):
                        raise
                    gpu.empty_cache()
                    noise_pre = None
                    for v in vols:
                        v.clear()
            if noise_pre is None or pscale is not None:     # (with scales the half maps are not their groups' sum)
                backproject(S, vols, b, kmax_used, dev, sym_ops=None if sym_after or len(ops) < 2 else ops, use=used,
                            support=support, **sw_)
            support = None                      # (inserted: the search builds the next one)
            for v in vols:
                if sym_after:
                    v.symmetrize(ops)
                ab._regularise_solve(v, 0.02, fsc=fsc if wiener > 0 else None, tau2_fudge=wiener or 1.0)
                v.free_acc()
            joined = hel is not None and bool(hel.lock_iters) and it <= hel.lock_iters
            if hel is not None:          # before the masks and the FSC: the halves compared as symmetric maps
                go_ = hel.search and (not hel.search_below_a or res_fsc < hel.search_below_a) and not last
                #     (no symmetry search on the last pass's maps, noisy to b / 2 - 1: the symmetry the iterations refined)
                helical_impose(vols, hel, apix, search=go_, joined=joined, final=it == n_iter or converged, log=log)
                history[-1].setdefault("helical", {})["halves_sym"] = [[round(float(r_), 5), round(float(w_), 5)]
                                                                       for r_, w_ in hel.halves_sym]
                if go_ and getattr(hel, "last_scores", None):     # (score at the start of the window and at its best)
                    history[-1]["helical"]["search"] = hel.last_scores
            h1, h2 = vols[0].real(), vols[1].real()
            cur_mask = None
            if isinstance(solvent_mask, torch.Tensor):
                cur_mask = solvent_mask.to(dev).float()
            elif solvent_mask == "auto" and res < solvent_from_a:
                from .masking import auto_mask
                try:
                    cur_mask = auto_mask((h1 + h2).mul_(0.5).mul_(sphere), apix, res_a=res, k_sigma=5.0,
                                         halves=((h1 - h2).mul_(0.5), None), diameter_a=diam)
                except Exception as e:                           # noqa: BLE001 - the sphere this time
                    log(f"[tomo 3d] no solvent mask this iteration ({e})")
            fsc = half_fsc(h1, h2, sphere, cur_mask, kmax_used)
            del h1, h2
            res_fsc = ab.resolution_from_fsc(fsc, box_a, rule="first_below")     # (alignment control)
            res = max(res_fsc, 2.2 * apix_s)                   # the next alignment's limit: never at Nyquist
            # the FSC is measured only to the insertion band's last shell (kmax_used): a curve still above 0.143 there
            # reads that limit, not a measured resolution (bin-1 refinements from a bin-2 map read 6.17 Å from any
            # start until the step fell): logged as "<=" the last shell measured, history res_at_limit
            fc = fsc.detach().float().cpu().numpy()
            low = np.flatnonzero(~(fc[1:int(kmax_used) + 1] >= 0.143))     # (below 0.143, or NaN: no value)
            at_limit = not len(low) or bool(np.isnan(fc[1 + low[0]]))
            lim_a = box_a / max(int(kmax_used) if not len(low) else int(low[0]), 1)    # (the last shell measured)
            history[-1]["res"] = [round(res_fsc, 3)]
            if at_limit:
                history[-1]["res_at_limit"] = True
            history[-1]["rec_box"] = int(b)
            if joined:
                # a start without features: halves searched on their own settle in different (rot, z) frames of the
                # lattice (HelicalRefine.lock_iters); both align to their mean at lock_res_a
                log(f"[tomo helical] lock {it}/{hel.lock_iters}: FSC of the halves {res_fsc:.1f} Å; both align to "
                    f"their mean at {hel.lock_res_a:g} Å")
                mft = 0.5 * (vols[0].ft + vols[1].ft)
                vols[0].ft, vols[1].ft = mft, mft.clone()
                fsc, res = None, float(hel.lock_res_a)
                hel.lock_record.update(iters=int(hel.lock_iters), declared_res_a=float(hel.lock_res_a),
                                       final_joined=bool(it == n_iter or converged))
            history[-1]["seconds"] = round(since(t0), 1)
            ab._live("refine", it, n_iter, [vols], [res_fsc], apix, fsc=[fsc], box_a=box_a)
            log(f"[tomo 3d] it {it}: resolution {f'<= {lim_a:.2f}' if at_limit else f'{res_fsc:.2f}'} Å "
                f"({'solvent mask, corrected' if cur_mask is not None else 'sphere'}"
                f"{'; the FSC is above 0.143 to the last shell measured: the measurement limit' if at_limit else ''})"
                f" ({since(t0):.1f} s)")
        if it == n_iter or converged:
            break
        # ---- references
        k_al = min(b / 2 - 1, 1.15 * box_a / res + 3)
        if it < global_iters:      # an angular step of global_step moves the particle's edge by r x step: finer is wasted
            k_al = min(k_al, box_a / max(diam / 2 * math.radians(global_step), 2.2 * apix_s))
        refs = []
        lr_rec = None
        # RefineX (ref_prior) / local regularisation: on the alignment references only, never on the reconstructions
        use_lr = local_reg is not None and fsc is not None and res < solvent_from_a
        hr = pri = None
        msk = sphere if cur_mask is None else cur_mask
        if fsc is not None and (ref_prior is not None or use_lr):
            hr = [v.real() for v in vols]
            if ref_prior is not None:
                pctx = dict(mask=msk, fsc=fsc, res=res, apix=apix, box_a=box_a, k_al=k_al, stage="half",
                            diameter_a=float(diam),             # (fixed geometry for a one-half prior: the job's
                            fixed_mask=cur_mask if isinstance(solvent_mask, torch.Tensor) else None)  # diameter / mask)
                if grid_correct:
                    k1p = vols[0]._kernel()
                    pctx["var_map"] = 1.0 / (k1p[:, None, None] * k1p[None, :, None] * k1p[None, None, :]) ** 2

                noise_z = {}            # (each half's sample, once made: the parallel halves' retry asks again)

                def own_noise(h_):
                    """Half h_'s own noise realisation (refdenmod.noise_from_groups): its particles in two fixed groups,
                    back-projected by the half map's own operator (the same supports and weights, unit particle scales),
                    solved with the half's own regulariser (noise_reg). Made once per half and iteration; a second call
                    gets a copy."""
                    from . import refdenmod as rdm_
                    nonlocal noise_pre
                    if h_ in noise_z:               # (kept in host memory)
                        z0_, fs_ = noise_z[h_]
                        z1_ = z0_.to(dev)
                        z1_.filled_share = fs_
                        return z1_
                    keep_ = (S.half.cpu() == h_) & (torch.ones(n, dtype=torch.bool) if used_last is None
                                                    else torch.as_tensor(used_last, dtype=torch.bool).cpu())
                    grp_ = rdm_.group_of(torch.as_tensor(np.asarray(S.uid, dtype=np.int64)))
                    if min(int((keep_ & (grp_ == 0)).sum()), int((keep_ & (grp_ == 1)).sum())) < 10:
                        raise rdm_.Bypass(f"{int(keep_.sum())} particles in the half: too few for its own noise estimate")
                    if noise_pre is None:       # (not made with the half maps: the groups alone, by their operator)
                        noise_pre = noise_groups(support_last, kmax_last, b)
                    pre_, noise_pre[h_] = noise_pre[h_], None
                    if isinstance(pre_, rdm_.Bypass):
                        raise pre_
                    if pre_ is None:
                        raise rdm_.Bypass("the noise groups were used already")
                    z_ = rdm_.solve_noise(pre_, getattr(vols[h_], "noise_reg", None), kmax=kmax_last)
                    if hel is not None:     # the screw the half map got (helical_impose: its rise / twist, 2-fold axis)
                        from . import helical as hx_
                        ax_ = hel.dihedral_axes[h_]
                        if hx_.parse_point_group(hel.sym)[1] and ax_ is None:
                            raise rdm_.Bypass("the half map's dihedral axis is not known: no noise sample by its screw")
                        z_ = torch.as_tensor(hx_.symmetrize_reported(z_, apix, *hel.halves_sym[h_], hel.sym,
                                                                     hel.z_percentage, final=False, log=None,
                                                                     outer_a=None, dihedral_axis=ax_), device=z_.device)
                    z_.filled_share = getattr(pre_, "filled_share", 0.0)
                    noise_z[h_] = (z_.detach().cpu(), z_.filled_share)
                    return z_
                pctx["noise"] = own_noise
                pri = ab._apply_ref_prior(ref_prior, hr, it, pctx)
                if not pri[2] and all(w_ is None for w_ in pri[1]):
                    pri = None
        noise_pre = None                # (the noise groups of this reconstruction: used, or not needed)
        if use_lr:
            from . import localreg as lreg
            lro = dict(local_reg)
            own = lro.pop("stats", "raw") == "modified"
            for k_ in ("mask_floor", "noise_region"):    # (refine_particles' experimental options)
                lro.pop(k_, None)
            var_ = None
            if grid_correct:            # a gridding-corrected reconstruction: its noise is scaled by 1 / K(x)
                k1_ = vols[0]._kernel()
                var_ = 1.0 / (k1_[:, None, None] * k1_[None, :, None] * k1_[None, None, :]) ** 2
            infos = [{}, {}]
        for h, v in enumerate(vols):
            w_ = fsc
            if pri is not None and pri[1][h] is not None and pri[1][h] is not fsc:
                w_ = torch.as_tensor(pri[1][h], dtype=torch.float32, device=dev)
            if use_lr:
                x_ = hr[h] if pri is None else pri[0][h]
                mod_ = own and pri is not None and pri[1][h] is not None
                f_ = lreg.local_regularise(x_, apix, res, h=None if mod_ else hr[h], mask=cur_mask,
                                           fsc=w_ if mod_ else fsc,
                                           weights=None if mod_ or pri is None or pri[1][h] is fsc else pri[1][h],
                                           k_top=min(b / 2, 1.25 * k_al), diameter_a=diam, var_map=var_,
                                           info=infos[h], **lro)
                r = ab.Volume(b, dev, pad=pad, grid_correct=grid_correct, spectrum=False)
                r.set_real(f_ * msk)
                del f_
            else:
                r = ab.Volume(b, dev, pad=pad, ft=v.ft.clone(), pre=v.pre, grid_correct=grid_correct)
                if pri is not None and pri[0][h] is not hr[h]:
                    r.set_real(pri[0][h])
                if w_ is not None and not wiener:
                    r.filter_shells(torch.sqrt((2 * w_ / (1 + w_)).clamp(0, 1).nan_to_num(0)))
            ab.lowpass(r, box_a / k_al, box_a)
            refs.append(r)
        if use_lr:
            lr_it = lreg.stats(infos, msk, res)
            lr_rec = {k_: lr_it[k_] for k_ in ("p05_a", "median_a", "p95_a", "at_global_pct", "coarse_pct", "halves_r")}
            if lr_first or it == n_iter - 1:
                lr_first = False
                log(f"[tomo 3d] local regularisation: local resolution in the mask {lr_it['p05_a']:.1f} / "
                    f"{lr_it['median_a']:.1f} / {lr_it['p95_a']:.1f} A (5 / 50 / 95 %), {lr_it['at_global_pct']:.0f}% "
                    f"at the global resolution or finer, halves agree r = {lr_it['halves_r']:.2f}")
            del infos, var_
        del hr, pri
        if join_halves_a > 0 and len(refs) == 2:   # the halves' average below join_halves_a in both references
            kj = box_a / join_halves_a
            lo = (torch.arange(b, device=dev, dtype=torch.float32) < kj).float()
            avg = ab.Volume(b, dev, pad=pad, ft=0.5 * (refs[0].ft + refs[1].ft), pre=refs[0].pre, grid_correct=grid_correct)
            avg.filter_shells(lo)
            for r in refs:
                r.filter_shells(1 - lo)
                r.ft += avg.ft
            del avg
        for r in refs:                  # (helical: a cylinder over the whole box - the symmetrised map runs through it)
            ab._real_space_constraints(r, hel_ref_mask if hel is not None else sphere if cur_mask is None else cur_mask,
                                       positive=False, center=False)
        if it == 0 and not isinstance(start, str):
            vols = None                                        # the starting reference: only the references needed
        # ---- local search
        k_lo = box_a / align_lo_a if align_lo_a > 0 and it >= global_iters else 1.0    # (high-pass: local only)
        band = (kr >= max(1.0, k_lo)) & (kr <= k_al)
        hp_hold = not bool(band.any())      # align_lo_a: a band that ends coarser than it - the poses are kept this
        if hp_hold:                         # iteration (scored on the whole band for the noise model and the map)
            band = (kr >= 1) & (kr <= k_al)
            log(f"[tomo 3d] it {it + 1}: the alignment band ends at {box_a / k_al:.1f} Å, coarser than align_lo_a "
                f"{align_lo_a:g} Å: poses kept")
        bix = torch.nonzero(band.reshape(-1)).squeeze(1)
        fxb = fx[None, :].expand(b, b // 2 + 1)[band]
        fyb = fy[:, None].expand(b, b // 2 + 1)[band]
        shb = torch.round(kr[band]).long()
        isig = 1.0 / sigma2[shb.clamp(max=len(sigma2) - 1)]
        isig = isig * ab.half_plane_weight(fx, band)
        F = len(fxb)
        Rl = ab.local_rotations(step, n_local)
        dpsi = torch.arange(-n_local, n_local + 1, dtype=torch.float32) * step
        Rc = (ab.rotz(dpsi)[:, None] @ Rl[None]).reshape(-1, 3, 3).to(dev)        # (J, 3, 3)
        J = len(Rc)
        jc = J // 2                                                               # the identity
        ds = apix_s * max(0.5, step / 3)                                          # origin step (Å)
        g1 = torch.tensor([-1.0, 0.0, 1.0], device=dev) * ds
        sg = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)   # (S, 3) x, y, z offsets
        Sn = len(sg)
        sc = Sn // 2
        mk = 0 if it < global_iters or hp_hold else min(marg, J)    # (marginalize: the support's rotations; none
        #                                                                   while align_lo_a holds the poses)
        if mk:
            rv_ = rotvec_deg(Rc)
            sup = dict(D=torch.zeros((n, mk, 3, 3)), dO=torch.zeros((n, Sn, 3)), w=torch.zeros((n, mk, Sn)))
            m_sd = torch.zeros((n, 2))
            m_mass = torch.zeros(n)
            m_ess = torch.zeros(n)
        rp = torch.zeros(len(sigma2), device=dev)
        rc = torch.zeros(len(sigma2), device=dev)
        fs_ = torch.zeros((2, 3, len(sigma2)), device=dev)  # per half and shell: sum Re(x* m), |x|^2, |m|^2 (fit_shells)
        hw_fit = ab.half_plane_weight(fx, band)                 # (the kx = 0 column holds each frequency's mate too)
        if pscale is not None:              # the scale fit's sums at the best poses (particle_scales)
            sc_num, sc_den = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
            isig_sc = isig
            if join_halves_a > 0 and len(refs) == 2:   # (both references hold the halves' average below
                isig_sc = isig * (shb >= box_a / join_halves_a).float()   # join_halves_a: fitted above it only)
        moved = 0
        d_ang = torch.zeros(n)
        d_off = torch.zeros(n)
        Mp_new, off_new = S.Mp.clone(), S.off.clone()
        glob = it < global_iters
        ho_band = None                      # step_rule heldout: the shells its gain is scored on (None: the band)
        if iset is not None and heldout_from_a > 0:
            ho_band = (shb >= box_a / heldout_from_a).float()
            if not bool(ho_band.any()):
                ho_band = None              # (an alignment band coarser than heldout_from_a: the whole band)
                log(f"[tomo 3d] it {it + 1}: the alignment band ends at {box_a / k_al:.1f} Å, coarser than "
                    f"heldout_from_a {heldout_from_a:g} Å: moves confirmed on the whole band")
        ho_gain = ho_moved = 0.0            # (this pass's summed held-out gain; particles moved by it)
        ho_n = 0
        do_local = local_radius_a > 0 and it + 1 > n_iter // 2 and not glob and not hp_hold
        bayes_local = do_local and local_motion == "bayesian"
        if glob:                 # the exhaustive search's candidates: rotations, origin grid, correlation grid
            isig_full = 1.0 / sigma2[shb.clamp(max=len(sigma2) - 1)]
            hw = ab.half_plane_weight(fx, band)
            Gm = global_rotations(global_step, global_cone, spin_range(hel.sym if hel is not None else sym)).to(dev)
            n_pol = 0
            if hel is not None and hel.vote:     # both polarities of every segment's axis: Mp @ Rx(180) @ G too
                n_pol = len(Gm)
                Gm = torch.cat([Gm, torch.diag(torch.tensor([1.0, -1.0, -1.0], device=dev)) @ Gm])
                pol_groups = dict(ll=torch.full((2, n), -float("inf")), Mp=torch.zeros(2, n, 3, 3),
                                  o=torch.zeros(2, n, 3))
            ds_g = max(apix_s, box_a / k_al / 4, global_offset_a / 4)             # origin step: a quarter of the band
            n_g = max(1, int(math.ceil((global_offset_a or 2 * ds_g) / ds_g - 1e-6)))   # (<= 4 steps: <= 257 origins)
            g1 = torch.arange(-n_g, n_g + 1, dtype=torch.float32, device=dev) * ds_g
            og = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
            og = og[og.norm(dim=1) <= n_g * ds_g + 1e-3]                          # a ball of origins
            og = og[torch.argsort(og.norm(dim=1))]                                # the current origin first
            bp = int(min(256, 2 * math.ceil(2 * k_al + 2)))                       # correlation grid: 2x the band
            bp += bp % 2
            # the origins' window on the correlation grid (_shift_window: |[A_t Ms o]_xy| <= |o|), for the batch size
            r_px = float(og.norm(dim=1).max()) / (box_a / bp) + 2
            nwin = 2 * int(math.ceil(r_px)) + 2
            K_ = int(math.floor(k_al))
            wsz = dict(R=2 * K_ + 1, C=K_ + 1, nw=nwin) if GLOBAL_WINDOW and 2 * nwin <= bp else None
            per_img = min(len(Gm), GLOBAL_BATCH_ROTATIONS) * (F * 8 * 2 + _grid_bytes(bp, wsz)
                                                             + len(og) * 4 * 6)   # (_global_best chunks the rotations)
            log(f"[tomo 3d] it {it + 1}: global search, {len(Gm):,} rotations (cone {global_cone:g}°, step "
                f"{global_step:g}°, in-plane {spin_range(hel.sym if hel is not None else sym):g}°"
                f"{', both polarities' if n_pol else ''}) x {len(og)} origins ({ds_g:.1f} Å apart, within "
                f"{n_g * ds_g:.0f} Å)")
        W_ = int(local_window) if apix_s == apix else max(1, int(round(local_window * apix_s / apix)))   # (same Å)
        ccw = torch.zeros((S.m, 2 * W_ + 1, 2 * W_ + 1)) if do_local else None
        imgs_per = max(1.0, S.m / max(n, 1))
        if not glob:
            per_img = F * 8 * (3 * J + 3 * Sn + 4)
        free = gpu_free(dev) if gpu.is_gpu(dev) else 4e9
        bt_img = int(max(64 if not glob else 1, min(20000, 0.3 * free / per_img)))
        bt = max(1, int(bt_img / imgs_per))
        steps = None
        if glob:                 # minutes per pass: its progress on the job page and in the log
            from .progress import Steps
            steps = Steps(n, f"global search {it + 1}/{global_iters}", log=log, tag="[tomo 3d]", what="particle")
        for h in (0, 1):
            p0h, p1h = S.half_range(h)
            for p0 in range(p0h, p1h, bt):
                p1 = min(p1h, p0 + bt)
                nb = p1 - p0
                i0, i1 = int(S.start[p0]), int(S.start[p1])
                lp = (S.pid[i0:i1] - p0).to(dev)
                if steps is not None:
                    steps(p0)
                if glob:                # exhaustive: every in-plane angle, directions in the cone, the origin grid
                    grp_ = {} if n_pol else None
                    gx_ = {} if pscale is not None else None
                    Mb, o_new, mv, mdl, x, w = _global_best(S, refs[h], p0, p1, dev, b, band, bix, fxb, fyb, isig_full,
                                                            hw, Gm, og, bp, sigma_tilt, ph, off0=off0[p0:p1],
                                                            limit_a=global_limit_a(n_g * ds_g, max_offset_a),
                                                            sigma_psi=sigma_psi,
                                                            psi_flip=psi_flip, split=n_pol, groups=grp_,
                                                            sigma_rot=sigma_rot,
                                                            rot0=None if rot0 is None else rot0[p0:p1], rot_ops=ops,
                                                            **({"scales": pscale[p0:p1], "extra": gx_}
                                                               if gx_ is not None else {}))
                    if gx_ is not None:
                        mdl0 = gx_["mdl0"]
                    if grp_:
                        for k_ in ("ll", "Mp", "o"):
                            pol_groups[k_][:, p0:p1] = grp_[k_].cpu()
                    del grp_
                    Mp_new[p0:p1] = Mb.cpu()
                    off_new[p0:p1] = o_new.cpu()
                    moved += int(mv.sum())
                    del Mb, mv
                else:
                    x = S.spectra(i0, i1, dev, b).flatten(1)[:, bix]                  # (m, F)
                    w = S.weights(i0, i1, dev, b).flatten(1)[:, bix]
                    w2i = w * w * isig
                    Ms_b = S.Ms[p0:p1].to(dev)
                    B = Ms_b[:, None] @ Rc[None] @ S.Mp[p0:p1].to(dev)[:, None]           # (nb, J, 3, 3)
                    At = S.At[i0:i1].to(dev)
                    C = At[:, None] @ B[lp]                                           # (m, J, 3, 3)
                    P = refs[h].project(C.reshape(-1, 3, 3), band).reshape(i1 - i0, J, F)
                    del C
                    t = S.shifts(i0, i1, dev)
                    e = torch.exp(-1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None]))     # (m, F)
                    D = -(At @ Ms_b[lp])[:, :2, :]                                     # (m, 2, 3): origin -> image shift
                    d = D @ sg.T                                                      # (m, 2, S)
                    E = torch.exp(-1j * ph * (fxb[None, :, None] * d[:, 0, None, :] + fyb[None, :, None] * d[:, 1, None, :]))
                    Q = (x.conj() * e * isig)[:, :, None] * E                         # (m, F, S)
                    cross = torch.matmul(P, Q).real                                   # (m, J, S)
                    del Q
                    pw = (torch.view_as_real(P).pow(2).sum(-1) @ w2i[:, :, None])[..., 0]   # (m, J)
                    if pscale is not None:      # (particle_scale: the model a_p w^2 P of each of its images)
                        ai_ = pscale[p0:p1].to(dev)[lp]
                        term = cross * ai_[:, None, None] - 0.5 * (ai_ * ai_)[:, None, None] * pw[..., None]
                    else:
                        term = cross - 0.5 * pw[..., None]
                    del cross
                    ll = torch.zeros((nb, J, Sn), device=dev).index_add_(0, lp, term)
                    if iset is not None:        # step_rule heldout: the two image sets' scores apart
                        saf = iset[i0:i1].to(dev).float()[:, None, None]
                        nA_ = torch.zeros(nb, device=dev).index_add_(0, lp, saf[:, 0, 0])
                        both_ = (nA_ > 0) & (nA_ < torch.bincount(lp, minlength=nb))
                        llA = torch.zeros((nb, J, Sn), device=dev).index_add_(0, lp, term * saf)
                        llB = ll - llA
                        if ho_band is not None:     # (the held-out score on the finer shells only)
                            Qh = (x.conj() * e * isig * ho_band)[:, :, None] * E
                            th = torch.matmul(P, Qh).real
                            del Qh
                            pwh = (torch.view_as_real(P).pow(2).sum(-1) @ (w2i * ho_band)[:, :, None])[..., 0]
                            th = (th * ai_[:, None, None] - 0.5 * (ai_ * ai_)[:, None, None] * pwh[..., None]
                                  if pscale is not None else th - 0.5 * pwh[..., None])
                            scA = torch.zeros((nb, J, Sn), device=dev).index_add_(0, lp, th * saf)
                            scB = torch.zeros((nb, J, Sn), device=dev).index_add_(0, lp, th) - scA
                            del th, pwh
                        else:
                            scA, scB = llA, llB
                        del saf
                    del term, pw
                    pri_ = []                   # the priors on every grid point, added to ll one by one in this
                    if sigma_tilt > 0:          # order (the sums as without the held-out rule's copy, pri)
                        tp_ = S.tilt_prior[p0:p1].to(dev)
                        dt = _tilt_deg(Rc[None] @ S.Mp[p0:p1].to(dev)[:, None]) - tp_[:, None]
                        pri_.append(tilt_log_prior(dt, sigma_tilt).nan_to_num(0)[..., None])
                    if sigma_psi > 0:
                        pp_ = S.psi_prior[p0:p1].to(dev)
                        dp = _psi_deg(Rc[None] @ S.Mp[p0:p1].to(dev)[:, None]) - pp_[:, None]
                        pri_.append(psi_log_prior(dp, sigma_psi, psi_flip).nan_to_num(0)[..., None])
                    if rot0 is not None:
                        dr = rot_change(rot0[p0:p1].to(dev)[:, None], Rc[None] @ S.Mp[p0:p1].to(dev)[:, None], ops)
                        pri_.append(rot_log_prior(dr, sigma_rot).nan_to_num(0)[..., None])
                    if pose0 is not None:       # sigma_angle: the turn from the run's start pose
                        da = pose_angle_deg(pose0[p0:p1].to(dev)[:, None], Rc[None] @ S.Mp[p0:p1].to(dev)[:, None])
                        pri_.append(start_log_prior(da, sigma_angle)[..., None])
                    if sigma_origin_a > 0:      # ... and the origin's distance from its start
                        do_ = (S.off[p0:p1].to(dev)[:, None] + sg[None] - off0[p0:p1].to(dev)[:, None]).norm(dim=-1)
                        pri_.append(start_log_prior(do_, sigma_origin_a)[:, None, :])
                    out_ = None
                    if max_offset_a > 0:
                        o = S.off[p0:p1].to(dev)[:, None] + sg[None] - off0[p0:p1].to(dev)[:, None]
                        out_ = (o.norm(dim=-1) > max_offset_a + 1e-3)[:, None, :]
                    pri = torch.zeros((nb, J, Sn), device=dev) if iset is not None else None
                    for t_ in pri_:
                        ll = ll + t_
                        if pri is not None:
                            pri = pri + t_
                    if out_ is not None:
                        ll = ll.masked_fill(out_, -float("inf"))
                        if pri is not None:
                            pri = pri.masked_fill(out_, -float("inf"))
                    del pri_, out_
                    best = ll.reshape(nb, -1).argmax(1)
                    bj, bs = best // Sn, best % Sn
                    ar = torch.arange(nb, device=dev)
                    keep_ = None
                    if hp_hold:                 # (align_lo_a: no band to search this iteration)
                        bj, bs = torch.full_like(bj, jc), torch.full_like(bs, sc)
                        keep_ = torch.ones(nb, dtype=torch.bool, device=dev)
                    elif iset is not None:      # a move only where the held-out images confirm it
                        g_ = heldout_gain((llA + pri).reshape(nb, -1), (llB + pri).reshape(nb, -1),
                                          scA.reshape(nb, -1), scB.reshape(nb, -1), jc * Sn + sc, both_)
                        ok_ = g_ > 0
                        keep_ = ~ok_
                        bj = torch.where(ok_, bj, torch.full_like(bj, jc))
                        bs = torch.where(ok_, bs, torch.full_like(bs, sc))
                        ho_gain += float(g_.clamp_min(0).sum())
                        ho_n += nb
                        del llA, llB, scA, scB, g_, ok_, both_
                    del pri
                    o_old = S.off[p0:p1].to(dev)
                    Rrel = Rc[bj]
                    o_new = o_old + sg[bs]
                    post = local_posterior(ll, rv_, sg, mk, tf_m) if mk else None
                    if subpixel_rotation:       # parabola along each rotation axis of the grid (psi, x, y) at the best
                        nl_ = 2 * n_local + 1
                        lr_ = ll[ar, :, bs].reshape(nb, nl_, nl_, nl_)               # (psi, x tilt, y tilt)
                        ip_, ix_, iy_ = bj // (nl_ * nl_), (bj // nl_) % nl_, bj % nl_
                        fr = []
                        for ax, ic in ((0, ip_), (1, ix_), (2, iy_)):
                            icl = ic.clamp(1, nl_ - 2)
                            def at_(k):
                                ii = [ip_, ix_, iy_]
                                ii[ax] = k
                                return lr_[ar, ii[0], ii[1], ii[2]]
                            l0, l1, l2 = at_(icl - 1), at_(icl), at_(icl + 1)
                            curv = l0 - 2 * l1 + l2
                            f_ = (0.5 * (l0 - l2) / curv.clamp(max=-1e-9)).clamp(-0.5, 0.5)
                            okp = (ic == icl) & (curv < 0) & torch.isfinite(f_)
                            if keep_ is not None:
                                okp = okp & ~keep_
                            fr.append(torch.where(okp, f_, torch.zeros_like(f_)) * step)
                        # the grid point's rotation Rz(psi) Rx(ax) Ry(ay) with the fractions added to its angles
                        g_ang = (torch.stack([ip_, ix_, iy_], 1).float() - n_local) * step
                        Rf = (ab.rotz((g_ang[:, 0] + fr[0]).cpu())
                              @ _rx_ry((g_ang[:, 1] + fr[1]).cpu(), (g_ang[:, 2] + fr[2]).cpu())).to(dev)
                        Rrel = Rf                   # (marginal_pose map: the support is stored relative to it)
                    if post is not None and marginal_pose == "mean":     # the posterior mean, rotation and origin
                        Rrel = exp_rotvec_deg(post["mean_rot"])
                        o_new = o_old + post["mean_off"]
                    elif subpixel:            # parabola through the 3 log-likelihoods along each axis, where the centre is best
                        lg = ll[ar, bj].reshape(nb, 3, 3, 3)                          # (x, y, z) offsets of sg
                        ix, iy, iz = bs // 9, (bs // 3) % 3, bs % 3
                        for ax, ic in ((0, ix), (1, iy), (2, iz)):
                            if ax == 0:
                                line = lg[ar, :, iy, iz]
                            elif ax == 1:
                                line = lg[ar, ix, :, iz]
                            else:
                                line = lg[ar, ix, iy, :]
                            l0, l1, l2 = line[:, 0], line[:, 1], line[:, 2]
                            curv = l0 - 2 * l1 + l2
                            f_ = (0.5 * (l0 - l2) / curv.clamp(max=-1e-9)).clamp(-0.5, 0.5)
                            okp = (ic == 1) & (curv < 0) & torch.isfinite(f_)
                            if keep_ is not None:   # (a particle the held-out images keep stays exactly)
                                okp = okp & ~keep_
                            o_new[:, ax] += torch.where(okp, f_, torch.zeros_like(f_)) * ds
                    if max_offset_a > 0:    # (the sub-pixel step may not carry it past the limit)
                        o_new = limit_origins(o_new, off0[p0:p1].to(dev), max_offset_a)
                    Mp_new[p0:p1] = (Rrel @ S.Mp[p0:p1].to(dev)).cpu()
                    off_new[p0:p1] = o_new.cpu()
                    if post is not None:    # the support, relative to the pose carried on (D_k Mp, o + dO_s)
                        sup["D"][p0:p1] = (Rc[post["j"]] @ Rrel.transpose(-1, -2)[:, None]).cpu()
                        sup["dO"][p0:p1] = (sg[None] - (o_new - o_old)[:, None]).cpu()
                        sup["w"][p0:p1] = post["w"].cpu()
                        m_sd[p0:p1] = torch.stack([post["sd_rot"], post["sd_off"]], 1).cpu()
                        m_mass[p0:p1], m_ess[p0:p1] = post["mass"].cpu(), post["ess"].cpu()
                    e_c = None
                    if post is not None and marginal_pose == "mean":      # moved: more than half a step
                        tr_ = Rrel.diagonal(dim1=-2, dim2=-1).sum(-1)
                        a_ = torch.rad2deg(torch.arccos(((tr_ - 1) / 2).clamp(-1, 1)))
                        moved += int(((a_ > 0.5 * step) | ((o_new - o_old).norm(dim=-1) > 0.5 * ds)).sum())
                        if do_local:    # local shifts against the model at the origin carried on, not the best point's
                            d_c = (D @ (o_new - o_old - sg[bs])[lp][:, :, None])[:, :, 0]         # (m, 2) Å
                            e_c = torch.exp(-1j * ph * (fxb[None] * d_c[:, 0, None] + fyb[None] * d_c[:, 1, None]))
                    else:
                        moved += int(((bj != jc) | (bs != sc)).sum())
                    del post
                    # residual power at the best pose (noise model) and fit (normalised correlation)
                    ai = torch.arange(i1 - i0, device=dev)
                    mdl0 = P[ai, bj[lp]] * e * E[ai, :, bs[lp]]
                    mdl = w * w * mdl0
                    if pscale is not None:
                        mdl = mdl * ai_[:, None]
                r2 = (x - mdl).abs() ** 2
                rp.index_add_(0, shb, r2.sum(0))
                rc.index_add_(0, shb, (w * w).sum(0))
                cc = torch.zeros(nb, device=dev).index_add_(0, lp, (x.conj() * mdl).real.sum(1))
                xx = torch.zeros(nb, device=dev).index_add_(0, lp, (x.abs() ** 2).sum(1))
                mm = torch.zeros(nb, device=dev).index_add_(0, lp, (mdl.abs() ** 2).sum(1))
                fit[p0:p1] = (cc / (xx.sqrt() * mm.sqrt()).clamp_min(1e-30)).cpu()
                fs_[h, 0].index_add_(0, shb, (x.conj() * mdl).real.sum(0) * hw_fit)    # (this half's images
                fs_[h, 1].index_add_(0, shb, (x.abs() ** 2).sum(0) * hw_fit)           # against its own
                fs_[h, 2].index_add_(0, shb, (mdl.abs() ** 2).sum(0) * hw_fit)         # reference)
                if pscale is not None:          # the scale fit at the best pose, against this half's reference
                    sc_num[p0:p1] = torch.zeros(nb, device=dev).index_add_(
                        0, lp, (x.conj() * mdl0 * isig_sc).real.sum(1)).cpu().double()
                    sc_den[p0:p1] = torch.zeros(nb, device=dev).index_add_(
                        0, lp, (mdl0.abs() ** 2 * (w * w * isig_sc)).sum(1)).cpu().double()
                if do_local:            # each image's cross-correlation with its model near zero shift
                    for c0 in range(0, i1 - i0, 1024):
                        c1 = min(i1 - i0, c0 + 1024)
                        g_ = torch.zeros((c1 - c0, b * (b // 2 + 1)), dtype=torch.complex64, device=dev)
                        if bayes_local:
                            # the shift's log-likelihood: Re conj(P e) x / sigma2 summed over the half plane (isig holds
                            # the kx = 0 column's half weight) is HALF of it (tilt_log_prior); irfft2 'forward' sums
                            # the Hermitian full plane, i.e. twice: the full log-likelihood, the prior's units
                            g_[:, bix] = mdl0[c0:c1].conj() * x[c0:c1] * isig
                            if pscale is not None:     # (a_p Re conj(P e) x)
                                g_[:, bix] *= ai_[c0:c1, None]
                            if e_c is not None:
                                g_[:, bix] *= e_c[c0:c1].conj()
                            cmap = torch.fft.irfft2(g_.reshape(c1 - c0, b, b // 2 + 1), s=(b, b), norm="forward")
                        else:
                            g_[:, bix] = mdl[c0:c1].conj() * x[c0:c1] * isig
                            if e_c is not None:
                                g_[:, bix] *= e_c[c0:c1].conj()
                            cmap = torch.fft.irfft2(g_.reshape(c1 - c0, b, b // 2 + 1), s=(b, b))
                        idx_ = torch.arange(-W_, W_ + 1, device=dev) % b
                        ccw[i0 + c0:i0 + c1] = cmap[:, idx_][:, :, idx_].cpu()
                        del g_, cmap
                if not glob:
                    del P, E, e, w2i, ll
                del x, w, mdl, r2
                mdl0 = e_c = None
        mrec = None
        if mk:                                 # the next reconstruction's pose support
            support = sup
            pose_sd_, origin_sd_ = m_sd[:, 0].clone(), m_sd[:, 1].clone()
            mrec = dict(rot_sd_deg=round(float(m_sd[:, 0].median()), 3), origin_sd_a=round(float(m_sd[:, 1].median()), 3),
                        mass=round(float(m_mass.median()), 4), ess=round(float(m_ess.median()), 2))
            marg_out = dict(pose_sd_deg=pose_sd_, origin_sd_a=origin_sd_, marginal_mass=m_mass.clone())
            marg_rec = mrec
            del sup, m_sd, m_ess
        elif glob:
            support = None                     # (a global search's poses are hard)
        hinfo = None
        turned_ = None
        if hel is not None:
            hinfo = {}
            if glob and n_pol:                 # each filament's segments vote on its polarity
                Mp_pre = Mp_new
                Mp_new, off_new, pinfo = helical_polarity(S, pol_groups, Mp_ref)
                # (segments turned to their filament's polarity: their scale fit and fit were at the other pose)
                turned_ = (Mp_new - Mp_pre).abs().flatten(1).amax(1) > 1e-6
                del Mp_pre
                hinfo["polarity"] = pinfo
                log(f"[tomo helical] polarity: {pinfo['reversed_filaments']} of {pinfo['filaments']} filaments "
                    f"against their traced direction; {pinfo['turned']} segments turned to their filament's")
                del pol_groups
        Q_ = S.Mp.transpose(1, 2) @ Mp_new
        d_ang = torch.rad2deg(torch.arccos(((Q_.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
        d_off = (off_new - S.off).norm(dim=-1)
        S.Mp, S.off = Mp_new, off_new
        if do_local:
            if bayes_local:
                new = tilt_motion(S, ccw, W_ * apix, local_hyper, dev)
                dsh = new - S.ishift
                S.ishift = new
            else:
                dsh = local_shifts(S, ccw, local_radius_a, apix)
                S.ishift += dsh
            moved_u = absorb_local_shifts(S, off0, max_offset_a) if (absorb_within_limit or max_offset_a <= 0) \
                else torch.zeros(1)          # (a job made before absorb_within_limit: skipped under a limit, as then)
            if not (absorb_within_limit or max_offset_a <= 0):
                S.absorb_limited = 0
            mag = S.ishift.norm(dim=1)
            log(f"[tomo 3d] local shifts (radius {local_radius_a:g} Å): change median {float(dsh.norm(dim=1).median()):.2f} Å, "
                f"total median {float(mag.median()):.2f} Å, 90 % {float(mag.quantile(0.9)):.2f} Å; into the origins "
                f"median {float(moved_u.median()):.2f} Å"
                + (f" ({S.absorb_limited:,} cut at max_offset_a {max_offset_a:g} Å)" if S.absorb_limited else ""))
            del ccw
        fit_shells = fs_.cpu()
        del fs_, hw_fit
        if hel is not None:                    # origins along the axis into +-rise / 2 of their start
            S.Mp, S.off, k_w = helical_wrap(S.Mp, S.off, off0, S.half, hel.halves_sym)
            hinfo["wrapped"] = int((k_w != 0).sum())
        if drop_frac > 0:                     # the worst fits of each series out of the next reconstruction
            used = np.ones(n, bool)
            fn = fit.numpy()
            for t_ in np.unique(S.ts):
                k_ = np.flatnonzero(S.ts == t_)
                used[k_[fn[k_] < np.quantile(fn[k_], drop_frac)]] = False
        rec_sw = {}
        nt_ = int(turned_.sum()) if turned_ is not None else 0
        if pscale is not None:                # this search's scales: the next reconstruction's and search's
            if nt_:                           # turned segments: out of the fit (and its medians), their scale kept
                sc_num[turned_], sc_den[turned_] = 0.0, 0.0
            prev_ = pscale
            pscale, scale_info = particle_scales(sc_num, sc_den, S.half)
            if nt_:
                pscale[turned_] = prev_[turned_]
                scale_info["kept_turned"] = nt_
            rec_sw["scale"] = {k_: scale_info[k_] for k_ in ("p05", "median", "p95", "clipped_share")}
            del sc_num, sc_den, prev_
        if use_w:                             # this search's fits: the next reconstruction's weights
            fw_ = fit.numpy().copy()
            if nt_:
                fw_[turned_.numpy()] = np.nan  # (not in their group's median; their weight kept below)
            prev_w = pweight
            pweight, weight_info = particle_weights(fw_, S.ts, S.half)
            if nt_:
                pweight[turned_] = prev_w[turned_] if prev_w is not None else 1.0
                pw_ = pweight.numpy()
                weight_info.update(mean=round(float(pw_.mean()), 4), below_half=round(float((pw_ < 0.5).mean()), 4),
                                   p05=round(float(np.percentile(pw_, 5)), 4), kept_turned=nt_)
            rec_sw["weight"] = {k_: weight_info[k_] for k_ in ("mean", "below_half", "p05")}
        crec = None                           # (the gauge: tomo_gauge.CentreHold, over the next reconstruction's set)
        if hold is not None:
            if hold_when_settled and (it == 0 or glob or not settled):
                hold.reset(S)
            else:
                crec = hold(S, use=used, carry=(off0,))
        refs = None
        sigma2 = noise_update(sigma2, rp, rc)
        frac = _moved_share(moved, n)
        ch = dict(change_deg=round(float(d_ang.median()), 3), change_p90_deg=round(float(d_ang.quantile(0.9)), 3),
                  shift_change_a=round(float(d_off.median()), 3), shift_change_p90_a=round(float(d_off.quantile(0.9)), 3))
        grid = (f"global search every {global_step:g}°" if glob else
                f"step {step:.2f}° / {ds:.2f} Å")
        log(f"[tomo 3d] it {it + 1}/{n_iter}: align {box_a / k_al:.1f} Å, {grid}, pose change "
            f"median {ch['change_deg']:.2f}° (90%: {ch['change_p90_deg']:.1f}°), origin {ch['shift_change_a']:.2f} Å, "
            + ("" if glob else f"{frac * 100:.0f}% off the grid centre, " if iset is None else
               f"{frac * 100:.0f}% moved where the held-out images confirm it (gain {ho_gain:,.0f}), ")
            + f"fit {float(fit.mean()):.4f}"
            + (f", scale 5 / 50 / 95 % {scale_info['p05']:.2f} / {scale_info['median']:.2f} / {scale_info['p95']:.2f}"
               if "scale" in rec_sw else "")
            + (f", weight mean {weight_info['mean']:.2f}" if "weight" in rec_sw else "")
            + (f", centre {'held' if crec['held'] else 'drift'} {_centre_text(crec['drift_a'])}" if crec else "")
            + (f"; posterior sd {mrec['rot_sd_deg']:.2f}° / {mrec['origin_sd_a']:.2f} Å, support of {mk} rotations "
               f"holds {mrec['mass'] * 100:.0f} %, {mrec['ess']:.1f} grid points effective" if mrec else "")
            + f" ({since(t0):.1f} s)")
        history.append(dict(it=it + 1, align_res=round(box_a / k_al, 3), box=int(b), step=round(global_step if glob else step, 3),
                            **({"global": True} if glob else {}), moved=round(frac, 4),
                            **({"heldout_gain": round(ho_gain, 2)} if iset is not None and not glob else {}),
                            **({"local_reg": lr_rec} if lr_rec else {}), **({"helical": hinfo} if hinfo else {}),
                            **({"centre": crec} if crec else {}), **({"marginal": mrec} if mrec else {}),
                            **rec_sw, **ch))
        if glob or hp_hold:        # the local step schedule starts after the global iterations (and once the
            continue               # band reaches past align_lo_a)
        at_min = step <= step_min * 1.001
        # local motion starts at the middle iteration: poses that settle before it must not end the run, or the
        # asked-for local shifts are never made (EMPIAR-11983 bin 1 from a converged start: settled after 5 of 10,
        # local_radius_a 500 did nothing and the map was the plain run's to 4 digits); two local iterations at least
        local_wait = local_radius_a > 0 and not glob and it + 1 < n_iter // 2 + 2
        in_lock = hel is not None and bool(hel.lock_iters) and it + 1 <= hel.lock_iters   # (the next map joined)
        if at_min and settled and frac < 0.15 and it + 1 < n_iter and not local_wait and not in_lock:
            converged = True
            log(f"[tomo 3d] poses converged at the finest step ({step_min:g}°) after {it + 1} of {n_iter} iterations")
        settled = settled or frac < 0.3
        if settled:
            step = max(step_min, step / 2)
    h1, h2 = vols[0].real(), vols[1].real()
    if fsc is not None and cur_mask is None:
        # ended in the sphere (mask none, or the auto mask failed): the reported curve and the map's weighting from
        # the sphere FSC corrected by phase randomisation - its edge across density correlates the halves
        fsc = ab.corrected_masked_fsc(h1, h2, fsc_sphere(b, diam, apix, dev, edge_apix=apix_s))
        fsc[int(kmax_used) + 1:] = 0
    avg = ab.Volume(b, dev, pad=pad, ft=0.5 * (vols[0].ft + vols[1].ft), pre=vols[0].pre, grid_correct=grid_correct)
    if fsc is not None and not wiener:          # (Wiener-solved halves already hold the FSC weighting)
        fw = fsc.clone()
        fw[int(k_band) + 1:] = 0                # the map as before: the noise past the iterations' band left out
        avg.filter_shells(torch.sqrt((2 * fw / (1 + fw)).clamp(0, 1).nan_to_num(0)))
    elif kmax_used > k_band:                    # no FSC (halves joined at the end; the lock is capped at n_iter - 2,
        # so not reached from refine's own settings): the plain mean, still cut at the iterations' band
        avg.filter_shells((torch.arange(b, device=dev) <= int(k_band)).float())
    mp = avg.real().nan_to_num(0)
    res_align = res                             # (the last alignment control's resolution, tomo_denovo's next start)
    res = ab.resolution_from_fsc(fsc, box_a) if fsc is not None else res    # reported (maputil.FSC_RULE)
    log(f"[tomo 3d] final resolution {res:.2f} Å (FSC 0.143, "
        f"{'solvent mask, corrected' if cur_mask is not None else 'soft sphere, corrected'}) after {len(history)} iterations "
        f"({since(t0):.1f} s)")
    refine.last_used = np.ones(n, bool) if used is None else used
    if hel is not None:
        rm_, wm_ = record_symmetry(hel.halves_sym)
        hel_rec.update(halves_sym=[[round(float(r_), 5), round(float(w_), 5)] for r_, w_ in hel.halves_sym],
                       rise_a=round(rm_, 5), twist_deg=round(wm_, 5), sym=hel.sym,
                       z_percentage=hel.z_percentage, outer_diameter_a=round(2 * (hel.outer_a or 0.45 * box_a), 1),
                       inner_diameter_a=round(2 * hel.inner_a, 1), search=bool(hel.search),
                       at_bound=list(hel.at_bound), **({"lock": dict(hel.lock_record)} if hel.lock_record else {}),
                       **({"axis": hel.axis_record} if getattr(hel, "axis_record", None) else {}))
        hel_rec["iterations"] = [dict(it=r_["it"], **r_["helical"]) for r_ in history if r_.get("helical")]
    return dict(contrast=contrast, helical=hel_rec, helical_run=hel is not None, ref_mask=hel_ref_mask, map=mp, halves=(h1, h2), fsc=fsc, res=res, res_align=res_align, mask=cur_mask, sphere=sphere, history=history, fit=fit,
                fit_shells=fit_shells, A_start=A_start, b=b, apix=apix, sigma2=sigma2, mask_given=isinstance(solvent_mask, torch.Tensor),
                k_band=float(k_band), kmax_final=float(kmax_used),
                **({"box_auto": dict(boxes=[int(r_.get("box", b)) for r_ in history],
                                     rec_boxes=[int(r_["rec_box"]) for r_ in history if "rec_box" in r_],
                                     stacks_box=int(S.c), stacks_apix=box_a / S.c)} if box_auto else {}),
                centre_hold=None if hold is None else hold.record(),
                **({"particle_scale": pscale, "particle_scale_info": scale_info} if particle_scale else {}),
                **({"particle_weight": pweight, "particle_weight_info": weight_info} if use_w else {}),
                **(dict(marg_out, marginal=dict(
                    rotations=int(marg), pose=marginal_pose, temperature=round(2.0 / tf_m, 3),
                    **(marg_rec or {})))
                   if marg_out is not None else {}))


def _centre_text(d) -> str:
    """Two halves' (x, y, z) moves (Å) for the iteration log."""
    return " / ".join("(" + ", ".join(f"{x:+.2f}" for x in h_) + ") Å" for h_ in d)
