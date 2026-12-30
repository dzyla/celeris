# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging on 2D tilt stacks (TomoExtract, RELION 5 pseudo-subtomograms): reconstruction at the
particles' poses (TomoReconstructParticle) and gold-standard local refinement of the poses (TomoRefine3D), every
tilt image of a particle scored jointly.

Geometry. Particle p (TomoExtract: position X, subtomogram matrix Ms = matrices(sub angles), particle matrix
Mp = matrices(rot, tilt, psi); Ms Mp maps the map's frame into the tomogram) is seen in tilt t (A_t: tomogram ->
tilt image, tomo_io) at the composite orientation C = A_t Ms Mp, in abinitio's convention (image = C @ map; the
image frequency k samples the map's spectrum at C^T k). A refined origin o (Å, subtomogram frame, RELION
rlnOriginX/Y/ZAngst) puts the particle at X - Ms o, so in tilt t its image is shifted by t = -[A_t Ms o]_xy from the
stack centre (abinitio's model shift: image = shift_t(projection)). The search perturbs Mp in the subtomogram frame
(Mp <- R Mp, R a small rotation) and o by a 3D grid: one pose per particle for all its tilts.

Weights. The images are premultiplied (TomoExtract, RELION 5): x = w^2 P + w n, w = CTF x dose weight x scale of the
tilt at the particle's depth, P the projection, n noise of power sigma2(k). Hence
    reconstruction   num += x at C (shifted by -t), den += w^2         (RELION: premultiplied data, CTF^2 weights)
    likelihood       ll = sum_t sum_k [Re(conj(x) e_t P) - w^2 |P|^2 / 2] / sigma2(k)
                     (the Gaussian -|x - w^2 e_t P|^2 / (2 w^2 sigma2) up to a constant)
    noise            sigma2(k) = sum |x - w^2 e_t P|^2 / sum w^2 per shell at the best poses (at the start: sum |x|^2 /
                     sum w^2, the images being mostly noise)
so a high tilt or a CTF zero, whose w is small, weighs little in both.

Reconstruction: abinitio.Volume (2x padded, trilinear insertion into half-grid accumulators), symmetry by resampling
the accumulators once (Volume.symmetrize), half maps solved with a small regulariser (abinitio._regularise_solve),
FSC between the halves in the soft particle sphere or, below 15 Å, in an automatic solvent mask with phase
randomisation (abinitio.corrected_masked_fsc). References: each half's map times sqrt(2 FSC / (1 + FSC)), low-passed
a little beyond the current resolution and masked; a half's particles only ever meet their own half's map.

Jobs (jobs/NNN_<type>_*/): half1_unfil.mrc, half2_unfil.mrc, map.mrc (FSC-weighted, solvent-masked), map_nomask.mrc,
mask.mrc (the last iteration's mask; with mask auto the headline FSC is in fsc_mask.mrc, made from the whole map, the
last iteration's curve in fsc.json as "iteration_mask"), fsc.png / fsc.json and the other refinement figures
(jobs.refinement_report), poses/ (ShardedTable keyed
by series: uid, rot, tilt, psi, origin_x_a, origin_y_a, origin_z_a (RELION origins), half, fit, used), picks/ (the
refined positions X - Ms o and angles, TomoPick's columns: a TomoExtract job re-extracts from them, e.g. at a finer
binning), ishifts/ (local motion: per tilt image of a particle (uid, tilt_uid) its own shift dx_a, dy_a, added to its
model shift; carried on by later refinements of the same stacks), tilt_series.json + tilts/, relion/particles.star (the
extraction's stacks with the refined poses).

RELION 5 tutorial (HIV-1 dGag, C6, scripts/tomo_refine_eval.py): reconstruction at RELION's Refine3D/job015 poses
5.49 Å (RELION 5.486); our refinement of job015's start at bin 2 at Nyquist (5.4 Å) with a higher FSC than RELION's
poses at every shell; bin 1 after TomoCtfRefine + TomoPolish and local motion 4.14 Å, leaving out the worst-fitting
20 % (drop_frac) 4.03 Å.
"""
from __future__ import annotations

import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import abinitio as ab, scratch
from . import gpu
from .clock import since
from .engine import TWO_PI, Optics, ctf_2d, freqs, gpu_free, release_cache
from .jobspec import params_of, settings_of
from .project import logged
from .tomo_gauge import CentreHold
from .tomo_refine_set import (_drop_stacks, _fft_size, _host_room, _image_batch, _insert_support, _lineage,
    _MappedImages, _matrices, _mem_available, _n_shells, _rebox, _regrid_mask, _reserve_host, auto_box,
    AUTO_BOX_MARGIN, backproject, CROSS_HALF_FRAC, CROSS_HALF_WARN, extraction_of, filament_lineage, fsc_sphere,
    half_fsc, MAP_JOBS, MAX_OPEN_STACKS, object_spacing, POSE_JOBS, poses_scales, read_poses, reconstruct_halves,
    refined_pose_job, scales_ignored, sphere_for, template_picks, tomo_duplicate_distance, TomoSet)  # noqa: F401
from .tomo_refine_terms import (_fit_record, _global_best, _global_chunk, _grid_bytes, _noise_start, _note_axis,
    _parabola, _psi_deg, _rx_ry, _shift_window, _tilt_deg, _window_correlation, absorb_local_shifts, apply_axis,
    AXIS_AGREE_DEG, AXIS_AGREE_PX, AXIS_MAX_DEG, AXIS_MAX_FRAC, AXIS_MIN_GAIN, AXIS_MIN_GAIN_FRAC, band_of,
    CONTRAST_Z, exp_rotvec_deg, FINAL_TO_NYQUIST, fit_helical_axis, fourier_crop, GLOBAL_BATCH_ROTATIONS,
    global_limit_a, global_rotations, GLOBAL_WINDOW, half_maps_at, half_offset_a, heldout_gain, heldout_split,
    helical_impose, helical_polarity, helical_wrap, limit_origins, local_posterior, local_shifts, move_poses,
    noise_update, own_half_references, particle_scales, particle_weights, place_axis, pose_angle_deg, psi_log_prior,
    PWEIGHT_AT_MEDIAN, PWEIGHT_CENTRE_Z, PWEIGHT_MIN_GROUP, references_from_halves, refined_positions, rot_change,
    rot_log_prior, rotvec_deg, SCALE_RANGE, SCALE_TAU_MIN, scale_to_data, spin_range, START_CC_WARN, start_log_prior,
    start_scale, tilt_log_prior, tilt_motion, tilt_slots)  # noqa: F401
from .tomo_refine_run import _centre_text, refine  # noqa: F401
from .tomo_refine_out import (_fallback_labels, _finish_relion, _mask_usable, _relion_from_poses, _working_box_record,
    cross_half_close, earlier_low_fit, export_relion, left_out_rows, objects_in_both_halves, save_poses, scale_record,
    working_resolution, write_outputs, write_relion)  # noqa: F401


# ------------------------------------------------------------------------------------------------ jobs
@dataclass
class TomoReconstructParticleSettings:
    VERSION: ClassVar[int] = 2          # 2: the mask setting (version-1 jobs: "auto", the mask they were made with)
    sym: str = "C1"                     # point-group symmetry imposed on the reconstruction (Cn, Dn, T, O, I)
    max_res_a: float = 0.0              # reconstruct to this resolution (Å; 0: Nyquist of the stacks)
    diameter_a: float = 0.0             # particle diameter for the FSC's soft sphere (Å; 0: 0.8 x the box)
    classes: tuple = ()                 # stacks from a TomoClass3D: only the particles of these 1-based classes (empty:
                                        # all; "job:class" from the classification's gallery)
    keep_duplicates: bool = False       # expert override: keep particles closer than the duplicate distance in one
                                        # tilt series (counted and logged; pairs in different half sets inflate the FSC)
    mask: str = "auto"                  # the mask of the FSC (headline) and of map.mrc: "auto" (made from the map,
                                        # widened when it cuts the particle - masking.checked_auto_mask; at a helical
                                        # refinement's poses or with helical_rise_a: the helical tube mask), "none"
                                        # (the soft particle sphere), or a MaskCreate job / .mrc path (resampled to the
                                        # map; a mask that cuts the particle is kept, with a warning)
    helical_rise_a: float = 0.0         # helical (filament segments): the rise per subunit (Å); 0: off. The map's z axis is
                                        # the helical axis (TomoPick filament picks: along the traced filament); the screw
                                        # symmetry is imposed on each half map (helical.symmetrize_helical, real space).
                                        # The symmetry is the user's: never found or guessed by the job
    helical_twist_deg: float = 0.0      # ... the twist per subunit (deg; > 0 right-handed, RELION's sign): it fixes the hand
    helical_sym: str = "C1"             # ... point group about the helical axis (Cn, Dn); sym stays C1
    helical_z_percentage: float = 0.3   # ... central part of the box the symmetry is imposed from, also the length of the
                                        # FSC / final-map mask
    helical_outer_a: float = 0.0        # ... the filament's outer diameter (Å) for the cylinder masks (0: the TomoPick
                                        # job's filament width, else the particle diameter, else 0.9 x the box)
    helical_inner_a: float = 0.0        # ... the inner diameter (Å) of a hollow tube's lumen, left out of the masks; 0: none
    helical_search: bool = False        # ... refine the rise and twist (helical.refine_symmetry): each half on its own
                                        # unsymmetrised map, within the bounds below
    helical_rise_min_a: float = 0.0     # ... the rise search's bounds (Å)
    helical_rise_max_a: float = 0.0     # 0: the start's rise -3 % / +3 % (helical.BOUND_RISE_FRAC)
    helical_twist_min_deg: float = 0.0  # ... the twist search's bounds (deg); both
    helical_twist_max_deg: float = 0.0  # 0: the start's twist -3 / +3 deg (helical.BOUND_TWIST_DEG); one at 0 beside a
                                        # given one: its default, but never past 0 deg (0 is then the bound)
    helical_search_rise_frac: float = 0.02   # ... each search's window about the last values: rise +- this fraction
                                        # (0: the rise held), twist +- helical_search_twist_deg (an exhaustive grid,
                                        # then finer about its best), clipped to the bounds above
    helical_search_twist_deg: float = 1.0   # ... the twist window of each search (deg; see above)
    helical_axis_fit: bool = True       # ... the start's helical axis fitted before the screw is imposed: tilt and
                                        # offset of each half map's axis by the screw's own symmetry correlation
                                        # (helical.align_axis; on the joined map while the halves are joined), map and
                                        # poses moved together (fit_helical_axis); a C1 map's axis 2° off z cost every
                                        # screw 0.04 - 0.08 in cross-validated FSC
    helical_axis_screw: str = ""        # ... "rise / twist" (Å, deg) whose symmetry places the axis (e.g. the groove
                                        # alone, "85 / 0": shared by every lattice on that groove); empty: each half's
                                        # own rise / twist
    helical_hypotheses: str = ""        # ... more helical symmetries compared at these poses, "rise / twist [/ sym]; ..."
                                        # (Å, deg): each imposed on both half maps, scored (symmetry score of each half's
                                        # unsymmetrised map, half-map FSC in the helical mask) beside the rise / twist
                                        # above - which alone makes the job's map. Nothing is chosen for the user
    helical_scan_twist: str = ""        # ... twists to compare at helical_rise_a: "first:last:step" (deg), e.g.
                                        # "20:40:0.5"; with helical_scan_rise every pair
    helical_scan_rise: str = ""         # ... rises to compare: "first:last:step" (Å); empty: helical_rise_a
    helical_scan_hands: str = "both"    # ... both: every compared twist also with the other sign (the other hand);
                                        # given: as typed
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one
    scratch: str = "auto"               # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                        # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        out = dict(params)
        if from_version < 2:
            out.setdefault("mask", "auto")
        return out


def _local_hyper(s):
    """TomoRefine3D's bayesian local motion priors (bayesmotion.Hyper) from its settings."""
    if getattr(s, "local_motion", "neighbours") not in ("neighbours", "bayesian"):
        raise ValueError(f"local_motion must be neighbours or bayesian, not {s.local_motion!r}")
    from . import bayesmotion as bm
    return bm.Hyper(float(s.local_sigma_vel), float(s.local_sigma_div), float(s.local_sigma_acc))


@dataclass
class TomoRefine3DSettings:
    VERSION: ClassVar[int] = 7          # 2: box_mode (older jobs: "full"), 4: hold_centre (older: off), 5:
                                        # absorb_within_limit (older: off), 6: particle_scale / particle_weight
                                        # (older: off); every migrate clause tests the key (a version number
                                        # alone does not say which fields a job has); 7: the within-half
                                        # ref_denmod (refdenmod.old_job_note: older jobs say so in their summary)
    sym: str = "C1"                     # point-group symmetry, the user's choice (Cn, Dn, T, O, I)
    scratch: str = "auto"               # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                        # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting
    n_iter: int = 10                    # iterations of local pose search (fewer when the poses converge)
    res_start_a: float = 20.0           # first alignment resolution (Å): the reference is low-passed to it
    max_res_a: float = 0.0              # finest resolution loaded (Å), a working box with Nyquist there for the whole
                                        # run, maps at that pixel size; 0: the box box_mode sets
    box_mode: str = "auto"              # the working box with max_res_a 0: auto (auto_box) - the iterations' box has
                                        # its Nyquist 1.5 x each iteration's band (~2 x the resolution's frequency + 9
                                        # shells), grown as the resolution improves, at most the stacks' box; the last
                                        # reconstruction (FSC, maps) on the stacks' box (summary working_box). A 481 Å
                                        # box at 13.4 Å: 162 px (2.97 Å/px) instead of 224. full: the stacks' box
                                        # throughout (jobs made before settings version 2)
    step_start_deg: float = 0.0         # first angular step (deg; 0: res_start / diameter in radians, at least 1)
    min_step_deg: float = 0.5           # finest angular step (deg)
    n_local: int = 1                    # search grid half-width in steps (1: 3 x 3 x 3 rotations, 3 x 3 x 3 origins)
    marginalize: int = 0                # pose marginalisation (refine marginalize): each particle's images inserted at
                                        # this many rotations of its local grid with the most posterior mass,
                                        # each with all its origins, weighted by the posterior (softmax of the score
                                        # summed over its tilts, T = 2 as Refine3D's), instead of at the best grid
                                        # point; 27 = the whole 3 x 3 x 3 x 27 grid (n_local 1). 0: off. Measured
                                        # (half-map FSC 0.143, interpolated, in a fixed mask): a tube set refined from
                                        # another program's poses (start 8.94 A, hard search 9.38 A / origins moved
                                        # 7.4 A median) 27 + mean 9.31 A (origins 3.3 A, rotations 3.5 vs 4.4 deg), 27
                                        # + map 9.29 A (second mask 9.42 vs 8.73 A), 4 + mean 9.37 A, the untempered
                                        # posterior (T 1, CELERIS_LL_FULL=1) 9.29 A (8.89 A), 27 + mean with
                                        # the step from 0.25 deg 9.84 A (second mask 8.58 A); from our own 9.91 A
                                        # start 9.93 A; HIV CA (RELION's mask, 4.5-3.5 A mean FSC 0.196 hard) mean
                                        # 0.175, map 0.204; 2.4-2.7 x the hard search's time per iteration (27; 4:
                                        # 1.2 x). Neither pose rule holds a good start: off
    marginal_pose: str = "mean"         # ... the pose carried on and written: "mean" (the posterior mean over the
                                        # grid; the step halves once < 30 % move more than half a step) or "map" (the
                                        # best grid point, as without marginalisation). Poses columns pose_sd_deg /
                                        # origin_sd_a (the posterior's width) and marginal_mass
    global_iters: int = 0               # first iterations searched exhaustively (a start without poses: sphere / blob
                                        # picks): every in-plane angle about the map's z axis (360 / n for Cn), axis
                                        # directions within global_cone_deg, origins within global_offset_a; 0: local
                                        # search only
    global_step_deg: float = 7.5        # ... angular step of that search (deg; HEALPix order 2: 7.5)
    global_cone_deg: float = 30.0       # ... axis directions within this angle of the picks' axis (deg; 180: all)
    global_offset_a: float = 0.0        # ... origins within this distance (Å; 0: two steps of a quarter of the band)
    join_halves_a: float = 0.0          # both halves' references share their average at resolutions coarser than this
                                        # (Å): needed from a featureless start, where
                                        # the halves otherwise settle on different phases of a lattice; 0: off
    denovo_starts: int = 1              # from picks without poses (no reference, global_iters > 0): this many short
                                        # starts on denovo_particles particles, each from its own random in-plane
                                        # angles; each half set takes as its reference of the run on all
                                        # particles its half map of the start its own particles fit best
                                        # (per-shell fit from join_halves_a to 2.2 pixels, tomo_denovo); 1: one
                                        # start, the run as before
    denovo_particles: int = 5000        # ... particles of each start (one random subset, the same for all starts; at
                                        # most n / denovo_starts, so the starts together see the particles once)
    seed: int = 0                       # ... random subset and in-plane start angles of the starts
    half_start: bool = False            # each half set starts from its own half map of the reference job (keeps each half
                                        # set's own map: a TomoRefine3D / TomoReconstructParticle whose half sets these
                                        # particles keep, >= 90 % of them found there; low-passed to res_start_a), not
                                        # both from its merged map - a refinement continued from an earlier one. A Live
                                        # refinement's later rounds always start from their own half maps
    diameter_a: float = 0.0             # particle diameter for the soft sphere (Å; 0: 0.8 x the box)
    mask: str = "auto"                  # solvent mask: "auto" (made from the map every iteration below 15 Å), "none"
                                        # (the soft sphere), or a MaskCreate job / .mrc path (fixed)
    sigma_tilt_deg: float = 0.0         # prior on the particle tilt about its tilt prior (deg; the
                                        # surface normal of sphere / template picks): a Gaussian of this sigma against
                                        # the exact likelihood (tilt_log_prior); 0: none
    sigma_psi_deg: float = 0.0          # prior on the particle psi about its psi prior (deg): with
                                        # sigma_tilt_deg it keeps a filament segment's helical axis near the traced
                                        # direction (TomoPick filament: tilt prior 90, psi prior 0); 0: none
    psi_flip: bool = True               # the psi prior allows psi + 180 too (a traced filament's polarity is unknown;
                                        # rlnAnglePsiFlipRatio 0.5); off: one polarity
    sigma_rot_deg: float = 0.0          # prior on the particle's turn about the map's z axis (rot) since its start
                                        # pose (deg; rot_change: measured on the move, so defined at any tilt; modulo
                                        # the symmetry's in-plane copies): helical sub-particles keep their element
                                        # instead of sliding round the tube; not in helical refinements; 0: none
    max_offset_a: float = 0.0           # origins at most this far from their start (Å; 0: no limit); with local
                                        # motion the rigid part of the per-image shifts goes into the origin up to
                                        # this limit and the rest is rejected (absorb_local_shifts)
    step_rule: str = "moved"            # what moves a particle and halves the local step: "moved" - every particle
                                        # takes its best grid point, the step halves once < 30 % are off the grid
                                        # centre; "heldout" - each particle's tilt images split in two by dose rank,
                                        # each set's best point scored on the other set, and a particle moves only
                                        # when that held-out gain is positive (else it keeps its pose); the step
                                        # halves once < 30 % move so, the run ends at min_step_deg below 15 %
    heldout_from_a: float = 0.0         # ... step_rule heldout: the held-out gain scored only on the alignment band's
                                        # shells finer than this (Å; 0: the whole band, as while the band ends coarser
                                        # than it). The search uses the whole band
    sigma_angle_deg: float = 0.0        # prior on each particle's turn away from its pose at the start of the run
                                        # (deg; Gaussian in the angle of the turn, at the score's scale as the tilt
                                        # prior); local iterations, not helical refinements nor with global_iters;
                                        # 0: none
    sigma_origin_a: float = 0.0         # prior on each particle's origin away from its start (Å; Gaussian in the
                                        # distance, as sigma_angle_deg); 0: none (max_offset_a is the hard limit)
    align_lo_a: float = 0.0             # the local search's band starts at this resolution (Å): a high-pass of the
                                        # alignment band (the search, fit, particle scales and local motion on it;
                                        # the noise model's coarser shells keep their values; the references and FSC
                                        # as before); while the band ends coarser than it the poses are kept (no local
                                        # motion); 0: from the box's first shell
    subpixel_rotation: bool = False     # the best rotation refined between grid points: a parabola through the three
                                        # scores along each of the grid's rotation axes where the best is inside the
                                        # grid along it (as the origins' sub-pixel step)
    absorb_within_limit: bool = True    # with max_offset_a > 0 the local shifts' rigid part still goes into the
                                        # origins, clamped to the limit (jobs made before settings version 5: off -
                                        # under a limit the shifts stayed per image, as they ran then)
    hold_centre: bool = True            # keep the map where it starts in its box: after every search each half set's
                                        # mean particle centre (map frame, along the axes the symmetry leaves free -
                                        # C1 all three, Cn its axis, Dn / T / O / I none) is moved back to its start,
                                        # so the next half maps are made where the last ones were (tomo_gauge). The
                                        # mean is a translation the data cannot fix; without the hold a tube set's
                                        # map slid 0.7 - 0.9 Å a refinement along the spike axis, off a fixed mask.
                                        # A start map from elsewhere: held once the poses settle (the particles
                                        # register to it first); not in helical refinements (the screw holds it).
                                        # Off: jobs made before settings version 4
    local_radius_a: float = 0.0         # local motion: from the middle iteration on, each tilt image's own 2D shift from
                                        # the cross-correlations of the particles within this radius (Å) in that tilt
                                        # (same half set); 0: off
    local_motion: str = "neighbours"    # local motion's model: "neighbours" (the Gaussian-weighted sum of the
                                        # neighbours' cross-correlations per tilt) or "bayesian" (Bayesian polishing's
                                        # prior, bayesmotion.solve_tilts: one 3D trajectory per particle over the tilts in
                                        # dose order, a GP over the particles of each series and half set, an
                                        # acceleration prior). Bayesian not measured on real tomograms
    local_sigma_vel: float = 0.2        # bayesian: velocity prior (Å per e/Å^2; RELION tomo's s_vel)
    local_sigma_div: float = 5000.0     # bayesian: correlation distance of neighbours' motion (Å; RELION's s_div)
    local_sigma_acc: float = 2.0        # bayesian: acceleration prior (Å per e/Å^2; RELION's s_acc)
    drop_frac: float = 0.0              # share of each tilt series' worst-fitting particles left out of the
                                        # reconstructions (re-scored every iteration); 0: all
    particle_scale: bool = False        # an amplitude scale per particle, shared by all its tilts (ice thickness,
                                        # depth and local contrast differ between particles; per-tilt scales are
                                        # TomoCtfRefine's): after every search fitted by least squares over the
                                        # particle's tilts in the alignment band at its best pose against its own
                                        # half's reference, per half set divided by the median, shrunk toward 1 by
                                        # its variance (few / noisy tilts), clipped to 0.2 - 5 (particle_scales);
                                        # used in every search (a cross - a^2 w^2 |P|^2 / 2) and reconstruction
                                        # (a x, a^2 w^2). Poses table column particle_scale, summary, figure
                                        # particle_scale.png. Refine3D's particle_scale for subtomograms. HIV CA
                                        # bin 1 (RELION 5 tutorial, 24,598 particles, C6, from 025's poses at its
                                        # settings, one run per arm; RELION's mask_fsc.mrc after alignment onto
                                        # RELION's map; 5L93 docked once into RELION's map, mean map-model FSC in
                                        # the model mask): off 4.11 A, half-map FSC 4.5-3.5 A 0.089, map-model
                                        # 4.5-3.5 A 0.224 / 6-4 A 0.454; on 3.87 A, 0.224, 0.342 / 0.576 (drop_frac
                                        # 0.2: 4.05 A, 0.123, 0.255 / 0.487); 1.23x the time. Scales bimodal in
                                        # every series (5 / 50 / 95 % 0.62 / 1.00 / 2.55; a low-fit group near
                                        # 0.8, a high-fit group near 2.2; rank r with the fit 0.85). Off by default:
                                        # measured on one data set. Read back (TomoSet.load): TomoReconstructParticle at these
                                        # poses applies them (poses_scales: this job's map again), a refinement
                                        # continued from them starts from them when on; TomoClass3D, ModeMaps (of
                                        # an existing tilt-stack Modes3D job) and the tilt fits log
                                        # that they do not apply them
    particle_weight: str = "off"        # "fit": every reconstruction weights each particle by a logistic of its
                                        # fit's robust z within its tilt series and half set (the normalised
                                        # correlation drop_frac ranks by; 0.5 one robust sd below the median, 0.95
                                        # at the median, 0.05 two sd below; nothing weighted up): a soft drop_frac
                                        # (particle_weights). Poses column particle_weight. "off": every particle 1.
                                        # HIV CA (as particle_scale) with particle_scale: 3.81 A, half-map 0.244,
                                        # map-model 0.350 / 0.583 vs 3.87 A, 0.224, 0.342 / 0.576 without it (one
                                        # run each; mean weight 0.87, 5 % below 0.5): within run-to-run noise, off
    ref_denmod: bool = True             # "RefineX" (Refine3D ref_denmod): each half set's alignment reference
                                        # density-modified every iteration from that half's own data
                                        # (denmod.reference_prior -> refdenmod.refine_half: its noise from two groups of
                                        # its own particles at the global per-shell FSC level); the reconstructions and
                                        # their FSC are the images' as always. HIV CA bin 1 (083 stacks, 072 start, C6,
                                        # RELION's alignment mask, 5L93 docked once, 4.5-3.5 Å model-mask mean, one run):
                                        # on 0.504 (off 0.467 in an earlier refinement from the same start). On by
                                        # default
    ref_denmod_from_a: float = 6.0      # ... once the refinement is finer than this (Å)
    local_reg: bool = False             # local regularisation of the references (Refine3D local_reg, localreg.py): each
                                        # half's reference weighted band by band and region by region by its local SNR
                                        # from that half's own map, below 15 Å. HIV CA bin 1 (as ref_denmod): 0.467 ->
                                        # 0.482 alone: off
    wiener: float = 0.0                 # > 0: half maps solved with the previous iteration's FSC as the Wiener / MAP
                                        # regulariser (Scheres 2012a's tau2 with this fudge factor, 1 = as published)
                                        # instead of a fixed 2 % of each shell's mean weight. HIV CA bin 1 (as
                                        # ref_denmod): 1.0 -> 0.373 (with ref_denmod 0.405); its poses through the plain
                                        # solver 0.462: the Wiener-solved map itself is worse, while its half-map FSC in
                                        # RELION's mask reads Nyquist (2.70 Å): off
    duplicate_distance_a: float = 0.0   # duplicates: of particles whose centres are closer than this (Å) in one tilt
                                        # series only the best-fitting is used (before the refinement) and passed on
                                        # (after it: poses, picks). 0: 0.15 x the particle diameter, or half the
                                        # particles' spacing on their spheres, surfaces or filaments when that is less
    invert_reference: bool = False      # the reference has the matter dark (an average of a tomogram that was not
                                        # inverted): its contrast is turned. Off: a map has the matter white (EMDB,
                                        # RELION, Celeris maps), as TomoExtract's stacks (invert on; dark stacks turn it
                                        # by themselves). The images do not decide it at the start: at the picks' poses
                                        # the reference's scale is noise (EMPIAR-10164: z +2.4, sign changing between
                                        # runs), and an inverted start gave a wrong map (vs EMD-4015 -0.42 vs +0.49)
    keep_duplicates: bool = False       # expert override: keep the duplicates (counted and logged; pairs in different
                                        # half sets inflate the FSC)
    classes: tuple = ()                 # stacks from a TomoClass3D: only the particles of these 1-based classes (empty:
                                        # all; "job:class" from the classification's gallery)
    reference_map: str = ""             # start from this map (.mrc) instead of the reference job's (low-passed to
                                        # res_start_a); neither: the half maps at the particles' poses
    sharpen: bool = True                # sharpen the final half maps with the job's own mask (+ local resolution)
    local_res: bool = True              # ... including the local resolution (as Refine3D; localres.mrc, colour by it)
    mtf: str = ""                       # ... detector MTF (RELION .star, "auto", "ideal"); empty: none
    mtf_apix: float = 0.0               # ... the pixel size (Å) the MTF refers to (0: the map's)
    helical_rise_a: float = 0.0         # helical (filament segments): the rise per subunit (Å); 0: off. The map's z axis is
                                        # the helical axis (TomoPick filament picks: along the traced filament); the screw
                                        # symmetry is imposed on each half map (helical.symmetrize_helical, real space).
                                        # The symmetry is the user's: never found or guessed by the job
    helical_twist_deg: float = 0.0      # ... the twist per subunit (deg; > 0 right-handed, RELION's sign): it fixes the hand
    helical_sym: str = "C1"             # ... point group about the helical axis (Cn, Dn); sym stays C1
    helical_z_percentage: float = 0.3   # ... central part of the box the symmetry is imposed from, also the length of the
                                        # FSC / final-map mask
    helical_outer_a: float = 0.0        # ... the filament's outer diameter (Å) for the cylinder masks (0: the TomoPick
                                        # job's filament width, else the particle diameter, else 0.9 x the box)
    helical_inner_a: float = 0.0        # ... the inner diameter (Å) of a hollow tube's lumen, left out of the masks; 0: none
    helical_search: bool = False        # ... refine the rise and twist (helical.refine_symmetry): each half on its own
                                        # unsymmetrised map, within the bounds below
    helical_rise_min_a: float = 0.0     # ... the rise search's bounds (Å)
    helical_rise_max_a: float = 0.0     # 0: the start's rise -3 % / +3 % (helical.BOUND_RISE_FRAC)
    helical_twist_min_deg: float = 0.0  # ... the twist search's bounds (deg); both
    helical_twist_max_deg: float = 0.0  # 0: the start's twist -3 / +3 deg (helical.BOUND_TWIST_DEG); one at 0 beside a
                                        # given one: its default, but never past 0 deg (0 is then the bound)
    helical_search_rise_frac: float = 0.02   # ... each search's window about the last values: rise +- this fraction
                                        # (0: the rise held), twist +- helical_search_twist_deg (an exhaustive grid,
                                        # then finer about its best), clipped to the bounds above
    helical_search_twist_deg: float = 1.0   # ... the twist window of each search (deg; see above)
    helical_axis_fit: bool = True       # ... the start's helical axis fitted before the screw is imposed: tilt and
                                        # offset of each half map's axis by the screw's own symmetry correlation
                                        # (helical.align_axis; on the joined map while the halves are joined), map and
                                        # poses moved together (fit_helical_axis); a C1 map's axis 2° off z cost every
                                        # screw 0.04 - 0.08 in cross-validated FSC
    helical_axis_screw: str = ""        # ... "rise / twist" (Å, deg) whose symmetry places the axis (e.g. the groove
                                        # alone, "85 / 0": shared by every lattice on that groove); empty: each half's
                                        # own rise / twist
    helical_start: str = "map"          # ... "map": the reference (reference job / reference_map; neither: the half maps
                                        # at the segments' poses - with random phases about the axis a cylinder with
                                        # the data's radial profile); "lattice": a cylinder carrying the helical lattice
                                        # (helical.lattice_map); "cylinder": a featureless cylinder. A start without
                                        # the segments' phases needs global_iters (every rotation about the axis)
    helical_lock_iters: int = 8         # ... from the half maps at random phases, the lattice or a cylinder: the first
                                        # iterations both halves are joined and align at helical_lock_res_a (from a
                                        # featureless start the halves otherwise settle on different phases of the
                                        # lattice); 0 = independent from the start. Not with a reference map
    helical_lock_res_a: float = 12.0    # ... the resolution of that joint reference (Å; the band is capped at the box's)
    helical_polarity: bool = True       # ... in the global iterations every segment is scored in both directions of its
                                        # axis and each filament's segments take the direction their summed scores favour
                                        # (helical.filament_polarity); local iterations keep the polarity
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        out = dict(params)
        # by the key, not the number: a job's settings version (2 - 4) does not say which of those versions' fields
        # it was made with; every job made since has the key (params_of stores all)
        if "box_mode" not in out:           # made before the automatic working box (whatever version that was):
            out["box_mode"] = "full"        # the stacks' box, as then
        if "hold_centre" not in out:        # made before the centre hold: the map was free to slide, as it ran
            out["hold_centre"] = False
        if "absorb_within_limit" not in out:   # made before the local shifts were absorbed under a max_offset_a limit
            out["absorb_within_limit"] = False
        if "particle_scale" not in out:     # made before per-particle scales: none, as it ran
            out["particle_scale"] = False
        if "particle_weight" not in out:    # made before per-particle weights: none
            out["particle_weight"] = "off"
        return out


HELICAL_DEFAULTS = {f: v for f, v in (("helical_twist_deg", 0.0), ("helical_sym", "C1"), ("helical_search", False),
                                      ("helical_inner_a", 0.0), ("helical_start", "map"),
                                      ("helical_hypotheses", ""), ("helical_scan_twist", ""),
                                      ("helical_scan_rise", ""), ("helical_axis_fit", True),
                                      ("helical_axis_screw", ""))}


def axis_screw(s):
    """helical_axis_screw as (rise, twist), or None (each half's own)."""
    t = str(getattr(s, "helical_axis_screw", "") or "").strip()
    if not t:
        return None
    try:
        r, w = (float(x) for x in t.split("/"))
    except ValueError:
        raise ValueError(f"helical_axis_screw {t!r}: \"rise / twist\" (Å, deg), e.g. \"85 / 0\"") from None
    if r <= 0:
        raise ValueError(f"helical_axis_screw {t!r}: the rise must be > 0")
    return r, w


def check_combinations(s, reference=None) -> None:
    """TomoRefine3D settings that another setting switches off in the run, refused when the job is made (each was
    ignored there, unsaid): local motion's model and priors without local_radius_a (local motion off); heldout_from_a
    without step_rule heldout; the start priors (sigma_angle_deg, sigma_origin_a) with a global search or a helix;
    subpixel_rotation without a rotation grid (n_local 0); marginalize with step_rule heldout, or with
    subpixel_rotation under marginal_pose mean; a helical start from a lattice or a cylinder with a reference job or map given (the
    start replaced it)."""
    from .jobspec import refuse
    d = TomoRefine3DSettings()
    if not float(s.local_radius_a or 0) > 0:
        moved = [k for k in ("local_motion", "local_sigma_vel", "local_sigma_div", "local_sigma_acc")
                 if getattr(s, k) != getattr(d, k)]
        if moved:
            refuse(f"{', '.join(moved)}: local motion is off (local_radius_a 0) - set local_radius_a, or "
                   "leave them at their defaults")
    rule = str(getattr(s, "step_rule", "moved") or "moved")
    if rule not in ("moved", "heldout"):
        refuse(f"step_rule {rule!r}: moved or heldout")
    if float(getattr(s, "heldout_from_a", 0) or 0) > 0 and rule != "heldout":
        refuse("heldout_from_a: the band of step_rule heldout's held-out gain - set step_rule heldout, or leave it 0")
    priors = [k for k in ("sigma_angle_deg", "sigma_origin_a") if float(getattr(s, k, 0) or 0) > 0]
    if priors and int(getattr(s, "global_iters", 0) or 0) > 0:
        refuse(f"{', '.join(priors)}: priors about the start pose, which the global search (global_iters) replaces - "
               "leave them 0, or set global_iters 0")
    if priors and float(getattr(s, "helical_rise_a", 0) or 0) > 0:
        refuse(f"{', '.join(priors)}: not used in a helical refinement (its axial wrap moves poses by whole "
               "subunits) - leave them 0")
    if getattr(s, "subpixel_rotation", False) and int(getattr(s, "n_local", 1)) < 1:
        refuse("subpixel_rotation: needs a rotation grid - set n_local 1 or more, or turn it off")
    hs = str(getattr(s, "helical_start", "map") or "map").lower()
    if hs in ("lattice", "cylinder") and (reference not in (None, "", 0) or str(s.reference_map or "").strip()):
        refuse(f"helical_start {hs}: the start is made from the helical lattice / a cylinder, so the "
               "reference given is not used - remove it, or use helical_start map")
    mg = int(getattr(s, "marginalize", 0) or 0)
    if mg < 0:
        refuse(f"marginalize {mg}: 0 (off) or the number of rotations kept")
    if str(getattr(s, "marginal_pose", "mean")) not in ("mean", "map"):
        refuse(f"marginal_pose {s.marginal_pose!r}: mean or map")
    if mg and float(getattr(s, "helical_rise_a", 0) or 0) > 0:
        refuse("marginalize: not in a helical refinement (its axial wrap moves the poses after every search)")
    if not mg and str(getattr(s, "marginal_pose", "mean")) != d.marginal_pose:
        refuse("marginal_pose: pose marginalisation is off (marginalize 0) - set marginalize, or leave it at mean")
    if mg and rule == "heldout":
        refuse("marginalize with step_rule heldout: the held-out rule confirms one move, the posterior replaces the "
               "move - use one of them")
    if mg and str(getattr(s, "marginal_pose", "mean")) == "mean" and getattr(s, "subpixel_rotation", False):
        refuse("subpixel_rotation with marginalize and marginal_pose mean: the posterior mean is already between "
               "grid points - turn it off, or use marginal_pose map")


def check_helical(s) -> None:
    """Refuse helical settings that would run something else: values without a rise (the form left unfilled would
    run C1), a point group in sym beside a helix, a bad helical point group or start, twist outside (-180, 180]."""
    from . import helical as hx
    rise = float(getattr(s, "helical_rise_a", 0) or 0)
    if hasattr(s, "helical_z_percentage") and rise > 0:      # (not judged for a job without a helix)
        hx.z_percentage_refusal(s.helical_z_percentage)
    if rise < 0:
        raise ValueError("helical_rise_a must be >= 0 (0: no helical symmetry)")
    if rise == 0:
        set_ = [f for f, v in HELICAL_DEFAULTS.items() if hasattr(s, f) and getattr(s, f) != v]
        if set_:
            raise ValueError(f"helical settings given ({', '.join(set_)}) but helical_rise_a is 0: give the rise "
                             "(Å per subunit) or clear them")
        return
    if str(s.sym).strip().upper() not in ("C1", ""):
        raise ValueError(f"helical refinement: sym stays C1 - give the point group about the axis as helical_sym "
                         f"(not sym {s.sym})")
    hx.parse_point_group(s.helical_sym)
    if not -180.0 < float(s.helical_twist_deg) <= 180.0:
        raise ValueError(f"helical_twist_deg {s.helical_twist_deg} outside (-180, 180]")
    if getattr(s, "helical_start", "map") not in ("map", "lattice", "cylinder"):
        raise ValueError(f"helical_start {s.helical_start!r}: map, lattice or cylinder")
    if str(getattr(s, "helical_axis_screw", "") or "").strip():
        axis_screw(s)
    if getattr(s, "half_start", False) and getattr(s, "helical_start", "map") != "map":
        raise ValueError(f"half_start starts from the reference's half maps: helical_start must be map, not "
                         f"{s.helical_start!r}")
    hx.HelicalRefine(rise, float(s.helical_twist_deg), s.helical_sym,
                     rise_min_a=float(s.helical_rise_min_a), rise_max_a=float(s.helical_rise_max_a),
                     twist_min_deg=float(s.helical_twist_min_deg), twist_max_deg=float(s.helical_twist_max_deg))
    if hasattr(s, "helical_hypotheses"):
        helical_hypothesis_list(s)           # (the list's own errors: a bad range, too many, a rise <= 0)
        if str(getattr(s, "helical_scan_hands", "both")) not in ("both", "given"):
            raise ValueError(f"helical_scan_hands {s.helical_scan_hands!r}: both or given")


def helical_of(project, job, s, box_a: float, lock: bool = False, log=print):
    """The HelicalRefine of a TomoRefine3D / TomoReconstructParticle job's helical_* settings (None: rise 0). The
    cylinder's outer diameter: helical_outer_a, else the TomoPick filament width behind the stacks, else the particle
    diameter, else 0.9 x the box. lock: the joined first iterations apply (a start without the segments' phases)."""
    from . import helical as hx
    if not float(getattr(s, "helical_rise_a", 0) or 0) > 0:
        return None
    outer = float(s.helical_outer_a or 0)
    if not outer and job is not None:
        try:
            pk = project.ancestor(job.params.get("stacks") or job.id, ("TomoPick",))
            outer = float((pk.params.get("filament_width_a") or 0) if pk is not None else 0)
            if outer and pk.params.get("mode") != "filament":
                outer = 0.0
        except Exception:                                      # noqa: BLE001 - no lineage: the next fallback
            outer = 0.0
    outer = outer or float(s.diameter_a or 0) or 0.9 * box_a
    hel = hx.HelicalRefine(float(s.helical_rise_a), float(s.helical_twist_deg), s.helical_sym,
                           float(s.helical_z_percentage), 0.5 * outer, 0.5 * float(s.helical_inner_a or 0),
                           search=bool(s.helical_search),
                           search_rise_frac=float(getattr(s, "helical_search_rise_frac", 0.02)),
                           search_twist_deg=float(getattr(s, "helical_search_twist_deg", 1.0)),
                           rise_min_a=float(s.helical_rise_min_a), rise_max_a=float(s.helical_rise_max_a),
                           twist_min_deg=float(s.helical_twist_min_deg), twist_max_deg=float(s.helical_twist_max_deg),
                           # psi_flip off: the traced direction is the polarity, no vote
                           vote=bool(getattr(s, "helical_polarity", True)) and bool(getattr(s, "psi_flip", True)),
                           lock_iters=int(getattr(s, "helical_lock_iters", 0) or 0) if lock else 0,
                           lock_res_a=float(getattr(s, "helical_lock_res_a", 12.0) or 12.0))
    from .jobs import z_steps_warning
    hel.warnings = z_steps_warning(hel.z_percentage, box_a, hel.rise_a)
    hel.axis_fit = bool(getattr(s, "helical_axis_fit", True))
    hel.axis_screw = axis_screw(s)
    hel.axis_record = None
    for w in hel.warnings:
        log(f"[tomo helical] warning: {w}")
    return hel


def helical_summary(summ: dict, rec: dict | None, hel) -> None:
    """A helical job's summary: helical (the symmetry per half, masks, lock, polarity and wraps per iteration), sym
    as "helical", warnings (few rise steps in the central part, a search ending on a bound)."""
    if hel is None:
        return
    summ["helical"] = rec or dict(halves_sym=[list(x) for x in hel.halves_sym], rise_a=hel.rise_a,
                                  twist_deg=hel.twist_deg, sym=hel.sym, z_percentage=hel.z_percentage,
                                  outer_diameter_a=round(2 * hel.outer_a, 1), inner_diameter_a=round(2 * hel.inner_a, 1),
                                  search=bool(hel.search))
    if hel.search and hel.halves_sym:            # the searched symmetry, between the halves
        from .helical import mean_symmetry
        hs_ = [list(x) for x in hel.halves_sym]
        r_, w_ = mean_symmetry(hs_) if len(hs_) == 2 else hs_[0]
        summ["helical"].update(searched_rise_a=round(float(r_), 5), searched_twist_deg=round(float(w_), 5),
                               searched_halves=hs_)
    summ["symmetry"] = (f"helical {summ['helical']['rise_a']:.4g} Å / {summ['helical']['twist_deg']:.4g}° "
                        f"{hel.sym}")
    ws = list(getattr(hel, "warnings", []) or [])
    if (getattr(hel, "lock_record", None) or {}).get("final_joined"):
        # the run ended while the halves were one map: their FSC measures nothing
        for k in [k for k in summ if k.startswith("resolution")]:
            summ[k] = None
        ws.append("the run ended while the half sets were joined (helical_lock_iters): the half maps are one map, so "
                  "no resolution is reported - run more iterations than helical_lock_iters")
    if hel.at_bound:
        ws.append(f"the rise / twist search ended on its bound ({', '.join(hel.at_bound)}) in at least one of the last "
                  f"searches: the optimum may lie beyond it - widen helical_rise_min_a / helical_rise_max_a or "
                  f"helical_twist_min_deg / helical_twist_max_deg")
    if ws:
        summ.setdefault("warnings", []).extend(ws)


MAX_HYPOTHESES = 600         # helical hypotheses one TomoReconstructParticle compares at most (each: two symmetrisations)
FLAT_RATIO = 3.0             # a score landscape is called flat when its range is below this x the halves' mean difference


def _range(txt: str, what: str) -> list[float]:
    """ "first:last:step" (or one number) -> the values, last included within half a step."""
    t = str(txt or "").strip()
    if not t:
        return []
    parts = [float(x) for x in t.replace(",", ":").split(":") if x.strip()]
    if len(parts) == 1:
        return parts
    if len(parts) != 3 or parts[2] <= 0:
        raise ValueError(f"{what} {txt!r}: first:last:step with a step > 0")
    a, e, st = parts
    if e < a:
        raise ValueError(f"{what} {txt!r}: last below first")
    return [round(a + i * st, 6) for i in range(int(math.floor((e - a) / st + 0.5)) + 1)]


def helical_hypothesis_list(s) -> list[tuple[float, float, str]]:
    """The (rise, twist, point group) hypotheses a TomoReconstructParticle compares: its own helical_rise_a /
    _twist_deg / _sym first, then helical_hypotheses ("rise / twist [/ sym]; ..."), then the helical_scan_rise x
    helical_scan_twist grid (empty scan_rise: the job's rise; empty scan_twist: the job's twist). Duplicates once."""
    from .helical import parse_point_group, wrap_deg
    out = [(float(s.helical_rise_a), float(s.helical_twist_deg), str(s.helical_sym))]
    for item in str(getattr(s, "helical_hypotheses", "") or "").split(";"):
        if not item.strip():
            continue
        f = [x.strip() for x in item.split("/")]
        if len(f) not in (2, 3):
            raise ValueError(f"helical_hypotheses {item!r}: rise / twist [/ sym]")
        sym = f[2] if len(f) == 3 else str(s.helical_sym)
        parse_point_group(sym)
        out.append((float(f[0]), float(f[1]), sym))
    tw, rs = _range(getattr(s, "helical_scan_twist", ""), "helical_scan_twist"), _range(getattr(s, "helical_scan_rise", ""),
                                                                                      "helical_scan_rise")
    if tw or rs:
        for r in rs or [float(s.helical_rise_a)]:
            for w in tw or [float(s.helical_twist_deg)]:
                out.append((r, float(wrap_deg(w)), str(s.helical_sym)))
    if len(out) > 1 and str(getattr(s, "helical_scan_hands", "both")) == "both":
        out = out + [(r, float(wrap_deg(-w)), sym) for r, w, sym in out if abs(w) > 1e-9]
    seen, uniq = set(), []
    for h in out:
        k = (round(h[0], 4), round(h[1], 4), h[2].upper())
        if k not in seen:
            seen.add(k)
            uniq.append(h)
    if any(r <= 0 for r, _, _ in uniq):
        raise ValueError("helical hypotheses: every rise must be > 0 Å")
    if len(uniq) > MAX_HYPOTHESES:
        raise ValueError(f"{len(uniq)} helical hypotheses: at most {MAX_HYPOTHESES} (a coarser step)")
    return uniq


SCAN_PIXEL_FRAC = 1.0 / 3    # hypotheses compared at a pixel of this x the C1 halves' resolution (at least the maps')


def screw_relation(r: float, w: float, r0: float, w0: float, sym: str = "C1", sym0: str = "C1",
                   kmax: int = 0) -> str:
    """How helical symmetry (r, w, sym) relates to (r0, w0, sym0): "subgroup xk" when its every operation is one of
    (r0, w0, sym0)'s - r = k r0 and w = k w0 modulo 360 / n0 (the point group's turns about the axis), its own point
    group within sym0's - so every map with (r0, w0, sym0) has it and it imposes less; "supergroup xk" the other way
    round; "equivalent" for the same group written with another twist (w + 360 / n); "" else. k from 1 (same screw, smaller point group) up to kmax (0: far enough to reach the longer rise from
    the shorter, e.g. a groove alone "pitch / 0" from its lattice, at least 12). Within 1 % of the rise and 0.3° x k
    of the twist. Dn is related only to Dn / Cn of the same or a dividing order (the 2-folds are not compared)."""
    from .helical import parse_point_group
    p, p0 = parse_point_group(sym), parse_point_group(sym0)
    n, n0 = int(p[0]), int(p0[0])
    d, d0 = str(sym).strip().upper().startswith("D"), str(sym0).strip().upper().startswith("D")
    if not kmax:
        kmax = int(min(400, max(12, math.ceil(max(r, r0) / max(min(r, r0), 1e-6)) + 1)))

    def same(a, b, k, order):                    # twist a = k b modulo 360 / order
        per = 360.0 / max(order, 1)
        x = ((a - k * b) + 0.5 * per) % per - 0.5 * per
        return abs(x) <= 0.3 * k

    def holds(rs, ws, ns, ds, rb, wb, nb, db, k):   # (rs, ws, ns) inside (rb, wb, nb)?
        if nb % ns or (ds and not db):
            return False
        return abs(rs - k * rb) <= 0.01 * k * rb and same(ws, wb, k, nb)
    for k in range(1, kmax + 1):
        if k == 1 and (n, d) == (n0, d0):        # the same group written another way (twist + 360 / n)
            if holds(r, w, n, d, r0, w0, n0, d0, 1):
                return "equivalent"
            continue
        if holds(r, w, n, d, r0, w0, n0, d0, k):
            return f"subgroup x{k}"
        if holds(r0, w0, n0, d0, r, w, n, d, k):
            return f"supergroup x{k}"
    return ""


def compare_hypotheses(h1: torch.Tensor, h2: torch.Tensor, hyps, hel, apix: float, kmax: float, log=print,
                       work_apix: float = 0.0) -> dict:
    """Helical hypotheses at fixed poses, nothing refined. For each (rise, twist, sym):
    - fsc_cv_band (the number to compare): each half with the screw imposed against the OTHER half unsymmetrised,
      FSC(S h1, h2) FSC(S h2, h1) / FSC(h1, h2) per shell (DensityModify's cross-validated FSC: the imposed half's noise
      is independent of the other's, so a wrong screw that only smooths gains nothing), its mean over the band from
      60 Å to the C1 halves' resolution, and resolution_cv_a; fsc_s1_h2 / fsc_s2_h1 its two factors' band means;
    - noise: |fsc_s1_h2 - fsc_s2_h1| - the same comparison made from the two independent halves - is the yardstick
      every difference is judged against (a hypothesis' own half-to-half spread);
    - score_half1 / _half2: the symmetry score of each half's unsymmetrised map alone (helical.CylindricalCorrelation
      over the central z_percentage), shown for the landscape only: it favours screws with fewer steps (a subgroup of
      the truth scored higher than the truth on a simulated tube), so it chooses nothing;
    - fsc_band / resolution_a: the FSC of the two imposed halves - NOT a comparison of hypotheses: averaging more
      copies raises it whether the screw is right or not;
    - relation: subgroup / supergroup of the best hypothesis (screw_relation; HelicalSearch's families). A subgroup
      of the true screw holds the true map too and scores close to it: the finer screw is the one that imposes more.
    All in the helical FSC mask (cylinder x z taper), plain masked FSC (the same mask for every row). The first row is
    C1 (nothing imposed). The summary: best, its margin over the runner-up and over the best hypothesis that is not
    its sub- / supergroup, the noise there (the larger |fsc_s1_h2 - fsc_s2_h1| of the two), within_noise when a
    margin is smaller; halves_agree: the best of each factor (half 1 imposed, half 2 imposed) lies within that
    factor's noise of the other's best; flat: the cv FSC's range over the hypotheses (best minus median) below
    FLAT_RATIO x the median noise, or the halves disagree. Nothing here picks a symmetry for the user.
    Dn hypotheses: the 2-fold axes are found in each half (symmetrize_helical dihedral_axis "find").
    Cost: the halves are Fourier-cropped to work_apix (0: SCAN_PIXEL_FRAC x the C1 halves' resolution in the helical
    mask, never finer than the maps' pixel) - the band the comparison can see; the job's own map and its headline FSC
    are made at the full pixel as always."""
    from . import helical as hx
    b = h1.shape[-1]
    box_a = b * apix
    fm0 = hx.helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage, h1.device)[1]
    f00 = ab.corrected_masked_fsc(h1, h2, fm0)
    f00[int(kmax) + 1:] = 0
    r00 = ab.resolution_from_fsc(f00, box_a)
    del fm0
    wa = float(work_apix) if work_apix and work_apix > 0 else max(apix, SCAN_PIXEL_FRAC * r00)
    bw = min(b, max(16, 2 * int(round(0.5 * box_a / wa))))
    if bw < b:
        h1, h2 = fourier_crop(h1, bw), fourier_crop(h2, bw)
        kmax = min(kmax * bw / b, bw / 2 - 1)
        apix = box_a / bw
        b = bw
    log(f"[tomo helical] {len(hyps)} hypotheses compared at {apix:.2f} Å per pixel (box {b}; the C1 halves "
        f"{r00:.1f} Å in the helical mask)")
    fmask = hx.helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage, h1.device)[1]
    m1, m2 = h1 * fmask, h2 * fmask

    def fsc_of(a, c):
        f = ab.fsc_maps(a, c)
        f[int(kmax) + 1:] = 0
        return f
    f0 = fsc_of(m1, m2)
    r0 = ab.resolution_from_fsc(f0, box_a)
    lo, hi = max(1, int(round(box_a / 60.0))), max(2, int(round(box_a / max(r0, 2.0 * apix))))
    band = slice(lo, min(hi, int(kmax)) + 1)
    ok = f0 > 0.02                                       # shells where the cv ratio is defined

    def cv(f1, f2):
        c = torch.where(ok, f1 * f2 / f0.clamp_min(0.02), torch.zeros_like(f0))
        return c.clamp(-1, 1)
    c1band = round(float(f0[band].mean()), 4)
    rows = [dict(rise_a=0.0, twist_deg=0.0, sym="C1", fsc_cv_band=c1band, resolution_cv_a=round(float(r0), 2),
                 fsc_s1_h2=c1band, fsc_s2_h1=c1band, noise=0.0, score_half1=None, score_half2=None,
                 fsc_band=c1band, resolution_a=round(float(r0), 2), relation="")]
    zf = min(0.9, max(hel.z_percentage, 0.1))                    # (the central part: helical_impose's note)
    ccs = [hx.CylindricalCorrelation(v, apix, hel.inner_a, hel.outer_a or None, zf) for v in (h1, h2)]
    t0 = time.time()
    for i, (r, w, sym) in enumerate(hyps):
        n = hx.parse_point_group(sym)[0]
        sc = [float(cc.score(torch.tensor([r], device=cc.dev), torch.tensor([w], device=cc.dev), cc.k_max(r), n)[0])
              for cc in ccs]
        dax = "find" if sym.upper().startswith("D") else None
        s1, s2 = (hx.symmetrize_helical(v, apix, r, w, sym, hel.z_percentage, dihedral_axis=dax) * fmask
                  for v in (h1, h2))
        fs = fsc_of(s1, s2)
        fa, fb = fsc_of(s1, m2), fsc_of(s2, m1)
        fc = cv(fa, fb)
        del s1, s2
        ba, bb = float(fa[band].mean()), float(fb[band].mean())
        rows.append(dict(rise_a=round(r, 5), twist_deg=round(w, 5), sym=sym, fsc_cv_band=round(float(fc[band].mean()), 4),
                         resolution_cv_a=round(float(ab.resolution_from_fsc(fc, box_a)), 2),
                         fsc_s1_h2=round(ba, 4), fsc_s2_h1=round(bb, 4), noise=round(abs(ba - bb), 4),
                         score_half1=round(sc[0], 5), score_half2=round(sc[1], 5),
                         fsc_band=round(float(fs[band].mean()), 4),
                         resolution_a=round(float(ab.resolution_from_fsc(fs, box_a)), 2), relation=""))
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(hyps):
            q = rows[-1]
            log(f"[tomo helical] hypothesis {i + 1}/{len(hyps)}: rise {r:g} Å, twist {w:g}° {sym}: cross-validated "
                f"FSC {q['fsc_cv_band']:.3f} (halves {ba:.3f} / {bb:.3f}) ({time.time() - t0:.0f} s)")
    hy = rows[1:]
    out = dict(rows=rows, band_a=[round(box_a / lo, 1), round(box_a / max(band.stop - 1, 1), 1)],
               work_apix=round(apix, 3), seconds=round(time.time() - t0, 1), c1_fsc_cv_band=c1band,
               fsc="plain masked FSC in the helical mask (the same for every row)")
    if not hy:
        return out
    c = np.array([q["fsc_cv_band"] for q in hy])
    order = np.argsort(-c)
    bi = int(order[0])
    best = hy[bi]
    for q in hy:
        q["relation"] = "" if q is best else screw_relation(q["rise_a"], q["twist_deg"], best["rise_a"],
                                                              best["twist_deg"], q["sym"], best["sym"])
    out.update(best=bi + 1, best_rise_a=best["rise_a"], best_twist_deg=best["twist_deg"], best_sym=best["sym"],
               best_fsc_cv_band=best["fsc_cv_band"])
    notes = []
    if len(hy) > 1:
        ru = hy[int(order[1])]
        noise_ru = max(best["noise"], ru["noise"])
        out.update(runner_up=int(order[1]) + 1, runner_up_rise_a=ru["rise_a"], runner_up_twist_deg=ru["twist_deg"],
                   runner_up_relation=ru["relation"], margin=round(best["fsc_cv_band"] - ru["fsc_cv_band"], 4),
                   margin_noise=round(noise_ru, 4))
        out["within_noise"] = bool(out["margin"] <= noise_ru)
        un = next((hy[int(j)] for j in order[1:] if not hy[int(j)]["relation"]), None)
        if un is not None:
            nu = max(best["noise"], un["noise"])
            out.update(unrelated=hy.index(un) + 1, unrelated_rise_a=un["rise_a"], unrelated_twist_deg=un["twist_deg"],
                       margin_unrelated=round(best["fsc_cv_band"] - un["fsc_cv_band"], 4),
                       margin_unrelated_noise=round(nu, 4))
            out["unrelated_within_noise"] = bool(out["margin_unrelated"] <= nu)
        a_, b_ = np.array([q["fsc_s1_h2"] for q in hy]), np.array([q["fsc_s2_h1"] for q in hy])
        ia, ib = int(np.argmax(a_)), int(np.argmax(b_))
        agree = (a_[ib] >= a_[ia] - max(hy[ia]["noise"], hy[ib]["noise"])
                 and b_[ia] >= b_[ib] - max(hy[ia]["noise"], hy[ib]["noise"]))
        noise_med = float(np.median([q["noise"] for q in hy]))
        rng = float(c.max() - np.median(c))
        flat = rng < FLAT_RATIO * noise_med or not agree
        out.update(best_half1=ia + 1, best_half2=ib + 1, halves_agree=bool(agree), cv_range=round(rng, 4),
                   noise_median=round(noise_med, 4), flat=bool(flat))
        if out["within_noise"]:
            notes.append(f"the best (#{bi + 1}: {best['rise_a']:g} Å / {best['twist_deg']:g}°) leads the runner-up "
                         f"(#{out['runner_up']}: {ru['rise_a']:g} Å / {ru['twist_deg']:g}°"
                         + (f", a {ru['relation']} of the best" if ru["relation"] else "")
                         + f") by {out['margin']:.4f}, within the noise {noise_ru:.4f}"
                         + (": a subgroup holds the map of its supergroup too, so it scores close to it - the best "
                            "imposes more" if ru["relation"].startswith("subgroup") else
                            ": a map with the runner-up's symmetry also has the best's (its subgroup), and the "
                            "runner-up, a supergroup, imposes more - consider it"
                            if ru["relation"].startswith("supergroup") else ""))
        if out.get("unrelated_within_noise"):
            notes.append(f"the best leads the best unrelated hypothesis (#{out['unrelated']}) by "
                         f"{out['margin_unrelated']:.4f}, within the noise {out['margin_unrelated_noise']:.4f}")
        if flat:
            notes.append(f"flat: the cross-validated FSC varies by {rng:.4f} above its median over the {len(hy)} "
                         f"hypotheses, against a median noise of {noise_med:.4f}"
                         + ("" if agree else f", and the two halves' best hypotheses differ beyond the noise "
                                             f"(#{ia + 1} vs #{ib + 1})")
                         + ": these poses do not choose a helical symmetry among them")
    if notes:
        out["note"] = "; ".join(notes)
    return out


def tomo_reconstruct_particle_job(project, stacks, s: TomoReconstructParticleSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    pj = project.job(stacks)
    ej = extraction_of(project, pj)
    ab.symmetry_ops(s.sym)                                      # a bad symmetry fails now, not in the queue
    check_helical(s)
    return project.new_job("TomoReconstructParticle", dict(params_of(s), stacks=pj.id, extract=ej.id), [pj],
                           label or f"{_sym_label(s)}_on{pj.id:03d}")


def _sym_label(s) -> str:
    return f"helix{s.helical_rise_a:g}" if float(getattr(s, "helical_rise_a", 0) or 0) > 0 else s.sym


def mask_input(project, mask) -> list:
    """The job a mask setting names by its number ("auto", "none" and a path name none): [that job], an input of the
    job made, so a queued mask job is waited for. A number no job has: refused."""
    v = str(mask or "").strip()
    if not v.isdigit() or int(v) <= 0:
        return []
    try:
        return [project.job(int(v))]
    except KeyError:
        raise ValueError(f"mask {v}: no job {v} in this project - give a Create mask job, a .mrc file, auto or none")


def tomo_refine3d_job(project, stacks, reference, s: TomoRefine3DSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    pj = project.job(stacks)
    ej = extraction_of(project, pj)
    ab.symmetry_ops(s.sym)
    check_helical(s)
    check_combinations(s, reference)
    rj = project.job(reference) if reference not in (None, "", 0) else None
    if getattr(s, "half_start", False) and (rj is None or rj.type not in POSE_JOBS or s.reference_map):
        raise ValueError("half_start: choose a reference job with half maps (a TomoRefine3D / TomoReconstructParticle "
                         "these particles were refined in), not a map file or none")
    ins = [pj] + ([rj] if rj is not None and rj.id != pj.id else [])
    ins += [m for m in mask_input(project, s.mask) if m.id not in {x.id for x in ins}]     # (a mask job: waited for)
    return project.new_job("TomoRefine3D", dict(params_of(s), stacks=pj.id, extract=ej.id,
                                                reference=None if rj is None else rj.id), ins,
                           label or f"{_sym_label(s)}_on{pj.id:03d}")


def _reference(project, job, S: TomoSet, b: int, s: TomoRefine3DSettings, log=print):
    """The starting map at the working box (b^3 tensor), or "reconstruct"."""
    from .maputil import read_mrc
    from .jobs import _reference_map, map_to_box
    if s.reference_map:
        p = project.abs(s.reference_map)
        vol, ap = read_mrc(p, cubic=True)   # (z, y, x) whatever the file's axis order; cubic voxels
        src = p
    elif job.params.get("reference"):
        vol, ap, src = _reference_map(project.job(job.params["reference"]))
    else:
        return "reconstruct"
    if ap <= 0:
        raise ValueError(f"{src}: no pixel size in the header")
    log(f"[tomo 3d] reference {src} ({vol.shape[0]}^3 at {ap:.3f} Å) -> {b}^3 at {S.box_a / b:.3f} Å")
    return map_to_box(vol, ap, b, S.box_a / b)


HALF_START_FOUND = 0.9     # half_start: at least this share of the particles must be found in the reference's poses


def mask_like(s, job=None):
    """The map a given mask (a MaskCreate job / .mrc) is placed against (jobs.load_mask like): the reference_map file,
    else the reference job - the map the working grid follows (_reference puts it there centre on centre); None (a start
    from the data): centre on centre. Without it a mask with an origin was placed centre on centre."""
    if str(getattr(s, "reference_map", "") or "").strip():
        return str(s.reference_map).strip()
    r = (job.params or {}).get("reference") if job is not None else None
    return None if r in (None, "", 0) else str(r)


def _own_halves(project, job, S: TomoSet, b: int, dev, log=print) -> tuple[list, dict]:
    """half_start: the reference job's half maps at the working box, [half 0, half 1], and a record for the summary.
    Refused unless at least HALF_START_FOUND of this job's particles are in the reference's poses (by series and uid)
    and none of them is in the other half set there (its half maps would hold this half's particles' noise in the
    other half's start: no longer independent). The maps are turned when the reference's stacks have the other
    contrast."""
    from .maputil import read_mrc
    from .jobs import map_to_box
    from .tomo_extract import TomoParticles
    rid = job.params.get("reference")
    if rid in (None, "", 0) or job.params.get("reference_map"):
        raise ValueError("half_start: needs a reference job (a TomoRefine3D / TomoReconstructParticle), not a map file")
    rj = project.job(rid)
    if rj.type not in POSE_JOBS:
        raise ValueError(f"half_start: {rj.name} is a {rj.type}, not a refinement with half maps")
    files = []
    for f in ("half1_unfil.mrc", "half2_unfil.mrc"):
        p = rj.find(f)
        if p is None:
            raise ValueError(f"half_start: {rj.name} has no half maps ({f}); start from its map instead")
        files.append(p)
    q = read_poses(project, rj)
    key = {(int(a), int(c)): int(h) for a, c, h in zip(q["ts"], q["uid"], q["half"])}
    mine = np.asarray(S.half.cpu())
    theirs = np.array([key.get((int(a), int(c)), -1) for a, c in zip(S.ts, S.uid)])
    found = theirs >= 0
    nf, moved = int(found.sum()), int((found & (theirs != mine)).sum())
    if nf < HALF_START_FOUND * S.n:
        raise ValueError(f"half_start: only {nf:,} of {S.n:,} particles here are in {rj.name}'s poses (by series and "
                         f"uid; at least {HALF_START_FOUND:.0%} needed), so its half maps' split cannot be checked against "
                         "this one: start from its map instead, or take its particles (its poses as the stacks)")
    if moved:
        raise ValueError(f"half_start: {moved:,} of {nf:,} particles are in the other half set in {rj.name}: its half "
                         "maps are not independent of this split (start from its map instead)")
    sign = 1
    try:
        theirs_white = bool(getattr(TomoParticles.load(project, extraction_of(project, rj), hold=False), "inverted",
                                    True))
        sign = 1 if theirs_white == bool(getattr(S, "inverted", True)) else -1
    except (OSError, ValueError, KeyError):
        pass
    maps, info = [], []
    for p in files:
        v, ap = read_mrc(p)
        info.append((int(v.shape[-1]), float(ap)))
        maps.append(sign * map_to_box(v, ap, b, S.box_a / b).to(dev))
    n0, a0 = info[0]
    if abs(n0 * a0 - S.box_a) > 0.02 * S.box_a:
        log(f"[tomo 3d] warning: {rj.name}'s half maps span {n0 * a0:.0f} Å ({n0} px at {a0:.3f} Å), this job's box "
            f"{S.box_a:.0f} Å: resampled (padded or cut) to {b} px")
    log(f"[tomo 3d] each half set from its own half map of {rj.name} ({n0} px at {a0:.3f} Å -> {b} px at "
        f"{S.box_a / b:.3f} Å): {nf:,} of {S.n:,} particles checked there, {S.n - nf:,} not found, 0 in the other half "
        "set" + ("; maps inverted (its stacks have the other contrast)" if sign < 0 else ""))
    rec = dict(reference=rj.name, checked=nf, not_found=int(S.n - nf), moved=0, inverted=sign < 0,
               reference_join_a=float(rj.params.get("join_halves_a") or 0.0))
    return maps, rec


def class_list(v) -> list[int]:
    """A classes setting ("2", "1, 3", [1, 3]) as 1-based class numbers; [] for all."""
    if v in (None, "", 0):
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    t = str(v).strip("[]() ").replace(";", ",").replace(" ", ",")
    return [int(float(x)) for x in t.split(",") if x.strip()]


def _not_assessed(summ: dict) -> None:
    """The tomography maps carry no half-set record (validation.py covers single particles and helical): say so."""
    from .validation import not_assessed
    not_assessed(summ, "Subtomogram averaging is not covered by the half-set record: the half sets are kept per "
                       "particle and particles closer than the duplicate distance are removed first, but tilt series "
                       "shared by both halves, overlapping subtomograms and the references the poses came from are not "
                       "tracked, so this FSC has not been checked for independence.")


POSE_MOVING_TYPES = ("TomoRefine3D", "TomoClass3D")   # jobs whose poses are their own (refined): a new frame


def helical_pose_mask(project, stacks, b: int, apix: float, dev, log=print):
    """(mask, record) for a C1 map at a helical refinement's poses: that refinement's helical FSC mask (helical.helical_masks:
    a cylinder of its outer / inner diameter on z, tapered beyond its central z_percentage) - the poses put the helical
    axis on z - or (None, None) when the poses are not a helical refinement's. Used only for an extra FSC
    (write_outputs: helical_mask, summary fsc_mask / resolution_helical_mask_a), comparable with that refinement's:
    as the map's mask its z taper cut the C1 map to its central part and its cylinder trimmed what sticks out of the
    tube; the map and the resolution use the automatic mask (at the map's resolution: masking.lowpass_for).
    The walk (_lineage, nearest first) stops at the nearest job whose poses are its own: a helical one (helical_rise_a
    > 0: a TomoRefine3D / TomoClass3D, or a TomoReconstructParticle, which places the axis and moves the poses) gives
    its mask; a C1 TomoRefine3D / TomoClass3D ends the walk (its refinement may have left the helical frame) unless its
    summary records that it ran at helical poses (helical_poses: then on to that job). A C1 TomoReconstructParticle
    keeps its input's poses: walked past. Extractions, picks and selections are walked past."""
    from .helical import helical_masks
    for j in _lineage(project, stacks):
        helical = float(j.params.get("helical_rise_a") or 0) > 0
        if not helical:
            if j.type in POSE_MOVING_TYPES and not (project.summary_of(j) or {}).get("helical_poses"):
                return None, None
            continue
        if j.type not in POSE_MOVING_TYPES + ("TomoReconstructParticle",):
            continue
        h = (project.summary_of(j) or {}).get("helical") or {}
        outer = float(h.get("outer_diameter_a") or j.params.get("helical_outer_a") or 0)
        inner = float(h.get("inner_diameter_a") or j.params.get("helical_inner_a") or 0)
        z = float(h.get("z_percentage") or j.params.get("helical_z_percentage") or 0.3)
        if outer <= 0:
            return None, None
        m = helical_masks(b, apix, 0.5 * outer, 0.5 * inner, z, dev)[1]
        log(f"[tomo 3d] poses of the helical refinement {j.name}: an extra FSC in its helical mask (outer {outer:g} Å, "
            f"inner {inner:g} Å, z {z:g}); map.mrc and the resolution use the automatic mask")
        return m, dict(job=j.name, outer_diameter_a=outer, inner_diameter_a=inner, z_percentage=z)
    return None, None


def group_fit(vol, apix: float, sym: str, res_a: float = 20.0) -> float | None:
    """How well a map holds the user's point group about its box centre: the mean correlation, over the density, of
    the map with its copies under each operator other than the identity, at res_a (the map resampled to res_a / 2.5
    pixels, so a fine map's interpolation does not lower it). None for C1 and for a map whose density has no variance.
    Sf6 maps at 20 A: the setting they are in 0.98 - 0.99; another icosahedral setting (RELION's I1 / I2: 2-folds on
    x, y and z, turned 90 deg about z from each other; I3 / I4: a 5-fold on z) 0.00 - 0.24."""
    from .abinitio import symmetry_ops
    from .voltools import _tensor, body_mask, resample, symmetrize_map
    if len(symmetry_ops(sym)) < 2:
        return None
    # on voltools' device throughout (the GPU when there is one), as resample / body_mask / symmetrize_map put it: a
    # CPU copy indexed by body_mask's GPU mask, or a GPU resample read by numpy, failed on every GPU run
    v = _tensor(vol.detach() if torch.is_tensor(vol) else vol)
    a_out = max(float(apix), res_a / 2.5)
    if a_out > float(apix) * 1.01:
        r = resample(v, float(apix), a_out, dev=v.device)
        v = (r[0] if isinstance(r, tuple) else r).float()
    d = v[body_mask(v).to(v.device)]                     # (symmetrize_map's correlations are over this density:
    if d.numel() < 2 or float(d.std()) <= 1e-6 * max(float(d.abs().max()), 1e-30):    # without variance they read 0 -
        return None                                      # a one-voxel or flat map - not a measured disagreement)
    _, cc = symmetrize_map(v, sym)
    return float(np.mean(cc[1:])) if len(cc) > 1 else None


def group_warning(vol, apix: float, sym: str, what: str = "the reference map") -> str:
    """'' unless the map does not hold the user's group (group_fit below 0.5): imposing it then averages unlike parts
    of the map. The group stays the user's choice: the warning names none."""
    try:
        f = group_fit(vol, apix, sym)
    except Exception:                                    # noqa: BLE001 - a warning only
        return ""
    if f is None or f >= 0.5:
        return ""
    return (f"{what} does not hold {sym.upper()} about its box centre (mean correlation with its symmetry copies "
            f"{f:.2f} at 20 A; a map in that group reads near 1): imposing it averages unlike parts of the map. Check the "
            "group and, for T / O / I, the setting the map is in (RELION's frames: I1 and I2 have 2-folds on x, y and z, "
            "turned 90 deg about z from each other, I = I2; I3 and I4 put a 5-fold on z), and that the map is centred")


def _angle_warning(project, job, S, summ: dict, log, gate: bool = True):
    """tomo_io.extraction_angle_warning in the summary's warnings (and the log); gate False: whatever the job's
    ctf_angle_read (Class2D, ModeMaps of a tilt-stack Modes3D job: types that read the extraction's CTF only)."""
    from .tomo_io import extraction_angle_warning
    w = extraction_angle_warning(project, S.extract_job, job if gate else None)
    if w:
        summ.setdefault("warnings", []).append(w)
        log(f"[{job.name}] warning: {w}")


@logged
def run_tomo_reconstruct_particle(project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, TomoReconstructParticleSettings)
    t0 = time.time()
    dev = gpu.default()
    check_helical(s)
    hel0 = float(getattr(s, "helical_rise_a", 0) or 0) > 0
    S = TomoSet.load(project, job.params["stacks"], dev, log=log, classes=class_list(s.classes),
                     diameter_a=s.diameter_a, keep_duplicates=s.keep_duplicates, segments=hel0)
    b = S.box_for(s.max_res_a)
    hel = helical_of(project, job, s, S.box_a, log=log)
    sw_ = poses_scales(S, log)                    # a scaled refinement's poses: its scales / weights, its map
    h1v, h2v = reconstruct_halves(S, b, s.sym, s.max_res_a, dev=dev, **sw_)
    sphere = sphere_for(S, b, s.diameter_a or 0.8 * S.box_a, dev)
    hmask = None
    hyp = None
    if hel is not None:              # the screw on each half at these poses (rise / twist refined first: search)
        from .helical import helical_masks
        hyps = helical_hypothesis_list(s)
        if hel.search:               # one search here, not one per iteration: its window is the whole of the bounds
            (rlo, rhi), (tlo, thi) = hel.bounds()
            hel.search_rise_frac = max(hel.search_rise_frac, (rhi - rlo) / (2 * hel.rise_a))
            hel.search_twist_deg = max(hel.search_twist_deg, (thi - tlo) / 2)
        apix_ = S.box_a / b
        if hel.axis_fit:             # the axis placed once for both halves, the poses moved, the halves made again
            h1_, h2_ = h1v.real(), h2v.real()
            r_c1 = ab.resolution_from_fsc(half_fsc(h1_, h2_, sphere, None), S.box_a)
            fit_res = max(r_c1, 3 * apix_, s.max_res_a or 0)
            com, rec, ws = place_axis([h1_, h2_], hel, apix_, fit_res, log=log, scan=len(hyps) > 1)
            del h1_, h2_
            _note_axis(hel, rec, ws, log)
            if com is not None:      # one move for both halves, then both made again
                apply_axis(S, com)
                del h1v, h2v
                h1v, h2v = reconstruct_halves(S, b, s.sym, s.max_res_a, dev=dev, **sw_)
        if len(hyps) > 1:            # compared on the unsymmetrised halves, before the job's own is imposed
            kmax_ = b / 2 - 1 if s.max_res_a <= 0 else min(b / 2 - 1, S.box_a / s.max_res_a + 2)
            hyp = compare_hypotheses(h1v.real(), h2v.real(), hyps, hel, apix_, kmax_, log=log)
            hyp["axis"] = (hel.axis_record if hel.axis_fit else
                           dict(applied=False, placement="as the poses give it (helical_axis_fit off)"))
        helical_impose([h1v, h2v], hel, S.box_a / b, search=hel.search, final=True, log=log)
        hmask = helical_masks(b, S.box_a / b, hel.outer_a, hel.inner_a, hel.z_percentage, dev)[1]
    # the FSC / map.mrc mask: the user's (a MaskCreate job / .mrc), the sphere (none), else the helical mask (a helical
    # run), else made from the map (write_outputs: checked_auto_mask). A C1 map at a helical refinement's poses gets the
    # automatic mask too - the helical mask's z taper cut the map to its central part and its cylinder trimmed what
    # sticks out of the tube - and that refinement's mask only as an extra FSC (helical_pose_mask: helical_mask)
    mode = str(getattr(s, "mask", "auto") or "auto").strip()
    mask_kind, rep_mask, rep_from = None, None, None
    if mode.lower() in ("none", "sphere", "off"):
        hmask, mask_kind = sphere, "sphere (mask none)"
    elif mode.lower() not in ("auto", "dynamic", "static", ""):
        from .jobs import load_mask
        hmask = torch.as_tensor(load_mask(project, mode, b, S.box_a / b), dtype=torch.float32, device=dev)
        mask_kind = "given"
        log(f"[tomo 3d] mask {mode}: {float(hmask.mean()) * 100:.1f} % of the box")
    elif hmask is not None:
        mask_kind = "helical"
    if hel is None:                          # (and the lineage recorded: helical_poses)
        rep_mask, rep_from = helical_pose_mask(project, job.params["stacks"], b, S.box_a / b, dev, log=log)
    h1, h2 = h1v.real(), h2v.real()
    f = half_fsc(h1, h2, sphere, hmask)
    res = ab.resolution_from_fsc(f, S.box_a)
    avg = ab.Volume(b, dev, pad=2, ft=0.5 * (h1v.ft + h2v.ft), pre=h1v.pre, grid_correct=True)
    avg.filter_shells(torch.sqrt((2 * f / (1 + f)).clamp(0, 1).nan_to_num(0)))
    out = dict(helical_run=hel is not None, map=avg.real().nan_to_num(0), halves=(h1, h2), fsc=f, res=res, mask=hmask, sphere=sphere, history=[],
               fit=torch.zeros(S.n), A_start=None, b=b, apix=S.box_a / b, mask_given=hmask is not None,
               mask_kind=mask_kind)
    if rep_from is not None:
        out.update(helical_poses=rep_from["job"], helical_fsc_mask=rep_mask, helical_fsc_from=rep_from)
    del h1v, h2v, avg
    lab = _sym_label(s) if hel is None else (f"helical {hel.halves_sym[0][0]:.4g} Å / {hel.halves_sym[0][1]:.4g}° "
                                             f"{hel.sym}")
    summ = write_outputs(project, job, S, out, s.sym, s.diameter_a, f"{job.name} · {S.n:,} particles · {lab}",
                         log=log)
    helical_summary(summ, None, hel)
    if hel is not None and getattr(hel, "axis_record", None):
        summ["helical"]["axis"] = getattr(hel, "axis_record", None)
    if hel is not None and getattr(hel, "last_scores", None):
        summ["helical"]["search"] = hel.last_scores
    if hyp is not None:
        import csv
        summ["helical_hypotheses"] = hyp
        with open(job.out("helical_hypotheses.csv"), "w", newline="") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(hyp["rows"][0]))
            w_.writeheader()
            w_.writerows(hyp["rows"])
        from .plots_tomo_refine import helical_hypotheses_figure
        helical_hypotheses_figure(job.out("helical_hypotheses.png"), hyp["rows"],
                                  f"{job.name} · {len(hyp['rows']) - 1} helical hypotheses")
        if hyp.get("note"):          # (flat, or the best within the noise of the runner-up)
            summ.setdefault("warnings", []).append(hyp["note"])
            log(f"[{job.name}] warning: {hyp['note']}")
        hj = next((j for j in _lineage(project, job.params["stacks"])
                   if j.type in ("TomoRefine3D", "TomoClass3D")          # (jobs that refine poses)
                   and float(j.params.get("helical_rise_a") or 0) > 0), None)
        if hj is not None:           # poses aligned with one screw favour that screw
            w = (f"the poses come from {hj.name}, a helical refinement with rise {float(hj.params['helical_rise_a']):g} "
                 f"Å / twist {float(hj.params.get('helical_twist_deg') or 0):g}°: poses aligned against one screw favour "
                 "that screw, so this comparison is biased toward it - compare hypotheses at the poses of a C1 "
                 "refinement")
            hyp["pose_bias"] = hj.name
            summ.setdefault("warnings", []).append(w)
            log(f"[{job.name}] warning: {w}")
    summ["seconds"] = round(time.time() - t0, 1)
    tm = template_picks(project, job)
    if tm is not None:
        # our vesicles (no ribosomes): averages at the picks of a ribosome, its mirror and a phase-randomised
        # ribosome each matched its own template (correlation 0.97 / 0.97 / 0.82 at 30 Å), half maps 0.97 alike
        summ.setdefault("warnings", []).append(
            f"poses from template matching ({tm.name}): an average at them reproduces the template from noise alone "
            "(template bias); its FSC and its likeness to the template do not show that the particles are there - "
            "compare with picks of a control template (mirrored or phase-randomised) or refine from a featureless start")
        log(f"[{job.name}] warning: {summ['warnings'][-1]}")
    _angle_warning(project, job, S, summ, log)
    log(f"[{job.name}] {S.n:,} particles: {summ['resolution_solvent_mask_a']:.2f} Å (solvent mask, corrected), "
        f"{summ['resolution_sphere_a']:.2f} Å (sphere) ({summ['seconds']:.0f} s)")
    _not_assessed(summ)
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


@logged
def run_tomo_refine3d(project, job, log=print) -> dict:
    job = project.job(job)
    if job.params.get("live"):                         # a Live session's continuous refinement: rounds as it grows
        return _live_refine(project, job, log)
    s = settings_of(job, TomoRefine3DSettings)
    check_helical(s)
    t0 = time.time()
    dev = gpu.default()
    S = TomoSet.load(project, job.params["stacks"], dev, log=log, classes=class_list(s.classes),
                     dedup_a=s.duplicate_distance_a, diameter_a=s.diameter_a, keep_duplicates=s.keep_duplicates,
                     segments=float(s.helical_rise_a or 0) > 0)
    b = working_box(S, s)
    half_rec = None
    if s.half_start:
        start, half_rec = _own_halves(project, job, S, b, dev, log)
    else:
        start = _reference(project, job, S, b, s, log=log)
    w_sym = group_warning(start, S.box_a / b, s.sym) if torch.is_tensor(start) else ""
    if w_sym:
        log(f"[{job.name}] warning: {w_sym}")
    quiet = lambda *a: None                                                          # noqa: E731
    start_at = ((lambda bb: _own_halves(project, job, S, bb, dev, quiet)[0]) if s.half_start
                else (lambda bb: _reference(project, job, S, bb, s, log=quiet)))
    out, ref_prior, lr_opts = _refine_from(project, S, b, start, s, dev, log, job=job, start_at=start_at)
    summ = _write_refinement(project, job, S, out, s, start, ref_prior, lr_opts, time.time() - t0, log)
    if half_rec is not None:
        summ["half_start"] = half_rec
    if w_sym:
        summ.setdefault("warnings", []).append(w_sym)
    _angle_warning(project, job, S, summ, log)
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


def denovo_starts_apply(s, start, hel, project=None, job=None) -> bool:
    """Whether a TomoRefine3D runs several de novo starts (tomo_denovo): denovo_starts > 1 from the reconstruction at
    the picks' poses with a global search, not helical, and stacks without refined poses behind them (a continued
    refinement's poses are not turned at random)."""
    if not (int(getattr(s, "denovo_starts", 1) or 1) > 1 and isinstance(start, str) and int(s.global_iters or 0) > 0
            and hel is None):
        return False
    if project is not None and job is not None and job.params.get("stacks") not in (None, ""):
        try:                                           # (SubtomoRefine: TomoExtract carries its orientations too)
            return not any(j.type in ("TomoRefine3D", "TomoClass3D", "SubtomoRefine")
                           for j in _lineage(project, job.params["stacks"]))
        except Exception:                              # noqa: BLE001 - unknown: as picks
            return True
    return True


def box_auto_of(s) -> bool:
    """Whether a TomoRefine3D's working box follows the resolution: max_res_a 0 and box_mode auto."""
    mode = str(getattr(s, "box_mode", "auto") or "auto").lower()
    if mode not in ("auto", "full"):
        raise ValueError(f"box_mode must be auto or full, not {s.box_mode!r}")
    return not float(s.max_res_a or 0) > 0 and mode == "auto"


def working_box(S: TomoSet, s, res_start: float | None = None) -> int:
    """A TomoRefine3D's (first) working box: max_res_a > 0 - Nyquist there (TomoSet.box_for), for the whole run; 0 -
    with box_mode auto, auto_box at the first alignment resolution (res_start, default res_start_a), grown by refine
    as it improves; box_mode full: the stacks' box."""
    if float(s.max_res_a or 0) > 0:
        return S.box_for(s.max_res_a)
    if not box_auto_of(s) or int(s.n_iter) < 1:     # (n_iter 0: the only reconstruction is the last, on the stacks' box)
        return S.c
    return S.auto_box(s.res_start_a if res_start is None else res_start)


def _refine_from(project, S, b: int, start, s, dev, log, res_start: float | None = None, job=None, start_at=None,
                 mask_job=None):
    """refine() with a TomoRefine3D job's settings from `start` (a map, two half maps, or "reconstruct"); res_start:
    instead of the setting's (a Live round going on from an earlier round's half maps). Helical settings: the
    HelicalRefine (helical_of), the start helical_start asks for (a lattice / cylinder replaces start), the joined
    first iterations for a start without the segments' phases. start_at: the start read at another box (box -> map or
    [half 0, half 1]) - a static mask on the automatic box is made from it on the stacks' box. Returns (out, ref_prior,
    lr_opts); out["start"] names the start used."""
    from .jobs import solvent_mask_arg
    res_start = s.res_start_a if res_start is None else res_start
    hel = None
    start_kind = "reconstruction" if isinstance(start, str) else \
        "own_half_maps" if isinstance(start, (list, tuple)) else "reference"     # (two half maps: half_start's)
    if float(getattr(s, "helical_rise_a", 0) or 0) > 0:
        from . import helical as hx
        hs = getattr(s, "helical_start", "map")
        # no phases about the axis known: a lattice / cylinder, or the segments' own map from poses of picks (stacks
        # carrying a refinement's poses - a C1 refinement's - start apart)
        posed = False
        if isinstance(start, str) and job is not None and job.params.get("stacks") not in (None, ""):
            try:
                posed = refined_pose_job(project, job.params["stacks"]) is not None
            except Exception:                                  # noqa: BLE001 - unknown: as picks
                posed = False
        free = hs in ("lattice", "cylinder") or (isinstance(start, str) and not posed)
        hel = helical_of(project, job, s, S.box_a, lock=free, log=log)
        apix_ = S.box_a / b
        if hs == "lattice":
            start = hx.lattice_map(b, apix_, hel.outer_a, hel.rise_a, hel.twist_deg, hel.sym, dev=dev)
        elif hs == "cylinder":
            start = hx.cylinder_map(b, apix_, hel.outer_a, hel.inner_a, dev=dev)
        if hs != "map":
            start_kind = hs
            hel.axis_fit = False                         # (on z by construction)
        if free and not s.global_iters:
            w = (f"helical start '{start_kind}' without global_iters: each segment's phase about the axis is then only "
                 "searched locally (a traced filament's segments start at random phases) - set global_iters")
            hel.warnings.append(w)
            log(f"[tomo helical] warning: {w}")
        ignored = [f"mask {s.mask}"] if str(s.mask).lower() not in ("auto", "dynamic", "") else []
        ignored += ["local_reg"] if s.local_reg else []
        ignored += ["ref_denmod"] if s.ref_denmod else []
        if ignored:
            w = (f"not used in a helical refinement: {', '.join(ignored)} (its masks are its cylinders; local "
                 "regularisation and density-modified references are not measured on helices)")
            hel.warnings.append(w)
            log(f"[tomo helical] {w}")
        if s.sigma_rot_deg > 0:
            # (a helical refinement's axial moves change rot by the twist, so a prior on rot would fight them)
            w = "sigma_rot_deg is not used in a helical refinement; the rot prior is off"
            hel.warnings.append(w)
            log(f"[tomo helical] {w}")
        if not (s.sigma_tilt_deg > 0 or s.sigma_psi_deg > 0):
            w = ("no tilt / psi priors (sigma_tilt_deg, sigma_psi_deg 0): segments may turn away from their traced "
                 "axis; Refine3D's helical searches keep tilt within 15° and psi within 10° of the priors")
            hel.warnings.append(w)
            log(f"[tomo helical] warning: {w}")
        if not isinstance(start, (str, list, tuple)) and hs == "map" and not hel.axis_fit:   # its axis must be on z
            try:
                cc = hx.symmetry_cc(torch.as_tensor(start, dtype=torch.float32).to(dev), S.box_a / b, hel.rise_a,
                                    hel.twist_deg, hel.sym, hel.z_percentage, hel.outer_a or None)
                hel.start_cc = round(float(cc), 3)
                if cc < START_CC_WARN:
                    w = (f"the starting map agrees poorly with its own screw-symmetrised copy (cc {cc:.2f} < "
                         f"{START_CC_WARN}): its axis may not be on z, or the rise / twist may not be its symmetry - "
                         "align it (a Helical symmetry job on the map) or start from the segments' own map")
                    hel.warnings.append(w)
                    log(f"[tomo helical] warning: {w}")
            except Exception as e:                             # noqa: BLE001 - a check only
                log(f"[tomo helical] start map not checked ({e})")
    mask = s.mask
    box_auto = box_auto_of(s)
    if str(mask).lower() not in ("auto", "dynamic", "none", "sphere", "off", ""):
        refs = []
        # a given or static mask on the stacks' box (box_auto: refine resamples it to each working box), so the last
        # reconstruction's - the report's - mask is the one a run on the stacks' box has
        mb = S.c if box_auto and hel is None else b
        if str(mask).lower() == "static":             # from the starting map; a start from the data: its reconstruction
            h = None if not isinstance(start, str) else reconstruct_halves(S, mb, s.sym, res_start, dev=dev)
            if h is not None:
                refs = [0.5 * (h[0].real() + h[1].real())]
            else:
                # the start (a map or two half maps) read again on the stacks' box: the working box's copy lost the
                # shells past its Nyquist, and a mask from it differs from a full-box run's at the threshold
                full = start_at(mb) if start_at is not None and mb != b else start
                if isinstance(full, (list, tuple)):
                    full = 0.5 * (full[0] + full[1])
                refs = [_rebox(full, mb)]
            del h
        mask = solvent_mask_arg(project, mask, mb, S.box_a / mb, refs, res_start, s.diameter_a, log=log,
                                like=mask_like(s, job if mask_job is None else mask_job))
    elif str(mask).lower() in ("none", "sphere", "off", ""):
        mask = None
    else:
        mask = "auto"
    ref_prior = None
    if s.ref_denmod and hel is None:                   # RefineX: Refine3D's hook, the same density modification
        from .denmod import reference_prior
        ref_prior = reference_prior(from_a=s.ref_denmod_from_a, stage="half", log=log)
    lr_opts = None
    if s.local_reg and hel is None:
        from .jobs import local_reg_opts
        lr_opts = local_reg_opts(s)
    hold_from_start = None                             # (refine's rule: a reconstruction / own half maps: held at once)
    if not isinstance(start, (str, list, tuple)) and job is not None and hel is None:
        hold_from_start = _start_from_these_poses(project, job)
    kw = dict(sym=s.sym, n_iter=s.n_iter, res_start=res_start, step_start=s.step_start_deg,
              step_min=s.min_step_deg, n_local=s.n_local, diameter_a=s.diameter_a, b=b, solvent_mask=mask,
              sigma_tilt=s.sigma_tilt_deg, max_offset_a=s.max_offset_a, absorb_within_limit=s.absorb_within_limit,
              drop_frac=s.drop_frac, local_radius_a=s.local_radius_a,
              global_iters=s.global_iters, global_step=s.global_step_deg, global_cone=s.global_cone_deg,
              global_offset_a=s.global_offset_a, join_halves_a=s.join_halves_a, ref_prior=ref_prior,
              local_reg=lr_opts, wiener=s.wiener, sigma_psi=s.sigma_psi_deg, psi_flip=s.psi_flip,
              local_motion=s.local_motion, local_hyper=_local_hyper(s), reference_sign=reference_sign(S, s, start),
              helical=hel, dev=dev, log=log, sigma_rot=0.0 if hel is not None else s.sigma_rot_deg,
              hold_centre=bool(getattr(s, "hold_centre", False)), hold_from_start=hold_from_start,
              box_auto=box_auto, particle_scale=bool(getattr(s, "particle_scale", False)),
              particle_weight=str(getattr(s, "particle_weight", "off") or "off"),
              marginalize=int(getattr(s, "marginalize", 0) or 0),
              marginal_pose=str(getattr(s, "marginal_pose", "mean") or "mean"),
              step_rule=str(getattr(s, "step_rule", "moved") or "moved"),
              heldout_from_a=float(getattr(s, "heldout_from_a", 0.0) or 0.0),
              sigma_angle=float(getattr(s, "sigma_angle_deg", 0.0) or 0.0),
              sigma_origin_a=float(getattr(s, "sigma_origin_a", 0.0) or 0.0),
              align_lo_a=float(getattr(s, "align_lo_a", 0.0) or 0.0),
              subpixel_rotation=bool(getattr(s, "subpixel_rotation", False)))
    starts_rec = None
    if denovo_starts_apply(s, start, hel, project, job):
        # several short starts on a subset, each half set taking the start its own particles fit best (tomo_denovo);
        # then every particle from its picks against those half maps
        from . import tomo_denovo
        kw_s = dict(kw, ref_prior=None, local_reg=None, drop_frac=0.0, local_radius_a=0.0)

        def one(S_, n_iter, global_iters, log):
            return refine(S_, "reconstruct", **dict(kw_s, n_iter=n_iter, global_iters=global_iters, log=log))
        save = None
        if job is not None:                     # each start's half maps in data/NNN (heavy, purgeable: diagnostics)
            from .maputil import write_mrc

            def save(k, hs, apix_):
                os.makedirs(job.data_path, exist_ok=True)
                for i, h in enumerate(hs):
                    write_mrc(os.path.join(job.data_path, f"denovo_start{k}_half{i + 1}.mrc"),
                              h.detach().float().cpu().numpy(), apix_)
        picked = tomo_denovo.select_start(
            S, one, int(s.denovo_starts), int(s.denovo_particles), int(getattr(s, "seed", 0) or 0),
            s.join_halves_a, res_start, s.global_iters, log=log, save=save, diameter_a=s.diameter_a)
    else:
        picked = None
    if picked is not None and picked[0] is None:        # (no start possible or none scored: one run as before)
        starts_rec, picked = picked[2], None
    if picked is not None:
        halves, res0, starts_rec = picked
        if str(s.mask).lower() == "static":    # the static mask from the chosen start's map, not the picks' one
            from .jobs import solvent_mask_arg
            mb = S.c if box_auto else b
            kw["solvent_mask"] = solvent_mask_arg(project, "static", mb, S.box_a / mb,
                                                  [_rebox(0.5 * (halves[0] + halves[1]).to(dev).float(), mb)], res0,
                                                  s.diameter_a, log=log)
        g_main = min(int(s.global_iters), tomo_denovo.MAIN_GLOBAL_ITERS)
        b = working_box(S, s, res_start=res0)
        start = [_rebox(h.to(dev).float(), b) for h in halves]
        kw.update(res_start=res0, b=b, global_iters=g_main, n_iter=max(g_main + 1, s.n_iter - (s.global_iters - g_main)),
                  reference_sign=1, start_in_data_units=True)
        start_kind = "denovo_starts"
        del halves
    out = refine(S, start, **kw)
    if starts_rec is not None:
        out["denovo_starts"] = starts_rec
    if box_auto:
        out["write_box"] = int(S.c)                   # maps written on the stacks' grid (write_outputs)
    out["start"] = start_kind
    out["hel"] = hel
    return out, ref_prior, lr_opts


def _start_from_these_poses(project, job) -> bool:
    """Whether a refinement's reference map was made at the poses its stacks carry - the refinement behind them (the
    next step of a chain), or a reconstruction on the same stacks or on stacks with that refinement behind them - so
    the particles sit where that map is and the centre hold starts at once; else they register to it first."""
    try:
        ref, stacks = job.params.get("reference"), job.params.get("stacks")
        if ref in (None, "") or stacks in (None, "") or job.params.get("reference_map"):
            return False
        rj = project.job(ref)
        if rj.type == "TomoReconstructParticle" and str(rj.params.get("stacks")) == str(stacks):
            return True
        mine = refined_pose_job(project, stacks)
        if mine is None:
            return False
        if rj.id == mine.id:
            return True
        if rj.type != "TomoReconstructParticle" or rj.params.get("stacks") in (None, ""):
            return False
        theirs = refined_pose_job(project, rj.params["stacks"])
        return theirs is not None and theirs.id == mine.id
    except Exception:                                  # noqa: BLE001 - unknown: as a map from elsewhere
        return False


def reference_sign(S: TomoSet, s, start) -> int:
    """The sign a refinement's starting map is used with: +1 for a map (matter white) on white stacks; -1 on dark ones
    (TomoExtract invert off), turned again by invert_reference. A pair of half maps (this job's own earlier round) came
    from these stacks: +1."""
    if isinstance(start, (list, tuple)):
        return 1
    sign = 1 if getattr(S, "inverted", True) else -1
    return -sign if getattr(s, "invert_reference", False) else sign


def _write_refinement(project, job, S, out, s, start, ref_prior, lr_opts, seconds: float, log) -> dict:
    """A TomoRefine3D's outputs (write_outputs, its sharpening) and summary."""
    from .jobs import _sharpen_job_maps
    hel = out.get("hel")
    lab = s.sym if hel is None else (f"helical {out['helical']['rise_a']:.4g} Å / {out['helical']['twist_deg']:.4g}° "
                                     f"{hel.sym}")
    hm_, hrec_ = (None, None)
    if hel is None and job.params.get("stacks") is not None:     # a C1 refinement at a helical refinement's poses
        hm_, hrec_ = helical_pose_mask(project, job.params["stacks"], out["b"], out["apix"], out["halves"][0].device,
                                       log=log)
        if hrec_ is not None:
            out["helical_poses"] = hrec_["job"]                  # (recorded: a later C1 job walks on past this one)
    if str(s.mask or "auto").strip().lower() in ("none", "sphere", "off"):
        out["report_mask"], out["report_mask_kind"] = out["sphere"], "sphere (mask none)"  # as TomoReconstructParticle
    if hm_ is not None:                     # that refinement's helical mask: an extra FSC only (as TomoReconstructParticle)
        out["helical_fsc_mask"], out["helical_fsc_from"] = hm_, hrec_
    summ = write_outputs(project, job, S, out, s.sym, s.diameter_a, f"{job.name} · {S.n:,} particles · {lab}",
                         log=log, used=refine.last_used,
                         duplicate_a=0.0 if s.keep_duplicates else S.duplicate_distance)
    sharp = _sharpen_job_maps(project, job, s, log=log)
    summ.update(seconds=round(seconds, 1), res_start_a=s.res_start_a, start=out.get("start") or (
                "reconstruction" if isinstance(start, str) else "own_half_maps" if isinstance(start, (list, tuple))
                else "reference"), **({"sharpened": sharp} if sharp else {}))
    helical_summary(summ, out.get("helical"), hel)
    if out.get("denovo_starts"):                       # the de novo starts, their scores and the one chosen
        summ["denovo_starts"] = out["denovo_starts"]
    if ref_prior is not None:                          # RefineX: the density-modified references per iteration
        summ["ref_denmod"] = ref_prior.history
        from .refdenmod import old_job_note
        if old_job_note(job):
            summ["ref_denmod_note"] = old_job_note(job)
    if lr_opts is not None:
        summ["local_reg"] = dict(iterations=[r_["it"] for r_ in out["history"] if "local_reg" in r_], **lr_opts,
                                 **(next((r_["local_reg"] for r_ in reversed(out["history"]) if "local_reg" in r_), {})))
    if s.wiener > 0:
        summ["wiener"] = s.wiener
    if out.get("centre_hold"):     # the translation gauge: per iteration the move taken out (held), or the drift
        #                            from the start (not held), each half's mean centre in the map frame (Å, x y z)
        summ["centre_hold"] = dict(out["centre_hold"], drift_a=[r_["centre"]["drift_a"] for r_ in out["history"]
                                                                if "centre" in r_])
    c = out.get("contrast") or {}
    if c:
        summ["reference_contrast"] = dict(sign=c.get("sign"), scale=float(f"{c.get('scale', 0.0):.4g}"), z=c.get("z"),
                                          **({"half_scales": c["half_scales"], "half_z": c.get("half_z")}
                                             if c.get("half_scales") else {}))
        if c.get("warning"):
            summ.setdefault("warnings", []).append(c["warning"])
    _not_assessed(summ)
    return summ


# ------------------------------------------------------------------------------------------------ Live rounds
LIVE_ROUND_RESOLUTION = "last iteration's mask or sphere"   # a round's resolution_a (rec resolution_of)
LIVE_POLL_S = 10.0           # a continuous TomoRefine3D looks at its extraction this often
LIVE_MIN_PARTICLES = 1000    # first round once the extraction holds this many (job param live_min_particles)
LIVE_GROW = 0.5              # a new round once the extraction has grown by this share (param live_grow)
LIVE_RES_FACTOR = 1.5        # a later round starts from the best round's half maps low-passed to this x its resolution
LIVE_RETRY_S = 60.0          # a failed round (out of memory beside the session's other jobs, ...) is tried again after
LIVE_MAX_RETRIES = 3         # this, doubled each time, at most this many times in a row; then only once the extraction
                             # has grown by live_grow past the failed round (not at once: it would fail the same way)


def _extracted(project, ej) -> int:
    """Particles the extraction holds now (its summary, written after each pass's tables)."""
    try:
        return int(project.summary_of(ej).get("particles") or 0)
    except Exception:                                  # noqa: BLE001
        return 0


def _halves_of(project, job) -> dict:
    """{(series, uid): half 0 / 1} of the particles this job's best round refined. A Live round loads the extraction
    with them (TomoSet.load halves): a particle stays in the half set it was refined in. The extraction's split alone
    is not fixed per particle: TomoPick lays a series' particles again when its threshold changes, and the split by
    object is made again (EMPIAR-10164 replay: TS_03 at 0.08 instead of the automatic 0.0793 - all 10,468 shared uids at
    the same position, frame and sphere, 2,611 of them in the other half), so a particle refined in one half went on
    from that half's poses and map in the other - both halves then held its image."""
    try:
        q = read_poses(project, job)
    except Exception:                                  # noqa: BLE001 - no best round written yet
        return {}
    return {(int(a), int(b)): int(h) for a, b, h in zip(q["ts"], q["uid"], q["half"])}


def _with_poses(project, job, S: TomoSet, log) -> int:
    """The poses (rotation, origin) of this job's best round put on the particles it refined (by series and uid); the
    others keep their extraction's. Returns how many had one."""
    q = read_poses(project, job)
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(q["ts"], q["uid"]))}
    k = np.array([key.get((int(a), int(b)), -1) for a, b in zip(S.ts, S.uid)], np.int64)
    have = k >= 0
    if have.any():
        ang = np.c_[q["rot"], q["tilt"], q["psi"]].astype(np.float64)[k[have]]
        idx = torch.as_tensor(np.flatnonzero(have))
        S.Mp[idx] = _matrices(ang).to(S.Mp.dtype)
        S.off[idx] = torch.as_tensor(np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]][k[have]],
                                     dtype=S.off.dtype)
    # these particles hold the map where the best round left it (refine's hold_centre); new ones register to it
    S.hold_anchor = torch.as_tensor(have) if have.any() else None
    log(f"[tomo 3d] {int(have.sum()):,} particles start from the best round's poses, {int((~have).sum()):,} new")
    return int(have.sum())


# a Live round replaces the best round unless its FSC in one fixed mask crosses 0.143 more than 1 % coarser. Each
# round's own (auto) mask differs, and at ~20 Å it is no judge: EMPIAR-10164 (4 series, bin 2, C6) round 1 on 15,420
# particles read 18.19 Å in its mask, round 2 on 24,447 read 21.60 Å in its own and 19.76 Å in round 1's, yet 13.13 Å
# vs round 1's 16.69 Å unmasked. (RELION's mask_fsc.mrc, brought to bin 2, does not measure these maps: its corrected
# FSC falls back to the unmasked curve, abinitio.corrected_masked_fsc's bridge rule 2.)
# LIVE_FINAL_NOTE: the final round (all particles, from the user's reference) is the job's result, whatever the one-mask
# comparison says; the chained best round is kept in live/rNN. Against EMD-4015 (independent; mean FSC 25-12 Å in a
# 115 Å sphere after a C6-axis rotation and shift search) the chained best rounds read 0.153 and 0.147 in two replays,
# their final rounds 0.330 and 0.403 (the batch refinement from the reference 0.324); the one-mask comparison kept the
# chained round in the second replay (13.43 vs 16.67 Å), whose halves shared 2,611 particles (_halves_of)
LIVE_COMPARE_SLACK = 1.01


def _live_compare_what(s) -> str:
    m = str(s.mask or "auto").strip().lower()
    return "unmasked" if m in ("auto", "dynamic", "static", "none", "sphere", "off", "") else f"mask {s.mask}"


def _live_score(project, s, halves, b: int, apix: float, log=print, job=None) -> float:
    """A round's half maps in one fixed mask - the user's (a MaskCreate job / .mrc as the setting `mask`), else none
    (unmasked: the same for every round): the interpolated FSC 0.143 crossing (Å, phase-randomisation corrected)."""
    from .abinitio import corrected_masked_fsc
    from .jobs import solvent_mask_arg
    from .maputil import fsc_crossing
    h = [torch.as_tensor(x).float().cpu() for x in halves]
    m = str(s.mask or "auto").strip().lower()
    if m not in ("auto", "dynamic", "static", "none", "sphere", "off", ""):
        mask = torch.as_tensor(solvent_mask_arg(project, s.mask, b, apix, [], s.res_start_a, s.diameter_a, log=log,
                                                like=mask_like(s, job)))
    else:
        mask = torch.ones_like(h[0])
    f = corrected_masked_fsc(h[0], h[1], mask.float().cpu())
    return b * apix / max(float(fsc_crossing(np.asarray(f.cpu(), np.float64))), 1e-6)


def _live_compare(project, job, s, halves, b: int, apix: float, best: dict | None, log=print):
    """(new round, best round) by _live_score: the best round's as it was recorded (compare_a), else from the job's
    half maps (half1_unfil / half2_unfil); best None: (new, None)."""
    from .jobs import map_to_box
    from .maputil import read_mrc
    new = _live_score(project, s, halves, b, apix, log, job=job)
    if best is None:
        return new, None
    if best.get("compare_a"):
        return new, float(best["compare_a"])
    old = [map_to_box(*read_mrc(job.find(f)), b, apix) for f in ("half1_unfil.mrc", "half2_unfil.mrc")]
    return new, _live_score(project, s, old, b, apix, log, job=job)


def _live_refine(project, job, log=print) -> dict:
    """Continuous TomoRefine3D (param live, made by a Live STA session): one job refining round after round as its
    extraction (a live TomoExtract) grows. The first round once it holds live_min_particles, from the user's reference
    with the user's symmetry (the job's settings); each later one once it has grown by live_grow, on every particle
    extracted so far, from the best round - its poses (new particles: their picks') and each half set's own half map
    (low-passed to LIVE_RES_FACTOR x its resolution) -, half sets as the extraction made them. A
    round that comes out worse (FSC in one fixed mask, _live_compare; each round's own mask differs) does not replace
    the best: its maps go to data/NNN/live/rNN and the job's outputs stay the best round's. Once the collection is
    over (live_end) and the extraction has finished, a final round on every particle from the user's reference (the
    picks' poses, as a refinement after the collection) becomes the job's result (LIVE_FINAL_NOTE). A particle keeps
    the half set of the best round it was refined in (_halves_of). live_paused: no new
    round; live_stop: it ends."""
    from .maputil import read_mrc
    from .jobs import map_to_box
    from contextlib import ExitStack
    from .pipeline import input_done
    from .tomo_stream import _stamp
    s = settings_of(job, TomoRefine3DSettings)
    dev = gpu.default()
    keep = os.path.join(job.data_path, "live")
    os.makedirs(keep, exist_ok=True)
    lv = project.summary_of(job).get("live") or {}
    rounds = [dict(r) for r in lv.get("history") or []]
    best = next((r for r in rounds if r.get("round") == lv.get("best_round")), None)
    best_summ = {k: v for k, v in project.summary_of(job).items() if k != "live"} if best else None
    log(f"[{job.name}] live: refinement rounds as the particles come (first at "
        f"{int(job.params.get('live_min_particles') or LIVE_MIN_PARTICLES):,}; symmetry {s.sym})")

    def note(state, **kw):
        sm = project.summary_of(job)
        old = sm.get("live") or {}
        new = dict(old, state=state, rounds=len(rounds), history=rounds,
                   best_round=best["round"] if best else None, **kw)
        if old.get("state") != state:
            new["since"] = time.time()
        if new != old:
            project.write_summary(job, dict(best_summ or {k: v for k, v in sm.items() if k != "live"}, live=new))
    while True:
        j = project.job(job.id)
        P = j.params
        if P.get("live_stop"):
            note("ended")
            project.set_status(j, "cancelled", dict(project.summary_of(j)))
            return best_summ or {}
        ej = project.job(int(P["stacks"]))
        n = _extracted(project, ej)
        ok = [r for r in rounds if not r.get("error")]
        last = int(ok[-1]["extracted"]) if ok else 0            # (a failed round does not count as done)
        mn = int(P.get("live_min_particles") or LIVE_MIN_PARTICLES)
        grow = float(P.get("live_grow") if P.get("live_grow") is not None else LIVE_GROW)
        ending = bool(P.get("live_end")) and input_done(ej)
        # the collection over: one final round on every particle from the user's reference, as the batch chain refines
        # them; it becomes the job's result (LIVE_FINAL_NOTE) - again when particles came after an earlier final round
        stamp = _stamp(project, ej)              # (the extraction re-cut after a final round: a threshold changed)
        stamp = list(stamp) if stamp is not None else None
        final = ending and best is not None and not any(r.get("final") and not r.get("error") and
                                                        int(r.get("extracted") or 0) >= n and
                                                        r.get("input_stamp") in (None, stamp) for r in rounds)
        due = final or (n > last and ((not ok and n >= mn) or (ok and n >= last * (1 + grow)) or ending))
        streak = fails = retry_in = 0            # failures in a row (any input: the back-off) and ON THIS INPUT (the
        while streak < len(rounds) and rounds[-1 - streak].get("error"):    # cap: a re-cut extraction is a new input,
            streak += 1                          # tried again - else a job given up on was queued again for ever and
        while fails < streak and rounds[-1 - fails].get("input_stamp") in (None, stamp):   # finished at once;
            fails += 1                           # the back-off stays: each pass during the collection is a new input)
        given_up = False
        if due and streak:                   # the round failed: tried again after a back-off, LIVE_MAX_RETRIES times
            f_ = rounds[-1]
            if fails < LIVE_MAX_RETRIES:
                wait = LIVE_RETRY_S * 2 ** (min(streak, LIVE_MAX_RETRIES - 1) - 1)
                retry_in = wait - (time.time() - float(f_.get("ended") or f_["started"]))
                due = retry_in <= 0
            else:
                given_up = n < int(f_.get("extracted") or 0) * (1 + grow)
                due = not given_up
        if ending and given_up and final:    # the final round failed every time: the best chained round stays
            log(f"[{job.name}] live: the final round failed {fails} times ({rounds[-1].get('error')}): the job keeps "
                f"round {best['round']}'s result")
            note("ended", gave_up_at=time.time())
            _drop_stacks(project, ej, log, own=job.id)
            project.set_status(j, "finished", dict(project.summary_of(j)))
            return best_summ
        if ending and given_up and best is None and input_done(ej):
            note("failed")
            raise ValueError(f"no refinement round: it failed {fails} times ({rounds[-1].get('error')})")
        if due and not P.get("live_paused"):
            k = len(rounds) + 1
            from .tomo_stream import SlotAbandoned, work_slot
            slot = ExitStack()                   # (one of the GPU's work slots for the round: tomo_stream.work_slot)
            try:
                slot.enter_context(work_slot(project, j, log))
            except SlotAbandoned:                # (paused or stopped while it waited: no round)
                slot.close()
                continue
            note("refining", round=k, extracted=n)
            t0 = time.time()
            rec = dict(round=k, extracted=n, started=t0, input_stamp=stamp, **({"final": True} if final else {}))
            S = start = start_at = out = ref_prior = None
            try:
                S = TomoSet.load(project, ej.id, dev, log=log, dedup_a=s.duplicate_distance_a,
                                 diameter_a=s.diameter_a, keep_duplicates=s.keep_duplicates,
                                 halves=None if best is None else _halves_of(project, job))
                if getattr(S, "halves_kept", 0):
                    log(f"[{job.name}] {S.halves_kept:,} particles keep the half set they were refined in (their picks "
                        "were laid again with another split, e.g. after a threshold change)")
                b = working_box(S, s, None if best is None or final else
                                min(s.res_start_a, LIVE_RES_FACTOR * float(best["resolution_a"])))
                if best is None or final:
                    start, res0 = _reference(project, job, S, b, s, log=log), None
                    start_at = lambda bb, S=S: _reference(project, job, S, bb, s, log=lambda *a: None)  # noqa: E731
                    if isinstance(start, str):
                        raise ValueError("a Live refinement starts from your reference: give reference_map or a "
                                         "reference job")
                    if final:
                        log(f"[{job.name}] round {k} (final): from your reference on all {S.n:,} particles, as a "
                            "refinement after the collection would")
                else:
                    _with_poses(project, job, S, log)
                    start_at = lambda bb, S=S: [map_to_box(*read_mrc(job.find(f)), bb, S.box_a / bb).to(dev)  # noqa
                                                for f in ("half1_unfil.mrc", "half2_unfil.mrc")]
                    start = start_at(b)
                    res0 = min(s.res_start_a, LIVE_RES_FACTOR * float(best["resolution_a"]))
                    log(f"[{job.name}] round {k}: from round {best['round']}'s half maps ({best['resolution_a']} Å), "
                        f"low-passed to {res0:.1f} Å, on {S.n:,} particles")
                out, ref_prior, lr_opts = _refine_from(project, S, b, start, s, dev, log, res_start=res0,
                                                       start_at=start_at, mask_job=job)   # (mask: the user's reference)
                res = float(out["res"])
                # a round's resolution_a is its last iteration's alignment control (the corrected FSC in that
                # iteration's mask or sphere, first shell below 0.143): the number rounds start and are ranked from;
                # a best round also records the job's headline (resolution_solvent_mask_a, the whole map's mask)
                rec.update(particles=int(S.n), resolution_a=round(res, 2), resolution_of=LIVE_ROUND_RESOLUTION,
                           seconds=round(time.time() - t0, 1))
                cmp_new = cmp_best = None              # every round in one fixed mask (their own masks differ)
                try:
                    cmp_new, cmp_best = _live_compare(project, job, s, out["halves"], out.get("b", b),
                                                        out.get("apix", S.box_a / b), best, log)
                except Exception as e:                 # noqa: BLE001 - then by the refinement's own numbers
                    log(f"[{job.name}] round {k}: not measured in one mask ({type(e).__name__}: {e})")
                rec.update(compare_a=None if cmp_new is None else round(cmp_new, 2))
                better = best is None or final or (res < float(best["resolution_a"]) if cmp_new is None or
                                                   cmp_best is None else cmp_new <= LIVE_COMPARE_SLACK * cmp_best)
                if final and best is not None:         # the final round is the job's result (LIVE_FINAL_NOTE): the
                    d = os.path.join(keep, f"r{int(best['round']):02d}")    # chained best round's maps kept apart
                    os.makedirs(d, exist_ok=True)
                    for name in ("half1_unfil.mrc", "half2_unfil.mrc", "map_nomask.mrc"):
                        f_ = job.find(name)
                        if f_ and os.path.exists(f_):
                            shutil.copyfile(f_, os.path.join(d, name))
                    for r_ in rounds:
                        if r_.get("round") == best["round"]:
                            r_.update(kept_in=project.rel(d))
                if best is not None and cmp_best is not None:
                    log(f"[{job.name}] round {k} vs round {best['round']} in one mask ({_live_compare_what(s)}): "
                        f"{cmp_new:.2f} vs {cmp_best:.2f} Å (interpolated FSC 0.143)")
                if better:
                    best_summ = _write_refinement(project, job, S, out, s, start, ref_prior, lr_opts,
                                                  time.time() - t0, log)
                    rec.update(best=True, resolution_solvent_mask_a=best_summ.get("resolution_solvent_mask_a"))
                    if best is not None and cmp_best is not None and res >= float(best["resolution_a"]):
                        log(f"[{job.name}] round {k}: its own mask reads {res:.2f} Å (round {best['round']}: "
                            f"{best['resolution_a']} Å), but it is the better map in one mask")
                    best = rec
                    # (a given mask - a MaskCreate job, an .mrc, static - is the headline's: write_outputs)
                    where = (f"in the given mask ({s.mask})" if out.get("mask_given") else "in the whole map's mask")
                    log(f"[{job.name}] round {k}: {res:.2f} Å ({LIVE_ROUND_RESOLUTION}; the job's headline "
                        f"{best_summ.get('resolution_solvent_mask_a')} Å {where}) on {S.n:,} particles - the best "
                        "so far")
                else:
                    d = os.path.join(keep, f"r{k:02d}")
                    os.makedirs(d, exist_ok=True)
                    h1, h2 = out["halves"]
                    for name, v in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map_nomask.mrc", out["map"])):
                        ab._save_mrc(os.path.join(d, name), v, out["apix"])
                    rec.update(best=False, kept_in=project.rel(d))
                    one = "" if cmp_best is None else f"; in one mask {cmp_new:.2f} vs {cmp_best:.2f} Å"
                    log(f"[{job.name}] round {k}: {res:.2f} Å on {S.n:,} particles - worse than round "
                        f"{best['round']} ({best['resolution_a']} Å{one}): kept apart in {project.rel(d)}; the job's maps "
                        "stay the best round's and the next round starts from them")
                S = start = start_at = out = ref_prior = h1 = h2 = None    # (nothing of the round held between rounds)
            except Exception as e:                     # noqa: BLE001 - a round that fails: tried again (LIVE_RETRY_S)
                S = start = start_at = out = ref_prior = None
                # (its images, start maps and host-ledger reservation given back before the back-off: a failed round
                # kept them for minutes - hours after a give-up)
                rec.update(error=f"{type(e).__name__}: {e}"[:400], seconds=round(time.time() - t0, 1),
                           ended=time.time())
                log(f"[{job.name}] round {k} failed: {rec['error']}" + (
                    f" - tried again in {LIVE_RETRY_S * 2 ** (min(streak + 1, LIVE_MAX_RETRIES - 1) - 1):.0f} s"
                    if fails + 1 < LIVE_MAX_RETRIES else
                    f" - {fails + 1} times in a row: again once the particles grow by {grow:.0%}"))
                if ending and best is None and fails + 1 >= LIVE_MAX_RETRIES:
                    rounds.append(rec)
                    slot.close()
                    note("failed")
                    raise
            rounds.append(rec)
            slot.close()
            release_cache()
            _drop_stacks(project, ej, log, own=job.id)       # (the generations this round read, once re-cut: no reader left)
            note("waiting", **({} if rec.get("error") else {"gave_up_at": None}))
            continue
        if ending and n <= last and not final:
            if best is None:
                raise ValueError(f"no refinement round: {n} particles extracted")
            log(f"[{job.name}] live: the collection is over - {len(rounds)} rounds, the best round {best['round']} "
                f"({best['resolution_a']} Å on {best['particles']:,} particles)")
            note("ended")
            _drop_stacks(project, ej, log, own=job.id)
            project.set_status(j, "finished", dict(project.summary_of(j)))
            return best_summ
        note("paused" if P.get("live_paused") else ("waiting_particles" if n < mn and not ok else
                                                    ("retrying" if retry_in > 0 else "waiting")),
             extracted=n, need=(int(math.ceil(int(rounds[-1].get("extracted") or 0) * (1 + grow))) if given_up else
                                mn if not ok else int(math.ceil(last * (1 + grow)))),
             retry_in=round(retry_in) if retry_in > 0 else None)
        time.sleep(LIVE_POLL_S)
