# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The settings every refinement job shares: how particles are aligned and inserted.

Refine3D, LocalRefine and HeteroRefine inherit RefineCore and add their own fields. A job that needs another default
redefines the field (with the measurement in its comment); a job that cannot run with a core setting names it in its
UNSUPPORTED = {field: reason}: the form leaves it out and any value but the default is refused with the reason
(jobspec.schema / coerce). A new alignment or insertion option goes here, once.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

STEP_MIN_AUTO_BASE = 0.5        # min_step_deg "auto": the finest step before the pose posterior asks for a finer one (a
                                # job type may set its own as the class attribute STEP_MIN_AUTO_BASE: LocalRefine 0.3)


@dataclass
class RefineCore:
    sym: str = "C1"                 # point-group symmetry, the user's choice (C1, Cn, Dn, T, O, I)
    n_iter: int = 10                # iterations of local orientation search
    res_start_a: float = 0.0        # first alignment resolution (0: the reference job's resolution, at least 8 A; 30 A
                                    # without a poses job, or Refine3D's search_res_elements). The reference is
                                    # low-passed to it
    max_res_a: float = 0.0          # finest resolution loaded (0: Nyquist)
    n_local: int = 1                # local search half-width: (2n+1)^2 tilts x (2n+1) in-plane angles per iteration
    prior_deg: float = 0.0          # Gaussian prior (deg, sigma) on each particle's orientation about its starting pose,
                                    # added to every local-search score (RELION's sigma_ang); 0: none. With relax_sym, the
                                    # angle to the nearest copy of the starting pose. Several models: every model's
                                    # prior about the same pose (needs global_search off)
    prior_a: float = 0.0            # ... Gaussian prior (A, sigma) on the shift about the starting shift; 0: none
    relax_sym: str = ""             # a point group the particle nearly has (the user's, never applied unless the user states it; e.g. D2 for a
                                    # tetramer with one subunit changed): every iteration's local search also covers
                                    # each of its copies of every pose, so an asymmetric feature can move a particle to
                                    # the copy that fits it (relaxed symmetry). Empty: off. Costs |group| x the search
    min_step_deg: str = "auto"      # finest angular step (deg), or "auto": STEP_MIN_AUTO_BASE (0.5), one halving finer
                                    # (0.25) when the poses at it are more precise than the grid - a pass there whose
                                    # median pose posterior is narrower than abinitio.STEP_MIN_AUTO_SD steps (measurements
                                    # there: apoferritin at 1.95 A gained 0.005 map-model at 1.6x the time; beta-gal at
                                    # 2.95 A lost 0.003, and auto keeps it at 0.5). The step halves once < 30% of
                                    # particles move. Summary key step_min: the step used and why
    drop_frac: float = 0.0          # share of worst-fitting particles left out of each reconstruction. 0.1 bought nothing:
                                    # INX-6 C8 3.61 A either way (unmasked 3.89 with 0.1, 3.84 with 0), beta-gal 2.87 A
                                    # either way - and 10 % of the particles were silently missing from the map
    limit_tilt_deg: float = 0.0     # view directions searched (0: the whole sphere): X > 0 only
                                    # side views (tilt X - 180 - X), X < 0 only top and bottom views (tilt below |X| or
                                    # above 180 - |X|); tilt in the map's frame, a pose inside when any symmetry copy is
                                    # (viewlimit.py). Every search keeps to it (global, rescue, local, marginalisation,
                                    # helical); starting poses outside move to the nearest edge and are searched again
                                    # over the views inside. Helical: with the tilt range (refused only when none of 90 +-
                                    # helical_tilt_range_deg is left). 0 gives the same map as no limit at all (beta-gal
                                    # 4,452 D2: max diff 6e-6 sd). Beta-gal from the ab initio poses, interp. corrected
                                    # FSC, without searching the moved starts and without refining the grid: 0
                                    # 3.125 A, 30 3.144 A (13 % of the start poses moved in), -40 3.523 A (77 % moved);
                                    # with both (default settings): 0 2.963 A, 30 3.010 A; every final pose in
                                    # its band (docs/guide-spa.md)
    limit_tilt_min_deg: float = 0.0  # ... advanced: the top cap's edge instead of |limit_tilt_deg| (deg; 0: from it) - in C1
                                    # a top and a bottom view differ, so the caps may differ; the sign of limit_tilt_deg
                                    # still says what is kept (+: tilt min..max, -: tilt <= min or >= max)
    limit_tilt_max_deg: float = 0.0  # ... the bottom cap's edge instead of 180 - |limit_tilt_deg| (deg; 0: from it)
    diameter_a: float = 0.0         # particle diameter for the mask (0: from the extraction)
    mask: str = "auto"              # solvent mask during refinement: "auto" (dynamic: made from the map every iteration
                                    # below 15 A, masking.auto_mask), "static" (made once from the starting map, then
                                    # fixed), "none" (the soft particle sphere only; the reported resolution is then
                                    # the corrected FSC in a solvent mask made from the final map), or a MaskCreate
                                    # job / .mrc path
    mask_tighten: str = "off"       # with mask "auto": how the dynamic mask follows the resolution (masking.tighten_settings).
                                    # "off": as always (low-pass 1.5 x res at least 8 A, at most a quarter of the box but never below 15 A: masking.lowpass_for, 5 noise sd, 3 A of ones and a
                                    # 6 A edge at every resolution); "edges": ones 3 -> 1.5 A, edge 6 -> 4.5 A between 8
                                    # and 3 A; "peak": a dynamic mask (low-pass at the resolution, threshold 20 %
                                    # of the peak, ones 6 A, edge 8 A); "peak_edges": peak with ones 6 -> 3 A, edge 8 -> 5
                                    # A. Each iteration's mask volume is in the history. Map-model band mean against
                                    # docked models (default settings / Membrane or flexible; scripts/refine_presets_eval.py):
                                    #   HCN1 39,352 C4, 5U6O 4.5-3.6 A: off 0.5227 / 0.6680, edges 0.5296 / 0.6691,
                                    #     peak 0.5242 / 0.6732, peak_edges 0.5360 / 0.6755
                                    #   CB1 90,992 C1, 6N4B 4.0-3.3 A: off 0.2856 / 0.4256, edges 0.2900 / 0.4291,
                                    #     peak 0.2890 / 0.4267, peak_edges 0.2973 / 0.4202
                                    #   beta-gal 4,277 D2, 6CVM 3.5-2.8 A: off 0.6126 / 0.6370, edges 0.6137 / 0.6362,
                                    #     peak 0.6116 / 0.6370, peak_edges 0.6140 / 0.6360
                                    # With Membrane or flexible, peak_edges shrank the CB1 mask from 0.85 to 0.29 M A^3
                                    # and cut into the protein (reported 3.64 -> 3.49 A while the map got worse). Every
                                    # tighter mode reports more than the map gains (the FSC of a smaller mask): judge it
                                    # against a model. Off by default: no mode gained on all three data sets with
                                    # both settings
    grid_correct: bool = False      # gridding correction of the 3D spectra; measured neutral or worse (guide-spa.md): off
    local_reg: bool = False         # local regularisation of the references (localreg.py): each half's
                                    # reference weighted band by band and region by region by its local SNR from that
                                    # half's own map (local power in a window against the band's noise in the mask) - no
                                    # comparison of filtered maps with an independent reconstruction. Membrane-or-flexible
                                    # settings with nu replaced by this (map-model band mean): HCN1 0.613 -> 0.621, CB1
                                    # 0.545 -> 0.556, beta-gal 0.654 -> 0.669; docs/local-regularisation.md
    local_reg_window: float = 1.0   # ... the local power window's sigma in wavelengths of each band (1.5 with kappa 2:
                                    # HCN1 0.609, CB1 0.560-0.562, beta-gal 0.670; 1 with kappa 3: 0.621, 0.556, 0.669)
    local_reg_power: float = 1.0    # ... gain (2 s / (1 + 2 s)) ** power (1: the Wiener weight; 0.5, the uniform
                                    # weighting's form: HCN1 0.609 -> 0.602, CB1 0.560 -> 0.561)
    local_reg_kappa: float = 3.0    # ... standard errors of the local power left out of the SNR (noise alone -> 0)
    local_reg_noise: str = "fsc"    # ... the noise per band: "fsc" (inside the mask: the masked half's band power x
                                    # (1 - FSC), the global curve) or "solvent" (the half map outside the mask; the error
                                    # inside the particle is 1.5-3x the solvent's: HCN1 0.587 vs 0.609, CB1 0.550 vs 0.560)
    local_reg_rho_max: float = 20.0  # ... with ref_denmod: the largest per-shell SNR gain of the modified map over the
                                    # raw half credited to its bands (1: HCN1 0.621 -> 0.620, CB1 0.560 -> 0.554)
    local_reg_stats: str = "raw"    # ... with ref_denmod: "raw" (gains from the raw half, SNR scaled by rho) or "modified"
                                    # (from the modified map itself, its noise from its cross-validated FSC: HCN1 0.609 ->
                                    # 0.605, CB1 0.560 -> 0.560, beta-gal 0.670 -> 0.670)
    local_reg_gain: str = "wiener"  # ... "wiener": gain (2 s / (1 + 2 s)) ** power; "hard": each band kept whole where
                                    # the local SNR supports it (2 s / (1 + 2 s) >= 0.5), dropped below 0.143 (EXPERIMENTAL)
    local_reg_mask_floor: float = 1.0   # ... < 1: the references' mask times floor + (1 - floor) x each region's signal
                                    # fraction (mean gain of the bands between 2 x res and res): the micelle weighted down
                                    # in the alignment. With align_res_factor 2 and noise_groups (map-model HCN1 / CB1 /
                                    # beta-gal): 1 0.643 / 0.588 / 0.670, 0.6 0.658 / 0.588, 0.3 0.669 / 0.568 / 0.671
    align_res_factor: float = 1.0   # the alignment band's last shell 1.15 x this x box / res + 3 (and the iterations'
                                    # reconstruction band with it). With local_reg (mask_floor 0.3): 1 0.653 / 0.547 /
                                    # 0.670, 1.5 0.657 / 0.555 / 0.671, 2 (+ noise_groups) 0.669 / 0.568 / 0.671; ~1.7-1.9x
                                    # the time on HCN1 / CB1 (the references and the E-step's band grow)
    noise_groups: str = "off"       # "micrograph": the local search weights each particle's shells by its micrograph's
                                    # residual noise spectrum (shrunk towards the global one with 50 particles' weight);
                                    # "off": one spectrum. HCN1 / CB1 / beta-gal +0.002 / +0.006 / +0.001 (align 1.5)
    ref_denmod: bool = False        # "RefineX": each half set's alignment reference density-modified every iteration
                                    # from that half's own data (denmod.reference_prior -> refdenmod.refine_half: its
                                    # noise from two groups of its own particles at the global per-shell FSC level, its
                                    # own masks and prefilter, the combination Stein-corrected; weighted by the images'
                                    # SNR plus the modification's own additive gain); the reconstructions and their FSC
                                    # are the images' as always. Map-model band mean, 3 half splits, pad 2 (RTX PRO
                                    # 4000): beta-gal (D2, 4.4k, 6CVM, 3.5-2.8 A) off 0.5447, on 0.5526; HCN1 (C4, 39k,
                                    # 5U6O, 4.5-3.6 A) 0.6907 -> 0.7085; CB1 (C1, 91k, 6N4B, 4.5-3.6 A) 0.6410 on, 0.6075
                                    # off (RTX PRO 6000). Judge it by a model: the half-map FSC gains more than the map.
                                    # The hook adds one back-projection of each half's particles per iteration and 5-30 s
                                    # at box 240-256 (RTX PRO 4000).
    ref_denmod_from_a: float = 6.0  # ... once the refinement is finer than this (A)
    ref_denmod_strength: float = 1.0     # ... the reference moved this far from the input map to the modified one (0-1)
    marginalize: int = 0           # each particle inserted at its this many best local poses, weighted by their posterior
                                    # (pose marginalisation); 0: only the best pose. 4 (FSC 0.143 crossing,
                                    # interpolated): beta-gal box 240 3.030 -> 3.020 A, box 320 2.987 -> 2.963 (2.909
                                    # with subpixel); INX-6 3.634 -> 3.633 A (with subpixel) at 1.4x the time
    noise_model: str = "residual"   # likelihood weights per shell: "residual" (noise from the residual at the best pose),
                                    # "white" (unweighted; diagnostic)
    noise_start: bool = False       # EXPERIMENTAL: the first search's noise spectrum measured on the images (their
                                    # background power, a deterministic sample; abinitio.noise_spectrum) instead of 1 at
                                    # every shell. Later iterations use the residual spectrum either way. Not for helical.
                                    # Off: no gain measured, on vs off, same seeds. Default route, map-model FSC, top band:
                                    # beta-gal -0.0008, HCN1 -0.0028 (repeat of a run -0.0001 / -0.0015). global_iters 1:
                                    # HCN1 -0.034 on 3 of 3 seeds: with 1 at every shell the likelihoods are too small
                                    # for that search's + 3 to adopt anything (poses as without it); measured, 48 % of
                                    # the particles move at 12 A and the map is worse. No poses: HCN1 -0.008, beta-gal +0.001
    particle_scale: bool = True     # a contrast scale per particle, fitted every
                                    # iteration, used in every pose search (local, global, rescue, helical: one model) and
                                    # the reconstruction. INX-6 C8 (100k, box 240, CtfRefine x 2), corrected FSC 0.143
                                    # / 0.5, mean FSC 4.5-3.5 A, 6KFH map-model FSC 0.5 / mean 4.5-3.5 A: 3.594 / 3.953 /
                                    # 0.494 / 3.755 / 0.607 -> 3.556 / 3.919 / 0.520 / 3.648 / 0.622. On by default (same
                                    # particles, poses and half maps, map-model mean, refine_presets_eval.py; runs repeat
                                    # to 0.0003): beta-gal 4,277 (6CVM, 4-3 A) 0.7573 -> 0.7609, beta-gal 5,143 0.7778 ->
                                    # 0.7824, HCN1 39k (5U6O, 4.5-3.6 A) 0.4753 -> 0.4962, no slower (bgal 180 -> 173 s,
                                    # HCN1 121-192 -> 89 s); off = the model a x projection with a = 1
    particle_weights: bool = False  # weight each particle by a relative B-factor: fitted every iteration finer than
                                    # particle_weights_from_a at its pose against the map of the other quarter of its
                                    # own half set, shrunk toward the population (empirical Bayes), and put on its CTF
                                    # as exp(-B |k|^2 / 4) - in the reconstruction (Wiener insertion: a particle whose
                                    # high-resolution signal fades early adds little there) and the pose search alike
                                    # (pweights.py; summary particle_weights, table column weight_b). Not with
                                    # several models; turns active sets off. Simulated 30 % of particles with B +250
                                    # A^2: map FSC to the truth 6-3.2 A 0.888 -> 0.914 (true B 0.915). Same start, one
                                    # shared mask, map-model FSC in the docked model's mask (from 4 A, fits per half):
                                    # beta-gal 4,452 (D2, 6CVM, 3.5-2.8 A) 0.5541 -> 0.5577 (weights given to random
                                    # particles 0.5516), FSC 0.143 2.949 -> 2.952 A, 78 -> 93 s; apoferritin
                                    # EMPIAR-10216 15,514 (O, 7A4M, 2.4-1.9 A) 0.7011 -> 0.7060 (2.1-1.8 A 0.4642 ->
                                    # 0.4727; shuffled 0.6907), 1.940 -> 1.931 A, 287 -> 436 s. Weight at the band
                                    # edge 5 / 95 %: 0.57 / 1.19 (beta-gal), 0.26 / 2.06 (apoferritin, 11 capped at 4).
                                    # Off: small gains at 1.2-1.5x the time
    particle_weights_from_a: float = 4.0  # ... from the first iteration finer than this resolution (A). Beta-gal only:
                                          # from 8 A the population's spread of B grew over the iterations (sd 11 ->
                                          # 27 A^2, a feedback through the poses: the weights enter the search too),
                                          # from 4 A it stayed at 12 A^2 with the same map (0.5576 vs 0.5578, fit with pooled halves)
    wiener: float = 0.0             # > 0: half maps regularised by the FSC (Wiener / MAP, the tau2 term of Scheres
                                    # 2012a with this fudge factor, 1 = as published); 0: a fixed small regulariser
    regulariser: str = "fixed"      # how the half maps are solved: "fixed" (2 % of each shell's mean weight), the only
                                    # one: "sampling" (a Wiener term measured from both halves' voxels, which reached the
                                    # alignment references) was removed - refused at make; an older job with it runs
                                    # "fixed" with a note (jobspec.RETIRED_VALUES). Measured before: synthetic preferred
                                    # views cc to the truth 0.66-0.77 -> 0.76-0.81, the in-house set no different, real
                                    # beta-gal 4,452 (even views, High resolution) map-model 0.558 -> 0.423
    pad: int = 0                    # padding of the 3D spectra: 0 automatic (2 if it fits the GPU, else 1), 1 or 2
    pose_fine: int = 1              # EXPERIMENTAL: the local search
    #                                 grid subdivided this many times inside the same bounds (rotations step / n apart,
    #                                 shifts the shift step / n; no sub-pixel parabola then). 1: the usual 3 x 3 x 3 x 9.
    #                                 Beta-gal 3,953 refined from moved poses, map-model 3.5-2.8 A: 2 +0.006 alone,
    #                                 +0.001 with soft_mass; 2x the time per iteration (with soft_mass 2.3x). HCN1
    #                                 (4.5-3.6 A): +0.015 alone, +0.027 with soft_mass (0.388 -> 0.415), 3-4x the time
    pose_window: float = 1.0        # EXPERIMENTAL: the local search's half-widths times this (same spacing). Beta-gal:
    #                                 the median particle's posterior (sd 0.2 deg, 0.1 A) fits in 2, a tenth of the
    #                                 particles' does not fit in 6; with soft_mass 2 +0.002 - 0.003, 4 - 8x the time.
    #                                 HCN1's posterior fills even 2: with soft_mass and pose_fine 2 +0.040 (0.415 ->
    #                                 0.455) at 5x again (1,200-1,450 s per iteration); 153k beta-gal: out of memory
    soft_mass: float = 0.0          # EXPERIMENTAL: each particle inserted at the fewest local poses holding this share of
    #                                 its local posterior (0.99), weighted, instead of the best one (0 off; replaces
    #                                 marginalize). Beta-gal map-model 3.5-2.8 A +0.014 at fixed poses, +0.019 over the
    #                                 default in refinement (marginalize 4: +0.013), 1.6-2x the time per iteration;
    #                                 C1 +0.029. HCN1 4.5-3.6 A +0.042 (0.346 -> 0.388), 5-6x per iteration; all
    #                                 153k beta-gal +0.007 (2 seeds +0.0075), 3.1-4.5x. Synthetic (6 sets, C1): FSC
    #                                 with the truth +0.000-0.002 at fixed poses but -0.008 to -0.011 at 4-3.4 A in
    #                                 refinement, half maps overstating it more
    soft_max: int = 1024            # ... at most this many poses per particle (a share converges with fewer: 0.9 = 466
    #                                 poses matched a cap of 4096)
    pose_temperature: float = 0.0   # EXPERIMENTAL: temperature of soft_mass / marginalize weights against the full
    #                                 likelihood (0: 2, as always). Beta-gal soft_mass at fixed poses: 3 +0.002 - 0.004 over
    #                                 2 at the same window (refinement +0.004); HCN1 refinement 3 -0.014; synthetic: 1
    #                                 no better than 2
    soft_final: int = 0             # iterations with soft insertion (share 0.99 of each particle's local posterior) after
    #                                 the hard refinement ends (n_iter or converged), at its last step; the final map,
    #                                 FSC and poses come from the last of them (0 off; replaces marginalize there).
    #                                 Plain / 1 / plain again, map-model
    #                                 FSC in the model's mask, top band: beta-gal 4,452 +0.016, 153k +0.026, T20S
    #                                 +0.019, HCN1 +0.012, CB1 +0.006, INX-6 +0.004, TRPV1 +0.003, GLP-1R +0.008,
    #                                 PfCRT +0.009, Pf80S +0.0008, tri-snRNP +0.011 (repeats within 0.002); synthetic
    #                                 FSC with the truth -0.0001 - +0.003; 2 no better than 1; the job 1.2 - 1.8x as
    #                                 long. Off by default because of that extra time
    insertion: str = "best"         # how each particle goes into the map, one choice over the detailed settings above
                                    # (INSERTION): "best" its best pose (marginalize / soft_* as set), "final" one soft
                                    # final iteration (= soft_final 1: +0.001 to +0.026 map-model on 11 data sets, the
                                    # job 1.2 - 1.8x), "top4" its 4 best poses weighted (= marginalize 4), "every" soft
                                    # insertion in every iteration (= soft_mass 0.99, experimental: worse on simulated
                                    # data). A detailed setting changed from its default wins over the choice
    sharpen: bool = True            # sharpen the final half maps with the job's own mask and compute their local
                                    # resolution (sharpened.mrc, postprocess.png, localres.mrc ...; a few seconds), as a
                                    # Sharpen job with mask "refine" would - no separate job needed
    local_res: bool = True          # ... including the local resolution
    mtf: str = ""                   # ... detector MTF (RELION .star, "auto": found from the movies, "ideal") for the sharpening; empty: none
    mtf_apix: float = 0.0           # ... the pixel size (A) the MTF refers to (0: the map's)
    ewald: str = "off"              # Ewald sphere curvature correction (abinitio.refine_particles, reconstruct.backproject,
                                    # ewald.py): off; +1 / -1 = every reconstruction with that sign of the side bands
                                    # (the wrong one is worse than none); both = the iterations flat, the last
                                    # reconstruction flat, +1 and -1 and the best kept by the corrected masked FSC in the
                                    # top band (summary "ewald", ewald_fsc.png; 3 more back-projections); auto = the sign a
                                    # CtfRefine behind the particles measured (its ewald_check), else off. Matters for
                                    # thick particles at high resolution
                                    # (curvature lambda k^2 / 2 x diameter ~ a Fourier voxel). TMV (180 A wide, helical,
                                    # 11,557 segments, 300 kV, after CtfRefine): off / +1 / -1 2.333 / 2.318 / 2.428 A,
                                    # mean FSC 2.3-2.0 A 0.083 / 0.101 / 0.043. Off by
                                    # default: the sign is not known in advance, and the wrong sign gives a worse map
                                    # than no correction
    subpixel: bool = True           # shifts between the 3 x 3 grid points (joint x/y quadratic at an interior maximum,
                                    # per-axis fallback); the grid stops at a quarter pixel. Per-axis interpolation,
                                    # FSC 0.143 crossing: beta-gal box 240 3.030 -> 3.014 A, box 320 2.987 -> 2.963 A;
                                    # INX-6 3.634 -> 3.633 A (with marginalize 4)
    save_iterations: bool = False   # keep every iteration's FSC curves (data/..._iterations.json) and each particle's
                                    # angle / shift change and fit per iteration (particle table columns d_angle_itNN,
                                    # d_shift_itNN, fit_itNN): convergence, particles that keep jumping
    keep_duplicates: bool = False       # expert override: keep particles picked twice (centres closer than half the
                                        # picking diameter on one micrograph; counted and logged) - pairs in different
                                        # half sets inflate the FSC, and the half-set record says so
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting


CORE_FIELDS = tuple(f.name for f in fields(RefineCore))


def unsupported(cls) -> dict:
    """{core field: why this job cannot run with it} of a settings class ({} for others)."""
    return dict(getattr(cls, "UNSUPPORTED", None) or {})


def changed_defaults(cls) -> dict:
    """{core field: (the core's default, this job's)} for the defaults a job's settings class changes."""
    core = {f.name: f.default for f in fields(RefineCore)}
    return {f.name: (core[f.name], f.default) for f in fields(cls) if f.name in core and f.default != core[f.name]}


# ------------------------------------------------------------------------------- settings -> the engine's arguments
# One row per abinitio.refine_particles argument that is a function of the core settings alone: (argument, the core
# fields it reads - the first decides whether a job supports it -, how). The only place where a core setting becomes an
# engine argument; a job adds its own arguments (its start, half sets, masks, priors) after it. What the core settings
# hold besides: res_start_a / max_res_a / diameter_a / mask / ewald / sharpen ... / gpus / scratch / keep_duplicates are
# read by each job's loading, start and report stages (DRIVER_FIELDS).
def step_min_value(s) -> tuple[float, bool | str]:
    """min_step_deg -> (the finest step, or auto's starting one - the job type's STEP_MIN_AUTO_BASE -, auto). auto is
    True, False, or - for a job type whose STEP_MIN_AUTO_OFF names why auto is not applied there (LocalRefine) - that
    reason: refine_particles then keeps the starting step and records the reason."""
    v = parse_step_min(getattr(s, "min_step_deg", "auto"))
    if v == "auto":
        return (float(getattr(type(s), "STEP_MIN_AUTO_BASE", STEP_MIN_AUTO_BASE)),
                getattr(type(s), "STEP_MIN_AUTO_OFF", "") or True)
    return v, False


def parse_step_min(v):
    """The min_step_deg setting: "auto" (also empty) or a number of degrees > 0, as a float."""
    t = str("auto" if v is None else v).strip().lower()
    if t in ("", "auto"):
        return "auto"
    try:
        x = float(t)
    except ValueError:
        raise ValueError(f"min_step_deg: {v!r} - write auto or a step in degrees (e.g. 0.25)") from None
    if not (x > 0 and x < 90):
        raise ValueError(f"min_step_deg: {v!r} - a step in degrees above 0, or auto")
    return x


def _view_limit(s, sym):
    from .viewlimit import from_settings
    return from_settings(s, sym)


def _relax_ops(s):
    """relax_sym -> the group's operators (S, 3, 3), or None (empty / C1)."""
    g = str(getattr(s, "relax_sym", "") or "").strip().upper()
    if g in ("", "C1"):
        return None
    from .abinitio import symmetry_ops
    return symmetry_ops(g)


def _pose_prior(s):
    """prior_deg / prior_a -> refine_particles(prior=...) (None: no prior); with relax_sym the orientation prior is to
    the nearest copy of the starting pose."""
    if not (float(getattr(s, "prior_deg", 0) or 0) > 0 or float(getattr(s, "prior_a", 0) or 0) > 0):
        return None
    return dict(sigma_deg=float(s.prior_deg or 0), sigma_a=float(s.prior_a or 0), ops=_relax_ops(s))


def _rows():
    from . import jobs as J
    iv = lambda s, k: J.insertion_value(s, k)       # (looked up when called: jobs may still be importing)
    return (
        ("sym", ("sym",), lambda s, c: s.sym),
        ("n_iter", ("n_iter",), lambda s, c: s.n_iter),
        ("step_min", ("min_step_deg",), lambda s, c: step_min_value(s)[0]),
        ("step_min_auto", ("min_step_deg",), lambda s, c: step_min_value(s)[1]),
        ("n_local", ("n_local",), lambda s, c: s.n_local),
        ("prior", ("prior_deg", "prior_a"), lambda s, c: _pose_prior(s)),
        ("relax_ops", ("relax_sym",), lambda s, c: _relax_ops(s)),
        ("relax_iters", ("relax_sym",), lambda s, c: (int(s.n_iter) + 1) if _relax_ops(s) is not None else 0),
        ("drop_frac", ("drop_frac",), lambda s, c: s.drop_frac),
        ("limit_tilt", ("limit_tilt_deg", "limit_tilt_min_deg", "limit_tilt_max_deg"),
         lambda s, c: c["limit_tilt"] if "limit_tilt" in c else (_view_limit(s, c.get("view_sym") or s.sym) or 0.0)),
        ("mask_tighten", ("mask_tighten",), lambda s, c: s.mask_tighten),
        ("grid_correct", ("grid_correct",), lambda s, c: s.grid_correct),
        ("local_reg", ("local_reg",), lambda s, c: bool(s.local_reg)),
        ("local_reg_opts", ("local_reg_window", "local_reg_power", "local_reg_kappa", "local_reg_noise",
                            "local_reg_rho_max", "local_reg_stats", "local_reg_gain", "local_reg_mask_floor"),
         lambda s, c: J.local_reg_opts(s)),
        ("align_factor", ("align_res_factor",), lambda s, c: float(s.align_res_factor)),
        ("noise_groups", ("noise_groups",), lambda s, c: J._noise_groups(c.get("src"), c.get("img"), s.noise_groups,
                                                                         c.get("log", print))),
        ("ref_prior", ("ref_denmod", "ref_denmod_from_a", "ref_denmod_strength"),
         lambda s, c: J._ref_denmod_prior(s, c.get("log", print))),
        ("noise_keys", ("ref_denmod",), lambda s, c: noise_keys(s, c)),
        ("marginalize", ("marginalize", "insertion"), lambda s, c: iv(s, "marginalize")),
        ("noise_model", ("noise_model",), lambda s, c: s.noise_model),
        ("noise_start", ("noise_start",), lambda s, c: s.noise_start),
        ("particle_scale", ("particle_scale",), lambda s, c: s.particle_scale),
        ("particle_weights", ("particle_weights",), lambda s, c: bool(s.particle_weights)),
        ("particle_weights_from_a", ("particle_weights_from_a",), lambda s, c: float(s.particle_weights_from_a)),
        ("wiener", ("wiener",), lambda s, c: s.wiener),
        ("regulariser", ("regulariser",), lambda s, c: s.regulariser),
        ("pad", ("pad",), lambda s, c: s.pad or None),
        ("pose_fine", ("pose_fine",), lambda s, c: int(s.pose_fine)),
        ("pose_window", ("pose_window",), lambda s, c: float(s.pose_window)),
        ("soft_mass", ("soft_mass", "insertion"), lambda s, c: float(iv(s, "soft_mass"))),
        ("soft_max", ("soft_max",), lambda s, c: int(s.soft_max)),
        ("pose_temperature", ("pose_temperature",), lambda s, c: float(s.pose_temperature)),
        ("soft_final", ("soft_final", "insertion"), lambda s, c: int(iv(s, "soft_final"))),
        ("subpixel", ("subpixel",), lambda s, c: s.subpixel),
        ("iter_stats", ("save_iterations",), lambda s, c: s.save_iterations),
    )


DRIVER_FIELDS = ("res_start_a", "max_res_a", "diameter_a", "mask", "ewald", "sharpen", "local_res", "mtf", "mtf_apix",
                 "keep_duplicates", "gpus", "scratch")


def engine_fields() -> dict:
    """{core field: the engine argument made from it} (the fields engine_args reads)."""
    return {f: a for a, fs, _ in _rows() for f in fs}


def noise_keys(s, ctx):
    """refine_particles(noise_keys=): each row's physical particle (its uid in the source; the rows of symmetry copies,
    also those with images of their own, share it) - ref_denmod's noise groups split particles, never copies. None
    without ref_denmod or a source with uids (then the rows' image indices)."""
    import numpy as np
    import torch
    src, img = ctx.get("src"), ctx.get("img")
    parts_ = getattr(src, "parts", None)
    if not getattr(s, "ref_denmod", False) or img is None or parts_ is None or "celUid" not in parts_:
        return None
    return torch.as_tensor(parts_["celUid"].to_numpy(np.int64)[np.asarray(img, np.int64)])


def engine_args(s, **ctx) -> dict:
    """abinitio.refine_particles' arguments from a job's core settings. An argument whose (first) setting the job's
    type declares UNSUPPORTED is left out: the engine's default. ctx: src, img (the particle source and each row's
    image: noise per micrograph), log, limit_tilt (the view limit the job already made; else from the settings in the
    group view_sym, default s.sym), several (True: the call has several models)."""
    un = unsupported(type(s))
    skip = ()
    if ctx.pop("several", False):       # a call with several models: without the engine's one-model-only arguments
        from .abinitio import ONE_MODEL_ONLY as skip
    return {a: fn(s, ctx) for a, fs, fn in _rows() if fs[0] not in un and a not in skip}


def several_models_unsupported() -> dict:
    """{core field: why} for the settings behind the engine's one-model-only arguments (abinitio.ONE_MODEL_ONLY): what
    a multi-class job declares UNSUPPORTED. `insertion` chooses among them."""
    from .abinitio import ONE_MODEL_ONLY
    why = "the engine runs it with one model only"
    out = {f: why for a, fs, _ in _rows() if a in ONE_MODEL_ONLY for f in fs}
    return out


# ------------------------------------------------------------------------------------------- the common driver
# Stage 1, loading: the particles at their poses (duplicates out, half sets, symmetry copies) and the 3D session
# (images loaded once, spectra store, GPUs). One function for every refinement job with poses, so a check or a speed-up
# made here is every job's (Refine3D included: from poses, from a map alone, with particles that search first).
class Loaded:
    """What load() hands a job. src: the particle source; poses: the rows' pose columns; t_start (n, 2) shifts (A);
    half (n,) 0 / 1 or None; img (n,) each row's image in the session (rows of symmetry copies share images);
    n_dup / dist: duplicates removed and their distance; history: how the half sets were made (the half-set record);
    resplit: the half sets were made again by filament (jobs.half_maps_start: then no start from the half maps);
    ses, clf, info: jobs.session_3d's; max_res_a: the finest resolution loaded; seconds: the load's time."""

    def rotations(self):
        """(n, 3, 3) float rotation matrices of the rows' poses."""
        import torch

        from . import abinitio as ab
        p = self.poses
        return ab.euler_to_matrix(torch.as_tensor(p["rot"]), torch.as_tensor(p["tilt"]), torch.as_tensor(p["psi"])).float()


def seeded_halves(n: int, seed: int):
    """Half sets (0 / 1, balanced) of n rows drawn with seed (Refine3D split_seed > 0): another seed, another split;
    seed 1 is the split a refinement without poses makes by default (abinitio.refine_particles)."""
    import numpy as np
    import torch
    return (torch.randperm(int(n), generator=torch.Generator().manual_seed(int(seed))) % 2).numpy().astype(np.int64)


def _keep_rows(L, keep) -> None:
    """Only the rows keep marks of a load's rows (poses, images, starting shifts, halves, newcomer flags)."""
    import numpy as np
    n0 = len(L.img)
    L.poses = {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == n0 else v) for k, v in L.poses.items()}
    L.img, L.t_start, L.half, L.new = L.img[keep], np.asarray(L.t_start)[keep], L.half[keep], L.new[keep]


def load(project, job, s, pj, qj, expand: bool = False, with_img: bool = False, classes=(), log=print,
         search_new: bool = False, known_halves=None, own_images: bool = False) -> Loaded:
    """The particles of pj at the poses of qj and their 3D session. expand: symmetry-expanded poses give one row per
    copy; with_img: also return each row's image index when not expanding. qj None: the particles without poses (a
    refinement from a map alone: identity rotations' place holders, zero shifts, duplicate picks out, filament
    segments split by filament). search_new: the particles of pj without a pose in qj join as rows that search first
    (L.new marks them; known_halves = (sorted uids, halves) of earlier rounds keeps a returning particle's half).
    Refuses what no refinement can run with (no particles, poses that are not numbers, a half set without particles)
    with the reason, before any image is read where the tables show it."""
    from . import abinitio as ab_
    ab_.refine_particles.min_pad = None      # (the padding record of this job's engine passes: engine_out)
    import time

    import numpy as np

    from . import jobs as J
    t0 = time.perf_counter()
    L = Loaded()
    if qj is None:
        # duplicates (picked centres closer than duplicate_distance, one kept) out before the split, as every route
        # from poses does: one particle picked twice in both halves shares its noise between the half maps
        L.src = J.particle_source(project, pj)
        dinfo = J.unique_source(project, job, pj, L.src, log)
        J._posed_particles.duplicates = dinfo
        L.n_dup, L.dist = int(dinfo["duplicates_removed"]), float(dinfo["duplicate_distance_a"])
        L.img = np.arange(L.src.N)
        L.poses, L.t_start = {}, np.zeros((L.src.N, 2), np.float32)
        L.half, _ = J.filament_halves(L.src, L.img, None, log)     # filament segments: one filament in one half
        if L.half is None and int(getattr(s, "split_seed", 0) or 0) > 0:
            L.half = seeded_halves(len(L.img), int(s.split_seed))
            log(f"[load] half sets drawn with split_seed {int(s.split_seed)}")
        L.history = None
        L.resplit = False
    else:
        out = J._posed_particles(project, job, pj, qj, tuple(classes), log, **(
            dict(expand=True, with_img=True) if expand and with_img else
            dict(expand=True) if expand else dict(with_img=True) if with_img else {}))
        if len(out) == 7:
            L.src, L.poses, L.t_start, L.half, L.n_dup, L.dist, L.img = out
        else:
            L.src, L.poses, L.t_start, L.half, L.n_dup, L.dist = out
            L.img = np.arange(len(L.t_start))
        L.history = J._posed_particles.half_history
        L.resplit = bool(getattr(L.src, "filament_resplit", False))
    L.new = np.zeros(len(L.img), bool)                  # rows without a pose: they search first (search_new)
    free = L.new.copy()
    if qj is not None and search_new and len(L.img) == L.src.N and not classes:
        L.src, L.poses, L.t_start, L.half, L.img, L.new = J._with_unposed(
            project, job, pj, qj, L.src, L.poses, L.t_start, L.half, log)
        nd_ = int(J._with_unposed.duplicates.get("duplicates_removed") or 0)
        if nd_:                                         # (the newcomers' duplicates count with the posed ones')
            L.n_dup += nd_
            d_ = dict(getattr(J._posed_particles, "duplicates", None) or {})
            d_["duplicates_removed"] = int(d_.get("duplicates_removed") or 0) + nd_
            J._posed_particles.duplicates = d_
        free = L.new.copy()                             # rows whose half is not fixed yet
        if known_halves is not None and L.half is not None and L.new.any() and len(known_halves[0]):
            un = L.src.parts["celUid"].to_numpy(np.int64)[L.img][L.new]
            hn, ok = J.known_halves_of(project, pj, un, L.half[L.new], known_halves, L.dist, log)
            L.half[L.new] = hn
            fn = free[L.new]
            fn[ok] = False
            free[L.new] = fn
        if known_halves is None:                        # filament segments: with their filament (a continuous
            L.half, keep = J.filament_new_halves(L.src, L.img, L.half, free, log,       # round: the one rule below)
                                                 with_keep=True)
            if not keep.all():                          # (newcomers joining fixed pieces of both halves: left out)
                _keep_rows(L, keep)
    if known_halves is not None and L.half is not None and "rlnHelicalTubeID" in L.src.parts:
        fixed = ~free if len(free) == len(L.img) else np.ones(len(L.img), bool)
        L.half, keep = J.filament_round_halves(project, pj, L.src, L.img, L.half, fixed, known_halves, log)
        if not keep.all():                              # (the other half's segments of a group: out of this round)
            _keep_rows(L, keep)
    if own_images and len(np.unique(L.img)) < len(L.img):    # copies sharing an image: an image entry per row, so
        L.src.subset(np.asarray(L.img, np.int64))             # each row can have its own CTF (height_defocus)
        log(f"[load] {len(L.img):,} rows read as images of their own ({len(np.unique(L.img)):,} images, each once per "
            f"copy)")
        L.img = np.arange(len(L.img))
        L.own_copies = True             # (the rows are symmetry copies all the same: one image each only for the CTF)
    n = len(L.img)
    at = f"at the poses of {qj.name}" if qj is not None else "without poses"
    if n == 0:
        raise ValueError(f"no particles left to refine from job {pj.name} {at}")
    bad = [k for k in ("rot", "tilt", "psi") if k in L.poses and not np.isfinite(np.asarray(L.poses[k], float)).all()]
    if bad or not np.isfinite(np.asarray(L.t_start, float)).all():
        raise ValueError(f"the poses of {qj.name} hold values that are not numbers ({', '.join(bad) or 'shifts'}): "
                         "that job's particle table is damaged - run it again")
    if L.half is not None:
        h = np.asarray(L.half)
        if min(int((h == 0).sum()), int((h == 1).sum())) == 0:
            raise ValueError(f"one half set {at} holds no particle of this selection "
                             f"({int((h == 0).sum())} / {int((h == 1).sum())}): no gold-standard FSC can be made")
    L.max_res_a = float(s.max_res_a or 2.0 * L.src.apix)
    L.ses, L.clf, L.info = J.session_3d(project, job, L.src, s.diameter_a, L.max_res_a, s.gpus, log)
    if getattr(L.clf, "box_capped", None):           # (a working box the GPU could not hold: the loader's coarser limit)
        L.max_res_a = float(L.clf.p.max_res_a)
    L.seconds = time.perf_counter() - t0
    log(f"[load] {n:,} rows of {L.clf.N:,} images {at}, to {L.max_res_a:.2f} A, "
        f"in {L.seconds:.1f} s" + (f" ({L.n_dup:,} duplicates left out)" if L.n_dup else ""))
    return L


# Stage 2, the start: which reference map (and class) a refinement starts from, the resolution it starts at, the
# reference put on the images' scale, and whether each half set starts from its own half map. The frames differ per job
# (Refine3D: the box, a symmetry or helical frame; LocalRefine: about the fulcrum), so the job places the maps; these
# are the decisions that must not differ between jobs.
class Reference:
    """reference()'s result. cls: the class of a multi-class reference job (1-based, 0: none); map / apix: the map as
    read (None when the job starts without one); res_a: the resolution the reference is trusted to (its job's reported
    one, 30 A for an external map or a start without poses); job_res_a: the reference job's (or class's) reported
    resolution, also without poses, when the job reconstructed its map from particles (SEARCH_FROM_TYPES; None: an
    external map, an imported or model map, no job, or none reported - search_start_res)."""
    cls, map, apix, res_a, job_res_a = 0, None, 0.0, 30.0, None


def largest_class(cls) -> int:
    """The 1-based class most of these 0-based labels are in, 0 when none has one: labels cast to integers, -1 (no
    class: StatePathway) and NaN (a table part without the column) left out - np.bincount raised on both."""
    import numpy as np
    cl = np.asarray(cls, np.float64).ravel()
    cl = cl[np.isfinite(cl) & (cl >= 0)].astype(np.int64)
    return int(np.bincount(cl).argmax()) + 1 if len(cl) else 0


def reference(project, rj, s, poses=None, n: int = 0, posed: bool = True, log=print, poses_job=None) -> Reference:
    """The reference of a refinement. rj: the reference job (None: an external reference_map, or none). A multi-class
    rj gives one class map: reference_class when set, else the class most of the rows come from (poses["cls"]; without
    poses the first of the settings' classes). poses_job: the job the poses (and their class labels) are from - when
    the job that made the labels (jobs.label_job: through Subtract / SymExpand, and a Reconstruct that kept its
    input's) is another job with classes, they do not number rj's classes and reference_class must be
    set (as Class3D's _consensus reads the labels of its own reference only). reference_map (a file) replaces the
    job's map. posed False (no poses: the map is searched) trusts any reference to 30 A only."""
    import os

    import numpy as np

    from . import jobs as J
    from .project import has_classes
    r = Reference()
    ref_file = getattr(s, "reference_map", "")
    if rj is not None and has_classes(rj):
        if getattr(s, "reference_class", 0):                       # the class map chosen
            r.cls = int(s.reference_class)
        elif not posed:
            r.cls = int(s.classes[0]) if getattr(s, "classes", ()) else 0
        else:                                                      # the class the particles come from (the largest)
            labels = poses is not None and "cls" in poses
            pm = J.label_job(project, poses_job) if poses_job is not None and labels else None   # (made the labels)
            if pm is not None and pm.id != rj.id and has_classes(pm):
                # the labels number the poses job's classes, not the reference's: class k of one is not class k of
                # the other (a wrong class map without a word, or "no map for class k")
                if not ref_file:
                    raise ValueError(f"the poses are from {pm.name}, whose class numbers are its own, and the "
                                     f"reference {rj.name} has classes too: choose the class map (reference_class)")
                r.cls = 0                      # (an external map replaces the class map: no class needed)
            else:
                r.cls = largest_class(poses["cls"] if labels else np.zeros(n, int))
                if not r.cls and not ref_file:     # (an external map replaces the class map: no class needed)
                    raise ValueError(f"none of the particles has a class of {rj.name}: choose the class map "
                                     f"(reference_class)")
    if rj is not None and not ref_file:
        r.map, r.apix, _ = J._reference_map(rj, r.cls)
        rsum = project.summary_of(rj)
        own = (rsum.get("resolution_a") if not has_classes(rj) else
               next((c["resolution_a"] for c in J.class_table(rsum) if c["cls"] == r.cls), None))
        r.job_res_a = float(own) if own and rj.type in SEARCH_FROM_TYPES else None
        r.res_a = float(own or 8.0)
    if not posed:
        r.res_a = 30.0
    if ref_file:                                     # an external map (e.g. a deposited one), low-passed to start
        # read as a job's map is (voltools._read: voxels that are not cubes resampled to cubic voxels of the finest
        # spacing, then padded to a cube) - the geometry a mask placed against it has (jobs.map_grid / load_mask); at
        # its raw dimensions with the x spacing a (1, 1, 2) A map was squeezed twofold along z
        from .voltools import _read
        r.map, r.apix = _read(project.abs(ref_file))
        r.res_a, r.job_res_a = 30.0, None
        log(f"[3d] reference {ref_file} ({r.map.shape[0]} px at {r.apix:.3f} A), from {s.res_start_a or 30:g} A")
    return r


def start_res(s, ref: Reference) -> float:
    """The resolution the first iteration aligns to: res_start_a, else the reference's own, never finer than 8 A."""
    return float(s.res_start_a or max(8.0, float(ref.res_a)))


# Half sets made again at existing poses (validation.RESPLITS: filament_redone, a resplit SymExpand,
# one_half) start both halves from one map low-passed to this, whatever the reference or res_start_a: the poses were
# aligned against references that held both new halves, so the halves' agreement is measured from a coarse common start
# (case t1 class 2, filament_redone from an 8 A start: corrected FSC 5.54 A, map vs the deposited map unchanged)
RESPLIT_START_A = 18.0


def resplit_start_res(res0: float) -> float:
    """The first resolution of a refinement whose half sets were made again at existing poses: RESPLIT_START_A, or the
    start when that is coarser already."""
    return max(float(res0), RESPLIT_START_A)


SEARCH_RES_RANGE = (8.0, 30.0)     # search_start_res: the finest and the coarsest start of a search from a map
SEARCH_RES_MARGIN = 1.5            # ... the reference job's reported resolution at least this much finer than the start
# the reference jobs whose map was reconstructed from particles, so its reported resolution says what it holds: not an
# ImportMap (a typed value, its halves or the PDB entry's), a ModelMap (its low-pass) or a VolumeTools map of either
SEARCH_FROM_TYPES = frozenset(("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct",
                               "Sharpen", "DensityModify"))


def search_start_res(s, ref: Reference, diameter_a: float, size_known: bool = True) -> float | None:
    """The first resolution of a search from a map without poses (Refine3D search_res_elements k > 0): the particle
    diameter / k within SEARCH_RES_RANGE, when res_start_a is 0, the diameter is the user's or the extraction's
    particle size (size_known; not the fallback of 0.8 x the box), and the reference is a job of SEARCH_FROM_TYPES
    whose reported resolution is SEARCH_RES_MARGIN finer than that; None: the 30 A start as before (an external or
    imported map, whose content is not known: a model map low-passed to 20 A refined worse from any start finer than
    30 A; a reference job coarser than that). The reported resolution is a weak guard - an InitialModel reported
    4.77 A for a map at 10.6 A against the model (and gained from the finer start all the same: 9.86 -> 7.99 A)."""
    k = float(getattr(s, "search_res_elements", 0.0) or 0.0)
    if s.res_start_a or k <= 0 or not diameter_a or not size_known or ref.job_res_a is None:
        return None
    lo, hi = SEARCH_RES_RANGE
    r = min(hi, max(lo, float(diameter_a) / k))
    return r if r < hi and float(ref.job_res_a) * SEARCH_RES_MARGIN <= r else None


def particles_box_a(project, particles) -> float | None:
    """The particle images' box (A) when a job is made: the summary box_a of the job holding the images
    (jobinputs.images_of), else of the nearest Extract (box x pixel size: unchanged by Fourier cropping); None when
    neither says."""
    try:
        pj = project.job(particles)
        js = []
        try:
            from .jobinputs import _reg, images_of
            js.append(images_of(project, pj, _reg()))
        except (ValueError, KeyError):
            pass
        js.append(pj if pj.type == "Extract" else project.ancestor(pj, "Extract"))
        for j in js:
            if j is not None:
                v = (project.summary_of(j) or {}).get("box_a") or (j.params or {}).get("box_a_used")
                if v:
                    return float(v)
    except (ValueError, KeyError, TypeError):
        pass
    return None


RUNTIME_SEARCH_SHELLS = 2.0     # runtime_search_res: a search with no Fourier shell runs at box / this (shells 1 - 2)


def runtime_search_res(res_a: float, box_a: float, what: str, log=print, warnings: list | None = None) -> float:
    """The resolution a global search runs at once the box is known: res_a, or box_a / RUNTIME_SEARCH_SHELLS when res_a
    is coarser than the box (its band - shell 1 to box / res - holds no shell: every pose ties and the start map's scale
    has nothing to fit), said in the log and the job's warnings. search_res_refusal refuses a typed value when the job is
    made and the box is known; this is for what only the run knows: a start resolution taken from the reference (30 A
    for an external map), a job made before its particles' box was known (a workflow, a Live round)."""
    if not res_a or not box_a or float(box_a) / float(res_a) >= 1.0 - 1e-9:
        return res_a
    r = float(box_a) / RUNTIME_SEARCH_SHELLS
    w = (f"{what} {float(res_a):g} A is coarser than the particles' {float(box_a):.0f} A box (no Fourier shell to "
         f"search on): searched at {r:.1f} A instead")
    log(f"[3d] warning: {w}")
    if warnings is not None:
        warnings.append(w)
    return r


def search_res_refusal(box_a: float | None, res_a: float, name: str, limit_factor: float = 1.0) -> str | None:
    """Why a global search at res_a (A, set by the setting `name`, res_a = limit_factor x its value) cannot run on
    particles in a box_a box, or None: its band is shell 1 (box_a / res_a) and finer, so a resolution coarser than the
    box reads no Fourier shell at all (the search ties everywhere and the start map's scale has nothing to fit:
    jobs_report.search_scale). The message names the coarsest value the setting can take."""
    if not box_a or not res_a or box_a / float(res_a) >= 1.0 - 1e-9:
        return None
    v = float(res_a) / limit_factor
    return (f"{name} {v:g} A: a global search there reads no Fourier shell of these particles' {box_a:.0f} A box "
            f"(its band ends at box / resolution = {box_a / float(res_a):.2f}, below shell 1) - set {name} at most "
            f"{box_a / limit_factor:.0f} A (finer is better: the search needs several shells)")


def _start_fit(clf, idx, A, t, vol, b: int, res0: float, log=print) -> float:
    """The least-squares scale of vol's projections to the particles idx at their poses (jobs._scale_to_data, to
    max(res0, 10) A); from shell 1 when the band from shell 2 holds no frequency (the sign kept); 1 when nothing fits."""
    from . import jobs as J
    from . import jobs_report
    sc = J._scale_to_data(clf, idx, A, t, vol, b, max(res0, 10.0))
    if not (math.isfinite(sc) and sc != 0):
        # (from shell 2 the band holds nothing once res0 passes half the box - a 30 A start in a box under 60 A: scale
        # 0, the start zeroed) - fitted again from shell 1, the sign kept; no finite nonzero fit: the map as it is
        failed = []
        sc = jobs_report.search_scale(clf, idx, A, t, vol, b, max(res0, 10.0), 1.0, failed, signed=True)
        log(f"[3d] the start map's scale to the particles from shell 2 to {max(res0, 10.0):g} A had no frequency: "
            + (f"fitted from shell 1, {sc:.4g}" if not failed else "the map's own scale kept (1)"))
    return sc


def half_scales(clf, idx, A, t, halves, half, b: int, res0: float, what: str = "the half map at their poses",
                log=print, warnings: list | None = None, sign: bool = True, tag: str = "3d") -> list:
    """Each half map's scale fitted to its own half set's particles alone ([half 1, half 2]; half: each row's half
    set, 0 / 1, as idx): a start of two half maps keeps the halves apart from the first iteration only when neither
    half's images nor map enter the other half's start (one fit of the merged map to both half sets' particles did).
    A half set without particles keeps its map's own scale (1); a negative fit is kept and warned about."""
    import numpy as np
    import torch
    from . import jobs as J
    hv = (half.detach().cpu() if torch.is_tensor(half) else torch.as_tensor(np.asarray(half))).long()
    out = []
    for h in (0, 1):
        k = torch.nonzero(hv == h).squeeze(1)
        if not len(k):
            out.append(1.0)
            continue
        ii = idx[k.to(idx.device)] if torch.is_tensor(idx) else np.asarray(idx)[k.numpy()]
        sc = _start_fit(clf, ii, A[k.to(A.device)], t[k.to(t.device)], halves[h], b, res0, log)
        if sign and sc < 0:
            w = J.NEGATIVE_FIT_WARNING.format(how=f"least-squares scale of half {h + 1}'s map ({what}) to its "
                                                  f"particles {sc:.3g}")
            log(f"[contrast] warning: {w}")
            if warnings is not None:
                warnings.append(w)
        out.append(float(sc))
    log(f"[{tag}] each half map scaled to its own half set's particles: {out[0]:.4g} / {out[1]:.4g}")
    return out


def scale_start(clf, idx, A, t, vol, b: int, res0: float, what: str = "the reference at their poses", log=print,
                warnings: list | None = None, halves=None, sign: bool = True, half=None):
    """The start map on the images' scale: (vol x sc, halves scaled or None, sc), sc = the least-squares scale of the
    map's projections to the particles at their poses (jobs._scale_to_data, to max(res0, 10) A). Two half maps
    (halves) need half, each row's half set (0 / 1, as idx): each half map is scaled by its own fit to its own half set's
    particles (half_scales). A negative scale (protein dark in the images, or in the map, or poses of another
    reference) is kept - the references then match the images - and warned about (sign False: a featureless start
    carries no sign)."""
    from . import jobs as J
    if halves is not None and half is None:
        raise ValueError("scale_start: two half maps need each particle's half set (half)")
    sc = _start_fit(clf, idx, A, t, vol, b, res0, log)
    if sign and sc < 0:
        w = J.NEGATIVE_FIT_WARNING.format(how=f"least-squares scale of {what} to the particles {sc:.3g}")
        log(f"[contrast] warning: {w}")
        if warnings is not None:
            warnings.append(w)
    if halves is None:
        return vol * sc, None, sc
    scs = half_scales(clf, idx, A, t, halves, half, b, res0, what, log, warnings, sign)
    return vol * sc, [h_ * s_ for h_, s_ in zip(halves, scs)], sc


def half_start(rj, cls: int, res0: float, log=print, tag: str = "3d") -> str:
    """The start's name when each half set starts from its own half map of rj (gold standard from the first
    iteration: both halves against the merged map shared their signal to ~res0 / 1.15), logged."""
    from . import jobs as J
    log(f"[{tag}] each half set starts from its own {J.regularised_halves(rj, cls)}half map of {rj.name} "
        f"(low-passed to {res0:.2f} A)")
    return "half maps"


# Stage 4, files: a model's solvent mask for the report and its map files.
def model_files(job, clf, map_, h1, h2, apix: float, res: float, mask=None, pre: str = "", empty: bool = False,
                nomask=None, check: bool | str = False, record: dict | None = None, log=print, writer=None):
    """The model's files (jobs.write_model_maps: map, map before masking, mask, unfiltered halves; pre = "classNN_")
    and the mask they were written with, returned: the refinement's own last solvent mask, else one made now from the
    map (jobs.report_mask, checked: a run in a sphere still reports in a solvent mask); empty (a class without
    particles): a mask of zeros. nomask: the same map before refine_particles' solvent mask (EngineOut.nomask; its map_
    is the map x the refinement's mask) - map_nomask.mrc, and map.mrc = nomask x mask, masked once; map_ then only
    makes the report mask (as before).
    check: the given mask is the refinement's own AUTOMATIC one (dynamic, or static: made from the starting map) - when
    check is "warn" (a mask_tighten peak / peak_edges mask: the kind the user chose) a cut is recorded and warned about
    and the mask and headline are kept (masks warn); else, when it cuts the particle (masking.density_outside of the map before masking > OUTSIDE_MAX) a checked report mask made
    from the final map replaces it (files, and the mask returned: the caller reads its headline in it). Not with a
    mask the user gave (a MaskCreate job / .mrc): that one is the user's choice and is never checked here - only the
    sharpening's "density outside the mask" warning reports a cut. Without nomask the map before masking is not known:
    not checked (record note). record (dict): kind (report: <the check's kind> / dynamic), density_outside, box_share,
    replaced + report (the replacing mask's check) + warning, or note; the caller puts it into its summary
    (jobs.solvent_mask_summary)."""
    import torch

    from . import abinitio as ab
    from . import jobs as J
    from .masking import StrongDensity
    rec = {} if record is None else record
    un = None
    if empty:
        mask = torch.zeros_like(map_)
    elif mask is None:
        mask = J.report_mask(map_, apix, res, h1, h2, ab.mask_diameter(clf), record=rec, log=log)
        rec["kind"] = "report: " + str(rec.get("kind"))
    elif check and nomask is None:
        rec.update(kind="dynamic", note="not checked: the map before the refinement's mask was not kept")
    elif check:
        un = torch.as_tensor(nomask).to(map_.device if torch.is_tensor(map_) else "cpu")
        jd = StrongDensity(un, apix, res_a=res if res and res == res else None).judge(mask)          # (with the guard: a small / fragmented mask, GUARD_*)
        o = jd["density_outside"]
        rec.update(kind="dynamic", density_outside=round(o, 4), box_share=round(jd["box_share"], 4),
                   pieces=jd["pieces"], limit=round(jd["limit"], 4))
        if not jd["passes"] and check == "warn":       # a mask the user chose the kind of (mask_tighten peak /
            rec.update(kept=True, warning=(                # peak_edges): kept, and so is the headline - warned only
                f"the refinement's last mask (mask_tighten peak) leaves {o * 100:.1f} % of the low-passed density "
                f"outside it: the resolution is measured in a mask that cuts strong density and reads finer than the "
                f"map's - use mask_tighten off / edges or a mask of your own for a mask that holds the particle"))
            log(f"[mask] warning: {rec['warning']}")
        elif not jd["passes"]:
            sub = {}
            mask = J.report_mask(un, apix, res, h1, h2, ab.mask_diameter(clf), record=sub, log=log)
            rec.update(replaced=True, report=sub, warning=(
                f"the refinement's last automatic mask cut the particle ({o * 100:.1f} % of the low-passed density "
                f"outside it): the map and the resolution use a checked solvent mask made from the final map ("
                f"{sub.get('kind')}, {sub.get('density_outside', 0) * 100:.1f} % outside)"))
            log(f"[mask] warning: {rec['warning']}")
    write = J.write_model_maps if writer is None else writer
    if nomask is None:
        write(job, map_, mask, h1, h2, apix, pre=pre)
    else:
        # Keep the original host copy for output. Only the product needs
        # the compute device, where the mask check may already have staged it.
        if un is None:
            un = torch.as_tensor(nomask).to(map_.device if torch.is_tensor(map_) else "cpu")
        m = torch.as_tensor(mask).to(un.device)
        # Only reuse a private host-to-device copy, never the caller's map.
        if (un.device.type != "cpu" and torch.as_tensor(nomask).device.type == "cpu"
                and un.dtype == m.dtype and un.shape == m.shape and not (un.requires_grad or m.requires_grad)):
            un.mul_(m)
        else:
            un = un * m
        write(job, nomask, mask, h1, h2, apix, pre=pre, masked=un)
    return mask


def headline_resolution(reported, own_mask: bool, mask_record: dict | None, res_sol: float) -> float:
    """A refinement's headline resolution_a: the engine's reported number (reported: its own FSC in its last mask)
    when it ran in its own mask (own_mask) and the check kept that mask, else res_sol - the corrected FSC in the mask
    model_files returned (a report mask, or the checked mask that replaced a cutting automatic one)."""
    return float(reported if own_mask and not (mask_record or {}).get("replaced") else res_sol)


def masked_view(map_, nomask, mask, mask_record: dict | None):
    """The masked map for the job's views (refinement_report maps=): map_ (the engine's map x its mask) as before, or,
    when model_files replaced that mask, the map before masking x the new mask."""
    import torch
    if not (mask_record or {}).get("replaced") or nomask is None:
        return map_
    nm = torch.as_tensor(nomask).to(mask.device if torch.is_tensor(mask) else "cpu")
    return nm * torch.as_tensor(mask).to(nm.device)


# Stage 3, results: what the engine left beside its return values, the pose table and the summary keys every
# refinement job writes - one function each, so a new engine output or summary key is added once.
class EngineOut:
    """refine_particles' results beside its return values, copied right after the call (a later engine call - a
    per-class refinement, a report's reconstruction - overwrites them). score (n,) float32 each row's fit; used (n,)
    bool rows inserted; half (n,) uint8; scale (n,) float32 or None; history; mask / masks (the last iteration's
    solvent masks); res_reported; fsc_guard; search_limits; soft_final; memory_fallback (list); noise_start; start_A;
    step_min (the finest step used and why: abinitio.step_min_record); nomask (per model, host: the final maps before the solvent mask - model_files(nomask=))."""


def engine_out() -> EngineOut:
    import numpy as np

    from . import abinitio as ab
    f, o = ab.refine_particles, EngineOut()
    g = lambda k: getattr(f, k, None)                     # noqa: E731
    o.score = f.last_score.cpu().numpy().astype(np.float32)
    o.used = (f.last_weights > 0).numpy()
    o.half = f.last_half.numpy().astype(np.uint8)
    sc = g("last_scale")
    o.scale = None if sc is None else sc.numpy().astype(np.float32)
    o.history, o.mask, o.masks = f.last_history, g("last_mask"), g("last_masks")
    o.res_reported, o.fsc_guard = g("last_res_reported"), g("last_fsc_guard")
    o.search_limits, o.soft_final = g("last_search_limits"), g("last_soft_final")
    o.memory_fallback = list(g("last_memory_fallback") or ())
    o.noise_start, o.start_A = g("last_noise_start"), g("last_start_A")
    o.nomask = g("last_maps_nomask")
    o.step_min = g("last_step_min")
    o.pweights = g("last_pweights")
    o.pad = g("min_pad") or g("last_pad")      # (the smallest padding of the job's passes since load())
    return o


def pose_columns(job, s, A, t, out: EngineOut, poses: dict, src, box_a: float, **extra) -> dict:
    """The particle table's columns of a refinement: poses A (n, 3, 3) and shifts t (n, 2) A as the job reports them,
    fit, half, used, the per-particle scale (particle_scale), per-iteration columns (save_iterations), the symmetry
    copy of expanded poses, plus the job's own (extra)."""
    import numpy as np

    from . import abinitio as ab
    from . import jobs as J
    A, t = A.cpu(), t.cpu()
    rot, tilt, psi = ab.matrix_to_euler(A)
    f32 = lambda x: x.numpy().astype(np.float32)          # noqa: E731
    cols = dict(rot=f32(rot), tilt=f32(tilt), psi=f32(psi), shift_x_a=f32(t[:, 0]), shift_y_a=f32(t[:, 1]), **extra,
                fit=out.score, half=out.half, used=out.used)
    if getattr(s, "particle_scale", False) and out.scale is not None:
        cols["scale"] = out.scale
    pw = getattr(out, "pweights", None)
    if getattr(s, "particle_weights", False) and pw is not None and len(pw.get("b", ())) == len(cols["fit"]):
        cols["weight_b"] = np.asarray(pw["b"], np.float32)
    if getattr(s, "save_iterations", False):
        cols.update(J.iteration_columns(job, box_a))
    if "copy" in poses and "celCopy" not in src.parts:
        cols["copy"] = poses["copy"].astype(np.int16)
    return cols


def base_summary(s, out: EngineOut, n_rows: int, n_images: int, n_dup: int, dist: float) -> dict:
    """The summary keys every refinement job starts with."""
    return dict(particles=int(n_rows), images=int(n_images), particles_used=int(out.used.sum()),
                duplicates_removed=int(n_dup), duplicate_distance_a=round(float(dist), 1), sym=s.sym)


def close_summary(summ: dict, out: EngineOut, apix: float) -> dict:
    """The summary keys and warnings the engine's side results give, the same for every refinement job: the views
    searched, the soft final iterations, an out-of-memory fallback, a resolution at Nyquist, iterations whose FSC rose
    again."""
    from . import abinitio as ab
    from . import jobs as J
    if out.search_limits and "search_limits" not in summ:      # limit_tilt: the views searched
        summ["search_limits"] = dict(out.search_limits)
    if out.soft_final:                                         # soft_final: its iterations and what they cost
        summ["soft_final"] = dict(out.soft_final)
    J.memory_fallback_summary(summ, out.memory_fallback)
    if getattr(out, "step_min", None) and "step_min" not in summ:  # the finest angular step used and why (min_step_deg)
        summ["step_min"] = dict(out.step_min)
    pw = getattr(out, "pweights", None)
    if pw is not None and "particle_weights" not in summ:      # particle_weights: the last fit and each iteration's,
        summ["particle_weights"] = (dict(pw["history"][-1], iterations=pw["history"]) if pw.get("history")
                                    else dict(applied=False, reason=pw.get("reason", "")))   # or why it was off
    nq = ab.nyquist_note(summ["resolution_a"], apix) if summ.get("resolution_a") else None
    if nq:
        summ["resolution_at_nyquist"] = True
        summ.setdefault("warnings", []).append(nq)
    if out.fsc_guard:                                          # iterations whose FSC rose again (fscset.rise_guard)
        summ["fsc_guard_iterations"] = out.fsc_guard
    pad1_summary(summ, getattr(out, "pad", None))
    return summ


def pad1_summary(summ: dict, pad: dict | None) -> dict:
    """A refinement that ran without padding (pad 1): summary key `padding` and a warning naming the cause and the way
    out; its half-set record is then at most unknown (validation.pad1_reasons reads `padding`)."""
    if not pad:
        return summ
    summ["padding"] = dict(pad)
    if pad.get("pad") == 1:
        from . import validation as vl
        gb = f" ({pad['gpu_gb']:g} GB)" if pad.get("gpu_gb") else ""
        if pad.get("how") == "given":
            why, out = "the pad setting asked for it", "Set pad to 0 (automatic) or 2 to refine with padding."
        else:
            why = ("the GPU ran out of memory at pad 2" if pad.get("how") == "out-of-memory step"
                   else "pad 2 did not fit the GPU")
            out = "A GPU with more memory, or particles extracted at a smaller box, gives pad 2."
        summ["warnings"] = list(summ.get("warnings") or []) + [
            f"Refined without padding (pad 1): {why}{gb} at box {pad.get('box')}. {vl.PAD1_TEXT} {out}"]
    return summ


def box_capped_summary(summ: dict, cap, box_a: float = 0.0) -> dict:
    """A working box the loader lowered to fit the GPU (engine Params.fit_box_b3, jobs.session_3d): summary key
    box_capped and a warning, since the resolution can be no finer than the lowered box's Nyquist. cap: the loaded
    Classifier2D, or its box_capped (b0, b1, GB[, cause]) with its box_a (read it before the job lets the Classifier2D
    go: Refine3D's summary had lost the warning that way). cause (engine: padded_round, in_use, gpu) is kept in the
    record; a Live round's padded crop (padded_round) has its own sentence - its volumes fit, the round was lowered to
    refine padded beside the session's other jobs."""
    if not isinstance(cap, (tuple, list)) and cap is not None:
        cap, box_a = getattr(cap, "box_capped", None), getattr(cap, "box_a", box_a)
    if cap:
        b0, b1, free_gb, *cause = cap
        cause = cause[0] if cause else None
        summ["box_capped"] = dict(box=int(b0), working_box=int(b1), gpu_gb=free_gb,
                                  nyquist_a=round(2 * box_a / b1, 3), **({"cause": cause} if cause else {}))
        said = (f"Worked at {b1} px instead of the particles' {b0} px (Nyquist {2 * box_a / b1:.2f} A instead of "
                f"{2 * box_a / b0:.2f} A)")
        summ["warnings"] = list(summ.get("warnings") or []) + [
            f"{said} so that this round refined padded in the {free_gb:g} GB of GPU memory there was to plan with "
            f"beside the session's other jobs; a round with more free memory works at a larger box." if
            cause == "padded_round" else
            f"{said}: this job's volumes at {b0} px do not fit the {free_gb:g} GB of GPU memory "
            f"there was to plan with. Run on a GPU with more memory, or extract with a coarser pixel size, to measure "
            f"finer."]
    return summ


def reduced_box_note(clf) -> dict | None:
    """The working box a 3D job made its maps at, when lower than the particles were loaded for: the loader's GPU cap
    (clf.box_capped, jobs.session_3d) and / or abinitio.working_box's (clf.working_box_cut: max_box, GPU memory), as
    one record {box, working_box, box_a, max_box, gpu_gb}; None when neither lowered it. Read it while the job still
    holds its Classifier2D."""
    cap, cut = getattr(clf, "box_capped", None), getattr(clf, "working_box_cut", None)
    if not cap and not cut:
        return None
    rec = dict(box=int(cap[0]) if cap else int(cut["loaded"]), working_box=int(cut["box"]) if cut else int(cap[1]),
               box_a=float(clf.box_a), max_box=int((cut or {}).get("max_box") or 0) or None)
    gbs = [g for g in ((cap or (0, 0, None))[2], (cut or {}).get("gpu_gb")) if g is not None]   # (0.0 GB too)
    rec["gpu_gb"] = min(gbs) if gbs else None
    return rec if rec["working_box"] < rec["box"] else None


def reduced_box_summary(summ: dict, rec: dict | None) -> dict:
    """reduced_box_note's record as summary key box_reduced and one warning: the new working box, its pixel size and
    its Nyquist (the resolution can be no finer), and why (Largest map size, GPU memory). Class3D, HeteroRefine,
    InitialModel, LocalRefine (Refine3D, Reconstruct, Sieve, ParticleCurve: box_capped_summary)."""
    if not rec:
        return summ
    b0, b1, box_a = rec["box"], rec["working_box"], rec["box_a"]
    summ["box_reduced"] = dict(rec, apix=round(box_a / b1, 4), nyquist_a=round(2 * box_a / b1, 3))
    why = []
    if rec.get("max_box"):
        why.append(f"Largest map size (px) is set to {rec['max_box']}")
    if rec.get("gpu_gb") is not None:
        why.append(f"the volumes at the larger box do not fit the {rec['gpu_gb']:g} GB of GPU memory there was to plan "
                   f"with (run on a GPU with more memory, or extract with a coarser pixel size, to measure finer)")
    summ["warnings"] = list(summ.get("warnings") or []) + [
        f"Maps made at {b1} px ({box_a / b1:.3f} A/px, Nyquist {2 * box_a / b1:.2f} A) instead of {b0} px (Nyquist "
        f"{2 * box_a / b0:.2f} A): {'; '.join(why)}. The resolution can be no finer than {2 * box_a / b1:.2f} A."]
    return summ


def run_shared_reset():
    """A refinement job begins: run_shared counts the refine_particles calls from here on."""
    from . import abinitio as ab
    ab.refine_particles.ref_shared_runs = []


def run_shared(box_a: float, model: int | None = None, last: bool = False) -> list:
    """The shared band the job's own alignment references added (validation.run_shared of refine_particles'
    entries: the shells where the two references agreed beyond the half maps they were made from), [(limit A, what)]
    for the half-set record's `shared`: every refine_particles call since run_shared_reset (symmetry fallback, relaxed
    passes), or only the last call (last); model: 1-based, None = any model. Refine3D, LocalRefine, HeteroRefine."""
    from . import abinitio as ab
    from . import validation as vl
    rp = ab.refine_particles
    return vl.run_shared(getattr(rp, "last_ref_shared" if last else "ref_shared_runs", None), box_a, model)


def ref_shared_summary(box_a: float) -> dict | None:
    """The summary's `ref_shared`: per iteration and model of every refine_particles call since run_shared_reset, the
    shells where the two alignment references agreed more than their masked half maps (validation.ref_shared_shells:
    count, finest in A) and the finest of the run; None when nothing was measured. A measurement, not part of the
    half-set record (validation.REF_SHARE_APPLIED)."""
    from . import abinitio as ab
    from . import validation as vl
    ents = getattr(ab.refine_particles, "ref_shared_runs", None) or []
    if not ents:
        return None
    try:
        box_a = float(box_a)
    except (TypeError, ValueError):
        return None
    rows = [dict(call=int(e.get("call", 1)), it=int(e["it"]), model=int(e["model"]), k_top=int(e["k_top"]),
                 shells=len(e["shells"]), finest_shell=max(e["shells"]) if e["shells"] else None,
                 finest_a=round(box_a / max(e["shells"]), 2) if e["shells"] else None) for e in ents]
    fin = max((r["finest_shell"] for r in rows if r["finest_shell"]), default=None)
    return dict(iterations=rows, finest_shell=fin, finest_a=round(box_a / fin, 2) if fin else None,
                z=vl.REF_SHARE_Z)


SHARED_BY_START = "started from one map"     # (the half-set record's text of a band shared from one start)
BAND_KEY = "fsc_shared_band"     # summary key: the band the run's FSCs used (limit_a full precision, start_a, from)


def shared_band_limit(start: str, res0: float, box_a: float, b: int) -> float | None:
    """The band (A) half_start_record declares shared from the start: both halves from one map - validation.align_limit_a
    of it; each half from its own half map - None."""
    sh = [x for x in half_start_record(start, res0, box_a, b)["shared"] if SHARED_BY_START in x[1]]
    return min(x[0] for x in sh) if sh else None


def job_band(start: str, res0: float, box_a: float, b: int, parent_summ: dict | None = None,
             parent: str = "") -> dict | None:
    """The band a refinement's two halves share by construction, for the second FSC correction's dip rule
    (abinitio.leak_dip) and the reporting rule (start_band_reading): both halves from one map - align_limit_a of its
    start (half_start_record's band); each half from its own half map of an earlier refinement (or an earlier Live
    round) - that refinement's band, carried (its summary's BAND_KEY; none when it ran without one), as the half-set
    record carries a parent's shared band. None: no band."""
    lim = shared_band_limit(start, res0, box_a, b)
    if lim is not None:
        return dict(limit_a=float(lim), start_a=float(res0), source="start")
    return carried_band(parent_summ, parent)


def carried_band(parent_summ: dict | None, parent: str = "") -> dict | None:
    """A finished job's band (its summary's BAND_KEY) as a job made from its half maps or poses carries it; None when
    it ran without one."""
    pb = (parent_summ or {}).get(BAND_KEY)
    if isinstance(pb, dict) and pb.get("limit_a"):
        try:
            return dict(limit_a=float(pb["limit_a"]), start_a=float(pb["start_a"]),
                        source=f"carried from {parent}" if parent else "carried")
        except (TypeError, ValueError, KeyError):
            return None
    return None


def poses_band(project, qj) -> dict | None:
    """The band a map made at fixed poses carries (Reconstruct, Sieve, SubParticles, Class3D): its half maps are
    inserted at the poses and half sets of the refinement behind the poses job qj (a Subtract's / SymExpand's: their
    poses job's; a Polish's / CtfRefine's: their refinement's, as validation.parent_of walks), so they share what that
    refinement's halves shared by construction - its summary's BAND_KEY. None: no band (a refinement from independent
    half maps, a template match, an import)."""
    if qj in (None, "", 0):
        return None
    try:
        j = project.job(qj)
        for _ in range(64):
            if j.type in ("Subtract", "SymExpand") and j.params.get("poses") not in (None, "", 0):
                j = project.job(j.params["poses"])
            elif j.type in ("Polish", "CtfRefine") and j.params.get("refine") not in (None, "", 0):
                j = project.job(j.params["refine"])
            else:
                break
        return carried_band(project.summary_of(j), j.name)
    except (KeyError, ValueError):
        return None


def finer_band(*bands) -> dict | None:
    """Of several bands a job's halves share (its own start's, one carried from its poses), the one reaching furthest
    (the smallest limit_a); None when there is none."""
    got = [x for x in bands if x and x.get("limit_a")]
    return min(got, key=lambda x: float(x["limit_a"])) if got else None


def set_shared_band(band: dict | None, box_a: float) -> dict | None:
    """The job's band (maputil.shared_band_job's scope) once its start is known; returned (the summary's BAND_KEY)."""
    from .maputil import shared_band_set
    shared_band_set(box_a, None if not band else band["limit_a"])
    return band


def start_band_reading(measured, band: dict | None):
    """A corrected FSC crossing inside the band its halves share by construction (job_band) is not evidence of
    resolution past the start: it reads as the coarser of the crossing and the band's start resolution. Returns
    (reading, record) - record None outside the band, without a band or without a finite crossing; else measured_a /
    limit_a / start_a / reported_a (start_band_note: the summary's resolution_in_shared_band and a warning; the half-set
    record's fsc_in_shared_band judges the measured crossing against the record's own, rounded, band)."""
    try:
        m = float(measured)
    except (TypeError, ValueError):
        return measured, None
    if not band or not (m == m) or m < float(band["limit_a"]):
        return measured, None
    rep = max(m, float(band["start_a"]))
    return rep, dict(measured_a=round(m, 2), limit_a=round(float(band["limit_a"]), 2),
                     start_a=round(float(band["start_a"]), 2), reported_a=round(rep, 2))


def start_band_note(summ: dict, measured, band: dict | None, what: str = "The map", warnings: list | None = None,
                    log=None) -> dict | None:
    """The reporting rule on a finished map: when its corrected crossing (measured, unrounded) lies inside its band,
    summ["resolution_in_shared_band"] gets start_band_reading's record and a warning says what the map shows (into
    `warnings`, else summ's). The measured keys (resolution_a, resolution_solvent_mask_a, FSC files) are left as they
    are: every later step (starting resolutions, CTF / polish bands, Live's round choice, map choice) reads them as
    before; the reading is a statement about the map, not a setting. Returns the record or None."""
    _, rec = start_band_reading(measured, band)
    if rec is None:
        return None
    summ["resolution_in_shared_band"] = rec
    w = (f"{what}'s FSC crossing at {rec['measured_a']:.2f} A lies inside the band both half maps shared from their "
         f"start ({rec['limit_a']:.2f} A and coarser), so it shows nothing finer than {rec['reported_a']:.2f} A; "
         f"refine from independent half maps or a coarser start to measure it.")
    (warnings if warnings is not None else summ.setdefault("warnings", [])).append(w)
    if log is not None:
        log(f"[3d] {w}")
    return rec


def stored_shared_limit(summ: dict | None) -> float | None:
    """The band (A) a finished job's FSCs used (its summary's BAND_KEY, full precision), for measuring its stored half
    maps again (refreshdiag) as the job did; None for a job that ran without one (its FSCs then used the rule without
    a band - InitialModel, jobs from before the band)."""
    b_ = (summ or {}).get(BAND_KEY)
    try:
        return float(b_["limit_a"]) if isinstance(b_, dict) and b_.get("limit_a") else None
    except (TypeError, ValueError):
        return None


def half_start_record(start: str, res0: float, box_a: float, b: int) -> dict:
    """The half-set record's arguments about the start (validation.attach): each half from its own half map, or both
    from one map and the band they then share. The run's references-vs-halves band (run_shared) is not among them:
    REF_SHARE_APPLIED."""
    from . import validation as vl
    own = start == "half maps"
    return dict(own_half_start=own,
                shared=([] if own else [(vl.align_limit_a(box_a, res0, b), "both halves started from one map")])
                + (run_shared(box_a) if vl.REF_SHARE_APPLIED else []))
