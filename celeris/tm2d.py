# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""High-resolution 2D template matching (cisTEM's match_template, Rickgauer et al. 2017; Lucas et al. 2021): every
micrograph is searched with CTF-modulated projections of a 3D map over the asymmetric unit of SO(3) (2.5 deg out of
plane, 1.5 deg in plane by default) and a few defocus planes, at high resolution (3.5 A). The micrograph is whitened
(divided by the square root of its radially averaged power spectrum), the projections are whitened alike and scaled
to unit norm, so a cross-correlation on pure noise is N(0, 1). At every pixel the search keeps the maximum, its
orientation and defocus, and the mean and standard deviation over all trials; the detection score is cisTEM's
z = (max - mean) / std, the threshold the one at which ~1 false positive per micrograph is expected among all
pixels x trials: z = sqrt(2) erfcinv(2 n_fp / (N_pixels N_trials)) (7.5 - 7.8 for 10^12 - 10^14 trials).
Peaks carry their 3D pose (RELION Euler angles, the convention of abinitio.Volume.project: image = A @ volume) and
defocus, so the picks feed Extract (a Pick job's picks table) and the poses (the job's "particles" table, by uid)
start a Refine3D without any search.

Three modes:
    exhaustive  every orientation x defocus plane against the whole micrograph (batched FFTs, the template padded
                to the micrograph): the reference statistic, minutes (beta-gal) to hours (lamellae) per micrograph.
    fast        (default) a cascade (Search._cascade), each stage cheaper per candidate than the last is per pixel:
                A  sieve: 8 A over the whole micrograph (FFT), at a step from the particle's size (cascade_step_for:
                   60S 4 deg, beta-gal 6.5), keeping per pixel the best orientation and the best one >= 20 deg from
                   it; sites = maxima of both maps in (x, y, orientation) (orient_peaks): a pixel is suppressed only by
                   a better one within 0.2 x diameter of nearly the same orientation, so particles overlapping in
                   projection at other depths keep their sites (plain maxima at 8 A merged them: the old limit);
                   sieve_energy > 0: through a low-rank basis of the templates (search_svd: K basis maps by FFT, every
                   template's map a K-term combination fused with the running maximum on tensor cores);
                B0 screen: at the sieve's resolution, both orientations of each site perturbed by half the step, pixels
                   within 2 (screen_sites: templates shared by the sites of one grid orientation, real-space patches);
                   z from the sieve's own mean / sd at that pixel;
                B  middle stage: 6 A, a quarter step about B0's best, 3 depth planes, pixels within 1 (local_search,
                   Fourier-space GEMM on the band, Band); z from 4,096 random orientations at that pixel;
                C  3.5 A: every plane, then perturbations within one grid step, every plane again, half that step;
                D  the exhaustive statistic's mean and sd at each final pixel from a fixed random 40,000 (stats_orientations) of the
                   orientations x every plane (search_sites_f), its max with C's: z, threshold for the full search
                   (Search.site_statistic; the best grid trial scored with its template in a box holding the CTF's
                   spread, as the exhaustive mode's templates: unwrapped_scores).
                The gates of A, B0 and B (site_z, screen_z, mid_z) scale with the search (stage_cuts, scaled_cuts).
                A noise site's score is a maximum over a subset of the exhaustive search's trials (plus the local
                refinement every mode does), so the threshold from the full search size stays conservative.
                Whole-micrograph correlations (the sieve, exhaustive) run on a padded grid timed per shape (fft_grid:
                2-3-5-7-smooth sizes), each map's inverse transform a cuFFT 2D plan run in place right after its
                product, while that is in the L2 cache (cufft.py), and every batch of maps is reduced in one pass
                (_reduce_kernel, which also applies each template's norm).
                After orientation-based suppression, final picks closer than min_dist / 2 are both kept when their
                centres are more than depth_sep_frac x diameter apart in 3D. For example, at min_dist = 100 A,
                a matching pose 40 A from a stronger pick is suppressed even with a 500 A depth difference.
    sieve       the earlier fast mode: one sieve (local maxima of its z-map), then at each site the full grid as
                one fp16 GEMM (prescreen on a 2x coarser grid), refinement, and the cascade's stage D for the score
                (sieve_score).

Baited reconstruction (Lucas et al. 2023, omit_sphere): a sphere of the template is set to zero before the search;
the particles found are reconstructed at their poses (two half maps) and the density in the sphere compared with the
full map's - density that returns there came from the micrographs, not from the template.

    j = templatematch_job(project, micrographs=2, template=13, s=TemplateMatchSettings(sym="D2", diameter_a=200))
    run_templatematch(project, j)

Measured on beta-galactosidase (RELION 5 tutorial: 24 micrographs 3838 x 3710 at 0.885 A/px, 200 kV, ~1 um defocus,
very crowded), template = our Refine3D map (3.06 A, D2), 3.5 A at 1.75 A/px, 2.5 / 1.5 deg over the D2 asymmetric unit
(395,760 orientations) x 13 defocus planes (+-1200 A): threshold 7.43. Truth = the refinement's 4,452 particles (RELION's
curated set), match within 20 A (scripts/tm2d_eval.py); one RTX PRO 4000:
    fast (defaults)                 5.9 s / micrograph   recall 0.887, 7,515 picks (precision vs the curated set 0.525)
                                    position error 0.67 A; pose error 0.47 deg median (97 % < 3 deg, symmetry-aware);
                                    defocus vs CtfRefine per particle: median +5 A, MAD 24 A, offsets r = 0.78
    fast, full sites (no prescreen, template box 293 A)   24.7 s, the same picks and poses
    exhaustive, 1 defocus plane     435 s / micrograph (13 planes ~95 min, not run); micrographs 1-4 recall 0.832
                                    (fast 0.829), 1,298 picks (fast 1,281), poses 0.50 deg
    blob Pick (180 A)               recall 0.04 at 20 A (0.34 at 45 A): picks between crowded particles
    template Pick (map projections) recall 0.55 / precision 0.66 at 20 A (0.61 / 0.73 at 45 A), position error 8.7 A
Kept z: median 11.6 (5-95 %: 9.1-13.7); 181 of 7,515 within 1 of the threshold; candidates below it (269) are noise
(sieve z-map pixels: median 4, the max of ~13k N(0, 1) values). The picks the curated set lacks (z median 11.1 vs 12.1)
are particles: a baited search (an 8 A sphere 35 A from the centre left out of the template at all 4 D2 copies,
template density there 1 %) reconstructs it to 0.97 of the full map's density from those 3,539 picks alone (0.98 from
the 3,946 curated ones). Extract -> Refine3D on the TemplateMatch poses (no search from scratch): 7,509 particles,
2.90 A in 88 s (the curated set's own refinement: 3.06 A from 4,452); the poses moved 1.4 deg in the first iteration.

In situ (EMPIAR-11544: 30 yeast-lamella images, 60S template, 1.58M orientations x 13 planes, threshold 7.72): the
cascade (fast) kept 10,775 picks; of our exhaustive statistic's detections at the 10,082 deposited cisTEM peaks (9,604:
the peaks cisTEM and our statistic both accept - the cascade's completeness against its own scorer, not an
independent truth) it found 0.968 (depth terciles 0.953 / 0.978 / 0.973), of the deposited peaks 0.924; 106 s per
image on an RTX 2080 Ti; false picks at the threshold: 9 on 30 phase-randomised images, 8 on 10 Gaussian-noise images,
0 on 15 real images with an unrelated template (records/benchmarks/tm2d-audit.md). A map reconstructed at the picks' poses shares
the template's bias inside the search band (res_a): judge it past the band or by omit_sphere.
"""
from __future__ import annotations

import math
import os
import queue
import shutil
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F

from . import pathmap
from . import clock, gpu
from .maputil import write_mrc
from .abinitio import Volume, euler_to_matrix, local_rotations, matrix_to_euler, rotz, sphere_directions, symmetry_ops
from .engine import Optics, ctf_2d, freqs
from .jobspec import params_of, settings_of
from .preprocess import _grid, crop_half
from .project import SET_JOBS, Job, Project, logged, particle_uids
from .tm2d_search import (_batch, _check_triton, _dedup_orient, _greedy_keep, _GRIDS, _lp, _MIC_VALUES, _mic_values,
    _UNWRAPPED_STATS, PaddedBand, _ONE_PASS, _para, _patches, _PLANES, _REDUCE, _reduce, _reduce_kernel, _SLICE, _SLICE_DTYPE, _slice_kernel,
    _slice_points, _SVD_ACC16, _SVD_CONFIG, _svd_max, _svd_max_kernel, _svd_max_torch, _SVD_OFF, _SVDMAX, _TRITON,
    _VECTORS, _vectors_kernel, asym_directions, Band, band_ratios, basis_templates, budget, cascade_step_for,
    COLUMN_NAMES, ctf_rows, defocus_planes, depth_grid, drop_ghosts, ENV_B, ENV_DDF, ENV_MIN_DLL, ENV_RES_HI,
    ENV_RES_LO, ENV_T, envelope_bfactor, fft_grid, final_picks, find_peaks, grid_nearest,
    local_search, log_p_max, LOG_S, lowpass3d, match_statistics, MIC_COLUMNS, mic_values, nice_up, omit_weight,
    omit_weight_sym, orient_peaks, orientations, perturbations, PICK_COLUMNS, plane_group, PLANES_SHARE, pose_angles,
    prepare_map, project, quaternions, refine_sites, scaled_cuts, screen_sites, search_full, search_planes,
    search_sites, search_sites_f, search_svd, sieve_step_for, SLICE_POINTS, smooth_sizes, stage_expect, STAGE_FLOOR,
    STAGE_REF, STAT_COLUMNS, stat_columns, svd_basis, SVD_BK, SVD_BP, SVD_BT, svd_fused, Templates, threshold_for,
    template_power, triton_cdiv, unwrapped_box, unwrapped_scores, whiten, Whitened, WORK_BYTES)  # noqa: F401


@dataclass
class TemplateMatchSettings:
    VERSION: ClassVar[int] = 8          # 2: sieve_energy 0.98 by default (jobs made before keep the plain sieve);
                                        # 3: ghost_xy_a 1 A (jobs made before keep every pick: ghost_xy_a 0);
                                        # 4: same position (5 A) and same pose (30 deg) - version 3 jobs keep 1 A alone;
                                        # 5: and same position within 1 A whatever the poses (ghost_any_xy_a; v4: 0);
                                        # 6: sieve mode scored by the grid's statistic (sieve_score; before: refined)
                                        # 7: threshold_by / fdr / decoy_share (jobs made before: z, no decoys)
                                        # 8: stage_cuts auto (jobs made at 6 - 7: scaled)
    template: int = 0                  # the job whose map is the template: Refine3D / InitialModel / HeteroRefine /
                                        # Class3D / LocalRefine / Sharpen ... (its map before masking); or template_file
    template_class: int = 0             # HeteroRefine / Class3D template: the class map (1-based; 0: the largest class)
    template_file: str = ""             # an .mrc map from outside the project instead (e.g. EMDB: voltools.fetch_emdb)
    sym: str = "C1"                     # point group of the template: only its asymmetric unit is searched (D2: 1/4)
    diameter_a: float = 0.0             # particle's longest dimension (A): spacing of peaks, Extract's box; 0: from the
                                        # template (its solvent mask's extent)
    res_a: float = 3.5                  # resolution of the search: the template is low-passed there and the micrographs
                                        # Fourier-binned to res_a / 2 A/px
    angle_step: float = 2.5             # out-of-plane step (deg)
    psi_step: float = 1.5               # in-plane step (deg)
    defocus_range_a: float = 1200.0     # defocus planes from -range to +range about the micrograph's CTF fit (A) ...
    defocus_step_a: float = 200.0       # ... this far apart (exhaustive: every plane is searched; fast: refined)
    mode: str = "fast"                  # fast (low-resolution sieve -> high-resolution search at candidate sites) |
                                        # exhaustive (every trial over the whole micrograph: minutes per micrograph)
    threshold: float = 0.0              # z-score threshold; 0: per micrograph, the z at which false_positives noise peaks
                                        # are expected among its pixels x trials
    false_positives: float = 1.0        # ... expected false positives per micrograph for the automatic threshold
    threshold_by: str = "z"             # how the picks are kept: "z" (the z threshold above) or "fdr" (opt-in: ranked by
                                        # snr - the best correlation in units of the whitened micrograph's noise - and
                                        # cut at the false-discovery rate fdr measured against decoys, tmfdr.py; needs
                                        # decoy_share > 0). Changed on the job afterwards like the threshold. The rate is
                                        # against phase-randomised (unstructured) decoys: contamination, edges and other
                                        # molecules the template matches are not counted. Measured, fdr 0.05 vs z (cascade
                                        # defaults): EMPIAR-11544, 30 lamella images: 13,549 vs 10,751 picks, recall of
                                        # the deposited MIP peaks 0.954 vs 0.924, of our exhaustive detections 0.968 vs
                                        # 0.968 - of the 2,798 more picks about 300 are deposited peaks; beta-gal, 48
                                        # micrographs, D2, own map: 15,396 vs 13,720 picks, recall of the refined set
                                        # 0.837 vs 0.829, precision 0.546 vs 0.607, pose error 0.50 deg both, Reconstruct
                                        # at the TM poses 2.955 vs 2.839 A; phase-randomised images: 0 vs 23 picks on 30
                                        # lamella images, 0 vs 3 on 48 beta-gal micrographs. A small protein (2,439
                                        # micrographs): the 5,274 picks at FDR 5 % behaved as 40-47 % particles in
                                        # planted-particle mixtures (planted particles alone: 95 % at 5 %, calibrated) -
                                        # its structured false positives were ~10x the estimate. Hence z stays the default
    fdr: float = 0.05                   # threshold_by fdr: the false-discovery rate against the decoys (0.05: 5 %),
                                        # estimated as pi x decoys / picks above the snr cut (cut: the conservative
                                        # bound pi (decoys + 1) / picks <= fdr). Lamellae: 11,814 / 13,549 / 14,864
                                        # picks at 0.01 / 0.05 / 0.1 (snr cut 7.37 / 6.97 / 6.81). No cut holds
                                        # unless pi (D + 1) / fdr picks lie at or above it (D decoys there; pi =
                                        # pixels searched / decoy pixels searched): pi / fdr with none. Then nothing
                                        # is kept and the summary warns (a job of few micrographs). Applied when the
                                        # run ends; while it runs, and when a job takes the picks as they are made
                                        # (follow / Live), kept by z (tmfdr.finish)
    decoy_share: float = 0.0            # share of the micrographs whose phase-randomised copy (same amplitudes, random
                                        # phases: no particle, the same noise level) is searched too, its candidates
                                        # kept as decoys (the job's "decoys" table; movie ids m % round(1 / share) == 0,
                                        # at least one); 0: none. A decoy search takes as long as the micrograph's
                                        # (lamellae 52 vs 54 s on an RTX 4500 Ada): 0.25 added 22 % to the lamella
                                        # search (7 of 30 images). With z the decoys give the z picks' rate against them
    bfactor: float = -1.0               # B-factor (A^2) applied to the template; -1: from each micrograph's power
                                        # spectrum (tm2d_search.envelope_bfactor; measured there), 0: the map as it is
    template_box_a: float = 0.0         # template box (A); 0: diameter + a quarter of the CTF delocalisation at 1.2 um
    min_dist_frac: float = 0.4          # x diameter (the longest dimension): peaks closer than this keep only the best
                                        # (beta-gal, 198 A: 5 % of the refined particles have a neighbour within 99 A)
    depth_sep_frac: float = 0.6         # x diameter: picks closer than min_dist / 2 in the image are both kept when
                                        # their centres (image position + depth = defocus offset) are more than this
                                        # apart in 3D (the duplicate rule downstream, jobs.apart_in_depth, uses the
                                        # same separation)
                                        # - particles overlapping in projection (lamellae, EMPIAR-11544 image 111: 7 of 509
                                        # exhaustive detections were dropped for a better one 27 - 61 A away, 300 - 700 A
                                        # deeper or higher); 0: never. A rule on the depth difference alone (0.5) kept, on
                                        # the 30 images, 25 pairs < 200 A apart in depth (two 60S subunits cannot be);
                                        # the 3D rule at 0.6 drops those 25, 22 of them at no deposited peak, recall of the
                                        # deposited peaks 0.9235 -> 0.9233
    ghost_xy_a: float = 5.0             # A: of two final picks closer than this in the image whose poses agree within
                                        # ghost_deg up to the template's symmetry, the weaker is dropped whatever their
                                        # depths and counted (summary ghost_picks_dropped): the same particle found again
                                        # at a depth alias; 0: off. Simulated D2 beta-gal (relion_project, 8 x 64
                                        # particles, SNR 0.05, sym D2): 22 / 27 second picks within 4 A of a true
                                        # particle, 150 - 840 A above or below it, at its pose up to D2 (1 - 19 deg off,
                                        # z ~8); dropped: duplicates 22 -> 0 and 26 -> 0, recall and precision 1.0, depth
                                        # r 0.957 -> 0.992 / 0.987. EMPIAR-11544 (C1, 10,751 picks of the cascade): the
                                        # pairs within 5 A are 85 - 141 deg apart (stacked ribosomes), none dropped,
                                        # recall 0.968 / 0.923 unchanged; within 68 A 8 pairs are closer than 30 deg.
                                        # Not caught: a pseudo-symmetric particle searched as C1 (beta-gal less a
                                        # quarter: 43 second picks at ~180 deg, the mate of the symmetry it nearly has)
    ghost_deg: float = 30.0             # ... the poses' largest difference (deg, over the symmetry's equivalent poses);
                                        # 0: position alone (settings version 3, 1 A)
    ghost_any_xy_a: float = 1.0         # A: and of two final picks closer than this in the image, whatever their poses
                                        # and depths, the weaker is dropped (counted apart: summary
                                        # ghost_same_position_dropped); 0: off. For the depth aliases of a nearly
                                        # symmetric particle searched as C1, ~180 deg from the true pose: beta-gal less
                                        # a quarter, simulated as above, 43 second picks; the pose rule drops 1, with
                                        # this 18 (25 left), recall 1.0, precision 0.998, depth r 0.960 -> 0.965; D2
                                        # beta-gal searched as C1: 35 dropped, 1 duplicate left. EMPIAR-11544: none
                                        # within 1 A, recall unchanged (2 / 3 / 10 A would drop 1 / 3 / 20 picks at
                                        # unrelated poses, as many as chance gives: real stacked ribosomes)
    sieve_res_a: float = 8.0            # fast: resolution of the sieve over the whole micrograph (A)
    sieve_step: float = 0.0             # fast: angular step of the sieve (deg, out of plane and in plane); 0: from the
                                        # particle's size (cascade_step_for; sieve mode: sieve_step_for), at most 6.5
                                        # deg (beta-gal, 198 A: 6.5; 5 deg gave the same recall at 2.5x the time). A
                                        # larger particle needs a finer sieve: the 60S ribosome (342 A) in yeast
                                        # lamellae (EMPIAR-11544): 4.0 deg (5.0: recall of the exhaustive search's detections
                                        # 0.916 instead of 0.970 on two images)
    sieve_second_deg: float = 20.0      # fast: per pixel the sieve also keeps the best orientation at least this far
                                        # from its best one; sites come from both maps, each site starts from both
    sieve_energy: float = 0.98          # fast: > 0: the sieve through a low-rank basis of its templates holding this
                                        # share of their energy (search_svd: K basis maps, every template's map a
                                        # K-term combination fused with the per-pixel maximum on tensor cores; its z
                                        # sqrt(share) lower, the site threshold with it); 0 (or no GPU / Triton):
                                        # every template correlated by FFT (search_full). EMPIAR-11544, 30 images:
                                        # recall of the deposited peaks 0.9232 vs 0.9231, of the exhaustive statistic's set
                                        # 0.9680 vs 0.9678, 99.1 % of the picks the same, false picks on 30
                                        # phase-randomised images 10 vs 9; RTX 5090 28 -> 18 s per
                                        # image (sieve 17 -> 6 s), RTX PRO 4000 Blackwell 75 -> 45 s; beta-gal 24
                                        # micrographs 99.5 % the same picks
    second_z: float = 0.0               # fast: the second orientation is followed where its sieve z reaches this
                                        # (0: at every site)
    site_alpha_deg: float = 15.0        # fast: sites = sieve maxima in (x, y, orientation): a pixel is suppressed only by a
                                        # better one within 0.2 x diameter whose orientation is within this
    site_z: float = 4.5                 # fast: sites with a sieve z >= this
    screen_z: float = 5.0               # fast: sites whose local refinement at the sieve's resolution (half its step,
                                        # z from the sieve's mean / sd) reaches this go on
    mid_res_a: float = 6.0              # fast: resolution of the middle stage (local search, depth planes)
    mid_z: float = 6.25                 # fast: sites whose middle-stage z reaches this get the full-resolution search
                                        # (lamellae, images 105 / 111 / 138: 6.0 -> 6.25 with stats_orientations 100k ->
                                        # 40k: 1229 -> 1227 of 1319 exhaustive detections, 84 -> 62 s per image)
    mid_levels: str = "0.25:1"          # fast: the middle stage's local search, levels "f:n,...": perturbations of f x the
                                        # sieve step, n either side (out of plane and in plane), each from the last's best
    mid_planes: int = 0                 # fast: defocus planes of the middle stage; 0: from its resolution (+-1200 A at 6 A: 3)
    stats_orientations: int = 40000     # fast: the mean / sd of each final pixel from this many orientations of the full
                                        # grid (random, fixed) x every plane - the exhaustive statistic's, sampled; 0: all
    sieve_z: float = 4.5                # mode sieve: candidate sites are sieve peaks with z >= this ...
    max_sites: int = 5000               # ... at most this many per micrograph (best first; fast: after the middle stage;
                                        # exhaustive: the z-map's sites refined at the end)
    site_radius: int = 2                # sieve (and membrane) modes: pixels searched around each site (2: 5 x 5 at res_a / 2 A/px)
    prescreen_z: float = 6.0            # sieve: > 0: every site first searched on a grid of twice the steps (1/8 of the
                                        # orientations), only sites scoring >= this (and their best pixel +- 1) then on
                                        # the full grid; 0: every site on the full grid. Beta-gal: refined particles
                                        # score >= 7 there (5th percentile), other sites 5.1 (median); 1/3 the sites, the
                                        # same picks, 24 -> 13 s per micrograph
    depth_planes: int = 1               # fast and sieve: defocus planes of the sieve and of the site searches (the pre-screen and,
                                        # without one, the full grid), so particles far above or below the micrograph's
                                        # defocus are not judged at the wrong defocus before it is refined. 1: the
                                        # central plane; 0: from the resolution - an odd number of planes over
                                        # +-defocus_range_a at most res^2 / wavelength apart (phase error <= pi / 2 at res
                                        # midway): 3.5 A, +-1200 A: 5 planes (the 8 A sieve: 1). Yeast lamellae
                                        # (EMPIAR-11544, 120-260 nm; picks' depths 5-95 % -29..+67 nm): 107 vs 109 picks
                                        # at 6x the site-search time - for thicker samples / larger offsets (simulated
                                        # particles at +-1200-1600 A: most found only with planes)
    site_search: str = "full"           # sieve: at each site, "full": every orientation of the grid (then refined);
                                        # "local": the pre-screen's coarse grid (2 x the steps) at every site, then a
                                        # local refinement from its best orientation (coarse step / 2, / 4, / 8) and the
                                        # defocus planes - the z's mean and sd from the coarse grid's trials at that
                                        # pixel, its threshold still the full search's (conservative for noise)
    local_z: float = 4.0                # sieve, local: sites whose coarse-grid z reaches this are refined
    stage_cuts: str = "auto"            # fast: site_z, screen_z and mid_z are "fixed", or "scaled" to this search: each
                                        # is the value above times z / z_ref, never above it - z the score a particle at
                                        # this search's threshold is expected to show at the stage (stage_expect: from
                                        # the share of the template's whitened, CTF-modulated power in the stage's band
                                        # and how alike its projections are there), z_ref the same for the 60S ribosome
                                        # on the lamella images the fixed values were tuned on (STAGE_REF). A small or
                                        # featureless particle or a band holding less of the score lowers the cuts; a
                                        # threshold below the automatic one keeps the fixed cuts (scaled to it, they
                                        # let near-duplicates of one particle through). "auto" (default): scaled for a
                                        # particle up to about SCALED_MAX_DIAMETER_A (100 A): the diameter_a given, else
                                        # the template's span (template_span: its mask's extent about its own centroid,
                                        # within a voxel or two); above it or when unknown "expect": scaled on a
                                        # micrograph where the sieve's expected z is below EXPECT_SCALED_SHARE x z_ref
                                        # (0.75), fixed on the others - the rule decided
                                        # once per job and kept on resume (job_stage_cuts, params stage_cuts_rule), the
                                        # rule applied per micrograph in its record. Measured
                                        # at 3.5 A (RTX 5090): planted 60 A particles, 192 per noise level, found
                                        # fixed / scaled 15 / 22 (noise 1.0), 1 / 4 (1.5), 0 / 0 (2.0); planted 112 and
                                        # 164 A: the scaled rule leaves the cuts as set (same search); EMPIAR-10644
                                        # beta-galactosidase (205 A, 40 micrographs) scaled lowered the cuts ~13 %:
                                        # 4.3x the search time (94.6 vs 22.1 s) for 2,949 vs 2,937 of 3,029
                                        # independently refined particles (+0.4 %); EMPIAR-11544 lamellae (60S, 342 A;
                                        # images 105 + 138) recall of the deposited peaks 0.9312 and of the exhaustive
                                        # set 0.9667 with either, same time. "size": scaled up to about
                                        # SCALED_MAX_DIAMETER_A, fixed above whatever the micrograph (the rule of auto
                                        # before "expect"; preset Fast search): on a featureless 144 A particle it
                                        # finds far fewer of the exhaustive search's detections in a tenth of the time
                                        # (TemplateMatch presets, jobpresets.py)
    unwrapped_score: bool = True        # fast and sieve (score grid): the site's best grid trial is scored again with
                                        # its template made as the exhaustive mode makes it - the projection times the
                                        # CTF on a box that holds the CTF's whole spread (unwrapped_scores), not cut to
                                        # the template box and periodic in it - so one threshold meets one statistic
                                        # in every mode; the mean / sd of the site statistic come from templates on
                                        # that box too (PaddedBand; CELERIS_TM_UNWRAPPED_STATS=0: the template box's,
                                        # for comparisons). False (jobs made before settings version 6): the box-cut
                                        # template's correlation and statistics
    near_misses: bool = False           # fast: on a micrograph with scaled cuts, every candidate scoring up to NEAR_MARGIN
                                        # (2) below the threshold is searched again with the full grid x every plane at
                                        # its 3 x 3 pixels (Search.near_misses) and takes that score, pixel and pose
                                        # where it is higher: the cascade's refinement can end a small or featureless
                                        # particle in another orientation a pixel off. Off by default: its cost grows
                                        # with the grid (orientations x planes) and the bounded stop does not end it
                                        # early. Case K1 (D2, search at 3.5 A, 30 micrographs, one TITAN RTX, gates
                                        # scaled on every micrograph): 197 vs 7.9 s per micrograph with / without, the
                                        # step 191 s of it (97 %), recall of 2,405 independently refined particles
                                        # 0.9817 vs 0.9813 (+1 particle), null picks 2 vs 2 on 30 phase-randomised
                                        # copies; a 546-micrograph job of another D2 set spent 38,322 of 40,278 s in
                                        # it (EXPECT_SCALED_SHARE 1.0 then; at 0.75 both keep the fixed gates). Where
                                        # it pays (apoferritin-like, O, 144 A, 4 micrographs): 0.734 -> 0.798 of the
                                        # exhaustive search's detections, false picks on 16 phase-randomised images 1
                                        # -> 1, 5.9 -> 6.9 s per micrograph (RTX PRO 4500 Blackwell; a second run of
                                        # those micrographs, the wiki's, 4.2 -> 7.9 s). Micrographs with
                                        # fixed cuts never run it (lamellae, 60S: no change)
    sieve_score: str = "grid"           # mode sieve: the detection score. "grid": the exhaustive search's statistic at
                                        # the site, as the cascade's last stage - the grid orientations nearest the
                                        # refined pose x every plane x the pixels within 1, over the mean / sd of
                                        # stats_orientations x every plane there; "refined" (jobs made before settings
                                        # version 6): the refined maximum (finer than the grid, every plane) over the
                                        # mean / sd of the site search's trials (one plane, or the coarse grid) - above
                                        # the threshold's rate on noise without the pre-screen: 24 white-noise
                                        # micrographs of 480 x 480 px, threshold 6.31 for 1 false pick each:
                                        # prescreen_z 0: 40 picks, site_search local: 39, the exhaustive search 11
    min_z: float = 5.0                  # candidates stored with z >= this (the threshold slider can go down to it).
                                        # Complete only in exhaustive mode: the cascade (fast) passes on only the sites
                                        # that reach screen_z and mid_z, so its candidates below the automatic
                                        # threshold are a part of the exhaustive search's (lamellae, 30
                                        # phase-randomised images: counts below z ~7.0 incomplete at a threshold of
                                        # 7.72); a lower threshold set afterwards does not find the others - lower
                                        # mid_z (and screen_z) and search again
    dark: bool = True                   # particles darker than the background (cryo); False for negative stain
    membrane: str = "off"               # proteins in a membrane: the traced membranes (membranes2d) give position and
                                        # pose, so far fewer trials and a lower threshold. "edge": positions
                                        # membrane_offset_a +- membrane_band_a outward from a membrane whose outside is
                                        # known (vesicles, curved arcs), the template's +z axis within membrane_cone_deg
                                        # of the outward normal, every turn about it; "face": over a vesicle (within
                                        # membrane_face_r x its radius of its centre), the axis within the cone of the
                                        # view direction, up or down; "both"; "off": the whole micrograph, every pose.
                                        # Every trial in the regions (mode is not used), scored against the whole grid's
                                        # mean / sd at that pixel (stats_orientations; the constrained trials' own mean
                                        # / sd hold the particle's neighbouring poses: spike-ins at twice the signal were
                                        # found at 0.6-0.8 instead of 1.0), threshold for the regions' pixels x trials. Spike-ins on vesicle micrographs (6 A, +-20 A
                                        # band, 15 deg): edge recall 0.91 vs 0.09 unconstrained at the same signal, about
                                        # 0 false places per micrograph; the template's map must have +z from the
                                        # membrane to its centre (a stalk / TM along -z)
    membrane_offset_a: float = 100.0    # edge: the template's centre from the membrane's middle along the outward normal (A)
    membrane_band_a: float = 40.0       # edge: +- this (A) about membrane_offset_a: a range of stalk heights (doubling the
                                        # band raises the threshold by ~0.1)
    membrane_cone_deg: float = 15.0     # largest angle (deg) between the template's axis and the membrane normal (edge) /
                                        # the view direction (face)
    membrane_face_r: float = 0.5        # face: within this x the vesicle's radius of its centre (nearer the rim the
                                        # membrane is tilted: edge views there)
    membrane_bilayer_a: float = 37.0    # membranes: distance between the bilayer's head-group lines (A), as Pick's
    rules: tuple = ()                   # picks kept only inside every range on their values besides the z threshold:
                                        # "log_p >= 8", "search_mean >= 0", "search_sd <= 1.1", "snr >= 6",
                                        # "ctf_fit_res <= 6", "ice_a 0..800" or {col, min, max} (PICK_COLUMNS, score,
                                        # cc, defocus_offset); changed on the job afterwards like the threshold
                                        # (pickthreshold.set_threshold rules; the page's Filters). Zhang, Grant &
                                        # Grigorieff 2026 kept picks with SNR > 6, a non-negative mean and an sd <= 1.1 of
                                        # the correlation over the orientations at the pick, and 100-800 A of ice
    omit_sphere: tuple = ()           # baited reconstruction: (x, y, z, radius) A from the map centre (x = column); the
                                        # template is zero there, the picks are reconstructed and that region compared
    figures: str = "sample"             # sample (micrographs 1, 2, 5, 10, 20, 50, every 100th) | all | none
    curate: int = 0                     # a Curate job: only the micrographs it accepts are searched (and extracted),
                                        # as a Pick job's curate; 0: every micrograph
    save_zmaps: bool = False            # write each micrograph's per-pixel z-map (exhaustive: the search's; fast: the
                                        # sieve's) to data/NNN/zmaps/<stem>.mrc (float16, the search's pixel size): the
                                        # scaled MIP of Lucas et al. 2021, to compare with another program's
    gpus: str = "auto"                  # GPUs: "auto" (a free one) or a list like "0,2" (micrographs shared among them)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Jobs made before version 2 searched with the plain sieve, before version 3 kept same-position picks, before
        version 4 dropped them by position alone (1 A), before version 5 by position and pose alone (no ghost_any_xy_a):
        before version 6 scored the sieve mode by its refined maximum, before version 7 kept picks by z with no decoys:
        they keep that (a resumed job stays one method) - except that every job, a resumed one of any
        version included, keeps only the best of picks at the same position to 0.1 A (one uid: write_micrograph;
        written both, the second would take the first's pose by uid)."""
        p = dict(params)
        if from_version < 2:
            p.setdefault("sieve_energy", 0.0)
        if from_version < 3:
            p.setdefault("ghost_xy_a", 0.0)
        if from_version < 4:
            p.setdefault("ghost_xy_a", 1.0)
            p.setdefault("ghost_deg", 0.0)
        if from_version < 5:
            p.setdefault("ghost_any_xy_a", 0.0)
        if from_version < 6:
            p.setdefault("sieve_score", "refined")
            p.setdefault("unwrapped_score", False)
            p.setdefault("stage_cuts", "fixed")
        if from_version < 7:                         # (a z threshold, no decoys: as they ran)
            p.setdefault("threshold_by", "z")
            p.setdefault("decoy_share", 0.0)
        if from_version < 8:                         # (versions 6 - 7 scaled the cuts for every particle)
            p.setdefault("stage_cuts", "scaled")
        return p


# ---------------------------------------------------------------------------------------------- one micrograph
def refine_known(wh: Whitened, tm: Templates, xy_a: np.ndarray, A: torch.Tensor, dz: np.ndarray, planes: np.ndarray,
                 ctf: tuple, angle_step: float, psi_step: float, jitter_deg: float = 0.0, seed: int = 0,
                 work: int | None = None) -> dict:
    """Local refinement of known picks against a template (tm, its Volume: e.g. one with a region left out; tmomit):
    the cascade's stage C at given positions xy_a (n, 2) A, orientations A (n, 3, 3) and defocus offsets dz (A),
    no search for sites. Each start is first moved by a rotation of jitter_deg about a random axis and up to one pixel
    (seeded: the same moves for every template of a comparison), so the result is found again from nearby rather than
    inherited from the template the picks were found with; then perturbations within +-2 steps of max(jitter_deg,
    angle_step) / 2 at the start's plane, every plane, half and quarter that step, every plane again, the final
    template's 3 x 3 pixels (sub-pixel parabola) and a parabola through the planes. planes: the defocus offsets
    searched (A); ctf: the micrograph's (du, dv, angle[, phase-plate shift deg]). Returns xy_a, A, dz, cc (best correlation)."""
    dev = wh.image.device
    n = len(xy_a)
    if not n:
        return dict(xy_a=np.zeros((0, 2)), A=torch.zeros((0, 3, 3)), dz=np.zeros(0), cc=np.zeros(0))
    band = Band(tm)
    Cc = band.ctf(ctf_rows(*ctf[:3], planes, *ctf[3:]))
    lim = np.array(wh.image.shape) - 1
    yx = np.round(np.asarray(xy_a, np.float64)[:, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    A = A.to(dev).float().clone()
    g = np.random.default_rng(seed)
    if jitter_deg > 0:
        ax = g.normal(size=(n, 3))
        ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        from scipy.spatial.transform import Rotation
        R = torch.as_tensor(Rotation.from_rotvec(ax * math.radians(jitter_deg)).as_matrix(), dtype=torch.float32)
        A = R.to(dev) @ A
        yx = yx + g.integers(-1, 2, size=(n, 2))
    yx = np.clip(yx, 1, lim - 1)
    pl = torch.as_tensor(np.abs(np.asarray(dz)[:, None] - planes[None]).argmin(1), device=dev)
    best = torch.full((n,), -1e30, device=dev)
    st_ = max(float(jitter_deg), float(angle_step)) / 2
    ps_ = max(float(jitter_deg), float(psi_step)) / 2
    planes_cc = None
    for D, r in ((perturbations(st_, 2, ps_, 2), 2), (None, 1), (perturbations(st_ / 2, 1, ps_ / 2, 1), 1),
                 (perturbations(st_ / 4, 1, ps_ / 4, 1), 1), (None, 1)):
        if D is None:                                 # every plane at the best orientation
            rc = local_search(wh.image, band, yx, A, torch.eye(3)[None], r, Cc, work=work)
            up = rc["cc"] > best
            pl = torch.where(up, rc["plane"], pl)
            planes_cc = rc["row"] if planes_cc is None else torch.where(up[:, None], rc["row"], planes_cc)
        else:
            rc = dict(cc=torch.empty_like(best), dy=torch.empty_like(pl), dx=torch.empty_like(pl), A=A.clone())
            for p_ in torch.unique(pl).tolist():
                gi = torch.nonzero(pl == p_)[:, 0]
                rg = local_search(wh.image, band, yx[gi.cpu().numpy()], A[gi], D, r, Cc[p_:p_ + 1], work=work)
                rc["cc"][gi], rc["dy"][gi], rc["dx"][gi], rc["A"][gi] = rg["cc"], rg["dy"], rg["dx"], rg["A"]
            up = rc["cc"] > best
            A = torch.where(up[:, None, None], rc["A"], A)
        best = torch.where(up, rc["cc"], best)
        mv = up.cpu().numpy()[:, None]
        yx = np.clip(yx + np.where(mv, np.stack([rc["dy"].cpu().numpy(), rc["dx"].cpu().numpy()], 1), 0), 1, lim - 1)
    gr = torch.empty((n, 9), device=dev)
    for p_ in torch.unique(pl).tolist():
        gi = torch.nonzero(pl == p_)[:, 0]
        gr[gi] = local_search(wh.image, band, yx[gi.cpu().numpy()], A[gi], torch.eye(3)[None], 1, Cc[p_:p_ + 1],
                              work=work)["grid"]
    best = torch.maximum(best, gr[:, 4])
    gr = gr.reshape(-1, 3, 3)
    sy = _para(gr[:, 0, 1], gr[:, 1, 1], gr[:, 2, 1]).cpu().numpy()
    sx = _para(gr[:, 1, 0], gr[:, 1, 1], gr[:, 1, 2]).cpu().numpy()
    nd = len(planes)
    ar = torch.arange(n, device=dev)
    lo, hi = (pl - 1).clamp(min=0), (pl + 1).clamp(max=nd - 1)
    inner = (pl > 0) & (pl < nd - 1)
    dfrac = torch.where(inner, _para(planes_cc[ar, lo], planes_cc[ar, pl], planes_cc[ar, hi]), torch.zeros_like(best))
    step_dz = float(np.diff(planes).mean()) if nd > 1 else 0.0
    dz_new = (torch.as_tensor(np.asarray(planes, np.float32), device=dev)[pl] + dfrac * step_dz).cpu().numpy()
    xy = wh.xy_a(yx + np.stack([sy, sx], 1)).astype(np.float64)
    return dict(xy_a=xy, A=A.cpu(), dz=dz_new.astype(np.float64), cc=best.cpu().numpy())


SCALED_MAX_DIAMETER_A = 100.0   # stage_cuts "auto": scaled cuts up to this particle span, fixed cuts above (the
                                # gain was found for 60 A particles; at 112 - 342 A the rule left the cuts as set or
                                # cost 4.3x the search time for +0.4 % recall: TemplateMatchSettings.stage_cuts) ...
NEAR_MARGIN = 2.0               # fast mode, micrographs with scaled cuts: candidates this far below the threshold are
                                # searched again exhaustively at their 3 x 3 pixels (Search.near_misses). Apoferritin
                                # (case S, 4 micrographs): 69 of the exhaustive search's 738 detections had a candidate
                                # at the same place (median 0.5 A) scoring a median 1.5 below it (another orientation, a
                                # pixel off); with this 0.734 -> 0.798 of the exhaustive detections, 1 false pick on 16
                                # null images as before, 5.9 -> 6.9 s per micrograph (RTX PRO 4500 Blackwell).
                                # CELERIS_TM_NEAR: "0" off, "all" on every micrograph (comparisons)
NEAR_GAIN = 0.05                # ... and take its result only when it scores this much higher: the search often finds
                                # the site's own trial again, equal to rounding, and taking that dropped the sub-pixel
                                # position (positions of one planted site 0.08 A apart between two work budgets)
NEAR_FIRST = 128                # ... nearest the threshold first, in blocks (the first 128, then up to 512, 2048, ...
                                # in all); after each block the
NEAR_STOP = 0.5                 # gains found so far (exhaustive minus cascade z) say how many of the rest would reach
                                # the threshold: each candidate left counts the share of those gains at least its
                                # distance below it, and the step ends when the sum is below NEAR_STOP (half a pick).
                                # The candidates nearest the threshold, which are the likeliest particles, gain the most,
                                # so the sum overstates what is left. Measured with the template's B-factor from each
                                # micrograph, where up to 8.5x more candidates fall in the band (C1 ladder model
                                # 2ffx: 134 -> 32 s per micrograph, recall the same): records/benchmarks/
                                # tm2d-template-envelope.md "Bounded near-miss step". CELERIS_TM_NEAR_STOP=0: every
                                # candidate in the band (comparisons)
_NEAR = os.environ.get("CELERIS_TM_NEAR", "1")
try:
    _NEAR_STOP = float(os.environ.get("CELERIS_TM_NEAR_STOP", NEAR_STOP))
except ValueError:
    _NEAR_STOP = NEAR_STOP


def near_block_ends(n: int, first: int = NEAR_FIRST) -> list[int]:
    """The ends of the near-miss step's blocks over n candidates (cumulative counts): first, 4 first, 16 first, ... up
    to n (each block projects every template again: few blocks)."""
    ends, b = [], min(n, first)
    while True:
        ends.append(b)
        if b >= n:
            return ends
        b = min(n, 4 * b)


def near_expected_left(gain: np.ndarray, deficit_left: np.ndarray) -> float:
    """How many of the candidates not yet searched would reach the threshold: for each (its deficit, the distance below
    the threshold) the share of the gains found so far that are at least as large, summed."""
    if not len(deficit_left):
        return 0.0
    if not len(gain):
        return float("inf")
    g = np.sort(np.asarray(gain, np.float64))
    return float((len(g) - np.searchsorted(g, np.asarray(deficit_left, np.float64), side="left")).sum() / len(g))


def _near_on(rule: str, on: bool = True) -> bool:
    """Whether a micrograph's candidates below the threshold are searched again (rule: the stage-cut rule applied; on:
    the near_misses setting)."""
    return on and (_NEAR == "all" or (_NEAR != "0" and rule == "scaled"))


EXPECT_SCALED_SHARE = 0.75      # ... unless a particle at the threshold is expected to score below this share of
                                # STAGE_REF at the sieve (stage_expect): then scaled for larger particles too (rule
                                # "expect", per micrograph); the near-miss step runs only on scaled micrographs. At 1.0
                                # every micrograph whose sieve gate scaling lowers was scaled: on 30 micrographs of a D2
                                # particle searched at 3.5 A (share below 1.0, above 0.75) that took 197 s per micrograph
                                # against 3.4 s (TITAN RTX; 191 s of it the near-miss step over a 395,760-orientation
                                # grid) for 0.982 against 0.977 of 2,405 reference particles, so the default stays at
                                # 0.75 and stage_cuts "scaled" asks for the scaled gates. The sieve's expected z over STAGE_REF["sieve"]:
                                # apoferritin (O, 144 A; projections correlate 0.41 at 8 A) 0.53 - 0.61 on 8
                                # micrographs: fixed cuts kept 0.38 of the exhaustive detections on 4, scaled 0.80
                                # (0.66 vs 9.9 s per micrograph, RTX 4500 Ada); a D7 proteasome (160 A) 0.88 - 0.90 on 3:
                                # fixed 0.79 of the exhaustive detections on 1 and 0.82 of the deposited particles,
                                # scaled 0.91 / 0.90, no false pick on 3 phase-randomised copies either way (2.7 s Ada
                                # vs 9.4 s RTX PRO 4500 Blackwell) - at 0.75 it keeps the fixed gates;
                                # beta-galactosidase (205 A, the 4.3x case above) 0.87; at 1.09 - 1.25 (60S on
                                # lamellae, 50S in cells, 80S, a 150 A C1 membrane protein) the cuts stay fixed


def template_span(vol: np.ndarray, apix: float, res_a: float) -> float | None:
    """The template's extent (A) for stage_cuts "auto": twice the largest distance of its solvent mask's voxels from
    the mask's own centroid. The map is padded to a cube (cube_map: auto_mask takes cubes) and the particle moved to
    the box centre first, so the mask's solvent level is sampled about the particle wherever it sits in its box
    (measure_diameter measures from the box centre). None when the mask is empty (the size is unknown). A template
    within a voxel or two of the 100 A limit can fall on either side of it."""
    from .jobs_refine3d import cube_map
    from .masking import auto_mask
    v = cube_map(torch.as_tensor(np.asarray(vol), dtype=torch.float32))
    res = max(res_a, 4.0)
    idx = torch.nonzero(auto_mask(v, apix, res_a=res) > 0.5).to(torch.float64)
    if not len(idx):
        return None
    shift = [int(round(v.shape[i] // 2 - float(idx[:, i].mean()))) for i in range(3)]
    if any(shift):                                   # (the particle at the centre; its mask made again there)
        v = torch.roll(v, shifts=shift, dims=(0, 1, 2))
        idx = torch.nonzero(auto_mask(v, apix, res_a=res) > 0.5).to(torch.float64)
        if not len(idx):
            return None
    d = torch.sqrt(((idx - idx.mean(0)) ** 2).sum(1)).max()
    return float(2.0 * d * apix)

def stage_cuts_rule(stage_cuts: str, span_a: float | None) -> str:
    """The stage-cut rule a search uses: "scaled" as set; "auto" (the literal value only) -> scaled for a template whose
    span (template_span) is up to SCALED_MAX_DIAMETER_A, "expect" above and when the span is unknown (each micrograph:
    scaled when a particle at its threshold is expected to score below EXPECT_SCALED_SHARE of STAGE_REF at the sieve,
    fixed otherwise; "expect" as stored passes through); "size" -> scaled up to SCALED_MAX_DIAMETER_A, fixed above and
    when the span is unknown; any other stored value ("fixed", or "" of a job made before the setting had a name) ->
    fixed, as such values always ran."""
    if stage_cuts in ("scaled", "expect"):
        return stage_cuts
    if stage_cuts in SIZED_CUTS:
        d = float(span_a or 0.0)
        return "scaled" if 0.0 < d <= SCALED_MAX_DIAMETER_A else ("expect" if stage_cuts == "auto" else "fixed")
    return "fixed"


SIZED_CUTS = ("auto", "size")                   # stage_cuts values decided by the template's span


class Search:
    """The template prepared for one device: the high-resolution Volume (box b at the working pixel size), the
    sieve's Volume (fast mode), the orientation grids and defocus planes."""

    def __init__(self, vol: np.ndarray, vol_apix: float, s: TemplateMatchSettings, mic_shape: tuple, mic_apix: float,
                 optics: Optics, diameter_a: float, dev):
        self.s, self.optics, self.dev, self.diameter_a = s, optics, dev, diameter_a
        # the stage-cut rule, decided once for this template (a job passes the rule it stored when it first ran)
        self.cut_span_a = ((float(s.diameter_a) if s.diameter_a > 0 else template_span(vol, vol_apix, s.res_a))
                           if s.mode == "fast" and s.stage_cuts in SIZED_CUTS else None)   # (a given diameter: used)
        self.cut_rule = stage_cuts_rule(s.stage_cuts, self.cut_span_a)
        self.dz = defocus_planes(s.defocus_range_a, s.defocus_step_a)
        ny = mic_shape[0]

        def grid_apix(work):                         # the binned micrograph's exact pixel size
            work = max(mic_apix, work)
            return mic_apix * ny / (int(round(ny * mic_apix / work / 2)) * 2)
        self.wa = grid_apix(s.res_a / 2)
        # the particle plus a quarter of the CTF delocalisation at ~1.2 um: beta-gal (198 A) at 220 A (b 128) scored
        # as at 250 and 293 A (the full delocalisation), 5.8 vs 6.9 vs 10.3 s per micrograph
        box_a = s.template_box_a or (diameter_a + 0.25 * optics.wavelength * (12000.0 + s.defocus_range_a) / s.res_a)
        self.b = nice_up(box_a / self.wa)
        v, self.mask, _ = prepare_map(vol, vol_apix, self.b, self.wa, s.res_a, diameter_a, omit=tuple(s.omit_sphere),
                                      dev=dev, sym=s.sym)
        self.map = v
        self.tpow = template_power(v, self.wa) if s.bfactor < 0 else None   # (bfactor < 0: B from each micrograph)
        self.last_b, self.last_env = max(0.0, float(s.bfactor)), None
        self.vol = Volume(self.b, dev, pad=2, grid_correct=True)
        self.vol.set_real(v)
        self.A = orientations(s.angle_step, s.psi_step, s.sym).to(dev)
        self.sym_ops = symmetry_ops(s.sym).double().numpy()        # equivalent poses A S (same-pose picks)
        self.n_trials = len(self.A) * len(self.dz)
        if s.mode in ("fast", "sieve"):
            self.wa1 = grid_apix(s.sieve_res_a / 2)
            self.b1 = nice_up(box_a / self.wa1)
            v1, _, _ = prepare_map(vol, vol_apix, self.b1, self.wa1, s.sieve_res_a, diameter_a,
                                   omit=tuple(s.omit_sphere), dev=dev, sym=s.sym)
            self.vol1 = Volume(self.b1, dev, pad=2, grid_correct=True)
            self.vol1.set_real(v1)
        if s.mode == "fast":                         # the cascade
            self.sieve_step = s.sieve_step or cascade_step_for(diameter_a, s.sieve_res_a)
            self.A1 = orientations(self.sieve_step, self.sieve_step, s.sym).to(dev)
            self.waB = grid_apix(s.mid_res_a / 2)
            self.bB = nice_up(box_a / self.waB)
            vB, _, _ = prepare_map(vol, vol_apix, self.bB, self.waB, s.mid_res_a, diameter_a,
                                   omit=tuple(s.omit_sphere), dev=dev, sym=s.sym)
            self.volB = Volume(self.bB, dev, pad=2, grid_correct=True)
            self.volB.set_real(vB)
            self.dzB = depth_grid(s.defocus_range_a, s.mid_res_a, optics.wavelength, s.mid_planes)
            self.dz1 = depth_grid(s.defocus_range_a, s.sieve_res_a, optics.wavelength, s.depth_planes)
            g = torch.Generator().manual_seed(0)
            An = orientations(self.sieve_step / 2, self.sieve_step / 2, s.sym)
            self.A_normB = An[torch.randperm(len(An), generator=g)[:4096]].to(dev)
            self.A_stats = self._stats_sample(g)
        if s.mode == "sieve":
            self.A_stats = self._stats_sample(torch.Generator().manual_seed(0))
            self.sieve_step = s.sieve_step or sieve_step_for(diameter_a, s.sieve_res_a)
            self.A1 = orientations(self.sieve_step, self.sieve_step, s.sym).to(dev)
            self.A2 = orientations(2 * s.angle_step, 2 * s.psi_step, s.sym).to(dev) \
                if s.prescreen_z > 0 or s.site_search == "local" else None
            lam = optics.wavelength
            self.dz1 = depth_grid(s.defocus_range_a, s.sieve_res_a, lam, s.depth_planes)       # the sieve's planes
            self.dz2 = depth_grid(s.defocus_range_a, s.res_a, lam, s.depth_planes)             # the site searches'
        self.Aq = None                                # quaternions of the grid (fast: its orientations nearest a pose)
        self.work = budget(dev)                       # the working budget of every batch (budget(), WORK_BYTES)

    def _stats_sample(self, g) -> torch.Tensor:
        """The orientations of the full grid a site's mean / sd come from: stats_orientations of them (random, fixed;
        0: all)."""
        s = self.s
        n_st = min(len(self.A), int(s.stats_orientations)) if s.stats_orientations > 0 else len(self.A)
        return self.A[torch.randperm(len(self.A), generator=g)[:n_st].to(self.dev)] if n_st < len(self.A) else self.A

    def site_statistic(self, wh, tm, band, Cc, yx: np.ndarray, A: torch.Tensor, du: float, dv: float,
                       angle: float) -> dict:
        """The exhaustive search's statistic at given sites: per site (integer pixel yx (n, 2) of wh, refined
        orientation A (n, 3, 3)) the grid's maximum - the 32 grid orientations nearest A x every defocus plane (Cc: the
        band's CTFs of self.dz) x the pixels within 1 - and the mean / sd of the correlation over A_stats x every plane
        at the pixel of that maximum. Returns cc (the larger of the two maxima), mean, std, pixel yx (n, 2), and the
        orientation A and plane index of the trial that gave cc: the grid maximum's, or where the sampled trials'
        maximum is larger by more than NEAR_GAIN in z (sampled, (n,) bool) that sampled trial's - so a pick is
        reported at the pose of its score (a tie keeps the refined pose: the same trial, found twice). The refined
        maximum is finer than the grid (a continuum of trials) and so higher, for noise too: on phase-randomised images
        it gave 2-3 picks above the grid's threshold."""
        dev, work = self.dev, self.work
        if self.Aq is None:
            self.Aq = quaternions(self.A.cpu()).to(dev)
        lim = np.array(wh.image.shape) - 1
        nb = grid_nearest(self.Aq, A, min(32, len(self.A)))
        rg = local_search(wh.image, band, yx, self.A[nb], torch.eye(3)[None], 1, Cc, work=work)
        ygrid = np.clip(yx + np.stack([rg["dy"].cpu().numpy(), rg["dx"].cpu().numpy()], 1), 0, lim)
        B = unwrapped_box(tm, self.diameter_a, max(du, dv) + float(np.abs(self.dz).max())) \
            if self.s.unwrapped_score else tm.b
        # with unwrapped_score the mean / sd come from templates on that box too (PaddedBand): cut to the template box,
        # the CTF's spread wraps around it and every trial's correlation at a particle reads lower - apoferritin (O,
        # 144 A, defocus to 1.6 um) 0.41 below the exhaustive z at the same place (median), on the box 0.00
        bandS = PaddedBand(tm, B) if (B > tm.b and _UNWRAPPED_STATS) else band
        stD = search_sites_f(wh, tm, self.A_stats, self._ctf(du, dv, angle, self.dz), ygrid, 0, work=work, band=bandS)
        smax, sarg, n_df = stD["max"][:, 0], stD["arg"][:, 0], stD["n_df"]
        out = dict(cc=torch.maximum(rg["cc"], smax), mean=stD["mean"][:, 0], std=stD["std"][:, 0],
                   yx=ygrid, A=rg["A"], plane=rg["plane"])
        gain = NEAR_GAIN * out["std"]                  # (a tie, often the same trial: the refined pose is kept)
        out["sampled"] = smax > rg["cc"] + gain
        # the sampled trials' maximum on the box the grid trial is rescored on below: the padded box, or the template
        # box itself when that already holds the CTF's spread (B == tm.b)
        unwrapped_max = smax if (bandS is not band or B <= tm.b) else None
        del stD, rg, bandS
        if self.s.unwrapped_score and len(ygrid):
            # the grid maximum's trial with its template as the exhaustive mode makes it (search_planes): the box-cut
            # correlation above chose the trial and the pixel, this is the score
            dzs = np.asarray(self.dz, np.float64)[out["plane"].cpu().numpy()]
            rows = self._ctf(du, dv, angle, np.zeros(1)).repeat(len(ygrid), 1)
            rows[:, 0] += torch.as_tensor(dzs, dtype=rows.dtype)
            rows[:, 1] += torch.as_tensor(dzs, dtype=rows.dtype)
            out["cc_box"] = out["cc"]
            out["cc"] = unwrapped_scores(wh, tm, ygrid, out["A"], rows, B, work).max(1).values
            out["sampled"] = torch.zeros_like(out["sampled"])
            if unwrapped_max is not None:              # (the sampled grid trials on the same box: grid trials too)
                out["sampled"] = unwrapped_max > out["cc"] + gain
                out["cc"] = torch.maximum(out["cc"], unwrapped_max)
            out["box"] = B
        w = out["sampled"]                            # the score is a sampled trial's: its orientation and plane
        out["A"] = torch.where(w[:, None, None], self.A_stats[sarg // n_df].to(out["A"].dtype), out["A"])
        out["plane"] = torch.where(w, sarg % n_df, out["plane"])
        return out

    def near_misses(self, wh, tm, band, yx: np.ndarray, du: float, dv: float, angle: float) -> dict:
        """The exhaustive search at sites (integer pixel yx (n, 2) of wh): every orientation of the full grid x every
        defocus plane at the 3 x 3 pixels about each site, on the box that holds the CTF's spread with unwrapped_score
        (PaddedBand, as site_statistic) - the exhaustive z of the best of those pixels, with its pixel, orientation,
        defocus offset, correlation, mean and sd. The trials are the exhaustive search's (its orientations and planes,
        at its pixels; a pixel outside the micrograph's real area is not taken), scored as site_statistic scores them:
        not the exhaustive mode's own arithmetic (box, fp16), so not bit for bit its z: on held-out apoferritin the
        cascade's z with this step is the exhaustive z at the same place to a median 0.00 (5th percentile -0.15)."""
        B = unwrapped_box(tm, self.diameter_a, max(du, dv) + float(np.abs(self.dz).max())) \
            if self.s.unwrapped_score else tm.b
        bandS = PaddedBand(tm, B) if (B > tm.b and _UNWRAPPED_STATS) else band
        rn = search_sites_f(wh, tm, self.A, self._ctf(du, dv, angle, self.dz), yx, 1, work=self.work, band=bandS)
        x0, x1, y0, y1 = wh.inside
        off = torch.as_tensor(np.stack(np.divmod(np.arange(9), 3), 1) - 1, device=rn["z"].device)    # (9, 2) dy, dx
        p = torch.as_tensor(np.asarray(yx), device=off.device)[:, None] + off[None]               # (n, 9, 2)
        out_ = (p[..., 0] < y0) | (p[..., 0] >= y1) | (p[..., 1] < x0) | (p[..., 1] >= x1)
        zb, kb = rn["z"].masked_fill(out_, -1e30).max(1)
        ar = torch.arange(len(yx), device=zb.device)
        arg = rn["arg"][ar, kb]
        k = kb.cpu().numpy()
        lim = np.array(wh.image.shape) - 1
        return dict(z=zb.cpu().numpy(), yx=np.clip(yx + np.stack([k // 3 - 1, k % 3 - 1], 1), 0, lim),
                    A=self.A.to(zb.device)[arg // rn["n_df"]],
                    dz=torch.as_tensor(np.asarray(self.dz, np.float32), device=zb.device)[arg % rn["n_df"]],
                    cc=rn["max"][ar, kb], mean=rn["mean"][ar, kb], std=rn["std"][ar, kb])

    def _near_bounded(self, wh, tm, band, yc: np.ndarray, nm: np.ndarray, z: np.ndarray, thr: float, du: float,
                      dv: float, angle: float) -> tuple[np.ndarray, dict]:
        """near_misses on the candidates nm (indices into z / yc, all below the threshold thr), nearest the threshold
        first, in blocks (near_block_ends) until near_expected_left says fewer than NEAR_STOP of the rest would reach
        the threshold: the candidates searched (in that order) and near_misses' result for them."""
        nm = nm[np.argsort(-z[nm], kind="stable")]
        ends = near_block_ends(len(nm)) if _NEAR_STOP > 0 else [len(nm)]
        parts, b0 = [], 0
        for b in ends:
            parts.append(self.near_misses(wh, tm, band, yc[nm[b0:b]], du, dv, angle))
            b0 = b
            if b < len(nm):
                gain = np.concatenate([p["z"] for p in parts]) - z[nm[:b]]
                if near_expected_left(gain, thr - z[nm[b:]]) < _NEAR_STOP:
                    break
        rn = {k: (np.concatenate([p[k] for p in parts]) if isinstance(parts[0][k], np.ndarray)
                  else torch.cat([p[k] for p in parts])) for k in parts[0]}
        return nm[:b0], rn

    def template_b(self, mic: torch.Tensor, apix: float, du: float, dv: float, angle: float, ph: float = 0.0) -> float:
        """The template's B-factor for this micrograph: the setting, or with bfactor < 0 the envelope measured on its
        power spectrum (envelope_bfactor; the fit in last_env)."""
        if self.s.bfactor >= 0:
            self.last_b, self.last_env = float(self.s.bfactor), None
        else:
            self.last_env = envelope_bfactor(mic.to(self.dev), apix, self.wa, (du, dv, angle, ph), self.optics, self.tpow,
                                             self.s.res_a)
            self.last_b = float(self.last_env["b"])
        return self.last_b

    _bounds = None                                    # the area searched by the run() in progress (None: its own)

    _ph = 0.0                                        # the micrograph's phase-plate shift (deg) during run()

    def _ctf(self, du, dv, angle, dz):
        """ctf_rows with the micrograph's phase-plate shift (run's phase_deg)."""
        return ctf_rows(du, dv, angle, dz, self._ph)

    def run(self, mic: torch.Tensor, apix: float, du: float, dv: float, angle: float, log=None,
            progress=None, membranes=None, bounds=None, phase_deg: float = 0.0) -> dict:
        """Peaks of one micrograph (z >= min_z), best first: xy_a (n, 2), z, cc, mean, std, rot / tilt / psi,
        dz (defocus offset A), the threshold, timings. bounds: the area to search ((x0, x1, y0, y1) in mic's pixels;
        None: picking.valid_bounds of mic) - a decoy copy is searched over its micrograph's (tmfdr)."""
        self._bounds = None if bounds is None else tuple(int(v) for v in bounds)
        self._ph = float(phase_deg or 0.0)
        try:
            r = self._run(mic, apix, du, dv, angle, log, progress, membranes)
            r["template_b"] = self.last_b
            if self.last_env is not None:
                r["envelope"] = dict(self.last_env)
            return r
        finally:
            self._bounds = None
            self._ph = 0.0

    def _run(self, mic, apix, du, dv, angle, log, progress, membranes) -> dict:
        s, dev, work = self.s, self.dev, self.work
        t0 = time.time()
        if gpu.is_gpu(dev):
            gpu.reset_peak_memory_stats(dev)
        mic = mic.to(dev)
        if s.membrane != "off":
            return self._membrane(mic, apix, du, dv, angle, membranes, t0)
        if s.mode == "fast":
            return self._cascade(mic, apix, du, dv, angle, log=log)
        wh = whiten(mic, apix, self.wa, s.dark, self._bounds)
        wh1 = whiten(mic, apix, self.wa1, s.dark, self._bounds) if s.mode != "exhaustive" else None
        bf = self.template_b(mic, apix, du, dv, angle, self._ph)
        del mic                                       # the full-size micrograph: not needed past the whitening
        tm = Templates(self.vol, wh.apix, s.res_a, self.optics, wh, bf)
        ctf_all = self._ctf(du, dv, angle, self.dz)
        ctf0 = self._ctf(du, dv, angle, np.zeros(1))
        md = s.min_dist_frac * self.diameter_a
        x0, x1, y0, y1 = wh.inside
        n_pix = max(1, (x1 - x0) * (y1 - y0))
        thr = s.threshold or threshold_for(n_pix, self.n_trials, s.false_positives)
        tim = {}
        zmap, zmap_apix = None, wh.apix
        if s.mode == "exhaustive":
            # (one plane too: the same templates whatever the number of planes; search_full's are cut to the
            # template box, and scored a 60 A particle 0.5 - 0.7 lower)
            fn = search_planes if _PLANES else search_full
            st = fn(wh, tm, self.A, ctf_all, log=log, work=work, progress=progress)
            tim["search"] = time.time() - t0
            # maxima in (x, y, orientation), as the fast mode's sites: overlapping particles keep their own peaks
            Q = quaternions(self.A.cpu()).to(dev)
            yx = orient_peaks(st["z"], Q[st["arg"].long() // len(self.dz)], md / wh.apix, 15.0, min(s.min_z, thr),
                              wh.inside, max_peaks=s.max_sites)
            del Q
            yi, xi = yx[:, 0], yx[:, 1]
            arg = st["arg"][yi, xi].long()
            A0 = self.A[arg // len(self.dz)]
            dz0 = self.dz[(arg % len(self.dz)).cpu().numpy()]
            mu, sd, cmax = st["mean"][yi, xi], st["std"][yi, xi], st["max"][yi, xi]
            hist = _hist(st["z"], wh.inside)
            n_sites = len(yx)
            zmap = st["z"].half().cpu().numpy() if s.save_zmaps else None
            del st
        else:
            tm1 = Templates(self.vol1, wh1.apix, s.sieve_res_a, self.optics, wh1, bf)
            st1 = search_full(wh1, tm1, self.A1, self._ctf(du, dv, angle, self.dz1), work=work)
            tim["sieve"] = time.time() - t0
            # sites half the pick spacing apart: a neighbour's sieve peak must not hide a particle
            yx1, sub1 = find_peaks(st1["z"], 0.5 * md / wh1.apix, s.sieve_z, wh1.inside, max_peaks=s.max_sites)
            hist = _hist(st1["z"], wh1.inside)
            if s.save_zmaps:
                zmap, zmap_apix = st1["z"].half().cpu().numpy(), wh1.apix
            del st1, tm1
            n_sites = len(yx1)
            if not n_sites:
                return self._empty(thr, tim, hist, t0, n_pix, zmap, zmap_apix)
            yxf = wh1.to(yx1 + sub1, wh)
            r = s.site_radius
            dz2 = self.dz2
            site_dz = np.zeros(len(yxf))                # each site's defocus plane for the full grid
            local = s.site_search == "local"
            if local:                                # the coarse grid at every site, then a local refinement
                t2 = time.perf_counter()
                st = search_sites(wh, tm, self.A2, self._ctf(du, dv, angle, dz2), yxf, r, work=work)
                za, k = st["z"].max(1)
                ar = torch.arange(len(yxf), device=dev)
                w = 2 * r + 1
                yx = yxf + np.stack([(k // w - r).cpu().numpy(), (k % w - r).cpu().numpy()], 1)
                a = st["arg"][ar, k]
                A0 = self.A2[a // len(dz2)]
                dz0 = dz2[(a % len(dz2)).cpu().numpy()]
                mu, sd, cmax = st["mean"][ar, k], st["std"][ar, k], st["max"][ar, k]
                del st
                from .picking import dedup
                za = za.cpu().numpy()
                ok = (za >= s.local_z) & dedup(yx[:, ::-1] * wh.apix, za, 0.5 * md)
                self.last_prescreen = (yx, za, dz0)
                oi = torch.as_tensor(np.flatnonzero(ok), device=dev)
                yx, dz0, A0, mu, sd, cmax = yx[ok], dz0[ok], A0[oi], mu[oi], sd[oi], cmax[oi]
                tim["prescreen"] = time.perf_counter() - t2
                n_sites = f"{n_sites} -> {len(yx)}"
            elif s.prescreen_z > 0:                    # the high-resolution search on a coarser grid first (at every
                t2 = time.perf_counter()             # depth plane: a particle high or low in the ice scores there)
                st = search_sites(wh, tm, self.A2, self._ctf(du, dv, angle, dz2), yxf, r, work=work)
                za, k = st["z"].max(1)
                w = 2 * r + 1
                yxf = yxf + np.stack([(k // w - r).cpu().numpy(), (k % w - r).cpu().numpy()], 1)
                site_dz = dz2[(st["arg"][torch.arange(len(k), device=dev), k] % len(dz2)).cpu().numpy()]
                za = za.cpu().numpy()
                from .picking import dedup
                ok = (za >= s.prescreen_z) & dedup(yxf[:, ::-1] * wh.apix, za, 0.5 * md)
                self.last_prescreen = (yxf, za, site_dz)
                yxf, r, site_dz = yxf[ok], 1, site_dz[ok]
                tim["prescreen"] = time.perf_counter() - t2
                del st
                if not len(yxf):
                    return self._empty(thr, tim, hist, t0, n_pix, zmap, zmap_apix)
            if not local:
                t2 = time.perf_counter()
                w = 2 * r + 1
                if s.prescreen_z > 0 and len(dz2) > 1:      # the full grid at each site's own plane: one search per plane
                    ns = len(yxf)
                    kk = np.zeros(ns, np.int64)
                    ai = torch.zeros(ns, dtype=torch.long, device=dev)
                    mu, sd, cmax = (torch.zeros(ns, device=dev) for _ in range(3))
                    for d in np.unique(site_dz):
                        g = np.flatnonzero(site_dz == d)
                        st = search_sites(wh, tm, self.A, self._ctf(du, dv, angle, np.array([d])), yxf[g], r, log=log,
                                          work=work)
                        k = st["z"].argmax(1)
                        ar = torch.arange(len(g), device=dev)
                        gi = torch.as_tensor(g, device=dev)
                        kk[g] = k.cpu().numpy()
                        ai[gi] = st["arg"][ar, k]
                        mu[gi], sd[gi], cmax[gi] = st["mean"][ar, k], st["std"][ar, k], st["max"][ar, k]
                        del st
                    A0 = self.A[ai]
                    dz0 = site_dz
                else:                                    # one search: the central plane (or every depth plane)
                    planes = dz2 if s.prescreen_z <= 0 else np.zeros(1)
                    st = search_sites(wh, tm, self.A, self._ctf(du, dv, angle, planes), yxf, r, log=log, work=work)
                    k = st["z"].argmax(1)
                    ar = torch.arange(len(yxf), device=dev)
                    kk = k.cpu().numpy()
                    a = st["arg"][ar, k]
                    A0 = self.A[a // len(planes)]
                    dz0 = planes[(a % len(planes)).cpu().numpy()]
                    mu, sd, cmax = st["mean"][ar, k], st["std"][ar, k], st["max"][ar, k]
                    del st
                tim["sites"] = time.perf_counter() - t2
                n_sites = f"{n_sites} -> {len(yxf)}" if s.prescreen_z > 0 else n_sites
                yx = yxf + np.stack([kk // w - r, kk % w - r], 1)
        if not len(yx):
            return self._empty(thr, tim, hist, t0, n_pix, zmap, zmap_apix)
        return self._finish(wh, tm, ctf_all, yx, A0, dz0, mu, sd, cmax, thr, tim, hist, n_sites, n_pix, t0, zmap,
                            zmap_apix, ctf=(du, dv, angle, self._ph))

    def _finish(self, wh, tm, ctf_all, yx, A0, dz0, mu, sd, cmax, thr, tim, hist, n_sites, n_pix, t0, zmap=None,
                zmap_apix=None, n_trials=None, ctf=None) -> dict:
        """Sites with their grid maximum, its pose / plane and the pixel's mean / sd -> poses refined about the grid's,
        scores, the final picks (best first)."""
        s, dev, work = self.s, self.dev, self.work
        md = s.min_dist_frac * self.diameter_a
        t1 = time.perf_counter()
        if s.mode != "exhaustive" and s.site_search == "local" and s.membrane == "off":    # from the coarse grid
            ref = refine_sites(wh, tm, A0, ctf_all, self.dz, yx, 2 * s.angle_step, 2 * s.psi_step, levels=3,
                               work=work, dz0=dz0)
        else:
            ref = refine_sites(wh, tm, A0, ctf_all, self.dz, yx, s.angle_step, s.psi_step, work=work, dz0=dz0)
        tim["refine"] = time.perf_counter() - t1
        # exhaustive: the detection score is the grid's - the refinement's maximum (finer than the grid, a continuum
        # of trials) raises the z of noise too (+0.7 median on the lamellae's particles) beyond what the threshold,
        # made for the grid's trials, allows; the refined pose is kept. The sieve mode's site searches see one plane
        # of the grid, or a coarser grid: its score is the grid's statistic computed at the refined site
        # (site_statistic; sieve_score "refined": the refined maximum, jobs made before settings version 6).
        sieve = s.mode == "sieve" and s.membrane == "off"
        won_yx = None
        if sieve and s.sieve_score != "refined":     # the exhaustive statistic at the site, as the cascade's stage D
            t1 = time.perf_counter()
            band = Band(tm)
            lim = np.array(wh.image.shape) - 1
            pix = np.clip(yx + np.round(np.stack([ref["dy"].cpu().numpy(), ref["dx"].cpu().numpy()], 1)).astype(np.int64),
                          1, lim - 1)
            stD = self.site_statistic(wh, tm, band, band.ctf(ctf_all), pix, ref["A"], *ctf[:3])   # (the phase: self._ph)
            cc, mu, sd = stD["cc"], stD["mean"], stD["std"]
            won = stD["sampled"]                     # (scored by a sampled trial: reported at its pose and pixel)
            if bool(won.any()):
                rA, rdz = ref["A"].to(won.device), ref["dz"].to(won.device, torch.float32)
                pdz = torch.as_tensor(self.dz, device=won.device, dtype=torch.float32)[stD["plane"]]
                ref = dict(ref, A=torch.where(won[:, None, None], stD["A"].to(rA.dtype), rA),
                           dz=torch.where(won, pdz, rdz))
                won_yx = (won.cpu().numpy(), stD["yx"])
            del stD, band
            tim["stats"] = time.perf_counter() - t1
        else:
            cc = torch.maximum(ref["cc"], cmax) if sieve else cmax
        z = ((cc - mu) / sd).cpu().numpy()
        yxs = yx + np.stack([ref["dy"].cpu().numpy(), ref["dx"].cpu().numpy()], 1)
        if won_yx is not None:
            yxs[won_yx[0]] = won_yx[1][won_yx[0]]
        xy_a = wh.xy_a(yxs).astype(np.float64)
        rot, tilt, psi = (v.cpu().numpy() for v in matrix_to_euler(ref["A"].cpu()))
        keep = final_picks(xy_a, ref["A"], z, md, dz=ref["dz"].cpu().numpy(),
                           depth_a=s.depth_sep_frac * self.diameter_a) & (z >= min(s.min_z, thr))
        keep, n_ghost, n_ghost_xy = drop_ghosts(xy_a, z, keep, s.ghost_xy_a, ref["A"], s.ghost_deg, self.sym_ops,
                                                s.ghost_any_xy_a)
        o = np.argsort(-z[keep])
        sd_np = sd.cpu().numpy()

        def sel(v):
            return np.asarray(v)[keep][o]
        out = dict(xy_a=sel(xy_a), z=sel(z), cc=sel(cc.cpu().numpy()), mean=sel(mu.cpu().numpy()), std=sel(sd_np),
                   local_std=sel(sd_np / max(float(np.median(sd_np)), 1e-9)), rot=sel(rot), tilt=sel(tilt),
                   psi=sel(psi), dz=sel(ref["dz"].cpu().numpy()), threshold=thr, n_sites=n_sites, hist=hist, ghosts=n_ghost + n_ghost_xy,
                   ghosts_pose=n_ghost, ghosts_xy=n_ghost_xy,
                   n_trials=n_trials or self.n_trials, n_pixels=n_pix, apix=wh.apix)
        tim["total"] = time.time() - t0
        out["seconds"] = tim
        if zmap is not None:
            out["zmap"], out["zmap_apix"] = zmap, zmap_apix
        if gpu.is_gpu(dev):
            out["peak_gb"] = gpu.max_memory_allocated(dev) / 1e9
        return out

    # ------------------------------------------------------------------------------------- membrane-constrained
    MEMBRANE_BIN_DEG = 5.0                            # edge sites share one orientation set per 5 deg of normal angle

    def membrane_sites(self, mm, wh) -> dict:
        """The membrane regions' sites on the working grid (one per (2 site_radius + 1)^2 pixels, so the searched
        pixels tile them): edge (offset band of membranes with a decided outside, each site's outward normal angle)
        and face (within membrane_face_r of a fitted vesicle's centre, not in the band)."""
        from .membranes2d import DECIDED
        s = self.s
        r = int(s.site_radius)
        step = 2 * r + 1
        x0, x1, y0, y1 = wh.inside
        yy, xx = np.mgrid[y0 + r:y1 - r:step, x0 + r:x1 - r:step]
        yx = np.stack([yy.ravel(), xx.ravel()], 1)
        xy = wh.xy_a(yx)
        kind = np.zeros(len(yx), np.int8)            # 0: none, 1: edge, 2: face
        theta = np.zeros(len(yx))
        if s.membrane in ("edge", "both") and len(yx):
            d, ang, cid = mm.near(xy)
            dec = np.array([c.get("sides") in DECIDED for c in mm.curves] + [False], bool)[np.where(cid >= 0, cid, -1)]
            band = dec & np.isfinite(d) & (np.abs(d - s.membrane_offset_a) <= s.membrane_band_a)
            kind[band] = 1
            theta[band] = np.deg2rad(ang[band])
        if s.membrane in ("face", "both") and len(yx):
            for c in mm.curves:
                if c.get("sides") == "circle":
                    inside = np.hypot(xy[:, 0] - c["cx_a"], xy[:, 1] - c["cy_a"]) < s.membrane_face_r * c["radius_a"]
                    kind[inside & (kind == 0)] = 2
        keep = kind > 0
        return dict(yx=yx[keep], kind=kind[keep], theta=theta[keep], px=step * step)

    def membrane_sets(self) -> dict:
        """The constrained orientation sets: face, and edge per MEMBRANE_BIN_DEG bin of the normal angle (the cone
        widened by half a bin); the exact edge cone's mean size (for the threshold); the whole grid's sample for the
        mean / sd."""
        if getattr(self, "_msets", None) is not None:
            return self._msets
        s, A = self.s, self.A
        ax = A[:, :, 2].float()                       # the template's +z in the image: x, y, depth (image = A @ map)
        cosc = math.cos(math.radians(s.membrane_cone_deg))
        cosb = math.cos(math.radians(s.membrane_cone_deg + self.MEMBRANE_BIN_DEG / 2))
        nb = int(round(360 / self.MEMBRANE_BIN_DEG))
        edge, exact = [], []
        for k in range(nb):
            t = math.radians(k * self.MEMBRANE_BIN_DEG)
            dot = ax @ torch.tensor([math.cos(t), math.sin(t), 0.0], device=ax.device)
            edge.append(A[dot >= cosb])
            exact.append(int((dot >= cosc).sum()))
        g = torch.Generator().manual_seed(0)
        n_st = min(len(A), int(s.stats_orientations)) if s.stats_orientations > 0 else len(A)
        stats = A[torch.randperm(len(A), generator=g)[:n_st].to(A.device)] if n_st < len(A) else A
        self._msets = dict(edge=edge, edge_trials=float(np.mean(exact)), face=A[ax[:, 2].abs() >= cosc], stats=stats)
        return self._msets

    def _membrane(self, mic: torch.Tensor, apix: float, du: float, dv: float, angle: float, mm, t0: float) -> dict:
        """membrane != "off": every trial of the constrained sets at the regions' sites (search_sites), each pixel's
        maximum scored against the whole grid's mean / sd there; threshold for the regions' pixels x their trials."""
        s, dev, work = self.s, self.dev, self.work
        wh = whiten(mic, apix, self.wa, s.dark, self._bounds)
        bf = self.template_b(mic, apix, du, dv, angle, self._ph)
        del mic
        tm = Templates(self.vol, wh.apix, s.res_a, self.optics, wh, bf)
        ctf_all = self._ctf(du, dv, angle, self.dz)
        n_df = len(self.dz)
        tim = {}
        st_ = self.membrane_sites(mm, wh) if mm is not None else dict(yx=np.zeros((0, 2), np.int64), kind=np.zeros(0),
                                                                        theta=np.zeros(0), px=1)
        ms = self.membrane_sets()
        yxs, kind = st_["yx"], st_["kind"]
        n_edge, n_face = int((kind == 1).sum()), int((kind == 2).sum())
        tests = st_["px"] * (n_edge * ms["edge_trials"] + n_face * len(ms["face"])) * n_df
        n_pix = st_["px"] * (n_edge + n_face)
        thr = s.threshold or threshold_for(1.0, max(tests, 1.0), s.false_positives)
        n_tr = int(round(tests / max(n_pix, 1)))
        if not len(yxs):
            out = self._empty(thr, tim, np.zeros(len(Z_BINS) - 1), t0, 0)
            out.update(n_trials=0, membrane_sites=dict(edge=0, face=0))
            return out
        r = int(s.site_radius)
        nsh = (2 * r + 1) ** 2
        t1 = time.perf_counter()
        full = search_sites(wh, tm, ms["stats"], ctf_all, yxs, r, work=work)
        mu_all, sd_all = full["mean"].view(len(yxs), nsh), full["std"].view(len(yxs), nsh)
        del full
        tim["statistics"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        mx = torch.full((len(yxs), nsh), -float("inf"), device=dev)
        A_best = torch.zeros((len(yxs), nsh, 3, 3), device=dev, dtype=self.A.dtype)
        p_best = torch.zeros((len(yxs), nsh), dtype=torch.long, device=dev)
        nb = len(ms["edge"])
        groups = {}
        for i, (k, t) in enumerate(zip(kind, st_["theta"])):
            key = -1 if k == 2 else int(round(math.degrees(t) / self.MEMBRANE_BIN_DEG)) % nb
            groups.setdefault(key, []).append(i)
        for key, idx in groups.items():
            Aset = ms["face"] if key < 0 else ms["edge"][key]
            if not len(Aset):
                continue
            ii = torch.as_tensor(idx, device=dev)
            st = search_sites(wh, tm, Aset, ctf_all, yxs[idx], r, work=work)
            a = st["arg"].view(len(idx), nsh).long()
            mx[ii] = st["max"].view(len(idx), nsh).float()
            A_best[ii] = Aset[a // n_df]
            p_best[ii] = a % n_df
            del st
        tim["search"] = time.perf_counter() - t1
        z = (mx - mu_all) / sd_all
        zb, kb = z.max(1)
        hist = np.histogram(np.clip(zb.cpu().numpy(), Z_BINS[0], Z_BINS[-1] - 1e-6), Z_BINS)[0]
        ok = (zb >= min(s.min_z, thr)).cpu().numpy()
        if not ok.any():
            out = self._empty(thr, tim, hist, t0, n_pix)
            out.update(n_trials=n_tr, membrane_sites=dict(edge=n_edge, face=n_face))
            return out
        oi = torch.as_tensor(np.flatnonzero(ok), device=dev)
        k = kb[oi]
        w = 2 * r + 1
        kk = k.cpu().numpy()
        yx = yxs[ok] + np.stack([kk // w - r, kk % w - r], 1)
        A0 = A_best[oi, k]
        dz0 = self.dz[p_best[oi, k].cpu().numpy()]
        mu, sd, cmax = mu_all[oi, k], sd_all[oi, k], mx[oi, k]
        del mx, A_best, mu_all, sd_all, z
        out = self._finish(wh, tm, ctf_all, yx, A0, dz0, mu, sd, cmax, thr, tim, hist,
                           f"{n_edge} edge + {n_face} face sites", n_pix, t0, n_trials=n_tr)
        out["membrane_sites"] = dict(edge=n_edge, face=n_face)
        return out

    # ------------------------------------------------------------------------------------------ the cascade (fast)
    def _cascade(self, mic: torch.Tensor, apix: float, du: float, dv: float, angle: float, log=None) -> dict:
        """mode fast: see the module docstring (A sieve -> sites -> B0 screen -> B mid resolution -> C 3.5 A local
        search -> D statistics). Same outputs as run()."""
        s, dev, work = self.s, self.dev, self.work
        t0 = time.time()
        tim = {}
        md = s.min_dist_frac * self.diameter_a
        wh = whiten(mic, apix, self.wa, s.dark, self._bounds)
        wh1 = whiten(mic, apix, self.wa1, s.dark, self._bounds)
        whB = whiten(mic, apix, self.waB, s.dark, self._bounds)
        bf = self.template_b(mic, apix, du, dv, angle, self._ph)
        x0, x1, y0, y1 = wh.inside
        n_pix = max(1, (x1 - x0) * (y1 - y0))
        auto_thr = threshold_for(n_pix, self.n_trials, s.false_positives)
        thr = s.threshold or auto_thr
        # the stage cuts for this micrograph: the settings, or scaled by the z an at-threshold particle shows at each
        # stage (128 projections: ms). A user threshold below the automatic one keeps the fixed cuts: scaled to it they
        # fell to the floor and the cascade kept near-duplicates of one particle (threshold 4: 1,753 candidates vs 71)
        # (with the map as it is, B 0, whatever the template's B-factor: STAGE_REF and the fixed cuts were measured so.
        # A blurred template holds more of its power at the sieve's band and read as an easy particle: apoferritin with
        # B 100 got the fixed cuts and lost a fifth of its picks - records/benchmarks/tm2d-template-envelope.md)
        tm = Templates(self.vol, wh.apix, s.res_a, self.optics, wh, 0.0)
        ex = stage_expect(tm, self._ctf(du, dv, angle, np.zeros(1)), (s.sieve_res_a, s.mid_res_a), thr)
        cuts = dict(site_z=float(s.site_z), screen_z=float(s.screen_z), mid_z=float(s.mid_z))
        low = self.cut_rule == "expect" and ex[0]["z"] < EXPECT_SCALED_SHARE * STAGE_REF["sieve"]
        rule = "scaled" if (self.cut_rule == "scaled" or low) and thr >= auto_thr else "fixed"   # (the rule applied here)
        if rule == "scaled":
            cuts = scaled_cuts(s, ex[0]["z"], ex[1]["z"])
        self.last_basis = {}
        self.last_cuts = dict(cuts, rule=rule, z_sieve=round(ex[0]["z"], 3), z_mid=round(ex[1]["z"], 3),
                              share_sieve=round(ex[0]["share"], 4), share_mid=round(ex[1]["share"], 4))
        # A: the sieve over the whole micrograph, best and second-best distant orientation per pixel
        tm1 = Templates(self.vol1, wh1.apix, s.sieve_res_a, self.optics, wh1, bf)
        n1 = len(self.dz1)
        C1 = self._ctf(du, dv, angle, self.dz1)
        basis = {}
        if s.sieve_energy > 0 and svd_fused(dev):
            st1 = search_svd(wh1, tm1, self.A1, C1, work=work, second_deg=s.sieve_second_deg, energy=s.sieve_energy,
                             info=basis)
        else:
            st1 = search_full(wh1, tm1, self.A1, C1, work=work, second_deg=s.sieve_second_deg, gemm_fwd=True)
        hist = _hist(st1["z"], wh1.inside)
        zmap = st1["z"].half().cpu().numpy() if s.save_zmaps else None
        tim["sieve"] = time.time() - t0
        # the sieve's low-rank basis: its size M (K templates) and the template energy it holds, per micrograph
        self.last_basis = (dict(sieve_basis=int(basis["K"]), sieve_share=round(float(basis["captured"]), 5))
                           if "K" in basis else {})
        Q = quaternions(self.A1.cpu()).to(dev)
        R = 0.2 * self.diameter_a / wh1.apix
        # (through a basis every score is sqrt(share) lower: the site threshold with it)
        site_z = cuts["site_z"] * math.sqrt(st1.get("captured", 1.0))
        # (sieve_second_deg 0: no second orientation map - the sieve searches give z2 / arg2 only for a positive
        # angle - so the sites and their starts come from the best one alone; without them: KeyError 'z2')
        maps = (("z", "arg"), ("z2", "arg2")) if "z2" in st1 else (("z", "arg"),)
        yx = [orient_peaks(st1[zk], Q[st1[ak].long() // n1], R, s.site_alpha_deg, site_z, wh1.inside)
              for zk, ak in maps]
        del Q
        yx = np.concatenate(yx)
        n_sites = [len(yx)]
        self.last_stages = {}                          # stage -> site positions (A), for diagnostics
        if not len(yx):
            return self._empty(thr, tim, hist, t0, n_pix, zmap, wh1.apix)
        ya, xa = torch.as_tensor(yx[:, 0], device=dev), torch.as_tensor(yx[:, 1], device=dev)
        par = torch.stack([st1[ak][ya, xa].long() // n1 for _, ak in maps], 1)
        if s.second_z > 0 and len(maps) > 1:           # the second only where it scored
            par[:, 1] = torch.where(st1["z2"][ya, xa] >= s.second_z, par[:, 1], -1)
        mu1, sd1 = st1["mean"], st1["std"]
        del st1
        # B0: the sieve's resolution, both orientations perturbed by half its step, pixels within 2 (templates shared
        # by the sites of one grid orientation)
        t1 = time.perf_counter()
        h = self.sieve_step / 2
        r0 = screen_sites(wh1.image, tm1, yx, par, self.A1, perturbations(h, 1, h, 1), 2, tm1.ctf(C1), work=work)
        # every start that passes goes on as an entry of its own (its pixel, its orientation): a weak particle whose
        # orientation is the runner-up start at its site is not dropped for the stronger wrong one
        lim1 = np.array(wh1.image.shape) - 1
        ys = torch.as_tensor(yx[:, 0], device=dev)[:, None] + r0["dy_s"]
        xs = torch.as_tensor(yx[:, 1], device=dev)[:, None] + r0["dx_s"]
        ys, xs = ys.clamp(0, int(lim1[0])), xs.clamp(0, int(lim1[1]))
        z0s = (r0["cc_s"] - mu1[ys, xs]) / sd1[ys, xs]
        ok = torch.nonzero(z0s >= cuts["screen_z"])
        self.last_stages["sieve"] = wh1.xy_a(np.stack([ys[:, 0].cpu().numpy(), xs[:, 0].cpu().numpy()], 1)).astype(np.float32)
        self.last_stages["sieve_z0"] = z0s.max(1).values.cpu().numpy().astype(np.float32)
        ii, ss = ok[:, 0], ok[:, 1]
        yx = np.stack([ys[ii, ss].cpu().numpy(), xs[ii, ss].cpu().numpy()], 1)
        A0e, z0 = r0["A_s"][ii, ss], z0s[ii, ss].cpu().numpy()
        k = _dedup_orient(yx[:, ::-1] * wh1.apix, A0e, z0, 0.25 * md, 10.0)
        A0, yx = A0e[torch.as_tensor(k, device=dev)], yx[k]
        self.last_stages["screen"] = wh1.xy_a(yx).astype(np.float32)
        del r0, mu1, sd1, tm1
        n_sites.append(len(yx))
        tim["screen"] = time.perf_counter() - t1
        if not len(yx):
            return self._empty(thr, tim, hist, t0, n_pix, zmap, wh1.apix)
        # B: mid resolution, perturbations of a quarter step, depth planes, pixels within 1; z from a random subset of
        # a grid of half the sieve's step at that pixel
        t1 = time.perf_counter()
        tmB = Templates(self.volB, whB.apix, s.mid_res_a, self.optics, whB, bf)
        bandB = Band(tmB)
        yx = wh1.to(yx, whB)
        CB = bandB.ctf(self._ctf(du, dv, angle, self.dzB))
        for lev in str(s.mid_levels).split(","):      # hill-climbing levels (fraction of the sieve step : n)
            fr, nl = (float(v) for v in lev.split(":"))
            q_ = self.sieve_step * fr
            rB = local_search(whB.image, bandB, yx, A0, perturbations(q_, int(nl), q_, int(nl)), 1, CB, work=work)
            yx = np.clip(yx + np.stack([rB["dy"].cpu().numpy(), rB["dx"].cpu().numpy()], 1), 0,
                         np.array(whB.image.shape) - 1)
            A0 = rB["A"]
        c0 = len(self.dzB) // 2
        stn = search_sites_f(whB, tmB, self.A_normB, self._ctf(du, dv, angle, self.dzB[c0:c0 + 1]), yx, 0, work=work,
                             band=bandB)
        zB = ((rB["cc"] - stn["mean"][:, 0]) / stn["std"][:, 0]).cpu().numpy()
        del stn
        k = np.flatnonzero(zB >= cuts["mid_z"])
        k = k[_dedup_orient(yx[k][:, ::-1] * whB.apix, rB["A"][torch.as_tensor(k, device=dev)], zB[k], 0.25 * md, 10.0)]
        if s.max_sites and len(k) > s.max_sites:
            k = k[np.argsort(-zB[k])[:s.max_sites]]
        self.last_stages["mid_all"] = whB.xy_a(yx).astype(np.float32)
        self.last_stages["mid_all_z"] = zB.astype(np.float32)
        ki = torch.as_tensor(k, device=dev)
        A, plane0, yx = rB["A"][ki], self.dzB[rB["plane"][ki].cpu().numpy()], yx[k]
        self.last_stages["mid"] = whB.xy_a(yx).astype(np.float32)
        del rB, tmB, bandB
        n_sites.append(len(yx))
        tim["mid"] = time.perf_counter() - t1
        if not len(yx):
            return self._empty(thr, tim, hist, t0, n_pix, zmap, wh1.apix)
        # C: the search's resolution - at the plane nearest B's, perturbations within one grid step; every plane at
        # the best; then half that step; sub-pixel position and defocus by parabolas
        t1 = time.perf_counter()
        tm = Templates(self.vol, wh.apix, s.res_a, self.optics, wh, bf)
        band = Band(tm)
        Cc = band.ctf(self._ctf(du, dv, angle, self.dz))
        yx = whB.to(yx, wh)
        lim = np.array(wh.image.shape) - 1
        pl = torch.as_tensor(np.abs(plane0[:, None] - self.dz[None]).argmin(1), device=dev)
        best = torch.full((len(yx),), -1e30, device=dev)
        st_, ps_ = s.angle_step / 2, s.psi_step / 2
        # every plane first (a particle 400 A off the middle stage's plane searched for its orientation at the wrong
        # defocus - phase error ~2 rad at 3.5 A - lost z: refined z 0.45 below the exhaustive one at the 5th percentile)
        for D, r in ((None, 1), (perturbations(st_, 2, ps_, 2), 2), (None, 1), (perturbations(st_ / 2, 1, ps_ / 2, 1), 1)):
            if D is None:                             # every plane at the best orientation
                rc = local_search(wh.image, band, yx, A, torch.eye(3)[None], r, Cc, work=work)
                up = rc["cc"] > best
                pl = torch.where(up, rc["plane"], pl)
                planes_cc = rc["row"]                  # (n, n_df) at the best pixel
            else:
                rc = dict(cc=torch.empty_like(best), dy=torch.empty_like(pl), dx=torch.empty_like(pl), A=A.clone(),
                          grid=None)
                for p_ in torch.unique(pl).tolist():
                    gi = torch.nonzero(pl == p_)[:, 0]
                    g = gi.cpu().numpy()
                    rg = local_search(wh.image, band, yx[g], A[gi], D, r, Cc[p_:p_ + 1], work=work)
                    rc["cc"][gi], rc["dy"][gi], rc["dx"][gi], rc["A"][gi] = rg["cc"], rg["dy"], rg["dx"], rg["A"]
                up = rc["cc"] > best
                A = torch.where(up[:, None, None], rc["A"], A)
            best = torch.where(up, rc["cc"], best)
            mv = up.cpu().numpy()[:, None]
            yx = np.clip(yx + np.where(mv, np.stack([rc["dy"].cpu().numpy(), rc["dx"].cpu().numpy()], 1), 0), 1, lim - 1)
        # the final template at the 3 x 3 pixels about the final pixel (sub-pixel position)
        g = torch.empty((len(yx), 9), device=dev)
        for p_ in torch.unique(pl).tolist():
            gi = torch.nonzero(pl == p_)[:, 0]
            g[gi] = local_search(wh.image, band, yx[gi.cpu().numpy()], A[gi], torch.eye(3)[None], 1, Cc[p_:p_ + 1],
                                 work=work)["grid"]
        best = torch.maximum(best, g[:, 4])
        g = g.reshape(-1, 3, 3)
        tim["refine"] = time.perf_counter() - t1
        # D: the detection score is the exhaustive search's at that place - the grid's maximum (its orientations
        # nearest the refined one x every plane, the pixels within 1) over the mean / sd of a random subset of the
        # full grid x every plane there. The refined maximum is finer than the grid (a continuum of trials) and so
        # higher, for noise too: on phase-randomised images it gave 2-3 picks above the grid's threshold.
        t1 = time.perf_counter()
        stD = self.site_statistic(wh, tm, band, Cc, yx, A, du, dv, angle)
        ar = torch.arange(len(yx), device=dev)
        mu, sd, cc = stD["mean"], stD["std"], stD["cc"]
        won = stD["sampled"]                         # (scored by a sampled trial: reported at its pose and pixel)
        A_won, pl_won, yx_won = stD["A"], stD["plane"], stD["yx"]
        del stD
        tim["stats"] = time.perf_counter() - t1
        # sub-pixel: parabolas through the final template's correlations; defocus: through the planes' values
        sy = _para(g[:, 0, 1], g[:, 1, 1], g[:, 2, 1])
        sx = _para(g[:, 1, 0], g[:, 1, 1], g[:, 1, 2])
        nd = len(self.dz)
        lo, hi = (pl - 1).clamp(min=0), (pl + 1).clamp(max=nd - 1)
        inner = (pl > 0) & (pl < nd - 1)
        dfrac = torch.where(inner, _para(planes_cc[ar, lo], planes_cc[ar, pl], planes_cc[ar, hi]), torch.zeros_like(cc))
        step_dz = float(np.diff(self.dz).mean()) if nd > 1 else 0.0
        dz = torch.as_tensor(self.dz, device=dev, dtype=torch.float32)[pl] + dfrac * step_dz
        z = ((cc - mu) / sd).cpu().numpy()
        yxs = yx + np.stack([sy.cpu().numpy(), sx.cpu().numpy()], 1)
        if bool(won.any()):
            w = won.cpu().numpy()
            A = torch.where(won[:, None, None], A_won.to(A.dtype), A)
            dz = torch.where(won, torch.as_tensor(self.dz, device=dev, dtype=torch.float32)[pl_won], dz)
            yxs[w] = yx_won[w]
        del A_won, pl_won
        # E: near misses on a micrograph with scaled cuts (a small or featureless particle, whose refinement can end
        # in another orientation and a pixel off): the exhaustive search itself at the 3 x 3 pixels about the site
        nm = np.flatnonzero((z >= thr - NEAR_MARGIN) & (z < thr)) \
            if _near_on(self.last_cuts["rule"], s.near_misses) else []
        if len(nm):
            t1 = time.perf_counter()
            yc = yx.copy()                           # (about a sampled winner's own pixel)
            if bool(won.any()):
                w = won.cpu().numpy()
                yc[w] = yx_won[w]
            n_band = len(nm)
            nm, rn = self._near_bounded(wh, tm, band, yc, nm, z, thr, du, dv, angle)
            up = np.flatnonzero(rn["z"] > z[nm] + NEAR_GAIN)   # (a tie: the site's own refined place and pose kept)
            if len(up):
                i, iu = nm[up], torch.as_tensor(nm[up], device=dev)
                z[i], yxs[i] = rn["z"][up], rn["yx"][up]
                ju = torch.as_tensor(up, device=dev)
                A[iu], dz[iu] = rn["A"][ju], rn["dz"][ju]
                cc[iu], mu[iu], sd[iu] = rn["cc"][ju], rn["mean"][ju], rn["std"][ju]
            self.last_cuts = dict(self.last_cuts, near=int(len(nm)), near_band=int(n_band), near_up=int(len(up)))
            tim["near"] = time.perf_counter() - t1
        xy_a = wh.xy_a(yxs).astype(np.float64)
        rot, tilt, psi = (v.cpu().numpy() for v in matrix_to_euler(A.cpu()))
        keep = final_picks(xy_a, A, z, md, dz=dz.cpu().numpy(), depth_a=s.depth_sep_frac * self.diameter_a) & \
            (z >= min(s.min_z, thr))
        keep, n_ghost, n_ghost_xy = drop_ghosts(xy_a, z, keep, s.ghost_xy_a, A, s.ghost_deg, self.sym_ops,
                                                s.ghost_any_xy_a)
        o = np.argsort(-z[keep])
        sd_np = sd.cpu().numpy()

        def sel(v):
            return np.asarray(v)[keep][o]
        out = dict(xy_a=sel(xy_a), z=sel(z), cc=sel(cc.cpu().numpy()), mean=sel(mu.cpu().numpy()), std=sel(sd_np),
                   local_std=sel(sd_np / max(float(np.median(sd_np)), 1e-9)), rot=sel(rot), tilt=sel(tilt),
                   psi=sel(psi), dz=sel(dz.cpu().numpy()), threshold=thr,
                   n_sites=" -> ".join(str(v) for v in n_sites), hist=hist, ghosts=n_ghost + n_ghost_xy,
                   ghosts_pose=n_ghost, ghosts_xy=n_ghost_xy, n_trials=self.n_trials, n_pixels=n_pix,
                   apix=wh.apix, stage_cuts=self.last_cuts, **self.last_basis)
        tim["total"] = time.time() - t0
        out["seconds"] = tim
        if zmap is not None:
            out["zmap"], out["zmap_apix"] = zmap, wh1.apix
        if gpu.is_gpu(dev):
            out["peak_gb"] = gpu.max_memory_allocated(dev) / 1e9
        return out

    def _empty(self, thr, tim, hist, t0, n_pix, zmap=None, zmap_apix=None):
        """No candidates: the same outputs as a search with some, its z-map included when save_zmaps made one
        (a micrograph without candidates had no score map otherwise)."""
        e = np.zeros(0)
        tim["total"] = time.time() - t0
        out = dict(xy_a=np.zeros((0, 2)), z=e, cc=e, mean=e, std=e, local_std=e, rot=e, tilt=e, psi=e, dz=e,
                   threshold=thr, n_sites=0, hist=hist, n_trials=self.n_trials, n_pixels=n_pix, apix=self.wa,
                   seconds=tim, **getattr(self, "last_basis", {}))
        if self.s.mode == "fast" and getattr(self, "last_cuts", None):     # (set for this micrograph before stage A)
            out["stage_cuts"] = self.last_cuts
        if zmap is not None:
            out["zmap"], out["zmap_apix"] = zmap, zmap_apix
        return out


Z_BINS = np.linspace(-6, 20, 261)


# ---------------------------------------------------------------------------------------------- depth
# Each pick's defocus offset dz (A) from the micrograph's CTF fit is its height in the ice. Sign: defocus is underfocus
# positive (RELION), and underfocus images a plane above the specimen (a weaker objective lens focuses further
# upstream; protein looks dark, as when the exit wave is propagated backwards, while forward propagation makes it
# bright). So a pick with dz > 0 (more underfocus) lies further below that plane: lower in the ice, nearer the
# objective lens (the side where the beam leaves the sample); dz < 0: higher, towards the electron source. Which face is
# the support's depends on how the grid was loaded.
DEPTH_SIGN = ("dz > 0: more underfocus = lower in the ice (nearer the objective lens, where the beam leaves); "
              "dz < 0: higher (towards the electron source)")


def depth_stats(xy_a: np.ndarray, dz: np.ndarray, min_picks: int = 12) -> dict:
    """The ice layer from one micrograph's kept picks: a plane dz = a x + b y + c fitted to their depths (least squares,
    then again without picks beyond 3.5 robust sd of it), its tilt (deg) and the direction in the image (deg from +x
    towards +y, y down) in which the picks go deeper (dz grows); the median depth, and the spread of the depths about
    the plane (5-95 %: an estimate of the ice thickness the particle centres fill; it includes each pick's defocus error,
    ~25 A on beta-gal). Nones with fewer than min_picks picks."""
    xy, z = np.asarray(xy_a, np.float64).reshape(-1, 2), np.asarray(dz, np.float64).reshape(-1)
    out = dict(n=int(len(z)), dz_median_a=round(float(np.median(z)), 1) if len(z) else None, depth_spread_a=None,
               depth_spread_raw_a=None, ice_tilt_deg=None, ice_tilt_dir_deg=None, plane=None)
    if len(z) >= 4:
        out["depth_spread_raw_a"] = round(float(np.percentile(z, 95) - np.percentile(z, 5)), 1)
    if len(z) < min_picks:
        return out
    c = xy.mean(0)
    M = np.column_stack([xy - c, np.ones(len(z))])
    ok = np.ones(len(z), bool)
    for _ in range(2):
        p, *_ = np.linalg.lstsq(M[ok], z[ok], rcond=None)
        res = z - M @ p
        mad = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok]))) + 1e-6
        ok = np.abs(res - np.median(res[ok])) <= 3.5 * mad
        if ok.sum() < min_picks:
            ok[:] = True
    res = z - M @ p
    a, b = float(p[0]), float(p[1])
    out.update(depth_spread_a=round(float(np.percentile(res, 95) - np.percentile(res, 5)), 1),
               ice_tilt_deg=round(math.degrees(math.atan(math.hypot(a, b))), 2),
               ice_tilt_dir_deg=round(math.degrees(math.atan2(b, a)), 1),
               plane=[a, b, float(p[2] - a * c[0] - b * c[1])])
    return out


def mic_record(stem: str, r: dict, keep: np.ndarray, seconds: float) -> dict:
    """One micrograph's numbers for the page (a line of tm_mics.jsonl): picks, z, depth of the kept picks."""
    d = depth_stats(r["xy_a"][keep], r["dz"][keep])
    zk = r["z"][keep]
    sc = r.get("stage_cuts")                         # fast mode: the stage-cut rule applied (a search's dict, or the
    rule = sc.get("rule") if isinstance(sc, dict) else sc   # value a re-flag carries over from the record)
    return dict(stem=stem, t=round(time.time(), 1), picks=int(keep.sum()), candidates=int(len(keep)),
                **({"stage_cuts": rule} if rule in ("scaled", "fixed") else {}),
                threshold=round(float(r["threshold"]), 3), z_median=round(float(np.median(zk)), 2) if len(zk) else None,
                seconds=round(float(seconds), 2), sites=str(r.get("n_sites")), ghosts=int(r.get("ghosts") or 0),
                ghosts_pose=int(r.get("ghosts_pose") or 0), ghosts_xy=int(r.get("ghosts_xy") or 0),
                ghosts_uid=int(r.get("ghosts_uid") or 0), **{k: v for k, v in d.items() if k != "n"},
                **{k: r[k] for k in BASIS_KEYS if r.get(k) is not None},
                **({"template_b": round(float(r["template_b"]), 1)} if r.get("template_b") is not None else {}))


GHOST_KEYS = ("ghosts", "ghosts_pose", "ghosts_xy", "ghosts_uid")   # a record's counts of dropped picks (kept when a
                                                                     # re-flag writes its record again)
BASIS_KEYS = ("sieve_basis", "sieve_share")    # fast mode's sieve basis: size M and template energy held (kept too)
RULE_KEYS = ("stage_cuts", "template_b")       # fast mode's stage-cut rule applied to the micrograph, the template's
                                                # B-factor used on it (kept too)
MIC_RESULT_DIR = os.path.join("picks", "tm_mics")


_RECORD_INTS = ("picks", "candidates") + ("ghosts", "ghosts_pose", "ghosts_xy", "ghosts_uid")
_RECORD_NUMS = ("t", "threshold", "z_median", "seconds", "depth_spread_a", "ice_tilt_deg", "ice_tilt_dir_deg",
                "sieve_basis", "sieve_share", "template_b")


def _valid_record(d) -> bool:
    """Whether a micrograph record read from disk has the fields the summary and the pages read in their types: a
    stem, counts as non-negative integers, numbers as numbers (None allowed)."""
    if not isinstance(d, dict) or not isinstance(d.get("stem"), str) or not d["stem"]:
        return False
    for k in _RECORD_INTS:
        v = d.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
            return False
    for k in _RECORD_NUMS:
        v = d.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return False
    return True


def mic_records(job) -> dict:
    """Micrograph statistics by stem. Compressed searches save a result before the catalog marks them complete."""
    import json
    if not hasattr(job, "find"):
        return {}
    p = job.find("tm_mics.jsonl")
    out = {}
    if p:
        try:
            with open(p, encoding="utf-8") as fh:
                for ln in fh:
                    try:
                        d = json.loads(ln)
                    except ValueError:                # a line being written
                        continue
                    if _valid_record(d):
                        out[d["stem"]] = d
        except OSError:
            pass
    folder = job.find(MIC_RESULT_DIR)
    if folder and os.path.isdir(folder):
        for name in os.listdir(folder):
            if name.endswith(".json"):
                try:
                    with open(os.path.join(folder, name), encoding="utf-8") as fh:
                        d = json.load(fh)
                except (OSError, ValueError):
                    continue                  # an unreadable sidecar: the jsonl record (if any) stands for it
                if _valid_record(d):          # (one with a bad field does not replace the jsonl record either)
                    out[d["stem"]] = d
    return out


def records_rebuilt(project, job, recs: dict | None = None) -> dict:
    """mic_records(job) plus, for each micrograph with saved picks but no usable record (its sidecar and its jsonl line
    both missing or unreadable), the numbers its saved picks hold - picks, candidates, threshold, z_median and the
    depth statistics of mic_record - marked rebuilt; ghosts, seconds and the sieve basis are not in the picks and are
    left out. The job's summaries read these, so such a micrograph's statistics are not lost."""
    recs = dict(mic_records(job) if recs is None else recs)
    try:
        tab = project.pick_table(job)
    except Exception:                                  # noqa: BLE001 - no catalog rows: the records as read
        return recs
    for row in tab.itertuples():
        stem = str(row.stem)
        if stem in recs:
            continue
        try:
            p = project.picks(job, int(row.movie_id))
        except Exception:                              # noqa: BLE001 - its picks unreadable too: nothing to rebuild
            continue
        keep = np.asarray(p.get("keep", ()), bool)
        n = len(keep)
        z = np.asarray(p.get("score", np.zeros(n)), np.float64)
        dz = np.asarray(p.get("defocus_offset", np.zeros(n)), np.float64)
        if len(z) != n or len(dz) != n or len(p["xy_a"]) != n:
            continue
        th = getattr(row, "threshold", None)
        th = None if th is None or not np.isfinite(float(th)) else round(float(th), 3)
        xy = np.asarray(p["xy_a"], np.float64).reshape(-1, 2)
        ok = keep & np.isfinite(xy).all(1) & np.isfinite(dz)       # (the fit on finite picks; the counts are all)
        zk = z[keep & np.isfinite(z)]
        d = depth_stats(xy[ok], dz[ok])
        recs[stem] = dict(stem=stem, picks=int(keep.sum()), candidates=n, threshold=th,
                          z_median=round(float(np.median(zk)), 2) if len(zk) else None,
                          **{k: v for k, v in d.items() if k != "n"}, rebuilt=True)
    return recs


def _mic_result_path(job, movie):
    return os.path.join(job.path, MIC_RESULT_DIR, f"{int(movie)}.json")


def _save_mic_result(path, record):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    pathmap.replace(tmp, path)


def rewrite_mic_records(job, rows: list[tuple[int, dict]]):
    """Update threshold-dependent statistics, keeping compressed results even if the diagnostic log cannot be written."""
    import json
    for m, record in rows:
        result_path = _mic_result_path(job, m)
        if any(k in record for k in BASIS_KEYS) or os.path.isfile(result_path):
            _save_mic_result(result_path, record)
    tmp = None
    try:
        path = job.find("tm_mics.jsonl") or job.out("tm_mics.jsonl")
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            for _, record in rows:
                fh.write(json.dumps(record) + "\n")
        pathmap.replace(tmp, path)
    except OSError:
        if tmp is not None:
            with suppress(OSError):
                os.unlink(tmp)


def _append_mic_record(job, record: dict):
    import json
    with open(job.out("tm_mics.jsonl"), "a+b") as fh:
        if fh.tell():
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":                   # a stopped writer can leave a partial record at the end
                fh.write(b"\n")
        fh.write((json.dumps(record) + "\n").encode("utf-8"))


LZ_BINS = np.arange(4.0, 25.01, 0.25)               # the live z histogram's bins


class _Halted(Exception):
    """A TemplateMatch job ends early: its search workers stop at their next chunk (run_templatematch)."""


class _LiveFile:
    """live.json of a running TemplateMatch job (the page polls it): the newest snapshot, written by a thread of its
    own (atomic replace), so the job never waits on the disk."""

    def __init__(self, path: str):
        from . import bgthreads                      # (closed by the job; at exit too: no write cut short)
        self.path, self.data, self.ev, self.done = path, None, threading.Event(), False
        self.th = bgthreads.start(self._loop, name="tm-live", stop=self._end)

    def _end(self):
        self.done = True
        self.ev.set()

    def put(self, d: dict):
        self.data = d
        self.ev.set()

    def _loop(self):
        import json
        while True:
            self.ev.wait(5.0)
            self.ev.clear()
            d = self.data
            if d is not None:
                try:
                    with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
                        json.dump(d, fh)
                    pathmap.replace(self.path + ".tmp", self.path)
                except OSError:
                    pass
            if self.done:
                return

    def close(self):
        self._end()
        self.th.join(timeout=30)


def _hist(z: torch.Tensor, inside: tuple) -> np.ndarray:
    """Counts of a z-map's pixels (inside the real area) in Z_BINS."""
    x0, x1, y0, y1 = inside
    v = z[y0:y1, x0:x1].reshape(-1).float().cpu().numpy()
    return np.histogram(np.clip(v, Z_BINS[0], Z_BINS[-1] - 1e-6), Z_BINS)[0]


# ---------------------------------------------------------------------------------------------- the job
UI = dict(
    name="High-resolution template matching",
    blurb="Finds particles by matching projections of a 3D map at high resolution (2D template matching, "
          "Rickgauer et al. 2017): every orientation and a few defocus values, each pick with a statistical score, its 3D "
          "orientation and its defocus.",
    needs="Motion-corrected, CTF-fitted micrographs and a 3D map of the particle (a refinement, or a map file).",
    typical="Picks that need no 2D cleaning, with poses that start a refinement directly; also a check of template "
            "bias (leave a region out of the template and see whether its density comes back).",
    inputs={"micrographs": dict(label="Micrographs", help="The motion-corrected, CTF-fitted micrographs to search."),
            "template": dict(label="Template map", help="The job whose map is the template (any job with a map: a "
                                                        "refinement, a class, a sharpened or imported map). Or give "
                                                        "a map file in the settings.")},
    fields={
        "template": dict(label="Template job", help="The job whose map is the template (set by the input above).",
                         level="advanced", section="Template"),
        "template_class": dict(label="Template class", help="Multi-class template job: the class map to use "
                               "(0: the largest class).", level="advanced", section="Template"),
        "template_file": dict(label="Template map file", help="An .mrc map from outside the project (e.g. from the "
                              "EMDB) instead of a job's map.", level="basic", section=""),
        "sym": dict(label="Symmetry", help="Point-group symmetry of the template: only its asymmetric unit is "
                    "searched (D2: a quarter of the orientations).", level="basic", section=""),
        "diameter_a": dict(label="Particle diameter (Å)", help="Longest dimension; sets the spacing of picks and "
                           "the extraction box. 0: measured from the template.", level="basic", section=""),
        "res_a": dict(label="Resolution (Å)", help="Highest resolution used. 3-4 Å: the score then separates "
                      "particles from noise and contamination best; coarser is faster but less specific.",
                      level="basic", section=""),
        "angle_step": dict(label="Out-of-plane step (°)", help="Angular step between viewing directions (cisTEM: "
                           "2.5°).", level="advanced", section="Search"),
        "psi_step": dict(label="In-plane step (°)", help="Angular step of in-plane rotations (cisTEM: 1.5°).",
                         level="advanced", section="Search"),
        "defocus_range_a": dict(label="Defocus range (Å)", help="Defocus searched around each micrograph's CTF fit, "
                                "plus and minus.", level="advanced", section="Search"),
        "defocus_step_a": dict(label="Defocus step (Å)", help="Distance between the defocus values tried.",
                               level="advanced", section="Search"),
        "mode": dict(label="Search mode", help="Fast: a quick low-resolution pass over the whole micrograph, then "
                     "ever finer searches at the places it finds; the final score is the full search's statistic at "
                     "each place. Exhaustive: the full search everywhere (minutes to hours per micrograph). Sieve: "
                     "a simpler fast mode (one low-resolution pass, then the full grid at its peaks).",
                     level="advanced", section="Search",
                     choices=[["fast", "fast"], ["exhaustive", "exhaustive"], ["sieve", "sieve (simpler fast mode)"]]),
        "threshold": dict(label="Score threshold", help="Keep picks with at least this score (z). 0: set per "
                          "micrograph so about one false pick per micrograph is expected.", level="basic",
                          section=""),
        "false_positives": dict(label="False picks per micrograph", help="For the automatic threshold: how many "
                                "noise peaks per micrograph are acceptable.", level="advanced", section="Picks"),
        "threshold_by": dict(label="Keep picks by", help="z: the score threshold above. FDR: ranked by SNR (the best "
                             "correlation in units of the micrograph's noise) and cut where the estimated false-discovery "
                             "rate, measured against decoys (the candidates found on phase-randomised copies of some "
                             "micrographs), reaches the rate below - a rate on noise: structured false picks are not counted. Needs a decoy share above 0. "
                             "Both can be changed on "
                             "the finished job.", level="advanced", section="Picks",
                             choices=[["z", "z threshold"], ["fdr", "false-discovery rate against decoys"]]),
        "fdr": dict(label="False-discovery rate", help="Keep by FDR: the rate of picks expected on noise, measured "
                    "against phase-randomised decoys (0.05: 5 %). It does not count structured false picks - "
                    "contamination, edges, other molecules the template matches: on a small protein the picks at 5 % "
                    "behaved as 40-47 % particles.", level="advanced", section="Picks"),
        "decoy_share": dict(label="Decoy share", help="Share of the micrographs whose phase-randomised copy (the same "
                            "power spectrum, no particle) is searched too; its candidates are the decoys that measure "
                            "the false-discovery rate. 0.25 adds about a quarter to the search time. 0: no decoys.",
                            level="advanced", section="Picks"),
        "bfactor": dict(label="Template B-factor (Å²)", help="Blurs the template's high resolution to match how fast "
                        "the signal falls off in the data. -1 measures it on each micrograph's power spectrum; 0 uses "
                        "the template as it is.",
                        level="advanced", section="Template"),
        "template_box_a": dict(label="Template box (Å)", help="Box the template is projected in; 0 = the particle plus the "
                               "spread of its signal by the CTF.", level="advanced", section="Template"),
        "min_dist_frac": dict(label="Minimum distance (× diameter)", help="Picks closer than this keep only the "
                              "best one.", level="advanced", section="Picks"),
        "ghost_xy_a": dict(label="Same-position picks (Å)", help="Of two picks closer than this in the image with the "
                           "same pose (below), whatever their depths, the weaker is dropped and counted: the same "
                           "particle found again at another depth. 0: keep both.", level="advanced", section="Picks"),
        "ghost_deg": dict(label="Same pose (°)", help="Two same-position picks count as one particle when their poses "
                          "agree within this, up to the template's symmetry. 0: position alone.", level="advanced",
                          section="Picks"),
        "ghost_any_xy_a": dict(label="Same position, any pose (Å)", help="Of two picks closer than this in the image, "
                               "whatever their poses and depths, the weaker is dropped and counted apart (a nearly "
                               "symmetric particle searched without its symmetry). 0: off - but of picks at the same "
                               "position to 0.1 Å (one particle identity) only the best is kept even then.", level="advanced",
                               section="Picks"),
        "depth_sep_frac": dict(label="Depth separation (× diameter)", help="Within the minimum distance, the weaker "
                               "of two picks with similar orientations is suppressed first. For remaining picks closer "
                               "than half the minimum distance in the image, keep both if their centres are more than "
                               "this far apart in 3D, using defocus for depth. Use 0 to disable the depth exception.", level="advanced",
                               section="Picks"),
        "mid_levels": dict(label="Middle search levels", help="Fast mode: the middle stage's local orientation "
                           "search, as fraction:steps pairs (\"0.25:1\": a quarter of the quick pass's step, one step "
                           "either side), each level from the last one's best.", level="advanced",
                           section="Fast mode"),
        "sieve_res_a": dict(label="Sieve resolution (Å)", help="Fast mode: resolution of the quick pass over the "
                            "whole micrograph.", level="advanced", section="Fast mode"),
        "sieve_step": dict(label="Sieve angular step (°)", help="Fast mode: angular step of the quick pass. 0: from "
                           "the particle's size (finer for large particles).",
                           level="advanced", section="Fast mode"),
        "sieve_second_deg": dict(label="Second orientation (°)", help="Fast mode: the quick pass also keeps, per "
                                 "pixel, the best orientation at least this far from its best one (particles that "
                                 "overlap in projection).", level="advanced", section="Fast mode"),
        "sieve_energy": dict(label="Sieve basis share", help="Fast mode: > 0 runs the quick pass through a compressed "
                             "set of templates (a basis keeping this share of their content, e.g. 0.98): several "
                             "times faster, its scores about 1 % lower. 0: every template as it is.",
                             level="advanced", section="Fast mode"),
        "second_z": dict(label="Second orientation score", help="Fast mode: the second orientation is followed "
                         "where its quick-pass score reaches this (0: everywhere).", level="advanced",
                         section="Fast mode"),
        "site_alpha_deg": dict(label="Same-orientation angle (°)", help="Fast mode: a place is suppressed only by a "
                               "better one nearby whose orientation is within this angle.", level="advanced",
                               section="Fast mode"),
        "site_z": dict(label="Place score", help="Fast mode: places scoring at least this in the quick pass are "
                       "followed.", level="advanced", section="Fast mode"),
        "screen_z": dict(label="Screen score", help="Fast mode: places whose score after a local orientation search "
                         "at the quick pass's resolution reaches this go on.", level="advanced", section="Fast mode"),
        "mid_res_a": dict(label="Middle resolution (Å)", help="Fast mode: resolution of the middle stage.",
                          level="advanced", section="Fast mode"),
        "mid_z": dict(label="Middle score", help="Fast mode: places scoring at least this in the middle stage get "
                      "the full-resolution search.", level="advanced", section="Fast mode"),
        "mid_planes": dict(label="Middle defocus planes", help="Fast mode: defocus values of the middle stage (0: from "
                           "its resolution).", level="advanced", section="Fast mode"),
        "stats_orientations": dict(label="Statistics orientations", help="Fast mode: the mean and spread of each "
                                   "final place's score over this many orientations of the full search (x every "
                                   "defocus value); 0: all.", level="advanced", section="Fast mode"),
        "sieve_z": dict(label="Sieve score", help="Sieve mode: places scoring at least this in the quick pass are "
                        "searched at high resolution.", level="advanced", section="Sieve mode"),
        "max_sites": dict(label="Places per micrograph", help="At most this many places searched at high "
                          "resolution.", level="advanced", section="Fast mode"),
        "site_radius": dict(label="Search radius (px)", help="Sieve mode: pixels searched around each place.",
                            level="advanced", section="Sieve mode"),
        "prescreen_z": dict(label="Pre-screen score", help="Sieve mode: places are first searched with twice the "
                            "angular steps; only those scoring at least this get the full search (0: all do).",
                            level="advanced", section="Sieve mode"),
        "depth_planes": dict(label="Depth planes", help="Fast mode: defocus values the quick passes try, so particles "
                             "far above or below the micrograph's defocus (thick samples) are not missed before their "
                             "defocus is refined. 1: only the micrograph's defocus; 0: enough for the resolution "
                             "(slower).", level="advanced",
                             section="Fast mode"),
        "site_search": dict(label="Search at each place", help="Sieve mode: \"full\" tries every orientation at each "
                            "place; \"local\" tries the coarse grid, then refines around its best orientation "
                            "(much faster).", level="advanced", section="Sieve mode",
                            choices=[["full", "full"], ["local", "local"]]),
        "local_z": dict(label="Refine places scoring", help="Sieve mode, local search: places whose coarse-grid score "
                        "reaches this are refined.", level="advanced", section="Sieve mode"),
        "stage_cuts": dict(label="Stage scores", help="Fast mode: scaled - the place, screen and middle scores below "
                           "are lowered for this search when a particle at its threshold is expected to score less at "
                           "the quick pass's or the middle stage's resolution than the large particle they were set on "
                           "(small or featureless particles, a lower threshold); never raised. fixed: as given. auto "
                           "(default): scaled for particles up to about 100 A across (the diameter given, else the template's "
                           "measured span); for larger ones scaled on micrographs where a particle at the threshold is "
                           "expected to score below three quarters of the reference in the quick pass, fixed on the "
                           "others. size: scaled for particles up to about 100 A across, fixed for larger "
                           "ones on every micrograph (faster, finds fewer featureless particles).",
                           level="advanced", section="Fast mode",
                           choices=[["auto", "auto (scaled for small or featureless particles)"], ["scaled", "scaled to the search"],
                                    ["size", "by size (scaled for small particles)"], ["fixed", "fixed"]]),
        "near_misses": dict(label="Search near misses again", help="Fast mode, micrographs with scaled stage scores: "
                            "places scoring up to 2 below the threshold are searched again with every orientation and "
                            "defocus value at their pixel and its neighbours, and keep that score and pose where it is "
                            "higher; switch it on when small or featureless particles are missed, at a cost that can "
                            "reach many times the search time for symmetric particles at fine resolution.",
                            level="advanced", section="Fast mode"),
        "unwrapped_score": dict(label="Score with the whole CTF spread", help="Fast and sieve modes: a place's best "
                                "trial is scored again, and the mean and spread of its score are measured, with templates "
                                "that keep the signal the CTF spreads beyond the template box, as the exhaustive mode's "
                                "templates do, so every mode's score means the same. Off: the template cut to its box "
                                "(earlier jobs).", level="advanced",
                                section="Fast mode"),
        "sieve_score": dict(label="Sieve mode score", help="Sieve mode: the score of a place. grid: the full "
                            "search's statistic there (the nearest orientations of the search grid at every defocus "
                            "value, against the mean and spread over the grid at that pixel). refined: the refined "
                            "maximum (earlier jobs; gives more false picks than the threshold states when the "
                            "pre-screen is off).", level="advanced", section="Sieve mode",
                            choices=[["grid", "grid (the full search's statistic)"], ["refined", "refined maximum"]]),
        "min_z": dict(label="Lowest score kept", help="Candidates down to this score are stored, so the threshold "
                      "can be lowered later. In fast mode the candidates below the automatic threshold are incomplete "
                      "(weak places are dropped at the screen and middle scores before they are scored in full): to "
                      "pick at a much lower threshold, lower those scores and search again, or use exhaustive mode.",
                      level="advanced", section="Picks"),
        "rules": dict(label="Filters", help="Picks are kept only inside every range besides the z threshold, e.g. "
                      "\"snr >= 6\", \"log_p >= 8\", \"search_mean >= 0\", \"search_sd <= 1.1\", \"ice_a 0..800\", "
                      "\"ctf_fit_res <= 6\". snr: the best correlation over the noise level; log_p: -log10 of the "
                      "combined chance that z and snr come from noise; search_mean / search_sd: the correlation's mean "
                      "and spread over the orientations at the pick; the micrograph's CTF fit and ice. Changed later on "
                      "the job's page like the threshold.", level="advanced", section="Picks"),
        "dark": dict(label="Dark particles", help="Particles darker than the background (cryo-EM).",
                     level="advanced", section="Picks"),
        "membrane": dict(label="Proteins on membranes", help="Trace the vesicle membranes of each micrograph and search "
                         "only where and how a membrane protein can sit. edge: a band at the offset outward from a "
                         "membrane, the template's +z axis along the membrane's outward normal (side views). face: over "
                         "a vesicle, the axis along the viewing direction (top views). both: both. Fewer trials, so a "
                         "lower threshold: weaker particles are found. The map's +z must point from the membrane to "
                         "the protein. Mode is not used.", level="basic", section="Membranes",
                         choices=[["off", "off (the whole micrograph)"], ["edge", "edge (side views)"],
                                  ["face", "face (top views)"], ["both", "both"]]),
        "membrane_offset_a": dict(label="Offset from the membrane (Å)", help="Edge: distance of the template's centre "
                                  "from the middle of the bilayer, outwards.", level="basic", section="Membranes", step=10),
        "membrane_band_a": dict(label="Offset range ± (Å)", help="Edge: positions this far either side of the offset "
                                "are searched.", level="basic", section="Membranes", step=5),
        "membrane_cone_deg": dict(label="Axis tilt allowed (°)", help="Largest angle between the template's axis and "
                                  "the membrane's normal (edge) or the viewing direction (face).", level="advanced",
                                  section="Membranes"),
        "membrane_face_r": dict(label="Face: part of the vesicle", help="Face: positions within this fraction of the "
                                "vesicle's radius from its centre (nearer the rim the membrane is tilted).",
                                level="advanced", section="Membranes"),
        "membrane_bilayer_a": dict(label="Bilayer thickness (Å)", help="Distance between the two head-group lines of "
                                   "the bilayer (35-40 Å for lipid membranes).", level="advanced", section="Membranes"),
        "omit_sphere": dict(label="Bias check: region left out", help="x, y, z, radius in Å from the map centre: "
                            "the template is empty there; the picks are reconstructed and the region compared with "
                            "the full map (density that comes back is in the data, not the template).",
                            level="advanced", section="Bias check"),
        "figures": dict(label="Micrograph figures", help="Which micrographs get a figure of their picks.",
                        level="advanced", section="Other",
                        choices=[["sample", "a sample"], ["all", "all"], ["none", "none"]]),
        "curate": dict(label="Only curated micrographs", help="A Curate micrographs job: only the micrographs it "
                       "accepts are searched (and extracted). 0: all micrographs.", level="advanced", section="Picking",
                       job_types=SET_JOBS),
        "save_zmaps": dict(label="Save score maps", help="Write every micrograph's map of scores (z per pixel; fast "
                           "mode: the quick pass's) into the job's data folder, e.g. to compare with another "
                           "program's maps.", level="advanced", section="Other"),
        "gpus": dict(label="GPUs", help="One free GPU by default; several (two, all free ones, or numbers such as "
                     "0,2): the micrographs are shared among them. On a cluster: every GPU the cluster gives the job "
                     "(its GPUs per job).", level="advanced", section="Other", free=True,
                     choices=[["auto", "One free GPU"], ["any:2", "Two free GPUs"], ["all", "All free GPUs"]]),
    })


def load_template(project: Project, s: TemplateMatchSettings) -> tuple[np.ndarray, float, str]:
    """The template map (before masking), its pixel size and path."""
    import mrcfile
    if s.template_file:
        p = project.abs(s.template_file)
        from .maputil import read_mrc
        v, ap = read_mrc(p)                 # (z, y, x) whatever the file's axis order
        if not (np.isfinite(ap) and ap > 0):
            raise ValueError(f"the template map {os.path.basename(p)} has no pixel size in its header ({ap:g} A/px): "
                             "set it and run again")
        return v, ap, p
    t_id = int(s.template) if str(s.template).isdigit() else s.template
    if not t_id or str(t_id) in ("0", "none"):
        raise ValueError("TemplateMatch needs a template: a job (template) or a map file (template_file)")
    from .jobs import _reference_map
    return _reference_map(project.job(t_id), int(s.template_class or 0))


def measure_diameter(vol: np.ndarray, apix: float, res_a: float) -> float:
    """Longest dimension of the map's solvent mask (A): twice its largest distance from the box centre."""
    from .masking import auto_mask
    v = torch.as_tensor(vol, dtype=torch.float32)
    m = auto_mask(v, apix, res_a=max(res_a, 4.0))
    n = v.shape[0]
    g = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    zz, yy, xx = torch.meshgrid(g, g, g, indexing="ij")
    r = torch.sqrt(xx * xx + yy * yy + zz * zz)[m > 0.5]
    return float(2 * r.max()) if len(r) else 0.4 * n * apix


def templatematch_job(project: Project, micrographs, template, s: TemplateMatchSettings, label: str = "") -> Job:
    """The diameter is measured from the template now when not set, so an Extract job made before this job runs has
    its box (Extract reads the picks job's diameter_a and micrographs, as for a Pick job)."""
    mj = project.job(micrographs)
    tj = project.job(int(template) if str(template).isdigit() else template) if template not in (None, "", 0, "0", "none") else None
    if tj is not None:
        s = replace(s, template=tj.id)
    elif s.template and str(s.template) not in ("0", "none"):
        tj = project.job(int(s.template) if str(s.template).isdigit() else s.template)
    if not s.template and not s.template_file:
        raise ValueError("TemplateMatch needs a template: a job or template_file")
    if s.threshold_by not in ("z", "fdr"):
        raise ValueError(f"threshold_by is z or fdr, not {s.threshold_by!r}")
    if s.threshold_by == "fdr" and not s.decoy_share > 0:
        raise ValueError("threshold_by fdr needs decoys: decoy_share > 0 (e.g. 0.25: a phase-randomised copy of every "
                         "fourth micrograph searched too, about a quarter more search time)")
    if not 0 < s.fdr < 1 or not 0 <= s.decoy_share <= 1:
        raise ValueError(f"fdr is a rate between 0 and 1 (0.05: 5 %) and decoy_share a share between 0 and 1, not "
                         f"{s.fdr!r} / {s.decoy_share!r}")
    measured = False
    if not s.diameter_a > 0:
        try:
            vol, ap, _ = load_template(project, s)
            s = replace(s, diameter_a=round(measure_diameter(vol, ap, s.res_a), 1))
            measured = True                          # (stage_cuts auto measures the template itself: job_stage_cuts)
        except Exception:                            # noqa: BLE001 - measured when the job runs
            pass
    cur = int(s.curate) if str(s.curate).isdigit() else 0
    ins = [mj] + ([tj] if tj is not None else []) + ([project.job(cur)] if cur > 0 else [])
    lab = label or (f"{s.mode}_{s.res_a:g}A_{s.sym}" + (f"_from{tj.id:03d}" if tj is not None else "")
                    + ("_omit" if s.omit_sphere else ""))
    return project.new_job("TemplateMatch", dict(params_of(s), micrographs=mj.id,
                                                 **({"diameter_measured": s.diameter_a} if measured else {})), ins, lab)


def _devices(gpus: str) -> list:
    """The GPUs to search on: a list ("0,2"), or "auto" - one GPU on this machine (the queue placed the job on it),
    every GPU the scheduler gave the job on a cluster node (cluster.run_node sets CELERIS_CATALOG): a lane job asking
    for 4 GPUs shares its micrographs among 4."""
    if not gpu.is_gpu(gpu.default()):
        return [gpu.default()]
    # gpu.job_devices: "auto" one GPU (a cluster node: every GPU it sees), "all" / "any:n" the queue's GPUs, a list
    # those; a process holding GPUs keeps to them (gpu.held: its own cluster branch gave GPUs 0, 1, 2 while 2 was held)
    return [torch.device(d) for d in gpu.job_devices(gpus or "auto")]


def _figure_movies(n: int, how: str) -> set:
    if how == "none":
        return set()
    if how == "all":
        return set(range(n))
    return {i for i in range(n) if i + 1 in (1, 2, 5, 10, 20, 50) or (i + 1) % 100 == 0}


PICK_KEYS = ("xy_a", "z", "cc", "mean", "std", "local_std", "rot", "tilt", "psi", "dz")   # per-pick values of a result


def one_per_uid(uid: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Boolean keep: of picks sharing a uid (positions within the same 0.1 Å rounding), the one with the highest z."""
    uid = np.asarray(uid, np.int64)
    o = np.argsort(-np.asarray(z, np.float64), kind="stable")
    _, first = np.unique(uid[o], return_index=True)
    keep = np.zeros(len(uid), bool)
    keep[o[first]] = True
    return keep


def _auto_threshold(job, r: dict) -> float:
    """This micrograph's automatic threshold (the z at which false_positives noise peaks are expected among its pixels
    x trials): r["auto_threshold"] (the run loop), else from r's n_pixels / n_trials, else the search's own threshold
    when the job has no fixed z (with one: none known, NaN)."""
    a = r.get("auto_threshold")
    if a is not None and np.isfinite(float(a)):
        return float(a)
    if r.get("n_pixels") and r.get("n_trials"):
        return threshold_for(float(r["n_pixels"]), float(r["n_trials"]), float(job.params.get("false_positives") or 1.0))
    th = job.params.get("threshold")                 # (the search's threshold is the automatic one only while the job
    if th is not None and float(th) != 0:            # has no fixed z: a fixed z stored as automatic came back as it)
        return float("nan")
    return float(r["threshold"])


DECOY_COLUMNS = ("score", "cc", "local_mean", "local_std", "inside", "rot", "tilt", "psi", "defocus_offset",
                 "defocus_u", "defocus_v") + STAT_COLUMNS + MIC_COLUMNS
                                                    # a decoy's values (the "decoys" table; x_a / y_a, auto_th besides):
                                                    # every value of a pick, so any rule reads both alike (tmfdr)


def decoy_columns(r: dict, mic: dict | None, auto: float, ctf=None) -> dict:
    """The decoy table's rows of one phase-randomised search (Search.run's result r; mic: its source micrograph's
    MIC_COLUMNS values; ctf: its (defocus_u, defocus_v, angle)): the values a pick of the same search carries
    (write_micrograph's columns, pose included)."""
    xy = np.asarray(r["xy_a"], np.float32).reshape(-1, 2)
    n = len(xy)
    sd = r["std"] if "std" in r else np.ones(n)
    st = match_statistics(r["cc"], r["mean"], sd, r.get("n_trials") or 1.0)
    mic = mic or {}
    du, dv = (float(ctf[0]), float(ctf[1])) if ctf is not None else (np.nan, np.nan)
    dz = np.asarray(r["dz"], np.float64)
    z0 = np.zeros(n)
    cols = dict(x_a=xy[:, 0], y_a=xy[:, 1], score=r["z"], cc=r["cc"], local_mean=r["mean"], local_std=r["local_std"],
                inside=np.ones(n), rot=r.get("rot", z0), tilt=r.get("tilt", z0), psi=r.get("psi", z0),
                defocus_offset=dz, defocus_u=du + dz, defocus_v=dv + dz, **st,
                **{c: np.full(n, np.nan if mic.get(c) is None else float(mic[c]), np.float32) for c in MIC_COLUMNS})
    cols = {k: np.asarray(v, np.float32) for k, v in cols.items()}
    cols["auto_th"] = np.full(n, auto, np.float64)     # (float64: the value keep_for compared with, as it was)
    return cols


def write_micrograph(project: Project, job, m: int, r: dict, log=None, *, record_before_done: bool = False) -> np.ndarray:
    """One micrograph's search result into the job's picks table (Extract reads it) and particles table (poses by
    uid). Returns keep. The uids are hashed from the float32 positions the picks table holds, which is what every
    reader of the picks hashes (an Extract): from the float64 search positions they differed wherever px x apix sits
    on a 0.05 Å rounding edge - 38 % of the picks at 1.35 Å/px, 10 % at 0.83 - and those particles had no pose.
    Picks whose positions round to the same 0.1 Å (one uid; final_picks keeps two picks at
    one pixel at other depths when ghost_any_xy_a is 0, settings before version 5) keep only the best: a uid names one
    particle in every job, and the second got the first's pose and defocus wherever poses are matched by uid;
    r's per-pick arrays are cut to the picks written (r["ghosts_uid"]: how many went). The write holds the job's
    threshold lock (pickthreshold.lock, as a Pick job's micrograph writes: a re-flag rewriting the tables at the same
    time saved an index without this micrograph's shard). The keep is pickthreshold.keep_for under the job's parameters
    now (rule_values: the rules' columns, P(ice)) - the keep a re-flag makes, whatever changed since the search began
    (r["threshold_rev"], the job's threshold_rev then; 0 when not given) - and a change not applied yet
    re-flags the micrographs written before (pickthreshold.reflag; r["reflagged"] True - an error there is logged, the
    end of the run's catch_up tries again; r["threshold"] becomes the threshold applied). The automatic threshold is
    stored per candidate (auto_th). r["decoy"] (the search of the micrograph's phase-randomised copy, tmfdr) goes to
    the job's decoys table first, and with r["decoys_on"] (the job searches decoys) the micrograph's searched pixels
    (and its decoy search's) to the "searched" table. A job with threshold_by "fdr" keeps the micrograph by z while it
    runs: the cut is applied at the end of the run (tmfdr.finish), never under a reader of the picks."""
    mv = project.movie(m)
    xy = np.asarray(r["xy_a"], np.float32).reshape(-1, 2)
    uid = particle_uids(mv["fingerprint"], xy)
    one = one_per_uid(uid, r["z"])
    r["ghosts_uid"] = int((~one).sum())
    if not one.all():
        n_all = len(one)
        r.update({k: np.asarray(r[k])[one] for k in PICK_KEYS if k in r and len(np.asarray(r[k])) == n_all})
        xy, uid = xy[one], uid[one]
    du, dv, an = r["ctf"]
    # (each z as the table stores it - float32 - against the threshold at float64, as keep_for re-flags them: a
    # float32 array against a Python float compares at float32 and the run kept a z of 10.0 at 10.0000001)
    keep = np.asarray(r["z"], np.float32).astype(np.float64) >= float(r["threshold"])
    n = len(keep)
    sd = r["std"] if "std" in r else (np.asarray(r["cc"], np.float64) - np.asarray(r["mean"], np.float64)) / \
        np.where(np.abs(np.asarray(r["z"], np.float64)) > 1e-6, np.asarray(r["z"], np.float64), np.nan)
    st = match_statistics(r["cc"], r["mean"], sd, r.get("n_trials") or 1.0)
    mic = r.get("mic") or {}
    cols = dict(xy_a=xy, score=r["z"], local_std=r["local_std"], local_mean=r["mean"],
                inside=np.ones(n, np.float32), cc=r["cc"], rot=r["rot"], tilt=r["tilt"], psi=r["psi"],
                defocus_offset=r["dz"], defocus_u=du + r["dz"], defocus_v=dv + r["dz"], **st,
                **{c: np.full(n, np.nan if mic.get(c) is None else float(mic[c]), np.float32) for c in MIC_COLUMNS})
    rules = r.get("rules")
    if rules:                                          # the job's rules on these values (pickthreshold.rules_mask)
        from .pickthreshold import rules_mask
        keep = keep & rules_mask(rules, cols)
    auto = _auto_threshold(job, r)
    cols["auto_th"] = np.full(n, auto, np.float64)
    th = float(r["threshold"])
    from .pickthreshold import _rev, _tm_fdr, keep_for, lock, pending, reflag, rule_values
    from . import tmfdr
    dec = r.pop("decoy", None)
    dcols = None
    srow = None
    if r.get("decoys_on"):                             # (the searched areas: tmfdr's pi)
        nan = float("nan")
        srow = dict(n_pixels=np.array([float(r.get("n_pixels") or nan)], np.float64),
                    decoy_n_pixels=np.array([float(dec.get("n_pixels") or nan) if dec is not None else nan], np.float64),
                    decoys=np.array([len(dec["z"]) if dec is not None else 0], np.int64))
    if dec is not None:                                # the phase-randomised copy's candidates (one per uid, as here)
        dcols = decoy_columns(dec, mic, _auto_threshold(job, dec), r["ctf"])
        if len(dcols["x_a"]):
            d_one = one_per_uid(particle_uids(mv["fingerprint"], np.stack([dcols["x_a"], dcols["y_a"]], 1)),
                                dcols["score"])
            dcols = {k: v[d_one] for k, v in dcols.items()}
    r["reflagged"] = False
    with lock(job):
        cur = project.job(job.id)
        if dcols is not None and len(dcols["x_a"]):    # (before the picks: the catalog row marks the micrograph done)
            project.table(job, "decoys").append(m, dcols)
        if srow is not None:
            project.table(job, "searched").append(m, srow)
        # the keep as reflag makes it, always (rule_values: the rules' columns, P(ice); keep_for at the job's
        # parameters now) - made only when the rev had moved since the search began, a resumed job's new
        # micrographs skipped a P(ice) limit applied before (kept, then re-flagged out)
        z = dict({k: v for k, v in cols.items() if k != "xy_a"},
                 movie=np.full(n, int(m), np.int64), x_a=xy[:, 0], y_a=xy[:, 1])
        z = rule_values(project, cur, z, cur.params)
        if "region" in z:                          # (stored, as reflag stores it)
            cols["region"] = np.asarray(z["region"], np.float32)
        pp = cur.params                            # (threshold_by fdr: by z while it runs, tmfdr.finish)
        if _tm_fdr(pp):
            pp = dict(pp, threshold_by="z")
        # (each value as the table stores it - project.stored_picks: float32, auto_th float64 - so a re-flag at the
        # same threshold keeps the same: a float64 z of 10.2 was kept at 10.2, stored as 10.19999981 and left out)
        keep, th = keep_for(cur, pp, {k: (np.asarray(v, np.float32) if k != "auto_th" and np.asarray(v).dtype.kind == "f"
                                          else v) for k, v in z.items() if k not in ("movie", "x_a", "y_a")}, auto)
        r["threshold"] = th                        # (the record, live page and log line say what was applied)
        # Resume skips completed micrographs. Save poses and any sieve result before publishing the picks row.
        record = mic_record(mv["stem"], r, keep, r["seconds"]["total"]) if record_before_done else None

        def save_result():
            project.table(job, "particles").append(m, dict(
                uid=uid, x_a=xy[:, 0], y_a=xy[:, 1],
                rot=r["rot"].astype(np.float32), tilt=r["tilt"].astype(np.float32), psi=r["psi"].astype(np.float32),
                shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32), fit=r["z"].astype(np.float32),
                keep=keep, defocus_u=(du + r["dz"]).astype(np.float32), defocus_v=(dv + r["dz"]).astype(np.float32),
                defocus_angle=np.full(n, an, np.float32), snr=st["snr"], log_p=st["log_p"]))
            if record is not None:
                _save_mic_result(_mic_result_path(job, m), record)

        project.add_picks(job, m, cols, keep, th, before_done=save_result)
        if record is not None:
            try:
                _append_mic_record(job, record)
            except OSError:
                pass
        if pending(cur):                               # not applied to the micrographs written before: now
            try:
                reflag(project, cur, log)
                r["reflagged"] = True
                got = np.asarray(project.picks(cur, m)["keep"], bool)
                keep = got if len(got) == n else keep
            except Exception as e:                     # noqa: BLE001 - never ends a search of hours (catch_up at the end)
                (log or print)(f"[tm] the threshold changed on the page could not be applied to the micrographs so far "
                               f"now ({type(e).__name__}: {e}); applied at the end of the run")
    return keep


def _median_or_none(v, nd: int = 3):
    """The median of a catalog column of thresholds, None when none is set (a threshold_by fdr micrograph written
    while no cut held stores NaN, which the catalog reads back as NULL)."""
    a = np.array([np.nan if x is None else float(x) for x in v], np.float64)
    a = a[np.isfinite(a)]
    return round(float(np.median(a)), nd) if len(a) else None


def close_tables(project: Project, job):
    """The job's picks and particles tables merged into shards at its end, under its threshold lock (a re-flag
    by the dashboard at the same time saved an index without the merged shards)."""
    from .pickthreshold import lock
    with lock(job):
        project.table(job, "picks").close()
        project.table(job, "particles").close()
        for name in ("decoys", "searched"):
            if os.path.isdir(os.path.join(job.path, name)):
                project.table(job, name).close()


def job_stage_cuts(project: Project, job, s: TemplateMatchSettings, vol: np.ndarray, vapix: float, log=print) -> str:
    """The stage-cut rule of a fast-mode job ("scaled" / "fixed" / "expect": per micrograph by stage_expect), decided
    once: on its first run from stage_cuts (auto: the template's span) and stored in its parameters (stage_cuts_rule)
    with what it was decided from; a resumed or finalized run uses the stored rule, so a job never changes rule between
    micrographs (with "expect" each micrograph's own expectation decides, the same way every time). A stored rule
    made from another template, resolution or setting (the job's settings changed before it ran again) is decided
    again."""
    m = job.params.get("diameter_measured")          # (a diameter Celeris measured is not the user's: the span decides)
    mine = m is not None and abs(float(m) - s.diameter_a) < 1e-6
    given = float(s.diameter_a) if s.diameter_a > 0 and not mine else 0.0
    basis = [str(s.stage_cuts), str(s.template), str(s.template_class), str(s.template_file), float(s.res_a), given]
    st = job.params.get("stage_cuts_rule")
    if isinstance(st, dict) and st.get("rule") in ("scaled", "fixed", "expect") and st.get("from") == basis:
        return st["rule"]
    span = (given or template_span(vol, vapix, s.res_a)) if s.stage_cuts in SIZED_CUTS else None
    rule = stage_cuts_rule(s.stage_cuts, span)
    if s.stage_cuts in SIZED_CUTS:
        what = "the particle diameter given is" if given else "the template spans"
        shown = rule if rule != "expect" else ("scaled on micrographs where a particle at the threshold is expected "
                                               "to score low in the quick pass, fixed on the others")
        log(f"[tm] stage cuts: {shown} ({s.stage_cuts}: {what} "
            + (f"{span:.1f} A, {'at most' if rule == 'scaled' else 'more than'} about {SCALED_MAX_DIAMETER_A:g} A)"
               if span else "unknown because the template's mask is empty)"))
    project.update_params(job, stage_cuts_rule=dict(rule=rule, span_a=span, **{"from": basis}))
    return rule


def _search_batches(project, job, mic_job, log, movie_ids, outcome):
    """Yield the new micrographs of each pass. Keep the search plans across passes and finish FDR only once."""
    from . import pipeline as pl
    from .cluster import lane_of
    from .deeppick import LiveGate, _follow_batches, _live_batches
    gate = LiveGate(project, job, log, "[tm]")
    if movie_ids is None and job.params.get("live"):
        batches = _live_batches(project, job, mic_job, lambda: None, log, "[tm]", gate.now)
    elif movie_ids is None and lane_of(job) is None and (up := pl.followed(project, [job])) is not None:
        batches = _follow_batches(project, job, up, log, "[tm]")
    else:
        wanted = None if movie_ids is None else set(movie_ids)
        yield [int(m) for m in project.micrographs(mic_job)["movie_id"]
               if (wanted is None or int(m) in wanted) and gate.accepted(int(m))]
        return
    outcome["stream"] = True
    count = None
    while True:
        try:
            ids, _ = batches.send(count)
        except StopIteration as end:
            outcome["status"], error = end.value
            if error:
                outcome["error"] = error
            return
        done = pl._done_ids(project, job)
        new = [m for m in ids if m not in done and gate.accepted(m)]
        count = len(new)
        if new:
            yield new


@logged
def run_templatematch(project: Project, job, log=print, movie_ids=None) -> dict:
    """Search every micrograph of the MotionCtf job: candidates (z >= min_z) into the picks table (kept: z >= the
    threshold), their poses and defocus into the particles table (by uid, for Refine3D), figures, summary."""
    from .pipeline import _load_mic, optics_of
    job = project.job(job)
    s = settings_of(job, TemplateMatchSettings)
    mic_job = project.job(job.params["micrographs"])
    optics = optics_of(project, mic_job)
    vol, vapix, vpath = load_template(project, s)
    diam = s.diameter_a if s.diameter_a > 0 else measure_diameter(vol, vapix, s.res_a)
    if not s.diameter_a > 0:
        project.update_params(job, diameter_a=round(diam, 1), diameter_measured=round(diam, 1))
    if s.mode == "fast":
        s = replace(s, stage_cuts=job_stage_cuts(project, job, s, vol, vapix, log))
    from . import pipeline as pl
    outcome = {"status": "finished"}
    batches = _search_batches(project, job, mic_job, log, movie_ids, outcome)
    first = next(batches, [])
    previous = pl._ids_of(project, job)
    movies = previous + first if outcome.get("stream") else first

    def partial():
        # A cooperative yield can happen before any micrograph or between batches. Keep the catalog
        # counts and defer the whole-job FDR cut until the session actually ends.
        tab = project.pick_table(job)
        summ = dict(project.summary_of(job), micrographs=len(tab),
                    candidates=int(tab["n_candidates"].sum()) if len(tab) else 0,
                    picks=int(tab["n_kept"].sum()) if len(tab) else 0)
        if "error" in outcome:
            summ["error"] = outcome["error"]
        project.set_status(job, outcome["status"], summ)
        return summ

    if not movies or outcome["status"] != "finished":
        return partial()
    row0 = project.micrographs(mic_job).iloc[0]
    devs = _devices(s.gpus)
    t0 = time.time()
    from .engine import cap_memory
    for d in devs:                                    # a hard limit: past it an out-of-memory error, never a spill
        cap_memory(d)                                 # into system RAM
    searches = [Search(vol, vapix, s, (int(row0["ny"]), int(row0["nx"])), float(row0["apix"]), optics, diam, d)
                for d in devs]
    S0 = searches[0]
    log(f"[tm] template {os.path.basename(vpath)} ({vol.shape[0]} px at {vapix:.3f} A) -> box {S0.b} at "
        f"{S0.wa:.3f} A/px, {s.res_a:g} A, {s.sym}; {len(S0.A):,} orientations x {len(S0.dz)} defocus planes = "
        f"{S0.n_trials:,} trials; mode {s.mode}"
        + (f" (sieve: {len(S0.A1):,} orientations, {S0.sieve_step:.2g} deg, at {s.sieve_res_a:g} A, box {S0.b1}, "
           f"{len(S0.dz1)} plane(s); middle stage {s.mid_res_a:g} A, box {S0.bB}, {len(S0.dzB)} planes; statistics "
           f"from {len(S0.A_stats):,} orientations x {len(S0.dz)} planes)" if s.mode == "fast" else "")
        + (f" (sieve: {len(S0.A1):,} orientations, {S0.sieve_step:.2g} deg, at {s.sieve_res_a:g} A, box {S0.b1}; "
           f"depth planes {len(S0.dz1)} / {len(S0.dz2)})" if s.mode == "sieve" else "")
        + f"; {len(devs)} GPU(s); diameter {diam:.0f} A; working memory {S0.work / 1e9:.1f} GB per GPU")
    if s.membrane != "off":
        ms = S0.membrane_sets()
        log(f"[tm] membrane {s.membrane} (mode not used): edge {s.membrane_offset_a:g} +- {s.membrane_band_a:g} A from the "
            f"membrane, axis within {s.membrane_cone_deg:g} deg of its normal ({ms['edge_trials']:,.0f} orientations); "
            f"face within {s.membrane_face_r:g} R ({len(ms['face']):,}); mean / sd from {len(ms['stats']):,}")
    map_notes: list = []                              # the starting map of a Refine3D on the poses
    write_mrc(job.out("map.mrc"), _masked_input(vol, vapix, s, diam, log=log, notes=map_notes), vapix)
    write_mrc(job.out("template.mrc"), S0.map, S0.wa)                   # the search template (masked, low-passed)
    done_before = set(previous)
    todo = [m for m in first if m not in done_before]
    # A retry may fall back to the uncompressed sieve. Save its record too, so it replaces the earlier basis.
    basis_stems = {stem for stem, rec in mic_records(job).items() if any(k in rec for k in BASIS_KEYS)} if todo else set()
    micv = mic_values(project, mic_job)               # each pick's micrograph numbers (CTF fit, ice)
    from .particlesets import parse_rules, rule_text
    rules = parse_rules(s.rules)
    from .pickthreshold import _rev
    rev0 = _rev(job.params)                           # the threshold_rev the searches run with (s, rules)
    if rules:
        log("[tm] picks kept only inside " + ", ".join(rule_text(x) for x in rules))
    fig_ids = {movies[i] for i in _figure_movies(len(movies), s.figures)}
    from . import tmfdr
    decoy_ids = tmfdr.decoy_movies(movies, s.decoy_share)    # their phase-randomised copies are searched too (tmfdr)
    if s.threshold_by == "fdr" and not decoy_ids:
        raise ValueError("threshold_by fdr needs decoys: decoy_share > 0 (e.g. 0.25: a phase-randomised copy of every "
                         "fourth micrograph searched too)")
    if decoy_ids:
        log(f"[tm] decoys: the phase-randomised copies of {len(decoy_ids)} of {len(movies)} micrographs are searched too "
            f"(decoy_share {s.decoy_share:g}); picks kept by "
            + (f"snr at a false-discovery rate of {s.fdr:g} against them" if s.threshold_by == "fdr" else
               "z (threshold_by z): the decoys give the false-discovery rate of the picks"))
    q: queue.Queue = queue.Queue()
    for m in todo:
        q.put(m)
    res: queue.Queue = queue.Queue()
    halt = threading.Event()                          # the job is ending early (an error, a signal): the workers stop at
                                                      # the next micrograph, an exhaustive search at its next chunk

    # the next micrographs are read from disk while the GPUs search (pipeline.read_ahead; _load_mic takes them): one
    # per GPU ahead, so a search never waits for its file - the same bytes, read earlier
    from concurrent.futures import ThreadPoolExecutor
    from .pipeline import drop_ahead, read_ahead
    rpool = ThreadPoolExecutor(max_workers=max(1, len(devs)), thread_name_prefix="tm-read")
    read_asked: set = set()                           # (only these are dropped at the end: another job's reads stay)

    def read_next():
        from . import micstore
        with q.mutex:
            nxt = list(q.queue)[:max(1, len(devs))]
        for k in nxt:
            try:                                      # (a compact copy is read by _load_mic itself: not the MRC)
                if not micstore.usable(project.abs(project.micrograph(mic_job, k)["path"])):
                    read_asked.add(k)
                    read_ahead(rpool, project, mic_job, k)
            except Exception:                        # noqa: BLE001 - its error is the search's (said there)
                pass

    def worker(S: Search):
        try:
            gpu.set_device(S.dev)                    # this thread's current device (events, plans, new tensors)
            while not halt.is_set():
                try:
                    m = q.get_nowait()
                except queue.Empty:
                    return
                read_next()
                img, apix, ctf = _load_mic(project, mic_job, m)
                stem = project.movie(m)["stem"]
                inflight[stem] = dict(stem=stem, gpu=str(S.dev), fraction=0.0, started=time.time())

                def prog(f, stem=stem):
                    if halt.is_set():
                        raise _Halted()
                    inflight[stem]["fraction"] = round(float(f), 4)
                mm = None
                if s.membrane != "off":              # traced here, kept in data/NNN/Membranes/<stem>.npz (as Pick's)
                    from .pipeline import _membranes
                    mm = _membranes(project, job, s, mic_job, m, img.to(S.dev), apix, ctf, None)
                ph_ = float(getattr(ctf, "phase_shift", 0.0) or 0.0)    # (a phase plate's: fitted or imported)
                r = S.run(img, apix, float(ctf.defocus_u), float(ctf.defocus_v), float(ctf.angle),
                          log=(lambda msg, stem=stem, d=S.dev: log(f"[tm] {stem} (GPU {d}): {msg}"))
                          if s.mode == "exhaustive" else None, progress=prog, membranes=mm, phase_deg=ph_)
                if m in decoy_ids:                   # the same search of its phase-randomised copy over the same
                    td = time.time()                 # area (its valid bounds): decoys (tmfdr)
                    from .picking import valid_bounds
                    im_ = img.to(S.dev)
                    bd = valid_bounds(im_)
                    rd = S.run(tmfdr.null_image(im_, int(m), bd), apix, float(ctf.defocus_u),
                               float(ctf.defocus_v), float(ctf.angle), progress=prog, membranes=mm, bounds=bd,
                               phase_deg=ph_)
                    del im_
                    # (the poses too: a rule on rot / tilt / psi read every decoy at 0 - decoy_columns' fill)
                    r["decoy"] = {k: rd[k] for k in ("xy_a", "z", "cc", "mean", "std", "local_std", "rot", "tilt",
                                                     "psi", "dz", "n_trials", "n_pixels", "threshold",
                                                     "auto_threshold") if k in rd}
                    sec_ = r.setdefault("seconds", {})
                    sec_["decoy"] = time.time() - td
                    sec_["total"] = sec_.get("total", 0.0) + sec_["decoy"]
                    del rd
                inflight.pop(stem, None)
                r["ctf"] = (float(ctf.defocus_u), float(ctf.defocus_v), float(ctf.angle))
                if m in fig_ids:                     # the Pick job's display: binned, phase-flipped
                    from .picking import prepare
                    im, wa_ = prepare(img.to(S.dev), apix, diam, ctf, optics, s.dark)
                    r["image"], r["image_apix"] = im.cpu().numpy(), wa_
                res.put((m, r))
        except BaseException as e:                   # noqa: BLE001 - raised by the main thread
            res.put((None, e))
    inflight: dict = {}                               # stem -> the micrograph a GPU is searching now, how far
    from .multigpu import warm_up
    warm_up(devs)                                     # torch's lazy linalg loader is not thread-safe: 2 GPUs failed
    from . import bgthreads

    def start_workers():
        return [bgthreads.start(worker, args=(S,), name=f"tm-search-{k}", stop=halt.set)
                for k, S in enumerate(searches)]

    threads = start_workers()
    live = None
    try:
        hist = np.zeros(len(Z_BINS) - 1)
        allz, allkeep, alldz, allrot, alltilt, secs, written = [], [], [], [], [], [], []
        done = 0
        rng_dz = max(float(s.defocus_range_a), 200.0) * 1.05
        dz_bins = np.linspace(-rng_dz, rng_dz, 43)
        live = _LiveFile(os.path.join(job.path, "live.json"))
        lz_k, lz_b, ldz = np.zeros(len(LZ_BINS) - 1, int), np.zeros(len(LZ_BINS) - 1, int), np.zeros(len(dz_bins) - 1, int)
        n_prev = len(movies) - len(todo)                  # done in an earlier run of the job
        picks_so_far, spreads, tilts, t_first = 0, [], [], None
        last_live = dict(kind="tm", job=job.name, started=t0, done=n_prev, total=len(movies), done_this_run=0,
                         todo=len(todo), picks=0, mode=s.mode, gpus=len(devs), depth_sign=DEPTH_SIGN)
        from .progress import Steps                      # the rail's "12 of 40 micrographs searched" (progress.json)
        steps = Steps(len(todo), "micrographs searched") if todo else None
        while True:
            if done == len(todo):
                for t in threads:
                    t.join()
                more = next(batches, None)
                if more is None:
                    break
                movies.extend(more)
                todo.extend(more)
                micv = mic_values(project, mic_job)
                fig_ids = {movies[i] for i in _figure_movies(len(movies), s.figures)}
                decoy_ids.update(tmfdr.decoy_movies(movies, s.decoy_share))
                steps = Steps(len(todo), "micrographs searched")
                for m in more:
                    q.put(m)
                threads = start_workers()
            try:
                m, r = res.get(timeout=20.0)
            except queue.Empty:                           # micrographs being searched (exhaustive: hours each): how far
                fl = [dict(v) for v in list(inflight.values())]
                now = time.time()
                frac = sum(v["fraction"] for v in fl)
                rate = [v["fraction"] / (now - v["started"]) for v in fl if v["fraction"] > 0 and now > v["started"]]
                d = dict(last_live, updated=now, in_flight=fl, done_frac=round(n_prev + done + frac, 3))
                if rate:                                  # micrographs per second over all GPUs
                    per_s = sum(rate)
                    d["eta_s"] = round((len(todo) - done - frac) / per_s, 1)
                    d["seconds_per_micrograph"] = round(len(fl) / per_s, 1)
                live.put(d)
                continue
            if m is None:
                live.close()
                raise r
            done += 1
            if steps is not None:
                steps(done)
            mv = project.movie(m)
            r["mic"], r["rules"], r["threshold_rev"] = micv.get(int(m)), rules, rev0
            r["auto_threshold"] = float(r["threshold"]) if not s.threshold else (
                threshold_for(float(r["n_pixels"]), float(r["n_trials"]), s.false_positives)
                if r.get("n_pixels") and r.get("n_trials") else float("nan"))
            if r.get("decoy") is not None:           # (the decoys' automatic threshold by the same rule: a z job's
                rd_ = r["decoy"]                      # FDR counts the decoys its own threshold keeps)
                rd_["auto_threshold"] = float(rd_.get("threshold", r["threshold"])) if not s.threshold else (
                    threshold_for(float(rd_["n_pixels"]), float(rd_["n_trials"]), s.false_positives)
                    if rd_.get("n_pixels") and rd_.get("n_trials") else r["auto_threshold"])
            n_dec = len(r["decoy"]["z"]) if r.get("decoy") is not None else None
            r["decoys_on"] = bool(decoy_ids)
            record_before_done = (mv["stem"] in basis_stems or any(r.get(k) is not None for k in BASIS_KEYS)
                                  or os.path.isfile(_mic_result_path(job, m)))
            keep = write_micrograph(project, job, m, r, log=log, record_before_done=record_before_done)
            n = len(keep)
            if r.get("hist") is not None:
                hist += r["hist"]
            allz.append(r["z"])
            allkeep.append(keep)
            alldz.append(r["dz"])
            allrot.append(r["rot"])
            alltilt.append(r["tilt"])
            written.append(int(m))
            if r.get("reflagged"):                    # a threshold changed on the page: the micrographs so far kept
                for i_, m_ in enumerate(written[:-1]):    # again - this run's numbers and the live page follow
                    got_ = np.asarray(project.picks(job, m_)["keep"], bool)
                    if len(got_) == len(allkeep[i_]):
                        allkeep[i_] = got_
                picks_so_far = sum(int(k_.sum()) for k_ in allkeep[:-1])
                lz_k[:], lz_b[:], ldz[:] = 0, 0, 0
                for z_, k_, d_ in zip(allz[:-1], allkeep[:-1], alldz[:-1]):
                    zc_ = np.clip(z_, LZ_BINS[0], LZ_BINS[-1] - 1e-6)
                    lz_k += np.histogram(zc_[k_], LZ_BINS)[0]
                    lz_b += np.histogram(zc_[~k_], LZ_BINS)[0]
                    ldz += np.histogram(np.clip(d_[k_], dz_bins[0], dz_bins[-1] - 1e-6), dz_bins)[0]
            secs.append(r["seconds"]["total"])
            if r.get("zmap") is not None:
                try:
                    write_mrc(os.path.join(job.data_path, "zmaps", mv["stem"] + ".mrc"), r.pop("zmap"), r["zmap_apix"],
                              dtype="float16")
                except OSError as e:
                    log(f"[tm] z-map of {mv['stem']} not written: {e}")
            if "image" in r:
                try:
                    micrograph_figure(job.figure(mv), r, diam, mv["stem"], keep)   # (as written: rules, P(ice))
                except Exception as e:                   # noqa: BLE001 - a figure never stops the job
                    log(f"[tm] figure for {mv['stem']} failed: {e}")
            rec = mic_record(mv["stem"], r, keep, r["seconds"]["total"])
            if not record_before_done:
                try:
                    _append_mic_record(job, rec)
                except OSError:
                    pass
            picks_so_far += rec["picks"]
            from . import progress                      # the run strip: picks so far
            progress.note(picks=int(picks_so_far), units=int(done),
                          text=f"picks so far: {int(picks_so_far):,} in {done} micrograph" + ("s" if done != 1 else ""))
            if rec["depth_spread_a"] is not None:
                spreads.append(rec["depth_spread_a"])
                tilts.append(rec["ice_tilt_deg"])
            zz = np.clip(r["z"], LZ_BINS[0], LZ_BINS[-1] - 1e-6)
            lz_k += np.histogram(zz[keep], LZ_BINS)[0]
            lz_b += np.histogram(zz[~keep], LZ_BINS)[0]
            ldz += np.histogram(np.clip(r["dz"][keep], dz_bins[0], dz_bins[-1] - 1e-6), dz_bins)[0]
            now = time.time()
            t_first = t_first or now
            per = (now - t_first) / max(done - 1, 1) if done > 1 else r["seconds"]["total"]
            last_live = dict(kind="tm", job=job.name, updated=now, started=t0, done=n_prev + done, total=len(movies),
                             done_this_run=done, todo=len(todo), seconds_per_micrograph=round(per, 2),
                             eta_s=round(per * (len(todo) - done), 1), picks=picks_so_far, newest=mv["stem"],
                             newest_record=rec, threshold=rec["threshold"], z_bins=[round(float(x), 2) for x in LZ_BINS],
                             z_kept=lz_k.tolist(), z_below=lz_b.tolist(), dz_bins=[round(float(x), 1) for x in dz_bins],
                             dz_kept=ldz.tolist(), depth_spread_median_a=round(float(np.median(spreads)), 1) if spreads else None,
                             ice_tilt_median_deg=round(float(np.median(tilts)), 2) if tilts else None,
                             seconds=[round(float(x), 2) for x in secs[-200:]], mode=s.mode, gpus=len(devs),
                             depth_sign=DEPTH_SIGN)
            live.put(last_live)
            dtxt = (f"; depth: median dz {rec['dz_median_a']:+.0f} A, spread {rec['depth_spread_a']:.0f} A, ice tilt "
                    f"{rec['ice_tilt_deg']:.1f} deg" if rec["depth_spread_a"] is not None else "")
            gtxt = "".join(f"; {n} weaker pick(s) at {what} as a stronger one dropped" for n, what in (
                (r.get("ghosts_pose"), f"the same position (within {s.ghost_xy_a:g} A in the image) and the same pose "
                                       f"(within {s.ghost_deg:g} deg, {s.sym})"),
                (r.get("ghosts_xy"), "the same position (within "
                                     f"{max(s.ghost_any_xy_a, 0 if s.ghost_deg > 0 else s.ghost_xy_a):g} A in the image, "
                                     "any pose)"),
                (r.get("ghosts_uid"), "the same position to 0.1 A (one particle uid)")) if n)
            fdr_now = tmfdr.by(project.job(job.id).params) == "fdr"
            log(f"[tm] {mv['stem']}: {int(keep.sum())} picks (z >= {r['threshold']:.2f}"
                + (", the FDR cut at the end" if fdr_now else "") + f"; {n} candidates, "
                + (f"{n_dec} decoys; " if n_dec is not None else "")
                + f"{r['n_sites']} sites{gtxt}) in {r['seconds']['total']:.1f} s ("
                + ", ".join(f"{k} {v:.1f}" for k, v in r["seconds"].items() if k != "total")
                + (f"; GPU peak {r['peak_gb']:.1f} GB" if r.get("peak_gb") else "") + f"{dtxt})"
                + (f"; template B-factor {r['template_b']:.0f} A^2" if s.bfactor < 0 and r.get("template_b") is not None else "") + f" ({clock.since(t0):.0f} s)")
        live.close()
    except BaseException as e:                        # (an error, or a signal's exception on a cluster node)
        halt.set()
        if bgthreads.interrupted(e):                  # a signal: no wait for the workers here - the caller's cleanup
            if live is not None:                      # first (a node runner's last catalog copy before SIGKILL);
                live._end()                           # bgthreads waits for them at exit. The live writer may write one
                bgthreads.stop_join(live.th, timeout=2)   # last small live.json: waited for briefly, so it is done
            raise
        if live is not None:
            live.close()
        bgthreads.join_all(threads, timeout=120)      # (one deadline for all)
        raise
    finally:                                          # no read starts after this; none read ahead is kept
        rpool.shutdown(wait=False, cancel_futures=True)
        for k in list(read_asked):
            drop_ahead(project, mic_job, k)
    close_tables(project, job)
    if outcome["status"] != "finished":
        return partial()
    from .pickthreshold import catch_up
    try:                                             # a change not applied yet (the last write's re-flag failed, or
        if catch_up(project, job, log) is not None:  # it came after the last micrograph): this run's numbers follow it
            for i_, m_ in enumerate(written):
                got_ = np.asarray(project.picks(job, m_)["keep"], bool)
                if len(got_) == len(allkeep[i_]):
                    allkeep[i_] = got_
    except Exception as e:                           # noqa: BLE001 - tried again after the summary
        log(f"[tm] threshold change not applied yet: {type(e).__name__}: {e}")
    fdr_est, fdr_warns = tmfdr.finish(project, job, log)    # the whole job's cut (or by z: its picks were taken
    if fdr_est is not None:                                 # as they were made)
        for i_, m_ in enumerate(written):
            got_ = np.asarray(project.picks(job, m_)["keep"], bool)
            if len(got_) == len(allkeep[i_]):
                allkeep[i_] = got_
    z = np.concatenate(allz) if allz else np.zeros(0)
    kp = np.concatenate(allkeep) if allkeep else np.zeros(0, bool)
    dzs = np.concatenate(alldz) if alldz else np.zeros(0)
    tab = project.pick_table(job)
    n_keep = int(tab["n_kept"].sum()) if len(tab) else 0
    summ = dict(micrographs=len(movies), candidates=int(tab["n_candidates"].sum()) if len(tab) else 0, picks=n_keep,
                picks_per_micrograph=round(n_keep / max(len(movies), 1), 1),
                threshold=_median_or_none(tab["threshold"] if len(tab) else ()),
                orientations=len(S0.A), defocus_planes=len(S0.dz), trials=S0.n_trials, mode=s.mode, sym=s.sym,
                res_a_search=s.res_a, apix_search=round(S0.wa, 4), box=S0.b, diameter_a=round(diam, 1),
                z_median_kept=round(float(np.median(z[kp])), 2) if kp.any() else None,
                defocus_offset_median_a=round(float(np.median(dzs[kp])), 1) if kp.any() else None,
                seconds_per_micrograph=round(float(np.median(secs)), 2) if secs else None,
                gpus=len(devs), seconds=round(time.time() - t0, 1))
    recs = list(records_rebuilt(project, job).values())
    for key, name in (("depth_spread_a", "depth_spread_median_a"), ("ice_tilt_deg", "ice_tilt_median_deg"),
                      ("dz_median_a", "dz_median_of_micrographs_a"), ("template_b", "template_b_median")):
        v = [r[key] for r in recs if r.get(key) is not None]
        summ[name] = round(float(np.median(v)), 2 if key == "ice_tilt_deg" else 1) if v else None
    summ["depth_sign"] = DEPTH_SIGN
    summ["threshold_by"] = tmfdr.by(project.job(job.id).params)
    if fdr_est is not None:                          # (decoys searched: the FDR of the picks kept, whatever keeps them)
        summ.update(tmfdr.summary_block(fdr_est))
        if summ["threshold_by"] == "fdr":
            summ["threshold"] = None if fdr_est.get("cut") is None else round(float(fdr_est["cut"]), 4)
            if fdr_est.get("cut") is None:
                summ["warnings"] = list(summ.get("warnings") or []) + [fdr_est.get("note") or "no FDR cut: no picks"]
        if summ["threshold_by"] == "fdr" and fdr_est.get("available"):
            log(f"[tm] false-discovery rate: snr >= {fdr_est['cut'] if fdr_est.get('cut') is not None else float('nan'):.3f}"
                f" keeps {fdr_est['picks']:,} candidates, {fdr_est['decoys']} decoys above it on "
                f"{fdr_est['decoy_micrographs']} decoy micrographs (pi {fdr_est['pi']:.2f}): estimated FDR against these "
                f"{fdr_est['estimate'] if fdr_est.get('estimate') is not None else float('nan'):.3g} (target {fdr_est['fdr']:g}; noise "
                f"only: structured false picks - contamination, edges, other molecules - are not counted)")
        elif summ["threshold_by"] == "z":            # threshold_by z: what the z picks' FDR is, by the same decoys
            summ.update(tmfdr.z_estimate(project, project.job(job.id), fdr_est))
    if fdr_warns:
        summ["warnings"] = list(summ.get("warnings") or []) + fdr_warns
    summ["ghost_xy_a"], summ["ghost_deg"], summ["ghost_any_xy_a"] = s.ghost_xy_a, s.ghost_deg, s.ghost_any_xy_a
    summ["ghost_picks_dropped"] = int(sum(int(r.get("ghosts") or 0) for r in recs))
    summ["ghost_same_pose_dropped"] = int(sum(int(r.get("ghosts_pose") or 0) for r in recs))
    summ["ghost_same_position_dropped"] = int(sum(int(r.get("ghosts_xy") or 0) for r in recs))
    summ["same_uid_dropped"] = int(sum(int(r.get("ghosts_uid") or 0) for r in recs))
    if summ["ghost_same_pose_dropped"]:
        log(f"[tm] {summ['ghost_same_pose_dropped']} weaker pick(s) dropped for a stronger one at the same position "
            f"(within {s.ghost_xy_a:g} A in the image) and the same pose (within {s.ghost_deg:g} deg up to {s.sym}) at "
            "another depth: the same particle found again at a depth alias (ghost_xy_a 0 keeps them)")
    if summ["ghost_same_position_dropped"]:
        log(f"[tm] {summ['ghost_same_position_dropped']} weaker pick(s) dropped for a stronger one at the same position "
            f"(within {max(s.ghost_any_xy_a, 0 if s.ghost_deg > 0 else s.ghost_xy_a):g} A in the image) whatever their "
            "poses and depths (ghost_any_xy_a 0 keeps them, except at the same position to 0.1 A)")
    if summ["same_uid_dropped"]:
        log(f"[tm] {summ['same_uid_dropped']} weaker pick(s) dropped for a stronger one at the same position to 0.1 A "
            "(one particle uid: a uid names one particle in every job, so two picks there cannot both be kept)")
    try:
        zth = None if summ.get("threshold_by") == "fdr" or summ["threshold"] is None else float(summ["threshold"])
        summary_figure(job.out("tm.png"), z, kp, hist, zth, dzs[kp] if kp.any() else dzs,
                       np.concatenate(allrot)[kp] if allrot else np.zeros(0),
                       np.concatenate(alltilt)[kp] if alltilt else np.zeros(0), s.mode, s.sym)
    except Exception as e:                           # noqa: BLE001
        log(f"[tm] summary figure failed: {e}")
    if s.omit_sphere:
        try:
            summ["baited"] = baited_check(project, job, S0, vol, vapix, diam, log=log)
        except Exception as e:                       # noqa: BLE001 - the picks stand without the check
            log(f"[tm] baited reconstruction failed: {type(e).__name__}: {e}")
            summ["warnings"] = list(summ.get("warnings") or []) + [f"baited reconstruction failed: {e}"]
    if map_notes:                                    # (a box that is not a cube, a mask that could not be made)
        from .diagnostics import NOTE
        summ["warnings"] = list(summ.get("warnings") or []) + [NOTE + x for x in map_notes]
    log(f"[tm] {n_keep:,} picks on {len(movies)} micrographs ({summ['picks_per_micrograph']} per micrograph), "
        f"{summ['seconds_per_micrograph']} s per micrograph on {len(devs)} GPU(s)")
    old = project.summary_of(job)
    summ.update({k: old[k] for k in pl.SUMMARY_KEEP if k in old})
    project.set_status(job, "finished", summ)
    from .pickthreshold import catch_up              # a threshold changed on its page while it ran: applied now
    if catch_up(project, job, log) is not None:
        summ = project.summary_of(job)
    return summ


def rethreshold(project: Project, job, threshold: float | None, label: str = "", min_ice: float | None = None,
                rules=None, threshold_by: str | None = None, fdr: float | None = None) -> Job:
    """A new TemplateMatch job keeping this one's candidates (no search again): its picks and poses tables, its
    template map, the per-micrograph numbers - Extract and Refine3D take it as they take the original. threshold: z
    (None or 0: automatic, each micrograph's own auto_th, as Undo to automatic); threshold_by: "z" (None: z - a
    threshold given is a z threshold) or "fdr" (snr at the false-discovery rate fdr - None: this job's - against this
    job's decoys, copied with them: every decoy search, one with no candidate too; tmfdr); min_ice: the P(ice) limit
    (None: this job's; 0: none); rules: on the picks' values (None: this job's). The keep is made by
    pickthreshold.reflag on the new job before it is marked finished, so no reader sees another."""
    src = project.job(job)
    if src.type != "TemplateMatch" or src.status != "finished":
        raise ValueError(f"{src.name}: a finished TemplateMatch job is needed")
    th = None if threshold is None or float(threshold) == 0 else float(threshold)
    from . import tmfdr
    tb = "z" if threshold_by is None else str(threshold_by).lower()
    if tb not in ("z", "fdr"):
        raise ValueError(f"threshold_by is z or fdr, not {threshold_by!r}")
    fd = float(src.params.get("fdr") or 0.05) if fdr is None else float(fdr)
    if not 0 < fd < 1:
        raise ValueError(f"fdr is a rate between 0 and 1 (0.05: 5 %), not {fdr!r}")
    if tb == "fdr" and not tmfdr.has_decoys(project, src):
        raise ValueError(f"{src.name} searched no decoys: its picks cannot be kept by a false-discovery rate")
    from .particlesets import parse_rules
    rules = parse_rules(src.params.get("rules") or () if rules is None else rules)
    if tb == "fdr" and (gap := tmfdr.rule_gap(project, src, rules, src.params)):
        raise ValueError(f"{src.name}: a rule on {', '.join(gap)} cannot go with the false-discovery rate (the decoys "
                         "have no such value)")
    lab = label or (f"{src.label}_fdr{fd:g}" if tb == "fdr" else f"{src.label}_z{'auto' if th is None else f'{th:g}'}")
    par = {k: v for k, v in src.params.items() if not k.startswith("run_")
           and k not in ("threshold_rev", "threshold_history", "threshold_applied", "threshold_t", "fdr_deferred")}
    if min_ice is not None:                          # (the limit asked for, on the copy: its reflag reads it)
        from .regions import MIN_ICE
        mi = max(0.0, float(min_ice))
        par.update(region_filter=mi > 0, region_min=mi if mi > 0 else float(src.params.get("region_min", MIN_ICE)))
    new = project.new_job("TemplateMatch", dict(par, threshold=0.0 if th is None else th, rethreshold_of=src.id,
                                                figures="none", rules=[dict(r) for r in rules], threshold_by=tb,
                                                fdr=fd), list(src.inputs), lab)
    for name in ("picks", "particles", "decoys", "searched"):     # (rows as they are: reflag sets the keep)
        if not os.path.isdir(os.path.join(src.path, name)):
            continue
        t_ = project.table(src, name)
        if not t_.columns:
            continue
        z_ = t_.read()
        project.table(new, name).write({k: v for k, v in z_.items() if k != "movie"}, z_["movie"])
        project.table(new, name).close()
    tab = project.pick_table(src)
    rows = [(new.id, int(r.movie_id), "picks", int(r.n_candidates), int(r.n_kept), r.threshold, time.time())
            for r in tab.itertuples()]
    with project._db() as c:
        c.executemany("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", rows)
    import shutil
    for name in ("map.mrc", "template.mrc"):
        p = src.find(name)
        if p:
            shutil.copyfile(p, new.out(name))
    s0 = dict(project.summary_of(src))
    for k in ("baited", "warnings", "fdr_note", "z_decoys_kept", "z_fdr_estimate"):
        s0.pop(k, None)
    s0.update(rethreshold_of=src.name, seconds=0.0)
    project.write_summary(project.job(new.id), s0, audited=False)
    from .pickthreshold import lock as th_lock, reflag
    with th_lock(new):                               # the keep, catalog counts, poses and summary (FDR block) of the
        reflag(project, project.job(new.id), apply_fdr=True)     # new job's settings, before it is finished
    nj = project.job(new.id)
    z = project.table(nj, "picks").read(["score"])
    keep = np.asarray(project.table(nj, "picks").read(["keep"])["keep"], bool)
    recs = mic_records(src)
    if recs:                                         # the depth numbers again, of the picks kept now
        records = []
        mv = project.movies().set_index("stem")
        ths = dict(zip(project.pick_table(nj)["movie_id"].astype(int), project.pick_table(nj)["threshold"]))
        for stem, rc in recs.items():
            if stem not in mv.index:
                continue
            m_ = int(mv.loc[stem, "id"])
            p_ = project.picks(nj, m_)
            k = np.asarray(p_["keep"], bool)
            t_ = ths.get(m_)
            r_ = dict(xy_a=p_["xy_a"], z=np.asarray(p_["score"]), dz=np.asarray(p_["defocus_offset"]),
                      threshold=float(t_) if t_ is not None and np.isfinite(float(t_)) else float(rc.get("threshold") or 0.0),
                      n_sites=rc.get("sites"), **{g: rc.get(g) for g in GHOST_KEYS + BASIS_KEYS + RULE_KEYS})
            records.append((m_, mic_record(stem, r_, k, rc.get("seconds") or 0.0)))
        rewrite_mic_records(nj, records)
    s1 = dict(project.summary_of(nj))
    sc = np.asarray(z["score"], np.float64)
    s1.update(z_median_kept=round(float(np.median(sc[keep])), 2) if keep.any() else None)
    if tb == "z":
        s1["threshold"] = th if th is not None else _median_or_none(project.pick_table(nj)["threshold"])
    recs = list(records_rebuilt(project, nj).values())
    for key, name in (("depth_spread_a", "depth_spread_median_a"), ("ice_tilt_deg", "ice_tilt_median_deg")):
        v = [r[key] for r in recs if r.get(key) is not None]
        s1[name] = round(float(np.median(v)), 2) if v else None
    project.set_status(nj, "finished", s1)
    return project.job(new.id)


def _masked_input(vol: np.ndarray, apix: float, s: TemplateMatchSettings, diam: float, log=print,
                  notes: list | None = None) -> np.ndarray:
    """The input map solvent-masked (and the omitted sphere left out) at its own pixel size: the TemplateMatch job's
    map.mrc, which a Refine3D on its poses starts from. A map whose box is not a cube is put on a cube first
    (jobs.cube_map, centred as the search's template: auto_mask and omit_weight_sym work on cubes), said so in the log
    and in `notes`; a mask that cannot be made leaves the map unmasked, said so too."""
    from .masking import auto_mask
    v = torch.as_tensor(vol, dtype=torch.float32)
    say = []
    if len(set(v.shape)) > 1:
        shp = " x ".join(str(n) for n in v.shape[::-1])
        from .jobs import cube_map
        v = cube_map(v)
        say.append(f"map.mrc is the input map on a {v.shape[0]}^3 cube: its box ({shp} voxels) is not a cube, so it "
                   "was padded with its edge value, centred")
    try:
        m = auto_mask(v, apix, res_a=max(s.res_a, 4.0), diameter_a=diam)
        if tuple(m.shape) != tuple(v.shape):
            raise ValueError(f"mask {tuple(m.shape)} for a map {tuple(v.shape)}")
    except Exception as e:                           # noqa: BLE001
        m = torch.ones_like(v)
        say.append(f"map.mrc left unmasked (no solvent mask: {type(e).__name__}: {e})")
    v = v * m
    if s.omit_sphere:
        v = v * omit_weight_sym(v.shape[0], apix, tuple(s.omit_sphere), s.sym, v.device)
    for x in say:
        log(f"[tm] {x}")
    if notes is not None:
        notes += say
    return v.numpy()


# ---------------------------------------------------------------------------------------------- figures
def micrograph_figure(path: str, r: dict, diameter_a: float, stem: str, keep: np.ndarray | None = None):
    """One micrograph's picks, drawn as a Pick job's (plots_preprocess.picks_figure): kept picks as circles on the
    binned, phase-flipped micrograph, the candidates' scores with the threshold. keep: the keep written to the tables
    (the threshold and the job's P(ice) limit and rules); None: z >= threshold."""
    from .picking import Candidates
    from .plots_preprocess import picks_figure
    c = Candidates(r["xy_a"], r["z"], r["local_std"], r["mean"], dict(image=r["image"], apix=r["image_apix"]))
    k = np.asarray(r["z"]) >= r["threshold"] if keep is None else np.asarray(keep, bool)
    picks_figure(path, c, np.flatnonzero(k), diameter_a, float(r["threshold"]),
                 title=f"{stem}: template matching, z >= {r['threshold']:.2f}")


def summary_figure(path: str, z: np.ndarray, kept: np.ndarray, hist: np.ndarray, thr: float, dz: np.ndarray,
                   rot: np.ndarray, tilt: np.ndarray, mode: str, sym: str = "C1"):
    """The job's summary: scores, the z-map's tail, the picks' depths and the angular distribution of the kept picks'
    template orientations (angdist.py: equal-area bins relative to uniform, the map every 3D job draws; its counts go
    to tm.plot.json, from which the page draws it in any colour map). With a point group the search covers one
    asymmetric unit, so the picks lie in that part of the map."""
    from .plotstyle import themed
    return themed(_summary_figure)(path, z, kept, hist, thr, dz, rot, tilt, mode, sym)


def _summary_figure(path, z, kept, hist, thr, dz, rot, tilt, mode, sym="C1"):
    import matplotlib.pyplot as plt
    from .plotstyle import STATUS, T, grid_y, note, split_colours, title, top
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
    # thr: the z threshold kept by (None: kept by the false-discovery rate's snr cut - not a z, so no line on z)
    title(fig, "High-resolution template matching",
          f"{int(kept.sum()):,} picks of {len(z):,} candidates " + ("(kept by the snr cut at the false-discovery rate)"
                                                                    if thr is None else f"(z >= {thr:.2f})"))
    fig.subplots_adjust(top=top(fig, 0.85), bottom=0.16, left=0.05, right=0.985, wspace=0.32)
    hi = max(float(z.max()) if len(z) else 12, (thr if thr is not None else 0) + 2)
    bins = np.linspace(min(4.0, float(z.min()) if len(z) else 4.0), hi, 60)
    ax[0].hist([z[kept], z[~kept]], bins=bins, stacked=True, color=list(split_colours()), label=["kept", "below"])
    if thr is not None:
        ax[0].axvline(thr, color=STATUS["warning"], ls="--", lw=1.2)
    ax[0].set(xlabel="z-score of the best orientation", ylabel="candidates", yscale="log")
    ax[0].legend(frameon=False, fontsize=8)
    grid_y(ax[0])
    c = (Z_BINS[:-1] + Z_BINS[1:]) / 2
    if hist is not None and hist.sum() > 0:
        surv = np.cumsum(hist[::-1])[::-1] / hist.sum()
        ax[1].semilogy(c, np.maximum(surv, 1e-12), color=T.series[1])
        ax[1].set(xlabel="z (every pixel)", ylabel="fraction of pixels >= z",
                  xlim=(float(c[hist > 0].min()), float(c[hist > 0].max()) + 0.5))
        if thr is not None:
            ax[1].axvline(thr, color=STATUS["warning"], ls="--", lw=1.2)
        note(ax[1], "sieve z-map" if mode == "fast" else "z-map")
        grid_y(ax[1])
    if len(dz):
        ax[2].hist(dz, bins=40, color=T.series[0])
        ax[2].set(xlabel="depth Δz: defocus offset (Å; > 0 lower in the ice)", ylabel="picks")
        note(ax[2], f"median {np.median(dz):+.0f} Å\nMAD {np.median(np.abs(dz - np.median(dz))):.0f} Å")
        grid_y(ax[2])
    ax[3].remove()                                    # the kept picks' orientations: the shared angular distribution
    if len(rot):
        from . import angdist
        H, _, _ = angdist.histogram(rot, tilt)
        sc = angdist.scale_of([H])
        fh = fig.get_figheight()
        _, m = angdist.sky_axes(fig, [0.765, 0.2, 0.18, 0.6 * top(fig, 0.85)], H, sc=sc, label="kept picks", fontsize=6.5)
        angdist.colorbar(fig, m, [0.955, 0.34, 0.005, 0.4], sc, label="× uniform", fontsize=7)
        fig._celeris_angdist_meta = dict(sym=str(sym or ""), whole=False)
        r0, t0, x0 = angdist.busiest(H)
        fig.text(0.765, 0.2 + 0.6 * top(fig, 0.85) + 0.3 / fh, "Template orientations of the kept picks", fontsize=9.5,
                 color=T.ink2)
        fig.text(0.765, 0.09, f"particles per equal-area bin, × uniform · busiest rot {r0:.0f}°, tilt {t0:.0f}° "
                 f"({x0:.1f}×)" + (f"\n{sym}: one asymmetric unit searched" if angdist.sym_note(sym) else ""),
                 fontsize=7.5, color=T.ink3, va="top")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def baited_check(project: Project, job: Job, S: Search, vol: np.ndarray, vapix: float, diam: float,
                 log=print, select=None, name: str = "baited") -> dict:
    """Reconstruct the kept picks at their template-matching poses and defocus (two half maps, the template's
    symmetry) and compare the omitted sphere with the full map: the scale of the reconstruction against the full map
    inside the sphere relative to outside it (1: the density came back in full, 0: absent), and the correlations
    inside / outside. Writes <name>.mrc and <name>.png. select(movie_id, picks) -> mask: only those of the kept picks
    (e.g. the picks a curated set lacks)."""
    from .picking import binned_apix, extract
    from .pipeline import _load_mic
    s, dev, b = S.s, S.dev, S.b
    mic_job = project.job(job.params["micrographs"])
    ops = symmetry_ops(s.sym).to(dev)
    halves = [Volume(b, dev, pad=2), Volume(b, dev, pad=2)]
    n_used = 0
    ap = S.wa
    for m in project.pick_table(job)["movie_id"].astype(int):
        z = project.picks(job, int(m))
        k = np.asarray(z["keep"], bool)
        if select is not None:
            k &= np.asarray(select(int(m), z), bool)
        if not k.any():
            continue
        img, apix, ctf = _load_mic(project, mic_job, int(m))
        ap = binned_apix(b, apix, S.wa)
        x = torch.as_tensor(extract(img.to(dev), apix, z["xy_a"][k], b, out_apix=S.wa if S.wa > apix * 1.001 else None,
                                    dark=s.dark, diameter_a=diam), device=dev)
        X = torch.fft.rfft2(x, norm="forward")
        fy, fx = freqs(b, dev)
        p = torch.stack([torch.as_tensor(z["defocus_u"][k]), torch.as_tensor(z["defocus_v"][k]),
                         torch.full((int(k.sum()),), float(ctf.angle)),
                         torch.full((int(k.sum()),), float(getattr(ctf, "phase_shift", 0.0) or 0.0)),
                         torch.zeros(int(k.sum())), torch.ones(int(k.sum()))], 1).float().to(dev)
        C = ctf_2d(p, S.optics, fy, fx, b * ap, bfactor=False)
        A = euler_to_matrix(torch.as_tensor(z["rot"][k]), torch.as_tensor(z["tilt"][k]), torch.as_tensor(z["psi"][k]))
        idx = np.arange(int(k.sum())) + n_used
        for h in (0, 1):
            sel = torch.as_tensor(np.flatnonzero(idx % 2 == h), device=dev)
            if len(sel):
                halves[h].insert(X[sel] * C[sel], C[sel] ** 2, A[sel.cpu()].to(dev), kmax=b // 2, ops=ops)
        n_used += int(k.sum())
    if n_used < 10:
        raise ValueError(f"only {n_used} picks to reconstruct")
    maps = []
    for v in halves:
        reg = float(v.den.mean()) * 1e-2 + 1e-9
        v.solve(reg)
        maps.append(v.real())
    from .abinitio import fsc_maps
    fsc = fsc_maps(maps[0], maps[1]).cpu().numpy()
    rec = lowpass3d(0.5 * (maps[0] + maps[1]), ap, s.res_a)
    full, msk, _ = prepare_map(vol, vapix, b, ap, s.res_a, diam, omit=(), dev=dev)
    # inside: the sphere less 2.5 A (the low-passed template is ~0 there), in the full map's mask; outside: the rest of
    # the mask
    x_, y_, z_, r_ = (float(v) for v in s.omit_sphere)
    w_out = omit_weight_sym(b, ap, tuple(s.omit_sphere), s.sym, dev)
    w_in = (1 - omit_weight_sym(b, ap, (x_, y_, z_, max(r_ - 2.5, 1.0)), s.sym, dev)) * (msk if msk is not None else 1.0)
    w_rest = w_out * (msk if msk is not None else 1.0)

    def scale(wt, m_=None):
        m_ = rec if m_ is None else m_
        return float((m_ * full * wt).sum() / (full * full * wt).sum().clamp_min(1e-20))

    def corr(a, c, wt):
        a_, c_ = a[wt > 0.5], c[wt > 0.5]
        a_, c_ = a_ - a_.mean(), c_ - c_.mean()
        return float((a_ * c_).sum() / (torch.sqrt((a_ * a_).sum()) * torch.sqrt((c_ * c_).sum())).clamp_min(1e-20))
    s_in, s_out = scale(w_in), scale(w_rest)
    templ = S.map if S.wa == ap else prepare_map(vol, vapix, b, ap, s.res_a, diam, omit=tuple(s.omit_sphere), dev=dev,
                                                              sym=s.sym)[0]
    out = dict(particles=n_used, recovery=round(s_in / max(s_out, 1e-20), 3),
               template_recovery=round(scale(w_in, templ) / max(scale(w_rest, templ), 1e-20), 3),
               corr_inside=round(corr(rec, full, w_in), 3), corr_outside=round(corr(rec, full, w_rest), 3),
               template_corr_inside=round(corr(templ, full, w_in), 3),
               fsc_half=[round(float(v), 3) for v in fsc[: b // 2]], apix=round(ap, 4), box=b)
    log(f"[tm] baited reconstruction of {n_used:,} picks: omitted region recovered {out['recovery']:.2f} (scale "
        f"inside / outside; the template {out['template_recovery']:.2f}), correlation with the full map inside "
        f"{out['corr_inside']:.2f} (template {out['template_corr_inside']:.2f}), outside {out['corr_outside']:.2f}")
    write_mrc(job.out(name + ".mrc"), rec, ap)
    try:
        baited_figure(job.out(name + ".png"), full.cpu().numpy(), templ.cpu().numpy(), rec.cpu().numpy(), ap,
                      tuple(s.omit_sphere), out)
    except Exception as e:                           # noqa: BLE001
        log(f"[tm] baited figure failed: {e}")
    return out


def baited_figure(path, full, templ, rec, apix, omit, info):
    from .plotstyle import themed
    return themed(_baited_figure)(path, full, templ, rec, apix, omit, info)


def _baited_figure(path, full, templ, rec, apix, omit, info):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from .plotstyle import GRAY, T, image_axes, norm_img, title, top
    b = full.shape[0]
    x, y, z, r = (float(v) for v in omit)
    iz = int(round(z / apix + b // 2))
    iz = min(max(iz, 0), b - 1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.6))
    title(fig, "Baited reconstruction (template bias check)",
          f"{info['particles']:,} picks; omitted region recovered {info['recovery']:.2f} (1 = full density), "
          f"correlation with the full map inside {info['corr_inside']:.2f} (template {info['template_corr_inside']:.2f})")
    fig.subplots_adjust(top=top(fig, 0.75), bottom=0.02, left=0.01, right=0.99, wspace=0.04)
    for a, im, lab in zip(ax, (full, templ, rec), ("full map", "template (region left out)", "reconstruction")):
        sl = im[iz]
        a.imshow(norm_img(sl), cmap=GRAY, origin="lower")
        a.add_patch(Circle((x / apix + b // 2, y / apix + b // 2), r / apix, fill=False, ec=T.series[1], lw=1.5))
        a.set_title(lab, fontsize=10, color=T.ink2)
        image_axes(a)
    fig.savefig(path, dpi=110)
    plt.close(fig)
