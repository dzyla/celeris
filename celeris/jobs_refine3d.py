# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D job: settings, annealing and relaxation, posed particles and their halves, map starts and the symmetry
fallback, live rounds, one round (_refine3d_round), helical starts and trials. Moved from jobs.py;
celeris.jobs re-exports every name.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor
import dataclasses
import functools
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch

from . import gpu
from . import validation as vl
from .engine import release_cache
from . import maputil
from .maputil import read_mrc
from .refinecore import RefineCore, engine_args
from .jobspec import params_of, settings_of
from .jobrules import REFINEMENT_JOBS
from .project import CLASS_JOBS, PARTICLE_JOBS, Job, Project, has_classes, logged
from .jobs_sources import (
    _centres, _pick_scores, _write_results, class_check, duplicate_distance, duplicates_warning, filament_groups,
    filament_halves, match_rows, particle_places, particle_source, polish_track_offsets, remove_duplicates,
    template_match_uids
)
from .jobs_class2d import LIVE_STACK_RETRIES, selected_copies
from .jobs_report import (_scale_to_data, NEGATIVE_FIT_WARNING, refinement_report, search_scale,
                          search_scale_note)
from .jobs_initial import _sharpen_job_maps, solvent_mask_summary


# ---------------------------------------------------------------------------------------------- Refine3D
@dataclass
class Refine3DSettings(RefineCore):
    VERSION: ClassVar[int] = 12     # 2: adaptive local filtering (nu, nu_*) retired for local_reg (migrate);
                                    # 3: anneal_policy (migrate_job: older jobs with annealing get the
                                    # policy their runs' code had, anneal_policy_of_runs; unknown: 0, a choice needed)
                                    # 4: large_set (older jobs: off, as they ran - migrate)
                                    # 5: min_step_deg "auto" (older jobs without it: 0.5, as they ran)
                                    # 6: particle_weights (older jobs: off, as they ran - migrate)
                                    # 7: particle_weights_from_a 8 -> 4 A (older jobs: 8, as they were made)
                                    # 8: symmetry_check (every job: no older jobs exist at release)
                                    # 9: sym_relax / relax_iters / relax_to replace relax_sym (every job:
                                    # no older jobs exist at release)
                                    # 10: search_res_elements (older jobs: 0, the 30 A search - migrate)
                                    # 11: insertion "final" by default; late_rescue_auto (late rescues at 5, 7 from
                                    # a map alone) opt-in (every job: no older jobs exist at release)
                                    # 12: within-half ref_denmod (refdenmod: the estimator that combined each half against the other is gone; jobs made
                                    # before run the within-half one and say so in their summary, ref_denmod_note)
    UNSUPPORTED: ClassVar[dict] = {"relax_sym": "Refine3D relaxes its own symmetry: sym_relax (with relax_to, "
                                                "relax_iters)"}
    split_seed: int = 0             # the half-set split of a refinement from a map without poses: 0 = the fixed split
                                    # (the same particles in the same half on every run of one particle set); N > 0 =
                                    # a split drawn with seed N (independent replicates of one refinement, e.g. a
                                    # benchmark's seeds). Refinements from poses keep the poses' halves
    insertion: str = "final"        # how each particle goes into the map (RefineCore.insertion): "final" in Refine3D
                                    # (one soft iteration after convergence; at fixed cryoSPARC poses
                                    # it alone raised map-model FSC by 0.019 on two public sets (development data),
                                    # and from a map with late_rescue_auto it gained on 12 of 14 public sets, one
                                    # unchanged, an RNA cage -0.003:
                                    # records/benchmarks/refine-po-small.md)
    local_reg: bool = True          # local regularisation of the references (RefineCore.local_reg, localreg.py); on in
                                    # Refine3D and LocalRefine (HeteroRefine keeps it off). The defaults without / with it,
                                    # same particles and start (five public data sets with docked models, map-model
                                    # band mean, pad 2, RTX PRO 4000 Blackwell, seconds):
                                    # HCN1 0.525 -> 0.641 (71 / 74 s), CB1 0.481 -> 0.579 (98 / 102), beta-gal 0.521 ->
                                    # 0.529 (21 / 24), T20S 0.614 -> 0.624 (50 / 55), INX-6 0.470 -> 0.474 (141 / 143).
                                    # With High resolution's settings (docs/local-regularisation.md): HCN1 0.571 ->
                                    # 0.621, CB1 0.526 -> 0.556, beta-gal 0.670 -> 0.669
    global_iters: int = 0           # first iterations that also search all orientations (for starts with pose errors;
                                    # without a poses job at least 2, the first also searching shifts)
    global_res_a: float = 12.0      # resolution of that search (not finer than the current one)
    global_method: str = "grid"     # how that search runs: "grid" (every orientation of the grid over the whole band; a
                                    # particle moves when the pose found scores 3 above its own) or "beam" (a
                                    # multiresolution beam search, finer than 5 A: the grid screened at 12 A, the best 32
                                    # distinct poses refined at 6 / 4.5 A and polished at the search's resolution with
                                    # their shifts; every particle takes the pose found - fastsearch.py, wiki refine3d.md
                                    # "Global searches: grid and beam"). A
                                    # C2 data set (not public) at 3.5 A: 1.17 vs 2.43 ms per particle on an RTX PRO 4000, 0.58
                                    # vs 0.59 on an RTX 5090, as good as the exhaustive search for 99 % (the grid's pose
                                    # 79 %); CB1 at 4 A, RTX 5090: 0.30 vs 0.21 ms. From a map, global_iters 10,
                                    # map-model none / grid / beam: CB1 0.596 / 0.579 / 0.610, HCN1 0.654 / 0.642 /
                                    # 0.629, beta-gal 0.490 / 0.453 / 0.491 - mixed, so not the default
    global_low_weight: float = 1.0  # (beam) weight of the band coarser than 10 A in the choice among the survivors
                                    # (1: the likelihood)
    anneal_iters: int = 0           # annealed multi-basin marginalisation in the first this many iterations (0: off,
                                    # but a start from a map alone anneals from iteration 2 to the one before the last
                                    # while its poses are not decided - MAP_START_ANNEAL;
                                    # one model, no helical symmetry, no search limits): before the local search every
                                    # particle gets its anneal_k best distinct poses over all orientations and shifts
                                    # (beam search, each half against its own reference) and is inserted at each
                                    # with the weight exp(2 (l - l_max) / T), T from anneal_t_start to anneal_t_end, and
                                    # (anneal_hold) stays at them to the final map (abinitio.refine_particles
                                    # anneal_basins; wiki refine3d.md has the measurements: 1 is the measured setting -
                                    # a C2 data set (not public), FSC with an independent refinement at 4-3 A 0.272 -> 0.328 at
                                    # 1.38x the time; map-model HCN1 0.672 -> 0.695, CB1 0.591 -> 0.607, beta-gal the
                                    # same; synthetic truth, scripts/anneal_truth_eval.py: half-map FSC no more
                                    # optimistic than without, FSC with the truth 12-7 A 0.424 -> 0.463; a failing
                                    # refinement gets worse with it). What it costs and the settings inside it
                                    # that lower the cost (annealmarg.DEFAULTS: the other candidates' insertions
                                    # kept between reconstructions, no rescues beside the search, a cheaper last
                                    # search level, the converging pass as the soft final iteration): the C2 set
                                    # 816 -> 675 s at 0.322 -> 0.320, the run without the option 697 s
    anneal_k: int = 6               # distinct candidate poses per particle (further apart than 5 deg or 4 A); the C2
                                    # set: 8 0.328 at 1.38x the time, 6 0.322 at 1.18x, 4 0.3145 at 1.16x
    anneal_t_start: float = 4.0     # temperature of the first annealed iteration (2: the local marginalisation's)
    anneal_t_end: float = 4.0       # temperature of the last annealed iteration and of the kept iterations (2: the
                                    # local marginalisation's; higher: a particle stays shared among candidates whose
                                    # scores differ by more, and one without a clear best pose counts less at each).
                                    # The C2 set at 4-3 A: kept at 1 0.278, 2 0.290, 4 0.328
    anneal_hold: bool = True        # after the annealed iterations every later iteration scores the kept candidates
                                    # again and the particle stays inserted at each with its weight, into the final
                                    # map: marginalisation over distinct poses to the end. Off (every particle back at
                                    # one pose): the C2 set 0.276, CB1 0.597 / 0.591, HCN1 0.678 - about as without
    anneal_shift_a: float = 30.0    # the candidates' translation range (A) about the stored shift (a 25 A screen finds
                                    # a second centre for at most 15 % of the particles); 0: within a few A only
    anneal_policy: int = 2          # the annealing's inner settings (annealmarg.POLICIES): 2 the cost-lowered ones
                                    # (annealmarg.DEFAULTS), 1 the original form (rescues beside the search,
                                    # every candidate inserted at each reconstruction, no sample probe) - jobs made
                                    # before version 3 keep the one their runs had (0: not known, set 1 or 2)
    active_set: float = 0.0         # the share of the particles searched as a probe before each further pass at the
                                    # finest step (0: off; one model, no helical symmetry, no search limits; sets of
                                    # ACTIVE_SET_MIN particles or more): the half maps' accumulators are kept, the
                                    # probe's particles replaced in them, and the other particles are searched only
                                    # when the half maps' FSC rose by more than 0.001 x the share; otherwise the hard
                                    # refinement ends there (abinitio.refine_particles active_set, activeset.py;
                                    # measurements: wiki refine3d.md "Active sets and large sets")
    coarse_sample: int = 0          # the iterations before the last rescue (start from a map: 1-3) search and reconstruct
                                    # from a random sample of this many particles; the others keep the start search's
                                    # poses until the rescue iteration, which covers every particle (0: off; sets of
                                    # more than twice the sample; refine_particles coarse_sample). Off: 30,000 from a map,
                                    # RTX 5090, map-model band mean with one placement (model mask / common mask), 2 runs:
                                    # beta-gal 153k 197 -> 187 s, 0.6145 -> 0.6143 / 0.5803 -> 0.5796; CB1 91k 80 -> 74 s,
                                    # 0.5965 -> 0.5944-0.5955 / 0.5146 -> 0.5114-0.5121 (past the runs' spread): the
                                    # rescue of iteration 4 still searches every particle (28.8 % of beta-gal's took
                                    # its pose: those of the start search), so the gain is ~5-8 %
    large_set: str = "auto"         # auto: sets of LARGE_SET_MIN particles or more refine with active_set LARGE_ACTIVE_SET
                                    # where it is 0; on: at any size (refine_particles' own ACTIVE_SET_MIN still
                                    # applies); off: as set. Measured as coarse_sample (beta-gal: 197 -> 180 s,
                                    # 0.6145 -> 0.6137 / 0.5803 -> 0.5789; CB1 reaches 0.5 deg with one iteration
                                    # left, so no probe: unchanged, 0.5968 / 0.5149). Off by refine_particles'
                                    # rules where the active set cannot run (Ewald correction - High resolution's
                                    # ewald auto when it applies, Thick particle -, helical presets, search limits,
                                    # pose priors, anti_trap): summary large_set says what ran and why not. Not
                                    # used: the starting step snapped to 0.5 x 2^k (no time on beta-gal, the first
                                    # pass at 0.5 deg still moved 17 %; CB1 +0.004 against the model). Also measured
                                    # and not used (all in records/benchmarks/large-refine-speed.md): one rescue (iteration 4) or rescue_frac 0.5 (beta-gal -7 / -14 s and neutral, CB1
                                    # 0.5925-0.5933 / 0.5928: the rescues change 1-3 % of CB1's particles and still pay);
                                    # n_iter 8 on CB1 (-9 s, 0.5685: the passes at 0.5 deg gain though the poses never
                                    # settle there)
    global_shift_a: float = 0.0     # without a poses job: the first search tries shifts this far from the extraction
                                    # centre (0: a tenth of the particle diameter), on a grid of a quarter of res_start_a
    search_res_elements: float = 10.0   # without a poses job, from a reference job (res_start_a 0): the search and
                                    # the first iteration at the particle diameter / this (8 - 30 A;
                                    # refinecore.search_start_res) when the job reports a resolution 1.5 x finer than that; 0, or
                                    # an external map: 30 A (jobs before version 10). At 30 A a small particle has under
                                    # three resolution elements across: hemoglobin (64 kDa, EMPIAR-10250, 20k, 80 A
                                    # mask) from its ab initio map as a file, FSC 0.143 with the 6NBC model map 7.56 A
                                    # at 30 A, 6.52 at 16, 5.62 at 12, 4.25 at 8 (masks 76 / 86 A: 7.29 / 7.32 -> 4.24 /
                                    # 6.05); from a poor InitialModel job (10.6 A against the model, 4.77 reported)
                                    # 9.86 -> 7.99 A; from 6NBC low-passed to 20 A 6.63 A at 30, 6.98 at 20, 7.11 at 8
                                    # (why external maps keep 30 A). At 17.9 A (179 A masks) beta-gal (3,980, D2, vs
                                    # 6CVM) 3.31 = 3.31 A from its refined map, 3.32 = 3.32 from it low-passed to 20 A;
                                    # binned CB1 (3.87 A/px) from InitialModel 7.74 = 7.74 A against EMD-0339. Only
                                    # for maps reconstructed from particles (refinecore.SEARCH_FROM_TYPES: not ImportMap,
                                    # ModelMap, VolumeTools), the job's reported resolution 1.5x finer than the start
                                    # (every arm above passes it; a weak guard: 4.77 A was reported for the 10.6 A map),
                                    # and a particle size known (diameter_a or the extraction's, not 0.8 x the box)
    classes: tuple = ()             # poses from a HeteroRefine: only the particles of these 1-based classes
    reference_class: int = 0        # the reference job has classes (3D classification, multi-class ab initio, ...): start
                                    # from this class's map (1-based); 0: the class most of the particles are in
    start_particles: int = 50000    # no poses and no reference (particles straight from Extract or a Select): the start
                                    # map is made ab initio from this many of them at random (sgd3d, as InitialModel's
                                    # start "particles"; 0: all), then every particle searches all orientations against it
    reference_map: str = ""         # start from this map (.mrc) instead of the reference job's (low-passed to res_start_a,
                                    # default 30 A; poses from `poses`, so add global_iters when its frame differs)
    rescue_frac: float = 1.0        # share of the worst-fitting particles searched again over all orientations and a wide
                                    # shift range (rescue_shift_a) at iterations rescue_iters, at rescue_res_a; the pose
                                    # found is kept if it fits clearly better after local polishing (0: off). Without
                                    # it, refinements left 10-30 % of particles > 20 deg from cryoSPARC's pose (off-centre,
                                    # the coarse global grids pick the wrong basin). With the defaults below, RELION-scored
                                    # vs off: HCN1 (CryoPPP 10081, 39k) misassigned 29 -> 13 %, 4.62 -> 4.38 A (6 A FSC
                                    # 0.40 -> 0.53); beta-gal 3.15 = 3.15. Cost per pass: EMPIAR-10489 85k 139 s (the
                                    # whole refinement 818 s), HCN1 39k 7 s (119 s)
    rescue_iters: tuple = (2, 4)    # ... the iterations (1-based) that rescue (a third pass moved ~1 % more, no better map)
    rescue_shift_a: float = 30.0    # ... shift range searched (+- A; grid max(3, rescue_res_a / 3) A)
    rescue_res_a: float = 30.0      # ... resolution of that global search (A; at least the current one). With 16
                                    # candidates 30 A beat 20 A with 32 (HCN1 4.38 vs 4.50 A, 3x faster)
    late_rescue_iters: tuple = ()   # iterations (1-based) that search the worst-fitting late_rescue_frac of the particles
                                    # over all orientations at 12 A (abinitio.LATE_RESCUE_RES) with
                                    # +-6 A shifts, polish the 16 best and decide at the CURRENT resolution (the rescues
                                    # above decide at >= 8 A, where close views tie). (7,) at share 0.5, 12 A, from the
                                    # start map, map-model band vs no late rescue: HCN1 0.627
                                    # -> 0.639 (102 -> 126 s), CB1 0.590 -> 0.600 (190 -> 222 s), T20S 0.624 -> 0.627,
                                    # beta-gal 4.4k 0.5292 -> 0.5295, INX-6 0.475 -> 0.481 (193 -> 270 s; share 1
                                    # 0.484, 302 s). Empty: none, except a start from a map alone with
                                    # late_rescue_auto (MAP_START_LATE_RESCUE).
                                    # The search at 8 A instead of 12 A:
                                    # From the same start, map-model band / within 3 deg of cryoSPARC: HCN1 + rescue
                                    # 2/4/6 0.573 / 0.685 -> (6, 8) 0.586 / 0.734 (724 vs 201 s), (5, 7, 8, 9) 0.590 / 0.747
                                    # (1243 s), (5, 7, 8, 9) at frac 0.3 0.586 / 0.719 (519 s), uniform 0.468 -> 0.501;
                                    # CB1 0.428 -> 0.450, uniform 0.366 -> 0.380 (CC_mask 0.791 -> 0.771); beta-gal 153k D2
                                    # 0.8411 -> 0.8406 (converged; 36 min per rescue at frac 1). 12 A is used for its lower cost.
    late_rescue_frac: float = 1.0   # ... share of the worst-fitting particles each late rescue searches (0: none)
    late_rescue_auto: bool = False  # on: late_rescue_iters empty and a start from a map alone (no poses job, not
                                    # helical) runs late rescues at MAP_START_LATE_RESCUE (5, 7); refinements from poses
                                    # have none. Off by default (owner): they add a median +0.006 map-model FSC (min
                                    # +0.001; the soft final iteration +0.014) at 1.4-3.1x the job's time - 153k
                                    # beta-gal on an RTX PRO 4000 Blackwell 1,392 s vs cryoSPARC 374 s with them
    rescue_topk: int = 16           # ... > 1: keep this many distinct best (orientation, shift) hypotheses of the search,
                                    # polish each at ~12 A, the best 3 at ~8 A (the likelihood picks the right pose of a
                                    # misassigned particle more often at 10 A than on the coarse grid);
                                    # 1: the single best of a search on a 3 A shift grid (2.3x slower)
    rebalance: float = 0.0          # EXPERIMENTAL: reconstructions weight each particle by (median view density /
                                    # its view's) ** this (0 off, 0.5 square root, 1 full). Measured worse than off: at
                                    # noise 5 on 80 % one view cc to the truth 0.889 -> 0.871 while cFAR rose 0.31 ->
                                    # 0.51 (docs/preferred-orientation.md)
    anti_trap: float = 0.0          # EXPERIMENTAL: a prior against poses in crowded views in the search (0 off, 0.5-2).
                                    # Simulated biased views: poses > 10 deg off the truth 0.22 % -> 6 % (0.5) / 10 % (1)
    refocus_a: float = 0.0          # EXPERIMENTAL compact box (A; 0 off; engine Params.refocus_a):
    #                                 the extracted images are multiplied by their CTF, then cut to this box and
    #                                 whitened, so the signal the CTF spreads beyond a compact box stays; the 3D box
    #                                 is the compact one. Refined 12 iterations from the same start, map-model FSC
    #                                 (extracted box / compact refocused / compact plain cut): HCN1 333 -> 208 A,
    #                                 4.0-3.6 A 0.423 / 0.448 / 0.180 (14 / 5 / 5 s); CB1 248 -> 182 A 0.460 / 0.466
    #                                 / 0.125; beta-gal 319 -> 239 A, 3.2-2.9 A 0.474 / 0.476 / 0.442. At least ~1.2 x
    #                                 the particle (the window is flat to 0.85 of the box radius and not centred on
    #                                 the particle). Not helical, not with ewald
    membrane: str = "auto"          # a micelle, nanodisc or flexible domain: "auto" measures it in the run - the first
                                    # iteration finer than MEMBRANE_AT_A (6 A) with a solvent mask, in EACH HALF's own
                                    # map the share of the mask whose signal fraction (localreg.half_evidence: the mean
                                    # local gain of the bands between 2 x res and res) is below 0.25; a half at or above
                                    # MEMBRANE_THRESHOLD (20 %) takes, for itself alone, local_reg_mask_floor 0.6 (the
                                    # graded alignment mask of its reference) and align_res_factor 2 (its particles
                                    # searched, and inserted, in the wider band) for the rest of the run - the other
                                    # half's map never enters that decision.
                                    # When the halves decide differently each half keeps its own band (the local search
                                    # then runs once per half: about twice its time). "on" sets both from the start,
                                    # "off" neither. Only settings left at their defaults change (a value the user set
                                    # wins); without local_reg the band alone; the summary's `membrane` says what each
                                    # half measured and decided. The numbers below were measured with one decision
                                    # from the two halves' averaged fractions (where both halves detect, as on these
                                    # five sets, the per-half rule gives the same settings).
                                    # Measured (five public data sets, defaults with local_reg; share at the
                                    # decision): HCN1 27.5 % at 5.5 A, CB1 29.9 % at 5.6 A, INX-6 (nanodisc) 30.3 % at
                                    # 5.4 A - detected; beta-gal 2.6 % at 4.6 A, T20S 0.0 % at 5.1 A - not (soluble
                                    # maps stayed <= 16.4 % at every iteration to 3 A, the membrane ones rose to
                                    # 47-62 %). Map-model band mean, local_reg alone / auto / both settings from the
                                    # start (seconds): HCN1 0.641 / 0.669 / 0.682 (74 / 103 / 134 s), CB1 0.579 / 0.590
                                    # / 0.597 (102 / 190 / 229), INX-6 0.474 / 0.475 / 0.473 (143 / 194 / 194),
                                    # beta-gal 0.529 / 0.529 (24 / 26), T20S 0.624 / 0.624 (55 / 57). Each part alone
                                    # from the start: HCN1 floor 0.668, band 0.661; CB1 floor 0.578, band 0.598
    membrane_mask_band: float = 0.0     # ... > 0: what the graded mask membrane auto / on turns on removes is added back
                                    # through a Gaussian low-pass with amplitude 1/2 at 1 / (this x res) (a roll-off,
                                    # not a cutoff; abinitio.graded_reference), so a micelle keeps part of its
                                    # low-resolution outline in the alignment. 0: the weight at every frequency. Data-
                                    # dependent, so off (band-1 map-model, 0 -> 2):
                                    # a2a (EMPIAR-10309, from a 30 A start) 0.265 / 0.269 / 0.277 -> 0.313 / 0.303 /
                                    # 0.319 over three seeds (particles > 30 deg from the deposited poses 41 -> 29 %);
                                    # development TMEM16F in digitonin 0.554 -> 0.541 (one seed); held out: the 26S
                                    # proteasome 0.560 -> 0.544, CNGA1 and RNA polymerase unchanged, the regression
                                    # guard's HCN1 0.690 -> 0.680, CB1 0.609 -> 0.610, INX-6 0.480 -> 0.481
    anisotropic_sharpen: bool = False  # EXPERIMENTAL: sharpening filtered cone by cone from the directional FSC.
                                    # Neutral to worse against the truth (NMSE 0.0110 -> 0.0119 at B -100)
    align_symmetry: bool = True     # sym differs from the start job's: first rotate the map and the poses so the
                                    # group's axes (n-fold on z, 2-fold on x) lie on the map's (symalign.py); the
                                    # symmetry itself is the user's choice, the scores say how well it holds
    symmetry_check: bool = True     # with align_symmetry: first move the start map's symmetry centre to the box centre
                                    # (poses' shifts with it). If an axis fails its control (symalign.holds), run two
                                    # iterations without symmetry, then impose the group in that map's best frame.
                                    # Warn if the axes still fail. Off: rotation only - C1 class maps 4.6 - 8.5 px off
                                    # centre (T20S picks) refined in D7 to 3.9 - 4.2 A against 2.7 A
    sym_relax: bool = False         # symmetry relaxation in this refinement: after the n_iter iterations with sym imposed,
                                    # relax_iters more reconstruct with relax_to only while each local search also
                                    # covers every copy A S of the pose under sym (one per coset of relax_to), so a part
                                    # that breaks the symmetry (a changed subunit, a bound protein) takes each particle
                                    # to the copy that fits it (RELION --relax_sym, cryoSPARC's symmetry relaxation).
                                    # Each half breaks the symmetry on its own; after every relaxed iteration half 2 is
                                    # turned into half 1's frame by the copy under which they agree best on the shells
                                    # coarser than res_start (what their common start already shared). The relaxed maps
                                    # are the job's; costs |sym| / |relax_to| x the local search in those iterations.
                                    # Off: sym throughout
    relax_iters: int = 6            # ... the relaxed iterations (cryoSPARC suggests 5 - 10 extra passes)
    relax_to: str = "C1"            # ... the subgroup of sym kept in the relaxed maps (C1: none; e.g. C2 of D2, the
                                    # 2-fold about z in RELION's frame)
    helical_relax_k: int = 0        # helical sub-symmetry relaxation: after the helical refinement, relax_iters more
                                    # iterations impose only the screw (k rise, k twist) - every k-th subunit alike -
                                    # while each segment is scored at its k registers (the screw moves by 0 .. k-1
                                    # subunits) and takes the one its filament's segments agree on; shows what
                                    # alternates along the helix (alternating conformations, a seam, a register).
                                    # Half 2 is moved to half 1's register on the shells coarser than res_start. 0: off
    helical_relax_vote: str = "filament"  # ... "filament": the registers of a filament's segments tied by their
                                    # spacing (one choice per filament); "segment": each segment its own best
    relax_folds: int = -1           # sym_relax / helical_relax_k: from the second relaxed iteration each particle's copy
                                    # (each segment's register) is chosen against references made without its fold of the
                                    # particles (this many folds; helical: folds by filament), so its own noise in the
                                    # reference cannot hold it where it was first put (Class3D's loo_folds); 0: off; -1:
                                    # auto = 4 for helical_relax_k, off for sym_relax. Simulated helix with every 2nd
                                    # subunit marked (800 segments, 40 filaments): alternation kept 0.755 -> 0.986
                                    # (filament vote), 0.564 -> 0.956 (per segment), ~2x the relaxed time; too weak a
                                    # mark stays lost (0.24 -> 0.28). Point groups gained nothing (pseudo-C4 1.00 either
                                    # way, 3 runs each; icosahedral portal I -> C5 0.998 - 0.999 in 3 of 4 runs, 0.44 in
                                    # one, against 4 of 4 without)
    search_new: bool = False        # particles of the particles job without any pose in the poses job join, each first
                                    # searching all orientations against the reference at global_res_a; the others start
                                    # from their poses. False: they are left out. (A live session's grown selection:
                                    # restarting every particle from the map at 30 A diverged on INX-6, 6.7 -> 12.3 A)
                                    # Set True when made on the poses of an InitialModel that drew max_particles of its
                                    # input at random, unless given (jobinputs.apply / drawn_from), or on one still to
                                    # run on a job still to run (apply / _pending_model_input). At an InitialModel's
                                    # poses with its images job as particles, only the particles the model was given
                                    # join when that was a subset (a capped draw, a refinement's particles, classes;
                                    # summary input_record: jobinputs.model_input_scope) - its whole input, so the
                                    # particles it removed as duplicates come back searching first
    helix: int = 0                  # a HelicalSymmetry (or older HelicalIndex / Scan / Search) job whose chosen
                                    # helical symmetry fills the helical rise, twist and point group below (the `helix` input; 0: none - typed by hand)
    helical_rise_a: float = 0.0     # helical refinement (filament segments): the rise per subunit (A); 0: off. The map's z
                                    # axis is the helical axis; the screw symmetry is imposed on each half map every
                                    # iteration (helical.py), poses kept within the priors below
    helical_twist_deg: float = 0.0  # ... the twist per subunit (deg; > 0 right-handed, RELION's sign). It fixes the hand:
                                    # a start map of the other hand (ab initio's is arbitrary) is mirrored
    helical_sym: str = "C1"         # ... point group about the helical axis (Cn, Dn); sym stays C1
    helical_z_percentage: float = 0.3   # ... central part of the box the symmetry is imposed from, also the
                                    # length of the FSC / final-map mask
    helical_outer_a: float = 0.0    # ... the filament's outer diameter (A) for the cylinder masks (0: the Pick job's
                                    # filament width, else the particle diameter)
    helical_search: bool = False    # ... refine the rise and twist every iteration:
                                    # after each reconstruction a search about the last values (+-2 % / +-1 deg, coarse to
                                    # fine) within the bounds below, on the mean of the halves while they are joined
                                    # (lattice / cylinder starts), then each half on its own unsymmetrised map; the values
                                    # found are imposed and aligned to in the next iteration. On in every helical preset
                                    # and the pages' Refine3D / Use in refinement / Lattice start (off by default here, so
                                    # that a helical form left without a rise is still flagged)
    helical_rise_min_a: float = 0.0     # ... the rise search's bounds for the whole run (A)
    helical_rise_max_a: float = 0.0     # 0: the start's rise -3 % / +3 % (helical.BOUND_RISE_FRAC)
    helical_twist_min_deg: float = 0.0  # ... the twist search's bounds (deg); both
    helical_twist_max_deg: float = 0.0  # 0: the start's twist -3 / +3 deg (helical.BOUND_TWIST_DEG). One at 0 beside a
                                    # given one: its default, but never past 0 deg (0 is then the bound: the twist
                                    # keeps its hand). A result on a bound is warned about: the optimum may be beyond it
    helical_tilt_range_deg: float = 15.0    # ... tilt within 90 +- this
    helical_psi_range_deg: float = 10.0     # ... the filament's direction within this of its traced direction (psi prior)
    helical_shift_a: float = 5.0    # ... shift across the axis within this of the start (A); along it, +-rise / 2
    helical_start: str = "map"      # ... "map": the reference's map (a C1 refinement or ab initio), its axis put on z by
                                    # symmetry correlation and its poses moved with it; "lattice": no reference - a
                                    # cylinder carrying the helical lattice (helical.lattice_map), every segment
                                    # searched within the priors in iterations 1 .. max(global_iters, 5,
                                    # helical_lock_iters + 2): 10 at the defaults (TMV, 19,105 segments: EMD-55006
                                    # FSC 0.984 / 0.979 at 4 A for the two hands, as from the C1 poses 0.986 - 0.988);
                                    # "cylinder": the same from a featureless cylinder, the halves joined at first
                                    # (helical_lock_iters): no map goes in (TMV 0.989 / 0.985; without the join 29.9 A;
                                    # records/benchmarks/tierc-r74-helical-starts.md). MAVS (91,845 segments): 3.88 A
                                    # from the cylinder (records/benchmarks/helical-rerun.md)
    helical_lock_iters: int = 8     # ... from a cylinder or the lattice: the first iterations both halves align to their
                                    # mean (12 A: 1622 s; 8 A: the same map, 4236 s); independent from
                                    # then on. 0 = independent from the start. Lattice
                                    # start, MAVS: without it 2 of 5 runs stuck at 23 A, on sets that reach 3.83 / 3.98 A
                                    # with it. TMV, 11,582 segments, FSC vs EMD-55006 at 4 A: cylinder 0.06 -> 0.83, twice (17 A -> 3.65 A), lattice
                                    # 0.815 -> 0.825 (n_iter 15 -> 22, 165 -> 335 s)
    helical_lock_res_a: float = 12.0   # ... the resolution of that joint reference (A)
    helical_start_seed: int = 0     # ... from a cylinder or the lattice: the random start of the segments' rotations
                                    # (the first of helical_start_seeds). TMV right from 7 of 7 single starts (0.83 - 0.86
                                    # at 4 A), lattice 4 of 4
    helical_start_seeds: int = 0    # ... from a cylinder or the lattice: this many random starts (helical_start_seed,
                                    # + 1, ...), each run through the joined iterations alone; the one whose segments fit
                                    # their projections best (mean normalised fit) goes on to the end (refine_particles
                                    # seed_starts). 0 = 3 from a cylinder, 1 from the lattice. Synthetic filament:
                                    # one cylinder start wrong 5 of 24 seeds (FSC to the
                                    # truth 0.20 - 0.25, mean fit 0.637 - 0.681 vs 0.729 - 0.734 right), lattice 0 of 24;
                                    # 3 consecutive seeds: 8 of 8 right. Longer (12) or finer (8 A) joined phases kept 5
                                    # / 4 of 24 wrong, 16 A 14 of 24. TMV 14,071 segments: 3 starts agree (FSC 0.99 to
                                    # 12 A), EMD FSC at 4 A 0.836 / 0.824 (seeds 0-2 / 3-5) vs 0.852 for one, 740 - 860 vs 282 s
                                    # (RTX PRO 4000)
    helical_candidates: str = ""    # ... from the lattice (or a cylinder): several symmetries to decide among, "rise /
                                    # twist [/ sym]; ..." (A, deg; helical_rise_a / helical_twist_deg is the first).
                                    # Each is refined in a trial from its own lattice start (at most
                                    # HELICAL_TRIAL_SEGMENTS segments, the run's iterations), and the run goes on with
                                    # the one whose segments fit their projections clearly best (choose_candidate; the
                                    # first given when the fits are alike). A wrong screw of the same pitch keeps a good
                                    # half-map resolution: TMV, the layer-line index's first lattice 1.3696 A / 21.604
                                    # deg (50 subunits in 3 turns) read 3.65 A, FSC to EMD-55006 0.10; the trials' mean
                                    # fits 0.281 / 0.309 / 0.281 took the true 49 / 3 lattice (the index's second). The
                                    # search's route (helsearch.queue_then) fills it with the index's leading lattices
    helical_register: bool = False  # ... every iteration each segment is also scored at the lattice phase (where on the
                                    # helix it sits) its neighbours along the filament predict, and moved there when that
                                    # fits better (a segment stuck a few subunits out of register)
    helical_sigma_tilt_deg: float = 0.0   # ... Gaussian priors (0: none; the ranges above stay hard limits): tilt
                                    # about 90 ...
    helical_sigma_psi_deg: float = 0.0    # ... the direction about the traced one ...
    helical_sigma_shift_a: float = 0.0    # ... the shift across the axis about the start
    helical_smooth: bool = False    # ... the priors centred on each segment's neighbours along its filament (their tilt,
                                    # direction, shift across) instead
    helical_sigma_phase_deg: float = 0.0  # ... with helical_smooth: the lattice phase about the neighbours' prediction

    @classmethod
    def renamed(cls, values: dict) -> dict:
        """nu retired (nu_renamed); global_method "bounded" is the beam search's earlier name."""
        v = nu_renamed(values)
        if str(v.get("global_method", "")).strip().lower() == "bounded":
            v["global_method"] = "beam"
        return v

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Version 1: nu retired. Before version 4 no large_set (off); before 5 min_step_deg was a number (0.5 by
        default); before 10 a search from a map started at 30 A (search_res_elements 0). Version 2 had no
        anneal_policy: without annealing it does not matter (2); with it the parameters alone do not tell (0:
        migrate_job reads the job's runs, else the job asks for a choice)."""
        params = nu_renamed(params) if from_version < 2 else dict(params)
        if from_version < 4 and "large_set" not in params:
            params["large_set"] = "off"
        if from_version < 5 and "min_step_deg" not in params:
            params["min_step_deg"] = 0.5
        if from_version < 6:
            params.setdefault("particle_weights", False)
        if from_version < 7 and params.get("particle_weights"):   # (only a job with weights on uses it)
            params.setdefault("particle_weights_from_a", 8.0)
        if from_version < 10:
            params.setdefault("search_res_elements", 0.0)
        if from_version < 3 and "anneal_policy" not in params:
            params["anneal_policy"] = 0 if int(params.get("anneal_iters", 0) or 0) > 0 else annealmarg_policy()
        return params

    @classmethod
    def migrate_job(cls, job, params: dict, from_version: int) -> dict:
        """migrate, then an unknown anneal_policy from the code the job's runs recorded (anneal_policy_of_runs)."""
        params = cls.migrate(params, from_version)
        if params.get("anneal_policy") == 0 and getattr(job, "root", None):
            params["anneal_policy"] = anneal_policy_of_runs(job)
        return params


def annealmarg_policy() -> int:
    from .annealmarg import POLICY
    return POLICY


def _commit_holds(commit: str, ancestor: str) -> bool | None:
    """Whether commit holds ancestor (git merge-base --is-ancestor in this install's checkout); None: not known (no
    checkout this account owns, a commit it does not have, no git)."""
    try:
        from . import selfupdate as su
        inst = su.install()
        if inst.get("kind") != "checkout" or not inst.get("owner_ok"):
            return None
        code, _, _ = su._git(inst["root"], "merge-base", "--is-ancestor", ancestor, commit)
        return {0: True, 1: False}.get(code)
    except Exception:                                   # noqa: BLE001 - not known
        return None


def anneal_policy_of_runs(job) -> int:
    """The annealing policy a Refine3D stored before settings version 3 ran with: from the code commit of each of its
    runs (the audit trail's job.started entries, their code.commit; without any, the commit in its run logs' version
    lines). A commit holding annealmarg.POLICY_COMMIT: 2; one before it: 1; 0 (not known) when there is no run, a run
    on a checkout with local changes (or not known to be clean), a commit not known here, or runs on both sides."""
    import glob
    from .annealmarg import POLICY_COMMIT
    runs = []
    try:
        from . import audit
        from .project import Project
        prj = Project(job.root, sync_maps=False)
        for e in audit.entries(prj, job=int(job.id), action="job.started"):
            code = (e.get("details") or {}).get("code") or {}
            runs.append((str(code.get("commit") or ""), code.get("dirty") is False))
    except Exception:                                   # noqa: BLE001 - no audit trail: the run logs
        runs = []
    if not runs:
        for f in sorted(glob.glob(os.path.join(job.path, "j*_run.log"))):
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    head = fh.read(4096)
            except OSError:
                continue
            for m in re.finditer(r"Celeris [^,\n]*, commit ([0-9a-f]{7,40}) ", head):
                runs.append((m.group(1), True))         # (a run log's version line says nothing of local changes)
    pol = set()
    for commit, clean in runs:
        holds = _commit_holds(commit, POLICY_COMMIT) if commit and clean else None
        if holds is None:
            return 0
        pol.add(2 if holds else 1)
    return pol.pop() if len(pol) == 1 else 0


def pin_anneal_policy(project, job) -> int | None:
    """A Refine3D stored before settings version 3 with annealing: the policy its runs had written into its parameters
    (before a new run records other code, or a restart clears its run log). Returns the policy written, else None."""
    if job.type != "Refine3D" or "anneal_policy" in job.params \
            or int(job.params.get("settings_version", 1)) >= Refine3DSettings.VERSION:
        return None
    from .jobspec import settings_of
    pol = int(settings_of(job, Refine3DSettings).anneal_policy)
    if pol:
        project.update_params(job, anneal_policy=pol)
        return pol
    return None


def _noise_groups(src, img, mode: str, log=print):
    """Refine3D noise_groups: each row's micrograph (from the source's rlnMicrographName), or None (off / not known)."""
    if str(mode or "off").lower() != "micrograph":
        return None
    import pandas as pd
    parts = getattr(src, "parts", None)
    if parts is None or "rlnMicrographName" not in parts.columns:
        log("[3d] noise_groups micrograph: the particles have no micrograph names - one global noise spectrum")
        return None
    return pd.factorize(parts["rlnMicrographName"].to_numpy()[np.asarray(img)])[0]


# Refine3D `membrane`: the settings a micelle / nanodisc / flexible particle gets (each only where the job left its
# own setting at the default), and the auto decision's rule (abinitio.refine_particles membrane_auto, localreg
# membrane_evidence). Numbers at Refine3DSettings.membrane.
MEMBRANE_APPLY = dict(mask_floor=0.6, align_factor=2.0)     # "on": both halves; "auto": each half that detects
MEMBRANE_AT_A = 6.0             # the decision: the first iteration finer than this with a solvent mask
MEMBRANE_KEY = "low_signal_pct"     # ... the share of the mask whose signal fraction is below 0.25
MEMBRANE_THRESHOLD = 20.0       # ... at or above this (%): detected


def membrane_args(s, core_args: dict, helical: bool = False) -> tuple:
    """(refine_particles' membrane_auto or None, the summary record) for a Refine3D's `membrane` setting; "on" puts
    the membrane settings into core_args at once. Each of MEMBRANE_APPLY only where the job's own setting is its
    default (local_reg_mask_floor 1, align_res_factor 1): a value the user set wins. "on": the floor and the band for
    both halves (with local_reg off only the band acts). "auto": each half decides from its own map and takes the floor
    (and membrane_mask_band; with local_reg) and the wider band for itself alone - its own reference, alignment band and
    reconstruction band.
    CELERIS_MEMBRANE_PROBE=1: measure and log every iteration, apply nothing (scripts)."""
    mode = str(getattr(s, "membrane", "off") or "off").strip().lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"membrane must be auto, on or off (got {mode!r})")
    lro = core_args.get("local_reg_opts") or {}
    apply = {}
    rec = dict(mode=mode)
    band = float(getattr(s, "membrane_mask_band", 0.0) or 0.0)
    if float(lro.get("mask_floor", 1.0)) == 1.0:
        apply["mask_floor"] = MEMBRANE_APPLY["mask_floor"]
        # membrane_mask_band shapes the graded reference, which only the local regularisation makes: recorded as
        # applied only where it acts
        if band > 0 and core_args.get("local_reg"):
            apply["mask_band"] = band
        elif band > 0:
            rec["mask_band_unused"] = "local_reg off: no graded reference is made, membrane_mask_band has no effect"
    elif band > 0:
        rec["mask_band_unused"] = "local_reg_mask_floor set in this job: membrane adds no graded mask of its own"
    if float(core_args.get("align_factor", 1.0)) == 1.0:
        apply["align_factor"] = MEMBRANE_APPLY["align_factor"]
    if mode == "off":
        return None, dict(mode=mode)
    if helical:
        return None, dict(mode=mode, detected=None, why="helical refinement: not used")
    if os.environ.get("CELERIS_MEMBRANE_PROBE") == "1":
        return dict(probe=True, at_a=50.0, key=MEMBRANE_KEY, threshold=MEMBRANE_THRESHOLD, apply={}), dict(rec, probe=True)
    if not apply:
        return None, dict(rec, detected=None, why="the membrane settings are set in this job already")
    if mode == "on":
        if "mask_floor" in apply:
            core_args["local_reg_opts"] = dict(lro, mask_floor=apply["mask_floor"],
                                               **({"mask_band": apply["mask_band"]} if "mask_band" in apply else {}))
        if "align_factor" in apply:
            core_args["align_factor"] = apply["align_factor"]
        return None, dict(rec, detected=None, applied=apply, why="membrane on: the user's choice")
    # auto: each half decides from its own map and applies the decision to itself only - its graded alignment mask
    # (local_reg's) and its alignment / reconstruction band (refine_particles: each half searched and inserted in its
    # own band). Without local_reg no graded mask is made: the band alone.
    if not core_args.get("local_reg") and ("mask_floor" in apply or "mask_band" in apply):
        apply = {k: v for k, v in apply.items() if k not in ("mask_floor", "mask_band")}
        rec["mask_floor_unused"] = "local_reg off: no graded alignment mask is made"
        if not apply:
            return None, dict(rec, detected=None, why="local_reg off and align_res_factor set in this job: nothing "
                                                      "for the membrane check to change")
    auto = dict(at_a=MEMBRANE_AT_A, key=MEMBRANE_KEY, threshold=MEMBRANE_THRESHOLD, apply=apply)
    if int(os.environ.get("CELERIS_MEMBRANE_SETTLE") or 0) > 0:  # (research) in an annealed run the graded mask waits for
        auto["settle"] = int(os.environ["CELERIS_MEMBRANE_SETTLE"])     # the last annealed iteration, and this many
        auto["settle_mask"] = os.environ.get("CELERIS_MEMBRANE_SETTLE_MASK", "1") != "0"    # follow (0: without it)
    return auto, rec


def local_reg_used(s, mem_rec: dict) -> dict:
    """The local regularisation settings the run used, for its summary: the job's, with what membrane applied (auto,
    one half detected: the floor of each half - the job's own where that half did not detect)."""
    app_ = mem_rec.get("applied") or {}
    used = dict(local_reg_opts(s), **{k_: app_[k_] for k_ in ("mask_floor", "mask_band") if k_ in app_})
    if mem_rec.get("detected_halves") and "mask_floor" in app_ and not all(mem_rec["detected_halves"]):
        used["mask_floor"] = [float(app_["mask_floor"]) if d_ else float(local_reg_opts(s)["mask_floor"])
                              for d_ in mem_rec["detected_halves"]]
    return used


def mask_band_record(rec: dict, n_graded) -> dict:
    """The membrane record after the run: mask_band stays under applied only when the engine built graded references
    with it (refine_particles.last_graded_band, a count); with none it is moved to mask_band_unused."""
    if "mask_band" in (rec.get("applied") or {}):
        rec["graded_references"] = n = int(n_graded or 0)
        if not n:
            rec["mask_band_unused"] = ("no graded reference was built (no local-regularisation iteration after the "
                                       "membrane decision): membrane_mask_band had no effect")
            rec["applied"] = {k: v for k, v in rec["applied"].items() if k != "mask_band"}
    return rec


def local_reg_opts(s) -> dict:
    """localreg.local_regularise's keyword arguments from a job's local_reg_* settings."""
    return dict(window=float(getattr(s, "local_reg_window", 1.0)), power=float(getattr(s, "local_reg_power", 1.0)),
                kappa=float(getattr(s, "local_reg_kappa", 3.0)), rho_max=float(getattr(s, "local_reg_rho_max", 20.0)),
                noise=str(getattr(s, "local_reg_noise", "fsc")), stats=str(getattr(s, "local_reg_stats", "raw")),
                gain=str(getattr(s, "local_reg_gain", "wiener")), mask_floor=float(getattr(s, "local_reg_mask_floor", 1.0)))


def local_reg_summary(job, rp, apix: float, opts: dict) -> dict:
    """The summary entry of a refinement with local_reg: the iterations it regularised, the last statistics, and the
    last local resolution map written as local_reg_res.mrc (A, mean of the halves)."""
    from . import abinitio as ab
    its = [row["it"] for row in rp.last_history if "local_reg" in row]
    out = dict(iterations=its, **opts)
    if rp.last_lr is not None:
        out.update({k: rp.last_lr[k] for k in ("p05_a", "median_a", "p95_a", "at_global_pct", "coarse_pct", "halves_r")})
    if rp.last_lr_map is not None:
        ab._save_mrc(job.out("local_reg_res.mrc"), rp.last_lr_map.float(), apix)
    return out


def memory_fallback_summary(summ: dict, fallbacks) -> dict:
    """A refinement that ran out of GPU memory and went on with a smaller footprint (refine_particles'
    last_memory_fallback, copied right after the call): summary key memory_fallback (one entry per step: iteration,
    where, memory allowed, pad before, step, the error's first line) and a warning - pad 1 is a measured trade-off
    (gridding-corrected, a little less accurate away from the box centre: HCN1 map-model 0.004 - 0.013 lower), so runs
    to be compared should have the same padding. Unchanged when there was none."""
    fb = [{k: v for k, v in f.items() if k != "iteration_text"} for f in (fallbacks or ())]
    if not fb:
        return summ
    summ["memory_fallback"] = fb
    steps = ", ".join(dict.fromkeys(str(f["step"]) for f in fb))
    first = fb[0]
    it = first["iteration"]
    where = f"iteration {it}" if isinstance(it, int) else ("the final reconstruction" if it == "final" else f"the {it}")
    summ.setdefault("warnings", []).append(
        f"ran out of GPU memory ({first['allowed']}) in {where} and continued with a smaller footprint: {steps}. For "
        f"the default footprint free the GPU, raise CELERIS_VRAM_GB or set max_res_a (a smaller working box); compare "
        f"runs at the same padding")
    return summ


# Refine3D / Reconstruct / LocalRefine settings version 1 -> 2: adaptive local filtering retired (nu -> local_reg)
NU_RETIRED = ("nu", "nu_strict", "nu_objective", "nu_bypass", "nu_bypass_z", "nu_bypass_judge", "nu_mode", "nu_weighted",
              "nu_fsc_weight", "nu_awf", "nu_ratio", "nu_order", "nu_shift", "ref_denmod_order", "ref_denmod_nu_shift",
              # local_reg_directional: the references weighted per Fourier voxel by its cone's FSC over
              # the global one; measured neutral and removed - old jobs' params
              # carrying it load (settings_of ignores it) and rerun / coerce drop it here
              "local_reg_directional")


def nu_renamed(values: dict) -> dict:
    """Settings of version 1 (jobs, presets, scripts): nu True -> local_reg True (unless given), every nu_*
    and the nu-only ref_denmod_* settings dropped (and the removed local_reg_directional)."""
    v = dict(values)
    nu = v.pop("nu", None)
    if nu not in (None, False, 0, "", "false", "False", "no", "off"):
        v.setdefault("local_reg", True)
    elif nu is not None:
        # an old job made with nu off ran without local filtering: it keeps that although local_reg is on by
        # default (an old job reruns with the model it was made with)
        v.setdefault("local_reg", False)
    for k in NU_RETIRED:
        v.pop(k, None)
    return v


def _ref_denmod_prior(s, log=print):
    """Refine3D ref_denmod: the refine_particles ref_prior hook that density-modifies the alignment references (None:
    off)."""
    if not getattr(s, "ref_denmod", False):
        return None
    from .denmod import reference_prior
    return reference_prior(from_a=s.ref_denmod_from_a, stage="half", strength=s.ref_denmod_strength, log=log)


def refocus_refusal(s) -> None:
    """refocus_a's settings-only refusals (session_3d makes the same ones at run, after duplicate removal): not for a
    helix, not with the Ewald correction. Refine3D (check_refine3d) and Reconstruct (reconstruct_job)."""
    if float(getattr(s, "refocus_a", 0) or 0) <= 0:
        return
    from .jobspec import refuse
    if float(getattr(s, "helical_rise_a", 0) or 0) > 0:
        refuse("refocus_a: not for helical refinements (a filament is not confined to the compact box) - set "
               "refocus_a 0")
    if str(getattr(s, "ewald", "off")).lower() not in ("off", "", "0"):
        refuse("refocus_a: not together with the Ewald sphere correction (ewald off)")


def regulariser_refusal(s) -> None:
    """Any regulariser but "fixed": the sampling-aware Wiener term (measured from both halves' voxels) was removed -
    refused (Refine3D, LocalRefine, Reconstruct and the queued-settings change)."""
    from .jobspec import refuse
    if str(getattr(s, "regulariser", "fixed") or "fixed").strip().lower() != "fixed":
        refuse(f"regulariser {getattr(s, 'regulariser')!r}: only \"fixed\" (the sampling-aware Wiener term, measured "
               f"from both halves' voxels, was removed)")


def relax_frame(sym: str, relax_to: str = "C1"):
    """None when relax_to's operators are all among sym's (RELION's frame: Cn about z, the Dn 2-fold about x); else,
    for relax_to Cn, (R, axis): the n-fold axis of sym nearest z (an axis whose order n divides; z component >= 0) and
    the rotation R with R axis = z - the relaxed maps are turned by R and poses A become A R^T, so the relaxed map is
    in the Cn frame (I -> C5 from I or I1, I / O -> C3). Refused: no such axis, or a relax_to other than Cn."""
    import re
    from . import abinitio as ab
    G = ab.symmetry_ops(sym).double()
    H = ab.symmetry_ops(relax_to).double()
    if all(bool(((G - h[None]).abs().amax((1, 2)) < 1e-4).any()) for h in H):
        return None
    m = re.fullmatch(r"C(\d+)", str(relax_to).strip().upper())
    from .subparticles import rotation_to_z, symmetry_axes
    axes = [(w, k) for w, k in symmetry_axes(sym) if m and k % int(m.group(1)) == 0]
    if not axes:
        raise ValueError(f"relax_to {relax_to} is not a subgroup of {sym}: give C1, or Cn for an n-fold axis {sym} has "
                         f"(a Dn subgroup must have its axes in RELION's frame)")
    w = max(axes, key=lambda x: abs(float(x[0][2])))[0]
    w = w if w[2] >= 0 else -w
    R = torch.as_tensor(rotation_to_z(w), dtype=torch.float64)
    return R, np.asarray(w, np.float64)


def relax_copies(sym: str, relax_to: str = "C1", R: torch.Tensor | None = None) -> torch.Tensor:
    """The copies a relaxed search covers: one operator of sym per left coset S H of H = relax_to (poses A S and A S h
    project the same map with H's symmetry), the identity first, (k, 3, 3); with R (relax_frame) sym's operators in
    the turned frame, R S R^T. Refused: relax_to not a subgroup of sym there (e.g. a 2-fold about x is not in C4)."""
    from . import abinitio as ab
    G = ab.symmetry_ops(sym).double()
    if R is not None:
        G = R.double() @ G @ R.double().T
    H = ab.symmetry_ops(relax_to).double()

    def member(M, X):
        return bool(((X - M[None]).abs().amax((1, 2)) < 1e-4).any())
    if not all(member(h, G) for h in H):
        raise ValueError(f"relax_to {relax_to} is not a subgroup of {sym} in RELION's frame (Cn about z, the Dn 2-fold "
                         "about x): give C1 or a group whose operators are all among sym's")
    reps = []
    for g in G:
        if not any(member(r.T @ g, H) for r in reps):
            reps.append(g)
    return torch.stack(reps).float()


LOCATE_CLEAR = 1.3         # sym_relax to C_n: the axis found carries this many times the median axis' asymmetric
                           # share at least, or the log says no axis stood out (simulated icosahedral portal: 2.0 - 2.5
                           # where the portal was found, 1.04 where it was not)
RELAX_SHARED_MIN = 0.1     # sym_relax / helical_relax_k: below this (the halves' asymmetric / alternating parts correlated
                           # in their own copy less through the other copies) the job warns that the relaxation found
                           # nothing the halves share: a true D2 particle (4,452 images) 0.001, a true helix (a rod
                           # virus, 13,186 segments) 0.06 (0.45 in register - shared resampling - and 0.40 one subunit
                           # apart); simulated pseudo-C4 1.16, alternating helix 1.18 / 0.08 (strong / too weak a mark)


def relaxed_pass(clf, idx, A, t, vols, res, s, sym: str, res0: float, core_args: dict, *, box: int, box_a: float,
                 solvent_mask, large: dict, ewald, membrane_auto, log=print):
    """Refine3D sym_relax: relax_iters more iterations from the sym refinement's half maps and poses, reconstructing
    with relax_to only, every local search also over each copy A S (relax_copies), half 2 turned into half 1's frame
    after each on the shells coarser than res0 (refine_particles relax_register_res). Returns refine_particles'
    results and the record: the groups, copies, iterations, the symmetric pass's resolution and seconds, and
    asymmetry - how well the halves agree on what breaks the symmetry (abinitio.asymmetric_agreement: each half minus
    its average over the copies, correlated) over every shell to the final resolution, and over the shells finer than
    the registration compared (what each half found alone)."""
    from . import abinitio as ab
    from .viewlimit import from_settings as view_limit_of
    to_ = str(s.relax_to or "C1").strip().upper()
    hist0 = list(ab.refine_particles.last_history or [])
    rep0 = ab.refine_particles.last_res_reported
    half = ab.refine_particles.last_half
    step = next((h.get("step") for h in reversed(hist0) if isinstance(h, dict) and h.get("step")), None)
    t0 = time.perf_counter()
    starts = [vols[0][0].real(), vols[0][1].real()]     # (taken first: the two halves may share one volume object)
    G = ab.symmetry_ops(sym).double()
    eye = torch.eye(3, dtype=torch.float64)[None]
    hist_a, located = [], None

    def run(to, ops, n_it, starts_, A_, t_, res_, step_, last=False):
        kw = dict(core_args)        # (the refinement's engine arguments, membrane settings included; only the group
        kw.update(sym=to, limit_tilt=view_limit_of(dataclasses.replace(s, sym=to), to) or 0.0,   # and counts change)
                  n_iter=int(n_it), relax_ops=ops, relax_iters=int(n_it) + 1)
        if not last:                # (the soft final iteration once: after the last relaxed pass)
            kw["soft_final"] = 0
        if kw.get("prior") is not None:
            kw["prior"] = dict(kw["prior"], ops=ops)
        return ab.refine_particles(clf, idx, A_, t_, [tuple(starts_)], **kw, relax_loo=max(0, int(s.relax_folds)),
                                   res_start=float(res_),
                                   step_cap=float(step_) if step_ else None, box=box, **large, half=half,
                                   solvent_mask=solvent_mask, ewald=ewald, membrane_auto=membrane_auto,
                                   relax_register_res=float(res0), log=log)
    m_ = re.fullmatch(r"C(\d+)", to_)
    cands = [] if not m_ or to_ == "C1" else \
        [w for w, k in symmetry_axes_of(sym) if k % int(m_.group(1)) == 0]
    R = None
    n_a = max(3, int(s.relax_iters) // 2) if len(cands) > 1 else 0
    if n_a and int(s.relax_iters) - n_a >= 1:
        # where is the part that breaks the symmetry? A few iterations relaxed to C1 (every copy), then the n-fold of
        # sym whose own C_n keeps most of the map's asymmetric part: the kept axis is turned onto z there. Relaxing
        # straight to C_n about a fixed axis settled the part at another vertex, smeared by the C_n (simulated
        # icosahedral shell with one portal, 4,000 particles, I -> C5: 0.51 and 1.00 of the particles with the portal at
        # the right vertex; located first, 8 runs at relax_iters 6 and 12: 0.997 - 0.999 in 7, 0.15 in one whose score
        # 1.24 the job warns about)
        ops_a = relax_copies(sym, "C1")
        log(f"[3d] symmetry relaxation: {n_a} iterations relaxed to C1 first ({len(ops_a)} copies of every pose) to find "
            f"which {to_} axis of {sym} carries the part that breaks the symmetry")
        maps, A, t, z, fscs, res, vols = run("C1", ops_a, n_a, starts, A, t, res[0], step)
        hist_a = [dict(h, relaxed=True) if isinstance(h, dict) else h for h in (ab.refine_particles.last_history or [])]
        step = next((h.get("step") for h in reversed(hist_a) if isinstance(h, dict) and h.get("step")), step)
        c1 = 0.5 * (vols[0][0].real() + vols[0][1].real())
        asym = c1 - turned_symmetric(c1, torch.eye(3, dtype=torch.float64), G)
        n_ = int(m_.group(1))
        Cn = ab.symmetry_ops(to_).double()
        scores = []
        for w in cands:             # the asymmetric part averaged by C_n about w: what a C_n map about w keeps of it
            Rw = torch.as_tensor(rotation_to_z_(w), dtype=torch.float64)
            scores.append(float(turned_symmetric(asym, torch.eye(3, dtype=torch.float64), Rw.T @ Cn @ Rw).norm()))
        k_ = int(np.argmax(scores))
        w_ = np.asarray(cands[k_], np.float64)
        w_ = w_ if w_[2] >= 0 else -w_
        R = torch.as_tensor(rotation_to_z_(w_), dtype=torch.float64)
        located = dict(iterations=n_a, copies=int(len(ops_a)), axis=[round(float(x), 5) for x in w_],
                       score=round(scores[k_] / max(np.median(scores), 1e-12), 3))
        log(f"[3d] symmetry relaxation: the asymmetric part lies on {sym}'s {n_}-fold at ({w_[0]:.3f}, {w_[1]:.3f}, "
            f"{w_[2]:.3f}) ({located['score']:.2f} x the median axis' share)" + (
                "" if located["score"] >= LOCATE_CLEAR else f" - no axis stands out after {n_a} iterations in C1: the "
                f"{to_} axis kept may not hold the part that breaks the symmetry; more relax_iters give the C1 "
                f"iterations more time"))
        starts = [turned_symmetric(vols[0][h_].real(), R, eye) for h_ in (0, 1)]
        A = A @ R.T.to(A.dtype).to(A.device)
        n_b = int(s.relax_iters) - n_a
    else:
        fr = relax_frame(sym, to_)
        R = None if fr is None else fr[0]
        if R is not None:           # the n-fold kept is not on z: maps (each copy alike) and poses turned so it is
            starts = [turned_symmetric(x_, R, G) for x_ in starts]
            A = A @ R.T.to(A.dtype).to(A.device)
        n_b = int(s.relax_iters)
    ops = relax_copies(sym, to_, R)
    frame = None
    if R is not None and not torch.allclose(R, eye[0], atol=1e-9):
        if torch.is_tensor(solvent_mask):
            solvent_mask = turned_symmetric(solvent_mask.float(), R, eye).clamp(0, 1)
        ax_ = (R.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)).numpy()
        frame = dict(axis=[round(float(x), 5) for x in ax_],
                     rotation=[[round(float(x), 6) for x in r_] for r_ in R.tolist()])
        log(f"[3d] symmetry relaxation: the {to_} axis kept is {sym}'s n-fold at ({ax_[0]:.3f}, {ax_[1]:.3f}, "
            f"{ax_[2]:.3f}); maps and poses turned so it lies on z - the relaxed map is in the {to_} frame, not the "
            f"{sym} map's")
    log(f"[3d] symmetry relaxation: {sym} relaxed to {to_} for {n_b} iterations - each pose also searched at its "
        f"{len(ops) - 1} other {sym} cop{'y' if len(ops) == 2 else 'ies'}")
    out = run(to_, ops, n_b, starts, A, t, res[0], step, last=True)
    maps, A, t, z, fscs, res, vols = out
    hist1 = list(ab.refine_particles.last_history or [])
    ab.refine_particles.last_history = hist0 + hist_a + [dict(h, relaxed=True) if isinstance(h, dict) else h
                                                         for h in hist1]
    k_reg = box_a / max(float(res0), 1e-6)
    k_hi = min(box // 2, box_a / max(float(res[0]), 2.2 * box_a / box))
    agree = None
    if len(ops) > 1 and k_hi > 2:
        r_same, r_ctrl = ab.asymmetric_agreement(vols[0][0], vols[0][1], ops, 1.0, k_hi, control=True)
        r_all = r_same - r_ctrl     # (the halves' asymmetric parts in their own copy, less through the other copies)
        r_fine = (lambda x_: x_[0] - x_[1])(ab.asymmetric_agreement(vols[0][0], vols[0][1], ops, k_reg, k_hi,
                                                                     control=True)) if k_hi > k_reg + 2 else None
        agree = dict(r=round(r_all, 3), in_copy=round(r_same, 3), control=round(r_ctrl, 3),
                     r_finer=None if r_fine is None else round(r_fine, 3),
                     band_a=[round(box_a, 1), round(box_a / k_hi, 2)], registration_a=round(float(res0), 2),
                     independent=r_fine is not None)    # (False: every shell measured chose the halves' copy)
        log(f"[3d] symmetry relaxation: the halves' asymmetric parts (each half minus its {sym} average) correlate "
            f"{r_same:.3f} in the same copy, {r_ctrl:.3f} through the other copies: {r_all:.3f} to {box_a / k_hi:.1f} A" + (f", {r_fine:.3f} finer than the registration's {res0:.1f} A"
                                                      if r_fine is not None else "")
            + (" - little asymmetry the two halves share: the particle may be symmetric at this resolution"
               if r_all < RELAX_SHARED_MIN else " - the halves broke the symmetry the same way" if r_fine is not None else
               f" - but every shell measured is one the halves were registered on (to {res0:.1f} A), where half 2 "
               f"was turned to the copy agreeing best: not an independent check; refine to finer than {res0:.1f} A "
               f"to measure it"))
    rec = dict(sym_from=sym, sym=to_, copies=int(len(ops)), iterations=int(s.relax_iters), frame=frame, located=located,
               symmetric_resolution_a=round(float(rep0[0]), 2) if rep0 else None,
               seconds=round(time.perf_counter() - t0, 1), asymmetry=agree)
    return maps, A, t, z, fscs, res, vols, rec


def symmetry_axes_of(sym: str) -> list:
    """(unit axis, order) of every rotation axis of a point group (subparticles.symmetry_axes)."""
    from .subparticles import symmetry_axes
    return symmetry_axes(sym)


def rotation_to_z_(w) -> np.ndarray:
    """The shortest rotation turning w onto z (subparticles.rotation_to_z)."""
    from .subparticles import rotation_to_z
    return rotation_to_z(w)


def turned_symmetric(m: torch.Tensor, R: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
    """A map with the symmetry ops, turned by R (out(r) = m(R^T r)), as the mean of its copies turned by R S for every
    S of ops (real space, trilinear, in slabs): each copy resampled alike, so the turned map keeps the group's
    symmetry exactly - one turn by R alone resamples the axes unequally (simulated icosahedral shell with one portal
    relaxed I -> C5 from a start turned once: 0.25 - 0.37 of the particles with the portal at the right vertex in 5
    runs; turned this way: 0.51 and 1.00 in 2 runs; the rest of the gap is relaxed_pass's C1 stage)."""
    import torch.nn.functional as F
    b, dev = m.shape[0], m.device
    r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    out = torch.zeros_like(m)
    mm = m[None, None].float()
    Rh = R.detach().cpu().double()                   # (3 x 3 products in float64 on the host - none on MPS -, then to
    for S in ops.detach().cpu().double():            # the map's device; R and ops may come from any device)
        M = (Rh @ S).float().to(dev)
        Mt = M.T
        for z0 in range(0, b, 32):
            z1 = min(b, z0 + 32)
            q = torch.stack(torch.broadcast_tensors(r[None, None, :], r[None, :, None], r[z0:z1, None, None]), -1)
            g = ((q @ Mt.T + b // 2 + 0.5) / b * 2 - 1)[None]          # (x, y, z) of M^T r in grid_sample's units
            out[z0:z1] += F.grid_sample(mm, g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    return out / len(ops)


def helical_relaxed_pass(clf, idx, A, t, vols, res, s, hel, res0: float, core_args: dict, *, box: int, box_a: float,
                         large: dict, ewald, membrane_auto, log=print):
    """Refine3D helical_relax_k: relax_iters more iterations from the helical refinement's half maps and poses with
    only the screw (k rise, k twist) imposed, every segment scored at its k registers each iteration and its
    filament's vote taken (refine_particles(helical_registers=)), half 2 moved to half 1's register on the shells
    coarser than res0. Each half set goes on with its own fitted screw (hel.halves_sym; never the two halves' mean).
    Returns refine_particles' results, the relaxed HelicalRefine and the record: k, the full and the relaxed screw per
    half, the registers' last moves, and asymmetry - the halves' alternating parts (each half minus its own full-screw
    average, in the helical mask) correlated."""
    from . import abinitio as ab
    from . import helical as hx
    k = int(s.helical_relax_k)
    hs0 = [tuple(map(float, x)) for x in hel.halves_sym] if hel.halves_sym else [(hel.rise_a, hel.twist_deg)] * 2
    rise_h, twist_h = [r_ for r_, _ in hs0], [w_ for _, w_ in hs0]
    rise0, twist0 = rise_h[1], twist_h[1]       # (half 2's: the control below moves half 2's map by its own screw)
    hk = dataclasses.replace(hel, rise_a=k * hel.rise_a, twist_deg=float(hx.wrap_deg(k * hel.twist_deg)), search=False,
                             register=False, lock_iters=0,
                             halves_sym=[(k * r_, float(hx.wrap_deg(k * w_))) for r_, w_ in hs0], history=[], at_bound=[],
                             bound_recent=[],
                             dihedral_axes=[None, None], lock_record={}, rise_min_a=0.0, rise_max_a=0.0,
                             twist_min_deg=0.0, twist_max_deg=0.0)       # (the full screw's search bounds: not this one's)
    hist0 = list(ab.refine_particles.last_history or [])
    rep0 = ab.refine_particles.last_res_reported
    half = ab.refine_particles.last_half
    step = next((h.get("step") for h in reversed(hist0) if isinstance(h, dict) and h.get("step")), None)
    starts = (vols[0][0].real(), vols[0][1].real())
    t0 = time.perf_counter()
    log(f"[helical] relaxed to every {k}th subunit: rise {k * rise_h[0]:.3f} / {k * rise_h[1]:.3f} A, twist "
        f"{hk.halves_sym[0][1]:.3f} / {hk.halves_sym[1][1]:.3f} deg (half 1 / 2, each its own) for "
        f"{s.relax_iters} iterations, each segment at its {k} registers ({s.helical_relax_vote} vote)")
    kw = dict(core_args)
    kw.update(n_iter=int(s.relax_iters), relax_iters=int(s.relax_iters) + 1)   # (no convergence stop: registers move
    out = ab.refine_particles(clf, idx, A, t, [starts], **kw, helical=hk,          # without moving the local grid)
                              helical_registers=dict(k=k, rise=rise_h, twist=twist_h, vote=s.helical_relax_vote,
                                                     loo=4 if int(s.relax_folds) < 0 else int(s.relax_folds)),
                              res_start=float(res[0]), step_cap=float(step) if step else None, box=box, **large,
                              half=half, solvent_mask=None, ewald=ewald, membrane_auto=membrane_auto,
                              relax_register_res=float(res0), log=log)
    maps, A, t, z, fscs, res, vols = out
    hist1 = list(ab.refine_particles.last_history or [])
    ab.refine_particles.last_history = hist0 + [dict(h, relaxed=True) if isinstance(h, dict) else h for h in hist1]
    apix = box_a / box
    msk = hx.helical_masks(box, apix, hk.outer_a, hk.inner_a, hk.z_percentage, vols[0][0].dev)[1]
    alt_raw = []
    for h_, v in enumerate(vols[0]):
        r_ = v.real()
        full = hx.symmetrize_helical(r_, apix, rise_h[h_], twist_h[h_], hk.sym, z_percentage=hk.z_percentage,
                                     dihedral_axis=(hk.dihedral_axes or [None, None])[h_])
        alt_raw.append(r_ - torch.as_tensor(full, device=r_.device))
    alt = [x * msk for x in alt_raw]
    cc = lambda a_, b_: float((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp_min(1e-30))
    r_same = cc(alt[0], alt[1])
    # control: half 2's alternating part moved by 1 .. k-1 subunits (the shortest way, before the slab mask) - what
    # the symmetrisations leave alike in both halves (their interpolation, the box's ends) correlates there too; an
    # alternation the halves found does not
    r_ctrl = float(np.mean([cc(alt[0], hx.screw_map(alt_raw[1], apix, rise0, twist0, j_ if j_ <= k // 2 else j_ - k)
                                * msk) for j_ in range(1, k)]))
    r_alt = r_same - r_ctrl
    log(f"[helical] relaxed: the halves' alternating parts (each half minus its full-screw average) correlate "
        f"{r_same:.3f} in register, {r_ctrl:.3f} one subunit apart: {r_alt:.3f}" +
        (" - the halves found the same alternation" if r_alt >= RELAX_SHARED_MIN else
         " - no alternation the two halves share"))
    rec = dict(k=k, rise_a=[round(float(r_), 4) for r_ in rise_h], twist_deg=[round(float(w_), 4) for w_ in twist_h],
               sub_rise_a=[round(float(r_), 4) for r_, _ in hk.halves_sym],
               sub_twist_deg=[round(float(w_), 4) for _, w_ in hk.halves_sym],
               iterations=int(s.relax_iters), vote=str(s.helical_relax_vote),
               registers=ab.refine_particles.last_helical_registers,
               symmetric_resolution_a=round(float(rep0[0]), 2) if rep0 else None,
               seconds=round(time.perf_counter() - t0, 1),
               asymmetry=dict(r=round(r_alt, 3), in_register=round(r_same, 3), control=round(r_ctrl, 3)))
    return maps, A, t, z, fscs, res, vols, hk, rec


def relax_refusal(s) -> None:
    """sym_relax: a point group to relax, not with a helix; relax_to a subgroup of sym; at least one relaxed iteration.
    helical_relax_k: a helical refinement, k 2 .. 12, a known vote."""
    k_ = int(getattr(s, "helical_relax_k", 0) or 0)
    if k_:
        if not float(getattr(s, "helical_rise_a", 0) or 0) > 0:
            raise ValueError("helical_relax_k: a helical refinement (helical_rise_a > 0) - it relaxes the screw to its "
                             "k-multiple")
        if not 2 <= k_ <= 12:
            raise ValueError(f"helical_relax_k {k_}: 2 .. 12 (0: off)")
        if str(getattr(s, "helical_relax_vote", "filament")) not in ("filament", "segment"):
            raise ValueError(f"helical_relax_vote {s.helical_relax_vote!r}: filament or segment")
        if int(s.relax_iters or 0) < 1:
            raise ValueError(f"relax_iters {s.relax_iters}: at least 1 relaxed iteration")
    if not getattr(s, "sym_relax", False):
        return
    g = str(s.sym or "C1").strip().upper()
    if g == "C1":
        raise ValueError("sym_relax: set sym to the point group the particle nearly has (it is relaxed after the "
                         "refinement with it); C1 has nothing to relax")
    if float(getattr(s, "helical_rise_a", 0) or 0) > 0:
        raise ValueError("sym_relax: not in a helical refinement")
    if int(s.relax_iters or 0) < 1:
        raise ValueError(f"relax_iters {s.relax_iters}: at least 1 relaxed iteration")
    to = str(s.relax_to or "C1").strip().upper()
    if to == g:
        raise ValueError(f"relax_to {to} is sym itself: nothing would be relaxed - give C1 or a smaller group")
    fr = relax_frame(g, to)
    relax_copies(g, to, None if fr is None else fr[0])


def helical_mask_refusal(mask) -> None:
    """A helical refinement masks its references and FSC with each model's cylinder (helical.helical_masks): a solvent
    mask setting other than auto would be dropped without effect - refused instead."""
    m = str(mask or "auto").strip().lower()
    if m not in ("auto", "dynamic"):
        raise ValueError(f"mask {mask}: a helical refinement masks with the filament's cylinder (helical_outer_a, "
                         f"helical_z_percentage) and would not use this mask - leave mask on auto")


def check_refine3d(s: Refine3DSettings) -> None:
    """The settings-only checks of a Refine3D (refine3d_job; RefineChain checks its rounds' settings with it before
    making any job)."""
    from .viewlimit import check_settings
    from .masking import tighten_mode
    check_settings(s)
    tighten_mode(getattr(s, "mask_tighten", "off"))     # one of masking.TIGHTEN_MODES
    from .annealmarg import POLICIES, UNKNOWN_POLICY
    pol = int(getattr(s, "anneal_policy", 2))
    if pol not in POLICIES and (pol != 0 or int(s.anneal_iters or 0) > 0):
        raise ValueError(UNKNOWN_POLICY if pol == 0 else f"anneal_policy {pol}: it must be one of {sorted(POLICIES)}")
    if str(getattr(s, "insertion", "best") or "best") not in INSERTION:
        raise ValueError(f"insertion must be one of {', '.join(INSERTION)}, not {s.insertion!r}")
    if not s.helical_rise_a > 0 and (s.helical_twist_deg or s.helical_search or str(s.helical_sym).upper() != "C1"
                                     or str(s.helical_start).lower() != "map"):
        # a helical preset (or a form) with the rise left at 0 would silently run an ordinary C1 refinement
        raise ValueError("helical settings are set but the helical rise is 0: give helical_rise_a and helical_twist_deg "
                         "(a Helical symmetry job's \"Use in refinement\" fills them), or clear the helical "
                         "settings for an ordinary refinement")
    refocus_refusal(s)
    regulariser_refusal(s)
    relax_refusal(s)
    from .jobspec import refuse
    from .helical import z_percentage_refusal
    if s.helical_rise_a > 0:                # (a job without a helix does not use it: its value is not judged)
        z_percentage_refusal(s.helical_z_percentage)
        helical_mask_refusal(s.mask)
    if s.helical_rise_a > 0 and s.noise_start:          # (run_refine3d refused it after loading the particles)
        refuse("noise_start reads the background outside the particle; a filament has none (helical "
               "refinement): turn noise_start off")
    if s.helical_rise_a > 0 and s.helical_search:      # the search's bounds hold the start (HelicalRefine checks)
        from .helical import HelicalRefine
        HelicalRefine(s.helical_rise_a, s.helical_twist_deg, s.helical_sym, rise_min_a=s.helical_rise_min_a,
                      rise_max_a=s.helical_rise_max_a, twist_min_deg=s.helical_twist_min_deg,
                      twist_max_deg=s.helical_twist_max_deg)
    cylinder = s.helical_rise_a > 0 and str(s.helical_start).lower() in ("cylinder", "lattice")
    if cylinder and s.helical_lock_iters >= s.n_iter:       # the run would end joined: two equal half maps, FSC 1
        raise ValueError(f"helical_lock_iters ({s.helical_lock_iters}) must be below n_iter ({s.n_iter}): the half sets "
                         "would still be joined at the end, and their FSC would mean nothing")
    if str(getattr(s, "helical_candidates", "") or "").strip():
        if not s.helical_rise_a > 0:
            raise ValueError("helical_candidates: give helical_rise_a / helical_twist_deg too (the first candidate)")
        helical_candidates_of(s.helical_candidates)         # (refuses a text that is no list of rise / twist)
        if not cylinder:
            raise ValueError("helical_candidates are decided from a lattice or cylinder start (helical_start): a start "
                             "from a map or poses already holds one symmetry")


INSERTION = {"best": {}, "final": dict(soft_final=1), "top4": dict(marginalize=4), "every": dict(soft_mass=0.99)}


def insertion_value(s, key: str):
    """Refine3DSettings / LocalRefineSettings.insertion resolved: the detailed setting `key` as the choice sets it, unless the detailed
    setting was changed from its default (then it wins)."""
    d = type(s).__dataclass_fields__[key].default
    v = getattr(s, key, d)
    want = INSERTION.get(str(getattr(s, "insertion", "best") or "best"), {})
    if key in want and v == d:
        return type(d)(want[key])
    return v


def refine3d_job(project: Project, particles, poses, reference, s: Refine3DSettings, label: str = "") -> Job:
    """particles: an Extract job (e.g. re-centred, full box); poses: the job whose per-particle orientations start
    the refinement (InitialModel / Refine3D, matched by uid); reference: the job whose map.mrc starts it.
    Without poses the refinement starts from the map alone (reference job or s.reference_map): every particle
    searches all orientations and shifts against it, low-passed to res_start_a (default 30 A). Without poses and
    without a map (particles straight from Extract) the map is first made ab initio from s.start_particles of them."""
    check_refine3d(s)
    p = project.job(particles)
    q = project.job(poses) if poses not in (None, "", 0, "0", "none") else None
    r = project.job(reference) if reference not in (None, "", 0, "0", "none") else q
    cylinder = s.helical_rise_a > 0 and str(s.helical_start).lower() in ("cylinder", "lattice")
    if q is None and r is None and not s.reference_map and s.helical_rise_a > 0 and not cylinder:
        raise ValueError("a helical Refine3D without poses needs a reference (job or reference_map) or helical_start "
                         "'cylinder' / 'lattice'")
    if r is not None and r.type in _IMPORTED and not s.reference_map:
        raise ValueError(f"{r.name} holds imported poses, no map: give a reference job or reference_map")
    # a global search coarser than the box reads no shell: refused only where one runs - from a map alone (res_start_a,
    # then global_res_a from iteration 2), global_iters, search_new, helical (within the priors at global_res_a)
    if q is None or int(s.global_iters) > 0 or s.search_new or s.helical_rise_a > 0:
        from .refinecore import particles_box_a, search_res_refusal
        box_a = particles_box_a(project, p)
        why = search_res_refusal(box_a, s.global_res_a, "global_res_a") or (
            search_res_refusal(box_a, s.res_start_a, "res_start_a") if q is None and s.helical_rise_a <= 0 else None)
        if why:
            raise ValueError(why)
    hx = project.job(s.helix) if s.helix else None            # the job whose chosen symmetry filled the helix
    ins = [p] + [j for j in (q, r, hx) if j is not None] + mask_jobs(project, s.mask)
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    return project.new_job("Refine3D", dict(params_of(s), particles=p.id, poses=None if q is None else q.id,
                                            reference=None if r is None else r.id),
                           ins, label or (f"helical_on{p.id:03d}" if s.helical_rise_a > 0 else f"{s.sym}_on{p.id:03d}"))


def _abinitio_start(project: Project, job: Job, clf, s: Refine3DSettings, log, warnings=None) -> tuple[np.ndarray, float]:
    """A Refine3D with neither poses nor a map: the start map made ab initio from the loaded particles (s.start_particles
    of them at random; sgd3d.start_map: minibatch projection matching from a random start, a symmetric group from its C1 solution), written to the job as
    start_abinitio.mrc. (map, pixel size)."""
    from . import sgd3d
    clf.ensure_polarity()
    n = clf.N
    if n < 200:
        raise ValueError(f"{n} particles are too few for a map without poses or a reference: give a reference map")
    k = min(n, int(s.start_particles)) if s.start_particles else n
    idx = torch.from_numpy(np.sort(np.random.default_rng(0).permutation(n)[:k])).long()
    log(f"[3d] no poses and no reference: a start map ab initio from {k:,} of the {n:,} particles ({s.sym}); then every "
        "particle searches all orientations against it")
    v, apix = sgd3d.start_map(clf, idx, s.sym, log=log)
    warning = (sgd3d._best_of_starts.last or {}).get("frame_warning")
    if warning and warnings is not None:
        warnings.append(warning)
    project.write_mrc(job.out("start_abinitio.mrc"), v, apix)
    return v, apix


def cube_map(v: torch.Tensor) -> torch.Tensor:
    """A map whose box is not a cube (EMD-21920 is 188 x 188 x 166) padded with its edge value (the solvent level,
    voltools.edge_value, as importmap._cube and voltools._read pad) to a cube of its largest side, each axis's centre
    voxel n // 2 on the cube's b // 2 (map_to_box's centre). A cube is returned as it is."""
    if len(set(v.shape)) == 1:
        return v
    from .voltools import edge_value
    b = max(v.shape)
    out = torch.full((b,) * 3, edge_value(v), dtype=v.dtype, device=v.device)
    out[tuple(slice(b // 2 - n // 2, b // 2 - n // 2 + n) for n in v.shape)] = v
    return out


def map_to_box(vol: np.ndarray, apix: float, b: int, apix_new: float) -> torch.Tensor:
    """A map resampled to pixel size apix_new (Fourier crop / pad) and padded with zeros / cropped to a b^3 box,
    centred (voxel n // 2). Another pixel size goes through voltools.resample: exact Fourier crop / pad to a size that
    reaches apix_new within 1e-4 (the map first padded with its edge value where no size does; rounding the size to
    an even number scaled the map by up to 1 / n)."""
    # All steps read the input. Borrow ordinary map buffers until the final
    # window copy, keeping the result independent even for an unchanged box.
    if torch.is_tensor(vol):
        v = vol.float()
    elif isinstance(vol, np.ndarray) and vol.dtype == np.float32 and vol.flags.c_contiguous and vol.flags.writeable:
        v = torch.from_numpy(vol)
    else:
        v = torch.from_numpy(np.array(vol, np.float32))
    v = cube_map(v)                                   # (a box that is not a cube: each axis cut about its own centre)
    if abs(apix / apix_new - 1) >= 1e-6:              # (on the map's device: a numpy map on the CPU, as before)
        from .voltools import resample
        v = resample(v, apix, apix_new, max_pad=0.25, dev=v.device)[0]
    n2 = v.shape[0]
    out = torch.empty((b,) * 3) if b <= n2 else torch.zeros((b,) * 3)
    m = min(b, n2)
    # centre voxel n2 // 2 -> b // 2 (voltools.window): (n2 - m) // 2 and (b - m) // 2 put it one voxel off when one of
    # the sizes is odd (beta-gal 450 at 0.885 A -> 1.123 A: resampled to 355, the map 1 voxel off in x, y and z)
    a, c = n2 // 2 - m // 2, b // 2 - m // 2
    out[c:c + m, c:c + m, c:c + m] = v[a:a + m, a:a + m, a:a + m]
    return out


def _start_box(v: np.ndarray | torch.Tensor, apix: float, b: int, apix_new: float) -> torch.Tensor:
    """Borrow a private map on an unchanged grid. Public map_to_box always owns its output."""
    if (getattr(v, "shape", None) == (b,) * 3 and abs(apix / apix_new - 1) < 1e-6
            and torch.get_default_dtype() == torch.float32):
        if isinstance(v, np.ndarray) and v.dtype == np.float32 and v.flags.c_contiguous and v.flags.writeable:
            return torch.from_numpy(v)
        if torch.is_tensor(v) and v.device.type == "cpu" and v.dtype == torch.float32 and v.is_contiguous():
            return v
    return map_to_box(v, apix, b, apix_new)


def _map_slabs(v: np.ndarray, fn: Callable) -> list:
    """Run independent NumPy scans on bounded slabs with a small CPU team."""
    from concurrent.futures import ThreadPoolExecutor
    depth = max(1, (1 << 20) // math.prod(v.shape[1:]))
    slabs = [(i, v[i:i + depth]) for i in range(0, len(v), depth)]
    workers = min(8, torch.get_num_threads(), len(slabs))
    if workers <= 1 or v.size < 4 << 20:
        return list(map(fn, slabs))
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, slabs))


def _usable_half(v: np.ndarray) -> bool:
    """Check finite density with nonzero spread without allocating a squared volume."""
    bounds = _map_slabs(v, lambda pair: (pair[1].min(), pair[1].max()))
    if not np.isfinite(bounds).all():
        return False
    # A separation of 1e-10 guarantees at least one deviation >= 5e-11
    # from any mean, enough for a nonzero float32 variance even on large maps.
    # Keep the original reduction for nearly constant and subnormal inputs.
    span = float(max(hi for _, hi in bounds)) - float(min(lo for lo, _ in bounds))
    return span >= 1e-10 or v.std() > 0


def _density_radius(v: np.ndarray) -> float | None:
    """95th percentile of occupied voxel radii, interpolated in distance units."""
    # Solvent masks commonly set most voxels to zero. A strict majority
    # determines both middle order statistics, even for an even box.
    bounds = _map_slabs(v, lambda pair: (np.count_nonzero(pair[1] == 0), pair[1].max()))
    peak = np.max([hi for _, hi in bounds])
    if not np.isfinite(peak):
        return None
    centre = np.float32(0) if 2 * sum(z for z, _ in bounds) > v.size else np.median(v)
    threshold = 0.1 * max(float(peak - centre), 1e-12)
    mid = len(v) // 2

    def distances(pair: tuple) -> np.ndarray:
        start, slab = pair
        above = slab > threshold if centre == 0 else slab - centre > threshold
        idx = np.flatnonzero(above)
        z, plane = np.divmod(idx, v.shape[1] * v.shape[2])
        y, x = np.divmod(plane, v.shape[2])
        return (z + start - mid) ** 2 + (y - mid) ** 2 + (x - mid) ** 2

    r2 = np.concatenate(_map_slabs(v, distances))
    if len(r2) <= 10:
        return None
    # Square roots are monotone. Only the two adjacent order statistics
    # contribute to the linear percentile, so take their roots after selection.
    rank = 0.95 * (len(r2) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    r2.partition((lo, hi))
    return float(np.quantile(np.sqrt(r2[[lo, hi]].astype(np.float64)), rank - lo))


def reference_size_check(ref, ref_apix: float, mask_a: float, data_apix: float) -> list[str]:
    """Warnings when a reference map's pixel size looks wrong for these particles. The map is always resampled to the
    particles' pixel size and cropped / padded to their box (map_to_box), but that trusts the header: a map whose
    header says 1.0 A/px (a common default of converted / downloaded maps) or whose density is far larger or smaller
    than the particles' mask is most likely mis-scaled, and a refinement from it aligns to the wrong size."""
    out = []
    v = np.asarray(ref, np.float32)
    if abs(ref_apix - 1.0) < 1e-4 and abs(data_apix - 1.0) > 0.02:
        out.append(f"the reference's header gives exactly 1.000 A/px (particles {data_apix:.3f} A/px): if that is a "
                   f"default, not its pixel size, import it with its real pixel size (Import a map)")
    radius = _density_radius(v) if mask_a > 0 else None
    if radius is not None:
        size_a = 2 * radius * ref_apix
        if size_a > 1.6 * mask_a or size_a < 0.35 * mask_a:
            out.append(f"the reference's density is {size_a:.0f} A across at its header's {ref_apix:.3f} A/px, the "
                       f"particles' mask {mask_a:.0f} A: if the particle is the same, its pixel size is about "
                       f"{ref_apix * 0.8 * mask_a / size_a:.2f} A/px - check the header")
    return out


def pose_particles(project: Project, qj: Job) -> Job:
    """The particle job a poses job's shifts are relative to (Project.aligned_particles), also for an ImportParticles
    job holding imported 3D poses (its Extract job)."""
    if qj.type == "ImportParticles":
        if not qj.params.get("particles") or "rot" not in project.table(qj, "particles").columns:
            raise ValueError(f"{qj.name} has no 3D poses (its input had none, or it has not run)")
        return project.job(qj.params["particles"])
    if qj.type == "TemplateMatch":                  # poses at its picks (shift 0): its own table has their centres
        return qj
    if qj.type == "Polish":                         # (warp: its table holds the poses, shifts from its extraction)
        return project.job(qj.params["particles"])
    return project.aligned_particles(qj)


# REFINEMENT_JOBS (jobrules, re-exported by jobs): the refinements CtfRefine / Polish take


def refinement_input(project: Project, rj: Job, cls: int = 0, what: str = "") -> Job:
    """Check a refinement for a job that works on its particles at their poses against its half maps (CtfRefine,
    Polish): one of REFINEMENT_JOBS, finished or queued, one class of a job with classes; returns its particle
    images job (its particles input, followed to the images: a Select, an Extract, a Polish ...)."""
    from .jobinputs import images_of
    if rj.type not in REFINEMENT_JOBS:
        raise ValueError(f"{rj.name}: {what or 'this job'} works on a {', '.join(REFINEMENT_JOBS)} job's particles, "
                         f"poses and half maps")
    if has_classes(rj) and not cls:
        raise ValueError(f"{rj.name} has classes: choose the class whose particles and half maps are used (cls, or "
                         f"the class's card)")
    return images_of(project, rj)


def upstream_check(project: Project, job: Job, pj: Job, qj: Job, uids, pose_uids, classes=(),
                   expanded: bool = False) -> None:
    """Poses found upstream of the particles (not named by the user: jobs._mark_named_poses) are checked again as the
    job runs, the jobs before it having run: coverage per particle - uids of the particles read against every uid with
    a pose, before any class or copy choice - and frame (jobinputs_apply.upstream_poses_refusal)."""
    from .jobinputs_apply import upstream_poses_refusal
    u = np.unique(np.asarray(uids, np.int64))
    kept = int(np.isin(u, np.unique(np.asarray(pose_uids, np.int64))).sum())
    why = upstream_poses_refusal(project, job, pj, qj, kept, len(u), classes, expanded)
    if why:
        raise ValueError(why)


def _posed_particles(project: Project, job: Job, pj: Job, qj: Job, classes=(), log=print, expand: bool = False,
                     with_img: bool = False):
    """The particles of particle job pj that have poses in job qj (optionally only those in these 1-based classes of a
    HeteroRefine / Class3D), duplicates removed. Returns (source, poses (dict of arrays, one per row), starting shifts
    (n, 2) A, halves or None, number of duplicates, duplicate distance), one row per particle (or per image of
    symmetry-expanded particles, e.g. an expanded Subtract job: (uid, copy) matched).
    expand: poses with several copies per uid (a SymExpand job, or a refinement of one) on particles without copies
    give one row per copy - the source holds every image once, and a seventh value img (rows,) is the source index of
    each row's image (refine_particles / classify take it as idx / rows: n images in memory, not n x copies).
    Without expand such poses are refused for a SymExpand job, else each particle takes its lowest copy."""
    # every particle with a pose, also those the poses job left out of its reconstruction: the refinement leaves out
    # its own worst-fitting share. Taking only the "used" ones compounded: InitialModel -> Refine3D -> Refine3D
    # (polished) -> Refine3D (CTF-refined) kept 4,317 -> 3,885 -> 3,496 -> 3,146 of beta-gal's particles.
    poses = project.table(qj, "particles").read()
    pose_uids = np.asarray(poses["uid"], np.int64)      # (every particle with a pose: coverage, upstream_check)
    if classes and "cls" not in poses:
        # a class number left in the settings (copied from an earlier job) for poses without classes: it names
        # nothing, so every particle is used (Modes3D jobs on a Refine3D's poses failed here before)
        log(f"note: {qj.name} has no classes - 'only classes {', '.join(map(str, classes))}' does not apply; "
            f"all its particles are used")
        classes = ()
    if classes:
        sel = np.isin(poses["cls"], np.asarray(classes, int) - 1)
        poses = {k: v[sel] for k, v in poses.items()}
    kept_ = selected_copies(project, pj) if pj.id != qj.id else None
    if kept_ is not None and "copy" in poses:       # the particles are some copies: only those (a class choice of
                                                    # copies, or a later round taking the SymExpand's poses)
        import pandas as pd
        have = pd.MultiIndex.from_arrays([np.asarray(poses["uid"], np.int64), np.asarray(poses["copy"], np.int64)])
        sel = have.isin(pd.MultiIndex.from_arrays(list(kept_)))
        log(f"[3d] {pj.name} holds {len(kept_[0]):,} symmetry copies of {len(np.unique(kept_[0])):,} particles: "
            f"{int(sel.sum()):,} of the {len(sel):,} pose rows of {qj.name}")
        poses = {k: np.asarray(v)[sel] for k, v in poses.items()}
    from .jobinputs import KEEPS_CLASSES, _truthy, frames_text, pooled_frames, pooled_models, separate_frames
    M_, im_ = separate_frames(project, qj)
    jp_ = getattr(job, "params", None) or {}
    hl_ = job.type == "HeteroRefine" and not _truthy(jp_.get("global_search", True))
    from .jobinputs_apply import local_frames_differ
    if M_ and hl_ and local_frames_differ(project, im_, pooled_models(project, pj, im_ if qj.type == "Subtract" else qj,
                                                                      tuple(classes)), jp_.get("references")):
        raise ValueError(f"HeteroRefine with global_search off keeps each particle's pose for every reference, but the "
                         + (f"models of {im_.name} were built independently, each in its own frame and hand"
                            if im_.type == "InitialModel" else f"classes of {im_.name} are each in a frame of their own")
                         + ": turn global_search on, or refine each class alone")
    if M_ and job.type not in KEEPS_CLASSES:   # (jobinputs.apply refuses
        #                                                     it; a job made before, a script)
        used_ = pooled_models(project, pj, im_ if qj.type == "Subtract" else qj, tuple(classes))
        if pooled_frames(project, im_, used_):
            raise ValueError(f"{job.type} cannot take the poses of {qj.name}: " + frames_text(im_, used_))
    src = particle_source(project, pj)
    from .jobrules import pose_round
    if pose_round(qj):
        # a refinement round kept as a job: its particle images as they were when it was kept. Checked AFTER the
        # particle rows were read: a stack written again before that read shows here, one written again after it is
        # refused when its file is read (the rows name the write: sources StackChanged)
        from .importparticles import StaleRound, pose_round_refusal
        why = pose_round_refusal(project, qj)
        if why:
            raise StaleRound(why)
    uid = src.parts["celUid"].to_numpy(np.int64)
    cp = src.parts["celCopy"].to_numpy(np.int64) if "celCopy" in src.parts else None
    if qj.type == "TemplateMatch" and "x_a" in poses:   # (a job made before its uids were hashed as Extract's)
        poses["uid"] = template_match_uids(project, poses, uid)
        pose_uids = np.asarray(poses["uid"], np.int64)
    upstream_check(project, job, pj, qj, uid, pose_uids, classes, expanded=bool(
        "copy" in poses and (np.asarray(poses["copy"]) > 0).any()))
    if qj.type == "TemplateMatch":                      # (newer jobs write one pick per uid, older ones may not)
        d_ = len(poses["uid"]) - len(np.unique(np.asarray(poses["uid"], np.int64)))
        if d_:
            log(f"note: {qj.name} holds {d_} pick(s) at the position of another pick to 0.1 A (one uid, at another "
                f"depth): such a particle takes the first pick's pose and defocus")
    pc = poses.get("copy")
    if cp is not None and pc is None and (cp > 0).any():
        raise ValueError(f"{pj.name} holds symmetry-expanded copies of each particle: take the poses from it (or from "
                         f"a refinement of it), not from {qj.name}, whose poses are one per particle")
    expanded = pc is not None and bool((np.asarray(pc) > 0).any())
    if expanded and cp is None and not expand and qj.type == "SymExpand":
        raise ValueError(f"{job.type} does not take symmetry-expanded poses ({qj.name}): LocalRefine, Refine3D, "
                         f"Subtract and Class3D do")
    grow = expand and expanded and cp is None
    if grow:                        # every pose row of a particle (its copies, by copy number), the image shared
        pu = np.asarray(poses["uid"], np.int64)
        o = np.lexsort((np.asarray(pc, np.int64), pu))
        lo, hi = np.searchsorted(pu[o], uid, "left"), np.searchsorted(pu[o], uid, "right")
        ok = hi > lo
        if not ok.any():
            raise ValueError(f"none of the particles of {pj.name} have poses in {qj.name}")
        if not ok.all():
            log(f"[3d] {int(ok.sum()):,} of the {len(ok):,} particles of {pj.name} have poses in {qj.name}: the "
                f"other {int((~ok).sum()):,} are left out")
        src.subset(np.flatnonzero(ok))
        lo, cnt = lo[ok], (hi - lo)[ok]
        img = np.repeat(np.arange(len(lo)), cnt)
        row = o[np.repeat(lo, cnt) + np.arange(len(img)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
    else:
        rows = match_rows(poses["uid"], pc, uid, cp)
        ok = rows >= 0
        if not ok.any():
            raise ValueError(f"none of the particles of {pj.name} have poses in {qj.name}")
        if not ok.all() and pj.id != qj.id:
            log(f"[3d] {int(ok.sum()):,} of the {len(ok):,} particles of {pj.name} have poses in {qj.name}: the "
                f"other {int((~ok).sum()):,} are left out")
        src.subset(np.flatnonzero(ok))
        row = rows[ok]
        cp = None if cp is None else cp[ok]
        img = np.arange(len(row))
    # starting shift = aligned centre (centre in the extraction the poses were found on + their shift) - centre in
    # this extraction: right for any pair of extractions (re-centred on these poses, on other ones, or not at all)
    c_new = _centres(project, pj, poses["uid"][row], cp)
    if qj.type == "TemplateMatch" and "x_a" in poses:   # its own table holds the centres its poses are at
        c_al = np.stack([poses["x_a"][row], poses["y_a"][row]], 1).astype(np.float64)
        on = qj
    else:
        on = pose_particles(project, qj)
        c_al = _centres(project, on, poses["uid"][row], None if pc is None else pc[row])
    off = polish_track_offsets(project, pj, poses["uid"][row], cp, on)
    if off is not None:                                 # an older Polish's images at poses found on other images
        c_new = c_new - off
        log(f"[3d] {pj.name}: particles taken at the refined centres their frames were cut at, not the recorded ones "
            f"(+ the track mean, {float(np.sqrt((off ** 2).sum(1).mean())):.2f} A rms; older Polish jobs)")
    c_al = c_al + np.stack([poses["shift_x_a"][row], poses["shift_y_a"][row]], 1)
    t_start = (c_al - c_new).astype(np.float32)
    # gold-standard halves: those of the refinement the poses come from (a particle stays in the half it was aligned
    # / polished against); duplicates (aligned centres closer than duplicate_distance) are left out, best fit kept
    half = poses["half"][row].astype(np.int64) if "half" in poses else None
    fit = poses["fit"][row] if "fit" in poses else (poses["maxprob"][row] if "maxprob" in poses else np.ones(len(row)))
    dist = duplicate_distance(project, pj)
    mov = src.parts["celMovie"].to_numpy(np.int64)[img]
    had_half = half is not None
    grp = filament_groups(src.parts, img)
    u_ = np.asarray(poses["uid"][row], np.int64)
    if cp is None and not grow:
        keep, dinfo = remove_duplicates(project, job, pj, u_, mov, fit, aligned=c_al, picked=c_new, group=grp, dist=dist,
                                        log=log)
    else:   # symmetry copies share the particle's centre: duplicates are judged per particle, its copies go together
        first = np.unique(u_, return_index=True)[1]
        k1, dinfo = remove_duplicates(project, job, pj, u_[first], mov[first], fit[first], aligned=c_al[first],
                                      picked=c_new[first], group=None if grp is None else grp[first], dist=dist, log=log)
        keep = np.isin(u_, u_[first][k1])
    _posed_particles.duplicates = dinfo
    n_dup = int(dinfo["duplicates_removed"])
    if n_dup:
        row, t_start, img = row[keep], t_start[keep], img[keep]
        half = None if half is None else half[keep]
        kept_img = np.unique(img)
        src.subset(kept_img)
        img = np.searchsorted(kept_img, img)
    # filaments' halves after the duplicates went (the one rule before any half split): a duplicate trace touching
    # two filaments would otherwise have joined them into one half-set group
    half, resplit = filament_halves(src, img, half, log)
    rule = "kept" if had_half else "no_halves"
    if resplit:
        rule = "filament_redone"
    elif had_half and vl.remade_halves(project.summary_of(qj), qj.type, bool(qj.params.get("revert"))):
        # the SymExpand made its halves again (by filament, or at random), or a Subtract carries such halves: they are
        # not those of the refinement whose half maps it names (map_job), so nothing starts from those half maps and the
        # record says how they were made
        resplit, rule = True, vl.remade_halves(project.summary_of(qj), qj.type, bool(qj.params.get("revert")))
    if half is not None and len(np.unique(half)) < 2:    # (a half map with nothing in it: no FSC, Class3D's start failed)
        log(f"[3d] warning: all these particles are in one half set of {qj.name}: split again at random; the two new "
            f"halves share a reference in the poses' history, so an FSC at these poses can read too fine")
        rule = "one_half"
        # not left to each job's split of its rows: one filament, or the copies of one image / one uid, stay in one half
        half, _ = one_half_split(src, img, np.asarray(poses["uid"][row], np.int64))
        resplit = True              # (made again whichever way: nothing starts from the poses' half maps)
    _posed_particles.half_history = dict(rule=rule, poses_job=qj.name)
    # (on the source this call made, not on the function: a later job in the same process - inline jobs, tests - read
    # an earlier job's resplit and started from no half maps; half_maps_start(resplit=) takes it)
    src.filament_resplit = bool(resplit)
    src.path = f"{project.root}#{pj.id:03d}#{job.id:03d}"
    out = (src, {k: v[row] for k, v in poses.items()}, t_start, half, n_dup, dist)
    return out + (img,) if expand or with_img else out      # with_img: each row's image index also without expand


def one_half_split(src, img, uid=None) -> tuple:
    """New halves for poses whose rows are all in one half set (_posed_particles' rule "one_half"), not left to each
    job's split of its rows: one filament (filament_halves), or the copies of one particle - rows of one image (img:
    each row's source image) or of one uid (uid: each row's particle; symmetry-expanded images of their own, as a
    Subtract of expanded poses writes) - stay in one half; other particles: None (each job splits them). Returns
    (halves or None, resplit): resplit is True whenever halves were drawn here, so half_maps_start hands over no half
    maps of the poses' refinement (its halves are of another split: a new half would start from a map that holds the
    other half's particles)."""
    half, redone = filament_halves(src, img, None, log=lambda *a: None)
    g = torch.Generator().manual_seed(1)
    if half is None and uid is not None and len(np.unique(uid)) < len(np.unique(img)):
        _, inv = np.unique(np.asarray(uid), return_inverse=True)
        half = (torch.randperm(int(inv.max()) + 1, generator=g) % 2).numpy()[inv]
    elif half is None and len(np.unique(img)) < len(img):
        half = (torch.randperm(src.N, generator=g) % 2).numpy()[np.asarray(img)]
    return half, bool(redone) or half is not None


def uid_half(uid) -> np.ndarray:
    """A half set (0 / 1) for each particle uid, fixed by the uid alone (a 64-bit mix of it): a particle that joins a
    refinement later - a continuous refinement's next round, search_new - gets the same half every time, and halves
    stay balanced and unrelated to the order particles come in."""
    x = np.asarray(uid, np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x & np.uint64(1)).astype(np.int64)


def halves_by_place(movie, xy, known, dist: float) -> np.ndarray:
    """Halves (-1: none) of particles that are new by uid from known (uid, half, movie, x_a, y_a) particles on the same
    movie closer than dist (A): the same particle picked again on a micrograph made again (a new gain estimate, a
    re-gain). Its new pick gives it a new uid, and uid_half alone put about half of them into the other half set than
    the one whose half map holds them - the next round aligned each half against a map with the other half's
    particles in it."""
    out = np.full(len(movie), -1, np.int64)
    if known is None or len(known) < 5 or not dist > 0 or not len(known[0]) or not len(movie):
        return out
    from scipy.spatial import cKDTree
    _, kh, km, kx, ky = (np.asarray(a) for a in known[:5])
    ok_k = km >= 0
    for mv in np.unique(movie[movie >= 0]):
        a = np.flatnonzero(movie == mv)
        b = np.flatnonzero(ok_k & (km == mv))
        if not len(b):
            continue
        d, j = cKDTree(np.stack([kx[b], ky[b]], 1)).query(xy[a], distance_upper_bound=dist)
        hit = np.isfinite(d)
        out[a[hit]] = kh[b[j[hit]]]
    return out


def known_halves_of(project: Project, pj, uids, half, known, dist: float, log=print) -> tuple[np.ndarray, np.ndarray]:
    """(halves, fixed) of a continuous refinement's newcomers (uids, their halves so far): a returning uid takes its
    known half (known = (sorted uids, halves[, movie, x_a, y_a]): halves.npz), a particle picked again on a micrograph
    made again the half of the known one at its place (halves_by_place); fixed marks the rows whose half was taken."""
    uids = np.asarray(uids, np.int64)
    half = np.array(half, copy=True)
    ku, kh = np.asarray(known[0], np.int64), np.asarray(known[1])
    if not len(ku) or not len(uids):
        return half, np.zeros(len(uids), bool)
    pos = np.minimum(np.searchsorted(ku, uids), len(ku) - 1)
    ok = ku[pos] == uids
    half[ok] = kh[pos[ok]]
    if len(known) >= 5 and not ok.all():            # a new uid: the half of the particle it was, by place
        mv, xy = particle_places(project, pj, uids[~ok])
        hp = halves_by_place(mv, xy, known, dist)
        if (hp >= 0).any():
            idx = np.flatnonzero(~ok)[hp >= 0]
            half[idx] = hp[hp >= 0]
            ok[idx] = True
            log(f"[live 3D] {len(idx):,} particles picked again on micrographs made again keep the half of the "
                "particle they were")
    return half, ok


def filament_new_halves(src, img, half, free, log=print, with_keep: bool = False):
    """Halves of the rows whose half is not fixed yet (free: a continuous refinement's newcomers, search_new) when they
    are filament segments: uid_half per segment would put one filament in both halves. A segment joins its filament's
    half when a fixed row of that filament has one (an earlier round's; a filament found split keeps its majority); a
    filament new altogether goes whole to one half fixed by its smallest (micrograph, filament number) (uid_half of the
    pair: the same half every round, never by order of arrival). Filaments that touch, and collinear pieces of one
    filament within a box length (filament.split_groups: the groups a new split keeps together), count as one. Other
    particles, or nothing free: the halves as given. img: the source image of each row. (A continuous refinement's
    rounds: filament_round_halves instead.) with_keep: also return keep (n,) - False for the newcomers of a group
    whose fixed rows lie in both halves (two fixed pieces joined only through newcomers: whatever half the newcomers
    took, the group would be in both); left out, the fixed pieces are their own groups again."""
    if half is None or "rlnHelicalTubeID" not in src.parts or not np.any(free):
        return (half, np.ones(len(img), bool)) if with_keep else half
    from .filament import split_groups
    img = np.asarray(img, np.int64)
    mv = src.parts["celMovie"].to_numpy(np.int64)[img]
    tube = src.parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]
    own = np.stack([mv, tube], 1)
    key, _ = split_groups(src.parts, img, float(getattr(src, "box", 0) or 0) * float(getattr(src, "apix", 0) or 0))
    half = np.asarray(half, np.int64).copy()
    free = np.asarray(free, bool)

    def majority(k):                                           # per filament (k): its fixed rows' half, or -1
        _, inv = np.unique(k, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cnt = np.zeros((int(inv.max()) + 1, 2))
        np.add.at(cnt, (inv[~free], np.clip(half[~free], 0, 1)), 1.0)
        return inv, np.where(cnt.sum(1) > 0, np.argmax(cnt, 1), -1)
    inv_o, of_o = majority(own)          # its own filament's fixed segments first (a group joined only now may hold
    inv_g, of_g = majority(key)          # filaments of both halves), then its touching group's
    rep = np.full(int(inv_g.max()) + 1, np.iinfo(np.int64).max)   # the group's smallest (micrograph, filament number)
    np.minimum.at(rep, inv_g, mv * (1 << 24) + tube)
    h = np.where(of_o[inv_o] >= 0, of_o[inv_o], np.where(of_g[inv_g] >= 0, of_g[inv_g], uid_half(rep)[inv_g]))
    n_fil = len(np.unique(inv_g[free]))
    half[free] = h[free]
    log(f"[3d] {int(free.sum()):,} new segments of {n_fil:,} filaments: each in its filament's half set")
    if not with_keep:
        return half
    ng = int(inv_g.max()) + 1
    lo, hi = np.full(ng, 2), np.full(ng, -1)
    np.minimum.at(lo, inv_g[~free], half[~free])
    np.maximum.at(hi, inv_g[~free], half[~free])
    keep = ~(free & ((lo != hi) & (hi >= 0))[inv_g])
    if not keep.all():
        log(f"[3d] {int((~keep).sum()):,} new segments left out: they join filament pieces of both half sets")
    return half, keep


def _mix64(x) -> np.ndarray:
    """A 64-bit mix (splitmix64's finaliser) of non-negative integers, as uint64."""
    x = np.asarray(x, np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def tube_keys(project: Project, particle_job, movie, tube) -> np.ndarray:
    """A key per (micrograph id, filament number) of a particle job's segments that names one filament of one picking:
    the Pick job the extraction is of, the micrograph, when that micrograph was picked (a micrograph picked again numbers
    its filaments anew) and the filament number - filament numbers alone are local to one tracing run. -1 for a
    particle that is not a filament segment. (A joined extraction, of no Pick job: its own job number.)"""
    import pandas as pd
    movie = np.asarray(movie, np.int64).reshape(-1)
    tube = np.asarray(tube, np.float64).reshape(-1)
    out = np.full(len(movie), -1, np.int64)
    pj = project.job(particle_job)
    if pj.type not in PARTICLE_JOBS and pj.type != "TemplateMatch":
        pj = project.ancestor(pj, PARTICLE_JOBS)
    ok = np.isfinite(tube) & (tube > 0) & (movie >= 0)
    if pj is None or not ok.any():
        return out
    pick = int(pj.params.get("picks") or 0)
    made = np.zeros(len(movie), np.int64)
    if pick:
        try:
            t = project.pick_table(pick)
            tm = t["movie_id"].to_numpy(np.int64)
            tc = np.round(pd.to_numeric(t["created"], errors="coerce").fillna(0).to_numpy(float) * 1000).astype(np.int64)
            o = np.argsort(tm)
            if len(tm):
                pos = np.minimum(np.searchsorted(tm[o], movie), len(tm) - 1)
                made = np.where(tm[o][pos] == movie, tc[o][pos], 0)
        except (KeyError, ValueError, LookupError):
            pass
    ns = pick or (1 << 40) + int(pj.id)
    k = _mix64(_mix64(_mix64(np.full(len(movie), ns, np.int64)).astype(np.int64) ^ movie).astype(np.int64)
               ^ made)
    k = _mix64(k.astype(np.int64) ^ np.where(ok, tube, 0).astype(np.int64))
    out[ok] = (k[ok] & np.uint64(0x7FFFFFFFFFFFFFFF)).astype(np.int64)
    return out


def group_halves(group, tkey, vote, hist_tkey=(), hist_half=()) -> tuple[np.ndarray, np.ndarray]:
    """One half per group of filament segments (the rule of every round of a continuous refinement). group: (n,)
    label per row (filaments, touching and collinear ones joined); tkey: (n,) its filament's key (tube_keys); vote:
    (n,) the half a row already has (an earlier round's, its pose's: 0 / 1) or -1 (none yet); hist_tkey / hist_half:
    the earlier rounds' segments not among these rows (their filament key and half). A group's half is the majority
    of its rows' votes and its filaments' earlier segments; a tie, or none at all, the hash of its smallest filament
    key (the same every round). Returns (half per row, keep): a row voting for the other half is left out (keep
    False) - never in both halves."""
    group = np.unique(np.asarray(group).reshape(len(np.asarray(group)), -1), axis=0,
                      return_inverse=True)[1].reshape(-1) if len(np.asarray(group)) else np.zeros(0, np.int64)
    tkey = np.asarray(tkey, np.int64).reshape(-1)
    vote = np.asarray(vote, np.int64).reshape(-1)
    n = len(group)
    ng = int(group.max()) + 1 if n else 0
    cnt = np.zeros((ng, 2), np.int64)
    v = vote >= 0
    np.add.at(cnt, (group[v], vote[v].clip(0, 1)), 1)
    ht, hh = np.asarray(hist_tkey, np.int64).reshape(-1), np.asarray(hist_half, np.int64).reshape(-1)
    if len(ht) and n:
        has = tkey >= 0
        uk, first = np.unique(tkey[has], return_index=True)
        g_of = group[has][first]
        pos = np.minimum(np.searchsorted(uk, ht), max(0, len(uk) - 1))
        hit = (uk[pos] == ht) & (ht >= 0) if len(uk) else np.zeros(len(ht), bool)
        np.add.at(cnt, (g_of[pos[hit]], hh[hit].clip(0, 1)), 1)
    rep = np.full(ng, np.iinfo(np.int64).max)
    np.minimum.at(rep, group, np.where(tkey >= 0, tkey, np.iinfo(np.int64).max))
    rep = np.where(rep == np.iinfo(np.int64).max, np.arange(ng), rep)
    h = np.where(cnt[:, 0] > cnt[:, 1], 0, np.where(cnt[:, 1] > cnt[:, 0], 1, uid_half(rep)))
    half = h[group]
    return half, ~v | (vote == half)


def filament_round_halves(project: Project, pj, src, img, half, fixed, known, log=print):
    """The halves of a continuous refinement's round (Live 3D) for its filament segments, after its selection and
    before reconstruction: groups (split_groups: a filament, touching and collinear ones) each in one half
    (group_halves): a row's vote is its uid's half of an earlier round (known: halves.npz's uid, half, movie, x_a,
    y_a, tkey), else its half when fixed (a pose's, a particle picked again in the place of a known one); the
    earlier rounds' segments of its filaments not selected now vote too (a piece selected alone takes its filament's
    half). Rows voting for the minority half of their group are left out of the round (an earlier split, a crossing
    filament, a picking again): never in both halves. Returns (halves, keep) - other particles: as given, kept."""
    import pandas as pd
    from .filament import split_groups as fl_split_groups
    n = len(img)
    keep = np.ones(n, bool)
    if half is None or "rlnHelicalTubeID" not in src.parts or not n:
        return half, keep
    img = np.asarray(img, np.int64)
    tube = pd.to_numeric(src.parts["rlnHelicalTubeID"], errors="coerce").to_numpy(np.float64)[img]
    fil = np.isfinite(tube) & (tube > 0)
    if not fil.any():
        return half, keep
    half = np.asarray(half, np.int64).copy()
    uid = src.parts["celUid"].to_numpy(np.int64)[img]
    mv = src.parts["celMovie"].to_numpy(np.int64)[img]
    tk = tube_keys(project, pj, mv, tube)
    vote = np.where(np.asarray(fixed, bool), half, -1)
    ku = np.asarray(known[0], np.int64) if known is not None and len(known) else np.zeros(0, np.int64)
    if len(ku):
        kh = np.asarray(known[1], np.int64)
        pos = np.minimum(np.searchsorted(ku, uid), len(ku) - 1)
        seen = ku[pos] == uid
        vote[seen] = kh[pos[seen]]                           # (an earlier round's half: the uid keeps it)
        if len(known) >= 6:
            out_ = ~np.isin(ku, uid)
            hist = (np.asarray(known[5], np.int64)[out_], kh[out_])
        else:
            hist = ((), ())
    else:
        hist = ((), ())
    key, _ = fl_split_groups(src.parts, img[fil], float(getattr(src, "box", 0) or 0) * float(getattr(src, "apix", 0) or 0))
    h, k = group_halves(key, tk[fil], vote[fil], *hist)
    half[fil] = h
    keep[np.flatnonzero(fil)[~k]] = False
    if (~keep).any():
        log(f"[live 3D] {int((~keep).sum()):,} filament segments of an earlier round's other half set left out of this "
            "round: each filament stays in one half")
    return half, keep


def particle_tubes(project: Project, particle_job, uids) -> np.ndarray:
    """The filament number (filament_id) of these particles by uid in a particle job (a Select: its extraction's); -1
    for a uid not there or a particle that is not a filament segment."""
    pj = project.job(particle_job)
    if pj.type not in PARTICLE_JOBS and pj.type != "TemplateMatch":
        pj = project.ancestor(pj, PARTICLE_JOBS)
    uids = np.asarray(uids, np.int64)
    out = np.full(len(uids), -1, np.int64)
    if pj is None or not len(uids):
        return out
    tab = project.table(pj, "particles")
    if "filament_id" not in (tab.index.get("columns") or {}):
        return out
    t = tab.read(["uid", "filament_id"])
    tu = np.asarray(t["uid"], np.int64)
    f = np.asarray(t["filament_id"], np.float64)
    if not len(tu):
        return out
    o = np.argsort(tu, kind="stable")
    pos = np.minimum(np.searchsorted(tu[o], uids), len(tu) - 1)
    ok = tu[o][pos] == uids
    v = f[o][pos[ok]]
    out[np.flatnonzero(ok)] = np.where(np.isfinite(v), v, -1).astype(np.int64)
    return out


def _grown_rows(v, rows, new):
    """v's rows at rows, put where new is False in a table of len(new) rows (zeros where new)."""
    v = np.asarray(v)
    out = np.zeros((len(new),) + v.shape[1:], v.dtype)
    out[~new] = v[rows]
    return out


def unposed_rows(poses: dict, rows, new, uid) -> dict:
    """The pose columns with rows for the newcomers (new: zero pose and shift, their uid); a newcomer has no class yet
    (cls -1: refinecore.largest_class leaves it out - a zero would count it in class 1 and could choose the wrong class
    map of a multi-class reference)."""
    out = {k: _grown_rows(v, rows, new) for k, v in poses.items()}
    if "uid" in out:
        out["uid"][new] = np.asarray(uid)[new]
    if "cls" in out and (np.issubdtype(out["cls"].dtype, np.signedinteger) or
                         np.issubdtype(out["cls"].dtype, np.floating)):
        out["cls"][new] = -1
    return out


def _with_unposed(project: Project, job: Job, pj: Job, qj: Job, src, poses: dict, t_start, half, log=print):
    """Refine3D / HeteroRefine search_new: the particles of pj that have no pose at all in qj join the posed ones
    (_posed_particles' rows; duplicates it left out stay out; duplicates of them - picked or aligned centres - left out:
    _with_unposed.duplicates). Returns the source of both, in pj's order, the poses / starting shifts /
    halves with rows for the new ones (zero pose and shift, halves alternating), the image index and the mask of the
    new rows."""
    full = particle_source(project, pj)
    u_all = full.parts["celUid"].to_numpy(np.int64)
    have = np.asarray(project.table(qj, "particles").read(["uid"])["uid"], np.int64)
    posed = src.parts["celUid"].to_numpy(np.int64)
    is_new_all = ~np.isin(u_all, have)
    from .jobinputs import model_input_scope
    scope = model_input_scope(project, pj, qj)     # (an InitialModel's poses on its images job: only the particles it
    if scope is not None:                           # was given - a refinement's, a class's -, never the rest)
        out = is_new_all & ~np.isin(u_all, scope)
        if out.any():
            log(f"[3d] search_new: {int(out.sum()):,} particles of {pj.name} without a pose in {qj.name} left out - "
                f"{qj.name} was not given them (it was given {len(scope):,} particles)")
        is_new_all &= ~out
    _with_unposed.duplicates = dict(duplicates_removed=0)
    if not is_new_all.any():
        return src, poses, t_start, half, np.arange(src.N), np.zeros(src.N, bool)
    keep = np.flatnonzero(np.isin(u_all, posed) | is_new_all)
    new = is_new_all[keep]
    # a newcomer picked again on a posed particle (or twice) is a duplicate: the posed ones stay (fit +inf), of the
    # newcomers the better pick score. Picked OR aligned centres (the one rule, before any half split): a posed
    # particle its shift moved onto a newcomer's pick is the same particle, which would otherwise land in both halves
    order = np.argsort(posed)
    fit = np.where(new, np.nan_to_num(_pick_scores(project, pj, u_all[keep]), nan=-1e30), np.inf)
    picked = _centres(project, pj, u_all[keep])
    aligned = picked.copy()
    aligned[~new] += np.asarray(t_start, np.float64)[order[np.searchsorted(posed[order], u_all[keep][~new])]]
    k_, dinfo = remove_duplicates(project, job, pj, u_all[keep], full.parts["celMovie"].to_numpy(np.int64)[keep], fit,
                                  picked=picked, aligned=aligned, group=filament_groups(full.parts, keep), log=log,
                                  what="particles without a pose")
    _with_unposed.duplicates = dinfo
    if not k_.all():
        keep, new = keep[k_ | ~new], new[k_ | ~new]
    full.subset(keep)
    full.path = src.path
    order = np.argsort(posed)
    rows = order[np.searchsorted(posed[order], u_all[keep][~new])]       # posed row of each old particle, in order
    n = len(keep)

    grow = functools.partial(_grown_rows, rows=rows, new=new)
    poses = unposed_rows(poses, rows, new, u_all[keep])
    t_start = grow(t_start)
    if half is not None:
        half = grow(half)
        half[new] = uid_half(u_all[keep][new])  # (deterministic: the same particle always lands in the same half)
    log(f"[3d] {int(new.sum()):,} of {n:,} particles of {pj.name} have no pose in {qj.name}: they search first")
    return full, poses, t_start, half, np.arange(n), new


def mask_to_box(m, apix_m: float, b: int, apix: float, shift_a=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A mask (z, y, x; any box shape, cubic voxels of apix_m) on a b^3 grid at apix, clipped to 0..1, with its centre
    voxel (n // 2 along each axis) at voxel b // 2 + shift_a / apix (shift_a x, y, z in A; under 0.001 voxel: none).
    It is placed as map_to_box places a map and resampled by the same exact Fourier crop / pad, but 0 beyond the
    mask's box: a box that is not a cube is padded with 0, never with its edge value (cube_map's rule for maps: a
    slab mask, whose faces are 1, became a whole-box mask). A cube with shift_a 0 is map_to_box's result itself (masks
    made on the map's grid: unchanged); a shift is moved by whole voxels exactly and by the remaining fraction of a
    voxel linearly (no values outside 0..1, no ringing at a hard mask edge)."""
    v = m.float().cpu() if torch.is_tensor(m) else torch.from_numpy(np.array(m, np.float32))
    if len(set(v.shape)) > 1:                       # (each axis's centre voxel n // 2 on the cube's, as cube_map)
        n = max(v.shape)
        c = torch.zeros((n,) * 3, dtype=v.dtype)
        c[tuple(slice(n // 2 - s // 2, n // 2 - s // 2 + s) for s in v.shape)] = v
        v = c
    s = np.asarray(shift_a, np.float64)[::-1] / float(apix)          # z, y, x voxels
    if not np.any(np.abs(s) > 1e-3):                # (a thousandth of a voxel: the same place, float noise)
        return np.clip(map_to_box(v, apix_m, b, apix).cpu().numpy(), 0, 1)
    nb = max(int(b), int(math.ceil(v.shape[0] * apix_m / apix)) + 2)   # the whole mask on the target's voxels
    w = map_to_box(v, apix_m, nb, apix).cpu().numpy()
    si = np.round(s).astype(np.int64)
    sf = s - si
    # output voxel j (with one voxel's margin: j' = j + 1) takes w at j - b // 2 - s + nb // 2
    lo = np.array([nb // 2 - b // 2 - 1], np.int64) - si             # w index of j' = 0, per axis
    win = np.zeros((b + 2,) * 3, np.float32)
    src = [slice(max(0, l), min(nb, l + b + 2)) for l in lo]
    dst = [slice(x.start - l, x.stop - l) for x, l in zip(src, lo)]
    if all(x.stop > x.start for x in src):
        win[tuple(dst)] = w[tuple(src)]
    if np.any(np.abs(sf) > 1e-3):
        from scipy import ndimage
        win = ndimage.shift(win, sf, order=1, mode="constant", cval=0.0)
    return np.clip(win[1:-1, 1:-1, 1:-1], 0, 1)


def map_grid(path: str) -> tuple[np.ndarray, tuple, float]:
    """(origin (x, y, z A of voxel 0), size (x, y, z voxels), pixel size) of a map file as voltools._read reads it: file
    axis order, voxels that are not cubes resampled to cubic voxels of the finest spacing (voxel 0 in place), the origin
    from the header, else n?start x the spacing (maputil.mrc_origin)."""
    import mrcfile
    from .maputil import anisotropic, cubic_shape, header_voxel_sizes, mrc_axes, mrc_origin
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        crs = (int(h.nx), int(h.ny), int(h.nz))
        axes = mrc_axes(h)
        vs = header_voxel_sizes(h)
        ap = float(f.voxel_size.x)
    xyz = [crs[axes.index(k)] for k in (1, 2, 3)]
    if anisotropic(vs):                              # (read_mrc(cubic=True): cubic voxels of the finest spacing)
        ap = float(min(vs))
        xyz = list(cubic_shape(xyz[::-1], vs))[::-1]
    return np.asarray(mrc_origin(path, ap), np.float64), tuple(int(n) for n in xyz), ap


def map_centre_a(path: str) -> np.ndarray:
    """A for x, y, z of the voxel of a map file that map_to_box puts at the box centre: voxel n // 2 along each axis
    of the map as voltools._read reads it (map_grid)."""
    o, xyz, ap = map_grid(path)
    return o + np.array([n // 2 for n in xyz], float) * ap


def like_path(project: Project, like, log=None) -> str | None:
    """The map file a mask goes with: a map file's path (.mrc / .map / .ccp4), or a job (its map: jobinputs.map_paths of
    map_job's job, else its first half map; "job:class" - class_like - that class's map, else the largest class's);
    None when there is none. log: told when the map could not be found for an error (the mask then goes centre on
    centre)."""
    if like is None:
        return None
    try:
        if isinstance(like, str) and like.lower().endswith((".mrc", ".map", ".ccp4")):
            p = project.abs(like)
        else:
            from .jobinputs import map_paths
            cls = 0
            if isinstance(like, str) and ":" in like:
                like, k = like.rsplit(":", 1)
                cls = int(k) if k.strip().isdigit() else 0
            j = map_job(project, like)
            mp = map_paths(j, cls, project)
            p = mp.get("map") or mp.get("half1")
        return p if p and os.path.isfile(p) else None
    except Exception as e:                  # noqa: BLE001 - no map: the mask is placed centre on centre, as before (said)
        if log is not None:
            log(f"[mask] the map the mask goes with ({like}) could not be found ({type(e).__name__}: {e}): the mask is "
                f"placed centre on centre")
        return None


def centred_origin(origin, n_xyz, apix: float) -> bool:
    """Whether a header origin (x, y, z A) is the centred one of its own box (n x, y, z voxels at apix): -n / 2 x apix
    on every axis, within half a voxel (voxel n // 2, n / 2 or (n - 1) / 2 at 0)."""
    o = np.asarray(origin, np.float64)
    c = 0.5 * np.asarray(n_xyz, np.float64) * float(apix)
    return bool(np.all(np.abs(o + c) <= (0.5 + 1e-3) * float(apix)))


def mask_shift(m_shape_zyx, m_apix: float, m_origin, map_origin, map_xyz, map_apix: float, own: bool = False):
    """(shift_a for mask_to_box, in_map_frame) of a mask (shape (z, y, x), pixel size, header origin x, y, z A) put
    with a map (origin, size x, y, z, pixel size) whose centre voxel goes on the grid's centre. A mask origin of 0 is
    unset (many programs write none) and carries no frame information: centre on centre, as maps are placed, whatever
    the map's origin (a 64^3 mask at 2 A without one on a 128^3 map at 1 A with origin (-64, -64, -64) A: read as
    coordinates it moved 64 A per axis), never in the map's frame (a zero stamp on a region map is a coincidence: with
    a stamp of 0.01 A the same mask was moved by the region's centre, with 0 not). A mask with an origin is placed by
    its coordinates in A (a mask cut out of a larger box or moved) and is then in the map's frame. own (a mask written
    by a job here, which jobs relate centre on centre): by coordinates only when the map carries an origin too - a
    refinement writes its maps at origin 0, so a job's mask stays centre on centre on them; a MaskCreate mask keeps
    its map's origin, so one made on an imported crop goes to the crop's place in the full imported map. Against a map
    without an origin an outside mask's origin is a translation too (in the map's own box and pixel size as well: a
    header saying +8 A moves it 8 A). A centred origin (the -n / 2 x apix of the mask's own box: RELION's and
    ChimeraX's convention for a whole map) says no more than 0 and is placed centre on centre, also when the mask is
    smaller than the map: a 32^3 mask at 1 A with origin (-16, -16, -16) on an unstamped 64^3 map keeps its centre on the
    map's centre (read as a crop it moved 32 A per axis and lost most of its voxels). A crop is recognised by an origin
    that is not its own box's centred one."""
    mo, lo = np.asarray(m_origin, np.float64), np.asarray(map_origin, np.float64)
    m_xyz = tuple(int(n) for n in m_shape_zyx[::-1])
    tol = 1e-3 * min(float(m_apix), float(map_apix))
    zero, map_zero = (not np.any(np.abs(x) > tol) for x in (mo, lo))
    if zero or (map_zero and (own or centred_origin(mo, m_xyz, m_apix))):
        return np.zeros(3), False
    c_m = mo + np.array([n // 2 for n in m_xyz], float) * m_apix
    c_l = lo + np.array([n // 2 for n in map_xyz], float) * map_apix
    return c_m - c_l, True


def region_box_mask(project: Project, lp: str, m_shape_zyx, m_apix: float, m_origin, map_origin,
                    map_xyz, map_apix: float) -> bool:
    """Infer the frame of a same-grid mask without a usable origin for a zero-stamped region reference.

    A mask exported from a zero-stamped region has the region's box and pixel size. With a stamped reference, an
    originless 16^3 crop of a 32^3 consensus can also match the region's grid and must still move by the region's
    offset. When both maps have the same grid, require the mask's coordinates or its source job."""
    tol = 1e-3 * min(float(m_apix), float(map_apix))
    m_xyz = tuple(int(n) for n in m_shape_zyx[::-1])
    if np.any(np.abs(np.asarray(m_origin, np.float64)) > tol) and not centred_origin(m_origin, m_xyz, m_apix):
        return False                  # (the centred origin of its own box says no more than 0: mask_shift's rule)
    if m_xyz != tuple(map_xyz) or abs(float(m_apix) / float(map_apix) - 1) >= 1e-4:
        return False
    from .frames import centre, consensus_geometry, frame_of
    fr = frame_of(project, lp)
    if not fr or not fr.get("of"):
        return False
    try:
        _, n_c, a_c = consensus_geometry(project, project.job(fr["of"]))
    except (KeyError, ValueError, OSError):
        return False
    if n_c is None:
        return False
    if int(n_c) == int(map_xyz[0]) and abs(float(a_c) / float(map_apix) - 1) < 1e-4:
        if np.any(centre(fr)):
            raise ValueError(f"The region reference {os.path.basename(lp)} and its consensus map have the same box "
                             "and pixel size. Select a MaskCreate job made on the intended map or supply a mask "
                             "with its origin.")
        return False
    return not np.any(np.abs(map_origin) > tol)


def mask_file(project: Project, ref) -> tuple[str, bool]:
    """(path, own) of a mask setting: a job holding a mask (its mask.mrc / sharpen_mask.mrc) or an .mrc path (absolute
    or relative to the project). own: written by a job of this project (a job's mask, or a file in jobs/) - on its
    map's grid, which jobs relate centre on centre whatever the headers' origins say."""
    if str(ref).endswith(".mrc"):
        path = project.abs(ref)
        jobs_dir = os.path.join(os.path.abspath(project.root), "jobs") + os.sep
        return path, os.path.abspath(path).startswith(jobs_dir)
    mj = project.job(ref)                       # a MaskCreate job, or any job holding a mask (an ImportMap given one)
    path = mj.find("mask.mrc") or mj.find("sharpen_mask.mrc")       # a MaskCreate's, a refinement's, Sharpen's
    if path is None:
        raise ValueError(f"{mj.name} has no mask.mrc")
    return project.abs(path), True


def mask_weight(project: Project, ref, apix: float) -> float:
    """The whole weight (sum, clipped to 0..1) of a mask setting's file on a grid at apix, wherever it lies: its voxel
    sum x (its pixel size / apix)^3 (what a placement at apix sums to when nothing is cut off)."""
    return mask_stats(project, ref, apix)[0]


def mask_stats(project: Project, ref, apix: float) -> tuple[float, float]:
    """(mask_weight, the file's peak clipped to 0..1). Summed slab by slab from the file mapped in memory (the sum of
    every voxel: axis order does not change it); a file whose voxels are not cubes is read as maps are (read_mrc
    cubic). The whole file, a float64 copy and its clipped copy were 5 x its float32 bytes at once (40 GiB for a
    1024^3 mask)."""
    import mrcfile
    from . import pathmap
    from .maputil import anisotropic, header_voxel_sizes
    path, _ = mask_file(project, ref)

    def stats(d, ap):
        tot, top = 0.0, 0.0
        step = max(1, int((1 << 19) // max(1, d.shape[1] * d.shape[2])))
        for z in range(0, d.shape[0], step):
            a = np.array(d[z:z + step], np.float32)
            np.clip(a, 0, 1, out=a)
            tot, top = tot + float(a.sum(dtype=np.float64)), max(top, float(a.max()) if a.size else 0.0)
        return tot * (float(ap) / float(apix)) ** 3, top
    try:
        with mrcfile.mmap(pathmap.native(path), mode="r", permissive=True) as f:
            d = f.data
            if d is None or d.ndim != 3 or anisotropic(header_voxel_sizes(f.header)):
                raise ValueError("not a plain 3D map")
            return stats(d, f.voxel_size.x)
    except (ValueError, OSError, TypeError):
        pass
    m, ap = read_mrc(path, cubic=True)
    return stats(np.asarray(m, np.float32), ap)


def load_mask(project: Project, ref: str, b: int, apix: float, frame=False, like=None, log=None,
              edge_check: bool = True, placed=None) -> np.ndarray:
    """A mask for a map of box b at apix: a MaskCreate job (its mask.mrc) or an .mrc path (absolute or relative to
    the project), put on that grid (mask_to_box) and clipped to 0..1. frame: the frame of the maps it goes with
    (frames.py: a region's record, None = the consensus frame) - a mask made in another frame (on a region-frame map:
    frames.frame_of) is moved into it; False: as stored (a job working in its input's own frame, whatever it is).

    Placement: the mask file is read as a map is (maputil.read_mrc cubic: its axis order, voxels that are not cubes
    resampled to cubes). like: the map whose grid b / apix follows (map_to_box: its centre voxel on b // 2) - a map
    path or a job holding a map. The mask is placed against that map by mask_shift: with a header origin (or n?start)
    by its coordinates in A against the map's - a mask cut out of a larger box or moved in ChimeraX lands where it was
    made - and the placed mask is then in that map's frame (a mask exported on a region-frame map's grid is not moved
    again by frame); origin 0 (unset): centre on centre, in its own frame. An outside mask defaults to the consensus
    frame. With a zero-stamped region reference, a matching grid can identify the region (region_box_mask). If the
    region and consensus grids match, use a mask with coordinates or a MaskCreate job to identify its frame.
    A job's mask goes by coordinates only against a map that has an origin too (mask_shift own), else centre on centre
    as maps are placed; like None: centre on centre. Masks made here on the map's grid come out exactly as before
    (mask_to_box with no shift is map_to_box). log: told when an outside mask without an origin in another box than
    the map's is placed centre on centre (a mask cut out of another box lands there only with its origin).
    edge_check off: no refusal of a mask its header moves mostly out of this box (for a caller that cuts a part of the
    box and judges that part against the whole mask itself: RecentredFrame.mask). placed: called with the mask on this
    grid before its move into frame (RecentredFrame.mask reads there whether the grid cut it off: the move can carry
    a clipped face into the grid's interior)."""
    path, own = mask_file(project, ref)
    m, ap = read_mrc(path, cubic=True)
    if m.ndim != 3:
        raise ValueError(f"mask {os.path.basename(path)}: not a 3D map (shape {tuple(m.shape)})")
    shift, src = np.zeros(3), ref                 # src: whose frame the placed mask is in (frames.frame_of)
    lp = like_path(project, like, log=log)
    if lp is not None:
        from .maputil import mrc_origin
        mo = np.asarray(mrc_origin(path, ap), np.float64)
        lo, l_xyz, l_ap = map_grid(lp)
        shift, in_map = mask_shift(m.shape, ap, mo, lo, l_xyz, l_ap, own=own)
        if in_map or (frame is not False and not own and region_box_mask(project, lp, m.shape, ap, mo, lo, l_xyz, l_ap)):
            src = lp                              # (placed against the map: in its frame - a region map's, stamped)
        elif log is not None and not own and not np.any(np.abs(mo) > 1e-3 * ap) and (
                tuple(m.shape[::-1]) != tuple(l_xyz) or abs(ap / l_ap - 1) > 1e-4):
            log(f"[mask] {os.path.basename(path)} has no origin in its header (0 = unset): placed centre on centre on "
                f"{os.path.basename(lp)} ({m.shape[2]} x {m.shape[1]} x {m.shape[0]} px at {ap:.4g} A on "
                f"{l_xyz[0]} x {l_xyz[1]} x {l_xyz[2]} at {l_ap:.4g} A); a mask cut out of another box lands where it "
                f"was made only with its origin - write it with one, or make it with MaskCreate on this map")
    out = mask_to_box(m, ap, b, apix, shift)
    if edge_check and np.any(np.abs(shift) > 1e-3 * apix):   # (what the box holds of it, against the mask centred)
        vol_c = float((mask_to_box(m, ap, b, apix) >= 0.5).sum())
        vol_on = float((out >= 0.5).sum())
        if vol_c > 0 and vol_on < 0.5 * vol_c:
            raise ValueError(f"mask {os.path.basename(path)}: placed by its header's origin "
                             f"({', '.join(f'{x:g}' for x in mo)} A) against the map's "
                             f"({', '.join(f'{x:g}' for x in lo)} A), it lies mostly outside the map's box "
                             f"({100 * vol_on / vol_c:.0f} % of what the box holds of it centred; {b}^3 at "
                             f"{apix:.4f} A/px): make the mask on this map, or give it the map's origin")
    if placed is not None:
        placed(out)
    if frame is not False:
        from .frames import frame_of, move
        out = move(out, apix, frame_of(project, src), frame)
    return out


MAP_START_SETTLE = 4     # Refine3D from a map alone (the poses found by one global search, a second at iteration 2):
                         # the step keeps its starting size until iteration 4 (abinitio.refine_particles settle_from).
                         # After the global search < 30 % of the poses moved off the grid centre, so the step halved
                         # from iteration 2 and the refinement settled in a worse optimum. Map-model band mean (same
                         # start, particles and scorer; 1 = halve as before -> 4): HCN1 C4 default 0.469 -> 0.516, High
                         # resolution 0.500 -> 0.571, Membrane or flexible 0.592 -> 0.612; CB1 0.429 -> 0.457 / 0.503 ->
                         # 0.526 / 0.528 -> 0.545; beta-gal D2 4.3k 0.661 -> 0.643 (resolution, half-map FSC and Q equal
                         # or better) / 0.667 -> 0.670 / 0.653 -> 0.654; reruns identical to 4 digits. Runs with
                         # global_iters > 2 keep 1: all orientations every iteration to 10 instead (global_iters 10) gained
                         # less with it (HCN1 MF 0.620 alone, 0.627 with; CB1 0.557 / 0.548; beta-gal MF 0.652 / 0.630)


MAP_START_ANNEAL = 2      # Refine3D from a map alone, anneal_iters 0: from this iteration to the one before the last
                         # each particle is shared among its distinct candidate poses (annealed multi-basin
                         # marginalisation, kept to the end) when the poses are not decided at the first of them:
                         # abinitio.refine_particles turns it off when the median particle's best candidate is decided
                         # MAP_START_DECIDED or more (annealmarg max_decided; a sample of 4,000, or the first search of
                         # a smaller set). Why: one global search at 30 A can leave most poses in wrong basins, and
                         # hard assignment then makes a reference that holds them there. EMPIAR-10309 (A2A - mini-Gs -
                         # Nb35 in a micelle, 137 kDa, 128k, box 160 A, from EMD-4390 at 30 A) read 10.03 A, poses
                         # ~random against the deposited ones (median 135 deg); more global searches (global_iters 10,
                         # grid or beam), no rescues, starts at 15 / 20 A, no mask, no local_reg, soft local
                         # insertion and 25 iterations all stayed there, and from the deposited poses the same
                         # refinement held them (4.01 A, median 3.6 deg). RELION 5 left the same start over 14
                         # iterations of soft global searches (5.02 - 5.73 A). Annealed iterations 2-5 / 2-7 / 2-8 /
                         # 2-9 (n_iter 10): 6.69 / 5.53 / 5.02 / 4.72 A, median pose error 93 / 29 / 23 / 21 deg, the
                         # job 187 / 268 / 316 / 358 s (100 s without). The median particle's best candidate held 0.23
                         # of its weight (T = 2) at iteration 2
MAP_START_LATE_RESCUE = (5, 7)  # Refine3D from a map alone, late_rescue_auto and late_rescue_iters empty: late
                         # rescues at these iterations over every particle (late_rescue_frac). Why: from a 30 A start
                         # map a third of a 124 kDa C1 particle's poses stayed > 30 deg off independent poses after
                         # the 30 A search and the early rescues (cryoSPARC NU 6.5 %); decided at the current
                         # resolution 35 -> 25 %; with insertion "final", map-model FSC +0.012 to +0.059 on 12 of 14
                         # public sets with docked models, one unchanged, an RNA cage -0.003
                         # (records/benchmarks/refine-po-small.md). Refinements from poses (continuations,
                         # chains, Live rounds) have none: not measured there, and they would hold off convergence.


def relax_defers_soft(s, helical: bool, sym_used: str) -> bool:
    """With sym_relax the soft final iteration waits for the relaxed pass (the run's last reconstruction): True when
    that pass will run (a non-helical refinement with a point group above C1)."""
    return bool(getattr(s, "sym_relax", False)) and not helical and str(sym_used).upper() != "C1"


def late_rescue_of(s, from_map: bool) -> tuple:
    """The iterations (1-based, at most n_iter) that run a late rescue: late_rescue_iters as set; when empty, a start
    from a map alone with late_rescue_auto gets MAP_START_LATE_RESCUE; late_rescue_frac 0: none."""
    if float(getattr(s, "late_rescue_frac", 1.0) or 0.0) <= 0:
        return ()
    its = tuple(int(x) for x in (getattr(s, "late_rescue_iters", ()) or ()))
    if not its and from_map and getattr(s, "late_rescue_auto", False):
        its = MAP_START_LATE_RESCUE
    return tuple(i for i in its if 1 < i <= int(s.n_iter))


MAP_START_DECIDED = 0.2   # guard sets at iteration 2 (T = 2): beta-gal 0.96, T20S 0.79, HCN1 0.49, CB1 0.36; EMPIAR-10309 0.08
MAP_START_N_ITER = 14    # ... and at the default n_iter the run then has this many iterations (annealed to the 13th;
                         # any other n_iter is kept - the settings hold every value, a form sends all of them, so a 10
                         # typed in cannot be told from the default):
                         # EMPIAR-10309 map-model 0.268 -> 0.371 (RELION 0.30 - 0.33), 4.72 -> 4.46 A, 353 -> 652 s
MAP_START_TEMPS = (4.0, 2.0)  # first and last temperature (annealmarg t_start / t_end): cooling to the local
                         # marginalisation's 2 by the last annealed iteration. EMPIAR-10309 map-model FSC 5.14-4.11 A
                         # (6GDG) 0.207 at 4 throughout, 0.281 with 4 -> 2, 0.271 with 6 -> 2; anneal_hold off 0.269


def map_start_anneal(s) -> dict | None:
    """refine_particles' anneal_basins for a Refine3D start from a map alone with anneal_iters 0 (MAP_START_ANNEAL:
    on only where the first annealed search finds the poses undecided), or None (anneal_iters set, n_iter too short,
    helical, or a setting refine_particles runs only without anneal_basins - particle_weights, coarse_sample - so that
    such a run is the run it was). The annealing policy is the current one when the job's is not known (0)."""
    if int(getattr(s, "anneal_iters", 0) or 0) > 0 or float(getattr(s, "helical_rise_a", 0) or 0) > 0 \
            or getattr(s, "particle_weights", False) or int(getattr(s, "coarse_sample", 0) or 0) > 0:
        return None
    at = tuple(range(MAP_START_ANNEAL, int(s.n_iter)))
    if not at:
        return None
    from . import annealmarg
    pol = int(getattr(s, "anneal_policy", annealmarg.POLICY) or 0)
    a = annealmarg.policy(pol if pol in annealmarg.POLICIES else annealmarg.POLICY)
    a.update(at=at, t_start=MAP_START_TEMPS[0], t_end=MAP_START_TEMPS[1], min_decided=0.0,
             max_decided=MAP_START_DECIDED, auto=True,
             extend_to=MAP_START_N_ITER if int(s.n_iter) == Refine3DSettings.n_iter else 0)
    extra = os.environ.get("CELERIS_ANNEAL_OPTS")     # (research, as anneal_arg)
    if extra:
        a.update(json.loads(extra))
    return a


def parse_climb_settle(value: str):
    """(research switch) a CELERIS_CLIMB_SETTLE value: None unset, else
    the iteration (a positive integer) from which a start from a map alone may halve its step; else ValueError.
    Process-wide, read once at import, applies to old jobs run in this process: research use only, set per process,
    never in a dashboard's environment."""
    v = (value or "").strip()
    if not v:
        return None
    if not v.isdigit() or int(v) < 1:
        raise ValueError(f"CELERIS_CLIMB_SETTLE={v!r}: must be a positive integer (an iteration, 1-based)")
    return int(v)


CLIMB_SETTLE = parse_climb_settle(os.environ.get("CELERIS_CLIMB_SETTLE", ""))
MASK_MODES = ("auto", "static", "none")
MASK_WORDS = MASK_MODES + ("dynamic", "sphere", "off", "")     # (solvent_mask_arg's words that name no mask job / file)


def given_mask(v) -> str:
    """A mask setting that names a mask (a MaskCreate job / .mrc), stripped; "" for a mode word (MASK_WORDS: auto,
    dynamic, static, none, sphere, off) or nothing."""
    m = str(v or "").strip()
    return "" if m.lower() in MASK_WORDS else m


def helix_jobs(project: Project, ref) -> list:
    """The HelicalSymmetry (or older HelicalIndex / Scan / Search) job a helix setting names, as a list to add to a job's inputs (lineage, Delete
    with what uses it); [] for 0 / none."""
    r = str(ref or "").split(":")[0].strip()
    if not r or r.lower() == "none" or r == "0":
        return []
    try:
        j = project.job(int(r) if r.isdigit() else r)
    except (KeyError, ValueError):
        return []
    return [] if j.status == "deleted" else [j]


def mask_jobs(project: Project, mask) -> list:
    """The job a mask setting names (a job number / name: a MaskCreate job, or a job that wrote the mask it used -
    jobinputs.validate_connections checks that it holds one), as a list to add to a job's inputs - so the queue runs
    the job after its mask exists (a Sharpen queued with mask=<a queued MaskCreate> started beside it and failed
    reading a mask not yet written; a refinement given a queued refinement's mask the same); [] for auto / static /
    none / an .mrc path, or a job in the Trash."""
    m = str(mask or "").strip()
    if not m or m.lower() in ("auto", "dynamic", "static", "none", "sphere", "off", "refine", "halves") or m.endswith(".mrc"):
        return []
    try:
        j = project.job(int(m) if m.isdigit() else m)
    except (KeyError, ValueError):
        return []
    return [] if j.status == "deleted" else [j]


def class_like(rj, cls: int = 0):
    """A load_mask like for a reference job's map: the job, or "job:class" when the refinement starts from one of its
    class maps (like_path then reads that class's map, not the largest class's)."""
    if rj is None or not cls:
        return rj
    return f"{getattr(rj, 'id', rj)}:{int(cls)}"


def refine_mask_like(s, rj, qj, cls: int = 0):
    """The map a refinement's given mask is placed against (load_mask like): its reference_map file when one is set
    (it replaces the reference job's map), else the reference job (its class cls's map: class_like), else the poses
    job."""
    return str(getattr(s, "reference_map", "") or "").strip() or (class_like(rj, cls) if rj is not None else qj)


def _fixed_mask(project, ref, b, apix, like, frame=False, log=None, moves=None):
    """A given mask (MaskCreate job / .mrc) loaded as load_mask does. Only when `like` (the parent refinement or
    Reconstruct) used the same mask and recorded mask_transforms - the centre shifts and turn a weak symmetry check
    applied to it (symalign.weak_moves), and those its own parents applied - are they replayed on this grid, so the
    mask stays in the parent's map frame. Every other case is load_mask as before. moves: extended with the steps."""
    m = torch.as_tensor(load_mask(project, ref, b, apix, frame=frame, like=like, log=log))
    like = _mask_frame_job(project, like)   # (a Sharpen / DensityModify map: its refinement's frame and record)
    if getattr(like, "type", None) not in ("Refine3D", "Reconstruct"):
        return m
    try:                                    # (dev never read the parent's summary here: an unreadable one is
        steps = (project.summary_of(like) or {}).get("mask_transforms") or []   # no moves, not a failed mask)
    except Exception:       # noqa: BLE001
        steps = []
    old = str(like.params.get("mask") or "").strip()
    if not steps or not given_mask(old):
        return m
    try:                                    # (the same mask by any spelling: job id, job name or file)
        same = os.path.realpath(mask_file(project, old)[0]) == os.path.realpath(mask_file(project, ref)[0])
    except (KeyError, ValueError, OSError):
        same = False
    if not same:
        return m
    from .symalign import move_volume
    if log is not None:
        log(f"[3d] mask {ref}: moved as {like.name} moved it after its weak symmetry check")
    if moves is not None:
        moves.extend(steps)
    return move_volume(m, apix, steps).clamp(0, 1)


def header_held(moves, k: int, shift) -> list:
    """mask_transforms (moves) of a region-frame refinement started without poses whose symmetry centring (shift, x y z
    A) went into its frame record, which sets every written map's header origin: a continuation's load_mask places
    the mask against that map by the record - by its coordinates, or moved into the frame (frames.move) - before the
    moves are replayed, so the record's shift is taken back first, (-shift, no turn), and every move then replays as
    the job made it (its parents' turns, moves[:k], come before its own centring). Unchanged when the job's own frame
    move (moves[k], symalign.frame_moves' first entry) shifted nothing."""
    out = [tuple(m) for m in moves]
    if k < len(out) and np.any(np.asarray(out[k][0], np.float64)):
        back = np.round(-np.asarray(shift, np.float64), 3) + 0.0
        out.insert(0, (back.tolist(), None))
    return out


def _mask_frame_job(project, like, depth: int = 6):
    """The refinement (or Reconstruct) behind a map job whose map keeps its frame (frames.FOLLOWERS: a Sharpen or
    DensityModify of it, and so on), else like itself: _fixed_mask reads that job's mask and mask_transforms."""
    from .frames import FOLLOWERS
    from .jobinputs import parse_ref
    j = like
    for _ in range(depth):
        key = FOLLOWERS.get(getattr(j, "type", None))
        v = (j.params or {}).get(key) if key else None
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if v in (None, "", 0):
            return j
        try:
            j = project.job(parse_ref(v)[0])
        except Exception:       # noqa: BLE001 - a job that cannot be read: the map job itself (no moves)
            return like
    return j


_WEAK_BEHIND = {"Sharpen": "refine", "DensityModify": "maps", "VolumeTools": "map", "Polish": "refine"}
# (a map or poses job made from one refinement: the record that warns is that refinement's)


def _weak_source(project, ref, depth: int = 6):
    """(job, its weak symmetry_frame record) behind ref: ref itself when its summary holds one (symalign.weak_frame),
    else the job its Sharpen / DensityModify / VolumeTools map or Polish poses were made from, and so on. (None, None)
    when there is none (any job unreadable: none - a warning only)."""
    from .jobinputs import parse_ref
    from .symalign import weak_frame
    j = ref
    for _ in range(depth):
        if j is None:
            break
        try:
            if f := weak_frame(project.summary_of(j)):
                return j, f
            key = _WEAK_BEHIND.get(j.type)
            v = (j.params or {}).get(key) if key else None
            if isinstance(v, (list, tuple)):
                v = v[0] if v else None
            if v in (None, "", 0):
                break
            j = project.job(parse_ref(v)[0])
        except Exception:       # noqa: BLE001 - a job or summary that cannot be read carries no warning
            break
    return None, None


def _inherit_weak_frame(project, parents, summ):
    """A refinement or Reconstruct that continues a weak-frame parent in the same group without a search of its own
    keeps the parent's record and warning (summary inherited_symmetry_frame, source_job), never its transform.
    parents: the job (or jobs, first found wins: the reference, then the poses) it continues; each is followed back
    through the maps and poses made from a refinement (_weak_source). An InitialModel parent whose start imposed the
    group in a weak frame gives its warning as initial_model_frame (display only: weak_frame does not read it, so
    nothing that depends on a weak frame changes)."""
    from .symalign import initial_frame_warning
    if summ.get("symmetry_frame"):
        return
    parents = [p for p in (parents if isinstance(parents, (list, tuple)) else [parents]) if p is not None]
    for parent in parents:
        src, f = _weak_source(project, parent)
        if f:
            source = f.get("source_job", src.name)
            summ["inherited_symmetry_frame"] = dict(f, source_job=source)
            if w := f.get("warning"):
                summ["warnings"] = [f"From {source}. {w}", *summ.get("warnings", [])]
            return
    for parent in parents:
        try:
            psumm = project.summary_of(parent) or {}
        except Exception:       # noqa: BLE001 - a warning only
            continue
        im = psumm.get("initial_model_frame") if parent.type != "InitialModel" else None
        w = initial_frame_warning(psumm) if parent.type == "InitialModel" else (im or {}).get("warning")
        if w:
            source = (im or {}).get("source_job") or parent.name
            summ["initial_model_frame"] = dict(source_job=source, warning=w)
            summ["warnings"] = [f"From {source}. {w}", *summ.get("warnings", [])]
            return


def solvent_mask_arg(project: Project, mode: str, b: int, apix: float, refs: list, res_a: float, diameter_a: float,
                     log=print, frame=False, like=None, rf=None, rf_like=None, moves=None):
    """A refinement's mask setting -> refine_particles(solvent_mask=...): "auto" (dynamic: made from each model's map
    every iteration below 15 A), "static" (made once from each starting reference with masking.auto_mask, then
    fixed), "none" (no solvent mask: the soft particle sphere only; "sphere" is the same), or a MaskCreate job /
    .mrc path (that mask, fixed, for every model: load_mask, like = the map the grid follows). refs: the starting
    maps (real, b^3), one per model. rf: a re-centred region's frame (subtract.RecentredFrame) - a given mask is placed
    once, about the region's centre (rf.mask, against rf_like when given, else the consensus job's map), never first on
    a grid about the consensus centre (that load refused a mask inside the region's box but off the consensus one's)."""
    m = str(mode or "auto").strip()
    if m.lower() in ("auto", "dynamic"):
        return "auto"
    if m.lower() in ("none", "sphere", "off", ""):
        return None
    if m.lower() == "static":
        from .masking import auto_mask, lowpass_dynamic
        out = []
        r_ = max(res_a, 2.2 * apix)
        for r in refs:          # (an alignment mask: the low-pass as it always was, as the dynamic one's)
            out.append(auto_mask(torch.as_tensor(r).float(), apix, res_a=r_, lowpass_a=lowpass_dynamic(r_),
                                 diameter_a=diameter_a))
        log(f"[3d] static solvent mask from the starting map{'s' if len(out) > 1 else ''}: "
            + ", ".join(f"{float(x.mean()) * 100:.1f}%" for x in out) + " of the box")
        return out if len(out) > 1 else out[0]
    try:
        if rf is not None:
            return torch.as_tensor(rf.mask(project, m) if rf_like is None else rf.mask(project, m, like=rf_like))
        return _fixed_mask(project, m, b, apix, like, frame, log, moves)
    except Exception as e:
        raise ValueError(f"mask {mode!r}: not one of {MASK_MODES} and not a MaskCreate job / .mrc file ({e})") from e


def map_job(project: Project, ref) -> Job:
    """The job whose map goes with a poses job: a Subtract or SymExpand job's poses are those of the refinement whose
    map it used (expanded copies: that map's symmetry copies), so that refinement's; a Subtract that reverted to the
    original particles: that of the subtraction it reverted."""
    j = project.job(ref)
    for _ in range(64):
        if j.type not in ("Subtract", "SymExpand"):
            return j
        if j.type == "Subtract" and j.params.get("revert"):     # the original particles of a subtraction: the map that
            j = project.job(j.params["subtracted"])            # subtraction used (the poses were carried to its frame)
            continue
        if j.params.get("poses") in (None, "", 0):
            raise ValueError(f"{j.name} has no poses job")
        j = project.job(j.params["poses"])
    raise ValueError(f"{project.job(ref).name}: the poses jobs behind it go round in a circle")


def label_job(project: Project, ref) -> Job:
    """The job whose class numbers a poses job's cls column holds: map_job, then back through the jobs that carry
    their input's labels without having classes of their own (a Reconstruct of chosen classes keeps its poses job's
    cls) to the one that made them. A job behind it that is no longer in the project (deleted), or a chain that
    goes round: the trace stops at the last job found - its saved labels are what there is, as before the trace."""
    try:
        j = map_job(project, ref)
    except (KeyError, ValueError):
        return project.job(ref)
    seen = {j.id}
    for _ in range(64):
        nxt = (j.params or {}).get("poses") if j.type == "Reconstruct" else None
        if nxt in (None, "", 0):
            return j
        try:
            k = map_job(project, nxt.split(":")[0] if isinstance(nxt, str) else nxt)     # ("job:class": the job)
        except (KeyError, ValueError):
            return j
        if k.id in seen:
            return j
        seen.add(k.id)
        j = k
    return j


def whole_map_job(project: Project, ref) -> Job:
    """The job whose map holds the whole particle behind a poses or reference job: map_job, then back through the jobs
    whose maps hold one region only or no map (LocalRefine: its region; Select / CtfRefine / Polish: none) to the
    refinement or classification they came from. What subtracting the rest of the particle needs: a LocalRefine's map
    is zero outside its region, so a subtraction with it removed nothing (LocalRefine chained on LocalRefine, Class3D /
    Subtract / Modes3D on a LocalRefine's poses)."""
    j = map_job(project, ref)
    for _ in range(32):
        p = j.params or {}
        nxt = (p.get("reference") or p.get("poses")) if j.type == "LocalRefine" else p.get("source") \
            if j.type == "Select" else p.get("refine") if j.type in ("CtfRefine", "Polish", "Sharpen") \
            else p.get("maps") if j.type == "DensityModify" else None
        if j.type in ("Sharpen", "DensityModify"):  # (a map made from a LocalRefine's: its region only)
            try:
                behind_ = map_job(project, str(nxt).split(":")[0]) if nxt not in (None, "", 0) else None
            except (KeyError, ValueError):
                behind_ = None
            if behind_ is None or behind_.type != "LocalRefine":
                return j
        elif j.type not in ("LocalRefine", "Select", "CtfRefine", "Polish"):
            if j.type in ("Class2D", "Extract", "ImportParticles"):
                raise ValueError(f"{j.name} holds no 3D map of the whole particle")
            return j
        if nxt in (None, "", 0):
            raise ValueError(f"{j.name}: no refinement of the whole particle behind it")
        if isinstance(nxt, (list, tuple)):
            nxt = nxt[0] if nxt else None
        j = map_job(project, str(nxt).split(":")[0])
    raise ValueError(f"{project.job(ref).name}: no refinement of the whole particle behind it")


def _reference_map(rj: Job, cls: int = 0) -> tuple[np.ndarray, float, str]:
    """(map, pixel size, path) of any job that holds a map, before masking where it has one (jobinputs.map_paths: a
    refinement's map_nomask.mrc, a class's classNN_map_nomask.mrc (1-based cls; 0: the class with most particles), a
    Sharpen job's sharpened map, a DensityModify / ImportMap / VolumeTools / TemplateMatch job's map.mrc, a
    MultiBody job's composite). Consumers resample it to their own grid (map_to_box)."""
    from .jobinputs import map_paths
    from .voltools import _read
    path = map_paths(rj, cls)["map"]
    if path is None:
        raise ValueError(f"{rj.name} has no map" + (f" for class {cls}" if cls else ""))
    v, apix = _read(path)                  # (a non-cubic map, e.g. an imported one, padded to a cube)
    return v, apix, path


def half_map_files(rj: Job, cls: int = 0) -> tuple:
    """(half 1, half 2) unfiltered half-map paths of a job holding half maps (jobinputs.map_paths: class cls of a job
    with classes, 0: the largest), None for a missing one."""
    from .jobinputs import map_paths
    m = map_paths(rj, cls)
    return m["half1"], m["half2"]


def start_half_files(rj: Job, cls: int = 0) -> tuple:
    """(half 1, half 2) paths a continued refinement STARTS from: a job's regularised half maps when it wrote both
    (Reconstruct local_reg: half1_lr.mrc / half2_lr.mrc, each half regularised from its own map; half1_nu / half2_nu
    of older Reconstruct jobs), else
    half_map_files. Never for an FSC or a comparison: those read the unfiltered halves (half_map_files)."""
    if not cls:
        for tag in ("lr", "nu"):
            reg = rj.find(f"half1_{tag}.mrc"), rj.find(f"half2_{tag}.mrc")
            if None not in reg:
                return reg
    return half_map_files(rj, cls)


def regularised_halves(rj: Job | None, cls: int = 0) -> str:
    """"locally regularised " when a refinement started from rj takes regularised half maps (start_half_files),
    else "" (for logs and the validation record's start kind own_half_maps_regularised)."""
    if rj is None:
        return ""
    st = start_half_files(rj, cls)
    if st == half_map_files(rj, cls):
        return ""
    return "locally regularised " if str(st[0]).endswith("half1_lr.mrc") else "regularised "


def moved_mask(project: Project, sm, mask_arg, sym: str, rf, sym_c, sym_R, A, apix: float, log=print):
    """A refinement's given solvent mask (a MaskCreate job / .mrc; not "static" or a made one) moved as the start map
    was: cut about a re-centred region's centre (rf; None when solvent_mask_arg placed it there already), moved to the
    map's symmetry centre (sym_c) and turned into the symmetry frame (sym_R, poses A R). The turn applies in a region's
    frame too (it was skipped there: the map and poses turned, the mask not)."""
    moves = torch.is_tensor(sm) and str(mask_arg).strip().lower() != "static"
    if not moves:
        return sm
    if rf is not None:
        sm = rf.mask(project, mask_arg)                 # about the region's centre too
    elif sym_c is not None:                             # moved with the map to its centre
        from .symalign import move_to_centre
        sm = move_to_centre(sm, sym_c, apix)[0]
        log(f"[3d] mask {mask_arg} moved with the map to its symmetry centre")
    if sym_R is not None:
        from .symalign import apply_frame
        sm = apply_frame(sm, A[:1], sym_R)[0].clamp(0, 1)   # turned with the map into the symmetry frame
        log(f"[3d] mask {mask_arg} turned with the map into the {sym} frame")
    return sm


def refinement_halves(rj: Job, cls: int = 0, start: bool = False):
    """(half 1, half 2, apix): half_map_files read as float32 arrays (start: start_half_files - the regularised halves
    a continued refinement starts from, when the job has them)."""
    paths = start_half_files(rj, cls) if start else half_map_files(rj, cls)
    if None in paths:
        raise ValueError(f"{rj.name} has no half maps" + (f" for class {cls}" if has_classes(rj) else ""))
    (h1, apix), (h2, _) = read_mrc(paths[0]), read_mrc(paths[1])
    return h1, h2, apix


HALF_START_JOBS = REFINEMENT_JOBS + ("SubParticles",)


def map_digest(path: str) -> str:
    """A digest of a map file: its box, its pixel size (the scale the voxels are read at) and its voxels as float32 -
    not the rest of its header (a copy written again holds the same map). Read a slab at a time through a memory map:
    a 512^3 half map is hashed without a second copy of it in memory."""
    import hashlib
    import mrcfile
    h = hashlib.sha1()
    from . import pathmap
    with mrcfile.mmap(pathmap.native(path), mode="r", permissive=True) as m:
        v = m.data
        ap = [float(m.voxel_size[k]) for k in ("x", "y", "z")]     # (as stored: 2.00001 and 2.00004 differ)
        axes = [int(m.header[k]) for k in ("mapc", "mapr", "maps")]
        h.update(repr((tuple(int(n) for n in v.shape), ap, axes)).encode())
        step = max(1, (32 << 20) // max(1, int(np.prod(v.shape[1:])) * 4)) if v.ndim > 1 else len(v)
        for i in range(0, v.shape[0], step):
            h.update(memoryview(np.ascontiguousarray(v[i:i + step], dtype="<f4")).cast("B"))
    return h.hexdigest()


def round_pair(rj: Job | None, qj: Job | None, project: Project | None = None) -> bool:
    """A continuous refinement's round kept as two jobs for a Live node that runs during the collection (livebranch):
    qj its particle table with the poses (an ImportParticles job, param live_pose_round) and rj the same round's map
    with its two half maps (an ImportMap job, param live_map_round) - the half maps those poses were refined with.
    With a project the contents are checked too, not only the round's name: the two half maps the map job holds and
    the pose table are the ones the round was kept with (params live_halves / live_table: their digests) - a map job
    whose files were exchanged since, or a table written again, is not the round."""
    from .jobrules import MAP_ROUND, POSE_ROUND
    if rj is None or qj is None or rj.type != MAP_ROUND or qj.type != POSE_ROUND:
        return False
    key = (qj.params or {}).get("live_pose_round")
    if not key or (rj.params or {}).get("live_map_round") != key:
        return False
    if project is None:
        return True
    from .importparticles import table_digest
    want_h, want_t = (rj.params or {}).get("live_halves"), (qj.params or {}).get("live_table")
    if not (isinstance(want_h, (list, tuple)) and len(want_h) == 2 and want_t):
        return False
    try:
        paths = half_map_files(rj)
        if None in paths or [map_digest(x) for x in paths] != list(want_h):
            return False
        return table_digest(project.table(qj, "particles").read()) == want_t
    except (OSError, ValueError, KeyError):
        return False


def half_maps_start(project: Project, rj: Job | None, qj: Job | None, half, cls: int = 0, load: bool = True,
                    resplit: bool = False):
    """The reference's two unfiltered half maps ((h1, h2), apix) when each half set of a continued refinement can start
    from its own: the poses carry half sets (table column half) and come from the refinement whose half maps those
    are (the same job, a Subtract / SymExpand job of it, or the two jobs a continuous refinement's round is kept as:
    round_pair), so each particle meets only the half map it was aligned
    against (a Reconstruct with local_reg: its regularised half maps, start_half_files). Else None: both halves start from one
    map, the gold standard then holding only beyond the start resolution (a refinement continued from its own merged
    map aligned both halves against it to ~7 A). load=False: their paths only. Also None when the halves were made again by filament (resplit: the
    source's filament_resplit, set by _posed_particles): the reference's half maps are of another split."""
    if rj is None or qj is None or half is None:
        return None
    from .jobrules import map_round
    pair_files = half_map_files(rj) if map_round(rj) else None
    seen = _file_ids(pair_files) if pair_files else None      # (before round_pair reads them: compared after the load)
    pair = round_pair(rj, qj, project)
    if not pair and (rj.type not in HALF_START_JOBS or map_job(project, qj).id != rj.id):
        return None
    qj_ = project.job(qj)               # a revert whose poses carry another split than its map's: one start map
    if qj_.type == "Subtract" and qj_.params.get("revert") and not project.summary_of(qj_).get("halves_match_map"):
        return None
    if resplit:
        return None
    paths = list(start_half_files(rj, cls))
    if None in paths or not load:
        return None if None in paths else paths
    h1, h2, apix = refinement_halves(rj, cls, start=True)
    if pair and (seen is None or _file_ids(pair_files) != seen):
        # a half map replaced while it was checked or read (the digest read the old file through its memory map, the
        # load the new one): not the round's - refused, never started from unchecked half maps
        raise ValueError(f"{rj.name}: its half maps were replaced while they were checked: run it again")
    out = [h1, h2]
    if not all(_usable_half(h) for h in out):
        return None
    return tuple(out), apix


def _file_ids(paths) -> list | None:
    """(device, inode, size, mtime_ns) of each file: the same tuple, the same file unchanged; None if one is gone."""
    from . import pathmap
    try:
        return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in (pathmap.stat(x) for x in paths)]
    except (OSError, TypeError):
        return None


def map_search_shifts(r: float, res0: float) -> torch.Tensor:
    """_search_from_map's shifts (m, 2) A around the extraction centre: the grid of step res0 / 4 within r. A range
    under one step (r < res0 / 4: a particle diameter under 75 A at the 30 A start, or a small global_shift_a) is
    searched at its own length, one step each way - it gave the single shift (0, 0) before, so no shift was searched
    at all while a slightly larger particle had +- res0 / 4."""
    gs = res0 / 4
    k = int(r // gs)
    if k == 0 and r > 0:
        k, gs = 1, float(r)
    g1 = torch.arange(-k, k + 1, dtype=torch.float32) * gs
    sh = torch.stack(torch.meshgrid(g1, g1, indexing="xy"), -1).reshape(-1, 2)
    return sh[sh.norm(dim=1) <= r + 1e-3]


def _map_shift_step(sh: torch.Tensor, res0: float) -> float:
    """The step of map_search_shifts' grid: res0 / 4, or the range itself when that is shorter."""
    m = float(sh.abs().max()) if len(sh) > 1 else res0 / 4
    return m if m < res0 / 4 * (1 - 1e-6) else res0 / 4


MAP_SEARCH_CHUNK = 20000     # _search_from_map's particles per global-search call: a step of its progress (time left)


def _search_from_map(clf, idx, t, vol: torch.Tensor, b: int, res0: float, s: Refine3DSettings, log=print,
                     sigma2=None, check_sign: bool = True):
    """A start without poses: every particle searches all orientations and, around its extraction centre, shifts
    (up to s.global_shift_a, step res0 / 4: map_search_shifts) against the map low-passed to res0. The map's scale to the particles comes
    from a subset first: from random poses (an underestimate: the search then mostly correlates), then twice at the
    poses the subset finds. s.limit_tilt_deg: only views in its band are searched (the grid's rows outside left out,
    the candidates' polishing scores the rest at -inf). Returns (A (n, 3, 3), t (n, 2) A, the map scaled to the
    particles)."""
    from . import abinitio as ab
    dev, box_a, diam, n = clf.dev, clf.box_a, clf.p.diameter_a, len(idx)
    from .viewlimit import from_settings
    tl = from_settings(s, s.helical_sym if s.helical_rise_a > 0 else s.sym) or 0.0     # the views searched (0: all)
    if tl:
        tl.to(dev)
    bs = min(b, int(math.ceil(2 * box_a / res0 / 2)) * 2 + 8)        # the search needs the band only
    ops = ab.symmetry_ops(s.sym) if ab.SYM_GLOBAL and ab.symmetry_ops(s.sym).shape[0] > 1 else None
    step = ab.global_step(res0, diam, n_ops=1 if ops is None else len(ops))
    r = s.global_shift_a or 0.1 * diam
    sh = map_search_shifts(r, res0)
    half = torch.arange(n) % 2                                  # one reference for both: the halves are not used

    def ref(scale):
        V = ab.Volume(bs, dev)
        V.set_real(ab._to_box((vol * scale).to(dev), bs, dev) * (bs / b) ** 2)     # projection units (rebox)
        ab.lowpass(V, res0, box_a)
        return [V, V]
    gen = torch.Generator().manual_seed(0)
    sub = torch.randperm(n, generator=gen)[:min(n, 2000)]
    q = torch.randn(len(sub), 4, generator=gen)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)                                    # uniformly random rotations
    A_s = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                       2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                       2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    t_s = t[sub]
    failed = []                 # (search_scale: on the search's shells, never 0)
    scale = search_scale(clf, idx[sub], A_s, t_s, vol, b, max(res0, 10.0), 1.0, failed, k_lo=2.0)
    for _ in range(2):
        sc_used = scale
        A_s, ll_p, _, t_s = ab.global_search(clf, idx[sub], A_s, t[sub], ref(scale), half[sub], res0, step,
                                             sigma2=sigma2, box=bs, log=log, shifts=sh, ops=ops, tilt_limit=tl)
        A_s, t_s = A_s.cpu(), t_s.cpu()
        scale = search_scale(clf, idx[sub], A_s, t_s, vol, b, max(res0, 10.0), scale, failed, k_lo=2.0)
    if failed:
        log("[3d] no poses: " + search_scale_note(failed, 3, box_a, max(res0, 10.0), scale))
    # the sign: the subset searched again against the negated map. Images with the protein dark find their poses (and a
    # better fit) only against it; white ones fit the map as it is
    _search_from_map.last_sign = None
    try:
        if check_sign:          # (search_new: the poses route's own check covers the start)
            _, ll_n, _, _ = ab.global_search(clf, idx[sub], A_s, t[sub], ref(-sc_used), half[sub], res0, step,
                                             sigma2=sigma2, box=bs, log=lambda *a_: None, shifts=sh, ops=ops,
                                             tilt_limit=tl)
            d_ = (ll_n.float().cpu() - ll_p.float().cpu())
            share = float((d_ > 0).float().mean())
            rev = share >= 0.75 and len(sub) >= 50   # (no particle in the images: ~0.5 either way; white images ~0)
            how = (f"{share:.0%} of {len(sub):,} particles fit the negated map better in a search over all "
                   f"orientations, median gain {float(d_.median()):.1f}")
            _search_from_map.last_sign = dict(reversed=rev, share_negated_better=round(share, 3), how=how)
            if rev:
                log("[contrast] warning: " + NEGATIVE_FIT_WARNING.format(how=how))
    except Exception as e:                       # noqa: BLE001 - a diagnostic only
        log(f"[contrast] the start map's sign not checked ({e!r})")
    t0 = time.perf_counter()
    K = ab.MAP_START_TOPK
    log(f"[3d] global search of {n:,} particles without poses at {res0:.0f} A ({step:.1f} deg, {len(sh)} shifts up to "
        f"{r:.0f} A{f', the best {K} polished' if K > 1 else ''}, box {bs})")
    if K <= 1:
        from . import progress
        steps = progress.Steps(n, "global search (particles without poses)", log=log, tag="[3d]")
        A, t_new = torch.empty(n, 3, 3), torch.empty(n, 2)
        refs = ref(scale)
        for lo in range(0, n, MAP_SEARCH_CHUNK):    # in chunks: the progress strip and a time left (a search of 318k
            sl = slice(lo, min(n, lo + MAP_SEARCH_CHUNK))   # particles ran > 1 h without a line)
            m = sl.stop - sl.start
            A_c, _, _, t_c = ab.global_search(clf, idx[sl], torch.eye(3).expand(m, 3, 3), t[sl], refs, half[sl], res0,
                                              step, sigma2=sigma2, box=bs, log=log, shifts=sh, ops=ops, tilt_limit=tl)
            A[sl], t_new[sl] = A_c.cpu(), t_c.cpu()
            steps(sl.stop)
        how = ""
    else:
        A, t_new = _map_start_candidates(clf, idx, t, vol * scale, b, res0, step, sh, ops, half, K, ref(scale), bs,
                                         sigma2, log, tilt_limit=tl)
        from .validation import align_limit_a
        how = f", best {K} polished at {align_limit_a(box_a, res0):.0f} A"
    t_new = t_new.cpu()
    log(f"[3d] no poses: global search at {res0:.0f} A ({step:.1f} deg, {len(sh)} shifts up to {r:.0f} A{how}) "
        f"({time.perf_counter() - t0:.1f}s); shift from the extraction centre median {float((t_new - t).norm(dim=1).median()):.1f} A")
    return A.cpu(), t_new, vol * scale


def _search_newcomers(clf, idx, t, half, vol, halves, b: int, res: float, s: Refine3DSettings, log=print,
                      sigma2=None):
    """search_new: the poses of the particles without one (idx, starting shifts t, their half sets half) by
    _search_from_map. halves (the two half maps each half set starts from: start "half maps"): each particle searched
    against its own half set's map only, so nothing of the other half reaches a half before its first iteration and the
    record's own half start stays true; None: against the one start map vol (the band both halves then share is the
    start's, recorded already: res >= res_start_a). Returns (A (n, 3, 3), t (n, 2), what they were searched against)."""
    if halves is None or half is None:
        A_n, t_n, _ = _search_from_map(clf, idx, t, vol, b, res, s, log, sigma2=sigma2, check_sign=False)
        return A_n.float().cpu(), t_n.float().cpu(), "the start map"
    half = np.asarray(half, np.int64)
    A_n, t_n = torch.empty(len(idx), 3, 3), torch.empty(len(idx), 2)
    for h_ in (0, 1):
        rows = np.flatnonzero(half == h_)
        if not len(rows):
            continue
        r_ = torch.as_tensor(rows)
        a_, tt_, _ = _search_from_map(clf, idx[r_], t[r_], halves[h_], b, res, s, log, sigma2=sigma2,
                                      check_sign=False)
        A_n[r_], t_n[r_] = a_.float().cpu(), tt_.float().cpu()
    return A_n, t_n, "each half set's own half map"


def _map_start_candidates(clf, idx, t, vol, b, res0, step, sh, ops, half, K, refs0, bs, sigma2, log, tilt_limit=0.0):
    # (tilt_limit: a number or a viewlimit.ViewLimit)
    """_search_from_map's search keeping the K best distinct (orientation, shift) hypotheses per particle, each
    polished (half-step rotations, quarter-grid shifts) against the map at the finest resolution the first iteration
    aligns to anyway (validation's align_limit_a of res0: the halves share no more than before), the best kept."""
    from . import abinitio as ab
    from .validation import align_limit_a
    dev, box_a, n = clf.dev, clf.box_a, len(idx)
    ops_all = ops.to(dev) if ops is not None else torch.eye(3, device=dev)[None]
    gs = _map_shift_step(sh, res0)                               # the shift grid's step (_search_from_map)
    res_p = align_limit_a(box_a, res0)
    bp = min(b, int(math.ceil(2 * box_a / res_p / 2)) * 2 + 8)
    Vp = ab.Volume(bp, dev)
    Vp.set_real(ab._to_box(vol.to(dev), bp, dev) * (bp / b) ** 2)     # projection units, as ref() at bs
    ab.lowpass(Vp, res_p, box_a)
    h = step / 2
    Rn = (ab.rotz(torch.tensor([-h, 0.0, h]))[:, None] @ ab.local_rotations(h, 1)[None]).reshape(-1, 3, 3)
    o = torch.tensor([-gs / 2, 0.0, gs / 2])
    offs = torch.stack(torch.meshgrid(o, o, indexing="xy"), -1).reshape(-1, 2)
    A_out = torch.empty(n, 3, 3)
    t_out = torch.empty(n, 2)
    from . import progress
    steps = progress.Steps(n, "global search (particles without poses)", log=log, tag="[3d]")
    for lo in range(0, n, MAP_SEARCH_CHUNK):
        sl = slice(lo, min(n, lo + MAP_SEARCH_CHUNK))
        m = sl.stop - sl.start
        Ak, _, _, tk = ab.global_search(clf, idx[sl], torch.eye(3).expand(m, 3, 3), t[sl], refs0, half[sl], res0, step,
                                        sigma2=sigma2, box=bs, log=log, shifts=sh, ops=ops, topk=4 * K,
                                        tilt_limit=tilt_limit)
        kk = ab.distinct_candidates(Ak.to(dev), tk.to(dev), ops_all, K, 2 * step, 2 * gs).cpu()
        ar = torch.arange(m)[:, None]
        Ak, tk = Ak.cpu()[ar, kk], tk.cpu()[ar, kk]                                  # (m, K, 3, 3), (m, K, 2)
        nb = (Rn[None, None] @ Ak[:, :, None]).reshape(m, K * len(Rn), 3, 3)
        tb = tk[:, :, None].expand(-1, -1, len(Rn), -1).reshape(m, K * len(Rn), 2)
        ll, ts = ab.score_poses(clf, idx[sl], nb, tb, [Vp, Vp], half[sl], res_p, sigma2=sigma2, box=bp, shifts=offs,
                                ori_prior=ab.TiltLimitPrior(tilt_limit) if tilt_limit else None)
        best = ll.argmax(1).cpu()
        a1 = torch.arange(m)
        A_out[sl], t_out[sl] = nb[a1, best], ts.cpu()[a1, best]
        steps(sl.stop)
    return A_out, t_out


def _symmetry_centre(vol, halves, A, t, apix: float, sym: str, log, posed=None, mask=None):
    """symmetry_check: the start map (and its halves, and a given solvent mask) moved so the group's axes pass through
    the box centre (symalign.symmetry_centre), the shifts of the rows with measured poses with it (posed: bool (n,);
    None: all rows; False: none - a start without poses searches them later). Returns vol, halves, t, mask, the shift
    (A) and its record."""
    from .symalign import move_to_centre, symmetry_centre
    c, info = symmetry_centre(vol, apix, sym, log=log)
    if not info.get("moved"):
        return vol, halves, t, mask, None, info
    vol, c_a = move_to_centre(vol, c, apix)
    if halves is not None:
        halves = type(halves)(move_to_centre(h, c, apix)[0] for h in halves)
    if torch.is_tensor(mask):
        mask = move_to_centre(mask, c, apix)[0]
    if A is not None and t is not None and posed is not False:
        d = (A.float() @ c_a.to(A.device))[..., :2].to(t.device)
        if posed is not None:
            d = d * torch.as_tensor(posed, dtype=d.dtype, device=d.device)[:, None]
        t = t + d
    x, y, z = c_a.tolist()
    note = (f"The start map's symmetry centre was ({x:.1f}, {y:.1f}, {z:.1f}) A from the box centre, so the map and the "
            f"poses were moved to put it there before the {sym.upper()} frame was searched.")
    log(f"[3d] {note}")
    return vol, halves, t, mask, c_a, dict(info, applied_a=[round(v, 2) for v in c_a.tolist()], note=note)


def _symmetry_gate(frame: dict, sym: str, log, second: bool = False) -> bool:
    """symmetry_check: True (fall back) when the start map's axes do not beat their controls (symalign.holds)."""
    from .symalign import axis_scores, cylindrical, failed_axes
    for w in frame.get("warnings", []):
        log(f"[3d] warning: {w}")
    bad = failed_axes(frame)
    frame["holds"] = not bad
    scores = axis_scores(frame)
    if scores:
        frame["note"] = f"{sym.upper()} frame check. {scores}."
        if bad:
            frame["note"] += (" The selected frame will be used." if second else
                              " Repeating the search after two C1 iterations.")
        elif cylindrical(frame):
            frame["note"] += " The map is nearly cylindrical at this resolution and is taken as compatible."
        log(f"[3d] {frame['note']}")
    return bool(bad)


def _symmetry_fallback(run, init, A, t, sm, core_args, apix: float, sym: str, frame: dict, warnings: list, log,
                       mask_moves: bool = False, centre: bool = True, c1_args: dict | None = None):
    """symmetry_check's fallback: two iterations without symmetry from the start, then that refinement's half maps
    (each half its own, so the halves stay independent) centred and framed together with the merged map. The group
    is always imposed in that frame. Weak axes give a warning. init: the start map
    or its two half maps; returned: the C1 iterations' two half maps, whatever the start (each half its own); sm: the
    solvent mask (moved with the map when mask_moves). centre: False where the first pass did not centre (a re-centred
    region, Ewald). c1_args: the engine arguments that depend on the group, for C1 (the view limit), used only for
    the two preliminary iterations."""
    from .symalign import apply_frame, frame_warning, sym_frame as _frame
    log(f"[3d] Two iterations without symmetry, then the {sym.upper()} frame of that map.")
    c1 = dict(c1_args or {}, sym="C1")
    out = run(init, A, t, sm, dict(c1, n_iter=2))
    maps, A1, t1, vols = out[0], out[1], out[2], out[6]
    v1 = maps[0].float().cpu()
    halves = [vols[0][h].real().float().cpu() for h in (0, 1)]
    A1, t1 = A1.float().cpu(), t1.float().cpu()
    sm_ = sm.float().cpu() if torch.is_tensor(sm) and mask_moves else None
    c_info = None
    if centre:
        v1, halves, t1, sm_, c_a, c_info = _symmetry_centre(v1, halves, A1, t1, apix, sym, log, mask=sm_)
        if c_a is not None:
            frame["_centre_shift_a"] = c_a
    R, f2 = _frame(v1, apix, sym, log=log, weak_d1_spin=True)
    ok = not _symmetry_gate(f2, sym, log, second=True)
    # Keep each measurement with its own candidate. Only the retry's rotation is applied.
    keys = ("rotation", "rotation_deg", "kept_frame", "axis_from_box_z_deg")
    frame["first_pass"] = {k: frame[k] for k in (*keys, "centre", "scores", "scores_raw", "holds", "note") if k in frame}
    if not ok:
        f2["rotation"] = R.tolist()                # full precision when replaying the weak turn on another grid
    frame["after_c1"] = dict(f2, centre=c_info)
    frame["warnings"] = list(f2.get("warnings", []))
    for key in keys:
        frame[key] = f2[key]
    first = init[0] if isinstance(init, (list, tuple)) else init
    dev = first.device if torch.is_tensor(first) else v1.device
    if not f2["kept_frame"]:
        v1, A1 = apply_frame(v1, A1, R)
        halves = [apply_frame(h, A1[:1], R)[0] for h in halves]
        if sm_ is not None:
            sm_ = apply_frame(sm_, A1[:1], R)[0].clamp(0, 1)
        frame["rotation_of"] = ("the map of the two iterations without symmetry, re-centred (the start map's frame: "
                                "those iterations keep it)")
        frame["_R"] = R                                 # (the caller turns its start poses with it)
    if sm_ is not None:
        sm = sm_.to(sm.device)
    new_init = (halves[0].to(dev), halves[1].to(dev))
    if not ok:
        w = frame_warning(f2, sym, after_c1=True)
        log(f"[3d] warning: {w}")
        warnings.insert(0, w)
        frame["warning"] = w
        frame["applied"] = sym.upper()
    return new_init, A1, t1, sm, core_args


@logged
@gpu.repeatable(strict=True)
def run_refine3d(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s0 = settings_of(job, Refine3DSettings)
    if int(s0.anneal_iters or 0) > 0:               # (an unknown annealing policy refused before any work)
        from .annealmarg import policy
        policy(s0.anneal_policy)
    if job.params.get("live"):                     # continuous (Live session): rounds until the session ends it
        summ = _live_refine3d(project, job, log)
    else:
        summ = _refine3d_fitting(project, job, log)
    project.set_status(job, "finished", summ)
    return summ


SHRINK_BOX = 0.9        # _refine3d_fitting: each new working box at most this share of the last one (even)


def box_res_a(b: int, box_a: float) -> float:
    """The max_res_a at which a 3D job loads its particles at working box b (session_3d: nyquist_margin 1, the engine's
    box 2 ceil(box_a / max_res_a) + 4), a hair coarser so that rounding cannot give the next even box."""
    return 2.0 * box_a / (b - 4) * (1 + 1e-9)


def smaller_box(b: int, box_a: float, res_a: float, smallest: int = 64) -> int | None:
    """The next working box after out of memory at the smallest footprint at box b: about SHRINK_BOX x b, even, if the
    refinement's own limit there (2.2 x its pixel size, refine_particles' resolution floor) stays finer than the
    resolution it had reached (res_a; NaN: none yet), and not below smallest; else None."""
    b2 = int(SHRINK_BOX * b) // 2 * 2
    if b2 < smallest or b2 >= b or (math.isfinite(res_a) and 2.2 * box_a / b2 >= res_a):
        return None
    return b2


def _oom_chain(e: BaseException) -> bool:
    """e, or an error it was raised from, is an out-of-memory error."""
    seen = set()
    while e is not None and id(e) not in seen:
        if gpu.is_oom(e):
            return True
        seen.add(id(e))
        e = e.__cause__ or e.__context__
    return False


def _refine3d_fitting(project: Project, job: Job, log=print) -> dict:
    """_refine3d_round; when it runs out of GPU memory at refine_particles' smallest footprint (pad 1, the particle
    store in host RAM, the smallest back-projection batches), the refinement starts again from its inputs at a working
    box about 10 % smaller (smaller_box: while that box's limit stays finer than the resolution reached), as with a
    coarser max_res_a; the job's own settings are unchanged and the summary says so (memory_fallback, a warning). A
    run that never reaches that point is _refine3d_round itself."""
    from . import abinitio as ab
    s, shrunk = None, []
    while True:
        ab.refine_particles.last_smallest_oom = None
        pad0 = getattr(ab.refine_particles, "last_pad", None)
        try:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fsc-noise") as pool:
                summ = _refine3d_round(project, job, log, s=s, noise_pool=pool)
            break
        except Exception as e:                       # noqa: BLE001 - only out of memory at the smallest footprint
            at = getattr(ab.refine_particles, "last_smallest_oom", None)
            if at is None or not _oom_chain(e):
                raise
            b2 = smaller_box(at["box"], at["box_a"], at["res_a"])
            if b2 is None:
                raise RuntimeError(f"Refine3D ran out of GPU memory at its smallest footprint at working box {at['box']} "
                                   f"px; set a coarser max_res_a (Finest resolution) or close other programs that use "
                                   f"the GPU, then run it again") from e
        gpu.release_after_oom()          # (after the except block: the failed round's session and tensors are gone)
        s = dataclasses.replace(s or settings_of(job, Refine3DSettings), max_res_a=box_res_a(b2, at["box_a"]))
        log(f"[3d] out of GPU memory at the smallest footprint at working box {at['box']} px in iteration "
            f"{at['iteration']}: the refinement starts again with a working box of at most {b2} px (Nyquist "
            f"{2 * at['box_a'] / b2:.2f} A)")
        shrunk.append(dict(iteration=at["iteration"], box=at["box"], new_box=b2,
                           res_a=None if not math.isfinite(at["res_a"]) else round(at["res_a"], 2)))
    if shrunk:
        # (the box the refinement ran at: the loader may have lowered the one asked for to what the GPU had free)
        pad = getattr(ab.refine_particles, "last_pad", None)
        used = int((pad if pad is not pad0 else None) and pad.get("box") or shrunk[-1]["new_box"])
        summ["memory_fallback"] = list(summ.get("memory_fallback") or []) + [
            dict(iteration=x["iteration"], step=f"working box at most {x['new_box']} px", box_before=x["box"],
                 resolution_reached_a=x["res_a"]) for x in shrunk]
        summ.setdefault("warnings", []).append(
            f"ran out of GPU memory at the smallest footprint and refined again from the start at working box "
            f"{used} px instead of {shrunk[0]['box']} px (Nyquist {2 * at['box_a'] / used:.2f} A); for the full box "
            f"free the GPU or close other programs")
    return summ


LIVE_3D_POLL_S = 10.0
LIVE_STORE_MEM_GB = 8.0         # a continuous refinement's round keeps at most this much of its particle store in host
                                # memory, the rest in the disk tier's
                                # bands (Params.store_mem_gb; the simulated collection's whole session in ~40 GB). 241k
                                # particles, 2.2 GB in memory (to 6 A), 22.7 GB on disk, a 24 GB cgroup: 10 iterations
                                # 308 s vs 232 s all in RAM (1.32x; the old one-array disk tier 774 s, 3.3x)
LIVE_SHORT = 0.8                # a continuous refinement's round waits while fewer than this share of its selection's
LIVE_SHORT_WAIT_S = 1800.0      # particles have their images (at most this long, then it runs on what is there): a live
                                # gain estimate made 334 micrographs again 51 s before a round on a selection of 190,024
                                # of their particles, which ran on the 334 still there (9.4 A)


def _short_selection(project: Project, pj: Job, n_sel: int, since: float | None, floor: int = 0) -> str | None:
    """Why a live round on pj (n_sel particles when it was made) should wait: most of its particles' images are not
    there now (their extraction rows dropped while their micrographs are made again), and fewer than the best round
    had (floor) - None to run."""
    if pj.type != "Select" or (since is not None and time.time() - since > LIVE_SHORT_WAIT_S):
        return None
    try:                                         # its particles its extraction has now (a micrograph made again
        ex = project.ancestor(pj, PARTICLE_JOBS)  # gives its particles new uids when the picks move)
        sel = np.asarray(project.selected_uids(pj), np.int64)
        have = np.asarray(project.table(ex, "particles").read(["uid"])["uid"], np.int64)
    except (ValueError, KeyError, OSError, AttributeError):
        return None
    n = int(np.isin(sel, have).sum())
    if n >= LIVE_SHORT * n_sel or (floor and n >= floor):
        return None
    return f"{n:,} of the {n_sel:,} particles of {pj.name} have their images now"
def _round_files(job: Job) -> list[str]:
    """A refinement's results in its folder: everything but its params, logs and live files."""
    return [f for f in os.listdir(job.path) if f != "job.json" and not f.endswith(".log") and not f.startswith("live")
            and not f.startswith(".")]


def _copy(a: str, b: str):
    (shutil.copytree if os.path.isdir(a) else shutil.copy2)(a, b)


ROUND_MARK = ".round"                            # in a kept round's folder: its round number (livebranch._map_round)


def _save_halves(path: str, **cols):
    """A continuous refinement's half-set record (halves.npz: the half every particle ever refined was given) written
    beside and renamed: a stop or kill during the write left a truncated zip in its place, which the next start could
    not read (BadZipFile at its first round, on every restart), and removing it by hand lost the halves of the
    particles not in the best round's table. The record of the round before stays until the new one is whole."""
    from . import pathmap
    tmp = path + ".tmp.npz"                 # (np.savez adds .npz to any other ending)
    np.savez(tmp, **cols)
    pathmap.replace(tmp, path)


def _keep_round(job: Job, dst: str, rnd: int | None = None, rec: dict | None = None):
    """The job folder's results (the round just written) copied to dst (replaced), whole: written beside it and
    renamed in, with its round number (ROUND_MARK) - a reader of dst (a Live node taking the best round as a map job)
    sees one round's files, never two rounds' mixed."""
    new, old = dst + ".new", dst + ".old"
    for x in (new, old):
        if os.path.isdir(x):
            shutil.rmtree(x)
    os.makedirs(new)
    for f in _round_files(job):
        _copy(os.path.join(job.path, f), os.path.join(new, f))
    if rec is not None:                          # (the round's record and summary: a stop before the job's summary
        with open(os.path.join(new, ROUND_MARK + ".json"), "w") as fh:   # names it - _kept_record)
            fh.write(json.dumps(rec, default=str))
    if rnd is not None:
        with open(os.path.join(new, ROUND_MARK), "w") as fh:
            fh.write(str(int(rnd)))
    if os.path.isdir(dst):
        os.rename(dst, old)
    os.rename(new, dst)
    if os.path.isdir(old):
        shutil.rmtree(old)


def _kept(dst: str) -> str:
    """A kept round's folder, also when a crash came between _keep_round's two renames (only .old there)."""
    if not os.path.isdir(dst) and os.path.isdir(dst + ".old"):
        os.rename(dst + ".old", dst)
    return dst


def _kept_record(dst: str) -> dict | None:
    """The record _keep_round left with a kept round ({rec, summ}), or None."""
    try:
        with open(os.path.join(dst, ROUND_MARK + ".json")) as fh:
            x = json.load(fh)
        return x if isinstance(x, dict) and isinstance(x.get("rec"), dict) else None
    except (OSError, ValueError):
        return None


def _put_back(job: Job, src: str):
    """The results kept in src back in the job folder, the worse round's taken out first (summary.json: the caller)."""
    for f in _round_files(job):
        if f != "summary.json":
            p = os.path.join(job.path, f)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    for f in os.listdir(src):
        if f not in ("summary.json", ROUND_MARK, ROUND_MARK + ".json"):
            _copy(os.path.join(src, f), os.path.join(job.path, f))


def _nrounds(rounds: list) -> int:
    """Rounds done: the highest round number (the kept history holds the last 50 and the best)."""
    return max((int(r.get("round") or 0) for r in rounds), default=0)


def _history(rounds: list, best) -> list:
    """The rounds a continuous refinement keeps in its summary: the last 50 and its best (going on after a restart
    needs the best's record; the round numbers go on from the highest)."""
    last = rounds[-50:]
    return ([best] if best is not None and best not in last else []) + last


def _needs_full_round(P: dict, sel, best: dict | None, done: bool) -> bool:
    """Whether a continuous refinement runs one more round on its selection now: the session has ended it (live_end:
    the collection is over) and its best round - the job's map - had its working box cropped to fit the GPU
    (box_capped: a round during the collection, jobs_sources.live_round_fit) - once, on the whole box (no crop after
    live_end), at whatever padding that box fits now. Such a round replaces a cropped best whatever its resolution:
    the session's final map is never the crop."""
    return bool(P.get("live_end") and sel and best is not None and best.get("cropped") and not done)


def _round_cropped(summ: dict) -> bool:
    """Whether a continuous refinement's round worked at a box lowered for the GPU memory it had then (summary
    box_capped: the Live round's padded crop, or the loader's cap while other jobs held memory) - a box a later round
    may get whole (_needs_full_round). Not a box the GPU cannot hold even alone (cause gpu): every round has that one."""
    cap = summ.get("box_capped")
    return bool(cap) and not (isinstance(cap, dict) and cap.get("cause") == "gpu")


def _final_done(rounds: list, best: dict | None) -> bool:
    """Whether a continuous refinement's full-box round after the collection (_needs_full_round) ran for its best
    round now: a round marked final at or after the best one. A cropped round that became the best later (the
    collection went on after a live_end) needs its own."""
    b = int((best or {}).get("round") or 0)
    return any(r.get("final") and int(r.get("round") or 0) >= b for r in rounds)


def _takes_best(best: dict | None, rec: dict) -> bool:
    """Whether a continuous refinement's round rec becomes its best (the job's map): the first, one at least as fine
    (resolution_a), and the full-box round after the collection (rec final, _needs_full_round) over a cropped best."""
    res = rec.get("resolution_a")
    if best is None or (res is not None and (best.get("resolution_a") is None or res <= best["resolution_a"])):
        return True
    return bool(rec.get("final") and best.get("cropped") and not rec.get("cropped"))


def _round_alone(project: Project, log) -> list:
    """Before a Live round: on each GPU of this process that is shared (CELERIS_GPU_SHARE > 1: the session's share,
    kept by a refinement started during the collection), engine.elastic_share - alone on the card now (no other
    process, no other ledger slot: card_alone) the round may plan with the whole card, else with its share; the
    loader then measures gpu_free (jobs_sources.live_round_fit). The GPUs it was taken on, for _round_shared."""
    from . import gpu
    from .engine import elastic_share
    if not gpu.available() or int(os.environ.get("CELERIS_GPU_SHARE") or 1) <= 1 or not _collection_over(project):
        return []
    got = []
    try:
        for i in gpu.usable():                   # (the GPUs this job holds: the round's)
            d = gpu.device(i)
            if elastic_share(d, log):
                got.append(d)
    except Exception:                            # noqa: BLE001 - (a reading for a memory limit: the share kept)
        _round_shared(got)
        return []
    return got


def _collection_over(project: Project) -> bool:
    """The session's collection is over (livesession.gpus._movies_over: no movie job runs or waits): only then does a
    round borrow the whole card - during the collection the session's own jobs start on it at any time."""
    try:
        from .livesession.gpus import _movies_over
        return bool(_movies_over(project))
    except Exception:                            # noqa: BLE001 - (no session state: not over)
        return False


def _round_shared(devs) -> None:
    """After a Live round: back to the share on the GPUs _round_alone took whole (engine.elastic_release), each
    tried."""
    from .engine import elastic_release
    for d in devs:
        try:
            elastic_release(d)
        except Exception:                        # noqa: BLE001 - (the next round's elastic_share sets it again)
            pass


def _round_reference_res(project: Project, best: dict | None, inputs) -> float:
    """The resolution (A) a Live round starts from: its best round's, else the first of its reference / poses jobs'
    summary resolution_a (a multi-class InitialModel: best_resolution_a) that is a finite positive number; 0.0 when
    none is (jobs_sources.live_round_fit: no floor but the loader's 64 px)."""
    def ok(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return v if math.isfinite(v) and v > 0 else 0.0
    if best and ok(best.get("resolution_a")):
        return ok(best["resolution_a"])
    for x in inputs:
        if x is None:
            continue
        summ = project.summary_of(x)
        r = ok(summ.get("resolution_a")) or ok(summ.get("best_resolution_a"))
        if r:
            return r
    return 0.0


def _live_refine3d(project: Project, job: Job, log=print) -> dict:
    """Continuous refinement (Refine3D with param `live`, made by the Live session): one job refining round after
    round as the session hands it a larger selection (params live_round {select, particles, n}; particles: the
    selection or a full-size re-extraction of it, waited for). The first round from the job's poses / reference inputs
    (the ab initio job, or the best earlier refinement); each later one from this job's best round - its map, each half
    set from its own half map, its poses - the particles selected since searching all orientations first (search_new),
    each in a half set it keeps for good (from its earlier rounds, else uid_half: never by order of arrival), so the
    half maps stay independent across rounds. A round that comes out worse (corrected FSC 0.143) does not replace the
    best: its results are kept in data/NNN/live/rNN and the best round's stay the job's (the next round starts from
    them). Map, FSC, page and summary are updated every round (summary live: rounds, the best one, the state now). It
    ends when the session ends it (live_end with nothing left to do) or is stopped; live_paused: no new round meanwhile."""
    from .symalign import weak_frame
    keep = os.path.join(job.data_path, "live")
    os.makedirs(keep, exist_ok=True)
    halves_file = os.path.join(keep, "halves.npz")
    rounds: list = []
    best, best_summ, done_sel, noted, short_since = None, None, None, None, None
    final_done = False                           # (the full-box round after the collection, _needs_full_round, ran)
    skipped = None                               # (selection, particle job) of a round skipped: its particles failed
    done_src = None                              # (the round's particle job: a re-extraction of the same selection -
    #                                              a confirmed box - is a new round)
    changed = 0                                  # rounds in a row whose stacks were written again while read
    prev = project.summary_of(job).get("live") or {}
    if prev.get("history") and os.path.isdir(_kept(os.path.join(keep, "best"))):   # started again as itself (a cluster job
        rounds = [dict(r) for r in prev["history"]]                         # that reached its time limit, a crash):
        b = int(prev.get("best_round") or 0)                                # on from its best round, the rounds it
        best = next((r for r in rounds if int(r.get("round") or 0) == b), None)   # did counted, not done again
        kr = _kept_record(os.path.join(keep, "best"))
        if best is None and kr and int(kr["rec"].get("round") or 0) == b:   # (the best fallen out of a 50-round
            best = dict(kr["rec"])                                          # history: its kept record)
            rounds = sorted([*rounds, best], key=lambda r: int(r.get("round") or 0))
        if not (kr and int(kr["rec"].get("round") or 0) > b and isinstance(kr.get("summ"), dict)):
            kr = None
        if kr:                                   # (kept as the best, stopped before the summary named it: its
            b = int(kr["rec"]["round"])          # files are the job's and the best's - recorded now)
            rounds = [r for r in rounds if int(r.get("round") or 0) < b] + [dict(kr["rec"])]
            best = rounds[-1]
            project.write_summary(job, dict({k: v for k, v in kr["summ"].items() if k != "live"},
                                            live=dict(prev, round=b, best_round=b, rounds=_nrounds(rounds),
                                                      history=_history(rounds, best))))
            log(f"[live 3D] round {b} was kept as the best round before the job stopped: recorded now")
        if best is not None:
            best_summ = {k: v for k, v in (kr["summ"] if kr else project.summary_of(job)).items() if k != "live"}
            # A job saved before source_round kept the warning only in the general warnings list.
            if frame := weak_frame(best_summ):
                frame.setdefault("source_round", b)
                retry = frame.get("after_c1") or {}
                if retry.get("holds") is False and "warning" not in frame:
                    from .symalign import frame_warning
                    frame["warning"] = frame_warning(retry, frame["sym"], after_c1=True)
            done_sel = rounds[-1].get("select")
            done_src = rounds[-1].get("source")
            if done_src is None:                 # (a history written before rounds kept their particle job: the
                lr0 = project.job(job.id).params.get("live_round") or {}    # assignment of that selection is the
                if lr0.get("select") == done_sel:                            # one it did)
                    done_src = int(lr0.get("particles") or done_sel)
            final_done = _final_done(rounds, best)   # (its full-box round after the collection ran)
            log(f"[live 3D] going on from round {_nrounds(rounds)} (best: round {b}, {best.get('resolution_a')} A)")
        else:
            rounds = []

    def note(state, **kw):
        sm = project.summary_of(job)
        old = sm.get("live") or {}
        lv = dict(old, state=state, rounds=_nrounds(rounds), **kw)
        if old.get("state") != state:
            lv["since"] = time.time()
        if lv != old:
            project.write_summary(job, dict(sm, live=lv))
    while True:
        jp = project.job(job.id)
        P = jp.params
        lr = P.get("live_round") or {}
        sel = lr.get("select")
        src = int(lr.get("particles") or sel) if sel else None
        final_round = _needs_full_round(P, sel, best, final_done)
        if sel and (sel != done_sel or (done_src is not None and src != done_src) or
                    (final_round and (sel, src) != skipped)):
            pj = project.job(src)
            if pj.status in ("failed", "cancelled"):
                log(f"[live 3D] {pj.name} {pj.status}: this round is skipped")
                done_sel, done_src = sel, src
                skipped = (sel, src)             # (the full-box round on these particles is not asked again: other
                time.sleep(LIVE_3D_POLL_S)       # particles for it are a new round; else the job ends with its best)
                continue
            if pj.status != "finished":
                if noted != ("particles", pj.id):
                    log(f"[live 3D] the next round waits for {pj.name} ({pj.status})")
                    noted = ("particles", pj.id)
                note("waiting_particles", waiting_for=pj.name)
                time.sleep(LIVE_3D_POLL_S)
                continue
            if P.get("live_paused"):
                note("paused")
                time.sleep(LIVE_3D_POLL_S)
                continue
            if best is not None:                    # (the round starts from the best round: with the review gate
                from .livereview import own_round_held          # on, not from one flagged and not yet checked or
                held = own_round_held(project, jp)              # continued - asked here, not a tick later)
                if held:
                    if noted != ("review", best["round"]):
                        log(f"[live 3D] round {best['round']} needs review ({held[0].get('text', '').rstrip('.')}): "
                            "the next round waits until it is continued on the Live page or the gate is off")
                        noted = ("review", best["round"])
                    note("waiting", why=f"round {best['round']} needs review")
                    time.sleep(LIVE_3D_POLL_S)
                    continue
            n_sel = int(lr.get("n") or 0)
            if n_sel and not P.get("live_end"):     # most of the selection's images gone meanwhile (their micrographs
                since = short_since[1] if short_since and short_since[0] == pj.id else None   # made again: a new
                short = _short_selection(project, pj, n_sel, since,   # gain estimate) - the round waits for them
                                         floor=int((best or {}).get("particles") or 0))
                if short:                            # (at most LIVE_SHORT_WAIT_S for each selection)
                    short_since = short_since if since is not None else (pj.id, time.time())
                    if noted != ("short", pj.id):
                        log(f"[live 3D] {short}: the round waits for them")
                        noted = ("short", pj.id)
                    note("waiting_particles", waiting_for=pj.name, why=short)
                    time.sleep(LIVE_3D_POLL_S)
                    continue
            short_since = None
            from .cluster import check_time
            check_time()                             # (on a cluster node near its time limit: not another round)
            rnd = max((int(r.get("round") or 0) for r in rounds), default=0) + 1   # (the history keeps 50 + the best)
            s = settings_of(jp, Refine3DSettings)
            if best is None:                       # its own inputs: the ab initio job's or an earlier refinement's
                qj, rj = (project.job(P[k]) if P.get(k) not in (None, "", 0) else None for k in ("poses", "reference"))
            else:                                  # its best round (the results in its folder now)
                qj = rj = jp
                if not s.helical_rise_a and weak_frame(best_summ):
                    s.reference_map = ""           # the file predates the imposed frame
                if s.helical_rise_a > 0 and str(s.helical_start).lower() in ("cylinder", "lattice"):
                    s.helical_start = "map"        # (helical from the lattice: a lattice start again would throw
                                                   # the best round's map and poses away)
            if qj is not None:
                s.search_new = True
            known = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0),
                     np.zeros(0, np.int64))           # (the first round: none yet - the filament rule runs on it too)
            if os.path.exists(halves_file):
                with np.load(halves_file) as z:        # (closed again: the round replaces the file)
                    u_ = z["uid"]
                    known = (u_, z["half"]) + ((z["movie"], z["x_a"], z["y_a"]) if "movie" in z else (
                        np.full(len(u_), -1, np.int64), np.full(len(u_), np.nan), np.full(len(u_), np.nan))) + (
                        z["tkey"] if "tkey" in z else np.full(len(u_), -1, np.int64),)
            t_r = time.time()
            from .importparticles import images_time
            try:                                   # the round's start on the clock of its particle stacks' times (the
                began = images_time(project, src or pj)     # catalog's, written by the extraction): what a Live node
            except (KeyError, ValueError, LookupError):     # compares a stack's time with (livebranch._pose_round) -
                began = None                                # not this host's clock, which may step back
            if jp.params.get("live_store_mem_gb") != LIVE_STORE_MEM_GB:
                project.update_params(jp, live_store_mem_gb=LIVE_STORE_MEM_GB)
                jp = project.job(job.id)
            ref_res = _round_reference_res(project, best, (rj, qj))   # (its padded working box keeps Nyquist finer:
            if jp.params.get("live_ref_res_a") != ref_res:                 # jobs_sources.live_round_fit)
                project.update_params(jp, live_ref_res_a=ref_res)
                jp = project.job(job.id)
            release_cache()                        # (and what the last round's left once collected)
            note("refining", round=rnd, particles=n_sel)
            log(f"[live 3D] round {rnd} on {pj.name} ({n_sel:,} particles), from "
                + (f"its best round {best['round']}" if best else (qj.name if qj else rj.name if rj else "?")))
            # (no directional FSC in a round: on a GPU the session's other jobs fill it ran on the CPU, 3 min after a
            # 40 s refinement in the replay; the last round has it, and the best round gets it when the job ends)
            devs = _round_alone(project, log)      # (alone on a shared card after the collection: the whole card)
            try:
                summ = _refine3d_round(project, jp, log, s, (pj, qj, rj), known_halves=known,
                                       directional=bool(P.get("live_end")))
                changed = 0
            except Exception as e:                 # noqa: BLE001 - only a stack written again is handled here
                from .sources import stack_changed
                changed += 1
                if not stack_changed(e) or changed > LIVE_STACK_RETRIES:
                    raise
                release_cache()
                if best is not None:               # (its results, as the best round left them)
                    _put_back(jp, os.path.join(keep, "best"))
                log(f"[live 3D] round {rnd}: particle stacks were written again while it read them (micrographs "
                    f"made again): the round again on its particles as they are now ({changed} of "
                    f"{LIVE_STACK_RETRIES})")
                time.sleep(LIVE_3D_POLL_S)
                continue
            finally:
                _round_shared(devs)
            release_cache()                        # this round's particle store (pinned host memory) given back: each
                                                   # round pins one of its own size (gpu.empty_host_cache)
            res = summ.get("resolution_a")
            cap = summ.get("box_capped")         # (a round asked as the full-box one that the loader still cropped
            if final_round and isinstance(cap, dict) and cap.get("cause") == "padded_round":   # - live_end set back
                final_round = False              # while it started - is an ordinary round: the next live_end asks again)
            rec = dict(round=rnd, select=sel, source=src, particles=summ.get("particles"), resolution_a=res,
                       seconds=round(time.time() - t_r, 1), t=round(time.time(), 1),
                       **({"began": began} if began is not None else {}),
                       **({"cropped": True} if _round_cropped(summ) else {}),
                       **({"final": True} if final_round else {}))
            if final_round:
                final_done = True
            # A same-group continuation skips the search. Keep its evidence with the winning lineage,
            # without applying the transform again or inheriting other warnings from an earlier round.
            if summ.get("symmetry_frame"):         # (a round that searched: its own record; only a weak one is
                if weak_frame(summ):                # labelled with its round and kept in the history row)
                    rec["symmetry_frame"] = summ["symmetry_frame"] = dict(summ["symmetry_frame"], source_round=rnd)
            elif frame := weak_frame(best_summ):
                # (a frame best_summ inherited from another job stays inherited: never a transform of this job's)
                summ["symmetry_frame" if best_summ.get("symmetry_frame") else "inherited_symmetry_frame"] = frame
                if w := frame.get("warning"):
                    source = (f"From {frame['source_job']}" if frame.get("source_job")
                              else f"Round {frame['source_round']}")
                    summ["warnings"] = [f"{source}. {w}", *summ.get("warnings", [])]
            elif (im := (best_summ or {}).get("initial_model_frame")) and not summ.get("initial_model_frame"):
                summ["initial_model_frame"] = im   # (the ab initio start's weak frame: its warning, display only)
                summ["warnings"] = [f"From {im['source_job']}. {im['warning']}", *summ.get("warnings", [])]
            # the round that turned or moved the start into the symmetry frame, kept by every later round that went on
            # from it without a search: the job's maps are not in its input's frame (mapframe._turned)
            from .mapframe import symmetry_moved
            relax_ = summ.get("sym_relax") if isinstance(summ.get("sym_relax"), dict) else {}
            if symmetry_moved(summ.get("symmetry_frame")) or relax_.get("frame"):    # (a relaxation turned too)
                summ["frame_turned"] = rnd
            elif (best_summ or {}).get("frame_turned") and best is not None:
                summ["frame_turned"] = best_summ["frame_turned"]
            try:
                tab = project.table(jp, "particles").read()
                u, h = np.asarray(tab["uid"], np.int64), np.asarray(tab["half"], np.int64)
                mv, xy = particle_places(project, pj, u)      # (where each is: its half goes to the same particle
                tk = tube_keys(project, pj, mv, particle_tubes(project, pj, u))   # picked again on a micrograph made
                if known is not None:                         # again; its filament: later pieces join that half)
                    extra = ~np.isin(u, known[0])
                    km, kx, ky, kt = known[2], known[3], known[4], np.array(known[5], np.int64)
                    if (kt < 0).any() and len(u):             # (a file of before the filament keys: filled as the
                        o_ = np.argsort(u)                    # particles come back)
                        p_ = np.minimum(np.searchsorted(u[o_], known[0]), len(u) - 1)
                        f_ = (kt < 0) & (u[o_][p_] == known[0])
                        kt[f_] = tk[o_][p_][f_]
                    u, h = np.concatenate([known[0], u[extra]]), np.concatenate([known[1], h[extra]])
                    mv = np.concatenate([km, mv[extra]])
                    xy = np.concatenate([np.stack([kx, ky], 1), xy[extra]])
                    tk = np.concatenate([kt, tk[extra]])
                o = np.argsort(u)
                _save_halves(halves_file, uid=u[o], half=h[o], movie=mv[o], x_a=xy[o, 0], y_a=xy[o, 1], tkey=tk[o])
            except (KeyError, OSError) as e:       # (a table without halves: nothing to keep)
                log(f"[live 3D] halves not recorded ({type(e).__name__}: {e})")
            better = _takes_best(best, rec)
            if better:
                best, best_summ = rec, summ
                if rec.get("cropped") and not final_round:     # (the collection went on after the full-box round:
                    final_done = False                         # a cropped best gets its own at the next live_end)
                if jp.params.get("particles") != pj.id:     # (the images its poses are on, for the next round)
                    project.update_params(jp, particles=pj.id)
                _keep_round(jp, os.path.join(keep, "best"), rnd, dict(rec=rec, summ=summ))
            else:
                rec["worse"] = True
                _keep_round(jp, os.path.join(keep, f"r{rnd:02d}"))
                _put_back(jp, os.path.join(keep, "best"))
                log(f"[live 3D] round {rnd}: {res} A, worse than round {best['round']} ({best['resolution_a']} A): "
                    f"its results are in data/{job.id:03d}/live/r{rnd:02d}; the job keeps round {best['round']}'s")
            rounds.append(rec)
            done_sel, done_src = sel, src
            out = dict(best_summ)
            if isinstance(out.get("validation"), dict):
                out["validation"] = dict(out["validation"], live_halves=dict(
                    rule="a particle keeps the half set of its first round; one joining later gets uid_half(uid)",
                    rounds=_nrounds(rounds)))
            out["live"] = dict(state="waiting", rounds=_nrounds(rounds), round=best["round"], best_round=best["round"],
                               round_t=time.time(), since=time.time(), history=_history(rounds, best))
            project.write_summary(job, out)
            continue
        if P.get("live_end"):
            break
        note("paused" if P.get("live_paused") else "waiting")
        from .cluster import check_time
        check_time()                                 # (on a cluster node near its time limit: ends between rounds)
        time.sleep(LIVE_3D_POLL_S)
    if best_summ is None:
        raise RuntimeError("the session ended it before its first round")
    out = dict(project.summary_of(job))
    if not out.get("directional_fsc"):
        out = _directional_now(project, job, out, log)
    out["live"] = dict(out.get("live") or {}, state="ended", since=time.time())
    return out


def _directional_now(project: Project, job: Job, summ: dict, log=print) -> dict:
    """The directional FSC of the half maps and mask now in a job's folder (a continuous refinement's best round, at
    its end): fsc_directional.* and the summary's directional_fsc / warnings. On failure the summary as it was."""
    from . import diagnostics as dg
    h1p, h2p, mp = job.find("half1_unfil.mrc"), job.find("half2_unfil.mrc"), job.find("mask.mrc")
    if not (h1p and h2p and mp):
        return summ
    try:
        h1, apix = read_mrc(h1p)
        h2, _ = read_mrc(h2p)
        m, _ = read_mrc(mp)
        hel = summ.get("helical")
        d = dg.write_directional_fsc(job.out, h1, h2, apix, m, title_=job.name,
                                     axis=(0.0, 0.0, 1.0) if hel else None, log=log)
    except Exception as e:                       # noqa: BLE001 - a missing diagnostic, not a failed refinement
        log(f"[live 3D] directional FSC of the best round not made ({type(e).__name__}: {e})")
        return summ
    summ = dict(summ, directional_fsc={k: v for k, v in d.items() if k not in ("cones", "res", "warnings")})
    summ["warnings"] = (list(summ.get("warnings") or []) + list(d.get("warnings") or [])
                        + (wrong_screw_warning(d, hel if isinstance(hel, dict) else None) if hel else []))
    project.write_summary(job, summ)
    return summ


CONTINUE_STEP = 0.0      # continued_step (EXPERIMENTAL, off): the first step of a refinement continued from a
# refinement's poses, in units of the step that refinement ended at (CELERIS_CONTINUE_STEP=2 turns it on; 0: the step
# from the starting resolution). HCN1 39k from a converged Refine3D's poses, off / 2 / 1, map-model 4.5-3.6 A: default
# settings 0.512 / 0.513 / 0.512 in 53 / 61 / 61 s (6 / 7 / 7 iterations: the rescue iterations set the count),
# Membrane or flexible 0.700 / 0.695 / 0.701 in 177 / 193 / 178 s - neutral there. Meant for runs without rescues
# (helical: an 868k-segment continuation spent 3 of its 5 iterations above the 0.5 deg its poses came from); not
# measured on one.


def continued_step(project: Project, qj) -> float | None:
    """The first angular step (deg) for a refinement from the poses of job qj, when qj is a refinement whose search
    ended at a known step: CONTINUE_STEP x that step. None otherwise (the engine's own first step)."""
    f = float(os.environ.get("CELERIS_CONTINUE_STEP", CONTINUE_STEP))
    if qj is None or f <= 0 or qj.type not in ("Refine3D", "LocalRefine"):
        return None
    hist = (project.summary_of(qj) or {}).get("history") or []
    last = next((h.get("step") for h in reversed(hist) if isinstance(h, dict) and h.get("step")), None)
    return None if not last else f * float(last)


LARGE_SET_MIN = 50000      # Refine3D large_set auto: from this many particles
LARGE_ACTIVE_SET = 0.25    # ... its active_set share


def large_on(mode, n: int) -> bool:
    """large_set (auto / on / off, or a bool) for a refinement of n particles."""
    m = str(mode).strip().lower()
    if m in ("auto", ""):
        return n >= LARGE_SET_MIN
    return m in ("on", "true", "1", "yes")


def large_requested(s, n: int) -> bool:
    """Whether large_set asks for the active set on this refinement of n particles (the job's own active_set is 0)."""
    return float(getattr(s, "active_set", 0.0) or 0.0) <= 0 and large_on(getattr(s, "large_set", "off"), n)


def large_args(s, n: int) -> dict:
    """Refine3D's active_set (refine_particles' argument) and coarse_sample for a refinement of n particles: the job's
    own values, the active set at LARGE_ACTIVE_SET where it is 0 under large_set. Whether it then runs is
    refine_particles' decision (last_active_status: Ewald, helical, search limits, pose priors ... turn it off):
    large_set_summary reports it."""
    act, cs = float(getattr(s, "active_set", 0.0) or 0.0), int(getattr(s, "coarse_sample", 0) or 0)
    if large_requested(s, n):
        act = LARGE_ACTIVE_SET
    return dict(active_set=active_arg(s, act), coarse_sample=cs)


def large_set_summary(s, n: int, rp, log=None) -> dict | None:
    """Summary key large_set of a Refine3D: what large_set asked for and what ran (rp = abinitio.refine_particles after
    the run: last_active_status, last_active - the probes). None when large_set asked for nothing. Logs it."""
    if not large_requested(s, n):
        return None
    st_ = getattr(rp, "last_active_status", None) or dict(used=False, why_not=["not run"])
    probes = len(getattr(rp, "last_active", None) or [])
    out = dict(mode=str(getattr(s, "large_set", "auto")), particles=int(n), active_set=LARGE_ACTIVE_SET,
               used=bool(st_.get("used")), why_not=list(st_.get("why_not") or []), probes=probes)
    if log is not None:
        if out["used"]:
            log(f"[3d] large set ({n:,} particles, large_set {out['mode']}): active_set {LARGE_ACTIVE_SET:g} used, "
                f"{probes} probe(s)" + ("" if probes else " - the finest step came too late for one"))
        else:
            log(f"[3d] large set ({n:,} particles, large_set {out['mode']}): active_set {LARGE_ACTIVE_SET:g} not used "
                f"({', '.join(out['why_not'])})")
    return out


ACTIVE_SET_MIN = 30000      # Refine3D active_set: sets smaller than this are refined as without it - a block's pass has
# the costs of an iteration that do not depend on the particles (references, masks, FSC: seconds), and on a small set
# they outweigh the search it saves (beta-galactosidase, 4,451 particles, preset Membrane or flexible: 73 -> 89 s)


def active_arg(s, share: float | None = None) -> dict | None:
    """Refine3D's active_set as refine_particles' active_set (None: off). CELERIS_ACTIVE_OPTS (research): a JSON dict
    over activeset.DEFAULTS laid over it (and turning it on)."""
    a = {}
    share = float(getattr(s, "active_set", 0.0) or 0.0) if share is None else float(share)
    if share > 0:
        a.update(share=share, min_particles=ACTIVE_SET_MIN)
    extra = os.environ.get("CELERIS_ACTIVE_OPTS")
    if extra:
        a.update(json.loads(extra))
    return a or None


def anneal_arg(s) -> dict | None:
    """Refine3D's anneal_* settings as refine_particles' anneal_basins (None: off): anneal_policy's settings
    (annealmarg.POLICIES) and the job's. CELERIS_ANNEAL_OPTS (research): a JSON dict over annealmarg.DEFAULTS laid
    over them."""
    if int(getattr(s, "anneal_iters", 0) or 0) <= 0:
        return None
    from . import annealmarg
    a = annealmarg.policy(getattr(s, "anneal_policy", annealmarg.POLICY))
    a.update(iters=int(s.anneal_iters), k=int(s.anneal_k), t_start=float(s.anneal_t_start),
             t_end=float(getattr(s, "anneal_t_end", 4.0)), shift_radius_a=float(s.anneal_shift_a),
             hold=bool(getattr(s, "anneal_hold", True)))
    extra = os.environ.get("CELERIS_ANNEAL_OPTS")
    if extra:
        a.update(json.loads(extra))
    return a


class _ReportMaps:
    """One model write on the round's existing worker. Inputs stay read-only through wait()."""

    def __init__(self, pool: Executor, device: torch.device | str) -> None:
        self.pool, self.device = pool, device
        self.future = None

    def submit(self, *args: Any, **kwargs: Any) -> None:
        from .jobs_initial import write_model_maps

        def save() -> None:
            with gpu.use(self.device), torch.no_grad():
                write_model_maps(*args, **kwargs)

        # The worker copies on its default stream. Finish the mask product
        # and both half maps first, even when running on a custom stream.
        gpu.current_stream(self.device).synchronize()
        self.future = self.pool.submit(save)

    def wait(self) -> None:
        self.future.result()



@maputil.shared_band_job
def _refine3d_round(project: Project, job: Job, log=print, s: Refine3DSettings | None = None, inputs=None,
                    known_halves=None, directional: bool = True, noise_pool=None) -> dict:
    """One refinement: the job's results written, its summary returned (not written). inputs: (particles, poses,
    reference) jobs instead of the job's own params (a continuous refinement's round); known_halves: (sorted uids,
    halves) the particles had in its earlier rounds - one coming back keeps its half; directional False: no
    directional FSC (a continuous refinement's rounds: it is made for the best round at the end)."""
    from . import abinitio as ab
    from . import refinecore as rc
    rc.run_shared_reset()           # (summary ref_shared: this round's references only)
    s = s or settings_of(job, Refine3DSettings)
    if inputs is None:
        inputs = (project.job(job.params[k]) if job.params.get(k) not in (None, "", 0) else None
                  for k in ("particles", "poses", "reference"))
    pj, qj, rj = inputs
    rj = None if rj is None else map_job(project, rj)
    # the common loading stage (refinecore.load): from poses (symmetry-expanded ones: one row per copy, each image
    # loaded once), from the map alone (no poses), with particles that have no pose yet (search_new)
    from . import refinecore as rc
    L = rc.load(project, job, s, pj, qj, expand=qj is not None and qj.type not in CLASS_JOBS, with_img=True,
                classes=s.classes, log=log, search_new=bool(s.search_new), known_halves=known_halves)
    src, poses, t_start, half, n_dup, dist, img, new = L.src, L.poses, L.t_start, L.half, L.n_dup, L.dist, L.img, L.new
    vh = L.history
    max_res = L.max_res_a
    resplit_ = bool(L.resplit) and qj is not None       # halves made again at qj's poses: a coarse common start
    ses, clf, info = L.ses, L.clf, L.info
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    if noise_pool is not None and gpu.is_gpu(dev) and str(s.mask).lower() == "auto":
        ab.prefetch_fsc_noise(noise_pool, b, dev)
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float() if qj is not None else torch.eye(3).repeat(len(img), 1, 1)
    t = torch.as_tensor(t_start).float()
    R0 = rc.reference(project, rj, s, poses, len(t_start), posed=qj is not None, log=log,
                      poses_job=qj)                 # (the common start stage)
    ref_cls, ref, ref_apix, r_ref = R0.cls, R0.map, R0.apix, R0.res_a
    helical = s.helical_rise_a > 0
    if helical and s.noise_start:   # a filament crosses the "background": it would count as noise
        raise ValueError("noise_start reads the background outside the particle; a filament has none (helical refinement)")
    ref_warnings = []
    cylinder = helical and str(s.helical_start).lower() in ("cylinder", "lattice")
    from_particles = qj is None and rj is None and not s.reference_map and not cylinder
    if from_particles and helical:
        raise ValueError("a helical Refine3D without poses needs a reference (job or reference_map) or helical_start "
                         "'cylinder' / 'lattice'")
    if helical and s.sym.upper() != "C1":
        raise ValueError("helical refinement: the point group about the helical axis is helical_sym (sym stays C1)")
    from .viewlimit import from_settings as view_limit_of
    vlim = view_limit_of(s, s.helical_sym if helical else s.sym)       # refused before any search (bad edges)
    # global_res_a in a search that runs, on a box only the run knows (a workflow or a Live round made before it): no
    # coarser than the box (refinecore.runtime_search_res)
    glob_res = float(s.global_res_a)
    if qj is None or s.global_iters > 0 or bool(np.any(new)) or helical or vlim is not None:
        glob_res = rc.runtime_search_res(glob_res, box_a, "global_res_a", log, ref_warnings)
    if vlim is not None and helical and not vlim.overlaps(90 - s.helical_tilt_range_deg, 90 + s.helical_tilt_range_deg):
        raise ValueError(f"limit_tilt_deg: the views searched ({vlim.describe()}) leave no tilt within the helical tilt "
                         f"range 90 +- {s.helical_tilt_range_deg:g} deg")
    cand_info = None
    if helical and str(getattr(s, "helical_candidates", "") or "").strip():
        cands_ = helical_candidates_of(s.helical_candidates, dict(rise_a=s.helical_rise_a, twist_deg=s.helical_twist_deg,
                                                                  sym=s.helical_sym))
        if not cylinder:
            raise ValueError("helical_candidates are decided from a lattice or cylinder start (helical_start): a start "
                             "from a map or poses already holds one symmetry")
        if len(cands_) > 1:
            k_, rows_, w_ = _helical_trials(project, pj, src, img, clf, dataclasses.replace(s, global_res_a=glob_res),
                                            half, cands_, log)
            s = dataclasses.replace(s, helical_rise_a=cands_[k_]["rise_a"], helical_twist_deg=cands_[k_]["twist_deg"],
                                    helical_sym=cands_[k_]["sym"])
            ref_warnings += w_
            cand_info = dict(table=rows_, chosen=k_ + 1, trial_segments=HELICAL_TRIAL_SEGMENTS,
                             rule=f"highest mean segment fit; within {100 * FIT_CLOSE:g} % of it the first given")
    from .subtract import recentred_frame
    rf = None if helical else recentred_frame(project, qj, box_a / b, b, particles=pj)    # a re-centring Subtract's images / poses: its region
    from .frames import frame_of
    # (the frame the start map is in: a reference made in a region's frame - its summary records it, or a reference_map
    # file in such a job's folder - holds the region at its box centre, and rf.map cuts it accordingly)
    start_frame = frame_of(project, s.reference_map) if s.reference_map else \
        frame_of(project, rj) if rj is not None else None
    ref_frame = None if rf is None else start_frame
    if rf is not None:          # (a region-frame reference its refinement turned into a symmetry frame: refused)
        from .subtract import turned_reference_refusal
        why_ = turned_reference_refusal(project, s.reference_map or (rj.id if rj is not None else None), rf, qj)
        if why_:
            raise ValueError(why_)
    # the frame a given mask is put in: that of the poses' maps; without poses that of the start map (the poses are
    # found against it as stored, so the maps are in its frame - a region reference's: the mask moved to the consensus
    # frame sat the region's offset off the start)
    mask_frame = frame_of(project, qj) if qj is not None else start_frame
    if cylinder:
        res0 = s.res_start_a or 20.0
        vol = None
    else:
        res0 = rc.start_res(s, R0)
        if resplit_ and rc.resplit_start_res(res0) > res0:
            # (the new halves' poses were aligned against references holding both: from a coarse common start only)
            log(f"[3d] the half sets were made again at {qj.name}'s poses: both halves start from one map at "
                f"{rc.resplit_start_res(res0):g} A, not {res0:.1f} A")
            res0 = rc.resplit_start_res(res0)
        r_search = None if helical or qj is not None else rc.search_start_res(
            s, R0, clf.p.diameter_a, size_known=bool(s.diameter_a) or bool(getattr(src, "mask_diameter_known", False)))
        if r_search is not None:
            res0 = r_search
            log(f"[3d] no poses: the search and the first iteration at {res0:.1f} A (the {clf.p.diameter_a:.0f} A "
                f"particle mask / search_res_elements {s.search_res_elements:g}; the reference reports "
                f"{R0.job_res_a:.1f} A)")
        if from_particles:
            ref, ref_apix = _abinitio_start(project, job, clf, s, log, ref_warnings)
            ref_warnings.append("the start map was made ab initio from these particles (no poses, no reference): its "
                                "hand is arbitrary - check it against a model or a known map")
        if rj is not None and not s.reference_map:
            log(f"[3d] reference {rj.name}" + (f" class {ref_cls}" if ref_cls else "") + f" ({ref.shape[0]} px at "
                f"{ref_apix:.4f} A) on the working grid ({b} px at {box_a / b:.4f} A), from {res0:.2f} A")
        vol = _start_box(ref, ref_apix, b, box_a / b) if rf is None else rf.map(ref, ref_apix, frame=ref_frame)
        # (not for a helical map: a filament fills the box, so the size says nothing about the pixel size)
        for w_ in () if helical else reference_size_check(ref, ref_apix, clf.p.diameter_a, float(src.apix)):
            log(f"[3d] warning: {w_}")
            ref_warnings.append(w_)
    del ref, R0
    hm = None if s.reference_map or cylinder else half_maps_start(project, rj, qj, half, ref_cls, resplit=L.resplit)
    halves0 = None if hm is None else [_start_box(h, hm[1], b, box_a / b) if rf is None
                                       else rf.map(h, hm[1], frame=None if rj is None else frame_of(project, rj))
                                       for h in hm[0]]
    del hm
    if rf is not None:
        t = rf.shifts(A, t)
        log(f"[3d] {qj.name}'s images are re-centred on its region: the reference, the mask and the poses moved to "
            f"its centre {rf.describe()} (the region's frame, as LocalRefine)")
    frame_job = qj if qj is not None else (rj if not s.reference_map else None)
    if frame_job is not None:           # the group the maps have, including a requested relaxation
        mj_ = map_job(project, frame_job)
        start_sym = str(project.summary_of(mj_).get("sym") or mj_.params.get("sym") or "C1").upper()
    elif from_particles and not re.fullmatch(r"[CD]\d+", s.sym.strip().upper()):
        # (the ab initio start imposed T / O / I from its random start, in its own frame: no frame to find - and
        # symalign finds only Cn / Dn frames, so asking it failed after the start map was made)
        start_sym = s.sym.strip().upper()
    else:
        start_sym = "C1"
    sym_frame = sym_R = sym_c = None
    sym_fallback = False                                # symmetry_check: a weak axis in the start map
    if s.align_symmetry and s.sym.upper() != "C1" and s.sym.upper() != start_sym:
        from .symalign import apply_frame, sym_frame as _frame
        c_info = None
        from . import ewald as ew
        e_res = ew.resolve(project, getattr(s, "ewald", "off"), [pj] + ([qj] if qj is not None else []),
                           log=lambda *x: None)
        ew_on = e_res[0] != "off"                       # (auto resolves off without a CtfRefine sign in the lineage)
        if s.symmetry_check and (rf is not None or ew_on):
            # (a re-centred region keeps its recorded origin; with the Ewald correction the insertion's curved
            # sidebands would need the centring's depth term too)
            c_info = dict(skipped="region frame" if rf is not None else "ewald")
            log(f"[3d] The start map was not re-centred on its symmetry centre: "
                + ("its images are a re-centred region's, whose origin is recorded." if rf is not None else
                   "the Ewald correction is on.") + " Its frame was searched about the box centre.")
        elif s.symmetry_check:
            posed = False if qj is None else torch.as_tensor(~np.asarray(new, bool))
            vol, halves0, t, _, sym_c, c_info = _symmetry_centre(vol, halves0, A, t, box_a / b, s.sym, log,
                                                                 posed=posed)
        R, sym_frame = _frame(vol, box_a / b, s.sym, log=log)
        sym_frame["from"] = start_sym
        if s.symmetry_check:
            sym_frame["centre"] = c_info
            sym_fallback = _symmetry_gate(sym_frame, s.sym, log)
        if not sym_frame.get("kept_frame") and not sym_fallback:   # (a start in a frame of the group keeps it)
            sym_R = R
            if halves0 is not None:
                halves0 = [apply_frame(h, A, R)[0] for h in halves0]
            vol, A = apply_frame(vol, A, R)
            log(f"[3d] the start map and its poses turned by {sym_frame['rotation_deg']:.2f} deg into the {s.sym} frame "
                f"(summary symmetry_frame.rotation: columns = the start map's directions of the frame's x, y, z; poses A R)")
    idx = torch.as_tensor(img)
    n_rows = len(img)
    # (symmetry_check's fallback: particles without poses search the whole sphere, not the group's unit, in a map
    # whose frame was not found)
    s_search = dataclasses.replace(s, sym="C1") if sym_fallback else s
    global_at = tuple(range(1, s.global_iters + 1))
    settle_from = 1                                     # MAP_START_SETTLE for a start from a map alone
    ann_arg = anneal_arg(s)                             # (map_start_anneal for a start from a map alone)
    hel = hel_info = seed_starts = None
    new_search = None                                   # (search_new: the summary's newcomer_search record)
    if helical:
        hel, hel_info, A, t, vol, halves0, g_at = _helical_start(project, pj, src, img, clf, s, A, t, vol, halves0,
                                                                  qj is not None, cylinder, log, new=new,
                                                                  poses_helical=helical_poses(project, qj),
                                                                  poses_from="" if qj is None else qj.name,
                                                                  same_frame=not s.reference_map and in_helical_frame(
                                                                      project, qj, rj, s.helical_twist_deg))
        seed_starts = hel_info.pop("seed_starts", None)
        ref_warnings += hel_info.get("warnings", [])
        if hel_info.get("start_poses") in ("searched", "priors") and not s.res_start_a and res0 < 30.0:
            # rot and the axial shift found anew: the map is trusted to 30 A only, as for a start without poses
            # (TMV from a C1 refinement's poses: from 8 A every such start - priors or kept tilt / psi, with or without
            # the rot scan - settled with the half-map FSC dipping below 0.143 at ~16 A and 0.9 past it, 15.8-17.9 A;
            # from 30 A 3.5 A, Nyquist, on the stated lattice)
            log(f"[helical] start poses searched: the first iteration at 30 A (the reference's {res0:.1f} A is not "
                f"used before the search has put the segments in register)")
            res0 = 30.0
            hel_info["start_search"]["res_start_a"] = 30.0
        if cand_info:
            hel_info["candidates"] = cand_info
        global_at = tuple(sorted(set(global_at) | set(g_at)))

    def noise0():
        """The noise spectrum for a search before refine_particles (noise_start, noise_model "residual"), or None."""
        if not s.noise_start or s.noise_model != "residual":
            return None
        return ab.noise_spectrum(clf, idx, None if half is None else torch.as_tensor(half), box=b, log=log)[0]
    if resplit_ and torch.is_tensor(vol) and halves0 is None and not cylinder:
        # (the halves made again: the common start itself low-passed at res0, not only the first iteration's band)
        from .voltools import filter_map
        vol = filter_map(vol, box_a / b, res_a=float(res0)).to(vol.device)
    if helical:                                         # (a featureless start carries no sign)
        vol, halves0, _ = rc.scale_start(clf, idx, A, t, vol, b, res0, "the reference", log, ref_warnings, halves0,
                                         sign=not cylinder, half=None if halves0 is None else half)
    elif qj is None:
        res0 = rc.runtime_search_res(res0, box_a, "the start search at res_start_a", log, ref_warnings)
        A, t, vol = _search_from_map(clf, idx, t, vol, b, res0, s_search, log, sigma2=noise0())
        if getattr(_search_from_map, "last_sign", None) and _search_from_map.last_sign.get("reversed"):
            ref_warnings.append(NEGATIVE_FIT_WARNING.format(how=_search_from_map.last_sign["how"]))
        global_at = tuple(range(2, max(s.global_iters, 2) + 1))   # the search above was the first
        ann_arg = ann_arg or map_start_anneal(s)
        if s.global_iters <= 2:
            settle_from = MAP_START_SETTLE
            if CLIMB_SETTLE is not None:            # (research switch with abinitio.CLIMB)
                settle_from = CLIMB_SETTLE
    else:
        if new.any():                                   # search_new: their poses from the reference (the scale below
            inew = torch.as_tensor(np.flatnonzero(new))   # then comes from every particle at its pose)
            res_new = rc.runtime_search_res(max(res0, glob_res or 12.0), box_a, "the search of the particles without a "
                                            "pose (res_start_a, global_res_a)", log, ref_warnings)
            own_halves = halves0 is not None and getattr(ab, "HALF_STARTS", False)     # (start = "half maps" below)
            A_n, t_n, new_ref = _search_newcomers(clf, idx[inew], t[inew], None if half is None else
                                                  np.asarray(half)[np.flatnonzero(new)], vol,
                                                  halves0 if own_halves else None, b, res_new, s_search, log,
                                                  sigma2=noise0())
            A[inew], t[inew] = A_n, t_n
            new_search = dict(particles=int(new.sum()), res_a=round(float(res_new), 2), reference=new_ref)
            log(f"[3d] {int(new.sum()):,} particles without poses in {qj.name} searched all orientations at "
                f"{res_new:.0f} A against {new_ref}; {int((~new).sum()):,} start from their poses")
        # (a negative scale: dark protein, or poses that do not belong to this reference)
        vol, halves0, _ = rc.scale_start(clf, idx, A, t, vol, b, res0, log=log, warnings=ref_warnings, halves=halves0,
                                         half=None if halves0 is None else half)
    init = vol.to(dev)                                # the real map (a padded Volume at box 512 would be 8.6 GB)
    start = "ab initio from the particles" if from_particles else "one map"
    if halves0 is not None and getattr(ab, "HALF_STARTS", False):
        start = rc.half_start(rj, ref_cls, res0, log)
    # (the band the halves share by construction - from one map: the start's; from an earlier refinement's or Live
    # round's halves: carried from it - for abinitio.leak_dip and the reporting rule)
    band = rc.set_shared_band(rc.job_band(start, res0, box_a, b, *((project.summary_of(rj.id), rj.name)
                                                                  if start == "half maps" else ())), box_a)
    t0 = time.perf_counter()
    A_start = A.clone()
    if not helical:         # the 3D sphere holds the start map's density, not only the 2D particle mask's diameter
        try:
            clf.envelope_a = ab.envelope_diameter(init[0] if isinstance(init, (list, tuple)) else init, box_a / b,
                                                  clf.p.diameter_a)
        except Exception as e_:                     # noqa: BLE001 - the particle mask's sphere then
            log(f"[3d] start map envelope not measured ({e_!r})")
        else:
            ref_warnings += start_mask_warnings(clf.p.diameter_a, clf.envelope_a)
    from .frames import frame_of
    # (a re-centred region: the given mask placed once, about the region's centre, against the map the start came from -
    # the reference_map file, else the reference job's (class) map: rf.map puts it on the grid centre on centre; with
    # neither, the consensus job's map)
    mask_moves = []
    sm = None if helical else solvent_mask_arg(project, s.mask, b, box_a / b, [init], res0, ab.mask_diameter(clf),
                                               log=log, frame=mask_frame,
                                               like=refine_mask_like(s, rj, qj, ref_cls), rf=rf,
                                               rf_like=refine_mask_like(s, rj, None, ref_cls), moves=mask_moves)
    sm = moved_mask(project, sm, s.mask, s.sym, None, sym_c, sym_R, A, box_a / b, log)
    if start == "half maps":
        init = (halves0[0].to(dev), halves0[1].to(dev))
    del halves0
    from . import ewald as ew
    e_mode, e_sign = ew.resolve(project, getattr(s, "ewald", "off"), [pj] + ([qj] if qj is not None else []), log=log)
    if ab.RESUME is not None:      # (research hook, scripts/soft_insert_eval.py: the rows' uids, for a state kept by uid)
        ab.RESUME["uids"] = src.parts["celUid"].to_numpy(np.int64)[img]
    # the core settings' engine arguments (refinecore.engine_args: the one translation every refinement job uses), then
    # Refine3D's own: its start, searches, rescues, helical state
    core_args = engine_args(s, src=src, img=img, log=log, limit_tilt=vlim or 0.0)
    late_its = late_rescue_of(s, from_map=qj is None and hel is None)
    if late_its and not tuple(s.late_rescue_iters):
        log(f"[3d] start from a map alone: late rescues at iterations {', '.join(map(str, late_its))} "
            f"(late_rescue_auto)")
    ref_prior = core_args.get("ref_prior")
    mem_auto, mem_rec = membrane_args(s, core_args, helical=hel is not None)
    step_cap = None if (helical and cylinder) or new.any() or global_at or s.anneal_iters > 0 \
        else continued_step(project, qj)
    if sym_fallback:            # symmetry_check: two iterations without symmetry, then the frame of that map
        init, A, t, sm, core_args = _symmetry_fallback(
            lambda init_, A_, t_, sm_, extra: ab.refine_particles(
                clf, idx, A_, t_, [init_], **dict(core_args, **extra, soft_final=0), settle_from=settle_from,
                res_start=res0,
                step_cap=step_cap, global_at=global_at, global_res=glob_res, box=b,
                global_method=s.global_method, global_low_weight=float(s.global_low_weight),
                anneal_basins=anneal_arg(s), **large_args(s, len(idx)),
                half=None if half is None else torch.as_tensor(half), solvent_mask=sm_, rescue_frac=s.rescue_frac,
                rescue_at=tuple(s.rescue_iters), rescue_shift=s.rescue_shift_a, rescue_res=s.rescue_res_a,
                rescue_topk=s.rescue_topk, view_gamma=float(s.rebalance), anti_trap=float(s.anti_trap),
                late_rescue=late_its, late_rescue_frac=s.late_rescue_frac, helical=hel,
                ewald="both" if e_mode == "both" else e_sign, seed_starts=seed_starts, membrane_auto=mem_auto,
                log=log),
            init, A, t, sm, core_args, box_a / b, s.sym, sym_frame, ref_warnings, log,
            mask_moves=torch.is_tensor(sm) and str(s.mask).strip().lower() != "static",
            centre=not (sym_frame.get("centre") or {}).get("skipped"),
            c1_args={k: v for k, v in engine_args(dataclasses.replace(s, sym="C1"), src=src, img=img, log=log,
                                                  limit_tilt=view_limit_of(dataclasses.replace(s, sym="C1"), "C1")
                                                  or 0.0).items() if k in ("limit_tilt", "view_sym")})
        if torch.is_tensor(sm) and str(s.mask).strip().lower() == "static":   # (made from the start: made again
            sm = solvent_mask_arg(project, s.mask, b, box_a / b,                # from the new one: its halves' mean)
                                  [0.5 * (init[0] + init[1]) if isinstance(init, (list, tuple)) else init], res0,
                                  ab.mask_diameter(clf), log=log, frame=mask_frame,
                                  like=refine_mask_like(s, rj, qj, ref_cls))
    R_ = sym_frame.pop("_R", None) if sym_frame else None
    sym_c_after = sym_frame.pop("_centre_shift_a", None) if sym_frame else None
    if R_ is not None:      # (the fallback framed the map: the start poses in that frame, for the pose-change report)
        A_start = A_start.float() @ R_.float().to(A_start.device)
    sym_used = s.sym
    # (sym_relax) the soft final iteration only after the relaxed pass, the run's last reconstruction
    main_args = dict(core_args, soft_final=0) if relax_defers_soft(s, hel is not None, sym_used) else core_args
    # Transfer ownership so neither the caller nor the engine wrapper retains
    # the original half maps throughout refinement.
    starts = [init]
    del vol, init
    maps, A, t, z, fscs, res, vols = ab.refine_particles(clf, idx, A, t, starts, consume_inits=True, **main_args,
                                                         settle_from=settle_from, res_start=res0, step_cap=step_cap,
                                                         global_at=global_at,
                                                         global_res=glob_res, box=b,
                                                         global_method=s.global_method,
                                                         global_low_weight=float(s.global_low_weight),
                                                         anneal_basins=ann_arg, **large_args(s, len(idx)),
                                                         half=None if half is None else torch.as_tensor(half),
                                                         solvent_mask=sm,
                                                         rescue_frac=s.rescue_frac, rescue_at=tuple(s.rescue_iters),
                                                         rescue_shift=s.rescue_shift_a, rescue_res=s.rescue_res_a,
                                                         rescue_topk=s.rescue_topk,
                                                         view_gamma=float(s.rebalance),
                                                         anti_trap=float(s.anti_trap),
                                                         late_rescue=late_its,
                                                         late_rescue_frac=s.late_rescue_frac,
                                                         helical=hel,
                                                         ewald="both" if e_mode == "both" else e_sign,
                                                         seed_starts=seed_starts, membrane_auto=mem_auto,
                                                         log=log)
    relax_rec = None
    if getattr(s, "sym_relax", False) and hel is None:
        maps, A, t, z, fscs, res, vols, relax_rec = relaxed_pass(
            clf, idx, A, t, vols, res, s, sym_used, res0, core_args, box=b, box_a=box_a, solvent_mask=sm,
            large=large_args(s, len(idx)), ewald="both" if e_mode == "both" else e_sign, membrane_auto=mem_auto,
            log=log)
        sym_used = relax_rec["sym"]
        if relax_rec.get("frame"):              # (the pose-change report compares poses in one frame)
            A_start = A_start.float() @ torch.tensor(relax_rec["frame"]["rotation"]).T.to(A_start.device)
        lo_ = relax_rec.get("located") or {}
        if lo_ and lo_.get("score", 9) < LOCATE_CLEAR:
            ref_warnings.append(f"sym_relax: no {relax_rec['sym']} axis of {relax_rec['sym_from']} stood out after "
                                f"{lo_['iterations']} iterations relaxed to C1 (score {lo_['score']:.2f}): the axis "
                                f"kept may not hold the part that breaks the symmetry; more relax_iters give "
                                f"those iterations more time")
        ag_ = relax_rec.get("asymmetry") or {}
        if ag_.get("r") is not None and ag_["r"] < RELAX_SHARED_MIN:
            ref_warnings.append(
                f"sym_relax: the two half sets share no asymmetry (their asymmetric parts correlate "
                f"{ag_['r']:.2f}): at this resolution the particle looks {relax_rec['sym_from']}-symmetric, and "
                f"this map holds less data per copy than the {relax_rec['sym_from']} refinement before the "
                f"relaxation ({relax_rec['symmetric_resolution_a']} A). Refine with {relax_rec['sym_from']} "
                f"and sym_relax off for the symmetric map")
    hrel_rec = None
    if hel is not None and int(getattr(s, "helical_relax_k", 0) or 0) >= 2:
        maps, A, t, z, fscs, res, vols, hel, hrel_rec = helical_relaxed_pass(
            clf, idx, A, t, vols, res, s, hel, res0, core_args, box=b, box_a=box_a, large=large_args(s, len(idx)),
            ewald="both" if e_mode == "both" else e_sign, membrane_auto=mem_auto, log=log)
        if (hrel_rec.get("asymmetry") or {}).get("r") is not None and hrel_rec["asymmetry"]["r"] < RELAX_SHARED_MIN:
            ref_warnings.append(
                f"helical_relax_k: the two half sets share no alternation along the helix (their alternating parts "
                f"correlate {hrel_rec['asymmetry']['r']:.2f}): at this resolution every subunit looks alike, and this "
                f"map averages {hrel_rec['k']} times fewer subunits than the helical refinement before it "
                f"({hrel_rec['symmetric_resolution_a']} A). Refine with helical_relax_k 0 for that map")
    seconds = time.perf_counter() - t0
    apix = box_a / b
    if mem_auto is not None and ab.refine_particles.last_membrane:
        mem_rec.update(ab.refine_particles.last_membrane)
        if mem_rec.get("detected"):
            mem_rec["applied"] = mem_rec.pop("apply", None)
        else:
            mem_rec.pop("apply", None)
    mask_band_record(mem_rec, getattr(ab.refine_particles, "last_graded_band", 0))
    rep = ab.refine_particles.last_res_reported         # the reported rule's resolution (res: the alignment control's)
    eo = rc.engine_out()        # (the common results stage: refinecore.engine_out / pose_columns / close_summary)
    noise_info = eo.noise_start
    if hel is not None:
        hel_info.update(_helical_summary(hel))
        ref_warnings += search_warnings(hel)
        if ab.refine_particles.last_seed_trials:
            hel_info["starts"], w_ = _seed_report(ab.refine_particles.last_seed_trials, hel_info["seeds"], hel, b,
                                                  box_a / b, dev, log=log)
            ref_warnings += w_
            ab.refine_particles.last_seed_trials = None
    h1, h2 = vols[0][0].real(), vols[0][1].real()
    # the half maps' padded spectra (2 x 8 G^3 bytes: 6 GB at box 360, pad 2) are not read again: freed before the
    # report's masks, FSCs and directional FSC (they were held to the sharpening; the unmasked FSC below is ab.fsc's
    # own fsc_maps of these same maps)
    vols = None
    # (the common file stage; a sphere during refinement: a solvent mask made for the report)
    mask_rec = {}           # (an automatic mask that cuts the particle is replaced: refinecore.model_files check)
    # Without the live unmasked map the report reads map_nomask.mrc.
    # Keep synchronous writes there, in live rounds and on tight devices
    # where retaining the masked product could change FSC batching.
    nomask = eo.nomask[0] if eo.nomask else None
    output = None
    if noise_pool is not None and nomask is not None and hel is None and b >= 256 and gpu.nvidia_arch(h1.device):
        from .engine import gpu_free
        if gpu_free(h1.device) > 52 * b ** 3:
            output = _ReportMaps(noise_pool, h1.device)
    smask = rc.model_files(job, clf, maps[0], h1, h2, apix, res[0], mask=eo.mask,
                           nomask=nomask, record=mask_rec, log=log, writer=output.submit if output else None,
                           check=(hel is None and str(s.mask or "auto").strip().lower() in ("auto", "dynamic", "static"))
                           and ("warn" if str(getattr(s, "mask_tighten", "off") or "off").strip().lower()
                                in ("peak", "peak_edges") and str(s.mask or "auto").strip().lower() in ("auto", "dynamic")
                                else True))   # (a user-chosen peak mask: warned, kept; tightening acts on auto only -
                                              # a static mask that cuts the particle is replaced, not blamed on it)
    # Only scalar metadata is needed after model_files. Release both owners
    # of the particle store before the report FFTs.
    report_diameter = ab.mask_diameter(clf)
    wavelength, particle_diameter = clf.optics.wavelength, clf.p.diameter_a
    n_images = int(clf.N)
    capped = (getattr(clf, "box_capped", None), clf.box_a)      # (read before clf goes: the summary's box warning)
    from .jobs_class2d import blanked_count, note_blanked
    n_blank = blanked_count(clf)                                # (and the images the loader set to zero)
    ses.clf = clf = L = None

    if hel is not None:     # a helix runs through the box's z faces: tapered there (fscset.face_taper) - the
        from .fscset import face_taper      # unmasked curve and rule 2's unmasked fallback alike
        ft_ = face_taper(h1.shape[0], box_a / b, h1.device)
        # The report's unmasked helix still needs the face taper. The masked curve
        # is already part of the phase-randomisation correction for both geometries.
        fsc_sol = ab.corrected_masked_fsc(h1, h2, smask, fallback_window=ft_)
        fsc_unm = ab.fsc_maps(h1 * ft_, h2 * ft_)
        del ft_
    else:
        from .sharpen import RefinementFSC
        report_fsc = RefinementFSC.measure(h1, h2, smask)
        fsc_sol, _, _, fsc_unm, _ = report_fsc.parts
    fit, used, half_used = eo.score, eo.used, eo.half
    _write_results(project, job, src, img, rc.pose_columns(job, s, A, t, eo, poses, src, box_a))
    # (from the curve before a rise past its crossing: fscset.rise_guard - the same shell under RELION's rule)
    from .fscset import rise_guard
    res_sol = ab.resolution_from_fsc(rise_guard(fsc_sol)[0], box_a)
    tag = f"{job.name} · {n_rows:,} particles · " + (
        f"helical {hel_info['rise_a']:.3f} Å / {hel_info['twist_deg']:.2f}°" + (
            f" {s.helical_sym}" if s.helical_sym.upper() != "C1" else "") if hel is not None else sym_used)
    report = refinement_report(job, tag, sym_used, box_a, apix, A_start, A, t, fit, used,
                               ab.refine_particles.last_history,
                               # With halves the report computes the full FSC set, including
                               # its own spherical curve. Only extra curves belong in fsc.
                               fsc={},
                               # The renderer prefers the already available unmasked map. Let it
                               # transfer the fallback only if the unmasked map is unavailable.
                               resolution_a=res_sol, maps=[maps[0]],
                               masks=[smask], nomask=[nomask],
                               halves=[(h1, h2)], corrected=fsc_sol, diameter_a=report_diameter, device=dev, log=log,
                               directional=directional, helical=hel is not None,
                               limit_tilt=ab.refine_particles.last_search_limits)
    if output:
        output.wait()  # propagate disk errors before sharpening or publishing any result
    if sym_frame:
        report["warnings"] = sym_frame.pop("warnings", []) + report.get("warnings", [])
    if hel is not None:
        ref_warnings += wrong_screw_warning(report.get("directional_fsc"), hel_info)
    if helical and str(s.helical_start).lower() == "cylinder":
        st_ = (hel_info or {}).get("starts")
        ref_warnings.append("started from a featureless cylinder: a wrong map can report the same resolution. Compare it "
                            "with a known map or model" + (
                                f" ({st_['n']} random starts were tried, the best-fitting one kept; "
                                f"{st_['agree']} of the other {st_['n'] - 1} gave the same map)" if st_ else
                                ", or with a run from another helical_start_seed"))
    ref_warnings += duplicates_warning(n_dup, int(used.sum()), dist)
    from .rebalance import EXPERIMENTAL_WARNINGS
    for on, key_ in ((float(s.rebalance) > 0, "rebalance"), (float(s.anti_trap) > 0, "anti_trap"),
                     (bool(s.anisotropic_sharpen) and s.sharpen, "anisotropic")):
        if on:
            ref_warnings.append(EXPERIMENTAL_WARNINGS[key_])
    ref_warnings += search_limits_warnings(ab.refine_particles.last_search_limits, global_at)
    if ref_warnings:
        report["warnings"] = ref_warnings + report.get("warnings", [])
    if hel is not None:                     # filament segments are side views by nature: not a warning here; from a
        # lattice / cylinder every segment starts at a random rotation about the axis, so most poses move by design
        report["warnings"] = [w for w in report.get("warnings", []) if not w.startswith("narrow range of views")
                              and not (cylinder and "moved more than 10 degrees" in w)]
    reg_summ = {}
    from .jobspec import retired_note
    if retired_note(job):                                      # (a removed setting value: what ran instead)
        reg_summ["retired_note"] = retired_note(job)
        log(f"[3d] {reg_summ['retired_note']}")
    if ref_prior is not None:                                  # RefineX: the density-modified references per iteration
        reg_summ["ref_denmod"] = ref_prior.history
        from .refdenmod import old_job_note
        if old_job_note(job):
            reg_summ["ref_denmod_note"] = old_job_note(job)
            log(f"[3d] {reg_summ['ref_denmod_note']}")
    if getattr(s, "local_reg", False):
        lr_used_ = local_reg_used(s, mem_rec)
        reg_summ["local_reg"] = local_reg_summary(job, ab.refine_particles, apix, lr_used_)
    reg_summ["membrane"] = mem_rec
    ls_ = large_set_summary(s, len(idx), ab.refine_particles, log)
    if ls_ is not None:
        reg_summ["large_set"] = ls_
    e_summ = ewald_summary(job, e_mode, e_sign, getattr(s, "ewald", "off"), wavelength, particle_diameter,
                           box_a, apix, tag, res_sol, report)
    release_cache()                                             # cache before sharpening: it ran out of GPU memory
    sharp = _sharpen_job_maps(project, job, s, log=log,
                              live_maps=(h1, h2, smask) if hel is not None else report_fsc)
    summ = dict(rc.base_summary(s, eo, n_rows, n_images, n_dup, dist), symmetry_frame=sym_frame,
                # A requested relaxation changes the output group.
                **({"sym": sym_used, "sym_requested": s.sym} if sym_used.upper() != str(s.sym).upper() else {}),
                **({"sym_relax": relax_rec} if relax_rec else {}),
                **({"helical_relax": hrel_rec} if hrel_rec else {}),
                # mask none: the corrected solvent-mask number (report_mask) is the headline, as with a mask
                resolution_a=round(rc.headline_resolution(rep[0], ab.refine_particles.last_mask is not None
                                                          or hel is not None, mask_rec, res_sol), 2),
                resolution_solvent_mask_a=round(res_sol, 2),
                resolution_unmasked_a=round(ab.resolution_from_fsc(fsc_unm, box_a), 2),
                apix=round(apix, 4), box=b, res_start_a=round(res0, 1), start=start, seconds=round(seconds, 1), **report,
                fsc_solvent=[round(float(x), 4) for x in fsc_sol.cpu()], map=project.rel(job.find("map.mrc")), **reg_summ,
                **({"noise_start": noise_info} if noise_info else {}),
                **({"newcomer_search": new_search} if new_search else {}),
                **({"sharpened": sharp} if sharp else {}), **({"helical": hel_info} if hel is not None else {}),
                **({"region_centre_a": [round(float(x), 2) for x in rf.c_xyz]} if rf is not None else {}), **e_summ)
    own_k = 0
    if torch.is_tensor(sm) and str(s.mask).strip().lower() != "static":   # (a given mask: what the symmetry frame
        from .symalign import frame_moves                                  # search here - weak or not - and its
        own_k = len(mask_moves)                                            # parents moved it by, for a continuation
        mask_moves.extend(frame_moves(summ))
        if mask_moves:                                                     # with the same mask)
            summ["mask_transforms"] = mask_moves
    if not helical and start_sym == s.sym.upper():   # (the reference job's record, else the poses job's)
        _inherit_weak_frame(project, [x for x in (None if s.reference_map else rj,
                                                  None if qj is None else map_job(project, qj))
                                      if x is not None and x.id != job.id], summ)
    rs_ = rc.ref_shared_summary(box_a)
    if rs_:
        summ["ref_shared"] = rs_
    if band:
        summ[rc.BAND_KEY] = band
    rc.start_band_note(summ, res_sol, band, log=log)     # (the crossing the job's pages show: solvent mask, corrected)
    solvent_mask_summary(summ, mask_rec)
    rc.close_summary(summ, eo, apix)
    rc.box_capped_summary(summ, *capped)
    own_ = start == "half maps"
    hstart = str(s.helical_start).lower() if cylinder else ""
    from .frames import frame_of, stamp
    fr_ = rf.record(project) if rf is not None else (frame_of(project, qj) if qj is not None else
                                                     start_frame if not cylinder else None)
    if fr_ and qj is None and sym_frame:
        # A C2 axis 6 A off the start's centre becomes the centre of the written map after centring.
        shift = np.zeros(3) if sym_c is None else np.asarray(sym_c, dtype=float)
        if sym_c_after is not None:
            shift = shift + np.asarray(sym_c_after, dtype=float)
        if np.any(shift):
            fr_ = dict(fr_)
            for key in ("centre_a", "world_centre_a"):
                if fr_.get(key) is not None:
                    fr_[key] = np.round(np.asarray(fr_[key]) + shift, 3).tolist()
            if summ.get("mask_transforms"):     # (the frame record - every map's header origin - holds the centring:
                summ["mask_transforms"] = header_held(summ["mask_transforms"], own_k, shift)   # see header_held)
    if fr_:                 # a region's frame: every map written with the header origin that puts it on the consensus
        summ["frame"] = fr_
        log(f"[3d] maps in the region's frame (centre {fr_['centre_a']} A from the consensus box centre): header origin "
            f"set on {stamp(job, fr_)} files, so they open on the consensus map")
    if hel is None and rf is None:                  # (a helix or a region: their classes are not views of this map)
        class_check(project, job, summ, "map.mrc", log=log, refined=True)
    if getattr(ab.refine_particles, "last_anneal", None):    # (anneal_iters) what each search / kept iteration did
        summ["anneal"] = [dict(r) for r in ab.refine_particles.last_anneal]
    note_blanked(n_blank, summ)
    vl.attach(project, job, summ, log=log, resolution_a=res_sol, box_a=box_a, qj=qj, pj=pj, src=src, img=img,
              half=half_used, history=vh, fresh=qj is None or cylinder, own_half_start=own_,
              lock=dict(hel.lock_record) if hel is not None and hel.lock_record else None,
              start=dict(vl.start_info(project, None if s.reference_map else rj, src, s.reference_map,
                                       ("own_half_maps" + ("_regularised" if regularised_halves(rj, ref_cls) else ""))
                                       if own_ else (hstart or ("abinitio_same_particles" if from_particles else ""))),
                         **({"common_start_a": round(float(res0), 1)} if resplit_ and not own_ and not cylinder
                            else {})),
              shared=rc.half_start_record(start, res0, box_a, b)["shared"],
              # a cylinder start is about the map, not the halves: they align to their mean only in the joined
              # iterations (lock: a shared band like any shared start), so it is a note carried to the children
              extra=([vl._reason("cylinder_start", "note", "Started from a featureless cylinder: the FSC says the halves "
                                 "agree, not that the helical lattice is right (a wrong map can report the same "
                                 "resolution). Compare it with a known map or model, or a run from another "
                                 "helical_start_seed.", inherit=True)] if hstart == "cylinder" else [])
              + (vl.helical_reasons() if hel is not None else []))    # screw-averaged halves: at most unknown
    release_cache()
    return summ


def start_mask_warnings(diameter_a: float, envelope_a: float) -> list[str]:
    """Warn on the measured start map only. Later growth does not describe the start map."""
    if diameter_a > 0 and envelope_a > 1.3 * diameter_a:
        return [f"The particle mask (diameter {diameter_a:.0f} Å) may be too small for this map "
                f"(density reaches {envelope_a:.0f} Å)."]
    return []


def search_limits_warnings(sl_, global_at=(), hint: bool = True) -> list:
    """The view limit's warning (refine_particles.last_search_limits): many starting poses lay outside it (hint: name
    Refine3D's global_iters, a setting only Refine3D has)."""
    if not sl_ or sl_.get("snapped_share", 0) <= 0.05:
        return []
    again = sl_.get("searched_again", 0)
    return [f"limit_tilt_deg {sl_['limit_tilt_deg']:g}: {sl_['snapped_share'] * 100:.0f}% of the starting poses lay "
            f"outside the views searched and were moved to the band's edge"
            + (f" ({sl_.get('searched_again_took', 0)} of {again} took a pose a search inside it found)" if again else
               "" if global_at or not hint else "; a global search (global_iters >= 1) finds their best pose in it")]


def ewald_summary(job: Job, mode: str, sign_: float, setting, wavelength: float, diameter_a: float, box_a: float,
                  apix: float, tag: str, res_a: float, report: dict) -> dict:
    """A refinement's summary key "ewald" (ewald.py): its mode and the sign used (applied: what the insertion did -
    "partly" with flat_insertions when an insertion path put images in flat, refine_particles.last_ewald_flat;
    marginalize inserts the side bands at every support point); with "both" the three arms
    (refine_particles.last_ewald: ewald.compare's report), ewald_fsc.png and a warning when the gain is within the
    noise; the expectation from the particle's size (ewald.expectation) whenever the setting is not off."""
    from . import abinitio as ab
    from . import ewald as ew
    out = dict(mode=mode, setting=str(setting), applied=ew.label(sign_))
    flat = sorted(getattr(ab.refine_particles, "last_ewald_flat", None) or ())
    if sign_ and flat:            # insertion paths without side bands (soft_mass, anneal_basins' other candidates)
        out.update(applied="partly", flat_insertions=flat)
        report["warnings"] = list(report.get("warnings") or []) + [
            f"Ewald sphere correction {ew.label(sign_)}: the images {' and '.join(flat)} inserts went in flat (no side "
            f"bands there); the map mixes corrected and flat insertions"]
    le = getattr(ab.refine_particles, "last_ewald", None)
    if mode == "both" and le is not None:
        r = le["report"]
        out.update(r, applied=ew.label(r["sign"]))
        ew.figure(job.out("ewald_fsc.png"), le["curves"], box_a, apix, tag, r)
        report["figures"] = sorted(set(report.get("figures") or []) | {"ewald_fsc.png"})
        if ew.warning(r):
            report["warnings"] = list(report.get("warnings") or []) + [ew.warning(r)]
    if mode != "off":
        out["expectation"] = ew.expectation(res_a, wavelength, diameter_a)
    return {"ewald": out}


Z_STEPS_MIN = 3     # helical Refine3D warns when helical_z_percentage x the box holds fewer rise steps than this (a coarse
                    # operator k x rise, or a long rise in a short box)


def z_steps_warning(z_percentage: float, box_a: float, rise_a: float, box_px: int = 0) -> list[str]:
    """[a warning] when the central z_percentage of a box_a box holds fewer than Z_STEPS_MIN rises, else []. A larger
    helical_z_percentage is advised only when one that holds them is accepted (below 1, and with box_px within
    helical.z_percentage_max of that box): else the advice named a value the job then refused."""
    span = float(z_percentage) * float(box_a)
    if rise_a <= 0 or span >= Z_STEPS_MIN * rise_a:
        return []
    from .helical import z_percentage_max
    need = math.ceil(100 * Z_STEPS_MIN * rise_a / float(box_a)) / 100
    larger = f"helical_z_percentage {need:.2f} or more, " if need <= (z_percentage_max(box_px) if box_px else 0.99) else ""
    return [f"the central {100 * z_percentage:.0f} % of the box ({span:.0f} A) holds {span / rise_a:.1f} rise steps "
            f"of {rise_a:.2f} A (fewer than {Z_STEPS_MIN}): the screw is imposed from too short a piece - {larger}"
            f"a longer box, or a finer (smaller k) operator"]


def _helical_start(project: Project, pj: Job, src, img, clf, s: Refine3DSettings, A, t, vol, halves0, have_poses: bool,
                   cylinder: bool, log=print, new=None, poses_helical: bool | None = None, poses_from: str = "",
                   same_frame: bool = False):
    """Helical Refine3D: the HelicalRefine (symmetry, priors from the segments' psi prior and filament, the cylinder's
    diameter), the start map in the helical frame and the poses moved with it (helical.start_map_and_poses), or a
    featureless cylinder. Segments without poses start at their psi prior, tilt 90, random rot, and are searched
    within the priors in the first iterations - all of them, or (new: the rows without a pose in the poses job,
    search_new) those among posed ones. Poses of a job without a helical record (poses_helical False: helical_poses;
    poses_from its name) keep tilt, psi and the shift across the axis; rot and the shift along the axis are searched
    within the priors in the first iterations (START_SEARCH). same_frame: the map is the helical poses' own job's
    (helical.start_map_and_poses moves nothing). Returns (hel, info, A, t, map, half maps, global search iterations)."""
    from . import helical as hx
    from .abinitio import euler_to_matrix
    b, box_a = clf.bmax, clf.box_a
    apix = box_a / b
    parts, img = src.parts, np.asarray(img, np.int64)
    pp = parts["rlnAnglePsiPrior"].to_numpy(np.float64)[img] if "rlnAnglePsiPrior" in parts else None
    fil = None
    if "rlnHelicalTubeID" in parts:
        key = np.stack([parts["celMovie"].to_numpy(np.int64)[img], parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]], 1)
        fil = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
    pick = None if project is None or pj is None else project.ancestor(pj, ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "TemplateMatch", "FilamentPick",
                                 "FilamentNet"))
    fw = float(pick.params.get("filament_width_a") or 0) if pick is not None else 0.0
    step_a = (float(pick.params.get("filament_step_a") or 0) or 0.5 * fw) if fw > 0 else 0.0   # (the picking's: a
    outer_d = float(s.helical_outer_a or 0)                                                   # default Pick's 0 =
    if not outer_d:                                                                           # half the width)
        outer_d = fw or float(clf.p.diameter_a)
    tr = parts["rlnHelicalTrackLengthAngst"].to_numpy(np.float64)[img] if "rlnHelicalTrackLengthAngst" in parts else None
    hel = hx.HelicalRefine(s.helical_rise_a, s.helical_twist_deg, s.helical_sym, s.helical_z_percentage, 0.5 * outer_d,
                           0.0, s.helical_tilt_range_deg, s.helical_psi_range_deg, s.helical_shift_a, s.helical_search,
                           psi_prior=pp, filament=fil, track=tr, step_a=step_a, register=bool(s.helical_register),
                           sigma_tilt_deg=float(s.helical_sigma_tilt_deg), sigma_psi_deg=float(s.helical_sigma_psi_deg),
                           sigma_perp_a=float(s.helical_sigma_shift_a), smooth=bool(s.helical_smooth),
                           sigma_phase_deg=float(s.helical_sigma_phase_deg),
                           lock_iters=int(s.helical_lock_iters) if cylinder else 0,
                           lock_res_a=float(s.helical_lock_res_a),
                           rise_min_a=float(getattr(s, "helical_rise_min_a", 0) or 0),
                           rise_max_a=float(getattr(s, "helical_rise_max_a", 0) or 0),
                           twist_min_deg=float(getattr(s, "helical_twist_min_deg", 0) or 0),
                           twist_max_deg=float(getattr(s, "helical_twist_max_deg", 0) or 0))
    zwarn = z_steps_warning(s.helical_z_percentage, box_a, s.helical_rise_a, b)
    for w_ in zwarn:
        log(f"[helical] warning: {w_}")
    info = dict(outer_diameter_a=round(outer_d, 1), z_percentage=s.helical_z_percentage, sym=s.helical_sym,
                **({"warnings": zwarn} if zwarn else {}),
                start=str(s.helical_start).lower() if cylinder else "map",
                given=dict(rise_a=s.helical_rise_a, twist_deg=s.helical_twist_deg), search=bool(s.helical_search),
                **({"search_bounds": dict(rise_a=[round(x_, 4) for x_ in hel.bounds()[0]],
                                          twist_deg=[round(x_, 3) for x_ in hel.bounds()[1]])} if s.helical_search else {}),
                filaments=None if fil is None else int(fil.max()) + 1)
    n = len(img)
    new = None if new is None or not np.any(new) else torch.as_tensor(np.asarray(new, bool))
    if pp is None and (cylinder or not have_poses or new is not None):
        raise ValueError("helical refinement without poses needs the segments' psi priors (a filament Pick job, or "
                         "imported helical segments)")

    def prior_poses(seed=None):
        g = torch.Generator().manual_seed(int(s.helical_start_seed) if seed is None else int(seed))
        return euler_to_matrix(torch.rand(n, generator=g) * 360.0, torch.full((n,), 90.0),
                               torch.as_tensor(pp, dtype=torch.float32))
    g_at = ()
    if cylinder:
        lat = str(s.helical_start).lower() == "lattice"
        vol = (hx.lattice_map(b, apix, 0.5 * outer_d, s.helical_rise_a, s.helical_twist_deg, s.helical_sym, dev=clf.dev)
               if lat else hx.cylinder_map(b, apix, 0.5 * outer_d, dev=clf.dev))
        A, halves0 = prior_poses(), None
        g_at = tuple(range(1, max(s.global_iters, 5, hel.lock_iters + 2) + 1))
        log(f"[helical] start: {'the helical lattice on' if lat else 'a featureless'} cylinder of {outer_d:.0f} A, "
            f"segments searched within the priors in iterations {', '.join(map(str, g_at))}")
        n_seeds = max(1, int(s.helical_start_seeds or 0) or (1 if lat else HELICAL_CYLINDER_SEEDS))
        if n_seeds > 1 and not hel.lock_iters:
            log(f"[helical] {n_seeds} starts need the joined iterations (helical_lock_iters > 0): one start")
            n_seeds = 1
        seed0 = int(s.helical_start_seed)
        info["seeds"] = list(range(seed0, seed0 + n_seeds))
        if n_seeds > 1:       # refine_particles(seed_starts=): each through the joined iterations, the best goes on
            info["seed_starts"] = [prior_poses(seed0 + k) for k in range(1, n_seeds)]
    else:
        st = hx.start_map_and_poses(vol, apix, A if have_poses else None, t, hel, halves0, log=log,
                                    same_frame=bool(same_frame and have_poses and poses_helical))
        vol, halves0 = st["map"], st["halves"]
        info.update(st["info"])
        if have_poses:
            # the shifts along the axis into +-rise / 2 now (the move put the map's centre on the axis, ~tens of A
            # along it): the report's pose changes are then the refinement's, not the screw's
            A, t, _ = hx.wrap_axial(st["A"], st["t"], hel.rise_a, hel.twist_deg)
            out_ = hx.prior_excluded(A.detach().cpu().float(), None if pp is None else hx.prior_direction(pp),
                                     hel.tilt_range_deg, hel.psi_range_deg)
            # the share among the posed segments only: search_new's new ones hold the identity pose (axis along the
            # beam), always outside - counted, a round that more than doubles the set would reset the old poses too
            if new is not None:
                out_ = out_[~new.to(out_.device)]
            n_posed = int(out_.numel())
            info["start_outside_priors"] = round(float(out_.float().mean()), 4) if n_posed else 0.0
            if pp is not None and info["start_outside_priors"] > START_OUTSIDE_MAX:
                # the start's poses do not describe the helical frame (comment at START_OUTSIDE_MAX): every segment
                # from its priors, searched within them, as a start from the map alone
                A, t = prior_poses().to(A.device, A.dtype), torch.zeros_like(t)
                g_at = tuple(range(1, max(s.global_iters, 2) + 1))
                info["start_poses"] = "priors"
                info["start_search"] = dict(
                    iterations=list(g_at), reason=f"{100 * info['start_outside_priors']:.0f} % of the start poses lie "
                    f"outside the priors in the helical frame")
                log(f"[helical] {int(out_.sum()):,} of {n_posed:,} start poses ({100 * info['start_outside_priors']:.0f} %) lie "
                    f"outside the priors in the helical frame (tilt 90 +- {hel.tilt_range_deg:g} deg, psi +- "
                    f"{hel.psi_range_deg:g} deg): they do not describe this frame - every segment starts from its "
                    f"priors (tilt 90, psi prior, random rot), searched within them in iterations "
                    f"{', '.join(map(str, g_at))}; the map is kept")
            elif pp is not None and poses_helical is False:
                # poses of a job without a helical record (a C1 refinement, an ab initio model): their tilt and psi
                # describe the filament's direction, their rot and shift along the axis only the start map's grooves
                # (comment at START_SEARCH) - rot and the axial shift searched within the priors at each segment's
                # own tilt and psi (HelicalRefine.scan_start) and the prior grid, the shift across the axis kept
                g_ = torch.Generator().manual_seed(int(s.helical_start_seed))
                A, t = A @ hx._rz(torch.rand(n, generator=g_) * 360.0).to(A.device, A.dtype), hx.drop_axial(A, t)
                if new is not None:
                    A[new.to(A.device)] = prior_poses()[new].to(A.device, A.dtype)
                    t[new.to(t.device)] = 0
                hel.scan_start = True
                # both half sets from the one map: rot about the axis and the shift along it are found anew, each half
                # in its own start map's register otherwise (half maps of a C1 refinement need not share one)
                halves0 = None
                g_at = tuple(range(1, max(s.global_iters, 2) + 1))
                info["start_poses"] = "searched"
                info["start_search"] = dict(
                    iterations=list(g_at), poses_from=poses_from,
                    reason=f"the poses of {poses_from} carry no helical record: their rot and shift along the axis "
                    f"are not in register with the stated screw",
                    kept="tilt, psi and the shift across the axis")
                log(f"[helical] the poses of {poses_from} carry no helical record (not a helical refinement's): tilt, "
                    f"psi and the shift across the axis are kept, rot and the shift along the axis are searched within "
                    f"the priors in iterations {', '.join(map(str, g_at))} (rot over {360 / hx.parse_point_group(hel.sym)[0]:g}"
                    f" deg at each segment's own tilt and psi, and the prior grid)")
            elif new is not None:            # search_new: the segments selected since have a zero pose - from their
                A, t = A.clone(), t.clone()  # priors in the helical frame, searched within them as a start without
                A[new.to(A.device)] = prior_poses()[new].to(A.device, A.dtype)   # poses (the posed ones keep
                t[new.to(t.device)] = 0                    # theirs unless the search finds a clearly better one)
                g_at = tuple(range(1, max(s.global_iters, 2) + 1))
                log(f"[helical] {int(new.sum()):,} segments without poses start from their priors (tilt 90, psi "
                    f"prior, random rot), searched within the priors in iterations {', '.join(map(str, g_at))}")
            if pp is None and poses_helical is False:
                # START_SEARCH needs the priors (its search is within them): without psi priors the poses are kept and
                # refined locally, as before - said, not refused
                w_ = (f"the poses of {poses_from or 'the input'} carry no helical record, but the segments have no psi "
                      f"priors (rlnAnglePsiPrior): the angle about the axis and the shift along it were not searched, "
                      f"so the refinement may settle on a neighbouring lattice - compare the map with a deposited map or "
                      f"model, or start from segments picked as filaments")
                info.setdefault("warnings", []).append(w_)
                info["start_poses"] = "kept, no priors"
                log(f"[helical] warning: {w_}")
        else:
            A = prior_poses()
            g_at = tuple(range(1, max(s.global_iters, 2) + 1))
    return hel, info, A, t, vol, halves0, g_at


# A helical start from a map with poses (a C1 refinement's): above this share of the poses outside the tilt / psi priors
# once moved into the helical frame with the map, the poses are not used - every segment starts from its priors and is
# searched within them, as from the map alone; at or below it they are clamped to the priors' edges
# (helical.snap_to_priors) as before. Clamped, a majority makes a tilt distribution with two peaks near 90 +- the
# range that the refinement does not leave: a map stretched along the axis by ~1 / cos(tilt) fits such poses, and the
# per-half rise follows the stretch. TMV tutorial (EMPIAR-13339, 75 micrographs, 8,940 segments; a C1 map without
# azimuthal detail, its axis found at symmetry correlation 0.48): 86 % outside 90 +- 15 deg; from the clamped poses the
# tilts stayed at 90 +- 8-12 deg in both halves, rise 1.4155 / 1.4045 A per half (refined value 1.3995), 3.70 A at
# 1.71 A/px and a plateau at 3.67 A at 0.91 A/px; the same map from the priors 3.45 A (Nyquist), rise 1.3997 / 1.3994,
# then 2.31 A at 0.91 A/px. Starts from a helical refinement or a good C1 map lie far below (the earlier TMV project:
# 0.8 % and 5.9 %) and are unchanged.
START_OUTSIDE_MAX = 0.5

# START_SEARCH: a helical start from the poses of a job without a helical record (a C1 Refine3D, an InitialModel, any
# job that never imposed the screw) keeps each segment's tilt and psi (the filament's direction) and its shift across
# the axis, and searches rot and the shift along the axis within the priors in iterations 1 - 2 (rot over 360 / n at
# the segment's own tilt and psi, and the prior grid). Such poses put rot and the axial shift in register with the
# start map's grooves, not with its subunits, and a local search from there settles on whichever lattice the first
# reconstruction shows. TMV tutorial (EMPIAR-13339, 75 micrographs, 8,940 segments; C1 map 7.8 A without subunit
# detail, 22 % of its poses outside the priors, so START_OUTSIDE_MAX kept them): from the poses as they were, the
# first iteration's halves held 21.604 deg (50 subunits in 3 turns instead of 49), refined to 1.374 A / 21.604 deg,
# 2.43 A reported, FSC 0.5 against EMD-55006 at 27 A in the helical mask; with the screw held at the stated values
# 8.9 A; with this search (first iteration at 30 A) 1.3993 A / 22.036 deg, 3.45 A (Nyquist at 1.71 A/px), FSC 0.5
# against EMD-55006 3.4 A in the helical mask, 209 s vs 165 s; the same search from the reference's 8 A 15.8 - 17.9 A.
# Poses of a helical refinement (its summary "helical", or helical_rise_a > 0), passed on unchanged by the jobs in
# HELICAL_POSE_PASSERS, and imported poses keep their poses as before. Passers = job types whose particle table holds
# its input's poses as they were, whatever screw the job itself imposed on its maps: selections (Select, ParticleSets,
# RebalanceViews, Sieve), reconstructions and classifications at fixed poses (Reconstruct, Class3D, Modes3D, ModeMaps),
# per-particle CTF / motion fits that keep the poses (CtfRefine, Polish), symmetry copies by operators of
# the helix's own rotations about its axis (SymExpand, Subtract's sym_expand: other groups move the axis or the
# register, and a D group's refined 2-fold need not lie at the box centre, where the copies are made) and a
# Subtract that does not re-centre (a re-centring one moves the poses into its region's frame, off the helical axis; a
# revert undoes that). Not passers: LocalRefine / MultiBody / HeteroRefine without a screw (they align again, against
# maps without the screw), VolumeTools move_poses (the poses follow a map's move).
HELICAL_POSE_PASSERS = ("Select", "Reconstruct", "Sieve", "RebalanceViews", "ParticleSets", "CtfRefine", "Polish",
                        "Class3D", "Modes3D", "ModeMaps", "SymExpand", "Subtract")
HELICAL_POSE_KEYS = ("poses", "source", "refine")       # the params naming the job a passer took its poses from
HELICAL_POSE_KEY = {"ModeMaps": ("modes3d",)}           # (its `poses` is a copy of the Modes3D job's at make time)


def _rise_given(j: Job) -> bool:
    """Whether a job's settings give a helical rise (HeteroRefine: one per class, blanks allowed)."""
    v = j.params.get("helical_rise_a")
    return any(float(x) > 0 for x in (v if isinstance(v, (list, tuple)) else [v]) if x is not None and str(x).strip())


def _helix_record(project: Project, j: Job) -> tuple[list, list]:
    """(twists (deg), orders of the rotation about the axis) of a helical refinement: the refined ones of its summary,
    else the given ones; one per class for a HeteroRefine. [] where they cannot be read."""
    h = (project.summary_of(j) or {}).get("helical")
    h = h if isinstance(h, dict) else {}
    many = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]      # noqa: E731
    tw = h.get("twist_deg") if h.get("twist_deg") is not None else j.params.get("helical_twist_deg")
    try:
        return ([float(x) for x in many(tw)],
                [int(str(x or "C1").strip()[1:] or 1) for x in many(h.get("sym") or j.params.get("helical_sym"))])
    except (TypeError, ValueError):
        return [], []


def _helical_parent(j: Job):
    """The reference of the job a pose passer took its poses from, or None."""
    return next((j.params.get(k) for k in HELICAL_POSE_KEY.get(j.type, HELICAL_POSE_KEYS)
                 if j.params.get(k) not in (None, "", 0)), None)


def helical_origin(project: Project, qj: Job | None) -> Job | None:
    """The job in which the poses of job qj were found, when qj still holds them in that job's frame: a helical
    refinement (summary "helical" or helical_rise_a > 0) or an ImportParticles, followed back through the jobs that pass
    poses on unchanged (HELICAL_POSE_PASSERS); None for any other job's poses."""
    from .frames import frame_of
    seen, j, groups, moved_back, turned_back = set(), qj, [], False, False
    while j is not None and j.id not in seen and j.type in HELICAL_POSE_PASSERS:
        seen.add(j.id)
        p = j.params or {}
        if j.type == "Subtract" and p.get("revert"):            # the original boxes again, and (copies best) one row
            moved_back = True                                   # per particle, turned back by its copy's operator
            turned_back = turned_back or p.get("copies", "best") == "best"
        elif j.type == "Subtract" and p.get("recentre", True) and not moved_back:
            return None
        if not turned_back and not p.get("revert"):
            groups.append(str((p.get("sym") if j.type == "SymExpand" else p.get("sym_expand")) or "C1").upper())
        nxt = _helical_parent(j)
        try:
            j = project.job(nxt) if nxt is not None else None
        except KeyError:
            j = None
    if j is None or j.id in seen:
        return None
    groups = [g for g in groups if g != "C1"]
    from .jobrules import pose_round
    if pose_round(j):
        try:                            # a continuous refinement's round kept as a job (livebranch): its poses are
            j = project.job(int(str(j.params["live_pose_round"]).split(":")[0]))   # that refinement's, not imported
        except (KeyError, ValueError, LookupError):                               # ones - helical only when it was
            return None
    if j.type == "ImportParticles":
        return None if groups else j
    if not _rise_given(j) and "helical" not in (project.summary_of(j) or {}):
        return None
    if groups:
        orders = _helix_record(project, j)[1]
        if not orders or not all(g[0] == "C" and g[1:].isdigit() and n % int(g[1:]) == 0 for g in groups for n in orders):
            return None
    at = lambda i: np.asarray((frame_of(project, i) or {}).get("centre_a", (0.0, 0.0, 0.0)), np.float64)   # noqa: E731
    return j if np.abs(at(qj.id) - at(j.id)).max() < 1e-3 else None                 # (a region's frame: off the axis)


def helical_poses(project: Project, qj: Job | None) -> bool | None:
    """Whether the poses of job qj were refined with a screw (START_SEARCH) or imported (another program's, kept):
    helical_origin; False for any other job's poses; None without poses."""
    return None if qj is None else helical_origin(project, qj) is not None


SAME_FRAME_TYPES = ("Class3D", "Select", "Sieve", "RebalanceViews", "CtfRefine", "Polish")


def in_helical_frame(project: Project, qj: Job | None, rj: Job | None, twist_deg: float) -> bool:
    """Whether a start map without an imposed screw is known to be in the helical frame of twist_deg's hand, so that it
    is not aligned on its own (noisy) helical symmetry: the map and the poses are those of one Class3D made without a
    screw, on whole images without symmetry copies, at the poses of one helical Refine3D (through SAME_FRAME_TYPES
    only), and that refinement's twist is nearer twist_deg than its mirror image (modulo its rotation about the axis).
    Every other start is checked on its map (helical.align_axis)."""
    if qj is None or rj is None or qj.id != rj.id or qj.type != "Class3D" or _rise_given(qj):
        return False
    from .jobs import _image_source
    o = helical_origin(project, qj)
    if o is None or o.type != "Refine3D":
        return False
    j = qj
    while j.id != o.id:                     # (helical_origin walked the same way)
        if j.type not in SAME_FRAME_TYPES or str(j.params.get("sym_expand") or "C1").upper() != "C1":
            return False
        if j.type == "Class3D" and j.params.get("particles") not in (None, "", 0) \
                and getattr(_image_source(project, project.job(j.params["particles"])), "type", "") in ("Subtract", ""):
            return False                    # (a region's images: its maps need not show the helix)
        j = project.job(_helical_parent(j))
    tw, orders = _helix_record(project, o)
    if len(tw) != 1 or len(orders) != 1:
        return False
    per = 360.0 / orders[0]
    off = lambda d: abs((d + per / 2) % per - per / 2)      # noqa: E731
    return off(tw[0] - twist_deg) < max(off(tw[0] + twist_deg), 1e-3)


# helical_start_seeds 0 from a cylinder: 3 random starts. Synthetic filament (tests/test_helical_refine polar_segments):
# a single cylinder start is wrong for 5 of 24 seeds, so 3 leave ~1 % (0.21^3) when the wrong ones fit clearly worse -
# they did, 0.637 - 0.681 against 0.729 - 0.734
HELICAL_CYLINDER_SEEDS = 3
SEED_CLOSE = 0.01           # two starts' mean fits within this fraction of each other: the data do not prefer either ...
SEED_AGREE_FSC = 0.8        # ... and their maps (aligned) below this mean FSC to the joined resolution: a warning.
#                             Synthetic: right starts 0.92 - 1.00 to each other, wrong ones 0.17 - 0.21 to right ones and
#                             0.59 - 0.85 among themselves (3 wrong starts: the best two at 0.59 / 0.61 - warned)


# Candidate symmetries of one helical refinement (Refine3D helical_candidates). Each trial is a whole refinement
# (the run's own iterations and box) of at most HELICAL_TRIAL_SEGMENTS segments, whole filaments: lattices of one
# pitch differ only at high resolution (TMV 50 / 3 vs 49 / 3: 0.6 A of arc per subunit at the outer radius), so a
# trial at 8 A cannot tell them apart - cFAR 0.84 for the wrong 50 / 3 lattice there, 0.18 at 3.65 A
HELICAL_TRIAL_SEGMENTS = 5000
FIT_CLOSE = 0.02            # candidates' mean fits within this fraction of the best: the trials do not decide (the
#                             first given goes on, a warning). TMV: the true lattice 10 % above the others;
#                             synthetic 5 %; MAVS 0.1 % among three
HELICAL_CFAR_WARN = 0.4     # a finished helical refinement's cFAR about the axis (diagnostics.cfar_about_axis)
#                             below this: "the screw may be wrong" - wrong lattices 0.00 - 0.27, right refined maps
#                             0.57 - 0.98 (wrong_screw_warning); the plain cFAR of right maps reads 0.33 - 0.49


def helical_candidates_of(text, first: dict | None = None) -> list[dict]:
    """Refine3D helical_candidates ("rise / twist [/ sym]; ...", also newlines or commas between candidates) as
    [dict(rise_a, twist_deg, sym)], duplicates (rise within 0.1 %, |twist| within 0.02 deg, same group) left out;
    first: the job's own helical_rise_a / twist / sym, put first when it is not among them."""
    out = []
    for part in re.split(r"[;\n]+", str(text or "")):
        f = [x for x in re.split(r"[/\s,]+", part.strip()) if x]
        if not f:
            continue
        if len(f) < 2:
            raise ValueError(f"helical_candidates: {part.strip()!r} is not 'rise / twist [/ sym]'")
        try:
            r, t = float(f[0]), float(f[1])
        except ValueError:
            raise ValueError(f"helical_candidates: {part.strip()!r} is not 'rise / twist [/ sym]'") from None
        if not (r > 0 and math.isfinite(r) and math.isfinite(t)):
            raise ValueError(f"helical_candidates: rise {f[0]} / twist {f[1]} cannot be a helical symmetry")
        out.append(dict(rise_a=r, twist_deg=t, sym=str(f[2]).upper() if len(f) > 2 else (first or {}).get("sym", "C1")))
    if first and first.get("rise_a", 0) > 0:
        out.insert(0, dict(rise_a=float(first["rise_a"]), twist_deg=float(first["twist_deg"]),
                           sym=str(first.get("sym", "C1")).upper()))
    keep = []
    for c in out:
        if not any(abs(c["rise_a"] - k["rise_a"]) <= 1e-3 * k["rise_a"] and
                   abs(abs(c["twist_deg"]) - abs(k["twist_deg"])) <= 0.02 and c["sym"] == k["sym"] for k in keep):
            keep.append(c)
    return keep


def choose_candidate(rows: list[dict]) -> tuple[int, list[str]]:
    """Which trial goes on: the one whose segments fit their projections best (the mean normalised fit of each
    segment's best pose, the score the random starts are chosen by) - the symmetry under which the images are most
    probable. It does not follow the half-map resolution, which a wrong screw of the same pitch keeps: TMV, 5,000
    segments at 3.7 A, the true 49 / 3 lattice 0.309 against 0.281 (50 / 3) and 0.281; a synthetic helix 0.755
    against 0.719. Fits within FIT_CLOSE of the best do not decide (MAVS, 5,000 segments at 6.3 - 6.9 A: 0.1861 /
    0.1862 / 0.1863 for the true lattice and two others): the first of them in the order given goes on - the
    layer-line index's order stands unless a trial clearly says otherwise - with a warning. The half maps' cFAR is
    recorded, not used: on TMV's trials it read 0.94 for the true lattice and 0.91 / 0.83 for the wrong ones (0.18 for
    a wrong one only with all 13,186 segments). Returns (index, warnings)."""
    alive = [i for i, r in enumerate(rows) if not r.get("failed") and r.get("fit") is not None]
    if not alive:
        raise ValueError("helical_candidates: every candidate's trial failed")
    best = max(rows[i]["fit"] for i in alive)
    near = [i for i in alive if best - rows[i]["fit"] <= FIT_CLOSE * abs(best)]
    if len(near) == 1:
        return near[0], []
    a_, b_ = rows[near[0]], rows[near[1]]
    return near[0], [f"helical candidates: the trials do not decide - the segments fit {len(near)} of them alike (mean "
                     f"fit {a_['fit']:.4f} for {a_['rise_a']:.4f} A / {a_['twist_deg']:.3f} deg, {b_['fit']:.4f} for "
                     f"{b_['rise_a']:.4f} A / {b_['twist_deg']:.3f} deg; within {100 * FIT_CLOSE:g} %): the first in the "
                     "order given went on. Refine the others to the end too and compare the maps with a known "
                     "structure"]


def trial_rows(img, parts, limit: int, seed: int = 0) -> np.ndarray:
    """The rows of a candidate trial: all when there are at most `limit` (or limit 0), else whole filaments drawn at
    random (seeded) until `limit` segments are reached - positions in img, sorted. Without filament columns, random
    rows."""
    n = len(img)
    if not limit or n <= limit:
        return np.arange(n)
    g = np.random.default_rng(seed)
    if "rlnHelicalTubeID" in parts:
        im = np.asarray(img, np.int64)
        key = np.stack([parts["celMovie"].to_numpy(np.int64)[im], parts["rlnHelicalTubeID"].to_numpy(np.int64)[im]], 1)
        fil = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
        order = g.permutation(int(fil.max()) + 1)
        cnt = np.bincount(fil)[order]
        take = order[:int(np.searchsorted(np.cumsum(cnt), limit)) + 1]
        return np.flatnonzero(np.isin(fil, take))
    return np.sort(g.choice(n, limit, replace=False))


def _helical_trials(project: Project, pj: Job, src, img, clf, s: Refine3DSettings, half, cands: list[dict],
                    log=print) -> tuple[int, list[dict], list[str]]:
    """Each candidate symmetry refined in a trial from its own lattice (or cylinder) start: the segments loaded once,
    at most HELICAL_TRIAL_SEGMENTS of them (trial_rows), the run's own box and iterations with the plain engine (no
    density-modified references, local regularisation, several poses per particle or soft insertion). Per trial: the
    refined rise / twist, the half maps' directional FSC in the helical FSC mask (cFAR, sphericity), the mean segment
    fit, the resolution. Returns (the chosen one's index - choose_candidate -, the table, warnings)."""
    from . import abinitio as ab
    from . import diagnostics as dg
    from . import helical as hx
    from . import refinecore as rc
    b, box_a = clf.bmax, clf.box_a
    apix = box_a / b
    rows_ = trial_rows(img, src.parts, HELICAL_TRIAL_SEGMENTS, int(s.helical_start_seed))
    img_t = np.asarray(img, np.int64)[rows_]
    half_t = None if half is None else torch.as_tensor(np.asarray(half)[rows_])
    n = len(img_t)
    idx = torch.as_tensor(img_t)
    off = dict(local_reg=False, ref_denmod=False, marginalize=0, soft=False, soft_final=False, rebalance=0.0,
               anti_trap=0.0, helical_start_seeds=1, helical_candidates="", helical_rise_min_a=0.0,
               helical_rise_max_a=0.0, helical_twist_min_deg=0.0, helical_twist_max_deg=0.0, helical_search=True,
               ewald="off", particle_weights=False)
    off = {k: v for k, v in off.items() if hasattr(s, k)}
    log(f"[helical] {len(cands)} candidate symmetries, each refined in a trial of {n:,} of the {len(img):,} segments "
        f"({s.n_iter} iterations): " + "; ".join(f"{c['rise_a']:.4f} A / {c['twist_deg']:.3f} deg {c['sym']}"
                                                 for c in cands))
    rows = []
    for k, c in enumerate(cands):
        t0 = time.perf_counter()
        row = dict(rise_a=round(c["rise_a"], 4), twist_deg=round(c["twist_deg"], 4), sym=c["sym"])
        tag = f"[helical] candidate {k + 1}"
        quiet = lambda m: None
        try:
            sc = dataclasses.replace(s, helical_rise_a=c["rise_a"], helical_twist_deg=c["twist_deg"],
                                     helical_sym=c["sym"], **off)
            hel, info, A, t, vol, _h, g_at = _helical_start(project, pj, src, img_t, clf, sc,
                                                            torch.eye(3).repeat(n, 1, 1), torch.zeros(n, 2), None, None,
                                                            False, True, quiet)
            res0 = sc.res_start_a or 20.0
            vol, _h, _ = rc.scale_start(clf, idx, A, t, vol, b, res0, "the reference", quiet, None, None, sign=False)
            core = engine_args(sc, src=src, img=img_t, log=quiet, limit_tilt=0.0)
            # (each trial's halves start from one map: its own band, abinitio.leak_dip)
            with maputil.shared_band_scope(clf.box_a, vl.align_limit_a(clf.box_a, res0, b)):
                maps, A, t, z, fscs, res, vols = ab.refine_particles(
                    clf, idx, A, t, [vol.to(clf.dev)], **core, res_start=res0, global_at=tuple(g_at),
                    global_res=sc.global_res_a, box=b, half=half_t, helical=hel, log=quiet)
            eo = rc.engine_out()
            hs = _helical_summary(hel)
            h1, h2 = vols[0][0].real(), vols[0][1].real()
            del vols, maps
            mask = hx.helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage, clf.dev)[1]
            from .fscset import directional_device
            d = None
            try:
                d = dg.directional_fsc_3d(h1, h2, apix, mask, device=directional_device(b, clf.dev))
            except Exception as e_:                 # noqa: BLE001 - no room on the GPU: on the CPU
                if not ab._is_oom(e_):
                    raise
            if d is None:                           # (out of the except block: the failed attempt's tensors freed)
                gpu.release_after_oom()
                d = dg.directional_fsc_3d(h1.cpu(), h2.cpu(), apix, mask.cpu(), device="cpu")
            t0_ = min(d["res_a"])
            measured = d.get("status", "measured") == "measured"
            row.update(refined_rise_a=round(hs["rise_a"], 4), refined_twist_deg=round(hs["twist_deg"], 4),
                       cfar=round(float(d["cfar"]), 3) if measured and d.get("cfar") is not None else None,
                       sphericity=round(float(d["sphericity"][t0_]), 3) if measured else None,
                       fit=round(float(np.mean(eo.score[eo.used])), 4) if eo.used.any() else None,
                       resolution_a=round(float(ab.refine_particles.last_res_reported[0]), 2),
                       at_bound=bool(getattr(hel, "at_bound", None)))
            del h1, h2, mask, vol, d
        except Exception as e:                      # noqa: BLE001 - one candidate's trial, not the job
            if ab._is_oom(e):
                raise
            row.update(failed=f"{type(e).__name__}: {e}")
        release_cache()
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        log(tag + f": {row['rise_a']:.4f} A / {row['twist_deg']:.3f} deg {row['sym']}"
            + (f" failed ({row['failed']})" if row.get("failed") else
               f" -> {row['refined_rise_a']:.4f} / {row['refined_twist_deg']:.3f}, cFAR "
               + ("not measured" if row['cfar'] is None else f"{row['cfar']:.2f}")
               + f", mean fit {row['fit']}, {row['resolution_a']:.2f} A"
               + (", at the search's bound" if row["at_bound"] else "")) + f" ({row['seconds']:.0f} s)")
    k, warns = choose_candidate(rows)
    for i, r in enumerate(rows):
        r["chosen"] = i == k
    log(f"[helical] candidate {k + 1} goes on ({rows[k]['rise_a']:.4f} A / {rows[k]['twist_deg']:.3f} deg): "
        + ("its segments fit clearly best" if not warns else "the first given among fits that are alike"))
    for w_ in warns:
        log(f"[helical] warning: {w_}")
    return k, rows, warns


def _seed_report(trials, seeds, hel, b: int, apix: float, dev, log=print) -> tuple[dict, list[str]]:
    """The random starts of a cylinder / lattice start (refine_particles.last_seed_trials): per start its seed, mean fit
    and, for the others, its map (the last joined iteration) put in the chosen one's frame (helical.screw_align: a turn
    about the axis, a slide along it within one rise and the polarity are arbitrary from a random start) - cc and the mean FSC in the helical mask up to
    the joined resolution. Warns when the two best fits are within SEED_CLOSE and their maps disagree."""
    from .helical import helical_masks, screw_align
    lock_res = float(hel.lock_res_a)
    best = next(i for i, d in enumerate(trials) if d["chosen"])
    ref = trials[best]["map"].to(dev)
    _, mk = helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage, dev)
    k_top = max(3, int(b * apix / lock_res))
    rows = []
    for i, d in enumerate(trials):
        row = dict(seed=int(seeds[i]), fit=round(float(d["fit"]), 4), chosen=bool(d["chosen"]))
        if not d["chosen"] and d.get("map") is not None:
            try:
                al = screw_align(d["map"].to(dev), ref, apix, lock_res, mask=mk, rise_a=float(hel.rise_a))
                f = np.asarray(al["fsc"], np.float64)
                row.update(cc=round(float(al["cc"]), 3), fsc=round(float(np.nanmean(f[2:k_top + 1])), 3))
            except Exception as e_:                 # noqa: BLE001 - the start is reported without its comparison
                log(f"[helical] start {seeds[i]}: map not compared ({e_!r})")
        rows.append(row)
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["fit"])
    warns = []
    if len(order) > 1:
        a, c = rows[order[0]], rows[order[1]]
        close = (a["fit"] - c["fit"]) <= SEED_CLOSE * abs(a["fit"])
        if close and c.get("fsc") is not None and c["fsc"] < SEED_AGREE_FSC:
            warns.append(f"two random starts fit the segments almost equally well (mean fit {a['fit']:.4f} and "
                         f"{c['fit']:.4f}, seeds {a['seed']} and {c['seed']}) but gave different maps (FSC "
                         f"{c['fsc']:.2f} to {lock_res:g} A after alignment): these data do not decide the lattice. "
                         "Check the map against a known structure or model, or run more starts (helical_start_seeds)")
    agree = [r for r in rows if not r["chosen"] and r.get("fsc") is not None and r["fsc"] >= SEED_AGREE_FSC]
    out = dict(n=len(rows), chosen_seed=rows[best]["seed"], starts=rows, agree=len(agree),
               trial_seconds=float(trials[-1].get("seconds", 0.0)), lock_res_a=lock_res)
    log("[helical] starts: " + "; ".join(f"seed {r['seed']} fit {r['fit']:.4f}" + (" (chosen)" if r["chosen"] else
        f", FSC {r['fsc']:.2f} to the chosen" if r.get("fsc") is not None else "") for r in rows))
    for w_ in warns:
        log(f"[helical] warning: {w_}")
    return out, warns


def search_warnings(hel) -> list[str]:
    """Warnings about a helical refinement's rise / twist search as it ended: on a bound of the run (the optimum may lie
    beyond it), or on a map that did not resolve the lattice's nearest subunits (its values follow a ridge)."""
    if not hel.search:
        return []
    out = []
    (r0, r1), (t0, t1) = hel.bounds()
    at = list(getattr(hel, "at_bound", None) or [])
    if at:
        out.append(f"the rise / twist search ended on its bound ({', '.join(at)}; rise {r0:.3f} - {r1:.3f} A, twist "
                   f"{t0:.2f} - {t1:.2f} deg): the best symmetry may lie beyond it - widen helical_rise_min_a / "
                   "helical_rise_max_a / helical_twist_min_deg / helical_twist_max_deg or start nearer, and compare "
                   "the maps")
    un = getattr(hel, "unresolved", None)
    if un:
        out.append(f"the last rise / twist search ran on a {un[0]:.1f} A map, which does not resolve the helical "
                   f"lattice's nearest subunits ({un[1]:.1f} A apart): rise and twist are not determined there")
    return out


def wrong_screw_warning(df: dict | None, hel_info: dict | None = None) -> list[str]:
    """[a warning] when a helical refinement's half maps agree unevenly over directions in a way the segments' views do
    not explain: the cFAR about the axis (diagnostics.cfar_about_axis: each cone against the cones at its angle to the
    axis or farther from it) below HELICAL_CFAR_WARN, the directional FSC measured and its cones' spread beyond the
    isotropic null's (diagnostics.ANISO_NOISE_RATIO). Segments are side views: a Fourier direction at angle theta to
    the axis is sampled in proportion to 1 / sin(theta), so a right map's FSC area falls from the axis to the equator
    and its plain cFAR (min / max over all cones; the plain rule, threshold 0.5) can be low: TMV
    13,125 segments at 2.18 - 2.42 A (FSC 0.5 to 6SAE 2.19 A) 0.36 - 0.49 in 13 refinements, MAVS 6,060 segments at
    4.38 A 0.33 - all warned. Measured (every helical Refine3D of the TMV / MAVS / type IVb pilus
    reruns and the panel's MAVS), cFAR about the axis: wrong lattices 0.00 - 0.27 (pilus 92 deg lattice 0.09 - 0.27,
    plain 0.07 - 0.26: cones at one angle to the axis disagree; TMV 50 / 3 0.18, plain 0.18: the cones along the axis
    worst; two wrong coarse screws 0.00); right lattices that refined 0.57 (MAVS, 6,060 segments) - 0.98 (TMV
    2.06 - 2.42 A 0.84 - 0.92, MAVS 91,725 segments 0.81 - 0.95, pilus 0.94 - 0.98, TMV null controls at 7 A 0.70 -
    0.89); refinements of right lattices on noise data or without the lock (8 - 30 A) 0.00 - 0.78, most warned by
    both rules. Warned by the plain rule only: a pilus lattice about 1 deg from the right one (plain 0.47, warned under the plain
    rule; about the axis 0.59). Warned by neither: another within 1 - 2 deg (plain 0.57, about the axis 0.68) and
    wrong lattices at 6 - 7 A (0.60 - 0.89). Not re-measured: an earlier pilus 86 deg lattice (plain 0.35;
    about the axis at least that, so possibly above 0.4 and no longer warned)."""
    from .diagnostics import ANISO_NOISE_RATIO
    if not df or df.get("status", "measured") != "measured" or df.get("cfar_axis") is None:
        return []
    ca = float(df["cfar_axis"])
    if not np.isfinite(ca) or ca >= HELICAL_CFAR_WARN:
        return []
    nn = df.get("noise_null")
    if nn is not None:                  # (a ratio that is missing or not finite: no evidence beyond noise, no warning)
        r = nn.get("ratio")
        if r is None or not np.isfinite(float(r)) or float(r) < ANISO_NOISE_RATIO:
            return []
    tried = len(((hel_info or {}).get("candidates") or {}).get("table") or [])
    return [f"the helical symmetry may be wrong: the half maps agree less along some directions than the segments' "
            f"side views explain (cFAR about the axis {ca:.2f}, below {HELICAL_CFAR_WARN:g}), as a wrong rise and twist "
            "of the same pitch do at a good resolution - "
            + ("the other candidates' trials read no better, so compare" if tried > 1 else
               "refine the layer-line index's other lattices (helical_candidates) and compare")
            + " the maps with a known structure"]


def _helical_summary(hel) -> dict:
    """The refined (or given) symmetry: the mean of the halves', each half's, and the per-iteration history."""
    from .helical import mean_symmetry
    (r1, w1), (r2, w2) = hel.halves_sym
    r, w = mean_symmetry(hel.halves_sym)
    return dict(rise_a=round(r, 5), twist_deg=round(w, 5),
                halves=[dict(rise_a=round(r1, 5), twist_deg=round(w1, 5)), dict(rise_a=round(r2, 5), twist_deg=round(w2, 5))],
                pitch_a=round(r * 360.0 / abs(w), 1) if w else None, history=hel.history)
_IMPORTED = ("ImportParticles",)        # 3D poses imported from RELION / cryoSPARC (poses only: no map)
