# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ab initio 3D from the particles alone: minibatch projection matching from a random start, no 2D classes.

A random map (blobs, low-passed) -> rounds of: a random batch of particles searched over all orientations and a
grid of shifts (the images are not centred: no 2D run has aligned them), each particle inserted at its best
orientations weighted by their posterior probabilities (soft poses), the batch reconstructed, and the running map moved
part of the way towards the batch's reconstruction by exponential averaging: V = (1 - eta) V + eta V_batch, eta 0.5
throughout by default (RandomStart.eta; a positive eta_end lowers it geometrically) - the averaging step of online
(stepwise) EM (Cappé and Moulines 2009), applied here to reconstructed maps rather than to sufficient statistics; the
resolution goes from res_start to res_end. InitialModel band high instead solves each round's map from decayed Fourier
sums of the batches' accumulators (RandomStart.sums). Ab initio reconstruction from random batches and a random start
was described by Punjani et al. 2017 (Kimanius et al. 2021: a gradient-driven variant); this code is written from the
papers only. Then every particle is placed in the final map and abinitio.run goes on as after its own
projection-matching stage: local refinement with gold-standard halves, outputs, figures. This module only reads loaded particles; `InitialModel` with start="particles" runs it
(jobs.run_initial_model).

    summary = run_particles(clf, outdir, AbinitioParams(sym="C1"), RandomStart(), log=print)
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING
import math
import os
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from . import abinitio as ab
from . import gpu
from .clock import since
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor, rot_grid, upsample2

if TYPE_CHECKING:
    from .engine import Classifier2D
    from .abinitio import Volume


@dataclass
class RandomStart:
    rounds: int = 40                # projection-matching rounds
    batch_start: int = 300          # particles per round, first round ...
    batch_end: int = 1000           # ... growing to this in the last (a small batch is the noise that leaves a wrong basin)
    res_start: float = 0.0          # resolution (A) of the first round (0: the particle diameter / 8, 25 to 40 A) ...
    res_end: float = 15.0           # ... and of the last, or 2.4 pixels if that is coarser
    freq_linear: bool = False       # the rounds' resolutions in equal steps of spatial frequency (1 / res, as
                                    # cryoSPARC's Fourier radius step) instead of geometric in A (InitialModel band
                                    # "high"; geometric steps spend most rounds at the coarse end)
    eta: float = 0.5                # how far the map moves towards each batch's reconstruction
    eta_end: float = 0.0            # > 0: eta falls (geometrically) to this in the last round - a longer memory at the
                                    # end: the running map averages about (2 - eta) / eta batch maps, 3 at 0.5, 19 at
                                    # 0.1 (0: eta throughout, as before). Not yet measured
    topk: int = 8                   # soft poses: each particle at its best k orientations, posterior-weighted
    shift_a: float = 0.0            # how far from the box centre shifts are searched (A; 0: a tenth of the diameter)
    shift_step: float = 0.0         # step of that shift grid as a share of the round's resolution (0: res / 3, but at
                                    # least 2 pixels of the start's box, as before). Synthetic 41 kDa PKA, SNR 0.04 with a
                                    # low-band background (scripts/abinitio_small_eval.py s08), 5 -> 3.5 A, 3 seeds: 0.2
                                    # from the true map FSC 0.143 with it 6.0-6.2 vs 6.8 A at 8 x the time (115-120 vs
                                    # 13-15 s); random starts wrong either way (10-16 A). With the sums and `coarse`
                                    # (band high's), 1 / 3 from the first round: s08 from the true map 4.0-4.1 / 3.4 A
                                    # (FSC 0.5 / 0.143 with it) vs 4.6-5.3 / 3.5-3.9 A, but random starts on s01 (white
                                    # noise, SNR 0.01, 5 seeds) 4.3-8.9 A vs 3.5-7.5 A (0.143; poses within 10 deg of the
                                    # truth 7-56 % vs 7-86 %): a fine search before the map has its fold locks the first
                                    # maps' noise in. Not used: the shift step follows the band in `coarse`'s rounds
    sums: float = 0.0               # > 0: the running map solved each round from decayed Fourier sums of every batch
                                    # (numerators and weights x this per round, then the batch's added) instead of the
                                    # running average of batch maps ((1 - eta) V + eta batch map, which holds ~3
                                    # batches): a memory of ~1 / (1 - sums) batches, each voxel weighted by the
                                    # particles in it. Synthetic PKA (abinitio_small_eval.py), 5 -> 3.5 A, 3 seeds, 0.9
                                    # vs 0: from the true map, s08 (SNR 0.04 + low-band background) cc with it 0.77 x 3
                                    # vs 0.63-0.69, FSC 0.5 / 0.143 6.0 / 4.6-4.8 vs 10.2-11.0 / 6.8 A; s06 (SNR 0.01 +
                                    # background) 6.8-7.1 / 6.2 vs 11-29 / 7.9-17.9 A (cc 0.49-0.62 vs 0.35-0.48);
                                    # random starts on s01 (white noise) right 3 / 3 either way (FSC 0.143 4.1-5.1 vs
                                    # 4.0-4.2 A), on s08 wrong either way (14-18 A); the same time. 0.9 in InitialModel
                                    # band high (HIGH_SUMS), 0 = as before
    max_hyp: float = 5e4            # orientations per particle at most, per round (the step gets coarser)
    coarse: float = 0.0             # > 0: coarse-to-fine poses in the rounds from coarse_from on and in the placement
                                    # (_search_c2f): the whole grid (max_hyp / place_hyp orientations, shifts of
                                    # screen_shift x its band, no pixel floor) at the band to this x the round's
                                    # resolution, the best screen_keep distinct poses kept (basins: more than 1.5 grid
                                    # steps apart), then levels on the full band - each kept pose's 26 neighbouring
                                    # rotations at half the step x 3 x 3 shifts at half the shift step, each moved to its
                                    # best - until the step is at or below final_step; the best topk basins are the soft
                                    # poses. 0: one search over the grid at the round's band, as before. Poses found in
                                    # the TRUE map (synthetic PKA, 1,000 particles, shifts about the box centre as in
                                    # projection matching): s08 (SNR 0.04 + low-band background) at 5 A, the grid (6.7 deg, 3.1 A
                                    # shifts) 18 % within 10 deg of the truth, 1.0 / 8 / 1.7 51 % (median of those 2.0
                                    # vs 3.6 deg), 0.5 s per 1,000; 1.5 (the screen's band coarser than the round's, as
                                    # in refinement's beam search) 21 %: that band holds the background; s01 at 3.5 A
                                    # 76 vs 92 %, 4.9 vs 2.9 deg - the likelihood's own optimum (the true pose never scores
                                    # above the pose found): no search gets closer on these images. Band high: 1.0 / 8 /
                                    # 1.7 / screen_shift 0.5 from 0.8 of the rounds (HIGH_C2F)
    screen_keep: int = 32           # ... poses kept from the screen (and through the levels; topk at the end)
    screen_shift: float = 1 / 3     # ... the screen's shift step as a share of its resolution (halved per level). 0.5:
                                    # the same placements and projection-matching maps as 1 / 3 at 0.6 x the time (s01 / s08 placements
                                    # within 10 deg 82.1 / 29.4 % vs 82.3 / 30.5 %; s08 from the true map 3.5-3.9 A
                                    # either way, 34 vs 53 s); in the true map at 5 A (s08's case above) 51 -> 40 %
    final_step: float = 1.0         # ... the levels' last angular step (deg): 1.7 = two levels from a 6.7 deg grid; 0.9
                                    # (three) placed the same (s01 82.3 %, s08 30.3 vs 30.5 % within 10 deg)
    coarse_from: float = 0.0        # ... the start's rounds from this share on (before it: the one grid search; the
                                    # placement always). From the first round (0) random starts on s01 went wrong (cc
                                    # 0.65-0.68 at 20 A, 3-9 % of poses within 10 deg; the halves' FSC 4.3 A - the noise
                                    # fitted); from 0.5 (projection matching only, 5 seeds) the same seeds right as without (3 / 5; FSC
                                    # 0.143 3.5 / 3.9 / 4.2 vs 3.9 / 4.1 / 4.1 A), on s08 from the true map 3.5-3.9 vs
                                    # 4.5 A; the whole route: HIGH_C2F
    drop: float = 0.0               # share of each batch left out of its reconstruction: the particles with the worst
                                    # normalised fit to the map (junk)
    split_a: float = 0.0            # > 0: gold-standard halves from the start: two running maps from the one random
                                    # start, each half set's particles (index parity, or run_particles' half_of)
                                    # searched against and put into its own map (its own decayed sums), and after every
                                    # round the band coarser than this (A) set to the halves' mean - the only data they
                                    # share. The projection matching returns the mean map with .halves (both maps) and .halves_record;
                                    # run_particles places each half's particles in its own map and the refinement goes
                                    # on from the two maps in the same split. 0: one map, as before (measured: HIGH_GOLD)
    extra_rounds: int = 0           # after the schedule up to this many more rounds at the last resolution; with
                                    # split_a only while the halves' FSC 0.143 resolution still improves (stop rule) ...
    patience: int = 10              # ... by STOP_GAIN within this many rounds
    max_shifts: int = 0             # > 0: every shift grid of the projection matching, the placement and the held-out fit
                                    # holds about this many offsets at most (its step made coarser; the coarse-to-fine
                                    # levels refine the shift about the poses kept). 0: the grid's own step (measured: see
                                    # InitialModelSettings.sgd_shift_a)
    local_shift_a: float = 0.0      # > 0 with a fold stage (band high): every particle's shift found once in the fold
                                    # stage's map (CENTRE_RES, the whole shift range), then each round searches shifts
                                    # only this far (A) about the particle's last shift (the grid of the round's step),
                                    # and a round's best shift becomes the particle's. 0: the whole range every round
    stop_sums: bool = False         # with sums and extra_rounds: the extra rounds stop when the half sets' maps (decayed
                                    # sums, as logged) no longer improve their FSC 0.143 by STOP_GAIN within `patience`
                                    # rounds - split_a's stop rule on the one map's half sums. Off: every extra round
    n_starts: int = 1               # > 1: that many random starts, combined as `choose` says
    start_agree: float = 0.0        # > 0 with n_starts > 2 and choose "agreement" in a C1 job: after two starts, if their maps agree
                                    # (cc at AGREE_RES_A, both hands, aligned) at least this much the remaining starts are not run
                                    # and the mean of the two is the result; below it every start runs. A third start is the
                                    # only way to leave out a start that found another fold: with it off, two agreeing starts
                                    # are taken as right, so a pair that agrees on the same wrong fold goes through. 0: all
    choose: str = "agreement"       # n_starts > 1 in a C1 job: "agreement" - the starts compared with each other
                                    # (_agreement_choice: the medoid and the starts agreeing with it, averaged), the
                                    # held-out fit recorded only; "fit" - the start the held-out particles fit best (the
                                    # only rule where the job's group is above C1: the direct route's C1 stage, T / O / I,
                                    # the symmetry fallback; and in older jobs). The C1 run of InitialModel's
                                    # c1_then_global route (the default for Cn / Dn) is a C1 job here: run_c1_then_global
                                    # calls run_particles with sym C1, so its starts are combined by agreement (the
                                    # 0dfdfc066 panel measured the route so; fit in that run was not measured).
                                    # EMPIAR-10671, 7 runs of 3 starts with the truth map known: the fit picked the best
                                    # start 0 of 16 times (mean truth cc 0.772), the agreement medoid 0.810, the agreed
                                    # starts' mean 0.818, the best start 0.815. Groups above C1 keep the fit: there wrong
                                    # starts agree with each other (10216, O; 10444, C8: the C1 mean lost to one start).
                                    # "halves" (with split_a): the start whose gold-standard halves agree to the finest
                                    # FSC 0.143 resolution, in any group; without halves the held-out fit
    holdout: int = 2000             # ... that many particles kept out of the projection matching to judge them
    c1_first: bool = True           # a symmetric run: solve in C1, put that map in the frame of the user's group, go on
                                    # with the group imposed
    sym_search: bool = False        # a symmetric run: once the map carries the group (from the fourth round with the
                                    # group imposed; and when every particle is placed) only one asymmetric unit of
                                    # orientations is searched, the step finer by the cube root of the group's order
                                    # at the same number of hypotheses (abinitio.global_search ops=, global_step
                                    # n_ops=): 6.7 deg -> 3.3 deg in C8 at max_hyp 5e4, and the kept poses are distinct
                                    # views, not symmetry copies of one. Off: the whole sphere, as before. Not yet
                                    # measured (sgd_from_random and _place only)
    polish: bool = False            # each round: the batch's kept poses (topk) scored again with their 26 neighbours
                                    # half a step away (tilts and in-plane angle), the best topk of those kept - the
                                    # search grid's step halved for topk x 27 hypotheses per particle instead of 8 x as
                                    # many on the whole sphere (max_hyp 2e5 fixed three of three seeds of a stress case
                                    # at 1.6-3.6 x the time: specification section 16). Off: as before. Synthetic PKA
                                    # s08 (shift_step above), from the true map: cc 0.60-0.65 vs 0.63-0.69, FSC 0.143
                                    # 6.8-7.1 A either way; with shift_step 0.2 FSC 0.5 6.8-7.1 vs 9.5 A
    positive: float = 0.1           # share of the first rounds whose batch map is clamped to >= 0 (0.5 in older
                                    # jobs). The clamp of a noisy batch map adds positive density everywhere in
                                    # the mask sphere: on our C2 membrane set (37k, ~250 A long) a start from the
                                    # right map or its 80 A envelope, projection matching + refinement, refined poses within 10 deg of
                                    # the true ones (the right map itself: 18 %) 0.5: 2.5 / 1.2 % (60 A envelope), 0.25:
                                    # 6.6 / 1.1 %, 0.1: 13.4 / 10.0 %, 0: 15.2 / 15.8 %; random starts wrong in all (0.4-4 %).
                                    # The clamp on the running map instead (0.5): 2.3 / 1.8 %. Some clamp is needed early:
                                    # tests/test_abinitio_particles.py seeds 3/3 right at 0.5 / 0.25 / 0.1, 2/3 at 0.
                                    # beta-gal (4,139, D2) and INX-6 (82,775, C8): the same right map at 0.5, 0.1 and 0
                                    # (3 seeds each). 0 on the EMPIAR panel / guard:
                                    # beta-gal seed 1 a wrong map (share 0.47), CB1 3.93 / 3.89 vs 3.82 / 3.84 A; kept 0.1
    center: bool = True             # each batch's reconstruction rolled to put its centre of mass at the box centre
                                    # before it is averaged in (InitialModel sgd_center "mass", the default). When the
                                    # density's centre of mass is off the particle's centre (synthetic protein in a
                                    # micelle: 4.9 voxels at box 64) every round mixes in a copy shifted by that much and
                                    # a right map drifts: from the true map at 15 A, 240 rounds, cc with it 0.99 -> 0.83;
                                    # without the roll 0.99 throughout
    center_shift: bool = False      # sgd_center "shift": the running map moved to the particles' own centres - the 3D
                                    # offset d that best explains the batch's fitted shifts (t = -(A d)_xy, least squares
                                    # over the best poses; along the axis only for Cn, none for Dn / T / O / I), the map
                                    # rolled by -d once it is >= 1 voxel. Synthetic micelle 3 / 3 right vs 0 / 1, stress
                                    # sets steadier, same time; EMPIAR panel 10345 / 10671 a seed wrong, 10025 (D7, before
                                    # the Dn fallback of centring()) 3.45 vs 2.79 A: off (section 19)
    init_map: str = ""              # diagnostic: start the C1 projection matching from this .mrc (low-passed to the first round's
                                    # resolution) instead of random blobs: does the projection matching keep a right start?
    trace: str = ""                 # diagnostic: a known map (.mrc); its correlation with the projection-matching map (aligned, either
                                    # hand) is logged every 20 rounds
    save_starts: bool = False       # diagnostic: every random start's map written (sgd_start_<k>.mrc; in a symmetric run
                                    # the C1 stage's), beside sgd_start.mrc
    start_map: str = ""             # diagnostic: the random starts replaced by this .mrc (a start saved by save_starts,
                                    # on the start's box): that start carried through the rest of the job on its own, as if
                                    # the rule had chosen it
    fold: "RandomStart | None" = None   # a first stage (InitialModel band high: the standard band's projection matching, FOLD_RES): the
                                    # fold found from the random start at low resolution, and the projection matching of these fields
                                    # going on from that map (low-passed to res_start) instead of from random blobs;
                                    # with split_a both stages in gold-standard halves. None: one stage, as before
    place_res: float = 0.0          # resolution (A) every particle is placed at in the start's map (0: the start's last
                                    # resolution, at least 18 A, as before)
    place_hyp: float = 2e4          # ... over this many orientations per particle at most (the step gets coarser)
    sym_fallback: bool = False      # a Cn run whose C1 stage's map does not show the group (n-fold no more than
                                    # SYM_SHOWN_MARGIN above the control rotation): the projection matching again with the group imposed
                                    # from the first round, on a finer schedule (FALLBACK_RES: start and end x 0.6 / 0.7);
                                    # held-out particles choose between that map and the C1 map continued in the group. EMPIAR-10444 (C8 channel, near-top views): the C1 stage's map
                                    # is a featureless shell (C8 0.921-0.937 vs control 0.925-0.934 in 9 runs), every
                                    # default run ends wrong (IM map-model 21-22 A); the group from round 1 at 15 -> 7 A
                                    # 7.7 / 11.4 / 7.8 A. Off: as before
    overridden: bool = False        # (internal) CELERIS_SGD already applied: overrides() leaves it as it is, so a schedule
                                    # derived from it (fallback_schedule) is not overridden again
    view_prior: float = 0.0         # > 0: a distribution of viewing directions learned from the batches' posteriors
                                    # (ViewPrior; EM of the views' weights) enters every search with this weight
                                    # (1: the learned prior as it is); 0: every direction equally likely, as before
    view_prior_from: float = 0.1    # ... from this share of the rounds on (the map needs some structure first)
    # Tried on the EMPIAR panel from cryoSPARC's ab initio map (InitialModel map-model
    # FSC 0.5 on 10444 / 10671, the default EMA 13.5-83.9 / 17.0-24.1 A over 3 seeds) and not kept, so not here: decayed
    # Fourier accumulators solved once per round (spec 6.2; 102.8 / 30.5 A), a preconditioned gradient step (40.8 /
    # 32.3), a residual noise model (23.6 / 33.5), batch regulariser 0.01 or 0.2 instead of 0.05 (100.8, 92.4 / 18.0,
    # 14.1), eta 0.1 (81.9 / 16.6), res_start 20 A (80.4 / 16.7), a 140 A mask (- / 17.0)


def centring(mode: str, sym: str = "C1") -> dict:
    """InitialModelSettings.sgd_center -> RandomStart fields: "mass" (each batch map rolled to its centre of mass, the
    default and the behaviour of every other caller), "shift" (the running map moved to the particles' centres; C1 and
    Cn only - Dn / T / O / I fall back to "mass": their offset is zero by symmetry, so shift would leave the C1 stage's
    map uncentred along the axis, and on EMPIAR-10025 (D7) the D7 frame then found its 2-fold at 0.46 instead of 0.91,
    refined 3.45 vs 2.79 A on both seeds), "none"."""
    m = str(mode).lower()
    if m == "shift" and str(sym).upper()[:1] not in ("C",):
        m = "mass"
    if m in ("mass", "true", "1"):
        return dict(center=True, center_shift=False)
    if m == "shift":
        return dict(center=False, center_shift=True)
    if m in ("none", "false", "0", "off"):
        return dict(center=False, center_shift=False)
    raise ValueError(f"sgd_center {mode!r}: mass, shift or none")


def overrides(rs: RandomStart) -> RandomStart:
    """rs with the fields of CELERIS_SGD (a JSON object, e.g. '{"eta_end": 0.1, "max_hyp": 2e5}') replaced: benchmarks of
    engine values that are not job settings (scripts/abinitio_bench.py --env). Unset: rs itself."""
    import dataclasses
    import json
    text = os.environ.get("CELERIS_SGD")
    if not text or rs.overridden:
        return rs
    vals = json.loads(text)
    unknown = set(vals) - {f.name for f in dataclasses.fields(RandomStart)} | ({"overridden"} & set(vals))
    if unknown:
        raise ValueError(f"CELERIS_SGD: no RandomStart field {sorted(unknown)}")
    return dataclasses.replace(rs, **vals, overridden=True)


def abinit_overrides(prm: ab.AbinitioParams) -> ab.AbinitioParams:
    """prm with the fields of CELERIS_ABINIT (a JSON object of abinitio.AbinitioParams fields, e.g. '{"res_start": 30}'):
    benchmarks of the particle stage after the projection matching (research hook, as CELERIS_SGD). Unset: prm itself."""
    import dataclasses
    import json
    text = os.environ.get("CELERIS_ABINIT")
    if not text:
        return prm
    vals = json.loads(text)
    unknown = set(vals) - {f.name for f in dataclasses.fields(ab.AbinitioParams)}
    if unknown:
        raise ValueError(f"CELERIS_ABINIT: no AbinitioParams field {sorted(unknown)}")
    return dataclasses.replace(prm, **vals)


def schedule(diameter_a: float, apix: float, rs: RandomStart) -> tuple[float, float]:
    """(first, last) projection-matching resolution (A) for this particle and pixel size."""
    end = max(rs.res_end, 2.4 * apix)
    start = rs.res_start or min(40.0, max(25.0, diameter_a / 8))
    return max(start, end), end


def round_res(f: float, res_start: float, res_end: float, rs: RandomStart) -> float:
    """The resolution (A) of the round at fraction f (0 first, 1 last) of the projection matching: geometric in A, or with
    rs.freq_linear in equal steps of 1 / res."""
    if rs.freq_linear:
        return 1.0 / (1.0 / res_start + f * (1.0 / res_end - 1.0 / res_start))
    return res_start * (res_end / res_start) ** f


BANDS = ("standard", "high")
BAND_HIGH_MASK_A = 180.0    # InitialModel band "auto": "high" when the mask diameter is at most this (A; 1.25 x the
                            # particle size of an Extract: about 145 A across the particle). The ab initio panel's sets
                            # where band high found the fold and the standard band did not have masks of 75-179 A
                            # (EMPIAR-10641 / 10335 streptavidin, 10671, 10728, 11673, 10444), and 11675 (179 A) stayed
                            # right; per set: jobs_initial.InitialModelSettings.band
HIGH_RES = (5.0, 3.5)       # InitialModel band "high": the start's first / last resolution (A) - Kim, Li and Clarke 2025
                            # (cryoSPARC's high-resolution ab initio): 5 -> 2.3-3 A for 29-39 kDa particles
HIGH_COARSEST = 8.0         # ... a sgd_res_start_a / sgd_res_end_a of 0 or coarser than this is the standard band's
                            # (its default 10 A) and is replaced by HIGH_RES; finer values are kept
HIGH_LOAD = 1.2             # ... the particles loaded to the start's last resolution / this (the standard band: 6 A), so
                            # schedule()'s floor of 2.4 pixels of the loaded box (= 1.2 x its Nyquist) is that
                            # resolution
HIGH_PLACE = 1.0            # ... every particle placed at the last resolution x this, and the refinement starts there
                            # with no global search (the standard band: 18 A and 15 A, then global searches at 12 A -
                            # the band that does not orient a small particle). Synthetic PKA: two global searches at
                            # 4 A after the placement moved 0.4-1 % of the particles, the same maps
HIGH_PLACE_HYP = 5e4        # ... placement's orientations per particle (the standard band's 2e4: 9.1 deg at 80 A)
HIGH_SUMS = 0.9             # ... the running map from decayed Fourier sums (RandomStart.sums), not the running average
HIGH_C2F = dict(coarse=1.0, screen_keep=8, final_step=1.7, screen_shift=0.7, coarse_from=0.8)
                            # ... poses coarse to fine (RandomStart.coarse) in the start's last fifth and in the
                            # placement. The whole route (3 starts, scripts/abinitio_small_eval.py --stage full),
                            # FSC 0.143 with the truth per seed: PKA s01 random starts (seeds 0-4) 3.1 / 3.2 / 3.2 /
                            # 3.4 / 3.4 vs 3.2 / 3.3 / 3.2 / 3.3 / 3.2 A without (poses within 10 deg of the truth 93
                            # / 92 / 77 / 85 / 77 vs 89 / 91 / 79 / 85 / 80 %), 89-95 vs 73-93 s; s08 from the true
                            # map 4.1-4.2 vs 4.6 A; s06 / s08 random starts wrong with and without (12-18 A). From half
                            # the rounds (coarse_from 0.5): s08 3.8-4.0 A, s01 3.2 / 3.2 / 3.5 / 3.5 / 3.4 A; in the
                            # placement only: s01 3.2-3.4 A (the same poses), s08 4.3-4.6 A
HIGH_EXTRA = 40             # ... RandomStart.extra_rounds: that many projection-matching rounds more at the last resolution. Synthetic
                            # PKA s01 (white noise, SNR 0.01), whole route, 3 starts, seeds 0-4: FSC 0.143 with the
                            # truth 3.1 / 3.2 / 3.1 / 3.4 / 3.1 A, poses within 10 deg of the truth 94 / 93 / 93 / 94 /
                            # 94 % vs 3.2 / 3.2 / 3.5 / 3.4 / 3.2 A, 89 / 92 / 77 / 82 / 84 % without, 183-193 vs
                            # 91-98 s on an RTX 5090; projection matching only (one start) 3.3 / 3.3 / 4.0 / 3.3 / 3.4 vs 4.1 / 3.7 /
                            # 6.2 / 3.4 / 4.9 A. s08w (SNR 0.04 + low-band noise, no CTF wrap) from the true map: whole
                            # route 3.3-3.4 vs 3.6-3.7 A, poses 40-41 vs 24-26 %
HIGH_GOLD = dict(split_a=15.0, extra_rounds=HIGH_EXTRA, patience=10, choose="halves")
                            # ... measured, not band high's default and not a job setting: reachable only through
                            # CELERIS_SGD (overrides(), e.g. '{"split_a": 15, "patience": 10, "choose": "halves"}') or
                            # scripts/abinitio_small_eval.py --sgd. Gold-standard halves from the random start
                            # (RandomStart.split_a: they share only the band coarser than 15 A), the extra rounds only
                            # while the halves' FSC improves, the start whose halves agree to the finest resolution
                            # kept, each half placed in and refined from its own map (the job's FSC then gold-standard
                            # below 15 A; one map: both halves from one 3.5 A map). s01 as above: 3.2 / 3.2 / 3.3 /
                            # 3.2 / 3.2 A, poses 92 / 93 / 92 / 93 / 92 % (with the agreement's choice 3.2 / 3.2 /
                            # 3.3 / 3.3 / 3.2 A, 92 / 93 / 81 / 92 / 92 %), 153-187 s; s08w from the true map 3.9-4.1 A,
                            # poses 16-19 % - each half's map from half the particles places them worse where the
                            # signal is marginal. What it gives: the halves' FSC 0.143 of a right map 4.0-4.7 A, of a
                            # wrong one (random starts on s08w, s09, s10, s11) 7.4-9.2 A, and those wrong maps'
                            # refinements reported 8.9-10.2 A, where one map's reported 4.9-6.5 A
FOLD_RES = 10.0             # ... the fold stage's last resolution (A; the standard band's default) when the job's
                            # sgd_res_end_a is finer than HIGH_COARSEST (RandomStart.fold). Synthetic PKA, whole route,
                            # 3 starts, FSC 0.143 with the truth: s12w (white noise, SNR 0.005) right on 3 of 3 seeds,
                            # 4.3 / 4.3 / 4.5 A, poses within 10 deg of the truth 49-50 %, 191-193 s on an RTX 5090,
                            # where band high from random blobs was wrong (cc 0.64-0.68, poses 1-3 %) and the standard
                            # band right at 6.2-6.8 A; s01 (SNR 0.01) 3.1 / 3.1 / 3.1 / 3.1 / 3.2 A, poses 94 %, 184-186
                            # s (3.1 / 3.2 / 3.1 / 3.4 / 3.1 A, 93-94 % from random blobs). s13w (SNR 0.003): 0 of 3
                            # (8.9-9.5 A, poses 1-4 %): the fold stage itself does not find the fold there (its map's
                            # cc with the truth 0.83-0.85 at 10 A vs 0.90 on s12w), nor does the standard band (0 of 3)
HIGH_LOCAL_SHIFT = 8.0      # ... RandomStart.local_shift_a and stop_sums (band high's defaults): the rounds search 8 A about each particle's
                            # own shift (found once in the fold stage's map) and the extra rounds stop on the half sums. 15 paired
                            # runs on 8 sets (EMPIAR-10335, 10641 x 4 particle sets, 10671, 10728r, 11673, 11675), same code
                            # and cards: 13 right runs vs 13 without, InitialModel 19,485 s vs 113,976 s (5.8x; 11673 1,565 / 1,725
                            # vs 22,345 / 22,328 s, 11675 2,231 vs 18,890 s, 10671 1,720 vs 15,317 s); one run worse (10641 picks
                            # of a second picker 0.33 vs 0.64), one better (0.69 vs 0.62)
                            # ... screen_shift 0.7 (against 0.5: about 33 instead of 69 shifts in the last rounds and the placement; patience
                            # 5, 5 sets x 2 seeds, every right run kept: 10335 390 / 388 vs 482 / 504 s, 10641 444 / 444 vs 627 / 626,
                            # 10641rc2d 1,281 / 1,315 vs 1,757 / 1,708, 11673 1,044 / 1,139 vs 1,363 / 1,331, 11675 1,621 / 1,800 vs
                            # 1,946 / 2,170). 1.0 (about 21 shifts) lost 10641rc2d s0 (0.45 vs 0.69), 0.6 lost its s1 (0.61, line 0.63)
HIGH_PATIENCE = 5           # ... RandomStart.patience (band high's default, was 10): the extra rounds stop when the half sums' FSC has not
                            # improved by 0.5 % in this many rounds. 15 paired runs, same nodes as the runs with 10 (9 sets, 2
                            # seeds; every right run kept, resolution within 0.1-0.4 A, 10728r s1 4.72 vs 4.37 A, 11673 s0 8.1 vs 8.6 A):
                            # InitialModel 8-28 % shorter (10335 482 / 504 vs 535 / 549 s, 10728r 1,920 / 1,976 vs 2,432 / 2,729 s,
                            # 12700 2,204 vs 3,062 s)
HIGH_MAX_SHIFTS = 450       # ... every shift grid holds about this many offsets at most (RandomStart.max_shifts; its step
                            # made coarser, the coarse-to-fine levels refine the shift): with the shift range from the
                            # particles' 2D offsets (jobs_initial.auto_shift_a) a 3.5 A round searched 1,313 (EMPIAR-11675,
                            # 37 A) to 1,741 (11673, 41 A) offsets per orientation. Capped, paired on one card each: right
                            # runs kept on 10335 (2 / 2, same time: 169 offsets), 10728a (2 / 2, same time: 293), 11675
                            # (0.910 vs 0.908 at 4.4 A, 18,890 vs 48,608 s), 11673 (0.84 at 7.3 A, 22,345 s; uncapped
                            # not finished after 14 h), 10671 (0.51 / 0.55 vs 0.53 / 0.54, 15,317 / 15,345 vs 17,535 / 17,510 s);
                            # 12700 wrong either way (0.305 both, 17,621 vs 35,590 s)
HIGH_ALIGN_CIRCLE = 0.0     # ... the job aligns with the loader's box-edge window alone, no alignment circle
                            # (Classifier2D.align_circle; band_align_circle): the circle (1.5 x the particle radius)
                            # cuts the CTF-delocalised 3.5-5 A signal of a small particle. Synthetic PKA without the
                            # CTF wrapped round the box (scripts/abinitio_small_eval.py --sim-box 256, cut to 128: s08w),
                            # the whole route from the true map, FSC 0.143 with the truth 3.6-3.7 vs 4.1-4.2 A with the
                            # circle, poses within 10 deg of the truth 24-26 vs 8-11 %; s01 random starts (5 seeds,
                            # 3 starts) 3.2 / 3.2 / 3.5 / 3.4 / 3.2 vs 3.1 / 3.2 / 3.2 / 3.4 / 3.4 A (poses 89 / 92 /
                            # 77 / 82 / 84 vs 93 / 92 / 77 / 85 / 77 %). Real data not yet compared (neighbours: the
                            # window still holds the box edge)


def band_settings(band: str, rs: RandomStart, apix: float = 0.0) -> tuple:
    """InitialModel's `band` -> (RandomStart, AbinitioParams fields, particle load resolution in A or 0 for the job's
    own rule). "standard": rs as it is, nothing else. "high": the projection matching on 5 -> 3.5 A (HIGH_RES; resolution settings finer than
    HIGH_COARSEST kept), in equal frequency steps, the running map from decayed Fourier sums (HIGH_SUMS); every particle
    placed at HIGH_PLACE x the last resolution and the refinement started there without global searches; poses coarse
    to fine in the start's last fifth and in the placement (HIGH_C2F); HIGH_EXTRA rounds more at the last resolution;
    data loaded to the last resolution / HIGH_LOAD; the projection matching started from the map of a first stage that is the standard
    band's projection matching (RandomStart.fold: rs as given, its resolutions finer than HIGH_COARSEST -> automatic / FOLD_RES).
    Centring and the positivity clamp stay as rs has them: synthetic PKA (white noise, SNR 0.01, random starts, projection matching
    only, 3 seeds; scripts/abinitio_small_eval.py) without both FSC 0.5 / 0.143 with the truth 11.0 / 4.8, 6.2 / 4.5,
    15.9 / 6.2 A, positivity 0.1 back 6.8 / 4.5, 10.2 / 4.9, 6.2 / 4.5, centring back 5.7 / 4.3, 17.9 / 6.0, 7.1 / 4.8;
    from the true map with a low-band background both kept made no difference (cc 0.63-0.69 with, 0.64-0.70 without
    either). apix: the particles' pixel size (A), for the 2.4-pixel floor of the last resolution (schedule())."""
    import dataclasses
    b = str(band or "standard").lower()
    if b not in BANDS:
        raise ValueError(f"band {band!r}: standard or high")
    if b == "standard":
        return rs, {}, 0.0
    r0 = rs.res_start if 0 < rs.res_start < HIGH_COARSEST else HIGH_RES[0]
    r1 = rs.res_end if 0 < rs.res_end < HIGH_COARSEST else HIGH_RES[1]
    r1 = max(r1, 2.4 * apix) if apix else r1
    r0 = max(r0, r1)
    place = r1 * HIGH_PLACE
    fold = dataclasses.replace(rs, res_start=rs.res_start if rs.res_start >= HIGH_COARSEST else 0.0,
                               res_end=rs.res_end if rs.res_end >= HIGH_COARSEST else FOLD_RES, fold=None)
    rs = dataclasses.replace(rs, res_start=r0, res_end=r1, freq_linear=True, place_res=place, place_hyp=HIGH_PLACE_HYP,
                             sums=HIGH_SUMS, extra_rounds=HIGH_EXTRA, fold=fold, max_shifts=rs.max_shifts or HIGH_MAX_SHIFTS,
                             local_shift_a=rs.local_shift_a or HIGH_LOCAL_SHIFT, stop_sums=True,
                             patience=HIGH_PATIENCE,
                             **HIGH_C2F)
    return rs, dict(res_start=place, global_iters=0), r1 / HIGH_LOAD


def band_align_circle(band: str) -> float | None:
    """InitialModel's `band` -> its Classifier2D.align_circle (None: the engine's ALIGN_CIRCLE, as before)."""
    return HIGH_ALIGN_CIRCLE if str(band or "standard").lower() == "high" else None


def random_blobs(b: int, radius_px: float, seed: int, dev, n: int = 40) -> torch.Tensor:
    """A random start: n Gaussian blobs of random size and weight inside the particle's sphere. The first search needs a
    map with some asymmetric low-resolution structure; which one does not matter."""
    g = torch.Generator().manual_seed(seed + 1000)
    d = torch.randn(n, 3, generator=g)
    p = d / d.norm(dim=1, keepdim=True) * (torch.rand(n, 1, generator=g) ** (1 / 3)) * radius_px * 0.8
    s = (0.08 + 0.12 * torch.rand(n, generator=g)) * radius_px
    a = 0.3 + 0.7 * torch.rand(n, generator=g)
    r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    v = torch.zeros((b, b, b), device=dev)
    p, s, a = p.to(dev), s.to(dev), a.to(dev)
    for i in range(n):
        gx = torch.exp(-(r - p[i, 0]) ** 2 / (2 * s[i] ** 2))
        gy = torch.exp(-(r - p[i, 1]) ** 2 / (2 * s[i] ** 2))
        gz = torch.exp(-(r - p[i, 2]) ** 2 / (2 * s[i] ** 2))
        v += a[i] * gz[:, None, None] * gy[None, :, None] * gx[None, None, :]
    return v


def shift_step(radius_a: float, step_a: float, max_n: int = 0) -> float:
    """The step shift_grid uses: step_a, or with max_n > 0 the coarser step at which the disc of radius_a holds about
    max_n offsets (RandomStart.max_shifts). A search refining shifts about the grid's points starts from this step."""
    radius_a = max(float(radius_a), float(step_a))
    if max_n and math.pi * (radius_a / step_a) ** 2 > max_n:
        return radius_a * math.sqrt(math.pi / max_n)
    return float(step_a)


def shift_grid(radius_a: float, step_a: float, max_n: int = 0) -> torch.Tensor:
    """(S, 2) offsets (A) on a square grid of this step within this radius (at least one step: a range under one step
    searched the centre alone - EMPIAR-10335, 11 A against a 12 A step), the centre included. max_n > 0: the step made
    coarser so the disc holds about that many offsets at most (shift_step)."""
    radius_a = max(float(radius_a), float(step_a))
    step_a = shift_step(radius_a, step_a, max_n)
    n = max(0, int(radius_a / max(step_a, 1e-3)))
    r = torch.arange(-n, n + 1, dtype=torch.float32) * step_a
    y, x = torch.meshgrid(r, r, indexing="ij")
    g = torch.stack([x.reshape(-1), y.reshape(-1)], 1)
    return g[g.norm(dim=1) <= radius_a + 1e-3]


def _sgd_box(clf, res_end: float) -> int:
    """The small box of the projection-matching stage: Nyquist res_end / 1.2."""
    return min(clf.bmax, int(math.ceil(2 * clf.box_a / (res_end / 1.2) / 2)) * 2)


def _noise_model(clf, idx: torch.Tensor, bs: int, g: torch.Generator) -> torch.Tensor:
    """The batch's power per shell (at low SNR a particle is mostly noise)."""
    dev = clf.dev
    fy, fx = freqs(bs, dev)
    kr_i = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().reshape(-1)
    nsh = int(kr_i.max()) + 2
    cnt = torch.bincount(kr_i, minlength=nsh).float().clamp_min(1)
    xs = clf._fetch(idx[torch.randperm(len(idx), generator=g)[:1024]], dev, bs)
    return (gpu.weighted_bins(kr_i, weights=(xs.abs() ** 2).mean(0).reshape(-1), minlength=nsh) / cnt).clamp_min(1e-12)


def _fits_well(clf, j: torch.Tensor, ll: torch.Tensor, res: float, b: int, sigma2: torch.Tensor, drop: float) -> torch.Tensor:
    """1 for the batch's particles that stay, 0 for its share `drop` with the worst normalised fit: the scaled likelihood
    (c^2 / 2p, abinitio.global_search) over the whitened image power is half the squared correlation of the image with
    the projection, whatever the image's contrast."""
    dev = ll.device
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= clf.box_a / res)
    isig = ab.half_plane_weight(fx, band) / sigma2[torch.round(kr[band]).long()]
    power = torch.cat([((clf._fetch_align(j[i:i + 512], dev, b)[:, band].abs() ** 2) * isig).sum(1)
                       for i in range(0, len(j), 512)])
    rho = 2 * ll.max(1).values / power.clamp_min(1e-12)
    return (rho >= torch.quantile(rho, drop)).float()


class ViewPrior:
    """A distribution of viewing directions learned during the projection matching (RandomStart.view_prior): the batches' posterior
    weight per direction bin (about step_deg wide; each pose counted at every symmetry copy, so the prior has the
    group's symmetry), a running average with weight `rate`, and the log prior alpha x log(share / uniform share),
    clipped to +- log(cap). Callable as global_search's ori_prior: A (n, 3, 3) -> log prior (n,)."""

    def __init__(self, ops: torch.Tensor, alpha: float, step_deg: float = 15.0, rate: float = 0.2, cap: float = 10.0):
        rot, tilt = ab.sphere_directions(step_deg)
        th, phi = torch.deg2rad(tilt), torch.deg2rad(rot)
        self.bins = torch.stack([th.sin() * phi.cos(), th.sin() * phi.sin(), th.cos()], -1).to(ops.device)
        self.ops = ops
        self.alpha, self.rate, self.cap = float(alpha), float(rate), float(cap)
        self.h = torch.full((len(self.bins),), 1.0 / len(self.bins), device=ops.device)
        self.active = False

    def _counts(self, A: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        d = A.reshape(-1, 3, 3)[:, 2, :].to(self.bins.device).float()          # viewing directions (row 3 of A)
        ww = w.reshape(-1).to(self.bins.device).float()
        c = torch.zeros(len(self.bins), device=self.bins.device)
        for S in self.ops:                                                    # every symmetry copy of the view
            lab = (d @ S.float() @ self.bins.T).argmax(1)
            c += gpu.weighted_bins(lab, weights=ww, minlength=len(self.bins))
        return c / c.sum().clamp_min(1e-12)

    def update(self, A: torch.Tensor, w: torch.Tensor):
        self.h = (1 - self.rate) * self.h + self.rate * self._counts(A, w)
        self.active = True

    def concentration(self) -> float:
        """Share of the directions' weight in the busiest 10 % of the bins (0.1: uniform)."""
        k = max(1, len(self.h) // 10)
        return float(self.h.topk(k).values.sum() / self.h.sum())

    def __call__(self, A: torch.Tensor) -> torch.Tensor:
        d = A.reshape(-1, 3, 3)[:, 2, :].to(self.bins.device).float()
        lab = (d @ self.bins.T).argmax(1)
        lp = torch.log(self.h.clamp_min(1e-12) * len(self.h)).clamp(-math.log(self.cap), math.log(self.cap))
        out = self.alpha * lp[lab]
        return out.to(A.device) if torch.is_tensor(A) else out


def _shift_offset(Ab: torch.Tensor, tb: torch.Tensor, w: torch.Tensor, sym: str) -> torch.Tensor:
    """The map offset d (A; x, y, z) that the batch's fitted shifts imply: each particle's best pose A and shift t give
    t = -(A d)_xy (the map displaced by d projects displaced by (A d)_xy, and the search shifts the image back);
    least squares over the batch, weighted by the best pose's weight. Cn (n > 1): only the axis component (a shift
    across the axis would break the symmetry); Dn / T / O / I: zero."""
    s = sym.upper()
    if s[0] in "DTOI":
        return torch.zeros(3, device=Ab.device)
    k = w.argmax(1)
    rows = torch.arange(len(k), device=Ab.device)
    M = gpu.exact(Ab[rows, k][:, :2, :])                        # (n, 2, 3); float64 (on the CPU for MPS)
    t = gpu.exact(tb[rows, k])                                  # (n, 2) A
    wt = gpu.exact(w[rows, k])
    if s != "C1":
        m = M[..., 2:]                                          # the z column only
        den = (wt[:, None] * m[..., 0] ** 2).sum()
        dz = -(wt[:, None] * m[..., 0] * t).sum() / den.clamp_min(1e-12)
        return torch.stack([torch.zeros_like(dz), torch.zeros_like(dz), dz]).float().to(Ab.device)
    H = torch.einsum("n,nij,nik->jk", wt, M, M)
    g = torch.einsum("n,nij,ni->j", wt, M, t)
    return (-torch.linalg.solve(H + 1e-9 * torch.eye(3, device=H.device, dtype=H.dtype), g)).float().to(Ab.device)


def _roll_running(V: ab.Volume, d_px: torch.Tensor):
    """Roll the map by -d (voxels, x, y, z; rounded): density at r + d moves to r."""
    c = torch.round(d_px).long()
    if int(c.abs().max()) == 0:
        return False
    V.set_real(torch.roll(V.real(), shifts=(-int(c[2]), -int(c[1]), -int(c[0])), dims=(0, 1, 2)))
    return True


def _trace_cc(V: ab.Volume, path: str, apix: float) -> float:
    """RandomStart.trace: the projection-matching map's correlation with a known map (aligned at 15 A, either hand)."""
    from .jobs import map_to_box
    from .maputil import read_mrc
    from .voltools import align_maps
    m0, a0 = read_mrc(path)
    t = map_to_box(m0, a0, V.b, apix).numpy()
    try:
        return float(align_maps(V.real().float().cpu().numpy(), t, apix, check_hand=True, res_a=15.0,
                                log=lambda *a: None)["score"])
    except Exception:                                       # noqa: BLE001 - a diagnostic
        return float("nan")


def _polish(clf, j: torch.Tensor, V: ab.Volume, Ab: torch.Tensor, tb: torch.Tensor, res: float, step: float,
            sigma2: torch.Tensor):
    """RandomStart.polish: the kept poses Ab (n, K, 3, 3) at their shifts tb (n, K, 2) and their 26 neighbours half a
    step away, scored by the search's own objective (profiled scale: c^2 / 2p, abinitio.global_search scaled=True);
    returns the best K of the K x 27 per particle as (A, ll, t), as global_search does."""
    dev = clf.dev
    bs, box_a = V.b, clf.box_a
    fy, fx = freqs(bs, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= box_a / res)
    isig = ab.half_plane_weight(fx, band) / sigma2[torch.round(kr[band]).long()]
    fxb = fx[None, :].expand(bs, bs // 2 + 1)[band]
    fyb = fy[:, None].expand(bs, bs // 2 + 1)[band]
    ph = TWO_PI / box_a
    h = step / 2
    R = (ab.rotz(torch.tensor([-h, 0.0, h]))[:, None] @ ab.local_rotations(h, 1)[None]).reshape(-1, 3, 3).to(dev)
    n, K = Ab.shape[:2]
    J, F_ = K * len(R), int(band.sum())
    m = max(1, min(256, int(1.5e8 // (J * F_))))                    # (m x J x F complex values at a time)
    Ab, tb = Ab.to(dev), tb.to(dev)
    out_A, out_ll, out_t = [], [], []
    for i in range(0, n, m):
        jj = j[i:i + m]
        x = clf._fetch(jj, dev, bs)[:, band]
        ctf = ctf_2d(clf.ctf_p[jj].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
        Ac = (R[None, None] @ Ab[i:i + m, :, None]).reshape(len(jj), J, 3, 3)
        tt = tb[i:i + m, :, None].expand(-1, -1, len(R), -1).reshape(len(jj), J, 2)
        P = V.project(Ac.reshape(-1, 3, 3), band).reshape(len(jj), J, F_)
        xs = x[:, None] * torch.exp(1j * ph * (fxb * tt[..., 0, None] + fyb * tt[..., 1, None]))
        c = ((P.conj() * xs).real * (ctf * isig)[:, None]).sum(-1)
        pw = ((P.real ** 2 + P.imag ** 2) * (ctf * ctf * isig)[:, None]).sum(-1).clamp_min(1e-20)
        ll = torch.where(c > 0, c * c / (2 * pw), torch.zeros_like(c))
        top, ti = ll.topk(K, dim=1)
        rows = torch.arange(len(jj), device=dev)[:, None]
        out_A.append(Ac[rows, ti])
        out_ll.append(top)
        out_t.append(tt[rows, ti])
        del P, xs, c, pw
    return torch.cat(out_A), torch.cat(out_ll), torch.cat(out_t)


def _search_c2f(clf, j: torch.Tensor, V: ab.Volume, res: float, sigma2: torch.Tensor, rs: RandomStart, r_s: float,
                ops: torch.Tensor, topk: int, max_hyp: float, unit: torch.Tensor | None = None, ori_prior=None, dev=None,
                t_base: torch.Tensor | None = None):
    """RandomStart.coarse: poses of particles j in map V (on dev), coarse to fine. The whole grid at the band to
    rs.coarse x res (abinitio.global_search, profiled contrast scale, shifts of a third of that band about the box
    centre), the best rs.screen_keep distinct poses kept; then levels on the band to res (fastsearch._level, same
    objective): each kept pose's 26 neighbouring rotations at half the step x 3 x 3 shifts at half the shift step,
    the best distinct ones kept, until the step is at or below rs.final_step. t_base (n, 2) A: the shifts searched about
    (RandomStart.local_shift_a; None: the box centre). Returns (A (n, topk, 3, 3), ll (n, topk), t (n, topk, 2)), best
    first, as global_search topk."""
    from . import fastsearch as fs
    dev = dev or clf.dev
    b, box_a, diam = V.b, clf.box_a, clf.p.diameter_a
    n = len(j)
    res_c = res * rs.coarse
    step = ab.global_step(res_c, diam, max_hyp=max_hyp, n_ops=1 if unit is None else len(unit))
    g = shift_step(r_s, res_c * rs.screen_shift, rs.max_shifts)    # (the levels below halve the step the grid used)
    sh = shift_grid(r_s, g)
    ks = max(int(rs.screen_keep), topk)
    A0, ll0, _, t0 = ab.global_search(clf, j, torch.eye(3).expand(n, 3, 3),
                                      torch.zeros(n, 2) if t_base is None else t_base, [V, V],
                                      torch.zeros(n, dtype=torch.long), res_c, step, sigma2=sigma2.to(dev), box=b,
                                      topk=2 * ks, shifts=sh, scaled=True, ops=unit, ori_prior=ori_prior, dev=dev,
                                      log=lambda *a: None)
    ops = ops.to(dev).float()
    levels = []
    h, gl = step / 2, g
    while True:
        gl /= 2
        levels.append((h, gl))
        if h <= rs.final_step:
            break
        h /= 2
    W, kr = fs.freq_weights(b, box_a, res, sigma2, 1.0, 10.0, dev)
    keep, flat = fs._band_keep(V, kr, box_a / res)
    fy, fx = freqs(b, dev)
    kxr = fx[None, :].expand_as(kr).reshape(-1)[flat]
    kyr = fy[:, None].expand_as(kr).reshape(-1)[flat]
    ph = TWO_PI / box_a
    # m particles x ks candidates x 27 children at a time, sized from free memory as fastsearch's levels (without the
    # fused score kernel - ROCm, the CPU - _score_rows makes (m ks, 27, F) projections, in row blocks within its budget)
    per = b * (b // 2 + 1) * 48 + ks * 27 * (len(flat) * 16 + 9 * 8)
    m = int(max(1, min(4096 // ks, 0.2 * ab._free(dev, release=False) / per)))
    # the kept poses stay distinct basins (more than 1.5 grid steps apart, or more than res in shift): a level moves
    # each one to its best neighbour, and the topk returned are the best basins, each refined - not the neighbours
    # of one peak (with those the start's soft poses held one basin per particle and a random start on PKA s01 went
    # wrong: cc 0.65, 3 % of the poses within 10 deg)
    sep = 1.5 * step
    out_A, out_ll, out_t = [], [], []
    for i in range(0, n, m):
        jj = j[i:i + m]
        mm = len(jj)
        ll_c, A_c, t_c, ok = fs._top_distinct(ll0[i:i + m], A0[i:i + m], t0[i:i + m], ks, ops, sep, res)
        x = fs._fetch(clf, jj, dev, b, box_a / res)
        ctf = ctf_2d(clf.ctf_p[jj].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
        Qf = (x.conj() * ctf * W).flatten(1)
        C2f = (ctf * ctf * W).flatten(1)
        del x, ctf
        tz = torch.zeros(mm, 2, device=dev)
        for li, (h, gl) in enumerate(levels):
            k_l = topk if li == len(levels) - 1 else ks
            ll, A_n, t_n = fs._level(V, keep, flat, kxr, kyr, ph, Qf, C2f, A_c, t_c, ok, tz, h, gl, ori_prior, None,
                                     scaled=True)
            ll_c, A_c, t_c, ok = fs._top_distinct(ll, A_n, t_n, k_l, ops, sep, res)
        ll_c = ll_c.masked_fill(~ok, -float("inf"))
        out_A.append(A_c)
        out_ll.append(ll_c)
        out_t.append(t_c)
        del Qf, C2f
    return torch.cat(out_A), torch.cat(out_ll), torch.cat(out_t)


def _decayed_sums(S: list | None, Vbs: list, decay: float, total: bool = True) -> list:
    """RandomStart.sums: each half set's batch accumulators (Vbs: one Volume per half set, x = 0 plane completed) added
    to that half's earlier sums x decay (S: one tensor per half; None in the first round); Vbs[0] then holds the
    halves' total (to be solved as the round's map), or with total=False each Vbs[h] its own half's sums (split_a).
    Returns the new sums (copies: never a batch volume's own)."""
    out = []
    for h, Vb in enumerate(Vbs):
        Vb._acc()
        Vb._finish()
        out.append(Vb.acc.clone() if S is None else S[h].mul_(decay).add_(Vb.acc))
    if not total:
        for Vb, x in zip(Vbs, out):
            Vb.acc.copy_(x)
        return out
    Vbs[0].acc.copy_(out[0])
    for x in out[1:]:
        Vbs[0].acc.add_(x)
    return out


STOP_GAIN = 0.005       # RandomStart.extra_rounds: a round improves the halves' FSC 0.143 resolution by this share


def _low_band(V: ab.Volume, box_a: float, res_a: float) -> torch.Tensor:
    """Boolean (G, G, G) of V's padded spectrum: the frequencies coarser than res_a (A)."""
    r = (torch.arange(V.G, device=V.dev, dtype=torch.float32) - V.G // 2) / V.pad
    kk = r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2
    return kk < (box_a / res_a) ** 2


def _share_low(Vs: list, low: torch.Tensor):
    """RandomStart.split_a: both halves' spectra set to their mean on the band `low` (in place)."""
    m = 0.5 * (Vs[0].ft[:, low] + Vs[1].ft[:, low])
    for V in Vs:
        V.ft[:, low] = m


def _halves_res(V0: ab.Volume, V1: ab.Volume, box_a: float) -> tuple:
    """(FSC per shell, its interpolated 0.143 crossing in A) of the two half maps."""
    from .maputil import fsc_crossing
    c = ab.fsc(V0, V1).float().cpu()
    k = fsc_crossing(c, 0.143)
    return c, (box_a / k if k and k > 0 else box_a / max(1, len(c) - 1))


def _gold_split(half_of, idx: torch.Tensor):
    """RandomStart.split_a: the one half_of of the projection matching, the placement and abinitio.run - the caller's (filaments: made
    on its first call, so called here on every particle first), and where it gives none the index's parity."""
    def split(i):
        i = np.asarray(i.cpu() if torch.is_tensor(i) else i, np.int64)
        h = None if half_of is None else half_of(i)
        return i % 2 if h is None else np.asarray(h, np.int64)
    split(idx.numpy())
    return split


def _half_split(j: torch.Tensor, half_of=None) -> torch.Tensor:
    """The half set (0 / 1, long, host) of particles at global indices j: half_of(j) when given (filaments), else the
    index's parity."""
    if half_of is not None:
        h = half_of(j.numpy() if torch.is_tensor(j) else j)
        if h is not None:
            return torch.as_tensor(np.asarray(h)).long().cpu()
    return (torch.as_tensor(j).long() % 2).cpu()


def half_maps(S: list, b: int, dev, res: float, box_a: float, reg: float = 0.05) -> list:
    """The start's half-set maps from RandomStart.sums' decayed sums (S: one accumulator tensor per half), each solved as
    the running map is (regularised, low-passed to res): for a per-shell FSC between them. Not a gold-standard pair:
    both halves were aligned against one running map."""
    out = []
    for x in S:
        V = ab.Volume(b, dev)
        V._acc()
        V.acc.copy_(x)
        ab._regularise_solve(V, reg)
        V.free_acc()
        ab.lowpass(V, res, box_a)
        out.append(V)
    return out


CENTRE_RES = 10.0       # RandomStart.local_shift_a: the resolution (A) every particle's shift is found at in the fold
CENTRE_HYP = 2e4        # stage's map (its last, FOLD_RES), over this many orientations (9.1 deg at 80 A as the
                        # standard band's placement) and the whole shift range at a third of CENTRE_RES


def _centres(clf, idx: torch.Tensor, V: ab.Volume, sigma2: torch.Tensor, r_s: float, rs: RandomStart) -> torch.Tensor:
    """RandomStart.local_shift_a: every particle's shift (A) in map V - one search over CENTRE_HYP orientations and the
    whole shift range (r_s) at CENTRE_RES. Returns (len(idx), 2) on the host, in idx's order."""
    step = ab.global_step(CENTRE_RES, clf.p.diameter_a, max_hyp=CENTRE_HYP)
    sh = shift_grid(r_s, CENTRE_RES / 3, rs.max_shifts)
    out = []
    for i in range(0, len(idx), 1000):
        jj = idx[i:i + 1000]
        r_ = ab.global_search(clf, jj, torch.eye(3).expand(len(jj), 3, 3), torch.zeros(len(jj), 2), [V, V],
                              torch.zeros(len(jj), dtype=torch.long), CENTRE_RES, step, sigma2=sigma2, box=V.b, topk=1,
                              shifts=sh, scaled=True, log=lambda *a: None)
        out.append(r_[3].reshape(len(jj), 2).float().cpu())
    return torch.cat(out)



def _insert_poses(
    volume: Volume, x: torch.Tensor, ctf: torch.Tensor, rotations: torch.Tensor, shifts: torch.Tensor,
    weights: torch.Tensor, kmax: float, ph: torch.Tensor, ops: list,
) -> None:
    """Backproject the batch at every kept pose with its posterior weight."""
    if (gpu.uses_cuda(x.device) and x.dtype == torch.complex64 and ctf.dtype == weights.dtype == torch.float32
            and not torch.are_deterministic_algorithms_enabled()):
        rows = torch.arange(len(x), device=x.device)
        if volume.insert_support(x, ctf, rows, rotations, shifts, weights, weights, kmax, ph, ops):
            return
    fy, fx = volume.fy, volume.fx
    for q in range(rotations.shape[1]):
        tt = shifts[:, q]
        phase = fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]
        xs = x * torch.exp(1j * ph * phase)
        wq = weights[:, q, None, None]
        volume.insert(xs * ctf * wq, ctf * ctf * wq, rotations[:, q], kmax=kmax, ops=ops)


def sgd_from_random(clf, idx: torch.Tensor, sym: str = "C1", rs: RandomStart | None = None, seed: int = 0,
                    init: ab.Volume | None = None, rounds: int | None = None, tag: str = "", log=print) -> ab.Volume:
    """The projection-matching rounds on particles idx: from a random map, or from init (at its final resolution, a further stage of
    several maps; with rs.split_a a pair of half maps, each half going on from its own). Returns the map (a Volume on
    the start's small box)."""
    rs = overrides(rs or RandomStart())
    dev = clf.dev
    box_a, diam = clf.box_a, clf.p.diameter_a
    res_start, res_end = schedule(diam, box_a / clf.bmax, rs)
    bs = _sgd_box(clf, res_end)
    apix = box_a / bs
    n = len(idx)
    rounds = rs.rounds if rounds is None else rounds
    ops = ab.symmetry_ops(sym).to(dev)
    mask = ab.sphere_mask(bs, diam / 2 / apix, 2.0, dev)
    fold_v = None
    if rs.fold is not None and init is None and not rs.init_map:     # the fold at low resolution first (band high)
        import dataclasses
        frs = dataclasses.replace(rs.fold, split_a=rs.split_a, fold=None, overridden=True, max_shifts=rs.max_shifts,
                                  trace=rs.trace or rs.fold.trace)
        fv = sgd_from_random(clf, idx, sym, frs, seed, tag=f"{tag} fold", log=log)
        fold_v = tuple(fv.halves) if rs.split_a > 0 and getattr(fv, "halves", None) is not None else (fv,)
    V = ab.Volume(bs, dev)
    if init is None and fold_v is not None:          # (scaled as a random start: the batches set the data's scale)
        fold_v = [ab._to_box(x, bs, dev) for x in fold_v]
        fold_sc = float(random_blobs(bs, diam / 2 / apix, seed, dev).std()) / float(fold_v[0].std().clamp_min(1e-12))
        V.set_real(fold_v[0] * fold_sc * mask)
        ab.lowpass(V, res_start, box_a)
        log(f"[3d] projection matching{tag} {res_start:.1f} -> {res_end:.1f} A from the fold stage's map")
    elif init is None and rs.init_map:                # (the first stage: C1 in a c1_first run, else the group)
        from .jobs import map_to_box
        from .maputil import read_mrc
        m0, a0 = read_mrc(rs.init_map)
        v0 = map_to_box(m0, a0, bs, apix).to(dev)
        V.set_real(v0 / v0.std().clamp_min(1e-12) * float(random_blobs(bs, diam / 2 / apix, seed, dev).std()) * mask)
        ab.lowpass(V, res_start, box_a)
        log(f"[3d] projection matching{tag} from {rs.init_map} (diagnostic start)")
    elif init is None:
        V.set_real(random_blobs(bs, diam / 2 / apix, seed, dev) * mask)
        ab.lowpass(V, res_start, box_a)
    else:
        init_h = init if isinstance(init, (tuple, list)) else None
        V.set_real(ab._to_box(init_h[0] if init_h is not None else init, bs, dev))
        res_start = res_end * 1.3
    fy, fx = freqs(bs, dev)
    ph = TWO_PI / box_a
    g = torch.Generator().manual_seed(seed + 11)
    sigma2 = _noise_model(clf, idx, bs, g)
    r_s = rs.shift_a or 0.1 * diam
    vp = ViewPrior(ops, rs.view_prior) if rs.view_prior > 0 else None
    cen = None                                        # rs.local_shift_a: each particle's shift (A) by global index
    if rs.local_shift_a > 0 and fold_v is not None and init is None and rs.split_a <= 0:   # (not with halves: a shift found in one half's map would carry into the other)
        t_c = time.time()
        cen = torch.zeros(int(idx.max()) + 1, 2)
        cen[idx] = _centres(clf, idx, V, sigma2, r_s, rs)
        log(f"[3d] projection matching{tag}: every particle's shift found in the fold stage's map ({len(idx):,} particles, "
            f"{time.time() - t_c:.0f} s); the rounds search {rs.local_shift_a:g} A about it")
    S = None                                          # rs.sums: the decayed Fourier sums, one per half set
    gold = rs.split_a > 0                             # gold-standard halves: one running map per half set
    if gold and init is not None and isinstance(init, (tuple, list)):
        V1_ = ab.Volume(bs, dev)
        V1_.set_real(ab._to_box(init[1], bs, dev))
        Vh = [V, V1_]
    elif gold and fold_v is not None and len(fold_v) == 2:     # each half from its own fold-stage half
        V1_ = ab.Volume(bs, dev)
        V1_.set_real(fold_v[1] * fold_sc * mask)
        ab.lowpass(V1_, res_start, box_a)
        Vh = [V, V1_]
    else:                                             # (one init map in both halves: the several-model routes,
        Vh = [V, ab.Volume(bs, dev, ft=V.ft.clone())] if gold else [V]     # whose halves no record uses)
    low = _low_band(V, box_a, rs.split_a) if gold else None
    half_of = getattr(clf, "_sgd_half_of", None)
    trace_h, best_q, best_it, stop_at = [], float("inf"), 0, None
    total = rounds + max(0, int(rs.extra_rounds))
    t0 = time.time()
    grid_cache = {}  # at most one orientation grid, private to this start
    for it in range(total):
        f = min(1.0, it / max(rounds - 1, 1))
        res = round_res(f, res_start, res_end, rs)
        unit = ops if rs.sym_search and len(ops) > 1 and (init is not None or it >= 3) else None
        step = ab.global_step(res, diam, max_hyp=rs.max_hyp, n_ops=1 if unit is None else len(unit))
        nb = min(n, int(round(rs.batch_start + (rs.batch_end - rs.batch_start) * f)))
        j = idx[torch.randperm(n, generator=g)[:nb]]
        if rs.sums > 0 or gold:                      # each particle's half set, half 0 first
            hj = _half_split(j, half_of)
            j = torch.cat([j[hj == 0], j[hj == 1]])
            cuts = (0, int((hj == 0).sum()), nb)
        else:
            cuts = (0, nb)
        r_r = r_s if cen is None else rs.local_shift_a                 # (the radius searched; about cen with it)
        t_b = torch.zeros(nb, 2) if cen is None else cen[j]
        sh = shift_grid(r_r, rs.shift_step * res if rs.shift_step > 0 else max(res / 3, 2 * apix), rs.max_shifts)
        prior = vp if vp is not None and vp.active else None
        c2f = rs.coarse > 0 and f >= rs.coarse_from
        if c2f:                                       # (the screen's grid and shifts: the log's, _polish's)
            step = ab.global_step(res * rs.coarse, diam, max_hyp=rs.max_hyp, n_ops=1 if unit is None else len(unit))
            sh = shift_grid(r_r, res * rs.coarse * rs.screen_shift, rs.max_shifts)
        parts = []
        for h, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:]) if gold else [(0, nb)]):
            jj = j[lo:hi]
            if c2f:
                Ab_, ll_, tb_ = _search_c2f(clf, jj, Vh[h], res, sigma2, rs, r_r, ops, max(1, rs.topk), rs.max_hyp,
                                            unit=unit, ori_prior=prior, t_base=None if cen is None else t_b[lo:hi])
            else:
                Ab_, ll_, _, tb_ = ab.global_search(clf, jj, torch.eye(3).expand(len(jj), 3, 3), t_b[lo:hi],
                                                    [Vh[h], Vh[h]], torch.zeros(len(jj), dtype=torch.long), res, step,
                                                    sigma2=sigma2, box=bs, topk=rs.topk, shifts=sh, scaled=True, ops=unit,
                                                    log=lambda *a: None, ori_prior=prior, _grid_cache=grid_cache,
                                                    _real_sgd=not gold and not rs.center_shift)
            if Ab_.dim() == 3:                       # topk 1: global_search returns one pose per particle, no k axis
                Ab_, ll_, tb_ = Ab_[:, None], ll_[:, None], tb_[:, None]
            if rs.polish:
                Ab_, ll_, tb_ = _polish(clf, jj, Vh[h], Ab_, tb_, res, step, sigma2)
            parts.append((Ab_, ll_, tb_))
        Ab, ll, tb = (torch.cat([p_[q] for p_ in parts]) for q in range(3)) if len(parts) > 1 else parts[0]
        del parts
        w = torch.softmax(ll, 1)
        if cen is not None:                           # (the best pose's shift: the particle's centre from now on)
            cen[j] = tb[torch.arange(nb, device=tb.device), ll.argmax(1)].float().cpu().clamp(-r_s, r_s)   # (never past the range)
        if vp is not None and it >= rs.view_prior_from * rounds:
            vp.update(Ab, w)
        if rs.drop > 0 and it >= rounds // 4:        # (once the map has some structure to fit)
            w = w * _fits_well(clf, j, ll, res, bs, sigma2, rs.drop)[:, None]
        Vbs = [ab.Volume(bs, dev) for _ in cuts[1:]]                    # (one per half set with rs.sums / split_a)
        for Vb, lo, hi in zip(Vbs, cuts[:-1], cuts[1:]):
            for i in range(lo, hi, 512):
                sl = slice(i, min(i + 512, hi))
                jj = j[sl]
                x = clf._fetch(jj, dev, bs)
                ctf = ctf_2d(clf.ctf_p[jj].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
                _insert_poses(Vb, x, ctf, Ab[sl], tb[sl], w[sl], min(bs / 2 - 1, box_a / res + 2), ph, ops)
        if rs.sums > 0:
            # (the sums S stay in their frame when the map is re-centred below - centre of mass - or by center_shift: a
            # batch aligned to a moved map adds to sums from before the move. Harmless once the centre settles; band
            # high starts from the fold stage's centred map, and with HIGH_SUMS 0.9 a batch weighs 0.35 ten rounds
            # later. Rolling S by the same phase ramp was not tried)
            S = _decayed_sums(S, Vbs, rs.sums, total=not gold)
        if not gold:                                  # (the halves' total in Vbs[0])
            Vbs = Vbs[:1]
        for Vb in Vbs:
            ab._regularise_solve(Vb, 0.05)
            Vb.free_acc()
            ab.lowpass(Vb, res, box_a)
        if gold:                                      # the constraints of the halves' mean, the same for both halves
            v_ = [Vb.real() * mask for Vb in Vbs]
            if f < rs.positive:
                v_ = [x.clamp_min(0) for x in v_]
            if rs.center:
                com = torch.round(ab.center_of_mass(0.5 * (v_[0] + v_[1]))).long()
                v_ = [torch.roll(x, shifts=(-int(com[2]), -int(com[1]), -int(com[0])), dims=(0, 1, 2)) * mask for x in v_]
            for Vb, x in zip(Vbs, v_):
                Vb.set_real(x)
            del v_
            _share_low(Vbs, low)
        else:
            ab._real_space_constraints(Vbs[0], mask, positive=f < rs.positive, center=rs.center)
        eta = rs.eta * (rs.eta_end / rs.eta) ** f if rs.eta_end > 0 else rs.eta
        for V_, Vb in zip(Vh, Vbs):
            V_.ft = Vb.ft if rs.sums > 0 else (1 - eta) * V_.ft + eta * Vb.ft
        del Vb, Vbs
        if rs.center_shift:
            d_ = _shift_offset(Ab, tb, w, sym) / apix
            moved = [_roll_running(V_, d_) for V_ in Vh]
            if moved[0] and it % 10 == 0:
                log(f"[3d] projection matching{tag} round {it + 1}: map moved to the particles' centre")
        V = Vh[0] if not gold else ab.Volume(bs, dev, ft=0.5 * (Vh[0].ft + Vh[1].ft))
        q_ = None
        if gold:
            _, q_ = _halves_res(Vh[0], Vh[1], box_a)
            trace_h.append(round(q_, 2))
            if it >= rounds - 1:                      # the stop rule: after the schedule, at its last resolution
                if q_ < best_q * (1 - STOP_GAIN):
                    best_q, best_it = q_, it
                elif it - best_it >= rs.patience:
                    stop_at = it
        elif rs.stop_sums and S is not None and len(S) == 2 and rs.extra_rounds > 0 and it >= rounds - 1:
            hs = half_maps(S, bs, dev, res, box_a)   # (the one map's half sums: the same rule as the halves')
            _, q_ = _halves_res(hs[0], hs[1], box_a)
            del hs
            if q_ < best_q * (1 - STOP_GAIN):
                best_q, best_it = q_, it
            elif it - best_it >= rs.patience:
                stop_at = it
        if not getattr(clf, "_sgd_secondary", False):
            ab._live("sgd", it + 1, total, [V], [res], apix)
        if rs.trace and (it % 20 == 0 or it == total - 1 or stop_at is not None):
            log(f"[3d] projection matching{tag} round {it + 1}: {res:.1f} A, cc with {os.path.basename(rs.trace)} {_trace_cc(V, rs.trace, apix):.3f}")
        if it % 10 == 0 or it == total - 1 or stop_at is not None:
            log(f"[3d] projection matching{tag} round {it + 1}/{total}: {res:.1f} A, {nb} particles, step {step:.1f} deg, {len(sh)} shifts, "
                f"best pose weight {float(w.max(1).values.mean()):.2f}"
                + (f", views: busiest 10% of directions {vp.concentration() * 100:.0f}%" if vp is not None else "")
                + (f", halves' FSC 0.143 at {q_:.2f} A" if q_ is not None else "")
                + f" ({since(t0):.0f}s)")
        if stop_at is not None:
            log(f"[3d] projection matching{tag}: the half sets' FSC no better by {STOP_GAIN * 100:g} % in {rs.patience} rounds: stopped "
                f"after round {it + 1} ({it + 1 - rounds} after the schedule)")
            break
    if gold:
        V.halves = (Vh[0], Vh[1])
        V.halves_record = dict(split_a=float(rs.split_a), fsc0143_a=round(float(trace_h[-1]), 2),
                               rounds=len(trace_h), schedule_rounds=int(rounds), trace=trace_h[::5] + trace_h[-1:])
        log(f"[3d] projection matching{tag}: gold-standard halves (shared coarser than {rs.split_a:g} A) FSC 0.143 at "
            f"{trace_h[-1]:.2f} A after {len(trace_h)} rounds")
    elif S is not None:
        h0, h1 = half_maps(S, bs, dev, res_end, box_a)
        c = ab.fsc(h0, h1).cpu()
        cut = [box_a / k for k in range(1, len(c)) if float(c[k]) < 0.143]
        log(f"[3d] projection matching{tag}: its half sets' maps (decayed sums; aligned against one map, so not independent) FSC 0.143 at "
            f"{cut[0] if cut else box_a / max(1, len(c) - 1):.1f} A")
        del h0, h1
    gpu.synchronize()
    return V


def _place(clf, idx: torch.Tensor, V: ab.Volume, rs: RandomStart, log=print, sym: str = "C1"):
    """Every particle in map V: all orientations and shifts, coarser than the start's last rounds (the refinement's global
    iterations follow). Returns (A (n, 3, 3), t (n, 2) A, fit (n,)) on the host."""
    res_a = rs.place_res or max(schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)[1], 18.0)
    unit = ab.symmetry_ops(sym).to(clf.dev) if rs.sym_search and sym.upper() != "C1" else None    # (rs.sym_search)
    unit = unit if unit is not None and len(unit) > 1 else None
    step = ab.global_step(res_a, clf.p.diameter_a, max_hyp=rs.place_hyp, n_ops=1 if unit is None else len(unit))
    sh = shift_grid(rs.shift_a or 0.1 * clf.p.diameter_a, res_a / 2.2, rs.max_shifts)
    n = len(idx)
    g = torch.Generator().manual_seed(5)
    sigma2 = _noise_model(clf, idx, V.b, g)
    t0 = time.time()
    if rs.coarse > 0:
        ops = ab.symmetry_ops(sym)
        r_s = rs.shift_a or 0.1 * clf.p.diameter_a
        cen = None
        if rs.local_shift_a > 0:                     # (each particle's shift in this map first; then about it only)
            cen = _centres(clf, idx, V, sigma2, r_s, rs)
            log(f"[3d] placement: every particle's shift found in the map at {CENTRE_RES:g} A ({since(t0):.0f}s); "
                f"searched {rs.local_shift_a:g} A about it")
            r_s = rs.local_shift_a

        def work(lo, hi, d):
            A_, ll_, t_ = _search_c2f(clf, idx[lo:hi], V.on(d), res_a, sigma2, rs, r_s, ops, 1, rs.place_hyp,
                                      unit=None if unit is None else unit.to(d), dev=d,
                                      t_base=None if cen is None else cen[lo:hi])
            return A_[:, 0], ll_[:, 0], t_[:, 0]
        A, ll, t = ab._cat_to(ab.on_devices(clf, n, work), clf.dev)
        step = ab.global_step(res_a * rs.coarse, clf.p.diameter_a, max_hyp=rs.place_hyp,
                              n_ops=1 if unit is None else len(unit))
        sh = shift_grid(r_s, res_a * rs.coarse * rs.screen_shift, rs.max_shifts)
        log(f"[3d] placement coarse to fine: the grid at {res_a * rs.coarse:.1f} A, {rs.screen_keep} poses kept, levels "
            f"to {rs.final_step:g} deg at {res_a:.1f} A")
    else:
        A, ll, _, t = ab.global_search_multi(clf, idx, torch.eye(3).expand(n, 3, 3), torch.zeros(n, 2), [V, V],
                                             torch.arange(n) % 2, res_a, step, sigma2=sigma2, box=V.b, shifts=sh,
                                             scaled=True, ops=unit, log=lambda *a: None)
    log(f"[3d] every particle placed in the map: {n:,} x {step:.1f} deg, {len(sh)} shifts, {res_a:.0f} A ({since(t0):.0f}s); "
        f"shift from the box centre median {float(t.norm(dim=1).median()):.1f} A")
    return A.cpu(), t.cpu(), ll.cpu()


def _heldout_fit(clf, idx: torch.Tensor, V: ab.Volume, rs: RandomStart, views: dict | None = None,
                 sym: str = "C1") -> float:
    """Mean scaled log-likelihood of particles the map has not seen, over one band for all maps. views (a dict): filled
    with the held-out particles' view coverage at their best poses (abinitio.view_coverage in sym)."""
    res_a = schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)[1] * 1.3
    n = len(idx)
    sigma2 = _noise_model(clf, idx, V.b, torch.Generator().manual_seed(5))
    # Match the placed search's shift phases and matrix shapes for repeatable scoring.
    poses = ((torch.eye(3).expand(n, 3, 3), torch.zeros(n, 2), [V, V], torch.zeros(n, dtype=torch.long))
             if torch.are_deterministic_algorithms_enabled() else (None, None, [V], None))
    A, ll, _, _ = ab.global_search(clf, idx, *poses, res_a, ab.global_step(res_a, clf.p.diameter_a, max_hyp=2e4),
                                   sigma2=sigma2, box=V.b, shifts=shift_grid(rs.shift_a or 0.1 * clf.p.diameter_a, res_a / 2.2, rs.max_shifts),
                                   scaled=True, log=lambda *a: None)
    if views is not None:
        try:
            views.update(ab.view_coverage(A, sym))
        except Exception:                                  # noqa: BLE001 - a recorded diagnostic
            pass
    return float(ll.mean())


def _start_maps(
    clf: Classifier2D, rest: torch.Tensor, sym: str, rs: RandomStart, seed: int, log: Callable,
) -> Iterator[Volume]:
    """Run independent starts in device-sized groups. Selection always sees maps in seed order."""
    import copy

    def run(local: Classifier2D, k: int, report: Callable) -> Volume:
        return sgd_from_random(local, rest, sym, rs, seed + 101 * k, tag=f" start {k + 1}/{rs.n_starts}", log=report)

    devices = getattr(clf, "devs", ())
    if (os.environ.get("CELERIS_PARALLEL_STARTS") != "1" or len(devices) < 2
            or rs.split_a or rs.fold is not None or rs.trace or rs.init_map):
        for k in range(rs.n_starts):
            yield run(clf, k, log)
        return

    # Wait for the loader before sharing its read-only spectra. Only
    # the primary updates the dashboard while the group is running.
    clf._wait_loaded(clf.N)
    log(f"[3d] independent SGD starts on up to {min(len(devices), rs.n_starts)} devices")
    for start in range(0, rs.n_starts, len(devices)):
        count = min(len(devices), rs.n_starts - start)

        def work(lo: int, hi: int, dev: torch.device | str) -> tuple:
            local = copy.copy(clf)
            local.dev, local.devs = dev, [dev]
            local._sgd_secondary = lo != 0
            if lo and getattr(local, "_packed", None) is not None:
                from .engine import gpu_free
                local._packed = local._packed.local_reader(dev, min(128 << 20, gpu_free(dev) // 16))
            messages = []
            volume = run(local, start + lo, messages.append if lo else log)
            return volume, messages

        for volume, messages in ab.on_devices(clf, count, work, min_share=1):
            for message in messages:
                log(message)
            yield volume.on(clf.dev)


def _best_of_starts(clf, idx: torch.Tensor, sym: str, rs: RandomStart, seed: int, log=print,
                    group: str | None = None, split: tuple | None = None) -> ab.Volume:
    """One projection-matching run, or rs.n_starts of them: with the job's group C1 (group: the group the job's settings impose on the
    projection matching - its sym, or the relax_from group - as given, never one found; sym itself is C1 also in the C1 stage of a
    symmetric run; the C1 run of run_c1_then_global is called with C1 and counts as C1) and rs.choose "agreement" the
    starts compared with each other (_agreement_choice: each start's whole map, trained on the same particles, against
    the other starts' maps - no half set or half map is compared), otherwise the one
    held-out particles fit best (a wrong start's map fits them worse). In a group above C1 wrong starts agree with each
    other: EMPIAR-10216 (O), two of three starts the same wrong map (cc 0.958 with each other), the right one left; the
    held-out fit chose it.
    `_best_of_starts.last` = what ran: starts asked for and run, the held-out particles, each start's fit (the
    summary's "starts"). Fewer than 2 x rs.holdout particles: ONE start on all of them, no choice - said in the log
    (not silently: 3 starts asked for on a 3,999-particle stack run 1)."""
    rec = dict(requested=int(rs.n_starts), executed=1, selection=False, holdout=0, fits=[])
    _best_of_starts.last = rec
    _best_of_starts.maps = None
    if rs.start_map:                                       # diagnostic: one saved start carried through on its own
        from .jobs import map_to_box
        from .maputil import read_mrc
        bs = _sgd_box(clf, schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)[1])
        m0, a0 = read_mrc(rs.start_map)
        V = ab.Volume(bs, clf.dev)
        V.set_real(map_to_box(m0, a0, bs, clf.box_a / bs).to(clf.dev))
        rec.update(executed=0, start_map=os.path.basename(rs.start_map), rule="start_map (diagnostic)")
        log(f"[3d] the random starts replaced by {os.path.basename(rs.start_map)} (diagnostic)")
        return V
    if split is not None:                                  # (held, rest) given by the caller: every start trains on rest,
        held, rest = split                                 # the held particles choose (the symmetry fallback's protocol)
        if rs.n_starts <= 1:
            return sgd_from_random(clf, rest, sym, rs, seed, log=log)
    elif rs.n_starts <= 1 or len(idx) < 2 * rs.holdout:
        if rs.n_starts > 1:
            rec["reason"] = f"fewer than {2 * rs.holdout:,} particles"
            log(f"[3d] {rs.n_starts} random starts asked for, 1 run: {len(idx):,} particles are fewer than the "
                f"{2 * rs.holdout:,} needed to keep {rs.holdout:,} out of the projection matching to choose among starts")
        return sgd_from_random(clf, idx, sym, rs, seed, log=log)
    if split is None:
        perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed + 3))
        held, rest = idx[perm[:rs.holdout]], idx[perm[rs.holdout:]]
    rec.update(executed=int(rs.n_starts), selection=True, holdout=int(len(held)))
    best, best_fit, Vs = None, -float("inf"), []
    best_h, best_q = None, float("inf")                    # (choose "halves")
    keep_all = rs.choose == "agreement" and str(group or sym).upper() == "C1"     # (the agreement compares every start)
    saved = []
    rec["views"] = []
    for k, V in enumerate(_start_maps(clf, rest, sym, rs, seed, log)):
        views = {}
        fit = _heldout_fit(clf, held, V, rs, views=views, sym=sym)
        log(f"[3d] random start {k + 1}/{rs.n_starts}: fit of {len(held):,} held-out particles {fit:.2f}"
            + (f"; their views {views['occupied'] * 100:.0f}% of directions occupied, busiest 10% hold "
               f"{views['top10_share'] * 100:.0f}%" if views else ""))
        rec["fits"].append(round(fit, 4))
        rec["views"].append(views or None)
        hr_ = getattr(V, "halves_record", None)
        if hr_:                                            # (split_a: each start's gold-standard halves)
            rec.setdefault("halves_fsc0143_a", []).append(hr_["fsc0143_a"])
            if rs.choose == "halves" and hr_["fsc0143_a"] < best_q:
                best_h, best_q, rec["halves_choice"] = V, hr_["fsc0143_a"], k + 1
        if rs.save_starts:                                 # (before the agreement's mean replaces a start's map)
            saved.append((V.real().float().cpu().numpy(), clf.box_a / V.b))
        if keep_all:
            Vs.append(V)
        if fit > best_fit:
            best, best_fit = V, fit
            rec["chosen"] = k + 1
        if keep_all and rs.start_agree > 0 and k == 1 and rs.n_starts > 2:
            try:
                cc = _agree_align(clf.box_a / Vs[0].b)(Vs[1].real().float(), Vs[0].real().float())[0]
            except Exception:                              # noqa: BLE001 - not compared: every start runs
                cc = -1.0
            rec["pair_agreement"] = round(cc, 4)
            if cc >= rs.start_agree:
                log(f"[3d] the first two starts agree (cc {cc:.3f} >= {rs.start_agree:g}): the other {rs.n_starts - 2} "
                    f"start{'s' if rs.n_starts > 3 else ''} not run")
                rec["executed"] = 2
                del V
                break
        del V                                              # a fit-only choice keeps the best map so far, no other: the
                                                           # symmetry fallback's memory budget counts one (FALLBACK_VOL_BYTES)
    if rs.save_starts:
        _best_of_starts.maps = saved
    rec["fit_choice"] = rec.get("chosen")
    if best_h is not None:
        rec.update(rule="gold-standard halves' FSC", chosen=rec["halves_choice"])
        log(f"[3d] starts compared by their halves' FSC 0.143 ({', '.join(f'{q:g}' for q in rec['halves_fsc0143_a'])} A): "
            f"start {rec['halves_choice']} kept (the held-out fit: start {rec['fit_choice']})")
        return best_h
    if rs.choose != "agreement" or str(group or sym).upper() != "C1":
        rec["rule"] = "held-out fit"
        return best
    try:
        V, info = _agreement_choice(Vs, clf.box_a / Vs[0].b, log=log, mean=getattr(Vs[0], "halves", None) is None)
    except Exception as e:                                 # noqa: BLE001 - the fit's choice, said
        log(f"[3d] warning: the starts could not be compared ({type(e).__name__}: {e}): the start the held-out particles "
            f"fit best ({rec['chosen']}) is kept")
        rec["rule"] = "held-out fit (agreement failed)"
        return best
    rec.update(rule="agreement", agreement=info, chosen=info["chosen"])
    return V


_best_of_starts.last = None
_best_of_starts.maps = None

AGREE_RES_A = 15.0      # the starts are compared (and aligned) at this resolution, both hands
AGREE_OUTLIER = 0.05    # a start whose cc with the medoid is this far below the medoid's mean agreement is left out


def _agree_align(apix: float):
    """align(mov, ref) -> (score, mov aligned onto ref, or None) for the starts' comparison: voltools.align_maps at
    AGREE_RES_A, both hands."""
    from .voltools import align_maps

    def align(mov, ref):
        r = align_maps(mov, ref, apix, check_hand=True, res_a=AGREE_RES_A, log=lambda *a: None)
        return float(r["score"]), r.get("aligned")
    return align


def _agreement_choice(Vs: list, apix: float, log=print, align=None, mean: bool = True) -> tuple:
    """The starts compared with each other: every pair aligned (both hands, AGREE_RES_A; voltools.align_maps, or
    align(mov, ref) -> (score, aligned map)), each start's agreement = its mean cc with the others, the medoid = the
    start that agrees most. Kept: the medoid and every start whose cc with it is within AGREE_OUTLIER of the medoid's
    agreement (a start that found another fold agrees with nobody - EMPIAR-10671: wrong starts 0.77-0.78 against the
    medoid, right ones 0.84-0.95). Returned: the mean of the kept starts, each aligned onto the medoid (hand included;
    a start the pairs already aligned onto it is not aligned again) and put on its scale by least squares; with 2
    starts both (agreement cannot rank two). mean=False: the medoid
    alone (RandomStart.split_a: each start's gold-standard halves are its own, and a mean of starts would mix them).
    C1 jobs only (_best_of_starts). -> (Volume, record)"""
    import itertools
    if align is None:
        align = _agree_align(apix)
    k = len(Vs)
    maps = [V.real().float() for V in Vs]
    P = np.eye(k)
    onto = {}                                       # (i, j), i < j: start i aligned onto start j, reused for the mean
    for i, j in itertools.combinations(range(k), 2):
        sc, a = align(maps[i], maps[j])
        P[i, j] = P[j, i] = sc
        onto[i, j] = torch.as_tensor(a).cpu()       # (host: up to k (k - 1) / 2 maps)
    agree = (P.sum(1) - 1) / max(k - 1, 1)
    med = int(np.argmax(agree))
    if k >= 3:
        keep = [med] + [i for i in range(k) if i != med and P[i, med] >= agree[med] - AGREE_OUTLIER]
    else:
        keep = list(range(k))
    left = [i + 1 for i in range(k) if i not in keep]
    rec = dict(pairs=np.round(P, 4).tolist(), agreement=[round(float(a), 4) for a in agree], medoid=med + 1,
               kept=[i + 1 for i in sorted(keep)], left_out=left, outlier=AGREE_OUTLIER, res_a=AGREE_RES_A)
    text = ", ".join(f"{a:.3f}" for a in agree)
    why = f"; left out {left} (cc with start {med + 1} more than {AGREE_OUTLIER} below its agreement)" if left else ""
    if len(keep) == 1 or not mean:
        rec["chosen"] = f"start {med + 1}"
        log(f"[3d] starts compared: agreement {text}; start {med + 1} kept (the medoid"
            + ("; gold-standard halves are not averaged across starts" if not mean and len(keep) > 1 else "") + f"){why}")
        return Vs[med], rec
    ref = maps[med]
    acc = ref.clone()
    for i in keep:
        if i == med:
            continue
        a = onto[i, med] if (i, med) in onto else align(maps[i], ref)[1]     # (a pair aligned i onto the medoid:
        a = torch.as_tensor(a).to(ref.device).float()                       # the same alignment, not searched again)
        acc += float((a * ref).sum() / (a * a).sum().clamp_min(1e-30)) * a      # onto the medoid's scale
    acc /= len(keep)
    V = Vs[med]
    V.set_real(acc)
    rec["chosen"] = "mean of starts " + ", ".join(str(i + 1) for i in sorted(keep))
    log(f"[3d] starts compared: agreement {text}; the mean of starts {', '.join(str(i + 1) for i in sorted(keep))} "
        f"(aligned onto start {med + 1}){why}")
    return V, rec


SYM_SHOWN_MARGIN = 0.02   # RandomStart.sym_fallback: the C1 stage's map shows the group when its n-fold rotation scores at
                          # least this much above the control rotation (symalign.CONTROL_FRAC = 5/12 of the n-fold
                          # angle, about the axis found). EMPIAR panel default runs: 10025 (D7) +0.14, 10097 (C3)
                          # +0.16, 10444 (C8) -0.019 .. +0.003 (9 runs, all ending wrong)
FALLBACK_RES = (0.6, 0.7)  # ... the fallback's first / last projection-matching resolution = these x the schedule's (25 -> 15, 10 -> 7 A)
FALLBACK_STARTS = 3        # ... and its random starts (at most the job's sgd_starts). EMPIAR-10444 chain, seeds 0-2: 3 starts
                           # right fold 3 / 3 at 2.5 x the InitialModel's time; 1 start 2 / 3 (one start was the shell
                           # and the held-out fit kept the C1 route) at 1.6 x


def fallback_schedule(clf, rs: RandomStart) -> RandomStart:
    """RandomStart.sym_fallback's projection matching: the group from the first round, the schedule finer (FALLBACK_RES; the last
    resolution never finer than 2.4 pixels of the loaded stack, as schedule())."""
    import dataclasses
    r0, r1 = schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)
    return dataclasses.replace(rs, res_start=FALLBACK_RES[0] * r0, res_end=FALLBACK_RES[1] * r1, c1_first=False,
                               n_starts=min(rs.n_starts, int(os.environ.get("CELERIS_SGD_FALLBACK_STARTS") or FALLBACK_STARTS)))


FALLBACK_VOL_BYTES = 304      # RandomStart.sym_fallback's fixed GPU memory per projection-matching box voxel (b^3): the running map's spectrum
                              # (Volume pad 2: 8 G^3 = 64 b^3 bytes), the batch map's spectrum and accumulators (112 b^3),
                              # the best finished start kept for the choice (64 b^3; _best_of_starts keeps no other with
                              # the fit's choice) and the C1 route's map (64 b^3, on its smaller box: counted at this one)
FALLBACK_SUMS_BYTES = (112, 96, 64)     # ... more per voxel with RandomStart.sums or split_a (band high, or its gold
                              # option): the second half set's batch map (112 b^3; sums or split_a), both halves' decayed
                              # sums (2 x 48 b^3; sums) and the second half's running map (64 b^3; split_a)


def fallback_vol_bytes(rs: RandomStart) -> int:
    """The symmetry fallback's fixed GPU memory per projection-matching box voxel for rs (FALLBACK_VOL_BYTES, FALLBACK_SUMS_BYTES)."""
    two, sums, half = FALLBACK_SUMS_BYTES
    return (FALLBACK_VOL_BYTES + (two if rs.sums > 0 or rs.split_a > 0 else 0) + (sums if rs.sums > 0 else 0)
            + (half if rs.split_a > 0 else 0))


FALLBACK_SEARCH_BYTES = 2e9   # ... plus this much for the orientation searches (their chunks are sized from free memory, so
                              # their measured peak - 7.2 GB in the C1 stage on EMPIAR-10444, 24 GB card - is not a need)


def _fallback_budget(clf, rs2: RandomStart, b_c1: int, res_end0: float, log=print):
    """RandomStart.sym_fallback's memory: fallback_vol_bytes x box^3 + FALLBACK_SEARCH_BYTES against engine.gpu_free (the
    C1 stage's maps freed first). -> (schedule to run, or None, record). Too large: the fallback's last resolution
    coarsened to the largest box that fits; not finer than the job's own last resolution res_end0 then: no fallback (the
    caller says so in the log and as a job warning)."""
    import dataclasses
    from .engine import gpu_free
    r0, r1 = schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs2)
    b2 = _sgd_box(clf, r1)
    vb = fallback_vol_bytes(rs2)                    # (band high's decayed sums and second batch map included)
    need = vb * b2 ** 3 + FALLBACK_SEARCH_BYTES
    rec = dict(box=int(b2), box_c1=int(b_c1), need_gb=round(need / 1e9, 2))
    if not gpu.is_gpu(clf.dev):
        return rs2, rec
    avail = gpu_free(clf.dev)
    rec["free_gb"] = round(avail / 1e9, 2)
    if need <= avail:
        return rs2, rec
    fits = lambda b: vb * b ** 3 + FALLBACK_SEARCH_BYTES <= avail     # noqa: E731
    b_fit = int(max(0.0, (avail - FALLBACK_SEARCH_BYTES) / vb) ** (1 / 3)) // 2 * 2
    r_fit = None
    while b_fit > b_c1:                     # the box a resolution really gives is _sgd_box's (a ceiling): step down until
        r = 2.4 * clf.box_a / b_fit         # that box fits
        if fits(_sgd_box(clf, r)):
            r_fit = r
            break
        b_fit -= 2
    if r_fit is None or r_fit >= res_end0:
        rec["skipped"] = f"needs ~{need / 1e9:.1f} GB at box {b2}, {avail / 1e9:.1f} GB free"
        return None, rec
    rec.update(capped_res_end_a=round(r_fit, 2), box=int(_sgd_box(clf, r_fit)),
               capped_need_gb=round((vb * _sgd_box(clf, r_fit) ** 3 + FALLBACK_SEARCH_BYTES) / 1e9, 2))
    log(f"[3d] the symmetry fallback needs ~{need / 1e9:.1f} GB at box {b2} ({avail / 1e9:.1f} GB free): its last "
        f"resolution coarsened to {r_fit:.1f} A (box {rec['box']})")
    return dataclasses.replace(rs2, res_end=r_fit, res_start=max(rs2.res_start, r_fit)), rec


def _symmetric_start(clf, idx: torch.Tensor, sym: str, rs: RandomStart, seed: int, log=print) -> ab.Volume:
    """The user's group from a C1 solution: projection matching without symmetry, the axes of the chosen group found in that map
    (symalign, which does not choose the group), then further rounds with it imposed. Cn / Dn only: symalign does not
    find T, O, I frames, which are imposed from the random start.
    RandomStart.sym_fallback (Cn): the particles that judge the two routes are drawn once, before the C1 stage (the draw
    _best_of_starts makes itself, so with several starts the C1 stage is as before), and no reconstruction of either
    route sees them; every start of both routes trains on the same rest and is chosen by the same held particles."""
    from . import symalign
    rs = overrides(rs)
    if not rs.c1_first or sym.upper() == "C1" or sym[0].upper() not in "CD":
        return _best_of_starts(clf, idx, sym, rs, seed, log=log, group=sym)
    can_fall = bool(rs.sym_fallback) and sym[0].upper() == "C" and len(idx) >= 2 * rs.holdout
    split = None
    if can_fall:
        perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed + 3))
        split = (idx[perm[:rs.holdout]], idx[perm[rs.holdout:]])
    if can_fall and gpu.is_gpu(clf.dev):
        gpu.synchronize(clf.dev)
        base = gpu.memory_allocated(clf.dev)
        gpu.reset_peak_memory_stats(clf.dev)
    V1 = _best_of_starts(clf, idx, "C1", rs, seed, log=log, group=sym,      # (the job's group, not the C1 stage's)
                         **({"split": split} if split is not None else {}))
    peak_c1 = (gpu.max_memory_allocated(clf.dev) - base) if can_fall and gpu.is_gpu(clf.dev) else 0
    res_end = schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)[1]
    v1 = V1.real()
    R, info = symalign.sym_frame(v1, clf.box_a / V1.b, sym, res_a=max(res_end, 12.0), log=log)
    sc = list(info.get("scores", {}).values())
    shown = None if len(sc) < 2 or sc[0] != sc[0] or sc[1] != sc[1] else float(sc[0]) - float(sc[1])
    weak = can_fall and shown is not None and shown < SYM_SHOWN_MARGIN
    # Check both axes independently of the Cn-only choice between two symmetric starts below.
    if not symalign.holds(info):
        warning = symalign.frame_warning(info, sym)
        if not weak:        # with two trials the warning also names the winner, known below
            log(f"[3d] warning: {warning}")
        _best_of_starts.last["frame_warning"] = warning
    v2, _ = symalign.apply_frame(v1, torch.eye(3)[None], R)
    if getattr(V1, "halves", None) is not None:      # (split_a: each half turned into the group's frame on its own)
        v2 = tuple(symalign.apply_frame(h.real(), torch.eye(3)[None], R)[0] for h in V1.halves)
    if not weak:
        return sgd_from_random(clf, idx, sym, rs, seed + 5, init=v2, rounds=max(4, rs.rounds // 2), tag=f" {sym}", log=log)
    # the C1 map shows no group: the route as before (that map, continued with the group) and a second projection-matching run with the group
    # from the first round on a finer schedule; both from the same training particles, the held ones choose (one band
    # for both: the job's schedule)
    c1 = _best_of_starts.last
    b_c1 = V1.b
    held, rest = split
    Va = sgd_from_random(clf, rest, sym, rs, seed + 5, init=v2, rounds=max(4, rs.rounds // 2), tag=f" {sym}", log=log)
    del V1, v1, v2
    if gpu.is_gpu(clf.dev):
        gpu.empty_cache()
    rs2, mem = _fallback_budget(clf, fallback_schedule(clf, rs), b_c1, res_end, log=log)
    fb_rec = dict(group=sym, n_fold=sc[0], control=sc[1], margin=SYM_SHOWN_MARGIN, held=int(len(held)),
                  trained_on=int(len(rest)), memory=mem)
    if rs2 is None:
        w = (f"the C1 trial has a small {sym} score margin (n-fold {sc[0]} vs control {sc[1]}) and the symmetry fallback "
             f"(the projection matching with {sym} from the first round) was skipped: it {mem['skipped']}; check the map")
        log(f"[3d] warning: {w}")
        rec = dict(c1 or {})
        if "frame_warning" in rec:
            log(f"[3d] warning: {rec['frame_warning']}")
        rec["sym_fallback"] = dict(fb_rec, kept="c1_first", warning=w)
        _best_of_starts.last = rec
        return Va
    r0, r1 = schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs2)
    log(f"[3d] the C1 trial has a small {sym} score margin (n-fold {sc[0]} vs control {sc[1]}, less than {SYM_SHOWN_MARGIN} "
        f"above it): also projection matching with {sym} imposed from the first round, {r0:.0f} -> {r1:.0f} A, {rs2.n_starts} random "
        f"start{'s' if rs2.n_starts > 1 else ''} on the same {len(rest):,} particles; {len(held):,} held-out particles "
        f"choose")
    if gpu.is_gpu(clf.dev):
        gpu.reset_peak_memory_stats(clf.dev)
        base2 = gpu.memory_allocated(clf.dev)
    Vb = _best_of_starts(clf, idx, sym, rs2, seed + 5, log=log, group=sym, split=split)
    if gpu.is_gpu(clf.dev):
        mem["peak_fallback_gb"] = round((gpu.max_memory_allocated(clf.dev) - base2) / 1e9, 2)
        mem["peak_c1_gb"] = round(peak_c1 / 1e9, 2)
    fb = dict(_best_of_starts.last or {})
    fa, ff = _heldout_fit(clf, held, Va, rs, sym=sym), _heldout_fit(clf, held, Vb, rs, sym=sym)
    keep = "fallback" if ff > fa else "c1_first"
    log(f"[3d] fit of {len(held):,} held-out particles: the C1 map continued in {sym} {fa:.2f}, {sym} from the first "
        f"round {ff:.2f} ({fb.get('executed', 1)} start{'s' if fb.get('executed', 1) != 1 else ''} run): the "
        f"{'second' if keep == 'fallback' else 'first'} kept")
    rec = dict(fb if keep == "fallback" else (c1 or {}))
    if "frame_warning" in c1:
        winner = f"the alternate with {sym} imposed from the first round" if keep == "fallback" else "the C1-first trial"
        rec["frame_warning"] = f"{c1['frame_warning']} The held-out particles chose {winner}."
        log(f"[3d] warning: {rec['frame_warning']}")
    rec["sym_fallback"] = dict(fb_rec, res_start_a=round(r0, 2), res_end_a=round(r1, 2), starts_run=fb.get("executed", 1),
                               fit_c1_first=round(fa, 4), fit_fallback=round(ff, 4), kept=keep, c1_stage=c1,
                               fallback_starts=fb)
    _best_of_starts.last = rec
    return Vb if keep == "fallback" else Va


def start_map(clf, idx: torch.Tensor, sym: str = "C1", rs: RandomStart | None = None, seed: int = 0,
              log=print) -> tuple[np.ndarray, float]:
    """A first map of the loaded particles idx from a random start (the same projection matching as run_particles, without the
    refinement after it): (map as a numpy array on its own box, pixel size). Refine3D's start when it has neither poses
    nor a reference."""
    rs = rs or RandomStart()
    clf._wait_loaded(clf.N)
    V = _symmetric_start(clf, torch.as_tensor(idx).long().cpu(), sym, rs, seed, log=log)
    v = V.real()
    return (v.float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, np.float32)), clf.box_a / V.b


def _independent_models(clf, idx: torch.Tensor, M: int, sym: str, rs: RandomStart, seed: int, seed_rounds: int, log=print):
    """Every model from its own random start on its own random share of the particles; then rounds of every particle
    (a sample while the maps form) moved to the map it fits best and each map's projection matching going on with its particles. Returns
    (maps, A (n, M, 3, 3), t (n, M, 2), z (n,))."""
    n = len(idx)
    gz = torch.Generator().manual_seed(seed + 17)
    z = torch.randperm(n, generator=gz) % M
    Vm: list = [None] * M
    for rnd in range(max(1, seed_rounds)):
        for m in range(M):
            sel = idx[z == m]
            if len(sel) < 200 and Vm[m] is not None:
                continue
            Vm[m] = sgd_from_random(clf, sel if len(sel) >= 200 else idx, sym, rs, seed + 7 * rnd + 31 * m, init=Vm[m],
                                    rounds=None if rnd == 0 else max(4, rs.rounds // 4), tag=f" map {m + 1}/{M}", log=log)
        A, t, ll = zip(*[_place(clf, idx, Vm[m], rs, log=lambda *a: None) for m in range(M)])
        z_new = torch.stack(ll, 1).argmax(1)
        moved = float((z_new != z).float().mean())
        z = z_new
        log(f"[3d] round {rnd + 1}: every particle against every map: per map {torch.bincount(z, minlength=M).tolist()}, "
            f"{moved * 100:.0f}% changed map")
    return Vm, torch.stack(A, 1), torch.stack(t, 1), z


def view_averages(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, n_views: int = 30, per_view: int = 300,
                  seed: int = 0):
    """A check in place of the 2D classes: rough averages of the particles in the most populated viewing directions (about
    12 deg across, aligned by their poses in the map), and those directions' orientations. Returns (images (K, b, b),
    populations (K,), orientations (K, 3, 3))."""
    dev = clf.dev
    b = min(clf.bmax, 128)
    box_a = clf.box_a
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    ph = TWO_PI / box_a
    A, t = A.to(dev).float(), t.to(dev).float()
    rot_, tilt_ = ab.sphere_directions(12.0)
    th, phi = torch.deg2rad(tilt_), torch.deg2rad(rot_)
    bins = torch.stack([th.sin() * phi.cos(), th.sin() * phi.sin(), th.cos()], -1).to(dev)
    lab = torch.cat([(A[i:i + 65536, 2, :] @ bins.T).argmax(1) for i in range(0, len(A), 65536)])
    pops = torch.bincount(lab, minlength=len(bins))
    top = torch.argsort(pops, descending=True)[:n_views]
    top = top[pops[top] > 0]
    rot, tilt, psi = ab.matrix_to_euler(A.cpu())
    g = torch.Generator().manual_seed(seed)
    imgs, poses = [], []
    for k in top.tolist():
        m = torch.nonzero(lab == k).squeeze(1).cpu()
        m = m[torch.randperm(len(m), generator=g)[:per_view]]
        # the map's view: each particle turned back by its in-plane angle (particle = rot_psi(view)), centred
        pose = ab.euler_to_matrix(rot[m[:1]], tilt[m[:1]], torch.zeros(1))[0].to(dev)
        # the in-plane angle a of each particle about this view: A ~ rotz(a) @ pose (not its psi: the rot of a particle
        # near the pole of the Euler angles is partly in-plane too)
        rel = A[m.to(dev)] @ pose.T
        ang = torch.rad2deg(torch.atan2(rel[:, 1, 0] - rel[:, 0, 1], rel[:, 0, 0] + rel[:, 1, 1]))
        num, den = 0.0, torch.zeros_like(kr)
        for i in range(0, len(m), 256):
            s = m[i:i + 256]
            j = idx[s]
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            tt = t[s.to(dev)]
            x = clf._fetch(j, dev, b) * torch.exp(1j * ph * (fx[None, None, :] * tt[:, 0, None, None]
                                                              + fy[None, :, None] * tt[:, 1, None, None]))
            up = upsample2(x * ctf, b)
            num = num + F.grid_sample(up[:, None], rot_grid(-ang[i:i + 256], b, 2 * b), align_corners=False).sum(0)[0]
            den = den + (ctf * ctf).sum(0)
        sh = torch.round(kr).long().reshape(-1)
        rad = gpu.weighted_bins(sh, weights=den.reshape(-1)) / torch.bincount(sh).clamp_min(1)
        ft = torch.fft.rfft2(num, norm="forward") / (rad[sh].reshape(kr.shape) + 0.05 * rad.mean())
        imgs.append(torch.fft.irfft2(ft, s=(b, b), norm="forward").cpu())
        poses.append(pose.cpu())
    return torch.stack(imgs).numpy(), pops[top].cpu().numpy(), torch.stack(poses)


def _save_start(V: ab.Volume, box_a: float, outdir: str, log=print):
    """The start's map before every particle is placed in it (sgd_start.mrc, the start's small box): the first stage of an
    ab initio scored on its own (a right map lost by placement or refinement vs a wrong one from the projection matching)."""
    try:
        from .maputil import write_mrc
        os.makedirs(outdir, exist_ok=True)
        write_mrc(os.path.join(outdir, "sgd_start.mrc"), V.real().float().cpu().numpy(), box_a / V.b)
    except Exception as e:                                  # noqa: BLE001 - a diagnostic file
        log(f"[3d] sgd_start.mrc not written: {type(e).__name__}: {e}")


def run_particles(clf, outdir: str, prm: ab.AbinitioParams | None = None, rs: RandomStart | None = None, idx=None,
                  dedup=None, log=print, src=None, half_of=None, init=None) -> dict:
    """Ab initio from the loaded particles (all, or the host indices idx) without a 2D run: minibatch projection matching from a random start, then every
    particle placed in the map, then abinitio.run's refinement and outputs (summary["start"] = "particles"). With
    n_models > 1 and seeds "independent" every model has its own random start. dedup(centres shift t (n, 2) A, fit (n,),
    idx) -> boolean mask of the particles kept: applied to the picked centres before the projection matching (its held-out draws and
    gold-standard halves) and again to the placed centres before the half split. half_of: abinitio.run's.
    init (a real map on its own box; one model): no projection matching - every particle is placed in this map (all
    orientations and shifts, prm.sym imposed) and the refinement goes on from there (run_c1_then_global's second stage)."""
    prm = abinit_overrides(prm or ab.AbinitioParams())
    from .jobs_initial import seeds_refusal
    seeds_refusal(prm.seeds)                        # (seeds joint: refused, never run as another route)
    rs = overrides(rs or RandomStart())
    for k in ("CELERIS_SGD", "CELERIS_ABINIT"):
        if os.environ.get(k):
            log(f"[3d] {k} {os.environ[k]}: these engine values replace the job's")
    clf._wait_loaded(clf.N)
    clf.ensure_polarity()
    idx = torch.arange(clf.N) if idx is None else torch.as_tensor(idx).long().cpu()
    M = max(1, int(prm.n_models))
    relaxed = prm.relax_from.upper() if prm.relax_from and prm.sym.upper() == "C1" else ""
    sym = relaxed or prm.sym
    res0, res1 = schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)
    if init is not None and M > 1:
        raise ValueError("run_particles: a given start map (init) is for one model")
    if init is not None:
        log(f"[3d] {len(idx):,} particles placed in the given start map ({sym} imposed), then refined")
    else:
        log(f"[3d] ab initio from {len(idx):,} particles without 2D classes ({sym}): random start, {rs.rounds} projection-matching "
            f"rounds of {rs.batch_start} to {rs.batch_end} particles, {round(res0, 1):g} -> {round(res1, 1):g} A"
            f"{' in equal frequency steps' if rs.freq_linear else ''}; the hand of the map is arbitrary")
    t0 = time.perf_counter()
    independent = M > 1 and prm.seeds == "independent" and not relaxed
    _best_of_starts.last = None
    if independent and rs.n_starts > 1:             # (these routes grow every map once: no choice among starts)
        log(f"[3d] {rs.n_starts} random starts asked for, 1 run: with {M} maps and seeds \"{prm.seeds}\" every map is "
            f"grown once (no choice among starts)")
    if independent:
        vols, A, t, z = _independent_models(clf, idx, M, sym, rs, prm.seed, prm.seed_rounds, log=log)
        fit = None
    else:
        gold = rs.split_a > 0 and init is None      # (a given start map has no gold-standard halves)
        if dedup is not None:                       # duplicate picks out first (by the picked centres): one in the
            # held-out set that chooses among starts and the other in training would share their noise, as would one
            # in each gold-standard half
            keep = torch.as_tensor(dedup(np.zeros((len(idx), 2)), np.ones(len(idx)), idx.numpy()))
            if not keep.all():
                idx = idx[keep]
        if gold:
            half_of = _gold_split(half_of, idx)     # one split for the projection matching, the placement and the refinement
            clf._sgd_half_of = half_of
        try:
            vols = [_symmetric_start(clf, idx, sym, rs, prm.seed, log=log) if init is None
                    else _init_volume(clf, init, rs)]
        finally:
            clf._sgd_half_of = None
        _save_start(vols[0], clf.box_a, outdir, log)
        if rs.save_starts and _best_of_starts.maps:
            from .maputil import write_mrc
            for k, (m, a) in enumerate(_best_of_starts.maps):
                write_mrc(os.path.join(outdir, f"sgd_start_{k + 1}.mrc"), m, a)
            _best_of_starts.maps = None
        halves = getattr(vols[0], "halves", None) if gold else None
        if gold and halves is None:
            log("[3d] warning: the start's map has no gold-standard halves (its symmetric stage made a new map): the "
                "refinement splits the particles itself")
        if halves is not None:                      # each half's particles placed in its own half map
            hh = _half_split(idx, half_of)
            A, t, fit = torch.empty(len(idx), 3, 3), torch.empty(len(idx), 2), torch.empty(len(idx))
            for h in (0, 1):
                sel = torch.nonzero(hh == h).flatten()
                A[sel], t[sel], fit[sel] = _place(clf, idx[sel], halves[h], rs, log=log, sym=sym)
        else:
            A, t, fit = _place(clf, idx, vols[0], rs, log=log, sym=sym)
        z = None
    if dedup is not None:
        tz = t if t.dim() == 2 else t[torch.arange(len(idx)), z]
        keep = torch.as_tensor(dedup(tz.numpy(), np.ones(len(idx)) if fit is None else fit.numpy(), idx.numpy()))
        if not keep.all():
            idx, A, t = idx[keep], A[keep], t[keep]
            z = None if z is None else z[keep]
    gpu.synchronize()
    n = len(idx)
    # abinitio.run needs a 2D result's arrays: one group of particles at their poses (no class stage to feed)
    tz = t if t.dim() == 2 else t[torch.arange(n), z]
    result = SimpleNamespace(pops=np.ones(3), images=np.zeros((3, 8, 8), np.float32), labels=np.arange(n) % 3, idx=idx.numpy(),
                             psi=np.zeros(n, np.float32), offsets=tz.numpy())
    starts = _best_of_starts.last or (
        dict(requested=0, executed=0, selection=False, holdout=0, fits=[], reason="a given start map: no projection matching")
        if init is not None else
        dict(requested=int(rs.n_starts), executed=1, selection=False, holdout=0, fits=[],
             reason=f"{M} maps, seeds {prm.seeds}: every map grown once"))
    fb_ = starts.get("sym_fallback") or {}
    if fb_.get("kept") == "fallback" and fb_.get("res_end_a"):     # the map kept is the fallback's: its projection matching ran on its own,
        res1 = min(res1, float(fb_["res_end_a"]))                   # finer schedule (FALLBACK_RES), not the job's
    record = dict(starts=starts, sgd_res_a=round(float(min(res1, rs.place_res or res1)), 2))   # (the finest detail the
    halves = getattr(vols[0], "halves", None) if not independent else None          # poses saw in one map)
    if halves is not None:
        record["sgd_halves"] = dict(vols[0].halves_record)
    start = dict(vols=vols, A=A, t=t, z=z, Ak=torch.eye(3, device=clf.dev).repeat(M, 3, 1, 1), record=record,
                 seconds=time.perf_counter() - t0, views=lambda A_, t_, sel: view_averages(clf, idx[sel], A_[sel], t_[sel]),
                 halves=halves)
    return ab.run(clf, result, outdir, prm, classes=None, log=log, src=src, start=start, half_of=half_of)


def _init_volume(clf, init, rs: RandomStart) -> ab.Volume:
    """A given real map (any box) as the start's Volume on the projection matching's small box (_sgd_box), in projection units
    ((b / b0)^2, as abinitio's rebox)."""
    v = torch.as_tensor(np.asarray(init, np.float32) if not torch.is_tensor(init) else init).float()
    bs = _sgd_box(clf, schedule(clf.p.diameter_a, clf.box_a / clf.bmax, rs)[1])
    V = ab.Volume(bs, clf.dev)
    V.set_real(ab._to_box(v.to(clf.dev), bs, clf.dev) * (bs / v.shape[0]) ** 2)
    return V


# ---------------------------------------------------------------------------------------------------------- symmetry route
SYM_ROUTES = ("auto", "direct", "c1_then_global")
C1_STAGE_DIR = "c1_stage"   # run_c1_then_global: the C1 ab initio's files (its map.mrc, symmetrized.mrc, summary.json), a
                            # subfolder of the job (not indexed as one of the job's maps: mapcatalog reads maps/)
ROUTE_FRAME_RES = 12.0      # ... the resolution symalign looks for the group's axes in the C1 map at (as the panel's arm C)
ROUTE_MIN_GAP = 0.02        # ... the axes hold for the route only when each beats its control (symalign.holds) by at least this
                            # much in correlation and the control is not a cylinder's (symalign.cylindrical): a featureless
                            # shell scores ~1.000 at every angle and passed holds' relative margin (C4 / D2 shells, control
                            # 0.9997). On the ab initio panel every C1 map whose axes held had gaps of 0.034 (10444, C8) to
                            # 0.44; the direct route's symmetry test uses the same 0.02 (SYM_SHOWN_MARGIN)


def route_frame_holds(info: dict) -> bool:
    """Whether a sym_frame record's axes hold for run_c1_then_global: symalign.holds, a control that is not a
    cylinder's, and every axis (the n-fold, a Dn's perpendicular 2-fold) at least ROUTE_MIN_GAP above its control."""
    from . import symalign
    if not info.get("scores") or not symalign.holds(info) or symalign.cylindrical(info):
        return False
    r = symalign._raw(info)
    for a, c in ((r.get("n_fold"), r.get("control")), (r.get("two_fold"), r.get("two_fold_median"))):
        if a is None or c is None or a != a or c != c:
            continue
        if float(a) - float(c) < ROUTE_MIN_GAP:
            return False
    return True


def framed_group(sym: str) -> bool:
    """Whether symalign finds the frame of sym in a map: Cn / Dn with n >= 2 (not C1, T, O, I)."""
    from . import symalign
    try:
        kind, n = symalign.parse(str(sym))
    except ValueError:
        return False
    return n >= 2


def sym_route_of(route: str, sym: str, n_models: int = 1, start: str = "particles") -> str:
    """InitialModelSettings.sym_route for this job: "direct" or "c1_then_global". auto = c1_then_global for a Cn / Dn group
    (n >= 2) on the particle start with one model, direct otherwise (C1; T / O / I, whose frames symalign does not find;
    the class start; several models). A route asked for by name where it cannot run is refused (ValueError)."""
    r = str(route or "auto").lower()
    if r not in SYM_ROUTES:
        raise ValueError(f"sym_route {route!r}: auto, direct or c1_then_global")
    can = framed_group(sym) and int(n_models) <= 1 and str(start) == "particles"
    if r == "auto":
        return "c1_then_global" if can else "direct"
    if r == "c1_then_global" and not can:
        why = (f"{sym}: its frame is found only for Cn / Dn (n >= 2)" if not framed_group(sym) else
               "it is for one model (n_models 1)" if int(n_models) > 1 else "it is for the particle start (start particles)")
        raise ValueError(f"sym_route c1_then_global: {why}; use sym_route direct")
    return r


def run_c1_then_global(clf, outdir: str, prm: ab.AbinitioParams, rs: RandomStart, rs_c1: RandomStart | None = None,
                       dedup=None, log=print, src=None, half_of=None, direct_if_weak: bool = False) -> dict:
    """InitialModel sym_route c1_then_global (a Cn / Dn group, one model): the whole ab initio in C1 first (run_particles in
    C1, its files in outdir/C1_STAGE_DIR), then the group's frame found in that C1 map (symalign.sym_frame at
    ROUTE_FRAME_RES), the map turned into it and symmetrised (voltools.symmetrize_map), and every particle searched over
    all orientations and shifts against that map with the group imposed, then refined in the group (run_particles with
    init: the band's placement and refinement). The C1 stage's poses are not carried over: the second stage searches
    afresh. A frame that does not hold (symalign.holds) is still used - the group the user stated is imposed in the best
    frame found - and the summary warns. direct_if_weak (sym_route auto): when the frame does not hold, the second stage is
    the direct route instead (run_particles with the group from a random start: the projection matching's C1 stage, its
    map in the group's frame, the projection matching continued with the group; on the C1 stage's particles) - a C1
    map without the group's axes is a poor start for the search (streptavidin re-centred picks, EMPIAR-10641: the C1 run's
    map 0.39 against the deposited map, the search from it 0.50, the direct route right on one of two seeds). Summary:
    run_particles' of the second stage, seconds_total of both, and sym_route = {route (the one that made the map),
    frame scores, holds, symmetrised cc per operator, stage times, the C1 stage's resolution}."""
    import dataclasses

    from . import symalign, voltools
    from .maputil import read_mrc, write_mrc
    sym = str(prm.sym).upper()
    c1dir = os.path.join(outdir, C1_STAGE_DIR)
    os.makedirs(c1dir, exist_ok=True)
    log(f"[3d] {sym} by the route c1_then_global: the ab initio in C1 first, then its map put in the {sym} frame and "
        f"symmetrised, and every particle searched over all orientations in it with {sym} imposed")
    t0 = time.perf_counter()
    s1 = run_particles(clf, c1dir, dataclasses.replace(prm, sym="C1"), rs_c1 or rs, dedup=dedup, log=log,
                       half_of=half_of)
    t_c1 = time.perf_counter() - t0
    with np.load(os.path.join(c1dir, "poses.npz")) as f_:
        idx = torch.as_tensor(np.asarray(f_["idx"], np.int64))
    os.remove(os.path.join(c1dir, "poses.npz"))             # (the C1 poses are not used again; the map is)
    v1, apix1 = read_mrc(os.path.join(c1dir, "map.mrc"))
    v1 = np.asarray(v1, np.float32)
    # the group's axes through the box centre first (symalign.symmetry_centre, as Refine3D's symmetry check): a C1 map
    # centred off its symmetry centre loses its 2-folds in the frame search (a D2 map moved by 4 voxels failed)
    c_sym, c_info = symalign.symmetry_centre(v1, float(apix1), sym, res_a=ROUTE_FRAME_RES, log=log)
    centre_a = None
    if c_info.get("moved"):
        v1t, c_a = symalign.move_to_centre(torch.as_tensor(v1), c_sym, float(apix1))
        v1 = np.asarray(v1t.float().cpu() if torch.is_tensor(v1t) else v1t, np.float32)
        centre_a = [round(float(x), 2) for x in (c_a.tolist() if torch.is_tensor(c_a) else c_a)]
        log(f"[3d] the C1 map's {sym} symmetry centre was {centre_a} A from the box centre: the map moved there before "
            f"its axes were looked for")
    R, info = symalign.sym_frame(v1, float(apix1), sym, res_a=ROUTE_FRAME_RES, log=log)
    ok = route_frame_holds(info)
    vf, _ = symalign.apply_frame(v1, torch.eye(3)[None], R)
    vs, ccs = voltools.symmetrize_map(vf.float().cpu(), sym)
    vs = vs.float().cpu()
    write_mrc(os.path.join(c1dir, "symmetrized.mrc"), vs.numpy(), float(apix1))
    log(f"[3d] the C1 map in the {sym} frame ({'axes hold' if ok else 'axes do NOT hold'}: "
        + ", ".join(f"{k} {v}" for k, v in (info.get("scores") or {}).items())
        + f"); symmetrised, operator cc {', '.join(f'{c:.3f}' for c in ccs[1:])}")
    t1 = time.perf_counter()
    direct = direct_if_weak and not ok
    if direct:
        log(f"[3d] the {sym} axes do not hold in the C1 map: the map is made by the direct route instead (the projection "
            f"matching from a random start with {sym} imposed after its C1 stage), on the same {len(idx):,} particles")
        summ = run_particles(clf, outdir, prm, rs, idx=idx, dedup=dedup, log=log, src=src, half_of=half_of)
    else:
        summ = run_particles(clf, outdir, prm, rs, idx=idx, dedup=dedup, log=log, src=src, half_of=half_of, init=vs)
    t_g = time.perf_counter() - t1
    failed = [] if ok else (symalign.failed_axes(info) or ["a margin of " + str(ROUTE_MIN_GAP) + " over the controls"])
    route = dict(route="direct" if direct else "c1_then_global", c1_stage=True, frame_res_a=ROUTE_FRAME_RES, frame_holds=ok,
                 frame_scores=info.get("scores") or {}, frame_failed=failed,
                 frame_rotation_deg=info.get("rotation_deg"), frame_notes=list(info.get("warnings") or []),
                 symmetry_centre_a=centre_a, symmetrized_cc=[round(float(c), 4) for c in ccs],
                 c1_resolution_a=s1.get("resolution_a"), c1_particles=s1.get("particles"),
                 c1_starts=s1.get("starts"), c1_map=os.path.join(C1_STAGE_DIR, "map.mrc"),
                 symmetrized_map=os.path.join(C1_STAGE_DIR, "symmetrized.mrc"),
                 seconds_c1=round(t_c1, 1), seconds_group=round(t_g, 1))
    if not ok:
        how = (f"{sym} was imposed by the direct route (the projection matching continued with {sym})" if direct else
               f"{sym} was imposed in the best frame found")
        route["warning"] = (f"the C1 map does not show the {sym} you chose clearly (symmetry axes "
                            f"{', '.join(failed) or 'not found'}): {how}. Check the map: the particle may not have this "
                            f"symmetry, or junk in the particles smears the C1 map")
        log(f"[3d] warning: {route['warning']}")
    summ["sym_route"] = route
    summ["seconds_total"] = round(float(summ.get("seconds_total") or 0) + t_c1, 1)
    return summ
