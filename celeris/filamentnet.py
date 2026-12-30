# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FilamentNet job: filaments found by a network trained on filaments you trust, traced along its probability map.

Training (positive-unlabelled, as DeepPick): the positives are the axes of filaments you trust - drawn by hand (a
FilamentPick job), traced (a filament Pick job), or the segments of a 2D selection / refinement. A small U-Net
(FilamentUNet: three poolings, receptive field ~5 widths) on the micrograph binned to width / 16 per pixel,
phase-flipped (deeppick.prepare), gives P(filament axis) per pixel. Labels are drawn on the fly (label_maps) on random
crops turned by any angle and mirrored, some with a second crop added (P_CROSS crossing at any angle, P_SIDE a filament
1 - 1.5 widths beside the first: bundles), from the filaments as line segments: within POS_FRAC x width of a trusted
axis positive, up to IGNORE_FRAC x width left out, the body beyond it to NEG_FRAC x width negative; the bar tracer's
other filaments on the training micrographs (neither trusted nor rejected) left out within NEG_FRAC x width -
unlabelled, they taught the first network that the filaments nobody marked, crossing and bundled ones among them, are
background; every other pixel is unlabelled (it may hold a filament nobody drew). Optionally the bar tracer's confident
filaments (filament.filament_candidates, score >= trace_score) on other micrographs are positives too. Loss: the
non-negative PU risk (deeppick.pu_loss) for a class prior pi = PRIOR_FACTOR x the trusted share (the unlabelled
positives: filaments neither marked nor traced), + the known
negatives' logistic loss. pi is in effect the weight of a trusted pixel against an unlabelled one, and the trusted
pixels are not among the unlabelled ones, so the risk only ties the background's level to the logit on the trusted
axes (E_u[l(-f)] = pi E_p[l(-f)]): too large a pi raises the background, too small a one - with filaments nobody
marked in the unlabelled area - lowers the probability on every filament. The trained network is therefore checked on
its training micrographs (training_check) and trained again at a larger prior when it misses its own filaments
(train_checked, PRIOR_LADDER); the job warns when no prior passes. The network can also have N_ORIENT direction channels (channel k: an axis running at k x 180
/ N_ORIENT deg; label_maps / direction_maps / load_net handle them), but on TMV 12 channels did not learn direction:
with the other directions unlabelled every channel fired on every filament, with them negative (weighted as the
positives, or 1) every channel went to ~0.02 - so one channel, and the orientation comes from the tracing below.

Picking: P = the network's probabilities (with direction channels, each tracing angle sees its own: direction_maps),
averaged along lines (each half of a two-width line on its own, the
smaller kept, as the bar tracer does) at 36 angles, and traced by filament.trace_stack - the bar's direction-following,
orientation-resolved tracer: a crossing filament at another angle is its own seed and its own trace, each filament keeps
its id through the overlap, a filament beside another is traced on its own - with ends continued while a half-width line
still sees the axis and cut back where the trace's probability falls under TRIM_FRAC of its median.
Segments every step_a along each trace; a segment's score is its filament's median line-mean probability (seg_score its
own), so the threshold keeps or drops whole filaments; seeds go down to candidate_seed(threshold) (half of it, >=
LOW_P), so filaments under the threshold are stored too and the page's threshold moves both ways. Candidates are stored as a Pick job's (picks table with the
filament columns), so the Pick page's threshold, Apply to all (pipeline.rethreshold), ReviewPicks / FilamentPick and
Extract work on them unchanged. The probability map (data/NNN/prob/<stem>.png, P x 255 at the network's binning) and a
direction picture (.dir.png: hue = direction, brightness = P) are saved per micrograph for the job's page (its
Probability / Overlay / Direction views); map_png makes them for older jobs on demand.

    fn = filamentnet_job(project, micrographs=2, positives=45, s=FilamentNetSettings())
    run_filamentnet(project, fn)

TMV (EMPIAR-13339; scripts/filament_eval.py on the 236 micrographs not trained on, vs the 10,948 segments of a 2.32 A
helical refinement made from the old bar tracer's picks, within half a 28 A step; --checked: 58 filaments checked by
eye on 17 micrographs with crossings and bundles): trained on 26 filaments drawn on 6 micrographs (a FilamentPick job) +
the tracer's confident filaments on 12 more, the first network (one channel, tracer filaments unlabelled) recall 0.90,
checked 0.66 - it called most filaments beside or crossing a trusted one background; this one recall 0.96,
checked recall 0.94 / precision 0.94, all 7 X crossings found (the bar tracer: 0.99, checked 0.91 / 0.97), 0.05 s per
micrograph. Training varies: the same settings gave checked recall 0.88 - 0.96 over runs. Tried: the whole filament as positive (no negative band) - a wide band, recall 0.87 / segments off-centre;
4-width lines - 0.86 at 0.3; 3-width lines - checked 0.94 vs 0.95; prior 1.5 x the trusted share with the tracer's
filaments left out - P high everywhere (222k segments).

Evaluation of the training (TMV rebuilt on another machine: 242 micrographs, truth = 13,186 refined segments from the
present tracer's picks - so recall of the tracer is 1 by construction and precision a lower bound, the tracer's
0.66 -, trusted = that set's filaments on 6 micrographs, RTX 4500 Ada, 5 seeds; recall / precision vs the refined set,
checked recall / precision, X crossings found of 7). 21 filaments on micrographs holding no others: trace_positives
on, before (float16, one training) 0.862 / 0.584, 0.882 / 0.939, 5.0, now 0.892 / 0.572, 0.923 / 0.936, 6.6;
trace_positives off, before (prior 1.5, 3 seeds) 0.921 / 0.064, 0.958 / 0.248, now 0.902 / 0.521, 0.946 / 0.920, 7.0;
the bar tracer 1 / 0.658, 0.921 / 0.960, 7. 23 filaments on micrographs that hold unmarked ones: PRIOR_LADDER's
comment. Neither mode is better than the other on both sets, and the bar tracer has the higher checked precision:
trace_positives stays on. Tried and dropped (same data): a larger weight on the positives alone (precision 0.21 -
0.34), no PU correction (hand mode: 81k segments), the body negatives weighted per pixel as the positives (5 - 58 %
of the background above the threshold), 2000 steps (precision 0.21 - 0.58), prior factor 0.05 or 0.02 with
trace_positives on (recall 0.899 / 0.864 against 0.892), thresholds 0.2 - 0.5 (0.3: 0.904 / 0.564; 0.4: 0.898 /
0.580).

Second evaluation of the training (the same rebuilt set and conventions; one LSF job of 5 seeds per arm, ~300 trainings).
What a marked micrograph's unlabelled area holds decides the result, and three things were changed. (1) Every
filament candidate that is not trusted is left out of the loss: the tracer's candidates before its keep rules, a
generous second tracing (leave_out_candidates: short pieces, pieces at the edges), the stored candidates of the
picking job behind the trusted filaments (source_candidates). (2) With trace_positives off, half of the crops come
from micrographs without trusted filaments (BACKGROUND_CROPS): a network trained on the marked micrographs alone was
clean on them and marked background elsewhere in 3 of 10 seeds. (3) The check after training counts micrographs it
was not trained on, calls a network low under 5/3 of the threshold on its trusted axes (AXIS_MARGIN: such networks
lose filaments), tries a smaller prior when the first marks the background and up to two priors between a low and a
background one. 21 filaments,
before (5 seeds) -> now (10 seeds): trace_positives on 0.878 / 0.561, 0.890 / 0.926, 5.2 -> 0.889 / 0.580, 0.911 /
0.941, 6.2 (ranges of recall 0.832 - 0.913 -> 0.858 - 0.917); off 0.903 / 0.494, 0.946 / 0.899, 6.8 (precision
0.347 - 0.581) -> 0.910 / 0.572, 0.932 / 0.940, 6.5 (0.542 - 0.599). 23 filaments on 6 other micrographs, whose first trainings
end low on the trusted axes whatever is left out (1 - 6 trainings by the ladder): trace_positives on 0.812 / 0.591,
0.709 / 0.935, 3.2 -> 0.886 / 0.571, 0.923 / 0.923, 6.9 (8 seeds, checked recall 0.500 - 0.925 -> 0.876 - 0.942); off
0.684 / 0.603, 0.688 / 0.941, 4.0 -> recall 0.37 - 0.91, checked 0.38 - 0.95 over 10 runs (no better: hand mode on
this set stays a lottery; the job's warnings name the weak networks). A refined set's filaments on 6 micrographs
taken at random as the trusted ones: trace_positives on 0.897 / 0.476 (7 runs, two marking the background: 47k and
85k segments, caught only on the micrographs not trained on) -> 0.860 / 0.584, 0.861 / 0.929, 5.0 (5 seeds, none);
off 0.882 / 0.588, 0.908 / 0.938, 6.0.
Tried and dropped: a band of 1 - 1.5 widths along the micrographs' edges left out of the loss (LEAVE_OUT_SEED_Z's
comment), a check of the picks on the training micrographs (the runs that marked background elsewhere had 0.93 -
0.99 of their picks there on trusted filaments), the generous tracing without the background micrographs in hand
mode (recall 0.875, checked 0.871). A training is not the same twice on a GPU: one seed and one training set
(hand mode as it was) gave 20.7k and 33.7k segments in two runs (why was not traced), so arms are compared over
seeds, never run by run. Projects 044 / 070 of the first paragraphs no longer exist.
"""
from __future__ import annotations

import dataclasses
import math
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pathmap
from . import filament as fl
from . import gpu
from . import picking as pk
from .jobspec import params_of, settings_of
from .project import SET_JOBS, Job, Project, logged, on_job_gpu

SEED_P, LOW_P, EXT_P = 0.5, 0.15, 0.3     # line-mean probability: seeds, followed while, ends continued while
CANDIDATE_FRAC = 0.5      # a job's candidates are seeded down to max(LOW_P, this x its threshold) (never above SEED_P):
                          # filaments under the threshold are kept as candidates, so the page's threshold can go down
                          # as well as up on the same job. Seeds are traced strongest first and the weaker-trace rules
                          # (shadows, overlaps) drop only the weaker trace, so the filaments kept at the threshold are
                          # traced as before (tests/test_filamentnet_threshold.py); the follow / end levels stay tied to
                          # the threshold the job ran with.


def candidate_seed(threshold: float) -> float:
    """The seed level of a job's candidates at this threshold (CANDIDATE_FRAC)."""
    return min(SEED_P, float(threshold), max(LOW_P, CANDIDATE_FRAC * float(threshold)))
LINE_WIDTHS = 2.0                         # the tracing line's length (x width; each half scored on its own)
TRIM_FRAC = 0.5                           # trace ends cut back to where their score reaches this x its median
POS_FRAC, IGNORE_FRAC, NEG_FRAC = 0.15, 0.3, 0.6   # x width from a labelled axis: positive, left out, negative (the
                                          # filament's body beside its axis: the axis is known to be elsewhere)
N_ORIENT = 1                              # direction channels (15 deg apart with 12; tried: see the module docstring)
POS_DEG, IGN_DEG = 9.0, 20.0              # an axis is positive in the channels within POS_DEG of its direction, left
                                          # out of those within IGN_DEG
P_CROSS, P_SIDE = 0.3, 0.15               # training crops with a second crop added: crossing / running beside
PRIOR_FACTOR = 0.15                       # PU prior: this x the trusted share - the filaments nobody marked nor traced
                                          # (the tracer's are left out), a small share; with 1.5 (the first jobs: 1.3,
                                          # the tracer's filaments unlabelled) TMV's background turned filament (222k
                                          # segments)
PRIOR_FACTOR_HAND = 0.05                  # ... with trace_positives off, where the trusted share is larger (5 - 8 %
                                          # of the pixels on TMV). 1.5 in the first jobs ("simulated: 0.15 found
                                          # nothing" - of a micrograph with an unmarked filament counted as
                                          # unlabelled; the tracer's other filaments are now left out there too, and
                                          # the ladder below raises the prior when it is too small).
                                          # TMV, 21 filaments marked on 6 micrographs that hold no others, 5 seeds
                                          # (segments; precision vs a refined set; checked recall / precision): 1.5 ->
                                          # 196k - 217k, 0.06, 0.96 / 0.25 (P high on the background: pi 0.12); 0.5 ->
                                          # 0.07, 0.95 / 0.28; 0.15 -> 0.42 (one seed 0.08), 0.93 / 0.75; 0.05 -> 20k
                                          # - 35k, 0.52 (one seed 0.33), 0.95 / 0.92, all 7 X crossings in every run
PRIOR_LADDER = (1.0, 4.0, 16.0, 64.0)     # x the prior factor: the training is repeated with the next larger prior
                                          # while the network is low on its own trusted axes (check_verdict, AXIS_MARGIN;
                                          # under the threshold itself in the numbers below: the first rule), and
                                          # stops at the first prior that passes or marks the background (then up to
                                          # BETWEEN_TRIES priors between the last two; once, in the numbers below).
                                          # TMV, 23 filaments marked on 6
                                          # micrographs that hold unmarked ones (segments on 242 micrographs; recall vs
                                          # a refined set; checked recall / precision): one training, trace_positives
                                          # on 0 - 14k, 0.00 - 0.59 (5 runs), off 13 - 100k, 0.00 - 0.64 (8 runs);
                                          # with the ladder on 18k - 19k, 0.81 - 0.88, 0.70 - 0.91 / 0.93 - 0.95 (3
                                          # runs, prior x 4 or x 8; X crossings found 6, 4, 0 of 7), off 18k - 21k,
                                          # 0.82 - 0.89, 0.78 - 0.91 / 0.86 - 0.96 (5 runs, x 4 or x 16; X 4 - 7).
                                          # Where the first prior passes (the 21-filament set, 10 runs; simulated at
                                          # 400 steps, 10 seeds) nothing is trained twice; the simulated test at 1000
                                          # steps needs x 1 - x 64 (7 seeds: recall 0.79 - 0.94; one training at any
                                          # prior to 1.5 x the share: below 0.8 in 4 of 5)


LEAVE_OUT_SEED_Z = 3.5                    # leave_out_candidates: the generous tracing whose filaments are left out of
LEAVE_OUT_MIN_WIDTHS = 1.5                # the loss on every training micrograph (never trusted) - seeds from this
                                          # robust z (the tracer's own: 5), traces from this many widths (3), up to the
                                          # micrograph's edge (half a width inside). On the six TMV micrographs of a
                                          # 23-filament set it follows the eight pieces nobody marked (pieces entering
                                          # at an edge, a stub, a filament beside a junction; z 4.0 - 7.7), none of
                                          # which the tracer's own rules give, and ~3 noise traces a micrograph.
                                          # TMV, 21 filaments, 5 seeds (recall / precision vs a refined set, checked
                                          # recall / precision, X crossings of 7): trace_positives on 0.878 / 0.561,
                                          # 0.890 / 0.926, 5.2 -> 0.893 / 0.588, 0.916 / 0.944, 6.6; off, only with
                                          # the background micrographs below (alone 0.875 / 0.598, 0.871 / 0.945, 5.6
                                          # against 0.903 / 0.494, 0.946 / 0.899, 6.8). A band along the edges left
                                          # out instead (1 width; tried first) did not cover those pieces: the
                                          # 23-filament set recall 0.79 / 0.85 (on / off) against 0.81 / 0.68, the
                                          # 21-filament set 0.86 / 0.87 against 0.88 / 0.90. 0: off
BACKGROUND_CROPS = 0.5                    # trace_positives off: this share of the training crops comes from up to
                                          # trace_micrographs micrographs without trusted filaments, every candidate
                                          # on them left out of the loss (never trusted): background the marked
                                          # micrographs do not show. Without them a network trained on 6 marked
                                          # micrographs was clean there and marked background elsewhere: TMV, 21
                                          # filaments, 10 seeds, precision vs a refined set 0.19 - 0.38 in 3 (31k -
                                          # 62k segments where 20k are right; 0.54 - 0.58 in the others), with 5 -
                                          # 10 % of the training micrographs' unlabelled area above the threshold
                                          # against 1 - 5 %; with them 0.54 - 0.60 in 28 of 28 runs (recall 0.910,
                                          # checked 0.932 / 0.940, 6.5 X in the last 10). 0: off
HELDOUT_MICROGRAPHS = 10                  # micrographs not trained on, every candidate on them left out: the share of
                                          # their area at or above the threshold counts in the training check as the
                                          # training micrographs' does. TMV, hand mode as it was, 10 seeds:
                                          # precision 0.19 / 0.30 / 0.38 with 17 / 11 / 9 % there against 0.54 - 0.58
                                          # with 1 - 7 %, where the training micrographs' own share was 10 / 8 / 5 %
                                          # against 1 - 5 %; a refined set's filaments on 6 micrographs trusted,
                                          # trace_positives on: 16 and 24 % there against 7 and 13 % in the two runs
                                          # that marked the background (47k and 85k segments)
LEAVE_OUT_STORED = True                   # source_candidates: the stored candidates of the picking job the trusted
                                          # filaments come from are left out too. No difference measured (TMV, a
                                          # refined set's filaments on 6 micrographs trusted, trace_positives on, 4
                                          # and 3 seeds: recall 0.90 either way, precision 0.51 with and 0.43
                                          # without, one seed of each marking the background)


@dataclass
class FilamentNetSettings:
    filament_width_a: float = 0.0       # filament diameter (A); 0: the positives' picking job's
    filament_step_a: float = 0.0        # distance between segment centres along a filament (A); 0: the positives'
                                        # picking job's (or half the width)
    threshold: float = 0.3              # keep filaments whose median line-mean probability is >= this (the Pick page's
                                        # slider changes it later; the network's probabilities are not calibrated: TMV
                                        # recall vs a refined set 0.89 (0.86 - 0.92) at 0.3, ten seeds:
                                        # records/benchmarks/helical-guide-runs.md)
    network: int = 0                    # an earlier FilamentNet job whose trained network picks here (nothing trained;
                                        # positives empty): its width, step and contrast; 0: train on the positives
    trace_positives: bool = True        # also train on the bar tracer's confident filaments on other micrographs
    trace_score: float = 8.0            # ... those scoring >= this (robust z of the bar score; the tracer keeps >= 4)
    trace_micrographs: int = 20         # ... on at most this many micrographs without positives (trace_positives off:
                                        # this many micrographs without positives as background, every candidate on
                                        # them left out of the loss; 0: none)
    train_micrographs: int = 0          # use at most this many micrographs with positives (0: all)
    steps: int = 1000                   # training steps (8 crops of 128 px)
    max_mean: float = 3.0               # contamination filter (|local mean| in micrograph standard deviations)
    region_filter: bool = True          # traces cut where they lie on contamination of the micrograph's region map
                                        # (filament.cut_at_junk: the MotionCtf job's map, else made now), pieces shorter
                                        # than the tracer's minimum dropped. Off on stain (stain.DEFAULTS: the region
                                        # map has seen cryo-EM only)
    dark: bool = True                   # protein darker than the background (cryo)
    seed: int = 0                       # random seed of the training
    curate: int = 0                     # a Curate job: only the micrographs it accepts are picked
    gpus: str = "auto"                  # the GPU to use: "auto" or an index


UI = dict(
    name="Learned filament picking",
    blurb="Learns what your filaments look like from filaments you trust (drawn by hand, traced, or the segments of a "
          "good 2D selection) and traces them on every micrograph, through crossings, with boxes placed along each.",
    needs="Motion-corrected micrographs, and a job holding filaments you trust on some of them.",
    typical="When automatic tracing misses filaments or follows edges: draw a few filaments by hand (Pick filaments by "
            "hand) and train on them. Then extract as from a Pick job. A network trained once traces other "
            "micrographs without training again (Trained network from), also as the Live session's pick stage, where "
            "it traces each micrograph as it arrives.",
    inputs={"micrographs": dict(label="Micrographs", help="The motion-corrected, CTF-fitted micrographs to pick."),
            "positives": dict(label="Filaments you trust", help="Filaments drawn by hand, a filament Pick job, or "
                                                                 "segments of a 2D selection or refinement. Their "
                                                                 "micrographs are the training set: mark every "
                                                                 "filament on them, also short pieces at the edges "
                                                                 "(an unmarked filament is learned as background). "
                                                                 "Leave empty to "
                                                                 "trace with a network trained before (Trained "
                                                                 "network from).")},
    fields={
        "filament_width_a": dict(label="Filament width (Å)", help="The filament's diameter. 0: that of the job the "
                                 "trusted filaments came from.", level="basic", section=""),
        "filament_step_a": dict(label="Distance between segments (Å)", help="How far apart the boxes are along each "
                                "filament, usually a whole number of helical rises. 0: that of the trusted "
                                "filaments' job.", level="basic", section=""),
        "threshold": dict(label="Probability threshold", help="Keep filaments whose median probability along them (the "
                          "median over the filament of the line-mean probability) is at least this (0-1). "
                          "Change it later on the Pick page without picking again.",
                          level="basic", section=""),
        "network": dict(label="Trained network from", help="A finished Learned filament picking job whose network "
                        "traces here: its trained weights, filament width, segment distance and contrast. Nothing is "
                        "trained again and Filaments you trust stays empty: train once, then trace new micrographs (or "
                        "a Live session's, as they arrive) with it. 0: train here.", level="basic", section="",
                        job_types=("FilamentNet",)),
        "trace_positives": dict(label="Also learn from clear traced filaments", help="Trace the micrographs without "
                                "hand-drawn filaments with the automatic tracer and learn from its clearest "
                                "filaments too.", level="advanced", section="Training"),
        "trace_score": dict(label="Clear filament score", help="Traced filaments scoring at least this are used for "
                            "training (the tracer keeps 4 and up).", level="advanced", section="Training"),
        "trace_micrographs": dict(label="Traced micrographs", help="At most this many micrographs of traced "
                                  "filaments. Without learning from traced filaments: this many micrographs "
                                  "without trusted filaments give background, their traced filaments left out.",
                                  level="advanced", section="Training"),
        "train_micrographs": dict(label="Training micrographs", help="Use at most this many of the micrographs that "
                                  "hold trusted filaments. 0: all.", level="advanced", section="Training"),
        "steps": dict(label="Training steps", help="More steps fit the filaments more closely (and take longer).",
                      level="advanced", section="Training"),
        "max_mean": dict(label="Max. local mean", help="Leave out segments in very dark or bright regions (thick ice, "
                         "carbon).", level="advanced", section="Picks"),
        "region_filter": dict(label="Cut filaments at contamination", help="Cut each traced filament where it lies "
                              "on contamination (ice crystals, debris) in the micrograph's region map; pieces too short "
                              "to trace are dropped. Off for negative stain.", level="advanced", section="Picks"),
        "dark": dict(label="Dark filaments", help="Protein darker than the background (cryo-EM). Off for negative "
                     "stain.", level="advanced", section="Picks"),
        "curate": dict(label="Only curated micrographs", help="A Curate micrographs job: only the micrographs it "
                       "accepts are picked. 0: all micrographs.", level="advanced", section="Picking", job_types=SET_JOBS),
        "seed": dict(label="Random seed", help="Seed of the training's random choices.", level="advanced",
                     section="Other"),
        "gpus": dict(label="GPU", help="The GPU to use: auto (a free one) or its number.", level="advanced",
                     section="Other"),
    })


# ------------------------------------------------------------------------------------------------- the network
class _Conv(nn.Sequential):
    def __init__(self, i, o, d=1):
        super().__init__(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.BatchNorm2d(o), nn.LeakyReLU(0.1),
                         nn.Conv2d(o, o, 3, padding=d, dilation=d), nn.BatchNorm2d(o), nn.LeakyReLU(0.1))


class FilamentUNet(nn.Module):
    """n_out logits per pixel of the binned micrograph: a filament axis running at each of n_out directions (channel
    k: k x 180 / n_out deg, x = column, y = row down; 1: any direction, the first networks); three poolings, a dilated
    bottom: receptive field ~80 px (~5 widths at width / 16 per pixel), ~190k parameters."""

    def __init__(self, w: int = 16, n_out: int = 1):
        super().__init__()
        self.n_out = n_out
        self.e1, self.e2, self.e3 = _Conv(1, w), _Conv(w, 2 * w), _Conv(2 * w, 4 * w)
        self.b = _Conv(4 * w, 4 * w, 2)
        self.d3, self.d2, self.d1 = _Conv(8 * w, 2 * w), _Conv(4 * w, w), _Conv(2 * w, w)
        self.out = nn.Conv2d(w, n_out, 1)

    def forward(self, x):
        """(B, 1, h, w) -> (B, n_out, h, w) logits."""
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.b(F.max_pool2d(e3, 2))
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
        d3 = self.d3(torch.cat([up(b, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.out(d1)[:, :, :h, :w]


def load_net(path: str, dev) -> FilamentUNet:
    """A saved network (its number of direction channels from the weights: 1 for the first networks)."""
    from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
    sd = torch_load(path, map_location=dev)
    net = FilamentUNet(n_out=int(sd["out.weight"].shape[0])).to(dev)
    net.load_state_dict(sd)
    return net.eval()


def prepare(mic: torch.Tensor, apix: float, width_a: float, ctf=None, optics=None, dark: bool = True):
    """The network's input: binned to width / 16 per pixel, phase-flipped, band-passed, protein white, unit
    variance (deeppick.prepare with the filament width as the diameter): (image, pixel size)."""
    from .deeppick import prepare as dp_prepare
    return dp_prepare(mic, apix, width_a, ctf, optics, dark)


# ------------------------------------------------------------------------------------------------- labels
def _segments(lines_px: list, kind: int) -> np.ndarray:
    """Polylines (px) as segment rows (x0, y0, x1, y1, kind)."""
    rows = []
    for q in lines_px:
        q = np.asarray(q, np.float64).reshape(-1, 2)
        if len(q) < 2:
            continue
        rows.append(np.concatenate([q[:-1], q[1:], np.full((len(q) - 1, 1), kind)], 1))
    return np.concatenate(rows) if rows else np.zeros((0, 5))


def _simplify(q: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker: fewer segments for the label maps (tol px)."""
    if len(q) < 3:
        return q
    a, b = q[0], q[-1]
    ab = b - a
    n = np.linalg.norm(ab) + 1e-9
    d = np.abs(ab[0] * (q[:, 1] - a[1]) - ab[1] * (q[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] <= tol:
        return np.stack([a, b])
    return np.concatenate([_simplify(q[:i + 1], tol)[:-1], _simplify(q[i:], tol)])


def label_maps(segs: torch.Tensor, shape: tuple, width_px: float, n_out: int, chunk: int = 64, split: bool = False):
    """Labels of the pixels of a (h, w) grid from segment rows (n, 5: x0, y0, x1, y1, kind; px; kind 0 a trusted
    filament's axis, 1 a filament neither trusted nor rejected): (positive, ignored, negative), each (n_out, h, w)
    booleans. Positive in channel k: within POS_FRAC x width of a trusted axis running within POS_DEG of channel k's
    direction (with one channel: any direction); left out: the same axis at POS_DEG - IGN_DEG from it, the band out to
    IGNORE_FRAC x width around a trusted axis in its own channels, and NEG_FRAC x width around an untrusted one;
    negative: a trusted filament's body (IGNORE_FRAC - NEG_FRAC x width from its axis: no axis there), and the channels
    of a trusted axis' band whose direction is far from it (beyond IGN_DEG). Two filaments crossing are each positive
    in their own channel where they overlap. split: also the second kind of negatives alone (a fourth map)."""
    dev = segs.device
    h, w = shape
    yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                            torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    P = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
    inf = torch.full((h * w,), 1e9, device=dev)
    dpos, dign = inf.clone(), inf.clone()
    chan = torch.full((n_out, h * w), 1e9, device=dev)         # distance to a trusted axis in each channel's range
    side = torch.full((n_out, h * w), 1e9, device=dev)         # ... at a neighbouring direction
    da = 180.0 / n_out
    cen = torch.arange(n_out, device=dev, dtype=torch.float32) * da
    for i0 in range(0, len(segs), chunk):
        s = segs[i0:i0 + chunk]
        p0, d = s[:, None, 0:2], (s[:, 2:4] - s[:, 0:2])[:, None]
        L2 = (d * d).sum(-1).clamp_min(1e-9)
        t = (((P[None] - p0) * d).sum(-1) / L2).clamp(0, 1)
        dist = (P[None] - (p0 + t[..., None] * d)).norm(dim=-1)                # (n, h w)
        pos = s[:, 4] == 0
        if pos.any():
            dp = dist[pos]
            dpos = torch.minimum(dpos, dp.min(0).values)
            if n_out > 1:
                ang = torch.rad2deg(torch.atan2(d[pos, 0, 1], d[pos, 0, 0])) % 180
                diff = ((ang[:, None] - cen[None] + 90) % 180 - 90).abs()[..., None]   # (n_pos, n_out, 1)
                big = torch.tensor(1e9, device=dev)
                chan = torch.minimum(chan, torch.where(diff <= POS_DEG, dp[:, None], big).min(0).values)
                side = torch.minimum(side, torch.where((diff > POS_DEG) & (diff <= IGN_DEG), dp[:, None],
                                                       big).min(0).values)
        if (~pos).any():
            dign = torch.minimum(dign, dist[~pos].min(0).values)
    r_pos, r_ign, r_neg = POS_FRAC * width_px, IGNORE_FRAC * width_px, NEG_FRAC * width_px
    if n_out == 1:
        chan = dpos[None]
    pos = chan <= r_pos
    near = (dpos <= r_ign)[None]
    # on a trusted axis, the channels far from its direction (and from any other trusted axis there): negative - with
    # them unlabelled the PU risk let every channel fire on every filament (no direction learnt)
    negdir = near & (chan > r_ign) & (side > r_ign) & (dign > r_neg)[None]
    ign = ((side <= r_ign) | (near & ~negdir) | (dign <= r_neg)[None]) & ~pos
    body = ((dpos > r_ign) & (dpos <= r_neg) & (dign > r_neg))[None]
    neg = (negdir | body) & ~pos & ~ign
    out = pos.view(n_out, h, w), ign.view(n_out, h, w), neg.view(n_out, h, w)
    return out + ((negdir & neg).view(n_out, h, w),) if split else out


def labels(shape, lines_a: list, wa: float, width_a: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positive, ignored, negative) maps (any direction) of filament axes (polylines, A) on a (h, w) grid of wa A/px."""
    segs = torch.as_tensor(_segments([pk.xy_to_px(np.asarray(q, np.float64), wa) for q in lines_a], 0), dtype=torch.float32)
    p, i, n = label_maps(segs, shape, width_a / wa, 1)
    return p[0].numpy(), i[0].numpy(), n[0].numpy()


# ------------------------------------------------------------------------------------------------- training
class _Mic:
    """One training micrograph: the prepared image, its valid area, trusted / untrusted filaments as segments (px)."""

    def __init__(self, img: torch.Tensor, pos_lines: list, ign_lines: list, width_px: float):
        from . import picking as pk_
        self.img = img
        h, w = img.shape
        x0, x1, y0, y1 = pk_.valid_bounds(img)
        self.valid = torch.zeros(h, w, device=img.device)
        self.valid[y0:y1, x0:x1] = 1.0
        tol = 0.05 * width_px
        pos = [_simplify(np.asarray(q, np.float64), tol) for q in pos_lines if len(q) > 1]
        ign = [_simplify(np.asarray(q, np.float64), tol) for q in ign_lines if len(q) > 1]
        self.segs = torch.as_tensor(np.concatenate([_segments(pos, 0), _segments(ign, 1)]), dtype=torch.float32,
                                    device=img.device)
        self.pos = self.segs[self.segs[:, 4] == 0]
        L = (self.pos[:, 2:4] - self.pos[:, 0:2]).norm(dim=1)
        self.seg_w = (L / L.sum()).cpu() if len(L) else None
        self.length = float(L.sum()) if len(L) else 0.0

    def point(self, g: torch.Generator):
        """A random point on a trusted axis and the axis' direction there (rad), or None."""
        if self.seg_w is None:
            return None
        i = int(torch.multinomial(self.seg_w, 1, generator=g))
        s = self.pos[i].cpu().numpy()
        t = float(torch.rand(1, generator=g))
        p = s[0:2] + t * (s[2:4] - s[0:2])
        return p, math.atan2(s[3] - s[1], s[2] - s[0])


def _crop(m: _Mic, c, phi: float, C: int):
    """The C x C crop of a micrograph centred at c (px), turned by phi (rad; crop axes -> micrograph axes): image,
    valid mask, segment rows in crop pixels."""
    dev = m.img.device
    h, w = m.img.shape
    u = torch.arange(C, device=dev, dtype=torch.float32) - (C - 1) / 2
    uy, ux = torch.meshgrid(u, u, indexing="ij")
    cs, sn = math.cos(phi), math.sin(phi)
    x = c[0] + cs * ux - sn * uy
    y = c[1] + sn * ux + cs * uy
    grid = torch.stack([2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1], -1)[None]
    both = torch.stack([m.img, m.valid])[None]
    out = F.grid_sample(both, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    s = m.segs.clone()
    for k in (0, 2):                                   # micrograph -> crop: R(-phi) (x - c) + centre
        dx, dy = s[:, k] - c[0], s[:, k + 1] - c[1]
        s[:, k], s[:, k + 1] = cs * dx + sn * dy + (C - 1) / 2, -sn * dx + cs * dy + (C - 1) / 2
    lo, hi = -0.5 * C, 1.5 * C
    keep = ((s[:, [0, 2]] > lo).any(1) & (s[:, [0, 2]] < hi).any(1) & (s[:, [1, 3]] > lo).any(1)
            & (s[:, [1, 3]] < hi).any(1))
    return out[0], out[1] > 0.99, s[keep]


def _sample(mics: list, mw: torch.Tensor, g: torch.Generator, C: int, width_px: float, p_cross: float,
            p_side: float):
    """One training crop: a random micrograph, turned by a random angle and centred on a trusted filament (most
    often), maybe with a second crop added on top (p_cross: crossing at a random angle; p_side: a second filament
    running beside the first, 1 - 1.5 widths away - bundles), flipped at random. (image, valid, segment rows)."""
    rnd = lambda: float(torch.rand(1, generator=g))           # noqa: E731
    i = int(torch.multinomial(mw, 1, generator=g))
    m = mics[i]
    pt = m.point(g) if rnd() < 0.85 else None
    if pt is None:
        h, w = m.img.shape
        c, alpha = (rnd() * (w - 1), rnd() * (h - 1)), None
    else:
        off = (torch.rand(2, generator=g).numpy() - 0.5) * 0.5 * C
        c, alpha = pt[0] + off, pt[1]
    phi = rnd() * 2 * math.pi
    img, val, segs = _crop(m, c, phi, C)
    r = rnd()
    if r < p_cross + p_side:
        j = int(torch.multinomial(mw, 1, generator=g))
        pb = mics[j].point(g)
        if pb is not None:
            if r < p_cross or alpha is None:           # crossing: any angle, through the crop's middle part
                off = (torch.rand(2, generator=g).numpy() - 0.5) * 0.4 * C
                img2, val2, segs2 = _crop(mics[j], pb[0] + off, rnd() * 2 * math.pi, C)
            else:                                      # beside the first filament, at its direction (+- 5 deg)
                beta = alpha - phi + math.radians((rnd() - 0.5) * 10)     # first filament's direction in the crop
                phi2 = pb[1] - beta
                o = (1.0 + 0.5 * rnd()) * width_px * (1 if rnd() < 0.5 else -1)
                nb = np.array([-math.sin(beta), math.cos(beta)]) * o       # crop normal x offset
                rot = np.array([[math.cos(phi2), -math.sin(phi2)], [math.sin(phi2), math.cos(phi2)]])
                # the second crop's centre: so that its filament lies o across from the first one's crop line
                first = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
                u_first = np.array([(c - pt[0]) @ first[0], (c - pt[0]) @ first[1]])  # first point's line: crop
                # coordinates of the first filament's point are -u_first; put the second one's point at -u_first + nb
                img2, val2, segs2 = _crop(mics[j], pb[0] - rot @ (-u_first + nb), phi2, C)
            img = (img + img2) / math.sqrt(2.0)
            val = val & val2
            segs = torch.cat([segs, segs2])
    if rnd() < 0.5:                                    # mirrored
        img, val = img.flip(-1), val.flip(-1)
        segs = segs.clone()
        segs[:, 0], segs[:, 2] = (C - 1) - segs[:, 0], (C - 1) - segs[:, 2]
    return img, val, segs


def sample_weights(mics: list) -> torch.Tensor:
    """How often each training micrograph gives a crop: in proportion to its trusted filament length; micrographs
    without trusted filaments (background only: training_set) share BACKGROUND_CROPS of the crops."""
    mw = torch.tensor([m.length + 1.0 if m.seg_w is not None else 0.0 for m in mics], dtype=torch.float32)
    nb = sum(1 for m in mics if m.seg_w is None)
    if nb == len(mics):
        return torch.full((len(mics),), 1.0 / len(mics))
    mw = mw / mw.sum()
    if nb:
        b = BACKGROUND_CROPS
        mw = torch.where(mw > 0, mw * (1 - b), torch.full_like(mw, b / nb))
    return mw


def train(mics: list, width_px: float, pi: float, steps: int = 1000, batch: int = 8, crop: int = 128, seed: int = 0,
          log=print, n_out: int = N_ORIENT, p_cross: float = P_CROSS, p_side: float = P_SIDE) -> FilamentUNet:
    """Crops of the training micrographs (_Mic: images with trusted / untrusted filaments) turned by random angles
    and mirrored, some with a second crop added (crossings, filaments side by side), labelled on the fly
    (label_maps); non-negative PU risk over the positive and unlabelled channel-pixels + the logistic loss of the
    known negatives; Adam, cosine learning rate. In float32 on every device: the earlier code ran the network under
    float16 autocast on a GPU without scaling the loss, and the gradients of this loss (its positive term is weighted
    by pi, 0.002 - 0.02) lost precision as the training went on - one batch's gradient differed from the float32
    one by 2 % of its norm at the start and 12 % after 400 steps (0.2 % with the loss scaled). TMV (EMPIAR-13339, 236
    micrographs, 5 seeds, recall vs a refined set / checked recall): float16 0.862 / 0.882, float16 with the loss
    scaled 0.892 / 0.909, float32 0.888 / 0.905 at the default prior (the ranges overlap); at a third of the prior
    0.796 / 0.790 against 0.899 / 0.928 scaled. Float32 trains as fast (190k parameters, crops of 128 px) and a CPU
    run does the arithmetic of a GPU run."""
    from .deeppick import pu_loss
    dev = mics[0].img.device
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = FilamentUNet(n_out=n_out).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    crop = min(crop, *(min(m.img.shape) for m in mics))
    crop -= crop % 8
    mw = sample_weights(mics)
    t0 = time.perf_counter()
    net.train()
    for it in range(steps):
        xs, ps, us, ns, ds = [], [], [], [], []
        for _ in range(batch):
            img, val, segs = _sample(mics, mw, g, crop, width_px, p_cross, p_side)
            pos, ign, neg, ndir = label_maps(segs, (crop, crop), width_px, n_out, split=True)
            xs.append(img)
            ps.append(pos & val)
            us.append(val & ~pos & ~ign & ~neg)
            ns.append(neg & ~ndir & val)
            ds.append(ndir & val)
        x = torch.stack(xs)[:, None]
        p, u, nn_, nd = torch.stack(ps), torch.stack(us), torch.stack(ns), torch.stack(ds)
        logit = net(x)                                 # float32 on every device (see the docstring)
        loss, nrisk = pu_loss(logit, p, u, pi)
        if bool(nn_.any()):                            # (no trusted filament in the batch: no known negatives either)
            loss = loss + F.softplus(logit[nn_]).mean()
        # the other directions on a trusted axis: each weighted as a positive is (pi / number of positives), so
        # an axis pixel's right channel and its wrong ones count alike (weighted 1, they outweighed the positives
        # - pi ~ 0.006 - and the network called everything background)
        loss = loss + pi * F.softplus(logit[nd]).sum() / max(int(p.sum()), 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % max(1, steps // 5) == 0:
            log(f"[filamentnet] step {it + 1}/{steps}: loss {float(loss.detach()):.4f}, negative risk "
                f"{float(nrisk.detach()):.4f} ({time.perf_counter() - t0:.0f} s)")
    net.eval()
    return net


def class_prior(mics: list, width_px: float, n_out: int, factor: float = PRIOR_FACTOR) -> float:
    """The PU class prior: factor x the trusted share of the channel-pixels that are not left out or negative (some
    of the unlabelled ones are filaments nobody marked), over the micrographs that hold trusted filaments."""
    n_pos = n_all = 0
    for m in mics:
        if m.seg_w is None:
            continue
        pos, ign, neg = label_maps(m.segs, tuple(m.img.shape), width_px, n_out)
        val = m.valid > 0.5
        n_pos += int((pos & val).sum())
        n_all += int((val & ~ign & ~neg).sum())
    return float(np.clip(factor * n_pos / max(n_all, 1), 1e-3, 0.5))


AXIS_MARGIN = 5.0 / 3.0                   # 'low': the median probability on the trusted axes under this x the
                                          # threshold (0.5 at 0.3). At the threshold itself (the rule before) half of
                                          # the trusted axes' pixels may lie under it, and such networks lose
                                          # filaments. TMV, 190 trainings of two trusted sets (checked recall, of 58
                                          # filaments checked by eye): 0.3 - 0.4 on the axes -> median 0.52, none of
                                          # 16 at 0.85 or more; 0.4 - 0.5 -> 0.69, 10 of 31; 0.5 - 0.6 -> 0.92, 23 of
                                          # 28; 0.6 - 0.8 -> 0.92, 33 of 41; from 0.8 -> 0.94, 66 of 66
BACKGROUND_SHARE = 0.15                   # a warning when more than this share of the unlabelled area of the training
                                          # micrographs is at or above the threshold (TMV: 0.01 - 0.05 in runs with
                                          # the precision of the bar tracer, the halo beside the filaments; 0.2 - 0.6
                                          # in runs that marked the background; simulated, class prior 0.15: 0.76;
                                          # 190 later trainings, precision vs a refined set where the tracer has
                                          # 0.66: under 0.5 in 1 of 114 below 5 %, 4 of 50 at 5 - 10 %, 5 of 21 at
                                          # 10 - 15 %, 5 of 5 above)


@torch.no_grad()
def training_check(net: "FilamentUNet", mics: list, width_px: float, threshold: float) -> dict:
    """What a trained network gives its own training micrographs: train_axis_p = the median probability on the
    trusted axes (the positive pixels of label_maps), train_background = the share of the unlabelled pixels at or
    above the threshold. The loss fixes neither (the relation E_u[l(-f)] = pi E_p[l(-f)] between the two is all it
    holds, and unmarked filaments on the training micrographs cap the first at about pi' m / (pi' m + u) for m marked
    and u unmarked pixels, pi' the prior factor). TMV, 23 filaments marked on 6 micrographs that also hold filaments
    nobody marked (pieces at the micrographs' edges, which the bar tracer does not trace either), one training at the
    first prior: 0.01 - 0.39 on the trusted axes, and 0 - 14,400 segments on 242 micrographs in 16 of 17 runs with
    or without trace_positives where another set of 6 gives 20,000 (the other one: 100,800 at precision 0.08).
    train_checked acts on it."""
    n_out = net.n_out
    on, hi, n = [], 0, 0
    for m in mics:
        pos, ign, neg = label_maps(m.segs, tuple(m.img.shape), width_px, n_out)
        val = (m.valid > 0.5)[None]
        P = probabilities(net, m.img)
        on.append(P[pos & val].float().cpu())
        u = val & ~pos & ~ign & ~neg
        hi += int((P[u] >= threshold).sum())
        n += int(u.sum())
    on = torch.cat(on) if on else torch.zeros(0)
    return dict(train_axis_p=round(float(on.median()), 3) if len(on) else None,
                train_background=round(hi / max(n, 1), 4))


def axis_level(threshold: float) -> float:
    """The median probability on the trusted axes below which a network is 'low' (AXIS_MARGIN x the threshold)."""
    return min(0.9, AXIS_MARGIN * float(threshold))


def background_of(check: dict) -> float:
    """The share of unmarked area at or above the threshold, on the training micrographs or on those not trained on
    (heldout_background), whichever is larger."""
    return max(check.get("train_background") or 0.0, check.get("heldout_background") or 0.0)


def check_verdict(check: dict, threshold: float) -> str:
    """A training_check in one word: 'background' (more than BACKGROUND_SHARE of the unlabelled area at or above the
    threshold - on the training micrographs or on those not trained on), 'low' (the trusted axes under
    axis_level(threshold)) or 'ok'."""
    if background_of(check) > BACKGROUND_SHARE:
        return "background"
    p = check.get("train_axis_p")
    return "low" if p is not None and p < axis_level(threshold) else "ok"


def kept_try(tries: list) -> int:
    """Which of the trainings of the prior ladder is kept (index; tries: training_check dicts with 'verdict'): the
    first that passed; else, of those with a clean background, the one with the highest probability on the trusted
    axes (the Pick page's threshold can still be lowered to it); else the one with the least background. (A
    background-marking network before a low one under the threshold was tried: TMV, 23 filaments, hand mode, one
    seed kept a network with 0.36 on its axes and 26 % of the background marked - 74.5k segments, precision 0.06,
    recall 0.37 -: a low network's few picks are the lesser harm.)"""
    for i, t in enumerate(tries):
        if t["verdict"] == "ok":
            return i
    low = [i for i, t in enumerate(tries) if t["verdict"] == "low"]
    if low:
        return max(low, key=lambda i: tries[i].get("train_axis_p") or 0.0)
    return min(range(len(tries)), key=lambda i: background_of(tries[i]))


BETWEEN_TRIES = 2                         # trainings between the largest prior that was low and the smallest that
                                          # marked the background (each at their geometric mean)
PRIOR_DOWN = 0.25                         # x the prior factor, tried once when the first training marks the background


def train_checked(mics: list, width_px: float, factor: float, steps: int, seed: int, threshold: float, log=print,
                  ladder: tuple = PRIOR_LADDER, held: list = (), **kw):
    """train() at the class prior factor x the trusted share, checked on the training micrographs (training_check;
    held: micrographs not trained on, whose marked share counts as background too) and repeated: at the next prior
    of the ladder while the trusted axes stay low (check_verdict), at PRIOR_DOWN x the prior when the first network
    marks the background, then up to BETWEEN_TRIES times between the largest low prior and the smallest that marks
    the background. Returns (network, its check + prior + prior_factor, the tries)."""
    tries, nets = [], []

    def one(f: float) -> str:
        pi = class_prior(mics, width_px, kw.get("n_out", N_ORIENT), f)
        if any(abs(pi - t["prior"]) < 1e-6 for t in tries):   # (the prior's bound reached: nothing new to try)
            return ""
        log(f"[filamentnet] class prior {pi:.4f} ({f:g} x the trusted share)")
        net = train(mics, width_px, pi, steps, seed=seed, log=log, **kw)
        c = dict(training_check(net, mics, width_px, threshold), prior=round(pi, 5), prior_factor=round(f, 4))
        if len(held):
            c["heldout_background"] = training_check(net, list(held), width_px, threshold)["train_background"]
        c["verdict"] = check_verdict(c, threshold)
        log(f"[filamentnet] on the training micrographs: probability on the trusted axes {c['train_axis_p']}, "
            f"{100 * c['train_background']:.1f} % of the unlabelled area at or above {threshold:g}"
            + (f" ({100 * c['heldout_background']:.1f} % on {len(held)} micrographs not trained on)" if len(held) else "")
            + f": {c['verdict']}")
        tries.append(c)
        nets.append(net)
        return c["verdict"]
    lo = hi = None                                          # the largest low prior factor, the smallest background one
    for n, k in enumerate(ladder):
        v = one(factor * k)
        if v == "low":
            lo = factor * k
            continue
        if v == "background":
            hi = factor * k
            if n == 0 and PRIOR_DOWN > 0:
                w = one(factor * PRIOR_DOWN)
                if w == "low":
                    lo = factor * PRIOR_DOWN
                elif w == "background":
                    hi = factor * PRIOR_DOWN
                else:
                    hi = None
        break
    for _ in range(BETWEEN_TRIES if lo is not None and hi is not None else 0):
        mid = math.sqrt(lo * hi)
        w = one(mid)
        if w == "low":
            lo = mid
        elif w == "background":
            hi = mid
        else:
            break
    i = kept_try(tries)
    if len(tries) > 1:
        log(f"[filamentnet] kept: the network trained at prior {tries[i]['prior']:.4f}")
    return nets[i], tries[i], tries


def training_warnings(check: dict, threshold: float) -> list:
    """The warnings of a training_check: the network misses its own training filaments at this threshold (or gives
    them less than axis_level: some will be missed), or marks the background."""
    out = []
    p, b = check.get("train_axis_p"), check.get("train_background")
    if b is not None:
        b = background_of(check)
    if p is not None and p < threshold:
        out.append(f"the network gives the filaments it was trained on a probability of {p:.2f} (median on their "
                   f"axes), below the threshold {threshold:g}: most filaments will be missed. Filaments left unmarked "
                   "on the micrographs you marked (also short pieces at the edges) are learned as background: mark "
                   "every filament there and train again, or try another random seed; lowering the threshold on the "
                   f"Pick page to about {max(0.5 * p, 0.01):.2g} shows what this network found")
    elif p is not None and p < axis_level(threshold):
        out.append(f"the network gives the filaments it was trained on a probability of {p:.2f} (median on their "
                   f"axes), little above the threshold {threshold:g}: weaker filaments will be missed. Train again "
                   "with another random seed or more marked filaments, or lower the threshold on the Pick page to "
                   f"about {max(0.5 * p, 0.01):.2g}")
    if b is not None and b > BACKGROUND_SHARE:
        out.append(f"the network gives {100 * b:.0f} % of the unmarked area of the micrographs it was checked on a "
                   f"probability above the threshold {threshold:g}: it marks background. Raise the threshold on the "
                   "Pick page, or train again with another random seed")
    return out


# ------------------------------------------------------------------------------------------------- picking
@torch.no_grad()
def probabilities(net: FilamentUNet, img: torch.Tensor) -> torch.Tensor:
    """P(filament axis) per direction channel at every pixel of a prepared micrograph: (n_out, h, w)."""
    return torch.sigmoid(net(img[None, None].float())[0].float())


@torch.no_grad()
def probability(net: FilamentUNet, img: torch.Tensor) -> torch.Tensor:
    """P(filament axis, any direction) at every pixel of a prepared micrograph: the largest over the channels."""
    return probabilities(net, img).max(0).values


def _correlate_each(imgs: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Each image (n, h, w) correlated with its own kernel (n, s, s) centred at s // 2, zero-padded (as
    filament._correlate)."""
    n, h, w = imgs.shape
    s = K.shape[-1]
    p = s // 2 + 1
    H, W = h + 2 * p, w + 2 * p
    big = torch.zeros(n, H, W, device=imgs.device, dtype=torch.float32)
    big[:, p:p + h, p:p + w] = imgs
    Kb = torch.zeros(n, H, W, device=imgs.device, dtype=torch.float32)
    Kb[:, :s, :s] = K
    Kb = torch.roll(Kb, (-(s // 2), -(s // 2)), dims=(-2, -1))
    out = torch.fft.irfft2(torch.fft.rfft2(big) * torch.fft.rfft2(Kb).conj(), s=(H, W))
    return out[:, p:p + h, p:p + w]


def direction_maps(P: torch.Tensor, angles: np.ndarray) -> torch.Tensor:
    """The probability map seen at each tracing angle: (n_angles, h, w) - with direction channels, the two channels
    whose directions bracket the angle, interpolated linearly; with one channel, that channel at every angle."""
    if P.dim() == 2:
        P = P[None]
    K = P.shape[0]
    if K == 1:
        return P.expand(len(angles), *P.shape[1:])
    t = np.asarray(angles, np.float64) / (180.0 / K)
    k0 = np.floor(t).astype(int) % K
    f = torch.as_tensor(t - np.floor(t), dtype=torch.float32, device=P.device)[:, None, None]
    i0 = torch.as_tensor(k0, device=P.device)
    return (1 - f) * P[i0] + f * P[(i0 + 1) % K]


def line_stack(P: torch.Tensor, wa: float, width_a: float, length_a: float, n_angles: int = 36,
               halves: bool = True) -> tuple[torch.Tensor, np.ndarray]:
    """Mean of P along lines (Gaussian across, sigma 1 px) of length_a at n_angles over 180 deg: (n_angles, h, w),
    angles. P: (h, w), or (n_out, h, w) direction channels - each angle's line then averages the channels of its own
    direction (direction_maps), so two filaments crossing at one pixel each keep their own score. halves: each half of
    the line on its own, the smaller kept."""
    dev = P.device
    L = length_a / wa
    size = int(2 * math.ceil(0.5 * L + 2) + 1)
    angles = np.arange(n_angles) * 180.0 / n_angles
    u, v = fl.kernel_axes(size, 1.0, angles, dev)         # (the same kernels on every device)
    base = torch.exp(-0.5 * v * v) * torch.sigmoid((0.5 * L - u.abs()) / 0.5)
    D = direction_maps(P, angles).contiguous() if P.dim() == 3 and P.shape[0] > 1 else None
    out = None
    for half in ((1, -1) if halves else (0,)):
        k = base * ((half * u >= 0).float() if half else 1.0)
        k = k / k.sum((1, 2), keepdim=True).clamp_min(1e-9)
        s = _correlate_each(D, k) if D is not None else fl._correlate(P if P.dim() == 2 else P[0], k)
        out = s if out is None else torch.minimum(out, s)
    return out, angles


def cuts_at_junk(project: Project, job) -> bool:
    """Whether a FilamentNet job cuts its traces at contamination: its region_filter, or for a job made before the
    setting, as a new job would be (stain.DEFAULTS: off on negative stain)."""
    from .pipeline_settings import is_stain
    if "region_filter" in job.params:
        return bool(job.params["region_filter"])
    return not is_stain(project, job)


def candidates(net: FilamentUNet, img: torch.Tensor, wa: float, width_a: float, step_a: float,
               threshold: float = 0.5, keep_maps: bool = False, edge_a: float | None = None,
               min_length_a: float | None = None, max_bend_deg: float = 20.0,
               line_widths: float = LINE_WIDTHS, mic: torch.Tensor | None = None, apix: float = 0.0,
               dark: bool = True, P: torch.Tensor | None = None, stats: dict | None = None, low: float = LOW_P,
               trim: float = TRIM_FRAC, straight: float | None = None, trim_own: bool = True,
               seed: float | None = None, regions=None) -> fl.FilamentCandidates:
    """Filaments traced on the network's probability maps (see the module docstring). mic, apix: the micrograph, for
    the edge test (filament.edge_image; without it the prepared image is used). P: the network's probabilities
    (probabilities(); computed when not given). stats: trace_stack's. seed: the seeds' level (None: min(SEED_P,
    threshold); a job passes candidate_seed(threshold): filaments under the threshold become candidates too). regions:
    the micrograph's region map: traces cut on contamination (filament.cut_at_junk; stats["junk"] gets its counts)."""
    if P is None:
        P = probabilities(net, img)
    S, angles = line_stack(P, wa, width_a, line_widths * width_a)
    E, _ = line_stack(P, wa, width_a, 0.5 * width_a, halves=False)
    Sn, En = S.cpu().numpy(), E.cpu().numpy()
    vx0, vx1, vy0, vy1 = pk.valid_bounds(img)
    ep = (0.5 * width_a if edge_a is None else edge_a) / wa
    bounds = (vx0 + ep, vx1 - 1 - ep, vy0 + ep, vy1 - 1 - ep)
    width_px, step_px = width_a / wa, max(1.0, 0.25 * width_a / wa)
    min_length_a = min_length_a if min_length_a is not None else max(2.0 * width_a, 2.0 * step_a)
    # (a threshold below the following or end levels is the tracer's too: seeds under `low` could never be followed)
    low = min(low, threshold)
    t_seed = min(SEED_P, threshold) if seed is None else min(SEED_P, threshold, float(seed))
    traces = fl.trace_stack(Sn, angles, width_px, step_px, t_seed, low, bounds, En, min(EXT_P, threshold),
                            max_bend_deg, min_length_a / wa, stats=stats, trim_frac=trim,
                            straight_tol=fl.STRAIGHT_TOL if straight is None else straight,
                            trim_stack=direction_maps(P, angles).cpu().numpy() if trim_own else None)
    origin: list = []
    traces = fl.cut_at_junk(traces, wa, regions, width_px, min_length_a / wa,
                            stats=stats.setdefault("junk", {}) if stats is not None else None, origin=origin)
    lp = fl.edge_image(mic, apix, img.shape, width_a, dark) if mic is not None else \
        fl._lowpass(img, wa, width_a / 8).cpu().numpy()
    edge = [fl.flank_asymmetry(lp, t, width_px, traces[:i] + traces[i + 1:]) for i, t in enumerate(traces)]
    work = dict(image=img.cpu().numpy(), score=P.max(0).values.cpu().numpy(), apix=wa) if keep_maps else {}
    return fl.candidates_from_traces(traces, Sn, angles, wa, step_a, img, width_a, edge, threshold,
                                     (low, t_seed), work, origin=origin)


# ------------------------------------------------------------------------------------------------ maps for the page
def orientation(P: torch.Tensor, S: torch.Tensor | None = None, angles: np.ndarray | None = None) -> torch.Tensor:
    """The filament direction at each pixel (deg, [0, 180)): the probability-weighted mean of the channels' directions
    (doubled angles), or with one channel the best angle of the line stack S."""
    if P.dim() == 3 and P.shape[0] > 1:
        K = P.shape[0]
        th = torch.arange(K, device=P.device, dtype=torch.float32) * (2 * math.pi / K)
        c = (P * th.cos()[:, None, None]).sum(0)
        s = (P * th.sin()[:, None, None]).sum(0)
        return torch.rad2deg(torch.atan2(s, c)) % 360 / 2
    a = torch.as_tensor(np.asarray(angles), dtype=torch.float32, device=S.device)
    return a[S.argmax(0)]


def map_images(P: torch.Tensor, theta: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """8-bit pictures of a micrograph's probability map: grey (h, w) = P, and colour (h, w, 3) = direction as hue
    (0 deg red, 60 green, 120 blue), P as brightness."""
    from matplotlib.colors import hsv_to_rgb
    p = (P.max(0).values if P.dim() == 3 else P).clamp(0, 1).cpu().numpy()
    hsv = np.stack([(theta.cpu().numpy() % 180) / 180.0, np.ones_like(p), np.clip(p / 0.8, 0, 1)], -1)
    return (p * 255 + 0.5).astype(np.uint8), (hsv_to_rgb(hsv) * 255 + 0.5).astype(np.uint8)


def _map_paths(job: Job, stem: str) -> tuple[str, str]:
    d = os.path.join(job.data_path, "prob")
    return os.path.join(d, stem + ".png"), os.path.join(d, stem + ".dir.png")


def save_maps(job: Job, stem: str, P: torch.Tensor, theta: torch.Tensor):
    """The probability map and the direction picture of one micrograph (data/NNN/prob/<stem>.png, .dir.png; binned
    as the network sees it: ~width / 16 per pixel, a few kB each) for the job's page."""
    from PIL import Image
    g, c = map_images(P, theta)
    pg, pc = _map_paths(job, stem)
    os.makedirs(os.path.dirname(pg), exist_ok=True)
    for a, p in ((g, pg), (c, pc)):
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        Image.fromarray(a).save(tmp, format="PNG", optimize=True)
        pathmap.replace(tmp, p)


_NETS: dict = {}
_MAP_LOCK = threading.Lock()


def map_png(project: Project, job, stem: str, kind: str = "prob") -> bytes:
    """The probability map ('prob') or direction picture ('dir') of one micrograph of a FilamentNet job, as PNG:
    saved by the job when it ran, else computed now (on the CPU: the dashboard's process) and kept in its data
    folder."""
    from .pipeline import _load_mic, optics_of
    job = project.job(job)
    if job.type != "FilamentNet":
        raise ValueError(f"{job.name} is not a learned filament picking job")
    pg, pc = _map_paths(job, os.path.basename(stem))
    path = pc if kind == "dir" else pg
    if not os.path.exists(path):
        from .access import refuse_in_viewer
        refuse_in_viewer("this micrograph's filament map")      # (it would be kept in the job's data folder)
        with _MAP_LOCK:
            if not os.path.exists(path):
                mv = project.movies()
                row = mv[mv["stem"] == stem]
                if not len(row):
                    raise KeyError(stem)
                wf = job.find("filamentnet.pt")
                if wf is None and job.params.get("network"):     # a job tracing with another job's network
                    tj = network_source(project, job)
                    wf = tj.find("filamentnet.pt") if tj is not None else None
                if wf is None:
                    raise ValueError(f"{job.name} has no trained network")
                dev = torch.device("cpu")
                key = (wf, os.path.getmtime(wf))
                if key not in _NETS:
                    _NETS.clear()
                    _NETS[key] = load_net(wf, dev)
                net = _NETS[key]
                mic_job = project.job(job.params["micrographs"])
                mic, apix, ctf = _load_mic(project, mic_job, int(row["id"].iloc[0]))
                width = float(job.params["filament_width_a"])
                img, wa = prepare(mic.to(dev), apix, width, ctf, optics_of(project, mic_job),
                                  bool(job.params.get("dark", True)))
                P = probabilities(net, img)
                S = None if P.shape[0] > 1 else line_stack(P, wa, width, LINE_WIDTHS * width)[0]
                save_maps(job, stem, P, orientation(P, S, np.arange(36) * 5.0))
    with open(path, "rb") as f:
        return f.read()


# ------------------------------------------------------------------------------------------------ the job
def _width_step(project: Project, pos_job: Job, s: FilamentNetSettings) -> tuple[float, float]:
    src = pos_job if pos_job.type in fl.FILAMENT_JOBS else project.ancestor(pos_job, fl.FILAMENT_JOBS)
    w = s.filament_width_a or (float(src.params.get("filament_width_a") or 0) if src is not None else 0.0)
    if not w > 0:
        raise ValueError("FilamentNet: set filament_width_a (the trusted filaments' job has none)")
    st = s.filament_step_a or (float(src.params.get("filament_step_a") or 0) if src is not None else 0.0) or 0.5 * w
    return float(w), float(st)


def network_source(project: Project, job) -> Job | None:
    """The FilamentNet job that trained the network `job` traces with: `job` itself when it trains one (filaments you
    trust given), else the job its `network` setting names, followed through jobs that themselves reuse another's
    network; None when there is none."""
    j, seen = project.job(job), set()
    while True:
        if j.id in seen:
            raise ValueError(f"{project.job(job).name}: its trained networks name each other in a loop")
        seen.add(j.id)
        m = int(j.params.get("network") or 0)
        if not m:
            return j if j.params.get("positives") else None
        j = project.job(m)
        if j.type != "FilamentNet":
            raise ValueError(f"{j.name} is a {j.type} job: a trained filament network comes from a FilamentNet job")


def reused_network(project: Project, src, need_weights: bool = True) -> dict:
    """What a job tracing with FilamentNet job `src`'s network takes from it (deeppick.reused_network's rules):
    {job, trained_by, path (filamentnet.pt; None before it has trained), threshold (src's as set on its page),
    filament_width_a, filament_step_a, dark}. need_weights: refuse a network not trained yet (the run; making the job
    needs the width only). The width is the network's: it sees the micrograph binned to width / 16."""
    src = project.job(src)
    tj = network_source(project, src)
    if tj is None:
        raise ValueError(f"{src.name} trains no network (no filaments you trust) and takes none from another job")
    path = tj.find("filamentnet.pt")
    if need_weights and not path:
        raise ValueError(f"{tj.name} ({tj.status}) has not trained its network yet: this job traces with it once it has")
    w = float(tj.params.get("filament_width_a") or 0)
    st = float(tj.params.get("filament_step_a") or 0)
    th = src.params.get("threshold")
    return dict(job=src.name, trained_by=tj.name, path=path, threshold=None if th is None else float(th),
                filament_width_a=w, filament_step_a=st or 0.5 * w, dark=bool(tj.params.get("dark", True)))


def filamentnet_job(project: Project, micrographs, positives=None, s: FilamentNetSettings | None = None,
                    label: str = "") -> Job:
    """The width and step are taken from the positives' job now when not set, so an Extract job made before this job
    runs has its box (Extract reads diameter_a / filament_width_a of the picking job). network (an earlier FilamentNet
    job, no positives): its network traces here untrained, at its width and contrast (another width or contrast is
    refused: the network sees the micrograph binned to width / 16); the segment distance may differ."""
    s = s or FilamentNetSettings()
    mj = project.job(micrographs)
    pj = project.job(positives) if positives else None
    cur = [project.job(s.curate)] if s.curate else []
    if int(s.network or 0):
        src = project.job(int(s.network))
        if src.type != "FilamentNet":
            raise ValueError(f"Trained network from: {src.name} is a {src.type} job, not a Learned filament picking "
                             f"(FilamentNet) job")
        if pj is not None:
            raise ValueError(f"filaments you trust and a trained network from {src.name} both given: the network is "
                             "used as it is (nothing is trained), so leave Filaments you trust empty - or Trained "
                             "network from at 0 to train a new one")
        net = reused_network(project, src, need_weights=False)
        w = net["filament_width_a"]
        if w > 0:
            if s.filament_width_a > 0 and abs(s.filament_width_a - w) > 0.01 * w:
                raise ValueError(f"{src.name}'s network was trained for a {w:g} Å filament: leave the filament width "
                                 f"at 0 (or {w:g})")
            if bool(s.dark) != net["dark"]:
                raise ValueError(f"{src.name}'s network was trained on {'dark' if net['dark'] else 'white'} "
                                 f"filaments: Dark filaments must be {'on' if net['dark'] else 'off'}")
            s = dataclasses.replace(s, filament_width_a=w, filament_step_a=s.filament_step_a or net["filament_step_a"])
        if not s.filament_width_a > 0:
            raise ValueError(f"{src.name} has no filament width yet: set filament_width_a")
        params = dict(params_of(s), network=src.id, micrographs=mj.id, positives=None, diameter_a=s.filament_width_a)
        return project.new_job("FilamentNet", params, [mj, src] + cur, label or f"net{src.id:03d}")
    if pj is None:
        raise ValueError("Learned filament picking needs filaments you trust (positives), or a network trained "
                         "before (network: an earlier Learned filament picking job)")
    from .scheduler import input_status
    if input_status(project).get(pj.id, pj.status) in ("failed", "cancelled"):     # (it will never finish: the job
        raise ValueError(f"filaments you trust: {pj.name} ended before it made anything - choose a job that holds "  # would
                         "filaments (a FilamentPick you have drawn, a Select of good 2D classes of segments)")  # fail)
    if pj.status == "running" and pj.params.get("live"):
        raise ValueError(f"filaments you trust: {pj.name} runs live and never finishes while the session runs - choose a "
                         "FilamentPick you have drawn or a Select of good 2D classes of segments")
    try:
        w, st = _width_step(project, pj, s)
        s = dataclasses.replace(s, filament_width_a=w, filament_step_a=st)
    except ValueError:
        w = 0.0
    params = dict(params_of(s), micrographs=mj.id, positives=pj.id, diameter_a=w or s.filament_width_a)
    return project.new_job("FilamentNet", params, [mj, pj] + cur, label or f"from{pj.id:03d}")


def _away_from(lines: list, from_lines: list, dist: float) -> list:
    """The parts of polylines (A) farther than dist from other polylines (pieces of >= 2 points)."""
    if not from_lines or not lines:
        return list(lines)
    from scipy.spatial import cKDTree
    pts = []
    for q in from_lines:
        q = np.asarray(q, np.float64)
        if len(q) > 1:
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            s = np.arange(0, d[-1] + 1e-9, 0.1 * dist)
            q = np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], 1)
        pts.append(q)
    tree = cKDTree(np.concatenate(pts))
    out = []
    for q in lines:
        q = np.asarray(q, np.float64)
        far = tree.query(q)[0] > dist
        for piece in np.split(q, np.flatnonzero(np.diff(far.astype(int)) != 0) + 1):
            if len(piece) > 1 and (tree.query(piece)[0] > dist).all():
                out.append(piece)
    return out


def leave_out_candidates(mic: torch.Tensor, apix: float, width: float, step: float, ctf=None, optics=None,
                         dark: bool = True) -> list:
    """Every filament a generous tracing of a micrograph finds, as polylines (A): seeds from LEAVE_OUT_SEED_Z,
    traces from LEAVE_OUT_MIN_WIDTHS widths, up to the micrograph's edge - short pieces, pieces at the edge and
    weak filaments, which the tracer's own rules (seeds at 5, three widths, half a width inside) do not give and
    which nobody marks either: to leave out of the loss, never to trust (some are noise). [] with LEAVE_OUT_SEED_Z 0."""
    if not LEAVE_OUT_SEED_Z > 0:
        return []
    c = fl.filament_candidates(mic, apix, width, step, ctf, optics, dark, threshold=LEAVE_OUT_SEED_Z,
                               seed_z=LEAVE_OUT_SEED_Z, min_length_a=LEAVE_OUT_MIN_WIDTHS * width, edge_a=0.0)
    out = []
    for f in np.unique(c.filament_id):
        q = c.filament_id == f
        out += fl.polylines(c.xy_a[q], c.filament_id[q], c.track_len_a[q], step)
    return out


def source_candidates(project: Project, pos_job: Job) -> dict:
    """movie id -> polylines (A) of every stored filament candidate - kept or not - of the picking job the trusted
    filaments come from: pos_job itself when it is a picking job, the traces a FilamentPick job started from, the
    picks of the extraction behind a 2D selection / refinement. {} when there is none (filaments drawn from
    nothing). Those that are not trusted are left out of the loss (training_set): the filaments of rejected classes,
    the ones under the picking threshold or failing its keep rules are filaments nobody rejected by looking."""
    seen, out = set(), {}
    j = pos_job
    for _ in range(4):
        if j is None or j.id in seen:
            break
        seen.add(j.id)
        if j.type in fl.FILAMENT_JOBS:
            try:
                for m, lines in fl.job_filaments(project, j, kept=False).items():
                    out.setdefault(m, []).extend(lines)
            except (ValueError, KeyError, OSError):
                pass
            nxt = j.params.get("traces") or (j.params.get("picks") if j.type == "ReviewPicks" else None)
        else:
            ex = j if j.type == "Extract" else project.ancestor(j, ("Extract",))
            nxt = ex.params.get("picks") if ex is not None else None
        try:
            j = project.job(int(nxt)) if nxt else None
        except (ValueError, TypeError, KeyError):
            j = None
    return out


def training_set(project: Project, mic_job: Job, pos_job: Job, s: FilamentNetSettings, width: float, step: float,
                 movies: list, dev, log=print, heldout: list | None = None) -> tuple[list, float, dict]:
    """The training micrographs (_Mic): those holding pos_job's filaments (trusted), every other filament candidate
    on them left out of the loss (the bar tracer's, kept or not; leave_out_candidates; source_candidates); with
    s.trace_positives up to s.trace_micrographs others where the tracer's filaments scoring >= s.trace_score are
    trusted (the other candidates left out), without it as many others with no trusted filament at all (background
    crops: BACKGROUND_CROPS; every candidate left out). heldout: a list that gets up to HELDOUT_MICROGRAPHS further
    micrographs, not trained on, every candidate on them left out (train_checked measures what the network marks
    where it was not trained). Returns (micrographs, A/px, counts)."""
    from .pipeline import _load_mic, optics_of
    optics = optics_of(project, mic_job)
    fils = fl.job_filaments(project, pos_job)
    stored = source_candidates(project, pos_job) if LEAVE_OUT_STORED else {}
    rng = np.random.default_rng(s.seed)
    hand = [m for m in movies if fils.get(m)]
    if not hand:
        raise ValueError(f"{pos_job.name} has no filaments on the micrographs of {mic_job.name}")
    if s.train_micrographs and len(hand) > s.train_micrographs:
        hand = sorted(rng.choice(hand, s.train_micrographs, replace=False).tolist())
    mics, n = [], dict(given_micrographs=0, training_filaments=0, untrusted_filaments=0)
    wa = None
    used = set(hand)

    def traced(mic, apix, ctf):
        """The bar tracer's filaments of a micrograph (A polylines), their scores, and whether each passes the
        tracer's keep rules (not an edge, no extreme local mean: only those can be trusted)."""
        c = fl.filament_candidates(mic, apix, width, step, ctf, optics, s.dark, threshold=s.trace_score)
        good = np.zeros(len(c.score), bool)
        good[fl.select(c, -np.inf)] = True
        k = np.arange(len(c.score))                     # (those failing the keep rules: left out, never trusted)
        if not len(k):
            return [], np.zeros(0), np.zeros(0, bool)
        lines, sc, ok = [], [], []
        for f in np.unique(c.filament_id[k]):
            for gd in (True, False):                    # (a filament's kept and dropped segments apart)
                q = k[(c.filament_id[k] == f) & (good[k] == gd)]
                if not len(q):
                    continue
                pieces = fl.polylines(c.xy_a[q], c.filament_id[q], c.track_len_a[q], step)
                lines += pieces
                sc += [float(c.score[q][0])] * len(pieces)
                ok += [gd] * len(pieces)
        return lines, np.asarray(sc), np.asarray(ok, bool)

    def loose(mic, apix, ctf):
        return leave_out_candidates(mic, apix, width, step, ctf, optics, s.dark)

    def add(pos_lines, mic, apix, ctf, others):
        nonlocal wa
        img, wa = prepare(mic, apix, width, ctf, optics, s.dark)
        # the tracer's other filaments on this micrograph are left out of the loss (neither trusted nor rejected:
        # unlabelled, the network learnt to call the filaments nobody marked - crossing ones, ones beside another -
        # background)
        ign = _away_from(others, pos_lines, 0.6 * width)
        mics.append(_Mic(img, [pk.xy_to_px(q, wa) for q in pos_lines], [pk.xy_to_px(q, wa) for q in ign],
                         width / wa))
        n["training_filaments"] += len(pos_lines)
        n["untrusted_filaments"] += len(ign)
    for m in hand:
        mic, apix, ctf = _load_mic(project, mic_job, m)
        mic = mic.to(dev)
        # (also with trace_positives off: a filament nobody marked on a marked micrograph is then left out instead of
        # being taught as background - simulated, one of seven filaments unmarked, 400 steps, 10 seeds on a GPU: recall
        # on that micrograph 0.91 - 0.98 in all; counted as unlabelled, below 0.8 in 2 - 4 of 10)
        others = traced(mic, apix, ctf)[0] + loose(mic, apix, ctf) + list(stored.get(m, []))
        add(fils[m], mic, apix, ctf, others)
        n["given_micrographs"] += 1
    if s.trace_positives and s.trace_micrographs > 0:
        rest = [m for m in movies if m not in set(hand)]
        rest = sorted(rng.choice(rest, min(len(rest), s.trace_micrographs), replace=False).tolist()) if rest else []
        used |= set(rest)
        for m in rest:
            mic, apix, ctf = _load_mic(project, mic_job, m)
            mic = mic.to(dev)
            lines, sc, ok = traced(mic, apix, ctf)
            good = [q for q, v, o in zip(lines, sc, ok) if v >= s.trace_score and o]
            if good:
                add(good, mic, apix, ctf, [q for q, v, o in zip(lines, sc, ok) if not (v >= s.trace_score and o)]
                    + loose(mic, apix, ctf) + list(stored.get(m, [])))
    if not s.trace_positives and s.trace_micrographs > 0 and BACKGROUND_CROPS > 0:
        rest = [m for m in movies if m not in set(hand)]
        rest = sorted(rng.choice(rest, min(len(rest), s.trace_micrographs), replace=False).tolist()) if rest else []
        used |= set(rest)
        for m in rest:
            mic, apix, ctf = _load_mic(project, mic_job, m)
            mic = mic.to(dev)
            add([], mic, apix, ctf, traced(mic, apix, ctf)[0] + loose(mic, apix, ctf) + list(stored.get(m, [])))
        n["background_micrographs"] = len(rest)
    if heldout is not None and HELDOUT_MICROGRAPHS > 0:
        rest = [m for m in movies if m not in used]
        rest = sorted(rng.choice(rest, min(len(rest), HELDOUT_MICROGRAPHS), replace=False).tolist()) if rest else []
        for m in rest:
            mic, apix, ctf = _load_mic(project, mic_job, m)
            mic = mic.to(dev)
            img, wa_ = prepare(mic, apix, width, ctf, optics, s.dark)
            lines = traced(mic, apix, ctf)[0] + loose(mic, apix, ctf) + list(stored.get(m, []))
            heldout.append(_Mic(img, [], [pk.xy_to_px(q, wa_) for q in lines], width / wa_))
    log(f"[filamentnet] {n['training_filaments']} trusted filaments on {len(mics)} micrographs "
        f"({n['given_micrographs']} with {pos_job.name}'s filaments, "
        f"{len(mics) - n['given_micrographs'] - n.get('background_micrographs', 0)} with traced "
        f"ones; {n['untrusted_filaments']} other traced filaments left out of the loss), width {width:g} A, "
        f"{wa:.1f} A/px")
    return mics, wa, n


def _network(project: Project, job: Job, s: FilamentNetSettings, mic_job: Job, movies: list, dev, log):
    """(network, width, step, dark, kind, numbers): another job's network (`network`: kind reused), the one this job
    trained in an earlier run (resumed, or started again by a Live session: never trained twice; kind own), or one
    trained now on the filaments you trust (kind new)."""
    if job.params.get("network"):
        src = project.job(int(job.params["network"]))
        r = reused_network(project, src)
        w0 = r["filament_width_a"]
        if w0 > 0 and s.filament_width_a > 0 and abs(s.filament_width_a - w0) > 0.01 * w0:
            raise ValueError(f"{src.name}'s network was trained for a {w0:g} Å filament, this job asks for "
                             f"{s.filament_width_a:g} Å: make it again with the filament width at 0")
        width = w0 if w0 > 0 else s.filament_width_a
        step = s.filament_step_a or r["filament_step_a"] or 0.5 * width
        by = f" (trained by {r['trained_by']})" if r["trained_by"] != src.name else ""
        log(f"[filamentnet] the network of {src.name}{by}, width {width:g} Å, step {step:g} Å: nothing trained")
        return load_net(r["path"], dev), width, step, r["dark"], "reused", dict(network_from=src.name)
    pos_job = project.job(job.params["positives"])
    width, step = _width_step(project, pos_job, s)
    own = job.find("filamentnet.pt")
    if own:                                           # trained by an earlier run of this job
        log("[filamentnet] the network this job trained before: not trained again")
        old = project.summary_of(job)
        keep = ("training_micrographs", "given_micrographs", "training_filaments", "untrusted_filaments", "prior",
                "directions", "train_seconds", "train_axis_p", "train_background", "prior_factor", "prior_tries",
                "background_micrographs", "heldout_background")
        return load_net(own, dev), width, step, s.dark, "own", {k: old[k] for k in keep if k in old}
    held: list = []
    mics, wa, counts = training_set(project, mic_job, pos_job, s, width, step, movies, dev, log, heldout=held)
    width_px = width / wa
    log(f"[filamentnet] {N_ORIENT} direction channels")
    net, chk, tries = train_checked(mics, width_px, PRIOR_FACTOR if s.trace_positives else PRIOR_FACTOR_HAND, s.steps,
                                    s.seed, _threshold_now(job)[0], log, held=held)
    held.clear()
    n_train = len(mics)
    ks = ("train_axis_p", "train_background", "heldout_background", "prior", "prior_factor")
    counts.update({k: chk[k] for k in ks if k in chk},
                  prior_tries=[{k: t[k] for k in ks[:4] + ("verdict",) if k in t} for t in tries])
    mics.clear()
    path = job.out("filamentnet.pt")                  # whole or not at all: a run resumed loads it (kind own)
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(net.state_dict(), tmp)
    pathmap.replace(tmp, path)
    return net, width, step, s.dark, "new", dict(counts, training_micrographs=n_train, directions=N_ORIENT)


def _filament_count(project: Project, job: Job) -> int:
    """Filaments with a kept segment in the job's picks table (micrograph, filament id)."""
    try:
        z = project.table(job, "picks").read(["filament_id", "keep"])
    except (KeyError, OSError, ValueError):
        return 0
    k = np.asarray(z["keep"]) > 0
    if not k.any():
        return 0
    return len(np.unique(np.stack([np.asarray(z["movie"])[k], np.asarray(z["filament_id"])[k]], 1), axis=0))


def zero_warning(th: float, n_cand: int) -> str:
    """A finished run without a kept segment: why, and whether lowering the threshold can help (a run's end and a
    finalize's: finalize._finish_picker)."""
    return (f"no filaments traced at threshold {th:g} ({n_cand:,} candidates): " +
            ("lower it on the Pick page" if n_cand else "the Pick page has nothing to re-threshold; run the job again "
             "with a lower threshold or more trusted filaments"))


def _threshold_now(job: Job) -> tuple[float, int]:
    """(threshold, threshold_rev) as the job's parameters have them now (pickthreshold: changed on its page)."""
    th = job.params.get("threshold")
    return (FilamentNetSettings.threshold if th is None else float(th)), int(job.params.get("threshold_rev") or 0)


@logged
@on_job_gpu
def run_filamentnet(project: Project, job, log=print) -> dict:
    """Train on the trusted filaments' micrographs (and confident traces) - or take the network of the job `network`
    names, or the one this job trained in an earlier run - then trace the micrographs of the MotionCtf job, in one of
    three ways (deeppick.run_deeppick's): one run (every micrograph it has now); beside (param follow,
    scheduler.FOLLOWS) a MotionCtf running in another process - what it has made, then what it adds, ending as it did;
    live (param live: a Live session's pick stage) - each micrograph as the MotionCtf adds it until the session ends it
    (live_paused / live_end / live_stop: deeppick._live_loop). Micrographs traced by an earlier run of the job are kept
    and not traced again. Each micrograph is traced at the threshold the job has when it comes to it and written
    through pickthreshold.job_write (a threshold changed on the page meanwhile re-flags what is there)."""
    from . import deeppick as dp
    from . import pipeline as pl
    from .cluster import lane_of
    from .pickthreshold import catch_up, job_write
    from .pipeline import _inside, _load_mic, optics_of
    job = project.job(job)
    s = settings_of(job, FilamentNetSettings)
    mic_job = project.job(job.params["micrographs"])
    cut = cuts_at_junk(project, job)
    dev = torch.device(gpu.one_device(s.gpus))
    optics = optics_of(project, mic_job)
    gate = dp.LiveGate(project, job, log, "[filamentnet]")   # rejected micrographs are neither trained on nor traced
    accepted = gate.accepted
    # Observe completion before taking the batch snapshot. A running source
    # is drained again by the follow loop after network initialization.
    up = None if job.params.get("live") or lane_of(job) is not None else pl.followed(project, [job])
    movies = [m for m in project.micrographs(mic_job)["movie_id"].astype(int).tolist() if accepted(m)]
    t0 = time.time()
    net, width, step, dark, kind, counts = _network(project, job, s, mic_job, movies, dev, log)
    project.update_params(job, filament_width_a=width, filament_step_a=step, diameter_a=width)
    t1 = time.time()
    picked = set(pl._done_ids(project, job))         # an earlier run's micrographs: kept as they are
    if picked:
        log(f"[filamentnet] {len(picked)} micrographs traced by an earlier run of this job: kept")
    tried = gate.tried                               # a micrograph its Curate job left out: when it was looked at
    st = dict(drawn=0, i=0, shown=time.time())

    def pick(m):
        th, rev = _threshold_now(project.job(job.id))
        mic, apix, ctf = _load_mic(project, mic_job, m)
        mic = mic.to(dev)
        img, wa = prepare(mic, apix, width, ctf, optics, dark)
        show = st["drawn"] < 3 or st["i"] % 50 == 0
        st["i"] += 1
        P = probabilities(net, img)
        rm = pl.regions_for(project, mic_job, m, mic, apix, dark) if cut else None
        c = candidates(net, img, wa, width, step, th, keep_maps=show, mic=mic, apix=apix, dark=dark, P=P,
                       seed=candidate_seed(th), regions=rm)
        stem = str(project.movie(m)["stem"])
        try:
            Sd = None if P.shape[0] > 1 else line_stack(P, wa, width, LINE_WIDTHS * width)[0]
            save_maps(job, stem, P, orientation(P, Sd, np.arange(36) * 5.0))
        except OSError as e:                          # a picture never fails the job
            log(f"[filamentnet] probability map not saved: {e!r}")
        inside = _inside(img, wa, c.xy_a) if len(c.xy_a) else np.zeros(0, bool)
        keep = np.zeros(len(c.xy_a), bool)
        keep[fl.select(c, th, None, s.max_mean)] = True
        keep &= inside
        cols = c.columns()
        cols["inside"] = inside
        keep, _ = job_write(project, job, m, cols, keep, th, rev, log)
        picked.add(int(m))
        if time.time() - st["shown"] >= dp.PROGRESS_S:   # the summary's counts now and then (the page's numbers)
            st["shown"] = time.time()
            refresh()
        if show and len(c.traces):
            try:
                fl.filaments_figure(job.figure(project.movie(m)), c, stem, keep=np.flatnonzero(keep),
                                    score_label="network probability")
                st["drawn"] += 1
            except Exception as e:                    # noqa: BLE001 - a figure never fails the job
                log(f"[filamentnet] no figure: {e!r}")

    def do(ids, now_all: bool = False) -> int:
        """Trace those of ids not traced yet that its Curate job accepts (one it left out: again after
        pipeline.LIVE_RETRY_S, at once when its gate changed, or now_all): how many were traced."""
        gate.now()
        now = time.time()
        todo = []
        for m in ids:
            m = int(m)
            if m in picked or (not now_all and now - tried.get(m, -1e18) < pl.LIVE_RETRY_S):
                continue
            if not accepted(m):
                tried[m] = now
                continue
            todo.append(m)
        steps = None
        if len(todo) > 1:
            from .progress import Steps
            steps = Steps(len(todo), "micrographs traced", log=log, tag="[filamentnet]", every=60.0,
                          last=not job.params.get("live"))
        for i, m in enumerate(todo):
            pick(m)
            if steps is not None:
                steps(i + 1)
        if len(todo) > 1:
            refresh()
        return len(todo)

    def refresh():
        n, nc, nk = dp._counts(project, job)
        project.write_summary(job, dict(project.summary_of(job), micrographs=n, candidates=nc, picks=nk,
                                        filaments=_filament_count(project, job),
                                        picks_per_micrograph=round(nk / max(n, 1), 1), filament_width_a=width))

    status, error, mode = "finished", None, "one run"
    if job.params.get("live"):
        mode = "live"
        status, error = dp._live_loop(project, job, mic_job, do, refresh, log, tag="[filamentnet]", poll=gate.now)
    elif up is not None:
        mode = f"beside {up.name}"
        status, error = dp._follow_loop(project, job, up, do, log, tag="[filamentnet]")
    else:
        do(movies, now_all=True)
    project.table(job, "picks").close()
    t2 = time.time()
    n, n_cand, n_keep = dp._counts(project, job)
    n_fil = _filament_count(project, job)
    old = project.summary_of(job)
    summ = {k: old[k] for k in pl.SUMMARY_KEEP if k in old}
    summ.update(micrographs=n, candidates=n_cand, picks=n_keep, filaments=n_fil,
                picks_per_micrograph=round(n_keep / max(n, 1), 1), **counts, model=kind,
                filament_width_a=width, filament_step_a=step, pick_seconds=round(t2 - t1, 1),
                seconds_per_micrograph=round((t2 - t1) / max(st["i"], 1), 3))
    if kind == "new" or "train_seconds" not in summ:
        summ["train_seconds"] = round(t1 - t0, 1)
    if error:
        summ["error"] = error
    th, _ = _threshold_now(project.job(job.id))
    warn = training_warnings(summ, th) if kind != "reused" else []
    if not n_keep and status == "finished":
        warn.append(zero_warning(th, n_cand))
    if warn:
        summ["warnings"] = warn
        for w in warn:
            log(f"[filamentnet] warning: {w}")
    log(f"[filamentnet] {n_keep:,} segments of {n_fil:,} filaments ({n_cand:,} candidates) on {n} micrographs "
        f"({mode}); train {t1 - t0:.0f} s, pick {t2 - t1:.0f} s")
    project.set_status(job, status, summ)
    if catch_up(project, job, log) is not None:      # a threshold changed on its page while it ran: applied now
        summ = project.summary_of(job)
    return summ


def key(s: dict) -> str:
    if s.get("picks") is None:
        return ""
    return f"{s['picks']:,} segments · {s.get('filaments', 0):,} filaments"
