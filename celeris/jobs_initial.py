# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""InitialModel job: settings, start classes, ab initio from particles, the finished model's maps, masks and class FSC.
Moved from jobs.py; celeris.jobs re-exports every name.
"""
from __future__ import annotations

import copy
import dataclasses
import os
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import pathmap
from . import validation as vl
from .engine import release_cache
from .maputil import read_mrc
from .jobspec import params_of, settings_of
from . import gpu
from .project import Job, Project, class_table, logged
from .jobs_sources import (
    _centres, _session, _write_results, class_check, class_outputs, class_summary, duplicate_distance,
    duplicates_warning, filament_groups, filament_halves, particle_places, particle_source, remove_duplicates,
    session_3d, start_check_warning
)
from .jobs_class2d import class2d_params, Class2DSettings
from .jobs_report import fit_sign_warning


# ------------------------------------------------------------------------------------------- InitialModel
@dataclass
class InitialModelSettings:
    VERSION: ClassVar[int] = 5      # 2: sgd_positive 0.5 -> 0.1 (migrate keeps 0.5 for older jobs);
                                    # 3: start "auto" = particles (migrate: older jobs keep classes);
                                    # 4: sgd_sym_fallback (migrate: older jobs off, as they ran);
                                    # 5: band (migrate: older jobs "standard", as they ran)
    sym: str = "C1"                 # the user's choice; never applied unless the user states it
    sym_route: str = "auto"         # how a stated Cn / Dn group (n >= 2) is reached from the particles (start
                                    # particles, one model): "c1_then_global" - the whole ab initio in C1 first, the
                                    # group's axes found in that map (symalign at 12 A), the map symmetrised, then every
                                    # particle searched over all orientations in it with the group imposed and refined
                                    # in the group (sgd3d.run_c1_then_global; the C1 stage's files in c1_stage/; a frame
                                    # that does not hold is still used and the job warns); "direct" - the C1 stage of the
                                    # projection matching only, its map put in the group's frame and the projection
                                    # matching continued with the group (T / O / I always); "auto" -
                                    # for Cn / Dn on the particle start with one model the C1 run and its frame first,
                                    # then c1_then_global when the axes hold in the C1 map and direct (on the C1 run's
                                    # particles) when they do not; direct otherwise (C1; T / O / I, whose axes symalign
                                    # does not find; the class start; several models). The ab initio panel (public
                                    # and EMPIAR particle sets with deposited maps, these defaults against the
                                    # direct route in the standard band, two seeds, each map refined by Refine3D from
                                    # its poses, right = fold-check cc8 >= min(0.70, the set's right level - 0.05) at
                                    # <= 15 A):
                                    # Dn sets 13 of 16 runs right against 6 of 16 (streptavidin EMPIAR-10641 and
                                    # 10335 0 -> 2 of 2 each), Cn 7 of 12 against 6 of 12 (12916 C2 0 -> 1, 10444 C8
                                    # 1 -> 2, HCN1 1 -> 0: the same map, 0.698 against 0.709 under the 0.70 line);
                                    # the C1 run doubles the time of a standard-band job (bgal 266 vs 152 s, T20S
                                    # 817 vs 389 s). Where the C1 map's axes did not hold (T20S, 12034, re-centred
                                    # streptavidin) the direct route made the map
    classes: tuple = ()             # 1-based classes of the Class2D job (empty: all populated classes); for an input
                                    # with 3D classes (a HeteroRefine / Class3D / ModeMaps ... chosen as "job:class"):
                                    # the particles of those classes
    n_models: int = 1               # > 1: that many maps, particles classified among them (3D classes)
    seeds: str = "independent"      # n_models > 1: "independent" - every map from its own share of the 2D classes,
                                    # then the particles refined against all (heterogeneous data); "consensus" - one map,
                                    # then a 3D classification at its poses (every class starts from the same structure;
                                    # 2 different simulated structures: 54 % sorted right vs 70 %, abinitio.seed_rounds)
    max_box: int = 0                # largest map (px): less GPU memory, faster, Nyquist coarser; 0: the 2D run's box
    mask: str = "auto"              # solvent mask of the particle refinement: "auto" (dynamic, below 15 A) or "none"
                                    # (the particle sphere only; the reported resolution is then the corrected FSC
                                    # in a solvent mask made from the final map)
    seed: int = 0                   # random seed
    keep_duplicates: bool = False       # expert override: keep particles picked twice (centres closer than half the
                                        # picking diameter on one micrograph; counted and logged) - pairs in different
                                        # half sets inflate the FSC, and the half-set record says so
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting
    start: str = "auto"             # what the map grows from: "classes" - the 2D classes, "particles" - a random map and
                                    # the particles themselves, no 2D run (sgd3d.py; a Class2D's or Select's particles
                                    # too); "auto" - the particles (classes for filament segments and for n_models > 1
                                    # with seeds independent / consensus). Each start followed by Refine3D from its map
                                    # alone, correct = map-model FSC 0.5 within 2 x the resolution, runs correct classes /
                                    # particles: EMPIAR panel, 100 movies each, rule-selected classes (10025 T20S, 10028
                                    # 80S, 10097 HA, 10216 apoferritin, 10345 integrin-Fab, 10444 CALHM1, 10671 CGRP
                                    # receptor) 2 of 7 (1 seed) / 9 of 14 (2 seeds: 10028 and 10216 wrong from classes,
                                    # right from particles on both; 10345 one of two; 10444 and 10671 wrong from both;
                                    # 10097 right from both, 6.87 A classes vs 8.32 / 7.64 A particles); fixed particle
                                    # sets, 3 seeds (scripts/abinitio_bench.py): beta-gal D2, T20S D7, HCN1 C4, CB1 C1
                                    # (2 seeds), INX-6 C8: particles 14 of 14, classes 3 of 3 (INX-6); ab initio time
                                    # classes -> particles 29 -> 44 s (INX-6), 136 -> 582 s (80S, 12k), 98 -> 173 s
                                    # (apoferritin). At very low SNR the classes found the fold where the particles did
                                    # not (a data set with added noise): use start "classes" for such data.
                                    # The particle start with
                                    # 80 rounds to 10 A and 3 starts (the projection-matching defaults below) vs the class start, one RTX
                                    # PRO 4500 Blackwell: PfCRT + Fab in a nanodisc (EMPIAR-10330, 16,905) class start
                                    # wrong (map-model FSC 0.5 vs 6UKJ 8.87 A after refinement from its map), particles
                                    # 3.74 A x 3 seeds; T20S tutorial subset D7 (6,158 selected), apoferritin O (2,384),
                                    # INX-6 C8 (81,691): the same map-model after refinement (3.35 / 3.40 / 3.62 A), ab
                                    # initio 11-31 -> 21-67 s; raw T20S picks (9,604; FSC 0.5 vs the 2.87 A map, box 64
                                    # at 4.93 A/px) classes (all) 54 A, particles 9.5 A x 3; negative stain NF155
                                    # (EMPIAR-11400, raw picks, vs EMD-16540) classes 99 A, particles 99 / 99 / 124 A:
                                    # neither works
    start_check: bool = False       # start "classes", one model: a second map from a random start and the particles
                                    # alone (the projection-matching settings below) is made too, and the particles decide between the
                                    # two (cross-validated fit after a short refinement of each: abinitio.judge_starts);
                                    # summary start_check. The class averages can agree with a wrong map (few views,
                                    # junk classes, a near-spherical particle)

    # --- start "particles" (and start_check): the projection matching from a random map; with classes, the 2D run decided the rest
    band: str = "auto"              # start "particles": the resolution band the map is grown in. "auto" - "high" for a
                                    # small particle (mask diameter at most sgd3d.BAND_HIGH_MASK_A, 180 A: about 145 A
                                    # across the particle) on the particle start with one model, "standard" otherwise;
                                    # on the panel's 12 sets with masks of 75-179 A, right runs 18 of 23 (one set one seed)
                                    # against 3 of 24 with the standard band, at 5-50 x the time
                                    # (10641: 1,300 vs 250 s; 11673 / 11675 5-6 h vs 6-8 min on 25-30k particles).
                                    # "standard" - d / 8
                                    # (25-40 A) -> sgd_res_end_a, data to 6 A, every particle placed at 18 A, refinement
                                    # from 15 A with global searches at 12 A. "high" (small particles, 30-100 kDa, whose
                                    # 35-12 A band is a featureless envelope - Kim, Li and Clarke 2025) - the standard
                                    # band's projection matching first (the fold, from the random start to 10 A), then from its map the
                                    # projection matching on 5 -> 3.5 A (sgd_res_start_a / sgd_res_end_a when set finer than 8 A) in
                                    # equal frequency steps, the map from decayed Fourier sums of ~10 batches
                                    # (RandomStart.sums), poses coarse to fine (the grid, then finer rotations and
                                    # sub-pixel shifts about its best poses) in the start's last fifth and in the
                                    # placement, alignment with the box-edge window alone (no alignment circle), 40
                                    # rounds more at the last resolution, data to the last resolution / 1.2, every
                                    # particle placed at that resolution and the refinement from it without global
                                    # searches (sgd3d.band_settings, band_align_circle, HIGH_EXTRA, FOLD_RES;
                                    # gold-standard halves from the random start: sgd3d.HIGH_GOLD, measured, not the
                                    # default). Synthetic 41 kDa PKA (scripts/abinitio_small_eval.py s01: 20k particles,
                                    # SNR 0.01, white noise, box 128 at 1.117 A), the whole route from random starts, 3
                                    # starts each: map vs the truth FSC 0.143 3.1-3.2 A (5 seeds) vs 5.5 A standard (3
                                    # seeds; its 6 A load), poses within 10 deg of the truth 94 % vs 57 %, 184-186 s vs
                                    # 12-13 s on an RTX 5090; at SNR 0.005 (s12w) 4.3-4.5 A (3 seeds) vs 6.2-6.8 A
                                    # standard, where the high band without the fold stage gave wrong maps. With a
                                    # strong low-band background (s06 / s08) random starts fail in both bands; a start
                                    # from the true map keeps its fold with band high (s08: FSC 0.143 with the truth
                                    # 4.1-4.2 A after the whole route; projection matching only 4.6-4.8 A, 6.8 A without the sums, 14-20
                                    # A standard). One model only (n_models > 1 refused: not measured). Real data, C1,
                                    # blob picks, one RTX PRO 4000 Blackwell: EMPIAR-10250 (hemoglobin, 64 kDa, 20k particles at 1.117 A/px)
                                    # map vs 6NBC FSC 0.143 5.9 / 4.2 A (2 seeds; FSC 0.5 11.8 / 12.1 A) vs standard
                                    # 10.6 / 10.6 A (15.7 / 15.9 A), 1,266-1,273 s vs 115-121 s; EMPIAR-10252 (PKA,
                                    # 41 kDa, 60k particles) no fold in either band (maps vs 1ATP at an ellipsoid's level)
    diameter_a: float = 0.0         # particle diameter for the mask (0: from the extraction)
    max_res_a: float = 0.0          # finest resolution loaded (0: Nyquist, but not finer than 6 A; band high: the start's
                                    # last resolution / 1.2; coarser than that last resolution is refused)
    max_particles: int = 100000     # a larger stack: this many at random, which is enough for a first map and loads faster;
                                    # a Refine3D from this job still refines all of the input (search_new on by default:
                                    # jobinputs.drawn_from)
    sgd_rounds: int = 80            # projection-matching rounds from the random map
    sgd_batch_start: int = 300      # particles per round at the start ...
    sgd_batch_end: int = 1000       # ... and at the end
    sgd_res_start_a: float = 0.0    # resolution of the first round (0: diameter / 8, between 25 and 40 A)
    sgd_res_end_a: float = 10.0     # resolution of the last round
    sgd_shift_a: float = 0.0        # how far from the box centre particles are looked for (0: from what centred them -
                                    # auto_shift_a: after a 2D classification 1.25 x the 90th percentile of its offsets,
                                    # at least a tenth of the mask diameter, classes centred beside their particles left
                                    # out when they hold more than a tenth of the particles and the other particles are
                                    # centred as a picker centres them; a tenth for particles a picker or an alignment
                                    # centred, and for imported particles with coordinates and no alignment offsets; a
                                    # quarter for imported particles with offsets, without coordinates, or not known;
                                    # never less than one step of the shift grid)
    sgd_starts: int = 3             # > 1: that many random starts; in C1 - and in the C1 run of sym_route
                                    # c1_then_global, the default for Cn / Dn - compared with each other, the starts
                                    # agreeing with the most central one averaged after alignment
                                    # (sgd3d._agreement_choice); in the direct route with a group above C1 (its C1
                                    # stage included; T / O / I) the one held-out particles fit best
    sgd_positive: float = 0.1       # share of the first projection-matching rounds whose batch map is clamped to positive values (at
                                    # 0.5, on noisy data the clamp pulls even a right start to a round blob; some clamp
                                    # early helps a random start; numbers at sgd3d.RandomStart.positive)
    sgd_center: str = "mass"        # how the projection matching keeps its map centred: "mass" - each round's batch map rolled to its
                                    # centre of mass; "shift" - the map moved to where the
                                    # particles' own centres put it (the offset the batch's fitted shifts imply;
                                    # sgd3d.RandomStart.center_shift; C1 / Cn only, other groups keep "mass"); "none".
                                    # shift keeps a micelle map centred (synthetic 3/3 vs 0/1 right, stress sets steadier)
                                    # but lost 10025 / 10345 seeds on the EMPIAR panel: not the default
    sgd_sym_fallback: bool = True   # a Cn run (n > 1) whose first, C1 stage gives a map without the group (its n-fold
                                    # rotation no more than sgd3d.SYM_SHOWN_MARGIN above the control): the projection matching again with
                                    # the group from the first round, 0.6 / 0.7 x the start / end resolution, and the
                                    # better of the two maps by the fit of held-out particles kept
                                    # (sgd3d.RandomStart.sym_fallback). EMPIAR-10444 (C8 channel, near-top views):
                                    # the C1 map is a featureless shell in every run and every default run ends wrong

    @classmethod
    def renamed(cls, values: dict) -> dict:
        """Values given for a new job (jobspec.coerce): seeds joint is refused (SEEDS_JOINT)."""
        seeds_refusal(values.get("seeds"))
        return values

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Version 1 jobs ran the particle start's projection matching with the positivity clamp on for half the rounds; jobs before
        version 4 ran without the symmetry fallback, jobs before version 5 in the standard band."""
        params = dict(params)
        if from_version < 2:
            params.setdefault("sgd_positive", 0.5)
        if from_version < 4:
            params.setdefault("sgd_sym_fallback", False)
        if "band" not in params:                    # (keyed on the key, not the version: every job made without
            params["band"] = "standard"             # it ran in the standard band)
        if from_version < 3 and str(params.get("start") or "auto").lower() == "auto":
            params["start"] = "classes"     # (auto meant classes for an input with 2D classes; one without them was
        return params                       # stored as "particles" when the job was made)


def _has_2d_classes(project: Project, c: Job) -> bool:
    """Whether a job holds 2D classes to start from: a Class2D, or a Select of its classes (not of a stopped Class2D's
    last iteration: the class route reads the finished job's session)."""
    if c.type == "Class2D":
        return True
    return (c.type == "Select" and project.job(c.params["source"]).type == "Class2D"
            and not c.params.get("mapscore") and not _partial(project, c))


def _partial(project: Project, sel: Job) -> bool:
    """A Select of a stopped Class2D's last iteration (lastiter.py): params partial, or its Class2D stopped (the
    params may be written after the Select finished)."""
    return bool(sel.params.get("partial")) or project.job(sel.params["source"]).status in ("failed", "cancelled")


PARTIAL_START = ("was chosen from the last classes of a Class2D that stopped before finishing: start from the "
                 "particles, or from a Class2D that finished")


SEEDS_JOINT = "seeds joint is not available in this version: use independent"


def seeds_refusal(seeds) -> None:
    """Refuses seeds joint (a new job, or a stored one run again); its finished jobs' results still open."""
    if str(seeds or "").strip().lower() == "joint":
        raise ValueError(SEEDS_JOINT)


def _start_of(project: Project, c: Job, s: InitialModelSettings) -> str:
    """s.start for this input: "classes" or "particles"."""
    st = str(s.start or "auto").lower()
    if st not in ("auto", "classes", "particles"):
        raise ValueError(f"InitialModel start {s.start!r}: auto, classes or particles")
    seeds_refusal(s.seeds)
    if str(s.seeds).lower() not in ("independent", "consensus"):
        raise ValueError(f"InitialModel seeds {s.seeds!r}: independent or consensus")
    if st == "auto":                                # the particles (start comment: the EMPIAR panel);
        from .jobinputs import _filaments          # filament segments keep their 2D classes (not measured: TMV, C1,
        if _has_2d_classes(project, c) and (_filaments(project, c) or int(s.n_models) > 1):   # was wrong from both
            return "classes"                        # starts on three seeds); several maps (independent / consensus)
                                                    # keep the classes too: their numbers are the class route's, and a
                                                    # random share of the particles reconstructs the mixture
        return "particles"
    if st == "classes" and not _has_2d_classes(project, c):
        if c.type == "Select" and c.params.get("mapscore"):
            raise ValueError(f"InitialModel: {c.name} keeps particles by their map score, not 2D classes: start from "
                             "the particles, classify them (Class2D) first, or refine them against the map (Refine3D)")
        if c.type == "Select" and c.params.get("source") and _partial(project, c):
            raise ValueError(f"InitialModel: {c.name} {PARTIAL_START}")
        raise ValueError(f"InitialModel: {c.name} has no 2D classes: start from the particles or from a Class2D job")
    return st


def _as_classified(project: Project, c: Job, src):
    """Restrict src (the particles a Class2D job was given) to those it classified, in the order it saw them: an
    extraction that kept growing afterwards (more movies, live collection) would otherwise no longer match the 2D
    result the job saved (its session is keyed on the particle count)."""
    u = project.table(c, "particles").read(["uid"])["uid"]
    have = src.parts["celUid"].to_numpy(np.int64)
    if len(have) == len(u):
        return
    keep = np.flatnonzero(np.isin(have, u))
    if len(keep) != len(u) or not np.array_equal(have[keep], np.asarray(u, np.int64)):
        raise ValueError(f"{c.name}: its particles changed since it ran (not a superset in the same order): run the "
                         "Class2D job again")
    src.subset(keep)


class TooFewClasses(ValueError):
    """An InitialModel from 2D classes on fewer than abinitio.MIN_START_CLASSES classes with particles (refused when
    made; the Live session's ab initio stage asks for a choice of classes instead: livesession._t_abinitio)."""


def start_classes(project: Project, c: Job, classes=()) -> int | None:
    """How many 2D classes with particles an InitialModel from c's classes starts from: c a Class2D (classes: its
    1-based classes, empty = all), or a Select of one (its chosen classes). None while not known: a Select still
    waiting for the choice, a Class2D that has not finished a round."""
    if c.type == "Select":
        if not c.params.get("classes"):
            return None
        classes, c = c.params["classes"], project.job(c.params["source"])
    rows = class_table(project.summary_of(c)) if c.type != "Class2D" else (
        project.summary_of(c).get("table") or class_table(project.summary_of(c)))
    if not rows:
        return None
    pops = {int(r.get("cls") or 0): int(r.get("particles") or 0) for r in rows}
    want = {int(k) for k in classes} if classes else set(pops)
    return sum(1 for k in want if pops.get(k, 0) > 0)


def check_start_classes(project: Project, c: Job, classes=()):
    """Refuses (TooFewClasses) an ab initio from c's 2D classes that would start from fewer than MIN_START_CLASSES
    classes with particles - made, it would be queued and fail when it runs (the end-to-end benchmark's
    rule branch: 2 of 20 classes kept). Says what to choose instead."""
    from .abinitio import MIN_START_CLASSES
    n = start_classes(project, c, classes)
    if n is None or n >= MIN_START_CLASSES:
        return
    what = f"{c.name} keeps {n}" if c.type == "Select" else (f"{n} of the classes chosen of {c.name} hold particles"
                                                            if classes else f"{c.name} has {n} classes with particles")
    raise TooFewClasses(f"InitialModel from 2D classes needs at least {MIN_START_CLASSES} classes with particles (the "
                        f"first map is built from their different views); {what}: choose at least "
                        f"{MIN_START_CLASSES} classes showing different views of the particle, or set start to "
                        "particles (a map from the particles alone)")


def check_start(project: Project, class2d, s: InitialModelSettings) -> tuple:
    """The start an InitialModel of this input would take and the settings that go with it, refused in words where
    they do not fit (start classes / start_check without 2D classes, band high on the class route, ...): make's
    checks, shared by jobs.check_job (jobinputs.check_made). Returns (the input job - an import's extraction -, start)."""
    from .jobspec import refuse
    seeds_refusal(s.seeds)
    if s.start_check and int(s.n_models) > 1:       # (skipped in the run, unsaid)
        refuse("start_check is for one model (n_models 1): the check compares that map with one from a "
               "random start")
    from .sgd3d import BANDS, sym_route_of
    if str(s.band or "auto").lower() not in BANDS + ("auto",):
        refuse(f"band {s.band!r}: auto, standard or high")
    if str(s.band).lower() == "high" and int(s.n_models) > 1:
        refuse(band_high_models(s.n_models))
    try:                                            # (the group and the models: before the input is read)
        sym_route_of(s.sym_route, s.sym, s.n_models, "particles")
    except ValueError as e:
        refuse(str(e))
    c = project.job(class2d)
    if c.type == "ImportParticles":                 # its particles (the Extract job it made), as Class2D takes them
        from .jobinputs import images_of
        c = images_of(project, c)
    st = _start_of(project, c, s)
    if str(s.band).lower() == "high" and st != "particles":      # (the class route has no projection-matching band: unsaid otherwise)
        refuse("band high grows the map from the particles: set start particles (this input starts from its 2D "
               "classes: filament segments, or several models with seeds independent / consensus)")
    if s.start_check and st != "classes":
        refuse("start_check checks a map grown from the 2D classes against one from the particles: it "
               "needs start classes (this input starts from the particles)")
    if st == "classes" or str(s.start or "auto").lower() == "auto" and _has_2d_classes(project, c):
        # the class start, or auto left with a choice of 2D classes: one or two classes are one or two views, which
        # the particles alone do not make up for either - refused as the class start is (start "particles" says it
        # is meant)
        check_start_classes(project, c, () if c.type == "Select" else s.classes)
    try:
        sym_route_of(s.sym_route, s.sym, s.n_models, st)
    except ValueError as e:
        refuse(str(e))
    return c, st


def initial_model_job(project: Project, class2d, s: InitialModelSettings, label: str = "") -> Job:
    """class2d: a Class2D job (classes from s.classes), or a Select job of one (its classes, read when the job runs:
    the Select may still be waiting for the choice - scheduler.py); or, with s.start "particles" (what "auto" means for
    any other job), the job holding the particles (Extract, Polish, a Select ...): a map from a random start, no 2D run
    (the parameter's name stays class2d: the jobs that read it go through images_of)."""
    c, st = check_start(project, class2d, s)       # (its start checks, the 2D classes' count included)
    if st == "particles":
        if c.type == "Select" and _has_2d_classes(project, c):     # as the class start records it: select= the Select
            src = project.job(c.params["source"])                  # (its particles, read when the job runs), class2d=
            return project.new_job("InitialModel", dict(params_of(s), class2d=src.id, select=c.id, start="particles"),
                                   [c], label or f"{s.sym}_sgd_from{c.id:03d}")     # its Class2D (the class check)
        return project.new_job("InitialModel", dict(params_of(s), class2d=c.id, start="particles"), [c],
                               label or f"{s.sym}_sgd_from{c.id:03d}")
    s = dataclasses.replace(s, start="classes")
    if c.type == "Select":
        src = project.job(c.params["source"])
        return project.new_job("InitialModel", dict(params_of(s), class2d=src.id, select=c.id), [c],
                               label or f"{s.sym}_from{c.id:03d}")
    return project.new_job("InitialModel", dict(params_of(s), class2d=c.id), [c], label or f"{s.sym}_from{c.id:03d}")


@logged
@gpu.repeatable(strict=True)
def run_initial_model(project: Project, job, log=print) -> dict:
    """Ab initio (abinitio.run) from the Class2D job's classes and their particles; the 2D run is reloaded from that
    job's session (same particles, same settings), so nothing is classified again. With start "particles": from a
    random map and the particles alone (sgd3d.run_particles), then the same refinement and files."""
    from . import abinitio as ab
    job = project.job(job)
    s = settings_of(job, InitialModelSettings)
    ab.refine_particles.min_pad = None      # (this job's padding record: _finish_initial_model, refinecore.pad1_summary)
    if _start_of(project, project.job(job.params["class2d"]), s) == "particles":
        return _finish_initial_model(project, job, s, *_initial_model_from_particles(project, job, s, log), log)
    if job.params.get("select"):                    # the classes of a Select job (chosen after this job was queued)
        sel = project.job(job.params["select"])
        if _partial(project, sel):                  # (filled from a stopped Class2D's last iteration)
            raise ValueError(f"InitialModel: {sel.name} {PARTIAL_START}")
        if not sel.params.get("classes"):
            raise ValueError(f"{sel.name} has no classes chosen")
        s = dataclasses.replace(s, classes=tuple(int(k) for k in sel.params["classes"]))
        project.update_params(job, classes=list(s.classes))
    c = project.job(job.params["class2d"])
    check_start_classes(project, c, s.classes)      # (a Select chosen after this job was made: said before any loading)
    cs = settings_of(c, Class2DSettings)
    src = particle_source(project, c.params["particles"])
    _as_classified(project, c, src)
    ses, _ = _session(project, c, src, cs.diameter_a, project.summary_of(c)["max_res_a"], s.gpus, log,
                      workdir=os.path.join(c.path, "session"), **class2d_params(cs, src))
    if "2d" not in ses.results:
        raise ValueError(f"{c.name}: its 2D result was not found in {c.name}/session (made by an older version: run "
                         f"the Class2D job again)")
    r = ses.results["2d"]
    mask = None
    if s.classes:
        mask = np.zeros(len(r.pops), bool)
        mask[np.asarray(s.classes, int) - 1] = True
    # duplicates (2D-aligned centres closer than duplicate_distance) are left out before the half split
    pj = project.aligned_particles(c)
    covered = np.asarray(r.labels) >= 0
    if mask is not None:        # duplicates judged among the chosen classes' particles - the job's input: a twin in a
        # rejected class is not this job's particle (judged with it, the better-scoring twin won and the class choice
        # then dropped it too, and duplicates_removed counted pairs outside the input)
        covered &= mask[np.maximum(np.asarray(r.labels), 0)]
    rows = np.asarray(r.idx)[covered]
    uid = src.parts["celUid"].to_numpy(np.int64)[rows]
    picked = _centres(project, pj, uid)
    keep, dinfo = remove_duplicates(project, job, pj, uid, src.parts["celMovie"].to_numpy(np.int64)[rows],
                                    np.asarray(r.maxprob)[covered], picked=picked,
                                    aligned=picked + np.asarray(r.offsets, np.float64)[covered],
                                    group=filament_groups(src.parts, rows), log=log)
    n_dup, dist = int(dinfo["duplicates_removed"]), float(dinfo["duplicate_distance_a"])
    if n_dup:
        r = copy.copy(r)
        r.labels = np.asarray(r.labels).copy()
        r.labels[np.flatnonzero(covered)[~keep]] = -1
    if str(s.mask).lower() not in ("auto", "dynamic", "none", "sphere"):
        raise ValueError(f"InitialModel mask {s.mask!r}: 'auto' or 'none' (there is no starting map for a static mask)")
    prm = ab.AbinitioParams(sym=s.sym, n_models=s.n_models, seed=s.seed, seeds=s.seeds, max_box=s.max_box,
                            solvent_mask="auto" if str(s.mask).lower() in ("auto", "dynamic") else "sphere")
    chk = None
    if s.start_check and int(s.n_models) <= 1:
        from . import sgd3d
        d_ = float(getattr(getattr(ses.clf, "p", None), "diameter_a", 0) or mask_diameter(s, src))  # (the 2D run's mask)
        sh_ = s.sgd_shift_a or auto_shift_a(project, c, src, d_)[0]         # (as the particle start)
        chk = sgd3d.RandomStart(rounds=s.sgd_rounds, batch_start=s.sgd_batch_start, batch_end=s.sgd_batch_end,
                                res_start=s.sgd_res_start_a, res_end=s.sgd_res_end_a, shift_a=sh_,
                                n_starts=s.sgd_starts, positive=s.sgd_positive, **sgd3d.centring(s.sgd_center, s.sym))
    hof = filament_half_of(src, log)
    summ = ab.run(ses.clf, r, job.path, prm, classes=mask, log=log, src=None, half_of=hof, particle_check=chk)
    extra = {"start_check": summ["start_check"]} if summ.get("start_check") else {}
    if getattr(hof, "random_halves", False):
        extra["filament_halves"] = "random"
    extra["refine_res_start_a"] = round(float(prm.res_start), 2)
    return _finish_initial_model(project, job, s, ses, src, summ, n_dup, dist, extra, log)


FILAMENT_RANDOM_HALVES = ("The filament segments could not be split by filament (they all belong to one filament, or to "
                          "filaments that touch): the half sets were split at random, so overlapping segments of one "
                          "filament sit in both halves and the FSC reads finer than the map is")


def filament_half_of(src, log=print):
    """abinitio.run's half_of for an ab initio of filament segments: every filament (touching ones together) in one
    half set (filament_halves on the source rows the loaded particles are), else None (the refinements' random split).
    A random split of segments puts overlapping segments of one filament in both halves
    (TMV: 298 filaments), inflates the FSC, and every refinement from its halves inherits the leak."""
    if "rlnHelicalTubeID" not in src.parts:
        return None
    done = {}

    def half_of(idx):
        rows = np.asarray(idx.cpu() if torch.is_tensor(idx) else idx, np.int64)
        if "of" not in done:                    # the first call (abinitio.run: every particle of the run) makes the
            h, _ = filament_halves(src, rows, None, log)    # split on the rows the run uses - those a Refine3D of its
            h = np.asarray(h, np.int64)                       # poses groups too (touching filaments alike)
            if len(np.unique(h)) < 2:
                log("[3d] warning: the filaments fill one half set only: the halves are split at random")
                done["of"] = None
                half_of.random_halves = True        # (the job's summary warning: _finish_initial_model)
            else:
                done["of"] = dict(zip(rows.tolist(), h.tolist()))
        m = done["of"]
        if m is None:
            return None
        return np.array([m.get(int(r), int(r) % 2) for r in rows], np.int64)
    return half_of


INPUT_UIDS = "input_uids.npy"   # an InitialModel from particles: the uids of its whole input (drawn from or not)
INPUT_RECORD = "input_record"   # summary key: "all" = INPUT_UIDS records every run's whole input (absent: an older model)


def input_uids_of(job: Job):
    """The uids an InitialModel recorded of its whole input (INPUT_UIDS: every run from particles; before, only one that
    drew max_particles of them), or None."""
    f = job.find(INPUT_UIDS)
    if not f:
        return None
    try:
        return np.load(f)
    except (OSError, ValueError):
        return None


def mask_diameter(s: InitialModelSettings, src) -> float:
    """The mask diameter (A) the job's particles are loaded with (session.Session.load's rule): s.diameter_a, else the
    extraction's (src.mask_diameter_a, 1.25 x the particle size), else 200 A."""
    return float(s.diameter_a or getattr(src, "mask_diameter_a", 0) or 200.0)


def band_of(s: InitialModelSettings, src) -> tuple[str, str]:
    """The band an InitialModel on the particle start runs in ("standard" / "high") and, for band auto, why: high when
    the mask diameter (s.diameter_a, else the extraction's: src.mask_diameter_a, 1.25 x the particle size; 200 A when
    neither is known) is at most sgd3d.BAND_HIGH_MASK_A, with one model, no filament segments and no max_res_a coarser
    than the high band's last resolution; standard otherwise."""
    from . import sgd3d
    b = str(s.band or "auto").lower()
    if b != "auto":
        return b, "set"
    d = mask_diameter(s, src)
    if d > sgd3d.BAND_HIGH_MASK_A:
        return "standard", f"mask diameter {d:.0f} A > {sgd3d.BAND_HIGH_MASK_A:.0f} A"
    if int(s.n_models) > 1:
        return "standard", f"mask diameter {d:.0f} A, but {int(s.n_models)} models (band high is for one)"
    if "rlnHelicalTubeID" in getattr(src, "parts", {}):
        return "standard", f"mask diameter {d:.0f} A, but filament segments (band high not measured on them)"
    # the high band's last resolution as sgd3d.band_settings makes it (an sgd_res_end_a finer than HIGH_COARSEST is kept)
    end = s.sgd_res_end_a if 0 < s.sgd_res_end_a < sgd3d.HIGH_COARSEST else sgd3d.HIGH_RES[1]
    end = max(end, 2.4 * float(getattr(src, "apix", 0) or 0))
    if s.max_res_a and s.max_res_a > end + 0.005:
        return "standard", f"mask diameter {d:.0f} A, but max_res_a {s.max_res_a:g} A is coarser than the high band's {end:.2f} A"
    return "high", f"mask diameter {d:.0f} A <= {sgd3d.BAND_HIGH_MASK_A:.0f} A: a small particle"


def band_warning(setting: str, band: str, mask_a: float, n: int) -> str | None:
    """What the band choice trades, for the job page and the run log: band standard set on a particle small enough for
    band auto to choose high (the map may be wrong), or band high (it may take hours; a note, not a warning)."""
    from . import sgd3d
    from .notes import NOTE
    # Panel (2 seeds, AMC cards): masks 75-180 A gave right maps on 18 of 23 runs in band high against 3 of 24 in the
    # standard band; band high took ~25 min (75,000 particles, 75 A mask) to 5-6 h (25,000-30,000 particles, 160-180 A
    # masks) per seed on one GPU, the standard band 4-15 min.
    if str(setting).lower() == "standard" and mask_a <= sgd3d.BAND_HIGH_MASK_A:
        return (f"band standard on a small particle (mask diameter {mask_a:.0f} A): the standard band often gives a wrong "
                f"map for particles this small. Band high is more often right but can take hours.")
    if band == "high":
        return NOTE + (f"band high on {n:,} particles: the search runs to {sgd3d.HIGH_RES[1]:g} A (coarser where the pixel size limits it) and can take from about "
                       "half an hour to several hours on one GPU. Band standard takes minutes but often gives a wrong "
                       "map for particles this small.")
    return None


SHIFT_CENTRED = 0.1      # sgd_shift_a 0: the projection matching's shift range as a share of the mask diameter for particles a
                         # picker or an alignment centred (the range every input had before the rule below)
SHIFT_UNKNOWN = 0.25     # ... for images whose centring is not known (imported particle stacks carrying alignment offsets -
                         # 2D / 3D shifts: off-centre images -, or imported before ImportParticles recorded whether they
                         # do). An import without offsets is centred at its coordinates: a tenth, as picks (whole job on an
                         # RTX PRO 4500 Blackwell, 4 seeds, model cc after the hand: beta-gal's 4,452 imported autopicks,
                         # EMPIAR-10204 D2 vs 6CVM, 302-320 s with the quarter vs 100-110 s, 0.9212-0.9229 vs 0.9213-0.9230;
                         # HCN1 imported autopicks, C4 vs 5U6O, 391-409 vs 149-182 s, 0.7660-0.7712 vs 0.7663-0.7722).
                         # EMPIAR-10335 (streptavidin, deposited particles with RELION origins, 109 A mask): 12 A median /
                         # 23.5 A p90 off the box centre; 0.1 x the mask (11 A) is less than one step of the search's shift
                         # grid, so one shift was searched and every ab initio arm was wrong; with 28.5 A the deposited
                         # map's fold scored above every wrong map at every band (abinitio_why study); at the panel's 75 A
                         # mask (18.8 A) right on 2 / 2 seeds. Not for picks: on the panel's raw extractions (2 seeds, code
                         # 688072951) a quarter of the mask lost right runs a tenth kept (10097 0.69 vs 0.91, 10345 0.53 /
                         # 0.52 vs 0.66 / 0.64) at 1.5-3x the time
SHIFT_2D_P = 90          # ... a 2D classification's particles: its offsets' this percentile ...
SHIFT_2D_MARGIN = 1.25   # ... times this, and at least SHIFT_CENTRED x the mask ...
SHIFT_CLASS_OFF = 0.15   # ... a class whose particles' median offset exceeds this share of the mask diameter ...
SHIFT_CLASS_ONE = 0.5    # ... and whose particles' box centres lie mostly on one side of the class image (positions in the
                         # class frame: resultant length over summed length above this) is centred off its particles - on
                         # a crowded grid between touching neighbours or beside one particle, or a particle picked on one
                         # spot of its rim. Such classes are left out of the percentile when they hold more than the
                         # share it leaves out (100 - SHIFT_2D_P %; fewer can hardly move it) and the other classes'
                         # particles sit as a picker centres them (their SHIFT_2D_P percentile within SHIFT_CENTRED x
                         # the mask): the picker then centred these particles too, and the class was put beside them.
                         # Live case L1 (a crowded grid, 120 movies, 211 A mask): 8 such classes (median offsets
                         # 33.5-58.8 A, direction 0.90-0.98; under the other sign convention 0.02-0.07) held 26 % of the
                         # particles and set 59.9 A, the other particles' percentile 15.7 A: the map was wrong (map-model
                         # FSC 0.5 22 A, 6,612 duplicates against 730); fixed ranges of 42 and 50 A wrong, 32.5 and
                         # 21.1 A right. Left out: 21.1 A, right on two seeds and in the unattended Live replay (1.67 A,
                         # map-model 1.67 A). Without the condition on the other particles, sets whose other particles
                         # are off-centre too (percentile 0.16-0.24 x the mask) were cut as well: a ring set picked on
                         # the rim lost (fold check of the ab initio map 0.555 / 0.577 against 0.716 / 0.730 at its old
                         # range, 58.6 against 67.2 A; 32.8 A 0.600 / 0.434), a Live set right at its old range went
                         # 0 of 2 right against 1 of 2 (Refine3D 0.32 / 0.31 against 0.88 / 0.27, 41.1 against
                         # 46.1 A). With it 3 of 200 campaign and panel inputs change (L1 and two of one crowded set,
                         # the others' percentile 0.08 x the mask; the next set 0.13) and none of the 25 route-study
                         # panel sets. Junk specks and ice (large offsets pointing every way: direction 0.02-0.31) keep
                         # their offsets


def _images_centring(project: Project, im: Job | None, depth: int = 0) -> tuple[str, str]:
    """How the particle images of the stack job im were centred: "aligned" (an Extract re-centred on an alignment, a
    Polish - cut at the refined centres -, a re-centring Subtract, SubParticles), "picked" (an Extract of picks, an
    import with coordinates and no alignment offsets), or "unknown" (other imported stacks, an origin not found). A CtfRefine or another Subtract keeps the images (or their
    centring) of the job it took; a joined extraction (ParticleSets) is as its least known input. (kind, why)."""
    if im is None or depth > 8:
        return "unknown", "the images' origin not found"
    t = im.type
    if t == "Extract":
        if im.params.get("recenter"):
            return "aligned", f"{im.name} re-centred them on an alignment"
        if im.params.get("joined"):                     # (its inputs after the micrographs job: the joined stacks)
            kinds = []
            for x in list(im.inputs or [])[1:]:
                try:
                    kinds.append(_images_centring(project, project.job(int(x)), depth + 1))
                except (KeyError, ValueError, TypeError):
                    kinds.append(("unknown", f"input {x} of {im.name} not found"))
            order = ("unknown", "picked", "aligned")
            return min(kinds, key=lambda k: order.index(k[0])) if kinds else ("unknown", f"the inputs of {im.name} not found")
        if im.params.get("imported"):
            # (ImportParticles: the input had no alignment offsets. Not with made-up positions - a plain stack, a
            # .star of image names: no coordinates say where those images were cut)
            if im.params.get("image_offsets") is False and not im.params.get("stand_in_positions"):
                return "picked", f"{im.name} holds imported particles without alignment offsets, centred at their coordinates"
            return "unknown", f"{im.name} holds imported particles whose centring is not known"
        return "picked", f"{im.name} cut them at the picked centres"
    if t in ("Polish", "SubParticles"):
        return "aligned", f"{im.name} cut them at refined centres"
    if t == "Subtract":
        from .subtract import _recentring
        try:
            if _recentring(project, im):
                return "aligned", f"{im.name} re-centred them"
        except (KeyError, TypeError, ValueError):
            pass
    nxt = im.params.get("particles")
    if nxt in (None, "", 0):
        return "unknown", f"the images behind {im.name} not found"
    from .jobs_sources import _stack_of
    try:
        prev = _stack_of(project, project.job(nxt))
    except (KeyError, ValueError):
        prev = None
    if prev is None or prev.id == im.id:
        return "unknown", f"the images behind {im.name} not found"
    return _images_centring(project, prev, depth + 1)


def off_centre_classes(x: np.ndarray, y: np.ndarray, psi: np.ndarray, cls: np.ndarray,
                       limit_a: float) -> tuple[np.ndarray, int]:
    """Particles of the 2D classes centred off their particles, from their 2D offsets (x, y in A), in-plane angles (psi,
    degrees) and classes: a class whose median offset exceeds limit_a and whose particles' box centres lie mostly on one
    side of the class frame (SHIFT_CLASS_ONE). (per particle, whether its class is; how many classes are)."""
    off = np.hypot(x, y)
    if not len(off):
        return np.zeros(0, bool), 0
    a = -np.deg2rad(psi)                            # (particle = shift_t(rot_psi(class)): the box centre lies at
    ux, uy = -(np.cos(a) * x - np.sin(a) * y), -(np.sin(a) * x + np.cos(a) * y)   # -R(-psi) t in the class frame)
    _, inv, cnt = np.unique(cls, return_inverse=True, return_counts=True)
    s = off[np.lexsort((off, inv))]                 # offsets sorted within each class, classes in order
    lo = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    med = 0.5 * (s[lo + (cnt - 1) // 2] + s[lo + cnt // 2])
    one = np.hypot(np.bincount(inv, ux), np.bincount(inv, uy)) > SHIFT_CLASS_ONE * np.bincount(inv, off)
    bad = (med > limit_a) & one
    return bad[inv], int(bad.sum())


def auto_shift_a(project: Project, c: Job, src, diameter_a: float) -> tuple[float, str]:
    """The projection matching's shift range (A) for InitialModel sgd_shift_a 0, from what centred the input's particle
    images (the stack job behind c, followed down through CtfRefine / Subtract / joins to the job that cut them): a 2D
    classification of those same images in c's lineage (Class2D, a Select or ParticleSets of one, nested): SHIFT_2D_MARGIN
    x the SHIFT_2D_P percentile of these particles' 2D offsets, at least SHIFT_CENTRED x the mask diameter - the classes
    centred off their particles (off_centre_classes) left out when they hold more than the 100 - SHIFT_2D_P % the
    percentile leaves out and the other particles' percentile is within SHIFT_CENTRED x the mask; images a picker or an
    alignment centred (an import with coordinates and no alignment offsets too): SHIFT_CENTRED x the mask;
    other imported images or an origin not found: SHIFT_UNKNOWN x the mask. (range, why)."""
    from .jobs_sources import _stack_of
    d = float(diameter_a)
    base = SHIFT_CENTRED * d
    stack = _stack_of(project, c)
    try:
        c2 = c if c.type == "Class2D" else project.ancestor(c, ("Class2D",))
    except (KeyError, ValueError):
        c2 = None
    same = False
    if c2 is not None and stack is not None:
        try:
            same = project.aligned_particles(c2).id == stack.id      # (2D offsets measured on these very boxes)
        except (KeyError, ValueError):
            same = False
    if same:
        try:
            t = project.table(c2, "particles").read(["uid", "cls", "psi", "shift_x_a", "shift_y_a"])
            sx, sy = np.asarray(t["shift_x_a"], np.float64), np.asarray(t["shift_y_a"], np.float64)
            ps = np.asarray(t["psi"], np.float64)
            have = (np.isin(np.asarray(t["uid"], np.int64), src.parts["celUid"].to_numpy(np.int64))
                    & np.isfinite(sx) & np.isfinite(sy) & np.isfinite(ps))
            off = np.hypot(sx[have], sy[have])
            if len(off):
                away, n_away = off_centre_classes(sx[have], sy[have], ps[have], np.asarray(t["cls"], np.int64)[have],
                                                  SHIFT_CLASS_OFF * d)
                left = ""
                if (100 - SHIFT_2D_P) / 100 < away.mean() < 1 and np.percentile(off[~away], SHIFT_2D_P) <= base:
                    left = (f" without the {n_away} {'class' if n_away == 1 else 'classes'} centred off their "
                            f"particles ({int(away.sum()):,} of {len(off):,} particles: median offset above "
                            f"{SHIFT_CLASS_OFF:g} x the mask, the particles mostly on one side of the class image; "
                            f"the other particles centred as a picker centres them)")
                    off = off[~away]
                p = float(np.percentile(off, SHIFT_2D_P))
                return max(base, SHIFT_2D_MARGIN * p), (f"{c2.name}'s 2D offsets{left}: {SHIFT_2D_P}th percentile "
                                                        f"{p:.1f} A x {SHIFT_2D_MARGIN:g}, at least {SHIFT_CENTRED:g} x "
                                                        f"the {d:.0f} A mask")
        except (KeyError, ValueError, OSError):
            pass
    kind, why = _images_centring(project, stack)
    if kind == "unknown":
        return SHIFT_UNKNOWN * d, f"{SHIFT_UNKNOWN:g} x the {d:.0f} A mask: {why}"
    return base, f"{SHIFT_CENTRED:g} x the {d:.0f} A mask: {why}"


def band_high_models(n_models) -> str:
    """Why InitialModel refuses band high with several models."""
    return (f"band high is for one model: with n_models {int(n_models)} it is not measured. Set n_models 1, "
            "or band standard for several models")


def class_particle_uids(project: Project, c: Job, classes) -> np.ndarray | None:
    """The uids of the particles of job c (an InitialModel's input) in its 1-based classes: a Class2D's 2D classes, or
    the 3D classes of a job with classes (HeteroRefine, Class3D, ModeMaps, a multi-model InitialModel ...; cls is
    0-based in their particle tables; a ModeMaps job written before cls_base may be 1-based: read as its page reads it,
    latent.page_classes). None: every particle (no classes chosen, or c has none)."""
    from .project import has_classes
    if not classes or not (c.type == "Class2D" or has_classes(c)):
        return None
    t = project.table(c, "particles").read(["uid", "cls"])
    uid, ks = np.asarray(t["uid"], np.int64), np.asarray([int(k) for k in classes])
    if c.type == "ModeMaps":
        from .latent import _modemaps_legacy, page_classes
        s = project.summary_of(c)
        return np.unique(uid[np.isin(page_classes(np.asarray(t["cls"]), s, lambda x: _modemaps_legacy(x, s)), ks)])
    return np.unique(uid[np.isin(t["cls"], ks - 1)])


def input_particle_uids(project: Project, c: Job, classes=()) -> np.ndarray | None:
    """Every particle uid an InitialModel reads from input c (its classes chosen): those classes' uids, else c's own
    particle table (an alignment job); None for a job holding images whose set may still grow."""
    u = class_particle_uids(project, c, classes)
    if u is not None:
        return u
    from .jobinputs import type_holds
    if "images" in type_holds(c.type) and c.type not in ("Select", "ParticleSets"):
        return None
    try:
        return np.unique(np.asarray(project.table(c, "particles").read(["uid"])["uid"], np.int64))
    except Exception:                               # noqa: BLE001 - not known: the caller waits for the run
        return None


def input_rows(project: Project, c: Job, classes, parts) -> np.ndarray:
    """Rows of the source (parts: celUid) an InitialModel takes from input c: its particles in the classes chosen (a
    Class2D's 2D classes, a 3D classification's classes), all rows otherwise. Inputs whose images are copies of one
    particle never get here (jobinputs: _check_one_image); rows that are symmetry copies of poses of one image give
    each particle once (the source holds one row per uid)."""
    uids = class_particle_uids(project, c, classes)
    if uids is None:
        return np.arange(len(parts))
    return np.flatnonzero(np.isin(parts["celUid"].to_numpy(np.int64), uids))


def _initial_model_from_particles(project: Project, job: Job, s: InitialModelSettings, log):
    """start "particles": the input's particles (at most s.max_particles, at random) loaded as for a 3D job, the map from
    a random start. Returns what _finish_initial_model needs: (session, source, summary, duplicates removed, their
    distance, numbers for the job's summary)."""
    from . import abinitio as ab
    from . import sgd3d
    c = project.job(job.params.get("select") or job.params["class2d"])     # (a Select of 2D classes: its particles)
    from .jobinputs_core import _check_one_image    # (made on a job still to run - a Subtract at expanded poses -:
    why = _check_one_image(project, c)              # what its images are is known now)
    if why:
        raise ValueError(f"InitialModel: {why}")
    src = particle_source(project, c)               # (an alignment job: its own particles, from its images' extraction)
    rows = input_rows(project, c, s.classes, src.parts)  # its particles in the chosen classes (2D, or 3D of a
    if len(rows) < src.N:                           # classification)
        src.subset(rows)
    n_in = src.N
    if n_in < 200:
        raise ValueError(f"{c.name}: {n_in} particles are too few for an ab initio map without a starting model")
    band, band_why = band_of(s, src)
    route = sgd3d.sym_route_of(s.sym_route, s.sym, s.n_models, "particles")
    extra = dict(particles_input=int(n_in), band=band)
    if str(s.band or "auto").lower() == "auto":
        extra["band_auto"] = band_why
        log(f"[3d] band auto: {band} ({band_why})")
    bw = band_warning(s.band or "auto", band, mask_diameter(s, src), n_in if not s.max_particles else min(n_in, s.max_particles))
    if bw:
        extra["band_warning"] = bw
        log(f"[3d] {bw}")
    s = dataclasses.replace(s, band=band)
    # every particle it was given, kept (drawn or not): a refinement from it takes them all (jobinputs.drawn_uids),
    # exactly these even when the extraction grows later; one made while this job or its input was still queued, bound
    # to the images job behind it, takes no others (jobinputs.model_input_scope)
    np.save(job.out(INPUT_UIDS), np.unique(src.parts["celUid"].to_numpy(np.int64)))
    extra[INPUT_RECORD] = "all"                     # (marks this record: models of earlier versions wrote INPUT_UIDS
    #                                                 only when they drew, and model_input_scope leaves them as they were)
    if s.max_particles and n_in > s.max_particles:
        src.subset(np.sort(np.random.default_rng(s.seed).permutation(n_in)[:s.max_particles]))
        log(f"[3d] {n_in:,} particles in the input: {src.N:,} of them at random are used (max_particles); a first map "
            f"does not need more. A Refine3D or HeteroRefine from this job refines all {n_in:,} (search_new, on by "
            "default: those not used here search all orientations first; their uids are kept in "
            f"{INPUT_UIDS})")
    if str(s.mask).lower() not in ("auto", "dynamic", "none", "sphere"):
        raise ValueError(f"InitialModel mask {s.mask!r}: 'auto' or 'none' (there is no starting map for a static mask)")
    pj = project.aligned_particles(job)
    # the picked centres now, before the images are loaded (minutes): a Live session's new gain estimate may make
    # micrographs again meanwhile and their particles leave the extraction's table - read at dedup, after the load, it
    # failed "lacks some of the particles". Particles already gone from it are left out here.
    mv, centres = particle_places(project, pj, src.parts["celUid"].to_numpy(np.int64))
    if (mv < 0).any():
        gone = int((mv < 0).sum())
        if gone == src.N:
            raise ValueError(f"{pj.name} lacks every particle of {c.name}")
        log(f"[3d] {gone:,} of {src.N:,} particles are no longer in {pj.name} (their micrographs made again since "
            f"{c.name}): left out")
        src.subset(np.flatnonzero(mv >= 0))
        centres = centres[mv >= 0]
    rs = sgd3d.RandomStart(rounds=s.sgd_rounds, batch_start=s.sgd_batch_start, batch_end=s.sgd_batch_end,
                           res_start=s.sgd_res_start_a, res_end=s.sgd_res_end_a, shift_a=s.sgd_shift_a, n_starts=s.sgd_starts,
                           positive=s.sgd_positive, sym_fallback=bool(s.sgd_sym_fallback),
                           **sgd3d.centring(s.sgd_center, s.sym))
    rs, prm_band, load_res = sgd3d.band_settings(s.band, rs, apix=src.apix)
    if load_res and int(s.n_models) > 1:            # (made before the refusal at make, or settings changed since)
        raise ValueError(band_high_models(s.n_models))
    if load_res and s.max_res_a and s.max_res_a > rs.res_end + 0.005:
        # the start's last rounds and the placement at rs.res_end would lie past the loaded Nyquist
        raise ValueError(f"band high grows the map to {rs.res_end:.2f} A and places every particle there: max_res_a "
                         f"{s.max_res_a:g} A loads the particles only to a coarser resolution. Set max_res_a 0 (the "
                         f"band's own, {load_res:.2f} A) or at most {rs.res_end:.2f} A, or band standard")
    if load_res:
        log(f"[3d] band high: the standard band's projection matching first (the fold, to {rs.fold.res_end:g} A), then from its map "
            f"projection matching {rs.res_start:.2f} -> {rs.res_end:.2f} A in equal frequency steps, particles loaded to "
            f"{s.max_res_a or load_res:.2f} A, placed at {rs.place_res:.2f} A, refinement from there without global "
            f"searches; the map from decayed sums of batches, {rs.extra_rounds} rounds more at {rs.res_end:.2f} A")
        if rs.res_end > sgd3d.HIGH_RES[1] + 0.05 and not 0 < s.sgd_res_end_a < sgd3d.HIGH_COARSEST:
            log(f"[3d] band high: the particles' {src.apix:.3f} A/px limits the projection-matching resolution to {rs.res_end:.2f} A (2.4 pixels), "
                f"not {sgd3d.HIGH_RES[1]:g} A: extract at a finer pixel size for the whole band")
    max_res = s.max_res_a or (load_res if load_res else max(6.0, 2 * src.apix))
    if not s.sgd_shift_a:                           # the shift range from what centred the particles
        r_sh, why_sh = auto_shift_a(project, c, src, mask_diameter(s, src))
        rs = dataclasses.replace(rs, shift_a=r_sh,
                                 fold=None if rs.fold is None else dataclasses.replace(rs.fold, shift_a=r_sh))
        extra["sgd_shift"] = dict(range_a=round(r_sh, 1), why=why_sh)
        log(f"[3d] particles searched up to {r_sh:.1f} A from the box centre ({why_sh})")
    ses, clf, _ = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log)
    circ = sgd3d.band_align_circle(s.band)
    if circ is not None:                            # band high: the box-edge window alone in alignment, no circle
        clf.align_circle = circ
    try:
        dist = float(duplicate_distance(project, pj))
    except (ValueError, KeyError, TypeError) as e:
        dist = 0.0              # (remove_duplicates with distance 0 checks nothing and says nothing: said here)
        log(f"[dup] duplicates not checked: no duplicate distance for {pj.name} ({type(e).__name__}: {e})")
    n_dup = [0]

    def dedup(t, fit, rows):
        """Duplicates (picked centres, or centres once placed in the map, closer than dist; best fit kept), before the
        half split."""
        uid = src.parts["celUid"].to_numpy(np.int64)[rows]
        picked = centres[rows]
        keep, dinfo = remove_duplicates(project, job, pj, uid, src.parts["celMovie"].to_numpy(np.int64)[rows], fit,
                                        picked=picked, aligned=picked + t, group=filament_groups(src.parts, rows),
                                        dist=dist, log=log)
        n_dup[0] += int(dinfo["duplicates_removed"])     # (picked centres before the projection matching, then placed ones)
        return keep
    prm = ab.AbinitioParams(sym=s.sym, n_models=s.n_models, seed=s.seed, seeds=s.seeds, max_box=s.max_box,
                            solvent_mask="auto" if str(s.mask).lower() in ("auto", "dynamic") else "sphere", **prm_band)
    hof = filament_half_of(src, log)
    if route == "c1_then_global":
        rs_c1 = dataclasses.replace(rs, **sgd3d.centring(s.sgd_center, "C1"))
        summ = sgd3d.run_c1_then_global(clf, job.path, prm, rs, rs_c1, dedup=dedup, log=log, half_of=hof,
                                        direct_if_weak=str(s.sym_route or "auto").lower() == "auto")
        extra["sym_route"] = summ["sym_route"]
        if summ["sym_route"]["route"] == "c1_then_global" and summ["sym_route"].get("c1_starts"):   # (the random
            # starts were the C1 stage's; the direct route taken instead has its own)
            summ["starts"] = summ["sym_route"]["c1_starts"]
        if summ["sym_route"].get("warning"):            # (the job's weak-frame warning: symalign.initial_frame_warning)
            summ["starts"] = dict(summ.get("starts") or {})
            summ["starts"].setdefault("frame_warning", summ["sym_route"]["warning"])
    else:
        summ = sgd3d.run_particles(clf, job.path, prm, rs, dedup=dedup, log=log, half_of=hof)
        if str(s.sym).upper() != "C1":
            extra["sym_route"] = dict(route="direct")
    if getattr(hof, "random_halves", False):
        extra["filament_halves"] = "random"
    # what the validation record measures the shared band from (_finish_initial_model): the start's finest resolution and
    # its half sets (run_particles' record), and where the refinement started from the one map (band high: 3.5 A)
    extra.update({k: summ[k] for k in ("sgd_res_a", "sgd_halves") if summ.get(k) is not None},
                 refine_res_start_a=round(float(prm.res_start), 2))
    if summ.get("starts"):                          # random starts asked for / run, and whether one was chosen
        extra["starts"] = summ["starts"]
    return ses, src, summ, n_dup[0], dist, extra


def _finish_initial_model(project: Project, job: Job, s: InitialModelSettings, ses, src, summ: dict, n_dup: int, dist: float,
                          extra: dict, log) -> dict:
    """The particle table, class files, FSC set and summary of an abinitio.run just finished."""
    from . import abinitio as ab
    with np.load(os.path.join(job.path, "poses.npz")) as f_:
        z = dict(f_)
    M = max(1, int(s.n_models))
    cols = dict(rot=z["rot"].astype(np.float32), tilt=z["tilt"].astype(np.float32), psi=z["psi"].astype(np.float32),
                shift_x_a=z["shift_a"][:, 0].astype(np.float32), shift_y_a=z["shift_a"][:, 1].astype(np.float32),
                used=z["used"].astype(bool), model=z["model"].astype(np.int16))
    if M > 1:                   # the 3D class (0-based, 0 = most particles), as in a Class3D: Select, classes=
        cols["cls"] = z["model"].astype(np.int16)
    half = initial_model_halves(M, s.seeds, summ.get("relaxed_from"), len(z["idx"]))
    if half is not None:
        cols["half"] = half
    _write_results(project, job, src, z["idx"], cols)
    os.remove(os.path.join(job.path, "poses.npz"))                     # the sharded table replaces it
    class_set = {}
    if M > 1:
        _initial_model_class_files(job, M)
        class_set = _initial_model_class_fsc(job, M, summ, ses.clf, log)
    job.organize()                                                     # ab.run writes flat: into the job layout
    keep = dict(particles=summ["particles"], apix=summ["apix"], box=summ["box"], seconds_total=summ["seconds_total"],
                envelope_a=ab.mask_diameter(ses.clf),
                seconds=summ["seconds_total"], sym=s.sym, duplicates_removed=n_dup, duplicate_distance_a=round(dist, 1),
                start=summ.get("start", "classes"), **extra)
    # the poses' view coverage (abinitio.run: diagnostics.angular_stats of every particle, the consensus with several
    # models) and its warnings - "narrow range of views", which the review flag views_narrow reads: this summary
    # replaces abinitio.run's, which held them
    vc_ = summ.get("view_coverage") or {}
    if "occupied" in vc_:
        keep["view_coverage"] = {k: vc_[k] for k in ("occupied", "top10_share") if k in vc_}
    if summ.get("scf") is not None:
        keep["scf"] = summ["scf"]
    from .symalign import initial_frame_warning
    fbw = ((keep.get("starts") or {}).get("sym_fallback") or {}).get("warning")   # (the fallback skipped for memory)
    dup_w = [w for w in (initial_frame_warning(keep), keep.get("band_warning")) if w] + duplicates_warning(
        n_dup, summ["particles"], dist) + ([fbw] if fbw else []) + [w for w in summ.get("warnings") or [] if w]
    if dup_w:
        keep["warnings"] = dup_w
    if M == 1:
        keep.update(initial_model_resolutions(summ), particles_used=summ["particles_used"],
                    map=project.rel(job.find("map.mrc")))
        hm = _job_halves(job, "")                  # the FSC set (fsc.json, replacing abinitio.run's) + 3DFSC
        if hm is not None:
            from .fscset import report_halves
            rep = report_halves(job.out, "", hm[0], hm[1], hm[2], hm[3], f"{job.name} · {summ['particles']:,} "
                                f"particles · {s.sym}", ab.mask_diameter(ses.clf), device=ses.clf.dev,
                                resolution_a=summ.get("resolution_solvent_mask_a"), log=log)
            w = dup_w + rep.pop("warnings", [])
            keep.update({k: v for k, v in rep.items() if k not in ("resolution_unmasked_a", "resolution_corrected_a")},
                        **({"warnings": w} if w else {}))
    else:                       # the classes are the result; the consensus they were classified from is kept apart
        n_all = max(1, sum(m["particles"] for m in summ["models"]))
        # each class's resolution_a as one model's (initial_model_resolutions) and Class3D's / HeteroRefine's class
        # tables: the corrected FSC of the half maps written, in the mask written; abinitio.run's own number (the
        # engine's - classify3d's particle sphere, or the refinement's last iteration) kept beside it when it differs
        def class_res(m):
            if not m["particles"]:
                return dict(resolution_a=None, resolution_solvent_mask_a=m.get("resolution_solvent_mask_a"))
            r_ = initial_model_resolutions(m)
            r_.pop("resolution_unmasked_a", None)           # (a one-model summary's key; the FSC set's numbers hold it)
            return r_
        table = [dict(cls=m["model"], particles=m["particles"], share=round(m["particles"] / n_all, 4), **class_res(m),
                      **class_set.get(m["model"], {}).get("numbers", {})) for m in summ["models"]]
        w = dup_w + similar_class_maps(job, [m["model"] for m in summ["models"] if m["particles"]], log) + [
            x for c in class_set.values() for x in c.get("warnings", [])]
        if w:
            keep["warnings"] = w
        tag = f"{job.name} · {summ['particles']:,} particles · {M} classes · {s.sym}"
        _initial_model_class_figures(job, table, z, tag, s.sym)
        hist = class_outputs(job, summ.get("class_history") or [], table, tag)
        cons = dict(summ.get("consensus") or {})
        cons.update(map=project.rel(job.find("consensus_map.mrc")) if job.find("consensus_map.mrc") else None,
                    map_nomask=project.rel(job.find("consensus_map_nomask.mrc"))
                    if job.find("consensus_map_nomask.mrc") else None)
        keep.update(class_summary(project, job, table, hist), consensus=cons,
                    particles_used=(summ.get("consensus") or {}).get("particles_used"))
        log("[3d] classes: " + ", ".join(f"class {x['cls']} {x['particles']:,} ({x['share'] * 100:.1f}%, "
                                         f"{x['resolution_solvent_mask_a'] or '-'} A)" for x in table)
            + f"; consensus {cons.get('resolution_solvent_mask_a')} A ({cons.get('map')})")
    sw_ = _initial_model_sign(job, ses.clf, z, M, log)        # the map's sign against the particles at its poses
    if sw_:
        keep["warnings"] = [sw_] + list(keep.get("warnings") or [])
    sc_w = start_check_warning(keep.get("start_check"))
    if sc_w:
        keep["warnings"] = [sc_w] + list(keep.get("warnings") or [])
    class_check(project, job, keep, "map.mrc" if M == 1 else "consensus_map.mrc", dev=ses.clf.dev, log=log)
    if keep.get("filament_halves") == "random":
        keep["warnings"] = list(keep.get("warnings") or []) + [FILAMENT_RANDOM_HALVES]
    from .jobs_class2d import note_blanked
    from .refinecore import reduced_box_note, reduced_box_summary
    note_blanked(ses.clf, keep)                     # images the loader set to zero, a working box below the loaded one
    reduced_box_summary(keep, reduced_box_note(ses.clf))
    from .refinecore import pad1_summary            # refined without padding: the record's cap and a review reason
    pad1_summary(keep, getattr(ab.refine_particles, "min_pad", None))
    prm_ = ab.AbinitioParams()
    sgd_ = (float(keep.get("sgd_res_a") or s.sgd_res_end_a) if keep.get("start") == "particles"   # (band high: the
            else prm_.sgd_res)                                  # resolved 3.5 A, not the 10 A setting it overrides)
    box_v = float(ses.clf.box_a)
    res_v = keep.get("resolution_solvent_mask_a")
    if res_v is None:
        rv_ = [x.get("resolution_solvent_mask_a") for x in class_table(keep) if x.get("resolution_solvent_mask_a")]
        res_v = min(rv_) if rv_ else None
    gold_ = keep.get("sgd_halves") if half is not None else None
    res0_ = float(keep.get("refine_res_start_a") or prm_.res_start)    # where the refinement started from the one map
    shared_ = ([(vl.align_limit_a(box_v, float(gold_["split_a"])),      # (band high: 3.5 A, not the 15 A default)
                 f"the start's half sets shared the band coarser than {float(gold_['split_a']):g} A")] if gold_ else
               [(vl.align_limit_a(box_v, res0_), "both halves started from one map"),
                (sgd_, "poses from the stage before the halves were split")])
    vl.attach(project, job, keep, log=log, resolution_a=res_v, box_a=box_v, src=src, img=z["idx"], half=half, fresh=True,
              start=vl.start_info(project, kind=f"ab initio from {keep.get('start')}"),
              shared=shared_,
              selection=None if M == 1 or half is not None else
              f"Classes split from one consensus against pooled references: their FSC is selection-dependent; {vl.CLASS_ADVICE}.")
    note = vl.resolution_note(keep.get("validation"))
    if note:                                        # the halves share the start: the number is kept, not a headline
        keep["resolution_not_a_test"] = note
        # a Refine3D continued from these poses starts each half from its own half map and inherits the band (band high:
        # to 2.9 A at a 143 A box, which it cannot pass - EMPIAR-10250: the continued refinement 4.12 A, record
        # "unknown"); one that searches the poses again from the map starts a record of its own
        lim_ = min(float(r) for r, _ in shared_)
        log(f"[3d] resolution {res_v} A: {note} (the FSC crossing lies in the band both halves started from); a "
            f"refinement continued from these poses tests the map only finer than {lim_:.1f} A, one that searches the "
            f"poses again from this map (particles without poses, this job as the reference) tests it at any resolution")
    project.set_status(job, "finished", keep)
    ses.clf = None
    release_cache()
    return keep


def _initial_model_sign(job: Job, clf, z: dict, M: int, log=print) -> str | None:
    """fit_sign_warning for an InitialModel: its unmasked map (one model) or consensus (several) scaled to 500 of its
    particles at the poses it found (frequencies to 10 A or its resolution). The ab initio map of particles with the
    protein dark can itself come out white (AAV2 imported dark: negative share 0.000), so its own sign says nothing;
    its fit to the images does. None: positive, or not measured (another field of view, files missing)."""
    from . import abinitio as ab
    try:
        f = job.find("map_nomask.mrc") if M == 1 else job.find("consensus_map_nomask.mrc")
        if f is None:
            log("[contrast] the ab initio map's sign not checked (no unmasked " + ("map" if M == 1 else "consensus map")
                + ")")
            return None
        v, apix = read_mrc(f)
        if abs(v.shape[0] * apix / clf.box_a - 1) > 0.01:          # (its box is the particles' field of view)
            log(f"[contrast] the ab initio map's sign not checked (its box {v.shape[0] * apix:.0f} A, the particles' "
                f"{clf.box_a:.0f} A)")
            return None
        rows = np.asarray(z["idx"])
        A = ab.euler_to_matrix(torch.as_tensor(z["rot"]), torch.as_tensor(z["tilt"]), torch.as_tensor(z["psi"])).float()
        t = torch.as_tensor(np.asarray(z["shift_a"], np.float32))
        used = np.asarray(z.get("used", np.ones(len(rows), bool)), bool)
        sel = np.flatnonzero(used) if used.any() else np.arange(len(rows))
        return fit_sign_warning(clf, torch.as_tensor(rows[sel]), A[sel], t[sel], torch.as_tensor(v), v.shape[0],
                                max(10.0, 2.5 * apix), log=log, what="the ab initio map")
    except Exception as e:                       # noqa: BLE001 - a diagnostic only
        log(f"[contrast] the ab initio map's sign not checked ({e!r})")
        return None


def similar_class_maps(job: Job, classes, log=print) -> list:
    """Warnings for the pairs of the classes' maps (1-based, those with particles) that look like one structure
    (startmaps.similar_pairs); a warning only - nothing is changed, and a failed comparison is logged, not raised."""
    from .startmaps import similar_pairs, similar_warning
    maps, apix = {}, None
    try:
        for r in classes:
            f = job.find(f"class{int(r):02d}_map_nomask.mrc") or job.find(f"class{int(r):02d}_map.mrc")
            if f:
                maps[int(r)], apix = read_mrc(f)
        if len(maps) < 2:
            return []
        return [similar_warning(i, j, "Classes") for i, j, _ in similar_pairs(maps, apix, log)]
    except Exception as e:      # (a check: never fails the job)
        log(f"[start maps] the classes' maps were not compared: {e}")
        return []


def _initial_model_class_files(job: Job, M: int):
    """An InitialModel with n_models > 1: abinitio.run's flat files (map_1.mrc, half1_unfil_1.mrc, angdist_1.bild, ...,
    and map.mrc = a copy of model 1) -> the layout of the other multi-class jobs (class01_map.mrc, class01_map_nomask.mrc,
    class01_mask.mrc, class01_half1_unfil.mrc, class01_angdist.bild, ...), so Select, Refine3D / Class3D classes=,
    MaskCreate / Subtract cls and the class gallery treat it as one; the consensus as consensus_map(_nomask).mrc and
    consensus_mask.mrc."""
    ren = {"consensus.mrc": "consensus_map_nomask.mrc"}
    for r in range(1, M + 1):
        for nm in ("map", "map_nomask", "mask", "half1_unfil", "half2_unfil"):
            ren[f"{nm}_{r}.mrc"] = f"class{r:02d}_{nm}.mrc"
        ren[f"angdist_{r}.bild"] = f"class{r:02d}_angdist.bild"
    for a, b in ren.items():
        if os.path.exists(os.path.join(job.path, a)):
            pathmap.replace(os.path.join(job.path, a), os.path.join(job.path, b))
    for f in ["map.mrc"] + [f"from_classes_{r}.mrc" for r in range(1, M + 1)]:    # copies (of class 1 / of
        if os.path.exists(os.path.join(job.path, f)):                              # from_classes.mrc)
            os.remove(os.path.join(job.path, f))


def initial_model_halves(M: int, seeds: str, relaxed_from, n: int):
    """The gold-standard half set (0 / 1, uint8) of every particle of the abinitio.run just finished, when its maps'
    half maps were reconstructed from that split: the last refine_particles' (one model, or independent models). After a
    consensus (seeds "consensus", or a relaxed symmetry) abinitio.classify3d builds its class half maps on the
    consensus refinement's split too (abinitio.run passes refine_particles.last_half), but those classes were selected
    against pooled references, and None is returned: writing the split would make a refinement of a class start each
    half from the class half maps, a change to what such runs compute (not measured). Without them a refinement of these
    poses splits the particles anew; with them it keeps each particle in its half and can start each half from its own
    half map."""
    from . import abinitio as ab
    last = getattr(ab.refine_particles, "last_half", None)
    if last is None or len(last) != n or not (M == 1 or (seeds == "independent" and not relaxed_from)):
        return None
    return last.numpy().astype(np.uint8)


def write_model_maps(job: Job, map_, mask, h1, h2, apix: float, pre: str = "", masked=None, origin_a=None):
    """One model's map files (tensors or arrays): <pre>map.mrc (map x mask, or masked), map_nomask.mrc, mask.mrc,
    half1_unfil.mrc, half2_unfil.mrc. origin_a: their header origin (x, y, z A; a region's frame), None: 0."""
    from . import gpu
    from .maputil import write_mrc
    staging = None

    def write(name: str, volume: np.ndarray | torch.Tensor) -> None:
        nonlocal staging
        # write_mrc finishes before the next copy. Reuse the same host
        # allocation for like-sized device volumes, never a caller's array.
        if torch.is_tensor(volume) and volume.device.type != "cpu":
            if not volume.is_contiguous():
                staging = None  # let write_mrc handle the layout
            elif staging is None or staging.shape != volume.shape or staging.dtype != volume.dtype:
                staging = None  # release any previous allocation before the copy
                staging = gpu.host_volume(volume.detach())
                volume = staging
            else:
                staging.copy_(volume.detach())
                volume = staging
        write_mrc(job.out(f"{pre}{name}.mrc"), volume, apix, origin_a=origin_a)

    write("map", map_ * mask if masked is None else masked)
    write("map_nomask", map_)
    write("mask", mask)
    write("half1_unfil", h1)
    write("half2_unfil", h2)


def report_mask(map_: torch.Tensor, apix: float, res_a, h1: torch.Tensor, h2: torch.Tensor, diameter_a=None, *,
                record: dict, log=print):
    """The solvent mask a model's corrected FSC and map.mrc use when it was refined without one (mask none / sphere, or
    a class without a dynamic mask): masking.auto_mask of its map, noise from its half maps, as Refine3D's mask="auto".
    (HeteroRefine and Class3D used abinitio.solvent_mask, 15 % of the maximum: beta-gal Refine3D 3.08 vs 2.99 A, its
    multi-class InitialModel's classes equal or up to 0.29 A coarser.) Checked (masking.checked_auto_mask): a mask that
    cuts the particle is widened, else the FSC sphere (abinitio.fsc_sphere of diameter_a, 0.8 x the box without one);
    one that passes is auto_mask's as before - grown (abinitio.measurable_mask, as Refine3D's dynamic mask; record
    grow / grown_a) when the mask correction sets its 0.143 crossing with the sign of its bias. record (dict, required: every caller puts it into its summary as
    solvent_mask, with record["warning"] among its warnings - solvent_mask_summary): what the check found and did; its
    warning is also logged here."""
    from . import abinitio as ab
    from .masking import checked_auto_mask
    r = float(res_a) if res_a and res_a == res_a else None
    n = int(map_.shape[-1])
    sph = ab.fsc_sphere(n, float(diameter_a or 0.8 * n * apix), apix, map_.device)
    m = checked_auto_mask(map_, apix, res_a=r, sphere=sph, record=record, k_sigma=5.0, halves=(h1, h2),
                          diameter_a=diameter_a)
    if m is not None and record.get("kind") == "auto" and ab.mask_grow_on():
        # the dynamic mask's rule (abinitio.measurable_mask): a crossing the mask correction decides, with the sign of
        # its bias (a small particle in a large box), grows the mask until it does not - so a Reconstruct / Sieve /
        # ParticleCurve / Class3D class at a refinement's poses measures as the refinement did. Masks widened by the
        # cut check (kind "auto widened") or the sphere are not grown.
        from .masking import auto_mask

        def make(e):
            return auto_mask(map_, apix, res_a=r, k_sigma=5.0, halves=(h1, h2), diameter_a=diameter_a, extend_a=e)
        try:
            mg, _, g = ab.measurable_mask(make, h1, h2, m, 3.0, note_kept=False)
        except Exception as e:      # the mask as made
            g = None
            log(f"[mask] growing the report mask failed ({e}); the mask as made")
        if g is not None:
            record["grow"] = dict(bias=g["bias"], tried=g["tried"], grown_a=g["grown_a"])
        if g is not None and g["grown_a"]:
            share0 = float(m.mean())
            m = mg
            record.update(grown_a=g["grown_a"], extend_a=g["extend_a"], box_share=round(float(m.mean()), 4))
            log(f"[mask] the report mask's 0.143 crossing is set by the mask correction (a mask small against the box, "
                f"f_r - f_m {g['bias']:+.3f} below k_r): grown by {g['grown_a']:g} A ({100 * share0:.1f} -> "
                f"{100 * float(m.mean()):.1f} % of the box)")
    if record.get("warning"):
        log(f"[mask] warning: {record['warning']}")
    return m


def solvent_mask_summary(summ: dict, records, prefix: str = "") -> dict:
    """A job's summary gets its report masks' checks (report_mask / refinecore.model_files records): solvent_mask = the
    record (records: one dict) or {name: record} (a dict of them, e.g. per class), and each record's warning among
    summ["warnings"] (prefixed "<name>: " for named ones). Returns summ."""
    if not records:
        return summ
    named = isinstance(records, dict) and not ("kind" in records or "warning" in records)
    summ["solvent_mask"] = records
    for nm, rec in (records.items() if named else [(None, records)]):
        w = (rec or {}).get("warning") or ((rec or {}).get("report") or {}).get("warning")
        if w:
            w = f"{prefix}{nm}: {w}" if nm else f"{prefix}{w}"
            if w not in summ.setdefault("warnings", []):
                summ["warnings"].append(w)
    return summ


def write_class_fsc(job: Job, k: int, h1, h2, mask, box_a: float, title: str, resolution_a: float | None = None,
                    mask_edge: dict | None = None, log=print, **curves):
    """classNN_fsc.json / .star / .xml of class k (1-based): the corrected (solvent mask, phase-randomised), unmasked and
    masked FSC of its half maps (tensors), plus the given curves; resolution_a: the one to record (default: of the
    corrected curve). mask_edge: a dict that receives the mask-edge check of the class (fscset.mask_edge_check in the
    mask, unless CELERIS_MASK_EDGE_CHECK is off: its curves core / edge_shell go into the file, the dict gets
    `numbers` = the class row's entries, fscset.mask_edge_digest, and `warning`) - the tomography classifications
    (TomoClass3D; ModeMaps of a tilt-stack Modes3D job), whose classes get no report_halves. Returns (corrected FSC, its resolution)."""
    from . import abinitio as ab
    from . import diagnostics as dg
    f_c, masked, _, unmasked, _ = ab.corrected_masked_fsc(h1, h2, mask, parts=True)
    r_c = ab.resolution_from_fsc(f_c, box_a)
    extra = {}
    if mask_edge is not None:
        from . import fscset
        if fscset.mask_edge_on():
            n = int(h1.shape[0])
            e = fscset._mask_edge_entry(h1, h2, mask, box_a / n, resolution_a if resolution_a else r_c, h1.device,
                                        fscset.content_shell(h1, h2), f"class{k:02d}_", log)
            if e is not None:
                extra = e["curves"]
                mask_edge.update(numbers=fscset.mask_edge_digest(e["record"]),
                                 warning=fscset.mask_edge_warning(e["record"]))
    dg.write_fsc(job.out(f"class{k:02d}_fsc.json")[:-5],
                 dict(corrected=f_c.cpu().numpy(), unmasked=unmasked.cpu().numpy(),
                      masked=masked.cpu().numpy(), **extra,
                      **{nm: np.asarray(c.cpu() if torch.is_tensor(c) else c) for nm, c in curves.items()}),
                 box_a, resolution_a=round(resolution_a if resolution_a else r_c, 3), title=title)
    return f_c, r_c


def _job_halves(job: Job, prefix: str):
    """(half1, half2, mask, apix) of a job's <prefix>half1_unfil.mrc / half2_unfil.mrc / mask.mrc, or None (missing,
    or an empty class: flat half maps)."""
    maps = []
    for nm in ("half1_unfil", "half2_unfil", "mask"):
        p = job.find(f"{prefix}{nm}.mrc")
        if p is None:
            return None
        v, apix = read_mrc(p)
        maps.append(torch.as_tensor(v))
    if not float(maps[0].std()) > 0:
        return None
    return maps[0], maps[1], maps[2], apix


def initial_model_resolutions(summ: dict) -> dict:
    """The resolutions of a one-model InitialModel's summary from abinitio.run's: resolution_a is the corrected FSC of
    the half maps the job wrote, in the mask it wrote (resolution_solvent_mask_a: what fsc.json, the page, JOBS.md and
    the report state), as a refinement's. abinitio.run's own resolution_a is the engine's number of its last iteration
    (the same mask, the half maps before the last reconstruction to b / 2 - 1): it could differ by a shell (5.86 beside
    5.77 A on the tutorial's map), so one job answered with two resolutions; kept as resolution_last_iteration_a when
    it differs."""
    sol, eng = summ.get("resolution_solvent_mask_a"), summ.get("resolution_a")
    out = dict(resolution_a=eng if sol is None else sol, resolution_solvent_mask_a=sol,
               resolution_unmasked_a=summ.get("resolution_unmasked_a"))
    if sol is not None and eng is not None and abs(float(eng) - float(sol)) > 1e-9:
        out["resolution_last_iteration_a"] = eng
    return out


def _initial_model_class_fsc(job: Job, M: int, summ: dict, clf=None, log=print) -> dict:
    """classNN_fsc.json per class, as the other multi-class jobs write them (Subtract / LocalRefine of a class read
    it): the FSC set of the class's half maps (fscset.py: corrected, tight, loose, spherical, unmasked) and its
    directional FSC. Returns {class: {numbers (for the class table), warnings}}."""
    from .fscset import class_numbers, report_halves
    models = summ.get("models") or []
    out = {}
    for r in range(1, M + 1):
        hm = _job_halves(job, f"class{r:02d}_")
        if hm is None:                                              # an empty class: no half maps to compare
            continue
        res = next((x.get("resolution_solvent_mask_a") for x in models if x.get("model") == r), None)
        rep = report_halves(job.out, f"class{r:02d}_", hm[0], hm[1], hm[2], hm[3], f"{job.name} class {r}",
                            max(float(clf.p.diameter_a), float(getattr(clf, "envelope_a", 0.0) or 0.0)) if clf is not None else None,
                            device=clf.dev if clf is not None else None, resolution_a=res, log=log)
        out[r] = dict(numbers=class_numbers(rep), warnings=[f"class {r}: {w}" for w in rep.get("warnings", [])])
    return out


def _initial_model_class_figures(job: Job, table: list, z, tag: str, sym: str):
    """The figures the other multi-class jobs have: map_views.png as the class summary (projections and sections per
    class with its size and resolution) and views_classes.png (angular distribution per class); per-class scf in the
    table."""
    from . import abinitio as ab
    from . import diagnostics as dg
    from . import plots3d
    maps = [read_mrc(job.find(f"class{r['cls']:02d}_map_nomask.mrc"))[0] for r in table]
    masks = [read_mrc(f)[0] if (f := job.find(f"class{r['cls']:02d}_mask.mrc")) else None for r in table]
    masks = [m if m is not None and m.shape == v.shape else None for m, v in zip(masks, maps)]
    labels = [f"class {r['cls']}" for r in table]
    plots3d.class_summary_pair(job.out("map_views.png"), maps, labels, [r["particles"] for r in table],
                               [r["resolution_solvent_mask_a"] or r["resolution_a"] or float("nan") for r in table], tag,
                               masks)
    model = np.asarray(z["model"])
    A = ab.euler_to_matrix(torch.as_tensor(z["rot"]).float(), torch.as_tensor(z["tilt"]).float(),
                           torch.as_tensor(z["psi"]).float())
    groups = []
    for i, r in enumerate(table):
        sel = model == r["cls"] - 1
        if sel.sum() >= 10:
            st = dg.angular_stats(A[torch.as_tensor(sel)], sym)
            groups.append((labels[i], np.asarray(z["rot"])[sel], np.asarray(z["tilt"])[sel], st))
            r["scf"] = st["scf"]
    if groups:
        plots3d.views_grid_figure(job.out("views_classes.png"), groups, tag, sym=sym)


def _sharpen_job_maps(project: Project, job: Job, s, classes=(0,), log=print, *, live_maps=None) -> dict:
    """The job's own sharpening and local resolution (settings sharpen / local_res / mtf / mtf_apix) of each map
    (classes: 0 for a single map, else the 1-based classes). A failure is logged, not fatal: the refinement stands."""
    if not getattr(s, "sharpen", False):
        return {}
    from .sharpen import sharpen_in_job
    out = {}
    for c in classes:
        try:
            aniso = getattr(s, "anisotropic_sharpen", False)
            r = sharpen_in_job(project, job, cls=c, mtf=s.mtf, mtf_apix=s.mtf_apix, local_res=s.local_res,
                               anisotropic=aniso, log=log, live_maps=live_maps if not c else None)
            out[str(c) if c else "map"] = {k: r[k] for k in ("resolution_a", "resolution_fsc05_a", "b_factor",
                                                             "mask_note", "guinier_fit", "local_resolution", "map", "warnings")
                                           if k in r}
        except Exception as e:                       # noqa: BLE001 - reported, the refinement's own results stand
            log(f"[sharpen] {job.name}{f' class {c}' if c else ''}: not sharpened ({e})")
            out[str(c) if c else "map"] = dict(error=str(e))
    return out if classes != (0,) else out.get("map", {})
