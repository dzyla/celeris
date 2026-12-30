# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The job rule book: per job type, what its result gives (Out), what it passes
on from its inputs (Carry), how it runs (Run, Stream), what follows (Then), how it is shown (UI) and its place in Live
(Live). One rule set for normal jobs and Live.

Phase P0: the data model, and an ADAPTER that fills every registered type's rules from today's constants and functions
(jobinputs_core HOLDS / OPTIONAL_HOLDS / MASK_WRITERS / holds / poses_of / images_of, scheduler, lanes, clearing,
project, pickjobs, livesession, livebranch, livesta, jobgraph). No caller reads the rules yet: they
are served per type (`rules` in /api/project/jobtypes, through uimeta.annotate) and compared with today's answers by
tests/test_rulebook_parity.py. Where today's copies of one rule disagree, `disagreements()` computes the difference
and KNOWN_DISAGREEMENTS lists the ones expected (the design's B-numbers); a fixed one is taken off the list.
Later phases move the facts into the JobSpecs and make today's names wrappers of this module. Type lists that several
modules read live here already (PICK2D_JOB_TYPES, MOVIE_JOBS, REFINEMENT_JOBS, TOMO_PARTICLE_JOBS,
TOMO_POSE_TABLE_JOBS, TEMPLATE_CLASS_JOBS, MODEL_JOBS, HELIX_TYPES), as do what follows a job (FOLLOW, EXPORT_AFTER,
COMMON_NEXT: jobinputs.suggest_next reads them) and the map-frame / poses tables of mapframe and jobinputs_apply
(FRAME_CARRY, REGION_MAKERS, FRAME_STARTS, WHOLE_MAP_READERS, CLASS_BY_PARTICLES, IMPLIED_MAP, START_MAP_INPUTS,
NO_INHERITED_POSES) - tests/test_rulebook_literals.py.

No heavy import at module level: the dashboard's process imports this."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import threading
from dataclasses import dataclass, field

from .pickjobs import PICK_JOB_TYPES

# what flows between jobs (today's HOLDS words; P2 splits "poses" into poses3d / poses2d - no stored meaning changes)
TERMS = ("movies", "micrographs", "picks", "images", "stacks", "poses", "classes2d", "classes", "map", "halves", "mask", "model",
         "templates", "helix", "modes", "tilts", "tomograms", "subvolumes")
NO_SOCKET = ("subvolumes",)              # terms without a node socket kind today (jobgraph.SOCKET)
GPU_CLASSES = ("many", "one", "shared", "none", "optional")
# an Out's `when` / `given`, a Carry's `when`: the condition a job of the type must meet (see _when)
WHENS = ("always", "never", "optional", "polish_poses", "pathway_poses", "has_classes", "table_rot")
EMPTY = (None, "", 0)
# job types whose result is a picks table on micrographs (2D; picks in tomograms: pickjobs.PICK_JOB_TYPES)
PICK2D_JOB_TYPES = ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "TemplateMatch", "FilamentPick",
                    "FilamentNet", "ImportPicks")
HAND_PICK_TYPES = ("ManualPick", "ImportPicks")   # picks whose one constant score means none (hand / imported picks):
#                                                   MergePicks lets them win a shared particle (mergepicks._kept)
# poses jobs whose own particles table holds the centres its poses are at (x_a / y_a: poses at its picks), its uids
# as an Extract of the picks has them through jobs_sources.template_match_uids
PICK_POSE_JOBS = ("TemplateMatch",)
# the movie chain: a job of these types starts it, its jobs run per movie (scheduler.MOVIE_JOBS)
MOVIE_JOBS = ("MotionCtf", "Pick", "Extract")
# refinements whose poses come with the map and half maps they were found against (jobs.REFINEMENT_JOBS)
REFINEMENT_JOBS = ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct", "Sieve")
# jobs that write structor_view/ (structor_view.py): their page shows each stage's results while they run
BUILD_VIEW_JOBS = ("Structor",)
# subtomogram particles held as tilt stacks (several tilt images per particle)
TOMO_PARTICLE_JOBS = ("TomoExtract", "TomoRefine3D", "TomoReconstructParticle", "TomoClass3D")
# tilt-stack particles at poses: jobs with a poses/ table (and their extraction's images)
TOMO_POSE_TABLE_JOBS = ("TomoRefine3D", "TomoReconstructParticle", "TomoClass3D")
# jobs whose 2D class averages Pick takes as templates (a Select: of 2D classes)
TEMPLATE_CLASS_JOBS = ("Class2D", "Select", "ClassAverages")
# jobs holding an atomic model with a model report (ligandreport / unexplained model inputs)
MODEL_JOBS = ("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelValidate")
# the jobs that hold "helix" (helindexjob.HELIX_TYPES)
HELIX_TYPES = ("HelicalSymmetry", "HelicalIndex", "HelicalSearch", "HelicalScan")

# map frames and poses (mapframe, jobinputs_apply)
FRAME_CARRY = {"Reconstruct": "poses", "SymExpand": "poses", "Modes3D": "poses",                    # type -> the
               "ParticleSets": "poses", "LocalRefine": "poses", "Sharpen": "refine", "DensityModify": "maps",  # parameter
               "Polish": "refine", "CtfRefine": "refine", "Select": "source", "Subtract": "poses"}             # carried
REGION_MAKERS = ("Reconstruct", "Refine3D", "Class3D", "LocalRefine", "HeteroRefine", "Modes3D")
FRAME_STARTS = ("Refine3D", "LocalRefine", "Class3D")   # jobs whose poses' frame holds only when their start map shares it
# half maps that are not independent reconstructions (jobinputs_core.modified_halves_source): the job type whose
# modified halves share what its prior made, the setting naming the job a map job took its half maps from (also the
# reference of a HALVES_MIXED operation), and the inputs that refuse such halves
MODIFIED_HALVES_JOBS = ("DensityModify",)
HALVES_SOURCE = {"Sharpen": ("refine",), "VolumeTools": ("map",)}
HALVES_MIXED = {"VolumeTools": ("operation", "arithmetic", "reference")}
INDEPENDENT_HALVES_INPUTS = (("Sharpen", "refine"), ("DensityModify", "maps"))
WHOLE_MAP_READERS = ("Class3D", "LocalRefine", "Subtract")   # jobs that may read the whole particle's map behind a
#                                                           reference (jobs.whole_map_job: consensus, subtraction)
NO_INHERITED_POSES = ("ExportParticles",)
START_MAP_INPUTS = {("SubParticles", "map")}    # map inputs not named reference... that a job reads at the poses
CLASS_BY_PARTICLES = ("Refine3D", "LocalRefine", "Class3D", "HeteroRefine")   # loaders that read the class map of
#                                               the class the particles are in (refinecore.reference: the largest)
HELICAL_CLASS_SOURCES = ("HeteroRefine",)  # jobs whose classes carry their own helical screw (jobinputs_apply.class_helix)
CLASS_HELIX_TYPES = ("Refine3D",)       # one-model refinements a helical class's screw goes on to (class_helix)
IMPLIED_MAP = ("Refine3D", "LocalRefine", "Class3D", "Subtract")   # jobs that read the poses job's map when no start
#                                                                   map is given (refine3d_job: reference = poses)
CTF_CHAIN_JOBS = ("CtfRefine",)     # jobs whose particles are another job's images with new CTF values (ctfrefine walks
#                                     back through them to the images they were given)
MOVIE_SOURCE_JOBS = ("Import",)     # the job a chain's movies come from (tutorial: the source of a resumed chain)
HALVES_REMADE_TYPES = ("SymExpand", "Subtract")    # jobs whose summary may say their halves were made again
#                                                    (halves_match_map False, split_rule: validation.remade_halves)
# Live catch-up: inputs a catch-up job is made without when one of these settings is set (deeppick_job refuses both
# together: a network and positives to train one)
CATCHUP_DROPPED_BY = {"DeepPick": dict(inputs=("positives",), by=("network",))}


@dataclass(frozen=True)
class Out:
    """One thing a job's own result holds. when: the condition under which a job of the type holds it (today's
    holds()). given: the condition under which the job itself is the answer when another job asks for it by default
    (today's poses_of) - None: as `when`; "never": held (accepted when named as an input) but the default comes from a
    Carry (Polish: poses with warp, its default poses stay the refinement's)."""
    what: str
    when: str = "always"
    given: str | None = None
    incremental: bool = False       # written item by item: a running job is a usable input (scheduler.FOLLOWS)
    kept_when_stopped: str = ""     # the catalog table a stopped / failed job keeps (scheduler.KEPT_WHEN_STOPPED)


@dataclass(frozen=True)
class Carry:
    """What a job passes on from one of its inputs. via: the parameter naming that input (several: the first one set).
    check "holds": only when that input's job holds the term; "type": only when it is of one of `types`. held: the
    carried term counts as held by this job (holds()); otherwise it is only where the term is found (poses_of /
    images_of). hop "near": the answer is the input's job; "origin": the job at the end of the chain; "table": the
    input's job, or for a selection (Select / ParticleSets: its table holds uids only) the job its poses come from.
    disputed: the design's B-number when only one of today's copies of the rule has this carry."""
    what: tuple
    via: tuple
    check: str = ""                 # "" / "holds" / "type"
    types: tuple = ()
    held: bool = False
    hop: str = "near"               # near / origin / table
    rows: str = "same"              # same / subset / copies
    disputed: str = ""
    empty: tuple = (None, "", 0)    # the values of `via` that name no job (a Select's source: 0 is looked up)
    required: bool = False          # asking for the term of a job whose chain does not reach it raises (images_of)


@dataclass(frozen=True)
class Stream:
    follow: tuple = ()              # job types it may start beside while they run (scheduler.FOLLOWS)
    min_items: int = 1              # items its running input must have made first (FOLLOW_MIN)
    live_any: bool = False          # a live job of the type starts whatever its input does (LIVE_ANY_INPUT)
    needs: tuple = ()               # fixed inputs a live job needs before it starts (LIVE_NEEDS)
    need_gb: float | None = None    # host memory Live wants free before it starts one (livesession LIVE_NEED_GB)


@dataclass(frozen=True)
class Run:
    gpu: str = "many"               # many / one / shared / none / optional (GPU_CLASSES)
    light: bool = False             # seconds, or straight to waiting (scheduler.LIGHT_JOBS)
    local_only: bool = False        # never on a cluster lane (lanes.LOCAL_ONLY)
    resumable: bool = False         # a stopped / failed one goes on from what it has (scheduler.RESUMABLE)
    restart: str = "in_place"       # in_place / copy (scheduler.RESTART_COPY)
    rebuild: str = "none"           # none / exact: purged files are made again from the parameters (project.REBUILDABLE)
    clear: str = "files"            # files / table (reads its inputs' tables only) / never (clearing.py)
    auto_select: bool = False       # the queue adds its Select (scheduler.AUTO_SELECT)
    stream: Stream | None = None
    per_job: tuple = ()             # parameters of a job that change these rules for it (PER_JOB): ask run_of(job)


@dataclass(frozen=True)
class Then:
    """A plain next step (FOLLOW): the job goes in as `inputs` of a job of `type` ("." = this job, another
    word = this job's parameter of that name)."""
    type: str
    inputs: dict
    text: str = ""
    settings: dict = field(default_factory=dict)
    when: str = ""                  # "" / "last" (after every other suggestion: ExportParticles)


@dataclass(frozen=True)
class UI:
    rail: str = ""                  # the group it is listed under (uimeta)
    page: str = ""                  # the page component (P5: dash.js renderStage's router; empty until then)
    hidden: bool = False
    build_view: bool = False        # the page shows what each stage found as the job runs (web/structorview.js)


@dataclass(frozen=True)
class Live:
    stages: tuple = ()              # the session stages a job of the type fills (livesession TYPES, livesta TYPES)
    mode: str = "round"             # stream (runs live, param `live`) / round
    rounds: str = ""                # "" / rounds3d / after_map / at_end / once_after (livebranch's lists)
    trigger: dict = field(default_factory=dict)     # the trigger a new Live node of the type starts with
    resumable: bool = False         # a Resume button on its card (livesession RESUMABLE)
    settings_stage: str = ""        # the stage whose settings option makes this type (control.SETTINGS_TYPE)


@dataclass(frozen=True)
class Rules:
    type: str
    outs: tuple = ()
    carries: tuple = ()
    run: Run = Run()
    then: tuple = ()
    ui: UI = UI()
    live: Live = Live()
    sockets: tuple = ()             # output socket kinds beside those of its outs (Class2D: particles)
    in_sockets: dict = field(default_factory=dict)      # input name -> the socket kinds it takes, best first
    tags: tuple = ()                # membership of today's type lists that have no field of their own (TAGS)


@dataclass(frozen=True)
class Offer:
    job: object                     # the job to take the term from (None: held, but no default provider)
    held: bool                      # counts as held by the asking job (holds())
    error: object = None            # the exception today's function raises when asked for the term (giver raises it)


# today's type lists kept as tags until a phase gives them a field or derives them: tag -> (module, constant)
TAGS = {"pick3d": ("pickjobs", "PICK_JOB_TYPES"), "mask_writer": ("jobinputs_core", "MASK_WRITERS"),
        "after_run": ("jobinputs_core", "AFTER_RUN"), "particle_job": ("project", "PARTICLE_JOBS"),
        "set_job": ("project", "SET_JOBS"), "class_job": ("project", "CLASS_JOBS"),
        "movie_job": ("scheduler", "MOVIE_JOBS"), "own_stacks": ("clearing", "OWN_STACKS"),
        "mic_reader": ("clearing", "MIC_READERS"),
        "map_setting": ("uimeta", "MAP_JOBS"), "mask_setting": ("uimeta", "MASK_JOBS")}
# The parameters by which the scheduler decides for one job otherwise than for its type (scheduler.wants_gpu /
# _table_only / beside): a type's Run holds the answer for a job with the default settings, run_of(job) the job's own
PER_JOB = {"PlaceMolecules": ("gpus",), "Subtract": ("revert",), "BestMicrographs": ("measure",),
           "Denoise": ("micrographs", "train_items", "network")}
# the term of a followed type that is written item by item, first match (a type in a scheduler.FOLLOWS value)
INCREMENTAL = ("micrographs", "picks", "images", "tomograms")

# The disagreements between today"s copies of one rule that are expected, each with what differs NOW,
# exactly as disagreements() computes it from the code: tests/test_rulebook_parity.py fails on an id that is not
# listed and on anything in a listed one that is not in its `now` (a copy that drifted further). A fix that landed:
# remove the entry, or what it fixed from `now` (default_poses is poses_of, which walks upstream:
# jobinputs_core.poses_lineage).
KNOWN_DISAGREEMENTS = ()


# ------------------------------------------------------------------------------------------------ what follows
# Read by jobinputs.suggest_next (which re-exports them) and by the adapter's `then`.
# The plain next steps of a job type: the job goes in as one input of the next type, always, in this order, after
# whatever suggest_next's own rules add (those depend on the result: resolution, warnings, what exists already).
# Inputs: "." = this job, another string = this job's parameter of that name (one of its own inputs); a step with an
# input missing is left out.
FOLLOW = {
    "Curate": (("Pick", {"micrographs": "."}, "pick the micrographs this curation kept"),
               ("DeepPick", {"micrographs": "."}, "pick the kept micrographs with the general learned model, nothing "
                                                   "to train: give the particle diameter"),
               ("ManualPick", {"micrographs": "."}, "pick a few of the kept micrographs by hand to train a picker on")),
    "MicrographSubset": (("Pick", {"micrographs": "."}, "pick only the micrographs of this subset"),
                         ("ManualPick", {"micrographs": "."}, "pick a few micrographs of this subset by hand to train a "
                                                              "picker on")),
    "ReviewPicks": (("Extract", {"picks": "."}, "cut the reviewed picks out of the micrographs"),),
    "MergePicks": (("Extract", {"picks": "."}, "cut the merged picks out of the micrographs"),
                   ("ReviewPicks", {"picks": "."}, "go through the merged picks on the micrographs by hand first")),
    "ImportPicks": (("Extract", {"picks": "."}, "cut the imported picks out of the micrographs"),
                    ("ReviewPicks", {"picks": "."}, "go through the imported picks on the micrographs by hand first")),
    "RebalanceViews": (("Reconstruct", {"particles": "select"}, "a map from the rebalanced particles at their poses: "
                                                                 "compare its cFAR and resolution with the full set's"),
                       ("Refine3D", {"particles": "select"}, "refine the rebalanced particles")),
    "SymExpand": (("LocalRefine", {"particles": "."}, "focused refinement of every symmetry copy (add a mask)"),
                  ("Class3D", {"particles": "."}, "3D classes of every symmetry copy"),
                  ("Subtract", {"particles": "."}, "subtract per symmetry copy (add a mask)")),
    "Subtract": (("LocalRefine", {"particles": "."}, "refine the subtracted region (add its mask)"),
                 ("Class3D", {"particles": "."}, "3D classes of the subtracted region")),
    "SubParticles": (("Class3D", {"particles": "."}, "3D classes of the sub-particles in C1: a part that breaks the "
                                                     "symmetry (a unique vertex, a partly occupied site)"),
                     ("Refine3D", {"particles": "."}, "refine the sub-particles (C1, or their own local symmetry) from "
                                                      "their poses, each half set from its own half map"),
                     ("LocalRefine", {"particles": "."}, "focused refinement of the sub-particles (add a mask of their "
                                                         "map)"),
                     ("Sharpen", {"refine": "."}, "sharpen the localized reconstruction and measure its local "
                                                  "resolution")),
    "DensityModify": (("FitModel", {"map": "."}, "fit an atomic model (a PDB id or file) into the modified map"),
                      ("ModelValidate", {"map": "."}, "compare an atomic model with the modified map (FSC, Q-scores)"),
                      ("MaskCreate", {"map": "."}, "a mask from the modified map")),
    "Modes3D": (("ModeMaps", {"modes3d": "."}, "maps along the modes, or classes of the particles' coordinates"),
                ("ModelMorph", {"frames": "."}, "an atomic model along a mode (fitted into each frame of its series)"),
                ("StatePathway", {"latent": "."}, "the free-energy landscape along the reproducible modes: states, "
                                                  "barriers, the path between them, maps and models per state")),
    "TomoImport": (("TomoMotionCtf", {"tilts": "."}, "motion correction and CTF of the tilt images"),),
    "TomoMotionCtf": (("TomoAlign", {"tilts": "."}, "align the tilt series"),),
    "TomoAlign": (("TomoReconstruct", {"tilts": "."}, "reconstruct the tomograms"),),
    "TomoReconstruct": (("TomoPick", {"tomograms": "."}, "pick the particles in the tomograms (template matching, "
                                                         "spheres, blobs)"),
                        ("MembraneSegment", {"tomograms": "."}, "find the membranes in the tomograms"),
                        ("TomoDewedge", {"tomograms": "."}, "fill the missing wedge and denoise (for looking and "
                                                            "segmentation)"),
                        ("TomoHandPick", {"tomograms": "."}, "pick by hand or review candidates: points, spheres, "
                                                             "filaments and surfaces clicked on the tomograms")),
    "TomoPick": (("TomoExtract", {"picks": "."}, "cut each pick out of the tilt series as a stack of 2D tilt images"),
                 ("TomoCropSubvolumes", {"picks": "."}, "cut each pick out of the tomogram as a 3D subtomogram (for "
                                                        "alignment and averaging in 3D, SubtomoRefine)"),
                 ("TomoHandPick", {"candidates": "."}, "review the candidates by hand: accept, reject or add picks")),
    "TomoHandPick": (("TomoExtract", {"picks": "."}, "cut each pick out of the tilt series as a stack of 2D tilt images"),
                     ("TomoCropSubvolumes", {"picks": "."}, "cut each pick out of the tomogram as a 3D subtomogram "
                                                            "(for alignment and averaging in 3D, SubtomoRefine)")),
    "DownloadCZPortal": (("TomoCropSubvolumes", {"picks": "."}, "cut the annotated particles out of the tomograms "
                                                              "as 3D subtomograms"),),
    "TomoImportDynamo": (("TomoCropSubvolumes", {"picks": "."}, "cut the particles out of the tomograms as 3D "
                                                                 "subtomograms with their missing wedges"),
                         ("TomoExportDynamo", {"picks": "."}, "write the table again (with its other columns) for "
                                                              "Dynamo"),),
    "TomoCropSubvolumes": (("SubtomoRefine", {"subvolumes": "."}, "align and average the subtomograms in rounds, "
                                                                   "with a gold standard (Castaño-Díez et al. 2012)"),),
    "SubtomoRefine": (("TomoExtract", {"picks": "."}, "cut the particles again as 2D tilt stacks at the refined "
                                                       "positions and poses (then Refine in tomograms)"),
                      ("TomoCropSubvolumes", {"picks": "."}, "cut the subtomograms again at the refined positions "
                                                             "(e.g. less binning) for another subtomogram averaging"),
                      ("MaskCreate", {"map": "."}, "a solvent or focus mask from the average"),
                      ("TomoExportDynamo", {"picks": "."}, "the refined table, tomogram list, data folder and "
                                                           "average as Dynamo files")),
    "TomoExtract": (("TomoReconstructParticle", {"stacks": "."}, "a first map at the picks' poses, with half maps"),
                    ("Class2D", {"particles": "."}, "2D classes of the particles (each its tilt image nearest 0 deg): "
                                                    "drop junk picks before refinement"),
                    ("TomoRefine3D", {"stacks": "."}, "subtomogram refinement of the particles' poses (give a "
                                                      "reference)")),
    "TomoReconstructParticle": (("TomoRefine3D", {"stacks": "."}, "refine the particles' poses from this map"),
                                ("Sharpen", {"refine": "."}, "sharpen the map and measure its local resolution")),
    "TomoRefine3D": (("TomoCtfRefine", {"stacks": "."}, "per-tilt defocus and scale against these half maps"),
                     ("TomoPolish", {"stacks": "."}, "per-tilt shift corrections against these half maps"),
                     ("TomoExtract", {"picks": "."}, "cut the particles again at their refined positions (e.g. finer "
                                                     "binning)"),
                     ("Sharpen", {"refine": "."}, "sharpen the map and measure its local resolution"),
                     ("TomoClass3D", {"stacks": "."}, "3D classes of the refined particles at their poses")),
    "TomoClass3D": (("TomoRefine3D", {"stacks": "."}, "refine the classes you keep (Classes)"),),
    "TomoCtfRefine": (("TomoPolish", {"stacks": "stacks", "tilts": "."}, "per-tilt shift corrections of the "
                                                                          "CTF-refined tilt series"),
                      ("TomoExtract", {"picks": "stacks", "tilts": "."}, "extract again from the corrected tilt "
                                                                          "series"),
                      ("TomoReconstruct", {"tilts": "."}, "tomograms phase-flipped at the corrected defocus, to look "
                                                          "at and pick on", {"ctf": "flip"})),
    "TomoPolish": (("TomoExtract", {"picks": "stacks", "tilts": "."}, "extract again from the polished tilt series "
                                                                       "(e.g. at bin 1)"),
                   ("TomoReconstruct", {"tilts": "."}, "tomograms with the polished tilt alignment (shifts, image "
                                                       "warp; set ctf flip or deconv to use its defocus), to look at "
                                                       "and pick on")),
}
# the job types whose particles ExportParticles writes: it is their last suggestion, never the only one (a job with no
# other next step, e.g. the rejected half of a 2D selection, gets none)
EXPORT_AFTER = ("Extract", "Polish", "CtfRefine", "Subtract", "SubParticles", "Select", "SymExpand", "Class2D", "InitialModel",
                "Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "Reconstruct", "Sieve", "ImportParticles", "ModeMaps",
                "ParticleSets", "TomoRefine3D")
# The job page's short "more" menu beside the Next button: per job type, the next job types in the order they are run,
# counted as (input job type -> job type made from it) pairs in lab project catalogs (dashboard-made jobs in 13
# hand-run projects weighed x3 over their API-made ones, ties by 2023 scripted projects:
# scripts/count_next_pairs.py). Counts "a+b|c+d" = hand-run dashboard + hand-run other | scripted dashboard +
# scripted other. Only rows suggest_next's rules give are listed, in this order (warnings and steps the result asks for, `lift`,
# first); a type not named here is reached through the menu's "Other job types..." (the New job page, this job as the
# input). A job type without an entry keeps the rules' order. The pages leave out a step that has a button of its own
# (Make a mask..., Review picks..., Edit filaments by hand...).
#   Refine3D: Refine3D 17+81|94+1015, DensityModify 11+5|21+46, CtfRefine 4+20|106+468, Polish 0+9|19+151,
#     LocalRefine 0+2|21+843, Class3D 2+7|61+240, Sharpen 0+58|18+162, HeteroRefine 0+3|18+629; rare: SymExpand
#     1+1|20+90, Sieve 2+1|6+8, Subtract 0+0|22+95, SubParticles 0, BestMicrographs 0, ExportParticles 0+0|-
#   Extract: Refine3D 5+51|121+4818, Class2D 14+21|183+918, CtfRefine 2+11|58+262, Reconstruct 1+3|28+755,
#     InitialModel 0+4|22+272, Polish 0+4|2+33, HeteroRefine 0+3|6+764, Class3D 0+2|20+1434; rare: ParticleSets
#     0+0|132+421, ExportParticles 0+1|18+114
#   Class2D: Select 16+34|1427+1297, InitialModel 0+11|31+508; rare: ExportParticles 0+0|2+16
#   Select: Refine3D 8+16|207+1227, InitialModel 7+17|153+938, Class2D 1+9|124+55, Class3D 1+0|38+143, Extract
#     0+9|0+46, CtfRefine 0+3|18+100; rare: DeepPick 0+1|-, ParticleSets 0+0|26+91, ExportParticles 0+0|8+92
#   InitialModel: Refine3D 6+33|164+1385, Extract 0+6|0+83, Select 1+1|2+11, HeteroRefine 0+2|7+68
#   Class3D: Refine3D 3+3|10+59, Select 2+4|23+120, CtfRefine 0+0|5+31, LocalRefine 0+0|4+18
#   HeteroRefine: Refine3D 0+3|2+62, Select 0+0|4+53, Sharpen 0+0|1+23
#   CtfRefine: Refine3D 12+47|32+411, Polish 0+10|3+46, CtfRefine 2+2|6+36, LocalRefine 1+2|5+29, Class3D 1+2|5+7
#   Polish: Refine3D 4+10|6+129, CtfRefine 0+4|3+30, Class3D 0+3|1+5, Sieve 1+0|0+0
#   LocalRefine: Class3D 0+0|2+8, Subtract 0+0|2+8, Refine3D 0+0|1+5, CtfRefine 0+0|1+4, Sieve 0+0|1+4
#   MotionCtf: Pick 4+11|36+908, Curate 1+2|119+39, DeepPick 1+2|17+537, ManualPick 1+2|12+21, MotionCtf (CTF
#     refit) 0+0|12+33
#   Curate: Pick 0+3|14+146, DeepPick 1+1|0+15, ManualPick 0+0|8+0
#   Pick: Extract 1+33|34+914, DeepPick 0+0|0+36, ReviewPicks 0+1|0+18; DeepPick: Extract 1+2|17+30, DeepPick
#     0+0|0+241; ManualPick: Extract 2+2|6+4, DeepPick 0+1|0+4
#   TemplateMatch: Extract 1+4|6+16, Reconstruct 1+2|4+73, Refine3D 0+2|0+3, PlaceMolecules 0+0|4+11
#   DensityModify: RefineModel 5+7|1+7, Refine3D 6+3|5+12, FitModel 5+0|8+24, Structor 4+0|6+0, ModelFromSequence
#     2+1|0+4, ModelValidate 1+0|0+5
#   MaskCreate: Refine3D 10+1|21+52, LocalRefine 1+2|22+853, Class3D 0+0|8+35, Subtract 0+0|22+94
#   ImportMap: RefineModel 3+7|8+306, Refine3D 0+1|11+3198, FitModel 1+1|0+167, ModelValidate 1+0|6+106, Structor
#     0+0|18+99; rare: Projections 0+0|20+40, VolumeTools 0+0|2+74, DensityModify 0+0|6+9, Sharpen 0+0|2+11
#   Reconstruct: Refine3D 1+3|8+325, Polish 0+4|0+3; Sieve: Refine3D 1+0|2+6; SymExpand: LocalRefine 1+1|5+25,
#     Refine3D 0+0|2+10, Class3D 0+0|2+9, Subtract 0+0|2+9; Subtract: Refine3D 0+0|14+60, Class3D 0+0|10+53,
#     LocalRefine 0+0|11+44; FitModel: RefineModel 3+5|1+101, ModelValidate 1+0|1+173, ModelMap 0+1|1+31;
#     RefineModel: RefineModel 3+7|13+26, ModelValidate 3+0|5+98; ParticleSets: ParticleSets 0+0|32+116,
#     InitialModel 0+0|2+94, Class2D 0+0|4+23, Class3D 0+0|6+18, Refine3D 0+0|2+12
COMMON_NEXT = {
    "Refine3D": ("Refine3D", "DensityModify", "CtfRefine", "Polish", "LocalRefine", "Class3D", "Sharpen",
                 "HeteroRefine"),
    "LocalRefine": ("LocalRefine", "CtfRefine", "Class3D", "Refine3D", "Sharpen", "Subtract"),
    "Extract": ("Refine3D", "Class2D", "CtfRefine", "Reconstruct", "InitialModel", "Polish", "HeteroRefine",
                "Class3D", "Extract"),
    "ImportParticles": ("Refine3D", "Class2D", "CtfRefine", "Reconstruct", "InitialModel", "Polish", "HeteroRefine",
                        "Class3D"),
    "Class2D": ("Select", "InitialModel"),
    "Select": ("Refine3D", "InitialModel", "Class2D", "Class3D", "Extract", "CtfRefine", "LocalRefine"),
    "InitialModel": ("Refine3D", "Extract", "Select", "HeteroRefine"),
    "Class3D": ("Refine3D", "Select", "CtfRefine", "LocalRefine"),
    "HeteroRefine": ("Refine3D", "Select", "CtfRefine", "Sharpen"),
    "CtfRefine": ("Refine3D", "Polish", "CtfRefine", "LocalRefine", "Class3D"),
    "Polish": ("Refine3D", "CtfRefine", "Class3D", "Sieve"),
    "MotionCtf": ("Pick", "Curate", "DeepPick", "ManualPick", "RefitCtf"),
    "Curate": ("Pick", "DeepPick", "ManualPick"),
    "Pick": ("Extract", "DeepPick", "FilamentNet", "ReviewPicks", "FilamentPick"),
    "DeepPick": ("Extract", "DeepPick", "ReviewPicks"),
    "ManualPick": ("Extract", "DeepPick", "ReviewPicks"),
    "TemplateMatch": ("Extract", "Reconstruct", "Refine3D", "PlaceMolecules"),
    "Sharpen": ("DensityModify", "LocalRefine", "FitModel", "ModelFromSequence", "Structor", "ModelValidate"),
    "DensityModify": ("Refine3D", "RefineModel", "FitModel", "Structor", "ModelFromSequence", "ModelValidate"),
    "MaskCreate": ("Refine3D", "LocalRefine", "Class3D", "Subtract"),
    "ImportMap": ("RefineModel", "Refine3D", "FitModel", "ModelValidate", "Structor", "ModelFromSequence"),
    "Reconstruct": ("Refine3D", "Polish", "Sharpen"),
    "Sieve": ("Refine3D", "Sharpen", "CtfRefine"),
    "SymExpand": ("LocalRefine", "MaskCreate", "Refine3D", "Class3D", "Subtract"),
    "Subtract": ("Refine3D", "Class3D", "LocalRefine"),
    "FitModel": ("RefineModel", "ModelValidate", "ModelMap"),
    "ModelFromSequence": ("RefineModel", "ModelValidate", "ModelMap"),
    "Structor": ("RefineModel", "ModelValidate", "ModelMap"),
    "RefineModel": ("RefineModel", "ModelValidate", "ModelMap"),
    "ParticleSets": ("ParticleSets", "InitialModel", "Class2D", "Class3D", "Refine3D"),
}


# ------------------------------------------------------------------------------------------------ the adapter
def _reg():
    from .jobinputs_core import _reg as reg
    return reg()


def sample(t: str, reg: dict | None = None, **params):
    """A queued job of the type with its default settings (and these parameters): what the scheduler's per-job
    functions are asked about when the question is of the type."""
    from .jobspec import params_of
    from .project import Job
    sp = (reg or _reg()).get(t)
    try:
        base = params_of(sp.settings()) if sp is not None else {}
    except Exception:                               # noqa: BLE001 - settings with a required field (Import's movies)
        base = {}
    return Job(0, t, f"000_{t.lower()}", "", dict(base, **params), [], "queued", os.devnull)


def follow_min(job) -> int:
    """Items a job's running input must have made before the queue starts it beside that input (scheduler.beside:
    FOLLOW_MIN, a Denoise job's training items)."""
    from . import scheduler as sc
    if job.type == "Denoise":
        from .denoise import follow_min as denoise_min
        return int(denoise_min(job))
    if job.type == "Class2D":                       # (a streaming Class2D starts at once and waits inside: beside)
        return 0
    return int(sc.FOLLOW_MIN.get(job.type, 1))


def _gpu(job) -> tuple:
    """(gpu class, light) of a job by the scheduler's own functions (cpu_only, light)."""
    from . import scheduler as sc
    t = job.type
    gpu = "none" if sc.cpu_only(job) else "shared" if t in sc.SHARED_GPU else "one" if t in sc.ONE_GPU else "many"
    return gpu, bool(sc.light(job))


def _stream(t: str, job=None) -> Stream | None:
    from . import scheduler as sc
    from .livesession import jobs as live_jobs
    st = Stream(follow=tuple(sc.FOLLOWS.get(t, ())), min_items=follow_min(job or sample(t)),
                live_any=t in sc.LIVE_ANY_INPUT, needs=tuple(sc.LIVE_NEEDS.get(t, ())),
                need_gb=live_jobs.LIVE_NEED_GB.get(t))
    return None if st == Stream() else st


# a Live extraction cut at the box its refinements fit with padding (pipeline_jobs.live_box) and the refinement it
# plans for (pipeline_jobs.live_refine_box)
LIVE_BINNED = "Extract"
LIVE_REFINE = "Refine3D"
LIVE_GATES = ("Curate",)    # micrograph gates a Live session makes live (livesession.movies: limits applied as
                            # micrographs come): they stream
TOMOGRAM_COPY_READERS = PICK_JOB_TYPES + ("MembraneSegment",)   # tomograms inputs that take a Denoise /
                            # TomoDewedge job only when it holds tomograms (jobinputs_core.STATE_CHECKS)
# a continuous refinement's round kept as jobs for the Live nodes (livebranch._pose_round / _map_round): its poses an
# import of particles (params live_pose_round), its map and half maps an import of a map (live_map_round)
POSE_ROUND = "ImportParticles"
MAP_ROUND = "ImportMap"


def pose_round(job) -> bool:
    """A refinement round's poses kept as a job for the Live nodes (an import marked live_pose_round)."""
    return job is not None and job.type == POSE_ROUND and bool((job.params or {}).get("live_pose_round"))


def map_round(job) -> bool:
    """A refinement round's map and half maps kept as a job for the Live nodes (an import marked live_map_round)."""
    return job is not None and job.type == MAP_ROUND and bool((job.params or {}).get("live_map_round"))


MADE_AS = {"RefitCtf": "MotionCtf"}    # a form type whose job is made as another type (ctfrefit: a MotionCtf job
                                       # with refit_from): it runs by that type's rules


def _run(t: str, reg: dict | None = None) -> Run:
    from . import clearing, lanes, project
    from . import scheduler as sc
    form, t = t, MADE_AS.get(t, t)                      # (what it may start beside: the form type's own)
    job = sample(t, reg)
    gpu, light = _gpu(job)
    if t in sc.GPU_OPTIONAL:                            # on the CPU unless its gpus setting names a GPU
        gpu = "optional"
    return Run(gpu=gpu, light=light, local_only=t in lanes.LOCAL_ONLY, resumable=t in sc.RESUMABLE,
               restart="copy" if t in sc.RESTART_COPY else "in_place",
               rebuild="exact" if t in project.REBUILDABLE else "none",
               clear="never" if t in clearing.NEVER else "table" if t in clearing.TABLE_ONLY else "files",
               auto_select=t in sc.AUTO_SELECT, stream=_stream(form, job if form == t else None),
               per_job=tuple(PER_JOB.get(t, ())))


def run_of(job) -> Run:
    """The Run rules of one job: its type's, with what the scheduler decides by the job's own parameters (PER_JOB:
    a PlaceMolecules given a GPU, a reverting Subtract, a BestMicrographs that only ranks, a Denoise's training
    items)."""
    r = rules_of(job.type)
    if r is None:
        raise KeyError(f"jobrules: {job.type} is not a registered job type")
    gpu, light = _gpu(dataclasses.replace(job, type=MADE_AS[job.type]) if job.type in MADE_AS else job)
    st = r.run.stream
    if st is not None:
        st = dataclasses.replace(st, min_items=follow_min(job))
    return dataclasses.replace(r.run, gpu=gpu, light=light, stream=st)


def _outs(t: str, reg: dict) -> tuple:
    from . import scheduler as sc
    from .jobinputs_core import OPTIONAL_HOLDS, type_holds
    held = type_holds(t, reg)
    followed = {x for v in sc.FOLLOWS.values() for x in v}
    inc = next((w for w in INCREMENTAL if w in held), None) if t in followed else None
    kept = sc.KEPT_WHEN_STOPPED.get(t, "")
    kept_on = next((w for w in INCREMENTAL if w in held), None) if kept else None
    out = []
    for w in held:
        when = "optional" if w in OPTIONAL_HOLDS.get(t, ()) else "always"
        given = None
        if t == "StatePathway" and w == "poses":
            when = "pathway_poses"
        if t == "ImportParticles" and w == "poses":     # held by its type; the default poses only with pose columns
            given = "table_rot"
        out.append(Out(w, when, given, incremental=w == inc, kept_when_stopped=kept if w == kept_on else ""))
    if t == "Polish" and "poses" not in held:           # with warp: poses of its own, never the default (polish_poses)
        out.append(Out("poses", "polish_poses", "never"))
    if t == "InitialModel" and "classes" not in held:   # with several models (project.has_classes)
        out.append(Out("classes", "has_classes"))
    return tuple(out)


def _carries(t: str, reg: dict, outs: tuple) -> tuple:
    from .jobinputs_core import PARTICLES_FROM
    own = {o.what for o in outs if o.given != "never"}
    out = []
    # (jobinputs_core.holds / _own_poses, in their order: the poses a job holds or names. poses_of walks on upstream
    # through 2D classes, selections and extractions - jobinputs_core.poses_lineage, several candidates ranked by
    # their coverage of the particles' uids - which phase P2 writes as carries)
    if "poses" not in own:
        if t == "Select":
            out.append(Carry(("poses",), ("source",), check="holds", held=True, rows="subset", empty=(None, ""),
                             hop="table"))
        if t in ("Polish", "CtfRefine"):
            out.append(Carry(("poses",), ("refine",), empty=(None, "")))
        if t == "ParticleSets":
            out.append(Carry(("poses",), ("poses",), held=True, rows="subset", hop="table"))
    if "images" not in own:
        # images_of: the parameter `particles_from` followed to a job holding images - asked of every type today,
        # also one whose inputs name no such job (a Curate made with a particles parameter); P2 keeps it on the types
        # that have the input
        sp = reg.get(t)
        key = sp.particles_from if sp is not None else PARTICLES_FROM.get(t, "particles")
        out.append(Carry(("images",), (("select",) if t == "InitialModel" else ()) + (key,), hop="origin", required=True))
    return tuple(out)


def _then(t: str) -> tuple:
    rows = [Then(r[0], dict(r[1]), r[2], dict(r[3]) if len(r) > 3 else {}) for r in FOLLOW.get(t, ())]
    if t in EXPORT_AFTER:
        rows.append(Then("ExportParticles", {"particles": "."}, "", {}, "last"))
    return tuple(rows)


def _live(t: str) -> Live:
    from . import livebranch as lb
    from . import livesta
    from .livesession import control, state
    stages = tuple(s for s, ts in state.TYPES.items() if t in ts) + tuple(s for s, ts in livesta.TYPES.items() if t in ts)
    sta = any(t in ts for ts in livesta.TYPES.values())
    rounds = ("once_after" if t in lb.ONCE_AFTER else "after_map" if t in lb.AFTER_MAP else "rounds3d"
              if t in lb.ROUNDS_3D else "at_end" if t in lb.AT_END else "")
    return Live(stages=stages, mode="stream" if t in state.LIVE_JOBS + LIVE_GATES or sta else "round",
                rounds=rounds,
                trigger=dict(lb.default_trigger(t)), resumable=t in state.RESUMABLE,
                settings_stage=next((s for s, x in control.SETTINGS_TYPE.items() if x == t), ""))


def _ui(t: str) -> UI:
    from . import uimeta
    g = uimeta._order().get(t)
    return UI(rail=g[0] if g else uimeta.FALLBACK_GROUP, hidden=t in uimeta.HIDDEN, build_view=t in BUILD_VIEW_JOBS)


def _tags(t: str) -> tuple:
    import importlib
    out = []
    for tag, (mod, name) in TAGS.items():
        if t in getattr(importlib.import_module(f".{mod}", __package__), name, ()):
            out.append(tag)
    return tuple(out)


def adapt(t: str, reg: dict | None = None) -> Rules:
    """The rules of one registered job type, read from today's constants and functions."""
    from . import jobgraph
    reg = reg or _reg()
    sp = reg.get(t)
    outs = _outs(t, reg)
    ins = {i.name: tuple(jobgraph.input_kinds(i)) for i in (sp.inputs if sp is not None else ())}
    return Rules(type=t, outs=outs, carries=_carries(t, reg, outs), run=_run(t, reg), then=_then(t), ui=_ui(t),
                 live=_live(t), sockets=("particles",) if t == "Class2D" else (), in_sockets=ins, tags=_tags(t))


_STATE: tuple = ({}, {})                 # (the book, its served blocks): one object, replaced whole, so a served
_LOCK = threading.Lock()                 # block is always kept with the book it was made from


def book(refresh: bool = False) -> dict:
    """{job type: Rules} of every registered type (movie, particle and tomography jobs). Built once per process:
    refresh=True reads today's constants again (tests that change one)."""
    global _STATE
    if refresh or not _STATE[0]:
        with _LOCK:                                 # (two requests at once: one build, never a half-filled book)
            if refresh or not _STATE[0]:
                reg = _reg()
                _STATE = ({t: adapt(t, reg) for t in reg}, {})
    return _STATE[0]


def rules_of(t: str) -> Rules | None:
    return book().get(t)


def types(**want) -> tuple:
    """The job types whose rules match: a Run field (resumable=True, gpu="one", local_only=True ...), tag="pick3d",
    out="picks", stage="pick", live_mode="stream". In registry order."""
    def ok(r: Rules) -> bool:
        for k, v in want.items():
            if k == "tag":
                got = v in r.tags
            elif k == "out":
                got = any(o.what == v for o in r.outs)
            elif k == "stage":
                got = v in r.live.stages
            elif k == "live_mode":
                got = r.live.mode == v
            elif k in ("follow", "live_any"):
                got = getattr(r.run.stream or Stream(), k) == v
            else:
                got = getattr(r.run, k) == v
            if not got:
                return False
        return True
    return tuple(t for t, r in book().items() if ok(r))


def follows() -> dict:
    """{type: the types it may start beside} (scheduler.FOLLOWS, from the rules)."""
    return {t: r.run.stream.follow for t, r in book().items() if r.run.stream and r.run.stream.follow}


def may_offer(t: str) -> tuple:
    """The terms a job of the type may hold: its outs, and what it carries as held (the static closure)."""
    r = rules_of(t)
    if r is None:
        return ()
    return tuple(dict.fromkeys([o.what for o in r.outs] + [w for c in r.carries if c.held for w in c.what]))


def out_sockets(t: str, params: dict | None = None, src_type: str | None = None) -> list:
    """The output socket kinds of a job of the type (jobgraph.outputs, from the rules): its outs' kinds, a held carry's
    when its input is there (Select: a source of a type holding the term; a parameter: set), and the type's own."""
    from .jobgraph import KINDS, SOCKET
    r = rules_of(t)
    if r is None:
        return []
    held = {o.what for o in r.outs if o.when != "has_classes" and o.given != "never"}
    for c in r.carries:
        if not c.held:
            continue
        if c.check == "holds":
            sr = rules_of(src_type) if src_type else None
            if sr is not None:
                held |= {w for w in c.what if any(o.what == w and o.when != "has_classes" and o.given != "never"
                                                  for o in sr.outs)}
        elif any((params or {}).get(k) not in EMPTY for k in c.via):
            held |= set(c.what)
    kinds = {SOCKET[h] for h in held if h in SOCKET} | set(r.sockets)
    if not kinds:                                   # (holds nothing with a socket: what the inputs naming it take it as)
        from .jobgraph import _taken_as
        kinds = set(_taken_as(t, _reg()))
    return [k for k in KINDS if k in kinds]


# ------------------------------------------------------------------------------------------------ the walk
def _when(cond: str, project, job, what: str) -> bool:
    from . import jobinputs_core as core
    if cond == "always":
        return True
    if cond == "never":
        return False
    if cond == "optional":
        return core._optional_held(job, what)
    if cond == "polish_poses":
        return bool(core.polish_poses(project, job))
    if cond == "pathway_poses":
        return bool(core.pathway_poses(job))
    if cond == "has_classes":
        from .project import has_classes
        return bool(has_classes(job))
    if cond == "table_rot":
        try:
            return "rot" in project.table(job, "particles").columns
        except (OSError, ValueError, KeyError):
            return False
    raise ValueError(f"jobrules: unknown condition {cond!r}")


def offers(project, job, disputed: bool = False, _memo: dict | None = None, _seen: frozenset = frozenset()) -> dict:
    """{term: Offer} of a job: its own Outs whose condition holds, then each Carry followed through its `via` input
    (the generic lineage walk). `held` terms are what holds() answers; offers["poses"].job is the poses the job holds or
    names (jobinputs_core._own_poses: poses_of's first step), offers["images"].job is images_of. disputed=True also
    follows the carries only one of today's copies has (none since B5). Not used by callers in P0
    (tests/test_rulebook_parity.py compares it with today's functions)."""
    memo = {} if _memo is None else _memo
    key = (job.id, disputed)
    if key in memo:
        return memo[key]
    r = rules_of(job.type)
    out: dict = {}
    if r is None:
        return out
    decided = set()
    for o in r.outs:
        held = _when(o.when, project, job, o.what)
        if o.given != "never":
            decided.add(o.what)                         # its type holds the term: no carry is asked
        given = o.given != "never" and (held if o.given is None else held and _when(o.given, project, job, o.what))
        if held or given:
            out[o.what] = Offer(job if given else None, held)
    seen = _seen | {job.id}

    def put(w, giver, held, error=None):
        out[w] = Offer(giver, (w in out and out[w].held) or held, error)

    for c in r.carries:
        if c.disputed and not disputed:
            continue
        todo = [w for w in c.what if w not in decided and not (w in out and out[w].job is not None)]
        if not todo:
            continue
        ref = next((v for v in (job.params.get(k) for k in c.via) if v not in c.empty), None)
        if c.required and (ref is None or isinstance(ref, (list, tuple))):     # (images_of's two refusals)
            why = "holds no particles" if ref is None else "is made from several particle sets"
            for w in todo:
                put(w, None, False, ValueError(f"{job.name} {why}"))
            continue
        if ref is None:
            continue
        try:
            src = project.job(ref)
        except (KeyError, ValueError, LookupError, TypeError) as e:
            # the input's job is gone: asking for the term raises as today's lookup does (poses_of); a term held by
            # the parameter alone stays held (a ParticleSets that kept poses: holds()); default_poses answers None
            if not c.disputed:
                for w in todo:
                    put(w, None, c.held and c.check != "holds", e)
            continue
        if src.id in seen:
            continue
        if c.check == "type" and src.type not in c.types:
            continue
        so = offers(project, src, disputed, memo, seen) if c.check == "holds" or c.hop in ("origin", "table") else {}
        from .jobinputs_core import SELECTION_TYPES
        for w in todo:
            if c.check == "holds" and not (w in so and so[w].held):
                continue
            if c.hop == "near" or (c.hop == "table" and src.type not in SELECTION_TYPES):
                put(w, src, c.held)
            elif w in so:
                put(w, so[w].job, c.held, so[w].error)
    memo[key] = out
    return out


def held(project, job) -> set:
    """The terms the job holds (jobinputs_core.holds, by the walk)."""
    return {w for w, o in offers(project, job).items() if o.held}


def giver(project, job, term: str, disputed: bool = False):
    """The job the term is taken from (_own_poses: term "poses"; images_of: "images"), None when there is none; raises
    what today's function raises (images_of: a job without particles, or made from several sets; a reference to a job
    that is gone)."""
    o = offers(project, job, disputed).get(term)
    if o is not None and o.error is not None:
        raise o.error
    return o.job if o is not None else None


# ------------------------------------------------------------------------------------------------ served
def _plain(v):
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return v


def served(t: str) -> dict:
    """The type's rules as the job-type JSON holds them (`rules` of /api/project/jobtypes): offers (its outs),
    carries, run, then, ui, live, sockets {out, inputs}, tags. {} for a type that is not registered."""
    book()
    bk, kept = _STATE                               # (the pair: a refresh meanwhile makes a new one)
    r = bk.get(t)
    if r is None:
        return {}
    if t not in kept:
        kept[t] = dict(offers=_plain(r.outs), carries=_plain(r.carries), run=_plain(r.run), then=_plain(r.then),
                          ui=_plain(r.ui), live=_plain(r.live),
                        sockets=dict(out=out_sockets(t), inputs=_plain(r.in_sockets)), tags=list(r.tags))
    return kept[t]


# ------------------------------------------------------------------------------------------------ disagreements
# the dashboard-script constants that copy a rule today (a page that reads the served rules: off this list)
JS_COPIES = ()    # dash.js copies still compared (none: RESUMABLE, FOLLOWS, NEXT, HALF_RECORD_JOBS read the served rules)


def _js_const(name: str, file: str = "dash.js", src: str | None = None):
    """A `const NAME = [...]` / `{...}` literal of a dashboard script as Python data (strings in either quote, bare
    keys, trailing commas, comments). None when the script declares no such constant; ValueError when it declares one
    that is not read as plain data - a comparison is never dropped silently."""
    if src is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", file)
        with open(path, encoding="utf-8") as f:
            src = f.read()
    if not re.search(r"\bconst\s+%s\b" % re.escape(name), src):
        return None
    m = re.search(r"\bconst\s+%s\s*=\s*(\[.*?\]|\{.*?\})\s*;" % re.escape(name), src, re.S)
    if not m:
        raise ValueError(f"jobrules: {file} declares {name}, but not as a list or object literal")
    txt = re.sub(r"(?m)(^|\s)//.*$", r"\1", re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S))
    txt = re.sub(r"'((?:[^'\\]|\\.)*)'", lambda q: json.dumps(q.group(1)), txt)
    txt = re.sub(r"([{,]\s*)([A-Za-z_$][\w$]*)\s*:", r'\1"\2":', txt)
    txt = re.sub(r",(\s*[\]}])", r"\1", txt)
    try:
        return json.loads(txt)
    except ValueError as e:
        raise ValueError(f"jobrules: {name} of {file} is not read as plain data ({e})") from None


class _Stub:
    """A two-job project for a rule asked of the code itself: job(ref) by id."""

    def __init__(self, *jobs):
        self._j = {j.id: j for j in jobs}

    def job(self, ref):
        return self._j[int(getattr(ref, "id", ref))]


def _stub_job(i: int, t: str, **params):
    from .project import Job
    return Job(i, t, f"{i:03d}_{t.lower()}", "", params, [], "finished", os.devnull)


def _suggest_sources(reg: dict) -> set:
    """The types jobinputs has a next step for: FOLLOW's keys and the types suggest_next compares a job's type with."""
    import ast
    import inspect
    from . import jobinputs
    out = set(FOLLOW)
    try:
        tree = ast.parse(inspect.getsource(jobinputs.suggest_next))
    except (OSError, TypeError, SyntaxError):
        return out & set(reg)
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and "type" in ast.dump(n.left):
            for c in ast.walk(n):
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    out.add(c.value)
    return out & set(reg)


def disagreements() -> dict:
    """{B-number: what differs} between today's copies of one rule, computed from the code as it is. An
    id is absent when its copies agree (or a copy is gone: the page reads the served rules, JS_COPIES). A copy that
    is there but empty or unreadable raises: a comparison with nothing says nothing."""
    from . import jobinputs_core as core, pickjobs, reconstruct, uimeta
    from . import scheduler as sc
    from .livesession import state
    reg = _reg()
    bk = book()
    out = {}
    for name in JS_COPIES:
        if not _js_const(name):
            raise ValueError(f"jobrules: dash.js has no {name} (a page that reads the served rules: take it off "
                             "JS_COPIES)")
    for name, v in (("scheduler.RESUMABLE", sc.RESUMABLE), ("scheduler.FOLLOWS", sc.FOLLOWS),
                    ("livesession RESUMABLE", state.RESUMABLE), ("uimeta.MASK_JOBS", uimeta.MASK_JOBS),
                    ("PICK_JOB_TYPES", pickjobs.PICK_JOB_TYPES),
                    ("the book", bk)):
        if not v:
            raise ValueError(f"jobrules: {name} is empty")

    def diff(a, b):
        a, b = set(a), set(b)
        return dict(only_first=sorted(a - b), only_second=sorted(b - a))

    js = _js_const("RESUMABLE") if "RESUMABLE" in JS_COPIES else None
    b1 = {}
    if js is not None and set(js) != set(sc.RESUMABLE):
        b1["scheduler_vs_dash.js"] = diff(sc.RESUMABLE, js)
    if set(state.RESUMABLE) != set(sc.RESUMABLE):
        b1["scheduler_vs_livesession"] = diff(sc.RESUMABLE, state.RESUMABLE)
    if b1:
        out["B1"] = b1

    js = _js_const("FOLLOWS") if "FOLLOWS" in JS_COPIES else None
    if js is not None:
        b2 = {t: diff(sc.FOLLOWS.get(t, ()), js.get(t, ())) for t in sorted(set(sc.FOLLOWS) | set(js))
              if set(sc.FOLLOWS.get(t, ())) != set(js.get(t, ()))}
        if b2:
            out["B2"] = b2

    b3 = {}                                         # (socket kinds only colour a wire: jobgraph._refusal is input_refusal,
    no_picks = [t for t in pickjobs.PICK_JOB_TYPES if t in bk and "picks" not in may_offer(t)]
    if no_picks:                                    # tests/test_job_rule_copies.py - what is left is a pick job without picks)
        b3["pick_types_without_picks"] = no_picks
    if b3:
        out["B3"] = b3

    masks = {t for t, r in bk.items() if any(o.what == "mask" for o in r.outs)}
    if set(uimeta.MASK_JOBS) != masks:
        out["B4"] = diff(masks, uimeta.MASK_JOBS)

    p = _Stub(_stub_job(1, "TemplateMatch"), _stub_job(2, "Extract", picks=1))
    try:
        a, b = reconstruct.default_poses(p, p.job(2)), core.poses_of(p, p.job(2), reg)
        if getattr(a, "id", None) != getattr(b, "id", None):
            out["B5"] = dict(case="an Extract of the picks of a TemplateMatch job",
                             default_poses=getattr(a, "type", None), poses_of=getattr(b, "type", None))
    except Exception as e:                              # noqa: BLE001 - the rule changed shape: said, not hidden
        out["B5"] = dict(error=f"{type(e).__name__}: {e}")

    js = _js_const("NEXT") if "NEXT" in JS_COPIES else None
    if js is not None:
        miss = sorted(_suggest_sources(reg) - set(js))
        if miss:
            out["B7"] = dict(no_header_button=miss)
    return out
