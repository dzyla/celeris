# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job connection table (tests/data/job-connections.csv, from scripts/job_connections_audit.py) as the shipped data
of the job connection page (celeris.jobconnections: /docs/job-connections in the dashboard, docs/job-connections.html
on the project site) and a gap list.

    python scripts/job_connections_diagram.py [--csv tests/data/job-connections.csv] [--out DIR] [--before OLD.csv]

Writes celeris/web/jobconnections.json (the page's data and the table's checksum, `source_sha256`: run this after
every regeneration of the table - tests/test_job_connections_page.py fails until then) and docs/job-connections.html
(the site's copy, the site's header). The page: (a) a matrix of every consumer input against every producer job of the
synthetic project (tests/fidelity_project.build_all), each cell coloured ok / refusal intended / refusal to look at /
not applicable, the refusal on hover, filters by what the input reads, a search box; (b) a flow graph of the accepted
connections by job type, per chain (single particle, helical, tomography, models, heterogeneity), a click shows one
type's inputs and outputs. No network: styles, script and data are inline.

--out DIR: also DIR/index.html (the page alone) and DIR/gaps.md: every refused cell whose producer holds what the input
reads (particle images or poses for a particle input, a map for a map input, micrographs, picks, ...), grouped by
consumer input, with a verdict from RULINGS: "connect" (should connect), "open" (a decision or a check first, with
what it needs), "right" (the refusal is intended, and why). --before: an older table; cells that were refused there
and are ok now are marked new (in --out's files only: the shipped data never carry it).

Builds the synthetic project once (about 20 s) for what each producer job holds.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, os.path.join(HERE, ".."))

# job types by group: the matrix's sections and the flow graph's node colours
GROUPS = [
    ("Movies and micrographs", ("Import", "DownloadEMPIAR", "ImportMicrographs", "MotionCtf", "RefitCtf", "Curate",
                                "Starred", "BestMicrographs", "MicrographSubset")),
    ("Picking", ("Pick", "ManualPick", "DeepPick", "TemplateMatch", "ImportPicks", "ReviewPicks", "ExportPicks",
                 "Projections")),
    ("Particles", ("Extract", "ImportParticles", "SimulateParticles", "Select", "ParticleSets", "RebalanceViews",
                   "CtfRefine", "Polish", "Subtract", "SubParticles", "SymExpand", "Sieve", "MapScore",
                   "ParticleCurve", "ExportParticles")),
    ("2D classification", ("Class2D", "ClassAverages")),
    ("3D reconstruction", ("InitialModel", "Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "Reconstruct",
                           "MultiBody", "RefineChain", "AttributeGains")),
    ("Heterogeneity", ("Modes3D", "ModeMaps", "StatePathway")),
    ("Maps and masks", ("MaskCreate", "Sharpen", "DensityModify", "VolumeTools", "ImportMap", "ModelMap",
                        "SymmetryHint")),
    ("Helical", ("FilamentPick", "FilamentNet", "HelicalIndex", "HelicalScan", "HelicalSymmetry", "HelicalSearch",
                 "AmyloidInitialModel")),
    ("Atomic models", ("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelValidate", "Interfaces",
                       "LigandReport", "UnexplainedDensity", "ModelMorph", "PlaceMolecules")),
    ("Tomography", ("TomoImport", "DownloadCZPortal", "TomoImportDynamo", "TomoMotionCtf", "TomoAlign",
                    "TomoReconstruct", "Denoise", "TomoDewedge", "MembraneSegment", "TomoPick", "TomoHandPick",
                    "TomoExtract", "TomoCropSubvolumes", "SubtomoRefine", "TomoReconstructParticle", "TomoRefine3D",
                    "TomoClass3D", "TomoCtfRefine", "TomoPolish", "TomoExportDynamo", "TomoExportWarp")),
]
# left-to-right position of each type in the flow graph (the order a project usually runs them)
STAGE = {
    "Import": 0, "DownloadEMPIAR": 0, "ImportMicrographs": 0, "MotionCtf": 1, "RefitCtf": 2, "Curate": 2, "Starred": 2, "MicrographSubset": 2,
    "BestMicrographs": 12, "Pick": 3, "ManualPick": 3, "DeepPick": 3, "TemplateMatch": 3, "ImportPicks": 3,
    "FilamentPick": 3, "FilamentNet": 3, "ReviewPicks": 4, "ExportPicks": 5, "Projections": 10, "Extract": 5,
    "ImportParticles": 5, "SimulateParticles": 4, "Class2D": 6, "Select": 7, "ClassAverages": 7, "ParticleSets": 7,
    "HelicalIndex": 7, "HelicalScan": 7, "HelicalSymmetry": 7, "InitialModel": 8, "AmyloidInitialModel": 8,
    "ImportMap": 8, "Refine3D": 9, "HeteroRefine": 9, "Class3D": 9, "Reconstruct": 9, "HelicalSearch": 10,
    "CtfRefine": 10, "Polish": 10, "LocalRefine": 10, "Subtract": 10, "SymExpand": 10, "SubParticles": 10,
    "Sieve": 10, "RebalanceViews": 10, "MaskCreate": 10, "SymmetryHint": 10, "MultiBody": 11, "Modes3D": 11,
    "Sharpen": 11, "DensityModify": 11, "VolumeTools": 11, "MapScore": 11, "ParticleCurve": 11, "RefineChain": 11,
    "ModeMaps": 12, "StatePathway": 13, "ModelMap": 12, "FitModel": 12, "Structor": 12, "ModelFromSequence": 12,
    "RefineModel": 13, "ModelValidate": 14, "Interfaces": 14, "LigandReport": 14, "UnexplainedDensity": 14,
    "ModelMorph": 14, "PlaceMolecules": 14, "ExportParticles": 14, "AttributeGains": 14,
    "TomoImport": 0, "DownloadCZPortal": 0, "TomoImportDynamo": 0, "TomoMotionCtf": 1, "TomoAlign": 2,
    "TomoReconstruct": 3, "Denoise": 4, "TomoDewedge": 4, "MembraneSegment": 5, "TomoPick": 5, "TomoHandPick": 5,
    "TomoExtract": 6, "TomoCropSubvolumes": 6, "SubtomoRefine": 7, "TomoReconstructParticle": 8, "TomoRefine3D": 9,
    "TomoClass3D": 10, "TomoCtfRefine": 10, "TomoPolish": 10, "TomoExportDynamo": 11, "TomoExportWarp": 11,
}
# the chains of the flow graph: the job types each shows (edges among them)
CHAINS = {
    "Single particle": ("Import", "MotionCtf", "Curate", "Pick", "ManualPick", "DeepPick", "ReviewPicks", "TemplateMatch",
                        "Extract", "ImportParticles", "Class2D", "Select", "ParticleSets", "InitialModel", "Refine3D",
                        "HeteroRefine", "Class3D", "Reconstruct", "CtfRefine", "Polish", "LocalRefine", "Subtract",
                        "SymExpand", "Sieve", "MaskCreate", "Sharpen", "DensityModify", "ExportParticles",
                        "ClassAverages", "RebalanceViews", "MapScore"),
    "Helical": ("MotionCtf", "Pick", "FilamentPick", "FilamentNet", "Extract", "Class2D", "Select", "HelicalIndex",
                "HelicalScan", "HelicalSymmetry", "HelicalSearch", "AmyloidInitialModel", "InitialModel", "Refine3D",
                "HeteroRefine", "Class3D", "CtfRefine", "Sharpen", "MaskCreate"),
    "Tomography": tuple(dict(GROUPS)["Tomography"]) + ("Class2D", "Select", "Modes3D", "PlaceMolecules"),
    "Atomic models": ("ImportMap", "Refine3D", "LocalRefine", "Sharpen", "DensityModify", "VolumeTools", "MaskCreate",
                      "FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelValidate", "ModelMap",
                      "Interfaces", "LigandReport", "UnexplainedDensity", "ModelMorph", "StatePathway",
                      "PlaceMolecules"),
    "Heterogeneity": ("Refine3D", "LocalRefine", "Class3D", "HeteroRefine", "Subtract", "SymExpand", "MaskCreate",
                      "Modes3D", "ModeMaps", "StatePathway", "ModelMorph", "MultiBody", "Select", "Reconstruct",
                      "FitModel", "InitialModel"),
}

# verdicts on the refused cells whose producer holds what the input reads (gaps.md; the matrix's colours):
# (consumer, input) -> {"*": (verdict, why), producer key: (verdict, why)}; verdict connect / open / right
_PRIOR = "the tilt-series chain's stage order: this stage takes the stages listed before it only"
_TOMO_SCOPE = ("TomoImportDynamo holds tomograms (Dynamo's volumes), and this input does not list it (the message says "
               "which types it takes); tomography, outside the single-particle release scope")
_SEGMENTS = ("reads the segments' 2D images or class averages with their psi priors (the 2D stage); a 3D job of the "
             "same segments holds them too. Whether the helical symmetry should be searched again from a 3D job's "
             "segments is a design decision")
_FILAMENTS = ("a Refine3D of filament segments is taken (filament.job_filaments reads segment rows with filament_id); "
              "the other refinements and classifications of segments hold the same rows; whether this input reads them has "
              "not been checked")
_TOMO_PICKS = "3D positions in tomograms are not picks on micrographs (and the reverse)"
RULINGS = {
    ("AmyloidInitialModel", "class2d"): {"*": ("right", "the start is built from 2D class averages of filament segments "
                                               "(amyloid2d reads the class images and their crossover): a job without "
                                               "2D classes holds nothing it reads")},
    ("BestMicrographs", "extracted"): {"*": ("right", "counts the particles extracted per micrograph, the denominator of "
                                             "each micrograph's kept share; an alignment job is a cleaned subset. Its "
                                             "particles input takes any particle or alignment job")},
    ("ClassAverages", "class2d"): {
        "*": ("right", "class2d is the alignments to average at (2D classes, or 3D poses); images without alignments (an "
                       "extraction, a CTF refinement, a polishing) belong in its particles input, the refinement behind "
                       "them in class2d"),
        "TemplateMatch": ("right", "picks with poses but no particle images: extract them first"),
        "StatePathway": ("open", "holds 3D poses; rebalance.pose_rows / jobs.refinement_poses not checked on a "
                                  "StatePathway: a run on one is needed to decide"),
        "VolumeTools:poses": ("open", "holds the poses it moved; rebalance.pose_rows / jobs.refinement_poses not "
                                       "checked on a VolumeTools job: a run on one is needed to decide")},
    ("CtfRefine", "refine"): {
        "*": ("right", "needs a refinement's poses with the half maps made from these particles (require poses + map)"),
        "SymExpand": ("right", "copies share each image; its map is its refinement's - the message says to choose that"),
        "ImportParticles": ("right", "imported poses come without half maps of these particles"),
        "Subtract": ("right", "subtracted images; the poses' map is its refinement's - the message says to choose that"),
        "ParticleSets": ("open", "a subset of one refinement's particles: jobinputs.refinement_behind already resolves a "
                                  "ParticleSets job to its poses job, but the input's also= lists CtfRefine / Polish / "
                                  "Select only; adding it needs the make's input_job path checked for ParticleSets")},
    ("Curate", "micrographs"): {"*": ("right", "works on a MotionCtf's micrographs; a set job (Curate, Starred, "
                                               "BestMicrographs) is a subset given to the pickers as their curate "
                                               "setting, not a micrographs job of its own")},
    ("RefitCtf", "micrographs"): {"*": ("right", "refits a MotionCtf's CTF; a set job is a subset of one, choose that "
                                                 "MotionCtf")},
    ("Starred", "micrographs"): {"*": ("right", "stars belong to a MotionCtf's micrographs; a set job is a subset of "
                                                "one, choose that MotionCtf")},
    ("FilamentPick", "micrographs"): {"*": ("open", "Pick, ManualPick, DeepPick, TemplateMatch and FilamentNet take a "
                                                     "Curate / Starred / BestMicrographs job (jobinputs.apply: "
                                                     "micrographs = its MotionCtf, curate = it); FilamentPick lists "
                                                     "MotionCtf only. Should connect once its settings have a curate "
                                                     "field that the run honours")},
    ("ImportPicks", "micrographs"): {"*": ("open", "as FilamentPick: the pickers take a micrograph set job through "
                                                    "their curate setting, ImportPicks lists MotionCtf / "
                                                    "ImportMicrographs only. Low value: imported coordinates fall on "
                                                    "the micrographs they name")},
    ("DeepPick", "positives"): {
        "*": ("right", "positions of particles you trust on micrographs"),
        "FilamentPick": ("right", "filament traces, not particle centres (FilamentNet learns filaments)"),
        "FilamentNet": ("right", "filament traces, not particle centres (FilamentNet learns filaments)"),
        "ImportParticles": ("open", "deeppick.positive_positions looks for the extraction with ancestor(): an "
                                     "ImportParticles job's Extract is its output, not an ancestor, so no positions "
                                     "would be found; images_of() finds it. Should connect with that change"),
        "ParticleSets": ("open", "a join of several extractions: positive_positions reads one ancestor extraction's "
                                  "positions and would miss the others' rows; a subset of one extraction would work"),
        "Subtract": ("right", "boxes re-centred on a region: not the particle centres a picker learns; give the "
                              "refinement"),
        "SubParticles": ("right", "sub-particle boxes, not the particle centres a picker learns; give the refinement"),
        "SubParticles:no_map": ("right", "sub-particle boxes, not the particle centres a picker learns; give the "
                                         "refinement"),
        "StatePathway": ("open", "holds poses of particles; positive_positions reads any particle table by uid: "
                                  "this table has no verdict yet"),
        "VolumeTools:poses": ("open", "holds poses of particles; positive_positions reads any particle table by uid: "
                                       "this table has no verdict yet; the use is small")},
    ("DensityModify", "maps"): {"*": ("right", "needs two independent half maps (require halves); DensityModify's own "
                                               "modified halves are excluded on purpose (not independent)")},
    ("Sharpen", "refine"): {"*": ("right", "needs the two half maps (require halves); a Sharpen or DensityModify job "
                                           "as input is excluded on purpose")},
    ("ExportPicks", "picks"): {"*": ("right", _TOMO_PICKS)},
    ("Extract", "picks"): {"*": ("right", _TOMO_PICKS)},
    ("ReviewPicks", "picks"): {"*": ("right", _TOMO_PICKS)},
    ("FilamentNet", "positives"): {
        "*": ("open", _FILAMENTS),
        "ManualPick": ("right", "points without filaments"), "DeepPick": ("right", "points without filaments"),
        "ImportPicks": ("right", "points without filaments"), "TemplateMatch": ("right", "points without filaments"),
        "Subtract": ("right", "re-centred boxes, not filament segments"),
        "SubParticles": ("right", "sub-particle boxes, not filament segments"),
        "SubParticles:no_map": ("right", "sub-particle boxes, not filament segments"),
        **{k: ("right", _TOMO_PICKS) for k in ("TomoHandPick", "TomoImportDynamo", "TomoCropSubvolumes",
                                               "SubtomoRefine", "DownloadCZPortal")}},
    ("FilamentPick", "traces"): {"*": ("right", "traced filaments only (a Pick with a filament width, FilamentNet, "
                                                "FilamentPick): STATE_CHECKS says why for each")},
    ("HelicalIndex", "segments"): {"*": ("open", _SEGMENTS)},
    ("HelicalScan", "segments"): {"*": ("right", "scans the 2D class averages of filament segments (a Class2D or a "
                                                 "Select of its classes): particle jobs without 2D classes hold none")},
    ("HelicalSymmetry", "segments"): {"*": ("open", _SEGMENTS)},
    ("HelicalSearch", "index"): {"*": ("open", "takes a helical index (HelicalIndex) or the 2D stage's segments; " +
                                                _SEGMENTS.split("; ", 1)[1])},
    ("PlaceMolecules", "particles"): {
        "*": ("right", "places maps at particles' 3D poses: particle images without poses hold none"),
        "SymExpand": ("open", "symmetry copies, one placement each: may be wanted (subunits of a complex)"),
        "ImportParticles": ("open", "refused as holding no poses although it may hold imported 3D poses "
                                     "(placemol._pose_job): check what _pose_job reads; the message is wrong either way"),
        "ModeMaps": ("open", "refused as holding no poses although it holds them (placemol._pose_job): check what "
                              "_pose_job reads"),
        "StatePathway": ("open", "refused as holding no poses although it holds them (placemol._pose_job): check "
                                  "what _pose_job reads"),
        "VolumeTools:poses": ("open", "refused as holding no poses although it holds the poses it moved "
                                       "(placemol._pose_job)"),
        "ParticleSets": ("open", "a ParticleSets job with poses: placemol._pose_job does not follow it to its poses "
                                  "job"),
        "Subtract": ("right", "poses of re-centred boxes, not of the whole particle"),
        "SubParticles": ("right", "poses of sub-particles, not of the whole particle"),
        "SubParticles:no_map": ("right", "poses of sub-particles, not of the whole particle")},
    ("Polish", "refine"): {
        "*": ("right", "needs a refinement's poses with the half maps made from these particles (require poses + map)"),
        "SymExpand": ("right", "copies share each image; its map is its refinement's"),
        "ImportParticles": ("right", "imported poses come without half maps of these particles"),
        "Subtract": ("right", "Polish cuts whole particles from the movies again; a Subtract's poses are its region's"),
        **{k: ("open", "CtfRefine and Sieve take this through also= (jobinputs.refinement_behind: the refinement "
                        "behind it); Polish's input has no also=, so a Select of one 3D class or a CtfRefine's "
                        "particles must be given as the refinement itself. The connection needs polish_job to read "
                        "refinement_behind as ctf_refine_job does")
           for k in ("Select:3d", "CtfRefine", "Polish", "Select:rebalanced")},
        "ParticleSets": ("open", "a ParticleSets subset of one refinement's particles: jobinputs.refinement_behind "
                                 "resolves it to its poses job, but no refinement input lists it in also= (CtfRefine, "
                                 "Sieve and Polish all refuse it); a connection needs ParticleSets in also= and the "
                                 "make functions' input_job path checked for it")},
    ("RefineChain", "refine"): {"*": ("right", "exact Refine3D: the chain runs Refine3D again with its start's settings, "
                                               "which other refinement types do not have (its input says so)")},
    ("Sieve", "refine"): {
        "*": ("right", "needs a refinement's poses with the half maps made from these particles (require poses + map)"),
        "SymExpand": ("right", "copies share each image; its map is its refinement's - the message says to choose that"),
        "ImportParticles": ("right", "imported poses come without half maps of these particles"),
        "Subtract": ("right", "subtracted images; the poses' map is its refinement's - the message says to choose that"),
        "ParticleSets": ("open", "as CtfRefine: refinement_behind resolves a ParticleSets job, the input's also= does "
                                  "not list it")},
    ("VolumeTools", "locals"): {"*": ("right", "exact LocalRefine: a composite map needs each focused map's mask "
                                               "(docs/job-inputs.md)")},
    ("TomoReconstructParticle", "stacks"): {"*": ("right", "tilt stacks only: single-particle images are one image per "
                                                         "particle (TOMO_PORT)")},
    ("TomoRefine3D", "stacks"): {"*": ("right", "tilt stacks only: single-particle images are one image per particle "
                                                "(TOMO_PORT)")},
    ("TomoExtract", "picks"): {"*": ("right", _TOMO_PICKS + "; a tomogram is no picks job")},
    ("TomoExtract", "tilts"): {"*": ("right", "TomoExtract cuts particles from tilt images: a tilt series (the message "
                                              "lists the six types that hold one); a Dynamo import holds tomograms, its "
                                              "picks are cut through the tilt series it was linked to")},
    ("Denoise", "tomograms"): {"*": ("open", _TOMO_SCOPE)},
    ("MembraneSegment", "tomograms"): {"*": ("open", _TOMO_SCOPE)},
    ("PlaceMolecules", "tomograms"): {"*": ("open", _TOMO_SCOPE)},
    ("TomoDewedge", "tomograms"): {"*": ("open", _TOMO_SCOPE)},
    ("TomoHandPick", "tomograms"): {"*": ("open", _TOMO_SCOPE)},
    ("TomoPick", "tomograms"): {"*": ("right", "corrected tilt series, not tomograms: reconstruct them first"),
                                "TomoImportDynamo": ("open", _TOMO_SCOPE)},
    **{(c, "picks"): {"*": ("right", _TOMO_PICKS + " or tomogram volumes")}
       for c in ("TomoAlign", "TomoCropSubvolumes", "TomoExportDynamo", "TomoExportWarp")},
    ("SubtomoRefine", "subvolumes"): {"*": ("right", "cropped subvolumes (TomoCropSubvolumes) only")},
    ("TomoHandPick", "candidates"): {"*": ("right", "candidates of a tomogram picker (TomoPick / TomoHandPick) only")},
    **{(c, "tilts"): {"*": ("right", _PRIOR)} for c in ("TomoAlign", "TomoCtfRefine", "TomoPolish", "TomoImport",
                                                        "TomoMotionCtf")},
}
ALLOWED_HOLES = {("Modes3D", "poses"): "tilt-stack poses offered for single-particle images, refused at make "
                                       "(tests/test_job_connections.py ALLOWED_HOLES)"}


# refusals whose message already says why, whatever the input's default verdict (a state the job's type does not say)
MESSAGE_RULES = (("holds no filament segments", "right", "not filament segments (no psi priors from a filament "
                                                         "picking): STATE_CHECKS"),
                 ("holds no traced filaments", "right", "no traced filaments: STATE_CHECKS"),
                 ("holds copies of each particle's image", "right", "an ab initio map needs each particle once, as one "
                  "image in one half set: copies of one particle (symmetry expansion, subtraction copies, "
                  "sub-particles) are refused - the particles they came from are taken"))


def ruling(consumer: str, inp: str, producer: str, message: str = ""):
    r = RULINGS.get((consumer, inp))
    if r is not None and producer in r:
        return r[producer]
    for pat, v, why in MESSAGE_RULES:
        if pat in message:
            return v, why
    if producer == "TemplateMatch" and r is not None and r.get("*", ("",))[0] == "open":
        return "right", "picks with poses but no particle images: extract them first"
    return r.get("*") if r is not None else None


def reads(i, th) -> set:
    """What an input reads, as holdings: a particles input images / poses, a job input what its declared types hold
    among the kinds the audit cares about."""
    k = i.kind
    if k == "particles" or getattr(i, "any_particles", False):
        return {"images", "poses"}
    if k in ("map", "mask", "tilts", "helix", "poses"):
        return {k}
    if k == "job":
        hs = [set(th(t)) for t in i.types]
        w = set()
        if any("images" in h for h in hs):
            w |= {"images", "poses"}
        for x in ("micrographs", "picks", "tilts", "tomograms", "model", "modes"):
            if any(x in h for h in hs):
                w.add(x)
        return w
    return set()


def label(i, w: set) -> str:
    """The filter label of an input: its kind, a job input by what it reads."""
    if getattr(i, "any_particles", False):
        return "particles"
    if i.kind != "job":
        return i.kind
    for x in ("images", "micrographs", "picks", "tomograms", "tilts", "model", "modes"):
        if x in w:
            return "particles" if x == "images" else x
    return "job (other)"


def group_of(t: str) -> str:
    base = t.split(":")[0]
    return next((g for g, ts in GROUPS if base in ts), "Other")


def collect(csv_path: str, before: str = ""):
    """Everything the page and the gap list need: inputs, producers (with holdings), cells with their category."""
    import fidelity_project as fp
    from celeris import jobinputs as ji
    os.environ.setdefault("CELERIS_DEVICE", "cpu")
    reg = ji._reg()
    with tempfile.TemporaryDirectory() as d:
        P = fp.build_all(os.path.join(d, "prj"))
        J = P["J"]
        holds = {k: sorted(ji.holds(P["prj"], j, reg)) for k, j in J.items()}
        jtype = {k: j.type for k, j in J.items()}
        jname = {k: j.name for k, j in J.items()}
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    old = {}
    if before:
        with open(before, encoding="utf-8") as f:
            old = {(r["consumer"], r["input"], r["producer"]): r["verdict"] for r in csv.DictReader(f)}
    producers = list(dict.fromkeys(r["producer"] for r in rows))
    th = lambda t: ji.type_holds(t, reg)          # noqa: E731
    inputs = []
    for t, sp in reg.items():
        for i in sp.inputs:
            w = reads(i, th)
            inputs.append(dict(c=t, i=i.name, kind=i.kind, label=label(i, w), reads=sorted(w), doc=i.doc,
                               optional=bool(i.optional), many=bool(i.many), group=group_of(t),
                               any_particles=bool(getattr(i, "any_particles", False))))
    idx = {(x["c"], x["i"]): x for x in inputs}
    cells = {}
    for r in rows:
        key = (r["consumer"], r["input"], r["producer"])
        x = idx.get((r["consumer"], r["input"]))
        if x is None:
            continue
        v = r["verdict"]
        hit = set(holds.get(r["producer"], ())) & set(x["reads"])
        rul = ruling(*key, r["message"])
        if v == "ok":
            cat = "new" if old and old.get(key) not in (None, "ok") else "ok"
        elif v in ("listed-refused", "made-unlisted", "wrong", "crash"):
            cat = "hole"
        elif r["expected"] == "1" and v in ("refused", "refused-terse"):
            cat = "connect"
        elif v in ("refused", "refused-terse") and hit:
            cat = rul[0] if rul else "unruled"
        elif v == "needs-setting":                  # the connection holds once a setting the user gives is set
            cat = "setting"
        elif v == "refused-reason":
            cat = "reason"
        else:
            cat = "na"
        cells[key] = dict(cat=cat, verdict=v, expected=r["expected"], listed=r["listed"], made=r["made"],
                          message=r["message"], why=rul[1] if rul and cat in ("right", "open", "connect") else "",
                          was=old.get(key, ""))
    return dict(inputs=inputs, producers=[dict(k=p, type=jtype.get(p, p.split(":")[0]), holds=holds.get(p, []),
                                               name=jname.get(p, p),
                                               group=group_of(jtype.get(p, p.split(":")[0]))) for p in producers],
                cells=cells)


# ---------------------------------------------------------------------------------------------------- gaps.md
def gaps_md(D: dict) -> str:
    cells = D["cells"]
    cnt = Counter(c["cat"] for c in cells.values())
    by = defaultdict(list)
    for (c, i, p), x in cells.items():
        if x["cat"] in ("connect", "open", "right", "unruled", "hole"):
            by[(c, i)].append((p, x))
    newok = sorted(k for k, x in cells.items() if x["cat"] == "new")
    L = ["# Job connections: refusals to look at", "",
         "Generated by `scripts/job_connections_diagram.py` from `tests/data/job-connections.csv` "
         "(`scripts/job_connections_audit.py` on the synthetic project of `tests/fidelity_project.build_all`). "
         "A cell is listed when the input refused a producer job that holds what the input reads: particle images or "
         "poses for a particles input (and for a job input whose types hold particle images), a map for a map input, "
         "micrographs, picks, tilt series, tomograms or a model for job inputs of those. Refusals of producers that hold "
         "nothing the input reads, and refusals with a reason given on purpose (`refused-reason`, `needs-setting`), "
         "are not listed.", "",
         "Verdicts: **connect** - should connect (the audit expected it); **open** - a decision or a "
         "check is needed first (what it needs is said); **right** - the refusal is intended, and why; **hole** - "
         "chooser and make disagree (audit class iv).", "",
         "| cells | count |", "|---|---:|"]
    names = dict(ok="ok", new="ok, connected by this change", setting="accepted once a setting is given",
                 reason="refused with a reason (on purpose)",
                 right="refused, intended (ruled)", open="refused, open question", connect="refused, should connect",
                 unruled="refused, not ruled", hole="chooser and make disagree", na="not applicable")
    L += [f"| {names[k]} | {cnt.get(k, 0)} |" for k in names]
    L += [""]
    if newok:
        L += ["## Connected by this change", ""]
        g = defaultdict(list)
        for c, i, p in newok:
            g[(c, i)].append(p)
        L += [f"- {c}.{i}: {', '.join(ps)}" for (c, i), ps in sorted(g.items())]
        L += [""]
    for title, cats in (("Should connect", ("connect", "unruled")), ("Open questions", ("open",)),
                        ("Chooser and make disagree", ("hole",)), ("Refusals that are right", ("right",))):
        sec = []
        for (c, i), lst in sorted(by.items()):
            sel = [(p, x) for p, x in lst if x["cat"] in cats]
            if not sel:
                continue
            whys = defaultdict(list)
            for p, x in sel:
                whys[x["why"] or ALLOWED_HOLES.get((c, i), "")].append((p, x))
            for why, ps in whys.items():
                ex = ps[0][1]["message"].replace("|", "/")
                sec.append(f"| {c} | {i} | {', '.join(p for p, _ in ps)} | {ex[:260]} | {why} |")
        if sec:
            L += [f"## {title}", "", "| consumer | input | producers | current message (first producer) | why |",
                  "|---|---|---|---|---|"] + sec + [""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- index.html
def _shorten(msg: str, p: dict, consumer: str) -> str:
    """A message with the producer's job name as {p}, its type as {t} and the consumer type as {c} (the page puts them
    back: lossless, as none of the three marks occurs in a message), so messages that differ only in them are stored
    once."""
    msg = msg[:400].replace(p["name"], "{p}")
    if p["type"] != consumer:
        msg = msg.replace(p["type"], "{t}")
    return msg.replace(consumer, "{c}")


def page_data(D: dict) -> dict:
    """The page's data: inputs as rows of cell codes (CAT), producers, messages (each producer's job name as {p}, so
    messages that differ in it alone are stored once), verdict reasons, flow edges, groups and chains."""
    msgs, mi = [], {}
    whys, wi = [], {}

    def m(s, table, index):
        if s not in index:
            index[s] = len(table)
            table.append(s)
        return index[s]

    prods = D["producers"]
    order = {g: n for n, (g, _) in enumerate(GROUPS)}
    tpos = {t: n for _, ts in GROUPS for n, t in enumerate(ts)}
    prods = sorted(prods, key=lambda p: (order.get(p["group"], 99), tpos.get(p["type"], 99), p["k"]))
    ins = sorted(D["inputs"], key=lambda x: (order.get(x["group"], 99), tpos.get(x["c"], 99), x["c"], x["i"]))
    CAT = CATS
    rows = []
    for x in ins:
        code, mm, ww, was = [], [], [], []
        for p in prods:
            c = D["cells"].get((x["c"], x["i"], p["k"]))
            if c is None:
                code.append(".")
                mm.append(-1)
                ww.append(-1)
                was.append("")
                continue
            code.append("0123456789"[CAT.index(c["cat"])])
            mm.append(m(_shorten(c["message"], p, x["c"]), msgs, mi) if c["message"] else -1)
            ww.append(m(c["why"], whys, wi) if c["why"] else -1)
            was.append(c["was"] if c["cat"] == "new" else "")
        rows.append(dict(x, code="".join(code), m=mm, w=ww, was=was))
    # flow edges: ok cells by producer type -> consumer type
    edges = defaultdict(set)
    for (c, i, p), cell in D["cells"].items():
        if cell["cat"] in ("ok", "new", "setting"):
            pt = next((q["type"] for q in prods if q["k"] == p), p.split(":")[0])
            if p == "RefitCtf":
                pt = "RefitCtf"
            edges[(pt, c)].add(i)
    E = [dict(s=s, t=t, ins=sorted(v)) for (s, t), v in sorted(edges.items())]
    types = sorted({x["c"] for x in ins} | {p["type"] for p in prods} | {"RefitCtf"})
    return dict(cats=CAT, prods=prods, rows=rows, msgs=msgs, whys=whys, edges=E, groups=[g for g, _ in GROUPS] + ["Other"],
                group={t: group_of(t) for t in types}, stage={t: STAGE.get(t, 7) for t in types}, chains=CHAINS,
                counts=dict(sorted(Counter(c["cat"] for c in D["cells"].values()).items())))


CATS = "ok new reason right na open connect unruled hole setting".split()   # the page's cell codes 0-9, in this order
# the site's copy: the site's header (its nav links the wiki: tests/test_site_wiki.py), its styles and theme switch
SITE_HEAD = ('<link rel="icon" type="image/svg+xml" href="assets/logo.svg"><link rel="stylesheet" href="assets/site.css">'
             '<script src="assets/site.js" defer></script>')
SITE_TOP = """<header class="top"><div class="wrap">
<a class="brand" href="index.html"><img src="assets/logo.svg" alt="" width="26" height="26">Celeris</a>
<nav class="nav" aria-label="Pages">
<a href="index.html">Overview</a>
<a href="single-particle.html">Single particle</a>
<a href="tomography.html">Tomography</a>
<a href="helical.html">Helical and stain</a>
<a href="models.html">Models</a>
<a href="python.html">Python</a>
<a href="wiki/index.html">Wiki</a>
<a href="benchmarks.html">Results</a>
<a href="install.html">Install</a>
</nav>
<div class="tools">
<button class="iconbtn" id="theme" type="button" aria-label="Switch theme"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor" stroke="none"/></svg></button>
</div></div></header>
<p class="jc-back" style="padding:10px 18px 0;margin:0;font:13px system-ui,sans-serif"><a href="wiki/overview.html#how-jobs-connect" style="color:inherit">How to read it (wiki)</a></p>"""


def write_shipped(D: dict, csv_path: str, json_path: str, site_path: str) -> dict:
    """celeris/web/jobconnections.json and the site's docs/job-connections.html, from data without --before marks."""
    from celeris import jobconnections as jcn
    D = dict(D, cells={k: dict(c, cat="ok" if c["cat"] == "new" else c["cat"], was="") for k, c in D["cells"].items()})
    data = dict(page_data(D), source="tests/data/job-connections.csv", source_sha256=jcn.table_sha256(csv_path))
    text = json.dumps(data, separators=(",", ":"))
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if site_path:
        with open(site_path, "w", encoding="utf-8") as f:
            f.write(jcn.render(text, top=SITE_TOP, head=SITE_HEAD))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default=os.path.join(HERE, "..", "tests", "data", "job-connections.csv"))
    ap.add_argument("--json", default=os.path.join(HERE, "..", "celeris", "web", "jobconnections.json"))
    ap.add_argument("--site", default=os.path.join(HERE, "..", "docs", "job-connections.html"),
                    help="the project site's copy ('' : none)")
    ap.add_argument("--out", default="", help="also the page alone (index.html) and gaps.md here")
    ap.add_argument("--before", default="", help="an older table: cells refused there and ok now are marked new "
                    "(--out's files only)")
    a = ap.parse_args()
    D = collect(a.csv, a.before)
    write_shipped(D, a.csv, a.json, a.site)
    if a.out:
        from celeris import jobconnections as jcn
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
            f.write(jcn.render(json.dumps(page_data(D), separators=(",", ":"))))
        with open(os.path.join(a.out, "gaps.md"), "w", encoding="utf-8") as f:
            f.write(gaps_md(D))
    print(Counter(c["cat"] for c in D["cells"].values()))


if __name__ == "__main__":
    main()
